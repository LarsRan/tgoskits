//! Intel VMX execution for the bounded KVM smoke guest.

use core::ptr::NonNull;

use ax_alloc::GlobalPage;
use ax_cpu::{
    PhysAddr,
    paging::{EptEntry, EptFlags, EptMemoryType, PageTableEntry},
    virtualization::{
        Backend, ControlMemory, EptPointer, Exit, GuestXstate, PerCpu, StateMemory, Vcpu,
        VcpuControlMemory, VmcsControl32, VmcsControl64, VmcsControlNW, VmcsGuest16, VmcsGuest32, VmcsGuest64,
        VmcsGuestNW, VmxControl, VmxControlMemory, VmxControls, VmxExitReason, XstateLayout,
    },
};
use ax_hal::{
    mem::{PAGE_SIZE_4K, VirtAddr, virt_to_phys},
    paging::MappingFlags,
};

use super::Registers;
use crate::{
    Errno, StarryResult,
    mm::{MappingSource, MmPin},
    sync::PreemptIrqSaveGuard,
};

pub(super) fn available() -> bool {
    Backend::detect() == Some(Backend::Vmx)
}

struct ControlPage(GlobalPage);

impl ControlPage {
    fn allocate(count: usize) -> StarryResult<Self> {
        let mut pages = GlobalPage::alloc_contiguous(count, PAGE_SIZE_4K)?;
        pages.zero();
        Ok(Self(pages))
    }
}

// SAFETY: GlobalPage retains exclusive, initialized contiguous RAM until drop.
unsafe impl StateMemory for ControlPage {
    fn virtual_address(&self) -> NonNull<u8> {
        NonNull::new(self.0.as_ptr().cast_mut()).expect("allocated control page")
    }

    fn byte_len(&self) -> usize {
        self.0.size()
    }
}

// SAFETY: the direct-map address translates to the same retained write-back RAM.
unsafe impl ControlMemory for ControlPage {
    fn physical_address(&self) -> PhysAddr {
        self.0.start_paddr(virt_to_phys)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ExitKind {
    Io { port: u16, input: bool },
    Halt,
    Cpuid,
    ReadMsr,
    HostInterrupt,
}

pub(super) struct GuestExit {
    pub(super) kind: ExitKind,
    pub(super) regs: Registers,
    pub(super) segments: Segments,
}

#[derive(Clone, Copy)]
pub(super) struct Segments {
    pub(super) selectors: [u16; 6],
    pub(super) protected32: bool,
    pub(super) gdtr: (usize, u16),
}

pub(super) struct RamPage {
    pub(super) address: VirtAddr,
    pub(super) gpa: usize,
    pub(super) writable: bool,
}

pub(super) fn run(
    memory: &GlobalPage,
    code_gpa: usize,
    regs: &Registers,
    segments: Segments,
    mm: &MmPin,
    data: &[RamPage],
) -> StarryResult<GuestExit> {
    if !available() {
        return Err(Errno::ENODEV.into());
    }
    let layout = {
        let _pin = PreemptIrqSaveGuard::new();
        // SAFETY: an initialized x86 kernel CPU is pinned throughout the read.
        unsafe { XstateLayout::current() }
    };
    let count = layout.byte_len().div_ceil(PAGE_SIZE_4K);
    let xstate = GuestXstate::new(
        layout,
        ControlPage::allocate(count)?,
        ControlPage::allocate(count)?,
    )
    .map_err(|_| Errno::EIO)?;
    let mut cpu = PerCpu::new(ControlPage::allocate(1)?).map_err(|_| Errno::ENODEV)?;
    let controls = VmxControlMemory {
        vmcs: ControlPage::allocate(1)?,
        io_bitmap_a: ControlPage::allocate(1)?,
        io_bitmap_b: ControlPage::allocate(1)?,
        msr_bitmap: ControlPage::allocate(1)?,
    };
    let mut tables = [
        ControlPage::allocate(1)?,
        ControlPage::allocate(1)?,
        ControlPage::allocate(1)?,
        ControlPage::allocate(1)?,
    ];
    for index in 0..3 {
        let next = tables[index + 1].physical_address();
        write_entry(&mut tables[index], 0, EptEntry::new_table(next));
    }
    write_entry(
        &mut tables[3],
        code_gpa / PAGE_SIZE_4K,
        EptEntry::new_page(
            memory.start_paddr(virt_to_phys),
            (EptFlags::READ | EptFlags::EXECUTE).with_memory_type(EptMemoryType::WriteBack),
            false,
        ),
    );

    // Keep the address-space mutation lock until VMX has retired its EPT.
    // Rechecking both VMA and PTE under the lock rejects remaps and COW changes
    // that occurred after the faultable preparation. Only anonymous RAM is
    // eligible here, so the retained PTE cannot refer to a device or file cache.
    let mm_guard = (!data.is_empty()).then(|| mm.lock());
    if let Some(mm) = &mm_guard {
        for data in data {
            let vma = mm.find_area_snapshot(data.address).ok_or(Errno::EFAULT)?;
            let (physical, flags) = mm.query_mapping(data.address).ok_or(Errno::EFAULT)?;
            let mut required = MappingFlags::USER | MappingFlags::READ;
            let mut permissions = EptFlags::READ;
            if data.writable {
                required |= MappingFlags::WRITE;
                permissions |= EptFlags::WRITE;
            }
            if !matches!(*vma.group.source, MappingSource::Anonymous(_))
                || !vma.rights.contains(required)
                || !flags.contains(required)
            {
                return Err(Errno::EFAULT.into());
            }
            write_entry(
                &mut tables[3],
                data.gpa / PAGE_SIZE_4K,
                EptEntry::new_page(
                    physical.into(),
                    permissions.with_memory_type(EptMemoryType::WriteBack),
                    false,
                ),
            );
        }
    }

    let _pin = PreemptIrqSaveGuard::new();
    // SAFETY: the guard pins the host CPU and masks IRQs throughout all VMX
    // transitions. There are no other VMX consumers on this Starry kernel.
    // The VMCS, EPT tables, register storage and guest RAM outlive every entry.
    // The caller admits only a bounded program and EPT exposes its read-only
    // code and validated non-executable data pages. The data
    // PTE remains live under mm_guard. CPUID, I/O and MSRs always exit.
    unsafe {
        ax_cpu::boot::authorize_vmx().map_err(|_| Errno::ENODEV)?;
        let mut guest =
            Vcpu::new(VcpuControlMemory::Vmx(controls), xstate).map_err(|_| Errno::EIO)?;
        cpu.enable().map_err(|_| Errno::EIO)?;
        let result = match guest.bind() {
            Ok(()) => {
                let result = run_bound(&mut guest, tables[0].physical_address(), regs, segments);
                guest
                    .unbind()
                    .expect("retire the exclusive VMCS before VMXOFF");
                result
            }
            Err(error) => {
                warn!("KVM VMCS bind failed: {error:?}");
                Err(Errno::EIO.into())
            }
        };
        cpu.disable().expect("retire the CPU's VMXON region");
        result
    }
}

fn write_entry(table: &mut ControlPage, index: usize, entry: EptEntry) {
    assert!(index < PAGE_SIZE_4K / core::mem::size_of::<EptEntry>());
    // SAFETY: the caller owns an inactive, aligned EPT page and the slot is in bounds.
    unsafe {
        table
            .virtual_address()
            .cast::<EptEntry>()
            .as_ptr()
            .add(index)
            .write(entry)
    };
}

/// # Safety
/// The vCPU must be bound on a pinned, IRQ-masked VMX CPU and the EPT tables
/// must retain the validated read-only page until guest entry returns.
unsafe fn run_bound(
    guest: &mut Vcpu<ControlPage>,
    root: PhysAddr,
    regs: &Registers,
    segments: Segments,
) -> StarryResult<GuestExit> {
    let guest_regs = guest.registers_mut();
    [
        guest_regs.rax,
        guest_regs.rbx,
        guest_regs.rcx,
        guest_regs.rdx,
        guest_regs.rsi,
        guest_regs.rdi,
    ] = regs.general[..6].try_into().expect("six general registers");
    guest_regs.rbp = regs.general[7];
    [
        guest_regs.r8, guest_regs.r9, guest_regs.r10, guest_regs.r11,
        guest_regs.r12, guest_regs.r13, guest_regs.r14, guest_regs.r15,
    ] = regs.general[8..].try_into().expect("eight extended registers");
    let controls = guest.vmx_controls_mut().expect("Intel vCPU");
    // SAFETY: this is the live binding of the pinned VMX CPU.
    if let Err(error) = unsafe { configure(controls, root, regs, segments) } {
        warn!("KVM VMCS setup failed: {error:?}");
        return Err(Errno::EIO.into());
    }
    // SAFETY: the caller retains all mappings and the exclusive CPU interval.
    let exit = match unsafe { guest.run() } {
        Ok(Exit::Vmx(exit)) if !exit.entry_failure => exit,
        result => {
            warn!("KVM guest entry failed: {result:?}");
            return Err(Errno::EIO.into());
        }
    };
    let kind = match exit.exit_reason {
        Ok(VmxExitReason::IoInstruction) => {
            let io = guest
                .vmx_controls()
                .expect("Intel vCPU")
                .io_exit_info()
                .map_err(|_| Errno::EIO)?;
            if io.is_string || io.is_repeat || io.access_size != 1 {
                return Err(Errno::EIO.into());
            }
            ExitKind::Io {
                port: io.port,
                input: io.is_in,
            }
        }
        Ok(VmxExitReason::Hlt) => ExitKind::Halt,
        Ok(VmxExitReason::ExternalInterrupt) => ExitKind::HostInterrupt,
        Ok(VmxExitReason::Cpuid) => ExitKind::Cpuid,
        Ok(VmxExitReason::MsrRead) => ExitKind::ReadMsr,
        reason => {
            warn!("KVM unexpected VMX exit: {reason:?}");
            return Err(Errno::EIO.into());
        }
    };
    let regs = guest.registers();
    let controls = guest.vmx_controls().expect("Intel vCPU");
    let rsp = controls.read(VmcsGuestNW::RSP).map_err(|_| Errno::EIO)?;
    let rflags = controls.read(VmcsGuestNW::RFLAGS).map_err(|_| Errno::EIO)?;
    let [cs, ds, es, fs, gs, ss] = [
        VmcsGuest16::CS_SELECTOR, VmcsGuest16::DS_SELECTOR, VmcsGuest16::ES_SELECTOR,
        VmcsGuest16::FS_SELECTOR, VmcsGuest16::GS_SELECTOR, VmcsGuest16::SS_SELECTOR,
    ];
    let selector = |field| controls.read(field).map_err(|_| Errno::EIO);
    Ok(GuestExit {
        kind,
        regs: Registers {
            general: [
                regs.rax, regs.rbx, regs.rcx, regs.rdx, regs.rsi, regs.rdi, rsp as u64, regs.rbp,
                regs.r8, regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15,
            ],
            rip: if matches!(kind, ExitKind::HostInterrupt) {
                exit.guest_rip as u64
            } else {
                (exit.guest_rip + exit.exit_instruction_length as usize) as u64
            },
            rflags: rflags as u64,
        },
        segments: Segments {
            selectors: [selector(cs)?, selector(ds)?, selector(es)?, selector(fs)?, selector(gs)?, selector(ss)?],
            protected32: controls.read(VmcsGuestNW::CR0).map_err(|_| Errno::EIO)? & 1 != 0,
            gdtr: (
                controls.read(VmcsGuestNW::GDTR_BASE).map_err(|_| Errno::EIO)?,
                controls.read(VmcsGuest32::GDTR_LIMIT).map_err(|_| Errno::EIO)? as u16,
            ),
        },
    })
}

#[derive(Debug)]
enum SetupError {
    Field,
    Control,
}

/// # Safety
/// The VMCS is bound to this pinned CPU and root owns a live EPT.
unsafe fn configure(
    controls: &mut VmxControls<ControlPage>,
    root: PhysAddr,
    regs: &Registers,
    segments: Segments,
) -> Result<(), SetupError> {
    let Segments { selectors, protected32, gdtr } = segments;
    macro_rules! write {
        ($field:expr, $value:expr) => {
            controls
                .write($field, $value)
                .map_err(|_| SetupError::Field)?
        };
    }
    macro_rules! segment {
        ($selector:ident, $base:ident, $limit:ident, $rights:ident, $access:expr, $value:expr, $flat:expr) => {{
            let selector: u16 = $value;
            let (base, limit, rights) = if $flat {
                (0, u32::MAX, $access | 0xc000)
            } else {
                (usize::from(selector) << 4, 0xffff, $access)
            };
            write!(VmcsGuest16::$selector, selector);
            write!(VmcsGuestNW::$base, base);
            write!(VmcsGuest32::$limit, limit);
            write!(VmcsGuest32::$rights, rights);
        }};
    }

    for (control, required) in [
        (VmxControl::PinBased, 1),
        (VmxControl::Primary, (1 << 31) | (1 << 24) | (1 << 7)),
        (VmxControl::Secondary, (1 << 1) | (1 << 7)),
        (
            VmxControl::Exit,
            (1 << 9) | (1 << 18) | (1 << 19) | (1 << 20) | (1 << 21),
        ),
        (VmxControl::Entry, (1 << 14) | (1 << 15)),
    ] {
        controls
            .initialize_control(control, required, 0)
            .map_err(|_| SetupError::Control)?;
    }
    // Require unconditional I/O, MSR and HLT exits as well as EPT and
    // unrestricted real-mode execution.
    let pin_based = controls
        .read(VmcsControl32::PINBASED_EXEC_CONTROLS)
        .map_err(|_| SetupError::Field)?;
    let exit_controls = controls
        .read(VmcsControl32::VMEXIT_CONTROLS)
        .map_err(|_| SetupError::Field)?;
    let primary = controls
        .read(VmcsControl32::PRIMARY_PROCBASED_EXEC_CONTROLS)
        .map_err(|_| SetupError::Field)?;
    let secondary = controls
        .read(VmcsControl32::SECONDARY_PROCBASED_EXEC_CONTROLS)
        .map_err(|_| SetupError::Field)?;
    if pin_based & 1 == 0 || exit_controls & (1 << 15) != 0 || primary & ((1 << 31) | (1 << 24) | (1 << 7)) != (1 << 31) | (1 << 24) | (1 << 7)
        || primary & (1 << 28) != 0
        || secondary & 0x82 != 0x82
    {
        return Err(SetupError::Control);
    }

    segment!(CS_SELECTOR, CS_BASE, CS_LIMIT, CS_ACCESS_RIGHTS, 0x9b, selectors[0], protected32);
    segment!(SS_SELECTOR, SS_BASE, SS_LIMIT, SS_ACCESS_RIGHTS, 0x93, selectors[5], protected32);
    segment!(DS_SELECTOR, DS_BASE, DS_LIMIT, DS_ACCESS_RIGHTS, 0x93, selectors[1], protected32);
    segment!(ES_SELECTOR, ES_BASE, ES_LIMIT, ES_ACCESS_RIGHTS, 0x93, selectors[2], protected32);
    segment!(FS_SELECTOR, FS_BASE, FS_LIMIT, FS_ACCESS_RIGHTS, 0x93, selectors[3], protected32);
    segment!(GS_SELECTOR, GS_BASE, GS_LIMIT, GS_ACCESS_RIGHTS, 0x93, selectors[4], protected32);
    segment!(TR_SELECTOR, TR_BASE, TR_LIMIT, TR_ACCESS_RIGHTS, 0x8b, 0, false);
    segment!(
        LDTR_SELECTOR,
        LDTR_BASE,
        LDTR_LIMIT,
        LDTR_ACCESS_RIGHTS,
        0x82,
        0,
        false
    );
    // SAFETY: setup executes on a bound CPU with VMX and PAT enabled.
    let (cr0, cr4, pat) = unsafe { (read_msr(0x486), read_msr(0x488), read_msr(0x277)) };
    write!(
        VmcsGuestNW::CR0,
        (((cr0 | 0x10) & !((1 << 0) | (1 << 31))) | u64::from(protected32)) as usize
    );
    write!(VmcsGuestNW::CR4, cr4 as usize);
    write!(VmcsGuestNW::RSP, regs.general[6] as usize);
    write!(VmcsGuestNW::RIP, regs.rip as usize);
    // A guest fault must exit before following an unchecked interrupt vector.
    // Physical IRQs exit without acknowledgment and the host handles them
    // after its interrupt state is restored.
    write!(VmcsControl32::EXCEPTION_BITMAP, u32::MAX);
    write!(VmcsGuestNW::RFLAGS, regs.rflags as usize);
    write!(VmcsGuestNW::DR7, 0x400);
    write!(VmcsControlNW::CR0_GUEST_HOST_MASK, 0);
    write!(VmcsGuestNW::GDTR_BASE, gdtr.0);
    write!(VmcsGuest32::GDTR_LIMIT, u32::from(gdtr.1));
    write!(VmcsGuest32::IDTR_LIMIT, 0xffff);
    write!(VmcsGuest64::LINK_PTR, u64::MAX);
    write!(VmcsGuest64::IA32_PAT, pat);
    write!(VmcsGuest64::IA32_EFER, 0);
    // SAFETY: configure runs on the bound VMX CPU and retains the aligned EPT.
    let ept =
        unsafe { EptPointer::for_current_cpu(root, false) }.map_err(|_| SetupError::Control)?;
    write!(VmcsControl64::EPTP, ept.bits());
    Ok(())
}

/// # Safety
/// The current CPU must implement the requested MSR at CPL0.
unsafe fn read_msr(index: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: each call uses a platform-validated VMX capability or PAT MSR.
    unsafe {
        core::arch::asm!("rdmsr", in("ecx") index, out("eax") lo, out("edx") hi,
                             options(nomem, nostack, preserves_flags))
    };
    (u64::from(hi) << 32) | u64::from(lo)
}
