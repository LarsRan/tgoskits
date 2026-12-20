//! The experimental Intel KVM userspace path for bounded guest programs.

mod cpuid;
mod irqchip;
mod lapic;
mod msr;
mod pit;
mod vmx;

use alloc::{
    borrow::Cow,
    boxed::Box,
    sync::{Arc, Weak},
    vec,
    vec::Vec,
};
use core::sync::atomic::{AtomicU8, Ordering};

use ax_alloc::GlobalPage;
use ax_hal::{
    mem::{PAGE_SIZE_4K, VirtAddr, virt_to_phys},
    paging::MappingFlags,
};
use axfs_ng_vfs::{VfsError, VfsResult};
use axpoll::{IoEvents, Pollable};
use bytemuck::{Pod, Zeroable};
use linux_raw_sys::general::O_RDWR;

use self::{cpuid::Cpuid, irqchip::IrqChip, lapic::Lapic, msr::Msrs, pit::Pit};
use crate::{
    Errno, StarryResult,
    device::{DeviceDriver, DeviceOpenAction},
    file::{FileLike, add_file_like},
    mm::{
        AddressSpaceId, SharedMapping, VmMutPtr, VmPtr, prepare_user_read, prepare_user_write, vm_load, vm_write_slice,
    },
    sync::Mutex,
    task::{ProcessData, UserTaskRef},
};

// Linux v6.12 UAPI, include/uapi/linux/kvm.h and arch/x86/include/uapi/asm/kvm.h.
const GET_API_VERSION: u32 = 0xae00;
const CREATE_VM: u32 = 0xae01;
const CHECK_EXTENSION: u32 = 0xae03;
const GET_VCPU_MMAP_SIZE: u32 = 0xae04;
const GET_SUPPORTED_CPUID: u32 = 0xc008_ae05;
const CREATE_VCPU: u32 = 0xae41;
const SET_USER_MEMORY_REGION: u32 = 0x4020_ae46;
const SET_TSS_ADDR: u32 = 0xae47;
const CREATE_IRQCHIP: u32 = 0xae60;
const IRQ_LINE: u32 = 0x4008_ae61;
const SET_GSI_ROUTING: u32 = 0x4008_ae6a;
const CREATE_PIT2: u32 = 0x4040_ae77;
const RUN: u32 = 0xae80;
const GET_REGS: u32 = 0x8090_ae81;
const SET_REGS: u32 = 0x4090_ae82;
const GET_SREGS: u32 = 0x8138_ae83;
const SET_SREGS: u32 = 0x4138_ae84;
const GET_MSRS: u32 = 0xc008_ae88;
const SET_MSRS: u32 = 0x4008_ae89;
const GET_FPU: u32 = 0x81a0_ae8c;
const SET_FPU: u32 = 0x41a0_ae8d;
const GET_LAPIC: u32 = 0x8400_ae8e;
const SET_LAPIC: u32 = 0x4400_ae8f;
const SET_CPUID2: u32 = 0x4008_ae90;
const FLAG_IF: u64 = 1 << 9;
const BOUNDED_GUEST_FLAGS: u64 = 0xed7;
const RUN_DATA: usize = 256;
const MAX_RAM_BYTES: usize = 512 * 1024 * 1024;
const CAP_HLT: usize = 1;
const CAP_SET_TSS_ADDR: usize = 4;
const CAP_EXT_CPUID: usize = 7;
const TSS_REGION_SIZE: usize = 3 * PAGE_SIZE_4K;
const TSS_ADDRESS_LIMIT: usize = (1 << 32) - TSS_REGION_SIZE;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MemoryRegion {
    slot: u32,
    flags: u32,
    guest_phys_addr: u64,
    memory_size: u64,
    userspace_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IrqLine {
    gsi: u32,
    level: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Registers {
    general: [u64; 16],
    rip: u64,
    rflags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct FpuState {
    fpr: [[u8; 16]; 8],
    fcw: u16,
    fsw: u16,
    ftwx: u8,
    pad1: u8,
    last_opcode: u16,
    last_ip: u64,
    last_dp: u64,
    xmm: [[u8; 16]; 16],
    mxcsr: u32,
    pad2: u32,
}

impl FpuState {
    fn reset() -> Self {
        Self {
            fcw: 0x37f,
            ..Self::zeroed()
        }
    }
}

fn sregs(selectors: Option<[u16; 6]>, protected32: bool) -> [u64; 39] {
    let mut regs = [0; 39];
    // Segment base, limit+selector+type+present, then remaining flags.
    for i in 0..8 {
        let kind = match i {
            0 => 11,
            6 => 11,
            7 => 2,
            _ => 3,
        };
        regs[i * 3 + 1] = 0xffff | (kind << 48) | (1 << 56);
        if i < 6 {
            regs[i * 3 + 2] = 1 << 16; // S bit in kvm_segment.
        }
    }
    if let Some(selectors) = selectors {
        for (index, selector) in selectors.into_iter().enumerate() {
            regs[index * 3 + 1] |= u64::from(selector) << 32;
            if protected32 {
                regs[index * 3 + 1] |= u64::from(u32::MAX);
                regs[index * 3 + 2] |= (1 << 8) | (1 << 32); // D/B and G.
            } else {
                regs[index * 3] = u64::from(selector) << 4;
            }
        }
    } else {
        regs[0] = 0xffff_0000;
        regs[1] |= 0xf000 << 32;
    }
    regs[25] = 0xffff; // GDTR limit
    regs[27] = 0xffff; // IDTR limit
    regs[28] = 0x6000_0010 | u64::from(protected32); // CR0 reset bits and PE.
    regs
}

struct Vm {
    owner: Weak<ProcessData>,
    state: Mutex<VmState>,
}

#[derive(Clone, Copy)]
struct RamSlot {
    address_space: AddressSpaceId,
    userspace_addr: usize,
    size: usize,
}

struct VmState {
    ram: Option<RamSlot>,
    has_vcpu: bool,
    tss_address: Option<usize>,
    irqchip: Option<Arc<IrqChip>>,
    pit: Option<Arc<Pit>>,
}

struct CpuState {
    regs: Registers,
    pending_io_read: bool,
    selectors: Option<[u16; 6]>,
    protected32: bool,
    gdtr: (usize, u16),
    lapic: Option<Lapic>,
    cpuid: Cpuid,
    msrs: Msrs,
}

struct Cpu {
    vm: Arc<Vm>,
    state: Mutex<CpuState>,
    run_page: Arc<GlobalPage>,
}

enum Endpoint {
    System,
    Vm(Arc<Vm>),
    Vcpu(Box<Cpu>),
}

pub(super) struct Kvm;

impl DeviceDriver for Kvm {
    fn read_at(&self, _: &mut [u8], _: u64) -> VfsResult<usize> {
        Err(VfsError::InvalidInput)
    }

    fn write_at(&self, _: &[u8], _: u64) -> VfsResult<usize> {
        Err(VfsError::InvalidInput)
    }

    fn open_file(
        &self,
        current: &UserTaskRef,
        _: ax_fs_ng::File,
        _: u32,
    ) -> StarryResult<DeviceOpenAction> {
        let thread = current.as_thread();
        if !thread.cred().has_cap_sys_admin()
            || !thread.proc_data.namespace_snapshot().in_initial_user_ns()
        {
            return Err(Errno::EPERM.into());
        }
        if !vmx::available() {
            return Err(Errno::ENODEV.into());
        }
        Ok(DeviceOpenAction::Session(Arc::new(Endpoint::System)))
    }
}

impl Vm {
    fn check_owner(&self, current: &UserTaskRef) -> StarryResult {
        if self
            .owner
            .ptr_eq(&Arc::downgrade(&current.as_thread().proc_data))
        {
            Ok(())
        } else {
            Err(Errno::EIO.into())
        }
    }

    fn create_irqchip(&self) -> StarryResult<usize> {
        let mut state = self.state.lock();
        if state.irqchip.is_some() || state.has_vcpu {
            return Err(Errno::EEXIST.into());
        }
        state.irqchip = Some(Arc::new(IrqChip::new()));
        Ok(0)
    }

    fn set_irq_line(&self, current: &UserTaskRef, arg: usize) -> StarryResult<usize> {
        let line = (arg as *const IrqLine).vm_read(current)?;
        if line.level > 1 {
            return Err(Errno::EINVAL.into());
        }
        let irqchip = self.state.lock().irqchip.clone().ok_or(Errno::ENXIO)?;
        irqchip.set_line(line.gsi as usize, line.level == 1)?;
        Ok(0)
    }

    fn set_gsi_routing(&self, current: &UserTaskRef, arg: usize) -> StarryResult<usize> {
        let [count, flags] = (arg as *const [u32; 2]).vm_read(current)?;
        if flags != 0 || count as usize > irqchip::MAX_ROUTES {
            return Err(Errno::EINVAL.into());
        }
        let irqchip = self.state.lock().irqchip.clone().ok_or(Errno::ENXIO)?;
        let entries_addr = arg.checked_add(8).ok_or(Errno::EFAULT)?;
        let entries = if count == 0 {
            Vec::new()
        } else {
            vm_load(current, entries_addr as *const irqchip::RouteEntry, count as usize)?
        };
        irqchip.set_routes(&entries)?;
        Ok(0)
    }

    fn create_pit(&self, current: &UserTaskRef, arg: usize) -> StarryResult<usize> {
        let config = vm_load(current, arg as *const u32, 16)?;
        if config.iter().any(|&value| value != 0) {
            return Err(Errno::EINVAL.into());
        }
        let mut state = self.state.lock();
        if state.pit.is_some() {
            return Err(Errno::EEXIST.into());
        }
        let irqchip = state.irqchip.as_ref().ok_or(Errno::ENXIO)?;
        let pit = Pit::new(irqchip);
        state.pit = Some(Arc::new(pit));
        Ok(0)
    }

    fn set_tss_address(&self, address: usize) -> StarryResult<usize> {
        if !address.is_multiple_of(PAGE_SIZE_4K) || address > TSS_ADDRESS_LIMIT {
            return Err(Errno::EINVAL.into());
        }
        let mut state = self.state.lock();
        // Slot zero starts at GPA zero.
        if state.ram.is_some_and(|slot| address < slot.size) {
            return Err(Errno::EINVAL.into());
        }
        // With unrestricted guest mode the processor retains the guest TR in
        // VMCS. Keep the three-page ABI reservation out of guest RAM.
        state.tss_address = Some(address);
        Ok(0)
    }

    fn memory_region(&self, current: &UserTaskRef, arg: usize) -> StarryResult<usize> {
        let region = (arg as *const MemoryRegion).vm_read(current)?;
        if region.slot != 0 || region.flags != 0 || region.guest_phys_addr != 0 {
            return Err(Errno::EINVAL.into());
        }
        let size = region.memory_size as usize;
        if size == 0 {
            self.state.lock().ram = None;
            return Ok(0);
        }
        let userspace_addr = region.userspace_addr as usize;
        if size > MAX_RAM_BYTES
            || !size.is_multiple_of(PAGE_SIZE_4K)
            || !userspace_addr.is_multiple_of(PAGE_SIZE_4K)
            || userspace_addr.checked_add(size).is_none()
        {
            return Err(Errno::EINVAL.into());
        }
        let pin = current
            .as_thread()
            .proc_data
            .pin_aspace()
            .map_err(|_| Errno::EFAULT)?;
        if !pin.lock().can_access_range(
            VirtAddr::from(userspace_addr),
            size,
            MappingFlags::USER | MappingFlags::READ | MappingFlags::WRITE,
        ) {
            return Err(Errno::EFAULT.into());
        }
        let slot = RamSlot {
            address_space: pin.id(),
            userspace_addr,
            size,
        };
        let mut state = self.state.lock();
        if state.tss_address.is_some_and(|address| address < slot.size)
            || state.ram.is_some_and(|previous| {
                previous.size != slot.size || previous.userspace_addr != slot.userspace_addr
            })
        {
            return Err(Errno::EINVAL.into());
        }
        state.ram = Some(slot);
        Ok(0)
    }

    fn create_cpu(vm: &Arc<Self>, id: usize) -> StarryResult<usize> {
        if id != 0 {
            return Err(Errno::EINVAL.into());
        }
        let mut state = vm.state.lock();
        if state.has_vcpu {
            return Err(Errno::EEXIST.into());
        }
        let fd = add_file_like(
            Arc::new(Endpoint::Vcpu(Box::new(Cpu {
                vm: vm.clone(),
                state: Mutex::new(CpuState {
                    regs: Registers {
                        general: [0; 16],
                        rip: 0xfff0,
                        rflags: 2,
                    },
                    pending_io_read: false,
                    selectors: None,
                    protected32: false,
                    gdtr: (0, u16::MAX),
                    cpuid: Cpuid::new(),
                    msrs: Msrs::new(),
                    lapic: state.irqchip.as_ref().map(Lapic::new).transpose()?,
                }),
                run_page: Arc::new(GlobalPage::alloc_zero()?),
            }))),
            true,
        )?;
        state.has_vcpu = true;
        Ok(fd as usize)
    }
}

impl Cpu {
    fn read_run_byte(&self, offset: usize) -> u8 {
        // SAFETY: callers use initialized offsets within kvm_run, which may
        // also be written by userspace.
        unsafe {
            AtomicU8::from_ptr(self.run_page.as_ptr().add(offset).cast_mut())
                .load(Ordering::Relaxed)
        }
    }

    fn run(&self, current: &UserTaskRef) -> StarryResult<usize> {
        let mut state = self.state.lock();
        // Complete pending userspace I/O before processing immediate_exit.
        if core::mem::take(&mut state.pending_io_read) {
            state.regs.general[0] =
                (state.regs.general[0] & !0xff) | u64::from(self.read_run_byte(RUN_DATA));
        }
        for _ in 0..16 {
            if self.read_run_byte(1) != 0 {
                return Err(Errno::EINTR.into());
            }
            if self.run_region(current, &mut state)? {
                return Ok(0);
            }
        }
        warn!("KVM real-mode far transfer budget exhausted");
        Err(Errno::EOPNOTSUPP.into())
    }

    // Returns true after publishing a userspace-visible KVM exit.
    fn run_region(&self, current: &UserTaskRef, state: &mut CpuState) -> StarryResult<bool> {
        let (ram, irqchip, pit) = {
            let vm = self.vm.state.lock();
            (
                vm.ram.ok_or(Errno::EINVAL)?,
                vm.irqchip.clone(),
                vm.pit.clone(),
            )
        };
        let selectors = state.selectors.ok_or(Errno::EOPNOTSUPP)?;
        let (instruction, cs_limit) = if state.protected32 {
            (state.regs.rip as usize, u32::MAX as usize)
        } else {
            let rip = usize::from(u16::try_from(state.regs.rip).map_err(|_| Errno::EOPNOTSUPP)?);
            let base = usize::from(selectors[0]) << 4;
            (base + rip, base + usize::from(u16::MAX))
        };
        // The prototype's EPT contains one leaf table starting at GPA zero.
        if instruction >= ram.size || instruction >= 512 * PAGE_SIZE_4K {
            return Err(Errno::EOPNOTSUPP.into());
        }
        let pin = current
            .as_thread()
            .proc_data
            .pin_aspace()
            .map_err(|_| Errno::EFAULT)?;
        if pin.id() != ram.address_space {
            return Err(Errno::EIO.into());
        }
        if !state.protected32 && state.regs.rflags & FLAG_IF != 0
            && let Some(chip) = &irqchip
            && chip.deliver_pic_interrupt(|vector| inject_real_mode_irq(current, state, ram, vector))?
        {
            return Ok(false);
        }
        // lkvm registers RAM before it fills it. Copy and validate the code
        // page on RUN, then use only the immutable kernel copy for VMX entry.
        let gpa = instruction & !(PAGE_SIZE_4K - 1);
        let bytes = vm_load(
            current,
            (ram.userspace_addr + gpa) as *const u8,
            PAGE_SIZE_4K,
        )?;
        let mut page = GlobalPage::alloc()?;
        page.as_slice_mut().copy_from_slice(&bytes);
        let start = instruction - gpa;
        let end = (cs_limit + 1 - gpa).min(PAGE_SIZE_4K);
        let code = &bytes[start..end];
        let plan = if state.protected32 {
            validate_protected32_code(code)?;
            RealModePlan::default()
        } else if code.starts_with(&[0x0f, 0x01, 0x16]) {
            validate_protected32_transition(&bytes, start, end, gpa, selectors[1])?;
            RealModePlan::default()
        } else {
            validate_real_mode_code(code, instruction, selectors, &state.regs)?
        };
        // RETF reads its target from mutable VMM RAM. Trap at that instruction
        // instead of executing an arbitrary target under the current EPT.
        for &(offset, _) in &plan.far_returns {
            page.as_slice_mut()[start + offset] = 0xf4;
        }
        let mut data = Vec::with_capacity(plan.pages.len());
        for access in plan.pages {
            if (access.gpa == gpa && !access.required_write)
                || (access.gpa >= ram.size && !access.required)
            {
                // The code snapshot remains read-only even if its page falls
                // inside a runtime stack window.
                continue;
            }
            if access.gpa == gpa || access.gpa >= ram.size {
                return Err(Errno::EOPNOTSUPP.into());
            }
            let address = ram.userspace_addr + access.gpa;
            if access.writable {
                prepare_user_write(current, address, PAGE_SIZE_4K)?;
            } else {
                prepare_user_read(current, address, PAGE_SIZE_4K)?;
            }
            data.push(vmx::RamPage {
                address: VirtAddr::from(address),
                gpa: access.gpa,
                writable: access.writable,
            });
        }
        let exit = loop {
            let exit = vmx::run(
                &page,
                gpa,
                &state.regs,
                vmx::Segments {
                    selectors: state.selectors.expect("selectors validated"),
                    protected32: state.protected32,
                    gdtr: state.gdtr,
                },
                &pin,
                &data,
            )?;
            state.regs = exit.regs;
            state.selectors = Some(exit.segments.selectors);
            state.protected32 = exit.segments.protected32;
            state.gdtr = exit.segments.gdtr;
            let (port, input) = match exit.kind {
                vmx::ExitKind::Io { port, input } => (port, input),
                vmx::ExitKind::Cpuid => {
                    let result = state.cpuid.result(exit.regs.general[0] as u32);
                    state.regs.general[..4].copy_from_slice(&result);
                    continue;
                }
                vmx::ExitKind::ReadMsr => {
                    let value = state.msrs.read(exit.regs.general[2] as u32).ok_or(Errno::EOPNOTSUPP)?;
                    state.regs.general[0] = value & u64::from(u32::MAX);
                    state.regs.general[3] = value >> 32;
                    continue;
                }
                vmx::ExitKind::HostInterrupt => {
                    if self.read_run_byte(1) != 0 {
                        return Err(Errno::EINTR.into());
                    }
                    continue;
                }
                vmx::ExitKind::Halt => {
                    let cs_base = usize::from(exit.segments.selectors[0]) << 4;
                    let from = cs_base + exit.regs.rip as usize - 1;
                    if let Some((_, restore_flags)) = plan.far_returns.iter().find(|(offset, _)| {
                        from.checked_sub(instruction) == Some(*offset)
                    }) {
                        complete_far_return(current, state, ram, *restore_flags)?;
                        return Ok(false);
                    }
                    break exit;
                }
            };
            let read = if let Some(chip) = irqchip.as_ref().filter(|_| IrqChip::contains_port(port))
            {
                if input {
                    Some(chip.read_port(port)?)
                } else {
                    chip.write_port(port, exit.regs.general[0] as u8)?;
                    None
                }
            } else if let Some(pit) = pit.as_ref().filter(|_| Pit::contains_port(port)) {
                if input {
                    Some(pit.read_port(port)?)
                } else {
                    pit.write_port(port, exit.regs.general[0] as u8)?;
                    None
                }
            } else {
                break exit;
            };
            if let Some(data) = read {
                state.regs.general[0] = (exit.regs.general[0] & !0xff) | u64::from(data);
            }
        };
        // Only this vCPU's lock permits kernel writes. The page is initialized
        // for its lifetime and may have userspace aliases, so access it through
        // atomic bytes, never a Rust mutable slice.
        let run = self.run_page.as_ptr();
        let write = |offset: usize, bytes: &[u8]| {
            for (index, byte) in bytes.iter().enumerate() {
                // SAFETY: all offsets are within the allocated kvm_run page.
                unsafe {
                    AtomicU8::from_ptr(run.add(offset + index).cast_mut())
                        .store(*byte, Ordering::Relaxed);
                }
            }
        };
        let reason = if let vmx::ExitKind::Io { port, input } = exit.kind {
            state.pending_io_read = input;
            write(32, &[u8::from(!input), 1]);
            write(34, &port.to_le_bytes());
            write(36, &1u32.to_le_bytes());
            write(40, &(RUN_DATA as u64).to_le_bytes());
            write(RUN_DATA, &[if input { 0 } else { exit.regs.general[0] as u8 }]);
            2u32 // KVM_EXIT_IO
        } else {
            5u32 // KVM_EXIT_HLT
        };
        write(8, &reason.to_le_bytes());
        Ok(true)
    }
}

// Inject a maskable real-mode IRQ at a KVM_RUN boundary. The next region
// still validates its instruction stream before entering the processor.
fn inject_real_mode_irq(
    current: &UserTaskRef,
    state: &mut CpuState,
    ram: RamSlot,
    vector: u8,
) -> StarryResult {
    let selectors = state.selectors.as_mut().ok_or(Errno::EIO)?;
    let [ip, cs] = ((ram.userspace_addr + usize::from(vector) * 4) as *const [u16; 2])
        .vm_read(current)?;
    let sp = state.regs.general[6] as u16;
    let new_sp = sp.checked_sub(6).ok_or(Errno::EOPNOTSUPP)?;
    let gpa = (usize::from(selectors[5]) << 4) + usize::from(new_sp);
    if gpa + 6 > ram.size {
        return Err(Errno::EFAULT.into());
    }
    let frame = [
        state.regs.rip as u16,
        selectors[0],
        state.regs.rflags as u16,
    ];
    let address = ram.userspace_addr + gpa;
    prepare_user_write(current, address, 6)?;
    vm_write_slice(current, address as *mut u8, bytemuck::cast_slice(&frame))?;
    state.regs.rip = u64::from(ip);
    selectors[0] = cs;
    state.regs.rflags &= !FLAG_IF;
    state.regs.general[6] =
        (state.regs.general[6] & !u64::from(u16::MAX)) | u64::from(new_sp);
    Ok(())
}

fn complete_far_return(
    current: &UserTaskRef,
    state: &mut CpuState,
    ram: RamSlot,
    restore_flags: bool,
) -> StarryResult {
    let selectors = state.selectors.as_mut().ok_or(Errno::EIO)?;
    let sp = state.regs.general[6] as u16;
    let ss_base = usize::from(selectors[5]) << 4;
    let read_word = |offset: u16| -> StarryResult<u16> {
        let gpa = ss_base + usize::from(offset);
        if offset == u16::MAX || gpa + 2 > ram.size {
            return Err(Errno::EFAULT.into());
        }
        let bytes = ((ram.userspace_addr + gpa) as *const [u8; 2]).vm_read(current)?;
        Ok(u16::from_le_bytes(bytes))
    };
    let ip = read_word(sp)?;
    let cs = read_word(sp.wrapping_add(2))?;
    if restore_flags {
        let flags = u64::from(read_word(sp.wrapping_add(4))?);
        if flags & !BOUNDED_GUEST_FLAGS != 0 || flags & 2 == 0 {
            return Err(Errno::EOPNOTSUPP.into());
        }
        state.regs.rflags = flags;
    }
    let frame_size = if restore_flags { 6 } else { 4 };
    state.regs.rip = u64::from(ip);
    selectors[0] = cs;
    state.regs.general[6] =
        (state.regs.general[6] & !u64::from(u16::MAX)) | u64::from(sp.wrapping_add(frame_size));
    Ok(())
}

// The transition runs in hardware on the immutable instruction page. Before
// enabling it, validate the CR0 operation, both descriptors, and the bounded
// code at the far target. The descriptor accessed bits must already be set.
fn validate_protected32_transition(
    page: &[u8],
    start: usize,
    end: usize,
    gpa: usize,
    ds: u16,
) -> StarryResult {
    let code = &page[start..end];
    let [
        0x0f, 0x01, 0x16, gdtr_lo, gdtr_hi, // LGDT m16&24
        0x0f, 0x20, 0xc0,                  // MOV EAX, CR0
        0x66, 0x83, 0xc8, 0x01,            // OR EAX, 1
        0x0f, 0x22, 0xc0,                  // MOV CR0, EAX
        0xea, ip_lo, ip_hi, 0x08, 0x00,    // LJMP 8:offset
        ..
    ] = code else {
        return Err(Errno::EOPNOTSUPP.into());
    };
    let gdtr_offset = u16::from_le_bytes([*gdtr_lo, *gdtr_hi]);
    if gdtr_offset > u16::MAX - 5 {
        return Err(Errno::EOPNOTSUPP.into());
    }
    let gdtr = (usize::from(ds) << 4) + usize::from(gdtr_offset);
    let gdtr = gdtr.checked_sub(gpa).ok_or(Errno::EOPNOTSUPP)?;
    let Some([23, 0, base_lo, base_mid, base_hi, _]) = page.get(gdtr..gdtr + 6) else {
        return Err(Errno::EOPNOTSUPP.into());
    };
    let gdt_base = u32::from_le_bytes([*base_lo, *base_mid, *base_hi, 0]) as usize;
    let gdt = gdt_base.checked_sub(gpa).ok_or(Errno::EOPNOTSUPP)?;
    let flat_gdt = [0u64, 0x00cf_9b00_0000_ffff, 0x00cf_9300_0000_ffff];
    if page.get(gdt..gdt + 24) != Some(bytemuck::cast_slice(&flat_gdt)) {
        return Err(Errno::EOPNOTSUPP.into());
    }

    let target = usize::from(u16::from_le_bytes([*ip_lo, *ip_hi]));
    let offset = target.checked_sub(gpa).ok_or(Errno::EOPNOTSUPP)?;
    let Some([
        0x66, 0xb8, 0x10, 0x00,             // MOV AX, 16
        0x8e, 0xd8, 0x8e, 0xc0,             // MOV DS/ES, AX
        0x8e, 0xe0, 0x8e, 0xe8, 0x8e, 0xd0, // MOV FS/GS/SS, AX
        rest @ ..
    ]) = page.get(offset..) else {
        return Err(Errno::EOPNOTSUPP.into());
    };
    validate_protected32_code(rest)
}

// In flat protected mode the default operand size is 32 bits. Keep a
// separate decoder so the bounded real-mode memory rules cannot be applied
// to an instruction with different address or operand sizes.
fn validate_protected32_code(mut code: &[u8]) -> StarryResult {
    for _ in 0..32 {
        code = match code {
            [0xf4, ..] => return Ok(()),
            [0xb0 | 0xe4 | 0xe6, _, rest @ ..] => rest,
            [0xb8..=0xbf, _, _, _, _, rest @ ..] => rest,
            [0xec | 0xee, rest @ ..] => rest,
            _ => break,
        };
    }
    Err(Errno::EOPNOTSUPP.into())
}

struct DataPage {
    gpa: usize,
    writable: bool,
    required: bool,
    required_write: bool,
}

#[derive(Default)]
struct RealModePlan {
    pages: Vec<DataPage>,
    far_returns: Vec<(usize, bool)>,
}

// Validate the bounded program and collect the pages it can address.
// Track register values only where needed to calculate stack addresses.
// Any instruction that makes such a value unknown must invalidate it.
fn validate_real_mode_code(
    mut code: &[u8],
    first_gpa: usize,
    selectors: [u16; 6],
    regs: &Registers,
) -> StarryResult<RealModePlan> {
    let first_end = first_gpa + code.len();
    let reject = |code: &[u8], reason| {
        warn!(
            "KVM real-mode validation rejected GPA {:#x} ({:02x?}): {reason}",
            first_end - code.len(),
            &code[..code.len().min(4)]
        );
        Errno::EOPNOTSUPP
    };
    let ds = selectors[1];
    let mut ss = selectors[5];
    let mut sp = Some(regs.general[6] as u16);
    // KVM's register order differs from x86 ModR/M encoding.
    let mut known = [0, 2, 3, 1, 6, 7, 4, 5].map(|index| Some(regs.general[index] as u16));
    let mut plan = RealModePlan::default();
    let mut operands = Vec::new();
    let mut path_steps = 0;
    let mut data_reads = Vec::new();
    let code_len = code.len();
    let mut branch_targets = Vec::new();
    let mut use_page = |address, writable, required| {
        let gpa = address & !(PAGE_SIZE_4K - 1);
        if !writable {
            data_reads.push(if required {
                address..address + 1
            } else {
                gpa..gpa + PAGE_SIZE_4K
            });
        }
        if let Some(page) = plan.pages.iter_mut().find(|page| page.gpa == gpa) {
            page.writable |= writable;
            page.required |= required;
            page.required_write |= required && writable;
        } else {
            plan.pages.push(DataPage { gpa, writable, required, required_write: required && writable });
        }
    };
    // Count all visited instructions, including both outcomes of every
    // conditional jump. Every accepted path must end in HLT.
    for _ in 0..512 {
        path_steps += 1;
        if path_steps > 64 {
            return Err(reject(code, "single-path instruction budget exhausted").into());
        }
        known[4] = sp;
        let start = code_len - code.len();
        let instruction = code;
        code = match code {
            [terminal @ (0xf4 | 0xcb | 0xcf), ..] => {
                if *terminal != 0xf4 {
                    plan.far_returns.push((start, *terminal == 0xcf));
                }
                let Some((target, target_ss, target_sp, target_known, target_steps)) = branch_targets.pop() else {
                    for (offset, _) in &plan.far_returns {
                        if data_reads.iter().any(|range| range.contains(&(first_gpa + offset))) {
                            return Err(reject(code, "far return overlaps data read by the guest").into());
                        }
                        if operands.iter().any(|range: &core::ops::Range<usize>| range.contains(offset)) {
                            return Err(reject(code, "far return overlaps an instruction operand").into());
                        }
                    }
                    return Ok(plan);
                };
                ss = target_ss;
                sp = target_sp;
                known = target_known;
                path_steps = target_steps;
                target
            }
            [0x0f, 0xa2, rest @ ..] => {
                known[..4].fill(None);
                rest
            }
            [0x0f, 0x32, rest @ ..] => {
                known[0] = None;
                known[2] = None;
                rest
            }
            [0xe4, _, rest @ ..] | [0xec, rest @ ..] | [0xdf, 0xe0, rest @ ..] => {
                known[0] = None;
                rest
            }
            [0xb0, low, rest @ ..] => {
                known[0] = known[0].map(|ax| (ax & 0xff00) | u16::from(*low));
                rest
            }
            [0xe6, _, rest @ ..] | [0xee | 0xf8 | 0xf9 | 0xfa | 0xfb | 0xfc | 0xfd, rest @ ..] => rest,
            [0xbc, low, high, rest @ ..] => {
                sp = Some(u16::from_le_bytes([*low, *high]));
                rest
            }
            [op @ 0xb8..=0xbf, low, high, rest @ ..] => {
                known[usize::from(op - 0xb8)] = Some(u16::from_le_bytes([*low, *high]));
                rest
            }
            [0x39 | 0x3b, 0xc0..=0xff, rest @ ..] => rest,
            [0x89, mod_rm @ 0xc0..=0xff, rest @ ..] => {
                let dest = usize::from(mod_rm & 7);
                let value = known[usize::from((mod_rm >> 3) & 7)];
                if dest == 4 {
                    sp = value;
                } else {
                    known[dest] = value;
                }
                rest
            }
            [0x31, mod_rm @ 0xc0..=0xff, rest @ ..]
            | [0x81, mod_rm @ 0xc0..=0xff, _, _, rest @ ..]
            | [0x83, mod_rm @ 0xc0..=0xff, _, rest @ ..] if mod_rm & 7 != 4 => {
                known[usize::from(mod_rm & 7)] = None;
                rest
            }
            // MOV from SS or DS into a register other than SP.
            [0x8c, mod_rm @ (0xd0..=0xd3 | 0xd5..=0xd7 | 0xd8..=0xdb | 0xdd..=0xdf), rest @ ..] => {
                let segment = if mod_rm & 8 == 0 { ss } else { ds };
                known[usize::from(mod_rm & 7)] = Some(segment);
                rest
            }
            [0x8e, 0xc0..=0xc7, rest @ ..] => rest, // MOV ES, r16
            [0x8e, mod_rm @ 0xd0..=0xd7, rest @ ..] => {
                ss = known[usize::from(mod_rm & 7)].ok_or_else(|| reject(code, "stack segment depends on runtime data"))?;
                rest
            }
            [0x66, 0x0f, 0xb7, mod_rm @ 0xe0..=0xe7, rest @ ..] => {
                sp = known[usize::from(mod_rm & 7)];
                rest
            }
            [0xf6, 0x06, low, high, _, rest @ ..] => {
                use_page((usize::from(ds) << 4) + usize::from(u16::from_le_bytes([*low, *high])), false, true);
                rest
            }
            [0x8b, mod_rm, low, high, rest @ ..]
                if mod_rm & 0xc7 == 0x06 && mod_rm & 0x38 != 0x20 =>
            {
                let offset = u16::from_le_bytes([*low, *high]);
                if offset == u16::MAX {
                    return Err(Errno::EOPNOTSUPP.into());
                }
                use_page((usize::from(ds) << 4) + usize::from(offset), false, true);
                use_page((usize::from(ds) << 4) + usize::from(offset) + 1, false, true);
                known[usize::from((mod_rm >> 3) & 7)] = None;
                rest
            }
            [0xc6, 0x06, low, high, _, rest @ ..] => {
                use_page((usize::from(ds) << 4) + usize::from(u16::from_le_bytes([*low, *high])), true, true);
                rest
            }
            [0x1e | 0x50..=0x57, rest @ ..] | [0x68, _, _, rest @ ..] => {
                sp = sp.map(|sp| sp.wrapping_sub(2));
                if let Some(offset) = sp {
                    if offset == u16::MAX {
                        return Err(reject(code, "stack word crosses its segment limit").into());
                    }
                    let address = (usize::from(ss) << 4) + usize::from(offset);
                    use_page(address, true, true);
                    use_page(address + 1, true, true);
                } else {
                    let base = usize::from(ss) << 4;
                    let first = base & !(PAGE_SIZE_4K - 1);
                    for address in (first..=base + usize::from(u16::MAX)).step_by(PAGE_SIZE_4K) {
                        use_page(address, true, false);
                    }
                }
                rest
            }
            [op @ (0x58..=0x5b | 0x5d..=0x5f), rest @ ..] => {
                if let Some(offset) = sp {
                    if offset == u16::MAX {
                        return Err(reject(code, "stack word crosses its segment limit").into());
                    }
                    let address = (usize::from(ss) << 4) + usize::from(offset);
                    use_page(address, false, true);
                    use_page(address + 1, false, true);
                } else {
                    let base = usize::from(ss) << 4;
                    let first = base & !(PAGE_SIZE_4K - 1);
                    for address in (first..=base + usize::from(u16::MAX)).step_by(PAGE_SIZE_4K) {
                        use_page(address, false, false);
                    }
                }
                known[usize::from(op & 7)] = None;
                sp = sp.map(|sp| sp.wrapping_add(2));
                rest
            }
            // A positive short jump remains inside the verified CS range.
            [0x70..=0x7f, displacement @ 0..=127, rest @ ..] => {
                let target = rest.get(usize::from(*displacement)..).ok_or(Errno::EOPNOTSUPP)?;
                branch_targets.push((target, ss, sp, known, path_steps));
                rest
            }
            [0xeb, displacement @ 0..=127, rest @ ..] => {
                rest.get(usize::from(*displacement)..).ok_or(Errno::EOPNOTSUPP)?
            }
            _ => return Err(reject(code, "unsupported instruction").into()),
        };
        let width = match instruction[0] {
            0xf4 | 0xcb | 0xcf => 1,
            0xeb => 2,
            _ => instruction.len() - code.len(),
        };
        if width > 1 {
            operands.push(start + 1..start + width);
        }
    }
    Err(reject(code, "instruction budget exhausted").into())
}

impl Pollable for Endpoint {
    unsafe fn register_shared(&self, _: &mut dyn axpoll::SharedRegistrationSink, _: IoEvents) {}
    fn poll(&self) -> IoEvents {
        IoEvents::empty()
    }
}

impl FileLike for Endpoint {
    fn path(&self) -> Cow<'_, str> {
        match self {
            Self::System => "/dev/kvm".into(),
            Self::Vm(_) => "anon_inode:kvm-vm".into(),
            Self::Vcpu(_) => "anon_inode:kvm-vcpu".into(),
        }
    }

    fn validate_write_access(&self) -> StarryResult {
        Err(Errno::EINVAL.into())
    }

    fn supports_epoll(&self) -> bool {
        false
    }

    fn open_flags(&self) -> u32 {
        O_RDWR
    }

    fn shared_mapping(&self, offset: u64, length: u64) -> StarryResult<Option<SharedMapping>> {
        let Self::Vcpu(cpu) = self else {
            return Ok(None);
        };
        if offset != 0 || length != PAGE_SIZE_4K as u64 {
            return Err(Errno::EINVAL.into());
        }
        let page = cpu.run_page.clone();
        Ok(Some(SharedMapping::pages(
            vec![page.start_paddr(virt_to_phys)],
            Some(page),
        )))
    }

    fn ioctl(&self, current: &UserTaskRef, cmd: u32, arg: usize) -> StarryResult<usize> {
        match self {
            Self::System => match cmd {
                GET_API_VERSION => Ok(12),
                GET_VCPU_MMAP_SIZE => Ok(PAGE_SIZE_4K),
                CHECK_EXTENSION => Ok(usize::from(matches!(
                    arg,
                    CAP_HLT | CAP_SET_TSS_ADDR | CAP_EXT_CPUID
                ))),
                GET_SUPPORTED_CPUID => Cpuid::get_supported(current, arg),
                CREATE_VM if arg == 0 => Ok(add_file_like(
                    Arc::new(Self::Vm(Arc::new(Vm {
                        owner: Arc::downgrade(&current.as_thread().proc_data),
                        state: Mutex::new(VmState {
                            ram: None,
                            has_vcpu: false,
                            tss_address: None,
                            irqchip: None,
                            pit: None,
                        }),
                    }))),
                    true,
                )? as usize),
                CREATE_VM => Err(Errno::EINVAL.into()),
                _ => Err(Errno::ENOTTY.into()),
            },
            Self::Vm(vm) => {
                vm.check_owner(current)?;
                match cmd {
                    CREATE_IRQCHIP => vm.create_irqchip(),
                    IRQ_LINE => vm.set_irq_line(current, arg),
                    SET_GSI_ROUTING => vm.set_gsi_routing(current, arg),
                    CREATE_PIT2 => vm.create_pit(current, arg),
                    SET_TSS_ADDR => vm.set_tss_address(arg),
                    SET_USER_MEMORY_REGION => vm.memory_region(current, arg),
                    CREATE_VCPU => Vm::create_cpu(vm, arg),
                    _ => Err(Errno::ENOTTY.into()),
                }
            }
            Self::Vcpu(cpu) => {
                cpu.vm.check_owner(current)?;
                match cmd {
                    GET_REGS => {
                        let regs = cpu.state.lock().regs;
                        (arg as *mut Registers).vm_write(current, regs)?;
                        Ok(0)
                    }
                    SET_REGS => {
                        let regs = (arg as *const Registers).vm_read(current)?;
                        // Arithmetic flags, direction flag and the fixed bit 1.
                        if regs.rflags & !BOUNDED_GUEST_FLAGS != 0 || regs.rflags & 2 == 0 {
                            return Err(Errno::EOPNOTSUPP.into());
                        }
                        cpu.state.lock().regs = regs;
                        Ok(0)
                    }
                    GET_SREGS => {
                        let snapshot = {
                            let state = cpu.state.lock();
                            let mut regs = sregs(state.selectors, state.protected32);
                            regs[24] = state.gdtr.0 as u64;
                            regs[25] = u64::from(state.gdtr.1);
                            regs
                        };
                        vm_write_slice(current, arg as *mut u64, &snapshot)?;
                        Ok(0)
                    }
                    SET_SREGS => {
                        let regs = vm_load(current, arg as *const u64, 39)?;
                        let selectors = core::array::from_fn(|index| {
                            (regs[index * 3 + 1] >> 32) as u16
                        });
                        let protected32 = regs[28] & 1 != 0;
                        if regs != sregs(Some(selectors), protected32)
                            || (protected32 && selectors != [8, 16, 16, 16, 16, 16])
                        {
                            return Err(Errno::EOPNOTSUPP.into());
                        }
                        let mut state = cpu.state.lock();
                        state.selectors = Some(selectors);
                        state.protected32 = protected32;
                        state.gdtr = (0, u16::MAX);
                        Ok(0)
                    }
                    GET_MSRS => {
                        let mut entries = msr::load_entries(current, arg)?;
                        let count = cpu.state.lock().msrs.get(&mut entries);
                        msr::store_entries(current, arg, &entries[..count])?;
                        Ok(count)
                    }
                    SET_MSRS => {
                        let entries = msr::load_entries(current, arg)?;
                        Ok(cpu.state.lock().msrs.set(&entries))
                    }
                    GET_FPU => {
                        (arg as *mut FpuState).vm_write(current, FpuState::reset())?;
                        Ok(0)
                    }
                    SET_FPU => {
                        let mut state = (arg as *const FpuState).vm_read(current)?;
                        state.pad1 = 0;
                        state.pad2 = 0;
                        // Linux's legacy KVM_FPU ABI leaves MXCSR to KVM_XSAVE.
                        state.mxcsr = 0;
                        // GuestXstate initializes this image on every entry.
                        // The bounded instruction set cannot modify it.
                        if state != FpuState::reset() {
                            return Err(Errno::EOPNOTSUPP.into());
                        }
                        Ok(0)
                    }
                    GET_LAPIC => {
                        let snapshot = cpu
                            .state
                            .lock()
                            .lapic
                            .as_ref()
                            .ok_or(Errno::ENXIO)?
                            .snapshot();
                        vm_write_slice(current, arg as *mut u8, &snapshot)?;
                        Ok(0)
                    }
                    SET_LAPIC => {
                        let state = vm_load(current, arg as *const u8, lapic::STATE_BYTES)?;
                        let mut cpu_state = cpu.state.lock();
                        cpu_state
                            .lapic
                            .as_mut()
                            .ok_or(Errno::ENXIO)?
                            .set_lint_state(&state)?;
                        Ok(0)
                    }
                    SET_CPUID2 => {
                        let cpuid = Cpuid::from_user(current, arg)?;
                        cpu.state.lock().cpuid = cpuid;
                        Ok(0)
                    }
                    RUN => cpu.run(current),
                    _ => Err(Errno::ENOTTY.into()),
                }
            }
        }
    }
}
