//! The experimental, single-page Intel KVM userspace path.

mod irqchip;
mod pit;
mod vmx;

use alloc::{
    borrow::Cow,
    boxed::Box,
    sync::{Arc, Weak},
    vec,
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

use self::{irqchip::IrqChip, pit::Pit};
use crate::{
    Errno, StarryResult,
    device::{DeviceDriver, DeviceOpenAction},
    file::{FileLike, add_file_like},
    mm::{AddressSpaceId, SharedMapping, VmMutPtr, VmPtr, vm_load, vm_write_slice},
    sync::Mutex,
    task::{ProcessData, UserTaskRef},
};

// Linux v6.12 UAPI, include/uapi/linux/kvm.h and arch/x86/include/uapi/asm/kvm.h.
const GET_API_VERSION: u32 = 0xae00;
const CREATE_VM: u32 = 0xae01;
const CHECK_EXTENSION: u32 = 0xae03;
const GET_VCPU_MMAP_SIZE: u32 = 0xae04;
const CREATE_VCPU: u32 = 0xae41;
const SET_USER_MEMORY_REGION: u32 = 0x4020_ae46;
const SET_TSS_ADDR: u32 = 0xae47;
const CREATE_IRQCHIP: u32 = 0xae60;
const IRQ_LINE: u32 = 0x4008_ae61;
const CREATE_PIT2: u32 = 0x4040_ae77;
const RUN: u32 = 0xae80;
const GET_REGS: u32 = 0x8090_ae81;
const SET_REGS: u32 = 0x4090_ae82;
const GET_SREGS: u32 = 0x8138_ae83;
const SET_SREGS: u32 = 0x4138_ae84;
const RUN_DATA: usize = 256;
const MAX_RAM_BYTES: usize = 512 * 1024 * 1024;
const CAP_HLT: usize = 1;
const CAP_SET_TSS_ADDR: usize = 4;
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

fn sregs(reset: bool) -> [u64; 39] {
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
    if reset {
        regs[0] = 0xffff_0000;
        regs[1] |= 0xf000 << 32;
    }
    regs[25] = 0xffff; // GDTR limit
    regs[27] = 0xffff; // IDTR limit
    regs[28] = 0x6000_0010; // CR0 at x86 reset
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
    flat_cs: bool,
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
                    flat_cs: false,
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
    fn run(&self, current: &UserTaskRef) -> StarryResult<usize> {
        let mut state = self.state.lock();
        let (ram, irqchip, pit) = {
            let vm = self.vm.state.lock();
            (
                vm.ram.ok_or(Errno::EINVAL)?,
                vm.irqchip.clone(),
                vm.pit.clone(),
            )
        };
        let rip = state.regs.rip as usize;
        if !state.flat_cs || rip > u16::MAX as usize || rip >= ram.size {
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
        // lkvm registers RAM before it fills it. Copy and validate the code
        // page on RUN, then use only the immutable kernel copy for VMX entry.
        let gpa = rip & !(PAGE_SIZE_4K - 1);
        let bytes = vm_load(
            current,
            (ram.userspace_addr + gpa) as *const u8,
            PAGE_SIZE_4K,
        )?;
        let mut page = GlobalPage::alloc()?;
        page.as_slice_mut().copy_from_slice(&bytes);
        if !valid_smoke_program(&bytes[rip - gpa..], irqchip.is_some(), pit.is_some()) {
            return Err(Errno::EOPNOTSUPP.into());
        }
        let run = self.run_page.as_ptr();
        // SAFETY: this initialized byte occupies the UAPI immediate_exit
        // offset. The mapping can be written by userspace, so load atomically.
        if unsafe { AtomicU8::from_ptr(run.wrapping_add(1).cast_mut()).load(Ordering::Relaxed) }
            != 0
        {
            return Err(Errno::EINTR.into());
        }
        let exit = loop {
            let exit = vmx::run(&page, gpa, &state.regs)?;
            state.regs.rip = exit.rip as u64;
            state.regs.general[0] = exit.rax;
            let Some((port, input)) = exit.port else {
                break exit;
            };
            let read = if let Some(chip) = irqchip.as_ref().filter(|_| IrqChip::contains_port(port))
            {
                if input {
                    Some(chip.read_port(port)?)
                } else {
                    chip.write_port(port, exit.rax as u8)?;
                    None
                }
            } else if let Some(pit) = pit.as_ref().filter(|_| Pit::contains_port(port)) {
                if input {
                    Some(pit.read_port(port)?)
                } else {
                    pit.write_port(port, exit.rax as u8)?;
                    None
                }
            } else {
                if input {
                    return Err(Errno::EIO.into());
                }
                break exit;
            };
            if let Some(data) = read {
                state.regs.general[0] = (exit.rax & !0xff) | u64::from(data);
            }
        };
        // Only this vCPU's lock permits kernel writes. The page is initialized
        // for its lifetime and may have userspace aliases, so access it through
        // atomic bytes, never a Rust mutable slice.
        let write = |offset: usize, bytes: &[u8]| {
            for (index, byte) in bytes.iter().enumerate() {
                // SAFETY: all offsets are within the allocated kvm_run page.
                unsafe {
                    AtomicU8::from_ptr(run.add(offset + index).cast_mut())
                        .store(*byte, Ordering::Relaxed);
                }
            }
        };
        let reason = if let Some((port, _)) = exit.port {
            write(32, &[1, 1]);
            write(34, &port.to_le_bytes());
            write(36, &1u32.to_le_bytes());
            write(40, &(RUN_DATA as u64).to_le_bytes());
            write(RUN_DATA, &[exit.rax as u8]);
            2u32 // KVM_EXIT_IO
        } else {
            5u32 // KVM_EXIT_HLT
        };
        write(8, &reason.to_le_bytes());
        Ok(0)
    }
}

// Validate the entire remaining straight-line program before VMX entry.
// With no branches or guest memory writes, the interrupt-masked run can
// execute at most this many bounded instructions before HLT.
fn valid_smoke_program(mut code: &[u8], irqchip: bool, pit: bool) -> bool {
    for _ in 0..16 {
        code = match code {
            [0xf4, ..] => return true,
            [0xb0 | 0xe6, _, rest @ ..] => rest,
            [0xe4, port, rest @ ..]
                if (irqchip && IrqChip::contains_port(u16::from(*port)))
                    || (pit && Pit::contains_port(u16::from(*port))) =>
            {
                rest
            }
            _ => return false,
        };
    }
    false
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
                CHECK_EXTENSION => Ok(usize::from(matches!(arg, CAP_HLT | CAP_SET_TSS_ADDR))),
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
                        if regs.rflags != 2 || regs.general[1..].iter().any(|&value| value != 0) {
                            return Err(Errno::EOPNOTSUPP.into());
                        }
                        cpu.state.lock().regs = regs;
                        Ok(0)
                    }
                    GET_SREGS => {
                        let reset = !cpu.state.lock().flat_cs;
                        vm_write_slice(current, arg as *mut u64, &sregs(reset))?;
                        Ok(0)
                    }
                    SET_SREGS => {
                        let regs = vm_load(current, arg as *const u64, 39)?;
                        if regs != sregs(false) {
                            return Err(Errno::EOPNOTSUPP.into());
                        }
                        cpu.state.lock().flat_cs = true;
                        Ok(0)
                    }
                    RUN => cpu.run(current),
                    _ => Err(Errno::ENOTTY.into()),
                }
            }
        }
    }
}
