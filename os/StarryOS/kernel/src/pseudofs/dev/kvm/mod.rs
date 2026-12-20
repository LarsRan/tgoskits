//! The experimental, single-page Intel KVM userspace path.

mod vmx;

use alloc::{
    borrow::Cow,
    boxed::Box,
    sync::{Arc, Weak},
    vec,
};
use core::sync::atomic::{AtomicU8, Ordering};

use ax_alloc::GlobalPage;
use ax_hal::mem::{PAGE_SIZE_4K, virt_to_phys};
use axfs_ng_vfs::{VfsError, VfsResult};
use axpoll::{IoEvents, Pollable};
use bytemuck::{Pod, Zeroable};
use linux_raw_sys::general::O_RDWR;

use crate::{
    Errno, StarryResult,
    device::{DeviceDriver, DeviceOpenAction},
    file::{FileLike, add_file_like},
    mm::{SharedMapping, VmMutPtr, VmPtr, vm_load, vm_write_slice},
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
const RUN: u32 = 0xae80;
const GET_REGS: u32 = 0x8090_ae81;
const SET_REGS: u32 = 0x4090_ae82;
const GET_SREGS: u32 = 0x8138_ae83;
const SET_SREGS: u32 = 0x4138_ae84;
const RUN_DATA: usize = 256;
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

struct VmState {
    page: Option<Arc<GlobalPage>>,
    has_vcpu: bool,
    tss_address: Option<usize>,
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

    fn set_tss_address(&self, address: usize) -> StarryResult<usize> {
        if !address.is_multiple_of(PAGE_SIZE_4K) || address > TSS_ADDRESS_LIMIT {
            return Err(Errno::EINVAL.into());
        }
        let mut state = self.state.lock();
        // Slot zero starts at GPA zero and currently occupies one page.
        if address < PAGE_SIZE_4K && state.page.is_some() {
            return Err(Errno::EINVAL.into());
        }
        // With unrestricted guest mode the processor retains the guest TR in
        // VMCS. Keep the three-page ABI reservation out of guest RAM.
        state.tss_address = Some(address);
        Ok(0)
    }

    fn memory_region(&self, current: &UserTaskRef, arg: usize) -> StarryResult<usize> {
        let region = (arg as *const MemoryRegion).vm_read(current)?;
        if region.slot != 0
            || region.flags != 0
            || region.guest_phys_addr != 0
            || region.memory_size != PAGE_SIZE_4K as u64
            || !region.userspace_addr.is_multiple_of(PAGE_SIZE_4K as u64)
        {
            return Err(Errno::EINVAL.into());
        }
        // The prototype snapshots a single read-only guest page. No page in the
        // callers' address space is lent to VMX or retained after this copy.
        let bytes = vm_load(current, region.userspace_addr as *const u8, PAGE_SIZE_4K)?;
        let mut page = GlobalPage::alloc()?;
        page.as_slice_mut().copy_from_slice(&bytes);
        let mut state = self.state.lock();
        if state
            .tss_address
            .is_some_and(|address| address < PAGE_SIZE_4K)
        {
            return Err(Errno::EINVAL.into());
        }
        state.page = Some(Arc::new(page));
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
    fn run(&self) -> StarryResult<usize> {
        let mut state = self.state.lock();
        let page = self.vm.state.lock().page.clone().ok_or(Errno::EINVAL)?;
        let rip = state.regs.rip as usize;
        if !state.flat_cs
            || !matches!(
                page.as_slice().get(rip..).unwrap_or_default(),
                [0xb0, _, 0xe6, _, 0xf4, ..] | [0xf4, ..]
            )
        {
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
        let exit = vmx::run(&page, &state.regs)?;
        state.regs.rip = exit.rip as u64;
        state.regs.general[0] = exit.rax;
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
        let reason = if let Some(port) = exit.port {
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
                            page: None,
                            has_vcpu: false,
                            tss_address: None,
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
                    RUN => cpu.run(),
                    _ => Err(Errno::ENOTTY.into()),
                }
            }
        }
    }
}
