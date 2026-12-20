use bytemuck::{Pod, Zeroable};

use crate::{
    Errno, StarryResult,
    mm::{VmMutPtr, VmPtr, vm_write_slice},
    task::UserTaskRef,
};

const HYPERVISOR_PRESENT: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct Entry {
    function: u32,
    index: u32,
    flags: u32,
    values: [u32; 4],
    padding: [u32; 3],
}

pub(super) struct Cpuid([Entry; 2]);

impl Cpuid {
    pub(super) fn new() -> Self {
        use core::arch::x86_64::__cpuid;
        let vendor = __cpuid(0);
        let signature = __cpuid(1).eax;
        let mut entries = [Entry::zeroed(); 2];
        entries[0].values = [1, vendor.ebx, vendor.ecx, vendor.edx];
        entries[1].function = 1;
        // This real-mode backend can expose the processor signature. CPU
        // features requiring a larger guest execution model stay masked.
        entries[1].values[0] = signature;
        Self(entries)
    }

    pub(super) fn get_supported(current: &UserTaskRef, arg: usize) -> StarryResult<usize> {
        let requested = (arg as *const u32).vm_read(current)?;
        let entries = Self::new().0;
        if (requested as usize) < entries.len() {
            return Err(Errno::E2BIG.into());
        }
        let entries_addr = arg.checked_add(8).ok_or(Errno::EFAULT)?;
        vm_write_slice(current, entries_addr as *mut Entry, &entries)?;
        (arg as *mut u32).vm_write(current, entries.len() as u32)?;
        Ok(0)
    }

    pub(super) fn from_user(current: &UserTaskRef, arg: usize) -> StarryResult<Self> {
        let [count, _] = (arg as *const [u32; 2]).vm_read(current)?;
        let supported = Self::new().0;
        if count as usize != supported.len() {
            return Err(Errno::EINVAL.into());
        }
        let entries_addr = arg.checked_add(8).ok_or(Errno::EFAULT)?;
        let mut entries = (entries_addr as *const [Entry; 2]).vm_read(current)?;
        let flags = entries[1].values[2] & HYPERVISOR_PRESENT;
        entries[1].values[2] &= !HYPERVISOR_PRESENT;
        if entries != supported {
            return Err(Errno::EOPNOTSUPP.into());
        }
        entries[1].values[2] |= flags;
        Ok(Self(entries))
    }

    pub(super) fn result(&self, leaf: u32) -> [u64; 4] {
        // Basic inputs past the advertised range return the highest basic leaf.
        // There are no extended or hypervisor-specific feature leaves.
        let values = if leaf >= 0x4000_0000 {
            [0; 4]
        } else {
            self.0[usize::from(leaf != 0)].values
        };
        values.map(u64::from)
    }
}
