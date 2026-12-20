use bytemuck::{Pod, Zeroable};

use crate::{
    Errno, StarryResult,
    mm::{VmPtr, vm_load, vm_write_slice},
    task::UserTaskRef,
};

const TSC: u32 = 0x10;
const MISC_ENABLE: u32 = 0x1a0;
const SYSENTER_CS: u32 = 0x174;
const MISC_ENABLE_FAST_STRING: u64 = 1;
const STORED: [u32; 9] = [
    SYSENTER_CS, 0x175, 0x176, MISC_ENABLE, 0xc000_0081, 0xc000_0082, 0xc000_0083, 0xc000_0084,
    0xc000_0102,
];
const MAX_ENTRIES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Entry {
    index: u32,
    reserved: u32,
    value: u64,
}

pub(super) struct Msrs {
    values: [u64; STORED.len()],
    tsc_offset: u64,
}

impl Msrs {
    pub(super) fn new() -> Self {
        let mut msrs = Self {
            values: [0; STORED.len()],
            tsc_offset: 0,
        };
        msrs.write(TSC, 0);
        msrs.write(MISC_ENABLE, MISC_ENABLE_FAST_STRING);
        msrs
    }

    pub(super) fn get(&self, entries: &mut [Entry]) -> usize {
        for (i, entry) in entries.iter_mut().enumerate() {
            let Some(value) = self.read(entry.index) else {
                return i;
            };
            entry.value = value;
        }
        entries.len()
    }

    pub(super) fn set(&mut self, entries: &[Entry]) -> usize {
        for (i, entry) in entries.iter().enumerate() {
            if !self.write(entry.index, entry.value) {
                return i;
            }
        }
        entries.len()
    }

    pub(super) fn read(&self, index: u32) -> Option<u64> {
        if index == TSC {
            return Some(host_tsc().wrapping_add(self.tsc_offset));
        }
        let slot = STORED.iter().position(|&msr| msr == index)?;
        Some(self.values[slot])
    }

    fn write(&mut self, index: u32, value: u64) -> bool {
        if index == TSC {
            self.tsc_offset = value.wrapping_sub(host_tsc());
            return true;
        }
        let Some(slot) = STORED.iter().position(|&msr| msr == index) else {
            return false;
        };
        if (index == SYSENTER_CS && value > u64::from(u16::MAX))
            || (index == MISC_ENABLE && value & !MISC_ENABLE_FAST_STRING != 0)
        {
            return false;
        }
        self.values[slot] = value;
        true
    }
}

fn host_tsc() -> u64 {
    // SAFETY: the experimental device requires an Intel VMX CPU with TSC.
    unsafe { core::arch::x86_64::_rdtsc() }
}

pub(super) fn load_entries(
    current: &UserTaskRef,
    arg: usize,
) -> StarryResult<alloc::vec::Vec<Entry>> {
    let [count, _] = (arg as *const [u32; 2]).vm_read(current)?;
    let count = count as usize;
    if count == 0 {
        return Ok(alloc::vec::Vec::new());
    }
    if count > MAX_ENTRIES {
        return Err(Errno::E2BIG.into());
    }
    let address = arg.checked_add(8).ok_or(Errno::EFAULT)?;
    Ok(vm_load(current, address as *const Entry, count)?)
}

pub(super) fn store_entries(
    current: &UserTaskRef,
    arg: usize,
    entries: &[Entry],
) -> StarryResult {
    if !entries.is_empty() {
        let address = arg.checked_add(8).ok_or(Errno::EFAULT)?;
        vm_write_slice(current, address as *mut Entry, entries)?;
    }
    Ok(())
}
