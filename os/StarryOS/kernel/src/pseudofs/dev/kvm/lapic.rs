//! Initial local-APIC configuration through the KVM vCPU ABI.

use alloc::sync::Arc;

use ax_hal::mem::phys_to_virt;
use x86_vlapic::{EmulatedLocalApic, X86AccessWidth, X86GuestPhysAddr};

use super::{
    IrqChip,
    pit::{Host, TimerPort},
};
use crate::{Errno, StarryResult};

pub(super) const STATE_BYTES: usize = 0x400;
const APIC_BASE: usize = 0xfee0_0000;
const LINT0: usize = 0x350;
const LINT1: usize = 0x360;
const LINT_BYTES: usize = 4;
const LINT_MODE: u32 = 0x700;

pub(super) struct Lapic {
    model: EmulatedLocalApic<Host>,
}

impl Lapic {
    pub(super) fn new(chip: &Arc<IrqChip>) -> StarryResult<Self> {
        let model =
            EmulatedLocalApic::try_new(TimerPort::new(chip), 0, 0).map_err(|_| Errno::ENOMEM)?;
        let mut lapic = Self { model };
        // At reset the local interrupt inputs are masked.
        lapic.write_lint(LINT0, 1 << 16)?;
        lapic.write_lint(LINT1, 1 << 16)?;
        Ok(lapic)
    }

    pub(super) fn snapshot(&self) -> [u8; STATE_BYTES] {
        let page = self.model.virtual_apic_page_addr();
        let address = phys_to_virt(page.as_usize().into());
        // SAFETY: the APIC model owns one fully initialized, mapped frame.
        // This vCPU's lock excludes register updates and KVM does not install
        // this APIC page in a running VMCS.
        unsafe { address.as_ptr().cast::<[u8; STATE_BYTES]>().read() }
    }

    pub(super) fn set_lint_state(&mut self, bytes: &[u8]) -> StarryResult {
        let previous = self.snapshot();
        if bytes.len() != STATE_BYTES {
            return Err(Errno::EINVAL.into());
        }
        // The current run path supports changing LINT delivery mode at
        // initialization. Reject edits to registers that need a live LAPIC.
        if previous[..LINT0] != bytes[..LINT0]
            || previous[LINT0 + LINT_BYTES..LINT1] != bytes[LINT0 + LINT_BYTES..LINT1]
            || previous[LINT1 + LINT_BYTES..] != bytes[LINT1 + LINT_BYTES..]
        {
            return Err(Errno::EOPNOTSUPP.into());
        }
        let lint = |image: &[u8], offset| {
            u32::from_le_bytes(image[offset..offset + LINT_BYTES].try_into().unwrap())
        };
        let lint0 = lint(bytes, LINT0);
        let lint1 = lint(bytes, LINT1);
        if ((lint0 ^ lint(&previous, LINT0)) | (lint1 ^ lint(&previous, LINT1))) & !LINT_MODE != 0 {
            return Err(Errno::EOPNOTSUPP.into());
        }
        self.write_lint(LINT0, lint0)?;
        self.write_lint(LINT1, lint1)
    }

    fn write_lint(&mut self, offset: usize, value: u32) -> StarryResult {
        self.model
            .handle_mmio_write(
                X86GuestPhysAddr::from_usize(APIC_BASE + offset),
                X86AccessWidth::Dword,
                value as usize,
            )
            .map_err(|_| Errno::EIO.into())
    }
}
