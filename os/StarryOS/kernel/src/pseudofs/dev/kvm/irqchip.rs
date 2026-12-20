//! VM-scoped legacy interrupt controllers.

use x86_vlapic::{EmulatedIoApic, EmulatedPic, X86AccessWidth, X86Port};

use crate::{Errno, StarryResult, sync::RawSpinLock};

const GSI_COUNT: usize = 24;
const LEGACY_IRQS: usize = 16;

#[derive(Default)]
struct Inputs {
    high: u32,
}

pub(super) struct IrqChip {
    pic: EmulatedPic,
    ioapic: EmulatedIoApic,
    inputs: RawSpinLock<Inputs>,
}

impl IrqChip {
    pub(super) fn new() -> Self {
        Self {
            pic: EmulatedPic::new(),
            ioapic: EmulatedIoApic::new_default(),
            inputs: RawSpinLock::new(Inputs::default()),
        }
    }

    pub(super) fn set_line(&self, gsi: usize, high: bool) -> StarryResult {
        if gsi >= GSI_COUNT {
            return Err(Errno::EINVAL.into());
        }
        let mut inputs = self.inputs.lock_irqsave();
        let bit = 1 << gsi;
        let was_high = inputs.high & bit != 0;
        if was_high == high {
            return Ok(());
        }
        if high {
            inputs.high |= bit;
            if gsi < LEGACY_IRQS {
                self.pic.latch_irq(gsi as u8);
            }
        } else {
            inputs.high &= !bit;
        }
        self.ioapic.set_gsi_level(gsi, high);
        Ok(())
    }

    pub(super) fn pulse_timer(&self) {
        let _inputs = self.inputs.lock_irqsave();
        self.pic.latch_irq(0);
        self.ioapic.assert_gsi(0);
    }

    pub(super) fn contains_port(port: u16) -> bool {
        matches!(port, 0x20 | 0x21 | 0xa0 | 0xa1)
    }

    pub(super) fn read_port(&self, port: u16) -> StarryResult<u8> {
        let data = self
            .pic
            .handle_read(X86Port::new(port), X86AccessWidth::Byte)
            .map_err(|_| Errno::EIO)?;
        Ok(data as u8)
    }

    pub(super) fn write_port(&self, port: u16, value: u8) -> StarryResult {
        self.pic
            .handle_write(X86Port::new(port), X86AccessWidth::Byte, usize::from(value))
            .map_err(|_| Errno::EIO.into())
    }
}
