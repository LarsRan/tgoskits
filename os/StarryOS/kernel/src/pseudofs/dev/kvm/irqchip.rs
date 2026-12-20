//! VM-scoped legacy interrupt controllers.

use bytemuck::{Pod, Zeroable};
use x86_vlapic::{EmulatedIoApic, EmulatedPic, X86AccessWidth, X86Port};

use crate::{Errno, StarryResult, sync::RawSpinLock};

const GSI_COUNT: usize = 24;
const LEGACY_IRQS: usize = 16;

pub(super) const MAX_ROUTES: usize = GSI_COUNT + LEGACY_IRQS;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct RouteEntry {
    gsi: u32,
    kind: u32,
    flags: u32,
    pad: u32,
    data: [u32; 8],
}

struct Routes {
    pic: [Option<usize>; GSI_COUNT],
    ioapic: [Option<usize>; GSI_COUNT],
}

impl Routes {
    fn new(entries: &[RouteEntry]) -> StarryResult<Self> {
        let mut routes = Self {
            pic: [None; GSI_COUNT],
            ioapic: [None; GSI_COUNT],
        };
        for entry in entries {
            let gsi = entry.gsi as usize;
            let pin = entry.data[1] as usize;
            if gsi >= GSI_COUNT || entry.flags != 0 {
                return Err(Errno::EINVAL.into());
            }
            if entry.kind != 1 {
                return Err(Errno::EOPNOTSUPP.into());
            }
            let (pins, pin) = match entry.data[0] {
                0 if pin < 8 => (&mut routes.pic, pin),
                1 if pin < 8 => (&mut routes.pic, pin + 8),
                2 if pin < GSI_COUNT => (&mut routes.ioapic, pin),
                _ => return Err(Errno::EINVAL.into()),
            };
            if pins[gsi].is_some() || pins.contains(&Some(pin)) {
                return Err(Errno::EINVAL.into());
            }
            pins[gsi] = Some(pin);
        }
        Ok(routes)
    }
}

impl Default for Routes {
    fn default() -> Self {
        Self {
            pic: core::array::from_fn(|gsi| (gsi < LEGACY_IRQS).then_some(gsi)),
            ioapic: core::array::from_fn(Some),
        }
    }
}

#[derive(Default)]
struct Inputs {
    high: u32,
    routes: Routes,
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
        self.update_line(&mut inputs, gsi, high);
        Ok(())
    }

    pub(super) fn set_routes(&self, entries: &[RouteEntry]) -> StarryResult {
        let routes = Routes::new(entries)?;
        let mut inputs = self.inputs.lock_irqsave();
        if inputs.high != 0 {
            return Err(Errno::EBUSY.into());
        }
        inputs.routes = routes;
        Ok(())
    }

    fn update_line(&self, inputs: &mut Inputs, gsi: usize, high: bool) {
        let bit = 1 << gsi;
        if (inputs.high & bit != 0) == high {
            return;
        }
        if high {
            inputs.high |= bit;
            if let Some(pin) = inputs.routes.pic[gsi] {
                self.pic.latch_irq(pin as u8);
            }
        } else {
            inputs.high &= !bit;
        }
        if let Some(pin) = inputs.routes.ioapic[gsi] {
            self.ioapic.set_gsi_level(pin, high);
        }
    }

    pub(super) fn deliver_pic_interrupt(
        &self,
        deliver: impl FnOnce(u8) -> StarryResult,
    ) -> StarryResult<bool> {
        let Some(claim) = self.pic.claim_pending_interrupt() else {
            return Ok(false);
        };
        if let Err(error) = deliver(claim.vector()) {
            self.pic.restore_interrupt(claim);
            return Err(error);
        }
        Ok(true)
    }

    pub(super) fn pulse_timer(&self) {
        let mut inputs = self.inputs.lock_irqsave();
        if inputs.high & 1 == 0 {
            self.update_line(&mut inputs, 0, true);
            self.update_line(&mut inputs, 0, false);
        }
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
