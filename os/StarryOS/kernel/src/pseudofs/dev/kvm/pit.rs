//! Ties the existing 8254 to Starry's task-context clock event service.

use alloc::{
    boxed::Box,
    sync::{Arc, Weak},
};
use core::mem;

use ax_alloc::{UsageKind, global_allocator};
use ax_hal::{
    mem::{PAGE_SIZE_4K, phys_to_virt, virt_to_phys},
    time::monotonic_time_nanos,
};
use ax_task::time::{
    MonotonicDeadline,
    timer::{
        KernelTimerAction, KernelTimerCancelOutcome, KernelTimerHandle, cancel_kernel_timer,
        register_restartable_kernel_timer,
    },
};
use x86_vlapic::{
    EmulatedPit, X86AccessWidth, X86HostPhysAddr, X86HostVirtAddr, X86InterruptVector, X86Port,
    X86TimerAction, X86TimerCallback, X86VcpuId, X86VlapicError, X86VlapicHostOps, X86VlapicResult,
    X86VlapicRuntimeOps, X86VmId,
};

use super::IrqChip;
use crate::{Errno, StarryResult};

pub(super) struct Pit(Option<EmulatedPit<Host>>);

impl Pit {
    pub(super) fn new(irqchip: &Arc<IrqChip>) -> Self {
        Self(Some(EmulatedPit::new_for_vcpu_with_runtime(
            TimerPort::new(irqchip),
            0,
            0,
        )))
    }

    pub(super) fn contains_port(port: u16) -> bool {
        matches!(port, 0x40..=0x43 | 0x61)
    }

    pub(super) fn read_port(&self, port: u16) -> StarryResult<u8> {
        self.0
            .as_ref()
            .expect("live PIT")
            .handle_read(X86Port::new(port), X86AccessWidth::Byte)
            .map(|value| value as u8)
            .map_err(|_| Errno::EIO.into())
    }

    pub(super) fn write_port(&self, port: u16, value: u8) -> StarryResult {
        self.0
            .as_ref()
            .expect("live PIT")
            .handle_write(X86Port::new(port), X86AccessWidth::Byte, usize::from(value))
            .map_err(|_| Errno::EIO.into())
    }
}

impl Drop for Pit {
    fn drop(&mut self) {
        let pit = self.0.take().expect("live PIT");
        if let Err(error) = pit.stop() {
            // The model requires cancellation before destruction. Its callback
            // only captures a weak IRQ-chip reference and stops if the VM dies.
            warn!("KVM PIT cancellation failed: {error:?}");
            mem::forget(pit);
        }
    }
}

pub(super) struct Host;

impl X86VlapicHostOps for Host {
    type TimerHandle = KernelTimerHandle;
    type Runtime = TimerPort;

    fn alloc_frame() -> Option<X86HostPhysAddr> {
        let va = global_allocator()
            .alloc_pages(1, PAGE_SIZE_4K, UsageKind::Global)
            .ok()?;
        Some(X86HostPhysAddr::from_usize(
            virt_to_phys(va.into()).as_usize(),
        ))
    }

    fn dealloc_frame(paddr: X86HostPhysAddr) {
        let va = phys_to_virt(paddr.as_usize().into());
        global_allocator().dealloc_pages(va.as_usize(), 1, UsageKind::Global);
    }

    fn phys_to_virt(paddr: X86HostPhysAddr) -> X86HostVirtAddr {
        X86HostVirtAddr::from_usize(phys_to_virt(paddr.as_usize().into()).as_usize())
    }

    fn virt_to_phys(vaddr: X86HostVirtAddr) -> X86HostPhysAddr {
        X86HostPhysAddr::from_usize(virt_to_phys(vaddr.as_usize().into()).as_usize())
    }

    fn unbound_runtime(_: X86VmId, _: X86VcpuId) -> Self::Runtime {
        TimerPort(Weak::new())
    }

    fn current_time_nanos() -> u64 {
        monotonic_time_nanos()
    }
}

#[derive(Clone)]
pub(super) struct TimerPort(Weak<IrqChip>);

impl TimerPort {
    pub(super) fn new(irqchip: &Arc<IrqChip>) -> Self {
        Self(Arc::downgrade(irqchip))
    }
}

impl X86VlapicRuntimeOps for TimerPort {
    type TimerHandle = KernelTimerHandle;

    fn vm_id(&self) -> X86VmId {
        0
    }
    fn vcpu_id(&self) -> X86VcpuId {
        0
    }
    fn vcpu_count(&self) -> usize {
        usize::from(self.0.strong_count() != 0)
    }
    fn active_vcpu_mask(&self) -> usize {
        self.vcpu_count()
    }

    fn inject_interrupt(&self, _: X86VcpuId, _: X86InterruptVector) -> X86VlapicResult {
        Err(X86VlapicError::Unsupported)
    }

    fn inject_pit_irq(&self) -> X86VlapicResult {
        let irqchip = self.0.upgrade().ok_or(X86VlapicError::BadState)?;
        irqchip.pulse_timer();
        Ok(())
    }

    fn register_timer(
        &self,
        deadline: u64,
        mut callback: X86TimerCallback,
    ) -> X86VlapicResult<Self::TimerHandle> {
        let deadline =
            MonotonicDeadline::from_nanos(deadline).ok_or(X86VlapicError::InvalidInput)?;
        let irqchip = self.0.clone();
        register_restartable_kernel_timer(
            deadline,
            Box::new(move |now| {
                let Some(_live) = irqchip.upgrade() else {
                    return KernelTimerAction::Complete;
                };
                match callback(now.as_nanos()) {
                    X86TimerAction::Complete => KernelTimerAction::Complete,
                    X86TimerAction::Rearm(next) => MonotonicDeadline::from_nanos(next)
                        .map_or(KernelTimerAction::Complete, KernelTimerAction::Rearm),
                }
            }),
        )
        .map_err(|_| X86VlapicError::TimerUnavailable)
    }

    unsafe fn register_hard_timer(
        &self,
        _: u64,
        _: X86TimerCallback,
    ) -> X86VlapicResult<Self::TimerHandle> {
        Err(X86VlapicError::Unsupported)
    }

    fn wait_timer_progress(&self) {
        crate::task::yield_now();
    }

    fn cancel_timer(&self, handle: Self::TimerHandle) -> X86VlapicResult {
        loop {
            match cancel_kernel_timer(handle).map_err(|_| X86VlapicError::TimerUnavailable)? {
                KernelTimerCancelOutcome::Cancelled
                | KernelTimerCancelOutcome::AlreadyCompleted => return Ok(()),
                KernelTimerCancelOutcome::CancellationDeferred => self.wait_timer_progress(),
            }
        }
    }

    fn cancel_timer_nowait(&self, _: Self::TimerHandle) -> X86VlapicResult {
        Err(X86VlapicError::Unsupported)
    }
}
