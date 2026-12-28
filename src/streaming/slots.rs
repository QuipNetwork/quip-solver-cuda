//! Host bookkeeping for the three rotating slots of one nonce.

use super::{SLOTS_PER_NONCE, SLOT_ACTIVE, SLOT_COMPLETE};
use quip_solver_core::StreamJob;
use std::time::{Duration, Instant};

/// The job a nonce is currently annealing, the device slot holding it, when
/// the host admitted it, and when the kernel was first seen to hold it.
///
/// `device_access_time_us` counts from `kernel_started`, so it leaves out the
/// time a job waits for the launch or for the model ahead of it (QUI-2554).
pub(super) struct ActiveSlot {
    pub(super) slot: u8,
    pub(super) job: StreamJob,
    pub(super) admitted: Instant,
    /// The first ctrl poll that showed this slot `SLOT_ACTIVE`. For a slot
    /// first seen `SLOT_COMPLETE`, the poll before that one.
    pub(super) kernel_started: Option<Instant>,
}

impl ActiveSlot {
    pub(super) fn new(slot: u8, job: StreamJob) -> Self {
        Self {
            slot,
            job,
            admitted: Instant::now(),
            kernel_started: None,
        }
    }

    /// Record the ctrl `state` this slot showed at `polled`. `previous_poll`
    /// is the poll before it, the latest moment the kernel is known not to
    /// have started a slot that is first seen complete.
    pub(super) fn observe(&mut self, state: i32, polled: Instant, previous_poll: Instant) {
        if self.kernel_started.is_some() {
            return;
        }
        self.kernel_started = match state {
            SLOT_ACTIVE => Some(polled),
            SLOT_COMPLETE => Some(previous_poll.max(self.admitted)),
            _ => None,
        };
    }

    /// Time on the device and time queued before it, for a slot seen complete
    /// at `completed`. The resolution of both is the poll interval.
    pub(super) fn device_and_queue(&self, completed: Instant) -> (Duration, Duration) {
        let started = self.kernel_started.unwrap_or(self.admitted);
        (
            completed.saturating_duration_since(started),
            started.saturating_duration_since(self.admitted),
        )
    }
}

/// Per-nonce ACTIVE/NEXT slot bookkeeping. Port of `GPU/slot_rotation.py`.
///
/// Occupancy is encoded exactly once, by the `Option`s: an idle nonce has a
/// single representation (`None`), and a slot index only exists where a job
/// exists. There is no `-1` sentinel to cast into a buffer index, so
/// "occupied" and "which slot" cannot disagree.
#[derive(Default)]
pub(super) struct SlotState {
    pub(super) active: Option<ActiveSlot>,
    pub(super) next: Option<(u8, StreamJob)>,
}

impl SlotState {
    pub(super) fn is_idle(&self) -> bool {
        self.active.is_none()
    }

    /// True when this nonce holds no job at all — neither ACTIVE nor NEXT.
    pub(super) fn is_vacant(&self) -> bool {
        self.active.is_none() && self.next.is_none()
    }

    /// A slot index this nonce is not already using, or `None` if ACTIVE and
    /// NEXT between them account for every slot.
    pub(super) fn free_slot(&self) -> Option<u8> {
        let active = self.active.as_ref().map(|a| a.slot);
        let next = self.next.as_ref().map(|(slot, _)| *slot);
        (0..SLOTS_PER_NONCE).find(|i| Some(*i) != active && Some(*i) != next)
    }

    /// Where this nonce's next job goes: a free slot while it still has room
    /// (idle, or running with nothing queued behind), else `None`. This is the
    /// whole refill decision — "wants a job" and "has somewhere to put it"
    /// cannot disagree because they are answered together.
    pub(super) fn open_slot(&self) -> Option<u8> {
        if self.active.is_some() && self.next.is_some() {
            return None;
        }
        self.free_slot()
    }

    /// Take a pulled job: as ACTIVE if this nonce is idle, otherwise as the
    /// NEXT job queued behind the one already running.
    pub(super) fn admit(&mut self, slot: u8, job: StreamJob) {
        if self.is_idle() {
            self.assign_active(slot, job);
        } else {
            self.assign_next(slot, job);
        }
    }

    pub(super) fn assign_active(&mut self, slot: u8, job: StreamJob) {
        self.active = Some(ActiveSlot::new(slot, job));
    }

    pub(super) fn assign_next(&mut self, slot: u8, job: StreamJob) {
        self.next = Some((slot, job));
    }

    /// Retire the ACTIVE job and promote NEXT (if any) into its place.
    /// Returns the retired job, or `None` if this nonce was already idle.
    ///
    /// `nonce_ctrl` is this nonce's ctrl words from the poll at `seen` that
    /// showed the completion. The kernel claims NEXT as soon as it publishes
    /// the completion, so that poll usually shows the promoted slot active
    /// already, and its device clock starts there.
    pub(super) fn rotate_on_completion(
        &mut self,
        nonce_ctrl: &[i32],
        seen: Instant,
    ) -> Option<ActiveSlot> {
        let done = self.active.take()?;
        self.active = self.next.take().map(|(slot, job)| {
            let mut promoted = ActiveSlot::new(slot, job);
            promoted.observe(nonce_ctrl[usize::from(slot)], seen, seen);
            promoted
        });
        Some(done)
    }

    /// Take every job this nonce still holds (ACTIVE then NEXT), leaving it
    /// idle. Used to reject in-flight work when a session aborts, so no job
    /// is dropped without a `StreamResult`.
    pub(super) fn drain_jobs(&mut self) -> Vec<StreamJob> {
        let mut jobs = Vec::new();
        if let Some(active) = self.active.take() {
            jobs.push(active.job);
        }
        if let Some((_, job)) = self.next.take() {
            jobs.push(job);
        }
        jobs
    }
}
