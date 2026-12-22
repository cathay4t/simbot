//! Non-blocking control handles and bounded event handoff.

use std::sync::{Arc, Mutex};

use crate::{
    channel::{BoundedQueue, LatestWins},
    contracts::{SkillGoal, StopReason},
    safety::SafetyFault,
    skill::SkillEvent,
};

/// Message published from the control loop to off-loop consumers.
#[derive(Debug, Clone, PartialEq)]
pub enum ControlEvent {
    /// A skill lifecycle transition.
    Skill(SkillEvent),
    /// One or more latchable safety faults.
    Safety(SafetyFault),
    /// The control loop wrote one actuator vector and stepped physics.
    Tick {
        /// Absolute logical control slot.
        slot: u64,
        /// Simulation sequence after the ten physics substeps.
        sequence: u64,
    },
}

/// Error handing a command to the control thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlHandleError {
    /// The latest-wins slot was busy; the caller should retry.
    Busy,
}

/// Cloneable, non-owning interface used by Task/worker threads.
///
/// The handle cannot access `mjData`, write actuators, or step physics. Goals
/// use a latest-wins slot, stops use a dedicated priority latch, and events
/// use a fixed-capacity non-blocking queue.
#[derive(Debug, Clone)]
pub struct ControlHandle {
    latest_goal: LatestWins<SkillGoal>,
    stop_reason: Arc<Mutex<Option<StopReason>>>,
    events: BoundedQueue<ControlEvent>,
}

/// Runtime-side consumer capability paired with producer handles.
///
/// This type is intentionally not re-exported through [`ControlHandle`]
/// clones, so Task/worker threads can enqueue goals, request stop, and consume
/// events without stealing goals, reading/resetting internal latch state, or
/// spoofing events.
#[derive(Debug)]
pub struct ControlConsumer {
    latest_goal: LatestWins<SkillGoal>,
    stop_reason: Arc<Mutex<Option<StopReason>>>,
    events: BoundedQueue<ControlEvent>,
}

impl Default for ControlHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlHandle {
    /// Create a handle with the default bounded event capacity.
    pub fn new() -> Self {
        let (handle, _consumer, _guard) = Self::split(256);
        handle
    }

    /// Create a handle with an explicit event queue capacity.
    pub fn with_event_capacity(capacity: usize) -> Self {
        let (handle, _consumer, _guard) = Self::split(capacity);
        handle
    }

    /// Split producer, runtime-consumer, and non-cloneable stop reset
    /// capabilities. Task/worker threads receive only the producer handle.
    pub fn split(
        event_capacity: usize,
    ) -> (Self, ControlConsumer, ControlResetGuard) {
        let latest_goal = LatestWins::new();
        let stop_reason = Arc::new(Mutex::new(None));
        let events = BoundedQueue::new(event_capacity);
        let handle = Self {
            latest_goal: latest_goal.clone(),
            stop_reason: Arc::clone(&stop_reason),
            events: events.clone(),
        };
        let consumer = ControlConsumer {
            latest_goal,
            stop_reason: Arc::clone(&stop_reason),
            events,
        };
        let guard = ControlResetGuard { stop_reason };
        (handle, consumer, guard)
    }

    /// Publish a goal; a newer goal replaces any unpublished older goal.
    pub fn submit_goal(
        &self,
        goal: SkillGoal,
    ) -> Result<(), ControlHandleError> {
        if self.latest_goal.publish_try(goal) {
            Ok(())
        } else {
            Err(ControlHandleError::Busy)
        }
    }

    /// Latch stop priority independently from the latest-wins goal slot.
    pub fn request_stop(&self, reason: StopReason) {
        if let Ok(mut stop) = self.stop_reason.lock()
            && stop.is_none()
        {
            *stop = Some(reason);
        }
    }

    /// Pop one event for an off-loop consumer.
    pub fn next_event(&self) -> Option<ControlEvent> {
        self.events.pop()
    }

    /// Pending event count.
    pub fn pending_events(&self) -> usize {
        self.events.len()
    }

    /// Number of events discarded because consumers fell behind.
    pub fn dropped_events(&self) -> u64 {
        self.events.dropped_count()
    }

    /// Latest-wins replacement count for goals.
    pub fn replaced_goals(&self) -> u64 {
        self.latest_goal.replaced_count()
    }
}

impl ControlConsumer {
    /// Take the latest goal for validation by the control thread.
    pub fn take_goal(&self) -> Option<SkillGoal> {
        self.latest_goal.take()
    }

    /// Read the latched stop reason without clearing it.
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop_reason.lock().ok().and_then(|stop| stop.clone())
    }

    /// Publish an event without blocking; returns `false` when the bounded
    /// queue is full or contended.
    pub fn publish_event(&self, event: ControlEvent) -> bool {
        self.events.push_try(event)
    }
}

/// Privileged, non-cloneable stop reset authority owned only by the control
/// thread/runtime. Task callers holding a cloned [`ControlHandle`] cannot
/// clear a latched stop.
#[derive(Debug)]
pub struct ControlResetGuard {
    stop_reason: Arc<Mutex<Option<StopReason>>>,
}

impl ControlResetGuard {
    /// Clear the stop latch only after the runtime has serviced the cause.
    pub fn clear_stop(&self) {
        if let Ok(mut stop) = self.stop_reason.lock() {
            *stop = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::{ArmSide, HandSynergy, SkillKind, SkillParams};

    fn goal(id: u64) -> SkillGoal {
        SkillGoal {
            id,
            skill: SkillKind::HandOpen,
            params: SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Open,
            },
            ttl_ms: 1000,
        }
    }

    #[test]
    fn goals_are_latest_wins_and_stop_is_latched_separately() {
        let (handle, consumer, guard) = ControlHandle::split(256);
        handle.submit_goal(goal(1)).expect("first");
        handle.submit_goal(goal(2)).expect("second");
        assert_eq!(consumer.take_goal().map(|goal| goal.id), Some(2));
        assert_eq!(handle.replaced_goals(), 1);

        handle.request_stop(StopReason::User);
        handle
            .submit_goal(goal(3))
            .expect("task may not clear stop");
        handle.request_stop(StopReason::PlannerTimeout);
        assert_eq!(consumer.stop_reason(), Some(StopReason::User));
        guard.clear_stop();
        assert_eq!(consumer.stop_reason(), None);
    }

    #[test]
    fn bounded_event_queue_records_drops_without_blocking() {
        let (handle, consumer, _guard) = ControlHandle::split(1);
        assert!(consumer.publish_event(ControlEvent::Tick {
            slot: 0,
            sequence: 10,
        }));
        assert!(!consumer.publish_event(ControlEvent::Tick {
            slot: 1,
            sequence: 20,
        }));
        assert_eq!(handle.dropped_events(), 1);
        assert_eq!(
            handle.next_event(),
            Some(ControlEvent::Tick {
                slot: 0,
                sequence: 10,
            })
        );
    }
}
