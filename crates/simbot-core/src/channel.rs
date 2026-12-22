//! Non-blocking bounded and latest-wins handoff primitives for off-loop work.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, TryLockError,
        atomic::{AtomicU64, Ordering},
    },
};

/// Bounded latest-wins slot with constant memory.
#[derive(Debug)]
pub struct LatestWins<T> {
    state: Arc<Mutex<LatestState<T>>>,
}

#[derive(Debug)]
struct LatestState<T> {
    value: Option<T>,
    published: u64,
    replaced: u64,
}

impl<T> Clone for LatestWins<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> Default for LatestWins<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> LatestWins<T> {
    /// Create an empty slot.
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(LatestState {
                value: None,
                published: 0,
                replaced: 0,
            })),
        }
    }

    /// Publish a value without waiting for a consumer.
    ///
    /// An unpublished older value is replaced and counted. Returns `false`
    /// when another thread currently holds the slot lock.
    pub fn publish_try(&self, value: T) -> bool {
        match self.state.try_lock() {
            Ok(mut state) => {
                if state.value.replace(value).is_some() {
                    state.replaced = state.replaced.saturating_add(1);
                }
                state.published = state.published.saturating_add(1);
                true
            }
            Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => false,
        }
    }

    /// Take the newest value, leaving the slot empty.
    pub fn take(&self) -> Option<T> {
        self.state.lock().ok()?.value.take()
    }

    /// Number of values successfully published.
    pub fn published_count(&self) -> u64 {
        self.state.lock().map(|state| state.published).unwrap_or(0)
    }

    /// Number of unpublished values replaced by newer publications.
    pub fn replaced_count(&self) -> u64 {
        self.state.lock().map(|state| state.replaced).unwrap_or(0)
    }
}

/// Fixed-capacity non-blocking queue.
#[derive(Debug)]
pub struct BoundedQueue<T> {
    state: Arc<Mutex<QueueState<T>>>,
    dropped: Arc<AtomicU64>,
}

#[derive(Debug)]
struct QueueState<T> {
    capacity: usize,
    values: VecDeque<T>,
}

impl<T> Clone for BoundedQueue<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            dropped: Arc::clone(&self.dropped),
        }
    }
}

impl<T> BoundedQueue<T> {
    /// Create a queue with at least one slot.
    pub fn new(capacity: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(QueueState {
                capacity: capacity.max(1),
                values: VecDeque::new(),
            })),
            dropped: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Push without blocking. Returns `false` and records a drop when full or
    /// when the lock is busy.
    pub fn push_try(&self, value: T) -> bool {
        let Ok(mut state) = self.state.try_lock() else {
            self.record_drop();
            return false;
        };
        if state.values.len() >= state.capacity {
            self.record_drop();
            return false;
        }
        state.values.push_back(value);
        true
    }

    /// Pop the oldest value without blocking.
    pub fn pop(&self) -> Option<T> {
        self.state.lock().ok()?.values.pop_front()
    }

    /// Number of values currently queued.
    pub fn len(&self) -> usize {
        self.state
            .lock()
            .map(|state| state.values.len())
            .unwrap_or(0)
    }

    /// True when no value is queued.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of values rejected because the queue was full or contended.
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    fn record_drop(&self) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_wins_replaces_without_blocking_consumer() {
        let slot = LatestWins::new();
        slot.publish_try(1);
        slot.publish_try(2);
        slot.publish_try(3);
        assert_eq!(slot.take(), Some(3));
        assert_eq!(slot.take(), None);
        assert_eq!(slot.published_count(), 3);
        assert_eq!(slot.replaced_count(), 2);
    }

    #[test]
    fn bounded_queue_reports_drops_and_preserves_fifo_order() {
        let queue = BoundedQueue::new(2);
        assert!(queue.push_try("a"));
        assert!(queue.push_try("b"));
        assert!(!queue.push_try("c"));
        assert_eq!(queue.dropped_count(), 1);
        assert_eq!(queue.len(), 2);
        assert_eq!(queue.pop(), Some("a"));
        assert_eq!(queue.pop(), Some("b"));
        assert!(queue.is_empty());
    }

    #[test]
    fn bounded_queue_counts_lock_contention_as_a_drop() {
        let queue = BoundedQueue::new(2);
        let held = queue.clone();
        let (locked_tx, locked_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
        let holder = std::thread::spawn(move || {
            let _guard = held.state.lock().expect("queue lock");
            locked_tx.send(()).expect("locked");
            release_rx.recv().expect("release");
        });
        locked_rx.recv().expect("holder acquired");
        assert!(!queue.push_try("contended"));
        assert_eq!(queue.dropped_count(), 1);
        release_tx.send(()).expect("unlock");
        holder.join().expect("holder joined");
    }
}
