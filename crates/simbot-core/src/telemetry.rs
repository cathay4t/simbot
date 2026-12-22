//! Fixed-rate absolute-deadline scheduling and tick-budget telemetry.

/// Execution mode for the 50 Hz control loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickMode {
    /// Run physics ticks as fast as possible without real-time sleeping.
    Headless,
    /// Pace ticks to absolute 20 ms deadlines without catch-up bursts.
    Paced,
}

impl TickMode {
    /// Stable lowercase name for CLI reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Headless => "headless",
            Self::Paced => "paced",
        }
    }
}

/// Reservation for one control tick on the absolute deadline schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledTick {
    /// Zero-based logical control slot.
    pub slot: u64,
    /// Absolute start deadline (ns).
    pub deadline_ns: u64,
    /// Paced slots skipped immediately before this tick.
    pub skipped_before: u64,
}

/// Timing record for one completed control tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TickRecord {
    /// Zero-based logical control slot.
    pub slot: u64,
    /// Absolute start deadline (ns).
    pub deadline_ns: u64,
    /// Measured total work duration (ns).
    pub work_duration_ns: u64,
    /// True when work exceeded the nominal 20 ms budget.
    pub budget_overrun: bool,
    /// Paced slots skipped immediately before this tick.
    pub skipped_before: u64,
}

/// Deterministic duration and deadline statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct TickTelemetry {
    samples_ns: Vec<u64>,
    missed_ticks: u64,
    skipped_ticks: u64,
    budget_overruns: u64,
}

impl Default for TickTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl TickTelemetry {
    /// Create empty telemetry.
    pub fn new() -> Self {
        Self {
            samples_ns: Vec::new(),
            missed_ticks: 0,
            skipped_ticks: 0,
            budget_overruns: 0,
        }
    }

    /// Record one tick duration and budget result.
    pub fn record(&mut self, record: TickRecord) {
        self.samples_ns.push(record.work_duration_ns);
        if record.budget_overrun {
            self.budget_overruns = self.budget_overruns.saturating_add(1);
        }
        if record.skipped_before > 0 {
            self.missed_ticks =
                self.missed_ticks.saturating_add(record.skipped_before);
            self.skipped_ticks =
                self.skipped_ticks.saturating_add(record.skipped_before);
        }
    }

    /// Number of executed ticks.
    pub fn tick_count(&self) -> usize {
        self.samples_ns.len()
    }

    /// Total paced slots missed/skipped.
    pub fn missed_ticks(&self) -> u64 {
        self.missed_ticks
    }

    /// Executed samples for replay/JSON reporting.
    pub fn samples_ns(&self) -> &[u64] {
        &self.samples_ns
    }

    /// Number of ticks whose work exceeded the nominal budget.
    pub fn budget_overruns(&self) -> u64 {
        self.budget_overruns
    }

    /// Sum of control work durations (ns).
    pub fn total_work_ns(&self) -> u64 {
        self.samples_ns.iter().copied().sum()
    }

    /// 50th percentile duration (nearest-rank), or zero when empty.
    pub fn p50_ns(&self) -> u64 {
        self.percentile_ns(50)
    }

    /// 95th percentile duration (nearest-rank), or zero when empty.
    pub fn p95_ns(&self) -> u64 {
        self.percentile_ns(95)
    }

    /// 99th percentile duration (nearest-rank), or zero when empty.
    pub fn p99_ns(&self) -> u64 {
        self.percentile_ns(99)
    }

    /// Maximum tick duration, or zero when empty.
    pub fn max_ns(&self) -> u64 {
        self.samples_ns.iter().copied().max().unwrap_or(0)
    }

    /// Nearest-rank percentile in nanoseconds.
    pub fn percentile_ns(&self, percentile: u8) -> u64 {
        if self.samples_ns.is_empty() {
            return 0;
        }
        let percentile = u64::from(percentile.clamp(1, 100));
        let mut sorted = self.samples_ns.clone();
        sorted.sort_unstable();
        let rank = (percentile * sorted.len() as u64).div_ceil(100);
        let index = rank.saturating_sub(1) as usize;
        sorted[index.min(sorted.len() - 1)]
    }
}

/// Absolute-deadline scheduler for 50 Hz control ticks.
#[derive(Debug, Clone)]
pub struct TickScheduler {
    mode: TickMode,
    period_ns: u64,
    start_ns: Option<u64>,
    next_slot: u64,
    next_deadline_ns: u64,
    skipped_total: u64,
    telemetry: TickTelemetry,
}

impl TickScheduler {
    /// Construct a scheduler with a nominal period.
    pub fn new(mode: TickMode, period_ns: u64) -> Self {
        assert!(period_ns > 0, "control period must be positive");
        Self {
            mode,
            period_ns,
            start_ns: None,
            next_slot: 0,
            next_deadline_ns: 0,
            skipped_total: 0,
            telemetry: TickTelemetry::new(),
        }
    }

    /// Construct a 50 Hz (20 ms) scheduler.
    pub fn fifty_hz(mode: TickMode) -> Self {
        Self::new(mode, 20_000_000)
    }

    /// Scheduling mode.
    pub fn mode(&self) -> TickMode {
        self.mode
    }

    /// Nominal period in nanoseconds.
    pub fn period_ns(&self) -> u64 {
        self.period_ns
    }

    /// Reserve the next tick at or after `now_ns`.
    ///
    /// Headless reservations use a logical constant-rate timeline. Paced
    /// reservations advance over any completely missed 20 ms slots, record
    /// them, and resume at the first current/future slot. No skipped slot is
    /// ever replayed as catch-up work.
    pub fn reserve(&mut self, now_ns: u64) -> ScheduledTick {
        let start = *self.start_ns.get_or_insert(now_ns);
        if self.mode == TickMode::Headless {
            let slot = self.next_slot;
            let deadline_ns =
                start.saturating_add(slot.saturating_mul(self.period_ns));
            self.next_slot = slot.saturating_add(1);
            self.next_deadline_ns =
                start.saturating_add(self.next_slot * self.period_ns);
            return ScheduledTick {
                slot,
                deadline_ns,
                skipped_before: 0,
            };
        }

        if self.next_slot == 0 {
            self.next_deadline_ns = start;
        } else if now_ns > self.next_deadline_ns {
            let late_ns = now_ns - self.next_deadline_ns;
            let skipped = late_ns.div_ceil(self.period_ns);
            if skipped > 0 {
                self.next_slot = self.next_slot.saturating_add(skipped);
                self.next_deadline_ns = self
                    .next_deadline_ns
                    .saturating_add(skipped.saturating_mul(self.period_ns));
                self.skipped_total = self.skipped_total.saturating_add(skipped);
            }
        }
        let slot = self.next_slot;
        let deadline_ns = self.next_deadline_ns;
        self.next_slot = slot.saturating_add(1);
        self.next_deadline_ns = deadline_ns.saturating_add(self.period_ns);
        let skipped_before = if slot == 0 {
            0
        } else {
            self.skipped_total
                .saturating_sub(self.telemetry.missed_ticks())
        };
        ScheduledTick {
            slot,
            deadline_ns,
            skipped_before,
        }
    }

    /// Sleep duration needed to start a reservation on time.
    pub fn wait_ns(&self, reservation: &ScheduledTick, now_ns: u64) -> u64 {
        match self.mode {
            TickMode::Headless => 0,
            TickMode::Paced => reservation.deadline_ns.saturating_sub(now_ns),
        }
    }

    /// Record measured work for a reservation.
    pub fn finish(
        &mut self,
        reservation: ScheduledTick,
        work_duration_ns: u64,
    ) -> TickRecord {
        let record = TickRecord {
            slot: reservation.slot,
            deadline_ns: reservation.deadline_ns,
            work_duration_ns,
            budget_overrun: work_duration_ns > self.period_ns,
            skipped_before: reservation.skipped_before,
        };
        self.telemetry.record(record);
        record
    }

    /// Completed-tick telemetry.
    pub fn telemetry(&self) -> &TickTelemetry {
        &self.telemetry
    }

    /// Consume and return telemetry.
    pub fn into_telemetry(self) -> TickTelemetry {
        self.telemetry
    }

    /// Total paced slots skipped so far.
    pub fn skipped_ticks(&self) -> u64 {
        self.skipped_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles_are_deterministic() {
        let mut telemetry = TickTelemetry::new();
        for (slot, duration) in
            [5_000_000, 1_000_000, 4_000_000, 2_000_000, 3_000_000]
                .into_iter()
                .enumerate()
        {
            telemetry.record(TickRecord {
                slot: slot as u64,
                deadline_ns: slot as u64 * 20_000_000,
                work_duration_ns: duration,
                budget_overrun: duration > 20_000_000,
                skipped_before: 0,
            });
        }
        assert_eq!(telemetry.p50_ns(), 3_000_000);
        assert_eq!(telemetry.p95_ns(), 5_000_000);
        assert_eq!(telemetry.p99_ns(), 5_000_000);
        assert_eq!(telemetry.max_ns(), 5_000_000);
        assert_eq!(telemetry.budget_overruns(), 0);
    }

    #[test]
    fn headless_mode_never_sleeps_and_counts_budget_overruns() {
        let mut scheduler = TickScheduler::fifty_hz(TickMode::Headless);
        let first = scheduler.reserve(1_000_000_000);
        assert_eq!(scheduler.wait_ns(&first, 1_000_000_000), 0);
        scheduler.finish(first, 25_000_000);
        let second = scheduler.reserve(1_025_000_000);
        scheduler.finish(second, 5_000_000);

        assert_eq!(second.slot, 1);
        assert_eq!(second.deadline_ns, 1_020_000_000);
        assert_eq!(scheduler.telemetry().missed_ticks(), 0);
        assert_eq!(scheduler.telemetry().budget_overruns(), 1);
        assert_eq!(scheduler.telemetry().p50_ns(), 5_000_000);
    }

    #[test]
    fn paced_mode_skips_multiple_slots_and_never_catches_up() {
        let mut scheduler = TickScheduler::fifty_hz(TickMode::Paced);
        let first = scheduler.reserve(1_000_000_000);
        scheduler.finish(first, 20_000_000);

        // Slots 1..=4 were due at 20, 40, 60, and 80 ms. Arriving at 85 ms
        // skips all four and waits for slot 5 at 100 ms.
        let resumed = scheduler.reserve(1_085_000_000);
        assert_eq!(resumed.slot, 5);
        assert_eq!(resumed.deadline_ns, 1_100_000_000);
        assert_eq!(resumed.skipped_before, 4);
        assert_eq!(scheduler.wait_ns(&resumed, 1_085_000_000), 15_000_000);
        scheduler.finish(resumed, 5_000_000);
        assert_eq!(scheduler.telemetry().missed_ticks(), 4);

        let next = scheduler.reserve(1_085_000_000);
        assert_eq!(next.slot, 6);
        assert_eq!(next.deadline_ns, 1_120_000_000);
        assert_eq!(next.skipped_before, 0);
        assert_eq!(scheduler.wait_ns(&next, 1_085_000_000), 35_000_000);
    }

    #[test]
    fn any_late_paced_start_skips_its_deadline_slot() {
        let mut scheduler = TickScheduler::fifty_hz(TickMode::Paced);
        scheduler.reserve(1_000_000_000);
        let late = scheduler.reserve(1_025_000_000);
        assert_eq!(late.slot, 2);
        assert_eq!(late.deadline_ns, 1_040_000_000);
        assert_eq!(late.skipped_before, 1);
        assert_eq!(scheduler.wait_ns(&late, 1_025_000_000), 15_000_000);
    }
}
