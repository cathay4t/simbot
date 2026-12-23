//! Single-owner 50 Hz control loop, safety write path, and run telemetry.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use simbot_core::{
    config::{ConfigBundle, ControlConfig, SafetyConfig, SimulationConfig},
    contracts::{
        ArmSide, EndEffectorPose, HandSynergy, PolicyAction, PolicyObservation,
        SkillGoal, SkillKind, SkillParams, SkillPhase, SkillStatus, StopReason,
    },
    control::{
        ControlConsumer, ControlEvent, ControlHandle, ControlResetGuard,
    },
    policy::{Policy, PolicyError},
    safety::{PlantActuator, PlantLimits, SafetyFault, SafetyLayer},
    skill::{SkillError, SkillEvent, SkillFailure, SkillManager},
    state_hash::state_hash_hex,
    telemetry::{ScheduledTick, TickMode, TickScheduler, TickTelemetry},
};
use thiserror::Error;

use crate::{
    ffi::{BIAS_AFFINE, MujocoModel},
    model::{World, WorldError},
    policy::ScriptedPolicy,
    state::StateSnapshot,
    viewer::{SnapshotSlot, ViewerControl},
};

/// Runtime initialization or control-loop failure.
#[derive(Debug, Error)]
pub enum ControlRuntimeError {
    /// Scene loading or stepping failed.
    #[error(transparent)]
    World(#[from] WorldError),
    /// Scripted policy setup or inference failed.
    #[error(transparent)]
    Policy(#[from] PolicyError),
    /// Goal validation/submission failed.
    #[error(transparent)]
    Skill(#[from] SkillError),
    /// Plant bounds were invalid.
    #[error("invalid plant: {0}")]
    InvalidPlant(String),
    /// The loaded scene is not a valid runtime robot scene.
    #[error("runtime scene rejected by no-cheat audit: {0}")]
    Audit(String),
    /// Timing configuration is invalid.
    #[error("invalid timing configuration: {0}")]
    InvalidTiming(String),
    /// A required measured state value is absent.
    #[error("missing runtime state: {0}")]
    MissingState(String),
}

/// Options for one control-loop run.
#[derive(Debug, Clone)]
pub struct ControlRunOptions {
    /// Headless fast mode or paced real-time mode.
    pub mode: TickMode,
    /// Maximum normal control ticks; a post-step safety fault may add one
    /// emergency safe-hold tick.
    pub max_ticks: usize,
    /// Stop after queued goals complete (plus optional idle hold ticks).
    pub stop_when_idle: bool,
    /// Extra safe hold ticks after the Skill Layer becomes idle.
    pub idle_hold_ticks: usize,
}

impl ControlRunOptions {
    /// Run a bounded number of ticks, useful for paced timing checks.
    pub fn ticks(mode: TickMode, max_ticks: usize) -> Self {
        Self {
            mode,
            max_ticks,
            stop_when_idle: false,
            idle_hold_ticks: 0,
        }
    }

    /// Run a goal sequence to measured completion with safe hold tails.
    pub fn until_idle(mode: TickMode, max_ticks: usize) -> Self {
        Self {
            mode,
            max_ticks,
            stop_when_idle: true,
            idle_hold_ticks: 5,
        }
    }
}

/// Measured result of one control-loop run.
#[derive(Debug, Clone)]
pub struct ControlRunReport {
    /// Requested control mode.
    pub mode: TickMode,
    /// Executed control ticks.
    pub ticks: usize,
    /// Simulation time after the run (s).
    pub sim_time_s: f64,
    /// Physics sequence after the run.
    pub final_sequence: u64,
    /// Timing/telemetry statistics.
    pub telemetry: TickTelemetry,
    /// Stable SHA-256 hex digest of the final physical state.
    pub final_state_hash: String,
    /// Final cube center position (m).
    pub final_cube_position_m: [f64; 3],
    /// Maximum contact force observed at tick boundaries (N).
    pub max_contact_force_n: f64,
    /// Bodies involved in the strongest observed contact, for diagnostics.
    pub max_contact_pair: Option<(String, String)>,
    /// Maximum penetration observed at tick boundaries (m).
    pub max_penetration_m: f64,
    /// Safety faults (unique, including latched faults).
    pub safety_faults: Vec<SafetyFault>,
    /// Skill lifecycle events emitted during this run.
    pub skill_events: Vec<SkillEvent>,
    /// Number of supplied goals that reached `Done`.
    pub completed_goals: usize,
    /// Number of supplied goals that reached `Failed`.
    pub failed_goals: usize,
    /// Number of supplied goals that were rejected.
    pub rejected_goals: usize,
    /// All physical values at the final boundary are finite.
    pub all_finite: bool,
    /// Structural no-cheat audit passed.
    pub runtime_audit_passed: bool,
    /// Cube actuators discovered in the model (must be zero).
    pub cube_actuators: usize,
    /// Passive-environment actuators discovered in the model (must be zero).
    pub environment_actuators: usize,
    /// Low-level control vector writes (one per executed tick).
    pub control_writes: u64,
    /// Extra safety-authority ticks executed to hold after post-step faults.
    pub emergency_hold_ticks: usize,
    /// Direct `qpos` writes during runtime control (must be zero). Cube
    /// scramble setup is counted separately in `setup_qpos_writes`.
    pub qpos_writes: u64,
    /// Direct setup-only `qpos` writes from the initial cube scramble.
    pub setup_qpos_writes: u64,
    /// Static `qvel` API-audit result (must be zero; no writer is exposed).
    pub qvel_writes: u64,
    /// Latched stop reason, when present.
    pub stop_reason: Option<StopReason>,
    /// Overall M4 run acceptance flag.
    pub passed: bool,
}

/// Runtime state shared with a background daemon's IPC/status layer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ControlDaemonStatus {
    /// Executed control ticks since the daemon started.
    pub ticks: u64,
    /// Physics sequence after the last executed tick.
    pub sequence: u64,
    /// Simulation time in seconds after the last executed tick.
    pub sim_time_s: f64,
    /// True while the desktop viewer has paused stepping.
    pub paused: bool,
    /// True while a safety fault or stop is latched.
    pub faulted: bool,
    /// Active skill goal id, when any.
    pub active_goal_id: Option<u64>,
    /// Active skill kind, when any.
    pub active_skill: Option<SkillKind>,
    /// Active skill phase, when any.
    pub active_phase: Option<SkillPhase>,
    /// Number of queued skill goals behind the active goal.
    pub queued_goals: usize,
    /// Measured cube center position (m).
    pub cube_position_m: [f64; 3],
    /// Measured cube linear speed (m/s).
    pub cube_speed_m_s: f64,
    /// Active hand/cube contacts at the last tick boundary.
    pub hand_cube_contacts: usize,
    /// Maximum contact force at the last tick boundary (N).
    pub max_contact_force_n: f64,
    /// Maximum contact penetration at the last tick boundary (m).
    pub max_penetration_m: f64,
    /// Latched safety faults.
    pub safety_faults: Vec<SafetyFault>,
    /// Latched stop reason, when present.
    pub stop_reason: Option<StopReason>,
    /// All physical values were finite at the last tick boundary.
    pub all_finite: bool,
}

/// Optional viewer publication/control settings for a daemon run.
pub struct ControlDaemonViewer {
    /// Non-blocking latest-wins snapshot slot consumed by the viewer.
    pub slot: SnapshotSlot,
    /// Shared pause/step/friction control owned by the viewer UI.
    pub control: Arc<ViewerControl>,
    /// Dedicated immutable model copy matching the physics model layout.
    pub render_model: Arc<MujocoModel>,
    /// Target snapshot publishing rate in hertz.
    pub target_fps: u32,
}

impl std::fmt::Debug for ControlDaemonViewer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ControlDaemonViewer")
            .field("slot", &self.slot)
            .field("control", &self.control)
            .field("target_fps", &self.target_fps)
            .finish_non_exhaustive()
    }
}

/// Options for a continuous background control loop.
#[derive(Debug)]
pub struct ControlDaemonOptions {
    /// Timing mode. Daemons use paced 50 Hz; tests may use headless speed.
    pub mode: TickMode,
    /// Setting this flag requests a graceful loop exit.
    pub shutdown: Arc<AtomicBool>,
    /// Status shared with the daemon IPC/status layer.
    pub status: Arc<Mutex<ControlDaemonStatus>>,
    /// Optional desktop viewer publication settings.
    pub viewer: Option<ControlDaemonViewer>,
}

/// Measured summary of one daemon control-loop run.
#[derive(Debug, Clone)]
pub struct ControlDaemonReport {
    /// Executed control ticks.
    pub ticks: u64,
    /// Simulation time after the run (s).
    pub sim_time_s: f64,
    /// Physics sequence after the run.
    pub final_sequence: u64,
    /// Stable SHA-256 hex digest of the final physical state.
    pub final_state_hash: String,
    /// Final cube center position (m).
    pub final_cube_position_m: [f64; 3],
    /// Maximum contact force observed at tick boundaries (N).
    pub max_contact_force_n: f64,
    /// Maximum penetration observed at tick boundaries (m).
    pub max_penetration_m: f64,
    /// Safety faults (unique, including latched faults).
    pub safety_faults: Vec<SafetyFault>,
    /// Number of goals that reached `Done`.
    pub completed_goals: usize,
    /// Number of goals that reached `Failed`.
    pub failed_goals: usize,
    /// Number of goals that were rejected.
    pub rejected_goals: usize,
    /// All physical values at the final boundary are finite.
    pub all_finite: bool,
    /// Structural no-cheat audit passed.
    pub runtime_audit_passed: bool,
    /// Cube actuators discovered in the model (must be zero).
    pub cube_actuators: usize,
    /// Passive-environment actuators discovered in the model (must be zero).
    pub environment_actuators: usize,
    /// Low-level control vector writes (one per executed tick).
    pub control_writes: u64,
    /// Extra safety-authority ticks executed to hold after post-step faults.
    pub emergency_hold_ticks: u64,
    /// Direct `qpos` writes during runtime control (must be zero). Cube
    /// scramble setup is counted separately in `setup_qpos_writes`.
    pub qpos_writes: u64,
    /// Direct setup-only `qpos` writes from the initial cube scramble.
    pub setup_qpos_writes: u64,
    /// Static `qvel` API-audit result (must be zero; no writer is exposed).
    pub qvel_writes: u64,
    /// Latched stop reason, when present.
    pub stop_reason: Option<StopReason>,
}

/// One MuJoCo world plus all M4 control components on a single owning thread.
pub struct ControlRuntime {
    world: World,
    policy: ScriptedPolicy,
    skill_manager: SkillManager,
    safety: SafetyLayer,
    handle: ControlHandle,
    consumer: ControlConsumer,
    stop_guard: ControlResetGuard,
    plant: PlantLimits,
    home_controls: Vec<f64>,
    blocked_contact_force_n: f64,
    motion_blocked: bool,
    physics_substeps: usize,
    control_dt_s: f64,
    last_action: Option<PolicyAction>,
    idle_hand_targets: [HandSynergy; 2],
}

impl std::fmt::Debug for ControlRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ControlRuntime")
            .field("world", &self.world)
            .field("policy", &self.policy)
            .field("plant", &self.plant)
            .field("control_dt_s", &self.control_dt_s)
            .finish()
    }
}

impl ControlRuntime {
    /// Load a world and construct all control layers from validated configs.
    pub fn load(
        scene_path: impl AsRef<std::path::Path>,
        seed: u64,
        config: &ConfigBundle,
    ) -> Result<Self, ControlRuntimeError> {
        let simulation = config.simbot.simulation.clone();
        validate_runtime_config(
            &simulation,
            &config.control,
            &config.control.safety,
        )?;
        if simulation.control_hz == 0 {
            return Err(ControlRuntimeError::InvalidTiming(
                "control_hz must be greater than zero".to_owned(),
            ));
        }
        let control_dt_s = 1.0 / f64::from(simulation.control_hz);
        let world = World::load_scene(scene_path, seed)?;
        let model_duration_s =
            world.model().timestep() * f64::from(simulation.physics_hz);
        if (model_duration_s - 1.0).abs() > 1.0e-9 {
            return Err(ControlRuntimeError::InvalidTiming(format!(
                "model timestep {:.9} s is incompatible with {} Hz physics",
                world.model().timestep(),
                simulation.physics_hz
            )));
        }
        if !world.robot_present() {
            return Err(ControlRuntimeError::InvalidPlant(
                "runtime scene has no robot".to_owned(),
            ));
        }
        let audit = world.audit_runtime_scene();
        if !audit.passes_runtime_contract() {
            return Err(ControlRuntimeError::Audit(format!("{audit:?}")));
        }
        let policy = ScriptedPolicy::from_model(
            world.model(),
            &config.control,
            control_dt_s,
        )?;
        let plant = build_plant_limits(world.model(), &config.control)?;
        plant.validate().map_err(|fault| {
            ControlRuntimeError::InvalidPlant(fault.to_string())
        })?;
        let home_controls = world.home_controls();
        let skill_manager = SkillManager::from_config(
            config.skills.clone(),
            &config.control.limits,
            &config.control.safety,
            control_dt_s,
        );
        let safety = SafetyLayer::new(config.control.clone());
        let (handle, consumer, stop_guard) = ControlHandle::split(256);
        Ok(Self {
            world,
            policy,
            skill_manager,
            safety,
            handle,
            consumer,
            stop_guard,
            plant,
            home_controls,
            blocked_contact_force_n: config
                .control
                .safety
                .blocked_contact_force_n,
            motion_blocked: false,
            physics_substeps: simulation.physics_substeps as usize,
            control_dt_s,
            last_action: None,
            idle_hand_targets: [HandSynergy::Open; 2],
        })
    }

    /// Non-owning handle for Task/worker threads.
    pub fn handle(&self) -> ControlHandle {
        self.handle.clone()
    }

    /// Read-only access to the latest physical snapshot.
    pub fn snapshot(&self) -> StateSnapshot {
        self.world.snapshot()
    }

    /// Read-only access to the world metadata/audit.
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Apply a seeded legal scramble before the first tick.
    ///
    /// This is a setup operation for the background daemon. It returns the
    /// applied scramble for logging and reproducibility. Calling it after
    /// the world has stepped is rejected.
    pub fn scramble_cube_for_setup(
        &mut self,
        seed: u64,
    ) -> Result<crate::scramble::CubeScramble, ControlRuntimeError> {
        Ok(self.world.scramble_cube_for_setup(seed)?)
    }

    /// Clear latched safety and skill stops explicitly.
    pub fn clear_faults(&mut self) {
        self.safety.clear_faults();
        self.skill_manager.clear_stop();
        self.skill_manager.set_robot_faulted(false);
        self.skill_manager.clear_rotation_history();
        self.stop_guard.clear_stop();
        self.policy.reset();
        self.last_action = None;
        self.motion_blocked = false;
        self.idle_hand_targets = [HandSynergy::Open; 2];
    }

    /// Submit a sequence into the trusted SkillManager, then run to idle.
    pub fn run_goals(
        &mut self,
        goals: Vec<SkillGoal>,
        options: ControlRunOptions,
    ) -> Result<ControlRunReport, ControlRuntimeError> {
        let snapshot = self.world.snapshot();
        let expected_ids: Vec<u64> = goals.iter().map(|goal| goal.id).collect();
        for goal in goals {
            self.skill_manager.submit(goal, 0, &snapshot)?;
        }
        self.run_inner(options, &expected_ids)
    }

    /// Run a bounded/idle interval, consuming any goals submitted through the
    /// non-blocking [`ControlHandle`].
    pub fn run(
        &mut self,
        options: ControlRunOptions,
    ) -> Result<ControlRunReport, ControlRuntimeError> {
        self.run_inner(options, &[])
    }

    fn run_inner(
        &mut self,
        options: ControlRunOptions,
        expected_ids: &[u64],
    ) -> Result<ControlRunReport, ControlRuntimeError> {
        if options.max_ticks == 0 {
            return Err(ControlRuntimeError::InvalidTiming(
                "max_ticks must be greater than zero".to_owned(),
            ));
        }
        let period_ns = duration_ns(self.control_dt_s);
        let mut scheduler = TickScheduler::new(options.mode, period_ns);
        let run_start = Instant::now();
        let control_writes_before = self.world.control_write_count();
        let mut state = RunAccumulator::new(self.world.snapshot());
        let mut skill_events = Vec::new();
        let mut idle_ticks = 0usize;
        let mut executed_ticks = 0usize;
        let mut emergency_hold_pending = false;

        while executed_ticks < options.max_ticks || emergency_hold_pending {
            let tick_index = executed_ticks;
            executed_ticks += 1;
            let latched_at_tick_start = self.safety.is_latched();
            let emergency_tick = emergency_hold_pending;
            if emergency_tick {
                state.emergency_hold_ticks =
                    state.emergency_hold_ticks.saturating_add(1);
            }
            let now_ns =
                run_start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            let reservation = scheduler.reserve(now_ns);
            let wait_ns = scheduler.wait_ns(&reservation, now_ns);
            if wait_ns > 0 {
                std::thread::sleep(Duration::from_nanos(wait_ns));
            }
            let logical_ms =
                (reservation.slot as f64 * self.control_dt_s * 1000.0).round()
                    as u64;
            let outcome =
                self.run_tick(tick_index, reservation, logical_ms, &mut state)?;
            scheduler.finish(reservation, outcome.work_ns);
            skill_events.extend(outcome.events);
            emergency_hold_pending = outcome.new_emergency_hold;

            if latched_at_tick_start
                || emergency_tick
                || (outcome.decision_safe_hold && self.safety.is_latched())
            {
                break;
            }
            if emergency_hold_pending {
                idle_ticks = 0;
                continue;
            }
            let handle_idle = self.consumer.stop_reason().is_none()
                && self.skill_manager.is_idle();
            if options.stop_when_idle && handle_idle {
                idle_ticks += 1;
                if idle_ticks >= options.idle_hold_ticks.saturating_add(1) {
                    break;
                }
            } else {
                idle_ticks = 0;
            }
        }

        let telemetry = scheduler.into_telemetry();
        let audit = self.world.audit_runtime_scene();
        let completed_done_ids = completed_goal_ids(&skill_events);
        let accepted_ids = accepted_goal_ids(&skill_events);
        let required_ids: Vec<u64> = if expected_ids.is_empty() {
            accepted_ids
        } else {
            expected_ids.to_vec()
        };
        let completed_done_count = required_ids
            .iter()
            .filter(|id| completed_done_ids.contains(id))
            .count();
        let final_snapshot = &state.final_snapshot;
        let final_hash = state_hash_hex(final_snapshot);
        let control_writes = self
            .world
            .control_write_count()
            .saturating_sub(control_writes_before);
        let security_passed = state.all_finite
            && audit.passes_runtime_contract()
            && state.reported_faults.is_empty()
            && self.world.qpos_write_count() == 0
            && self.world.qvel_write_count() == 0
            && control_writes == telemetry.tick_count() as u64;
        let stopped = self.safety.stop_reason().is_some();
        let goals_passed = stopped
            || required_ids.is_empty()
            || completed_done_count == required_ids.len();
        let skill_failures_ok =
            stopped || (state.failed_goals == 0 && state.rejected_goals == 0);
        let passed = security_passed && goals_passed && skill_failures_ok;

        Ok(ControlRunReport {
            mode: options.mode,
            ticks: telemetry.tick_count(),
            sim_time_s: final_snapshot.sim_time,
            final_sequence: final_snapshot.sequence,
            telemetry,
            final_state_hash: final_hash,
            final_cube_position_m: final_snapshot.cube.position_m,
            max_contact_force_n: state.max_contact_force_n,
            max_contact_pair: state.max_contact_pair.clone(),
            max_penetration_m: state.max_penetration_m,
            safety_faults: state.reported_faults.clone(),
            skill_events,
            completed_goals: completed_done_count,
            failed_goals: state.failed_goals,
            rejected_goals: state.rejected_goals,
            all_finite: state.all_finite,
            runtime_audit_passed: audit.passes_runtime_contract(),
            cube_actuators: audit.cube_actuators,
            environment_actuators: audit.environment_actuators,
            control_writes,
            emergency_hold_ticks: state.emergency_hold_ticks,
            qpos_writes: self.world.qpos_write_count(),
            setup_qpos_writes: self.world.setup_qpos_write_count(),
            qvel_writes: self.world.qvel_write_count(),
            stop_reason: self.safety.stop_reason().cloned(),
            passed,
        })
    }

    /// Run the control loop continuously until `shutdown` is requested.
    ///
    /// This is the background-robot entry point used by `simbot up`: goals
    /// arrive through the runtime's [`ControlHandle`], skill/safety events are
    /// published back through the same handle, and optional viewer snapshots
    /// are published through a non-blocking latest-wins slot. Unlike a bounded
    /// run, a latched safety fault keeps ticking in safe hold instead of
    /// returning; `shutdown` is the only normal exit.
    pub fn run_daemon(
        &mut self,
        options: ControlDaemonOptions,
    ) -> Result<ControlDaemonReport, ControlRuntimeError> {
        let period_ns = duration_ns(self.control_dt_s);
        let mut scheduler = TickScheduler::new(options.mode, period_ns);
        let run_start = Instant::now();
        let control_writes_before = self.world.control_write_count();
        let mut state = RunAccumulator::new(self.world.snapshot());
        let mut executed_ticks = 0u64;
        let mut emergency_hold_pending = false;
        let publish_every = options
            .viewer
            .as_ref()
            .map(|viewer| {
                let control_hz = 1.0 / self.control_dt_s;
                let fps = f64::from(viewer.target_fps.max(1));
                ((control_hz / fps).round() as u64).max(1)
            })
            .unwrap_or(1);
        let mut next_publish_tick = 1u64;

        while !options.shutdown.load(Ordering::Relaxed) {
            let now_ns =
                run_start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            let reservation = scheduler.reserve(now_ns);
            let wait_ns = scheduler.wait_ns(&reservation, now_ns);
            if wait_ns > 0 {
                std::thread::sleep(Duration::from_nanos(wait_ns));
            }
            if options.shutdown.load(Ordering::Relaxed) {
                break;
            }
            let logical_ms =
                (reservation.slot as f64 * self.control_dt_s * 1000.0).round()
                    as u64;

            let mut paused = false;
            let mut step_requested = false;
            if let Some(viewer) = &options.viewer {
                for (geom, friction) in viewer.control.take_friction_edits() {
                    let _ = self.world.set_geom_friction(geom, friction);
                }
                paused = viewer.control.paused();
                step_requested = paused && viewer.control.take_step_request();
            }
            if paused && !step_requested {
                update_daemon_status(
                    &options.status,
                    &self.skill_manager,
                    &self.safety,
                    &state,
                    executed_ticks,
                    true,
                );
                continue;
            }

            let emergency_tick = emergency_hold_pending;
            if emergency_tick {
                state.emergency_hold_ticks =
                    state.emergency_hold_ticks.saturating_add(1);
            }
            let outcome = self.run_tick(
                executed_ticks as usize,
                reservation,
                logical_ms,
                &mut state,
            )?;
            executed_ticks = executed_ticks.saturating_add(1);
            emergency_hold_pending = outcome.new_emergency_hold;

            if let Some(viewer) = &options.viewer
                && executed_ticks >= next_publish_tick
            {
                let snapshot = self.world.render_snapshot_with_model(
                    Arc::clone(&viewer.render_model),
                )?;
                let _ = viewer.slot.publish_try(snapshot);
                next_publish_tick =
                    executed_ticks.saturating_add(publish_every);
            }

            update_daemon_status(
                &options.status,
                &self.skill_manager,
                &self.safety,
                &state,
                executed_ticks,
                false,
            );
        }

        update_daemon_status(
            &options.status,
            &self.skill_manager,
            &self.safety,
            &state,
            executed_ticks,
            false,
        );
        let final_snapshot = &state.final_snapshot;
        let audit = self.world.audit_runtime_scene();
        let final_hash = state_hash_hex(final_snapshot);
        let control_writes = self
            .world
            .control_write_count()
            .saturating_sub(control_writes_before);
        Ok(ControlDaemonReport {
            ticks: executed_ticks,
            sim_time_s: final_snapshot.sim_time,
            final_sequence: final_snapshot.sequence,
            final_state_hash: final_hash,
            final_cube_position_m: final_snapshot.cube.position_m,
            max_contact_force_n: state.max_contact_force_n,
            max_penetration_m: state.max_penetration_m,
            safety_faults: state.reported_faults.clone(),
            completed_goals: state.completed_goals,
            failed_goals: state.failed_goals,
            rejected_goals: state.rejected_goals,
            all_finite: state.all_finite,
            runtime_audit_passed: audit.passes_runtime_contract(),
            cube_actuators: audit.cube_actuators,
            environment_actuators: audit.environment_actuators,
            control_writes,
            emergency_hold_ticks: state.emergency_hold_ticks as u64,
            qpos_writes: self.world.qpos_write_count(),
            setup_qpos_writes: self.world.setup_qpos_write_count(),
            qvel_writes: self.world.qvel_write_count(),
            stop_reason: self.safety.stop_reason().cloned(),
        })
    }

    fn run_tick(
        &mut self,
        tick_index: usize,
        reservation: ScheduledTick,
        logical_ms: u64,
        state: &mut RunAccumulator,
    ) -> Result<TickOutcome, ControlRuntimeError> {
        let tick_start = Instant::now();
        let snapshot_captured_at = Instant::now();
        let snapshot = self.world.snapshot();
        state.observe(&snapshot);

        if let Some(reason) = self.consumer.stop_reason() {
            self.safety.request_stop(reason.clone());
            self.skill_manager
                .request_stop(format!("handle stop: {reason:?}"), logical_ms);
        }
        self.skill_manager
            .set_robot_faulted(self.safety.is_latched());
        if let Some(goal) = self.consumer.take_goal() {
            // Rejections are emitted into the SkillManager event stream
            // and drained below on the same tick.
            let _ = self.skill_manager.submit(goal, logical_ms, &snapshot);
        }
        self.update_motion_block(&snapshot, logical_ms);

        let mut tick_events = self.skill_manager.drain_events();
        let skill_step = self.skill_manager.step(logical_ms, &snapshot);
        tick_events.extend(skill_step.events);

        for event in &tick_events {
            match event.status {
                SkillStatus::Done => {
                    state.completed_goals =
                        state.completed_goals.saturating_add(1);
                }
                SkillStatus::Failed => {
                    state.failed_goals = state.failed_goals.saturating_add(1);
                }
                SkillStatus::Rejected => {
                    state.rejected_goals =
                        state.rejected_goals.saturating_add(1);
                }
                SkillStatus::Accepted | SkillStatus::Running => {}
            }
            if let Some(SkillFailure::Stalled { stalled_ms }) = &event.failure {
                self.safety.report_skill_stall(event.goal_id, *stalled_ms);
            }
            self.consumer
                .publish_event(ControlEvent::Skill(event.clone()));
        }
        if let Some(last) = tick_events.last() {
            state.last_event_was_stop = last.status == SkillStatus::Failed
                && matches!(last.failure, Some(SkillFailure::Stopped(_)));
        }

        let command = if let Some(command) = skill_step.command {
            self.idle_hand_targets = command.target_hand;
            command
        } else {
            self.policy.hold_pose_command(
                reservation.slot,
                0,
                self.idle_hand_targets,
            )
        };
        let observation = PolicyObservation {
            snapshot: snapshot.clone(),
            command,
            last_action: self.last_action.clone(),
            dt_s: self.control_dt_s,
            first_tick: tick_index == 0,
        };
        let policy_action = match self.policy.infer(&observation) {
            Ok(action) => Some(action),
            Err(error) => {
                self.safety
                    .latch_fault(SafetyFault::PolicyError(error.to_string()));
                None
            }
        };
        let decision = self.safety.evaluate(
            &snapshot,
            policy_action.as_ref(),
            snapshot_captured_at.elapsed().as_secs_f64() * 1000.0,
            self.control_dt_s,
            &self.home_controls,
            &self.plant,
        );
        self.record_safety_faults(&decision.faults, &mut state.reported_faults);
        if decision.safe_hold && !state.last_event_was_stop {
            let reason = if let Some(stop) = &decision.stop_reason {
                format!("safety stop: {stop:?}")
            } else {
                format!("safety hold: {:?}", decision.faults)
            };
            self.skill_manager.request_stop(reason, logical_ms);
        }

        self.world.write_controls(&decision.controls)?;
        self.world.step_n(self.physics_substeps);
        let final_snapshot = self.world.snapshot();
        state.observe(&final_snapshot);
        state.final_snapshot = final_snapshot;

        let post_faults =
            self.safety
                .inspect_state(&state.final_snapshot, 0.0, &self.plant);
        let reported_before = state.reported_faults.len();
        self.record_safety_faults(&post_faults, &mut state.reported_faults);
        for fault in &post_faults {
            self.safety.latch_fault(fault.clone());
        }
        let new_post_fault = state.reported_faults.len() > reported_before;
        let mut new_emergency_hold = false;
        if new_post_fault && !decision.safe_hold {
            let reason = format!("post-step safety hold: {:?}", post_faults);
            self.skill_manager.request_stop(reason, logical_ms);
            new_emergency_hold = true;
        }

        let applied_action = PolicyAction {
            controls: decision.controls.clone(),
            desired_joint_positions_rad: policy_action
                .as_ref()
                .map(|action| action.desired_joint_positions_rad.clone())
                .unwrap_or_else(|| decision.controls.clone()),
            estimated_torques_nm: policy_action
                .as_ref()
                .map(|action| action.estimated_torques_nm.clone())
                .unwrap_or_else(|| vec![0.0; decision.controls.len()]),
        };
        self.last_action = Some(applied_action);

        let work_ns =
            tick_start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        Ok(TickOutcome {
            events: tick_events,
            work_ns,
            decision_safe_hold: decision.safe_hold,
            new_emergency_hold,
        })
    }

    fn record_safety_faults(
        &self,
        faults: &[SafetyFault],
        reported: &mut Vec<SafetyFault>,
    ) {
        for fault in faults {
            if !reported.contains(fault) {
                reported.push(fault.clone());
                self.consumer
                    .publish_event(ControlEvent::Safety(fault.clone()));
            }
        }
    }

    fn update_motion_block(&mut self, snapshot: &StateSnapshot, now_ms: u64) {
        let active = !self.skill_manager.is_idle();
        let hand_contact = snapshot.contacts.iter().any(contact_is_hand_cube);
        let threshold = self.blocked_contact_force_n;
        let release_threshold = threshold * 0.85;
        let blocked = active
            && hand_contact
            && if self.motion_blocked {
                snapshot.max_contact_force_n >= release_threshold
            } else {
                snapshot.max_contact_force_n >= threshold
            };
        if blocked != self.motion_blocked {
            self.skill_manager.set_motion_blocked(blocked, now_ms);
            self.motion_blocked = blocked;
        }
    }
}

struct RunAccumulator {
    all_finite: bool,
    max_contact_force_n: f64,
    max_contact_pair: Option<(String, String)>,
    max_penetration_m: f64,
    reported_faults: Vec<SafetyFault>,
    completed_goals: usize,
    failed_goals: usize,
    rejected_goals: usize,
    last_event_was_stop: bool,
    final_snapshot: StateSnapshot,
    emergency_hold_ticks: usize,
}

impl RunAccumulator {
    fn new(initial_snapshot: StateSnapshot) -> Self {
        Self {
            all_finite: true,
            max_contact_force_n: 0.0,
            max_contact_pair: None,
            max_penetration_m: 0.0,
            reported_faults: Vec::new(),
            completed_goals: 0,
            failed_goals: 0,
            rejected_goals: 0,
            last_event_was_stop: false,
            final_snapshot: initial_snapshot,
            emergency_hold_ticks: 0,
        }
    }

    fn observe(&mut self, snapshot: &StateSnapshot) {
        self.all_finite &= snapshot.finite;
        self.max_contact_force_n =
            self.max_contact_force_n.max(snapshot.max_contact_force_n);
        update_contact_pair(
            snapshot,
            &mut self.max_contact_force_n,
            &mut self.max_contact_pair,
        );
        self.max_penetration_m =
            self.max_penetration_m.max(snapshot.max_penetration_m);
    }
}

struct TickOutcome {
    events: Vec<SkillEvent>,
    work_ns: u64,
    decision_safe_hold: bool,
    new_emergency_hold: bool,
}

fn update_daemon_status(
    status: &Arc<Mutex<ControlDaemonStatus>>,
    skill_manager: &SkillManager,
    safety: &SafetyLayer,
    state: &RunAccumulator,
    ticks: u64,
    paused: bool,
) {
    let Ok(mut guard) = status.lock() else {
        return;
    };
    let snapshot = &state.final_snapshot;
    let (active_skill, active_phase) = match skill_manager.active_skill() {
        Some((skill, phase)) => (Some(skill), Some(phase)),
        None => (None, None),
    };
    *guard = ControlDaemonStatus {
        ticks,
        sequence: snapshot.sequence,
        sim_time_s: snapshot.sim_time,
        paused,
        faulted: safety.is_latched(),
        active_goal_id: skill_manager.active_goal_id(),
        active_skill,
        active_phase,
        queued_goals: skill_manager.queued_goals(),
        cube_position_m: snapshot.cube.position_m,
        cube_speed_m_s: snapshot.cube_speed_m_s(),
        hand_cube_contacts: snapshot
            .contacts
            .iter()
            .filter(|contact| contact_is_hand_cube(contact))
            .count(),
        max_contact_force_n: snapshot.max_contact_force_n,
        max_penetration_m: snapshot.max_penetration_m,
        safety_faults: safety.latched_faults().to_vec(),
        stop_reason: safety.stop_reason().cloned(),
        all_finite: snapshot.finite,
    };
}

fn contact_is_hand_cube(contact: &simbot_core::state::ContactSummary) -> bool {
    let hand = |body: &Option<String>| {
        body.as_deref().is_some_and(|name| {
            name.starts_with("left_") || name.starts_with("right_")
        })
    };
    let cube =
        |body: &Option<String>| body.as_deref().is_some_and(is_cube_body_name);
    (hand(&contact.body1) && cube(&contact.body2))
        || (hand(&contact.body2) && cube(&contact.body1))
}

fn is_cube_body_name(name: &str) -> bool {
    name == "core"
        || name.contains("cube")
        || name.split('_').all(|token| {
            matches!(token, "pX" | "nX" | "pY" | "nY" | "pZ" | "nZ")
        })
}

fn completed_goal_ids(events: &[SkillEvent]) -> Vec<u64> {
    let mut ids = Vec::new();
    for event in events {
        if event.status == SkillStatus::Done && !ids.contains(&event.goal_id) {
            ids.push(event.goal_id);
        }
    }
    ids
}

fn accepted_goal_ids(events: &[SkillEvent]) -> Vec<u64> {
    let mut ids = Vec::new();
    for event in events {
        if event.status == SkillStatus::Accepted
            && !ids.contains(&event.goal_id)
        {
            ids.push(event.goal_id);
        }
    }
    ids
}

fn update_contact_pair(
    snapshot: &StateSnapshot,
    max_force: &mut f64,
    pair: &mut Option<(String, String)>,
) {
    for contact in &snapshot.contacts {
        if contact.total_force_n >= *max_force && contact.total_force_n > 0.0 {
            *max_force = contact.total_force_n;
            *pair = Some((
                contact
                    .body1
                    .clone()
                    .unwrap_or_else(|| "unknown".to_owned()),
                contact
                    .body2
                    .clone()
                    .unwrap_or_else(|| "unknown".to_owned()),
            ));
        }
    }
}

fn build_plant_limits(
    model: &MujocoModel,
    config: &ControlConfig,
) -> Result<PlantLimits, ControlRuntimeError> {
    let mut actuators = Vec::with_capacity(model.nu());
    for actuator_id in 0..model.nu() {
        if model.actuator_biastype(actuator_id) != Some(BIAS_AFFINE) {
            return Err(ControlRuntimeError::InvalidPlant(format!(
                "actuator {actuator_id} is not a position actuator"
            )));
        }
        let joint = model.actuator_joint(actuator_id).ok_or_else(|| {
            ControlRuntimeError::InvalidPlant(format!(
                "actuator {actuator_id} has no target joint"
            ))
        })?;
        let joint_name = model.joint_name(joint).ok_or_else(|| {
            ControlRuntimeError::InvalidPlant(format!(
                "joint {joint} has no name"
            ))
        })?;
        let joint_range_rad = model.joint_range(joint).ok_or_else(|| {
            ControlRuntimeError::InvalidPlant(format!(
                "joint `{joint_name}` has no range"
            ))
        })?;
        let control_range =
            model.actuator_ctrl_range(actuator_id).ok_or_else(|| {
                ControlRuntimeError::InvalidPlant(format!(
                    "actuator {actuator_id} has no control range"
                ))
            })?;
        let force_range =
            model.actuator_force_range(actuator_id).ok_or_else(|| {
                ControlRuntimeError::InvalidPlant(format!(
                    "actuator {actuator_id} has no force range"
                ))
            })?;
        let model_torque = force_range[0].abs().min(force_range[1].abs());
        actuators.push(PlantActuator {
            actuator_id,
            actuator_name: model
                .actuator_name(actuator_id)
                .unwrap_or_else(|| format!("actuator_{actuator_id}")),
            joint_id: joint,
            joint_name,
            joint_range_rad,
            control_range,
            max_torque_nm: model_torque
                .min(config.limits.max_actuator_torque_nm),
        });
    }
    Ok(PlantLimits { actuators })
}

fn duration_ns(seconds: f64) -> u64 {
    (seconds * 1_000_000_000.0).round().max(1.0) as u64
}

/// Build the deterministic M4 safe-primitive sequence from measured home pose.
///
/// The sequence exercises `hand_open`, `hand_close`, `move_ee`,
/// `touch_cube`, and `home` without commanding a face turn.
pub fn safe_primitive_goals(
    snapshot: &StateSnapshot,
    first_id: u64,
    ttl_ms: u64,
) -> Result<Vec<SkillGoal>, ControlRuntimeError> {
    let mut home_targets = [EndEffectorPose {
        position_m: [0.0; 3],
        palm_normal: [0.0, 0.0, -1.0],
        finger_direction: [0.0, 1.0, 0.0],
    }; 2];
    for side in ArmSide::ALL {
        let end_effector =
            snapshot.end_effector(side.index()).ok_or_else(|| {
                ControlRuntimeError::MissingState(format!(
                    "{} end-effector pose",
                    side.as_str()
                ))
            })?;
        home_targets[side.index()] = EndEffectorPose {
            position_m: end_effector.position_m,
            palm_normal: end_effector.palm_normal,
            finger_direction: end_effector.finger_direction,
        };
    }
    let move_target = EndEffectorPose {
        position_m: [-0.095, -0.12, 0.080],
        palm_normal: [1.0, 0.0, 0.0],
        finger_direction: [0.0, 1.0, 0.0],
    };
    let touch_target = EndEffectorPose {
        position_m: [-0.046, -0.12, 0.060],
        palm_normal: [1.0, 0.0, 0.0],
        finger_direction: [0.0, 1.0, 0.0],
    };
    let goal = |offset: u64, skill: SkillKind, params: SkillParams| SkillGoal {
        id: first_id.saturating_add(offset),
        skill,
        params,
        ttl_ms,
    };
    Ok(vec![
        goal(
            0,
            SkillKind::HandOpen,
            SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Open,
            },
        ),
        goal(
            1,
            SkillKind::HandClose,
            SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Power,
            },
        ),
        goal(
            2,
            SkillKind::HandOpen,
            SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Open,
            },
        ),
        goal(
            3,
            SkillKind::MoveEe,
            SkillParams::MoveEe {
                side: ArmSide::Left,
                target: move_target,
            },
        ),
        goal(
            4,
            SkillKind::TouchCube,
            SkillParams::TouchCube {
                side: ArmSide::Left,
                target: touch_target,
            },
        ),
        goal(
            5,
            SkillKind::Home,
            SkillParams::Home {
                targets: home_targets,
            },
        ),
    ])
}

/// Build the canonical report from runtime settings for diagnostics.
pub fn validate_runtime_config(
    simulation: &SimulationConfig,
    control: &ControlConfig,
    safety: &SafetyConfig,
) -> Result<(), ControlRuntimeError> {
    if simulation.physics_substeps == 0 || simulation.control_hz == 0 {
        return Err(ControlRuntimeError::InvalidTiming(
            "control rate and substeps must be nonzero".to_owned(),
        ));
    }
    if simulation.control_hz != 50
        || simulation.physics_hz != 500
        || simulation.physics_substeps != 10
    {
        return Err(ControlRuntimeError::InvalidTiming(format!(
            "M4 requires 50 Hz control, 500 Hz physics, and 10 substeps; got \
             control={} physics={} substeps={}",
            simulation.control_hz,
            simulation.physics_hz,
            simulation.physics_substeps
        )));
    }
    if control.limits.max_joint_velocity_rad_s <= 0.0
        || safety.state_timeout_ms <= 0.0
    {
        return Err(ControlRuntimeError::InvalidTiming(
            "velocity and state watchdog limits must be positive".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use simbot_core::{
        config::ConfigBundle,
        contracts::{
            ArmSide, EndEffectorPose, SkillGoal, SkillKind, SkillParams,
            SkillStatus,
        },
    };

    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root")
    }

    fn config() -> ConfigBundle {
        ConfigBundle::load_from_dir(&workspace_root().join("configs"))
            .expect("configs")
    }

    fn scene() -> PathBuf {
        workspace_root().join("assets/robots/simbot/scene.xml")
    }

    fn home_goal(runtime: &ControlRuntime, id: u64) -> SkillGoal {
        let snapshot = runtime.snapshot();
        let mut targets = [EndEffectorPose {
            position_m: [0.0; 3],
            palm_normal: [0.0, 0.0, -1.0],
            finger_direction: [0.0, 1.0, 0.0],
        }; 2];
        for side in ArmSide::ALL {
            let ee = snapshot.end_effector(side.index()).expect("home ee");
            targets[side.index()] = EndEffectorPose {
                position_m: ee.position_m,
                palm_normal: ee.palm_normal,
                finger_direction: ee.finger_direction,
            };
        }
        SkillGoal {
            id,
            skill: SkillKind::Home,
            params: SkillParams::Home { targets },
            ttl_ms: 5_000,
        }
    }

    #[test]
    fn home_prime_runs_headless_with_single_write_path_and_no_cheats() {
        let config = config();
        let mut runtime =
            ControlRuntime::load(scene(), 1, &config).expect("runtime");
        let initial = runtime.snapshot();
        for face in simbot_core::deepseek::protocol::Face::ALL {
            assert!(
                initial.hinge_angle_rad(face).is_some(),
                "missing hinge mapping for {face}"
            );
        }
        let goal = home_goal(&runtime, 1);
        let report = runtime
            .run_goals(
                vec![goal],
                ControlRunOptions::until_idle(TickMode::Headless, 300),
            )
            .expect("run");
        assert!(report.passed, "{report:#?}");
        assert_eq!(report.completed_goals, 1);
        assert_eq!(report.cube_actuators, 0);
        assert_eq!(report.environment_actuators, 0);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert_eq!(report.control_writes, report.ticks as u64);
        assert_eq!(report.final_sequence, report.ticks as u64 * 10);
        assert!(report.all_finite);
    }

    #[test]
    fn world_control_writer_validates_vector_before_any_write() {
        let mut world = World::load_scene(scene(), 1).expect("world");
        let before = world.control_write_count();
        let mut wrong = world.home_controls();
        wrong.pop();
        assert!(world.write_controls(&wrong).is_err());
        assert_eq!(world.control_write_count(), before);

        let mut non_finite = world.home_controls();
        non_finite[0] = f64::NAN;
        assert!(world.write_controls(&non_finite).is_err());
        assert_eq!(world.control_write_count(), before);

        let valid = world.home_controls();
        world.write_controls(&valid).expect("valid controls");
        assert_eq!(world.control_write_count(), before + 1);
    }

    #[test]
    fn runtime_rejects_non_m4_rate_configuration() {
        let mut config = config();
        config.simbot.simulation.physics_hz = 250;
        config.simbot.simulation.control_hz = 25;
        assert!(matches!(
            ControlRuntime::load(scene(), 1, &config),
            Err(ControlRuntimeError::InvalidTiming(_))
        ));
    }

    #[test]
    fn same_seed_scripted_run_is_deterministic() {
        let run = || {
            let config = config();
            let mut runtime =
                ControlRuntime::load(scene(), 42, &config).expect("runtime");
            let goal = home_goal(&runtime, 7);
            runtime
                .run_goals(
                    vec![goal],
                    ControlRunOptions::until_idle(TickMode::Headless, 200),
                )
                .expect("run")
        };
        let first = run();
        let second = run();
        assert_eq!(first.final_state_hash, second.final_state_hash);
        assert_eq!(first.final_sequence, second.final_sequence);
        assert!(first.passed && second.passed);
    }

    #[test]
    fn safe_home_move_hand_and_touch_primitives_execute_within_limits() {
        let config = config();
        let mut runtime =
            ControlRuntime::load(scene(), 3, &config).expect("runtime");
        let goals = safe_primitive_goals(&runtime.snapshot(), 100, 8_000)
            .expect("primitive goals");
        let report = runtime
            .run_goals(
                goals,
                ControlRunOptions::until_idle(TickMode::Headless, 1200),
            )
            .expect("primitive run");
        assert!(
            report.passed,
            "passed={} max_force={} pair={:?} faults={:?} hand={:?} events={:#?}",
            report.passed,
            report.max_contact_force_n,
            report.max_contact_pair,
            report.safety_faults,
            ["left_index_mcp", "left_index_pip", "left_thumb_opposition"].map(
                |name| runtime.snapshot().joint(name).map(|j| j.position_rad)
            ),
            report.skill_events
        );
        assert_eq!(report.completed_goals, 6);
        assert!(
            report.max_contact_force_n
                <= config.control.safety.max_contact_force_n
        );
        assert!(
            report.max_penetration_m <= config.control.safety.max_penetration_m
        );
    }

    #[test]
    fn hand_close_goal_completes_on_real_robot() {
        let mut config = config();
        config
            .skills
            .skills
            .get_mut("hand_close")
            .expect("hand_close")
            .timeout_s = 10.0;
        config.control.safety.max_skill_stall_ms = 10_000.0;
        let mut runtime =
            ControlRuntime::load(scene(), 3, &config).expect("runtime");
        let goal = SkillGoal {
            id: 200,
            skill: SkillKind::HandClose,
            params: SkillParams::Hand {
                side: ArmSide::Left,
                synergy: simbot_core::contracts::HandSynergy::Power,
            },
            ttl_ms: 15_000,
        };
        runtime
            .skill_manager
            .submit(goal, 0, &runtime.snapshot())
            .expect("goal");
        let report = runtime
            .run(ControlRunOptions::ticks(TickMode::Headless, 150))
            .expect("run");
        assert!(
            report.passed,
            "faults={:?} events={:#?}",
            report.safety_faults, report.skill_events
        );
        assert!(
            report
                .skill_events
                .iter()
                .any(|event| event.status == SkillStatus::Done),
            "not done: {:#?}",
            report.skill_events
        );
    }

    #[test]
    fn stalled_skill_watchdog_latches_safety_and_holds() {
        let mut config = config();
        config.control.safety.max_skill_stall_ms = 100.0;
        config
            .skills
            .skills
            .get_mut("reorient_cube")
            .expect("reorient_cube")
            .timeout_s = 10.0;
        let mut runtime =
            ControlRuntime::load(scene(), 3, &config).expect("runtime");
        runtime.skill_manager.set_cube_held(true);
        let goal = SkillGoal {
            id: 300,
            skill: SkillKind::ReorientCube,
            params: SkillParams::ReorientCube {
                stabilizer: ArmSide::Left,
                target_orientation:
                    simbot_core::deepseek::protocol::CubeOrientation {
                        top:
                            simbot_core::deepseek::protocol::StickerColor::White,
                        front:
                            simbot_core::deepseek::protocol::StickerColor::Green,
                        right:
                            simbot_core::deepseek::protocol::StickerColor::Red,
                    },
            },
            ttl_ms: 10_000,
        };
        let report = runtime
            .run_goals(
                vec![goal],
                ControlRunOptions::until_idle(TickMode::Headless, 50),
            )
            .expect("run");
        assert!(!report.passed);
        assert!(report.ticks < 50, "watchdog did not interrupt loop");
        assert!(report.safety_faults.iter().any(|fault| matches!(
            fault,
            SafetyFault::SkillStalled { skill_id: 300, .. }
        )));
        assert_eq!(report.control_writes, report.ticks as u64);
    }

    #[test]
    fn post_step_fault_overrides_pass_and_executes_emergency_hold_tick() {
        let mut config = config();
        config.control.safety.max_contact_force_n = 0.62;
        let mut runtime =
            ControlRuntime::load(scene(), 3, &config).expect("runtime");
        let goals = safe_primitive_goals(&runtime.snapshot(), 400, 8_000)
            .expect("primitive goals");
        let report = runtime
            .run_goals(
                goals,
                ControlRunOptions::until_idle(TickMode::Headless, 1200),
            )
            .expect("run");
        assert!(!report.passed);
        assert_eq!(report.emergency_hold_ticks, 1);
        assert!(report.safety_faults.iter().any(|fault| matches!(
            fault,
            SafetyFault::ContactForceExceeded { .. }
        )));
        assert_eq!(report.control_writes, report.ticks as u64);
    }

    #[test]
    fn runtime_blocked_contact_pauses_and_reanchors_active_skill() {
        let mut config = config();
        config.control.safety.blocked_contact_force_n = 0.5;
        let mut runtime =
            ControlRuntime::load(scene(), 3, &config).expect("runtime");
        let goal = safe_primitive_goals(&runtime.snapshot(), 500, 8_000)
            .expect("goals")
            .remove(3);
        runtime
            .skill_manager
            .submit(goal, 0, &runtime.snapshot())
            .expect("move goal");

        let mut blocked = runtime.snapshot();
        blocked.contacts.push(simbot_core::state::ContactSummary {
            body1: Some("left_hand".to_owned()),
            body2: Some("core".to_owned()),
            geom1: None,
            geom2: None,
            dist_m: 0.0,
            pos_m: [0.0; 3],
            normal: [1.0, 0.0, 0.0],
            normal_force_n: 1.0,
            total_force_n: 1.0,
        });
        blocked.max_contact_force_n = 1.0;
        runtime.update_motion_block(&blocked, 20);
        assert!(runtime.motion_blocked);
        let paused = runtime.skill_manager.step(20, &blocked);
        assert_eq!(
            paused.command.as_ref().map(|command| command.phase),
            Some(simbot_core::contracts::SkillPhase::PausedBlocked)
        );
        assert!(
            paused
                .command
                .as_ref()
                .is_some_and(|command| command.paused)
        );

        let mut released = runtime.snapshot();
        released.max_contact_force_n = 0.1;
        runtime.update_motion_block(&released, 40);
        assert!(!runtime.motion_blocked);
        let resumed = runtime.skill_manager.step(40, &released);
        assert!(
            resumed
                .command
                .as_ref()
                .is_some_and(|command| !command.paused)
        );
        assert!(resumed.events.iter().any(|event| {
            event.evidence.reanchored && event.evidence.blocked_ms == 20
        }));
        assert!(runtime.skill_manager.last_reanchor().is_some());
    }

    #[test]
    fn stop_handle_preempts_goal_and_writes_safe_hold() {
        let config = config();
        let mut runtime =
            ControlRuntime::load(scene(), 1, &config).expect("runtime");
        let goal = home_goal(&runtime, 9);
        runtime
            .skill_manager
            .submit(goal, 0, &runtime.snapshot())
            .expect("goal");
        runtime.handle.request_stop(StopReason::User);
        let report = runtime
            .run(ControlRunOptions::ticks(TickMode::Headless, 1))
            .expect("run");
        assert_eq!(report.ticks, 1);
        assert_eq!(report.stop_reason, Some(StopReason::User));
        assert!(report.safety_faults.is_empty());
        assert_eq!(report.control_writes, 1);
    }

    #[test]
    fn explicit_fault_clear_reenables_skill_submission() {
        let config = config();
        let mut runtime =
            ControlRuntime::load(scene(), 1, &config).expect("runtime");
        runtime.handle.request_stop(StopReason::User);
        runtime.safety.request_stop(StopReason::User);
        runtime.skill_manager.request_stop("fault recovery test", 0);
        runtime.skill_manager.set_robot_faulted(true);
        runtime.clear_faults();

        let goal = home_goal(&runtime, 600);
        let report = runtime
            .run_goals(
                vec![goal],
                ControlRunOptions::until_idle(TickMode::Headless, 100),
            )
            .expect("run after clear");
        assert!(report.passed, "{report:#?}");
        assert_eq!(report.completed_goals, 1);
    }

    #[test]
    fn daemon_runs_until_shutdown_and_publishes_skill_events() {
        let config = config();
        let runtime =
            ControlRuntime::load(scene(), 1, &config).expect("runtime");
        let handle = runtime.handle();
        let status = Arc::new(Mutex::new(ControlDaemonStatus::default()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let options = ControlDaemonOptions {
            mode: TickMode::Headless,
            shutdown: Arc::clone(&shutdown),
            status: Arc::clone(&status),
            viewer: None,
        };
        let thread = std::thread::spawn(move || {
            let mut runtime = runtime;
            runtime.run_daemon(options)
        });

        let deadline = Instant::now() + Duration::from_secs(10);
        while status.lock().expect("status").ticks < 1 {
            assert!(Instant::now() < deadline, "daemon did not tick");
            std::thread::sleep(Duration::from_millis(1));
        }

        let goal = SkillGoal {
            id: 77,
            skill: SkillKind::HandOpen,
            params: SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Open,
            },
            ttl_ms: 3_000,
        };
        handle.submit_goal(goal).expect("submit goal");

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut done = false;
        while Instant::now() < deadline && !done {
            while let Some(event) = handle.next_event() {
                if let ControlEvent::Skill(event) = event
                    && event.goal_id == 77
                    && event.status == SkillStatus::Done
                {
                    done = true;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(done, "goal did not complete through daemon");

        shutdown.store(true, Ordering::Relaxed);
        let report = thread
            .join()
            .expect("control thread")
            .expect("daemon report");
        assert!(report.ticks >= 1);
        assert_eq!(report.completed_goals, 1);
        assert_eq!(report.failed_goals, 0);
        assert_eq!(report.rejected_goals, 0);
        assert!(report.safety_faults.is_empty());
        assert!(report.runtime_audit_passed);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert_eq!(report.control_writes, report.ticks);
    }

    #[test]
    fn daemon_pick_lifts_cube_through_control_handle() {
        let config = config();
        let mut runtime =
            ControlRuntime::load(scene(), 5, &config).expect("runtime");
        let start_cube_z = runtime.snapshot().cube.position_m[2];
        let handle = runtime.handle();
        let status = Arc::new(Mutex::new(ControlDaemonStatus::default()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let options = ControlDaemonOptions {
            mode: TickMode::Headless,
            shutdown: Arc::clone(&shutdown),
            status: Arc::clone(&status),
            viewer: None,
        };
        let thread = std::thread::spawn(move || runtime.run_daemon(options));

        let deadline = Instant::now() + Duration::from_secs(10);
        while status.lock().expect("status").ticks < 5 {
            assert!(Instant::now() < deadline, "daemon did not tick");
            std::thread::sleep(Duration::from_millis(1));
        }

        let goal = SkillGoal {
            id: 88,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.08,
            },
            ttl_ms: 15_000,
        };
        handle.submit_goal(goal).expect("submit pick");

        let deadline = Instant::now() + Duration::from_secs(20);
        let mut terminal = None;
        while Instant::now() < deadline && terminal.is_none() {
            while let Some(event) = handle.next_event() {
                if let ControlEvent::Skill(event) = event
                    && event.goal_id == 88
                    && matches!(
                        event.status,
                        SkillStatus::Done
                            | SkillStatus::Failed
                            | SkillStatus::Rejected
                    )
                {
                    terminal = Some(event);
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let event = terminal.expect("pick terminal event");
        assert_eq!(event.status, SkillStatus::Done, "{event:#?}");

        shutdown.store(true, Ordering::Relaxed);
        let report = thread
            .join()
            .expect("control thread")
            .expect("daemon report");
        assert!(report.runtime_audit_passed);
        assert_eq!(report.completed_goals, 1);
        assert!(report.safety_faults.is_empty());
        assert!(
            report.final_cube_position_m[2] >= start_cube_z + 0.07,
            "final cube: {:?}",
            report.final_cube_position_m
        );
    }

    #[test]
    fn daemon_publishes_viewer_snapshots_and_honors_pause() {
        let config = config();
        let runtime =
            ControlRuntime::load(scene(), 1, &config).expect("runtime");
        let render_model = Arc::new(
            runtime.world().model().copy().expect("copy render model"),
        );
        let slot = SnapshotSlot::new();
        let viewer_control = ViewerControl::new();
        let status = Arc::new(Mutex::new(ControlDaemonStatus::default()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let options = ControlDaemonOptions {
            mode: TickMode::Paced,
            shutdown: Arc::clone(&shutdown),
            status: Arc::clone(&status),
            viewer: Some(ControlDaemonViewer {
                slot: slot.clone(),
                control: Arc::clone(&viewer_control),
                render_model,
                target_fps: 60,
            }),
        };
        let thread = std::thread::spawn(move || {
            let mut runtime = runtime;
            runtime.run_daemon(options)
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut snapshot = None;
        while Instant::now() < deadline && snapshot.is_none() {
            snapshot = slot.take();
            if snapshot.is_none() {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert!(snapshot.is_some(), "viewer snapshot was not published");

        viewer_control.publish_viewer_state(true, false);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut paused_seen = false;
        while Instant::now() < deadline && !paused_seen {
            paused_seen = status.lock().expect("status").paused;
            if !paused_seen {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert!(paused_seen, "daemon did not observe viewer pause");
        let ticks_while_paused = status.lock().expect("status").ticks;
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            status.lock().expect("status").ticks,
            ticks_while_paused,
            "daemon stepped while viewer was paused"
        );

        viewer_control.publish_viewer_state(false, false);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline
            && status.lock().expect("status").ticks <= ticks_while_paused
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            status.lock().expect("status").ticks > ticks_while_paused,
            "daemon did not resume after viewer unpause"
        );

        shutdown.store(true, Ordering::Relaxed);
        let report = thread
            .join()
            .expect("control thread")
            .expect("daemon report");
        assert!(report.ticks >= 1);
        assert!(report.safety_faults.is_empty());
    }

    #[test]
    fn daemon_stays_alive_in_safe_hold_after_safety_fault() {
        let mut config = config();
        config.control.safety.max_contact_force_n = 0.1;
        let runtime =
            ControlRuntime::load(scene(), 1, &config).expect("runtime");
        let handle = runtime.handle();
        let status = Arc::new(Mutex::new(ControlDaemonStatus::default()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let options = ControlDaemonOptions {
            mode: TickMode::Headless,
            shutdown: Arc::clone(&shutdown),
            status: Arc::clone(&status),
            viewer: None,
        };
        let thread = std::thread::spawn(move || {
            let mut runtime = runtime;
            runtime.run_daemon(options)
        });

        let deadline = Instant::now() + Duration::from_secs(10);
        while !status.lock().expect("status").faulted {
            assert!(
                Instant::now() < deadline,
                "daemon did not latch expected safety fault"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let ticks_at_fault = status.lock().expect("status").ticks;
        std::thread::sleep(Duration::from_millis(20));
        let ticks_later = status.lock().expect("status").ticks;
        assert!(
            ticks_later > ticks_at_fault,
            "daemon exited instead of holding safely"
        );

        let goal = SkillGoal {
            id: 99,
            skill: SkillKind::HandOpen,
            params: SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Open,
            },
            ttl_ms: 3_000,
        };
        handle.submit_goal(goal).expect("submit goal while faulted");
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut rejected = false;
        while Instant::now() < deadline && !rejected {
            while let Some(event) = handle.next_event() {
                if let ControlEvent::Skill(event) = event
                    && event.goal_id == 99
                    && event.status == SkillStatus::Rejected
                {
                    rejected = true;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(rejected, "faulted daemon accepted a motion goal");

        shutdown.store(true, Ordering::Relaxed);
        let report = thread
            .join()
            .expect("control thread")
            .expect("daemon report");
        assert!(!report.safety_faults.is_empty());
        assert!(report.rejected_goals >= 1);
        assert!(report.runtime_audit_passed);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
    }
}
