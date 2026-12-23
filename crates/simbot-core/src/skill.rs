//! Deterministic skill validation, sequencing, completion, timeout, retry,
//! and blocked-motion handling.

use std::collections::VecDeque;

use thiserror::Error;

use crate::{
    config::{ControlLimits, SafetyConfig, SkillSpec, SkillsConfig},
    contracts::{
        ArmSide, EndEffectorPose, HandSynergy, PolicyCommand, SkillGoal,
        SkillKind, SkillParams, SkillPhase, SkillStatus,
    },
    deepseek::protocol::{CubeOrientation, Face},
    hands::synergy_joint_targets,
    state::{ContactSummary, EndEffectorState, StateSnapshot},
};

const DEFAULT_HOME_TOLERANCE_M: f64 = 0.012;
const DEFAULT_ORIENTATION_TOLERANCE_RAD: f64 = 0.08;
const DEFAULT_HAND_TOLERANCE_RAD: f64 = 0.18;
const DEFAULT_LAYER_TOLERANCE_RAD: f64 = 0.14;
const DEFAULT_COMPLETION_TICKS: u32 = 5;
const DEFAULT_PROGRESS_EPSILON: f64 = 1.0e-4;
const PICK_APPROACH_MS: u64 = 4_000;
const PICK_SHAPE_MS: u64 = 800;
const PICK_DESCEND_MS: u64 = 1_200;
const PICK_TRANSLATE_MS: u64 = 500;
const PICK_CLOSE_MS: u64 = 600;
const PICK_LIFT_MS: u64 = 1_000;
const PICK_SETTLE_MS: u64 = 400;
const PICK_GRASP_COMPLETE_MS: u64 = PICK_APPROACH_MS
    + PICK_SHAPE_MS
    + PICK_DESCEND_MS
    + PICK_TRANSLATE_MS
    + PICK_CLOSE_MS
    + PICK_LIFT_MS;
const PICK_COMPLETE_MS: u64 = PICK_GRASP_COMPLETE_MS + PICK_SETTLE_MS;
const PICK_MAX_START_SPEED_M_S: f64 = 0.05;
const PICK_MAX_START_ANGULAR_SPEED_RAD_S: f64 = 0.20;
const PICK_AXIS_ALIGNMENT_TOLERANCE: f64 = 0.02;
const HOLD_APPROACH_MS: u64 = 2_200;
const HOLD_DESCEND_MS: u64 = 1_300;
const HOLD_SETTLE_MS: u64 = 600;
const HOLD_CONTACT_MS: u64 = HOLD_APPROACH_MS + HOLD_DESCEND_MS;
const HOLD_COMPLETE_MS: u64 = HOLD_CONTACT_MS + HOLD_SETTLE_MS;
const HOLD_PALM_X_OFFSET_M: f64 = 0.114;
const HOLD_PALM_Y_OFFSET_M: f64 = 0.0105;
const HOLD_PALM_Z_OFFSET_M: f64 = 0.006;
const HOLD_APPROACH_HEIGHT_M: f64 = 0.20;
const HOLD_MAX_CUBE_SPEED_M_S: f64 = 0.05;
const HOLD_MAX_CUBE_ANGULAR_SPEED_RAD_S: f64 = 0.20;
const PLACE_LIFT_MS: u64 = 800;
const PLACE_TRANSLATE_MS: u64 = 1_200;
const PLACE_DESCEND_MS: u64 = 1_600;
const PLACE_OPEN_MS: u64 = 600;
const PLACE_RETRACT_MS: u64 = 1_000;
const PLACE_SETTLE_MS: u64 = 500;
const PLACE_GRASP_X_OFFSET_M: f64 = 0.0106;
const PLACE_GRASP_Y_OFFSET_M: f64 = 0.005;
const PLACE_CLEAR_HEIGHT_M: f64 = 0.10;
const PLACE_RETRACT_HEIGHT_M: f64 = 0.12;
/// Release clearance above the target support height (m).
const PLACE_RELEASE_HEIGHT_M: f64 = 0.06;
const PLACE_OPEN_START_MS: u64 =
    PLACE_LIFT_MS + PLACE_TRANSLATE_MS + PLACE_DESCEND_MS;
const PLACE_COMPLETE_MS: u64 =
    PLACE_OPEN_START_MS + PLACE_OPEN_MS + PLACE_RETRACT_MS + PLACE_SETTLE_MS;

// M5 top-layer turn geometry. The cube is 57 mm wide with three 19 mm layers;
// the top-layer seam is 9.5 mm above the cube centre.
const LAYER_HALF_EDGE_M: f64 = 0.0285;
const LAYER_HEIGHT_M: f64 = 0.019;
const LAYER_TOP_SEAM_OFFSET_M: f64 = LAYER_HALF_EDGE_M - LAYER_HEIGHT_M;
const LAYER_CONTACT_Z_MARGIN_M: f64 = 0.0015;
const LAYER_CRADLE_Z_OFFSET_M: f64 = 0.069;
const LAYER_CRADLE_STAGE_X_OFFSET_M: f64 = 0.30;
const LAYER_CRADLE_Y_OFFSET_M: f64 = 0.0;
const LAYER_SIDE_STAGE_OFFSET_M: f64 = 0.155;
const LAYER_SIDE_HIGH_OFFSET_M: f64 = 0.05;
const LAYER_SIDE_TURNER_Z_OFFSET_M: f64 = 0.031;
const LAYER_CLEAR_OFFSET_M: f64 = 0.20;
const LAYER_CORE_MAX_ROTATION_RAD: f64 = 0.12;
const LAYER_STABILIZE_APPROACH_MS: u64 = 800;
const LAYER_STABILIZE_ROTATE_MS: u64 = 400;
const LAYER_STABILIZE_DESCEND_MS: u64 = 600;
const LAYER_STABILIZE_STAGE_HOLD_MS: u64 = 400;
const LAYER_STABILIZE_TRANSLATE_MS: u64 = 800;
const LAYER_STABILIZE_CRADLE_MS: u64 = LAYER_STABILIZE_APPROACH_MS
    + LAYER_STABILIZE_ROTATE_MS
    + LAYER_STABILIZE_DESCEND_MS
    + LAYER_STABILIZE_STAGE_HOLD_MS
    + LAYER_STABILIZE_TRANSLATE_MS;
const LAYER_STABILIZE_SETTLE_MS: u64 = 2_000;
const LAYER_STABILIZE_COMPLETE_MS: u64 =
    LAYER_STABILIZE_CRADLE_MS + LAYER_STABILIZE_SETTLE_MS;
const LAYER_APPROACH_MS: u64 = 1_000;
const LAYER_GRASP_DESCEND_MS: u64 = 1_200;
const LAYER_GRASP_TRANSLATE_MS: u64 = 500;
const LAYER_GRASP_CLOSE_MS: u64 = 500;
const LAYER_GRASP_COMPLETE_MS: u64 =
    LAYER_GRASP_DESCEND_MS + LAYER_GRASP_TRANSLATE_MS + LAYER_GRASP_CLOSE_MS;
const LAYER_ROTATE_MS: u64 = 3_000;
const LAYER_RELEASE_MS: u64 = 1_200;

/// Runtime options for [`SkillManager`].
#[derive(Debug, Clone, PartialEq)]
pub struct SkillManagerOptions {
    /// Nominal control period (seconds).
    pub control_dt_s: f64,
    /// Conservative wrist/palm reach bound from the robot base (m).
    pub max_ee_reach_m: f64,
    /// End-effector position completion tolerance (m).
    pub position_tolerance_m: f64,
    /// Palm orientation completion tolerance (rad).
    pub orientation_tolerance_rad: f64,
    /// Hand synergy completion tolerance (rad).
    pub hand_tolerance_rad: f64,
    /// Layer rotation completion tolerance (rad).
    pub layer_tolerance_rad: f64,
    /// Consecutive measured ticks required for completion.
    pub completion_ticks: u32,
    /// Time without physical progress before the stall watchdog fails.
    pub max_stall_ms: f64,
    /// Minimum cube-center height for a non-dropped cube (m).
    pub min_cube_height_m: f64,
    /// Maximum cube speed accepted when starting a hold (m/s).
    pub max_cube_speed_m_s: f64,
    /// Ticks spent holding open/release targets during safe unwind.
    pub unwind_ticks: u32,
    /// Minimum error improvement accepted as physical progress.
    pub progress_epsilon: f64,
}

impl Default for SkillManagerOptions {
    fn default() -> Self {
        Self {
            control_dt_s: 0.02,
            max_ee_reach_m: 0.90,
            position_tolerance_m: DEFAULT_HOME_TOLERANCE_M,
            orientation_tolerance_rad: DEFAULT_ORIENTATION_TOLERANCE_RAD,
            hand_tolerance_rad: DEFAULT_HAND_TOLERANCE_RAD,
            layer_tolerance_rad: DEFAULT_LAYER_TOLERANCE_RAD,
            completion_ticks: DEFAULT_COMPLETION_TICKS,
            max_stall_ms: 2000.0,
            min_cube_height_m: 0.010,
            max_cube_speed_m_s: 0.5,
            unwind_ticks: 25,
            progress_epsilon: DEFAULT_PROGRESS_EPSILON,
        }
    }
}

impl SkillManagerOptions {
    /// Build options from checked-in control, safety, and skill defaults.
    pub fn from_config(
        control: &ControlLimits,
        safety: &SafetyConfig,
        skills: &SkillsConfig,
        control_dt_s: f64,
    ) -> Self {
        let settle_s = skills.defaults.settle_time_s;
        Self {
            control_dt_s,
            max_ee_reach_m: control.max_ee_reach_m,
            position_tolerance_m: DEFAULT_HOME_TOLERANCE_M,
            orientation_tolerance_rad: DEFAULT_ORIENTATION_TOLERANCE_RAD,
            hand_tolerance_rad: DEFAULT_HAND_TOLERANCE_RAD,
            layer_tolerance_rad: DEFAULT_LAYER_TOLERANCE_RAD,
            completion_ticks: DEFAULT_COMPLETION_TICKS,
            max_stall_ms: safety.max_skill_stall_ms,
            min_cube_height_m: safety.min_cube_height_m,
            max_cube_speed_m_s: safety.max_cube_speed_m_s,
            unwind_ticks: ((settle_s / control_dt_s).ceil() as u32).max(25),
            progress_epsilon: DEFAULT_PROGRESS_EPSILON,
        }
    }
}

/// Why a skill goal was rejected before execution.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum SkillError {
    /// No trusted manifest entry exists for the requested skill.
    #[error("skill `{0}` is not present in the trusted manifest")]
    UnknownCapability(String),
    /// Typed parameters do not match the requested skill.
    #[error("parameters do not match skill `{skill:?}`: {reason}")]
    ParameterMismatch {
        /// Requested skill.
        skill: SkillKind,
        /// Specific mismatch.
        reason: String,
    },
    /// A parameter violates a finite or conservative bound.
    #[error("invalid `{field}`: {reason}")]
    InvalidParameter {
        /// Parameter field.
        field: String,
        /// Bound violated.
        reason: String,
    },
    /// TTL is zero or exceeds the supported range.
    #[error("invalid skill TTL: {0} ms")]
    InvalidTtl(u64),
    /// A measured precondition failed.
    #[error("precondition failed: {0}")]
    Precondition(String),
    /// The same goal id is already active or queued.
    #[error("skill goal id {0} is already active or queued")]
    DuplicateGoalId(u64),
    /// Stop/fault priority refuses new motion.
    #[error("motion is stopped: {0}")]
    Stopped(String),
}

/// Failure that caused a skill to unwind, retry, or stop.
#[derive(Debug, Clone, PartialEq)]
pub enum SkillFailure {
    /// Goal lifetime expired.
    TtlExpired {
        /// Configured TTL in milliseconds.
        ttl_ms: u64,
    },
    /// Manifest execution timeout expired.
    Timeout {
        /// Timeout in milliseconds.
        timeout_ms: f64,
    },
    /// Measured error stopped improving for the configured stall interval.
    Stalled {
        /// Time without progress in milliseconds.
        stalled_ms: f64,
    },
    /// Explicit stop/fault priority preempted the goal.
    Stopped(String),
}

/// Measured evidence attached to a skill status event.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SkillEvidence {
    /// Completion predicate was evaluated from measured state.
    pub measured: bool,
    /// Consecutive measured ticks satisfying the completion predicate.
    pub completion_ticks: u32,
    /// Progress in `0.0..=1.0`.
    pub progress: f64,
    /// Current end-effector position error (m), when applicable.
    pub position_error_m: Option<f64>,
    /// Current orientation error (rad), when applicable.
    pub orientation_error_rad: Option<f64>,
    /// Cube is supported by the passive table/floor.
    pub cube_supported: Option<bool>,
    /// Active hand/cube contacts.
    pub hand_cube_contacts: usize,
    /// Maximum active contact force (N).
    pub max_contact_force_n: f64,
    /// Total blocked duration excluded from timeout accounting (ms).
    pub blocked_ms: u64,
    /// A measured pose re-anchor occurred after blocked motion released.
    pub reanchored: bool,
    /// A safe open/release unwind is required or underway.
    pub unwind_required: bool,
    /// Number of prior failed attempts.
    pub retries: u32,
}

/// One status transition emitted by the Skill Layer.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillEvent {
    /// Monotonic event sequence.
    pub sequence: u64,
    /// Goal id.
    pub goal_id: u64,
    /// Skill kind.
    pub skill: SkillKind,
    /// Lifecycle status.
    pub status: SkillStatus,
    /// Phase at the time of the event.
    pub phase: SkillPhase,
    /// One-based attempt number.
    pub attempt: u32,
    /// Effective active time since this attempt started (ms).
    pub elapsed_ms: u64,
    /// Progress at the time of the event.
    pub progress: f64,
    /// Failure/retry reason, when applicable.
    pub failure: Option<SkillFailure>,
    /// Measured evidence.
    pub evidence: SkillEvidence,
}

/// Output of one skill-manager control tick.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillStep {
    /// Command for the control policy, if a skill is active.
    pub command: Option<PolicyCommand>,
    /// Events emitted during this tick.
    pub events: Vec<SkillEvent>,
}

#[derive(Debug, Clone)]
struct UnwindPlan {
    remaining_ticks: u32,
    retry_after: bool,
}

#[derive(Debug, Clone)]
struct ActiveSkill {
    goal: SkillGoal,
    spec: SkillSpec,
    attempt: u32,
    accepted_at_ms: u64,
    started_at_ms: u64,
    blocked_total_ms: u64,
    blocked_since_ms: Option<u64>,
    reanchor_pending: bool,
    last_progress_elapsed_ms: u64,
    best_error: f64,
    completion_ticks: u32,
    phase: SkillPhase,
    start_cube_position_m: [f64; 3],
    start_cube_orientation_quat: [f64; 4],
    start_hinge_angle_rad: Option<f64>,
    start_ee_poses: [Option<EndEffectorPose>; 2],
    unwind: Option<UnwindPlan>,
    last_measured_evidence: SkillEvidence,
}

impl ActiveSkill {
    fn new(
        goal: SkillGoal,
        spec: SkillSpec,
        accepted_at_ms: u64,
        started_at_ms: u64,
        snapshot: &StateSnapshot,
    ) -> Self {
        let phase = initial_phase(&goal.skill);
        let start_hinge_angle_rad = face_from_goal(&goal.params)
            .and_then(|face| snapshot.hinge_angle_rad(face));
        Self {
            goal,
            spec,
            attempt: 1,
            accepted_at_ms,
            started_at_ms,
            blocked_total_ms: 0,
            blocked_since_ms: None,
            reanchor_pending: false,
            last_progress_elapsed_ms: 0,
            best_error: f64::INFINITY,
            completion_ticks: 0,
            phase,
            start_cube_position_m: snapshot.cube.position_m,
            start_cube_orientation_quat: snapshot.cube.orientation_quat,
            start_hinge_angle_rad,
            start_ee_poses: measured_ee_poses(snapshot),
            unwind: None,
            last_measured_evidence: SkillEvidence::default(),
        }
    }

    fn active_elapsed_ms(&self, now_ms: u64) -> u64 {
        let total = now_ms.saturating_sub(self.started_at_ms);
        let current_block = self
            .blocked_since_ms
            .map(|start| now_ms.saturating_sub(start))
            .unwrap_or(0);
        total
            .saturating_sub(self.blocked_total_ms)
            .saturating_sub(current_block)
    }

    fn ttl_elapsed_ms(&self, now_ms: u64) -> u64 {
        let total = now_ms.saturating_sub(self.accepted_at_ms);
        let current_block = self
            .blocked_since_ms
            .map(|start| now_ms.saturating_sub(start))
            .unwrap_or(0);
        total
            .saturating_sub(self.blocked_total_ms)
            .saturating_sub(current_block)
    }
}

#[derive(Debug, Clone)]
struct QueuedGoal {
    goal: SkillGoal,
    accepted_at_ms: u64,
}

/// Deterministic executive for M4 skill goals.
#[derive(Debug, Clone)]
pub struct SkillManager {
    skills: SkillsConfig,
    options: SkillManagerOptions,
    active: Option<ActiveSkill>,
    queue: VecDeque<QueuedGoal>,
    event_sequence: u64,
    events: Vec<SkillEvent>,
    stop_reason: Option<String>,
    robot_faulted: bool,
    cube_held: bool,
    rotation_anchor: Option<(Face, f64)>,
    rotation_expected_deg: i16,
    last_reanchor: Option<[Option<EndEffectorPose>; 2]>,
}

impl SkillManager {
    /// Construct a manager from a trusted skill manifest.
    pub fn new(skills: SkillsConfig, options: SkillManagerOptions) -> Self {
        Self {
            skills,
            options,
            active: None,
            queue: VecDeque::new(),
            event_sequence: 0,
            events: Vec::new(),
            stop_reason: None,
            robot_faulted: false,
            cube_held: false,
            rotation_anchor: None,
            rotation_expected_deg: 0,
            last_reanchor: None,
        }
    }

    /// Construct a manager using the checked-in runtime configuration.
    pub fn from_config(
        skills: SkillsConfig,
        control: &ControlLimits,
        safety: &SafetyConfig,
        control_dt_s: f64,
    ) -> Self {
        let options = SkillManagerOptions::from_config(
            control,
            safety,
            &skills,
            control_dt_s,
        );
        Self::new(skills, options)
    }

    /// Set whether an external controller reports the robot faulted.
    pub fn set_robot_faulted(&mut self, faulted: bool) {
        self.robot_faulted = faulted;
    }

    /// Set whether a bimanual hold has already been established.
    pub fn set_cube_held(&mut self, held: bool) {
        self.cube_held = held;
    }

    /// Clear carried layer-turn baselines after an explicit recovery.
    pub fn clear_rotation_history(&mut self) {
        self.rotation_anchor = None;
        self.rotation_expected_deg = 0;
    }

    /// Goal id of the active skill, if any.
    pub fn active_goal_id(&self) -> Option<u64> {
        self.active.as_ref().map(|active| active.goal.id)
    }

    /// Kind and phase of the active skill, if any.
    pub fn active_skill(&self) -> Option<(SkillKind, SkillPhase)> {
        self.active
            .as_ref()
            .map(|active| (active.goal.skill, active.phase))
    }

    /// Number of goals waiting behind the active goal.
    pub fn queued_goals(&self) -> usize {
        self.queue.len()
    }

    /// True when no skill is active or queued.
    pub fn is_idle(&self) -> bool {
        self.active.is_none() && self.queue.is_empty()
    }

    /// Measured end-effector pose captured when the last block released.
    pub fn last_reanchor(&self) -> Option<&[Option<EndEffectorPose>; 2]> {
        self.last_reanchor.as_ref()
    }

    /// Take and clear all emitted events.
    pub fn drain_events(&mut self) -> Vec<SkillEvent> {
        std::mem::take(&mut self.events)
    }

    /// Acquire stop priority. Any active goal is failed and queued goals are
    /// rejected; until [`Self::clear_stop`], new motion goals are refused.
    pub fn request_stop(
        &mut self,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> Vec<SkillEvent> {
        let reason = reason.into();
        self.stop_reason = Some(reason.clone());
        self.cube_held = false;
        self.rotation_anchor = None;
        self.rotation_expected_deg = 0;
        let mut emitted = Vec::new();
        if let Some(active) = self.active.take() {
            let elapsed_ms = active.active_elapsed_ms(now_ms);
            emitted.push(self.emit(
                &active.goal,
                SkillStatus::Failed,
                active.phase,
                active.attempt,
                elapsed_ms,
                Some(SkillFailure::Stopped(reason.clone())),
                evidence_for(&active, false, true),
            ));
        }
        while let Some(goal) = self.queue.pop_front() {
            emitted.push(self.emit(
                &goal.goal,
                SkillStatus::Rejected,
                initial_phase(&goal.goal.skill),
                1,
                0,
                Some(SkillFailure::Stopped(reason.clone())),
                SkillEvidence::default(),
            ));
        }
        self.events.extend(emitted.iter().cloned());
        emitted
    }

    /// Clear a previously latched stop only through this explicit call.
    pub fn clear_stop(&mut self) {
        self.stop_reason = None;
    }

    /// Pause or release motion. Paused time is excluded from timeout and
    /// stall accounting; release schedules a measured pose re-anchor.
    pub fn set_motion_blocked(&mut self, blocked: bool, now_ms: u64) {
        let paused_event = if blocked {
            self.active.as_mut().and_then(|active| {
                if active.blocked_since_ms.is_some() {
                    return None;
                }
                active.blocked_since_ms = Some(now_ms);
                active.reanchor_pending = false;
                active.phase = SkillPhase::PausedBlocked;
                let mut evidence = evidence_for(active, true, false);
                evidence.progress = 0.0;
                Some((
                    active.goal.clone(),
                    active.attempt,
                    active.active_elapsed_ms(now_ms),
                    evidence,
                ))
            })
        } else {
            None
        };
        if blocked {
            if let Some((goal, attempt, elapsed_ms, evidence)) = paused_event {
                let event = self.emit(
                    &goal,
                    SkillStatus::Running,
                    SkillPhase::PausedBlocked,
                    attempt,
                    elapsed_ms,
                    None,
                    evidence,
                );
                self.events.push(event);
            }
        } else if let Some(active) = self.active.as_mut()
            && let Some(started) = active.blocked_since_ms.take()
        {
            active.blocked_total_ms = active
                .blocked_total_ms
                .saturating_add(now_ms.saturating_sub(started));
            active.reanchor_pending = true;
        }
    }

    /// Validate and enqueue a goal.
    pub fn submit(
        &mut self,
        goal: SkillGoal,
        now_ms: u64,
        snapshot: &StateSnapshot,
    ) -> Result<SkillEvent, SkillError> {
        let validation = self.validate_goal(&goal, snapshot, now_ms, true);
        if let Err(error) = validation {
            let event = self.emit(
                &goal,
                SkillStatus::Rejected,
                initial_phase(&goal.skill),
                1,
                0,
                Some(SkillFailure::Stopped(error.to_string())),
                SkillEvidence::default(),
            );
            self.events.push(event);
            return Err(error);
        }
        let spec = self
            .skills
            .skills
            .get(goal.skill.manifest_name())
            .expect("validated manifest entry")
            .clone();
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.goal.id == goal.id)
            || self.queue.iter().any(|queued| queued.goal.id == goal.id)
        {
            return Err(SkillError::DuplicateGoalId(goal.id));
        }
        let accepted_event = self.emit(
            &goal,
            SkillStatus::Accepted,
            initial_phase(&goal.skill),
            1,
            0,
            None,
            SkillEvidence::default(),
        );
        self.events.push(accepted_event.clone());
        if self.active.is_none() {
            self.active =
                Some(self.start_active(goal, spec, now_ms, now_ms, snapshot));
            let active = self.active.as_ref().expect("just activated");
            let goal = active.goal.clone();
            let phase = active.phase;
            let attempt = active.attempt;
            let running = self.emit(
                &goal,
                SkillStatus::Running,
                phase,
                attempt,
                0,
                None,
                SkillEvidence::default(),
            );
            self.events.push(running);
        } else {
            self.queue.push_back(QueuedGoal {
                goal,
                accepted_at_ms: now_ms,
            });
        }
        Ok(accepted_event)
    }

    fn validate_goal(
        &self,
        goal: &SkillGoal,
        snapshot: &StateSnapshot,
        _now_ms: u64,
        include_queued: bool,
    ) -> Result<(), SkillError> {
        if let Some(reason) = &self.stop_reason {
            return Err(SkillError::Stopped(reason.clone()));
        }
        if self.robot_faulted {
            return Err(SkillError::Precondition(
                "robot is faulted; explicit clear required".to_owned(),
            ));
        }
        if goal.ttl_ms == 0 || goal.ttl_ms > 24 * 60 * 60 * 1000 {
            return Err(SkillError::InvalidTtl(goal.ttl_ms));
        }
        let name = goal.skill.manifest_name();
        let Some(spec) = self.skills.skills.get(name) else {
            return Err(SkillError::UnknownCapability(name.to_owned()));
        };
        if !spec.timeout_s.is_finite() || spec.timeout_s <= 0.0 {
            return Err(SkillError::InvalidParameter {
                field: format!("skills.{name}.timeout_s"),
                reason: "must be finite and greater than zero".to_owned(),
            });
        }
        if !snapshot.finite {
            return Err(SkillError::Precondition(
                "state snapshot contains non-finite values".to_owned(),
            ));
        }
        if snapshot.robot.is_none() {
            return Err(SkillError::Precondition(
                "robot state is unavailable".to_owned(),
            ));
        }
        let cube_present =
            snapshot.cube.position_m.iter().all(|v| v.is_finite())
                && snapshot.cube.position_m[2]
                    >= self.options.min_cube_height_m;
        if !cube_present {
            return Err(SkillError::Precondition(
                "cube is absent or below the drop threshold".to_owned(),
            ));
        }
        validate_params(goal, &self.options)?;
        let projected_held = self.projected_cube_held(snapshot, include_queued);
        let hand_contacts = hand_cube_contact_count(snapshot);
        if matches!(
            goal.skill,
            SkillKind::Stabilize
                | SkillKind::ApproachLayer
                | SkillKind::GraspLayer
                | SkillKind::RotateLayer
                | SkillKind::ReleaseLayer
                | SkillKind::VerifyLayer
        ) && !projected_held
        {
            let initial_stabilize = match &goal.params {
                SkillParams::Stabilize { side, .. } => {
                    let lifted = snapshot.cube.position_m[2]
                        > self.options.min_cube_height_m + 0.03;
                    let opposite = side.opposite();
                    let physical_hold =
                        opposed_pad_contacts(snapshot, opposite)
                            && lifted
                            && snapshot.cube_speed_m_s()
                                <= HOLD_MAX_CUBE_SPEED_M_S
                            && snapshot.cube_angular_speed_rad_s()
                                <= HOLD_MAX_CUBE_ANGULAR_SPEED_RAD_S;
                    let queued_pick = self.has_pick_goal_for(opposite);
                    side_cube_contact_count(snapshot, *side) == 0
                        && (physical_hold || queued_pick)
                }
                _ => false,
            };
            if !initial_stabilize {
                return Err(SkillError::Precondition(
                    "layer skill requires a measured bimanual hold or an \
                     initial stabilize from the opposite hand's pad grasp"
                        .to_owned(),
                ));
            }
        }
        if let Some(reason) = unsupported_layer_slot(goal) {
            return Err(SkillError::Precondition(reason));
        }
        if matches!(
            goal.skill,
            SkillKind::MoveEe | SkillKind::HandClose | SkillKind::TouchCube
        ) && (projected_held || hand_contacts > 0)
        {
            return Err(SkillError::Precondition(
                "hands are not free to start this skill".to_owned(),
            ));
        }
        if matches!(goal.skill, SkillKind::PickCube) {
            if projected_held || hand_contacts > 0 {
                return Err(SkillError::Precondition(
                    "hands are not free to pick up the cube".to_owned(),
                ));
            }
            let near_support_height = snapshot.cube.position_m[2]
                <= self.options.min_cube_height_m + 0.03;
            if !cube_supported_by_table(snapshot) && !near_support_height {
                return Err(SkillError::Precondition(
                    "pick_cube requires the cube resting on passive support"
                        .to_owned(),
                ));
            }
            if !cube_pose_is_axis_aligned_upright(
                snapshot.cube.orientation_quat,
            ) {
                return Err(SkillError::Precondition(
                    "pick_cube requires an upright, axis-aligned cube"
                        .to_owned(),
                ));
            }
            if snapshot.cube_speed_m_s() > PICK_MAX_START_SPEED_M_S
                || snapshot.cube_angular_speed_rad_s()
                    > PICK_MAX_START_ANGULAR_SPEED_RAD_S
            {
                return Err(SkillError::Precondition(
                    "pick_cube requires a stationary cube".to_owned(),
                ));
            }
        }
        if matches!(goal.skill, SkillKind::HoldCube) {
            if snapshot.cube_speed_m_s() > self.options.max_cube_speed_m_s {
                return Err(SkillError::Precondition(
                    "cube is moving too fast to initiate hold".to_owned(),
                ));
            }
            let near_support_height = snapshot.cube.position_m[2]
                <= self.options.min_cube_height_m + 0.03;
            if !cube_supported_by_table(snapshot) && !near_support_height {
                return Err(SkillError::Precondition(
                    "hold_cube currently requires passive table support"
                        .to_owned(),
                ));
            }
        }
        if let SkillParams::PlaceCube { side, .. } = &goal.params {
            if !opposed_pad_contacts(snapshot, *side) {
                return Err(SkillError::Precondition(
                    "place_cube requires the requesting hand to hold the cube"
                        .to_owned(),
                ));
            }
            if snapshot.cube_speed_m_s() > HOLD_MAX_CUBE_SPEED_M_S
                || snapshot.cube_angular_speed_rad_s()
                    > HOLD_MAX_CUBE_ANGULAR_SPEED_RAD_S
            {
                return Err(SkillError::Precondition(
                    "cube is moving too fast to place".to_owned(),
                ));
            }
        }
        if let SkillParams::TouchCube { target, .. } = &goal.params {
            let distance =
                distance3(target.position_m, snapshot.cube.position_m);
            if distance > 0.25 {
                return Err(SkillError::Precondition(format!(
                    "touch target is {distance:.3} m from the cube"
                )));
            }
        }
        Ok(())
    }

    fn has_pick_goal_for(&self, side: ArmSide) -> bool {
        let matches_pick = |goal: &SkillGoal| {
            matches!(
                goal.params,
                SkillParams::PickCube { side: pick_side, .. }
                    if pick_side == side
            )
        };
        self.active
            .as_ref()
            .is_some_and(|active| matches_pick(&active.goal))
            || self.queue.iter().any(|queued| matches_pick(&queued.goal))
    }

    fn projected_cube_held(
        &self,
        snapshot: &StateSnapshot,
        include_queued: bool,
    ) -> bool {
        let mut held = self.cube_held
            || (side_cube_contact_count(snapshot, ArmSide::Left) > 0
                && side_cube_contact_count(snapshot, ArmSide::Right) > 0);
        let apply = |held: &mut bool, skill: SkillKind| match skill {
            SkillKind::HoldCube | SkillKind::Stabilize => *held = true,
            SkillKind::Home | SkillKind::PlaceCube | SkillKind::HandOpen => {
                *held = false;
            }
            _ => {}
        };
        if let Some(active) = &self.active {
            apply(&mut held, active.goal.skill);
        }
        if include_queued {
            for queued in &self.queue {
                apply(&mut held, queued.goal.skill);
            }
        }
        held
    }

    /// Advance one control tick.
    pub fn step(&mut self, now_ms: u64, snapshot: &StateSnapshot) -> SkillStep {
        let mut events = Vec::new();
        if self.active.is_none() {
            self.activate_next(now_ms, snapshot, &mut events);
        }
        let Some(active) = self.active.as_ref() else {
            return SkillStep {
                command: None,
                events,
            };
        };
        let goal = active.goal.clone();
        let skill_id = goal.id;
        let seq = snapshot.sequence;
        let dt_ms = self.options.control_dt_s * 1000.0;

        if active.unwind.is_some() {
            let done = self.step_unwind(now_ms, snapshot, &mut events);
            let command = if done {
                None
            } else {
                Some(self.unwind_command(skill_id, seq))
            };
            return SkillStep { command, events };
        }

        if active.blocked_since_ms.is_some() {
            let active = self.active.as_ref().expect("active checked");
            let command = self.policy_command_for(
                active,
                snapshot,
                seq,
                now_ms,
                true,
                SkillPhase::PausedBlocked,
            );
            return SkillStep {
                command: Some(command),
                events,
            };
        }

        let reanchor = self
            .active
            .as_mut()
            .filter(|active| active.reanchor_pending)
            .map(|active| {
                active.reanchor_pending = false;
                active.completion_ticks = 0;
                active.best_error = f64::INFINITY;
                active.last_progress_elapsed_ms =
                    active.active_elapsed_ms(now_ms);
                active.phase = initial_phase(&active.goal.skill);
                let elapsed = active.active_elapsed_ms(now_ms);
                let mut evidence = evidence_for(
                    active,
                    true,
                    active.phase == SkillPhase::Unwind,
                );
                evidence.reanchored = true;
                (
                    active.goal.clone(),
                    active.phase,
                    active.attempt,
                    elapsed,
                    evidence,
                )
            });
        if let Some((goal, phase, attempt, elapsed, evidence)) = reanchor {
            self.last_reanchor = Some(measured_ee_poses(snapshot));
            events.push(self.emit(
                &goal,
                SkillStatus::Running,
                phase,
                attempt,
                elapsed,
                None,
                evidence,
            ));
        }

        let active = self.active.as_ref().expect("active checked");
        let elapsed_ms = active.active_elapsed_ms(now_ms);
        let ttl_elapsed_ms = active.ttl_elapsed_ms(now_ms);
        let ttl_ms = active.goal.ttl_ms;
        let timeout_ms = active.spec.timeout_s * 1000.0;

        if ttl_ms <= ttl_elapsed_ms {
            self.begin_failure(
                SkillFailure::TtlExpired { ttl_ms },
                now_ms,
                snapshot,
                &mut events,
            );
            return self.post_failure_step(seq, events);
        }
        if elapsed_ms as f64 >= timeout_ms {
            self.begin_failure(
                SkillFailure::Timeout { timeout_ms },
                now_ms,
                snapshot,
                &mut events,
            );
            return self.post_failure_step(seq, events);
        }
        if let Some(active_mut) = self.active.as_mut() {
            match active_mut.goal.skill {
                SkillKind::PickCube => {
                    active_mut.phase = pick_cube_phase(elapsed_ms);
                }
                SkillKind::HoldCube => {
                    active_mut.phase = hold_cube_phase(elapsed_ms);
                }
                _ => {}
            }
        }

        let active = self.active.as_ref().expect("active exists");
        let measurement =
            measure_completion(active, snapshot, &self.options, elapsed_ms);
        self.active
            .as_mut()
            .expect("active exists")
            .last_measured_evidence = measurement.evidence.clone();
        let stalled_ms = {
            let active_mut = self.active.as_mut().expect("active exists");
            if measurement.error + self.options.progress_epsilon
                < active_mut.best_error
            {
                active_mut.best_error = measurement.error;
                active_mut.last_progress_elapsed_ms = elapsed_ms;
            }
            let stalled = elapsed_ms
                .saturating_sub(active_mut.last_progress_elapsed_ms)
                as f64;
            let layer_in_progress = match active_mut.goal.skill {
                SkillKind::Stabilize => {
                    elapsed_ms < LAYER_STABILIZE_COMPLETE_MS
                }
                SkillKind::ApproachLayer => elapsed_ms < LAYER_APPROACH_MS,
                SkillKind::GraspLayer => elapsed_ms < LAYER_GRASP_COMPLETE_MS,
                SkillKind::ReleaseLayer => elapsed_ms < LAYER_RELEASE_MS,
                _ => false,
            };
            let stall_suppressed = (active_mut.goal.skill
                == SkillKind::PickCube
                && measurement.error <= 0.05)
                || (active_mut.goal.skill == SkillKind::HoldCube
                    && elapsed_ms < HOLD_COMPLETE_MS)
                || (active_mut.goal.skill == SkillKind::PlaceCube
                    && elapsed_ms < PLACE_COMPLETE_MS)
                || layer_in_progress;
            (stalled >= self.options.max_stall_ms
                && !measurement.complete
                && !stall_suppressed)
                .then_some(stalled)
        };
        if let Some(stalled_ms) = stalled_ms {
            self.begin_failure(
                SkillFailure::Stalled { stalled_ms },
                now_ms,
                snapshot,
                &mut events,
            );
            return self.post_failure_step(seq, events);
        }

        let mut evidence = measurement.evidence.clone();
        evidence.progress = measurement.progress;
        if measurement.complete {
            let active_mut = self.active.as_mut().expect("active exists");
            active_mut.completion_ticks =
                active_mut.completion_ticks.saturating_add(1);
            let ticks = active_mut.completion_ticks;
            evidence.completion_ticks = ticks;
            if ticks >= self.options.completion_ticks {
                let active = self.active.take().expect("active exists");
                match active.goal.skill {
                    SkillKind::HoldCube => {
                        self.cube_held = true;
                        self.clear_rotation_history();
                    }
                    SkillKind::PickCube => {
                        self.cube_held = false;
                    }
                    SkillKind::Home
                    | SkillKind::PlaceCube
                    | SkillKind::HandOpen
                    | SkillKind::HandClose
                    | SkillKind::MoveEe
                    | SkillKind::TouchCube => {
                        self.cube_held = false;
                        self.clear_rotation_history();
                    }
                    SkillKind::Stabilize => {
                        self.cube_held = true;
                    }
                    SkillKind::ReorientCube => {
                        self.clear_rotation_history();
                    }
                    SkillKind::RotateLayer => {
                        if let SkillParams::RotateLayer {
                            face,
                            angle_deg,
                            ..
                        } = &active.goal.params
                        {
                            if self.rotation_anchor.is_some_and(
                                |(anchor_face, _)| anchor_face == *face,
                            ) {
                                self.rotation_expected_deg = self
                                    .rotation_expected_deg
                                    .saturating_add(*angle_deg);
                            } else {
                                self.rotation_anchor = active
                                    .start_hinge_angle_rad
                                    .map(|angle| (*face, angle));
                                self.rotation_expected_deg = *angle_deg;
                            }
                        }
                    }
                    SkillKind::VerifyLayer => {
                        self.clear_rotation_history();
                    }
                    _ => {}
                }
                let done = self.emit(
                    &active.goal,
                    SkillStatus::Done,
                    SkillPhase::Verify,
                    active.attempt,
                    elapsed_ms,
                    None,
                    evidence,
                );
                events.push(done);
                return SkillStep {
                    command: None,
                    events,
                };
            }
            if active_mut.phase != SkillPhase::Verify {
                let active_mut = self.active.as_mut().expect("active exists");
                active_mut.phase = SkillPhase::Verify;
                let goal = active_mut.goal.clone();
                let attempt = active_mut.attempt;
                let verifying = self.emit(
                    &goal,
                    SkillStatus::Running,
                    SkillPhase::Verify,
                    attempt,
                    elapsed_ms,
                    None,
                    evidence,
                );
                events.push(verifying);
            }
        } else if let Some(active_mut) = self.active.as_mut() {
            active_mut.completion_ticks = 0;
        }

        let active = self.active.as_ref().expect("active exists");
        let command = self.policy_command_for(
            active,
            snapshot,
            seq,
            now_ms,
            false,
            active.phase,
        );
        let _ = dt_ms;
        SkillStep {
            command: Some(command),
            events,
        }
    }

    fn post_failure_step(
        &mut self,
        seq: u64,
        mut events: Vec<SkillEvent>,
    ) -> SkillStep {
        let Some(active) = self.active.as_ref() else {
            return SkillStep {
                command: None,
                events,
            };
        };
        let command = if active.unwind.is_some() {
            Some(self.unwind_command(active.goal.id, seq))
        } else {
            None
        };
        let _ = &mut events;
        SkillStep { command, events }
    }

    fn begin_failure(
        &mut self,
        failure: SkillFailure,
        now_ms: u64,
        snapshot: &StateSnapshot,
        events: &mut Vec<SkillEvent>,
    ) {
        let Some(mut active) = self.active.take() else {
            return;
        };
        self.cube_held = false;
        let retry_after = active.attempt <= active.spec.max_retries;
        let elapsed_ms = active.active_elapsed_ms(now_ms);
        let unwind_ticks = self.options.unwind_ticks;
        if retry_after {
            active.attempt = active.attempt.saturating_add(1);
            let mut evidence = active.last_measured_evidence.clone();
            evidence.unwind_required = true;
            evidence.retries = active.attempt.saturating_sub(1);
            let goal = active.goal.clone();
            let attempt = active.attempt;
            events.push(self.emit(
                &goal,
                SkillStatus::Running,
                SkillPhase::Unwind,
                attempt,
                elapsed_ms,
                Some(failure.clone()),
                evidence,
            ));
            active.phase = SkillPhase::Unwind;
            active.unwind = Some(UnwindPlan {
                remaining_ticks: unwind_ticks,
                retry_after,
            });
        } else {
            let mut evidence = active.last_measured_evidence.clone();
            evidence.unwind_required = true;
            evidence.retries = active.attempt.saturating_sub(1);
            let goal = active.goal.clone();
            let attempt = active.attempt;
            events.push(self.emit(
                &goal,
                SkillStatus::Failed,
                SkillPhase::Unwind,
                attempt,
                elapsed_ms,
                Some(failure.clone()),
                evidence,
            ));
            active.phase = SkillPhase::Unwind;
            active.unwind = Some(UnwindPlan {
                remaining_ticks: unwind_ticks,
                retry_after,
            });
        }
        self.active = Some(active);
        if unwind_ticks == 0 {
            self.finish_unwind(now_ms, snapshot, events);
        }
    }

    fn step_unwind(
        &mut self,
        now_ms: u64,
        snapshot: &StateSnapshot,
        events: &mut Vec<SkillEvent>,
    ) -> bool {
        let Some(active) = self.active.as_mut() else {
            return true;
        };
        let Some(unwind) = active.unwind.as_mut() else {
            return true;
        };
        if unwind.remaining_ticks > 1 {
            unwind.remaining_ticks -= 1;
            return false;
        }
        unwind.remaining_ticks = 1;
        self.finish_unwind(now_ms, snapshot, events);
        true
    }

    fn finish_unwind(
        &mut self,
        now_ms: u64,
        snapshot: &StateSnapshot,
        _events: &mut Vec<SkillEvent>,
    ) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        let Some(unwind) = active.unwind.take() else {
            return;
        };
        if unwind.retry_after {
            active.started_at_ms = now_ms;
            active.blocked_total_ms = 0;
            active.blocked_since_ms = None;
            active.reanchor_pending = false;
            active.last_progress_elapsed_ms = 0;
            active.best_error = f64::INFINITY;
            active.completion_ticks = 0;
            active.phase = initial_phase(&active.goal.skill);
            active.start_cube_position_m = snapshot.cube.position_m;
            active.start_hinge_angle_rad = face_from_goal(&active.goal.params)
                .and_then(|face| snapshot.hinge_angle_rad(face));
        } else {
            self.active = None;
        }
    }

    fn unwind_command(&self, skill_id: u64, seq: u64) -> PolicyCommand {
        let ttl_ticks = self.options.unwind_ticks.max(1);
        PolicyCommand {
            seq,
            skill_id,
            phase: SkillPhase::Unwind,
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
            desired_velocity: [0.0; 6],
            ttl_ticks,
            paused: true,
        }
    }

    fn policy_command_for(
        &self,
        active: &ActiveSkill,
        snapshot: &StateSnapshot,
        seq: u64,
        now_ms: u64,
        paused: bool,
        phase: SkillPhase,
    ) -> PolicyCommand {
        let elapsed_ms = active.active_elapsed_ms(now_ms);
        let (target_ee, target_hand) = policy_targets_for(active, elapsed_ms);
        let remaining_ms = active
            .goal
            .ttl_ms
            .saturating_sub(active.ttl_elapsed_ms(now_ms));
        let dt_ms = (self.options.control_dt_s * 1000.0).max(1.0);
        let ttl_ticks = ((remaining_ms as f64 / dt_ms).ceil() as u64).max(1);
        let _ = snapshot;
        PolicyCommand {
            seq,
            skill_id: active.goal.id,
            phase,
            target_ee,
            target_hand,
            desired_velocity: [0.0; 6],
            ttl_ticks: ttl_ticks.min(u64::from(u32::MAX)) as u32,
            paused,
        }
    }

    fn activate_next(
        &mut self,
        now_ms: u64,
        snapshot: &StateSnapshot,
        events: &mut Vec<SkillEvent>,
    ) {
        if self.active.is_some() {
            return;
        }
        while let Some(queued) = self.queue.pop_front() {
            let goal = queued.goal;
            if let Err(error) =
                self.validate_goal(&goal, snapshot, now_ms, false)
            {
                let reject = self.emit(
                    &goal,
                    SkillStatus::Rejected,
                    initial_phase(&goal.skill),
                    1,
                    now_ms.saturating_sub(queued.accepted_at_ms),
                    Some(SkillFailure::Stopped(error.to_string())),
                    SkillEvidence::default(),
                );
                events.push(reject);
                continue;
            }
            let Some(spec) =
                self.skills.skills.get(goal.skill.manifest_name()).cloned()
            else {
                let reject = self.emit(
                    &goal,
                    SkillStatus::Rejected,
                    initial_phase(&goal.skill),
                    1,
                    now_ms.saturating_sub(queued.accepted_at_ms),
                    Some(SkillFailure::Stopped(
                        "capability disappeared from manifest".to_owned(),
                    )),
                    SkillEvidence::default(),
                );
                events.push(reject);
                continue;
            };
            let active = self.start_active(
                goal,
                spec,
                queued.accepted_at_ms,
                now_ms,
                snapshot,
            );
            let running = self.emit(
                &active.goal,
                SkillStatus::Running,
                active.phase,
                active.attempt,
                0,
                None,
                SkillEvidence::default(),
            );
            events.push(running);
            self.active = Some(active);
            return;
        }
    }

    fn start_active(
        &mut self,
        goal: SkillGoal,
        spec: SkillSpec,
        accepted_at_ms: u64,
        started_at_ms: u64,
        snapshot: &StateSnapshot,
    ) -> ActiveSkill {
        let mut active = ActiveSkill::new(
            goal,
            spec,
            accepted_at_ms,
            started_at_ms,
            snapshot,
        );
        match &active.goal.params {
            SkillParams::RotateLayer { face, .. } => {
                let face = *face;
                if !matches!(
                    self.rotation_anchor,
                    Some((anchor_face, _)) if anchor_face == face
                ) {
                    self.rotation_anchor = snapshot
                        .hinge_angle_rad(face)
                        .map(|angle| (face, angle));
                    self.rotation_expected_deg = 0;
                }
            }
            SkillParams::VerifyLayer { face, .. } => {
                active.start_hinge_angle_rad =
                    self.rotation_anchor.and_then(|(anchor_face, angle)| {
                        (anchor_face == *face).then_some(angle)
                    });
            }
            _ => {}
        }
        active
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        goal: &SkillGoal,
        status: SkillStatus,
        phase: SkillPhase,
        attempt: u32,
        elapsed_ms: u64,
        failure: Option<SkillFailure>,
        evidence: SkillEvidence,
    ) -> SkillEvent {
        self.event_sequence += 1;
        SkillEvent {
            sequence: self.event_sequence,
            goal_id: goal.id,
            skill: goal.skill,
            status,
            phase,
            attempt,
            elapsed_ms,
            progress: evidence.progress,
            failure,
            evidence,
        }
    }
}

fn initial_phase(skill: &SkillKind) -> SkillPhase {
    match skill {
        SkillKind::Home
        | SkillKind::MoveEe
        | SkillKind::TouchCube
        | SkillKind::PickCube
        | SkillKind::HoldCube
        | SkillKind::ApproachLayer => SkillPhase::Approach,
        SkillKind::HandOpen => SkillPhase::Execute,
        SkillKind::HandClose | SkillKind::GraspLayer => SkillPhase::Grasp,
        SkillKind::Stabilize => SkillPhase::Hold,
        SkillKind::RotateLayer | SkillKind::ReorientCube => SkillPhase::Execute,
        SkillKind::ReleaseLayer | SkillKind::PlaceCube => SkillPhase::Release,
        SkillKind::VerifyLayer => SkillPhase::Verify,
    }
}

fn unsupported_layer_slot(goal: &SkillGoal) -> Option<String> {
    let (face, orientation) = match &goal.params {
        SkillParams::Stabilize { face, .. }
        | SkillParams::GraspLayer { face, .. } => (*face, None),
        SkillParams::ApproachLayer {
            face, orientation, ..
        }
        | SkillParams::RotateLayer {
            face, orientation, ..
        } => (*face, Some(*orientation)),
        _ => return None,
    };
    let slot_is_top = match orientation {
        Some(orientation) => orientation.top.canonical_face() == Some(face),
        None => face == Face::U,
    };
    (!slot_is_top).then(|| {
        format!(
            "physical layer turns are implemented only for the top slot; \
             face {} is not currently on top",
            face.as_str()
        )
    })
}

fn validate_params(
    goal: &SkillGoal,
    options: &SkillManagerOptions,
) -> Result<(), SkillError> {
    let mismatch = |reason: &str| SkillError::ParameterMismatch {
        skill: goal.skill,
        reason: reason.to_owned(),
    };
    match (&goal.skill, &goal.params) {
        (SkillKind::Home, SkillParams::Home { targets }) => {
            for target in targets {
                validate_ee_pose("home.target", *target, options)?;
            }
        }
        (SkillKind::MoveEe, SkillParams::MoveEe { side, target }) => {
            let _ = side;
            validate_ee_pose("move_ee.target", *target, options)?;
        }
        (SkillKind::HandOpen, SkillParams::Hand { synergy, .. })
            if *synergy == HandSynergy::Open => {}
        (SkillKind::HandClose, SkillParams::Hand { synergy, .. })
            if *synergy != HandSynergy::Open => {}
        (SkillKind::TouchCube, SkillParams::TouchCube { target, .. }) => {
            validate_ee_pose("touch_cube.target", *target, options)?;
        }
        (SkillKind::PickCube, SkillParams::PickCube { lift_height_m, .. }) => {
            if !lift_height_m.is_finite()
                || !(0.03..=0.18).contains(lift_height_m)
            {
                return Err(SkillError::InvalidParameter {
                    field: "pick_cube.lift_height_m".to_owned(),
                    reason: "must be finite and in 0.03..=0.18 m".to_owned(),
                });
            }
        }
        (SkillKind::HoldCube, SkillParams::HoldCube { stabilizer, turner })
            if stabilizer != turner => {}
        (SkillKind::Stabilize, SkillParams::Stabilize { .. }) => {}
        (
            SkillKind::ApproachLayer,
            SkillParams::ApproachLayer {
                stabilizer,
                turner,
                orientation,
                ..
            },
        ) => {
            if stabilizer == turner {
                return Err(mismatch(
                    "stabilizer and turner must be different hands",
                ));
            }
            validate_orientation(*orientation)?;
        }
        (
            SkillKind::GraspLayer,
            SkillParams::GraspLayer {
                stabilizer, turner, ..
            },
        ) if stabilizer != turner => {}
        (
            SkillKind::RotateLayer,
            SkillParams::RotateLayer {
                stabilizer,
                turner,
                angle_deg,
                orientation,
                ..
            },
        ) => {
            if stabilizer == turner {
                return Err(mismatch(
                    "stabilizer and turner must be different hands",
                ));
            }
            if *angle_deg == 0
                || angle_deg.unsigned_abs() > 180
                || angle_deg % 90 != 0
            {
                return Err(SkillError::InvalidParameter {
                    field: "rotate_layer.angle_deg".to_owned(),
                    reason: "must be a non-zero multiple of 90 in -180..=180"
                        .to_owned(),
                });
            }
            validate_orientation(*orientation)?;
        }
        (
            SkillKind::ReleaseLayer,
            SkillParams::ReleaseLayer { stabilizer, turner },
        ) if stabilizer != turner => {}
        (
            SkillKind::VerifyLayer,
            SkillParams::VerifyLayer {
                orientation,
                expected_angle_deg,
                ..
            },
        ) => {
            validate_orientation(*orientation)?;
            if expected_angle_deg.unsigned_abs() > 180 {
                return Err(SkillError::InvalidParameter {
                    field: "verify_layer.expected_angle_deg".to_owned(),
                    reason: "must be in -180..=180".to_owned(),
                });
            }
        }
        (
            SkillKind::ReorientCube,
            SkillParams::ReorientCube {
                target_orientation, ..
            },
        ) => validate_orientation(*target_orientation)?,
        (
            SkillKind::PlaceCube,
            SkillParams::PlaceCube {
                target_position_m, ..
            },
        ) => {
            if !target_position_m.iter().all(|v| v.is_finite()) {
                return Err(SkillError::InvalidParameter {
                    field: "place_cube.target_position_m".to_owned(),
                    reason: "coordinates must be finite".to_owned(),
                });
            }
            if target_position_m[2] < options.min_cube_height_m {
                return Err(SkillError::InvalidParameter {
                    field: "place_cube.target_position_m".to_owned(),
                    reason: "target is below the cube drop threshold"
                        .to_owned(),
                });
            }
        }
        _ => return Err(mismatch("wrong typed parameter variant")),
    }
    Ok(())
}

fn validate_ee_pose(
    field: &str,
    target: EndEffectorPose,
    options: &SkillManagerOptions,
) -> Result<(), SkillError> {
    if !target.position_m.iter().all(|v| v.is_finite()) {
        return Err(SkillError::InvalidParameter {
            field: field.to_owned(),
            reason: "position must be finite".to_owned(),
        });
    }
    let reach = vector_norm(target.position_m);
    if reach > options.max_ee_reach_m {
        return Err(SkillError::InvalidParameter {
            field: field.to_owned(),
            reason: format!(
                "position radius {reach:.3} m exceeds {:.3} m",
                options.max_ee_reach_m
            ),
        });
    }
    for (label, vector) in [
        ("palm_normal", target.palm_normal),
        ("finger_direction", target.finger_direction),
    ] {
        if !vector.iter().all(|v| v.is_finite()) {
            return Err(SkillError::InvalidParameter {
                field: format!("{field}.{label}"),
                reason: "vector must be finite".to_owned(),
            });
        }
        let norm = vector_norm(vector);
        if norm < 0.5 {
            return Err(SkillError::InvalidParameter {
                field: format!("{field}.{label}"),
                reason: "vector must be non-zero".to_owned(),
            });
        }
    }
    Ok(())
}

fn validate_orientation(
    orientation: CubeOrientation,
) -> Result<(), SkillError> {
    let Some(top) = orientation.top.canonical_face() else {
        return Err(SkillError::InvalidParameter {
            field: "orientation.top".to_owned(),
            reason: "unknown orientation color".to_owned(),
        });
    };
    let Some(front) = orientation.front.canonical_face() else {
        return Err(SkillError::InvalidParameter {
            field: "orientation.front".to_owned(),
            reason: "unknown orientation color".to_owned(),
        });
    };
    let Some(right) = orientation.right.canonical_face() else {
        return Err(SkillError::InvalidParameter {
            field: "orientation.right".to_owned(),
            reason: "unknown orientation color".to_owned(),
        });
    };
    if cross(right.normal(), top.normal()) != front.normal() {
        return Err(SkillError::InvalidParameter {
            field: "orientation".to_owned(),
            reason: "top/front/right do not form a right-handed triad"
                .to_owned(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct CompletionMeasurement {
    complete: bool,
    error: f64,
    progress: f64,
    evidence: SkillEvidence,
}

fn measure_completion(
    active: &ActiveSkill,
    snapshot: &StateSnapshot,
    options: &SkillManagerOptions,
    elapsed_ms: u64,
) -> CompletionMeasurement {
    let contact_count = hand_cube_contact_count(snapshot);
    let cube_supported = cube_supported_by_table(snapshot);
    let mut evidence = SkillEvidence {
        measured: true,
        completion_ticks: active.completion_ticks,
        progress: 0.0,
        position_error_m: None,
        orientation_error_rad: None,
        cube_supported: Some(cube_supported),
        hand_cube_contacts: contact_count,
        max_contact_force_n: snapshot.max_contact_force_n,
        blocked_ms: active.blocked_total_ms,
        reanchored: false,
        unwind_required: false,
        retries: active.attempt.saturating_sub(1),
    };
    let (complete, error) = match &active.goal.params {
        SkillParams::Home { targets } => {
            let mut max_error: f64 = 0.0;
            let mut ok = true;
            for side in ArmSide::ALL {
                let (pose_ok, pose_error, position, orientation) =
                    end_effector_completion(
                        snapshot,
                        side,
                        targets[side.index()],
                        options,
                    );
                ok &= pose_ok;
                max_error = max_error.max(pose_error);
                evidence.position_error_m = Some(
                    evidence.position_error_m.unwrap_or(0.0).max(position),
                );
                evidence.orientation_error_rad = Some(
                    evidence
                        .orientation_error_rad
                        .unwrap_or(0.0)
                        .max(orientation),
                );
            }
            (ok, max_error)
        }
        SkillParams::MoveEe { side, target } => {
            let (ok, error, position, orientation) =
                end_effector_completion(snapshot, *side, *target, options);
            evidence.position_error_m = Some(position);
            evidence.orientation_error_rad = Some(orientation);
            (ok, error)
        }
        SkillParams::Hand { side, synergy } => {
            let measured = hand_synergy_error(snapshot, *side, *synergy);
            let error = measured.unwrap_or(std::f64::consts::PI);
            let ok = measured
                .is_some_and(|error| error <= options.hand_tolerance_rad);
            evidence.orientation_error_rad = Some(error);
            (ok, error)
        }
        SkillParams::TouchCube { side, target } => {
            let (pose_ok, error, position, orientation) =
                end_effector_completion(snapshot, *side, *target, options);
            evidence.position_error_m = Some(position);
            evidence.orientation_error_rad = Some(orientation);
            let contact = side_cube_contact_count(snapshot, *side) > 0;
            (pose_ok && contact, error)
        }
        SkillParams::PickCube {
            side,
            lift_height_m,
        } => {
            let target_z = active.start_cube_position_m[2] + lift_height_m;
            let height_error = (target_z - snapshot.cube.position_m[2]).abs();
            let trajectory = pick_cube_trajectory(active, elapsed_ms);
            let pose_error = trajectory.target_ee[side.index()]
                .map(|target| {
                    end_effector_completion(snapshot, *side, target, options).1
                })
                .unwrap_or(f64::INFINITY);
            let error = if elapsed_ms >= PICK_GRASP_COMPLETE_MS {
                evidence.position_error_m = Some(height_error);
                height_error
            } else {
                evidence.position_error_m = Some(pose_error);
                pose_error
            };
            let contact = opposed_pad_contacts(snapshot, *side);
            let stable = snapshot.cube_speed_m_s() <= 0.20;
            let lifted = snapshot.cube.position_m[2]
                >= active.start_cube_position_m[2] + lift_height_m * 0.80;
            (
                elapsed_ms >= PICK_COMPLETE_MS
                    && contact
                    && !cube_supported
                    && stable
                    && lifted,
                error,
            )
        }
        SkillParams::HoldCube { .. } => {
            let left = side_cube_contact_count(snapshot, ArmSide::Left) > 0;
            let right = side_cube_contact_count(snapshot, ArmSide::Right) > 0;
            let stable = snapshot.cube_speed_m_s() <= HOLD_MAX_CUBE_SPEED_M_S
                && snapshot.cube_angular_speed_rad_s()
                    <= HOLD_MAX_CUBE_ANGULAR_SPEED_RAD_S;
            let error = if left && right {
                snapshot.cube_speed_m_s()
            } else {
                1.0
            };
            (
                elapsed_ms >= HOLD_COMPLETE_MS && left && right && stable,
                error,
            )
        }
        SkillParams::Stabilize { side, .. } => {
            let cube_z = snapshot.cube.position_m[2];
            let turner = side.opposite();
            let lower = side_lower_layer_contact_count(snapshot, *side, cube_z);
            let target =
                side_target_layer_contact_count(snapshot, *side, cube_z);
            let turner_contacts = side_cube_contact_count(snapshot, turner);
            let lifted = cube_z > options.min_cube_height_m + 0.03;
            let stable = snapshot.cube_speed_m_s() <= 0.20;
            let trajectory = layer_stabilize_trajectory(active, elapsed_ms);
            let pose_error = trajectory.target_ee[side.index()]
                .map(|target| {
                    end_effector_completion(snapshot, *side, target, options).1
                })
                .unwrap_or(f64::INFINITY);
            evidence.position_error_m = Some(pose_error);
            (
                elapsed_ms >= LAYER_STABILIZE_COMPLETE_MS
                    && lower >= 1
                    && target == 0
                    && turner_contacts == 0
                    && lifted
                    && stable,
                pose_error,
            )
        }
        SkillParams::ApproachLayer {
            turner, stabilizer, ..
        } => {
            let cube_z = snapshot.cube.position_m[2];
            let lower =
                side_lower_layer_contact_count(snapshot, *stabilizer, cube_z);
            let turn_contact =
                side_target_layer_contact_count(snapshot, *turner, cube_z);
            let trajectory = layer_approach_trajectory(active, elapsed_ms);
            let pose_error = trajectory.target_ee[turner.index()]
                .map(|target| {
                    end_effector_completion(snapshot, *turner, target, options)
                        .1
                })
                .unwrap_or(f64::INFINITY);
            evidence.position_error_m = Some(pose_error);
            (
                elapsed_ms >= LAYER_APPROACH_MS
                    && lower >= 1
                    && turn_contact == 0
                    && pose_error <= options.position_tolerance_m,
                pose_error,
            )
        }
        SkillParams::GraspLayer {
            turner, stabilizer, ..
        } => {
            let cube_z = snapshot.cube.position_m[2];
            let lower =
                side_lower_layer_contact_count(snapshot, *stabilizer, cube_z);
            let turn_contact =
                side_target_layer_contact_count(snapshot, *turner, cube_z);
            let stable = snapshot.cube_speed_m_s() <= 0.20;
            let contact_error =
                1.0 - f64::from(turn_contact.min(2) as u8) / 2.0;
            evidence.position_error_m = Some(contact_error);
            (
                elapsed_ms >= LAYER_GRASP_COMPLETE_MS
                    && lower >= 1
                    && turn_contact >= 2
                    && stable,
                contact_error,
            )
        }
        SkillParams::RotateLayer {
            face, angle_deg, ..
        } => {
            let start = active.start_hinge_angle_rad;
            let cube_z = snapshot.cube.position_m[2];
            let stabilizer = match &active.goal.params {
                SkillParams::RotateLayer { stabilizer, .. } => *stabilizer,
                _ => ArmSide::Left,
            };
            let lower =
                side_lower_layer_contact_count(snapshot, stabilizer, cube_z);
            let core_rotation = quat_angle_between(
                active.start_cube_orientation_quat,
                snapshot.cube.orientation_quat,
            );
            if let (Some(start), Some(current)) =
                (start, snapshot.hinge_angle_rad(*face))
            {
                let expected = f64::from(*angle_deg).to_radians();
                let observed = wrap_angle(current - start);
                let error = wrap_angle(observed - expected).abs();
                evidence.position_error_m = None;
                (
                    error <= options.layer_tolerance_rad
                        && lower >= 1
                        && core_rotation <= LAYER_CORE_MAX_ROTATION_RAD
                        && snapshot.cube_speed_m_s() <= 0.20,
                    error,
                )
            } else {
                (false, std::f64::consts::PI)
            }
        }
        SkillParams::ReleaseLayer { stabilizer, turner } => {
            let cube_z = snapshot.cube.position_m[2];
            let lower =
                side_lower_layer_contact_count(snapshot, *stabilizer, cube_z);
            let turner_contacts = side_cube_contact_count(snapshot, *turner);
            let stable = snapshot.cube_speed_m_s() <= 0.20;
            (
                elapsed_ms >= LAYER_RELEASE_MS
                    && lower >= 1
                    && turner_contacts == 0
                    && stable,
                snapshot.cube_speed_m_s() + f64::from(turner_contacts as u8),
            )
        }
        SkillParams::VerifyLayer {
            stabilizer,
            face,
            expected_angle_deg,
            ..
        } => {
            if let (Some(baseline), Some(angle)) = (
                active.start_hinge_angle_rad,
                snapshot.hinge_angle_rad(*face),
            ) {
                let expected = f64::from(*expected_angle_deg).to_radians();
                let observed = wrap_angle(angle - baseline);
                let error = wrap_angle(observed - expected).abs();
                let lower = side_lower_layer_contact_count(
                    snapshot,
                    *stabilizer,
                    snapshot.cube.position_m[2],
                );
                (
                    error <= options.layer_tolerance_rad
                        && lower >= 1
                        && snapshot.cube_speed_m_s() <= 0.20,
                    error,
                )
            } else {
                (false, std::f64::consts::PI)
            }
        }
        SkillParams::ReorientCube { .. } => {
            let left = side_cube_contact_count(snapshot, ArmSide::Left) > 0;
            let right = side_cube_contact_count(snapshot, ArmSide::Right) > 0;
            let stable = snapshot.cube_speed_m_s() <= 0.20;
            (left && right && stable, snapshot.cube_speed_m_s())
        }
        SkillParams::PlaceCube {
            target_position_m, ..
        } => {
            let position =
                distance3(snapshot.cube.position_m, *target_position_m);
            let clear = contact_count == 0;
            let stable = snapshot.cube_speed_m_s() <= 0.20;
            evidence.position_error_m = Some(position);
            (
                elapsed_ms >= PLACE_COMPLETE_MS
                    && position <= options.position_tolerance_m
                    && cube_supported
                    && clear
                    && stable,
                position,
            )
        }
    };
    let progress = if complete {
        1.0
    } else if error.is_finite() && error > 0.0 {
        (1.0 / (1.0 + error)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    evidence.progress = progress;
    CompletionMeasurement {
        complete,
        error,
        progress,
        evidence,
    }
}

fn end_effector_completion(
    snapshot: &StateSnapshot,
    side: ArmSide,
    target: EndEffectorPose,
    options: &SkillManagerOptions,
) -> (bool, f64, f64, f64) {
    let Some(state) = snapshot.end_effector(side.index()) else {
        return (false, 1.0, f64::INFINITY, std::f64::consts::PI);
    };
    let position_error = distance3(state.position_m, target.position_m);
    let normal_error = vector_angle(state.palm_normal, target.palm_normal);
    let finger_error =
        vector_angle(state.finger_direction, target.finger_direction);
    let orientation_error = normal_error.max(finger_error);
    let ok = position_error <= options.position_tolerance_m
        && orientation_error <= options.orientation_tolerance_rad;
    let error = position_error
        + orientation_error * options.position_tolerance_m
            / options.orientation_tolerance_rad;
    (ok, error, position_error, orientation_error)
}

fn hand_synergy_error(
    snapshot: &StateSnapshot,
    side: ArmSide,
    synergy: HandSynergy,
) -> Option<f64> {
    let mut maximum = 0.0_f64;
    for (name, target) in synergy_joint_targets(side, synergy) {
        let position = snapshot.joint(&name)?.position_rad;
        if !position.is_finite() {
            return None;
        }
        maximum = maximum.max((position - target).abs());
    }
    Some(maximum)
}

fn measured_ee_poses(snapshot: &StateSnapshot) -> [Option<EndEffectorPose>; 2] {
    std::array::from_fn(|index| {
        snapshot.end_effector(index).map(end_effector_pose)
    })
}

fn end_effector_pose(state: &EndEffectorState) -> EndEffectorPose {
    EndEffectorPose {
        position_m: state.position_m,
        palm_normal: state.palm_normal,
        finger_direction: state.finger_direction,
    }
}

#[derive(Debug, Clone, Copy)]
struct PickCubeTrajectory {
    target_ee: [Option<EndEffectorPose>; 2],
    target_hand: [HandSynergy; 2],
}

fn pick_cube_phase(elapsed_ms: u64) -> SkillPhase {
    let shape_end = PICK_APPROACH_MS + PICK_SHAPE_MS;
    let translate_end = shape_end + PICK_DESCEND_MS + PICK_TRANSLATE_MS;
    let close_end = translate_end + PICK_CLOSE_MS;
    if elapsed_ms < translate_end {
        SkillPhase::Approach
    } else if elapsed_ms < close_end {
        SkillPhase::Grasp
    } else if elapsed_ms < PICK_GRASP_COMPLETE_MS {
        SkillPhase::Execute
    } else {
        SkillPhase::Hold
    }
}

fn pick_cube_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> PickCubeTrajectory {
    let SkillParams::PickCube {
        side,
        lift_height_m,
    } = &active.goal.params
    else {
        return PickCubeTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let opening_sign = -side.x_sign();
    let start_cube = active.start_cube_position_m;
    let closed_low = EndEffectorPose {
        position_m: [
            start_cube[0] + opening_sign * 0.0106,
            start_cube[1] + 0.005,
            start_cube[2] + 0.0759,
        ],
        palm_normal: [0.0, 0.0, -1.0],
        finger_direction: [0.0, -1.0, 0.0],
    };
    let open_low = EndEffectorPose {
        position_m: [
            start_cube[0] + opening_sign * 0.0166,
            closed_low.position_m[1],
            closed_low.position_m[2],
        ],
        ..closed_low
    };
    let mut open_high = open_low;
    open_high.position_m[2] += 0.11;
    let mut closed_high = closed_low;
    closed_high.position_m[2] += *lift_height_m;
    let shape_end = PICK_APPROACH_MS + PICK_SHAPE_MS;
    let descend_end = shape_end + PICK_DESCEND_MS;
    let translate_end = descend_end + PICK_TRANSLATE_MS;
    let close_end = translate_end + PICK_CLOSE_MS;
    let (target, hand) = if elapsed_ms < PICK_APPROACH_MS {
        (open_high, HandSynergy::Open)
    } else if elapsed_ms < shape_end {
        (open_high, HandSynergy::PinchOpen)
    } else if elapsed_ms < descend_end {
        let t = (elapsed_ms - shape_end) as f64 / PICK_DESCEND_MS as f64;
        (
            interpolate_ee_pose(open_high, open_low, t),
            HandSynergy::PinchOpen,
        )
    } else if elapsed_ms < translate_end {
        let t = (elapsed_ms - descend_end) as f64 / PICK_TRANSLATE_MS as f64;
        (
            interpolate_ee_pose(open_low, closed_low, t),
            HandSynergy::PinchOpen,
        )
    } else if elapsed_ms < close_end {
        (closed_low, HandSynergy::Pinch)
    } else if elapsed_ms < PICK_GRASP_COMPLETE_MS {
        let t = (elapsed_ms - close_end) as f64 / PICK_LIFT_MS as f64;
        (
            interpolate_ee_pose(closed_low, closed_high, t),
            HandSynergy::Pinch,
        )
    } else {
        (closed_high, HandSynergy::Pinch)
    };
    let mut target_ee = [None, None];
    target_ee[side.index()] = Some(target);
    let mut target_hand = [HandSynergy::Open; 2];
    target_hand[side.index()] = hand;
    PickCubeTrajectory {
        target_ee,
        target_hand,
    }
}

#[derive(Debug, Clone, Copy)]
struct HoldCubeTrajectory {
    target_ee: [Option<EndEffectorPose>; 2],
    target_hand: [HandSynergy; 2],
}

fn hold_cube_phase(elapsed_ms: u64) -> SkillPhase {
    if elapsed_ms < HOLD_CONTACT_MS {
        SkillPhase::Approach
    } else {
        SkillPhase::Hold
    }
}

fn hold_cube_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> HoldCubeTrajectory {
    let start_cube = active.start_cube_position_m;
    let target_ee = std::array::from_fn(|index| {
        let side = ArmSide::ALL[index];
        let sign = side.x_sign();
        let low = EndEffectorPose {
            position_m: [
                start_cube[0] + sign * HOLD_PALM_X_OFFSET_M,
                start_cube[1] + sign * HOLD_PALM_Y_OFFSET_M,
                start_cube[2] + HOLD_PALM_Z_OFFSET_M,
            ],
            palm_normal: [-sign, 0.0, 0.0],
            finger_direction: [0.0, 0.0, -1.0],
        };
        let high = EndEffectorPose {
            position_m: [
                low.position_m[0],
                low.position_m[1],
                start_cube[2] + HOLD_APPROACH_HEIGHT_M,
            ],
            ..low
        };
        let target = if elapsed_ms < HOLD_APPROACH_MS {
            high
        } else if elapsed_ms < HOLD_CONTACT_MS {
            let t =
                (elapsed_ms - HOLD_APPROACH_MS) as f64 / HOLD_DESCEND_MS as f64;
            interpolate_ee_pose(high, low, t)
        } else {
            low
        };
        Some(target)
    });
    HoldCubeTrajectory {
        target_ee,
        target_hand: [HandSynergy::Brace; 2],
    }
}

#[derive(Debug, Clone, Copy)]
struct PlaceCubeTrajectory {
    target_ee: [Option<EndEffectorPose>; 2],
    target_hand: [HandSynergy; 2],
}

fn place_cube_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> PlaceCubeTrajectory {
    let SkillParams::PlaceCube {
        side,
        target_position_m,
    } = &active.goal.params
    else {
        return PlaceCubeTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let opening_sign = -side.x_sign();
    let start = active.start_cube_position_m;
    let target = *target_position_m;
    let hold = EndEffectorPose {
        position_m: [
            start[0] + opening_sign * PLACE_GRASP_X_OFFSET_M,
            start[1] + PLACE_GRASP_Y_OFFSET_M,
            start[2],
        ],
        palm_normal: [0.0, 0.0, -1.0],
        finger_direction: [0.0, -1.0, 0.0],
    };
    // Rotate the hand about the palm normal before descending.  The pickup
    // orientation sits on the wrist-pitch stop when the cube is lowered;
    // this small tilt keeps the place trajectory inside the joint range.
    let safe_hold = EndEffectorPose {
        finger_direction: [-side.x_sign() * 0.35, -1.0, 0.0],
        ..hold
    };
    let mut high = safe_hold;
    high.position_m[2] += PLACE_CLEAR_HEIGHT_M;
    let mut over_target = high;
    over_target.position_m[0] =
        target[0] + opening_sign * PLACE_GRASP_X_OFFSET_M;
    over_target.position_m[1] = target[1] + PLACE_GRASP_Y_OFFSET_M;
    let low = EndEffectorPose {
        position_m: [
            over_target.position_m[0],
            over_target.position_m[1],
            target[2] + PLACE_RELEASE_HEIGHT_M,
        ],
        ..over_target
    };
    let mut retracted = low;
    retracted.position_m[2] += PLACE_RETRACT_HEIGHT_M;
    let translate_end = PLACE_LIFT_MS + PLACE_TRANSLATE_MS;
    let descend_end = translate_end + PLACE_DESCEND_MS;
    let (pose, hand) = if elapsed_ms < PLACE_LIFT_MS {
        let t = elapsed_ms as f64 / PLACE_LIFT_MS as f64;
        (interpolate_ee_pose(hold, high, t), HandSynergy::Pinch)
    } else if elapsed_ms < translate_end {
        let t = (elapsed_ms - PLACE_LIFT_MS) as f64 / PLACE_TRANSLATE_MS as f64;
        (
            interpolate_ee_pose(high, over_target, t),
            HandSynergy::Pinch,
        )
    } else if elapsed_ms < descend_end {
        let t = (elapsed_ms - translate_end) as f64 / PLACE_DESCEND_MS as f64;
        (interpolate_ee_pose(over_target, low, t), HandSynergy::Pinch)
    } else if elapsed_ms < PLACE_OPEN_START_MS + PLACE_OPEN_MS {
        (low, HandSynergy::PinchOpen)
    } else if elapsed_ms < PLACE_COMPLETE_MS - PLACE_SETTLE_MS {
        let t = (elapsed_ms - (PLACE_OPEN_START_MS + PLACE_OPEN_MS)) as f64
            / PLACE_RETRACT_MS as f64;
        (interpolate_ee_pose(low, retracted, t), HandSynergy::Open)
    } else {
        (retracted, HandSynergy::Open)
    };
    let mut target_ee = [None, None];
    target_ee[side.index()] = Some(pose);
    let mut target_hand = [HandSynergy::Open; 2];
    target_hand[side.index()] = hand;
    PlaceCubeTrajectory {
        target_ee,
        target_hand,
    }
}

#[derive(Debug, Clone, Copy)]
struct LayerTrajectory {
    target_ee: [Option<EndEffectorPose>; 2],
    target_hand: [HandSynergy; 2],
}

fn layer_side_sign(side: ArmSide) -> f64 {
    side.x_sign()
}

fn layer_cradle_pose(
    cube_center_m: [f64; 3],
    _side: ArmSide,
) -> EndEffectorPose {
    EndEffectorPose {
        position_m: [
            cube_center_m[0],
            cube_center_m[1] + LAYER_CRADLE_Y_OFFSET_M,
            cube_center_m[2] - LAYER_CRADLE_Z_OFFSET_M,
        ],
        palm_normal: [0.0, 0.0, 1.0],
        finger_direction: [1.0, 0.0, 0.0],
    }
}

fn layer_cradle_stage_pose(
    cube_center_m: [f64; 3],
    side: ArmSide,
) -> EndEffectorPose {
    let sign = layer_side_sign(side);
    EndEffectorPose {
        position_m: [
            cube_center_m[0] + sign * LAYER_CRADLE_STAGE_X_OFFSET_M,
            cube_center_m[1] + LAYER_CRADLE_Y_OFFSET_M,
            cube_center_m[2] - LAYER_CRADLE_Z_OFFSET_M,
        ],
        palm_normal: [0.0, 0.0, 1.0],
        finger_direction: [1.0, 0.0, 0.0],
    }
}

fn layer_cradle_high_pose(
    cube_center_m: [f64; 3],
    side: ArmSide,
) -> EndEffectorPose {
    let sign = layer_side_sign(side);
    EndEffectorPose {
        position_m: [
            cube_center_m[0] + sign * LAYER_CRADLE_STAGE_X_OFFSET_M,
            cube_center_m[1] + LAYER_CRADLE_Y_OFFSET_M,
            cube_center_m[2] + 0.10,
        ],
        palm_normal: [0.0, 0.0, 1.0],
        finger_direction: [1.0, 0.0, 0.0],
    }
}

fn layer_side_stage_pose(
    cube_center_m: [f64; 3],
    side: ArmSide,
    z_offset_m: f64,
) -> EndEffectorPose {
    let sign = layer_side_sign(side);
    EndEffectorPose {
        position_m: [
            cube_center_m[0] + sign * LAYER_SIDE_STAGE_OFFSET_M,
            cube_center_m[1],
            cube_center_m[2] + z_offset_m,
        ],
        palm_normal: [-sign, 0.0, 0.0],
        finger_direction: [0.0, 0.0, -1.0],
    }
}

fn layer_side_turner_pose(
    cube_center_m: [f64; 3],
    side: ArmSide,
    angle_rad: f64,
) -> EndEffectorPose {
    let sign = layer_side_sign(side);
    let normal = rotate_z([-sign, 0.0, 0.0], angle_rad);
    EndEffectorPose {
        position_m: [
            cube_center_m[0] - normal[0] * 0.075,
            cube_center_m[1] - normal[1] * 0.075,
            cube_center_m[2] + LAYER_SIDE_TURNER_Z_OFFSET_M,
        ],
        palm_normal: normal,
        finger_direction: [0.0, 0.0, -1.0],
    }
}

fn layer_clear_pose(cube_center_m: [f64; 3], side: ArmSide) -> EndEffectorPose {
    let sign = layer_side_sign(side);
    EndEffectorPose {
        position_m: [
            cube_center_m[0] + sign * LAYER_CLEAR_OFFSET_M,
            cube_center_m[1],
            cube_center_m[2] + LAYER_SIDE_HIGH_OFFSET_M,
        ],
        palm_normal: [-sign, 0.0, 0.0],
        finger_direction: [0.0, 0.0, -1.0],
    }
}

fn layer_park_pose(cube_center_m: [f64; 3], side: ArmSide) -> EndEffectorPose {
    let sign = layer_side_sign(side);
    EndEffectorPose {
        position_m: [
            cube_center_m[0] + sign * 0.20,
            cube_center_m[1],
            cube_center_m[2] + 0.15,
        ],
        palm_normal: [-sign, 0.0, 0.0],
        finger_direction: [0.0, 0.0, -1.0],
    }
}

fn layer_phase_pose(
    active: &ActiveSkill,
    side: ArmSide,
    start: EndEffectorPose,
    waypoints: &[(u64, EndEffectorPose)],
    elapsed_ms: u64,
) -> EndEffectorPose {
    let mut pose = start;
    let mut start_ms = 0_u64;
    for (end_ms, waypoint) in waypoints {
        if elapsed_ms < *end_ms {
            let duration = end_ms.saturating_sub(start_ms).max(1);
            let t =
                elapsed_ms.saturating_sub(start_ms) as f64 / duration as f64;
            let interpolated = interpolate_ee_pose(pose, *waypoint, t);
            let _ = (active, side);
            return interpolated;
        }
        pose = *waypoint;
        start_ms = *end_ms;
    }
    pose
}

fn layer_stabilize_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> LayerTrajectory {
    let SkillParams::Stabilize { side, .. } = &active.goal.params else {
        return LayerTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let stabilizer = *side;
    let turner = stabilizer.opposite();
    let cube = active.start_cube_position_m;
    let cradle = layer_cradle_pose(cube, stabilizer);
    let high = layer_cradle_high_pose(cube, stabilizer);
    let stage = layer_cradle_stage_pose(cube, stabilizer);
    let start_s = active.start_ee_poses[stabilizer.index()].unwrap_or(high);
    let high_hold_orientation = EndEffectorPose {
        position_m: high.position_m,
        palm_normal: start_s.palm_normal,
        finger_direction: start_s.finger_direction,
    };
    let rotate_end = LAYER_STABILIZE_APPROACH_MS + LAYER_STABILIZE_ROTATE_MS;
    let descend_end = rotate_end + LAYER_STABILIZE_DESCEND_MS;
    let stage_hold_end = descend_end + LAYER_STABILIZE_STAGE_HOLD_MS;
    let target_s = layer_phase_pose(
        active,
        stabilizer,
        start_s,
        &[
            (LAYER_STABILIZE_APPROACH_MS, high_hold_orientation),
            (rotate_end, high),
            (descend_end, stage),
            (stage_hold_end, stage),
            (LAYER_STABILIZE_CRADLE_MS, cradle),
            (LAYER_STABILIZE_COMPLETE_MS, cradle),
        ],
        elapsed_ms,
    );
    let high_turner = layer_park_pose(cube, turner);
    let start_t = active.start_ee_poses[turner.index()].unwrap_or(high_turner);
    let mut lower_t = start_t;
    lower_t.position_m[2] -= 0.011;
    let target_t = layer_phase_pose(
        active,
        turner,
        start_t,
        &[
            (LAYER_STABILIZE_CRADLE_MS.saturating_sub(1_000), start_t),
            (LAYER_STABILIZE_CRADLE_MS.saturating_sub(200), lower_t),
            (LAYER_STABILIZE_CRADLE_MS, lower_t),
            (LAYER_STABILIZE_COMPLETE_MS, high_turner),
        ],
        elapsed_ms,
    );
    let mut ee = [None, None];
    ee[stabilizer.index()] = Some(target_s);
    ee[turner.index()] = Some(target_t);
    let mut hands = [HandSynergy::Open; 2];
    hands[stabilizer.index()] = if elapsed_ms < LAYER_STABILIZE_CRADLE_MS + 400
    {
        HandSynergy::Open
    } else {
        HandSynergy::Power
    };
    hands[turner.index()] = if elapsed_ms < LAYER_STABILIZE_CRADLE_MS {
        HandSynergy::Pinch
    } else {
        HandSynergy::LayerRelease
    };
    LayerTrajectory {
        target_ee: ee,
        target_hand: hands,
    }
}

fn layer_approach_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> LayerTrajectory {
    let SkillParams::ApproachLayer {
        stabilizer, turner, ..
    } = &active.goal.params
    else {
        return LayerTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let cube = active.start_cube_position_m;
    let cradle = active.start_ee_poses[stabilizer.index()]
        .unwrap_or_else(|| layer_cradle_pose(cube, *stabilizer));
    let high = layer_side_stage_pose(cube, *turner, LAYER_SIDE_HIGH_OFFSET_M);
    let start = active.start_ee_poses[turner.index()].unwrap_or(high);
    let target = layer_phase_pose(
        active,
        *turner,
        start,
        &[(LAYER_APPROACH_MS, high)],
        elapsed_ms,
    );
    let mut ee = [None, None];
    ee[stabilizer.index()] = Some(cradle);
    ee[turner.index()] = Some(target);
    let mut hands = [HandSynergy::Open; 2];
    hands[stabilizer.index()] = HandSynergy::Cradle;
    hands[turner.index()] = HandSynergy::PinchOpen;
    LayerTrajectory {
        target_ee: ee,
        target_hand: hands,
    }
}

fn layer_grasp_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> LayerTrajectory {
    let SkillParams::GraspLayer {
        stabilizer, turner, ..
    } = &active.goal.params
    else {
        return LayerTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let cube = active.start_cube_position_m;
    let cradle = layer_cradle_pose(cube, *stabilizer);
    let open_low =
        layer_side_stage_pose(cube, *turner, LAYER_SIDE_TURNER_Z_OFFSET_M);
    let close_low = layer_side_turner_pose(cube, *turner, 0.0);
    let start = active.start_ee_poses[turner.index()].unwrap_or(open_low);
    let translate_end = LAYER_GRASP_DESCEND_MS + LAYER_GRASP_TRANSLATE_MS;
    let target = layer_phase_pose(
        active,
        *turner,
        start,
        &[
            (LAYER_GRASP_DESCEND_MS, open_low),
            (translate_end, close_low),
            (LAYER_GRASP_COMPLETE_MS, close_low),
        ],
        elapsed_ms,
    );
    let mut ee = [None, None];
    ee[stabilizer.index()] = Some(cradle);
    ee[turner.index()] = Some(target);
    let mut hands = [HandSynergy::Open; 2];
    hands[stabilizer.index()] = HandSynergy::Cradle;
    hands[turner.index()] = if elapsed_ms < translate_end {
        HandSynergy::PinchOpen
    } else {
        HandSynergy::Pinch
    };
    LayerTrajectory {
        target_ee: ee,
        target_hand: hands,
    }
}

fn layer_rotate_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> LayerTrajectory {
    let SkillParams::RotateLayer {
        stabilizer,
        turner,
        angle_deg,
        ..
    } = &active.goal.params
    else {
        return LayerTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let cube = active.start_cube_position_m;
    let cradle = active.start_ee_poses[stabilizer.index()]
        .unwrap_or_else(|| layer_cradle_pose(cube, *stabilizer));
    let fraction = (elapsed_ms as f64 / LAYER_ROTATE_MS as f64).clamp(0.0, 1.0);
    let angle = f64::from(*angle_deg).to_radians() * fraction;
    let target = layer_side_turner_pose(cube, *turner, angle);
    let mut ee = [None, None];
    ee[stabilizer.index()] = Some(cradle);
    ee[turner.index()] = Some(target);
    let mut hands = [HandSynergy::Open; 2];
    hands[stabilizer.index()] = HandSynergy::Cradle;
    hands[turner.index()] = HandSynergy::Pinch;
    LayerTrajectory {
        target_ee: ee,
        target_hand: hands,
    }
}

fn layer_release_trajectory(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> LayerTrajectory {
    let SkillParams::ReleaseLayer { stabilizer, turner } = &active.goal.params
    else {
        return LayerTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let cube = active.start_cube_position_m;
    let cradle = active.start_ee_poses[stabilizer.index()]
        .unwrap_or_else(|| layer_cradle_pose(cube, *stabilizer));
    let clear = layer_clear_pose(cube, *turner);
    let start = active.start_ee_poses[turner.index()].unwrap_or(clear);
    let target = layer_phase_pose(
        active,
        *turner,
        start,
        &[(LAYER_RELEASE_MS, clear)],
        elapsed_ms,
    );
    let mut ee = [None, None];
    ee[stabilizer.index()] = Some(cradle);
    ee[turner.index()] = Some(target);
    let mut hands = [HandSynergy::Open; 2];
    hands[stabilizer.index()] = HandSynergy::Cradle;
    hands[turner.index()] = HandSynergy::LayerRelease;
    LayerTrajectory {
        target_ee: ee,
        target_hand: hands,
    }
}

fn layer_verify_trajectory(
    active: &ActiveSkill,
    _elapsed_ms: u64,
) -> LayerTrajectory {
    let SkillParams::VerifyLayer {
        stabilizer, turner, ..
    } = &active.goal.params
    else {
        return LayerTrajectory {
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
        };
    };
    let cube = active.start_cube_position_m;
    let cradle = active.start_ee_poses[stabilizer.index()]
        .unwrap_or_else(|| layer_cradle_pose(cube, *stabilizer));
    let mut ee = [None, None];
    ee[stabilizer.index()] = Some(cradle);
    ee[turner.index()] = active.start_ee_poses[turner.index()];
    let mut hands = [HandSynergy::Open; 2];
    hands[stabilizer.index()] = HandSynergy::Cradle;
    hands[turner.index()] = HandSynergy::Open;
    LayerTrajectory {
        target_ee: ee,
        target_hand: hands,
    }
}

fn rotate_z(vector: [f64; 3], angle_rad: f64) -> [f64; 3] {
    let (sin, cos) = angle_rad.sin_cos();
    [
        vector[0] * cos - vector[1] * sin,
        vector[0] * sin + vector[1] * cos,
        vector[2],
    ]
}

fn policy_targets_for(
    active: &ActiveSkill,
    elapsed_ms: u64,
) -> ([Option<EndEffectorPose>; 2], [HandSynergy; 2]) {
    match active.goal.skill {
        SkillKind::PickCube => {
            let trajectory = pick_cube_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::HoldCube => {
            let trajectory = hold_cube_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::PlaceCube => {
            let trajectory = place_cube_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::Stabilize => {
            let trajectory = layer_stabilize_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::ApproachLayer => {
            let trajectory = layer_approach_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::GraspLayer => {
            let trajectory = layer_grasp_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::RotateLayer => {
            let trajectory = layer_rotate_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::ReleaseLayer => {
            let trajectory = layer_release_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        SkillKind::VerifyLayer => {
            let trajectory = layer_verify_trajectory(active, elapsed_ms);
            (trajectory.target_ee, trajectory.target_hand)
        }
        _ => policy_targets(&active.goal.params),
    }
}

fn policy_targets(
    params: &SkillParams,
) -> ([Option<EndEffectorPose>; 2], [HandSynergy; 2]) {
    let mut ee = [None, None];
    let mut hands = [HandSynergy::Open, HandSynergy::Open];
    match params {
        SkillParams::Home { targets } => {
            ee = [Some(targets[0]), Some(targets[1])];
        }
        SkillParams::MoveEe { side, target }
        | SkillParams::TouchCube { side, target } => {
            ee[side.index()] = Some(*target);
        }
        SkillParams::PickCube { .. } => {}
        SkillParams::Hand { side, synergy } => {
            hands[side.index()] = *synergy;
        }
        SkillParams::HoldCube { stabilizer, turner } => {
            hands[stabilizer.index()] = HandSynergy::Brace;
            hands[turner.index()] = HandSynergy::Brace;
        }
        SkillParams::Stabilize { side, .. } => {
            hands[side.index()] = HandSynergy::Brace;
            hands[side.opposite().index()] = HandSynergy::Brace;
        }
        SkillParams::ApproachLayer {
            stabilizer, turner, ..
        } => {
            hands[stabilizer.index()] = HandSynergy::Cradle;
            hands[turner.index()] = HandSynergy::Pad;
        }
        SkillParams::GraspLayer {
            stabilizer, turner, ..
        } => {
            hands[stabilizer.index()] = HandSynergy::Cradle;
            hands[turner.index()] = HandSynergy::Pinch;
        }
        SkillParams::RotateLayer {
            stabilizer, turner, ..
        } => {
            hands[stabilizer.index()] = HandSynergy::Cradle;
            hands[turner.index()] = HandSynergy::Hook;
        }
        SkillParams::ReleaseLayer { stabilizer, turner } => {
            hands[stabilizer.index()] = HandSynergy::Cradle;
            hands[turner.index()] = HandSynergy::Open;
        }
        SkillParams::VerifyLayer { .. } => {}
        SkillParams::ReorientCube { stabilizer, .. } => {
            hands[stabilizer.index()] = HandSynergy::Cradle;
            hands[stabilizer.opposite().index()] = HandSynergy::Pinch;
        }
        SkillParams::PlaceCube { .. } => {}
    }
    (ee, hands)
}

fn evidence_for(
    active: &ActiveSkill,
    measured: bool,
    unwind_required: bool,
) -> SkillEvidence {
    SkillEvidence {
        measured,
        completion_ticks: active.completion_ticks,
        progress: 0.0,
        position_error_m: None,
        orientation_error_rad: None,
        cube_supported: None,
        hand_cube_contacts: 0,
        max_contact_force_n: 0.0,
        blocked_ms: active.blocked_total_ms,
        reanchored: active.reanchor_pending,
        unwind_required,
        retries: active.attempt.saturating_sub(1),
    }
}

fn face_from_goal(
    params: &SkillParams,
) -> Option<crate::deepseek::protocol::Face> {
    match params {
        SkillParams::RotateLayer { face, .. }
        | SkillParams::VerifyLayer { face, .. }
        | SkillParams::Stabilize { face, .. } => Some(*face),
        _ => None,
    }
}

fn hand_cube_contact_count(snapshot: &StateSnapshot) -> usize {
    snapshot
        .contacts
        .iter()
        .filter(|contact| contact_involves_hand_and_cube(contact))
        .count()
}

fn side_cube_contact_count(snapshot: &StateSnapshot, side: ArmSide) -> usize {
    snapshot
        .contacts
        .iter()
        .filter(|contact| contact_involves_side_and_cube(contact, side))
        .count()
}

fn side_lower_layer_contact_count(
    snapshot: &StateSnapshot,
    side: ArmSide,
    cube_center_z_m: f64,
) -> usize {
    let seam_z =
        cube_center_z_m + LAYER_TOP_SEAM_OFFSET_M - LAYER_CONTACT_Z_MARGIN_M;
    snapshot
        .contacts
        .iter()
        .filter(|contact| {
            contact_involves_side_and_cube(contact, side)
                && contact.pos_m[2] <= seam_z
        })
        .count()
}

fn side_target_layer_contact_count(
    snapshot: &StateSnapshot,
    side: ArmSide,
    cube_center_z_m: f64,
) -> usize {
    let seam_z =
        cube_center_z_m + LAYER_TOP_SEAM_OFFSET_M - LAYER_CONTACT_Z_MARGIN_M;
    snapshot
        .contacts
        .iter()
        .filter(|contact| {
            contact_involves_side_and_cube(contact, side)
                && contact.pos_m[2] >= seam_z
        })
        .count()
}

fn quat_angle_between(left: [f64; 4], right: [f64; 4]) -> f64 {
    let dot = left
        .iter()
        .zip(right.iter())
        .map(|(left, right)| left * right)
        .sum::<f64>()
        .abs()
        .clamp(0.0, 1.0);
    2.0 * dot.acos()
}

fn cube_pose_is_axis_aligned_upright(quaternion: [f64; 4]) -> bool {
    let norm = quaternion
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 0.5 {
        return false;
    }
    let basis = quat_to_basis(quaternion);
    basis.iter().flatten().all(|value| {
        value.abs() <= PICK_AXIS_ALIGNMENT_TOLERANCE
            || (1.0 - value.abs()).abs() <= PICK_AXIS_ALIGNMENT_TOLERANCE
    }) && basis[2][2] >= 1.0 - PICK_AXIS_ALIGNMENT_TOLERANCE
}

fn opposed_pad_contacts(snapshot: &StateSnapshot, side: ArmSide) -> bool {
    let prefix = side.as_str();
    let has_pad = |digit: &str| {
        let expected = format!("{prefix}_{digit}_pad");
        snapshot.contacts.iter().any(|contact| {
            contact_involves_side_and_cube(contact, side)
                && [&contact.geom1, &contact.geom2]
                    .into_iter()
                    .flatten()
                    .any(|name| name == &expected)
        })
    };
    has_pad("thumb") && has_pad("pinky")
}

fn contact_involves_hand_and_cube(contact: &ContactSummary) -> bool {
    ArmSide::ALL
        .into_iter()
        .any(|side| contact_involves_side_and_cube(contact, side))
}

fn contact_involves_side_and_cube(
    contact: &ContactSummary,
    side: ArmSide,
) -> bool {
    let prefix = side.as_str();
    let side_body = |body: &Option<String>| {
        body.as_deref().is_some_and(|name| name.starts_with(prefix))
    };
    let cube_body =
        |body: &Option<String>| body.as_deref().is_some_and(is_cube_body_name);
    (side_body(&contact.body1) && cube_body(&contact.body2))
        || (side_body(&contact.body2) && cube_body(&contact.body1))
}

fn is_cube_body_name(name: &str) -> bool {
    name == "core"
        || name.contains("cube")
        || name.split('_').all(|token| {
            matches!(token, "pX" | "nX" | "pY" | "nY" | "pZ" | "nZ")
        })
}

fn cube_supported_by_table(snapshot: &StateSnapshot) -> bool {
    snapshot.contacts.iter().any(|contact| {
        let cube = contact.body1.as_deref().is_some_and(is_cube_body_name)
            || contact.body2.as_deref().is_some_and(is_cube_body_name);
        let table = contact.body1.as_deref().is_some_and(is_support_name)
            || contact.body2.as_deref().is_some_and(is_support_name);
        cube && table
    })
}

fn is_support_name(name: &str) -> bool {
    matches!(name, "table" | "table_mat" | "floor")
}

fn wrap_angle(angle: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    (angle + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI
}

fn vector_norm(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
        .sqrt()
}

fn distance3(left: [f64; 3], right: [f64; 3]) -> f64 {
    vector_norm([left[0] - right[0], left[1] - right[1], left[2] - right[2]])
}

fn interpolate_ee_pose(
    start: EndEffectorPose,
    end: EndEffectorPose,
    t: f64,
) -> EndEffectorPose {
    let t = t.clamp(0.0, 1.0);
    let mix = |left: f64, right: f64| left + (right - left) * t;
    let rotation = quat_slerp(pose_quaternion(start), pose_quaternion(end), t);
    let basis = quat_to_basis(rotation);
    EndEffectorPose {
        position_m: [
            mix(start.position_m[0], end.position_m[0]),
            mix(start.position_m[1], end.position_m[1]),
            mix(start.position_m[2], end.position_m[2]),
        ],
        palm_normal: [basis[0][1], basis[1][1], basis[2][1]],
        finger_direction: [-basis[0][2], -basis[1][2], -basis[2][2]],
    }
}

fn pose_quaternion(pose: EndEffectorPose) -> [f64; 4] {
    let normal = normalize3(pose.palm_normal).unwrap_or([0.0, 0.0, -1.0]);
    let finger = normalize3(pose.finger_direction).unwrap_or([0.0, -1.0, 0.0]);
    let mut z = [-finger[0], -finger[1], -finger[2]];
    let projection = z[0] * normal[0] + z[1] * normal[1] + z[2] * normal[2];
    z = [
        z[0] - normal[0] * projection,
        z[1] - normal[1] * projection,
        z[2] - normal[2] * projection,
    ];
    let z = normalize3(z).unwrap_or([0.0, -1.0, 0.0]);
    let x = [
        normal[1] * z[2] - normal[2] * z[1],
        normal[2] * z[0] - normal[0] * z[2],
        normal[0] * z[1] - normal[1] * z[0],
    ];
    basis_to_quat([
        [x[0], normal[0], z[0]],
        [x[1], normal[1], z[1]],
        [x[2], normal[2], z[2]],
    ])
}

fn basis_to_quat(matrix: [[f64; 3]; 3]) -> [f64; 4] {
    let trace = matrix[0][0] + matrix[1][1] + matrix[2][2];
    let [w, x, y, z] = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (matrix[2][1] - matrix[1][2]) / s,
            (matrix[0][2] - matrix[2][0]) / s,
            (matrix[1][0] - matrix[0][1]) / s,
        ]
    } else if matrix[0][0] > matrix[1][1] && matrix[0][0] > matrix[2][2] {
        let s = (1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]).sqrt() * 2.0;
        [
            (matrix[2][1] - matrix[1][2]) / s,
            0.25 * s,
            (matrix[0][1] + matrix[1][0]) / s,
            (matrix[0][2] + matrix[2][0]) / s,
        ]
    } else if matrix[1][1] > matrix[2][2] {
        let s = (1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]).sqrt() * 2.0;
        [
            (matrix[0][2] - matrix[2][0]) / s,
            (matrix[0][1] + matrix[1][0]) / s,
            0.25 * s,
            (matrix[1][2] + matrix[2][1]) / s,
        ]
    } else {
        let s = (1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]).sqrt() * 2.0;
        [
            (matrix[1][0] - matrix[0][1]) / s,
            (matrix[0][2] + matrix[2][0]) / s,
            (matrix[1][2] + matrix[2][1]) / s,
            0.25 * s,
        ]
    };
    normalize_quat([w, x, y, z])
}

fn quat_slerp(mut start: [f64; 4], mut end: [f64; 4], t: f64) -> [f64; 4] {
    let dot = start[0] * end[0]
        + start[1] * end[1]
        + start[2] * end[2]
        + start[3] * end[3];
    if dot < 0.0 {
        for value in &mut end {
            *value = -*value;
        }
    }
    let dot = (start[0] * end[0]
        + start[1] * end[1]
        + start[2] * end[2]
        + start[3] * end[3])
        .clamp(-1.0, 1.0);
    if dot > 0.9995 {
        for index in 0..4 {
            start[index] += (end[index] - start[index]) * t;
        }
        return normalize_quat(start);
    }
    let theta = dot.acos();
    let sine = theta.sin();
    let start_weight = ((1.0 - t) * theta).sin() / sine;
    let end_weight = (t * theta).sin() / sine;
    normalize_quat(std::array::from_fn(|index| {
        start[index] * start_weight + end[index] * end_weight
    }))
}

fn normalize_quat(quaternion: [f64; 4]) -> [f64; 4] {
    let norm = quaternion
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if norm <= f64::EPSILON {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        quaternion.map(|value| value / norm)
    }
}

fn quat_to_basis(quaternion: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = normalize_quat(quaternion);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

fn normalize3(vector: [f64; 3]) -> Option<[f64; 3]> {
    let norm = vector_norm(vector);
    (norm > f64::EPSILON)
        .then(|| [vector[0] / norm, vector[1] / norm, vector[2] / norm])
}

fn vector_angle(left: [f64; 3], right: [f64; 3]) -> f64 {
    let dot = left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
    let denom = vector_norm(left) * vector_norm(right);
    if denom <= f64::EPSILON {
        return std::f64::consts::PI;
    }
    (dot / denom).clamp(-1.0, 1.0).acos()
}

fn cross(left: [i32; 3], right: [i32; 3]) -> [i32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        config::{SkillDefaults, SkillSpec},
        state::{
            ActuatorForceState, CubeState, EndEffectorState, HingeAngle,
            JointState, RobotState,
        },
    };

    fn skills_config() -> SkillsConfig {
        let mut skills = BTreeMap::new();
        for kind in SkillKind::ALL {
            skills.insert(
                kind.manifest_name().to_owned(),
                SkillSpec {
                    entry_pose: None,
                    timeout_s: 1.0,
                    max_retries: 0,
                },
            );
        }
        SkillsConfig {
            defaults: SkillDefaults {
                timeout_s: 1.0,
                max_retries: 0,
                settle_time_s: 0.0,
            },
            skills,
        }
    }

    fn target(position_m: [f64; 3]) -> EndEffectorPose {
        EndEffectorPose {
            position_m,
            palm_normal: [1.0, 0.0, 0.0],
            finger_direction: [0.0, 1.0, 0.0],
        }
    }

    fn ee(position_m: [f64; 3]) -> EndEffectorState {
        EndEffectorState {
            position_m,
            palm_normal: [1.0, 0.0, 0.0],
            finger_direction: [0.0, 1.0, 0.0],
            palm_rotation: [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        }
    }

    fn snapshot_at(left: [f64; 3], right: [f64; 3]) -> StateSnapshot {
        let mut joints = Vec::new();
        for side in ArmSide::ALL {
            for (finger, mcp, pip, dip) in [
                ("index", 0.04, 0.04, 0.03),
                ("middle", 0.04, 0.04, 0.03),
                ("ring", 0.04, 0.04, 0.03),
                ("pinky", 0.04, 0.04, 0.03),
            ] {
                joints.push(JointState {
                    joint_id: joints.len(),
                    name: format!("{}_{finger}_mcp", side.as_str()),
                    position_rad: mcp,
                    velocity_rad_s: 0.0,
                });
                joints.push(JointState {
                    joint_id: joints.len(),
                    name: format!("{}_{finger}_pip", side.as_str()),
                    position_rad: pip,
                    velocity_rad_s: 0.0,
                });
                joints.push(JointState {
                    joint_id: joints.len(),
                    name: format!("{}_{finger}_dip", side.as_str()),
                    position_rad: dip,
                    velocity_rad_s: 0.0,
                });
            }
            for name in
                ["thumb_opposition", "thumb_flexion", "thumb_mcp", "thumb_ip"]
            {
                joints.push(JointState {
                    joint_id: joints.len(),
                    name: format!("{}_{name}", side.as_str()),
                    position_rad: 0.0,
                    velocity_rad_s: 0.0,
                });
            }
        }
        StateSnapshot {
            sequence: 1,
            sim_time: 0.02,
            cube: CubeState {
                body_id: 1,
                position_m: [0.0, -0.12, 0.0285],
                orientation_quat: [1.0, 0.0, 0.0, 0.0],
                linear_velocity_m_s: [0.0; 3],
                angular_velocity_rad_s: [0.0; 3],
                hinge_angles: Vec::new(),
            },
            robot: Some(RobotState {
                joints,
                neck_pan_rad: Some(0.0),
                neck_tilt_rad: Some(0.0),
                gravity_bias_torques_nm: Vec::new(),
            }),
            end_effectors: [Some(ee(left)), Some(ee(right))],
            actuator_forces: Vec::<ActuatorForceState>::new(),
            contacts: vec![ContactSummary {
                body1: Some("core".to_owned()),
                body2: Some("table".to_owned()),
                geom1: None,
                geom2: None,
                dist_m: 0.0,
                pos_m: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                normal_force_n: 1.0,
                total_force_n: 1.0,
            }],
            total_contacts: 1,
            active_contacts: 1,
            max_penetration_m: 0.0,
            max_contact_force_n: 1.0,
            finite: true,
        }
    }

    fn move_goal(id: u64, position: [f64; 3]) -> SkillGoal {
        SkillGoal {
            id,
            skill: SkillKind::MoveEe,
            params: SkillParams::MoveEe {
                side: ArmSide::Left,
                target: target(position),
            },
            ttl_ms: 1000,
        }
    }

    fn manager(options: SkillManagerOptions) -> SkillManager {
        SkillManager::new(skills_config(), options)
    }

    #[test]
    fn rejects_unknown_capability_bad_ttl_and_parameter_mismatch() {
        let mut skills = skills_config();
        skills.skills.remove("move_ee");
        let mut manager = SkillManager::new(
            skills,
            SkillManagerOptions {
                completion_ticks: 1,
                ..SkillManagerOptions::default()
            },
        );
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let error = manager
            .submit(move_goal(1, [0.2, -0.1, 0.2]), 0, &state)
            .expect_err("missing manifest entry");
        assert!(matches!(error, SkillError::UnknownCapability(_)));

        let mut manager = skill_manager_with_completion();
        let mut ttl_goal = move_goal(2, [0.2, -0.1, 0.2]);
        ttl_goal.ttl_ms = 0;
        assert_eq!(
            manager.submit(ttl_goal, 0, &state),
            Err(SkillError::InvalidTtl(0))
        );
        let mismatch = SkillGoal {
            id: 3,
            skill: SkillKind::MoveEe,
            params: SkillParams::Hand {
                side: ArmSide::Left,
                synergy: HandSynergy::Open,
            },
            ttl_ms: 100,
        };
        assert!(matches!(
            manager.submit(mismatch, 0, &state),
            Err(SkillError::ParameterMismatch { .. })
        ));
    }

    #[test]
    fn preconditions_reject_faulted_robot_dropped_cube_and_far_touch() {
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let mut manager = skill_manager_with_completion();
        manager.set_robot_faulted(true);
        assert!(matches!(
            manager.submit(move_goal(1, [0.2, -0.1, 0.2]), 0, &state),
            Err(SkillError::Precondition(_))
        ));
        manager.set_robot_faulted(false);

        let mut dropped = state.clone();
        dropped.cube.position_m[2] = 0.0;
        assert!(matches!(
            manager.submit(move_goal(2, [0.2, -0.1, 0.2]), 0, &dropped),
            Err(SkillError::Precondition(_))
        ));

        let far_touch = SkillGoal {
            id: 3,
            skill: SkillKind::TouchCube,
            params: SkillParams::TouchCube {
                side: ArmSide::Left,
                target: target([0.4, 0.4, 0.4]),
            },
            ttl_ms: 500,
        };
        assert!(matches!(
            manager.submit(far_touch, 0, &state),
            Err(SkillError::Precondition(_))
        ));
    }

    #[test]
    fn ttl_expiry_is_measured_from_acceptance_including_queue_wait() {
        let mut manager = manager(SkillManagerOptions {
            completion_ticks: 1,
            unwind_ticks: 0,
            ..SkillManagerOptions::default()
        });
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let first = SkillGoal {
            id: 50,
            skill: SkillKind::MoveEe,
            params: SkillParams::MoveEe {
                side: ArmSide::Left,
                target: target([0.15, -0.1, 0.2]),
            },
            ttl_ms: 1000,
        };
        let mut second = move_goal(51, [0.16, -0.1, 0.2]);
        second.ttl_ms = 40;
        manager.submit(first, 0, &state).expect("first");
        manager.submit(second, 10, &state).expect("second");
        manager.step(20, &state);
        let reached = snapshot_at([0.15, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let completed = manager.step(40, &reached);
        assert!(completed.command.is_none());
        assert!(
            completed.events.iter().any(|event| event.goal_id == 50
                && event.status == SkillStatus::Done)
        );
        let expired = manager.step(60, &reached);
        assert!(
            expired.command.is_none(),
            "expired queued goal must not actuate for a tick"
        );
        assert!(expired.events.iter().any(|event| {
            event.goal_id == 51
                && event.failure
                    == Some(SkillFailure::TtlExpired { ttl_ms: 40 })
        }));
    }

    fn skill_manager_with_completion() -> SkillManager {
        manager(SkillManagerOptions {
            completion_ticks: 1,
            unwind_ticks: 0,
            ..SkillManagerOptions::default()
        })
    }

    #[test]
    fn completion_uses_measured_end_effector_pose() {
        let mut manager = skill_manager_with_completion();
        let start = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let goal = move_goal(1, [0.15, -0.1, 0.2]);
        manager.submit(goal, 0, &start).expect("valid goal");
        let first = manager.step(20, &start);
        assert!(first.command.is_some());
        assert!(
            first
                .events
                .iter()
                .all(|event| event.status != SkillStatus::Done)
        );
        let reached = snapshot_at([0.15, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let second = manager.step(40, &reached);
        assert!(
            second
                .events
                .iter()
                .any(|event| event.status == SkillStatus::Done)
        );
        assert!(second.command.is_none());
    }

    #[test]
    fn ttl_timeout_and_retry_limit_unwind_safely() {
        let mut skills = skills_config();
        skills
            .skills
            .get_mut("move_ee")
            .expect("move_ee")
            .max_retries = 1;
        let mut manager = SkillManager::new(
            skills,
            SkillManagerOptions {
                completion_ticks: 1,
                unwind_ticks: 0,
                max_stall_ms: 10_000.0,
                ..SkillManagerOptions::default()
            },
        );
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let mut goal = move_goal(10, [0.15, -0.1, 0.2]);
        goal.ttl_ms = 5000;
        manager.submit(goal, 0, &state).expect("goal");
        let timeout = manager.step(1100, &state);
        assert!(timeout.events.iter().any(|event| {
            event.status == SkillStatus::Running
                && event.phase == SkillPhase::Unwind
                && event.failure
                    == Some(SkillFailure::Timeout { timeout_ms: 1000.0 })
        }));
        // The retry is now active and receives a fresh attempt number.
        let retry = manager.step(1120, &state);
        assert_eq!(retry.command.as_ref().map(|c| c.skill_id), Some(10));
        let exhausted = manager.step(2140, &state);
        assert!(
            exhausted
                .events
                .iter()
                .any(|event| event.status == SkillStatus::Failed)
        );
    }

    #[test]
    fn blocked_motion_pauses_timeout_and_reanchors_on_release() {
        let mut manager = manager(SkillManagerOptions {
            completion_ticks: 1,
            max_stall_ms: 50.0,
            ..SkillManagerOptions::default()
        });
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        manager
            .submit(move_goal(20, [0.15, -0.1, 0.2]), 0, &state)
            .expect("goal");
        manager.set_motion_blocked(true, 20);
        let paused = manager.step(5000, &state);
        assert_eq!(
            paused.command.as_ref().map(|command| command.phase),
            Some(SkillPhase::PausedBlocked)
        );
        assert!(paused.command.as_ref().is_some_and(|c| c.paused));

        let released_state = snapshot_at([0.19, -0.1, 0.2], [0.2, -0.1, 0.2]);
        manager.set_motion_blocked(false, 5000);
        let released = manager.step(5020, &released_state);
        assert!(released.command.as_ref().is_some_and(|c| !c.paused));
        let event = released
            .events
            .iter()
            .find(|event| event.evidence.reanchored)
            .expect("reanchor event");
        assert_eq!(event.evidence.blocked_ms, 4980);
        let reanchor = manager.last_reanchor().expect("measured reanchor");
        assert_eq!(
            reanchor[0].as_ref().map(|pose| pose.position_m),
            Some([0.19, -0.1, 0.2])
        );
    }

    #[test]
    fn stop_preempts_active_and_rejects_new_goals_until_clear() {
        let mut manager = skill_manager_with_completion();
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        manager
            .submit(move_goal(30, [0.15, -0.1, 0.2]), 0, &state)
            .expect("goal");
        let events = manager.request_stop("user", 20);
        assert_eq!(events[0].status, SkillStatus::Failed);
        assert!(manager.active_goal_id().is_none());
        assert!(matches!(
            manager.submit(move_goal(31, [0.15, -0.1, 0.2]), 40, &state),
            Err(SkillError::Stopped(_))
        ));
        manager.clear_stop();
        manager
            .submit(move_goal(32, [0.15, -0.1, 0.2]), 60, &state)
            .expect("after clear");
    }

    #[test]
    fn timeout_enters_open_hand_unwind_before_failing_closed() {
        let mut manager = manager(SkillManagerOptions {
            completion_ticks: 1,
            unwind_ticks: 2,
            max_stall_ms: 10_000.0,
            ..SkillManagerOptions::default()
        });
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        let mut goal = move_goal(60, [0.15, -0.1, 0.2]);
        goal.ttl_ms = 5_000;
        manager.submit(goal, 0, &state).expect("goal");
        let timeout = manager.step(1100, &state);
        let command = timeout.command.expect("unwind command");
        assert_eq!(command.phase, SkillPhase::Unwind);
        assert!(command.paused);
        assert_eq!(command.target_hand, [HandSynergy::Open; 2]);
        assert!(timeout.events.iter().any(|event| {
            event.status == SkillStatus::Failed
                && event.evidence.unwind_required
        }));
        assert_eq!(
            manager.step(1120, &state).command.map(|c| c.phase),
            Some(SkillPhase::Unwind)
        );
        assert!(manager.step(1140, &state).command.is_none());
        assert!(manager.is_idle());
    }

    #[test]
    fn hold_cube_completion_satisfies_queued_layer_precondition() {
        let mut manager = skill_manager_with_completion();
        manager
            .skills
            .skills
            .get_mut("hold_cube")
            .expect("hold_cube")
            .timeout_s = 6.0;
        let initial = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        manager
            .submit(
                SkillGoal {
                    id: 80,
                    skill: SkillKind::HoldCube,
                    params: SkillParams::HoldCube {
                        stabilizer: ArmSide::Left,
                        turner: ArmSide::Right,
                    },
                    ttl_ms: 6_000,
                },
                0,
                &initial,
            )
            .expect("hold");
        manager
            .submit(
                SkillGoal {
                    id: 81,
                    skill: SkillKind::RotateLayer,
                    params: SkillParams::RotateLayer {
                        stabilizer: ArmSide::Left,
                        turner: ArmSide::Right,
                        face: crate::deepseek::protocol::Face::U,
                        angle_deg: 90,
                        orientation: crate::deepseek::protocol::CubeOrientation {
                            top: crate::deepseek::protocol::StickerColor::White,
                            front: crate::deepseek::protocol::StickerColor::Green,
                            right: crate::deepseek::protocol::StickerColor::Red,
                        },
                    },
                    ttl_ms: 6_000,
                },
                0,
                &initial,
            )
            .expect("layer skill may follow queued hold");

        let mut held = initial.clone();
        held.contacts.extend([
            ContactSummary {
                body1: Some("left_hand".to_owned()),
                body2: Some("core".to_owned()),
                geom1: None,
                geom2: None,
                dist_m: 0.0,
                pos_m: [0.0; 3],
                normal: [1.0, 0.0, 0.0],
                normal_force_n: 1.0,
                total_force_n: 1.0,
            },
            ContactSummary {
                body1: Some("right_hand".to_owned()),
                body2: Some("core".to_owned()),
                geom1: None,
                geom2: None,
                dist_m: 0.0,
                pos_m: [0.0; 3],
                normal: [-1.0, 0.0, 0.0],
                normal_force_n: 1.0,
                total_force_n: 1.0,
            },
        ]);
        let mut hold_done = None;
        for now_ms in (20..=4_200).step_by(20) {
            let step = manager.step(now_ms, &held);
            if step.events.iter().any(|event| {
                event.goal_id == 80 && event.status == SkillStatus::Done
            }) {
                hold_done = Some(now_ms);
                break;
            }
        }
        assert!(hold_done.is_some());
        let layer_active = manager.step(4_220, &held);
        assert_eq!(
            layer_active
                .command
                .as_ref()
                .map(|command| command.skill_id),
            Some(81)
        );
    }

    #[test]
    fn completion_predicates_cover_home_hands_and_place_cube() {
        let mut manager = skill_manager_with_completion();
        manager
            .skills
            .skills
            .get_mut("place_cube")
            .expect("place_cube")
            .timeout_s = 10.0;
        let position = [0.2, -0.1, 0.2];
        let state = snapshot_at(position, position);
        manager
            .submit(
                SkillGoal {
                    id: 40,
                    skill: SkillKind::Home,
                    params: SkillParams::Home {
                        targets: [target(position), target(position)],
                    },
                    ttl_ms: 500,
                },
                0,
                &state,
            )
            .expect("home");
        assert!(
            manager
                .step(20, &state)
                .events
                .iter()
                .any(|event| event.status == SkillStatus::Done)
        );

        manager
            .submit(
                SkillGoal {
                    id: 41,
                    skill: SkillKind::HandOpen,
                    params: SkillParams::Hand {
                        side: ArmSide::Left,
                        synergy: HandSynergy::Open,
                    },
                    ttl_ms: 500,
                },
                40,
                &state,
            )
            .expect("open");
        assert!(
            manager
                .step(60, &state)
                .events
                .iter()
                .any(|event| event.status == SkillStatus::Done)
        );

        let mut held = state.clone();
        for (body, geom) in [
            ("left_thumb_ip", "left_thumb_pad"),
            ("left_pinky_distal", "left_pinky_pad"),
        ] {
            held.contacts.push(ContactSummary {
                body1: Some(body.to_owned()),
                body2: Some("pX".to_owned()),
                geom1: Some(geom.to_owned()),
                geom2: Some("pX_col".to_owned()),
                dist_m: 0.0,
                pos_m: [0.0; 3],
                normal: [-1.0, 0.0, 0.0],
                normal_force_n: 1.0,
                total_force_n: 1.0,
            });
        }
        manager
            .submit(
                SkillGoal {
                    id: 42,
                    skill: SkillKind::PlaceCube,
                    params: SkillParams::PlaceCube {
                        side: ArmSide::Left,
                        target_position_m: [0.0, -0.12, 0.0285],
                    },
                    ttl_ms: 10_000,
                },
                80,
                &held,
            )
            .expect("place");
        assert!(
            manager
                .step(80 + PLACE_COMPLETE_MS + 40, &state)
                .events
                .iter()
                .any(|event| event.status == SkillStatus::Done)
        );
    }

    #[test]
    fn hinge_angle_wrapping_is_stable_across_the_pi_boundary() {
        let pi = std::f64::consts::PI;
        assert!((wrap_angle(1.5 * pi) + 0.5 * pi).abs() < 1.0e-12);
        assert!((wrap_angle(-1.5 * pi) - 0.5 * pi).abs() < 1.0e-12);
        assert!((wrap_angle(2.0 * pi + 0.1) - 0.1).abs() < 1.0e-12);
    }

    #[test]
    fn verify_layer_uses_pre_turn_hinge_baseline() {
        let mut manager = skill_manager_with_completion();
        manager.set_cube_held(true);
        let mut initial = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        initial.cube.hinge_angles = vec![HingeAngle {
            joint_id: 0,
            name: "pZ".to_owned(),
            face: Some(Face::U),
            angle_rad: 0.3,
        }];
        initial.contacts.push(ContactSummary {
            body1: Some("left_hand".to_owned()),
            body2: Some("core".to_owned()),
            geom1: Some("left_thumb_pad".to_owned()),
            geom2: Some("core_col".to_owned()),
            dist_m: 0.0,
            pos_m: [0.0, -0.12, 0.03],
            normal: [1.0, 0.0, 0.0],
            normal_force_n: 1.0,
            total_force_n: 1.0,
        });
        let orientation = CubeOrientation {
            top: crate::deepseek::protocol::StickerColor::White,
            front: crate::deepseek::protocol::StickerColor::Green,
            right: crate::deepseek::protocol::StickerColor::Red,
        };
        manager
            .submit(
                SkillGoal {
                    id: 75,
                    skill: SkillKind::RotateLayer,
                    params: SkillParams::RotateLayer {
                        stabilizer: ArmSide::Left,
                        turner: ArmSide::Right,
                        face: Face::U,
                        angle_deg: 90,
                        orientation,
                    },
                    ttl_ms: 500,
                },
                0,
                &initial,
            )
            .expect("rotate");
        assert!(manager.step(20, &initial).command.is_some());

        let mut rotated = initial;
        rotated.cube.hinge_angles[0].angle_rad =
            0.3 + std::f64::consts::FRAC_PI_2;
        assert!(manager.step(40, &rotated).events.iter().any(|event| {
            event.status == SkillStatus::Done && event.goal_id == 75
        }));
        manager
            .submit(
                SkillGoal {
                    id: 76,
                    skill: SkillKind::VerifyLayer,
                    params: SkillParams::VerifyLayer {
                        stabilizer: ArmSide::Left,
                        turner: ArmSide::Right,
                        face: Face::U,
                        orientation,
                        expected_angle_deg: 90,
                    },
                    ttl_ms: 500,
                },
                40,
                &rotated,
            )
            .expect("verify");
        assert!(manager.step(60, &rotated).events.iter().any(|event| {
            event.status == SkillStatus::Done && event.goal_id == 76
        }));
    }

    #[test]
    fn missing_hand_joint_cannot_satisfy_hand_completion() {
        let mut manager = skill_manager_with_completion();
        let state = snapshot_at([0.2, -0.1, 0.2], [0.2, -0.1, 0.2]);
        manager
            .submit(
                SkillGoal {
                    id: 70,
                    skill: SkillKind::HandOpen,
                    params: SkillParams::Hand {
                        side: ArmSide::Left,
                        synergy: HandSynergy::Open,
                    },
                    ttl_ms: 500,
                },
                0,
                &state,
            )
            .expect("open");
        let mut incomplete = state;
        incomplete
            .robot
            .as_mut()
            .expect("robot")
            .joints
            .retain(|joint| joint.name != "left_index_mcp");
        let step = manager.step(20, &incomplete);
        assert!(
            step.events
                .iter()
                .all(|event| event.status != SkillStatus::Done)
        );
    }

    #[test]
    fn end_effector_interpolation_handles_opposed_finger_vectors() {
        let start = EndEffectorPose {
            position_m: [0.2, -0.12, 0.22],
            palm_normal: [-1.0, 0.0, 0.0],
            finger_direction: [0.0, 1.0, 0.0],
        };
        let end = EndEffectorPose {
            position_m: [-0.01, -0.115, 0.1],
            palm_normal: [0.0, 0.0, -1.0],
            finger_direction: [0.0, -1.0, 0.0],
        };
        let at_start = interpolate_ee_pose(start, end, 0.0);
        let at_end = interpolate_ee_pose(start, end, 1.0);
        assert!(vector_angle(at_start.palm_normal, start.palm_normal) < 1e-9);
        assert!(
            vector_angle(at_start.finger_direction, start.finger_direction)
                < 1e-9
        );
        assert!(vector_angle(at_end.palm_normal, end.palm_normal) < 1e-9);
        assert!(
            vector_angle(at_end.finger_direction, end.finger_direction) < 1e-9
        );
        let middle = interpolate_ee_pose(start, end, 0.5);
        assert!(middle.position_m.iter().all(|value| value.is_finite()));
        assert!((vector_norm(middle.palm_normal) - 1.0).abs() < 1e-9);
        assert!((vector_norm(middle.finger_direction) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn pick_cube_waypoints_are_measured_and_monotonic() {
        let snapshot = snapshot_at([0.2, -0.12, 0.22], [0.2, -0.12, 0.22]);
        let spec = skills_config()
            .skills
            .get("pick_cube")
            .cloned()
            .expect("pick_cube spec");
        let goal = SkillGoal {
            id: 501,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.08,
            },
            ttl_ms: 12_000,
        };
        let active = ActiveSkill::new(goal, spec, 0, 0, &snapshot);
        let approach = pick_cube_trajectory(&active, 0);
        let target = approach.target_ee[1].expect("right target");
        assert_eq!(approach.target_hand[1], HandSynergy::Open);
        assert!((target.position_m[0] - (-0.0166)).abs() < 1e-12);
        assert!((target.position_m[2] - 0.2144).abs() < 1e-12);

        let shape_end = PICK_APPROACH_MS + PICK_SHAPE_MS;
        let preshape = pick_cube_trajectory(&active, shape_end);
        assert_eq!(preshape.target_hand[1], HandSynergy::PinchOpen);
        let descent =
            pick_cube_trajectory(&active, shape_end + PICK_DESCEND_MS / 2);
        let descent_z = descent.target_ee[1].expect("descent").position_m[2];
        assert!(descent_z > target.position_m[2] - 0.11);
        assert!(descent_z < target.position_m[2]);

        let close_start = shape_end + PICK_DESCEND_MS + PICK_TRANSLATE_MS;
        let closed = pick_cube_trajectory(&active, close_start);
        assert_eq!(closed.target_hand[1], HandSynergy::Pinch);
        let lift = pick_cube_trajectory(
            &active,
            close_start + PICK_CLOSE_MS + PICK_LIFT_MS / 2,
        );
        let lift_z = lift.target_ee[1].expect("lift").position_m[2];
        assert!(lift_z > closed.target_ee[1].expect("closed").position_m[2]);
        assert!(lift_z < 0.19);

        let settled = pick_cube_trajectory(&active, PICK_COMPLETE_MS);
        assert_eq!(pick_cube_phase(PICK_COMPLETE_MS), SkillPhase::Hold);
        assert!(
            (settled.target_ee[1].expect("settled").position_m[2] - 0.1844)
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn place_cube_waypoints_tilt_lower_and_release_in_two_stages() {
        let mut snapshot = snapshot_at([0.2, -0.12, 0.22], [0.2, -0.12, 0.22]);
        snapshot.cube.position_m = [0.0, -0.12, 0.105];
        let spec = skills_config()
            .skills
            .get("place_cube")
            .cloned()
            .expect("place_cube spec");
        let target = [0.0, -0.12, 0.0285];
        let goal = SkillGoal {
            id: 502,
            skill: SkillKind::PlaceCube,
            params: SkillParams::PlaceCube {
                side: ArmSide::Right,
                target_position_m: target,
            },
            ttl_ms: 12_000,
        };
        let active = ActiveSkill::new(goal, spec, 0, 0, &snapshot);

        let start = place_cube_trajectory(&active, 0);
        assert_eq!(start.target_hand[1], HandSynergy::Pinch);
        let start_pose = start.target_ee[1].expect("right start");
        assert!((start_pose.position_m[0] - (-0.0106)).abs() < 1e-12);
        assert!((start_pose.position_m[1] - (-0.115)).abs() < 1e-12);
        assert!((start_pose.position_m[2] - 0.105).abs() < 1e-12);

        let high = place_cube_trajectory(&active, PLACE_LIFT_MS);
        let high_pose = high.target_ee[1].expect("right high");
        assert_eq!(high.target_hand[1], HandSynergy::Pinch);
        assert!((high_pose.position_m[2] - 0.205).abs() < 1e-12);
        assert!(high_pose.finger_direction[0] < -0.3);

        let translated =
            place_cube_trajectory(&active, PLACE_LIFT_MS + PLACE_TRANSLATE_MS);
        let translated_pose =
            translated.target_ee[1].expect("right translated");
        assert!((translated_pose.position_m[0] - (-0.0106)).abs() < 1e-12);
        assert!((translated_pose.position_m[1] - (-0.115)).abs() < 1e-12);

        let release = place_cube_trajectory(&active, PLACE_OPEN_START_MS);
        assert_eq!(release.target_hand[1], HandSynergy::PinchOpen);
        let release_pose = release.target_ee[1].expect("right release");
        assert!(
            (release_pose.position_m[2] - (target[2] + PLACE_RELEASE_HEIGHT_M))
                .abs()
                < 1e-12
        );

        let retracted =
            place_cube_trajectory(&active, PLACE_COMPLETE_MS - PLACE_SETTLE_MS);
        assert_eq!(retracted.target_hand[1], HandSynergy::Open);
        let retracted_pose = retracted.target_ee[1].expect("right retracted");
        assert!(
            (retracted_pose.position_m[2]
                - (target[2]
                    + PLACE_RELEASE_HEIGHT_M
                    + PLACE_RETRACT_HEIGHT_M))
                .abs()
                < 1e-12
        );
        let settled = place_cube_trajectory(&active, PLACE_COMPLETE_MS);
        assert_eq!(settled.target_hand[1], HandSynergy::Open);
    }

    #[test]
    fn pick_cube_validates_height_support_and_free_hands() {
        let state = snapshot_at([0.2, -0.12, 0.22], [0.2, -0.12, 0.22]);
        let mut manager = skill_manager_with_completion();
        let invalid = SkillGoal {
            id: 510,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.01,
            },
            ttl_ms: 12_000,
        };
        assert!(matches!(
            manager.submit(invalid, 0, &state),
            Err(SkillError::InvalidParameter { .. })
        ));

        let goal = SkillGoal {
            id: 511,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.08,
            },
            ttl_ms: 12_000,
        };
        let mut unsupported = state.clone();
        unsupported.contacts.clear();
        unsupported.cube.position_m[2] = 0.12;
        assert!(matches!(
            manager.submit(goal.clone(), 0, &unsupported),
            Err(SkillError::Precondition(_))
        ));

        let mut tilted = state.clone();
        tilted.cube.orientation_quat = [
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        ];
        assert!(matches!(
            manager.submit(goal.clone(), 0, &tilted),
            Err(SkillError::Precondition(_))
        ));

        let mut yawed = state.clone();
        yawed.cube.orientation_quat = [
            22.5_f64.to_radians().cos(),
            0.0,
            0.0,
            22.5_f64.to_radians().sin(),
        ];
        assert!(matches!(
            manager.submit(goal.clone(), 0, &yawed),
            Err(SkillError::Precondition(_))
        ));

        let mut moving = state.clone();
        moving.cube.linear_velocity_m_s = [0.10, 0.0, 0.0];
        assert!(matches!(
            manager.submit(goal.clone(), 0, &moving),
            Err(SkillError::Precondition(_))
        ));

        let mut occupied = state;
        occupied.contacts.push(ContactSummary {
            body1: Some("right_pinky_pad".to_owned()),
            body2: Some("core".to_owned()),
            geom1: Some("right_pinky_pad".to_owned()),
            geom2: Some("core".to_owned()),
            dist_m: 0.0,
            pos_m: [0.0; 3],
            normal: [1.0, 0.0, 0.0],
            normal_force_n: 1.0,
            total_force_n: 1.0,
        });
        assert!(matches!(
            manager.submit(goal, 0, &occupied),
            Err(SkillError::Precondition(_))
        ));
    }

    #[test]
    fn pick_cube_requires_distinct_opposed_pad_contacts() {
        let mut state = snapshot_at([0.2, -0.12, 0.22], [0.2, -0.12, 0.22]);
        let pad_contact = |body: &str, geom: &str| ContactSummary {
            body1: Some(body.to_owned()),
            body2: Some("core".to_owned()),
            geom1: Some(geom.to_owned()),
            geom2: Some("core".to_owned()),
            dist_m: 0.0,
            pos_m: [0.0; 3],
            normal: [1.0, 0.0, 0.0],
            normal_force_n: 1.0,
            total_force_n: 1.0,
        };
        state
            .contacts
            .push(pad_contact("right_pinky_pad", "right_pinky_pad"));
        state
            .contacts
            .push(pad_contact("right_pinky_pad", "right_pinky_pad"));
        assert!(!opposed_pad_contacts(&state, ArmSide::Right));
        state
            .contacts
            .push(pad_contact("right_thumb_pad", "right_thumb_pad"));
        assert!(opposed_pad_contacts(&state, ArmSide::Right));
        assert!(!opposed_pad_contacts(&state, ArmSide::Left));
    }

    #[test]
    fn one_hand_contacts_do_not_satisfy_bimanual_layer_precondition() {
        let mut manager = skill_manager_with_completion();
        let mut state = snapshot_at([0.2, -0.12, 0.22], [0.2, -0.12, 0.22]);
        for body in ["right_pinky_pad", "right_thumb_pad"] {
            state.contacts.push(ContactSummary {
                body1: Some(body.to_owned()),
                body2: Some("core".to_owned()),
                geom1: Some(body.to_owned()),
                geom2: Some("core".to_owned()),
                dist_m: 0.0,
                pos_m: [0.0; 3],
                normal: [1.0, 0.0, 0.0],
                normal_force_n: 1.0,
                total_force_n: 1.0,
            });
        }
        let stabilize = SkillGoal {
            id: 520,
            skill: SkillKind::Stabilize,
            params: SkillParams::Stabilize {
                side: ArmSide::Left,
                face: Face::U,
            },
            ttl_ms: 1_000,
        };
        assert!(matches!(
            manager.submit(stabilize.clone(), 0, &state),
            Err(SkillError::Precondition(_))
        ));
        manager.set_cube_held(true);
        assert!(manager.submit(stabilize, 0, &state).is_ok());
    }

    #[test]
    fn pick_cube_retry_refreshes_measured_origin() {
        let mut skills = skills_config();
        skills
            .skills
            .get_mut("pick_cube")
            .expect("pick_cube")
            .max_retries = 1;
        let mut manager = SkillManager::new(
            skills,
            SkillManagerOptions {
                completion_ticks: 1,
                unwind_ticks: 0,
                max_stall_ms: 10_000.0,
                ..SkillManagerOptions::default()
            },
        );
        let initial = snapshot_at([0.2, -0.12, 0.22], [0.2, -0.12, 0.22]);
        let goal = SkillGoal {
            id: 530,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.08,
            },
            ttl_ms: 5_000,
        };
        manager.submit(goal, 0, &initial).expect("pick goal");
        let mut moved = initial;
        moved.cube.position_m = [0.01, -0.11, 0.04];
        let retried = manager.step(1_100, &moved);
        assert!(retried.events.iter().any(|event| {
            event.status == SkillStatus::Running
                && event.phase == SkillPhase::Unwind
        }));
        let active = manager.active.as_ref().expect("retry active");
        assert_eq!(active.attempt, 2);
        assert_eq!(active.start_cube_position_m, moved.cube.position_m);
    }
}
