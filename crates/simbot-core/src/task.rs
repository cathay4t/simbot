//! Deterministic M6 Task Layer for the DeepSeek-driven physical solve.
//!
//! The task owns the observe/plan/execute/replan loop, solve budgets, and the
//! serializable solve trace. It never recognizes colors, solves the cube, or
//! repairs a plan locally. DeepSeek returns the observation and moves; this
//! layer only validates, compiles, executes, and records them.
//!
//! The task is deliberately independent of MuJoCo and HTTP so it can be tested
//! offline. Callers provide a [`SolveModel`] and a [`SolveRuntime`]; the CLI
//! wires the DeepSeek client and control runtime to those traits.

use std::{
    collections::VecDeque,
    fmt,
    time::{Duration, Instant},
};

use base64::Engine;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    compiler::{CommandCompiler, CompileContext, CompiledMove},
    config::{DeepSeekConfig, DeepSeekImageConfig},
    deepseek::{
        CallMetadata, CubeMove, CubeObservation, CubeOrientation,
        DeepSeekError, DeepSeekErrorKind, DeepSeekOperation, Face, ImageView,
        ObservationValidationError, ObserveCubeRequest, PlanSolveRequest,
        PlanValidationError, ValidatedCubeObservation, ValidatedSolvePlan,
        ValidationPolicy, encode_view_jpeg,
    },
    skill::SkillEvent,
};

/// Supported solve-trace schema version.
pub const SOLVE_TRACE_SCHEMA_VERSION: u32 = 1;

/// Maximum number of trace steps accepted from disk.
pub const MAX_SOLVE_TRACE_STEPS: usize = 100_000;

/// Failure class used by aborts and replay diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveFailureClass {
    /// Network, HTTP, authentication, or key failure.
    Api,
    /// Locally rejected request construction.
    Request,
    /// Model JSON/schema/validation failure that may be retried.
    InvalidResponse,
    /// Low confidence, ambiguous views, or an explicit request for more views.
    LowConfidence,
    /// Replay data was missing or did not match the live call order.
    Replay,
    /// Simulation, capture, or execution failure.
    Runtime,
}

impl SolveFailureClass {
    /// Stable lowercase label for reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Api => "api",
            Self::Request => "request",
            Self::InvalidResponse => "invalid_response",
            Self::LowConfidence => "low_confidence",
            Self::Replay => "replay",
            Self::Runtime => "runtime",
        }
    }
}

/// One model call failure, with all API-safe metadata preserved.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveModelError {
    /// Operation that failed.
    pub operation: DeepSeekOperation,
    /// Failure class.
    pub class: SolveFailureClass,
    /// Redacted error description.
    pub detail: String,
    /// Redacted call metadata when a request was attempted.
    pub metadata: Option<Box<CallMetadata>>,
    /// Redacted model content when the response could be parsed.
    pub model_content: Option<String>,
}

impl SolveModelError {
    /// Convert a DeepSeek client error into a task-layer failure.
    pub fn from_deepseek(error: DeepSeekError) -> Self {
        let DeepSeekError {
            kind,
            metadata,
            model_content,
        } = error;
        let operation = metadata.operation;
        let class = classify_deepseek_kind(&kind);
        Self {
            operation,
            class,
            detail: kind.to_string(),
            metadata: Some(Box::new(*metadata)),
            model_content,
        }
    }
}

fn classify_deepseek_kind(kind: &DeepSeekErrorKind) -> SolveFailureClass {
    match kind {
        DeepSeekErrorKind::InvalidRequest(_) => SolveFailureClass::Request,
        DeepSeekErrorKind::MissingKey
        | DeepSeekErrorKind::Network(_)
        | DeepSeekErrorKind::HttpStatus { .. } => SolveFailureClass::Api,
        DeepSeekErrorKind::InvalidApiResponse(_)
        | DeepSeekErrorKind::EmptyContent { .. }
        | DeepSeekErrorKind::InvalidModelJson(_) => {
            SolveFailureClass::InvalidResponse
        }
        DeepSeekErrorKind::ObservationRejected(error) => {
            classify_observation_error(error)
        }
        DeepSeekErrorKind::PlanRejected(error) => classify_plan_error(error),
    }
}

fn classify_observation_error(
    error: &ObservationValidationError,
) -> SolveFailureClass {
    match error {
        ObservationValidationError::LowConfidence { .. }
        | ObservationValidationError::NeedsMoreViews { .. }
        | ObservationValidationError::AmbiguousViews(_) => {
            SolveFailureClass::LowConfidence
        }
        _ => SolveFailureClass::InvalidResponse,
    }
}

fn classify_plan_error(error: &PlanValidationError) -> SolveFailureClass {
    match error {
        PlanValidationError::LowConfidence { .. }
        | PlanValidationError::NeedsMoreViews => {
            SolveFailureClass::LowConfidence
        }
        _ => SolveFailureClass::InvalidResponse,
    }
}

/// One successful model call plus the prompt and metadata used for it.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveModelResponse<T> {
    /// Validated output.
    pub value: T,
    /// Exact model JSON that was validated.
    pub raw_content: String,
    /// Redacted call metadata.
    pub metadata: CallMetadata,
    /// Prompt template version.
    pub prompt_version: String,
    /// Auditable text-only prompt.
    pub prompt_text: String,
}

/// DeepSeek-facing interface used by the deterministic task loop.
pub trait SolveModel {
    /// Run `ObserveCube` and validate the response.
    fn observe_cube(
        &mut self,
        request: &ObserveCubeRequest,
    ) -> Result<SolveModelResponse<ValidatedCubeObservation>, SolveModelError>;

    /// Run `PlanSolve` and validate the response.
    fn plan_solve(
        &mut self,
        request: &PlanSolveRequest,
    ) -> Result<SolveModelResponse<ValidatedSolvePlan>, SolveModelError>;
}

/// Task-layer runtime failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SolveRuntimeError {
    /// Preparation or preflight failed.
    #[error("solve preparation failed: {0}")]
    Prepare(String),
    /// View capture failed.
    #[error("view capture failed: {0}")]
    Capture(String),
    /// Physical skill execution failed before a report was available.
    #[error("move execution failed: {0}")]
    Execute(String),
    /// Safe hold failed.
    #[error("safe hold failed: {0}")]
    SafeHold(String),
    /// Cube placement failed.
    #[error("cube placement failed: {0}")]
    Place(String),
    /// Runtime capability required by the task is unavailable.
    #[error("solve runtime capability unavailable: {0}")]
    Unavailable(String),
}

/// Audit evidence attached to one physical execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoCheatTrace {
    /// Structural runtime audit passed.
    pub runtime_audit_passed: bool,
    /// Cube actuators discovered in the model.
    pub cube_actuators: usize,
    /// Passive-environment actuators discovered in the model.
    pub environment_actuators: usize,
    /// Control-vector writes performed by the runtime.
    pub control_writes: u64,
    /// qpos writes observed by the runtime.
    pub qpos_writes: u64,
    /// qvel writes observed by the runtime.
    pub qvel_writes: u64,
    /// All checked physical values were finite.
    pub all_finite: bool,
}

impl NoCheatTrace {
    /// True when every no-cheat condition holds.
    pub fn passed(&self) -> bool {
        self.runtime_audit_passed
            && self.cube_actuators == 0
            && self.environment_actuators == 0
            && self.qpos_writes == 0
            && self.qvel_writes == 0
            && self.all_finite
    }
}

/// One measured skill event reduced to trace-safe fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillEventTrace {
    /// Monotonic event sequence.
    pub sequence: u64,
    /// Goal id.
    pub goal_id: u64,
    /// Skill manifest name.
    pub skill: String,
    /// Lifecycle status.
    pub status: String,
    /// Execution phase.
    pub phase: String,
    /// One-based attempt number.
    pub attempt: u32,
    /// Active time since the attempt started (ms).
    pub elapsed_ms: u64,
    /// Progress in `0.0..=1.0`.
    pub progress: f64,
    /// Failure/retry description.
    pub failure: Option<String>,
    /// Measured hand/cube contacts.
    pub hand_cube_contacts: usize,
    /// Maximum contact force (N).
    pub max_contact_force_n: f64,
    /// Total blocked duration excluded from timeout accounting (ms).
    pub blocked_ms: u64,
    /// Prior failed attempts.
    pub retries: u32,
}

impl SkillEventTrace {
    pub fn from_event(event: &SkillEvent) -> Self {
        Self {
            sequence: event.sequence,
            goal_id: event.goal_id,
            skill: event.skill.manifest_name().to_owned(),
            status: format!("{:?}", event.status),
            phase: format!("{:?}", event.phase),
            attempt: event.attempt,
            elapsed_ms: event.elapsed_ms,
            progress: event.progress,
            failure: event
                .failure
                .as_ref()
                .map(|failure| format!("{failure:?}")),
            hand_cube_contacts: event.evidence.hand_cube_contacts,
            max_contact_force_n: event.evidence.max_contact_force_n,
            blocked_ms: event.evidence.blocked_ms,
            retries: event.evidence.retries,
        }
    }
}

/// Measured result of executing one compiled move.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoveExecution {
    /// Number of skill goals expected for this execution.
    pub expected_goals: usize,
    /// Control ticks executed.
    pub ticks: usize,
    /// Simulation time after execution (s).
    pub sim_time_s: f64,
    /// Stable final physical state hash.
    pub final_state_hash: String,
    /// Goals that reached `Done`.
    pub completed_goals: usize,
    /// Goals that reached `Failed`.
    pub failed_goals: usize,
    /// Goals rejected before execution.
    pub rejected_goals: usize,
    /// Safety faults reported during execution.
    pub safety_faults: Vec<String>,
    /// Latched stop reason, when present.
    pub stop_reason: Option<String>,
    /// Maximum contact force (N).
    pub max_contact_force_n: f64,
    /// Maximum contact penetration (m).
    pub max_penetration_m: f64,
    /// Final cube-center position (m).
    pub cube_position_m: [f64; 3],
    /// Final cube orientation quaternion (`w, x, y, z`).
    pub cube_orientation_quat: [f64; 4],
    /// Cube was supported by the passive table/floor.
    pub cube_supported: bool,
    /// Cube drop was detected.
    pub dropped: bool,
    /// No-cheat evidence for this execution.
    pub no_cheat: NoCheatTrace,
    /// Skill lifecycle events.
    pub skill_events: Vec<SkillEventTrace>,
}

impl MoveExecution {
    /// True when every expected goal completed without a fault.
    pub fn passed(&self) -> bool {
        self.expected_goals == self.completed_goals
            && self.failed_goals == 0
            && self.rejected_goals == 0
            && self.safety_faults.is_empty()
            && self.stop_reason.is_none()
            && !self.dropped
            && self.no_cheat.passed()
    }
}

/// Runtime interface used by the deterministic task loop.
pub trait SolveRuntime {
    /// Load/prepare the plant before any solve-segment motion.
    fn prepare(&mut self) -> Result<(), SolveRuntimeError> {
        Ok(())
    }

    /// Capture at least three settled eye views of the held/presented cube.
    fn capture_views(
        &mut self,
        cycle: u32,
    ) -> Result<Vec<ImageView>, SolveRuntimeError>;

    /// Execute the compiled skill goals for one move.
    fn execute_move(
        &mut self,
        compiled: &CompiledMove,
    ) -> Result<MoveExecution, SolveRuntimeError>;

    /// Return to a safe hold after an abort.
    fn safe_hold(
        &mut self,
        _reason: &str,
    ) -> Result<Option<MoveExecution>, SolveRuntimeError> {
        Ok(None)
    }

    /// Place the cube on passive support after a DeepSeek-observed solve.
    fn place_cube(&mut self) -> Result<MoveExecution, SolveRuntimeError>;
}

/// Validated and bounded solve options.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveTaskOptions {
    /// Model name for reports.
    pub model: String,
    /// Image encoding settings.
    pub images: DeepSeekImageConfig,
    /// Observation/plan validation policy.
    pub validation: ValidationPolicy,
    /// Replan interval in executed moves.
    pub replan_every_n_moves: u32,
    /// Maximum API calls per solve.
    pub max_api_calls: u32,
    /// Maximum total moves per solve.
    pub max_total_moves: u32,
    /// Maximum solve wall time.
    pub max_wall_time: Duration,
    /// Maximum consecutive invalid model responses.
    pub max_consecutive_invalid_responses: u32,
    /// Maximum consecutive failed physical turns.
    pub max_consecutive_failed_turns: u32,
    /// Maximum consecutive plans without measurable progress.
    pub max_no_progress_plans: u32,
    /// Maximum tolerated drops.
    pub max_drops: u32,
    /// Maximum drop regrasp attempts.
    pub max_regrasp_attempts: u32,
}

impl SolveTaskOptions {
    /// Build options from the checked configuration.
    pub fn from_config(config: &DeepSeekConfig) -> Self {
        let budgets = &config.budgets;
        Self {
            model: config.api.model.clone(),
            images: config.images.clone(),
            validation: ValidationPolicy::from_config(&config.validation),
            replan_every_n_moves: budgets.replan_every_n_moves,
            max_api_calls: budgets.max_api_calls_per_solve,
            max_total_moves: budgets.max_total_moves_per_solve,
            max_wall_time: Duration::from_secs_f64(budgets.max_wall_time_s),
            max_consecutive_invalid_responses: budgets
                .max_consecutive_invalid_responses,
            max_consecutive_failed_turns: budgets.max_consecutive_failed_turns,
            max_no_progress_plans: budgets.max_no_progress_plans,
            max_drops: budgets.max_drops,
            max_regrasp_attempts: budgets.max_regrasp_attempts,
        }
    }

    /// Restore options from a trace for deterministic replay.
    pub fn from_trace(trace: &SolveTrace) -> Self {
        let options = &trace.options;
        Self {
            model: trace.model.clone(),
            images: DeepSeekImageConfig {
                min_per_observation: options.image_min_per_observation,
                max_per_observation: options.image_max_per_observation,
                max_width_px: options.image_max_width_px,
                max_height_px: options.image_max_height_px,
                jpeg_quality: options.image_jpeg_quality,
            },
            validation: ValidationPolicy {
                min_confidence: options.min_confidence,
                max_moves_per_plan: options.max_moves_per_plan,
            },
            replan_every_n_moves: options.replan_every_n_moves,
            max_api_calls: options.max_api_calls,
            max_total_moves: options.max_total_moves,
            max_wall_time: Duration::from_secs_f64(options.max_wall_time_s),
            max_consecutive_invalid_responses: options
                .max_consecutive_invalid_responses,
            max_consecutive_failed_turns: options.max_consecutive_failed_turns,
            max_no_progress_plans: options.max_no_progress_plans,
            max_drops: options.max_drops,
            max_regrasp_attempts: options.max_regrasp_attempts,
        }
    }

    /// Validate all bounds before starting a solve.
    pub fn validate(&self) -> Result<(), SolveTaskError> {
        if self.model.trim().is_empty() {
            return Err(SolveTaskError::InvalidOptions(
                "model must not be empty".to_owned(),
            ));
        }
        if self.images.min_per_observation < 3 {
            return Err(SolveTaskError::InvalidOptions(
                "at least three images per observation are required".to_owned(),
            ));
        }
        if self.images.min_per_observation > self.images.max_per_observation {
            return Err(SolveTaskError::InvalidOptions(
                "images.min_per_observation exceeds max_per_observation"
                    .to_owned(),
            ));
        }
        if self.validation.max_moves_per_plan == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "max_moves_per_plan must be greater than zero".to_owned(),
            ));
        }
        if !self.validation.min_confidence.is_finite()
            || !(0.0..=1.0).contains(&self.validation.min_confidence)
        {
            return Err(SolveTaskError::InvalidOptions(
                "min_confidence must be between 0.0 and 1.0".to_owned(),
            ));
        }
        if self.replan_every_n_moves == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "replan_every_n_moves must be greater than zero".to_owned(),
            ));
        }
        if self.max_api_calls == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "max_api_calls must be greater than zero".to_owned(),
            ));
        }
        if self.max_total_moves == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "max_total_moves must be greater than zero".to_owned(),
            ));
        }
        if self.max_wall_time.is_zero() {
            return Err(SolveTaskError::InvalidOptions(
                "max_wall_time must be greater than zero".to_owned(),
            ));
        }
        if self.max_consecutive_invalid_responses == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "max_consecutive_invalid_responses must be greater than zero"
                    .to_owned(),
            ));
        }
        if self.max_consecutive_failed_turns == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "max_consecutive_failed_turns must be greater than zero"
                    .to_owned(),
            ));
        }
        if self.max_no_progress_plans == 0 {
            return Err(SolveTaskError::InvalidOptions(
                "max_no_progress_plans must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }

    fn trace_options(&self) -> SolveTraceOptions {
        SolveTraceOptions {
            replan_every_n_moves: self.replan_every_n_moves,
            max_api_calls: self.max_api_calls,
            max_total_moves: self.max_total_moves,
            max_wall_time_s: self.max_wall_time.as_secs_f64(),
            max_consecutive_invalid_responses: self
                .max_consecutive_invalid_responses,
            max_consecutive_failed_turns: self.max_consecutive_failed_turns,
            max_no_progress_plans: self.max_no_progress_plans,
            max_drops: self.max_drops,
            max_regrasp_attempts: self.max_regrasp_attempts,
            min_confidence: self.validation.min_confidence,
            max_moves_per_plan: self.validation.max_moves_per_plan,
            image_min_per_observation: self.images.min_per_observation,
            image_max_per_observation: self.images.max_per_observation,
            image_max_width_px: self.images.max_width_px,
            image_max_height_px: self.images.max_height_px,
            image_jpeg_quality: self.images.jpeg_quality,
        }
    }
}

/// Trace-safe solve budget snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveTraceOptions {
    /// Replan interval in executed moves.
    pub replan_every_n_moves: u32,
    /// Maximum API calls.
    pub max_api_calls: u32,
    /// Maximum total moves.
    pub max_total_moves: u32,
    /// Maximum wall time (s).
    pub max_wall_time_s: f64,
    /// Maximum consecutive invalid responses.
    pub max_consecutive_invalid_responses: u32,
    /// Maximum consecutive failed turns.
    pub max_consecutive_failed_turns: u32,
    /// Maximum consecutive no-progress plans.
    pub max_no_progress_plans: u32,
    /// Maximum drops.
    pub max_drops: u32,
    /// Maximum regrasp attempts.
    pub max_regrasp_attempts: u32,
    /// Minimum accepted confidence.
    pub min_confidence: f64,
    /// Maximum moves per plan.
    pub max_moves_per_plan: usize,
    /// Minimum images per observation.
    pub image_min_per_observation: u32,
    /// Maximum images per observation.
    pub image_max_per_observation: u32,
    /// Maximum transported image width (px).
    pub image_max_width_px: u32,
    /// Maximum transported image height (px).
    pub image_max_height_px: u32,
    /// JPEG quality.
    pub image_jpeg_quality: u8,
}

/// One encoded image stored in the trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceImage {
    /// Stable view id.
    pub view_id: String,
    /// Camera name.
    pub camera_name: String,
    /// Head pan angle (rad).
    pub head_pan_rad: f64,
    /// Head tilt angle (rad).
    pub head_tilt_rad: f64,
    /// Simulation time (s).
    pub sim_time_s: f64,
    /// Source width (px).
    pub source_width: u32,
    /// Source height (px).
    pub source_height: u32,
    /// Encoded width (px).
    pub encoded_width: u32,
    /// Encoded height (px).
    pub encoded_height: u32,
    /// Base64-encoded JPEG bytes.
    pub jpeg_base64: String,
    /// SHA-256 of the JPEG bytes.
    pub jpeg_sha256: String,
    /// Relative path written by the CLI, when available.
    #[serde(default)]
    pub path: Option<String>,
}

impl TraceImage {
    /// Decode the stored JPEG bytes.
    pub fn jpeg_bytes(&self) -> Result<Vec<u8>, base64::DecodeError> {
        base64::engine::general_purpose::STANDARD.decode(&self.jpeg_base64)
    }

    fn from_view(
        view: &ImageView,
        encoded: crate::deepseek::EncodedImage,
    ) -> Self {
        Self {
            view_id: view.view_id.clone(),
            camera_name: view.camera_name.clone(),
            head_pan_rad: view.head_pan_rad,
            head_tilt_rad: view.head_tilt_rad,
            sim_time_s: view.sim_time_s,
            source_width: view.width,
            source_height: view.height,
            encoded_width: encoded.width,
            encoded_height: encoded.height,
            jpeg_base64: base64::engine::general_purpose::STANDARD
                .encode(&encoded.jpeg),
            jpeg_sha256: encoded.sha256,
            path: None,
        }
    }
}

/// Result of one model call stored in the trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ModelCallResult<T> {
    /// Response parsed and validated.
    Ok {
        /// Validated value.
        value: T,
        /// Exact model JSON.
        raw_content: String,
    },
    /// Response or request failed.
    Error {
        /// Failure class.
        class: SolveFailureClass,
        /// Redacted detail.
        detail: String,
        /// Redacted model content, when available.
        model_content: Option<String>,
    },
}

/// Hand roles recorded for a compiled move.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandRolesTrace {
    /// Layer-turn hand.
    pub turner: String,
    /// Cube-stabilizing hand.
    pub stabilizer: String,
}

/// One compiled skill goal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoalTrace {
    /// Goal id.
    pub id: u64,
    /// Skill manifest name.
    pub skill: String,
    /// Typed parameters rendered for the trace.
    pub params: String,
}

/// One step in the solve trace.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SolveStep {
    /// Views captured for one observe cycle.
    Capture {
        /// Zero-based cycle index.
        cycle: u32,
        /// Encoded images in prompt order.
        images: Vec<TraceImage>,
    },
    /// One `ObserveCube` attempt.
    Observe {
        /// Zero-based cycle index.
        cycle: u32,
        /// One-based attempt number in this cycle.
        attempt: u32,
        /// Observation id requested.
        observation_id: String,
        /// Prompt template version.
        prompt_version: Option<String>,
        /// Auditable text prompt.
        prompt_text: Option<String>,
        /// Call metadata.
        metadata: Option<CallMetadata>,
        /// Call result.
        result: ModelCallResult<CubeObservation>,
    },
    /// One `PlanSolve` attempt.
    Plan {
        /// Zero-based cycle index.
        cycle: u32,
        /// One-based attempt number in this cycle.
        attempt: u32,
        /// Observation id requested.
        observation_id: String,
        /// Prompt template version.
        prompt_version: Option<String>,
        /// Auditable text prompt.
        prompt_text: Option<String>,
        /// Call metadata.
        metadata: Option<CallMetadata>,
        /// Call result.
        result: ModelCallResult<Vec<CubeMove>>,
    },
    /// One physical move execution.
    Execute {
        /// Zero-based cycle index.
        cycle: u32,
        /// Canonical Singmaster token.
        move_token: String,
        /// Orientation used by the compiler.
        staged_orientation: CubeOrientation,
        /// Hand roles.
        roles: HandRolesTrace,
        /// Compiled goals in execution order.
        goals: Vec<GoalTrace>,
        /// Measured execution result.
        execution: MoveExecution,
    },
    /// Safe hold after an abort.
    SafeHold {
        /// Abort reason.
        reason: String,
        /// Measured hold result, when available.
        execution: Option<MoveExecution>,
    },
    /// Cube placement after a DeepSeek-observed solve.
    PlaceCube {
        /// Measured placement result.
        execution: MoveExecution,
    },
    /// Terminal abort.
    Abort {
        /// Typed abort reason.
        reason: SolveAbortReason,
    },
}

/// Typed safe-abort reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SolveAbortReason {
    /// Preparation failed.
    Prepare {
        /// Detail.
        detail: String,
    },
    /// View capture failed.
    Capture {
        /// Detail.
        detail: String,
    },
    /// Model call failed.
    Model {
        /// Operation.
        operation: DeepSeekOperation,
        /// Failure class.
        class: SolveFailureClass,
        /// Detail.
        detail: String,
    },
    /// Invalid-response retry budget exhausted.
    InvalidResponseBudget {
        /// Consecutive invalid responses.
        consecutive: u32,
        /// Detail.
        detail: String,
    },
    /// Low-confidence or ambiguous response stopped the solve.
    LowConfidence {
        /// Operation.
        operation: DeepSeekOperation,
        /// Detail.
        detail: String,
    },
    /// API call budget exhausted.
    ApiCallBudget,
    /// Move budget exhausted.
    MoveBudget,
    /// Wall-time budget exhausted.
    WallTime,
    /// No-progress plan budget exhausted.
    NoProgress {
        /// Consecutive no-progress plans.
        consecutive: u32,
        /// Detail.
        detail: String,
    },
    /// Failed-turn budget exhausted.
    FailedTurnBudget {
        /// Consecutive failed turns.
        consecutive: u32,
        /// Detail.
        detail: String,
    },
    /// Drop budget exhausted.
    DropBudget {
        /// Observed drops.
        drops: u32,
        /// Detail.
        detail: String,
    },
    /// Drop recovery/regrasp could not be attempted.
    RegraspUnavailable {
        /// Attempts already made.
        attempts: u32,
        /// Detail.
        detail: String,
    },
    /// Safety fault latched.
    SafetyFault {
        /// Detail.
        detail: String,
    },
    /// No-cheat audit failed.
    NoCheatViolation {
        /// Detail.
        detail: String,
    },
    /// Move compilation failed.
    Compile {
        /// Detail.
        detail: String,
    },
    /// Physical execution failed.
    Execution {
        /// Detail.
        detail: String,
    },
    /// Placement failed.
    Place {
        /// Detail.
        detail: String,
    },
    /// Replay diverged from the recorded trace.
    ReplayMismatch {
        /// Detail.
        detail: String,
    },
}

impl SolveAbortReason {
    /// Stable failure-kind label for reports and replay comparison.
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::Prepare { .. } => "prepare",
            Self::Capture { .. } => "capture",
            Self::Model { .. } => "model",
            Self::InvalidResponseBudget { .. } => "invalid_response_budget",
            Self::LowConfidence { .. } => "low_confidence",
            Self::ApiCallBudget => "api_call_budget",
            Self::MoveBudget => "move_budget",
            Self::WallTime => "wall_time",
            Self::NoProgress { .. } => "no_progress",
            Self::FailedTurnBudget { .. } => "failed_turn_budget",
            Self::DropBudget { .. } => "drop_budget",
            Self::RegraspUnavailable { .. } => "regrasp_unavailable",
            Self::SafetyFault { .. } => "safety_fault",
            Self::NoCheatViolation { .. } => "no_cheat_violation",
            Self::Compile { .. } => "compile",
            Self::Execution { .. } => "execution",
            Self::Place { .. } => "place",
            Self::ReplayMismatch { .. } => "replay_mismatch",
        }
    }
}

impl fmt::Display for SolveAbortReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prepare { detail } => {
                write!(formatter, "prepare failed: {detail}")
            }
            Self::Capture { detail } => {
                write!(formatter, "capture failed: {detail}")
            }
            Self::Model {
                operation,
                class,
                detail,
            } => write!(
                formatter,
                "{} {} failure: {detail}",
                operation.as_str(),
                class.as_str()
            ),
            Self::InvalidResponseBudget {
                consecutive,
                detail,
            } => write!(
                formatter,
                "invalid-response budget exhausted after {consecutive} \
                 attempts: {detail}"
            ),
            Self::LowConfidence { operation, detail } => write!(
                formatter,
                "{} stopped on low confidence or ambiguity: {detail}",
                operation.as_str()
            ),
            Self::ApiCallBudget => {
                formatter.write_str("API call budget exhausted")
            }
            Self::MoveBudget => formatter.write_str("move budget exhausted"),
            Self::WallTime => formatter.write_str("wall-time budget exhausted"),
            Self::NoProgress {
                consecutive,
                detail,
            } => write!(
                formatter,
                "no measurable progress after {consecutive} plans: {detail}"
            ),
            Self::FailedTurnBudget {
                consecutive,
                detail,
            } => write!(
                formatter,
                "failed-turn budget exhausted after {consecutive} turns: \
                 {detail}"
            ),
            Self::DropBudget { drops, detail } => {
                write!(
                    formatter,
                    "cube drop budget exhausted ({drops}): {detail}"
                )
            }
            Self::RegraspUnavailable { attempts, detail } => write!(
                formatter,
                "drop recovery unavailable after {attempts} attempts: {detail}"
            ),
            Self::SafetyFault { detail } => {
                write!(formatter, "safety fault: {detail}")
            }
            Self::NoCheatViolation { detail } => {
                write!(formatter, "no-cheat violation: {detail}")
            }
            Self::Compile { detail } => {
                write!(formatter, "move compilation failed: {detail}")
            }
            Self::Execution { detail } => {
                write!(formatter, "move execution failed: {detail}")
            }
            Self::Place { detail } => {
                write!(formatter, "cube placement failed: {detail}")
            }
            Self::ReplayMismatch { detail } => {
                write!(formatter, "replay mismatch: {detail}")
            }
        }
    }
}

/// Final task outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SolveOutcome {
    /// DeepSeek observed a solved cube.
    DeepseekSolved {
        /// Cube placement completed safely.
        placed: bool,
    },
    /// Solve stopped safely.
    Aborted {
        /// Typed reason.
        reason: SolveAbortReason,
    },
}

/// One recorded model call used by offline replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedModelCall {
    /// Operation.
    pub operation: DeepSeekOperation,
    /// Observation id requested.
    pub observation_id: String,
    /// Prompt template version.
    pub prompt_version: Option<String>,
    /// Auditable text prompt.
    pub prompt_text: Option<String>,
    /// Call metadata.
    pub metadata: Option<CallMetadata>,
    /// Exact model JSON on success.
    pub raw_content: Option<String>,
    /// Observation value on success.
    pub observation: Option<CubeObservation>,
    /// Plan value on success.
    pub plan: Option<Vec<CubeMove>>,
    /// Error class on failure.
    pub error_class: Option<SolveFailureClass>,
    /// Error detail on failure.
    pub error_detail: Option<String>,
    /// Model content on failure.
    pub model_content: Option<String>,
}

/// Independent oracle result appended by the CLI after the task finishes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleTrace {
    /// Oracle facelets are solved.
    pub solved: bool,
    /// Six faces in `U, D, F, B, R, L` order, three rows each.
    pub face_rows: Vec<Vec<String>>,
    /// Error detail when extraction failed.
    pub note: Option<String>,
}

/// Replay comparison result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayCheck {
    /// Every executed move token matched.
    pub moves_match: bool,
    /// Every per-move state hash matched.
    pub state_hashes_match: bool,
    /// The terminal outcome class matched.
    pub outcome_match: bool,
    /// Mismatch descriptions.
    pub mismatches: Vec<String>,
    /// All replay checks passed.
    pub passed: bool,
}

/// Complete solve trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveTrace {
    /// Trace schema version.
    pub schema_version: u32,
    /// Simulation seed.
    pub seed: u64,
    /// Model name.
    pub model: String,
    /// MuJoCo version, filled by the CLI.
    #[serde(default)]
    pub mj_version: Option<String>,
    /// Wall time (ms).
    pub wall_time_ms: u64,
    /// Budget and validation options.
    pub options: SolveTraceOptions,
    /// Prompt versions observed.
    pub prompt_versions: Vec<String>,
    /// API calls counted by HTTP attempts.
    pub api_calls: u32,
    /// Executed physical moves.
    pub moves_executed: u32,
    /// DeepSeek observed a solved cube.
    pub deepseek_solved: bool,
    /// Terminal task outcome.
    pub outcome: SolveOutcome,
    /// Ordered trace steps.
    pub steps: Vec<SolveStep>,
    /// Last DeepSeek observation.
    #[serde(default)]
    pub last_observation: Option<CubeObservation>,
    /// DeepSeek observation that declared the cube solved.
    #[serde(default)]
    pub final_observation: Option<CubeObservation>,
    /// Recorded calls for offline replay.
    #[serde(default)]
    pub replay_calls: Vec<RecordedModelCall>,
    /// Replay comparison, when this trace was produced by replay.
    #[serde(default)]
    pub replay_check: Option<ReplayCheck>,
    /// Independent oracle result, filled by the CLI.
    #[serde(default)]
    pub oracle: Option<OracleTrace>,
    /// No-cheat evidence, filled by the CLI.
    #[serde(default)]
    pub no_cheat: Option<NoCheatTrace>,
}

impl SolveTrace {
    /// Parse and validate a trace JSON document.
    pub fn from_json(json: &str) -> Result<Self, SolveTraceError> {
        let trace: Self = serde_json::from_str(json)
            .map_err(|error| SolveTraceError::Json(error.to_string()))?;
        if trace.schema_version != SOLVE_TRACE_SCHEMA_VERSION {
            return Err(SolveTraceError::UnsupportedSchemaVersion(
                trace.schema_version,
            ));
        }
        if trace.steps.len() > MAX_SOLVE_TRACE_STEPS {
            return Err(SolveTraceError::TooManySteps(trace.steps.len()));
        }
        Ok(trace)
    }

    /// Render the trace as pretty JSON.
    pub fn to_pretty_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    fn new(seed: u64, options: &SolveTaskOptions) -> Self {
        Self {
            schema_version: SOLVE_TRACE_SCHEMA_VERSION,
            seed,
            model: options.model.clone(),
            mj_version: None,
            wall_time_ms: 0,
            options: options.trace_options(),
            prompt_versions: Vec::new(),
            api_calls: 0,
            moves_executed: 0,
            deepseek_solved: false,
            outcome: SolveOutcome::Aborted {
                reason: SolveAbortReason::Execution {
                    detail: "solve did not run".to_owned(),
                },
            },
            steps: Vec::new(),
            last_observation: None,
            final_observation: None,
            replay_calls: Vec::new(),
            replay_check: None,
            oracle: None,
            no_cheat: None,
        }
    }

    fn note_prompt_version(&mut self, version: &str) {
        if !self.prompt_versions.iter().any(|known| known == version) {
            self.prompt_versions.push(version.to_owned());
        }
    }

    fn note_model(&mut self, metadata: &CallMetadata) {
        if self.model.trim().is_empty() {
            self.model = metadata.model.clone();
        }
    }
}

/// Trace parsing failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SolveTraceError {
    /// JSON did not match the trace schema.
    #[error("invalid solve trace JSON: {0}")]
    Json(String),
    /// Unsupported schema version.
    #[error("unsupported solve trace schema_version {0}; expected 1")]
    UnsupportedSchemaVersion(u32),
    /// Trace is unreasonably large.
    #[error("solve trace contains {0} steps; refusing to replay")]
    TooManySteps(usize),
}

/// Task construction failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SolveTaskError {
    /// One or more options are invalid.
    #[error("invalid solve options: {0}")]
    InvalidOptions(String),
}

/// Deterministic observe/plan/execute/replan task.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveCubeTask {
    options: SolveTaskOptions,
    compiler: CommandCompiler,
}

impl SolveCubeTask {
    /// Build a validated task.
    pub fn new(options: SolveTaskOptions) -> Result<Self, SolveTaskError> {
        options.validate()?;
        Ok(Self {
            options,
            compiler: CommandCompiler::default(),
        })
    }

    /// Borrow the task options.
    pub fn options(&self) -> &SolveTaskOptions {
        &self.options
    }

    /// Run one live solve from a seed.
    pub fn run<M: SolveModel, R: SolveRuntime>(
        &self,
        model: &mut M,
        runtime: &mut R,
        seed: u64,
    ) -> SolveTrace {
        self.execute(model, runtime, seed, false)
    }

    /// Replay a recorded trace and compare moves and state hashes.
    pub fn replay<M: SolveModel, R: SolveRuntime>(
        &self,
        original: &SolveTrace,
        model: &mut M,
        runtime: &mut R,
    ) -> SolveTrace {
        let mut trace = self.execute(model, runtime, original.seed, true);
        let check = compare_traces(original, &trace);
        if !check.passed {
            trace.outcome = SolveOutcome::Aborted {
                reason: SolveAbortReason::ReplayMismatch {
                    detail: check.mismatches.join("; "),
                },
            };
        }
        trace.replay_check = Some(check);
        trace
    }

    fn execute<M: SolveModel, R: SolveRuntime>(
        &self,
        model: &mut M,
        runtime: &mut R,
        seed: u64,
        replay_mode: bool,
    ) -> SolveTrace {
        let started = Instant::now();
        let mut trace = SolveTrace::new(seed, &self.options);
        let result = {
            let mut session = Session {
                options: &self.options,
                compiler: &self.compiler,
                model,
                runtime,
                trace: &mut trace,
                started,
                cycle: 0,
                api_calls: 0,
                moves_executed: 0,
                next_goal_id: 1,
                consecutive_failed_turns: 0,
                no_progress: 0,
                drops: 0,
                regrasp_attempts: 0,
                last_observation: None,
                moves_at_last_observation: 0,
                replay_mode,
            };
            session.drive()
        };
        match result {
            Ok(()) => {
                trace.deepseek_solved = true;
                match runtime.place_cube() {
                    Ok(execution) if execution.passed() => {
                        trace.steps.push(SolveStep::PlaceCube { execution });
                        trace.outcome =
                            SolveOutcome::DeepseekSolved { placed: true };
                    }
                    Ok(execution) => {
                        let reason = SolveAbortReason::Place {
                            detail: format!(
                                "placement did not complete: expected={} \
                                 completed={} failed={} faults={:?}",
                                execution.expected_goals,
                                execution.completed_goals,
                                execution.failed_goals,
                                execution.safety_faults
                            ),
                        };
                        trace.steps.push(SolveStep::PlaceCube { execution });
                        trace.steps.push(SolveStep::Abort {
                            reason: reason.clone(),
                        });
                        safe_hold(runtime, &reason, &mut trace);
                        trace.outcome = SolveOutcome::Aborted { reason };
                    }
                    Err(error) => {
                        let reason = SolveAbortReason::Place {
                            detail: error.to_string(),
                        };
                        trace.steps.push(SolveStep::PlaceCube {
                            execution: failed_place_execution(&error),
                        });
                        trace.steps.push(SolveStep::Abort {
                            reason: reason.clone(),
                        });
                        safe_hold(runtime, &reason, &mut trace);
                        trace.outcome = SolveOutcome::Aborted { reason };
                    }
                }
            }
            Err(reason) => {
                trace.steps.push(SolveStep::Abort {
                    reason: reason.clone(),
                });
                safe_hold(runtime, &reason, &mut trace);
                trace.outcome = SolveOutcome::Aborted { reason };
            }
        }
        trace.wall_time_ms =
            started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        trace
    }
}

fn failed_place_execution(error: &SolveRuntimeError) -> MoveExecution {
    MoveExecution {
        expected_goals: 0,
        ticks: 0,
        sim_time_s: 0.0,
        final_state_hash: String::new(),
        completed_goals: 0,
        failed_goals: 0,
        rejected_goals: 0,
        safety_faults: vec![error.to_string()],
        stop_reason: None,
        max_contact_force_n: 0.0,
        max_penetration_m: 0.0,
        cube_position_m: [0.0; 3],
        cube_orientation_quat: [1.0, 0.0, 0.0, 0.0],
        cube_supported: false,
        dropped: false,
        no_cheat: NoCheatTrace {
            runtime_audit_passed: false,
            cube_actuators: 0,
            environment_actuators: 0,
            control_writes: 0,
            qpos_writes: 0,
            qvel_writes: 0,
            all_finite: false,
        },
        skill_events: Vec::new(),
    }
}

fn safe_hold<R: SolveRuntime>(
    runtime: &mut R,
    reason: &SolveAbortReason,
    trace: &mut SolveTrace,
) {
    match runtime.safe_hold(&reason.to_string()) {
        Ok(Some(execution)) => trace.steps.push(SolveStep::SafeHold {
            reason: reason.to_string(),
            execution: Some(execution),
        }),
        Ok(None) => trace.steps.push(SolveStep::SafeHold {
            reason: reason.to_string(),
            execution: None,
        }),
        Err(error) => trace.steps.push(SolveStep::SafeHold {
            reason: format!("{reason}; safe hold failed: {error}"),
            execution: None,
        }),
    }
}

struct Session<'a, M, R> {
    options: &'a SolveTaskOptions,
    compiler: &'a CommandCompiler,
    model: &'a mut M,
    runtime: &'a mut R,
    trace: &'a mut SolveTrace,
    started: Instant,
    cycle: u32,
    api_calls: u32,
    moves_executed: u32,
    next_goal_id: u64,
    consecutive_failed_turns: u32,
    no_progress: u32,
    drops: u32,
    regrasp_attempts: u32,
    last_observation: Option<CubeObservation>,
    moves_at_last_observation: u32,
    replay_mode: bool,
}

impl<M: SolveModel, R: SolveRuntime> Session<'_, M, R> {
    fn drive(&mut self) -> Result<(), SolveAbortReason> {
        self.runtime
            .prepare()
            .map_err(|error| SolveAbortReason::Prepare {
                detail: error.to_string(),
            })?;
        loop {
            self.check_limits()?;
            let views = self.capture(self.cycle)?;
            let trace_images = self.last_capture_images();
            let observation =
                self.observe(self.cycle, &views, &trace_images)?;
            if observation_is_solved(observation.observation()) {
                self.trace.deepseek_solved = true;
                self.trace.final_observation =
                    Some(observation.observation().clone());
                self.trace.last_observation =
                    Some(observation.observation().clone());
                return Ok(());
            }
            self.trace.last_observation =
                Some(observation.observation().clone());
            self.track_progress(observation.observation())?;
            self.last_observation = Some(observation.observation().clone());
            let observation_orientation = observation.observation().orientation;
            let remaining_moves = self
                .options
                .max_total_moves
                .saturating_sub(self.moves_executed);
            if remaining_moves == 0 {
                return Err(SolveAbortReason::MoveBudget);
            }
            let plan = self.plan(self.cycle, observation, remaining_moves)?;
            if plan.moves().is_empty() {
                self.no_progress = self.no_progress.saturating_add(1);
                if self.no_progress >= self.options.max_no_progress_plans {
                    return Err(SolveAbortReason::NoProgress {
                        consecutive: self.no_progress,
                        detail: "DeepSeek returned an empty plan on an \
                                 unsolved observation"
                            .to_owned(),
                    });
                }
                self.cycle = self.cycle.saturating_add(1);
                continue;
            }
            let batch_len = (plan.moves().len() as u32)
                .min(self.options.replan_every_n_moves)
                .min(remaining_moves) as usize;
            let compiled = self
                .compiler
                .compile_moves(
                    &plan.moves()[..batch_len],
                    &CompileContext::ready(
                        observation_orientation,
                        self.next_goal_id,
                    ),
                )
                .map_err(|error| SolveAbortReason::Compile {
                    detail: error.to_string(),
                })?;
            if let Some(last) = compiled.last() {
                self.next_goal_id = last.next_goal_id;
            }
            let mut failed_turn = false;
            for compiled_move in &compiled {
                match self.execute(self.cycle, compiled_move)? {
                    ExecuteOutcome::Completed => {
                        self.consecutive_failed_turns = 0;
                    }
                    ExecuteOutcome::FailedTurn => {
                        failed_turn = true;
                        break;
                    }
                }
            }
            if failed_turn {
                self.cycle = self.cycle.saturating_add(1);
                continue;
            }
            self.cycle = self.cycle.saturating_add(1);
        }
    }

    fn check_limits(&self) -> Result<(), SolveAbortReason> {
        if self.started.elapsed() >= self.options.max_wall_time {
            return Err(SolveAbortReason::WallTime);
        }
        if self.api_calls >= self.options.max_api_calls {
            return Err(SolveAbortReason::ApiCallBudget);
        }
        Ok(())
    }

    fn capture(
        &mut self,
        cycle: u32,
    ) -> Result<Vec<ImageView>, SolveAbortReason> {
        let views = self.runtime.capture_views(cycle).map_err(|error| {
            SolveAbortReason::Capture {
                detail: error.to_string(),
            }
        })?;
        if views.len() < self.options.images.min_per_observation as usize
            || views.len() > self.options.images.max_per_observation as usize
        {
            return Err(SolveAbortReason::Capture {
                detail: format!(
                    "captured {} views; expected {}..={}",
                    views.len(),
                    self.options.images.min_per_observation,
                    self.options.images.max_per_observation
                ),
            });
        }
        let mut images = Vec::with_capacity(views.len());
        for view in &views {
            let encoded = encode_view_jpeg(view, &self.options.images)
                .map_err(|error| SolveAbortReason::Capture {
                    detail: error.to_string(),
                })?;
            images.push(TraceImage::from_view(view, encoded));
        }
        self.trace.steps.push(SolveStep::Capture { cycle, images });
        Ok(views)
    }

    fn last_capture_images(&self) -> Vec<TraceImage> {
        self.trace
            .steps
            .iter()
            .rev()
            .find_map(|step| match step {
                SolveStep::Capture { images, .. } => Some(images.clone()),
                _ => None,
            })
            .unwrap_or_default()
    }

    fn observe(
        &mut self,
        cycle: u32,
        views: &[ImageView],
        trace_images: &[TraceImage],
    ) -> Result<ValidatedCubeObservation, SolveAbortReason> {
        let observation_id = format!("m6-solve-{}-{cycle:04}", self.trace.seed);
        let mut correction: Option<String> = None;
        let mut invalid_attempts = 0u32;
        let mut attempt = 0u32;
        loop {
            self.check_limits()?;
            attempt = attempt.saturating_add(1);
            let mut request =
                ObserveCubeRequest::new(observation_id.clone(), views.to_vec())
                    .map_err(|error| SolveAbortReason::Model {
                        operation: DeepSeekOperation::ObserveCube,
                        class: SolveFailureClass::Request,
                        detail: error.to_string(),
                    })?;
            if let Some(note) = correction.clone() {
                request = request.with_correction_note(note);
            }
            let result = match self.model.observe_cube(&request) {
                Ok(response)
                    if response.value.observation_id() != observation_id =>
                {
                    Err(SolveModelError {
                        operation: DeepSeekOperation::ObserveCube,
                        class: SolveFailureClass::InvalidResponse,
                        detail: format!(
                            "observation_id `{}` does not match requested \
                             `{observation_id}`",
                            response.value.observation_id()
                        ),
                        metadata: Some(Box::new(response.metadata)),
                        model_content: Some(response.raw_content),
                    })
                }
                other => other,
            };
            match result {
                Ok(response) => {
                    self.spend_api(&response.metadata)?;
                    self.trace.note_model(&response.metadata);
                    self.trace.note_prompt_version(&response.prompt_version);
                    if !self.replay_mode {
                        verify_sent_images(&response.metadata, trace_images)?;
                    }
                    self.trace.replay_calls.push(RecordedModelCall {
                        operation: DeepSeekOperation::ObserveCube,
                        observation_id: observation_id.clone(),
                        prompt_version: Some(response.prompt_version.clone()),
                        prompt_text: Some(response.prompt_text.clone()),
                        metadata: Some(response.metadata.clone()),
                        raw_content: Some(response.raw_content.clone()),
                        observation: Some(response.value.observation().clone()),
                        plan: None,
                        error_class: None,
                        error_detail: None,
                        model_content: None,
                    });
                    self.trace.steps.push(SolveStep::Observe {
                        cycle,
                        attempt,
                        observation_id,
                        prompt_version: Some(response.prompt_version.clone()),
                        prompt_text: Some(response.prompt_text.clone()),
                        metadata: Some(response.metadata.clone()),
                        result: ModelCallResult::Ok {
                            value: response.value.observation().clone(),
                            raw_content: response.raw_content,
                        },
                    });
                    return Ok(response.value);
                }
                Err(error) => {
                    if let Some(metadata) = &error.metadata {
                        self.spend_api(metadata)?;
                        self.trace.note_model(metadata);
                    } else {
                        self.spend_api_without_metadata()?;
                    }
                    self.trace.replay_calls.push(RecordedModelCall {
                        operation: DeepSeekOperation::ObserveCube,
                        observation_id: observation_id.clone(),
                        prompt_version: None,
                        prompt_text: None,
                        metadata: error.metadata.as_deref().cloned(),
                        raw_content: None,
                        observation: None,
                        plan: None,
                        error_class: Some(error.class),
                        error_detail: Some(error.detail.clone()),
                        model_content: error.model_content.clone(),
                    });
                    self.trace.steps.push(SolveStep::Observe {
                        cycle,
                        attempt,
                        observation_id: observation_id.clone(),
                        prompt_version: None,
                        prompt_text: None,
                        metadata: error.metadata.as_deref().cloned(),
                        result: ModelCallResult::Error {
                            class: error.class,
                            detail: error.detail.clone(),
                            model_content: error.model_content.clone(),
                        },
                    });
                    match error.class {
                        SolveFailureClass::LowConfidence => {
                            return Err(SolveAbortReason::LowConfidence {
                                operation: DeepSeekOperation::ObserveCube,
                                detail: error.detail,
                            });
                        }
                        SolveFailureClass::InvalidResponse => {
                            invalid_attempts =
                                invalid_attempts.saturating_add(1);
                            if invalid_attempts
                                >= self
                                    .options
                                    .max_consecutive_invalid_responses
                            {
                                return Err(
                                    SolveAbortReason::InvalidResponseBudget {
                                        consecutive: invalid_attempts,
                                        detail: error.detail,
                                    },
                                );
                            }
                            correction = Some(correction_note(&error));
                        }
                        _ => {
                            return Err(SolveAbortReason::Model {
                                operation: DeepSeekOperation::ObserveCube,
                                class: error.class,
                                detail: error.detail,
                            });
                        }
                    }
                }
            }
        }
    }

    fn plan(
        &mut self,
        cycle: u32,
        observation: ValidatedCubeObservation,
        remaining_moves: u32,
    ) -> Result<ValidatedSolvePlan, SolveAbortReason> {
        let max_moves = self
            .options
            .validation
            .max_moves_per_plan
            .min(remaining_moves as usize);
        if max_moves == 0 {
            return Err(SolveAbortReason::MoveBudget);
        }
        let observation_id = observation.observation_id().to_owned();
        let mut correction: Option<String> = None;
        let mut invalid_attempts = 0u32;
        let mut attempt = 0u32;
        loop {
            self.check_limits()?;
            attempt = attempt.saturating_add(1);
            let mut request =
                PlanSolveRequest::solve_cube(observation.clone(), max_moves)
                    .map_err(|error| SolveAbortReason::Model {
                        operation: DeepSeekOperation::PlanSolve,
                        class: SolveFailureClass::Request,
                        detail: error.to_string(),
                    })?;
            if let Some(note) = correction.clone() {
                request = request.with_correction_note(note);
            }
            match self.model.plan_solve(&request) {
                Ok(response) => {
                    self.spend_api(&response.metadata)?;
                    self.trace.note_model(&response.metadata);
                    self.trace.note_prompt_version(&response.prompt_version);
                    let moves = response.value.moves().to_vec();
                    self.trace.replay_calls.push(RecordedModelCall {
                        operation: DeepSeekOperation::PlanSolve,
                        observation_id: observation_id.clone(),
                        prompt_version: Some(response.prompt_version.clone()),
                        prompt_text: Some(response.prompt_text.clone()),
                        metadata: Some(response.metadata.clone()),
                        raw_content: Some(response.raw_content.clone()),
                        observation: None,
                        plan: Some(moves.clone()),
                        error_class: None,
                        error_detail: None,
                        model_content: None,
                    });
                    self.trace.steps.push(SolveStep::Plan {
                        cycle,
                        attempt,
                        observation_id,
                        prompt_version: Some(response.prompt_version.clone()),
                        prompt_text: Some(response.prompt_text.clone()),
                        metadata: Some(response.metadata.clone()),
                        result: ModelCallResult::Ok {
                            value: moves,
                            raw_content: response.raw_content,
                        },
                    });
                    return Ok(response.value);
                }
                Err(error) => {
                    if let Some(metadata) = &error.metadata {
                        self.spend_api(metadata)?;
                        self.trace.note_model(metadata);
                    } else {
                        self.spend_api_without_metadata()?;
                    }
                    self.trace.replay_calls.push(RecordedModelCall {
                        operation: DeepSeekOperation::PlanSolve,
                        observation_id: observation_id.clone(),
                        prompt_version: None,
                        prompt_text: None,
                        metadata: error.metadata.as_deref().cloned(),
                        raw_content: None,
                        observation: None,
                        plan: None,
                        error_class: Some(error.class),
                        error_detail: Some(error.detail.clone()),
                        model_content: error.model_content.clone(),
                    });
                    self.trace.steps.push(SolveStep::Plan {
                        cycle,
                        attempt,
                        observation_id: observation_id.clone(),
                        prompt_version: None,
                        prompt_text: None,
                        metadata: error.metadata.as_deref().cloned(),
                        result: ModelCallResult::Error {
                            class: error.class,
                            detail: error.detail.clone(),
                            model_content: error.model_content.clone(),
                        },
                    });
                    match error.class {
                        SolveFailureClass::LowConfidence => {
                            return Err(SolveAbortReason::LowConfidence {
                                operation: DeepSeekOperation::PlanSolve,
                                detail: error.detail,
                            });
                        }
                        SolveFailureClass::InvalidResponse => {
                            invalid_attempts =
                                invalid_attempts.saturating_add(1);
                            if invalid_attempts
                                >= self
                                    .options
                                    .max_consecutive_invalid_responses
                            {
                                return Err(
                                    SolveAbortReason::InvalidResponseBudget {
                                        consecutive: invalid_attempts,
                                        detail: error.detail,
                                    },
                                );
                            }
                            correction = Some(correction_note(&error));
                        }
                        _ => {
                            return Err(SolveAbortReason::Model {
                                operation: DeepSeekOperation::PlanSolve,
                                class: error.class,
                                detail: error.detail,
                            });
                        }
                    }
                }
            }
        }
    }

    fn execute(
        &mut self,
        cycle: u32,
        compiled: &CompiledMove,
    ) -> Result<ExecuteOutcome, SolveAbortReason> {
        if self.started.elapsed() >= self.options.max_wall_time {
            return Err(SolveAbortReason::WallTime);
        }
        if self.moves_executed >= self.options.max_total_moves {
            return Err(SolveAbortReason::MoveBudget);
        }
        let execution =
            self.runtime.execute_move(compiled).map_err(|error| {
                SolveAbortReason::Execution {
                    detail: error.to_string(),
                }
            })?;
        self.moves_executed = self.moves_executed.saturating_add(1);
        self.trace.moves_executed = self.moves_executed;
        let roles = HandRolesTrace {
            turner: compiled.roles.turner.as_str().to_owned(),
            stabilizer: compiled.roles.stabilizer.as_str().to_owned(),
        };
        let goals = compiled
            .goals
            .iter()
            .map(|goal| GoalTrace {
                id: goal.id,
                skill: goal.skill.manifest_name().to_owned(),
                params: format!("{:?}", goal.params),
            })
            .collect();
        self.trace.steps.push(SolveStep::Execute {
            cycle,
            move_token: compiled.cube_move.token(),
            staged_orientation: compiled.staged_orientation,
            roles,
            goals,
            execution: execution.clone(),
        });
        if !execution.no_cheat.passed() {
            return Err(SolveAbortReason::NoCheatViolation {
                detail: format!("{:?}", execution.no_cheat),
            });
        }
        if !execution.safety_faults.is_empty()
            || execution.stop_reason.is_some()
        {
            return Err(SolveAbortReason::SafetyFault {
                detail: format!(
                    "faults={:?} stop={:?}",
                    execution.safety_faults, execution.stop_reason
                ),
            });
        }
        if execution.dropped {
            self.drops = self.drops.saturating_add(1);
            if self.drops > self.options.max_drops {
                return Err(SolveAbortReason::DropBudget {
                    drops: self.drops,
                    detail: "cube drop detected during move execution"
                        .to_owned(),
                });
            }
            self.regrasp_attempts = self.regrasp_attempts.saturating_add(1);
            return Err(SolveAbortReason::RegraspUnavailable {
                attempts: self.regrasp_attempts,
                detail:
                    "M6 safe abort: a physical drop-recovery/regrasp skill \
                         is not implemented"
                        .to_owned(),
            });
        }
        if execution.passed() {
            self.consecutive_failed_turns = 0;
            Ok(ExecuteOutcome::Completed)
        } else {
            self.consecutive_failed_turns =
                self.consecutive_failed_turns.saturating_add(1);
            if self.consecutive_failed_turns
                > self.options.max_consecutive_failed_turns
            {
                return Err(SolveAbortReason::FailedTurnBudget {
                    consecutive: self.consecutive_failed_turns,
                    detail: format!(
                        "move {} did not complete: expected={} completed={} \
                         failed={} rejected={}",
                        compiled.cube_move.token(),
                        execution.expected_goals,
                        execution.completed_goals,
                        execution.failed_goals,
                        execution.rejected_goals
                    ),
                });
            }
            Ok(ExecuteOutcome::FailedTurn)
        }
    }

    fn track_progress(
        &mut self,
        observation: &CubeObservation,
    ) -> Result<(), SolveAbortReason> {
        if self.moves_executed > self.moves_at_last_observation {
            if let Some(previous) = &self.last_observation {
                if same_cube_state(previous, observation) {
                    self.no_progress = self.no_progress.saturating_add(1);
                    if self.no_progress >= self.options.max_no_progress_plans {
                        return Err(SolveAbortReason::NoProgress {
                            consecutive: self.no_progress,
                            detail: "the measured face grids did not change \
                                     after executed moves"
                                .to_owned(),
                        });
                    }
                } else {
                    self.no_progress = 0;
                }
            }
            self.moves_at_last_observation = self.moves_executed;
        }
        Ok(())
    }

    fn spend_api(
        &mut self,
        metadata: &CallMetadata,
    ) -> Result<(), SolveAbortReason> {
        let cost = metadata.attempts.max(1);
        self.spend_api_cost(cost)
    }

    fn spend_api_without_metadata(&mut self) -> Result<(), SolveAbortReason> {
        self.spend_api_cost(1)
    }

    fn spend_api_cost(&mut self, cost: u32) -> Result<(), SolveAbortReason> {
        self.api_calls = self.api_calls.saturating_add(cost);
        self.trace.api_calls = self.api_calls;
        if self.api_calls > self.options.max_api_calls {
            return Err(SolveAbortReason::ApiCallBudget);
        }
        Ok(())
    }
}

enum ExecuteOutcome {
    Completed,
    FailedTurn,
}

fn correction_note(error: &SolveModelError) -> String {
    let mut note = format!(
        "Your previous response was rejected: {}. Return only a corrected \
         JSON object that follows the schema exactly.",
        error.detail
    );
    if let Some(content) = &error.model_content {
        let truncated: String = content.chars().take(4_000).collect();
        note.push_str("\nPrevious rejected output:\n");
        note.push_str(&truncated);
    }
    note
}

fn verify_sent_images(
    metadata: &CallMetadata,
    trace_images: &[TraceImage],
) -> Result<(), SolveAbortReason> {
    if metadata.images.len() != trace_images.len() {
        return Err(SolveAbortReason::Capture {
            detail: format!(
                "trace encoded {} images but the request sent {}",
                trace_images.len(),
                metadata.images.len()
            ),
        });
    }
    for (index, (sent, trace)) in
        metadata.images.iter().zip(trace_images).enumerate()
    {
        if sent.jpeg_sha256 != trace.jpeg_sha256 {
            return Err(SolveAbortReason::Capture {
                detail: format!(
                    "image {} hash mismatch: sent {} trace {}",
                    index + 1,
                    sent.jpeg_sha256,
                    trace.jpeg_sha256
                ),
            });
        }
    }
    Ok(())
}

/// Deterministic check for a DeepSeek-observed solved cube.
///
/// This checks that every face is uniform and in its canonical center color.
/// It does not search for moves or infer any hidden state.
pub fn observation_is_solved(observation: &CubeObservation) -> bool {
    Face::ALL.into_iter().all(|face| {
        let expected = face.solved_color();
        observation
            .faces
            .face(face)
            .iter()
            .flatten()
            .all(|color| *color == expected)
    })
}

fn same_cube_state(left: &CubeObservation, right: &CubeObservation) -> bool {
    left.faces == right.faces && left.orientation == right.orientation
}

/// Offline replay model backed by a recorded solve trace.
pub struct ReplaySolveModel {
    calls: VecDeque<RecordedModelCall>,
    policy: ValidationPolicy,
}

impl ReplaySolveModel {
    /// Build a replay model from a trace.
    pub fn new(trace: &SolveTrace, policy: ValidationPolicy) -> Self {
        Self {
            calls: trace.replay_calls.clone().into(),
            policy,
        }
    }

    /// Number of unplayed calls.
    pub fn remaining(&self) -> usize {
        self.calls.len()
    }

    fn next_call(
        &mut self,
        operation: DeepSeekOperation,
    ) -> Result<RecordedModelCall, SolveModelError> {
        let Some(call) = self.calls.pop_front() else {
            return Err(SolveModelError {
                operation,
                class: SolveFailureClass::Replay,
                detail: "solve trace exhausted before replay completed"
                    .to_owned(),
                metadata: None,
                model_content: None,
            });
        };
        if call.operation != operation {
            return Err(SolveModelError {
                operation,
                class: SolveFailureClass::Replay,
                detail: format!(
                    "trace expected {} but replay requested {}",
                    call.operation.as_str(),
                    operation.as_str()
                ),
                metadata: call.metadata.clone().map(Box::new),
                model_content: None,
            });
        }
        Ok(call)
    }

    fn replay_error(
        operation: DeepSeekOperation,
        call: &RecordedModelCall,
    ) -> SolveModelError {
        SolveModelError {
            operation,
            class: call.error_class.unwrap_or(SolveFailureClass::Replay),
            detail: call
                .error_detail
                .clone()
                .unwrap_or_else(|| "recorded replay error".to_owned()),
            metadata: call.metadata.clone().map(Box::new),
            model_content: call.model_content.clone(),
        }
    }
}

impl SolveModel for ReplaySolveModel {
    fn observe_cube(
        &mut self,
        request: &ObserveCubeRequest,
    ) -> Result<SolveModelResponse<ValidatedCubeObservation>, SolveModelError>
    {
        let call = self.next_call(DeepSeekOperation::ObserveCube)?;
        if call.observation_id != request.observation_id {
            return Err(SolveModelError {
                operation: DeepSeekOperation::ObserveCube,
                class: SolveFailureClass::Replay,
                detail: format!(
                    "recorded observation id `{}` does not match `{}`",
                    call.observation_id, request.observation_id
                ),
                metadata: call.metadata.clone().map(Box::new),
                model_content: None,
            });
        }
        let Some(observation) = call.observation.clone() else {
            return Err(Self::replay_error(
                DeepSeekOperation::ObserveCube,
                &call,
            ));
        };
        let validated = if let Some(raw) = &call.raw_content {
            ValidatedCubeObservation::from_json(raw, &self.policy).map_err(
                |error| SolveModelError {
                    operation: DeepSeekOperation::ObserveCube,
                    class: SolveFailureClass::Replay,
                    detail: error.to_string(),
                    metadata: call.metadata.clone().map(Box::new),
                    model_content: Some(raw.clone()),
                },
            )?
        } else {
            ValidatedCubeObservation::new(observation.clone(), &self.policy)
                .map_err(|error| SolveModelError {
                    operation: DeepSeekOperation::ObserveCube,
                    class: SolveFailureClass::Replay,
                    detail: error.to_string(),
                    metadata: call.metadata.clone().map(Box::new),
                    model_content: None,
                })?
        };
        let metadata =
            call.metadata.clone().ok_or_else(|| SolveModelError {
                operation: DeepSeekOperation::ObserveCube,
                class: SolveFailureClass::Replay,
                detail: "recorded observe call has no metadata".to_owned(),
                metadata: None,
                model_content: None,
            })?;
        Ok(SolveModelResponse {
            value: validated,
            raw_content: call.raw_content.clone().unwrap_or_else(|| {
                serde_json::to_string(&observation).unwrap_or_default()
            }),
            metadata,
            prompt_version: call.prompt_version.unwrap_or_default(),
            prompt_text: call.prompt_text.unwrap_or_default(),
        })
    }

    fn plan_solve(
        &mut self,
        request: &PlanSolveRequest,
    ) -> Result<SolveModelResponse<ValidatedSolvePlan>, SolveModelError> {
        let call = self.next_call(DeepSeekOperation::PlanSolve)?;
        let expected_id = request.observation.observation_id();
        if call.observation_id != expected_id {
            return Err(SolveModelError {
                operation: DeepSeekOperation::PlanSolve,
                class: SolveFailureClass::Replay,
                detail: format!(
                    "recorded plan observation id `{}` does not match `{}`",
                    call.observation_id, expected_id
                ),
                metadata: call.metadata.clone().map(Box::new),
                model_content: None,
            });
        }
        let Some(plan) = call.plan.clone() else {
            return Err(Self::replay_error(
                DeepSeekOperation::PlanSolve,
                &call,
            ));
        };
        let validated = if let Some(raw) = &call.raw_content {
            ValidatedSolvePlan::from_json(raw, expected_id, &self.policy)
                .map_err(|error| SolveModelError {
                    operation: DeepSeekOperation::PlanSolve,
                    class: SolveFailureClass::Replay,
                    detail: error.to_string(),
                    metadata: call.metadata.clone().map(Box::new),
                    model_content: Some(raw.clone()),
                })?
        } else {
            ValidatedSolvePlan::new(
                crate::deepseek::SolvePlan {
                    schema_version: crate::deepseek::PLAN_SCHEMA_VERSION,
                    observation_id: expected_id.to_owned(),
                    moves: plan.clone(),
                    confidence: 1.0,
                    needs_more_views: false,
                    notes: Some("replayed plan fixture".to_owned()),
                },
                expected_id,
                &self.policy,
            )
            .map_err(|error| SolveModelError {
                operation: DeepSeekOperation::PlanSolve,
                class: SolveFailureClass::Replay,
                detail: error.to_string(),
                metadata: call.metadata.clone().map(Box::new),
                model_content: None,
            })?
        };
        let metadata =
            call.metadata.clone().ok_or_else(|| SolveModelError {
                operation: DeepSeekOperation::PlanSolve,
                class: SolveFailureClass::Replay,
                detail: "recorded plan call has no metadata".to_owned(),
                metadata: None,
                model_content: None,
            })?;
        let raw_content = call.raw_content.clone().unwrap_or_else(|| {
            serde_json::to_string(&crate::deepseek::SolvePlan {
                schema_version: crate::deepseek::PLAN_SCHEMA_VERSION,
                observation_id: expected_id.to_owned(),
                moves: plan,
                confidence: 1.0,
                needs_more_views: false,
                notes: None,
            })
            .unwrap_or_default()
        });
        Ok(SolveModelResponse {
            value: validated,
            raw_content,
            metadata,
            prompt_version: call.prompt_version.unwrap_or_default(),
            prompt_text: call.prompt_text.unwrap_or_default(),
        })
    }
}

fn compare_traces(original: &SolveTrace, replay: &SolveTrace) -> ReplayCheck {
    let original_moves = executed_moves(original);
    let replay_moves = executed_moves(replay);
    let mut mismatches = Vec::new();
    if original_moves.len() != replay_moves.len() {
        mismatches.push(format!(
            "executed move count differs: original={} replay={}",
            original_moves.len(),
            replay_moves.len()
        ));
    }
    let mut moves_match = original_moves.len() == replay_moves.len();
    let mut state_hashes_match = true;
    for (index, (left, right)) in
        original_moves.iter().zip(&replay_moves).enumerate()
    {
        if left.0 != right.0 {
            moves_match = false;
            mismatches.push(format!(
                "move {} differs: original={} replay={}",
                index + 1,
                left.0,
                right.0
            ));
        }
        if left.1 != right.1 {
            state_hashes_match = false;
            mismatches.push(format!(
                "move {} state hash differs: original={} replay={}",
                index + 1,
                left.1,
                right.1
            ));
        }
    }
    let outcome_match = outcome_class(original) == outcome_class(replay);
    if !outcome_match {
        mismatches.push(format!(
            "outcome differs: original={:?} replay={:?}",
            original.outcome, replay.outcome
        ));
    }
    let passed = moves_match && state_hashes_match && outcome_match;
    ReplayCheck {
        moves_match,
        state_hashes_match,
        outcome_match,
        mismatches,
        passed,
    }
}

fn executed_moves(trace: &SolveTrace) -> Vec<(String, String)> {
    trace
        .steps
        .iter()
        .filter_map(|step| match step {
            SolveStep::Execute {
                move_token,
                execution,
                ..
            } => Some((move_token.clone(), execution.final_state_hash.clone())),
            _ => None,
        })
        .collect()
}

fn outcome_class(trace: &SolveTrace) -> &'static str {
    match &trace.outcome {
        SolveOutcome::DeepseekSolved { .. } => "deepseek_solved",
        SolveOutcome::Aborted { reason } => reason.kind_str(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::{
        config::DeepSeekImageConfig,
        deepseek::{
            CubeFaceGrids, Face, FaceGrid, PLAN_SCHEMA_VERSION,
            PreparedImageView, SolvePlan, StickerColor, encode_view_jpeg,
        },
    };

    fn test_policy() -> ValidationPolicy {
        ValidationPolicy {
            min_confidence: 0.5,
            max_moves_per_plan: 20,
        }
    }

    fn test_images() -> DeepSeekImageConfig {
        DeepSeekImageConfig {
            min_per_observation: 3,
            max_per_observation: 6,
            max_width_px: 16,
            max_height_px: 12,
            jpeg_quality: 80,
        }
    }

    fn test_options() -> SolveTaskOptions {
        SolveTaskOptions {
            model: "deepseek-flash".to_owned(),
            images: test_images(),
            validation: test_policy(),
            replan_every_n_moves: 1,
            max_api_calls: 10,
            max_total_moves: 20,
            max_wall_time: Duration::from_secs(30),
            max_consecutive_invalid_responses: 2,
            max_consecutive_failed_turns: 2,
            max_no_progress_plans: 3,
            max_drops: 0,
            max_regrasp_attempts: 1,
        }
    }

    fn views() -> Vec<ImageView> {
        (0..3)
            .map(|index| {
                let mut rgb8 = vec![0_u8; 16 * 12 * 3];
                for (offset, value) in rgb8.iter_mut().enumerate() {
                    *value = ((offset + index * 19) % 255) as u8;
                }
                ImageView::new(
                    format!("view_{index}"),
                    if index.is_multiple_of(2) {
                        "eye_left"
                    } else {
                        "eye_right"
                    },
                    0.0,
                    0.8,
                    0.1 * index as f64,
                    16,
                    12,
                    rgb8,
                )
                .expect("view")
            })
            .collect()
    }

    fn uniform(face: Face) -> FaceGrid {
        [[face.solved_color(); 3]; 3]
    }

    fn solved_observation() -> CubeObservation {
        CubeObservation {
            schema_version: crate::deepseek::OBSERVATION_SCHEMA_VERSION,
            observation_id: String::new(),
            faces: CubeFaceGrids {
                u: uniform(Face::U),
                d: uniform(Face::D),
                f: uniform(Face::F),
                b: uniform(Face::B),
                r: uniform(Face::R),
                l: uniform(Face::L),
            },
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
            confidence: 0.99,
            ambiguous_views: Vec::new(),
            needs_more_views: false,
            requested_views: Vec::new(),
        }
    }

    fn unsolved_observation() -> CubeObservation {
        let mut observation = solved_observation();
        observation.faces.u[0][0] = StickerColor::Green;
        observation.faces.f[0][0] = StickerColor::White;
        observation
    }

    fn metadata(operation: DeepSeekOperation, attempts: u32) -> CallMetadata {
        let mut metadata = CallMetadata::minimal(
            operation,
            "test-prompt-v1",
            "https://example.test/chat/completions",
            "deepseek-flash",
        );
        metadata.attempts = attempts;
        metadata.latency_ms = 1;
        metadata.request_bytes = 32;
        metadata.request_sha256 = "request-hash".to_owned();
        metadata
    }

    fn observe_metadata(
        request: &ObserveCubeRequest,
        images: &DeepSeekImageConfig,
    ) -> CallMetadata {
        let mut metadata = metadata(DeepSeekOperation::ObserveCube, 1);
        metadata.images = request
            .views
            .iter()
            .map(|view| {
                let encoded = encode_view_jpeg(view, images).expect("encode");
                PreparedImageView {
                    view_id: view.view_id.clone(),
                    camera_name: view.camera_name.clone(),
                    head_pan_rad: view.head_pan_rad,
                    head_tilt_rad: view.head_tilt_rad,
                    sim_time_s: view.sim_time_s,
                    source_width: view.width,
                    source_height: view.height,
                    encoded_width: encoded.width,
                    encoded_height: encoded.height,
                    jpeg_bytes: encoded.jpeg.len(),
                    jpeg_sha256: encoded.sha256,
                }
            })
            .collect();
        metadata
    }

    fn model_error(
        operation: DeepSeekOperation,
        class: SolveFailureClass,
        detail: &str,
    ) -> SolveModelError {
        SolveModelError {
            operation,
            class,
            detail: detail.to_owned(),
            metadata: Some(Box::new(metadata(operation, 1))),
            model_content: Some("{}".to_owned()),
        }
    }

    enum ModelStep {
        Observe(Result<CubeObservation, SolveModelError>),
        ObserveWrongId(CubeObservation),
        Plan(Result<Vec<CubeMove>, SolveModelError>),
    }

    struct MockModel {
        steps: VecDeque<ModelStep>,
        images: DeepSeekImageConfig,
        observe_requests: Vec<ObserveCubeRequest>,
        plan_requests: Vec<PlanSolveRequest>,
    }

    impl MockModel {
        fn new(steps: Vec<ModelStep>, images: DeepSeekImageConfig) -> Self {
            Self {
                steps: steps.into(),
                images,
                observe_requests: Vec::new(),
                plan_requests: Vec::new(),
            }
        }
    }

    impl SolveModel for MockModel {
        fn observe_cube(
            &mut self,
            request: &ObserveCubeRequest,
        ) -> Result<SolveModelResponse<ValidatedCubeObservation>, SolveModelError>
        {
            self.observe_requests.push(request.clone());
            let observation = match self.steps.pop_front() {
                Some(ModelStep::Observe(result)) => result?,
                Some(ModelStep::ObserveWrongId(observation)) => observation,
                _ => panic!("unexpected observe call"),
            };
            let mut observation = observation;
            if observation.observation_id.is_empty() {
                observation.observation_id = request.observation_id.clone();
            }
            let raw_content =
                serde_json::to_string(&observation).expect("observation json");
            let validated =
                ValidatedCubeObservation::new(observation, &test_policy())
                    .expect("valid observation");
            Ok(SolveModelResponse {
                value: validated,
                raw_content,
                metadata: observe_metadata(request, &self.images),
                prompt_version: "test-prompt-v1".to_owned(),
                prompt_text: "test prompt".to_owned(),
            })
        }

        fn plan_solve(
            &mut self,
            request: &PlanSolveRequest,
        ) -> Result<SolveModelResponse<ValidatedSolvePlan>, SolveModelError>
        {
            self.plan_requests.push(request.clone());
            let Some(ModelStep::Plan(result)) = self.steps.pop_front() else {
                panic!("unexpected plan call");
            };
            let moves = result?;
            let observation_id =
                request.observation.observation_id().to_owned();
            let plan = SolvePlan {
                schema_version: PLAN_SCHEMA_VERSION,
                observation_id: observation_id.clone(),
                moves,
                confidence: 0.9,
                needs_more_views: false,
                notes: None,
            };
            let raw_content = serde_json::to_string(&plan).expect("plan json");
            let validated =
                ValidatedSolvePlan::new(plan, &observation_id, &test_policy())
                    .expect("valid plan");
            Ok(SolveModelResponse {
                value: validated,
                raw_content,
                metadata: metadata(DeepSeekOperation::PlanSolve, 1),
                prompt_version: "test-plan-v1".to_owned(),
                prompt_text: "test plan prompt".to_owned(),
            })
        }
    }

    #[derive(Clone)]
    struct ExecutionSpec {
        success: bool,
        dropped: bool,
        safety_faults: Vec<String>,
        no_cheat_ok: bool,
    }

    impl ExecutionSpec {
        fn success() -> Self {
            Self {
                success: true,
                dropped: false,
                safety_faults: Vec::new(),
                no_cheat_ok: true,
            }
        }

        fn failed_turn() -> Self {
            Self {
                success: false,
                dropped: false,
                safety_faults: Vec::new(),
                no_cheat_ok: true,
            }
        }
    }

    struct MockRuntime {
        captures: VecDeque<Vec<ImageView>>,
        executions: VecDeque<ExecutionSpec>,
        place: Option<MoveExecution>,
        executed_tokens: Vec<String>,
        execution_index: u64,
    }

    impl MockRuntime {
        fn new(
            captures: Vec<Vec<ImageView>>,
            executions: Vec<ExecutionSpec>,
        ) -> Self {
            Self {
                captures: captures.into(),
                executions: executions.into(),
                place: None,
                executed_tokens: Vec::new(),
                execution_index: 0,
            }
        }
    }

    fn place_execution() -> MoveExecution {
        MoveExecution {
            expected_goals: 0,
            ticks: 0,
            sim_time_s: 1.0,
            final_state_hash: "placed".to_owned(),
            completed_goals: 0,
            failed_goals: 0,
            rejected_goals: 0,
            safety_faults: Vec::new(),
            stop_reason: None,
            max_contact_force_n: 0.0,
            max_penetration_m: 0.0,
            cube_position_m: [0.0, -0.12, 0.0285],
            cube_orientation_quat: [1.0, 0.0, 0.0, 0.0],
            cube_supported: true,
            dropped: false,
            no_cheat: NoCheatTrace {
                runtime_audit_passed: true,
                cube_actuators: 0,
                environment_actuators: 0,
                control_writes: 0,
                qpos_writes: 0,
                qvel_writes: 0,
                all_finite: true,
            },
            skill_events: Vec::new(),
        }
    }

    impl SolveRuntime for MockRuntime {
        fn capture_views(
            &mut self,
            _cycle: u32,
        ) -> Result<Vec<ImageView>, SolveRuntimeError> {
            self.captures.pop_front().ok_or_else(|| {
                SolveRuntimeError::Capture("no views".to_owned())
            })
        }

        fn execute_move(
            &mut self,
            compiled: &CompiledMove,
        ) -> Result<MoveExecution, SolveRuntimeError> {
            let spec = self.executions.pop_front().ok_or_else(|| {
                SolveRuntimeError::Execute("no result".to_owned())
            })?;
            self.executed_tokens.push(compiled.cube_move.token());
            self.execution_index += 1;
            let expected_goals = compiled.goals.len();
            Ok(MoveExecution {
                expected_goals,
                ticks: 20,
                sim_time_s: 0.4,
                final_state_hash: format!(
                    "hash-{}-{}",
                    compiled.cube_move.token(),
                    self.execution_index
                ),
                completed_goals: if spec.success { expected_goals } else { 0 },
                failed_goals: if spec.success { 0 } else { 1 },
                rejected_goals: 0,
                safety_faults: spec.safety_faults,
                stop_reason: None,
                max_contact_force_n: 1.0,
                max_penetration_m: 0.0001,
                cube_position_m: [0.0, -0.12, 0.0285],
                cube_orientation_quat: [1.0, 0.0, 0.0, 0.0],
                cube_supported: !spec.dropped,
                dropped: spec.dropped,
                no_cheat: NoCheatTrace {
                    runtime_audit_passed: spec.no_cheat_ok,
                    cube_actuators: 0,
                    environment_actuators: 0,
                    control_writes: 20,
                    qpos_writes: if spec.no_cheat_ok { 0 } else { 1 },
                    qvel_writes: 0,
                    all_finite: true,
                },
                skill_events: Vec::new(),
            })
        }

        fn place_cube(&mut self) -> Result<MoveExecution, SolveRuntimeError> {
            Ok(self.place.take().unwrap_or_else(place_execution))
        }
    }

    fn move_u() -> CubeMove {
        CubeMove::new(Face::U, 1).expect("move")
    }

    fn task(options: SolveTaskOptions) -> SolveCubeTask {
        SolveCubeTask::new(options).expect("task")
    }

    #[test]
    fn observation_is_solved_checks_uniform_canonical_faces() {
        assert!(observation_is_solved(&solved_observation()));
        assert!(!observation_is_solved(&unsolved_observation()));
    }

    #[test]
    fn solved_observation_finishes_without_moves_and_places_cube() {
        let options = test_options();
        let mut model = MockModel::new(
            vec![ModelStep::Observe(Ok(solved_observation()))],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(vec![views()], Vec::new());
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::DeepseekSolved { placed: true }
        ));
        assert!(trace.deepseek_solved);
        assert_eq!(trace.moves_executed, 0);
        assert_eq!(trace.api_calls, 1);
        let final_observation =
            trace.final_observation.as_ref().expect("final observation");
        assert!(observation_is_solved(final_observation));
        assert_eq!(final_observation.observation_id, "m6-solve-1-0000");
        assert_eq!(trace.replay_calls.len(), 1);
        assert!(
            trace
                .steps
                .iter()
                .any(|step| matches!(step, SolveStep::PlaceCube { .. }))
        );
        assert!(runtime.executed_tokens.is_empty());
    }

    #[test]
    fn empty_plan_without_progress_aborts_safely() {
        let mut options = test_options();
        options.max_no_progress_plans = 1;
        let mut model = MockModel::new(
            vec![
                ModelStep::Observe(Ok(unsolved_observation())),
                ModelStep::Plan(Ok(Vec::new())),
            ],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(vec![views()], Vec::new());
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::NoProgress { .. }
            }
        ));
        assert_eq!(trace.moves_executed, 0);
        assert!(
            trace
                .steps
                .iter()
                .any(|step| matches!(step, SolveStep::SafeHold { .. }))
        );
    }

    #[test]
    fn invalid_response_is_retried_with_correction_note() {
        let options = test_options();
        let mut model = MockModel::new(
            vec![
                ModelStep::Observe(Err(model_error(
                    DeepSeekOperation::ObserveCube,
                    SolveFailureClass::InvalidResponse,
                    "bad json",
                ))),
                ModelStep::Observe(Ok(solved_observation())),
            ],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(vec![views()], Vec::new());
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::DeepseekSolved { placed: true }
        ));
        assert_eq!(model.observe_requests.len(), 2);
        assert!(model.observe_requests[0].correction_note.is_none());
        assert!(model.observe_requests[1].correction_note.is_some());
        assert_eq!(trace.api_calls, 2);
    }

    #[test]
    fn low_confidence_response_aborts_without_retry() {
        let options = test_options();
        let mut model = MockModel::new(
            vec![ModelStep::Observe(Err(model_error(
                DeepSeekOperation::ObserveCube,
                SolveFailureClass::LowConfidence,
                "confidence 0.10 is below threshold 0.50",
            )))],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(vec![views()], Vec::new());
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::LowConfidence { .. }
            }
        ));
        assert_eq!(model.observe_requests.len(), 1);
    }

    #[test]
    fn observation_id_mismatch_is_rejected() {
        let mut options = test_options();
        options.max_consecutive_invalid_responses = 1;
        let mut wrong = solved_observation();
        wrong.observation_id = "wrong-id".to_owned();
        let mut model = MockModel::new(
            vec![ModelStep::ObserveWrongId(wrong)],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(vec![views()], Vec::new());
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::InvalidResponseBudget { .. }
            }
        ));
        let abort = trace
            .steps
            .iter()
            .find_map(|step| match step {
                SolveStep::Abort { reason } => Some(reason.clone()),
                _ => None,
            })
            .expect("abort step");
        assert!(abort.to_string().contains("observation_id"), "{abort}");
    }

    #[test]
    fn failed_turn_budget_aborts_after_replanning() {
        let mut options = test_options();
        options.max_consecutive_failed_turns = 1;
        let mut model = MockModel::new(
            vec![
                ModelStep::Observe(Ok(unsolved_observation())),
                ModelStep::Plan(Ok(vec![move_u()])),
                ModelStep::Observe(Ok(unsolved_observation())),
                ModelStep::Plan(Ok(vec![move_u()])),
            ],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(
            vec![views(), views()],
            vec![ExecutionSpec::failed_turn(), ExecutionSpec::failed_turn()],
        );
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::FailedTurnBudget { .. }
            }
        ));
        assert_eq!(trace.moves_executed, 2);
        assert_eq!(runtime.executed_tokens, vec!["U", "U"]);
    }

    #[test]
    fn no_cheat_violation_aborts_immediately() {
        let options = test_options();
        let mut model = MockModel::new(
            vec![
                ModelStep::Observe(Ok(unsolved_observation())),
                ModelStep::Plan(Ok(vec![move_u()])),
            ],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(
            vec![views()],
            vec![ExecutionSpec {
                no_cheat_ok: false,
                ..ExecutionSpec::success()
            }],
        );
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::NoCheatViolation { .. }
            }
        ));
    }

    #[test]
    fn drop_aborts_safely() {
        let options = test_options();
        let mut model = MockModel::new(
            vec![
                ModelStep::Observe(Ok(unsolved_observation())),
                ModelStep::Plan(Ok(vec![move_u()])),
            ],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(
            vec![views()],
            vec![ExecutionSpec {
                dropped: true,
                ..ExecutionSpec::success()
            }],
        );
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::DropBudget { .. }
            }
        ));
    }

    #[test]
    fn api_budget_stops_before_plan_call() {
        let mut options = test_options();
        options.max_api_calls = 1;
        let mut model = MockModel::new(
            vec![ModelStep::Observe(Ok(unsolved_observation()))],
            options.images.clone(),
        );
        let mut runtime = MockRuntime::new(vec![views()], Vec::new());
        let trace = task(options).run(&mut model, &mut runtime, 1);

        assert!(matches!(
            trace.outcome,
            SolveOutcome::Aborted {
                reason: SolveAbortReason::ApiCallBudget
            }
        ));
        assert_eq!(model.observe_requests.len(), 1);
        assert!(model.plan_requests.is_empty());
    }

    #[test]
    fn trace_roundtrip_replays_deterministically() {
        let options = test_options();
        let mut live_model = MockModel::new(
            vec![
                ModelStep::Observe(Ok(unsolved_observation())),
                ModelStep::Plan(Ok(vec![move_u()])),
                ModelStep::Observe(Ok(solved_observation())),
            ],
            options.images.clone(),
        );
        let mut live_runtime = MockRuntime::new(
            vec![views(), views()],
            vec![ExecutionSpec::success()],
        );
        let original =
            task(options.clone()).run(&mut live_model, &mut live_runtime, 1);
        assert!(matches!(
            original.outcome,
            SolveOutcome::DeepseekSolved { placed: true }
        ));
        assert_eq!(original.moves_executed, 1);
        let json = original.to_pretty_json().expect("trace json");
        let parsed = SolveTrace::from_json(&json).expect("parsed trace");

        let mut replay_model = ReplaySolveModel::new(&parsed, test_policy());
        let mut replay_runtime = MockRuntime::new(
            vec![views(), views()],
            vec![ExecutionSpec::success()],
        );
        let replay_trace = task(options).replay(
            &parsed,
            &mut replay_model,
            &mut replay_runtime,
        );

        let check = replay_trace.replay_check.expect("replay check");
        assert!(check.passed, "{check:?}");
        assert!(matches!(
            replay_trace.outcome,
            SolveOutcome::DeepseekSolved { placed: true }
        ));
        assert_eq!(replay_trace.moves_executed, 1);
    }
}
