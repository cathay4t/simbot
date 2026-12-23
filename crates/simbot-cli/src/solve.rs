//! `simbot solve`: M6 DeepSeek-driven physical solve.
//!
//! Live execution remains gated by M5's bimanual cube presentation and
//! layer-turn skills. The deterministic M6 Task Layer and offline replay are
//! implemented here and in `simbot-core`; live mode reports the gate without
//! calling DeepSeek or moving the robot.

use std::{collections::BTreeMap, fs, path::Path};

use simbot_core::{
    config::ConfigBundle,
    deepseek::ImageView,
    task::{
        MoveExecution, NoCheatTrace, OracleTrace, ReplaySolveModel,
        SkillEventTrace, SolveCubeTask, SolveOutcome, SolveRuntime,
        SolveRuntimeError, SolveStep, SolveTaskOptions, SolveTrace, TraceImage,
    },
    telemetry::TickMode,
};
use simbot_sim::{
    ControlRunOptions, ControlRunReport, ControlRuntime, StateSnapshot, World,
    oracle,
};

use crate::sim_check::resolve_scene_path;

/// Result of one `simbot solve` invocation.
#[derive(Debug, Clone)]
pub struct SolveReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
    /// True when the recorded replay and oracle checks passed.
    pub passed: bool,
    /// True when live solve is blocked by an unfinished dependency.
    pub blocked: bool,
}

impl SolveReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

/// Run `simbot solve` in live or replay mode.
pub fn run_solve(
    config_dir: &Path,
    output_dir: &Path,
    seed: u64,
    replay: Option<&Path>,
) -> Result<SolveReport, String> {
    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let options = SolveTaskOptions::from_config(&config.deepseek);
    SolveCubeTask::new(options).map_err(|error| error.to_string())?;

    match replay {
        Some(path) => run_replay(config_dir, output_dir, path, &config),
        None => Ok(blocked_live_report(seed)),
    }
}

fn blocked_live_report(seed: u64) -> SolveReport {
    let lines = vec![
        "simbot solve".to_owned(),
        "Mode: live".to_owned(),
        format!("Seed: {seed}"),
        "Status: BLOCKED".to_owned(),
        "Reason: M6 live execution requires the M5 bimanual cube \
         presentation and layer-turn skills, which are still in progress."
            .to_owned(),
        "No DeepSeek calls or robot motion were performed.".to_owned(),
        "Use --replay <trace> to validate a recorded solve trace offline."
            .to_owned(),
    ];
    SolveReport {
        lines,
        passed: false,
        blocked: true,
    }
}

fn run_replay(
    config_dir: &Path,
    output_dir: &Path,
    trace_path: &Path,
    config: &ConfigBundle,
) -> Result<SolveReport, String> {
    let trace_text = fs::read_to_string(trace_path).map_err(|error| {
        format!(
            "failed to read solve trace {}: {error}",
            trace_path.display()
        )
    })?;
    let original = SolveTrace::from_json(&trace_text).map_err(|error| {
        format!(
            "failed to parse solve trace {}: {error}",
            trace_path.display()
        )
    })?;
    let options = SolveTaskOptions::from_trace(&original);
    let task = SolveCubeTask::new(options.clone())
        .map_err(|error| error.to_string())?;
    let scene_path =
        resolve_scene_path(config_dir, &config.simbot.simulation.scene);
    let runtime = ControlRuntime::load(&scene_path, original.seed, config)
        .map_err(|error| {
            format!("failed to initialize control runtime: {error}")
        })?;
    let mut runtime = TraceReplayRuntime::new(
        runtime,
        &original,
        config.control.safety.min_cube_height_m,
    );
    let mut model = ReplaySolveModel::new(&original, options.validation);
    let mut trace = task.replay(&original, &mut model, &mut runtime);
    restore_recorded_images(&mut trace, &original);

    let snapshot = runtime.runtime.snapshot();
    let no_cheat = no_cheat_trace(runtime.runtime.world(), &snapshot);
    let oracle_trace = oracle_trace(runtime.runtime.world());
    trace.no_cheat = Some(no_cheat.clone());
    trace.oracle = Some(oracle_trace.clone());
    trace.mj_version = Some(simbot_sim::runtime_version_string().to_owned());

    write_trace_images(&mut trace, output_dir)?;
    fs::create_dir_all(output_dir).map_err(|error| {
        format!(
            "failed to create solve output directory {}: {error}",
            output_dir.display()
        )
    })?;
    let trace_json = trace
        .to_pretty_json()
        .map_err(|error| format!("failed to serialize solve trace: {error}"))?;
    let trace_file = output_dir.join("trace.json");
    fs::write(&trace_file, trace_json).map_err(|error| {
        format!(
            "failed to write solve trace {}: {error}",
            trace_file.display()
        )
    })?;

    let replay_passed = trace
        .replay_check
        .as_ref()
        .is_some_and(|check| check.passed);
    let deepseek_solved =
        matches!(trace.outcome, SolveOutcome::DeepseekSolved { placed: true });
    let passed = deepseek_solved
        && replay_passed
        && oracle_trace.solved
        && no_cheat.passed();
    let report = build_replay_report(
        trace_path,
        &trace_file,
        &trace,
        &oracle_trace,
        &no_cheat,
        passed,
    );
    Ok(SolveReport {
        lines: report,
        passed,
        blocked: false,
    })
}

fn build_replay_report(
    trace_path: &Path,
    trace_file: &Path,
    trace: &SolveTrace,
    oracle: &OracleTrace,
    no_cheat: &NoCheatTrace,
    passed: bool,
) -> Vec<String> {
    let mut lines = vec![
        "simbot solve".to_owned(),
        "Mode: replay".to_owned(),
        format!("Trace: {}", trace_path.display()),
        format!("Seed: {}", trace.seed),
        format!("Model: {}", trace.model),
        format!("Moves executed: {}", trace.moves_executed),
        format!("API calls: {}", trace.api_calls),
        format!("Wall time: {:.3} s", trace.wall_time_ms as f64 / 1000.0),
    ];
    match &trace.outcome {
        SolveOutcome::DeepseekSolved { placed } => {
            lines.push(format!("DeepSeek outcome: solved (placed={placed})"));
        }
        SolveOutcome::Aborted { reason } => {
            lines.push(format!("DeepSeek outcome: aborted: {reason}"));
        }
    }
    if let Some(check) = &trace.replay_check {
        lines.push(format!(
            "Replay: {} (moves={} hashes={} outcome={})",
            if check.passed { "PASS" } else { "FAIL" },
            check.moves_match,
            check.state_hashes_match,
            check.outcome_match
        ));
        for mismatch in &check.mismatches {
            lines.push(format!("  mismatch: {mismatch}"));
        }
    } else {
        lines.push("Replay: not evaluated".to_owned());
    }
    if let Some(note) = &oracle.note {
        lines.push(format!("Oracle: FAIL ({note})"));
    } else {
        lines.push(format!(
            "Oracle: {}",
            if oracle.solved { "PASS" } else { "FAIL" }
        ));
    }
    lines.push(format!(
        "No-cheat: {} (audit={} cube_actuators={} \
         environment_actuators={} qpos_writes={} qvel_writes={} finite={})",
        if no_cheat.passed() { "PASS" } else { "FAIL" },
        no_cheat.runtime_audit_passed,
        no_cheat.cube_actuators,
        no_cheat.environment_actuators,
        no_cheat.qpos_writes,
        no_cheat.qvel_writes,
        no_cheat.all_finite
    ));
    let max_force = trace
        .steps
        .iter()
        .filter_map(|step| match step {
            SolveStep::Execute { execution, .. } => {
                Some(execution.max_contact_force_n)
            }
            SolveStep::PlaceCube { execution } => {
                Some(execution.max_contact_force_n)
            }
            _ => None,
        })
        .fold(0.0_f64, f64::max);
    let max_penetration = trace
        .steps
        .iter()
        .filter_map(|step| match step {
            SolveStep::Execute { execution, .. } => {
                Some(execution.max_penetration_m)
            }
            SolveStep::PlaceCube { execution } => {
                Some(execution.max_penetration_m)
            }
            _ => None,
        })
        .fold(0.0_f64, f64::max);
    lines.push(format!(
        "Contact: max_force={max_force:.3} N max_penetration={max_penetration:.6} m"
    ));
    lines.push(format!("Trace written: {}", trace_file.display()));
    lines.push(format!("Result: {}", if passed { "PASS" } else { "FAIL" }));
    lines
}

struct TraceReplayRuntime {
    runtime: ControlRuntime,
    captures: BTreeMap<u32, Vec<TraceImage>>,
    min_cube_height_m: f64,
}

impl TraceReplayRuntime {
    fn new(
        runtime: ControlRuntime,
        trace: &SolveTrace,
        min_cube_height_m: f64,
    ) -> Self {
        let mut captures = BTreeMap::new();
        for step in &trace.steps {
            if let SolveStep::Capture { cycle, images } = step {
                captures.insert(*cycle, images.clone());
            }
        }
        Self {
            runtime,
            captures,
            min_cube_height_m,
        }
    }
}

impl SolveRuntime for TraceReplayRuntime {
    fn capture_views(
        &mut self,
        cycle: u32,
    ) -> Result<Vec<ImageView>, SolveRuntimeError> {
        let images = self.captures.get(&cycle).ok_or_else(|| {
            SolveRuntimeError::Capture(format!(
                "trace has no capture for cycle {cycle}"
            ))
        })?;
        images
            .iter()
            .map(|image| {
                let jpeg = image.jpeg_bytes().map_err(|error| {
                    SolveRuntimeError::Capture(format!(
                        "view `{}` has invalid base64: {error}",
                        image.view_id
                    ))
                })?;
                let decoded =
                    image::load_from_memory(&jpeg).map_err(|error| {
                        SolveRuntimeError::Capture(format!(
                            "view `{}` is not a valid image: {error}",
                            image.view_id
                        ))
                    })?;
                let rgb = decoded.to_rgb8();
                let (width, height) = rgb.dimensions();
                ImageView::new(
                    image.view_id.clone(),
                    image.camera_name.clone(),
                    image.head_pan_rad,
                    image.head_tilt_rad,
                    image.sim_time_s,
                    width,
                    height,
                    rgb.into_raw(),
                )
                .map_err(|error| SolveRuntimeError::Capture(error.to_string()))
            })
            .collect()
    }

    fn execute_move(
        &mut self,
        compiled: &simbot_core::compiler::CompiledMove,
    ) -> Result<MoveExecution, SolveRuntimeError> {
        let report = self
            .runtime
            .run_goals(
                compiled.goals.clone(),
                ControlRunOptions::until_idle(TickMode::Headless, 2_000),
            )
            .map_err(|error| SolveRuntimeError::Execute(error.to_string()))?;
        let snapshot = self.runtime.snapshot();
        Ok(execution_from_report(
            &report,
            &snapshot,
            compiled.goals.len(),
            self.min_cube_height_m,
        ))
    }

    fn safe_hold(
        &mut self,
        _reason: &str,
    ) -> Result<Option<MoveExecution>, SolveRuntimeError> {
        let report = self
            .runtime
            .run(ControlRunOptions::ticks(TickMode::Headless, 2))
            .map_err(|error| SolveRuntimeError::SafeHold(error.to_string()))?;
        let snapshot = self.runtime.snapshot();
        Ok(Some(execution_from_report(
            &report,
            &snapshot,
            0,
            self.min_cube_height_m,
        )))
    }

    fn place_cube(&mut self) -> Result<MoveExecution, SolveRuntimeError> {
        // Let the passive support contact settle before deciding whether a
        // held-cube placement skill is required.
        self.runtime
            .run(ControlRunOptions::ticks(TickMode::Headless, 10))
            .map_err(|error| SolveRuntimeError::Place(error.to_string()))?;
        let snapshot = self.runtime.snapshot();
        if cube_supported_by_table(&snapshot)
            && snapshot.cube_speed_m_s() <= 0.20
        {
            return Ok(execution_from_snapshot(
                &self.runtime,
                &snapshot,
                0,
                self.min_cube_height_m,
            ));
        }
        Err(SolveRuntimeError::Unavailable(
            "placing a held cube requires the M5 place_cube skill".to_owned(),
        ))
    }
}

fn execution_from_report(
    report: &ControlRunReport,
    snapshot: &StateSnapshot,
    expected_goals: usize,
    min_cube_height_m: f64,
) -> MoveExecution {
    let dropped = report.safety_faults.iter().any(|fault| {
        matches!(fault, simbot_core::safety::SafetyFault::CubeDrop { .. })
    }) || snapshot.cube.position_m[2] < min_cube_height_m;
    MoveExecution {
        expected_goals,
        ticks: report.ticks,
        sim_time_s: report.sim_time_s,
        final_state_hash: report.final_state_hash.clone(),
        completed_goals: report.completed_goals,
        failed_goals: report.failed_goals,
        rejected_goals: report.rejected_goals,
        safety_faults: report
            .safety_faults
            .iter()
            .map(ToString::to_string)
            .collect(),
        stop_reason: report
            .stop_reason
            .as_ref()
            .map(|reason| format!("{reason:?}")),
        max_contact_force_n: report.max_contact_force_n,
        max_penetration_m: report.max_penetration_m,
        cube_position_m: snapshot.cube.position_m,
        cube_orientation_quat: snapshot.cube.orientation_quat,
        cube_supported: cube_supported_by_table(snapshot),
        dropped,
        no_cheat: NoCheatTrace {
            runtime_audit_passed: report.runtime_audit_passed,
            cube_actuators: report.cube_actuators,
            environment_actuators: report.environment_actuators,
            control_writes: report.control_writes,
            qpos_writes: report.qpos_writes,
            qvel_writes: report.qvel_writes,
            all_finite: report.all_finite,
        },
        skill_events: report
            .skill_events
            .iter()
            .map(SkillEventTrace::from_event)
            .collect(),
    }
}

fn execution_from_snapshot(
    runtime: &ControlRuntime,
    snapshot: &StateSnapshot,
    expected_goals: usize,
    min_cube_height_m: f64,
) -> MoveExecution {
    let world = runtime.world();
    let audit = world.audit_runtime_scene();
    MoveExecution {
        expected_goals,
        ticks: 0,
        sim_time_s: snapshot.sim_time,
        final_state_hash: simbot_core::state_hash::state_hash_hex(snapshot),
        completed_goals: 0,
        failed_goals: 0,
        rejected_goals: 0,
        safety_faults: Vec::new(),
        stop_reason: None,
        max_contact_force_n: snapshot.max_contact_force_n,
        max_penetration_m: snapshot.max_penetration_m,
        cube_position_m: snapshot.cube.position_m,
        cube_orientation_quat: snapshot.cube.orientation_quat,
        cube_supported: cube_supported_by_table(snapshot),
        dropped: snapshot.cube.position_m[2] < min_cube_height_m,
        no_cheat: NoCheatTrace {
            runtime_audit_passed: audit.passes_runtime_contract(),
            cube_actuators: audit.cube_actuators,
            environment_actuators: audit.environment_actuators,
            control_writes: world.control_write_count(),
            qpos_writes: world.qpos_write_count(),
            qvel_writes: world.qvel_write_count(),
            all_finite: snapshot.finite,
        },
        skill_events: Vec::new(),
    }
}

fn no_cheat_trace(world: &World, snapshot: &StateSnapshot) -> NoCheatTrace {
    let audit = world.audit_runtime_scene();
    NoCheatTrace {
        runtime_audit_passed: audit.passes_runtime_contract(),
        cube_actuators: audit.cube_actuators,
        environment_actuators: audit.environment_actuators,
        control_writes: world.control_write_count(),
        qpos_writes: world.qpos_write_count(),
        qvel_writes: world.qvel_write_count(),
        all_finite: snapshot.finite,
    }
}

fn oracle_trace(world: &World) -> OracleTrace {
    match oracle::extract_facelets(world) {
        Ok(facelets) => OracleTrace {
            solved: facelets.is_solved(),
            face_rows: facelets
                .to_rows()
                .into_iter()
                .map(|face| {
                    face.into_iter()
                        .map(|row| row.into_iter().collect::<String>())
                        .collect()
                })
                .collect(),
            note: None,
        },
        Err(error) => OracleTrace {
            solved: false,
            face_rows: Vec::new(),
            note: Some(error.to_string()),
        },
    }
}

fn cube_supported_by_table(snapshot: &StateSnapshot) -> bool {
    snapshot.contacts.iter().any(|contact| {
        let cube = contact.body1.as_deref().is_some_and(is_cube_body)
            || contact.body2.as_deref().is_some_and(is_cube_body);
        let support = contact.body1.as_deref().is_some_and(is_support_name)
            || contact.body2.as_deref().is_some_and(is_support_name);
        cube && support
    })
}

fn is_cube_body(name: &str) -> bool {
    name == "core"
        || name.contains("cube")
        || name.split('_').all(|token| {
            matches!(token, "pX" | "nX" | "pY" | "nY" | "pZ" | "nZ")
        })
}

fn is_support_name(name: &str) -> bool {
    matches!(name, "table" | "table_mat" | "floor")
}

fn restore_recorded_images(trace: &mut SolveTrace, original: &SolveTrace) {
    let mut recorded = BTreeMap::new();
    for step in &original.steps {
        if let SolveStep::Capture { cycle, images } = step {
            recorded.insert(*cycle, images.clone());
        }
    }
    for step in &mut trace.steps {
        if let SolveStep::Capture { cycle, images } = step
            && let Some(original_images) = recorded.get(cycle)
        {
            *images = original_images.clone();
        }
    }
}

fn write_trace_images(
    trace: &mut SolveTrace,
    output_dir: &Path,
) -> Result<(), String> {
    let image_dir = output_dir.join("images");
    fs::create_dir_all(&image_dir).map_err(|error| {
        format!(
            "failed to create trace image directory {}: {error}",
            image_dir.display()
        )
    })?;
    for step in &mut trace.steps {
        if let SolveStep::Capture { cycle, images } = step {
            for (index, image) in images.iter_mut().enumerate() {
                let file_name = format!(
                    "cycle_{cycle:04}_{:02}_{}.jpg",
                    index + 1,
                    sanitize_filename(&image.view_id)
                );
                let path = image_dir.join(&file_name);
                let bytes = image.jpeg_bytes().map_err(|error| {
                    format!(
                        "failed to decode trace image {}: {error}",
                        image.view_id
                    )
                })?;
                fs::write(&path, bytes).map_err(|error| {
                    format!(
                        "failed to write trace image {}: {error}",
                        path.display()
                    )
                })?;
                image.path = Some(format!("images/{file_name}"));
            }
        }
    }
    Ok(())
}

fn sanitize_filename(name: &str) -> String {
    let sanitized: String = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric()
                || character == '_'
                || character == '-'
            {
                character
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "view".to_owned()
    } else {
        sanitized
    }
}
