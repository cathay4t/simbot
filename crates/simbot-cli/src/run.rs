//! `simbot run` M4 headless/paced control-loop command.

use std::path::Path;

use simbot_core::config::ConfigBundle;
use simbot_sim::{
    ControlRunOptions, ControlRunReport, ControlRuntime, safe_primitive_goals,
};

use crate::{cli::ControlRunMode, sim_check::resolve_scene_path};

/// Result of one `simbot run`.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
    /// True when all M4 runtime checks passed.
    pub passed: bool,
}

impl RunReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

/// Execute the M4 control loop with either safe primitives or idle hold.
pub fn run_control(
    config_dir: &Path,
    mode: ControlRunMode,
    max_ticks: usize,
    idle_only: bool,
    verify_replay: bool,
) -> Result<RunReport, String> {
    if max_ticks == 0 {
        return Err("--max-ticks must be greater than zero".to_owned());
    }
    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let simulation = &config.simbot.simulation;
    let scene_path = resolve_scene_path(config_dir, &simulation.scene);
    let tick_mode = match mode {
        ControlRunMode::Headless => simbot_core::telemetry::TickMode::Headless,
        ControlRunMode::Paced => simbot_core::telemetry::TickMode::Paced,
    };

    let primary = execute_run(
        &scene_path,
        simulation.seed,
        &config,
        tick_mode,
        max_ticks,
        idle_only,
    )?;
    let replay = if verify_replay {
        Some(execute_run(
            &scene_path,
            simulation.seed,
            &config,
            tick_mode,
            max_ticks,
            idle_only,
        )?)
    } else {
        None
    };
    let replay_matches = replay
        .as_ref()
        .is_none_or(|other| other.final_state_hash == primary.final_state_hash);
    let passed = primary.passed
        && replay.as_ref().is_none_or(|other| other.passed)
        && replay_matches;

    let mut lines = Vec::new();
    lines.push("simbot run".to_owned());
    lines.push(format!("Scene: {}", scene_path.display()));
    lines.push(format!("Seed: {}", simulation.seed));
    lines.push(format!(
        "Rates: physics={} Hz control={} Hz substeps={}",
        simulation.physics_hz,
        simulation.control_hz,
        simulation.physics_substeps
    ));
    lines.push(format!(
        "Mode: {} (up to {} ticks)",
        tick_mode.as_str(),
        max_ticks
    ));
    lines.push(format!(
        "Sequence: {}",
        if idle_only {
            "idle safe hold".to_owned()
        } else {
            "hand_open, hand_close, hand_open, move_ee, touch_cube, home"
                .to_owned()
        }
    ));
    append_report(&mut lines, "primary", &primary);
    if let Some(replay) = &replay {
        append_report(&mut lines, "replay", replay);
        lines.push(format!(
            "Replay state hashes: {}",
            if replay_matches { "MATCH" } else { "MISMATCH" }
        ));
    } else {
        lines.push(
            "Replay state hashes: not requested (use --verify-replay)"
                .to_owned(),
        );
    }
    lines.push(format!("Result: {}", if passed { "PASS" } else { "FAIL" }));
    Ok(RunReport { lines, passed })
}

fn execute_run(
    scene_path: &Path,
    seed: u64,
    config: &ConfigBundle,
    mode: simbot_core::telemetry::TickMode,
    max_ticks: usize,
    idle_only: bool,
) -> Result<ControlRunReport, String> {
    let mut runtime =
        ControlRuntime::load(scene_path, seed, config).map_err(|error| {
            format!("failed to initialize control runtime: {error}")
        })?;
    if idle_only {
        runtime
            .run(ControlRunOptions::ticks(mode, max_ticks))
            .map_err(|error| format!("control loop failed: {error}"))
    } else {
        let goals = safe_primitive_goals(&runtime.snapshot(), 100, 8_000)
            .map_err(|error| format!("failed to build primitives: {error}"))?;
        runtime
            .run_goals(goals, ControlRunOptions::until_idle(mode, max_ticks))
            .map_err(|error| format!("control loop failed: {error}"))
    }
}

fn append_report(
    lines: &mut Vec<String>,
    label: &str,
    report: &ControlRunReport,
) {
    let telemetry = &report.telemetry;
    lines.push(format!(
        "{label}: ticks={} sim_time={:.3}s sequence={} hash={}",
        report.ticks,
        report.sim_time_s,
        report.final_sequence,
        report.final_state_hash
    ));
    lines.push(format!(
        "  tick_work_ms: p50={:.3} p95={:.3} p99={:.3} max={:.3} \
         over_20ms={}",
        ns_to_ms(telemetry.p50_ns()),
        ns_to_ms(telemetry.p95_ns()),
        ns_to_ms(telemetry.p99_ns()),
        ns_to_ms(telemetry.max_ns()),
        telemetry.budget_overruns()
    ));
    lines.push(format!(
        "  paced_missed_ticks: {} (skipped, never caught up)",
        telemetry.missed_ticks()
    ));
    lines.push(format!(
        "  cube: position={:?} max_force={:.3}N pair={:?} \
         max_penetration={:.6}m",
        report.final_cube_position_m,
        report.max_contact_force_n,
        report.max_contact_pair,
        report.max_penetration_m
    ));
    lines.push(format!(
        "  skills: completed={} failed={} rejected={}",
        report.completed_goals, report.failed_goals, report.rejected_goals
    ));
    lines.push(format!(
        "  safety: faults={} stop={:?} emergency_hold_ticks={}",
        report.safety_faults.len(),
        report.stop_reason,
        report.emergency_hold_ticks
    ));
    if !report.safety_faults.is_empty() {
        for fault in &report.safety_faults {
            lines.push(format!("    fault: {fault}"));
        }
    }
    lines.push(format!(
        "  no-cheat: audit={} cube_actuators={} environment_actuators={} \
         control_writes={} qpos_writes={} setup_qpos_writes={} \
         qvel_writes={} finite={}",
        report.runtime_audit_passed,
        report.cube_actuators,
        report.environment_actuators,
        report.control_writes,
        report.qpos_writes,
        report.setup_qpos_writes,
        report.qvel_writes,
        report.all_finite
    ));
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}
