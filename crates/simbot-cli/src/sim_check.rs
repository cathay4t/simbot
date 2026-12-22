//! `simbot sim-check` command and report construction.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use simbot_core::config::ConfigBundle;
use simbot_sim::{
    ContactSummary, RobotStabilityReport, StabilityReport, World,
    official_cube, robot_limits, stability_limits,
    verify_workspace_reachability,
};

/// Result of one `simbot sim-check` run.
#[derive(Debug, Clone)]
pub struct SimCheckReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
    /// True when every structural and stability check passed.
    pub passed: bool,
}

impl SimCheckReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

/// Resolve the configured scene path relative to the working directory or the
/// config directory's parent.
pub fn resolve_scene_path(config_dir: &Path, scene: &str) -> PathBuf {
    let path = Path::new(scene);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    if path.exists() {
        return path.to_path_buf();
    }
    if let Some(parent) = config_dir.parent() {
        let candidate = parent.join(path);
        if candidate.exists() {
            return candidate;
        }
    }
    if let Ok(absolute) = config_dir.canonicalize()
        && let Some(parent) = absolute.parent()
    {
        let candidate = parent.join(path);
        if candidate.exists() {
            return candidate;
        }
    }
    path.to_path_buf()
}

/// Run the M1 scene load, structural audit, and 500 Hz stability check.
pub fn run_sim_check(
    config_dir: &Path,
    duration_s: f64,
) -> Result<SimCheckReport, String> {
    if !duration_s.is_finite() || duration_s <= 0.0 {
        return Err(format!(
            "--seconds must be a positive finite number, got {duration_s}"
        ));
    }

    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let simulation = &config.simbot.simulation;
    let scene_path = resolve_scene_path(config_dir, &simulation.scene);

    let mut world = World::load_scene(&scene_path, simulation.seed)
        .map_err(|error| format!("failed to load scene: {error}"))?;

    let mut lines = Vec::new();
    let mut checks: Vec<(bool, String)> = Vec::new();
    lines.push("simbot sim-check".to_owned());
    lines.push(format!("Scene: {}", scene_path.display()));
    lines.push(format!(
        "MuJoCo: {} (pkg-config {})",
        simbot_sim::runtime_version_string(),
        simbot_sim::build_info().pkg_config_version
    ));
    lines.push(format!("Seed: {}", simulation.seed));
    lines.push(format!(
        "Configured rates: physics_hz={} control_hz={} physics_substeps={}",
        simulation.physics_hz,
        simulation.control_hz,
        simulation.physics_substeps
    ));
    lines.push(format!(
        "Model physics: timestep={:.6} s integrator={} cone={} gravity={:?}",
        world.model().timestep(),
        integrator_name(world.model().integrator()),
        cone_name(world.model().cone()),
        world.model().gravity()
    ));

    let audit = world.audit_runtime_scene();
    lines.push(format!(
        "Model: {} bodies, {} joints, {} actuators, {} geoms, {} pairs, {} excludes",
        world.model().nbody(),
        world.model().njnt(),
        world.model().nactuator(),
        world.model().ngeom(),
        world.model().npair(),
        world.model().nexclude()
    ));
    lines.extend(render_bodies(&world));
    lines.extend(render_joints(&world));
    let actuator_names: Vec<String> = (0..world.model().nactuator())
        .map(|id| {
            world
                .model()
                .actuator_name(id)
                .unwrap_or_else(|| format!("actuator_{id}"))
        })
        .collect();
    lines.push(if actuator_names.is_empty() {
        "Actuators (0): none".to_owned()
    } else {
        format!(
            "Actuators ({}): {}",
            actuator_names.len(),
            actuator_names.join(", ")
        )
    });

    let initial_snapshot = world.snapshot();
    let extent = world.cube_collision_extent_m();
    let inertia = world.cube_inertia_kg_m2();
    lines.push(format!(
        "Cube: mass={:.3} g extent={:.3}x{:.3}x{:.3} mm inertia_diag=({:.4e}, {:.4e}, {:.4e}) kg m^2",
        world.cube_mass_kg() * 1000.0,
        extent[0] * 1000.0,
        extent[1] * 1000.0,
        extent[2] * 1000.0,
        inertia[0][0],
        inertia[1][1],
        inertia[2][2]
    ));
    lines.extend(render_contacts(
        "Contacts (initial)",
        &initial_snapshot.contacts,
        initial_snapshot.total_contacts,
        initial_snapshot.max_penetration_m,
        initial_snapshot.max_contact_force_n,
    ));

    let expected_timestep = 1.0 / f64::from(simulation.physics_hz.max(1));
    let rate_ok = simulation.physics_hz == 500
        && simulation.control_hz == 50
        && simulation.physics_substeps == 10
        && (world.model().timestep() - expected_timestep).abs() < 1e-12;
    checks.push((
        rate_ok,
        format!(
            "500 Hz physics (2 ms) and 50 Hz control / 10 substeps (model timestep {:.6} s)",
            world.model().timestep()
        ),
    ));
    checks.push((
        audit.passes_runtime_contract(),
        "motor-free cube with free joint; passive table/floor; 26 cubelets, 6 hinges, 20 ball joints".to_owned(),
    ));
    let cube_mass = world.cube_mass_kg();
    checks.push((
        (cube_mass - official_cube::MASS_KG).abs() <= 0.0005,
        format!(
            "cube mass {:.3} g vs official {:.1} g",
            cube_mass * 1000.0,
            official_cube::MASS_KG * 1000.0
        ),
    ));
    checks.push((
        extent
            .iter()
            .all(|value| (value - official_cube::EDGE_M).abs() <= 0.0002),
        format!(
            "cube edge {:.3} x {:.3} x {:.3} mm vs official {:.1} mm",
            extent[0] * 1000.0,
            extent[1] * 1000.0,
            extent[2] * 1000.0,
            official_cube::EDGE_M * 1000.0
        ),
    ));
    let inertia_ok = (0..3).all(|i| {
        (inertia[i][i] - official_cube::INERTIA_KG_M2).abs() <= 1.0e-6
    }) && (0..3)
        .all(|i| (0..3).all(|j| i == j || inertia[i][j].abs() <= 1.0e-9));
    checks.push((
        inertia_ok,
        format!(
            "whole-cube inertia diag ({:.6e}, {:.6e}, {:.6e}) vs official {:.4e} kg m^2",
            inertia[0][0],
            inertia[1][1],
            inertia[2][2],
            official_cube::INERTIA_KG_M2
        ),
    ));
    checks.push((
        world.model().npair() == 1054 && audit.cube_excludes == 12,
        format!(
            "official cube contact model: {} pairs (expected 1054), {} cube excludes (expected 12), {} total scene excludes",
            world.model().npair(),
            audit.cube_excludes,
            world.model().nexclude()
        ),
    ));

    let robot_topology = world.robot_topology();
    if let Some(topology) = &robot_topology {
        lines.push(format!(
            "Robot: {} arms ({} DoF each), {} hands ({} DoF each, {} digits), {}-DoF neck, {} cameras",
            topology.arms,
            topology
                .arm_dofs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("/"),
            topology.hands,
            topology
                .hand_dofs
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("/"),
            topology
                .digits_per_hand
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("/"),
            topology.neck_dofs,
            topology.cameras.len()
        ));
        for camera in &topology.cameras {
            lines.push(format!(
                "  camera {} (id {}): body={} fovy={:.2} deg hfov={:.2} deg pos=({:.4}, {:.4}, {:.4}) m",
                camera.name,
                camera.id,
                camera.body,
                camera.fovy_deg,
                camera.horizontal_fov_deg,
                camera.position_m[0],
                camera.position_m[1],
                camera.position_m[2]
            ));
        }
        lines.push(format!(
            "  eye baseline: {:.3} mm",
            topology.camera_baseline_m * 1000.0
        ));
        checks.push((
            topology.arms == 2
                && topology.hand_dofs.len() == 2
                && topology.hands == 2,
            format!(
                "robot morphology: {} arms, {} hands, 5 digits per hand, 2-DoF neck",
                topology.arms, topology.hands
            ),
        ));
        checks.push((
            topology.passes_m2_contract(),
            "exactly two 7-DoF arms, two five-finger hands, and two eye cameras (65 mm baseline, 65-75 deg horizontal FOV)"
                .to_owned(),
        ));
        match verify_workspace_reachability(&world) {
            Ok(solutions) => {
                lines.push(format!(
                    "IK reachability: {} cube-workspace poses reached by both hands within joint limits and collision clearances",
                    solutions.len()
                ));
                checks.push((
                    true,
                    format!(
                        "IK reachability: {} cube-workspace poses reached for both hands",
                        solutions.len()
                    ),
                ));
            }
            Err(error) => {
                lines.push(format!("IK reachability: FAIL ({error})"));
                checks
                    .push((false, format!("IK reachability failed: {error}")));
            }
        }
    }

    let wall_start = Instant::now();
    let (final_snapshot, stability_description) = if robot_topology.is_some() {
        let report = world.run_robot_stability_check(
            duration_s,
            simulation.physics_substeps as usize,
        );
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        lines.extend(render_robot_stability(&report, wall_ms));
        let ok = report.passes_documented_limits();
        (
            world.snapshot(),
            (
                ok,
                "robot home pose, no NaN/collapse, bounded joint drift, zero robot contacts, resting cube stability"
                    .to_owned(),
            ),
        )
    } else {
        let stability = world.run_stability_check(duration_s);
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        lines.extend(render_stability(&stability, wall_ms));
        let ok = stability.passes_documented_limits();
        (
            stability.final_snapshot,
            (
                ok,
                "rest stability, no spontaneous turns, no NaN, bounded drift/penetration"
                    .to_owned(),
            ),
        )
    };
    checks.push((stability_description.0, stability_description.1));

    let final_snapshot = &final_snapshot;
    lines.extend(render_contacts(
        "Contacts (final)",
        &final_snapshot.contacts,
        final_snapshot.total_contacts,
        final_snapshot.max_penetration_m,
        final_snapshot.max_contact_force_n,
    ));
    lines.push(format!(
        "Final cube state: position={:?} m quat(wxyz)={:?} linear_vel={:?} m/s angular_vel={:?} rad/s",
        final_snapshot.cube.position_m,
        final_snapshot.cube.orientation_quat,
        final_snapshot.cube.linear_velocity_m_s,
        final_snapshot.cube.angular_velocity_rad_s
    ));
    let hinge_text: Vec<String> = final_snapshot
        .cube
        .hinge_angles
        .iter()
        .map(|hinge| {
            format!("{}={:.3}deg", hinge.name, hinge.angle_rad.to_degrees())
        })
        .collect();
    lines.push(format!("Final hinge angles: {}", hinge_text.join(" ")));

    lines.push(String::new());
    lines.push("Checks:".to_owned());
    let mut passed = true;
    for (ok, description) in &checks {
        passed &= *ok;
        lines.push(format!(
            "  [{}] {description}",
            if *ok { "ok" } else { "fail" }
        ));
    }
    lines.push(format!("Result: {}", if passed { "PASS" } else { "FAIL" }));

    Ok(SimCheckReport { lines, passed })
}

fn integrator_name(value: i32) -> &'static str {
    if value == simbot_sim::ffi::INTEGRATOR_DISCRETE {
        "discrete"
    } else {
        "other"
    }
}

fn cone_name(value: i32) -> &'static str {
    if value == simbot_sim::ffi::CONE_ELLIPTIC {
        "elliptic"
    } else {
        "other"
    }
}

fn render_bodies(world: &World) -> Vec<String> {
    let model = world.model();
    let mut lines = Vec::with_capacity(model.nbody() + 1);
    lines.push(format!("Bodies ({}):", model.nbody()));
    for body in 0..model.nbody() {
        let name = model
            .body_name(body)
            .unwrap_or_else(|| format!("body_{body}"));
        let parent = model
            .body_parent(body)
            .and_then(|id| model.body_name(id))
            .unwrap_or_else(|| "-".to_owned());
        let mass_g = model.body_mass(body).unwrap_or(0.0) * 1000.0;
        let joints = model.body_jntnum(body).unwrap_or(0);
        let geoms = model.body_geomnum(body).unwrap_or(0);
        lines.push(format!(
            "  {body:>3}: {name} parent={parent} mass={mass_g:.3} g joints={joints} geoms={geoms}"
        ));
    }
    lines
}

fn render_joints(world: &World) -> Vec<String> {
    let model = world.model();
    let mut lines = Vec::with_capacity(model.njnt() + 1);
    lines.push(format!("Joints ({}):", model.njnt()));
    for joint in 0..model.njnt() {
        let name = model
            .joint_name(joint)
            .unwrap_or_else(|| format!("joint_{joint}"));
        let kind = match model.joint_type(joint) {
            Some(simbot_sim::ffi::JOINT_FREE) => "free",
            Some(simbot_sim::ffi::JOINT_BALL) => "ball",
            Some(simbot_sim::ffi::JOINT_SLIDE) => "slide",
            Some(simbot_sim::ffi::JOINT_HINGE) => "hinge",
            Some(_) => "other",
            None => "unknown",
        };
        let body = model
            .joint_bodyid(joint)
            .and_then(|id| model.body_name(id))
            .unwrap_or_else(|| "-".to_owned());
        lines.push(format!("  {joint:>3}: {name} type={kind} body={body}"));
    }
    lines
}

fn render_contacts(
    title: &str,
    contacts: &[ContactSummary],
    total: usize,
    max_penetration_m: f64,
    max_force_n: f64,
) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!(
        "{title}: total={total} active={} max_penetration={:.6} mm max_force={:.3} N",
        contacts.len(),
        max_penetration_m * 1000.0,
        max_force_n
    ));
    let mut groups: BTreeMap<(String, String), (usize, f64)> = BTreeMap::new();
    for contact in contacts {
        let first = contact
            .body1
            .clone()
            .unwrap_or_else(|| "<unknown>".to_owned());
        let second = contact
            .body2
            .clone()
            .unwrap_or_else(|| "<unknown>".to_owned());
        let pair = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
        let entry = groups.entry(pair).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 = entry.1.max(contact.total_force_n);
    }
    let mut groups: Vec<((String, String), (usize, f64))> =
        groups.into_iter().collect();
    groups.sort_by(|left, right| {
        let left_support = left.0.0 == "table"
            || left.0.1 == "table"
            || left.0.0 == "floor"
            || left.0.1 == "floor";
        let right_support = right.0.0 == "table"
            || right.0.1 == "table"
            || right.0.0 == "floor"
            || right.0.1 == "floor";
        right_support
            .cmp(&left_support)
            .then_with(|| {
                right
                    .1
                    .1
                    .partial_cmp(&left.1.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| left.0.cmp(&right.0))
    });
    const MAX_GROUPS: usize = 8;
    let shown = groups.len().min(MAX_GROUPS);
    for ((first, second), (count, max_force)) in groups.iter().take(shown) {
        lines.push(format!(
            "  {first} <-> {second}: {count} contacts, max force {max_force:.3} N"
        ));
    }
    if groups.len() > shown {
        lines.push(format!(
            "  ... {} more contact groups",
            groups.len() - shown
        ));
    }
    lines
}

fn render_robot_stability(
    report: &RobotStabilityReport,
    wall_ms: f64,
) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!(
        "Robot simulation ({} steps @ 500 Hz, {:.3} s simulated, {} control ticks @ 50 Hz, {:.1} ms wall):",
        report.steps, report.duration_s, report.control_ticks, wall_ms
    ));
    lines.push(format!(
        "  max robot joint drift: {:.4} deg ({:.4} rad; limit {:.3} deg)",
        report.max_joint_drift_rad.to_degrees(),
        report.max_joint_drift_rad,
        robot_limits::HOME_JOINT_DRIFT_RAD.to_degrees()
    ));
    lines.push(format!(
        "  final robot joint drift: {:.4} deg",
        report.final_joint_drift_rad.to_degrees()
    ));
    lines.push(format!(
        "  max robot joint speed: {:.3} rad/s",
        report.max_joint_velocity_rad_s
    ));
    lines.push(format!(
        "  max joint limit violation: {:.6} rad (tolerance {:.6} rad)",
        report.max_joint_limit_violation_rad,
        robot_limits::JOINT_LIMIT_TOLERANCE_RAD
    ));
    lines.push(format!(
        "  robot contacts: max {} simultaneous (steps with contacts: {})",
        report.max_robot_contacts, report.robot_contact_steps
    ));
    lines.push(format!(
        "  max penetration: {:.6} mm (limit {:.3} mm)",
        report.max_penetration_m * 1000.0,
        stability_limits::PENETRATION_M * 1000.0
    ));
    lines.push(format!(
        "  max contact force: {:.3} N (limit {:.1} N)",
        report.max_contact_force_n,
        robot_limits::MAX_HOME_CONTACT_FORCE_N
    ));
    lines.push(format!(
        "  cube position drift: {:.6} mm (limit {:.3} mm)",
        report.position_drift_m * 1000.0,
        stability_limits::POSITION_DRIFT_M * 1000.0
    ));
    lines.push(format!(
        "  cube orientation drift: {:.4} deg (limit {:.3} deg)",
        report.orientation_drift_deg,
        stability_limits::ORIENTATION_DRIFT_DEG
    ));
    lines.push(format!(
        "  max cubelet rotation: {:.4} deg (limit {:.3} deg)",
        report.max_cubelet_rotation_deg,
        stability_limits::CUBELET_ROTATION_DEG
    ));
    lines.push(format!(
        "  max center hinge angle: {:.4} deg (limit {:.3} deg)",
        report.max_hinge_angle_rad.to_degrees(),
        stability_limits::HINGE_ANGLE_RAD.to_degrees()
    ));
    lines.push(format!(
        "  all values finite: {}",
        if report.all_finite { "yes" } else { "no" }
    ));
    lines
}

fn render_stability(report: &StabilityReport, wall_ms: f64) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!(
        "Simulation ({} steps @ 500 Hz, {:.3} s simulated, {:.1} ms wall):",
        report.steps, report.duration_s, wall_ms
    ));
    lines.push(format!(
        "  max contacts: {} (active {}, active at end {})",
        report.max_total_contacts,
        report.max_active_contacts,
        report.final_snapshot.active_contacts
    ));
    lines.push(format!(
        "  max penetration: {:.6} mm (limit {:.3} mm)",
        report.max_penetration_m * 1000.0,
        stability_limits::PENETRATION_M * 1000.0
    ));
    lines.push(format!(
        "  max contact force: {:.3} N",
        report.max_contact_force_n
    ));
    lines.push(format!(
        "  cube position drift: {:.6} mm (limit {:.3} mm)",
        report.position_drift_m * 1000.0,
        stability_limits::POSITION_DRIFT_M * 1000.0
    ));
    lines.push(format!(
        "  cube orientation drift: {:.4} deg (limit {:.3} deg)",
        report.orientation_drift_deg,
        stability_limits::ORIENTATION_DRIFT_DEG
    ));
    lines.push(format!(
        "  max cubelet rotation: {:.4} deg (limit {:.3} deg)",
        report.max_cubelet_rotation_deg,
        stability_limits::CUBELET_ROTATION_DEG
    ));
    lines.push(format!(
        "  max center hinge angle: {:.4} deg (limit {:.3} deg)",
        report.max_hinge_angle_rad.to_degrees(),
        stability_limits::HINGE_ANGLE_RAD.to_degrees()
    ));
    lines.push(format!(
        "  all values finite: {}",
        if report.all_finite { "yes" } else { "no" }
    ));
    lines
}
