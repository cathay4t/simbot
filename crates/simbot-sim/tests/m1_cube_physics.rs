use std::{
    fs,
    path::{Path, PathBuf},
};

use simbot_sim::{
    World, WorldError,
    ffi::{INTEGRATOR_DISCRETE, JOINT_FREE},
    official_cube, stability_limits,
};
use tempfile::tempdir;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn scene_path() -> PathBuf {
    workspace_root().join("assets/cube/scene.xml")
}

fn cube_path() -> PathBuf {
    workspace_root().join("assets/cube/cube_physical.xml")
}

#[test]
fn runtime_scene_is_motor_free_and_passes_no_cheat_audit() {
    let world = World::load_scene(scene_path(), 1).expect("load scene");
    let audit = world.audit_runtime_scene();

    assert!(
        audit.passes_runtime_contract(),
        "runtime scene failed no-cheat audit: {audit:?}"
    );
    assert_eq!(audit.actuators, 0);
    assert_eq!(audit.controls, 0);
    assert_eq!(audit.cube_actuators, 0);
    assert!(audit.cube_is_motor_free());
    assert!(audit.free_joint_present);
    assert_eq!(audit.cubelets, 26);
    assert_eq!(audit.center_hinges, 6);
    assert_eq!(audit.ball_joints, 20);
    assert_eq!(audit.non_cube_jointed_bodies, 0);
    assert_eq!(audit.table_bodies, vec!["floor", "table"]);
    assert!((audit.timestep_s - 0.002).abs() < 1e-12);
    assert_eq!(audit.integrator, INTEGRATOR_DISCRETE);
    assert_eq!(audit.cone, 1);

    // The cube model itself also has zero actuators and a free joint.
    let cube_only = World::load_scene(cube_path(), 1).expect("load cube");
    let cube_audit = cube_only.audit_runtime_scene();
    assert_eq!(cube_audit.actuators, 0);
    assert_eq!(cube_audit.cube_actuators, 0);
    assert!(cube_audit.free_joint_present);
    assert_eq!(cube_audit.cubelets, 26);
    assert_eq!(cube_audit.center_hinges, 6);
    assert_eq!(cube_audit.ball_joints, 20);

    // The runtime assets must not reference the motorized upstream fixture.
    let cube_xml = fs::read_to_string(cube_path()).expect("read cube xml");
    let scene_xml = fs::read_to_string(scene_path()).expect("read scene xml");
    assert!(!cube_xml.contains("<actuator"));
    assert!(!cube_xml.contains("<motor"));
    assert!(!cube_xml.contains("cube_3x3x3_upstream"));
    assert!(scene_xml.contains("<include file=\"cube_physical.xml\"/>"));
    assert!(!scene_xml.contains("cube_3x3x3_upstream"));
    assert!(!scene_xml.contains("<actuator"));
    assert!(!scene_xml.contains("<motor"));
}

#[test]
fn forbidden_cube_actuator_fails_runtime_audit() {
    // Negative control: inject a face motor into a temporary copy of the
    // runtime cube and verify the no-cheat audit rejects it.
    let directory = tempdir().expect("tempdir");
    let assets_dir = directory.path().join("assets");
    fs::create_dir_all(&assets_dir).expect("create assets");
    for entry in fs::read_dir(workspace_root().join("assets/cube/assets"))
        .expect("read cube assets")
    {
        let entry = entry.expect("asset entry");
        if entry.path().is_file() {
            fs::copy(entry.path(), assets_dir.join(entry.file_name()))
                .expect("copy cube asset");
        }
    }
    let source = fs::read_to_string(cube_path()).expect("read cube xml");
    let injected = source.replace(
        "</mujoco>",
        "  <actuator>\n    <motor name=\"forbidden_face_motor\" joint=\"pZ\" ctrlrange=\"-0.1 0.1\"/>\n  </actuator>\n</mujoco>",
    );
    let model_path = directory.path().join("cube_with_motor.xml");
    fs::write(&model_path, injected).expect("write negative-control cube");

    let world =
        World::load_scene(&model_path, 1).expect("load negative control");
    let audit = world.audit_runtime_scene();

    assert_eq!(audit.actuators, 1);
    assert_eq!(audit.cube_actuators, 1);
    assert!(!audit.cube_is_motor_free());
    assert!(
        !audit.passes_runtime_contract(),
        "audit must reject a cube actuator: {audit:?}"
    );
}

#[test]
fn upstream_motorized_cube_is_rejected_without_free_joint() {
    let upstream = workspace_root()
        .join("crates/simbot-sim/tests/fixtures/cube_3x3x3_upstream.xml");
    let error = World::load_scene(&upstream, 1)
        .expect_err("runtime loader must reject motorized upstream fixture");
    assert!(
        matches!(error, WorldError::MissingFreeJoint),
        "unexpected error: {error}"
    );
}

#[test]
fn cube_matches_official_mass_extent_inertia_and_topology() {
    let world = World::load_scene(scene_path(), 1).expect("load scene");
    let model = world.model();

    let mass = world.cube_mass_kg();
    assert!(
        (mass - official_cube::MASS_KG).abs() <= 0.0005,
        "cube mass {mass} kg differs from official 97.1 g"
    );
    assert!((mass - 0.09706).abs() < 1e-6);

    let extent = world.cube_collision_extent_m();
    for (axis, value) in extent.iter().enumerate() {
        assert!(
            (value - official_cube::EDGE_M).abs() <= 0.0002,
            "cube axis {axis} extent {value} m differs from 57 mm"
        );
    }

    let inertia = world.cube_inertia_kg_m2();
    for (axis, row) in inertia.iter().enumerate() {
        assert!(
            (row[axis] - official_cube::INERTIA_KG_M2).abs() <= 1.0e-6,
            "cube inertia diagonal {axis} = {} differs from official",
            row[axis]
        );
        for (other, value) in row.iter().enumerate() {
            if axis != other {
                assert!(
                    value.abs() <= 1.0e-9,
                    "cube inertia off-diagonal ({axis},{other}) = {value}"
                );
            }
        }
    }

    assert_eq!(world.cubelet_body_ids().len(), 26);
    assert_eq!(world.center_hinge_joint_ids().len(), 6);
    assert_eq!(world.ball_joint_ids().len(), 20);
    assert_eq!(model.joint_type(world.free_joint_id()), Some(JOINT_FREE));
    assert_eq!(model.find_joint("cube_free"), Some(world.free_joint_id()));

    let cube_geoms: usize = world
        .cube_body_ids()
        .iter()
        .filter_map(|&body| model.body_geomnum(body))
        .sum();
    assert_eq!(cube_geoms, 184);
    assert_eq!(model.npair(), 1054);
    assert_eq!(model.nexclude(), 12);

    let core_mass = model.body_mass(world.core_body_id()).expect("core mass");
    assert!((core_mass - 0.0158).abs() < 1e-9);
    for &body in world.cubelet_body_ids() {
        let name = model.body_name(body).expect("body name");
        let mass = model.body_mass(body).expect("body mass");
        let tokens = name.split('_').count();
        let expected = match tokens {
            1 => 0.00195,
            2 => 0.00305,
            3 => 0.00412,
            other => panic!("unexpected cubelet token count {other}: {name}"),
        };
        assert!(
            (mass - expected).abs() < 1e-9,
            "{name} mass {mass} != {expected}"
        );
    }
}

#[test]
fn rest_stability_60s_passes_documented_bounds() {
    let mut world = World::load_scene(scene_path(), 1).expect("load scene");
    let report = world.run_stability_check(60.0);
    println!(
        "60s stability: steps={} wall={:.1}ms pos_drift={:.6}mm orient={:.4}deg cubelet={:.4}deg hinge={:.4}deg max_pen={:.6}mm max_force={:.3}N",
        report.steps,
        report.wall_time_ms,
        report.position_drift_m * 1000.0,
        report.orientation_drift_deg,
        report.max_cubelet_rotation_deg,
        report.max_hinge_angle_rad.to_degrees(),
        report.max_penetration_m * 1000.0,
        report.max_contact_force_n
    );

    assert_eq!(report.steps, 30_000);
    assert!((report.duration_s - 60.0).abs() < 1e-9);
    assert!(report.all_finite);
    assert!(report.final_snapshot.finite);
    assert!(
        report.passes_documented_limits(),
        "stability report failed documented limits: {report:?}"
    );
    assert!(report.position_drift_m <= stability_limits::POSITION_DRIFT_M);
    assert!(
        report.orientation_drift_deg <= stability_limits::ORIENTATION_DRIFT_DEG
    );
    assert!(
        report.max_cubelet_rotation_deg
            <= stability_limits::CUBELET_ROTATION_DEG
    );
    assert!(report.max_hinge_angle_rad <= stability_limits::HINGE_ANGLE_RAD);
    assert!(report.max_penetration_m <= stability_limits::PENETRATION_M);
    assert_eq!(report.max_active_contacts, report.max_total_contacts);
    assert!(!report.final_snapshot.contacts.is_empty());
}

#[test]
fn same_seed_gives_identical_stepping() {
    let mut first = World::load_scene(scene_path(), 42).expect("first");
    let mut second = World::load_scene(scene_path(), 42).expect("second");
    let mut other = World::load_scene(scene_path(), 43).expect("other");

    first.step_n(1000);
    second.step_n(1000);
    other.step_n(1000);

    let first_snapshot = first.snapshot();
    let second_snapshot = second.snapshot();
    let other_snapshot = other.snapshot();

    assert_eq!(first_snapshot, second_snapshot);
    assert_eq!(first.sequence(), 1000);
    assert_eq!(second.sequence(), 1000);
    assert_eq!(first.seed(), 42);
    assert!(other_snapshot.finite);
    assert_ne!(first.rng().clone(), other.rng().clone());
}

#[test]
fn snapshot_contains_minimal_physical_state_without_facelets() {
    let world = World::load_scene(scene_path(), 7).expect("load scene");
    let snapshot = world.snapshot();

    assert_eq!(snapshot.sequence, 0);
    assert_eq!(snapshot.sim_time, 0.0);
    assert!(snapshot.finite);
    assert_eq!(snapshot.cube.body_id, world.core_body_id());
    assert!((snapshot.cube.position_m[2] - 0.0285).abs() < 1e-4);
    assert_eq!(snapshot.cube.hinge_angles.len(), 6);
    assert!(!snapshot.contacts.is_empty());
    assert_eq!(snapshot.total_contacts, snapshot.active_contacts);

    // StateSnapshot is a physical-only type: facelet extraction lives in the
    // separate `simbot_sim::oracle` module for tests and evaluation.
    let _ = simbot_sim::oracle::extract_facelets(&world).expect("oracle");
}
