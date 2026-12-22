use std::path::{Path, PathBuf};

use simbot_sim::{
    World,
    oracle::{Face, StickerColor, extract_facelets},
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn pusher_fixture() -> PathBuf {
    workspace_root().join("crates/simbot-sim/tests/fixtures/pusher_scene.xml")
}

fn hinge_angle(world: &World, name: &str) -> f64 {
    world
        .hinge_angles_rad()
        .into_iter()
        .find(|hinge| hinge.name == name)
        .unwrap_or_else(|| panic!("missing hinge {name}"))
        .angle_rad
}

fn cube_core_rotation_rad(world: &World) -> f64 {
    let quat = world.snapshot().cube.orientation_quat;
    2.0 * quat[0].abs().clamp(-1.0, 1.0).acos()
}

fn expected_u_ccw_turn() -> [[[char; 3]; 3]; 6] {
    // +90 degree turn of the +Z (U) layer as seen from +Z (counter-clockwise),
    // with each face viewed from outside the cube.
    [
        [['W', 'W', 'W'], ['W', 'W', 'W'], ['W', 'W', 'W']], // U
        [['G', 'G', 'G'], ['R', 'R', 'R'], ['R', 'R', 'R']], // R
        [['O', 'O', 'O'], ['G', 'G', 'G'], ['G', 'G', 'G']], // F
        [['Y', 'Y', 'Y'], ['Y', 'Y', 'Y'], ['Y', 'Y', 'Y']], // D
        [['B', 'B', 'B'], ['O', 'O', 'O'], ['O', 'O', 'O']], // L
        [['R', 'R', 'R'], ['B', 'B', 'B'], ['B', 'B', 'B']], // B
    ]
}

#[test]
fn contact_pusher_turns_top_face_and_detent_captures_near_90_degrees() {
    let mut world =
        World::load_scene(pusher_fixture(), 1).expect("load pusher fixture");

    // The test fixture has only test-only holder/turner actuators; the cube
    // itself remains motor-free with its free joint.
    let audit = world.audit_runtime_scene();
    assert_eq!(audit.cube_actuators, 0);
    assert!(audit.cube_is_motor_free());
    assert!(audit.free_joint_present);
    assert_eq!(audit.cubelets, 26);
    assert_eq!(audit.center_hinges, 6);
    assert_eq!(audit.ball_joints, 20);
    assert_eq!(audit.actuators, 3);
    assert_eq!(audit.non_cube_jointed_bodies, 3);
    assert!(!audit.passes_runtime_contract());

    // Close the test-only rubber fingers against the top layer and settle.
    world.set_actuator("turner_position", 0.0).expect("turner");
    world
        .set_actuator("finger_px_grip", -4.0)
        .expect("finger px");
    world
        .set_actuator("finger_nx_grip", -4.0)
        .expect("finger nx");
    world.step_n(250);

    let start = world.snapshot();
    assert!(start.finite);
    assert!(
        world.max_cubelet_rotation_rad().to_degrees() < 1.0,
        "cube moved before the turn command"
    );
    assert!(start.max_penetration_m < 0.001);
    assert!(start.max_contact_force_n < 10.0);
    let start_facelets = extract_facelets(&world).expect("start oracle");
    assert!(start_facelets.is_solved());

    // Drive the rotary turner slowly to 92 degrees while maintaining grip.
    let target = 1.60;
    let ramp_steps = 1000;
    let mut all_finite = true;
    for step in 0..ramp_steps {
        let angle = target * (step as f64 + 1.0) / ramp_steps as f64;
        world
            .set_actuator("turner_position", angle)
            .expect("turner");
        world.step();
        all_finite &= world.state_is_finite();
    }
    assert!(all_finite, "physics became non-finite during contact turn");

    let after_sweep_pz = hinge_angle(&world, "pZ");
    let after_sweep_core = cube_core_rotation_rad(&world);
    assert!(
        after_sweep_pz > 1.4,
        "contact turn did not move top layer sufficiently: {after_sweep_pz} rad"
    );
    assert!(
        after_sweep_core < 0.05,
        "cube core rotated instead of turning the layer: {after_sweep_core} rad"
    );

    // Release the top layer and let the internal detent settle.
    world.set_actuator("finger_px_grip", 1.0).expect("open px");
    world.set_actuator("finger_nx_grip", 1.0).expect("open nx");
    world.step_n(500);

    let final_snapshot = world.snapshot();
    let pz_final = hinge_angle(&world, "pZ");
    let cubelet_rotation_rad = world.max_cubelet_rotation_rad();
    let core_rotation = cube_core_rotation_rad(&world);
    println!(
        "contact turn: pZ={:.3}deg cubelet={:.3}deg core={:.3}deg max_pen={:.6}mm max_force={:.3}N",
        pz_final.to_degrees(),
        cubelet_rotation_rad.to_degrees(),
        core_rotation.to_degrees(),
        final_snapshot.max_penetration_m * 1000.0,
        final_snapshot.max_contact_force_n
    );

    assert!(final_snapshot.finite);
    assert!(
        (pz_final - std::f64::consts::FRAC_PI_2).abs() < 0.05,
        "pZ did not capture near 90 degrees: {:.3} deg",
        pz_final.to_degrees()
    );
    assert!(
        (cubelet_rotation_rad - std::f64::consts::FRAC_PI_2).abs() < 0.05,
        "top layer did not settle near 90 degrees: {:.3} deg",
        cubelet_rotation_rad.to_degrees()
    );
    for hinge in world.hinge_angles_rad() {
        if hinge.name != "pZ" {
            assert!(
                hinge.angle_rad.abs() < 0.05,
                "unexpected hinge motion on {}: {:.3} deg",
                hinge.name,
                hinge.angle_rad.to_degrees()
            );
        }
    }
    assert!(
        core_rotation.to_degrees() < 3.0,
        "cube core rotated too far: {:.3} deg",
        core_rotation.to_degrees()
    );
    let drift = ((start.cube.position_m[0]
        - final_snapshot.cube.position_m[0])
        .powi(2)
        + (start.cube.position_m[1] - final_snapshot.cube.position_m[1])
            .powi(2)
        + (start.cube.position_m[2] - final_snapshot.cube.position_m[2])
            .powi(2))
    .sqrt();
    assert!(
        drift < 0.001,
        "cube core translated during the layer turn: {drift} m"
    );
    assert!(
        final_snapshot.max_penetration_m < 0.001,
        "excessive penetration: {}",
        final_snapshot.max_penetration_m
    );
    assert!(
        final_snapshot.max_contact_force_n < 10.0,
        "excessive contact force: {}",
        final_snapshot.max_contact_force_n
    );

    let final_facelets = extract_facelets(&world).expect("final oracle");
    assert!(!final_facelets.is_solved());
    assert_eq!(
        final_facelets.to_rows(),
        expected_u_ccw_turn(),
        "facelets did not match the known 90-degree U-layer fixture"
    );
    assert_eq!(final_facelets.face(Face::U), &[StickerColor::White; 9]);
}
