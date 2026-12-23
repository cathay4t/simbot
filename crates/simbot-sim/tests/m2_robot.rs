use std::{
    fs,
    path::{Path, PathBuf},
};

use simbot_sim::{
    ArmKinematics, ArmSide, World, official_cube, robot_limits,
    stability_limits, verify_workspace_reachability, workspace_targets,
};
use tempfile::tempdir;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn robot_scene() -> PathBuf {
    workspace_root().join("assets/robots/simbot/scene.xml")
}

fn is_robot_body_name(name: &str) -> bool {
    name == "robot_base"
        || matches!(name, "neck_pan" | "neck_tilt" | "head")
        || name.starts_with("left_")
        || name.starts_with("right_")
}

fn copy_dir_recursive(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create destination");
    for entry in fs::read_dir(source).expect("read directory") {
        let entry = entry.expect("directory entry");
        let target = destination.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir_recursive(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("copy file");
        }
    }
}

#[test]
fn robot_scene_matches_m2_topology_and_no_cheat_contract() {
    let world = World::load_scene(robot_scene(), 1).expect("load robot scene");
    let audit = world.audit_runtime_scene();
    assert!(
        audit.passes_runtime_contract(),
        "robot scene failed no-cheat audit: {audit:?}"
    );
    assert_eq!(audit.cube_actuators, 0);
    assert_eq!(audit.environment_actuators, 0);
    assert_eq!(audit.non_cube_jointed_bodies, 0);
    assert_eq!(audit.cube_excludes, 12);
    assert_eq!(audit.table_bodies, vec!["floor", "table"]);
    assert_eq!(audit.robot_actuators, 48);
    assert_eq!(audit.actuators, audit.robot_actuators);
    assert!(audit.environment_is_passive());
    assert!(audit.actuators_are_robot_only());

    let topology = world.robot_topology().expect("robot topology");
    assert!(
        topology.passes_m2_contract(),
        "robot topology failed M2 contract: {topology:?}"
    );
    assert_eq!(topology.arms, 2);
    assert_eq!(topology.arm_dofs, vec![7, 7]);
    assert_eq!(topology.hands, 2);
    assert_eq!(topology.hand_dofs, vec![16, 16]);
    assert_eq!(topology.digits_per_hand, vec![5, 5]);
    assert_eq!(topology.neck_dofs, 2);
    assert_eq!(topology.cameras.len(), 2);
    let camera_names: Vec<&str> = topology
        .cameras
        .iter()
        .map(|camera| camera.name.as_str())
        .collect();
    assert!(camera_names.contains(&"eye_left"));
    assert!(camera_names.contains(&"eye_right"));
    assert!(
        (topology.camera_baseline_m - 0.065).abs() < 0.001,
        "baseline {} m",
        topology.camera_baseline_m
    );
    for camera in &topology.cameras {
        assert_eq!(camera.body, "head");
        assert!(
            (65.0..=75.0).contains(&camera.horizontal_fov_deg),
            "{} horizontal FOV {}",
            camera.name,
            camera.horizontal_fov_deg
        );
    }

    // Five digits per hand: four 3-joint fingers and a 4-joint opposable thumb,
    // each with a high-friction condim=4 fingertip pad.
    let model = world.model();
    for side in ["left", "right"] {
        for finger in ["index", "middle", "ring", "pinky"] {
            for joint in ["mcp", "pip", "dip"] {
                let name = format!("{side}_{finger}_{joint}");
                assert!(
                    model.find_joint(&name).is_some(),
                    "missing finger joint {name}"
                );
            }
            let pad_name = format!("{side}_{finger}_pad");
            let pad = model.find_geom(&pad_name).expect("finger pad");
            let friction = model.geom_friction(pad).expect("pad friction");
            assert!(friction[0] >= 0.90, "{pad_name} friction {friction:?}");
            assert_eq!(model.geom_condim(pad), Some(4));
        }
        for joint in
            ["thumb_opposition", "thumb_flexion", "thumb_mcp", "thumb_ip"]
        {
            let name = format!("{side}_{joint}");
            assert!(
                model.find_joint(&name).is_some(),
                "missing thumb joint {name}"
            );
        }
        let thumb_pad = model
            .find_geom(&format!("{side}_thumb_pad"))
            .expect("thumb pad");
        let friction =
            model.geom_friction(thumb_pad).expect("thumb pad friction");
        assert!(friction[0] >= 0.90);
        assert_eq!(model.geom_condim(thumb_pad), Some(4));
    }

    // Every robot joint is range-limited, and every robot actuator has a
    // bounded realistic torque range.
    for joint in world.robot_joint_ids() {
        assert_eq!(model.joint_limited(joint), Some(true));
        let [min, max] = model.joint_range(joint).expect("joint range");
        assert!(min.is_finite() && max.is_finite() && min < max);
    }
    for actuator in 0..model.nactuator() {
        assert_eq!(
            model.actuator_biastype(actuator),
            Some(simbot_sim::ffi::BIAS_AFFINE)
        );
        let [min, max] =
            model.actuator_force_range(actuator).expect("force range");
        assert!(
            min.is_finite() && max.is_finite() && min < 0.0 && max > 0.0,
            "actuator {actuator} force range [{min}, {max}]"
        );
        assert!(max <= 60.0);
    }

    // Collision groups: robot collides with cube (bit 1) and robot/table
    // (bit 2); the passive table/cube keep the M1 bitmask.
    let torso = model.find_geom("robot_torso").expect("torso geom");
    assert_eq!(model.geom_contype(torso), Some(2));
    assert_eq!(model.geom_conaffinity(torso), Some(3));
    let table = model.find_geom("table_mat").expect("table mat");
    assert_eq!(model.geom_contype(table), Some(1));
    assert_eq!(model.geom_conaffinity(table), Some(1));
    assert!(model.find_keyframe("home").is_some());

    // The cube remains the official motor-free calibrated asset, placed on the
    // mat 0.31 m in front of the torso by the home keyframe.
    let snapshot = world.snapshot();
    assert!(
        (snapshot.cube.position_m[1] - (-0.12)).abs() < 1e-4,
        "cube y={}",
        snapshot.cube.position_m[1]
    );
    assert!((snapshot.cube.position_m[2] - 0.0285).abs() < 1e-4);
    assert_eq!(world.cubelet_body_ids().len(), 26);
    assert_eq!(world.center_hinge_joint_ids().len(), 6);
    assert_eq!(world.ball_joint_ids().len(), 20);
}

#[test]
fn robot_geometry_uses_only_smooth_shapes() {
    let world = World::load_scene(robot_scene(), 1).expect("load robot scene");
    let model = world.model();
    let root = model.find_body("robot_base").expect("robot_base");
    let mut checked = 0usize;
    for geom in 0..model.ngeom() {
        let Some(body) = model.geom_bodyid(geom) else {
            continue;
        };
        let mut current = Some(body);
        let mut is_robot = false;
        while let Some(id) = current {
            if id == root {
                is_robot = true;
                break;
            }
            if id == 0 {
                break;
            }
            current = model.body_parent(id);
        }
        if !is_robot {
            continue;
        }
        checked += 1;
        let name = model
            .geom_name(geom)
            .unwrap_or_else(|| format!("geom {geom}"));
        assert!(
            matches!(
                model.geom_type(geom),
                Some(
                    simbot_sim::ffi::GEOM_SPHERE
                        | simbot_sim::ffi::GEOM_CAPSULE
                        | simbot_sim::ffi::GEOM_ELLIPSOID
                )
            ),
            "robot geom `{name}` uses a non-smooth primitive; use capsules, \
             ellipsoids, or spheres"
        );
    }
    assert!(checked >= 50, "expected robot geoms, checked {checked}");
}

#[test]
fn runtime_scene_rejects_environment_joint_and_actuator() {
    let directory = tempdir().expect("tempdir");
    let assets = directory.path().join("assets");
    copy_dir_recursive(&workspace_root().join("assets"), &assets);
    let scene_path = assets.join("robots/simbot/scene.xml");
    let mut scene = fs::read_to_string(&scene_path).expect("read scene");
    scene = scene.replace(
        "</worldbody>",
        "  <body name=\"forbidden_fixture\" pos=\"0 0 0.2\">\n\
         \x20     <joint name=\"forbidden_fixture_joint\" type=\"hinge\" axis=\"0 0 1\"/>\n\
         \x20     <geom type=\"sphere\" size=\"0.01\"/>\n\
         \x20   </body>\n  </worldbody>",
    );
    scene = scene.replace(
        "</mujoco>",
        "  <actuator>\n\
         \x20   <motor name=\"forbidden_fixture_motor\" joint=\"forbidden_fixture_joint\"/>\n\
         \x20 </actuator>\n</mujoco>",
    );
    fs::write(&scene_path, scene).expect("write modified scene");

    let world = World::load_scene(&scene_path, 1).expect("load modified scene");
    let audit = world.audit_runtime_scene();
    assert_eq!(audit.non_cube_jointed_bodies, 1);
    assert_eq!(audit.environment_actuators, 1);
    assert_eq!(audit.robot_actuators, 48);
    assert!(
        audit
            .table_bodies
            .iter()
            .any(|name| name == "forbidden_fixture"),
        "environment body not reported: {audit:?}"
    );
    assert!(!audit.environment_is_passive());
    assert!(!audit.passes_runtime_contract());
}

#[test]
fn home_pose_keeps_hands_head_and_torso_clear() {
    let world = World::load_scene(robot_scene(), 1).expect("load robot scene");
    let snapshot = world.snapshot();
    for contact in &snapshot.contacts {
        for body in [&contact.body1, &contact.body2].into_iter().flatten() {
            assert!(
                !is_robot_body_name(body),
                "unexpected robot contact at home: {contact:?}"
            );
        }
    }

    let kinematics =
        ArmKinematics::from_model(world.model()).expect("kinematics");
    let mut palms = Vec::new();
    for side in ArmSide::ALL {
        let home = kinematics.home_pose(side);
        let fk = kinematics.forward(side, &home);
        let sign = side.x_sign();
        let expected = [sign * 0.23, -0.12, 0.22];
        for axis in 0..3 {
            assert!(
                (fk.palm_position_m[axis] - expected[axis]).abs() < 0.002,
                "{side:?} home palm {:?} != {expected:?}",
                fk.palm_position_m
            );
        }
        // Model-derived FK must agree with MuJoCo's compiled transforms.
        let bodies = [
            format!("{}_arm_shoulder_yaw", side.as_str()),
            format!("{}_arm_shoulder_pitch", side.as_str()),
            format!("{}_arm_shoulder_roll", side.as_str()),
            format!("{}_arm_elbow", side.as_str()),
            format!("{}_arm_forearm_roll", side.as_str()),
            format!("{}_arm_wrist_pitch", side.as_str()),
            format!("{}_arm_wrist_roll", side.as_str()),
        ];
        for (index, body_name) in bodies.iter().enumerate() {
            let body = world.model().find_body(body_name).expect("arm body");
            let actual = world
                .data()
                .body_position(world.model(), body)
                .expect("body position");
            for axis in 0..3 {
                assert!(
                    (actual[axis] - fk.joint_positions_m[index][axis]).abs()
                        < 1.0e-9,
                    "{body_name} FK mismatch on axis {axis}: {actual:?} vs {:?}",
                    fk.joint_positions_m[index]
                );
            }
        }
        assert!(
            kinematics.torso_clearance(side, &home) > 0.02,
            "{side:?} torso clearance {}",
            kinematics.torso_clearance(side, &home)
        );
        palms.push(fk.palm_position_m);
    }
    assert!(
        kinematics.arm_to_arm_clearance(
            &kinematics.home_pose(ArmSide::Left),
            &kinematics.home_pose(ArmSide::Right),
        ) > 0.30
    );

    let head = world.model().find_body("head").expect("head");
    let head_position = world
        .data()
        .body_position(world.model(), head)
        .expect("head position");
    for camera in ["eye_left", "eye_right"] {
        let camera_id = world.model().find_camera(camera).expect("camera");
        let eye = world
            .data()
            .camera_position(world.model(), camera_id)
            .expect("camera position");
        for palm in &palms {
            let dx = eye[0] - palm[0];
            let dy = eye[1] - palm[1];
            let dz = eye[2] - palm[2];
            assert!(
                (dx * dx + dy * dy + dz * dz).sqrt() > 0.20,
                "camera {camera} too close to home palm {palm:?}"
            );
        }
    }
    for palm in &palms {
        let dx = head_position[0] - palm[0];
        let dy = head_position[1] - palm[1];
        let dz = head_position[2] - palm[2];
        assert!((dx * dx + dy * dy + dz * dz).sqrt() > 0.20);
    }
}

#[test]
fn both_hands_reach_cube_workspace_without_limit_or_torso_collisions() {
    let world = World::load_scene(robot_scene(), 1).expect("load robot scene");
    let kinematics =
        ArmKinematics::from_model(world.model()).expect("kinematics");

    let mut targets_by_side = Vec::new();
    for side in ArmSide::ALL {
        let targets = workspace_targets(side);
        assert!(targets.len() >= 4);
        for target in &targets {
            let distance = {
                let d = [
                    target.position_m[0] - simbot_sim::ik::CUBE_CENTER_M[0],
                    target.position_m[1] - simbot_sim::ik::CUBE_CENTER_M[1],
                    target.position_m[2] - simbot_sim::ik::CUBE_CENTER_M[2],
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            };
            assert!(
                distance < 0.13,
                "{} target {} is not around the cube ({distance} m)",
                side.as_str(),
                target.name
            );
        }
        targets_by_side.push(targets.clone());

        let limits = kinematics.joint_limits(side);
        let home_other = kinematics.home_pose(match side {
            ArmSide::Left => ArmSide::Right,
            ArmSide::Right => ArmSide::Left,
        });
        for target in &targets {
            let solution =
                kinematics.solve_ik(side, target, None).unwrap_or_else(
                    |error| panic!("{side:?} {}: {error}", target.name),
                );
            assert!(solution.position_error_m < 0.002);
            assert!(solution.orientation_error_rad < 0.02);
            for (index, joint) in
                solution.joint_positions_rad.iter().enumerate()
            {
                let [min, max] = limits[index];
                assert!(
                    *joint >= min - 1.0e-9 && *joint <= max + 1.0e-9,
                    "{side:?} {} joint {index} = {joint} outside [{min}, {max}]",
                    target.name
                );
            }
            let torso_clearance =
                kinematics.torso_clearance(side, &solution.joint_positions_rad);
            assert!(
                torso_clearance > 0.02,
                "{side:?} {} torso clearance {torso_clearance}",
                target.name
            );
            let (left_q, right_q) = match side {
                ArmSide::Left => (solution.joint_positions_rad, home_other),
                ArmSide::Right => (home_other, solution.joint_positions_rad),
            };
            let arm_clearance =
                kinematics.arm_to_arm_clearance(&left_q, &right_q);
            assert!(
                arm_clearance > 0.05,
                "{side:?} {} arm clearance {arm_clearance}",
                target.name
            );
        }
    }

    let solutions =
        verify_workspace_reachability(&world).expect("workspace reachability");
    assert_eq!(
        solutions.len(),
        targets_by_side.iter().map(Vec::len).sum::<usize>()
    );
}

#[test]
fn robot_home_pose_is_stable_for_60s_at_500hz() {
    let mut world =
        World::load_scene(robot_scene(), 1).expect("load robot scene");
    let report = world.run_robot_stability_check(60.0, 10);
    println!(
        "60s robot stability: steps={} ticks={} wall={:.1}ms joint_drift={:.4}deg max_vel={:.3}rad/s robot_contacts={} cube_pos={:.6}mm cube_orient={:.4}deg max_pen={:.6}mm max_force={:.3}N",
        report.steps,
        report.control_ticks,
        report.wall_time_ms,
        report.max_joint_drift_rad.to_degrees(),
        report.max_joint_velocity_rad_s,
        report.max_robot_contacts,
        report.position_drift_m * 1000.0,
        report.orientation_drift_deg,
        report.max_penetration_m * 1000.0,
        report.max_contact_force_n
    );

    assert_eq!(report.steps, 30_000);
    assert_eq!(report.control_ticks, 3_000);
    assert!((report.duration_s - 60.0).abs() < 1e-9);
    assert!(report.all_finite);
    assert_eq!(report.robot_contact_steps, 0);
    assert_eq!(report.max_robot_contacts, 0);
    assert!(
        report.passes_documented_limits(),
        "robot stability failed documented limits: {report:?}"
    );
    assert!(report.max_joint_drift_rad <= robot_limits::HOME_JOINT_DRIFT_RAD);
    assert!(
        report.max_joint_limit_violation_rad
            <= robot_limits::JOINT_LIMIT_TOLERANCE_RAD
    );
    assert!(report.position_drift_m <= stability_limits::POSITION_DRIFT_M);
    assert!(
        report.orientation_drift_deg <= stability_limits::ORIENTATION_DRIFT_DEG
    );
    assert!(report.max_penetration_m <= stability_limits::PENETRATION_M);
    assert!((world.cube_mass_kg() - official_cube::MASS_KG).abs() < 0.0005);
}
