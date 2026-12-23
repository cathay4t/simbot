use std::path::{Path, PathBuf};

use simbot_core::{
    config::ConfigBundle,
    contracts::{ArmSide, SkillGoal, SkillKind, SkillParams, SkillStatus},
    deepseek::protocol::{
        CubeOrientation, Face, StickerColor as ProtocolColor,
    },
    telemetry::TickMode,
};
use simbot_sim::{
    ControlRunOptions, ControlRuntime, DEFAULT_SCRAMBLE_MOVES,
    oracle::{StickerColor, extract_facelets},
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn robot_scene() -> PathBuf {
    workspace_root().join("assets/robots/simbot/scene.xml")
}

fn is_cube_body(name: &str) -> bool {
    name == "core"
        || name.contains("cube")
        || name.split('_').all(|token| {
            matches!(token, "pX" | "nX" | "pY" | "nY" | "pZ" | "nZ")
        })
}

#[test]
fn runtime_pick_cube_uses_pad_contact_and_lifts_for_both_hands() {
    let config = ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs");
    for (trial, side) in ArmSide::ALL.into_iter().enumerate() {
        let mut runtime =
            ControlRuntime::load(robot_scene(), 5 + trial as u64, &config)
                .expect("runtime");
        let start = runtime.snapshot().cube.position_m;
        let goal = SkillGoal {
            id: 900 + trial as u64,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side,
                lift_height_m: 0.08,
            },
            ttl_ms: 12_000,
        };

        let report = runtime
            .run_goals(
                vec![goal],
                ControlRunOptions::until_idle(TickMode::Headless, 600),
            )
            .expect("pick run");
        let final_snapshot = runtime.snapshot();

        assert!(report.passed, "{side:?}: {report:#?}");
        assert_eq!(report.completed_goals, 1);
        assert_eq!(report.failed_goals, 0);
        assert_eq!(report.rejected_goals, 0);
        assert!(report.safety_faults.is_empty());
        assert!(report.runtime_audit_passed);
        assert!(report.all_finite);
        assert_eq!(report.cube_actuators, 0);
        assert_eq!(report.environment_actuators, 0);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert_eq!(report.control_writes, report.ticks as u64);
        assert!((400..=500).contains(&report.ticks));

        assert!(
            final_snapshot.cube.position_m[2] >= start[2] + 0.07,
            "{side:?} final cube: {:?}",
            final_snapshot.cube.position_m
        );
        assert!((final_snapshot.cube.position_m[0] - start[0]).abs() < 0.01);
        assert!((final_snapshot.cube.position_m[1] - start[1]).abs() < 0.01);
        assert!(final_snapshot.cube_speed_m_s() <= 0.05);
        assert!(report.max_contact_force_n <= 5.0);
        assert!(
            report.max_contact_force_n
                <= config.control.safety.blocked_contact_force_n
        );
        assert!(
            report.max_penetration_m <= config.control.safety.max_penetration_m
        );

        let prefix = side.as_str();
        let is_active_robot = |name: &str| name.starts_with(prefix);
        assert!(
            final_snapshot.contacts.iter().all(|contact| {
                let robot1 =
                    contact.body1.as_deref().is_some_and(is_active_robot);
                let robot2 =
                    contact.body2.as_deref().is_some_and(is_active_robot);
                !(robot1 && robot2)
            }),
            "{side:?} robot self-contact remained after pick"
        );
        let hand_cube_contacts = final_snapshot
            .contacts
            .iter()
            .filter(|contact| {
                let body1 = contact.body1.as_deref();
                let body2 = contact.body2.as_deref();
                let robot_body =
                    |body: Option<&str>| body.is_some_and(is_active_robot);
                let cube_body =
                    |body: Option<&str>| body.is_some_and(is_cube_body);
                (robot_body(body1) && cube_body(body2))
                    || (robot_body(body2) && cube_body(body1))
            })
            .collect::<Vec<_>>();
        assert_eq!(
            hand_cube_contacts.len(),
            2,
            "{side:?} final contacts: {hand_cube_contacts:#?}"
        );
        assert!(
            hand_cube_contacts.iter().all(|contact| {
                [&contact.geom1, &contact.geom2]
                    .into_iter()
                    .flatten()
                    .any(|name| name.ends_with("_pad"))
            }),
            "{side:?} non-pad grasp contact: {hand_cube_contacts:#?}"
        );
        let pad_names = hand_cube_contacts
            .iter()
            .flat_map(|contact| {
                [contact.geom1.as_deref(), contact.geom2.as_deref()]
            })
            .flatten()
            .filter(|name| name.ends_with("_pad"))
            .collect::<Vec<_>>();
        assert!(pad_names.iter().any(|name| name.contains("thumb_pad")));
        assert!(pad_names.iter().any(|name| name.contains("pinky_pad")));
    }
}

#[test]
fn random_scrambles_are_legal_unsolved_and_pickable() {
    let config = ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs");
    for (trial, scramble_seed) in
        [0_u64, 1, 17, 42, 2026].into_iter().enumerate()
    {
        let mut runtime =
            ControlRuntime::load(robot_scene(), 70 + trial as u64, &config)
                .expect("runtime");
        let scramble = runtime
            .scramble_cube_for_setup(scramble_seed)
            .expect("random scramble");
        assert!(!scramble.moves().is_empty());
        assert!(scramble.moves().len() >= DEFAULT_SCRAMBLE_MOVES);
        let initial = runtime.snapshot();
        assert!(initial.finite);
        assert!((initial.cube.position_m[0]).abs() < 1.0e-4);
        assert!((initial.cube.position_m[1] + 0.12).abs() < 1.0e-4);
        let facelets =
            extract_facelets(runtime.world()).expect("scrambled oracle");
        assert!(
            !facelets.is_solved(),
            "seed {scramble_seed}: scramble was still solved"
        );
        assert_color_counts(&facelets);

        let settle = runtime
            .run(ControlRunOptions::ticks(TickMode::Headless, 10))
            .expect("settle run");
        assert!(settle.setup_qpos_writes >= 26);
        assert_eq!(settle.qpos_writes, 0);
        assert_eq!(settle.qvel_writes, 0);
        let settled = runtime.snapshot();
        assert!(
            settled.cube_speed_m_s() <= 0.05,
            "seed {scramble_seed}: cube did not settle: {settled:#?}"
        );
        let settled_facelets =
            extract_facelets(runtime.world()).expect("settled oracle");
        assert!(
            !settled_facelets.is_solved(),
            "seed {scramble_seed}: cube became solved after settling"
        );
        assert_color_counts(&settled_facelets);
        assert!(
            settled.contacts.iter().any(|contact| {
                let cube = |body: Option<&str>| body.is_some_and(is_cube_body);
                let support = |body: Option<&str>| {
                    body.is_some_and(|name| {
                        matches!(name, "table" | "table_mat" | "floor")
                    })
                };
                (cube(contact.body1.as_deref())
                    && support(contact.body2.as_deref()))
                    || (cube(contact.body2.as_deref())
                        && support(contact.body1.as_deref()))
            }),
            "seed {scramble_seed}: cube is not table-supported: {settled:#?}"
        );

        let start = settled.cube.position_m;
        let goal = SkillGoal {
            id: 1_000 + trial as u64,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.08,
            },
            ttl_ms: 12_000,
        };
        let report = runtime
            .run_goals(
                vec![goal],
                ControlRunOptions::until_idle(TickMode::Headless, 600),
            )
            .expect("pick run");
        let final_snapshot = runtime.snapshot();
        assert!(report.passed, "seed {scramble_seed}: {report:#?}");
        assert_eq!(report.completed_goals, 1);
        assert_eq!(report.failed_goals, 0);
        assert_eq!(report.rejected_goals, 0);
        assert!(report.safety_faults.is_empty());
        assert!(report.setup_qpos_writes >= 26);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert!(
            final_snapshot.cube.position_m[2] >= start[2] + 0.07,
            "seed {scramble_seed}: final cube {:?}",
            final_snapshot.cube.position_m
        );
    }
}

fn assert_color_counts(facelets: &simbot_sim::oracle::CubeFacelets) {
    for color in [
        StickerColor::White,
        StickerColor::Yellow,
        StickerColor::Green,
        StickerColor::Blue,
        StickerColor::Red,
        StickerColor::Orange,
    ] {
        let count = facelets
            .faces()
            .iter()
            .flatten()
            .filter(|sticker| **sticker == color)
            .count();
        assert_eq!(count, 9, "color {color:?} appears {count} times");
    }
}

#[test]
fn runtime_hold_cube_braces_cube_with_both_hands() {
    let config = ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs");
    for (trial, roles) in [
        (ArmSide::Left, ArmSide::Right),
        (ArmSide::Right, ArmSide::Left),
    ]
    .into_iter()
    .enumerate()
    {
        let mut runtime =
            ControlRuntime::load(robot_scene(), 20 + trial as u64, &config)
                .expect("runtime");
        let start = runtime.snapshot().cube.position_m;
        let goal = SkillGoal {
            id: 950 + trial as u64,
            skill: SkillKind::HoldCube,
            params: SkillParams::HoldCube {
                stabilizer: roles.0,
                turner: roles.1,
            },
            ttl_ms: 9_000,
        };
        let report = runtime
            .run_goals(
                vec![goal],
                ControlRunOptions::until_idle(TickMode::Headless, 400),
            )
            .expect("hold run");
        let final_snapshot = runtime.snapshot();
        assert!(report.passed, "{roles:?}: {report:#?}");
        assert_eq!(report.completed_goals, 1);
        assert_eq!(report.failed_goals, 0);
        assert_eq!(report.rejected_goals, 0);
        assert!(report.safety_faults.is_empty());
        assert!(report.runtime_audit_passed);
        assert!(report.all_finite);
        assert_eq!(report.cube_actuators, 0);
        assert_eq!(report.environment_actuators, 0);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert_eq!(report.control_writes, report.ticks as u64);
        assert!((190..=280).contains(&report.ticks));
        assert!(
            report.max_contact_force_n
                <= config.control.safety.blocked_contact_force_n
        );
        assert!(
            report.max_penetration_m <= config.control.safety.max_penetration_m
        );
        assert!(
            (final_snapshot.cube.position_m[0] - start[0]).abs() < 0.01,
            "{roles:?} final cube: {:?}",
            final_snapshot.cube.position_m
        );
        assert!((final_snapshot.cube.position_m[1] - start[1]).abs() < 0.01);
        assert!((final_snapshot.cube.position_m[2] - start[2]).abs() < 0.01);
        assert!(final_snapshot.cube_speed_m_s() <= 0.05);
        assert!(final_snapshot.cube_angular_speed_rad_s() <= 0.20);

        let side_contacts = |side: ArmSide| {
            let prefix = side.as_str();
            final_snapshot
                .contacts
                .iter()
                .filter(|contact| {
                    let hand = |body: &Option<String>| {
                        body.as_deref()
                            .is_some_and(|name| name.starts_with(prefix))
                    };
                    let cube = |body: &Option<String>| {
                        body.as_deref().is_some_and(is_cube_body)
                    };
                    (hand(&contact.body1) && cube(&contact.body2))
                        || (hand(&contact.body2) && cube(&contact.body1))
                })
                .count()
        };
        assert!(side_contacts(ArmSide::Left) >= 2);
        assert!(side_contacts(ArmSide::Right) >= 2);
        assert!(
            final_snapshot.contacts.iter().all(|contact| {
                let left = |body: &Option<String>| {
                    body.as_deref()
                        .is_some_and(|name| name.starts_with("left_"))
                };
                let right = |body: &Option<String>| {
                    body.as_deref()
                        .is_some_and(|name| name.starts_with("right_"))
                };
                !((left(&contact.body1) && right(&contact.body2))
                    || (right(&contact.body1) && left(&contact.body2)))
            }),
            "{roles:?} robot self-contact remained after hold"
        );
    }
}

#[test]
fn runtime_place_cube_restores_table_support_for_both_hands() {
    let config = ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs");
    for (trial, side) in ArmSide::ALL.into_iter().enumerate() {
        let mut runtime =
            ControlRuntime::load(robot_scene(), 30 + trial as u64, &config)
                .expect("runtime");
        let start = runtime.snapshot().cube.position_m;
        let pick = SkillGoal {
            id: 960 + trial as u64,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side,
                lift_height_m: 0.08,
            },
            ttl_ms: 12_000,
        };
        let pick_report = runtime
            .run_goals(
                vec![pick],
                ControlRunOptions::until_idle(TickMode::Headless, 600),
            )
            .expect("pick run");
        assert!(pick_report.passed, "{side:?}: {pick_report:#?}");

        let place = SkillGoal {
            id: 980 + trial as u64,
            skill: SkillKind::PlaceCube,
            params: SkillParams::PlaceCube {
                side,
                target_position_m: start,
            },
            ttl_ms: 12_000,
        };
        let report = runtime
            .run_goals(
                vec![place],
                ControlRunOptions::until_idle(TickMode::Headless, 600),
            )
            .expect("place run");
        let final_snapshot = runtime.snapshot();

        assert!(report.passed, "{side:?}: {report:#?}");
        assert_eq!(report.completed_goals, 1);
        assert_eq!(report.failed_goals, 0);
        assert_eq!(report.rejected_goals, 0);
        assert!(report.safety_faults.is_empty());
        assert!(report.runtime_audit_passed);
        assert!(report.all_finite);
        assert_eq!(report.cube_actuators, 0);
        assert_eq!(report.environment_actuators, 0);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert_eq!(report.control_writes, report.ticks as u64);
        assert!((280..=400).contains(&report.ticks));
        assert!(
            report.max_contact_force_n
                <= config.control.safety.blocked_contact_force_n,
            "{side:?} max force {}",
            report.max_contact_force_n
        );
        assert!(
            report.max_penetration_m <= config.control.safety.max_penetration_m
        );

        for axis in 0..3 {
            assert!(
                (final_snapshot.cube.position_m[axis] - start[axis]).abs()
                    < 0.012,
                "{side:?} axis {axis}: start {start:?}, final {:?}",
                final_snapshot.cube.position_m
            );
        }
        assert!(final_snapshot.cube_speed_m_s() <= 0.05);
        assert!(final_snapshot.cube_angular_speed_rad_s() <= 0.20);
        assert!(
            final_snapshot.contacts.iter().any(|contact| {
                let cube = |body: &Option<String>| {
                    body.as_deref().is_some_and(is_cube_body)
                };
                let support = |body: &Option<String>| {
                    body.as_deref().is_some_and(|name| {
                        matches!(name, "table" | "table_mat" | "floor")
                    })
                };
                (cube(&contact.body1) && support(&contact.body2))
                    || (cube(&contact.body2) && support(&contact.body1))
            }),
            "{side:?} cube is not table-supported after placement"
        );
        let hand_cube_contacts = final_snapshot
            .contacts
            .iter()
            .filter(|contact| {
                let hand = |body: &Option<String>| {
                    body.as_deref().is_some_and(|name| {
                        name.starts_with("left_") || name.starts_with("right_")
                    })
                };
                let cube = |body: &Option<String>| {
                    body.as_deref().is_some_and(is_cube_body)
                };
                (hand(&contact.body1) && cube(&contact.body2))
                    || (hand(&contact.body2) && cube(&contact.body1))
            })
            .count();
        assert_eq!(hand_cube_contacts, 0, "{side:?} hand still holds cube");
        println!(
            "{side:?} place: ticks={} max_force={:.3} N max_penetration={:.3} mm final={:?}",
            report.ticks,
            report.max_contact_force_n,
            report.max_penetration_m * 1000.0,
            final_snapshot.cube.position_m
        );
    }
}

#[test]
#[ignore = "M5 blocker: palm-cradle handoff traps the thumb and collides with the turner"]
fn runtime_top_layer_turn_with_lower_anchor_rotates_only_u_layer() {
    let config = ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs");
    for (trial, roles) in [
        (ArmSide::Left, ArmSide::Right),
        (ArmSide::Right, ArmSide::Left),
    ]
    .into_iter()
    .enumerate()
    {
        let (stabilizer, turner) = roles;
        let mut runtime =
            ControlRuntime::load(robot_scene(), 120 + trial as u64, &config)
                .expect("runtime");
        let start = runtime.snapshot();
        let start_cube = start.cube.position_m;
        let start_facelets =
            extract_facelets(runtime.world()).expect("start oracle");
        assert!(start_facelets.is_solved());
        let orientation = CubeOrientation {
            top: ProtocolColor::White,
            front: ProtocolColor::Green,
            right: ProtocolColor::Red,
        };
        let goal = |id, skill, params, ttl_ms| SkillGoal {
            id,
            skill,
            params,
            ttl_ms,
        };
        let goals = vec![
            goal(
                1000 + trial as u64 * 10,
                SkillKind::PickCube,
                SkillParams::PickCube {
                    side: ArmSide::Right,
                    lift_height_m: 0.14,
                },
                60_000,
            ),
            goal(
                1001 + trial as u64 * 10,
                SkillKind::Stabilize,
                SkillParams::Stabilize {
                    side: stabilizer,
                    face: Face::U,
                },
                60_000,
            ),
            goal(
                1002 + trial as u64 * 10,
                SkillKind::ApproachLayer,
                SkillParams::ApproachLayer {
                    stabilizer,
                    turner,
                    face: Face::U,
                    orientation,
                },
                60_000,
            ),
            goal(
                1003 + trial as u64 * 10,
                SkillKind::GraspLayer,
                SkillParams::GraspLayer {
                    stabilizer,
                    turner,
                    face: Face::U,
                },
                60_000,
            ),
            goal(
                1004 + trial as u64 * 10,
                SkillKind::RotateLayer,
                SkillParams::RotateLayer {
                    stabilizer,
                    turner,
                    face: Face::U,
                    angle_deg: -90,
                    orientation,
                },
                60_000,
            ),
            goal(
                1005 + trial as u64 * 10,
                SkillKind::ReleaseLayer,
                SkillParams::ReleaseLayer { stabilizer, turner },
                60_000,
            ),
            goal(
                1006 + trial as u64 * 10,
                SkillKind::VerifyLayer,
                SkillParams::VerifyLayer {
                    stabilizer,
                    turner,
                    face: Face::U,
                    orientation,
                    expected_angle_deg: -90,
                },
                60_000,
            ),
        ];
        let report = runtime
            .run_goals(
                goals,
                ControlRunOptions::until_idle(TickMode::Headless, 3_000),
            )
            .expect("layer turn run");
        let final_snapshot = runtime.snapshot();
        println!(
            "{roles:?}: passed={} ticks={} faults={:?} pz={:?} cube={:?}",
            report.passed,
            report.ticks,
            report.safety_faults,
            final_snapshot.hinge_angle_rad(Face::U),
            final_snapshot.cube.position_m,
        );
        if let Ok(facelets) = extract_facelets(runtime.world()) {
            println!("final facelets: {:#?}", facelets.to_rows());
        }
        println!("left ee={:?}", final_snapshot.end_effector(0));
        println!("right ee={:?}", final_snapshot.end_effector(1));
        for contact in &final_snapshot.contacts {
            let hand = contact
                .body1
                .as_deref()
                .unwrap_or("")
                .starts_with("left_")
                || contact.body2.as_deref().unwrap_or("").starts_with("left_")
                || contact.body1.as_deref().unwrap_or("").starts_with("right_")
                || contact.body2.as_deref().unwrap_or("").starts_with("right_");
            if hand {
                println!(
                    "contact {:?}/{:?} geom {:?}/{:?} z={:.4} f={:.3}",
                    contact.body1,
                    contact.body2,
                    contact.geom1,
                    contact.geom2,
                    contact.pos_m[2],
                    contact.total_force_n
                );
            }
        }
        for event in &report.skill_events {
            if event.status == SkillStatus::Failed
                || event.status == SkillStatus::Rejected
            {
                println!("event: {event:#?}");
            }
        }
        println!(
            "max_force={:.3} max_pen={:.6} cube_drift={:?}",
            report.max_contact_force_n,
            report.max_penetration_m,
            [
                final_snapshot.cube.position_m[0] - start_cube[0],
                final_snapshot.cube.position_m[1] - start_cube[1],
                final_snapshot.cube.position_m[2] - start_cube[2],
            ]
        );

        assert!(report.passed, "{roles:?}: {report:#?}");
        assert_eq!(report.completed_goals, 7);
        assert_eq!(report.failed_goals, 0);
        assert_eq!(report.rejected_goals, 0);
        assert!(report.safety_faults.is_empty());
        assert!(report.runtime_audit_passed);
        assert!(report.all_finite);
        assert_eq!(report.cube_actuators, 0);
        assert_eq!(report.environment_actuators, 0);
        assert_eq!(report.qpos_writes, 0);
        assert_eq!(report.qvel_writes, 0);
        assert_eq!(report.control_writes, report.ticks as u64);
        assert!(
            report.max_contact_force_n
                <= config.control.safety.blocked_contact_force_n
        );
        assert!(
            report.max_penetration_m <= config.control.safety.max_penetration_m
        );

        let pz = final_snapshot.hinge_angle_rad(Face::U).expect("U hinge");
        assert!(
            (pz.to_degrees() + 90.0).abs() < 3.0,
            "{roles:?}: U hinge {:.3} deg",
            pz.to_degrees()
        );
        for hinge in &final_snapshot.cube.hinge_angles {
            if hinge.face != Some(Face::U) {
                assert!(
                    hinge.angle_rad.to_degrees().abs() < 2.0,
                    "{roles:?}: unexpected hinge {} at {:.3} deg",
                    hinge.name,
                    hinge.angle_rad.to_degrees()
                );
            }
        }
        let core_rotation = 2.0
            * final_snapshot
                .cube
                .orientation_quat
                .iter()
                .zip(start.cube.orientation_quat.iter())
                .map(|(left, right)| left * right)
                .sum::<f64>()
                .abs()
                .clamp(0.0, 1.0)
                .acos();
        assert!(
            core_rotation.to_degrees() < 3.0,
            "{roles:?}: cube core rotated {:.3} deg",
            core_rotation.to_degrees()
        );
        assert!(
            final_snapshot.cube_speed_m_s() <= 0.05,
            "{roles:?}: cube speed {}",
            final_snapshot.cube_speed_m_s()
        );
        for axis in 0..3 {
            assert!(
                (final_snapshot.cube.position_m[axis] - start_cube[axis]).abs()
                    < 0.005,
                "{roles:?}: axis {axis} drift {:?}",
                final_snapshot.cube.position_m
            );
        }
        let facelets = extract_facelets(runtime.world()).expect("final oracle");
        assert_eq!(
            facelets.to_rows(),
            expected_u_clockwise_turn(),
            "{roles:?}: oracle mismatch"
        );
    }
}

fn expected_u_clockwise_turn() -> [[[char; 3]; 3]; 6] {
    [
        [['W', 'W', 'W'], ['W', 'W', 'W'], ['W', 'W', 'W']],
        [['B', 'B', 'B'], ['R', 'R', 'R'], ['R', 'R', 'R']],
        [['R', 'R', 'R'], ['G', 'G', 'G'], ['G', 'G', 'G']],
        [['Y', 'Y', 'Y'], ['Y', 'Y', 'Y'], ['Y', 'Y', 'Y']],
        [['G', 'G', 'G'], ['O', 'O', 'O'], ['O', 'O', 'O']],
        [['O', 'O', 'O'], ['B', 'B', 'B'], ['B', 'B', 'B']],
    ]
}

#[test]
#[ignore = "M5 blocker: palm-cradle handoff traps the thumb before a stable hold"]
fn runtime_pick_then_cradle_and_stage_top_turner() {
    let config = ConfigBundle::load_from_dir(&workspace_root().join("configs"))
        .expect("configs");
    let mut runtime =
        ControlRuntime::load(robot_scene(), 140, &config).expect("runtime");
    let start = runtime.snapshot();
    let start_cube = start.cube.position_m;
    let start_facelets =
        extract_facelets(runtime.world()).expect("start oracle");
    assert!(start_facelets.is_solved());
    let orientation = CubeOrientation {
        top: ProtocolColor::White,
        front: ProtocolColor::Green,
        right: ProtocolColor::Red,
    };
    let goals = vec![
        SkillGoal {
            id: 1399,
            skill: SkillKind::PickCube,
            params: SkillParams::PickCube {
                side: ArmSide::Right,
                lift_height_m: 0.14,
            },
            ttl_ms: 60_000,
        },
        SkillGoal {
            id: 1400,
            skill: SkillKind::Stabilize,
            params: SkillParams::Stabilize {
                side: ArmSide::Left,
                face: Face::U,
            },
            ttl_ms: 60_000,
        },
        SkillGoal {
            id: 1401,
            skill: SkillKind::ApproachLayer,
            params: SkillParams::ApproachLayer {
                stabilizer: ArmSide::Left,
                turner: ArmSide::Right,
                face: Face::U,
                orientation,
            },
            ttl_ms: 60_000,
        },
    ];
    let report = runtime
        .run_goals(goals, ControlRunOptions::ticks(TickMode::Headless, 800))
        .expect("cradle setup run");
    let snapshot = runtime.snapshot();

    assert!(report.passed, "{report:#?}");
    assert_eq!(report.completed_goals, 3);
    assert_eq!(report.failed_goals, 0);
    assert_eq!(report.rejected_goals, 0);
    assert!(report.safety_faults.is_empty());
    assert!(report.runtime_audit_passed);
    assert!(report.all_finite);
    assert_eq!(report.cube_actuators, 0);
    assert_eq!(report.environment_actuators, 0);
    assert_eq!(report.qpos_writes, 0);
    assert_eq!(report.qvel_writes, 0);
    assert!(
        report.max_contact_force_n
            <= config.control.safety.blocked_contact_force_n
    );
    assert!(
        report.max_penetration_m <= config.control.safety.max_penetration_m
    );

    let seam_z = snapshot.cube.position_m[2] + 0.0095;
    let hand_cube_contacts = |side: ArmSide| {
        let prefix = side.as_str();
        snapshot
            .contacts
            .iter()
            .filter(|contact| {
                let hand = |body: &Option<String>| {
                    body.as_deref().is_some_and(|name| name.starts_with(prefix))
                };
                let cube = |body: &Option<String>| {
                    body.as_deref().is_some_and(is_cube_body)
                };
                (hand(&contact.body1) && cube(&contact.body2))
                    || (hand(&contact.body2) && cube(&contact.body1))
            })
            .collect::<Vec<_>>()
    };
    let left_contacts = hand_cube_contacts(ArmSide::Left);
    let right_contacts = hand_cube_contacts(ArmSide::Right);
    println!(
        "cradle setup: ticks={} max_force={:.3} N max_pen={:.3} mm left_contacts={} right_contacts={} cube={:?}",
        report.ticks,
        report.max_contact_force_n,
        report.max_penetration_m * 1000.0,
        left_contacts.len(),
        right_contacts.len(),
        snapshot.cube.position_m,
    );
    assert!(
        left_contacts.len() >= 2,
        "left hand did not cradle the cube: {left_contacts:#?}"
    );
    assert!(
        left_contacts
            .iter()
            .all(|contact| contact.pos_m[2] <= seam_z + 0.003),
        "left hand touched the target layer: {left_contacts:#?}"
    );
    assert_eq!(
        right_contacts.len(),
        0,
        "right hand still touched the cube after transfer: {right_contacts:#?}"
    );
    assert!(
        snapshot.contacts.iter().all(|contact| {
            let left = |body: &Option<String>| {
                body.as_deref()
                    .is_some_and(|name| name.starts_with("left_"))
            };
            let right = |body: &Option<String>| {
                body.as_deref()
                    .is_some_and(|name| name.starts_with("right_"))
            };
            !((left(&contact.body1) && right(&contact.body2))
                || (right(&contact.body1) && left(&contact.body2)))
        }),
        "left/right hands collided during cradle transfer"
    );

    assert!(
        snapshot.cube.position_m[2] >= start_cube[2] + 0.07,
        "cube was not lifted into the cradle: {start_cube:?} -> {:?}",
        snapshot.cube.position_m
    );
    assert!(snapshot.cube_speed_m_s() <= 0.05);
    assert!(snapshot.cube_angular_speed_rad_s() <= 0.20);
    let facelets = extract_facelets(runtime.world()).expect("final oracle");
    assert!(facelets.is_solved(), "cradle setup changed the cube state");
}
