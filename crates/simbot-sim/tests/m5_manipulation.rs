use std::path::{Path, PathBuf};

use simbot_core::{
    config::ConfigBundle,
    contracts::{ArmSide, SkillGoal, SkillKind, SkillParams},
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

fn debug_layer_pinch_targets(side: ArmSide) -> simbot_core::hands::HandTargets {
    use simbot_core::hands::{synergy_targets};
    use simbot_core::contracts::HandSynergy;
    let pinch = synergy_targets(side, HandSynergy::Pinch);
    let brace = synergy_targets(side, HandSynergy::Brace);
    simbot_core::hands::HandTargets { index: brace.index, middle: brace.middle, ring: brace.ring, ..pinch }
}

#[test]
fn debug_probe_layer_pinch_contacts() {
    use simbot_core::{contracts::HandSynergy, hands::synergy_targets};
    use simbot_sim::{ArmKinematics, PalmTarget, World};
    let mut world = World::load_scene(robot_scene(), 88).unwrap();
    let kinematics = ArmKinematics::from_model(world.model()).unwrap();
    let start = world.snapshot().cube.position_m;
    world.apply_home_controls();
    let set_hand_targets=|w:&mut World,s:ArmSide,t:simbot_core::hands::HandTargets|{
        for (finger,target) in [("index",t.index),("middle",t.middle),("ring",t.ring),("pinky",t.pinky)] {
            for (j,v) in [("mcp",target.mcp_rad),("pip",target.pip_rad),("dip",target.dip_rad)] {w.set_actuator(&format!("{}_{finger}_{j}",s.as_str()),v).unwrap();}
        }
        for (j,v) in [("thumb_opposition",t.thumb_opposition_rad),("thumb_flexion",t.thumb_flexion_rad),("thumb_mcp",t.thumb_mcp_rad),("thumb_ip",t.thumb_ip_rad)] {w.set_actuator(&format!("{}_thumb_{j}",s.as_str()).replace("thumb_thumb","thumb"),v).unwrap();}
    };
    // above, set arms only; use a tucked-open-ish hand: layer pinch closed is safe high.
    let set_arm=|w:&mut World,s:ArmSide,q:&[f64;7]|{let p=s.as_str(); for(n,v) in [format!("{p}_arm_shoulder_yaw"),format!("{p}_arm_shoulder_pitch"),format!("{p}_arm_shoulder_roll"),format!("{p}_arm_elbow"),format!("{p}_arm_forearm_roll"),format!("{p}_arm_wrist_pitch"),format!("{p}_arm_wrist_roll")].into_iter().zip(q.iter()){w.set_actuator(&n,*v).unwrap();}};
    let left_high=PalmTarget{name:"lh",position_m:[start[0],start[1]-0.075,start[2]+0.15],palm_normal:[0.0,1.0,0.0],finger_direction:[0.0,0.0,-1.0]};
    let right_high=PalmTarget{name:"rh",position_m:[start[0]+0.075,start[1],start[2]+0.15],palm_normal:[-1.0,0.0,0.0],finger_direction:[0.0,0.0,-1.0]};
    let mut lq=kinematics.solve_ik(ArmSide::Left,&left_high,None).unwrap().joint_positions_rad;
    let mut rq=kinematics.solve_ik(ArmSide::Right,&right_high,None).unwrap().joint_positions_rad;
    set_arm(&mut world,ArmSide::Left,&lq); set_arm(&mut world,ArmSide::Right,&rq);
    set_hand_targets(&mut world,ArmSide::Left,debug_layer_pinch_targets(ArmSide::Left));
    set_hand_targets(&mut world,ArmSide::Right,debug_layer_pinch_targets(ArmSide::Right));
    world.step_n(1000);
    let left_low=PalmTarget{position_m:[start[0],start[1]-0.075,start[2]+0.006],..left_high};
    let right_low=PalmTarget{position_m:[start[0]+0.075,start[1],start[2]+0.025],..right_high};
    lq=kinematics.solve_ik(ArmSide::Left,&left_low,Some(lq)).unwrap().joint_positions_rad;
    rq=kinematics.solve_ik(ArmSide::Right,&right_low,Some(rq)).unwrap().joint_positions_rad;
    set_arm(&mut world,ArmSide::Left,&lq); set_arm(&mut world,ArmSide::Right,&rq);
    world.step_n(1200);
    let before=world.snapshot();
    let pz=|w:&World|w.hinge_angles_rad().into_iter().find(|h|h.name=="pZ").unwrap().angle_rad;
    println!("before turn pz={:.3} cube={:?} contacts:",pz(&world).to_degrees(),before.cube.position_m);
    for c in &before.contacts {let h=c.body1.as_deref().unwrap_or("").starts_with("left_")||c.body2.as_deref().unwrap_or("").starts_with("left_")||c.body1.as_deref().unwrap_or("").starts_with("right_")||c.body2.as_deref().unwrap_or("").starts_with("right_"); if h{println!("  {:?}/{:?} {:?}/{:?} z={:.4} f={:.3}",c.body1,c.body2,c.geom1,c.geom2,c.pos_m[2],c.total_force_n);}}
    for step in 1..=90 {
        let angle=-(step as f64).to_radians();
        let normal=[-angle.cos(), angle.sin(), 0.0];
        let target=PalmTarget{palm_normal:normal,..right_low};
        rq=kinematics.solve_ik(ArmSide::Right,&target,Some(rq)).unwrap().joint_positions_rad;
        set_arm(&mut world,ArmSide::Right,&rq);
        world.step_n(20);
        if step%30==0 {println!("step {step}: pz={:.3} core_quat={:?} cube={:?}",pz(&world).to_degrees(),world.snapshot().cube.orientation_quat,world.snapshot().cube.position_m);}
    }
    world.step_n(500);
    let after=world.snapshot();
    println!("after pz={:.3} core_quat={:?} cube={:?} cubelet={:.3} maxforce={:.3} maxpen={:.6}",pz(&world).to_degrees(),after.cube.orientation_quat,after.cube.position_m,world.max_cubelet_rotation_rad().to_degrees(),after.max_contact_force_n,after.max_penetration_m);
}
