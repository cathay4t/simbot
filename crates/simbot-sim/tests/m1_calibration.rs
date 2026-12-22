use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use simbot_sim::{
    ffi::{MujocoData, MujocoModel},
    official_cube,
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn upstream_fixture() -> PathBuf {
    workspace_root()
        .join("crates/simbot-sim/tests/fixtures/cube_3x3x3_upstream.xml")
}

fn runtime_cube() -> PathBuf {
    workspace_root().join("assets/cube/cube_physical.xml")
}

fn pair_friction_counts(model: &MujocoModel) -> (usize, usize, usize) {
    let mut seam_glide = 0;
    let mut seam_glide_ce = 0;
    let mut condim1 = 0;
    for pair in 0..model.npair() {
        let friction = model.pair_friction(pair).expect("pair friction");
        let dim = model.pair_dim(pair).expect("pair dim");
        if dim == 1 {
            condim1 += 1;
        } else if (friction[0] - official_cube::SEAM_GLIDE_FRICTION).abs()
            < 1e-9
        {
            seam_glide += 1;
        } else if (friction[0] - official_cube::SEAM_GLIDE_CE_FRICTION).abs()
            < 1e-9
        {
            seam_glide_ce += 1;
        }
    }
    (seam_glide, seam_glide_ce, condim1)
}

fn outer_friction_counts(model: &MujocoModel) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for geom in 0..model.ngeom() {
        if model.geom_group(geom) != Some(3) {
            continue;
        }
        let friction = model.geom_friction(geom).expect("geom friction");
        let key =
            format!("{:.4}/{:.4}/{:.4}", friction[0], friction[1], friction[2]);
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}

#[test]
fn official_outer_and_seam_friction_is_preserved() {
    for (label, path) in [
        ("runtime cube", runtime_cube()),
        ("upstream calibration fixture", upstream_fixture()),
    ] {
        let model = MujocoModel::load_xml(&path).expect("load model");
        assert_eq!(model.npair(), 1054, "{label}");
        assert_eq!(model.nexclude(), 12, "{label}");
        let (seam_glide, seam_glide_ce, condim1) = pair_friction_counts(&model);
        assert_eq!(seam_glide, 190, "{label} seam_glide pairs");
        assert_eq!(seam_glide_ce, 120, "{label} seam_glide_ce pairs");
        assert_eq!(condim1, 744, "{label} detent/drive condim=1 pairs");

        let outer = outer_friction_counts(&model);
        assert_eq!(
            outer.get("0.4620/0.0238/0.0012").copied(),
            Some(20),
            "{label} outer shell friction count"
        );
        assert_eq!(
            outer.get("0.3860/0.0285/0.0014").copied(),
            Some(6),
            "{label} center cap friction count"
        );
    }
}

#[test]
fn upstream_breakaway_and_kinetic_torque_match_targets() {
    let model =
        MujocoModel::load_xml(&upstream_fixture()).expect("load upstream");
    assert_eq!(model.nactuator(), 6);
    let joint = model.find_joint("pZ").expect("pZ joint");
    let qadr = model.joint_qposadr(joint).expect("pZ qposadr");
    let dadr = model.joint_dofadr(joint).expect("pZ dofadr");
    let motor = model.find_actuator("white").expect("white motor");
    assert_eq!(model.actuator_joint(motor), Some(joint));

    // Quasi-static breakaway: 0.002 Nm torque steps held for 0.1 s from the
    // settled 0-degree detent seat. Report the lowest torque that reaches the
    // next 90-degree detent seat.
    let mut data = MujocoData::new(&model).expect("data");
    data.reset(&model);
    for id in 0..model.nu() {
        data.set_ctrl(&model, id, 0.0);
    }
    for _ in 0..250 {
        data.step(&model);
    }
    let mut breakaway_torque = None;
    for step in 1..=100 {
        let torque = step as f64 * 0.002;
        data.set_ctrl(&model, motor, torque);
        for _ in 0..50 {
            data.step(&model);
            assert!(data.qpos(&model).iter().all(|v| v.is_finite()));
        }
        let angle_deg = data.qpos(&model)[qadr].to_degrees();
        if breakaway_torque.is_none() && angle_deg > 90.0 {
            breakaway_torque = Some(torque);
        }
    }
    let breakaway_torque = breakaway_torque.expect("breakaway torque");
    assert!(
        (breakaway_torque - official_cube::BREAKAWAY_TORQUE_NM).abs() <= 0.03,
        "breakaway torque {breakaway_torque} Nm vs official ~0.17 Nm"
    );

    // Kinetic turning torque: break away past 15 degrees, then run a velocity
    // controller at 90 deg/s and average the actual actuator force after the
    // initial 0.5 s transient.
    let mut data = MujocoData::new(&model).expect("data");
    data.reset(&model);
    for id in 0..model.nu() {
        data.set_ctrl(&model, id, 0.0);
    }
    for _ in 0..250 {
        data.step(&model);
    }
    data.set_ctrl(&model, motor, 0.22);
    let mut guard = 0;
    while data.qpos(&model)[qadr].to_degrees() < 15.0 {
        data.step(&model);
        guard += 1;
        assert!(guard < 4000, "failed to break away");
    }
    let start_angle = data.qpos(&model)[qadr];
    let rate = std::f64::consts::FRAC_PI_2; // 90 deg/s
    let mut sum_force = 0.0;
    let mut count = 0usize;
    for step in 0..2000 {
        let qvel = data.qvel(&model)[dadr];
        let torque = (50.0 * (rate - qvel)).clamp(-0.45, 0.45);
        data.set_ctrl(&model, motor, torque);
        data.step(&model);
        let angle = data.qpos(&model)[qadr];
        if step >= 250 && angle - start_angle > 0.5 {
            sum_force += data.actuator_force(&model)[motor];
            count += 1;
        }
    }
    assert!(count > 1000, "too few kinetic samples: {count}");
    let kinetic_torque = sum_force / count as f64;
    println!(
        "calibration: breakaway={breakaway_torque:.4} Nm (target ~0.17), kinetic@90deg/s={kinetic_torque:.4} Nm (target ~0.10)"
    );
    assert!(
        (kinetic_torque - official_cube::KINETIC_TORQUE_NM).abs() <= 0.02,
        "kinetic torque {kinetic_torque} Nm vs official ~0.10 Nm"
    );
}
