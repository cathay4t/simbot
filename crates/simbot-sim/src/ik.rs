//! Model-derived arm kinematics, inverse kinematics, and cube-workspace
//! reachability checks for the custom 7-DoF simbot arms.
//!
//! The solver is pure deterministic math operating on the compiled MuJoCo
//! model's joint axes, limits, and link transforms. It never writes `qpos` or
//! `qvel`; it returns joint-angle solutions for tests, reachability checks, and
//! later control layers.

use std::f64::consts::PI;

use thiserror::Error;

use crate::{
    ffi::{JOINT_HINGE, MujocoModel},
    model::World,
};

/// Cube centre in the M2 robot scene's home keyframe (m).
pub const CUBE_CENTER_M: [f64; 3] = [0.0, -0.12, 0.0285];

/// Left or right arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArmSide {
    /// Robot's left arm (-X side when facing +Y).
    Left,
    /// Robot's right arm (+X side when facing +Y).
    Right,
}

impl ArmSide {
    /// Both arms in a fixed order.
    pub const ALL: [ArmSide; 2] = [ArmSide::Left, ArmSide::Right];

    /// Stable lowercase prefix used in MJCF names.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    /// Sign of the arm's X side (+1 for right, -1 for left).
    pub fn x_sign(self) -> f64 {
        match self {
            Self::Left => -1.0,
            Self::Right => 1.0,
        }
    }
}

/// IK/kinematics failure.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum IkError {
    /// A required body or joint is missing from the model.
    #[error("robot model is missing required element `{0}`")]
    MissingElement(String),
    /// A target pose defines a degenerate orientation.
    #[error("invalid IK target `{name}`: {reason}")]
    InvalidTarget {
        /// Target name.
        name: String,
        /// Why the orientation is invalid.
        reason: String,
    },
    /// The solver did not converge to the requested pose.
    #[error(
        "IK for {side:?} target `{target}` did not converge: \
         position error {position_error_m:.4} m, orientation error \
         {orientation_error_rad:.4} rad"
    )]
    NotConverged {
        /// Arm being solved.
        side: ArmSide,
        /// Target name.
        target: String,
        /// Final position error (m).
        position_error_m: f64,
        /// Final orientation error (rad).
        orientation_error_rad: f64,
    },
}

/// One desired hand placement around the cube.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PalmTarget {
    /// Stable target name.
    pub name: &'static str,
    /// Desired palm-centre position in world coordinates (m).
    pub position_m: [f64; 3],
    /// Desired palm-facing normal (the side fingers curl toward).
    pub palm_normal: [f64; 3],
    /// Desired finger extension direction.
    pub finger_direction: [f64; 3],
}

impl PalmTarget {
    fn desired_rotation(&self) -> Result<[[f64; 3]; 3], IkError> {
        let normal = normalize3(self.palm_normal).ok_or_else(|| {
            IkError::InvalidTarget {
                name: self.name.to_owned(),
                reason: "palm normal is zero".to_owned(),
            }
        })?;
        let finger = normalize3(self.finger_direction).ok_or_else(|| {
            IkError::InvalidTarget {
                name: self.name.to_owned(),
                reason: "finger direction is zero".to_owned(),
            }
        })?;
        // Hand frame: +X width, +Y palm normal, -Z finger extension.
        let z = scale3(finger, -1.0);
        let z_ortho = sub3(z, scale3(normal, dot3(z, normal)));
        let z_ortho =
            normalize3(z_ortho).ok_or_else(|| IkError::InvalidTarget {
                name: self.name.to_owned(),
                reason: "palm normal and finger direction are parallel"
                    .to_owned(),
            })?;
        let x = cross3(normal, z_ortho);
        Ok(columns3(x, normal, z_ortho))
    }
}

/// Forward-kinematics state of one arm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmFk {
    /// Palm-centre position in world coordinates (m).
    pub palm_position_m: [f64; 3],
    /// Hand frame orientation (columns: width, palm normal, -finger).
    pub palm_rotation: [[f64; 3]; 3],
    /// World position of each joint origin.
    pub joint_positions_m: [[f64; 3]; 7],
    /// World rotation of each post-joint body frame.
    pub joint_rotations: [[[f64; 3]; 3]; 7],
}

/// One solved arm IK pose.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmIkSolution {
    /// Arm solved.
    pub side: ArmSide,
    /// Target name.
    pub target_name: &'static str,
    /// Seven joint angles in radians.
    pub joint_positions_rad: [f64; 7],
    /// Resulting palm-centre position (m).
    pub palm_position_m: [f64; 3],
    /// Resulting palm orientation.
    pub palm_rotation: [[f64; 3]; 3],
    /// Position error (m).
    pub position_error_m: f64,
    /// Orientation error (rad).
    pub orientation_error_rad: f64,
    /// Solver iterations used.
    pub iterations: usize,
}

#[derive(Debug, Clone, Copy)]
struct ChainSegment {
    local_pos: [f64; 3],
    local_rot: [[f64; 3]; 3],
    axis: [f64; 3],
    range: [f64; 2],
    reference: f64,
}

#[derive(Debug, Clone)]
struct SingleArm {
    base_pos: [f64; 3],
    base_rot: [[f64; 3]; 3],
    segments: [ChainSegment; 7],
    home_q: [f64; 7],
}

/// Deterministic kinematics and IK for both simbot arms.
#[derive(Debug, Clone)]
pub struct ArmKinematics {
    left: SingleArm,
    right: SingleArm,
    torso_center_m: [f64; 3],
    torso_half_extents_m: [f64; 3],
}

impl ArmKinematics {
    /// Build kinematics from a compiled robot model and its `home` keyframe.
    pub fn from_model(model: &MujocoModel) -> Result<Self, IkError> {
        let robot_base = model
            .find_body("robot_base")
            .ok_or_else(|| IkError::MissingElement("robot_base".to_owned()))?;
        let base_pos = model.body_pos(robot_base).ok_or_else(|| {
            IkError::MissingElement("robot_base pos".to_owned())
        })?;
        let base_quat = model.body_quat(robot_base).ok_or_else(|| {
            IkError::MissingElement("robot_base quat".to_owned())
        })?;
        let base_rot = quat_to_mat3(base_quat);
        let home_qpos = model
            .find_keyframe("home")
            .and_then(|key| model.keyframe_qpos(key));
        let left = Self::build_arm(
            model,
            ArmSide::Left,
            base_pos,
            base_rot,
            home_qpos.as_deref(),
        )?;
        let right = Self::build_arm(
            model,
            ArmSide::Right,
            base_pos,
            base_rot,
            home_qpos.as_deref(),
        )?;
        Ok(Self {
            left,
            right,
            torso_center_m: [0.0, -0.430, 0.240],
            torso_half_extents_m: [0.150, 0.070, 0.210],
        })
    }

    fn build_arm(
        model: &MujocoModel,
        side: ArmSide,
        base_pos: [f64; 3],
        base_rot: [[f64; 3]; 3],
        home_qpos: Option<&[f64]>,
    ) -> Result<SingleArm, IkError> {
        let prefix = side.as_str();
        let body_names = [
            format!("{prefix}_arm_shoulder_yaw"),
            format!("{prefix}_arm_shoulder_pitch"),
            format!("{prefix}_arm_shoulder_roll"),
            format!("{prefix}_arm_elbow"),
            format!("{prefix}_arm_forearm_roll"),
            format!("{prefix}_arm_wrist_pitch"),
            format!("{prefix}_arm_wrist_roll"),
        ];
        let mut segments = Vec::with_capacity(7);
        let mut home_q = [0.0; 7];
        for (index, body_name) in body_names.iter().enumerate() {
            let body = model
                .find_body(body_name)
                .ok_or_else(|| IkError::MissingElement(body_name.clone()))?;
            let joint_count = model.body_jntnum(body).unwrap_or(0);
            if joint_count != 1 {
                return Err(IkError::MissingElement(format!(
                    "{body_name} single hinge joint"
                )));
            }
            let joint = model
                .body_jntadr(body)
                .ok_or_else(|| IkError::MissingElement(body_name.clone()))?;
            if model.joint_type(joint) != Some(JOINT_HINGE) {
                return Err(IkError::MissingElement(format!(
                    "{body_name} hinge joint"
                )));
            }
            let local_pos = model.body_pos(body).ok_or_else(|| {
                IkError::MissingElement(format!("{body_name} pos"))
            })?;
            let local_quat = model.body_quat(body).ok_or_else(|| {
                IkError::MissingElement(format!("{body_name} quat"))
            })?;
            let axis = model.joint_axis(joint).ok_or_else(|| {
                IkError::MissingElement(format!("{body_name} axis"))
            })?;
            let range = if model.joint_limited(joint).unwrap_or(false) {
                model.joint_range(joint).ok_or_else(|| {
                    IkError::MissingElement(format!("{body_name} range"))
                })?
            } else {
                [-PI, PI]
            };
            let reference = model.joint_qpos0(joint).unwrap_or(0.0);
            home_q[index] = home_qpos
                .and_then(|qpos| {
                    model
                        .joint_qposadr(joint)
                        .and_then(|adr| qpos.get(adr).copied())
                })
                .unwrap_or(reference);
            segments.push(ChainSegment {
                local_pos,
                local_rot: quat_to_mat3(local_quat),
                axis,
                range,
                reference,
            });
        }
        let segments: [ChainSegment; 7] =
            segments.try_into().map_err(|_| {
                IkError::MissingElement(format!("{prefix} arm chain"))
            })?;
        Ok(SingleArm {
            base_pos,
            base_rot,
            segments,
            home_q,
        })
    }

    fn arm(&self, side: ArmSide) -> &SingleArm {
        match side {
            ArmSide::Left => &self.left,
            ArmSide::Right => &self.right,
        }
    }

    /// Joint-angle limits `[min, max]` for one arm in radians.
    pub fn joint_limits(&self, side: ArmSide) -> [[f64; 2]; 7] {
        let mut limits = [[0.0; 2]; 7];
        for (slot, segment) in self.arm(side).segments.iter().enumerate() {
            limits[slot] = segment.range;
        }
        limits
    }

    /// Home joint angles for one arm.
    pub fn home_pose(&self, side: ArmSide) -> [f64; 7] {
        self.arm(side).home_q
    }

    /// Forward kinematics for one arm.
    pub fn forward(&self, side: ArmSide, q: &[f64; 7]) -> ArmFk {
        let arm = self.arm(side);
        let mut pos = arm.base_pos;
        let mut rot = arm.base_rot;
        let mut joint_positions = [[0.0; 3]; 7];
        let mut joint_rotations = [[[0.0; 3]; 3]; 7];
        for (index, segment) in arm.segments.iter().enumerate() {
            pos = add3(pos, mat3_vec(rot, segment.local_pos));
            rot = mat3_mul(rot, segment.local_rot);
            rot = mat3_mul(
                rot,
                axis_angle_mat3(segment.axis, q[index] - segment.reference),
            );
            joint_positions[index] = pos;
            joint_rotations[index] = rot;
        }
        // The hand body is attached at the wrist-roll frame with identity pose;
        // the palm geom is centred 45 mm along its local -Z axis.
        let palm_position_m = add3(pos, mat3_vec(rot, [0.0, 0.0, -0.045]));
        ArmFk {
            palm_position_m,
            palm_rotation: rot,
            joint_positions_m: joint_positions,
            joint_rotations,
        }
    }

    /// Solve IK for `target` using damped least squares with joint limits.
    ///
    /// The first seed is `initial` (or the home pose). If that solution comes
    /// too close to the torso, additional deterministic elbow-out seeds are
    /// tried and the clearest converged solution is returned.
    pub fn solve_ik(
        &self,
        side: ArmSide,
        target: &PalmTarget,
        initial: Option<[f64; 7]>,
    ) -> Result<ArmIkSolution, IkError> {
        let desired_rot = target.desired_rotation()?;
        let first = initial.unwrap_or_else(|| self.home_pose(side));
        let mut best: Option<(f64, ArmIkSolution)> = None;
        let consider =
            |seed: [f64; 7], best: &mut Option<(f64, ArmIkSolution)>| -> bool {
                if let Some(solution) =
                    self.solve_from_seed(side, target, desired_rot, seed)
                {
                    let clearance = self
                        .torso_clearance(side, &solution.joint_positions_rad);
                    if best.as_ref().is_none_or(|(best_clearance, _)| {
                        clearance > *best_clearance
                    }) {
                        *best = Some((clearance, solution));
                    }
                    return clearance >= 0.02;
                }
                false
            };
        if consider(first, &mut best) {
            return Ok(best.expect("best solution exists").1);
        }
        let s = side.x_sign();
        let home = self.home_pose(side);
        let seeds: [[f64; 7]; 9] = [
            [home[0], home[1], -0.8 * s, 1.8, 0.0, -0.8, 0.0],
            [home[0], 0.2, -0.8 * s, 1.8, 0.0, -0.8, 0.0],
            [0.0, 0.2, -0.8 * s, 1.6, 0.0, -0.8, 0.0],
            [0.0, -0.2, -0.5 * s, 1.8, 0.0, -0.8, 0.0],
            [0.4 * s, 0.0, -0.5 * s, 1.6, 0.0, -0.6, 0.0],
            [-0.4 * s, 0.0, -0.5 * s, 1.6, 0.0, -0.6, 0.0],
            [home[0], home[1], 0.0, 1.8, 0.0, -0.8, 0.0],
            [0.0, 0.4, -0.6 * s, 1.2, 0.0, -0.4, 0.0],
            [0.0, -0.4, -0.6 * s, 1.2, 0.0, -0.4, 0.0],
        ];
        for seed in seeds {
            if consider(seed, &mut best) {
                break;
            }
        }
        if let Some((_, solution)) = best {
            return Ok(solution);
        }
        // Produce the detailed failure from the primary seed for diagnostics.
        self.solve_from_seed(side, target, desired_rot, first)
            .ok_or_else(|| {
                let fk = self.forward(side, &first);
                IkError::NotConverged {
                    side,
                    target: target.name.to_owned(),
                    position_error_m: norm3(sub3(
                        target.position_m,
                        fk.palm_position_m,
                    )),
                    orientation_error_rad: norm3(rotation_error_vector(
                        desired_rot,
                        fk.palm_rotation,
                    )),
                }
            })
    }

    fn solve_from_seed(
        &self,
        side: ArmSide,
        target: &PalmTarget,
        desired_rot: [[f64; 3]; 3],
        initial: [f64; 7],
    ) -> Option<ArmIkSolution> {
        let arm = self.arm(side);
        let mut q = initial;
        for (value, segment) in q.iter_mut().zip(arm.segments.iter()) {
            *value = value.clamp(segment.range[0], segment.range[1]);
        }
        let max_iterations = 600usize;
        let ori_weight = 0.2_f64;
        let damping = 0.01_f64;
        for iteration in 0..max_iterations {
            let fk = self.forward(side, &q);
            let ep = sub3(target.position_m, fk.palm_position_m);
            let er = rotation_error_vector(desired_rot, fk.palm_rotation);
            let position_error_m = norm3(ep);
            let orientation_error_rad = norm3(er);
            if position_error_m < 1.0e-4 && orientation_error_rad < 5.0e-3 {
                return Some(ArmIkSolution {
                    side,
                    target_name: target.name,
                    joint_positions_rad: q,
                    palm_position_m: fk.palm_position_m,
                    palm_rotation: fk.palm_rotation,
                    position_error_m,
                    orientation_error_rad,
                    iterations: iteration,
                });
            }
            let (jp, jr) = self.numerical_jacobian(side, &q, &fk);
            let mut j = [[0.0_f64; 7]; 6];
            for row in 0..3 {
                for col in 0..7 {
                    j[row][col] = jp[row][col];
                    j[row + 3][col] = ori_weight * jr[row][col];
                }
            }
            let mut e = [0.0_f64; 6];
            for row in 0..3 {
                e[row] = ep[row];
                e[row + 3] = ori_weight * er[row];
            }
            let mut a = [[0.0_f64; 6]; 6];
            for row in 0..6 {
                for col in 0..6 {
                    let mut sum = 0.0;
                    for k in 0..7 {
                        sum += j[row][k] * j[col][k];
                    }
                    if row == col {
                        sum += damping;
                    }
                    a[row][col] = sum;
                }
            }
            let y = solve_linear_6(a, e)?;
            let mut dq = [0.0_f64; 7];
            for col in 0..7 {
                let mut sum = 0.0;
                for row in 0..6 {
                    sum += j[row][col] * y[row];
                }
                dq[col] = sum;
            }
            let step = norm7(dq);
            if step > 0.2 {
                for value in &mut dq {
                    *value *= 0.2 / step;
                }
            }
            for index in 0..7 {
                q[index] = (q[index] + dq[index]).clamp(
                    arm.segments[index].range[0],
                    arm.segments[index].range[1],
                );
            }
        }
        let fk = self.forward(side, &q);
        let position_error_m =
            norm3(sub3(target.position_m, fk.palm_position_m));
        let orientation_error_rad =
            norm3(rotation_error_vector(desired_rot, fk.palm_rotation));
        if position_error_m <= 2.0e-3 && orientation_error_rad <= 2.0e-2 {
            Some(ArmIkSolution {
                side,
                target_name: target.name,
                joint_positions_rad: q,
                palm_position_m: fk.palm_position_m,
                palm_rotation: fk.palm_rotation,
                position_error_m,
                orientation_error_rad,
                iterations: max_iterations,
            })
        } else {
            None
        }
    }

    fn numerical_jacobian(
        &self,
        side: ArmSide,
        q: &[f64; 7],
        fk: &ArmFk,
    ) -> ([[f64; 7]; 3], [[f64; 7]; 3]) {
        let arm = self.arm(side);
        let mut jp = [[0.0; 7]; 3];
        let mut jr = [[0.0; 7]; 3];
        for index in 0..7 {
            let mut qp = *q;
            let mut qm = *q;
            let eps = 1.0e-6;
            let (min, max) =
                (arm.segments[index].range[0], arm.segments[index].range[1]);
            let qp_val = (*q)[index] + eps;
            let qm_val = (*q)[index] - eps;
            let qp_clamped = qp_val.min(max);
            let qm_clamped = qm_val.max(min);
            if (qp_clamped - qm_clamped).abs() < 1.0e-12 {
                continue;
            }
            qp[index] = qp_clamped;
            qm[index] = qm_clamped;
            let fp = self.forward(side, &qp);
            let fm = self.forward(side, &qm);
            let denominator = qp_clamped - qm_clamped;
            let dp = scale3(
                sub3(fp.palm_position_m, fm.palm_position_m),
                1.0 / denominator,
            );
            for row in 0..3 {
                jp[row][index] = dp[row];
            }
            let mut d_rot = [[0.0; 3]; 3];
            for row in 0..3 {
                for col in 0..3 {
                    d_rot[row][col] = (fp.palm_rotation[row][col]
                        - fm.palm_rotation[row][col])
                        / denominator;
                }
            }
            let omega = mat3_mul(d_rot, transpose3(fm.palm_rotation));
            let vector = [omega[2][1], omega[0][2], omega[1][0]];
            for row in 0..3 {
                jr[row][index] = vector[row];
            }
        }
        let _ = fk;
        (jp, jr)
    }

    /// Minimum clearance from an arm pose to the torso box (m, positive clear).
    pub fn torso_clearance(&self, side: ArmSide, q: &[f64; 7]) -> f64 {
        let fk = self.forward(side, q);
        let primitives = arm_primitives(&fk);
        primitives
            .iter()
            .map(|primitive| {
                primitive.distance_to_aabb(
                    self.torso_center_m,
                    self.torso_half_extents_m,
                )
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Minimum clearance between the two arms for the given arm poses (m).
    pub fn arm_to_arm_clearance(
        &self,
        left_q: &[f64; 7],
        right_q: &[f64; 7],
    ) -> f64 {
        let left = arm_primitives(&self.forward(ArmSide::Left, left_q));
        let right = arm_primitives(&self.forward(ArmSide::Right, right_q));
        let mut best = f64::INFINITY;
        for a in &left {
            for b in &right {
                best = best.min(a.distance_to_primitive(b));
            }
        }
        best
    }
}

#[derive(Debug, Clone, Copy)]
enum Primitive {
    Capsule {
        a: [f64; 3],
        b: [f64; 3],
        radius: f64,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
}

impl Primitive {
    fn distance_to_aabb(&self, center: [f64; 3], half: [f64; 3]) -> f64 {
        match *self {
            Self::Capsule { a, b, radius } => {
                segment_aabb_distance(a, b, center, half) - radius
            }
            Self::Sphere { center: p, radius } => {
                point_aabb_distance(p, center, half) - radius
            }
        }
    }

    fn distance_to_primitive(&self, other: &Primitive) -> f64 {
        match (*self, *other) {
            (
                Self::Capsule {
                    a: a0,
                    b: a1,
                    radius: ra,
                },
                Self::Capsule {
                    a: b0,
                    b: b1,
                    radius: rb,
                },
            ) => segment_segment_distance(a0, a1, b0, b1) - ra - rb,
            (
                Self::Sphere {
                    center: p,
                    radius: r,
                },
                Self::Capsule { a, b, radius: cr },
            )
            | (
                Self::Capsule { a, b, radius: cr },
                Self::Sphere {
                    center: p,
                    radius: r,
                },
            ) => segment_point_distance(a, b, p) - r - cr,
            (
                Self::Sphere {
                    center: a,
                    radius: ra,
                },
                Self::Sphere {
                    center: b,
                    radius: rb,
                },
            ) => distance3(a, b) - ra - rb,
        }
    }
}

fn arm_primitives(fk: &ArmFk) -> [Primitive; 4] {
    let shoulder = fk.joint_positions_m[0];
    let elbow = fk.joint_positions_m[3];
    let wrist_base = fk.joint_positions_m[4];
    let wrist_end = fk.joint_positions_m[6];
    [
        Primitive::Capsule {
            a: shoulder,
            b: elbow,
            radius: 0.036,
        },
        Primitive::Capsule {
            a: elbow,
            b: wrist_base,
            radius: 0.031,
        },
        Primitive::Capsule {
            a: wrist_base,
            b: wrist_end,
            radius: 0.028,
        },
        Primitive::Sphere {
            center: fk.palm_position_m,
            radius: 0.055,
        },
    ]
}

/// Cube-workspace palm targets for one hand.
pub fn workspace_targets(side: ArmSide) -> Vec<PalmTarget> {
    let s = side.x_sign();
    let down_forward = [0.0, 0.65, -0.76];
    let down = [0.0, 0.20, -0.98];
    let diag_front =
        normalize3([-s * 0.70, -0.70, 0.0]).unwrap_or([0.0, -1.0, 0.0]);
    let diag_back =
        normalize3([-s * 0.70, 0.70, 0.0]).unwrap_or([0.0, 1.0, 0.0]);
    vec![
        PalmTarget {
            name: "side_center",
            position_m: [s * 0.095, -0.12, 0.065],
            palm_normal: [-s, 0.0, 0.0],
            finger_direction: down_forward,
        },
        PalmTarget {
            name: "top_grasp",
            position_m: [s * 0.078, -0.12, 0.118],
            palm_normal: [0.0, 0.0, -1.0],
            finger_direction: [0.0, 1.0, 0.0],
        },
        PalmTarget {
            name: "front_corner",
            position_m: [s * 0.070, -0.065, 0.075],
            palm_normal: diag_front,
            finger_direction: down,
        },
        PalmTarget {
            name: "back_corner",
            position_m: [s * 0.070, -0.175, 0.075],
            palm_normal: diag_back,
            finger_direction: down,
        },
    ]
}

/// Run the full M2 IK reachability check for both hands.
pub fn verify_workspace_reachability(
    world: &World,
) -> Result<Vec<ArmIkSolution>, IkError> {
    let kinematics = ArmKinematics::from_model(world.model())?;
    let mut solutions = Vec::new();
    for side in ArmSide::ALL {
        let other_home = kinematics.home_pose(other_side(side));
        for target in workspace_targets(side) {
            let solution = kinematics.solve_ik(side, &target, None)?;
            if kinematics.torso_clearance(side, &solution.joint_positions_rad)
                <= 0.0
            {
                return Err(IkError::NotConverged {
                    side,
                    target: target.name.to_owned(),
                    position_error_m: solution.position_error_m,
                    orientation_error_rad: solution.orientation_error_rad,
                });
            }
            let (left_q, right_q) = match side {
                ArmSide::Left => (solution.joint_positions_rad, other_home),
                ArmSide::Right => (other_home, solution.joint_positions_rad),
            };
            if kinematics.arm_to_arm_clearance(&left_q, &right_q) <= 0.0 {
                return Err(IkError::NotConverged {
                    side,
                    target: target.name.to_owned(),
                    position_error_m: solution.position_error_m,
                    orientation_error_rad: solution.orientation_error_rad,
                });
            }
            solutions.push(solution);
        }
    }
    Ok(solutions)
}

fn other_side(side: ArmSide) -> ArmSide {
    match side {
        ArmSide::Left => ArmSide::Right,
        ArmSide::Right => ArmSide::Left,
    }
}

fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if norm == 0.0 {
        return identity3();
    }
    let [w, x, y, z] = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn axis_angle_mat3(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let Some(axis) = normalize3(axis) else {
        return identity3();
    };
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [
            t * axis[0] * axis[0] + c,
            t * axis[0] * axis[1] - s * axis[2],
            t * axis[0] * axis[2] + s * axis[1],
        ],
        [
            t * axis[0] * axis[1] + s * axis[2],
            t * axis[1] * axis[1] + c,
            t * axis[1] * axis[2] - s * axis[0],
        ],
        [
            t * axis[0] * axis[2] - s * axis[1],
            t * axis[1] * axis[2] + s * axis[0],
            t * axis[2] * axis[2] + c,
        ],
    ]
}

fn identity3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn columns3(x: [f64; 3], y: [f64; 3], z: [f64; 3]) -> [[f64; 3]; 3] {
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

fn mat3_mul(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = (0..3).map(|k| left[row][k] * right[k][col]).sum();
        }
    }
    out
}

fn transpose3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn rotation_error_vector(
    desired: [[f64; 3]; 3],
    current: [[f64; 3]; 3],
) -> [f64; 3] {
    let e = mat3_mul(desired, transpose3(current));
    let cos = ((e[0][0] + e[1][1] + e[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let angle = cos.acos();
    if angle < 1.0e-9 {
        return [0.0; 3];
    }
    let sin = angle.sin();
    if sin.abs() > 1.0e-6 {
        let scale = angle / (2.0 * sin);
        return [
            (e[2][1] - e[1][2]) * scale,
            (e[0][2] - e[2][0]) * scale,
            (e[1][0] - e[0][1]) * scale,
        ];
    }
    // Near pi: extract the axis from the diagonal.
    let diag = [e[0][0], e[1][1], e[2][2]];
    let max_index = if diag[0] >= diag[1] && diag[0] >= diag[2] {
        0
    } else if diag[1] >= diag[2] {
        1
    } else {
        2
    };
    let mut axis = [0.0; 3];
    axis[max_index] = ((diag[max_index] + 1.0) * 0.5).max(0.0).sqrt();
    if axis[max_index] > 1.0e-6 {
        for i in 0..3 {
            if i != max_index {
                axis[i] = (e[i][max_index] + e[max_index][i])
                    / (4.0 * axis[max_index]);
            }
        }
    }
    if let Some(unit) = normalize3(axis) {
        scale3(unit, angle)
    } else {
        [angle, 0.0, 0.0]
    }
}

fn solve_linear_6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot = col;
        let mut pivot_value = a[col][col].abs();
        for (row, values) in a.iter().enumerate().skip(col + 1) {
            let value = values[col].abs();
            if value > pivot_value {
                pivot = row;
                pivot_value = value;
            }
        }
        if pivot_value < 1.0e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diagonal = a[col][col];
        for row in (col + 1)..6 {
            let factor = a[row][col] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for k in col..6 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 6];
    for row in (0..6).rev() {
        let mut sum = b[row];
        for col in (row + 1)..6 {
            sum -= a[row][col] * x[col];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

fn segment_aabb_distance(
    a: [f64; 3],
    b: [f64; 3],
    center: [f64; 3],
    half: [f64; 3],
) -> f64 {
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..48 {
        let m1 = low + (high - low) / 3.0;
        let m2 = high - (high - low) / 3.0;
        let p1 = add3(a, scale3(sub3(b, a), m1));
        let p2 = add3(a, scale3(sub3(b, a), m2));
        let d1 = point_aabb_distance(p1, center, half);
        let d2 = point_aabb_distance(p2, center, half);
        if d1 <= d2 {
            high = m2;
        } else {
            low = m1;
        }
    }
    let t = 0.5 * (low + high);
    point_aabb_distance(add3(a, scale3(sub3(b, a), t)), center, half)
}

fn point_aabb_distance(p: [f64; 3], center: [f64; 3], half: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for axis in 0..3 {
        let delta = (p[axis] - center[axis]).abs() - half[axis];
        if delta > 0.0 {
            sum += delta * delta;
        }
    }
    sum.sqrt()
}

fn segment_point_distance(a: [f64; 3], b: [f64; 3], p: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let denom = dot3(ab, ab);
    let t = if denom <= 1.0e-18 {
        0.0
    } else {
        (dot3(sub3(p, a), ab) / denom).clamp(0.0, 1.0)
    };
    distance3(p, add3(a, scale3(ab, t)))
}

fn segment_segment_distance(
    p1: [f64; 3],
    q1: [f64; 3],
    p2: [f64; 3],
    q2: [f64; 3],
) -> f64 {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    let (mut s, mut t);
    if a <= 1.0e-12 && e <= 1.0e-12 {
        return distance3(p1, p2);
    }
    if a <= 1.0e-12 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = dot3(d1, r);
        if e <= 1.0e-12 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            s = if denom.abs() > 1.0e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    let c1 = add3(p1, scale3(d1, s));
    let c2 = add3(p2, scale3(d2, t));
    distance3(c1, c2)
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f64; 3], scale: f64) -> [f64; 3] {
    [a[0] * scale, a[1] * scale, a[2] * scale]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn norm7(v: [f64; 7]) -> f64 {
    v.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let norm = norm3(v);
    if norm.is_finite() && norm > 1.0e-12 {
        Some(scale3(v, 1.0 / norm))
    } else {
        None
    }
}

fn distance3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3(sub3(a, b))
}
