//! Safe MuJoCo world loading, stepping, and physical state extraction.

use std::{
    path::{Path, PathBuf},
    time::SystemTime,
};

use thiserror::Error;

use crate::{
    ffi::{
        ContactSample, INTEGRATOR_DISCRETE, JOINT_BALL, JOINT_FREE,
        JOINT_HINGE, MujocoData, MujocoModel,
    },
    rng::DeterministicRng,
    state::{
        ContactMetrics, ContactSummary, CubeState, HingeAngle, StateSnapshot,
    },
};

/// Errors returned while loading or driving a simulation world.
#[derive(Debug, Error)]
pub enum WorldError {
    /// MuJoCo could not load the MJCF scene.
    #[error("failed to load MuJoCo scene: {0}")]
    Load(String),
    /// MuJoCo could not allocate simulation data.
    #[error("failed to allocate MuJoCo data: {0}")]
    Data(String),
    /// The scene has no body named `core`.
    #[error("scene is missing required cube body `core`")]
    MissingCubeCore,
    /// The cube core has no free joint.
    #[error("cube core has no free joint")]
    MissingFreeJoint,
    /// The cube core does not have exactly 26 child cubelets.
    #[error("expected 26 cubelet bodies under `core`, found {0}")]
    UnexpectedCubeletCount(usize),
    /// The requested actuator name does not exist.
    #[error("unknown actuator `{0}`")]
    UnknownActuator(String),
    /// The requested actuator index is out of range.
    #[error("actuator index {index} out of range (nu={nu})")]
    ActuatorIndex {
        /// Requested index.
        index: usize,
        /// Number of controls in the model.
        nu: usize,
    },
    /// The requested body index is out of range.
    #[error("body index {0} out of range")]
    BodyIndex(usize),
}

/// Cube topology discovered from a loaded MuJoCo model.
#[derive(Debug, Clone)]
struct CubeLayout {
    core_body: usize,
    free_joint: usize,
    cubelet_bodies: Vec<usize>,
    center_hinges: Vec<usize>,
    ball_joints: Vec<usize>,
    cube_bodies: Vec<usize>,
}

impl CubeLayout {
    fn detect(model: &MujocoModel) -> Result<Self, WorldError> {
        let core_body =
            model.find_body("core").ok_or(WorldError::MissingCubeCore)?;

        let mut free_joint = None;
        let joint_count = model.body_jntnum(core_body).unwrap_or(0);
        if let Some(start) = model.body_jntadr(core_body) {
            for joint in start..start + joint_count {
                if model.joint_type(joint) == Some(JOINT_FREE) {
                    free_joint = Some(joint);
                    break;
                }
            }
        }
        let free_joint = free_joint.ok_or(WorldError::MissingFreeJoint)?;

        let mut cubelet_bodies = Vec::new();
        for body in 1..model.nbody() {
            if model.body_parent(body) == Some(core_body) {
                cubelet_bodies.push(body);
            }
        }
        if cubelet_bodies.len() != 26 {
            return Err(WorldError::UnexpectedCubeletCount(
                cubelet_bodies.len(),
            ));
        }

        let mut center_hinges = Vec::new();
        let mut ball_joints = Vec::new();
        for &body in &cubelet_bodies {
            let count = model.body_jntnum(body).unwrap_or(0);
            if let Some(start) = model.body_jntadr(body) {
                for joint in start..start + count {
                    match model.joint_type(joint) {
                        Some(JOINT_HINGE) => center_hinges.push(joint),
                        Some(JOINT_BALL) => ball_joints.push(joint),
                        _ => {}
                    }
                }
            }
        }

        let mut cube_bodies = Vec::with_capacity(1 + cubelet_bodies.len());
        cube_bodies.push(core_body);
        cube_bodies.extend_from_slice(&cubelet_bodies);

        Ok(Self {
            core_body,
            free_joint,
            cubelet_bodies,
            center_hinges,
            ball_joints,
            cube_bodies,
        })
    }
}

/// One loaded MuJoCo world, owned by a single thread.
pub struct World {
    scene_path: PathBuf,
    model: MujocoModel,
    data: MujocoData,
    cube: CubeLayout,
    seed: u64,
    rng: DeterministicRng,
    sequence: u64,
}

impl std::fmt::Debug for World {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("World")
            .field("scene_path", &self.scene_path)
            .field("seed", &self.seed)
            .field("sequence", &self.sequence)
            .field("sim_time", &self.data.time())
            .finish()
    }
}

impl World {
    /// Load a scene from `scene_path` and reset it to its initial state.
    pub fn load_scene(
        scene_path: impl AsRef<Path>,
        seed: u64,
    ) -> Result<Self, WorldError> {
        let scene_path = scene_path.as_ref().to_path_buf();
        let model =
            MujocoModel::load_xml(&scene_path).map_err(WorldError::Load)?;
        let cube = CubeLayout::detect(&model)?;
        let mut data = MujocoData::new(&model).map_err(WorldError::Data)?;
        data.reset(&model);
        Ok(Self {
            scene_path,
            model,
            data,
            cube,
            seed,
            rng: DeterministicRng::new(seed),
            sequence: 0,
        })
    }

    /// Path of the loaded scene.
    pub fn scene_path(&self) -> &Path {
        &self.scene_path
    }

    /// Deterministic run seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Deterministic generator seeded for this world.
    pub fn rng(&self) -> &DeterministicRng {
        &self.rng
    }

    /// Mutable deterministic generator for seeded setup.
    pub fn rng_mut(&mut self) -> &mut DeterministicRng {
        &mut self.rng
    }

    /// Number of physics steps since the last reset.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Read-only access to the compiled MuJoCo model.
    pub fn model(&self) -> &MujocoModel {
        &self.model
    }

    /// Read-only access to the MuJoCo data buffer.
    pub fn data(&self) -> &MujocoData {
        &self.data
    }

    /// Body id of the cube core.
    pub fn core_body_id(&self) -> usize {
        self.cube.core_body
    }

    /// Joint id of the cube free joint.
    pub fn free_joint_id(&self) -> usize {
        self.cube.free_joint
    }

    /// All 26 cubelet body ids.
    pub fn cubelet_body_ids(&self) -> &[usize] {
        &self.cube.cubelet_bodies
    }

    /// All cube body ids: core first, then the 26 cubelets.
    pub fn cube_body_ids(&self) -> &[usize] {
        &self.cube.cube_bodies
    }

    /// Center hinge joint ids (six faces).
    pub fn center_hinge_joint_ids(&self) -> &[usize] {
        &self.cube.center_hinges
    }

    /// Edge/corner ball joint ids (twenty).
    pub fn ball_joint_ids(&self) -> &[usize] {
        &self.cube.ball_joints
    }

    /// Reset simulation state, sequence, and deterministic RNG.
    pub fn reset(&mut self) {
        self.data.reset(&self.model);
        self.sequence = 0;
        self.rng = DeterministicRng::new(self.seed);
    }

    /// Advance one physics step.
    pub fn step(&mut self) {
        self.data.step(&self.model);
        self.sequence += 1;
    }

    /// Advance `steps` physics steps.
    pub fn step_n(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Set all actuator controls to zero.
    pub fn zero_controls(&mut self) {
        let nu = self.model.nu();
        for index in 0..nu {
            self.data.set_ctrl(&self.model, index, 0.0);
        }
    }

    /// Set an actuator control by name.
    pub fn set_actuator(
        &mut self,
        name: &str,
        value: f64,
    ) -> Result<(), WorldError> {
        let id = self
            .model
            .find_actuator(name)
            .ok_or_else(|| WorldError::UnknownActuator(name.to_owned()))?;
        self.data.set_ctrl(&self.model, id, value);
        Ok(())
    }

    /// Set an actuator control by index.
    pub fn set_actuator_by_id(
        &mut self,
        id: usize,
        value: f64,
    ) -> Result<(), WorldError> {
        let nu = self.model.nu();
        if id >= nu {
            return Err(WorldError::ActuatorIndex { index: id, nu });
        }
        self.data.set_ctrl(&self.model, id, value);
        Ok(())
    }

    /// Current actuator controls.
    pub fn controls(&self) -> &[f64] {
        self.data.ctrl(&self.model)
    }

    /// True when all physical state arrays contain only finite values.
    pub fn state_is_finite(&self) -> bool {
        let data = &self.data;
        let model = &self.model;
        data.time().is_finite()
            && data.qpos(model).iter().all(|v| v.is_finite())
            && data.qvel(model).iter().all(|v| v.is_finite())
            && data.xpos(model).iter().all(|v| v.is_finite())
            && data.xquat(model).iter().all(|v| v.is_finite())
            && data.xmat(model).iter().all(|v| v.is_finite())
            && data.xipos(model).iter().all(|v| v.is_finite())
            && data.ximat(model).iter().all(|v| v.is_finite())
    }

    /// Compact contact metrics for one-step checks.
    pub fn contact_metrics(&self) -> ContactMetrics {
        let contacts = self.data.contacts(&self.model);
        let mut metrics = ContactMetrics {
            total_contacts: contacts.len(),
            active_contacts: 0,
            max_penetration_m: 0.0,
            max_contact_force_n: 0.0,
            finite: self.state_is_finite(),
        };
        for contact in &contacts {
            metrics.finite &= contact_is_finite(contact);
            if contact.active {
                metrics.active_contacts += 1;
            }
            if contact.exclude == 0 && contact.dist < 0.0 {
                metrics.max_penetration_m =
                    metrics.max_penetration_m.max(-contact.dist);
            }
            if contact.active || contact.exclude == 0 {
                let force = force_magnitude(&contact.force);
                metrics.max_contact_force_n =
                    metrics.max_contact_force_n.max(force);
            }
        }
        metrics
    }

    /// Build a coherent snapshot of cube pose, velocity, contacts, and time.
    pub fn snapshot(&self) -> StateSnapshot {
        let model = &self.model;
        let data = &self.data;
        let core = self.cube.core_body;

        let position = data.body_position(model, core).unwrap_or([f64::NAN; 3]);
        let orientation = data
            .body_orientation_quat(model, core)
            .unwrap_or([f64::NAN; 4]);
        let velocity = data.body_velocity(model, core).unwrap_or([0.0; 6]);

        let hinge_angles = self.hinge_angles_rad();
        let cube = CubeState {
            body_id: core,
            position_m: position,
            orientation_quat: orientation,
            linear_velocity_m_s: [velocity[3], velocity[4], velocity[5]],
            angular_velocity_rad_s: [velocity[0], velocity[1], velocity[2]],
            hinge_angles,
        };

        let raw_contacts = data.contacts(model);
        let mut contacts = Vec::new();
        let mut active_contacts = 0;
        let mut max_penetration_m: f64 = 0.0;
        let mut max_contact_force_n: f64 = 0.0;
        let mut finite = state_snapshot_finite(&cube, data.time());

        for raw in &raw_contacts {
            finite &= contact_is_finite(raw);
            if raw.active {
                active_contacts += 1;
            }
            if raw.exclude == 0 && raw.dist < 0.0 {
                max_penetration_m = max_penetration_m.max(-raw.dist);
            }
            if raw.active || raw.exclude == 0 {
                max_contact_force_n =
                    max_contact_force_n.max(force_magnitude(&raw.force));
            }
            if raw.active {
                let normal_force = raw.force[0].abs();
                contacts.push(ContactSummary {
                    body1: raw
                        .geom1
                        .and_then(|g| model.geom_bodyid(g))
                        .and_then(|b| model.body_name(b)),
                    body2: raw
                        .geom2
                        .and_then(|g| model.geom_bodyid(g))
                        .and_then(|b| model.body_name(b)),
                    geom1: raw.geom1.and_then(|g| model.geom_name(g)),
                    geom2: raw.geom2.and_then(|g| model.geom_name(g)),
                    dist_m: raw.dist,
                    pos_m: raw.pos,
                    normal: raw.normal,
                    normal_force_n: normal_force,
                    total_force_n: force_magnitude(&raw.force),
                });
            }
        }

        StateSnapshot {
            sequence: self.sequence,
            sim_time: data.time(),
            cube,
            contacts,
            total_contacts: raw_contacts.len(),
            active_contacts,
            max_penetration_m,
            max_contact_force_n,
            finite,
        }
    }

    /// Angles of the six center hinge joints in radians.
    pub fn hinge_angles_rad(&self) -> Vec<HingeAngle> {
        let mut result = Vec::with_capacity(self.cube.center_hinges.len());
        let qpos = self.data.qpos(&self.model);
        for &joint in &self.cube.center_hinges {
            let Some(adr) = self.model.joint_qposadr(joint) else {
                continue;
            };
            let name = self
                .model
                .joint_name(joint)
                .unwrap_or_else(|| format!("joint_{joint}"));
            result.push(HingeAngle {
                joint_id: joint,
                name,
                angle_rad: qpos.get(adr).copied().unwrap_or(f64::NAN),
            });
        }
        result
    }

    /// Total mass of the cube bodies in kilograms.
    pub fn cube_mass_kg(&self) -> f64 {
        self.cube
            .cube_bodies
            .iter()
            .filter_map(|&body| self.model.body_mass(body))
            .sum()
    }

    /// Whole-cube inertia tensor about the cube center (kg m^2).
    pub fn cube_inertia_kg_m2(&self) -> [[f64; 3]; 3] {
        let mut total = [[0.0_f64; 3]; 3];
        let Some(center) =
            self.data.body_position(&self.model, self.cube.core_body)
        else {
            return total;
        };
        for &body in &self.cube.cube_bodies {
            let mass = self.model.body_mass(body).unwrap_or(0.0);
            let inertia = self.model.body_inertia(body).unwrap_or([0.0; 3]);
            let rotation = self
                .data
                .body_inertia_rotation(&self.model, body)
                .unwrap_or(identity3());
            for row in 0..3 {
                for col in 0..3 {
                    let mut value = 0.0;
                    for k in 0..3 {
                        value +=
                            rotation[row][k] * inertia[k] * rotation[col][k];
                    }
                    total[row][col] += value;
                }
            }
            let com = self
                .data
                .body_com_position(&self.model, body)
                .unwrap_or(center);
            let offset =
                [com[0] - center[0], com[1] - center[1], com[2] - center[2]];
            let radius_sq = offset[0] * offset[0]
                + offset[1] * offset[1]
                + offset[2] * offset[2];
            for row in 0..3 {
                for col in 0..3 {
                    let delta = if row == col { radius_sq } else { 0.0 };
                    total[row][col] +=
                        mass * (delta - offset[row] * offset[col]);
                }
            }
        }
        total
    }

    /// World-space extent of the cube's outer collision hulls (m).
    pub fn cube_collision_extent_m(&self) -> [f64; 3] {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut found = false;

        for &body in &self.cube.cube_bodies {
            let Some(count) = self.model.body_geomnum(body) else {
                continue;
            };
            let Some(start) = self.model.body_geomadr(body) else {
                continue;
            };
            for geom in start..start + count {
                if self.model.geom_group(geom) != Some(3) {
                    continue;
                }
                let Some(pos) = self.data.geom_position(&self.model, geom)
                else {
                    continue;
                };
                let Some(rot) = self.data.geom_rotation(&self.model, geom)
                else {
                    continue;
                };
                let points: Vec<[f64; 3]> = if self.model.geom_type(geom)
                    == Some(crate::ffi::GEOM_MESH)
                    && let Some(mesh) = self.model.geom_dataid(geom)
                    && let Some(vertices) = self.model.mesh_vertices(mesh)
                {
                    vertices
                } else {
                    let Some(aabb) = self.model.geom_aabb(geom) else {
                        continue;
                    };
                    let center = aabb_center(&aabb);
                    let half = aabb_half(&aabb);
                    (0..8)
                        .map(|corner| {
                            [
                                center[0]
                                    + if corner & 1 == 0 {
                                        -half[0]
                                    } else {
                                        half[0]
                                    },
                                center[1]
                                    + if corner & 2 == 0 {
                                        -half[1]
                                    } else {
                                        half[1]
                                    },
                                center[2]
                                    + if corner & 4 == 0 {
                                        -half[2]
                                    } else {
                                        half[2]
                                    },
                            ]
                        })
                        .collect()
                };
                found = true;
                for point in points {
                    let world = [
                        pos[0]
                            + rot[0][0] * point[0]
                            + rot[0][1] * point[1]
                            + rot[0][2] * point[2],
                        pos[1]
                            + rot[1][0] * point[0]
                            + rot[1][1] * point[1]
                            + rot[1][2] * point[2],
                        pos[2]
                            + rot[2][0] * point[0]
                            + rot[2][1] * point[1]
                            + rot[2][2] * point[2],
                    ];
                    for axis in 0..3 {
                        min[axis] = min[axis].min(world[axis]);
                        max[axis] = max[axis].max(world[axis]);
                    }
                }
            }
        }

        if found {
            [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
        } else {
            [0.0; 3]
        }
    }

    /// Maximum rotation of any cubelet relative to the cube core in radians.
    pub fn max_cubelet_rotation_rad(&self) -> f64 {
        let Some(core_rot) =
            self.data.body_rotation(&self.model, self.cube.core_body)
        else {
            return f64::NAN;
        };
        let mut max_angle: f64 = 0.0;
        for &body in &self.cube.cubelet_bodies {
            let Some(body_rot) = self.data.body_rotation(&self.model, body)
            else {
                continue;
            };
            let relative = multiply3(transpose3(core_rot), body_rot);
            let trace = relative[0][0] + relative[1][1] + relative[2][2];
            let angle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
            if angle.is_finite() {
                max_angle = max_angle.max(angle);
            } else {
                return f64::NAN;
            }
        }
        max_angle
    }

    /// Check that the cube/table no-cheat structural invariants hold for this
    /// world.
    pub fn audit_runtime_scene(&self) -> SceneAudit {
        let model = &self.model;
        let cube_bodies: std::collections::BTreeSet<usize> =
            self.cube.cube_bodies.iter().copied().collect();
        let mut non_cube_jointed_bodies = 0usize;
        for body in 1..model.nbody() {
            if !cube_bodies.contains(&body)
                && model.body_jntnum(body).unwrap_or(0) > 0
            {
                non_cube_jointed_bodies += 1;
            }
        }
        let free_joint_type = model.joint_type(self.cube.free_joint);
        let center_hinges = self.cube.center_hinges.len();
        let ball_joints = self.cube.ball_joints.len();
        let cubelets = self.cube.cubelet_bodies.len();
        let table_bodies: Vec<String> = (1..model.nbody())
            .filter(|body| !cube_bodies.contains(body))
            .filter_map(|body| model.body_name(body))
            .collect();
        let cube_actuators = (0..model.nactuator())
            .filter(|&actuator| {
                model
                    .actuator_joint(actuator)
                    .and_then(|joint| model.joint_bodyid(joint))
                    .is_some_and(|body| cube_bodies.contains(&body))
            })
            .count();

        SceneAudit {
            actuators: model.nactuator(),
            controls: model.nu(),
            cube_actuators,
            free_joint_present: free_joint_type == Some(JOINT_FREE),
            cubelets,
            center_hinges,
            ball_joints,
            non_cube_jointed_bodies,
            table_bodies,
            timestep_s: model.timestep(),
            integrator: model.integrator(),
            cone: model.cone(),
        }
    }
}

/// Structural no-cheat audit of a runtime scene.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneAudit {
    /// Total model actuators (must be 0 for runtime scenes).
    pub actuators: usize,
    /// Total scalar controls (must be 0 for runtime scenes).
    pub controls: usize,
    /// Actuators attached to cube joints (must always be 0).
    pub cube_actuators: usize,
    /// Whether the cube core has a free joint.
    pub free_joint_present: bool,
    /// Number of cubelet bodies.
    pub cubelets: usize,
    /// Number of center hinge joints.
    pub center_hinges: usize,
    /// Number of edge/corner ball joints.
    pub ball_joints: usize,
    /// Number of non-cube bodies that carry joints.
    pub non_cube_jointed_bodies: usize,
    /// Names of bodies outside the cube (table/floor, etc.).
    pub table_bodies: Vec<String>,
    /// Physics timestep.
    pub timestep_s: f64,
    /// Integrator enum.
    pub integrator: i32,
    /// Friction cone enum.
    pub cone: i32,
}

impl SceneAudit {
    /// True when no actuator is attached to a cube joint.
    pub fn cube_is_motor_free(&self) -> bool {
        self.cube_actuators == 0
    }

    /// True when the scene satisfies the M1 runtime no-cheat contract.
    pub fn passes_runtime_contract(&self) -> bool {
        self.actuators == 0
            && self.controls == 0
            && self.cube_actuators == 0
            && self.free_joint_present
            && self.cubelets == 26
            && self.center_hinges == 6
            && self.ball_joints == 20
            && self.non_cube_jointed_bodies == 0
            && (self.timestep_s - 0.002).abs() < 1e-12
            && self.integrator == INTEGRATOR_DISCRETE
            && self.cone == crate::ffi::CONE_ELLIPTIC
    }
}

/// Run a 60-second (or custom duration) 500 Hz rest/stability check.
#[derive(Debug, Clone, PartialEq)]
pub struct StabilityReport {
    /// Simulation duration in seconds.
    pub duration_s: f64,
    /// Number of physics steps executed.
    pub steps: usize,
    /// Final snapshot.
    pub final_snapshot: StateSnapshot,
    /// Cube position drift from start to end (m).
    pub position_drift_m: f64,
    /// Cube orientation drift from start to end (deg).
    pub orientation_drift_deg: f64,
    /// Maximum cubelet rotation relative to the core during the run (deg).
    pub max_cubelet_rotation_deg: f64,
    /// Maximum center hinge angle magnitude during the run (rad).
    pub max_hinge_angle_rad: f64,
    /// Maximum penetration seen during the run (m).
    pub max_penetration_m: f64,
    /// Maximum active contact force seen during the run (N).
    pub max_contact_force_n: f64,
    /// Maximum detected contacts seen in one step.
    pub max_total_contacts: usize,
    /// Maximum active contacts seen in one step.
    pub max_active_contacts: usize,
    /// True when all values stayed finite for every step.
    pub all_finite: bool,
    /// Wall-clock duration of the run in milliseconds.
    pub wall_time_ms: f64,
}

impl StabilityReport {
    /// True when every stability check passes the specified limits.
    pub fn passes(
        &self,
        position_limit_m: f64,
        orientation_limit_deg: f64,
        cubelet_limit_deg: f64,
        hinge_limit_rad: f64,
        penetration_limit_m: f64,
    ) -> bool {
        self.final_snapshot.finite
            && self.position_drift_m <= position_limit_m
            && self.orientation_drift_deg <= orientation_limit_deg
            && self.max_cubelet_rotation_deg <= cubelet_limit_deg
            && self.max_hinge_angle_rad <= hinge_limit_rad
            && self.max_penetration_m <= penetration_limit_m
    }

    /// True when every stability check passes the documented M1 limits.
    pub fn passes_documented_limits(&self) -> bool {
        self.all_finite
            && self.passes(
                crate::stability_limits::POSITION_DRIFT_M,
                crate::stability_limits::ORIENTATION_DRIFT_DEG,
                crate::stability_limits::CUBELET_ROTATION_DEG,
                crate::stability_limits::HINGE_ANGLE_RAD,
                crate::stability_limits::PENETRATION_M,
            )
    }
}

impl World {
    /// Step at the model rate for `duration_s` seconds and collect rest
    /// metrics.
    pub fn run_stability_check(&mut self, duration_s: f64) -> StabilityReport {
        self.reset();
        let start_wall = SystemTime::now();
        let start_snapshot = self.snapshot();
        let start_pos = start_snapshot.cube.position_m;
        let start_quat = start_snapshot.cube.orientation_quat;

        let timestep = self.model.timestep();
        let steps = if timestep > 0.0 && duration_s > 0.0 {
            (duration_s / timestep).round() as usize
        } else {
            0
        };

        let mut all_finite = start_snapshot.finite;
        let mut max_cubelet_rotation_deg: f64 = 0.0;
        let mut max_hinge_angle_rad: f64 = 0.0;
        let mut max_penetration_m: f64 = start_snapshot.max_penetration_m;
        let mut max_contact_force_n: f64 = start_snapshot.max_contact_force_n;
        let mut max_total_contacts = start_snapshot.total_contacts;
        let mut max_active_contacts = start_snapshot.active_contacts;

        for _ in 0..steps {
            self.step();
            all_finite &= self.state_is_finite();
            let metrics = self.contact_metrics();
            all_finite &= metrics.finite;
            max_penetration_m =
                max_penetration_m.max(metrics.max_penetration_m);
            max_contact_force_n =
                max_contact_force_n.max(metrics.max_contact_force_n);
            max_total_contacts = max_total_contacts.max(metrics.total_contacts);
            max_active_contacts =
                max_active_contacts.max(metrics.active_contacts);

            let cubelet_deg = self.max_cubelet_rotation_rad().to_degrees();
            if cubelet_deg.is_finite() {
                max_cubelet_rotation_deg =
                    max_cubelet_rotation_deg.max(cubelet_deg);
            } else {
                all_finite = false;
            }
            for hinge in self.hinge_angles_rad() {
                let angle = hinge.angle_rad.abs();
                if angle.is_finite() {
                    max_hinge_angle_rad = max_hinge_angle_rad.max(angle);
                } else {
                    all_finite = false;
                }
            }
        }

        let final_snapshot = self.snapshot();
        all_finite &= final_snapshot.finite;
        let position_drift_m =
            distance3(start_pos, final_snapshot.cube.position_m);
        let orientation_drift_deg = quaternion_angle_rad(
            start_quat,
            final_snapshot.cube.orientation_quat,
        )
        .to_degrees();
        let wall_time_ms = start_wall
            .elapsed()
            .map(|duration| duration.as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        StabilityReport {
            duration_s: steps as f64 * timestep,
            steps,
            final_snapshot,
            position_drift_m,
            orientation_drift_deg,
            max_cubelet_rotation_deg,
            max_hinge_angle_rad,
            max_penetration_m,
            max_contact_force_n,
            max_total_contacts,
            max_active_contacts,
            all_finite,
            wall_time_ms,
        }
    }
}

fn contact_is_finite(contact: &ContactSample) -> bool {
    contact.dist.is_finite()
        && contact.pos.iter().all(|v| v.is_finite())
        && contact.normal.iter().all(|v| v.is_finite())
        && contact.force.iter().all(|v| v.is_finite())
}

fn force_magnitude(force: &[f64; 6]) -> f64 {
    let linear_sq =
        force[0] * force[0] + force[1] * force[1] + force[2] * force[2];
    linear_sq.sqrt()
}

fn state_snapshot_finite(cube: &CubeState, time: f64) -> bool {
    time.is_finite()
        && cube.position_m.iter().all(|v| v.is_finite())
        && cube.orientation_quat.iter().all(|v| v.is_finite())
        && cube.linear_velocity_m_s.iter().all(|v| v.is_finite())
        && cube.angular_velocity_rad_s.iter().all(|v| v.is_finite())
        && cube
            .hinge_angles
            .iter()
            .all(|hinge| hinge.angle_rad.is_finite())
}

fn identity3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn transpose3(matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn multiply3(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = (0..3).map(|k| left[row][k] * right[k][col]).sum();
        }
    }
    out
}

fn distance3(left: [f64; 3], right: [f64; 3]) -> f64 {
    let dx = left[0] - right[0];
    let dy = left[1] - right[1];
    let dz = left[2] - right[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn quaternion_angle_rad(first: [f64; 4], second: [f64; 4]) -> f64 {
    let norm1 = (first[0] * first[0]
        + first[1] * first[1]
        + first[2] * first[2]
        + first[3] * first[3])
        .sqrt();
    let norm2 = (second[0] * second[0]
        + second[1] * second[1]
        + second[2] * second[2]
        + second[3] * second[3])
        .sqrt();
    if norm1 == 0.0 || norm2 == 0.0 {
        return f64::NAN;
    }
    let dot = (first[0] * second[0]
        + first[1] * second[1]
        + first[2] * second[2]
        + first[3] * second[3])
        / (norm1 * norm2);
    (2.0 * dot.abs().clamp(-1.0, 1.0).acos()).abs()
}

fn aabb_center(aabb: &[f64; 6]) -> [f64; 3] {
    [aabb[0], aabb[1], aabb[2]]
}

fn aabb_half(aabb: &[f64; 6]) -> [f64; 3] {
    [aabb[3], aabb[4], aabb[5]]
}
