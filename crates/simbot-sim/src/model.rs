//! Safe MuJoCo world loading, stepping, and physical state extraction.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

use thiserror::Error;

use crate::{
    ffi::{
        BIAS_AFFINE, ContactSample, INTEGRATOR_DISCRETE, JOINT_BALL,
        JOINT_FREE, JOINT_HINGE, MujocoData, MujocoModel, MujocoSnapshot,
    },
    ik::{ArmKinematics, ArmSide},
    rng::DeterministicRng,
    state::{
        ActuatorForceState, ContactMetrics, ContactSummary, CubeState,
        EndEffectorState, HingeAngle, JointState, JointTorqueState, RobotState,
        StateSnapshot,
    },
};
use simbot_core::deepseek::protocol::Face;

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
    /// Model-derived arm kinematics could not be initialized.
    #[error("failed to initialize robot kinematics: {0}")]
    Kinematics(String),
    /// Control vector length does not match the model.
    #[error("expected {expected} actuator controls, got {actual}")]
    ControlCount {
        /// Number of controls in the model.
        expected: usize,
        /// Number supplied.
        actual: usize,
    },
    /// A control target was NaN or infinite.
    #[error("actuator `{name}` received a non-finite control value")]
    NonFiniteControl {
        /// Actuator name.
        name: String,
    },
    /// Cube scrambling was requested after the world had stepped.
    #[error("cube scramble must happen before stepping (sequence={0})")]
    ScrambleAfterStepping(u64),
    /// Cube scramble setup could not be applied.
    #[error("failed to apply cube scramble: {0}")]
    Scramble(String),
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
    model: Arc<MujocoModel>,
    data: MujocoData,
    cube: CubeLayout,
    kinematics: Option<ArmKinematics>,
    seed: u64,
    rng: DeterministicRng,
    sequence: u64,
    control_writes: u64,
    setup_qpos_writes: u64,
    qpos_writes: u64,
    qvel_writes: u64,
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
        let model = Arc::new(
            MujocoModel::load_xml(&scene_path).map_err(WorldError::Load)?,
        );
        let cube = CubeLayout::detect(&model)?;
        let mut data = MujocoData::new(&model).map_err(WorldError::Data)?;
        if let Some(home) = model.find_keyframe("home") {
            data.reset_keyframe(&model, home);
        } else {
            data.reset(&model);
        }
        let kinematics =
            if model.find_body("robot_base").is_some() {
                Some(ArmKinematics::from_model(&model).map_err(|error| {
                    WorldError::Kinematics(error.to_string())
                })?)
            } else {
                None
            };
        Ok(Self {
            scene_path,
            model,
            data,
            cube,
            kinematics,
            seed,
            rng: DeterministicRng::new(seed),
            sequence: 0,
            control_writes: 0,
            setup_qpos_writes: 0,
            qpos_writes: 0,
            qvel_writes: 0,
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

    /// Number of accepted control-vector writes through the sole world path.
    pub fn control_write_count(&self) -> u64 {
        self.control_writes
    }

    /// Number of direct generalized-position writes during runtime control
    /// (always zero). Setup-only scramble writes are counted separately by
    /// [`Self::setup_qpos_write_count`].
    pub fn qpos_write_count(&self) -> u64 {
        self.qpos_writes
    }

    /// Number of direct generalized-position writes used for one-time scene
    /// setup before the first step. These are not runtime-control writes.
    pub fn setup_qpos_write_count(&self) -> u64 {
        self.setup_qpos_writes
    }

    /// Number of direct generalized-velocity writes (always zero in runtime
    /// control). `World` exposes no mutable `qvel` API, so this is a static
    /// API-audit field rather than live write instrumentation.
    pub fn qvel_write_count(&self) -> u64 {
        self.qvel_writes
    }

    /// Read-only access to the compiled MuJoCo model.
    pub fn model(&self) -> &MujocoModel {
        self.model.as_ref()
    }

    /// Clone the immutable shared model handle.
    pub fn model_arc(&self) -> Arc<MujocoModel> {
        Arc::clone(&self.model)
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
        if let Some(home) = self.model.find_keyframe("home") {
            self.data.reset_keyframe(&self.model, home);
        } else {
            self.data.reset(&self.model);
        }
        self.sequence = 0;
        self.rng = DeterministicRng::new(self.seed);
    }

    /// Apply a deterministic legal scramble before the first physics step.
    ///
    /// The cube stays at its home position and orientation. Only the 26
    /// cubelet joint positions are initialized, which is counted separately
    /// from runtime-control `qpos` writes.
    pub(crate) fn scramble_cube_for_setup(
        &mut self,
        seed: u64,
    ) -> Result<crate::scramble::CubeScramble, WorldError> {
        if self.sequence != 0 {
            return Err(WorldError::ScrambleAfterStepping(self.sequence));
        }
        let scrambled = crate::scramble::scramble_joint_targets(
            &self.model,
            &self.cube.cubelet_bodies,
            seed,
            crate::scramble::DEFAULT_SCRAMBLE_MOVES,
        )
        .map_err(|error| WorldError::Scramble(error.to_string()))?;
        self.apply_scrambled_cube(scrambled)
    }

    fn apply_scrambled_cube(
        &mut self,
        scrambled: crate::scramble::ScrambledCube,
    ) -> Result<crate::scramble::CubeScramble, WorldError> {
        for (joint, values) in &scrambled.joints {
            self.data
                .set_joint_qpos_for_setup(&self.model, *joint, values)
                .map_err(WorldError::Scramble)?;
        }
        self.data.forward(&self.model);
        self.setup_qpos_writes = self
            .setup_qpos_writes
            .saturating_add(scrambled.joints.len() as u64);
        Ok(scrambled.scramble)
    }

    #[cfg(test)]
    pub(crate) fn apply_scramble_moves_for_test(
        &mut self,
        moves: &[simbot_core::deepseek::protocol::CubeMove],
    ) -> Result<(), WorldError> {
        if self.sequence != 0 {
            return Err(WorldError::ScrambleAfterStepping(self.sequence));
        }
        let scrambled = crate::scramble::joint_targets_for_moves(
            &self.model,
            &self.cube.cubelet_bodies,
            moves,
        )
        .map_err(|error| WorldError::Scramble(error.to_string()))?;
        self.apply_scrambled_cube(scrambled)?;
        Ok(())
    }

    /// Home configuration from the `home` keyframe, when present.
    pub fn home_qpos(&self) -> Option<Vec<f64>> {
        let key = self.model.find_keyframe("home")?;
        self.model.keyframe_qpos(key)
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
        let controls = vec![0.0; self.model.nu()];
        let _ = self.write_controls(&controls);
    }

    /// Write one complete actuator control vector.
    ///
    /// This is the sole low-level `data.ctrl` write path used by the control
    /// loop and legacy composition-root helpers. The control loop calls it
    /// exactly once per tick after policy and safety filtering.
    pub fn write_controls(
        &mut self,
        controls: &[f64],
    ) -> Result<(), WorldError> {
        let expected = self.model.nu();
        if controls.len() != expected {
            return Err(WorldError::ControlCount {
                expected,
                actual: controls.len(),
            });
        }
        for (index, &value) in controls.iter().enumerate() {
            if !value.is_finite() {
                return Err(WorldError::NonFiniteControl {
                    name: self
                        .model
                        .actuator_name(index)
                        .unwrap_or_else(|| format!("actuator_{index}")),
                });
            }
        }
        for (index, &value) in controls.iter().enumerate() {
            self.data.set_ctrl(&self.model, index, value);
        }
        self.control_writes = self.control_writes.saturating_add(1);
        Ok(())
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
        let mut controls = self.controls().to_vec();
        controls[id] = value;
        self.write_controls(&controls)?;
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
        let mut controls = self.controls().to_vec();
        controls[id] = value;
        self.write_controls(&controls)?;
        Ok(())
    }

    /// Current actuator controls.
    pub fn controls(&self) -> &[f64] {
        self.data.ctrl(&self.model)
    }

    /// True when the loaded scene contains the simbot robot.
    pub fn robot_present(&self) -> bool {
        self.model.find_body("robot_base").is_some()
    }

    /// Build the position-actuator control vector for the model home pose.
    pub fn home_controls(&self) -> Vec<f64> {
        let home = self.home_qpos();
        let qpos0 = if home.is_none() {
            Some(self.model.qpos0())
        } else {
            None
        };
        (0..self.model.nu())
            .map(|actuator| {
                if self.model.actuator_biastype(actuator) != Some(BIAS_AFFINE) {
                    return 0.0;
                }
                let Some(joint) = self.model.actuator_joint(actuator) else {
                    return 0.0;
                };
                let Some(qpos_adr) = self.model.joint_qposadr(joint) else {
                    return 0.0;
                };
                home.as_ref()
                    .and_then(|qpos| qpos.get(qpos_adr).copied())
                    .or_else(|| {
                        qpos0
                            .as_ref()
                            .and_then(|qpos| qpos.get(qpos_adr).copied())
                    })
                    .unwrap_or(0.0)
            })
            .collect()
    }

    /// Set every position actuator to its joint's reference (home) angle.
    ///
    /// This writes actuator controls only; it never writes `qpos` or `qvel`.
    pub fn apply_home_controls(&mut self) {
        let controls = self.home_controls();
        let _ = self.write_controls(&controls);
    }

    /// Hold the arms and hands at home while commanding a neck pose.
    pub fn set_neck_target(
        &mut self,
        pan_rad: f64,
        tilt_rad: f64,
    ) -> Result<(), WorldError> {
        let pan = self.model.find_actuator("neck_pan").ok_or_else(|| {
            WorldError::UnknownActuator("neck_pan".to_owned())
        })?;
        let tilt = self.model.find_actuator("neck_tilt").ok_or_else(|| {
            WorldError::UnknownActuator("neck_tilt".to_owned())
        })?;
        let mut controls = self.home_controls();
        controls[pan] = pan_rad;
        controls[tilt] = tilt_rad;
        self.write_controls(&controls)?;
        Ok(())
    }

    /// Measured `(pan, tilt)` neck angles in radians.
    pub fn neck_pose(&self) -> Option<(f64, f64)> {
        let pan = self.model.find_joint("neck_pan")?;
        let tilt = self.model.find_joint("neck_tilt")?;
        Some((
            self.data.joint_position(&self.model, pan)?,
            self.data.joint_position(&self.model, tilt)?,
        ))
    }

    /// Current scalar position and velocity of a named joint.
    pub fn joint_state(&self, name: &str) -> Option<JointState> {
        let joint = self.model.find_joint(name)?;
        Some(JointState {
            joint_id: joint,
            name: name.to_owned(),
            position_rad: self.data.joint_position(&self.model, joint)?,
            velocity_rad_s: self.data.joint_velocity(&self.model, joint)?,
        })
    }

    /// Copy the current model/data into an owned snapshot for off-thread
    /// rendering.
    pub fn render_snapshot(&self) -> Result<MujocoSnapshot, WorldError> {
        MujocoSnapshot::new(Arc::clone(&self.model), &self.data)
            .map_err(WorldError::Data)
    }

    /// Copy the current data into a snapshot paired with a dedicated,
    /// structurally identical immutable render model.
    ///
    /// The interactive viewer uses this so the physics model stays uniquely
    /// owned by the simulation thread and can be tuned safely.
    pub fn render_snapshot_with_model(
        &self,
        render_model: Arc<MujocoModel>,
    ) -> Result<MujocoSnapshot, WorldError> {
        MujocoSnapshot::new_visual(render_model, &self.model, &self.data)
            .map_err(WorldError::Data)
    }

    /// Set one geom's friction on the physics model.
    ///
    /// Returns `false` if the model is currently shared with a snapshot or the
    /// geom/friction values are invalid. The next physics step uses the new
    /// values; no `qpos`/`qvel` state is modified.
    pub fn set_geom_friction(
        &mut self,
        geom_id: usize,
        friction: [f64; 3],
    ) -> bool {
        let Some(model) = Arc::get_mut(&mut self.model) else {
            return false;
        };
        model.set_geom_friction(geom_id, friction)
    }

    fn is_robot_body_id(&self, body: usize) -> bool {
        self.model
            .find_body("robot_base")
            .is_some_and(|root| body_is_descendant(&self.model, body, root))
    }

    /// Scalar hinge joints belonging to the robot subtree.
    pub fn robot_joint_ids(&self) -> Vec<usize> {
        (0..self.model.njnt())
            .filter(|&joint| {
                self.model.joint_type(joint) == Some(JOINT_HINGE)
                    && self
                        .model
                        .joint_bodyid(joint)
                        .is_some_and(|body| self.is_robot_body_id(body))
            })
            .collect()
    }

    fn robot_joint_states(&self) -> Option<RobotState> {
        if !self.robot_present() {
            return None;
        }
        let mut joints = Vec::new();
        let mut gravity_bias_torques_nm = Vec::new();
        let mut neck_pan_rad = None;
        let mut neck_tilt_rad = None;
        for joint in self.robot_joint_ids() {
            let name = self
                .model
                .joint_name(joint)
                .unwrap_or_else(|| format!("joint_{joint}"));
            let position_rad = self
                .data
                .joint_position(&self.model, joint)
                .unwrap_or(f64::NAN);
            let velocity_rad_s = self
                .data
                .joint_velocity(&self.model, joint)
                .unwrap_or(f64::NAN);
            if name == "neck_pan" {
                neck_pan_rad = Some(position_rad);
            } else if name == "neck_tilt" {
                neck_tilt_rad = Some(position_rad);
            }
            let torque_nm = self
                .model
                .joint_dofadr(joint)
                .and_then(|dof| self.data.qfrc_bias(&self.model).get(dof))
                .copied()
                .unwrap_or(f64::NAN);
            joints.push(JointState {
                joint_id: joint,
                name: name.clone(),
                position_rad,
                velocity_rad_s,
            });
            gravity_bias_torques_nm.push(JointTorqueState {
                joint_id: joint,
                name,
                torque_nm,
            });
        }
        Some(RobotState {
            joints,
            neck_pan_rad,
            neck_tilt_rad,
            gravity_bias_torques_nm,
        })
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
            && data.qfrc_bias(model).iter().all(|v| v.is_finite())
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

        let robot = self.robot_joint_states();
        if let Some(robot) = &robot {
            finite &= robot.joints.iter().all(|joint| {
                joint.position_rad.is_finite()
                    && joint.velocity_rad_s.is_finite()
            });
            finite &= robot
                .gravity_bias_torques_nm
                .iter()
                .all(|torque| torque.torque_nm.is_finite());
        }

        let end_effectors = self.end_effector_states(robot.as_ref());
        finite &= end_effectors.iter().flatten().all(end_effector_is_finite);

        let actuator_forces = data
            .actuator_force(model)
            .iter()
            .enumerate()
            .map(|(actuator_id, &force_nm)| {
                finite &= force_nm.is_finite();
                ActuatorForceState {
                    actuator_id,
                    name: model
                        .actuator_name(actuator_id)
                        .unwrap_or_else(|| format!("actuator_{actuator_id}")),
                    force_nm,
                }
            })
            .collect();

        StateSnapshot {
            sequence: self.sequence,
            sim_time: data.time(),
            cube,
            robot,
            end_effectors,
            actuator_forces,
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
            let face = hinge_face(&name);
            result.push(HingeAngle {
                joint_id: joint,
                name,
                face,
                angle_rad: qpos.get(adr).copied().unwrap_or(f64::NAN),
            });
        }
        result
    }

    fn end_effector_states(
        &self,
        robot: Option<&RobotState>,
    ) -> [Option<EndEffectorState>; 2] {
        let (Some(robot), Some(kinematics)) = (robot, self.kinematics.as_ref())
        else {
            return [None, None];
        };
        let mut result = [None, None];
        for side in ArmSide::ALL {
            let body_names = [
                format!("{}_arm_shoulder_yaw", side.as_str()),
                format!("{}_arm_shoulder_pitch", side.as_str()),
                format!("{}_arm_shoulder_roll", side.as_str()),
                format!("{}_arm_elbow", side.as_str()),
                format!("{}_arm_forearm_roll", side.as_str()),
                format!("{}_arm_wrist_pitch", side.as_str()),
                format!("{}_arm_wrist_roll", side.as_str()),
            ];
            let mut positions = [0.0; 7];
            let mut complete = true;
            for (slot, name) in body_names.iter().enumerate() {
                match robot.joints.iter().find(|joint| joint.name == *name) {
                    Some(joint) => positions[slot] = joint.position_rad,
                    None => complete = false,
                }
            }
            if !complete {
                continue;
            }
            let fk = kinematics.forward(side, &positions);
            let rotation = fk.palm_rotation;
            result[side.index()] = Some(EndEffectorState {
                position_m: fk.palm_position_m,
                palm_normal: [rotation[0][1], rotation[1][1], rotation[2][1]],
                finger_direction: [
                    -rotation[0][2],
                    -rotation[1][2],
                    -rotation[2][2],
                ],
                palm_rotation: rotation,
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

    /// Check that the cube/table/robot no-cheat structural invariants hold for
    /// this world.
    pub fn audit_runtime_scene(&self) -> SceneAudit {
        let model = &self.model;
        let cube_bodies: BTreeSet<usize> =
            self.cube.cube_bodies.iter().copied().collect();
        let robot_root = model.find_body("robot_base");
        let is_robot = |body: usize| {
            robot_root.is_some_and(|root| body_is_descendant(model, body, root))
        };

        let mut non_cube_jointed_bodies = 0usize;
        let mut robot_bodies = 0usize;
        let mut robot_jointed_bodies = 0usize;
        let mut table_bodies = Vec::new();
        for body in 1..model.nbody() {
            if cube_bodies.contains(&body) {
                continue;
            }
            let jointed = model.body_jntnum(body).unwrap_or(0) > 0;
            if is_robot(body) {
                robot_bodies += 1;
                if jointed {
                    robot_jointed_bodies += 1;
                }
            } else {
                if jointed {
                    non_cube_jointed_bodies += 1;
                }
                if let Some(name) = model.body_name(body) {
                    table_bodies.push(name);
                }
            }
        }

        let free_joint_type = model.joint_type(self.cube.free_joint);
        let center_hinges = self.cube.center_hinges.len();
        let ball_joints = self.cube.ball_joints.len();
        let cubelets = self.cube.cubelet_bodies.len();

        let mut cube_actuators = 0usize;
        let mut robot_actuators = 0usize;
        let mut environment_actuators = 0usize;
        for actuator in 0..model.nactuator() {
            let body = model
                .actuator_joint(actuator)
                .and_then(|joint| model.joint_bodyid(joint));
            if let Some(body) = body {
                if cube_bodies.contains(&body) {
                    cube_actuators += 1;
                } else if is_robot(body) {
                    robot_actuators += 1;
                } else {
                    environment_actuators += 1;
                }
            } else {
                environment_actuators += 1;
            }
        }

        let mut cube_excludes = 0usize;
        for exclude in 0..model.nexclude() {
            if let Some((first, second)) = model.exclude_body_pair(exclude)
                && cube_bodies.contains(&first)
                && cube_bodies.contains(&second)
            {
                cube_excludes += 1;
            }
        }

        SceneAudit {
            actuators: model.nactuator(),
            controls: model.nu(),
            cube_actuators,
            robot_actuators,
            environment_actuators,
            free_joint_present: free_joint_type == Some(JOINT_FREE),
            cubelets,
            center_hinges,
            ball_joints,
            cube_excludes,
            non_cube_jointed_bodies,
            robot_bodies,
            robot_jointed_bodies,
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
    /// Total model actuators.
    pub actuators: usize,
    /// Total scalar controls.
    pub controls: usize,
    /// Actuators attached to cube joints (must always be 0).
    pub cube_actuators: usize,
    /// Actuators attached to robot joints (allowed).
    pub robot_actuators: usize,
    /// Actuators attached to passive environment bodies or unattached.
    pub environment_actuators: usize,
    /// Whether the cube core has a free joint.
    pub free_joint_present: bool,
    /// Number of cubelet bodies.
    pub cubelets: usize,
    /// Number of center hinge joints.
    pub center_hinges: usize,
    /// Number of edge/corner ball joints.
    pub ball_joints: usize,
    /// Number of explicit cube-cube body-pair excludes (12 official pairs).
    pub cube_excludes: usize,
    /// Number of non-cube, non-robot bodies that carry joints.
    pub non_cube_jointed_bodies: usize,
    /// Number of bodies in the robot subtree.
    pub robot_bodies: usize,
    /// Number of robot bodies that carry joints.
    pub robot_jointed_bodies: usize,
    /// Names of bodies outside the cube and robot (table/floor, etc.).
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

    /// True when the passive environment (table/floor) has no joints or
    /// actuators.
    pub fn environment_is_passive(&self) -> bool {
        self.non_cube_jointed_bodies == 0 && self.environment_actuators == 0
    }

    /// True when all actuators belong to the robot (and zero in cube-only
    /// scenes).
    pub fn actuators_are_robot_only(&self) -> bool {
        self.actuators == self.robot_actuators
    }

    /// True when the scene satisfies the M1/M2 runtime no-cheat contract.
    pub fn passes_runtime_contract(&self) -> bool {
        self.cube_actuators == 0
            && self.environment_actuators == 0
            && self.actuators == self.robot_actuators
            && self.free_joint_present
            && self.cubelets == 26
            && self.center_hinges == 6
            && self.ball_joints == 20
            && self.cube_excludes == 12
            && self.non_cube_jointed_bodies == 0
            && (self.timestep_s - 0.002).abs() < 1e-12
            && self.integrator == INTEGRATOR_DISCRETE
            && self.cone == crate::ffi::CONE_ELLIPTIC
    }
}

/// One robot camera reported by topology inspection.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraInfo {
    /// Camera id.
    pub id: usize,
    /// Camera name.
    pub name: String,
    /// Body the camera is attached to.
    pub body: String,
    /// Vertical field of view (degrees).
    pub fovy_deg: f64,
    /// Horizontal field of view at the 640x480 capture aspect (degrees).
    pub horizontal_fov_deg: f64,
    /// Camera world position at the current state (m).
    pub position_m: [f64; 3],
}

/// Robot morphology discovered from a loaded runtime scene.
#[derive(Debug, Clone, PartialEq)]
pub struct RobotTopology {
    /// Number of arm subtrees found.
    pub arms: usize,
    /// DoF count for each arm (excluding the hand).
    pub arm_dofs: Vec<usize>,
    /// Number of hand subtrees found.
    pub hands: usize,
    /// DoF count for each hand.
    pub hand_dofs: Vec<usize>,
    /// Number of articulated digits (fingers + thumb) per hand.
    pub digits_per_hand: Vec<usize>,
    /// Number of neck/head joints.
    pub neck_dofs: usize,
    /// All cameras in the scene.
    pub cameras: Vec<CameraInfo>,
    /// Stereo baseline between the two eyes (m).
    pub camera_baseline_m: f64,
}

impl RobotTopology {
    /// True when the robot satisfies the M2 morphology contract.
    pub fn passes_m2_contract(&self) -> bool {
        let camera_names: BTreeSet<&str> = self
            .cameras
            .iter()
            .map(|camera| camera.name.as_str())
            .collect();
        let expected_cameras: BTreeSet<&str> =
            crate::robot_spec::CAPTURE_CAMERAS.into_iter().collect();
        self.arms == 2
            && self.arm_dofs.len() == 2
            && self
                .arm_dofs
                .iter()
                .all(|&dofs| dofs == crate::robot_spec::ARM_DOFS)
            && self.hands == 2
            && self.hand_dofs.len() == 2
            && self.hand_dofs.iter().all(|&dofs| {
                (crate::robot_spec::HAND_DOFS_MIN
                    ..=crate::robot_spec::HAND_DOFS_MAX)
                    .contains(&dofs)
            })
            && self
                .digits_per_hand
                .iter()
                .all(|&digits| digits == crate::robot_spec::DIGITS_PER_HAND)
            && self.neck_dofs == 2
            && self.cameras.len() == 2
            && camera_names == expected_cameras
            && self.cameras.iter().all(|camera| {
                camera.body == "head"
                    && (crate::robot_spec::MIN_HFOV_DEG
                        ..=crate::robot_spec::MAX_HFOV_DEG)
                        .contains(&camera.horizontal_fov_deg)
            })
            && (self.camera_baseline_m - crate::robot_spec::EYE_BASELINE_M)
                .abs()
                <= 0.005
    }
}

impl World {
    /// Inspect the robot morphology, or return `None` for a cube-only scene.
    pub fn robot_topology(&self) -> Option<RobotTopology> {
        let model = &self.model;
        model.find_body("robot_base")?;

        let arm_roots = [
            model.find_body("left_arm_shoulder_yaw"),
            model.find_body("right_arm_shoulder_yaw"),
        ];
        let hand_roots =
            [model.find_body("left_hand"), model.find_body("right_hand")];
        let mut arm_dofs = Vec::new();
        for (index, arm_root) in arm_roots.iter().enumerate() {
            let Some(arm_root) = arm_root else {
                continue;
            };
            let hand_root = hand_roots[index];
            let dofs = (0..model.njnt())
                .filter(|&joint| {
                    model.joint_type(joint) == Some(JOINT_HINGE)
                        && model.joint_bodyid(joint).is_some_and(|body| {
                            body_is_descendant(model, body, *arm_root)
                                && !hand_root.is_some_and(|hand| {
                                    body_is_descendant(model, body, hand)
                                })
                        })
                })
                .count();
            arm_dofs.push(dofs);
        }

        let mut hand_dofs = Vec::new();
        let mut digits_per_hand = Vec::new();
        for hand_root in hand_roots.into_iter().flatten() {
            let dofs = (0..model.njnt())
                .filter(|&joint| {
                    model.joint_type(joint) == Some(JOINT_HINGE)
                        && model.joint_bodyid(joint).is_some_and(|body| {
                            body_is_descendant(model, body, hand_root)
                        })
                })
                .count();
            hand_dofs.push(dofs);
            let digits = (1..model.nbody())
                .filter(|&body| {
                    model.body_parent(body) == Some(hand_root)
                        && model.body_jntnum(body).unwrap_or(0) > 0
                })
                .count();
            digits_per_hand.push(digits);
        }

        let neck_root = model.find_body("neck_pan");
        let neck_dofs = (0..model.njnt())
            .filter(|&joint| {
                model.joint_type(joint) == Some(JOINT_HINGE)
                    && neck_root.is_some_and(|root| {
                        model.joint_bodyid(joint).is_some_and(|body| {
                            body_is_descendant(model, body, root)
                        })
                    })
            })
            .count();

        let aspect = crate::robot_spec::CAPTURE_WIDTH as f64
            / crate::robot_spec::CAPTURE_HEIGHT as f64;
        let mut cameras = Vec::with_capacity(model.ncam());
        for id in 0..model.ncam() {
            let fovy_deg = model.camera_fovy_deg(id).unwrap_or(f64::NAN);
            let horizontal_fov_deg = 2.0
                * ((fovy_deg * 0.5 * std::f64::consts::PI / 180.0).tan()
                    * aspect)
                    .atan()
                    .to_degrees();
            cameras.push(CameraInfo {
                id,
                name: model.camera_name(id).unwrap_or_default(),
                body: model
                    .camera_bodyid(id)
                    .and_then(|body| model.body_name(body))
                    .unwrap_or_default(),
                fovy_deg,
                horizontal_fov_deg,
                position_m: self
                    .data
                    .camera_position(model, id)
                    .unwrap_or([f64::NAN; 3]),
            });
        }
        let camera_baseline_m = match (cameras.first(), cameras.get(1)) {
            (Some(left), Some(right)) => {
                distance3(left.position_m, right.position_m)
            }
            _ => 0.0,
        };

        Some(RobotTopology {
            arms: arm_dofs.len(),
            arm_dofs,
            hands: hand_dofs.len(),
            hand_dofs,
            digits_per_hand,
            neck_dofs,
            cameras,
            camera_baseline_m,
        })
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

/// Result of a 500 Hz robot home-pose stability run with 50 Hz control.
#[derive(Debug, Clone, PartialEq)]
pub struct RobotStabilityReport {
    /// Simulation duration in seconds.
    pub duration_s: f64,
    /// Number of physics steps executed.
    pub steps: usize,
    /// Number of control updates (home targets written).
    pub control_ticks: usize,
    /// Maximum robot joint drift from `qpos0` over the run (rad).
    pub max_joint_drift_rad: f64,
    /// Robot joint drift at the end of the run (rad).
    pub final_joint_drift_rad: f64,
    /// Maximum robot joint speed observed (rad/s).
    pub max_joint_velocity_rad_s: f64,
    /// Maximum violation of a robot joint limit (rad, >= 0).
    pub max_joint_limit_violation_rad: f64,
    /// Number of physics steps with any active robot contact.
    pub robot_contact_steps: usize,
    /// Maximum simultaneous active robot contacts in one step.
    pub max_robot_contacts: usize,
    /// Cube position drift from start to end (m).
    pub position_drift_m: f64,
    /// Cube orientation drift from start to end (deg).
    pub orientation_drift_deg: f64,
    /// Maximum cubelet rotation relative to the core during the run (deg).
    pub max_cubelet_rotation_deg: f64,
    /// Maximum center hinge angle magnitude during the run (rad).
    pub max_hinge_angle_rad: f64,
    /// Maximum penetration over non-excluded contacts (m).
    pub max_penetration_m: f64,
    /// Maximum contact force magnitude (N).
    pub max_contact_force_n: f64,
    /// True when every checked value stayed finite.
    pub all_finite: bool,
    /// Wall-clock duration of the run in milliseconds.
    pub wall_time_ms: f64,
}

impl RobotStabilityReport {
    /// True when the robot home pose and resting cube satisfy the documented
    /// M2 limits.
    pub fn passes_documented_limits(&self) -> bool {
        self.all_finite
            && self.max_joint_drift_rad
                <= crate::robot_limits::HOME_JOINT_DRIFT_RAD
            && self.max_joint_limit_violation_rad
                <= crate::robot_limits::JOINT_LIMIT_TOLERANCE_RAD
            && self.max_robot_contacts == 0
            && self.position_drift_m
                <= crate::stability_limits::POSITION_DRIFT_M
            && self.orientation_drift_deg
                <= crate::stability_limits::ORIENTATION_DRIFT_DEG
            && self.max_cubelet_rotation_deg
                <= crate::stability_limits::CUBELET_ROTATION_DEG
            && self.max_hinge_angle_rad
                <= crate::stability_limits::HINGE_ANGLE_RAD
            && self.max_penetration_m <= crate::stability_limits::PENETRATION_M
            && self.max_contact_force_n
                <= crate::robot_limits::MAX_HOME_CONTACT_FORCE_N
    }
}

struct RobotJointSpec {
    qpos_adr: usize,
    dof_adr: usize,
    qpos0: f64,
    range: [f64; 2],
}

impl World {
    /// Step the robot at 500 Hz while holding the home pose at `control_hz`
    /// and collect stability metrics. No `qpos` or `qvel` writes are used.
    pub fn run_robot_stability_check(
        &mut self,
        duration_s: f64,
        control_period_steps: usize,
    ) -> RobotStabilityReport {
        self.reset();
        self.apply_home_controls();
        let control_period_steps = control_period_steps.max(1);
        let start_wall = SystemTime::now();
        let start_snapshot = self.snapshot();
        let start_pos = start_snapshot.cube.position_m;
        let start_quat = start_snapshot.cube.orientation_quat;
        let home_qpos = self
            .home_qpos()
            .unwrap_or_else(|| self.data.qpos(&self.model).to_vec());

        let timestep = self.model.timestep();
        let steps = if timestep > 0.0 && duration_s > 0.0 {
            (duration_s / timestep).round() as usize
        } else {
            0
        };

        let robot_joints: Vec<RobotJointSpec> = self
            .robot_joint_ids()
            .into_iter()
            .filter_map(|joint| {
                let qpos_adr = self.model.joint_qposadr(joint)?;
                let dof_adr = self.model.joint_dofadr(joint)?;
                let qpos0 = *home_qpos.get(qpos_adr)?;
                let range = if self.model.joint_limited(joint).unwrap_or(false)
                {
                    self.model
                        .joint_range(joint)
                        .unwrap_or([f64::NEG_INFINITY, f64::INFINITY])
                } else {
                    [f64::NEG_INFINITY, f64::INFINITY]
                };
                Some(RobotJointSpec {
                    qpos_adr,
                    dof_adr,
                    qpos0,
                    range,
                })
            })
            .collect();

        let robot_geoms: Vec<bool> = (0..self.model.ngeom())
            .map(|geom| {
                self.model
                    .geom_bodyid(geom)
                    .is_some_and(|body| self.is_robot_body_id(body))
            })
            .collect();

        let mut all_finite = start_snapshot.finite;
        let mut control_ticks = 0usize;
        let mut max_joint_drift_rad: f64 = 0.0;
        let mut max_joint_velocity_rad_s: f64 = 0.0;
        let mut max_joint_limit_violation_rad: f64 = 0.0;
        let mut robot_contact_steps = 0usize;
        let mut max_robot_contacts = 0usize;
        let mut max_cubelet_rotation_deg: f64 = 0.0;
        let mut max_hinge_angle_rad: f64 = 0.0;
        let mut max_penetration_m: f64 = start_snapshot.max_penetration_m;
        let mut max_contact_force_n: f64 = start_snapshot.max_contact_force_n;

        for step in 0..steps {
            if step % control_period_steps == 0 {
                self.apply_home_controls();
                control_ticks += 1;
            }
            self.step();
            all_finite &= self.state_is_finite();

            {
                let qpos = self.data.qpos(&self.model);
                let qvel = self.data.qvel(&self.model);
                for joint in &robot_joints {
                    let position = qpos[joint.qpos_adr];
                    let velocity = qvel[joint.dof_adr];
                    if !position.is_finite() || !velocity.is_finite() {
                        all_finite = false;
                        continue;
                    }
                    max_joint_drift_rad =
                        max_joint_drift_rad.max((position - joint.qpos0).abs());
                    max_joint_velocity_rad_s =
                        max_joint_velocity_rad_s.max(velocity.abs());
                    let violation = (joint.range[0] - position)
                        .max(position - joint.range[1])
                        .max(0.0);
                    max_joint_limit_violation_rad =
                        max_joint_limit_violation_rad.max(violation);
                }
            }

            let contacts = self.data.contacts(&self.model);
            let mut robot_contacts = 0usize;
            for contact in &contacts {
                all_finite &= contact_is_finite(contact);
                if contact.exclude == 0 && contact.dist < 0.0 {
                    max_penetration_m = max_penetration_m.max(-contact.dist);
                }
                if contact.active || contact.exclude == 0 {
                    max_contact_force_n = max_contact_force_n
                        .max(force_magnitude(&contact.force));
                }
                if contact.active && contact.exclude == 0 {
                    let touches_robot = contact
                        .geom1
                        .and_then(|geom| robot_geoms.get(geom).copied())
                        .unwrap_or(false)
                        || contact
                            .geom2
                            .and_then(|geom| robot_geoms.get(geom).copied())
                            .unwrap_or(false);
                    if touches_robot {
                        robot_contacts += 1;
                    }
                }
            }
            if robot_contacts > 0 {
                robot_contact_steps += 1;
                max_robot_contacts = max_robot_contacts.max(robot_contacts);
            }

            if step % control_period_steps == 0 {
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
        }

        let final_snapshot = self.snapshot();
        all_finite &= final_snapshot.finite;
        let final_joint_drift_rad = {
            let qpos = self.data.qpos(&self.model);
            robot_joints
                .iter()
                .map(|joint| (qpos[joint.qpos_adr] - joint.qpos0).abs())
                .fold(0.0_f64, f64::max)
        };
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

        RobotStabilityReport {
            duration_s: steps as f64 * timestep,
            steps,
            control_ticks,
            max_joint_drift_rad,
            final_joint_drift_rad,
            max_joint_velocity_rad_s,
            max_joint_limit_violation_rad,
            robot_contact_steps,
            max_robot_contacts,
            position_drift_m,
            orientation_drift_deg,
            max_cubelet_rotation_deg,
            max_hinge_angle_rad,
            max_penetration_m,
            max_contact_force_n,
            all_finite,
            wall_time_ms,
        }
    }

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

fn body_is_descendant(
    model: &MujocoModel,
    body: usize,
    ancestor: usize,
) -> bool {
    let mut current = body;
    loop {
        if current == ancestor {
            return true;
        }
        if current == 0 {
            return false;
        }
        let Some(parent) = model.body_parent(current) else {
            return false;
        };
        if parent == current {
            return false;
        }
        current = parent;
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

fn hinge_face(name: &str) -> Option<Face> {
    match name {
        "pZ" => Some(Face::U),
        "nZ" => Some(Face::D),
        "nY" => Some(Face::F),
        "pY" => Some(Face::B),
        "pX" => Some(Face::R),
        "nX" => Some(Face::L),
        _ => None,
    }
}

fn end_effector_is_finite(end_effector: &EndEffectorState) -> bool {
    end_effector
        .position_m
        .iter()
        .all(|value| value.is_finite())
        && end_effector
            .palm_normal
            .iter()
            .all(|value| value.is_finite())
        && end_effector
            .finger_direction
            .iter()
            .all(|value| value.is_finite())
        && end_effector
            .palm_rotation
            .iter()
            .flatten()
            .all(|value| value.is_finite())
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

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use simbot_core::deepseek::protocol::{CubeMove, Face};

    use super::*;
    use crate::oracle::extract_facelets;

    fn robot_scene() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root")
            .join("assets/robots/simbot/scene.xml")
    }

    #[test]
    fn one_clockwise_u_move_matches_standard_facelet_mapping() {
        let mut world = World::load_scene(robot_scene(), 1).expect("world");
        world
            .apply_scramble_moves_for_test(&[
                CubeMove::new(Face::U, 1).expect("U move")
            ])
            .expect("apply U move");
        let rows = extract_facelets(&world).expect("oracle").to_rows();
        let expected = [
            [['W'; 3]; 3],
            [['B', 'B', 'B'], ['R', 'R', 'R'], ['R', 'R', 'R']],
            [['R', 'R', 'R'], ['G', 'G', 'G'], ['G', 'G', 'G']],
            [['Y'; 3]; 3],
            [['G', 'G', 'G'], ['O', 'O', 'O'], ['O', 'O', 'O']],
            [['O', 'O', 'O'], ['B', 'B', 'B'], ['B', 'B', 'B']],
        ];
        assert_eq!(rows, expected);
    }
}
