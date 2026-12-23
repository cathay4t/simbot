//! Scripted damped-least-squares policy with joint PD and gravity
//! compensation for the position-actuated simbot robot.

use std::collections::HashMap;

use simbot_core::{
    config::ControlConfig,
    contracts::{
        ArmSide, EndEffectorPose, HandSynergy, PolicyAction, PolicyCommand,
        PolicyObservation,
    },
    hands::synergy_joint_targets,
    policy::{Policy, PolicyError},
};

use crate::{
    ffi::{BIAS_AFFINE, MujocoModel},
    ik::{ArmKinematics, PalmTarget},
    state::StateSnapshot,
};

const CONTROL_RATE_MARGIN: f64 = 0.95;

#[derive(Debug, Clone)]
struct ActuatorSpec {
    name: String,
    joint_name: String,
    control_range: [f64; 2],
    position_range: [f64; 2],
    model_gain: f64,
    model_damping: f64,
    force_range_nm: [f64; 2],
}

/// Deterministic M4 scripted policy.
pub struct ScriptedPolicy {
    kinematics: ArmKinematics,
    actuators: Vec<ActuatorSpec>,
    gains: simbot_core::config::ControlGains,
    max_action_rate_rad_s: f64,
    control_dt_s: f64,
    last_controls: Option<Vec<f64>>,
    cached_ik: [Option<CachedIk>; 2],
}

#[derive(Debug, Clone)]
struct CachedIk {
    target: EndEffectorPose,
    goal_joint_positions_rad: [f64; 7],
    command_joint_positions_rad: [f64; 7],
}

struct MeasuredVectors {
    positions: Vec<f64>,
    velocities: Vec<f64>,
    biases: Vec<f64>,
}

impl ScriptedPolicy {
    /// Build a policy from the compiled robot model and control config.
    pub fn from_model(
        model: &MujocoModel,
        config: &ControlConfig,
        control_dt_s: f64,
    ) -> Result<Self, PolicyError> {
        if !control_dt_s.is_finite() || control_dt_s <= 0.0 {
            return Err(PolicyError::MissingInput(
                "control_dt_s must be finite and positive".to_owned(),
            ));
        }
        let kinematics = ArmKinematics::from_model(model)
            .map_err(|error| PolicyError::Ik(error.to_string()))?;
        let mut actuators = Vec::with_capacity(model.nu());
        for actuator_id in 0..model.nu() {
            if model.actuator_biastype(actuator_id) != Some(BIAS_AFFINE) {
                return Err(PolicyError::MissingInput(format!(
                    "actuator {actuator_id} is not an affine position actuator"
                )));
            }
            let joint = model.actuator_joint(actuator_id).ok_or_else(|| {
                PolicyError::MissingInput(format!(
                    "actuator {actuator_id} does not target a joint"
                ))
            })?;
            let joint_name = model.joint_name(joint).ok_or_else(|| {
                PolicyError::MissingInput(format!("joint {joint} has no name"))
            })?;
            let control_range =
                model.actuator_ctrl_range(actuator_id).ok_or_else(|| {
                    PolicyError::MissingInput(format!(
                        "actuator {actuator_id} has no control range"
                    ))
                })?;
            let position_range = model.joint_range(joint).ok_or_else(|| {
                PolicyError::MissingInput(format!(
                    "joint `{joint_name}` has no range"
                ))
            })?;
            let model_gain =
                model.actuator_gain(actuator_id).ok_or_else(|| {
                    PolicyError::MissingInput(format!(
                        "actuator {actuator_id} has no gain"
                    ))
                })?;
            if !model_gain.is_finite() || model_gain <= 0.0 {
                return Err(PolicyError::MissingInput(format!(
                    "actuator {actuator_id} has invalid gain {model_gain}"
                )));
            }
            let model_damping =
                model.actuator_velocity_damping(actuator_id).unwrap_or(0.0);
            let force_range =
                model.actuator_force_range(actuator_id).ok_or_else(|| {
                    PolicyError::MissingInput(format!(
                        "actuator {actuator_id} has no force range"
                    ))
                })?;
            actuators.push(ActuatorSpec {
                name: model
                    .actuator_name(actuator_id)
                    .unwrap_or_else(|| format!("actuator_{actuator_id}")),
                joint_name,
                control_range,
                position_range,
                model_gain,
                model_damping,
                force_range_nm: force_range,
            });
        }
        Ok(Self {
            kinematics,
            actuators,
            gains: config.gains.clone(),
            max_action_rate_rad_s: config.limits.max_action_rate_rad_s,
            control_dt_s,
            last_controls: None,
            cached_ik: [None, None],
        })
    }

    /// Number of scalar actuator controls produced by this policy.
    pub fn actuator_count(&self) -> usize {
        self.actuators.len()
    }

    /// Actuator specs for diagnostics.
    pub fn actuator_names(&self) -> Vec<&str> {
        self.actuators
            .iter()
            .map(|actuator| actuator.name.as_str())
            .collect()
    }

    /// Current model-derived end-effector pose for home.
    pub fn home_end_effectors(&self) -> [EndEffectorPose; 2] {
        std::array::from_fn(|index| {
            let side = ArmSide::ALL[index];
            let fk = self
                .kinematics
                .forward(side, &self.kinematics.home_pose(side));
            let rotation = fk.palm_rotation;
            EndEffectorPose {
                position_m: fk.palm_position_m,
                palm_normal: [rotation[0][1], rotation[1][1], rotation[2][1]],
                finger_direction: [
                    -rotation[0][2],
                    -rotation[1][2],
                    -rotation[2][2],
                ],
            }
        })
    }

    /// Build an idle/hold command for diagnostics and control ticks.
    pub fn hold_command(&self, seq: u64, skill_id: u64) -> PolicyCommand {
        PolicyCommand {
            seq,
            skill_id,
            phase: simbot_core::contracts::SkillPhase::Hold,
            target_ee: [None, None],
            target_hand: [HandSynergy::Open; 2],
            desired_velocity: [0.0; 6],
            ttl_ticks: 1,
            paused: true,
        }
    }

    /// Build a measured-pose idle command that preserves active hand targets.
    pub fn hold_pose_command(
        &self,
        seq: u64,
        skill_id: u64,
        target_hand: [HandSynergy; 2],
    ) -> PolicyCommand {
        PolicyCommand {
            seq,
            skill_id,
            phase: simbot_core::contracts::SkillPhase::Hold,
            target_ee: [None, None],
            target_hand,
            desired_velocity: [0.0; 6],
            ttl_ticks: 1,
            paused: false,
        }
    }

    fn measured_vectors(
        &self,
        snapshot: &StateSnapshot,
    ) -> Result<MeasuredVectors, PolicyError> {
        let robot = snapshot.robot.as_ref().ok_or_else(|| {
            PolicyError::MissingInput("robot state is absent".to_owned())
        })?;
        let joints: HashMap<&str, _> = robot
            .joints
            .iter()
            .map(|joint| (joint.name.as_str(), joint))
            .collect();
        let torques: HashMap<&str, _> = robot
            .gravity_bias_torques_nm
            .iter()
            .map(|torque| (torque.name.as_str(), torque.torque_nm))
            .collect();
        let mut positions = Vec::with_capacity(self.actuators.len());
        let mut velocities = Vec::with_capacity(self.actuators.len());
        let mut biases = Vec::with_capacity(self.actuators.len());
        for actuator in &self.actuators {
            let joint =
                joints.get(actuator.joint_name.as_str()).ok_or_else(|| {
                    PolicyError::MissingInput(format!(
                        "joint `{}` is missing from snapshot",
                        actuator.joint_name
                    ))
                })?;
            positions.push(joint.position_rad);
            velocities.push(joint.velocity_rad_s);
            biases.push(
                torques
                    .get(actuator.joint_name.as_str())
                    .copied()
                    .unwrap_or(0.0),
            );
        }
        Ok(MeasuredVectors {
            positions,
            velocities,
            biases,
        })
    }

    fn solve_arm_targets(
        &mut self,
        snapshot: &StateSnapshot,
        command: &PolicyCommand,
        measured: &[f64],
    ) -> Result<HashMap<String, f64>, PolicyError> {
        let mut desired = HashMap::new();
        if command.paused {
            return Ok(desired);
        }
        for side in ArmSide::ALL {
            let Some(target) = command.target_ee[side.index()] else {
                continue;
            };
            let cache_matches = self.cached_ik[side.index()]
                .as_ref()
                .is_some_and(|cached| cached.target == target);
            let joint_positions = if cache_matches {
                let cached = self.cached_ik[side.index()]
                    .as_mut()
                    .expect("cache exists");
                let next = step_joint_target(
                    cached.command_joint_positions_rad,
                    cached.goal_joint_positions_rad,
                    self.max_action_rate_rad_s
                        * self.control_dt_s
                        * CONTROL_RATE_MARGIN,
                );
                cached.command_joint_positions_rad = next;
                next
            } else {
                let measured_initial = self.current_arm_pose(snapshot, side);
                let initial = self.cached_ik[side.index()]
                    .as_ref()
                    .map(|cached| cached.command_joint_positions_rad)
                    .unwrap_or(measured_initial);
                let palm_target = PalmTarget {
                    name: "scripted_policy",
                    position_m: target.position_m,
                    palm_normal: target.palm_normal,
                    finger_direction: target.finger_direction,
                };
                let solution = self
                    .kinematics
                    .solve_ik(side, &palm_target, Some(initial))
                    .or_else(|_| {
                        self.kinematics.solve_ik(
                            side,
                            &palm_target,
                            Some(measured_initial),
                        )
                    })
                    .map_err(|error| PolicyError::Ik(error.to_string()))?;
                if self
                    .kinematics
                    .torso_clearance(side, &solution.joint_positions_rad)
                    <= 0.02
                {
                    return Err(PolicyError::Ik(format!(
                        "{side:?} target leaves insufficient torso clearance"
                    )));
                }
                let goal = solution.joint_positions_rad;
                let command = step_joint_target(
                    initial,
                    goal,
                    self.max_action_rate_rad_s
                        * self.control_dt_s
                        * CONTROL_RATE_MARGIN,
                );
                self.cached_ik[side.index()] = Some(CachedIk {
                    target,
                    goal_joint_positions_rad: goal,
                    command_joint_positions_rad: command,
                });
                command
            };
            let prefix = side.as_str();
            let names = [
                format!("{prefix}_arm_shoulder_yaw"),
                format!("{prefix}_arm_shoulder_pitch"),
                format!("{prefix}_arm_shoulder_roll"),
                format!("{prefix}_arm_elbow"),
                format!("{prefix}_arm_forearm_roll"),
                format!("{prefix}_arm_wrist_pitch"),
                format!("{prefix}_arm_wrist_roll"),
            ];
            for (name, position) in names.into_iter().zip(joint_positions) {
                desired.insert(name, position);
            }
        }
        let _ = measured;
        Ok(desired)
    }

    fn current_arm_pose(
        &self,
        snapshot: &StateSnapshot,
        side: ArmSide,
    ) -> [f64; 7] {
        let prefix = side.as_str();
        let names = [
            format!("{prefix}_arm_shoulder_yaw"),
            format!("{prefix}_arm_shoulder_pitch"),
            format!("{prefix}_arm_shoulder_roll"),
            format!("{prefix}_arm_elbow"),
            format!("{prefix}_arm_forearm_roll"),
            format!("{prefix}_arm_wrist_pitch"),
            format!("{prefix}_arm_wrist_roll"),
        ];
        let mut positions = self.kinematics.home_pose(side);
        for (slot, name) in names.iter().enumerate() {
            if let Some(joint) = snapshot.joint(name) {
                positions[slot] = joint.position_rad;
            }
        }
        positions
    }
}

fn step_joint_target(
    current: [f64; 7],
    goal: [f64; 7],
    max_step_rad: f64,
) -> [f64; 7] {
    let max_delta = current
        .iter()
        .zip(goal)
        .map(|(current, goal)| (goal - current).abs())
        .fold(0.0_f64, f64::max);
    if max_delta <= max_step_rad || max_delta <= f64::EPSILON {
        return goal;
    }
    let scale = max_step_rad / max_delta;
    std::array::from_fn(|index| {
        current[index] + (goal[index] - current[index]) * scale
    })
}

impl Policy for ScriptedPolicy {
    fn reset(&mut self) {
        self.last_controls = None;
        self.cached_ik = [None, None];
    }

    fn infer(
        &mut self,
        observation: &PolicyObservation,
    ) -> Result<PolicyAction, PolicyError> {
        if observation.command.ttl_ticks == 0 {
            return Err(PolicyError::InvalidCommand(
                "PolicyCommand TTL is zero".to_owned(),
            ));
        }
        if !observation.dt_s.is_finite() || observation.dt_s <= 0.0 {
            return Err(PolicyError::InvalidCommand(
                "control dt must be finite and positive".to_owned(),
            ));
        }
        let measured = self.measured_vectors(&observation.snapshot)?;
        let arm_targets = self.solve_arm_targets(
            &observation.snapshot,
            &observation.command,
            &measured.positions,
        )?;

        let mut desired_positions = measured.positions.clone();
        let mut desired_by_joint = arm_targets;
        if !observation.command.paused
            || observation.command.phase
                == simbot_core::contracts::SkillPhase::Unwind
        {
            for side in ArmSide::ALL {
                let synergy = observation.command.target_hand[side.index()];
                for (name, target) in synergy_joint_targets(side, synergy) {
                    desired_by_joint.insert(name, target);
                }
            }
        }
        for (index, actuator) in self.actuators.iter().enumerate() {
            if let Some(target) = desired_by_joint.get(&actuator.joint_name) {
                // Keep the requested target visible to SafetyLayer. Target
                // range violations are faults, not values to clamp here.
                desired_positions[index] = *target;
            }
        }

        let dt = observation.dt_s;
        let previous_controls = observation
            .last_action
            .as_ref()
            .map(|action| action.controls.as_slice())
            .or(self.last_controls.as_deref());
        let max_delta = self.max_action_rate_rad_s * dt * CONTROL_RATE_MARGIN;
        let mut controls = Vec::with_capacity(self.actuators.len());
        let mut estimated_torques_nm = Vec::with_capacity(self.actuators.len());
        for (index, actuator) in self.actuators.iter().enumerate() {
            let measured_position = measured.positions[index];
            let target = desired_positions[index];
            let velocity = measured.velocities[index];
            let mut feedforward = measured.biases[index];
            if (target <= actuator.position_range[0] && feedforward < 0.0)
                || (target >= actuator.position_range[1] && feedforward > 0.0)
            {
                // Do not apply gravity feed-forward outward through a hard
                // joint stop.
                feedforward = 0.0;
            }
            let effective_kp = self.gains.joint_kp.min(actuator.model_gain);
            let effective_kd = self.gains.joint_kd.min(actuator.model_damping);
            let commanded_torque = effective_kp * (target - measured_position)
                - effective_kd * velocity
                + feedforward;
            let raw_control =
                measured_position + commanded_torque / actuator.model_gain;
            // Project only the derived servo command when the requested joint
            // target is itself valid (for example a soft-limit overshoot of a
            // few nanoradians). An invalid requested target stays unmodified
            // in `desired_joint_positions_rad` so SafetyLayer faults it.
            let target_valid = target >= actuator.position_range[0]
                && target <= actuator.position_range[1];
            let raw_control = if target_valid {
                raw_control
                    .clamp(actuator.control_range[0], actuator.control_range[1])
            } else {
                raw_control
            };
            let previous = previous_controls
                .and_then(|controls| controls.get(index))
                .copied()
                .unwrap_or(measured_position);
            let control = previous
                + (raw_control - previous).clamp(-max_delta, max_delta);
            if !control.is_finite() || !commanded_torque.is_finite() {
                return Err(PolicyError::InvalidOutput(format!(
                    "actuator `{}` produced non-finite control or torque",
                    actuator.name,
                )));
            }
            // MuJoCo clips a position servo's force to the model forcerange.
            // Report that physical actuator output, while requested targets
            // and unmodified controls remain visible to SafetyLayer.
            let predicted_force = actuator.model_gain
                * (control - measured_position)
                - actuator.model_damping * velocity;
            let estimated_torque = predicted_force
                .clamp(actuator.force_range_nm[0], actuator.force_range_nm[1]);
            controls.push(control);
            estimated_torques_nm.push(estimated_torque);
        }
        self.last_controls = Some(controls.clone());
        Ok(PolicyAction {
            controls,
            desired_joint_positions_rad: desired_positions,
            estimated_torques_nm,
        })
    }
}

impl std::fmt::Debug for ScriptedPolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ScriptedPolicy")
            .field("actuators", &self.actuators.len())
            .field("max_action_rate_rad_s", &self.max_action_rate_rad_s)
            .field("control_dt_s", &self.control_dt_s)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use simbot_core::contracts::{ArmSide, SkillPhase};

    use super::*;
    use crate::{World, workspace_targets};

    fn robot_scene() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/robots/simbot/scene.xml")
    }

    fn control_config() -> ControlConfig {
        simbot_core::config::ConfigBundle::load_from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs"),
        )
        .expect("configs")
        .control
    }

    fn command_for(
        policy: &ScriptedPolicy,
        target_ee: Option<(ArmSide, EndEffectorPose)>,
        hand: [HandSynergy; 2],
    ) -> PolicyCommand {
        let mut command = policy.hold_command(1, 1);
        command.phase = SkillPhase::Approach;
        command.paused = false;
        if let Some((side, target)) = target_ee {
            command.target_ee[side.index()] = Some(target);
        }
        command.target_hand = hand;
        command
    }

    #[test]
    fn home_and_move_ee_actions_are_bounded_and_rate_limited() {
        let world = World::load_scene(robot_scene(), 1).expect("world");
        let config = control_config();
        let mut policy =
            ScriptedPolicy::from_model(world.model(), &config, 0.02)
                .expect("policy");
        assert_eq!(policy.actuator_count(), 48);
        let snapshot = world.snapshot();
        let home = policy.home_end_effectors();
        let command =
            command_for(&policy, None, [HandSynergy::Open, HandSynergy::Open]);
        let mut home_command = command;
        home_command.target_ee = [Some(home[0]), Some(home[1])];
        let action = policy
            .infer(&PolicyObservation {
                snapshot: snapshot.clone(),
                command: home_command,
                last_action: None,
                dt_s: 0.02,
                first_tick: true,
            })
            .expect("home inference");
        assert_eq!(action.controls.len(), 48);
        assert!(action.controls.iter().all(|value| value.is_finite()));

        let target = workspace_targets(ArmSide::Left)
            .into_iter()
            .next()
            .expect("workspace target");
        let end_effector = EndEffectorPose {
            position_m: target.position_m,
            palm_normal: target.palm_normal,
            finger_direction: target.finger_direction,
        };
        let move_command = command_for(
            &policy,
            Some((ArmSide::Left, end_effector)),
            [HandSynergy::Open, HandSynergy::Power],
        );
        let move_action = policy
            .infer(&PolicyObservation {
                snapshot,
                command: move_command,
                last_action: Some(action.clone()),
                dt_s: 0.02,
                first_tick: false,
            })
            .expect("move inference");
        for (before, after) in action.controls.iter().zip(&move_action.controls)
        {
            assert!(
                (after - before).abs()
                    <= config.limits.max_action_rate_rad_s * 0.02 + 1.0e-12
            );
        }
    }

    #[test]
    fn closed_and_open_hand_synergies_drive_finger_targets() {
        let world = World::load_scene(robot_scene(), 1).expect("world");
        let config = control_config();
        let mut policy =
            ScriptedPolicy::from_model(world.model(), &config, 0.02)
                .expect("policy");
        let snapshot = world.snapshot();
        let command =
            command_for(&policy, None, [HandSynergy::Power, HandSynergy::Open]);
        let action = policy
            .infer(&PolicyObservation {
                snapshot,
                command,
                last_action: None,
                dt_s: 0.02,
                first_tick: true,
            })
            .expect("hand inference");
        let left_index_mcp = policy
            .actuators
            .iter()
            .position(|actuator| actuator.joint_name == "left_index_mcp")
            .expect("left index");
        let right_index_mcp = policy
            .actuators
            .iter()
            .position(|actuator| actuator.joint_name == "right_index_mcp")
            .expect("right index");
        assert!(
            action.desired_joint_positions_rad[left_index_mcp]
                > action.desired_joint_positions_rad[right_index_mcp]
        );
    }

    #[test]
    fn power_synergy_reaches_safe_finger_pose_without_contact_fault() {
        let mut world = World::load_scene(robot_scene(), 1).expect("world");
        let config = control_config();
        let mut policy =
            ScriptedPolicy::from_model(world.model(), &config, 0.02)
                .expect("policy");
        let command =
            command_for(&policy, None, [HandSynergy::Power, HandSynergy::Open]);
        let mut last_action = None;
        for tick in 0..120 {
            let snapshot = world.snapshot();
            let action = policy
                .infer(&PolicyObservation {
                    snapshot: snapshot.clone(),
                    command: command.clone(),
                    last_action: last_action.clone(),
                    dt_s: 0.02,
                    first_tick: tick == 0,
                })
                .expect("inference");
            world.write_controls(&action.controls).expect("write");
            world.step_n(10);
            last_action = Some(action);
        }
        let snapshot = world.snapshot();
        for (name, target) in
            synergy_joint_targets(ArmSide::Left, HandSynergy::Power)
        {
            let actual =
                snapshot.joint(&name).expect("hand joint").position_rad;
            assert!(
                (actual - target).abs() <= 0.16,
                "{name}: actual {actual} target {target}"
            );
        }
        assert!(
            snapshot.max_contact_force_n <= config.safety.max_contact_force_n
        );
    }
}
