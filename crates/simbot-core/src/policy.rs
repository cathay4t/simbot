//! Policy abstraction shared by scripted and optional learned controllers.

use thiserror::Error;

use crate::contracts::{PolicyAction, PolicyObservation};

/// Policy inference failure.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum PolicyError {
    /// Required robot state or actuator metadata is absent.
    #[error("missing policy input: {0}")]
    MissingInput(String),
    /// A command contains invalid or non-finite values.
    #[error("invalid policy command: {0}")]
    InvalidCommand(String),
    /// Inverse kinematics did not produce a bounded solution.
    #[error("IK failed: {0}")]
    Ik(String),
    /// Output shape does not match the plant model.
    #[error("invalid policy output: {0}")]
    InvalidOutput(String),
}

/// Per-tick controller interface.
pub trait Policy: Send {
    /// Clear cached targets and controller state.
    fn reset(&mut self);

    /// Convert one typed command into unvalidated actuator controls.
    fn infer(
        &mut self,
        observation: &PolicyObservation,
    ) -> Result<PolicyAction, PolicyError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        contracts::{
            EndEffectorPose, HandSynergy, PolicyAction, PolicyCommand,
            PolicyObservation, SkillPhase,
        },
        state::{
            ActuatorForceState, CubeState, EndEffectorState, JointState,
            RobotState, StateSnapshot,
        },
    };

    struct FakePolicy;

    impl Policy for FakePolicy {
        fn reset(&mut self) {}

        fn infer(
            &mut self,
            observation: &PolicyObservation,
        ) -> Result<PolicyAction, PolicyError> {
            Ok(PolicyAction {
                controls: vec![observation.command.ttl_ticks as f64],
                desired_joint_positions_rad: vec![0.0],
                estimated_torques_nm: vec![0.0],
            })
        }
    }

    fn observation() -> PolicyObservation {
        let joint = JointState {
            joint_id: 0,
            name: "joint".to_owned(),
            position_rad: 0.0,
            velocity_rad_s: 0.0,
        };
        PolicyObservation {
            snapshot: StateSnapshot {
                sequence: 1,
                sim_time: 0.02,
                cube: CubeState {
                    body_id: 1,
                    position_m: [0.0, -0.12, 0.0285],
                    orientation_quat: [1.0, 0.0, 0.0, 0.0],
                    linear_velocity_m_s: [0.0; 3],
                    angular_velocity_rad_s: [0.0; 3],
                    hinge_angles: Vec::new(),
                },
                robot: Some(RobotState {
                    joints: vec![joint],
                    neck_pan_rad: None,
                    neck_tilt_rad: None,
                    gravity_bias_torques_nm: Vec::new(),
                }),
                end_effectors: [
                    Some(EndEffectorState {
                        position_m: [0.0; 3],
                        palm_normal: [1.0, 0.0, 0.0],
                        finger_direction: [0.0, 1.0, 0.0],
                        palm_rotation: [[0.0; 3]; 3],
                    }),
                    None,
                ],
                actuator_forces: vec![ActuatorForceState {
                    actuator_id: 0,
                    name: "actuator".to_owned(),
                    force_nm: 0.0,
                }],
                contacts: Vec::new(),
                total_contacts: 0,
                active_contacts: 0,
                max_penetration_m: 0.0,
                max_contact_force_n: 0.0,
                finite: true,
            },
            command: PolicyCommand {
                seq: 1,
                skill_id: 2,
                phase: SkillPhase::Approach,
                target_ee: [
                    Some(EndEffectorPose {
                        position_m: [0.0; 3],
                        palm_normal: [1.0, 0.0, 0.0],
                        finger_direction: [0.0, 1.0, 0.0],
                    }),
                    None,
                ],
                target_hand: [HandSynergy::Open; 2],
                desired_velocity: [0.0; 6],
                ttl_ticks: 3,
                paused: false,
            },
            last_action: None,
            dt_s: 0.02,
            first_tick: true,
        }
    }

    #[test]
    fn test_fake_policy_implements_shared_trait_contract() {
        let mut policy: Box<dyn Policy> = Box::new(FakePolicy);
        policy.reset();
        let action = policy.infer(&observation()).expect("fake action");
        assert_eq!(action.controls, vec![3.0]);
    }
}
