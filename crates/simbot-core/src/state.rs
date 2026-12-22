//! Coherent physical state snapshots shared with control, skill, and safety
//! layers.
//!
//! Facelet oracle data is intentionally absent from [`StateSnapshot`]. The
//! snapshot exposes measured physical state only; facelet extraction remains
//! isolated in the simulator oracle for tests and evaluation.

use crate::deepseek::protocol::Face;

/// Index used for the robot's left hand in arm/end-effector arrays.
pub const LEFT_HAND_INDEX: usize = 0;
/// Index used for the robot's right hand in arm/end-effector arrays.
pub const RIGHT_HAND_INDEX: usize = 1;

/// Coherent snapshot of the physical scene at one simulation step.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSnapshot {
    /// Monotonic physics-step counter since the last reset.
    pub sequence: u64,
    /// Simulation time in seconds.
    pub sim_time: f64,
    /// Physical cube state (pose, velocity, and center hinge angles).
    pub cube: CubeState,
    /// Robot joint state, when the runtime scene includes the robot.
    pub robot: Option<RobotState>,
    /// Measured palm poses in left/right order, when available.
    pub end_effectors: [Option<EndEffectorState>; 2],
    /// Measured actuator forces in model order.
    pub actuator_forces: Vec<ActuatorForceState>,
    /// Active contacts reported by MuJoCo.
    pub contacts: Vec<ContactSummary>,
    /// Total number of contacts detected by MuJoCo, active and inactive.
    pub total_contacts: usize,
    /// Number of active contacts included in `contacts`.
    pub active_contacts: usize,
    /// Maximum penetration depth over non-excluded contacts (m, >= 0).
    pub max_penetration_m: f64,
    /// Maximum contact force magnitude over active contacts (N).
    pub max_contact_force_n: f64,
    /// True when all checked physical state values are finite.
    pub finite: bool,
}

impl StateSnapshot {
    /// Measured arm joint position by joint name.
    pub fn joint(&self, name: &str) -> Option<&JointState> {
        self.robot
            .as_ref()?
            .joints
            .iter()
            .find(|joint| joint.name == name)
    }

    /// Current cube linear speed magnitude (m/s).
    pub fn cube_speed_m_s(&self) -> f64 {
        vector_norm3(self.cube.linear_velocity_m_s)
    }

    /// Current cube angular speed magnitude (rad/s).
    pub fn cube_angular_speed_rad_s(&self) -> f64 {
        vector_norm3(self.cube.angular_velocity_rad_s)
    }

    /// Measured palm pose for the left or right hand.
    pub fn end_effector(&self, index: usize) -> Option<&EndEffectorState> {
        self.end_effectors.get(index)?.as_ref()
    }

    /// Measured angle of a canonical center hinge, if reported.
    pub fn hinge_angle_rad(&self, face: Face) -> Option<f64> {
        self.cube
            .hinge_angles
            .iter()
            .find(|hinge| hinge.face == Some(face))
            .map(|hinge| hinge.angle_rad)
    }
}

/// Physical state of the robot's scalar hinge joints.
#[derive(Debug, Clone, PartialEq)]
pub struct RobotState {
    /// All robot hinge joints in model order.
    pub joints: Vec<JointState>,
    /// Neck pan angle in radians, if the neck joint exists.
    pub neck_pan_rad: Option<f64>,
    /// Neck tilt angle in radians, if the neck joint exists.
    pub neck_tilt_rad: Option<f64>,
    /// Bias/gravity generalized torques matching robot joints, when measured.
    pub gravity_bias_torques_nm: Vec<JointTorqueState>,
}

/// Position and velocity of one scalar robot joint.
#[derive(Debug, Clone, PartialEq)]
pub struct JointState {
    /// Joint id in the MuJoCo model.
    pub joint_id: usize,
    /// Joint name.
    pub name: String,
    /// Joint position in radians.
    pub position_rad: f64,
    /// Joint velocity in radians per second.
    pub velocity_rad_s: f64,
}

/// Generalized bias/gravity torque associated with one robot joint.
#[derive(Debug, Clone, PartialEq)]
pub struct JointTorqueState {
    /// Joint id in the MuJoCo model.
    pub joint_id: usize,
    /// Joint name.
    pub name: String,
    /// Generalized bias torque in newton-metres.
    pub torque_nm: f64,
}

/// Measured force of one actuator in model order.
#[derive(Debug, Clone, PartialEq)]
pub struct ActuatorForceState {
    /// Actuator id in the MuJoCo model.
    pub actuator_id: usize,
    /// Actuator name.
    pub name: String,
    /// Force or torque currently produced by the actuator.
    pub force_nm: f64,
}

/// Physical cube state derived from the free-joint core and center hinges.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeState {
    /// Body id of the cube core.
    pub body_id: usize,
    /// Core frame position in world coordinates (m).
    pub position_m: [f64; 3],
    /// Core orientation quaternion in `w, x, y, z` order.
    pub orientation_quat: [f64; 4],
    /// Core linear velocity in world coordinates (m/s).
    pub linear_velocity_m_s: [f64; 3],
    /// Core angular velocity in world coordinates (rad/s).
    pub angular_velocity_rad_s: [f64; 3],
    /// Angles of the six center hinge joints (rad).
    pub hinge_angles: Vec<HingeAngle>,
}

/// Angle of one center hinge joint.
#[derive(Debug, Clone, PartialEq)]
pub struct HingeAngle {
    /// Joint id.
    pub joint_id: usize,
    /// Joint name.
    pub name: String,
    /// Canonical face associated with this center hinge, when known.
    pub face: Option<Face>,
    /// Joint angle in radians.
    pub angle_rad: f64,
}

/// Measured palm pose for one hand.
#[derive(Debug, Clone, PartialEq)]
pub struct EndEffectorState {
    /// Palm-centre position in world coordinates (m).
    pub position_m: [f64; 3],
    /// Unit palm-facing normal.
    pub palm_normal: [f64; 3],
    /// Unit finger-extension direction.
    pub finger_direction: [f64; 3],
    /// Full hand-frame rotation (columns: width, palm normal, -finger).
    pub palm_rotation: [[f64; 3]; 3],
}

/// Summary of one MuJoCo contact.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactSummary {
    /// First body name.
    pub body1: Option<String>,
    /// Second body name.
    pub body2: Option<String>,
    /// First geom name.
    pub geom1: Option<String>,
    /// Second geom name.
    pub geom2: Option<String>,
    /// Signed distance in metres; negative means penetration.
    pub dist_m: f64,
    /// Contact point in world coordinates.
    pub pos_m: [f64; 3],
    /// Contact normal in world coordinates.
    pub normal: [f64; 3],
    /// Normal force magnitude (N).
    pub normal_force_n: f64,
    /// Total contact force magnitude (N).
    pub total_force_n: f64,
}

/// Allocation-free contact metrics used while stepping long runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactMetrics {
    /// Total detected contacts.
    pub total_contacts: usize,
    /// Number of active contacts.
    pub active_contacts: usize,
    /// Maximum penetration over non-excluded contacts (m, >= 0).
    pub max_penetration_m: f64,
    /// Maximum total force over active contacts (N).
    pub max_contact_force_n: f64,
    /// True when every contact value is finite.
    pub finite: bool,
}

fn vector_norm3(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
        .sqrt()
}
