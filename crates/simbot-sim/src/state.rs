//! Simulation state snapshots shared with upper layers.
//!
//! Facelet oracle data is intentionally absent from [`StateSnapshot`]. The
//! snapshot exposes physical cube pose, velocity, hinge angles, and contacts
//! only; facelet extraction lives in the isolated `oracle` module.

/// Coherent snapshot of the physical scene at one simulation step.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSnapshot {
    /// Monotonic step counter since the last reset.
    pub sequence: u64,
    /// Simulation time in seconds.
    pub sim_time: f64,
    /// Physical cube state (pose, velocity, and center hinge angles).
    pub cube: CubeState,
    /// Robot joint state, when the runtime scene includes the robot.
    pub robot: Option<RobotState>,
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
    /// True when all checked state values are finite.
    pub finite: bool,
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
    /// Joint angle in radians.
    pub angle_rad: f64,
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
