//! Typed contracts shared by the Task, Skill, Control, and Safety layers.

use crate::{
    deepseek::protocol::{CubeOrientation, Face},
    state::StateSnapshot,
};

/// Stable caller-assigned command identifier.
pub type CommandId = u64;

/// Left or right robot arm/hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArmSide {
    /// Robot's left arm (-X side when facing +Y).
    Left,
    /// Robot's right arm (+X side when facing +Y).
    Right,
}

impl ArmSide {
    /// Both arms in fixed left/right order.
    pub const ALL: [ArmSide; 2] = [ArmSide::Left, ArmSide::Right];

    /// Stable lowercase name used in MJCF and manifests.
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

    /// Array index in left/right contract arrays.
    pub fn index(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
        }
    }

    /// Opposite arm.
    pub fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

/// Deterministic hand postures available to v1 skills.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandSynergy {
    /// Fingers extended for approach and release.
    Open,
    /// Opposed thumb and outer-finger pads close on a layer or cube edge.
    Pinch,
    /// All five pads curl into a compact side brace without table contact.
    Brace,
    /// Wider opposed pinch used to approach a cube or layer before closing.
    PinchOpen,
    /// Four fingers curl around a held cube while the thumb braces alongside.
    Power,
    /// Four aligned fingertips forming a vertical contact comb.
    Comb,
    /// One or two fingers hook a layer while the palm stabilizes.
    Hook,
    /// Thumb/index pads present a stable touch face.
    Pad,
    /// Thumb and outer-finger pads grip a layer while the other fingers
    /// tuck clear of the cube and table.
    LayerPinch,
    /// Partial release from a layer pinch without a full open-hand snap.
    LayerRelease,
    /// Palm-up cradle around the lower two cube layers.
    Cradle,
}

impl HandSynergy {
    /// Stable lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Pinch => "pinch",
            Self::Brace => "brace",
            Self::PinchOpen => "pinch_open",
            Self::Power => "power",
            Self::Comb => "comb",
            Self::Hook => "hook",
            Self::Pad => "pad",
            Self::LayerPinch => "layer_pinch",
            Self::LayerRelease => "layer_release",
            Self::Cradle => "cradle",
        }
    }
}

/// Palm pose target for one end effector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndEffectorPose {
    /// Palm-centre position in world coordinates (m).
    pub position_m: [f64; 3],
    /// Desired palm-facing normal.
    pub palm_normal: [f64; 3],
    /// Desired finger-extension direction.
    pub finger_direction: [f64; 3],
}

/// Head gaze pose used by observation commands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadPose {
    /// Neck pan angle in radians.
    pub pan_rad: f64,
    /// Neck tilt angle in radians.
    pub tilt_rad: f64,
}

/// Six-dimensional cube pose target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubePose {
    /// Cube-center position in world coordinates (m).
    pub position_m: [f64; 3],
    /// Orientation quaternion in `w, x, y, z` order.
    pub orientation_quat: [f64; 4],
}

/// Stop or fault priority reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Explicit user stop.
    User,
    /// Graceful control-loop shutdown.
    Shutdown,
    /// Non-severe external stop request.
    External(String),
    /// Planner/API timeout outside the control tick.
    PlannerTimeout,
    /// Safety fault preempted active motion.
    Safety(String),
}

/// High-level command emitted by the Task Layer.
#[derive(Debug, Clone, PartialEq)]
pub enum RobotCommand {
    /// Capture eye views at the requested head poses.
    Observe {
        /// Head gaze poses.
        poses: Vec<HeadPose>,
    },
    /// Pick up and hold the cube at a target pose.
    PickAndHold {
        /// Desired cube pose.
        target: CubePose,
    },
    /// Turn one canonical face.
    TurnFace {
        /// Target canonical face.
        face: Face,
        /// 1 = clockwise, 2 = 180 degrees, 3 = counter-clockwise.
        turns: u8,
        /// Current cube orientation.
        orientation: CubeOrientation,
    },
    /// Reorient the held cube.
    ReorientCube {
        /// Desired top/front/right centers.
        target: CubeOrientation,
    },
    /// Place the cube on passive support.
    PlaceCube {
        /// Desired cube pose.
        target: CubePose,
    },
    /// Return the robot to its safe home pose.
    Home,
    /// Move one end effector.
    MoveEe {
        /// Arm to move.
        side: ArmSide,
        /// Target palm pose.
        target: EndEffectorPose,
    },
    /// Open one hand.
    HandOpen {
        /// Hand to open.
        side: ArmSide,
    },
    /// Close one hand with a named synergy.
    HandClose {
        /// Hand to close.
        side: ArmSide,
        /// Requested posture.
        synergy: HandSynergy,
    },
    /// Touch the cube safely.
    TouchCube {
        /// Hand that touches the cube.
        side: ArmSide,
        /// Target palm pose.
        target: EndEffectorPose,
    },
    /// Stop and hold safely.
    Stop {
        /// Stop priority reason.
        reason: StopReason,
    },
}

/// Lifecycle state reported for a skill goal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillStatus {
    /// Goal passed validation and entered the manager.
    Accepted,
    /// Goal is being executed or retried.
    Running,
    /// Measured completion predicate passed.
    Done,
    /// Goal exhausted retries or hit a terminal fault.
    Failed,
    /// Goal was refused before execution.
    Rejected,
}

/// Execution phase of an active skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SkillPhase {
    /// No active motion.
    Idle,
    /// Move toward a target.
    Approach,
    /// Close fingers around the cube or layer.
    Grasp,
    /// Perform the requested motion.
    Execute,
    /// Open/release after motion.
    Release,
    /// Measure completion and wait for settling.
    Verify,
    /// Hold a stable pose.
    Hold,
    /// Motion is blocked; targets stay anchored to measured state.
    PausedBlocked,
    /// Safely open/release after a failed or timed-out goal.
    Unwind,
}

/// Canonical names of skills that can be requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SkillKind {
    /// Return both hands/arms to the configured home pose.
    Home,
    /// Move one end effector to a target pose.
    MoveEe,
    /// Open one hand.
    HandOpen,
    /// Close one hand using a requested synergy.
    HandClose,
    /// Safely bring a hand pad to the cube.
    TouchCube,
    /// Grasp, lift, and securely hold the cube with one hand.
    PickCube,
    /// Hold the cube with both hands.
    HoldCube,
    /// Stabilize the cube or opposite layer.
    Stabilize,
    /// Move the turning hand toward a target layer.
    ApproachLayer,
    /// Grasp a target layer while the other hand stabilizes.
    GraspLayer,
    /// Rotate a grasped layer by a measured angle.
    RotateLayer,
    /// Release a layer while retaining stabilization.
    ReleaseLayer,
    /// Verify measured layer rotation and cube stability.
    VerifyLayer,
    /// Reorient the held cube to a target orientation.
    ReorientCube,
    /// Place the cube at a target support pose.
    PlaceCube,
}

impl SkillKind {
    /// Stable lowercase manifest name.
    pub fn manifest_name(self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::MoveEe => "move_ee",
            Self::HandOpen => "hand_open",
            Self::HandClose => "hand_close",
            Self::TouchCube => "touch_cube",
            Self::PickCube => "pick_cube",
            Self::HoldCube => "hold_cube",
            Self::Stabilize => "stabilize",
            Self::ApproachLayer => "approach_layer",
            Self::GraspLayer => "grasp_layer",
            Self::RotateLayer => "rotate_layer",
            Self::ReleaseLayer => "release_layer",
            Self::VerifyLayer => "verify_layer",
            Self::ReorientCube => "reorient_cube",
            Self::PlaceCube => "place_cube",
        }
    }

    /// All skill kinds supported by the M5 manager.
    pub const ALL: [SkillKind; 15] = [
        Self::Home,
        Self::MoveEe,
        Self::HandOpen,
        Self::HandClose,
        Self::TouchCube,
        Self::PickCube,
        Self::HoldCube,
        Self::Stabilize,
        Self::ApproachLayer,
        Self::GraspLayer,
        Self::RotateLayer,
        Self::ReleaseLayer,
        Self::VerifyLayer,
        Self::ReorientCube,
        Self::PlaceCube,
    ];

    /// Parse a stable manifest name into a supported skill kind.
    pub fn from_manifest_name(name: &str) -> Option<Self> {
        if let Some(kind) = Self::ALL
            .into_iter()
            .find(|kind| kind.manifest_name() == name)
        {
            return Some(kind);
        }
        match name {
            "open" => Some(Self::HandOpen),
            "pinch" | "brace" | "power" | "hook" | "pad" => {
                Some(Self::HandClose)
            }
            _ => None,
        }
    }
}

/// Typed parameters for each skill kind.
#[derive(Debug, Clone, PartialEq)]
pub enum SkillParams {
    /// Home targets for both hands.
    Home {
        /// Left and right palm targets at home.
        targets: [EndEffectorPose; 2],
    },
    /// End-effector move target.
    MoveEe {
        /// Arm to move.
        side: ArmSide,
        /// Target palm pose.
        target: EndEffectorPose,
    },
    /// Hand synergy command.
    Hand {
        /// Hand to move.
        side: ArmSide,
        /// Requested synergy.
        synergy: HandSynergy,
    },
    /// Touch cube target.
    TouchCube {
        /// Arm that touches the cube.
        side: ArmSide,
        /// Target palm pose.
        target: EndEffectorPose,
    },
    /// Pick up the cube from passive support.
    PickCube {
        /// Hand that performs the top grasp.
        side: ArmSide,
        /// Vertical lift from the measured starting cube center (m).
        lift_height_m: f64,
    },
    /// Bimanual hold with explicit roles.
    HoldCube {
        /// Hand stabilizing the cube.
        stabilizer: ArmSide,
        /// Hand wrapping/turning the cube.
        turner: ArmSide,
    },
    /// Stabilization role for a face turn.
    Stabilize {
        /// Hand holding the cube or opposite layer.
        side: ArmSide,
        /// Target canonical face.
        face: Face,
    },
    /// Approach the target layer for a face turn.
    ApproachLayer {
        /// Stabilizing hand.
        stabilizer: ArmSide,
        /// Turning hand.
        turner: ArmSide,
        /// Target canonical face.
        face: Face,
        /// Cube orientation in which the move is staged.
        orientation: CubeOrientation,
    },
    /// Grasp the target layer for a face turn.
    GraspLayer {
        /// Stabilizing hand.
        stabilizer: ArmSide,
        /// Turning hand.
        turner: ArmSide,
        /// Target canonical face.
        face: Face,
    },
    /// Rotate the target layer by a signed angle.
    RotateLayer {
        /// Stabilizing hand.
        stabilizer: ArmSide,
        /// Turning hand.
        turner: ArmSide,
        /// Target canonical face.
        face: Face,
        /// Signed rotation in degrees (+90 clockwise, -90 counter-clockwise).
        angle_deg: i16,
        /// Cube orientation in which the move is staged.
        orientation: CubeOrientation,
    },
    /// Release the turning hand after a layer rotation.
    ReleaseLayer {
        /// Stabilizing hand.
        stabilizer: ArmSide,
        /// Turning hand.
        turner: ArmSide,
    },
    /// Verify measured layer rotation.
    VerifyLayer {
        /// Hand continuing to cradle the cube.
        stabilizer: ArmSide,
        /// Hand that performed and released the turn.
        turner: ArmSide,
        /// Target canonical face.
        face: Face,
        /// Orientation expected after the move.
        orientation: CubeOrientation,
        /// Cumulative signed angle to verify.
        expected_angle_deg: i16,
    },
    /// Reorient the held cube.
    ReorientCube {
        /// Stabilizing hand.
        stabilizer: ArmSide,
        /// Target top/front/right center colors.
        target_orientation: CubeOrientation,
    },
    /// Place the cube on passive support.
    PlaceCube {
        /// Hand holding the cube.
        side: ArmSide,
        /// Target cube-center position in world coordinates.
        target_position_m: [f64; 3],
    },
}

/// One deterministic skill request.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillGoal {
    /// Caller-assigned command id.
    pub id: CommandId,
    /// Requested skill.
    pub skill: SkillKind,
    /// Skill-specific typed parameters.
    pub params: SkillParams,
    /// Time-to-live from goal acceptance in milliseconds.
    pub ttl_ms: u64,
}

/// Per-tick command emitted by the Skill Layer to the Control Layer.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyCommand {
    /// Monotonic control-tick sequence.
    pub seq: u64,
    /// Active skill id.
    pub skill_id: u64,
    /// Active skill phase.
    pub phase: SkillPhase,
    /// End-effector targets in left/right order.
    pub target_ee: [Option<EndEffectorPose>; 2],
    /// Hand synergy targets in left/right order.
    pub target_hand: [HandSynergy; 2],
    /// Optional six-component end-effector velocity feed-forward.
    pub desired_velocity: [f64; 6],
    /// Remaining command lifetime in control ticks.
    pub ttl_ticks: u32,
    /// When true, the policy must hold the measured pose without advancing.
    pub paused: bool,
}

/// Coherent observation presented to the Task Layer outside the control tick.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskObservation {
    /// Latest physical state snapshot.
    pub snapshot: StateSnapshot,
    /// Active skill goal id, if any.
    pub active_skill_id: Option<CommandId>,
    /// Active skill phase, if any.
    pub active_phase: Option<SkillPhase>,
    /// Latched or current safety fault descriptions.
    pub safety_faults: Vec<String>,
    /// Logical observation timestamp (ms).
    pub timestamp_ms: u64,
}

/// Output produced by a control policy before safety filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyAction {
    /// Actuator controls in model order.
    pub controls: Vec<f64>,
    /// Desired joint positions in model joint order, for diagnostics.
    pub desired_joint_positions_rad: Vec<f64>,
    /// Estimated actuator/joint torques used for limit checks.
    pub estimated_torques_nm: Vec<f64>,
}

/// Observation passed to a policy on one control tick.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyObservation {
    /// Latest coherent physical state.
    pub snapshot: StateSnapshot,
    /// Active per-tick command.
    pub command: PolicyCommand,
    /// Last action applied by the control loop.
    pub last_action: Option<PolicyAction>,
    /// Nominal control period in seconds.
    pub dt_s: f64,
    /// True when this is the first tick after a reset or fault clear.
    pub first_tick: bool,
}
