//! MuJoCo simulation boundary for simbot.
//!
//! M2 provides the motor-free physical cube scene, the humanoid upper-body
//! robot, 500 Hz stepping, state snapshots, no-cheat and topology audits,
//! home-pose stability checks, model-derived arm IK, offscreen stereo eye
//! rendering, an optional debug viewer, and an isolated facelet oracle for
//! tests and evaluation. M4 adds the single-owner 50 Hz control runtime,
//! scripted IK/PD policy with gravity compensation, hand synergies, and
//! safety-filtered actuator writes. All `unsafe` MuJoCo/EGL/GL access stays
//! in [`ffi`].

pub mod camera;
pub mod control;
pub mod ffi;
pub mod ik;
pub mod model;
pub mod oracle;
pub mod policy;
pub mod rng;
pub mod scramble;
pub mod state;
pub mod viewer;

pub use camera::{
    CameraError, CameraFrame, CameraWorker, OffscreenRenderer, RenderOptions,
    RgbImage,
};
pub use control::{
    ControlDaemonOptions, ControlDaemonReport, ControlDaemonStatus,
    ControlDaemonViewer, ControlRunOptions, ControlRunReport, ControlRuntime,
    ControlRuntimeError, safe_primitive_goals, validate_runtime_config,
};
pub use ffi::{
    CameraAction, FreeCamera, FreeCameraController, MujocoBuildInfo,
    MujocoSnapshot, RenderContext, RenderScene, SurfacelessEglContext,
    build_info, header_version, runtime_version, runtime_version_string,
};
pub use ik::{
    ArmFk, ArmIkSolution, ArmKinematics, ArmSide, IkError, PalmTarget,
    verify_workspace_reachability, workspace_targets,
};
pub use model::{
    CameraInfo, RobotStabilityReport, RobotTopology, SceneAudit,
    StabilityReport, World, WorldError,
};
pub use policy::ScriptedPolicy;
pub use rng::DeterministicRng;
pub use scramble::{CubeScramble, DEFAULT_SCRAMBLE_MOVES, ScrambleError};
pub use state::{
    ActuatorForceState, ContactMetrics, ContactSummary, CubeState,
    EndEffectorState, HingeAngle, JointState, JointTorqueState, RobotState,
    StateSnapshot,
};
pub use viewer::{SnapshotSlot, Viewer, ViewerControl, ViewerError};

/// Documented M1 rest-stability limits used by `sim-check` and tests.
pub mod stability_limits {
    /// Maximum allowed cube position drift over 60 simulated seconds (1 mm).
    pub const POSITION_DRIFT_M: f64 = 0.001;
    /// Maximum allowed cube orientation drift (0.5 degrees).
    pub const ORIENTATION_DRIFT_DEG: f64 = 0.5;
    /// Maximum allowed cubelet rotation relative to the core (0.5 degrees).
    pub const CUBELET_ROTATION_DEG: f64 = 0.5;
    /// Maximum allowed center hinge angle (0.5 degrees in radians).
    pub const HINGE_ANGLE_RAD: f64 = 0.5 * std::f64::consts::PI / 180.0;
    /// Maximum allowed contact penetration (0.5 mm).
    pub const PENETRATION_M: f64 = 0.0005;
}

/// Documented M2 robot and camera contract values.
pub mod robot_spec {
    /// Stereo eye capture width in pixels.
    pub const CAPTURE_WIDTH: usize = 640;
    /// Stereo eye capture height in pixels.
    pub const CAPTURE_HEIGHT: usize = 480;
    /// Nominal eye baseline (65 mm).
    pub const EYE_BASELINE_M: f64 = 0.065;
    /// Minimum allowed horizontal field of view (degrees).
    pub const MIN_HFOV_DEG: f64 = 65.0;
    /// Maximum allowed horizontal field of view (degrees).
    pub const MAX_HFOV_DEG: f64 = 75.0;
    /// The only perception cameras in the robot model.
    pub const CAPTURE_CAMERAS: [&str; 2] = ["eye_left", "eye_right"];
    /// Degrees of freedom per arm.
    pub const ARM_DOFS: usize = 7;
    /// Minimum degrees of freedom per five-finger hand.
    pub const HAND_DOFS_MIN: usize = 12;
    /// Maximum degrees of freedom per five-finger hand.
    pub const HAND_DOFS_MAX: usize = 16;
    /// Fingers plus opposable thumb per hand.
    pub const DIGITS_PER_HAND: usize = 5;
}

/// Documented M2 robot home-stability limits used by `sim-check` and tests.
pub mod robot_limits {
    /// Maximum allowed robot joint drift from the home pose (1.0 degree).
    pub const HOME_JOINT_DRIFT_RAD: f64 = 1.0 * std::f64::consts::PI / 180.0;
    /// Numerical tolerance for joint limit violations (rad).
    pub const JOINT_LIMIT_TOLERANCE_RAD: f64 = 1.0e-4;
    /// Maximum allowed contact force at rest (N).
    pub const MAX_HOME_CONTACT_FORCE_N: f64 = 30.0;
}

/// Official cube target values (from the MuJoCo model README).
pub mod official_cube {
    /// Cube edge length in metres (57 mm).
    pub const EDGE_M: f64 = 0.057;
    /// Total cube mass in kilograms (97.1 g).
    pub const MASS_KG: f64 = 0.0971;
    /// Official calibrated whole-cube inertia (kg m^2).
    pub const INERTIA_KG_M2: f64 = 4.9947e-5;
    /// Official breakaway detent torque target (N m).
    pub const BREAKAWAY_TORQUE_NM: f64 = 0.17;
    /// Official kinetic turning torque target (N m).
    pub const KINETIC_TORQUE_NM: f64 = 0.10;
    /// Official outer-shell sliding friction.
    pub const OUTER_SLIDING_FRICTION: f64 = 0.462;
    /// Official seam_glide friction.
    pub const SEAM_GLIDE_FRICTION: f64 = 0.1525;
    /// Official seam_glide_ce friction.
    pub const SEAM_GLIDE_CE_FRICTION: f64 = 0.0885;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_reports_mujoco_4_runtime() {
        let version = runtime_version_string();
        assert!(
            version.starts_with("4."),
            "expected MuJoCo 4.x from FFI, got {version:?}"
        );
        assert!(runtime_version() > 0);
    }

    #[test]
    fn pkg_config_build_info_is_populated() {
        let info = build_info();
        assert!(!info.pkg_config_version.is_empty());
        assert!(!info.libraries.is_empty());
    }

    #[test]
    fn header_and_runtime_versions_match() {
        assert_eq!(header_version(), runtime_version());
    }
}
