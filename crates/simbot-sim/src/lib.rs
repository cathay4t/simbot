//! MuJoCo simulation boundary for simbot.
//!
//! M1 provides the motor-free physical cube scene, 500 Hz stepping, state
//! snapshots, no-cheat audits, stability checks, and an isolated facelet
//! oracle for tests and evaluation. All `unsafe` MuJoCo access stays in
//! [`ffi`].

pub mod ffi;
pub mod model;
pub mod oracle;
pub mod rng;
pub mod state;

pub use ffi::{
    MujocoBuildInfo, build_info, header_version, runtime_version,
    runtime_version_string,
};
pub use model::{SceneAudit, StabilityReport, World, WorldError};
pub use rng::DeterministicRng;
pub use state::{
    ContactMetrics, ContactSummary, CubeState, HingeAngle, StateSnapshot,
};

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
