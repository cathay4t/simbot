//! MuJoCo simulation boundary for simbot.
//!
//! M0 provides the verified pkg-config + bindgen build path and a version
//! probe only. Scene loading, physics, state extraction, cameras, and viewer
//! support arrive in later milestones.

pub mod ffi;

pub use ffi::{
    MujocoBuildInfo, build_info, header_version, runtime_version,
    runtime_version_string,
};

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
