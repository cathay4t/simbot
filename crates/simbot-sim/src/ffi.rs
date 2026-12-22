//! Sole unsafe FFI boundary for MuJoCo.
//!
//! Bindings are generated from the installed MuJoCo 4.x headers at build time.
//! All other modules in the workspace must access MuJoCo through the safe
//! wrappers re-exported from this crate.

#![allow(
    dead_code,
    unused_imports,
    clippy::all,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unsafe_code
)]

use std::{ffi::CStr, fmt};

include!(concat!(env!("OUT_DIR"), "/mujoco_bindings.rs"));

const LIST_SEPARATOR: char = '\u{1f}';

/// MuJoCo installation metadata captured by the pkg-config build probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MujocoBuildInfo {
    /// Version reported by the `mujoco.pc` pkg-config file.
    pub pkg_config_version: String,
    /// Include paths reported by pkg-config.
    pub include_paths: Vec<String>,
    /// Library search paths reported by pkg-config.
    pub library_paths: Vec<String>,
    /// Library names reported by pkg-config.
    pub libraries: Vec<String>,
}

impl fmt::Display for MujocoBuildInfo {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "pkg-config {} (include: {}; library: {}; libs: {})",
            self.pkg_config_version,
            join_for_display(&self.include_paths),
            join_for_display(&self.library_paths),
            join_for_display(&self.libraries),
        )
    }
}

/// Return the MuJoCo build metadata captured by `build.rs`.
pub fn build_info() -> MujocoBuildInfo {
    MujocoBuildInfo {
        pkg_config_version: env!("SIMBOT_MUJOCO_PKG_VERSION").to_owned(),
        include_paths: split_list(env!("SIMBOT_MUJOCO_INCLUDE_PATHS")),
        library_paths: split_list(env!("SIMBOT_MUJOCO_LIBRARY_PATHS")),
        libraries: split_list(env!("SIMBOT_MUJOCO_LIBRARIES")),
    }
}

/// Return the MuJoCo version string from the linked library via
/// `mj_versionString`.
pub fn runtime_version_string() -> &'static str {
    // SAFETY: `mj_versionString` takes no arguments and returns a pointer to
    // a NUL-terminated string owned by the MuJoCo library for its lifetime.
    let pointer = unsafe { mj_versionString() };
    if pointer.is_null() {
        return "unknown";
    }

    // SAFETY: the pointer was checked for null and points to a NUL-terminated
    // string whose ownership remains with MuJoCo.
    let c_string = unsafe { CStr::from_ptr(pointer) };
    c_string.to_str().unwrap_or("invalid UTF-8")
}

/// Return the integer MuJoCo version from the linked library.
pub fn runtime_version() -> i32 {
    // SAFETY: `mj_version` is a pure C function with no preconditions.
    unsafe { mj_version() }
}

/// Return the MuJoCo header version compiled into the generated bindings.
pub fn header_version() -> i32 {
    mjVERSION_HEADER as i32
}

fn split_list(value: &str) -> Vec<String> {
    if value.is_empty() {
        Vec::new()
    } else {
        value.split(LIST_SEPARATOR).map(ToOwned::to_owned).collect()
    }
}

fn join_for_display(values: &[String]) -> String {
    if values.is_empty() {
        "none".to_owned()
    } else {
        values.join(", ")
    }
}
