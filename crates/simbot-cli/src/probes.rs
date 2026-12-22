//! Host probing used by `simbot doctor`.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use simbot_core::{
    config::{ConfigBundle, ConfigError},
    deepseek::key::{KeyError, LoadedDeepSeekKey, load_deepseek_key},
};
use simbot_sim::MujocoBuildInfo;

const STANDARD_LIBRARY_DIRS: [&str; 7] = [
    "/usr/lib",
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/lib",
    "/lib",
    "/lib64",
    "/lib/x86_64-linux-gnu",
];

/// MuJoCo build and runtime information for diagnostics.
#[derive(Debug)]
pub struct MujocoInputs {
    /// pkg-config metadata captured by `simbot-sim/build.rs`.
    pub build: MujocoBuildInfo,
    /// Runtime version from `mj_versionString`.
    pub runtime_version_string: String,
    /// Runtime integer version from `mj_version`.
    pub runtime_version: i32,
    /// Header integer version compiled into the bindings.
    pub header_version: i32,
}

/// Raw host observations consumed by the pure doctor report builder.
#[derive(Debug)]
pub struct SystemInputs {
    /// Config directory inspected by the doctor.
    pub config_dir: PathBuf,
    /// Workspace MSRV declared in `Cargo.toml`.
    pub msrv: String,
    /// `rustc --version` output or probe error.
    pub rustc: Result<String, String>,
    /// `cargo --version` output or probe error.
    pub cargo: Result<String, String>,
    /// MuJoCo build and FFI version data.
    pub mujoco: MujocoInputs,
    /// `clang --version` output and executable path, or probe error.
    pub clang: Result<String, String>,
    /// Located `libclang` shared library, if present.
    pub libclang: Option<PathBuf>,
    /// Located OpenGL shared library, if present.
    pub opengl: Option<PathBuf>,
    /// Located EGL shared library, if present.
    pub egl: Option<PathBuf>,
    /// DeepSeek key load result; its `Debug` representation is redacted.
    pub key: Result<LoadedDeepSeekKey, KeyError>,
    /// Loaded config skeletons or error.
    pub config: Result<ConfigBundle, ConfigError>,
}

/// Collect current host observations without mutating global state.
pub fn collect(config_dir: &Path) -> SystemInputs {
    SystemInputs {
        config_dir: config_dir.to_path_buf(),
        msrv: simbot_core::MSRV.to_owned(),
        rustc: probe_command("rustc", &["--version"]),
        cargo: probe_command("cargo", &["--version"]),
        mujoco: probe_mujoco(),
        clang: probe_clang(),
        libclang: find_shared_library("libclang.so", Some("LIBCLANG_PATH")),
        opengl: find_shared_library("libGL.so", None),
        egl: find_shared_library("libEGL.so", None),
        key: load_deepseek_key(),
        config: ConfigBundle::load_from_dir(config_dir),
    }
}

fn probe_mujoco() -> MujocoInputs {
    MujocoInputs {
        build: simbot_sim::build_info(),
        runtime_version_string: simbot_sim::runtime_version_string().to_owned(),
        runtime_version: simbot_sim::runtime_version(),
        header_version: simbot_sim::header_version(),
    }
}

fn probe_clang() -> Result<String, String> {
    let path = find_executable("clang")
        .ok_or_else(|| "clang executable not found in PATH".to_owned())?;
    let program = path.to_string_lossy();
    let version = probe_command(&program, &["--version"])?;
    Ok(format!("{version} ({})", path.display()))
}

fn probe_command(program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|error| format!("failed to run {program}: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(if stderr.is_empty() {
            format!("{program} exited with {}", output.status)
        } else {
            format!("{program} failed: {stderr}")
        });
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout.lines().next().unwrap_or_default().trim();
    if first_line.is_empty() {
        Err(format!("{program} produced no version output"))
    } else {
        Ok(first_line.to_owned())
    }
}

fn find_executable(name: &str) -> Option<PathBuf> {
    env::var_os("PATH").and_then(|paths| {
        env::split_paths(&paths)
            .map(|directory| directory.join(name))
            .find(|candidate| is_executable(candidate))
    })
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    fs::metadata(path)
        .map(|metadata| {
            metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
        })
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn find_shared_library(
    prefix: &str,
    env_dir_var: Option<&str>,
) -> Option<PathBuf> {
    if let Some(var) = env_dir_var
        && let Some(value) = env::var_os(var)
    {
        let path = PathBuf::from(value);
        if path.is_file() {
            let matches = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(prefix));
            if matches {
                return Some(path);
            }
        } else if let Some(found) = find_in_directory(&path, prefix) {
            return Some(found);
        }
    }

    if let Some(paths) = env::var_os("LD_LIBRARY_PATH") {
        for directory in env::split_paths(&paths) {
            if let Some(found) = find_in_directory(&directory, prefix) {
                return Some(found);
            }
        }
    }

    if let Some(found) = find_via_ldconfig(prefix) {
        return Some(found);
    }

    STANDARD_LIBRARY_DIRS
        .iter()
        .find_map(|directory| find_in_directory(Path::new(directory), prefix))
}

fn find_via_ldconfig(prefix: &str) -> Option<PathBuf> {
    let output = Command::new("ldconfig").arg("-p").output().ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut candidates: Vec<PathBuf> = stdout
        .lines()
        .filter_map(|line| {
            let (name, path) = line.split_once(" => ")?;
            let library_name = name.split_whitespace().next()?;
            if !library_name.starts_with(prefix) {
                return None;
            }
            let path = PathBuf::from(path.trim());
            path.is_file().then_some(path)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn find_in_directory(directory: &Path, prefix: &str) -> Option<PathBuf> {
    let exact = directory.join(prefix);
    if exact.is_file() {
        return Some(exact);
    }

    let mut matches: Vec<PathBuf> = fs::read_dir(directory)
        .ok()?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name();
            let name = name.to_str()?;
            if !name.starts_with(prefix) {
                return None;
            }
            let path = entry.path();
            path.is_file().then_some(path)
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn finds_shared_library_by_prefix_in_directory() {
        let directory = tempdir().expect("tempdir");
        fs::write(directory.path().join("libGL.so.1"), b"").expect("write");

        let found = find_in_directory(directory.path(), "libGL.so");

        assert_eq!(found, Some(directory.path().join("libGL.so.1")));
    }

    #[test]
    fn prefers_unversioned_shared_library_name() {
        let directory = tempdir().expect("tempdir");
        fs::write(directory.path().join("libGL.so.1"), b"").expect("write");
        fs::write(directory.path().join("libGL.so"), b"").expect("write");

        let found = find_in_directory(directory.path(), "libGL.so");

        assert_eq!(found, Some(directory.path().join("libGL.so")));
    }
}
