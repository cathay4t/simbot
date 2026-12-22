//! Pure report construction for `simbot doctor`.

use std::path::PathBuf;

use simbot_core::deepseek::key::{KeyError, KeyWarning, LoadedDeepSeekKey};

use crate::probes::{MujocoInputs, SystemInputs};

/// Status of one doctor check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    /// Check passed.
    Ok,
    /// Check passed with a non-fatal warning.
    Warn,
    /// Check failed.
    Fail,
}

impl CheckStatus {
    fn tag(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }
}

/// One line in the doctor report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    /// Check status.
    pub status: CheckStatus,
    /// Short check label.
    pub label: String,
    /// Safe, redacted detail text.
    pub detail: String,
}

/// Counts of check statuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    /// Number of passing checks.
    pub ok: usize,
    /// Number of warnings.
    pub warn: usize,
    /// Number of failures.
    pub fail: usize,
}

/// Rendered doctor diagnostics.
#[derive(Debug, Clone, Default)]
pub struct DoctorReport {
    checks: Vec<Check>,
}

impl DoctorReport {
    /// Add a passing check.
    pub fn ok(&mut self, label: impl Into<String>, detail: impl Into<String>) {
        self.push(CheckStatus::Ok, label, detail);
    }

    /// Add a warning check.
    pub fn warn(
        &mut self,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.push(CheckStatus::Warn, label, detail);
    }

    /// Add a failing check.
    pub fn fail(
        &mut self,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.push(CheckStatus::Fail, label, detail);
    }

    /// Add a check with an explicit status.
    pub fn push(
        &mut self,
        status: CheckStatus,
        label: impl Into<String>,
        detail: impl Into<String>,
    ) {
        self.checks.push(Check {
            status,
            label: label.into(),
            detail: detail.into(),
        });
    }

    /// Return all checks in insertion order.
    pub fn checks(&self) -> &[Check] {
        &self.checks
    }

    /// Count passing, warning, and failing checks.
    pub fn counts(&self) -> Counts {
        let mut counts = Counts::default();
        for check in &self.checks {
            match check.status {
                CheckStatus::Ok => counts.ok += 1,
                CheckStatus::Warn => counts.warn += 1,
                CheckStatus::Fail => counts.fail += 1,
            }
        }
        counts
    }

    /// Return true when at least one check failed.
    pub fn has_failures(&self) -> bool {
        self.checks
            .iter()
            .any(|check| check.status == CheckStatus::Fail)
    }

    /// Render the report as human-readable lines.
    pub fn render(&self) -> String {
        let mut output = String::new();
        for check in &self.checks {
            output.push_str(&format!(
                "[{}] {}: {}\n",
                check.status.tag(),
                check.label,
                check.detail
            ));
        }
        let counts = self.counts();
        let warning_suffix = if counts.warn == 1 { "" } else { "s" };
        output.push_str(&format!(
            "\nSummary: {} ok, {} warning{warning_suffix}, {} failed\n",
            counts.ok, counts.warn, counts.fail
        ));
        output
    }
}

/// A parsed numeric version triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    /// Major version.
    pub major: u64,
    /// Minor version.
    pub minor: u64,
    /// Patch version.
    pub patch: u64,
}

/// Parse a version token such as `1.100.1` or `4.1.0-nightly`.
pub fn parse_version_token(token: &str) -> Option<Version> {
    let mut parts = token.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch_part = parts.next().unwrap_or("0");
    let patch_digits: String = patch_part
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    let patch = if patch_digits.is_empty() {
        0
    } else {
        patch_digits.parse().ok()?
    };
    Some(Version {
        major,
        minor,
        patch,
    })
}

/// Parse a tool version line such as `rustc 1.100.1 (hash date)`.
pub fn parse_tool_version(output: &str, tool: &str) -> Option<Version> {
    let mut words = output.split_whitespace();
    let program = words.next()?;
    if program != tool {
        return None;
    }
    parse_version_token(words.next()?)
}

/// Build the doctor report from collected host observations.
///
/// The returned report never contains raw DeepSeek key material.
pub fn build_report(inputs: &SystemInputs) -> DoctorReport {
    let mut report = DoctorReport::default();

    check_rust(&mut report, &inputs.rustc, &inputs.msrv);
    match &inputs.cargo {
        Ok(version) => report.ok("Cargo", version.clone()),
        Err(error) => report.fail("Cargo", error.clone()),
    }

    check_mujoco(&mut report, &inputs.mujoco);

    match &inputs.clang {
        Ok(version) => report.ok("clang", version.clone()),
        Err(error) => report.fail("clang", error.clone()),
    }
    check_shared_library(&mut report, "libclang", &inputs.libclang);
    check_shared_library(&mut report, "OpenGL", &inputs.opengl);
    check_shared_library(&mut report, "EGL", &inputs.egl);

    check_key(&mut report, &inputs.key);
    match &inputs.config {
        Ok(_) => report.ok(
            "Config skeletons",
            format!("loaded and validated {}", inputs.config_dir.display()),
        ),
        Err(error) => report.fail("Config skeletons", error.to_string()),
    }

    report
}

fn check_rust(
    report: &mut DoctorReport,
    rustc: &Result<String, String>,
    msrv: &str,
) {
    let output = match rustc {
        Ok(output) => output,
        Err(error) => {
            report.fail("Rust compiler", error.clone());
            return;
        }
    };

    let Some(version) = parse_tool_version(output, "rustc") else {
        report.fail(
            "Rust compiler",
            format!("could not parse rustc version from {output:?}"),
        );
        return;
    };
    let Some(required) = parse_version_token(msrv) else {
        report.fail(
            "Rust compiler",
            format!("workspace MSRV {msrv:?} is not parseable"),
        );
        return;
    };

    if version < required {
        report.fail(
            "Rust compiler",
            format!("{output} is older than workspace MSRV {msrv}"),
        );
    } else {
        report.ok("Rust compiler", format!("{output} (MSRV {msrv})"));
    }
}

fn check_mujoco(report: &mut DoctorReport, mujoco: &MujocoInputs) {
    let build = &mujoco.build;
    if build.pkg_config_version.is_empty() {
        report.fail("MuJoCo pkg-config", "pkg-config reported no version");
    } else {
        let libraries = if build.libraries.is_empty() {
            "none".to_owned()
        } else {
            build.libraries.join(", ")
        };
        report.ok(
            "MuJoCo pkg-config",
            format!("{} (libs: {libraries})", build.pkg_config_version),
        );
    }

    check_path_list(report, "MuJoCo include paths", &build.include_paths);
    check_path_list(report, "MuJoCo library paths", &build.library_paths);

    let runtime = &mujoco.runtime_version_string;
    let mut ffi_ok = true;
    let mut detail = format!(
        "mj_versionString() = {runtime}; mj_version() = {}; header = {}",
        mujoco.runtime_version, mujoco.header_version
    );

    if runtime.is_empty() || runtime == "unknown" {
        ffi_ok = false;
        detail = "mj_versionString() returned no usable version".to_owned();
    } else if let Some(runtime_version) = parse_version_token(runtime) {
        if runtime_version.major != 4 {
            ffi_ok = false;
            detail.push_str("; expected MuJoCo 4.x");
        }
        match parse_version_token(&build.pkg_config_version) {
            Some(pkg_version) if pkg_version == runtime_version => {}
            Some(_) => {
                ffi_ok = false;
                detail.push_str("; runtime and pkg-config versions differ");
            }
            None => {
                ffi_ok = false;
                detail.push_str("; pkg-config version is not parseable");
            }
        }
        if mujoco.runtime_version != mujoco.header_version {
            ffi_ok = false;
            detail.push_str("; runtime and header integer versions differ");
        }
    } else {
        ffi_ok = false;
        detail.push_str("; runtime version is not parseable");
    }

    if ffi_ok {
        report.ok("MuJoCo runtime (FFI)", detail);
    } else {
        report.fail("MuJoCo runtime (FFI)", detail);
    }
}

fn check_path_list(report: &mut DoctorReport, label: &str, paths: &[String]) {
    if paths.is_empty() {
        report.warn(label, "none reported by pkg-config");
    } else {
        report.ok(label, paths.join(", "));
    }
}

fn check_shared_library(
    report: &mut DoctorReport,
    label: &str,
    path: &Option<PathBuf>,
) {
    match path {
        Some(path) => report.ok(label, path.display().to_string()),
        None => report.fail(label, "shared library not found"),
    }
}

fn check_key(
    report: &mut DoctorReport,
    key: &Result<LoadedDeepSeekKey, KeyError>,
) {
    match key {
        Ok(loaded) => {
            report.ok(
                "DeepSeek key file",
                format!("present: {}", loaded.path.display()),
            );
            for warning in &loaded.warnings {
                let detail = match warning {
                    KeyWarning::PermissionsTooWide { .. } => {
                        warning.to_string()
                    }
                };
                report.warn("DeepSeek key permissions", detail);
            }
        }
        Err(error) => report.fail("DeepSeek key file", error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
    };

    use simbot_core::{
        config::ConfigBundle,
        deepseek::key::{DeepSeekKey, KeyWarning},
    };
    use simbot_sim::MujocoBuildInfo;
    use tempfile::tempdir;

    use super::*;

    const SECRET: &str = "sk-test-doctor-secret-value";

    fn workspace_config_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs")
    }

    fn ok_inputs() -> SystemInputs {
        let config_dir = workspace_config_dir();
        let config = ConfigBundle::load_from_dir(&config_dir).expect("configs");
        SystemInputs {
            config_dir,
            msrv: "1.100".to_owned(),
            rustc: Ok("rustc 1.100.1 (test)".to_owned()),
            cargo: Ok("cargo 1.100.1 (test)".to_owned()),
            mujoco: MujocoInputs {
                build: MujocoBuildInfo {
                    pkg_config_version: "4.1.0".to_owned(),
                    include_paths: vec!["/usr/include".to_owned()],
                    library_paths: vec!["/usr/lib".to_owned()],
                    libraries: vec!["mujoco".to_owned()],
                },
                runtime_version_string: "4.1.0".to_owned(),
                runtime_version: 4_001_000,
                header_version: 4_001_000,
            },
            clang: Ok("clang version 23.1.7 (/usr/bin/clang)".to_owned()),
            libclang: Some(PathBuf::from("/usr/lib/libclang.so")),
            opengl: Some(PathBuf::from("/usr/lib/libGL.so.1")),
            egl: Some(PathBuf::from("/usr/lib/libEGL.so.1")),
            key: Ok(LoadedDeepSeekKey {
                key: DeepSeekKey::new(SECRET).expect("key"),
                path: PathBuf::from(
                    "/home/example/.config/simbot_deepseek_key",
                ),
                warnings: vec![KeyWarning::PermissionsTooWide {
                    path: PathBuf::from(
                        "/home/example/.config/simbot_deepseek_key",
                    ),
                    mode: 0o644,
                }],
            }),
            config: Ok(config),
        }
    }

    #[test]
    fn complete_environment_passes_with_warning_and_redacts_key() {
        let inputs = ok_inputs();

        let report = build_report(&inputs);
        let rendered = report.render();
        let counts = report.counts();

        assert!(!report.has_failures());
        assert_eq!(counts.fail, 0);
        assert_eq!(counts.warn, 1);
        assert!(rendered.contains("MuJoCo pkg-config: 4.1.0"));
        assert!(rendered.contains("MuJoCo include paths: /usr/include"));
        assert!(rendered.contains("MuJoCo library paths: /usr/lib"));
        assert!(rendered.contains("mj_versionString() = 4.1.0"));
        assert!(rendered.contains("DeepSeek key file: present:"));
        assert!(rendered.contains("DeepSeek key permissions:"));
        assert!(rendered.contains("0644"));
        assert!(!rendered.contains(SECRET));
    }

    #[test]
    fn missing_key_fails_with_redacted_message() {
        let mut inputs = ok_inputs();
        let missing = PathBuf::from("/tmp/definitely-missing-simbot-key");
        inputs.key = Err(KeyError::Missing(missing));

        let report = build_report(&inputs);
        let rendered = report.render();

        assert!(report.has_failures());
        assert!(
            rendered.contains("DeepSeek key file: DeepSeek key file not found")
        );
        assert!(!rendered.contains(SECRET));
    }

    #[test]
    fn old_rustc_fails_msrv_check() {
        let mut inputs = ok_inputs();
        inputs.rustc = Ok("rustc 1.99.0 (test)".to_owned());

        let report = build_report(&inputs);
        let rendered = report.render();

        assert!(report.has_failures());
        assert!(rendered.contains("older than workspace MSRV 1.100"));
    }

    #[test]
    fn mujoco_runtime_mismatch_fails() {
        let mut inputs = ok_inputs();
        inputs.mujoco.runtime_version_string = "4.2.0".to_owned();

        let report = build_report(&inputs);
        let rendered = report.render();

        assert!(report.has_failures());
        assert!(rendered.contains("runtime and pkg-config versions differ"));
    }

    #[test]
    fn unparseable_mujoco_runtime_fails() {
        let mut inputs = ok_inputs();
        inputs.mujoco.runtime_version_string = "invalid-version".to_owned();

        let report = build_report(&inputs);
        let rendered = report.render();

        assert!(report.has_failures());
        assert!(rendered.contains("runtime version is not parseable"));
    }

    #[test]
    fn missing_image_library_fails() {
        let mut inputs = ok_inputs();
        inputs.egl = None;

        let report = build_report(&inputs);
        let rendered = report.render();

        assert!(report.has_failures());
        assert!(rendered.contains("[fail] EGL: shared library not found"));
    }

    #[cfg(unix)]
    #[test]
    fn permissive_key_warning_does_not_contain_secret() {
        let directory = tempdir().expect("tempdir");
        let key_path = directory.path().join("key");
        fs::write(&key_path, SECRET).expect("write key");
        use std::os::unix::fs::PermissionsExt;
        let mut perms =
            fs::metadata(&key_path).expect("metadata").permissions();
        perms.set_mode(0o644);
        fs::set_permissions(&key_path, perms).expect("chmod");

        let loaded =
            simbot_core::deepseek::key::load_deepseek_key_from_path(&key_path)
                .expect("load key");
        let mut inputs = ok_inputs();
        inputs.key = Ok(loaded);

        let rendered = build_report(&inputs).render();

        assert!(rendered.contains("0644"));
        assert!(!rendered.contains(SECRET));
    }

    #[test]
    fn parses_stable_and_nightly_versions() {
        assert_eq!(
            parse_tool_version("rustc 1.100.1 (abc 2026-11-25)", "rustc"),
            Some(Version {
                major: 1,
                minor: 100,
                patch: 1
            })
        );
        assert_eq!(
            parse_tool_version("rustc 1.103.0-nightly (abc)", "rustc"),
            Some(Version {
                major: 1,
                minor: 103,
                patch: 0
            })
        );
        assert_eq!(
            parse_version_token("4.1.0"),
            Some(Version {
                major: 4,
                minor: 1,
                patch: 0
            })
        );
        assert_eq!(parse_version_token("not-a-version"), None);
    }
}
