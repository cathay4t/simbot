use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn simbot() -> Command {
    Command::new(env!("CARGO_BIN_EXE_simbot"))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

#[test]
fn help_lists_all_m0_subcommands() {
    let output = simbot().arg("--help").output().expect("run --help");
    assert!(output.status.success(), "help failed: {output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf8 help");

    for subcommand in ["doctor", "probe", "sim-check", "run", "solve", "eval"] {
        assert!(
            stdout.contains(subcommand),
            "missing `{subcommand}` in help:\n{stdout}"
        );
    }
}

#[test]
fn every_subcommand_has_help() {
    for subcommand in ["doctor", "probe", "sim-check", "run", "solve", "eval"] {
        let output = simbot()
            .args([subcommand, "--help"])
            .output()
            .expect("run subcommand help");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "`{subcommand} --help` failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("Usage:"),
            "`{subcommand} --help` lacks usage:\n{stdout}"
        );
    }
}

#[test]
fn planned_commands_do_not_pretend_to_run() {
    let cases: [&[&str]; 5] = [
        &["probe"],
        &["probe", "deepseek"],
        &["sim-check"],
        &["run"],
        &["solve", "--seed", "7"],
    ];

    for args in cases {
        let output = simbot().args(args).output().expect("run stub");
        assert_eq!(
            output.status.code(),
            Some(2),
            "expected not-implemented exit for {args:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("planned"),
            "stub output for {args:?} is unclear:\n{stderr}"
        );
    }

    let output = simbot().arg("eval").output().expect("run eval stub");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("planned"));
}

#[test]
fn solve_stub_echoes_seed_without_running() {
    let output = simbot()
        .args(["solve", "--seed", "42"])
        .output()
        .expect("run solve stub");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert_eq!(output.status.code(), Some(2));
    assert!(stderr.contains("seed 42"));
    assert!(stderr.contains("no simulation or DeepSeek call was made"));
}

#[cfg(unix)]
#[test]
fn doctor_reports_key_status_without_leaking_key() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("tempdir");
    let key_path = directory.path().join("deepseek_key");
    let secret = "sk-test-doctor-integration-secret-123456";
    fs::write(&key_path, format!("{secret}\n")).expect("write key");
    let mut permissions =
        fs::metadata(&key_path).expect("metadata").permissions();
    permissions.set_mode(0o644);
    fs::set_permissions(&key_path, permissions).expect("chmod");

    let output = simbot()
        .current_dir(workspace_root())
        .env("SIMBOT_DEEPSEEK_KEY_FILE", &key_path)
        .arg("doctor")
        .output()
        .expect("run doctor");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}{stderr}");

    assert!(
        !combined.contains(secret),
        "doctor output leaked the key:\n{combined}"
    );
    assert!(
        combined.contains(&key_path.display().to_string()),
        "doctor did not report key path:\n{combined}"
    );
    assert!(
        combined.contains("0644"),
        "doctor did not report key permission warning:\n{combined}"
    );
    assert!(
        combined.contains("MuJoCo runtime (FFI)"),
        "doctor did not report MuJoCo FFI status:\n{combined}"
    );
    assert!(
        combined.contains("Config skeletons"),
        "doctor did not report config validation:\n{combined}"
    );
    assert!(stdout.contains("simbot doctor"));
}
