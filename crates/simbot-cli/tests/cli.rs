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

fn copy_configs_to(directory: &Path) {
    for file in [
        "simbot.toml",
        "control.toml",
        "skills.toml",
        "deepseek.toml",
    ] {
        fs::copy(
            workspace_root().join("configs").join(file),
            directory.join(file),
        )
        .unwrap_or_else(|error| panic!("copy {file}: {error}"));
    }
}

#[test]
fn help_lists_all_subcommands() {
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
    let cases: [&[&str]; 3] = [&["run"], &["solve", "--seed", "7"], &["eval"]];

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

#[test]
fn sim_check_runs_m1_cube_scene() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["sim-check", "--seconds", "1"])
        .output()
        .expect("run sim-check");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert_eq!(
        output.status.code(),
        Some(0),
        "sim-check failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for expected in [
        "simbot sim-check",
        "Bodies (30):",
        "Joints (27):",
        "Actuators (0): none",
        "Cube: mass=97.060 g",
        "Contacts (initial):",
        "Simulation (500 steps @ 500 Hz, 1.000 s simulated",
        "all values finite: yes",
        "[ok] 500 Hz physics",
        "[ok] motor-free cube with free joint",
        "[ok] rest stability",
        "Result: PASS",
    ] {
        assert!(
            stdout.contains(expected),
            "sim-check output missing `{expected}`:\n{stdout}"
        );
    }
}

#[test]
fn sim_check_rejects_nonpositive_duration() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["sim-check", "--seconds", "0"])
        .output()
        .expect("run sim-check");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert_eq!(output.status.code(), Some(1));
    assert!(stderr.contains("positive finite"));
}

#[test]
fn probe_deepseek_missing_key_is_redacted_and_exits_4() {
    let missing = PathBuf::from("/tmp/definitely-missing-simbot-probe-key");
    let output = simbot()
        .current_dir(workspace_root())
        .env("SIMBOT_DEEPSEEK_KEY_FILE", &missing)
        .args(["probe", "deepseek"])
        .output()
        .expect("run probe");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let combined =
        format!("{}{}", stdout, String::from_utf8_lossy(&output.stderr));

    assert_eq!(output.status.code(), Some(4));
    assert!(stdout.contains("simbot probe deepseek"));
    assert!(stdout.contains("Outcome: network_or_auth_error"));
    assert!(stdout.contains("DeepSeek key unavailable"));
    assert!(combined.contains(&missing.display().to_string()));
}

#[cfg(unix)]
#[test]
fn probe_deepseek_network_error_redacts_key_and_warns_on_mode() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("tempdir");
    copy_configs_to(directory.path());
    let deepseek_path = directory.path().join("deepseek.toml");
    let contents = fs::read_to_string(&deepseek_path).expect("read config");
    let contents = contents.replace(
        "base_url = \"https://api.deepseek.com\"",
        "base_url = \"http://127.0.0.1:9\"",
    );
    assert!(contents.contains("http://127.0.0.1:9"));
    fs::write(&deepseek_path, contents).expect("write config");

    let key_path = directory.path().join("key");
    let secret = "sk-test-cli-probe-secret-123456";
    fs::write(&key_path, format!("{secret}\n")).expect("write key");
    let mut permissions =
        fs::metadata(&key_path).expect("metadata").permissions();
    permissions.set_mode(0o644);
    fs::set_permissions(&key_path, permissions).expect("chmod");

    let output = simbot()
        .current_dir(workspace_root())
        .env("SIMBOT_DEEPSEEK_KEY_FILE", &key_path)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .arg("--config-dir")
        .arg(directory.path())
        .args(["probe", "deepseek"])
        .output()
        .expect("run probe");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}{stderr}");

    assert_eq!(output.status.code(), Some(4), "output:\n{combined}");
    assert!(!combined.contains(secret), "leaked key:\n{combined}");
    assert!(combined.contains("Outcome: network_or_auth_error"));
    assert!(combined.contains("Models endpoint: failed"));
    assert!(combined.contains(&key_path.display().to_string()));
    assert!(combined.contains("0644"));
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

#[cfg(unix)]
#[ignore = "requires loopback socket permission"]
#[test]
fn probe_deepseek_mock_server_supported_and_rejected() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        os::unix::fs::PermissionsExt,
        thread,
    };

    fn run_probe_with_server(
        secret: &str,
        models_body: &'static str,
        chat_status: u16,
        chat_body: &'static str,
    ) -> (std::process::Output, Vec<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            let mut request_bodies = Vec::new();
            for index in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .expect("timeout");
                let mut buffer = Vec::new();
                let mut temp = [0_u8; 4096];
                let header_end;
                loop {
                    let read = stream.read(&mut temp).expect("read");
                    assert!(read > 0, "connection closed");
                    buffer.extend_from_slice(&temp[..read]);
                    if let Some(position) =
                        buffer.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = position + 4;
                        break;
                    }
                }
                let headers =
                    String::from_utf8_lossy(&buffer[..header_end]).into_owned();
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buffer.len() < header_end + content_length {
                    let read = stream.read(&mut temp).expect("read body");
                    if read == 0 {
                        break;
                    }
                    buffer.extend_from_slice(&temp[..read]);
                }
                request_bodies.push(
                    String::from_utf8_lossy(
                        &buffer[header_end..header_end + content_length],
                    )
                    .into_owned(),
                );
                let (status, body) = if index == 0 {
                    (200, models_body)
                } else {
                    (chat_status, chat_body)
                };
                let response = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).expect("write");
            }
            request_bodies
        });

        let directory = tempfile::tempdir().expect("tempdir");
        copy_configs_to(directory.path());
        let deepseek_path = directory.path().join("deepseek.toml");
        let contents = fs::read_to_string(&deepseek_path).expect("read");
        let contents = contents.replace(
            "base_url = \"https://api.deepseek.com\"",
            &format!("base_url = \"http://{address}\""),
        );
        fs::write(&deepseek_path, contents).expect("write");
        let key_path = directory.path().join("key");
        fs::write(&key_path, format!("{secret}\n")).expect("write key");
        let mut permissions =
            fs::metadata(&key_path).expect("metadata").permissions();
        permissions.set_mode(0o600);
        fs::set_permissions(&key_path, permissions).expect("chmod");
        let output = simbot()
            .current_dir(workspace_root())
            .env("SIMBOT_DEEPSEEK_KEY_FILE", &key_path)
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("ALL_PROXY")
            .arg("--config-dir")
            .arg(directory.path())
            .args(["probe", "deepseek"])
            .output()
            .expect("run probe");
        let requests = handle.join().expect("server thread");
        (output, requests)
    }

    let secret = "sk-test-cli-mock-secret-123456";
    let (output, requests) = run_probe_with_server(
        secret,
        r#"{"data":[{"id":"deepseek-v4-flash"}]}"#,
        200,
        r#"{"choices":[{"message":{"role":"assistant","content":"red"}}]}"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let combined =
        format!("{}{}", stdout, String::from_utf8_lossy(&output.stderr));
    assert_eq!(output.status.code(), Some(0), "output:\n{combined}");
    assert!(combined.contains("Outcome: image_input_supported"));
    assert!(!combined.contains(secret));
    assert_eq!(requests.len(), 2);
    assert!(requests[1].contains("image_url"));
    assert!(requests[1].contains("data:image/png;base64,"));

    let (output, _) = run_probe_with_server(
        secret,
        r#"{"data":[{"id":"deepseek-v4-flash"}]}"#,
        400,
        r#"{"error":{"message":"image_url is not supported","type":"invalid_request_error"}}"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let combined =
        format!("{}{}", stdout, String::from_utf8_lossy(&output.stderr));
    assert_eq!(output.status.code(), Some(3), "output:\n{combined}");
    assert!(combined.contains("Outcome: image_input_rejected"));
    assert!(combined.contains("not supported"));
    assert!(!combined.contains(secret));
}
