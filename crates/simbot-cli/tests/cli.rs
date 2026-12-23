use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn simbot() -> Command {
    Command::new(env!("CARGO_BIN_EXE_simbot"))
}

fn simbot_in(runtime_dir: &Path) -> Command {
    let mut command = simbot();
    command
        .current_dir(workspace_root())
        .arg("--runtime-dir")
        .arg(runtime_dir);
    command
}

struct BackgroundDaemon {
    runtime: tempfile::TempDir,
}

impl BackgroundDaemon {
    fn start() -> Self {
        Self::start_with_seed(1)
    }

    fn start_with_seed(seed: u64) -> Self {
        let runtime = tempfile::tempdir().expect("runtime tempdir");
        let output = simbot_in(runtime.path())
            .args(["up", "--headless", "--seed", &seed.to_string()])
            .output()
            .expect("simbot up");
        assert!(
            output.status.success(),
            "simbot up failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Self { runtime }
    }
}

impl Drop for BackgroundDaemon {
    fn drop(&mut self) {
        let _ = simbot_in(self.runtime.path()).arg("down").output();
    }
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

    for subcommand in [
        "doctor",
        "probe",
        "sim-check",
        "capture",
        "view",
        "observe",
        "up",
        "down",
        "pick",
        "run",
        "solve",
        "eval",
    ] {
        assert!(
            stdout.contains(subcommand),
            "missing `{subcommand}` in help:\n{stdout}"
        );
    }
}

#[test]
fn every_subcommand_has_help() {
    for subcommand in [
        "doctor",
        "probe",
        "sim-check",
        "capture",
        "view",
        "observe",
        "up",
        "down",
        "pick",
        "run",
        "solve",
        "eval",
    ] {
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
    let output = simbot().arg("eval").output().expect("run stub");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("planned"),
        "eval stub output is unclear:\n{stderr}"
    );
}

#[test]
fn run_executes_safe_primitives_and_verifies_deterministic_replay() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["run", "--verify-replay"])
        .output()
        .expect("run control primitives");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "simbot run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("Mode: headless"), "{stdout}");
    assert!(stdout.contains("tick_work_ms:"), "{stdout}");
    assert!(stdout.contains("skills: completed=6 failed=0"), "{stdout}");
    assert!(stdout.contains("Replay state hashes: MATCH"), "{stdout}");
    assert!(stdout.contains("no-cheat: audit=true"), "{stdout}");
    assert!(stdout.contains("cube_actuators=0"), "{stdout}");
    assert!(stdout.contains("qpos_writes=0"), "{stdout}");
    assert!(stdout.contains("Result: PASS"), "{stdout}");
}

#[test]
fn run_paced_idle_reports_deadline_telemetry() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["run", "--mode", "paced", "--idle-only", "--max-ticks", "3"])
        .output()
        .expect("run paced control loop");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "simbot paced run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("Mode: paced"), "{stdout}");
    assert!(stdout.contains("ticks=3"), "{stdout}");
    assert!(stdout.contains("tick_work_ms:"), "{stdout}");
    assert!(stdout.contains("paced_missed_ticks:"), "{stdout}");
    assert!(stdout.contains("Result: PASS"), "{stdout}");
}

#[test]
fn solve_live_reports_m5_gate_without_motion_or_api() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["solve", "--seed", "42"])
        .output()
        .expect("run solve live");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert_eq!(output.status.code(), Some(2), "{stdout}\n{stderr}");
    assert!(stdout.contains("Seed: 42"), "{stdout}");
    assert!(stdout.contains("Status: BLOCKED"), "{stdout}");
    assert!(stdout.contains("M5"), "{stdout}");
    assert!(
        stdout.contains("No DeepSeek calls or robot motion were performed"),
        "{stdout}"
    );
}

#[test]
fn solve_replay_rejects_missing_trace() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["solve", "--replay", "/no/such/m6-trace.json"])
        .output()
        .expect("run solve replay");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("failed to read solve trace"), "{stderr}");
}

#[test]
fn sim_check_runs_m2_robot_scene() {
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
        "Bodies (82):",
        "Joints (75):",
        "Actuators (48):",
        "Cube: mass=97.060 g",
        "Robot: 2 arms (7/7 DoF each), 2 hands (16/16 DoF each, 5/5 digits), 2-DoF neck, 2 cameras",
        "camera eye_left (id 0): body=head",
        "camera eye_right (id 1): body=head",
        "eye baseline: 65.000 mm",
        "Robot simulation (500 steps @ 500 Hz, 1.000 s simulated, 50 control ticks @ 50 Hz",
        "max robot joint drift:",
        "robot contacts: max 0 simultaneous",
        "all values finite: yes",
        "[ok] 500 Hz physics",
        "[ok] motor-free cube with free joint",
        "[ok] robot morphology: 2 arms, 2 hands, 5 digits per hand, 2-DoF neck",
        "[ok] exactly two 7-DoF arms, two five-finger hands, and two eye cameras",
        "[ok] robot home pose",
        "Result: PASS",
    ] {
        assert!(
            stdout.contains(expected),
            "sim-check output missing `{expected}`:\n{stdout}"
        );
    }
}

#[test]
fn sim_check_still_supports_m1_cube_scene_config() {
    let directory = tempfile::tempdir().expect("tempdir");
    copy_configs_to(directory.path());
    let simbot_path = directory.path().join("simbot.toml");
    let scene = workspace_root().join("assets/cube/scene.xml");
    let contents = fs::read_to_string(&simbot_path).expect("read simbot.toml");
    fs::write(
        &simbot_path,
        contents.replace(
            "scene = \"assets/robots/simbot/scene.xml\"",
            &format!("scene = \"{}\"", scene.display()),
        ),
    )
    .expect("write simbot.toml");

    let output = simbot()
        .current_dir(workspace_root())
        .arg("--config-dir")
        .arg(directory.path())
        .args(["sim-check", "--seconds", "1"])
        .output()
        .expect("run M1 sim-check");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert_eq!(
        output.status.code(),
        Some(0),
        "M1 sim-check failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for expected in [
        "Bodies (30):",
        "Joints (27):",
        "Actuators (0): none",
        "[ok] rest stability",
        "Result: PASS",
    ] {
        assert!(
            stdout.contains(expected),
            "M1 sim-check output missing `{expected}`:\n{stdout}"
        );
    }
}

#[test]
fn capture_poses_3_writes_six_valid_rgb_frames_and_metadata() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("capture");
    let output = simbot()
        .current_dir(workspace_root())
        .args(["capture", "--poses", "3", "--output"])
        .arg(&output_dir)
        .output()
        .expect("run capture");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "capture failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("Frames written: 6"), "{stdout}");
    assert!(stdout.contains("Result: PASS"), "{stdout}");

    let manifest_path = output_dir.join("manifest.json");
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&manifest_path).expect("read manifest"),
    )
    .expect("parse manifest");
    assert_eq!(manifest["schema_version"], 1);
    assert_eq!(manifest["poses_requested"], 3);
    assert_eq!(manifest["pose_count"], 3);
    assert_eq!(manifest["frame_count"], 6);
    let frames = manifest["frames"].as_array().expect("frames array");
    assert_eq!(frames.len(), 6);

    let mut per_pose = std::collections::BTreeMap::<u64, Vec<String>>::new();
    for frame in frames {
        let camera = frame["camera_name"]
            .as_str()
            .expect("camera name")
            .to_owned();
        assert!(camera == "eye_left" || camera == "eye_right");
        let image_file = frame["image_file"].as_str().expect("image file");
        let metadata_file =
            frame["metadata_file"].as_str().expect("metadata file");
        let image_path = output_dir.join(image_file);
        let metadata_path = output_dir.join(metadata_file);
        assert!(image_path.is_file(), "missing {}", image_path.display());
        assert!(
            metadata_path.is_file(),
            "missing {}",
            metadata_path.display()
        );

        let sidecar: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(&metadata_path).expect("read sidecar"),
        )
        .expect("parse sidecar");
        assert_eq!(sidecar["view_id"], frame["view_id"]);
        assert_eq!(sidecar["camera_id"], frame["camera_id"]);
        assert_eq!(sidecar["camera_name"], camera);
        assert_eq!(sidecar["pose_index"], frame["pose_index"]);
        assert!(sidecar["head_pan_rad"].as_f64().expect("pan").is_finite());
        assert!(sidecar["head_tilt_rad"].as_f64().expect("tilt").is_finite());
        assert!(sidecar["sim_time_s"].as_f64().expect("sim time") > 0.0);

        let (width, height, pixels) = decode_png_rgb(&image_path);
        assert_eq!((width, height), (640, 480));
        assert_eq!(pixels.len(), 640 * 480 * 3);
        assert!(pixels.iter().any(|value| *value > 8));
        let mean = pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                f64::from(p[0]) * 0.299
                    + f64::from(p[1]) * 0.587
                    + f64::from(p[2]) * 0.114
            })
            .sum::<f64>()
            / (640.0 * 480.0);
        assert!(mean > 20.0, "frame mean luma {mean}");

        per_pose
            .entry(frame["pose_index"].as_u64().expect("pose index"))
            .or_default()
            .push(camera);
    }
    assert_eq!(per_pose.len(), 3);
    for cameras in per_pose.values() {
        assert_eq!(cameras.len(), 2);
        assert!(cameras.contains(&"eye_left".to_owned()));
        assert!(cameras.contains(&"eye_right".to_owned()));
    }
}

#[test]
fn capture_rejects_fewer_than_three_poses() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("capture");
    let output = simbot()
        .current_dir(workspace_root())
        .args(["capture", "--poses", "2", "--output"])
        .arg(&output_dir)
        .output()
        .expect("run capture");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr.contains("--poses must be between 3 and 9"),
        "{stderr}"
    );
    assert!(!output_dir.exists());
}

#[test]
fn view_rejects_nonpositive_duration() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["view", "--seconds", "0"])
        .output()
        .expect("run view");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr.contains("positive finite"), "{stderr}");
}

#[test]
fn view_rejects_out_of_range_duration_before_opening_desktop() {
    let output = simbot()
        .current_dir(workspace_root())
        .args(["view", "--seconds", "1e300"])
        .output()
        .expect("run view");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr.contains("out of range"), "{stderr}");
    assert!(!stderr.contains("debug viewer unavailable"), "{stderr}");
}

fn decode_png_rgb(path: &Path) -> (u32, u32, Vec<u8>) {
    let file = fs::File::open(path).expect("open png");
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().expect("png info");
    let size = reader.output_buffer_size().expect("png buffer size");
    let mut buffer = vec![0_u8; size];
    let info = reader.next_frame(&mut buffer).expect("png frame");
    assert_eq!(info.color_type, png::ColorType::Rgb);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    (
        info.width,
        info.height,
        buffer[..info.buffer_size()].to_vec(),
    )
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

#[test]
fn observe_replay_runs_m3_protocol_and_writes_evaluation_report() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("m3");
    let replay =
        workspace_root().join("tests/recorded_deepseek/m3_valid_bundle.json");
    let output = simbot()
        .current_dir(workspace_root())
        .env(
            "SIMBOT_DEEPSEEK_KEY_FILE",
            "/tmp/definitely-missing-replay-key",
        )
        .args(["observe", "--replay"])
        .arg(&replay)
        .args(["--scramble", "d-layer"])
        .arg("--output")
        .arg(&output_dir)
        .output()
        .expect("run observe replay");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "observe replay failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for expected in [
        "simbot observe (M3 DeepSeek observation and solve-plan protocol)",
        "Mode: replay",
        "Protocol setup: 6 fixed test-only cube presentations",
        "ObserveCube: accepted",
        "Oracle facelets: 54/54 correct (100.0%)",
        "Oracle per face: U=9/9 D=9/9 F=9/9 B=9/9 R=9/9 L=9/9",
        "Oracle orientation: 3/3 correct (100.0%; exact=true)",
        "PlanSolve: accepted",
        "[U R' F2]",
        "Result: PASS",
    ] {
        assert!(
            stdout.contains(expected),
            "observe output missing `{expected}`:\n{stdout}"
        );
    }

    for name in [
        "manifest.json",
        "evaluation.json",
        "observation.json",
        "plan.json",
        "observe_prompt.txt",
        "plan_prompt.txt",
        "report.txt",
    ] {
        assert!(output_dir.join(name).is_file(), "missing artifact {name}");
    }

    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(output_dir.join("manifest.json"))
            .expect("read manifest"),
    )
    .expect("parse manifest");
    assert_eq!(manifest["view_count"], 6);
    let frames = manifest["frames"].as_array().expect("frames");
    assert_eq!(frames.len(), 6);
    let mut covered = Vec::new();
    let mut camera_names = Vec::new();
    for frame in frames {
        let file = output_dir.join(frame["file"].as_str().expect("jpeg file"));
        let bytes = fs::read(&file).expect("read jpeg");
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
        let decoded = image::load_from_memory(&bytes)
            .expect("decode jpeg")
            .to_rgb8();
        assert_eq!(decoded.dimensions(), (640, 480));
        assert!(decoded.pixels().any(|pixel| pixel.0 != [0, 0, 0]));
        assert_eq!(frame["jpeg_sha256"].as_str().expect("sha256").len(), 64);
        camera_names
            .push(frame["camera_name"].as_str().expect("camera").to_owned());
        for face in frame["local_test_only_visible_faces"]
            .as_array()
            .expect("visible faces")
        {
            covered.push(face.as_str().expect("face").to_owned());
        }
    }
    assert!(camera_names.contains(&"eye_left".to_owned()));
    assert!(camera_names.contains(&"eye_right".to_owned()));
    for face in ["U", "D", "F", "B", "R", "L"] {
        assert!(covered.contains(&face.to_owned()), "missing face {face}");
    }

    let evaluation: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(output_dir.join("evaluation.json"))
            .expect("read evaluation"),
    )
    .expect("parse evaluation");
    assert_eq!(evaluation["observation_score"]["correct_facelets"], 54);
    assert_eq!(evaluation["observation_score"]["facelet_accuracy"], 1.0);
    assert_eq!(
        evaluation["observation_score"]["orientation"]["exact"],
        true
    );
    assert_eq!(
        evaluation["plan_moves"],
        serde_json::json!(["U", "R'", "F2"])
    );
    assert_eq!(evaluation["oracle"]["orientation"]["top"], "white");
    assert!(evaluation["observe_call"]["response_sha256"].is_string());
    assert!(evaluation["plan_call"]["response_sha256"].is_string());

    let observe_prompt =
        fs::read_to_string(output_dir.join("observe_prompt.txt"))
            .expect("read observe prompt");
    for leaked in [
        "reference_u_f",
        "yaw_90",
        "flip_y_d_f",
        "fixed single-layer test scramble",
        "[\"orange\",\"orange\",\"orange\"]",
    ] {
        assert!(
            !observe_prompt.contains(leaked),
            "observe prompt leaked local/oracle data `{leaked}`"
        );
    }
    assert!(observe_prompt.contains("first image"));
    assert!(observe_prompt.contains("m3_view_01"));
}

#[test]
fn observe_replay_rejects_low_confidence_observation_without_planning() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("m3-invalid-observation");
    let replay = workspace_root()
        .join("tests/recorded_deepseek/m3_invalid_observation_bundle.json");
    let output = simbot()
        .current_dir(workspace_root())
        .args(["observe", "--replay"])
        .arg(&replay)
        .args(["--scramble", "d-layer"])
        .arg("--output")
        .arg(&output_dir)
        .output()
        .expect("run observe invalid observation");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.code(), Some(1), "stdout:\n{stdout}");
    assert!(stdout.contains("ObserveCube: rejected"));
    assert!(stdout.contains("PlanSolve: not run"));
    assert!(stdout.contains("Result: FAIL"));
    assert!(!output_dir.join("observation.json").exists());
    assert!(!output_dir.join("plan.json").exists());
    let evaluation: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(output_dir.join("evaluation.json"))
            .expect("read failure evaluation"),
    )
    .expect("parse failure evaluation");
    assert_eq!(evaluation["result"], "FAIL");
}

#[test]
fn observe_replay_rejects_illegal_plan_move() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("m3-invalid-plan");
    let replay = workspace_root()
        .join("tests/recorded_deepseek/m3_invalid_plan_bundle.json");
    let output = simbot()
        .current_dir(workspace_root())
        .args(["observe", "--replay"])
        .arg(&replay)
        .args(["--scramble", "d-layer"])
        .arg("--output")
        .arg(&output_dir)
        .output()
        .expect("run observe invalid plan");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.code(), Some(1), "stdout:\n{stdout}");
    assert!(stdout.contains("ObserveCube: accepted"));
    assert!(stdout.contains("PlanSolve: rejected"));
    assert!(stdout.contains("X2"));
    assert!(stdout.contains("Result: FAIL"));
    assert!(output_dir.join("observation.json").is_file());
    assert!(!output_dir.join("plan.json").exists());
    let evaluation: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(output_dir.join("evaluation.json"))
            .expect("read failure evaluation"),
    )
    .expect("parse failure evaluation");
    assert_eq!(evaluation["result"], "FAIL");
    assert_eq!(evaluation["observation_score"]["correct_facelets"], 54);
}

#[test]
fn observe_rejects_zero_max_moves_before_capture() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("m3-zero-budget");
    let replay =
        workspace_root().join("tests/recorded_deepseek/m3_valid_bundle.json");
    let output = simbot()
        .current_dir(workspace_root())
        .args(["observe", "--replay"])
        .arg(&replay)
        .args(["--scramble", "d-layer"])
        .arg("--output")
        .arg(&output_dir)
        .args(["--max-moves", "0"])
        .output()
        .expect("run observe zero budget");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr.contains("greater than zero"), "{stderr}");
    assert!(!output_dir.exists());
}

#[test]
fn observe_live_missing_key_fails_before_capture() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("m3-missing-key");
    let missing = "/tmp/definitely-missing-simbot-observe-key";
    let output = simbot()
        .current_dir(workspace_root())
        .env("SIMBOT_DEEPSEEK_KEY_FILE", missing)
        .arg("observe")
        .arg("--output")
        .arg(&output_dir)
        .output()
        .expect("run observe missing key");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}{stderr}");
    assert_eq!(output.status.code(), Some(1), "output:\n{combined}");
    assert!(combined.contains("DeepSeek key unavailable"));
    assert!(combined.contains(missing));
    assert!(
        !output_dir.exists(),
        "output dir created despite missing key"
    );
}

#[test]
fn observe_replay_retries_validation_failures_with_feedback() {
    let directory = tempfile::tempdir().expect("tempdir");
    let output_dir = directory.path().join("m3-retry");
    let replay = workspace_root()
        .join("tests/recorded_deepseek/m3_validation_retry_bundle.json");
    let output = simbot()
        .current_dir(workspace_root())
        .args(["observe", "--replay"])
        .arg(&replay)
        .args(["--scramble", "d-layer"])
        .arg("--output")
        .arg(&output_dir)
        .args(["--validation-retries", "1"])
        .output()
        .expect("run observe with validation retries");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "observe retry failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for expected in [
        "ObserveCube: accepted after 2 validation attempt(s)",
        "rejected observation attempt 1:",
        "PlanSolve: accepted after 2 validation attempt(s)",
        "rejected plan attempt 1:",
        "Result: PASS",
    ] {
        assert!(stdout.contains(expected), "missing `{expected}`:\n{stdout}");
    }
    let retry_observe_prompt =
        fs::read_to_string(output_dir.join("observe_prompt_retry_1.txt"))
            .expect("observe retry prompt");
    assert!(
        retry_observe_prompt
            .contains("Correction required after a rejected response")
    );
    assert!(retry_observe_prompt.contains("flat 9-element array"));
    let retry_plan_prompt =
        fs::read_to_string(output_dir.join("plan_prompt_retry_1.txt"))
            .expect("plan retry prompt");
    assert!(
        retry_plan_prompt
            .contains("Correction required after a rejected response")
    );
    assert!(retry_plan_prompt.contains("X2"));
    assert!(
        output_dir
            .join("rejected_observation_attempt_1.txt")
            .is_file()
    );
    assert!(output_dir.join("rejected_plan_attempt_1.txt").is_file());
    let evaluation: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(output_dir.join("evaluation.json"))
            .expect("read evaluation"),
    )
    .expect("parse evaluation");
    assert_eq!(evaluation["result"], "PASS");
    assert_eq!(
        evaluation["observe_calls"].as_array().expect("calls").len(),
        2
    );
    assert_eq!(evaluation["plan_calls"].as_array().expect("calls").len(), 2);
    assert_eq!(
        evaluation["observe_rejections"]
            .as_array()
            .expect("rejections")
            .len(),
        1
    );
    assert_eq!(
        evaluation["plan_rejections"]
            .as_array()
            .expect("rejections")
            .len(),
        1
    );
    assert_eq!(evaluation["observation_score"]["correct_facelets"], 54);
    assert_eq!(
        evaluation["observation_score"]["orientation"]["exact"],
        true
    );
}

#[test]
fn pick_without_daemon_fails_with_actionable_message() {
    let runtime = tempfile::tempdir().expect("runtime tempdir");
    let output = simbot_in(runtime.path())
        .args(["pick", "--hand", "right"])
        .output()
        .expect("simbot pick");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("no running simbot daemon"), "{stderr}");
    assert!(stderr.contains("simbot up"), "{stderr}");
}

#[test]
fn up_down_lifecycle_starts_and_stops_background_daemon() {
    let runtime = tempfile::tempdir().expect("runtime tempdir");
    let up = simbot_in(runtime.path())
        .args(["up", "--headless"])
        .output()
        .expect("simbot up");
    let stdout = String::from_utf8_lossy(&up.stdout);
    let stderr = String::from_utf8_lossy(&up.stderr);
    assert!(
        up.status.success(),
        "simbot up failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("simbot up"), "{stdout}");
    assert!(stdout.contains("Daemon: running"), "{stdout}");
    assert!(stdout.contains("Viewer: disabled"), "{stdout}");
    assert!(stdout.contains("Scramble seed:"), "{stdout}");
    assert!(stdout.contains("Cube: position_m="), "{stdout}");
    assert!(stdout.contains("Result: PASS"), "{stdout}");

    let status_path = runtime.path().join("status.json");
    let status: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&status_path).expect("read status.json"),
    )
    .expect("parse status.json");
    assert_eq!(status["ready"], true);
    assert_eq!(status["state"], "running");
    assert_eq!(status["viewer"], false);
    assert!(
        status["safety_faults"]
            .as_array()
            .is_some_and(|f| f.is_empty())
    );
    assert!(runtime.path().join("daemon.pid").is_file());

    let up_again = simbot_in(runtime.path())
        .args(["up", "--headless"])
        .output()
        .expect("second simbot up");
    let stdout_again = String::from_utf8_lossy(&up_again.stdout);
    assert!(
        up_again.status.success(),
        "second up failed:\nstdout:\n{stdout_again}\nstderr:\n{}",
        String::from_utf8_lossy(&up_again.stderr)
    );
    assert!(stdout_again.contains("already running"), "{stdout_again}");

    let down = simbot_in(runtime.path())
        .arg("down")
        .output()
        .expect("simbot down");
    let stdout_down = String::from_utf8_lossy(&down.stdout);
    assert!(
        down.status.success(),
        "simbot down failed:\nstdout:\n{stdout_down}\nstderr:\n{}",
        String::from_utf8_lossy(&down.stderr)
    );
    assert!(stdout_down.contains("Daemon: stopped"), "{stdout_down}");
    assert!(stdout_down.contains("Result: PASS"), "{stdout_down}");
    assert!(!runtime.path().join("daemon.pid").exists());
    assert!(!status_path.exists());

    let down_again = simbot_in(runtime.path())
        .arg("down")
        .output()
        .expect("second simbot down");
    assert!(down_again.status.success());
    assert!(
        String::from_utf8_lossy(&down_again.stdout)
            .contains("Daemon: not running")
    );
}

#[test]
fn up_seed_reproduces_random_scramble() {
    let runtime = tempfile::tempdir().expect("runtime tempdir");
    let seed = 17_u64;
    let mut observed = Vec::new();
    for _ in 0..2 {
        let up = simbot_in(runtime.path())
            .args(["up", "--headless", "--seed", &seed.to_string()])
            .output()
            .expect("simbot up");
        let stdout = String::from_utf8_lossy(&up.stdout);
        let stderr = String::from_utf8_lossy(&up.stderr);
        assert!(
            up.status.success(),
            "simbot up failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stdout.contains(&format!("Scramble seed: {seed}")),
            "{stdout}"
        );
        let status: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(runtime.path().join("status.json"))
                .expect("read status.json"),
        )
        .expect("parse status.json");
        assert_eq!(status["state"], "running");
        assert_eq!(status["ready"], true);
        let position = status["cube_position_m"]
            .as_array()
            .expect("cube position array")
            .iter()
            .map(|value| value.as_f64().expect("cube coordinate"))
            .collect::<Vec<_>>();
        assert_eq!(position.len(), 3);
        assert!((position[0] - 0.0).abs() < 1.0e-4);
        assert!((position[1] - (-0.12)).abs() < 1.0e-4);
        let log = fs::read_to_string(runtime.path().join("daemon.log"))
            .expect("read daemon log");
        let scramble = log
            .lines()
            .rfind(|line| line.contains("cube initial scramble"))
            .and_then(|line| line.split_once("moves="))
            .map(|(_, moves)| moves.to_owned())
            .expect("scramble move log");
        observed.push(scramble);

        let down = simbot_in(runtime.path())
            .arg("down")
            .output()
            .expect("simbot down");
        assert!(down.status.success(), "simbot down failed: {down:?}");
    }
    assert_eq!(observed[0], observed[1]);
}

#[test]
fn pick_instructs_background_daemon_and_reports_measured_lift() {
    let daemon = BackgroundDaemon::start();
    let runtime = daemon.runtime.path();

    let pick = simbot_in(runtime)
        .args([
            "pick",
            "--hand",
            "right",
            "--lift-height-m",
            "0.08",
            "--timeout-s",
            "30",
        ])
        .output()
        .expect("simbot pick");
    let stdout = String::from_utf8_lossy(&pick.stdout);
    let stderr = String::from_utf8_lossy(&pick.stderr);
    assert!(
        pick.status.success(),
        "simbot pick failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("simbot pick"), "{stdout}");
    assert!(stdout.contains("Hand: right"), "{stdout}");
    assert!(stdout.contains("Result: PASS"), "{stdout}");
    assert!(stdout.contains("status: done"), "{stdout}");
    assert!(stdout.contains("safety_faults: 0"), "{stdout}");
    let lift = stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("lift_m: "))
        .and_then(|value| value.parse::<f64>().ok())
        .expect("lift_m line");
    assert!(
        lift >= 0.07,
        "expected >= 0.07 m lift, got {lift}:\n{stdout}"
    );

    let second = simbot_in(runtime)
        .args(["pick", "--hand", "right"])
        .output()
        .expect("second simbot pick");
    let second_stdout = String::from_utf8_lossy(&second.stdout);
    assert_eq!(second.status.code(), Some(1));
    assert!(second_stdout.contains("Result: FAIL"), "{second_stdout}");
    assert!(
        second_stdout.contains("hands are not free"),
        "{second_stdout}"
    );
}

#[test]
fn solve_replay_accepts_recorded_solved_trace_and_writes_images() {
    let trace = solve_replay_fixture::solved_trace();
    let trace_json = trace.to_pretty_json().expect("trace json");
    let temp = tempfile::tempdir().expect("tempdir");
    let trace_file = temp.path().join("m6-trace.json");
    fs::write(&trace_file, trace_json).expect("write trace");
    let output_dir = temp.path().join("out");

    let output = simbot()
        .current_dir(workspace_root())
        .args(["solve", "--replay"])
        .arg(&trace_file)
        .arg("--output")
        .arg(&output_dir)
        .output()
        .expect("run solve replay");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "solve replay failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("Mode: replay"), "{stdout}");
    assert!(stdout.contains("Replay: PASS"), "{stdout}");
    assert!(stdout.contains("Oracle: PASS"), "{stdout}");
    assert!(stdout.contains("No-cheat: PASS"), "{stdout}");
    assert!(stdout.contains("Result: PASS"), "{stdout}");

    let written_trace = output_dir.join("trace.json");
    assert!(written_trace.is_file(), "{stdout}");
    let images = fs::read_dir(output_dir.join("images"))
        .expect("images dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("image entries");
    assert_eq!(images.len(), 3, "{stdout}");
}

mod solve_replay_fixture {
    use std::collections::VecDeque;

    use simbot_core::{
        compiler::CompiledMove,
        config::DeepSeekImageConfig,
        deepseek::{
            CallMetadata, CubeFaceGrids, CubeObservation, CubeOrientation,
            DeepSeekOperation, ImageView, ObserveCubeRequest,
            PLAN_SCHEMA_VERSION, PlanSolveRequest, PreparedImageView,
            SolvePlan, StickerColor, ValidatedCubeObservation,
            ValidatedSolvePlan, ValidationPolicy, encode_view_jpeg,
        },
        task::{
            MoveExecution, NoCheatTrace, SolveCubeTask, SolveModel,
            SolveModelError, SolveModelResponse, SolveRuntime,
            SolveRuntimeError, SolveTaskOptions, SolveTrace,
        },
    };

    fn image_config() -> DeepSeekImageConfig {
        DeepSeekImageConfig {
            min_per_observation: 3,
            max_per_observation: 6,
            max_width_px: 16,
            max_height_px: 12,
            jpeg_quality: 80,
        }
    }

    fn policy() -> ValidationPolicy {
        ValidationPolicy {
            min_confidence: 0.5,
            max_moves_per_plan: 20,
        }
    }

    fn options() -> SolveTaskOptions {
        SolveTaskOptions {
            model: "deepseek-flash".to_owned(),
            images: image_config(),
            validation: policy(),
            replan_every_n_moves: 1,
            max_api_calls: 10,
            max_total_moves: 20,
            max_wall_time: std::time::Duration::from_secs(30),
            max_consecutive_invalid_responses: 2,
            max_consecutive_failed_turns: 1,
            max_no_progress_plans: 3,
            max_drops: 0,
            max_regrasp_attempts: 1,
        }
    }

    fn views() -> Vec<ImageView> {
        (0..3)
            .map(|index| {
                let mut rgb8 = vec![0_u8; 16 * 12 * 3];
                for (offset, value) in rgb8.iter_mut().enumerate() {
                    *value = ((offset + index * 23) % 255) as u8;
                }
                ImageView::new(
                    format!("fixture_view_{index}"),
                    if index.is_multiple_of(2) {
                        "eye_left"
                    } else {
                        "eye_right"
                    },
                    0.0,
                    0.8,
                    0.1 * index as f64,
                    16,
                    12,
                    rgb8,
                )
                .expect("fixture view")
            })
            .collect()
    }

    fn solved_observation() -> CubeObservation {
        CubeObservation {
            schema_version: simbot_core::deepseek::OBSERVATION_SCHEMA_VERSION,
            observation_id: String::new(),
            faces: CubeFaceGrids {
                u: [[StickerColor::White; 3]; 3],
                d: [[StickerColor::Yellow; 3]; 3],
                f: [[StickerColor::Green; 3]; 3],
                b: [[StickerColor::Blue; 3]; 3],
                r: [[StickerColor::Red; 3]; 3],
                l: [[StickerColor::Orange; 3]; 3],
            },
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
            confidence: 0.99,
            ambiguous_views: Vec::new(),
            needs_more_views: false,
            requested_views: Vec::new(),
        }
    }

    struct FixtureModel {
        images: DeepSeekImageConfig,
    }

    impl SolveModel for FixtureModel {
        fn observe_cube(
            &mut self,
            request: &ObserveCubeRequest,
        ) -> Result<SolveModelResponse<ValidatedCubeObservation>, SolveModelError>
        {
            let mut observation = solved_observation();
            observation.observation_id = request.observation_id.clone();
            let raw_content =
                serde_json::to_string(&observation).expect("observation json");
            let validated =
                ValidatedCubeObservation::new(observation.clone(), &policy())
                    .expect("valid observation");
            let mut metadata = CallMetadata::minimal(
                DeepSeekOperation::ObserveCube,
                "fixture-prompt-v1",
                "https://example.test/chat/completions",
                "deepseek-flash",
            );
            metadata.attempts = 1;
            metadata.latency_ms = 1;
            metadata.images = request
                .views
                .iter()
                .map(|view| {
                    let encoded =
                        encode_view_jpeg(view, &self.images).expect("encode");
                    PreparedImageView {
                        view_id: view.view_id.clone(),
                        camera_name: view.camera_name.clone(),
                        head_pan_rad: view.head_pan_rad,
                        head_tilt_rad: view.head_tilt_rad,
                        sim_time_s: view.sim_time_s,
                        source_width: view.width,
                        source_height: view.height,
                        encoded_width: encoded.width,
                        encoded_height: encoded.height,
                        jpeg_bytes: encoded.jpeg.len(),
                        jpeg_sha256: encoded.sha256,
                    }
                })
                .collect();
            Ok(SolveModelResponse {
                value: validated,
                raw_content,
                metadata,
                prompt_version: "fixture-prompt-v1".to_owned(),
                prompt_text: "fixture prompt".to_owned(),
            })
        }

        fn plan_solve(
            &mut self,
            request: &PlanSolveRequest,
        ) -> Result<SolveModelResponse<ValidatedSolvePlan>, SolveModelError>
        {
            let observation_id =
                request.observation.observation_id().to_owned();
            let plan = SolvePlan {
                schema_version: PLAN_SCHEMA_VERSION,
                observation_id: observation_id.clone(),
                moves: Vec::new(),
                confidence: 1.0,
                needs_more_views: false,
                notes: None,
            };
            let validated =
                ValidatedSolvePlan::new(plan, &observation_id, &policy())
                    .expect("valid plan");
            Ok(SolveModelResponse {
                value: validated,
                raw_content: "{}".to_owned(),
                metadata: CallMetadata::minimal(
                    DeepSeekOperation::PlanSolve,
                    "fixture-plan-v1",
                    "https://example.test/chat/completions",
                    "deepseek-flash",
                ),
                prompt_version: "fixture-plan-v1".to_owned(),
                prompt_text: "fixture plan prompt".to_owned(),
            })
        }
    }

    struct FixtureRuntime {
        captures: VecDeque<Vec<ImageView>>,
    }

    impl SolveRuntime for FixtureRuntime {
        fn capture_views(
            &mut self,
            _cycle: u32,
        ) -> Result<Vec<ImageView>, SolveRuntimeError> {
            Ok(self.captures.pop_front().expect("capture"))
        }

        fn execute_move(
            &mut self,
            _compiled: &CompiledMove,
        ) -> Result<MoveExecution, SolveRuntimeError> {
            panic!("solved fixture must not execute a move")
        }

        fn place_cube(&mut self) -> Result<MoveExecution, SolveRuntimeError> {
            Ok(MoveExecution {
                expected_goals: 0,
                ticks: 0,
                sim_time_s: 1.0,
                final_state_hash: "fixture-place".to_owned(),
                completed_goals: 0,
                failed_goals: 0,
                rejected_goals: 0,
                safety_faults: Vec::new(),
                stop_reason: None,
                max_contact_force_n: 0.0,
                max_penetration_m: 0.0,
                cube_position_m: [0.0, -0.12, 0.0285],
                cube_orientation_quat: [1.0, 0.0, 0.0, 0.0],
                cube_supported: true,
                dropped: false,
                no_cheat: NoCheatTrace {
                    runtime_audit_passed: true,
                    cube_actuators: 0,
                    environment_actuators: 0,
                    control_writes: 0,
                    qpos_writes: 0,
                    qvel_writes: 0,
                    all_finite: true,
                },
                skill_events: Vec::new(),
            })
        }
    }

    pub fn solved_trace() -> SolveTrace {
        let task = SolveCubeTask::new(options()).expect("task");
        let mut model = FixtureModel {
            images: image_config(),
        };
        let mut runtime = FixtureRuntime {
            captures: vec![views()].into(),
        };
        task.run(&mut model, &mut runtime, 1)
    }
}
