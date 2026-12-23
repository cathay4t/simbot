//! Background MuJoCo/robot daemon commands: `simbot up`, `down`, and `pick`.
//!
//! `up` launches a detached `simbot daemon` process that owns the single
//! MuJoCo world and the 50 Hz control loop. Cross-process commands are
//! exchanged through atomic JSON request/response files in a per-user runtime
//! directory, so no network or loopback socket is required. `pick` submits a
//! measured [`SkillKind::PickCube`] goal through the runtime's
//! [`ControlHandle`] and reports the measured outcome; `down` requests a
//! graceful shutdown and waits for the daemon process to exit.

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::{fs::PermissionsExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use simbot_core::{
    config::ConfigBundle,
    contracts::{
        ArmSide, SkillGoal, SkillKind, SkillParams, SkillPhase, SkillStatus,
    },
    control::{ControlEvent, ControlHandle, ControlHandleError},
    skill::SkillFailure,
    telemetry::TickMode,
};
use simbot_sim::{
    ControlDaemonOptions, ControlDaemonStatus, ControlDaemonViewer,
    ControlRuntime, DeterministicRng, SnapshotSlot, Viewer, ViewerControl,
    ffi::MujocoModel,
};

const PID_FILE: &str = "daemon.pid";
const LOCK_FILE: &str = "daemon.lock";
const STATUS_FILE: &str = "status.json";
const LOG_FILE: &str = "daemon.log";
const REQUESTS_DIR: &str = "requests";
const RESPONSES_DIR: &str = "responses";
const READY_TICKS: u64 = 5;
const PICK_TTL_MS: u64 = 15_000;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(20);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const PENDING_PICK_TIMEOUT: Duration = Duration::from_secs(30);
const DAEMON_POLL_INTERVAL: Duration = Duration::from_millis(5);
const STATUS_WRITE_INTERVAL: Duration = Duration::from_millis(200);

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Rendered result of a background daemon command.
#[derive(Debug, Clone)]
pub struct DaemonReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
    /// True when the command succeeded.
    pub passed: bool,
}

impl DaemonReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

/// Resolve and create the per-user runtime directory for background commands.
pub fn resolve_runtime_dir(
    configured: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = configured {
        create_runtime_dir(path)?;
        return Ok(
            fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
        );
    }
    if let Ok(value) = std::env::var("SIMBOT_RUNTIME_DIR") {
        let value = value.trim();
        if !value.is_empty() {
            let path = PathBuf::from(value);
            create_runtime_dir(&path)?;
            return Ok(fs::canonicalize(&path).unwrap_or(path));
        }
    }
    if let Ok(value) = std::env::var("XDG_RUNTIME_DIR") {
        let value = value.trim();
        if !value.is_empty() {
            let path = PathBuf::from(value).join("simbot");
            if create_runtime_dir(&path).is_ok() {
                return Ok(fs::canonicalize(&path).unwrap_or(path));
            }
        }
    }
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("LOGNAME"))
        .unwrap_or_else(|_| "user".to_owned());
    let user: String = user
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric()
                || character == '-'
                || character == '_'
            {
                character
            } else {
                '_'
            }
        })
        .collect();
    let path = std::env::temp_dir().join(format!("simbot-{user}"));
    create_runtime_dir(&path)?;
    Ok(fs::canonicalize(&path).unwrap_or(path))
}

fn create_runtime_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|error| {
        format!(
            "failed to create runtime directory {}: {error}",
            path.display()
        )
    })?;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    Ok(())
}

#[derive(Debug, Clone)]
struct DaemonPaths {
    root: PathBuf,
    pid: PathBuf,
    lock: PathBuf,
    status: PathBuf,
    log: PathBuf,
    requests: PathBuf,
    responses: PathBuf,
}

impl DaemonPaths {
    fn new(root: PathBuf) -> Self {
        Self {
            pid: root.join(PID_FILE),
            lock: root.join(LOCK_FILE),
            status: root.join(STATUS_FILE),
            log: root.join(LOG_FILE),
            requests: root.join(REQUESTS_DIR),
            responses: root.join(RESPONSES_DIR),
            root,
        }
    }

    fn prepare(&self) -> Result<(), String> {
        create_runtime_dir(&self.root)?;
        fs::create_dir_all(&self.requests).map_err(|error| {
            format!(
                "failed to create request directory {}: {error}",
                self.requests.display()
            )
        })?;
        fs::create_dir_all(&self.responses).map_err(|error| {
            format!(
                "failed to create response directory {}: {error}",
                self.responses.display()
            )
        })?;
        Ok(())
    }

    fn read_pid(&self) -> Option<u32> {
        fs::read_to_string(&self.pid)
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
    }

    fn running_pid(&self) -> Option<u32> {
        let pid = self.read_pid()?;
        if !process_alive(pid) {
            return None;
        }
        if Path::new("/proc").is_dir() && !cmdline_has_daemon(pid) {
            return None;
        }
        Some(pid)
    }

    fn clean_stale(&self) -> Result<(), String> {
        self.clean_stale_state()?;
        match fs::remove_file(&self.lock) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(())
            }
            Err(error) => Err(format!(
                "failed to remove stale file {}: {error}",
                self.lock.display()
            )),
        }
    }

    fn clean_stale_state(&self) -> Result<(), String> {
        for path in [&self.pid, &self.status] {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!(
                        "failed to remove stale file {}: {error}",
                        path.display()
                    ));
                }
            }
        }
        for directory in [&self.requests, &self.responses] {
            let entries = match fs::read_dir(directory) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    continue;
                }
                Err(error) => {
                    return Err(format!(
                        "failed to read directory {}: {error}",
                        directory.display()
                    ));
                }
            };
            for entry in entries {
                let entry = entry.map_err(|error| {
                    format!(
                        "failed to read directory entry in {}: {error}",
                        directory.display()
                    )
                })?;
                let path = entry.path();
                if entry
                    .file_type()
                    .map(|kind| kind.is_file())
                    .unwrap_or(false)
                {
                    let _ = fs::remove_file(path);
                }
            }
        }
        Ok(())
    }
}

fn process_alive(pid: u32) -> bool {
    let stat_path = PathBuf::from(format!("/proc/{pid}/stat"));
    if let Ok(contents) = fs::read_to_string(&stat_path) {
        if let Some(close) = contents.rfind(')') {
            let state = contents[close + 1..].trim_start().chars().next();
            return !matches!(state, Some('Z') | Some('X'));
        }
        return true;
    }
    if Path::new("/proc").is_dir() {
        return false;
    }
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn cmdline_has_daemon(pid: u32) -> bool {
    match fs::read(format!("/proc/{pid}/cmdline")) {
        Ok(bytes) => bytes
            .split(|byte| *byte == 0)
            .any(|argument| argument == b"daemon"),
        Err(_) => false,
    }
}

fn write_json_atomic<T: Serialize>(
    path: &Path,
    value: &T,
) -> Result<(), String> {
    let parent = path.parent().ok_or_else(|| {
        format!("path has no parent directory: {}", path.display())
    })?;
    fs::create_dir_all(parent).map_err(|error| {
        format!("failed to create {}: {error}", parent.display())
    })?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("invalid file name: {}", path.display()))?;
    let sequence = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = parent.join(format!(
        ".{file_name}.tmp-{}-{sequence}",
        std::process::id()
    ));
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| format!("failed to encode JSON: {error}"))?;
    let mut file = File::create(&temp).map_err(|error| {
        format!("failed to create {}: {error}", temp.display())
    })?;
    file.write_all(&bytes)
        .and_then(|()| file.write_all(b"\n"))
        .map_err(|error| {
            format!("failed to write {}: {error}", temp.display())
        })?;
    drop(file);
    fs::rename(&temp, path).map_err(|error| {
        let _ = fs::remove_file(&temp);
        format!(
            "failed to rename {} to {}: {error}",
            temp.display(),
            path.display()
        )
    })
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let bytes = fs::read(path).map_err(|error| {
        format!("failed to read {}: {error}", path.display())
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|error| format!("failed to parse {}: {error}", path.display()))
}

fn unique_request_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let sequence = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("req-{}-{nanos}-{sequence}", std::process::id())
}

fn valid_request_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'
        })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DaemonRequest {
    id: String,
    command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hand: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lift_height_m: Option<f64>,
}

impl DaemonRequest {
    fn new(id: String, command: &str) -> Self {
        Self {
            id,
            command: command.to_owned(),
            hand: None,
            lift_height_m: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DaemonResponse {
    id: String,
    command: String,
    ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pick: Option<PickOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    status: Option<DaemonStatusSnapshot>,
}

impl DaemonResponse {
    fn error(request: &DaemonRequest, message: impl Into<String>) -> Self {
        Self {
            id: request.id.clone(),
            command: request.command.clone(),
            ok: false,
            error: Some(message.into()),
            pick: None,
            status: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PickOutcome {
    goal_id: u64,
    hand: String,
    status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    message: Option<String>,
    elapsed_ms: u64,
    progress: f64,
    retries: u32,
    cube_start_m: [f64; 3],
    cube_final_m: [f64; 3],
    lift_height_m: f64,
    lift_m: f64,
    hand_cube_contacts: usize,
    max_contact_force_n: f64,
    max_penetration_m: f64,
    safety_faults: Vec<String>,
    sim_time_s: f64,
    daemon_pid: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DaemonStatusSnapshot {
    pid: u32,
    ready: bool,
    state: String,
    viewer: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    viewer_error: Option<String>,
    ticks: u64,
    sim_time_s: f64,
    sequence: u64,
    paused: bool,
    faulted: bool,
    active_goal_id: Option<u64>,
    active_skill: Option<String>,
    active_phase: Option<String>,
    queued_goals: usize,
    cube_position_m: [f64; 3],
    cube_speed_m_s: f64,
    hand_cube_contacts: usize,
    max_contact_force_n: f64,
    max_penetration_m: f64,
    safety_faults: Vec<String>,
    stop_reason: Option<String>,
}

struct PendingPick {
    request_id: String,
    goal_id: u64,
    hand: ArmSide,
    lift_height_m: f64,
    cube_start_m: [f64; 3],
    submitted_at: Instant,
}

/// `simbot up`: launch the background MuJoCo/robot daemon.
pub fn run_up(
    config_dir: &Path,
    runtime_dir: &Path,
    headless: bool,
    seed: Option<u64>,
) -> Result<DaemonReport, String> {
    let paths = DaemonPaths::new(runtime_dir.to_path_buf());
    paths.prepare()?;
    if let Some(pid) = paths.running_pid() {
        return Ok(up_report(
            pid,
            &paths,
            read_status_snapshot(&paths).ok().as_ref(),
            true,
            headless,
            None,
        ));
    }

    // Acquire the start lock before removing stale state so two concurrent
    // `up` invocations cannot both delete each other's lock and spawn daemons.
    let mut lock = {
        let mut attempts = 0u32;
        loop {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&paths.lock)
            {
                Ok(file) => break file,
                Err(error)
                    if error.kind() == std::io::ErrorKind::AlreadyExists =>
                {
                    if let Some(pid) = paths.running_pid() {
                        return Ok(up_report(
                            pid,
                            &paths,
                            read_status_snapshot(&paths).ok().as_ref(),
                            true,
                            headless,
                            None,
                        ));
                    }
                    if lock_holder_alive(&paths) {
                        if let Some(pid) = wait_for_starting_daemon(
                            &paths,
                            Duration::from_secs(5),
                        ) {
                            return Ok(up_report(
                                pid,
                                &paths,
                                read_status_snapshot(&paths).ok().as_ref(),
                                true,
                                headless,
                                None,
                            ));
                        }
                        if lock_holder_alive(&paths) {
                            return Err(format!(
                                "another `simbot up` is starting (lock {} held)",
                                paths.lock.display()
                            ));
                        }
                    }
                    attempts += 1;
                    if attempts >= 2 {
                        return Err(format!(
                            "failed to acquire lock {}",
                            paths.lock.display()
                        ));
                    }
                    let _ = fs::remove_file(&paths.lock);
                }
                Err(error) => {
                    return Err(format!(
                        "failed to create lock {}: {error}",
                        paths.lock.display()
                    ));
                }
            }
        }
    };
    let _ = writeln!(lock, "{}", std::process::id());
    drop(lock);
    paths.clean_stale_state()?;
    let scramble_seed = seed.unwrap_or_else(fresh_scramble_seed);

    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            let _ = fs::remove_file(&paths.lock);
            return Err(format!(
                "failed to locate the simbot executable: {error}"
            ));
        }
    };
    let log = match OpenOptions::new()
        .create(true)
        .append(true)
        .open(&paths.log)
    {
        Ok(log) => log,
        Err(error) => {
            let _ = fs::remove_file(&paths.lock);
            return Err(format!(
                "failed to open log {}: {error}",
                paths.log.display()
            ));
        }
    };
    let mut command = Command::new(exe);
    command
        .arg("--config-dir")
        .arg(config_dir)
        .arg("--runtime-dir")
        .arg(runtime_dir)
        .arg("daemon")
        .arg("--seed")
        .arg(scramble_seed.to_string());
    if headless {
        command.arg("--headless");
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone().map_err(|error| {
            format!("failed to duplicate log handle: {error}")
        })?))
        .stderr(Stdio::from(log))
        .process_group(0);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&paths.lock);
            return Err(format!("failed to spawn daemon: {error}"));
        }
    };
    let pid = child.id();
    let deadline = Instant::now() + STARTUP_TIMEOUT;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = fs::remove_file(&paths.lock);
                let tail = log_tail(&paths.log, 4000);
                return Err(format!(
                    "daemon exited before becoming ready ({status})\n--- {} ---\n{tail}",
                    paths.log.display()
                ));
            }
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&paths.lock);
                return Err(format!("failed to poll daemon process: {error}"));
            }
        }
        if let Some(status) = read_status_snapshot(&paths).ok()
            && status.pid == pid
            && status.ready
        {
            return Ok(up_report(
                pid,
                &paths,
                Some(&status),
                false,
                headless,
                Some(scramble_seed),
            ));
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&paths.lock);
            let tail = log_tail(&paths.log, 4000);
            return Err(format!(
                "daemon did not become ready within {} s\n--- {} ---\n{tail}",
                STARTUP_TIMEOUT.as_secs(),
                paths.log.display()
            ));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn lock_holder_alive(paths: &DaemonPaths) -> bool {
    fs::read_to_string(&paths.lock)
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
        .is_some_and(process_alive)
}

fn wait_for_starting_daemon(
    paths: &DaemonPaths,
    timeout: Duration,
) -> Option<u32> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(pid) = paths.running_pid() {
            return Some(pid);
        }
        if !paths.lock.exists() {
            return None;
        }
        thread::sleep(Duration::from_millis(20));
    }
    None
}

fn fresh_scramble_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let sequence = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mixed = (nanos as u64)
        ^ (u64::from(std::process::id()) << 32)
        ^ sequence.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    DeterministicRng::new(mixed).next_u64()
}

fn up_report(
    pid: u32,
    paths: &DaemonPaths,
    status: Option<&DaemonStatusSnapshot>,
    already_running: bool,
    headless_requested: bool,
    scramble_seed: Option<u64>,
) -> DaemonReport {
    let mut lines = vec!["simbot up".to_owned()];
    lines.push(format!(
        "Daemon: {} pid={pid} runtime={}",
        if already_running {
            "already running"
        } else {
            "running"
        },
        paths.root.display()
    ));
    let viewer_line = match status {
        Some(status) if status.viewer => "active".to_owned(),
        Some(_) if headless_requested => "disabled (--headless)".to_owned(),
        Some(status) => match &status.viewer_error {
            Some(error) => format!("unavailable, running headless ({error})"),
            None => "unavailable, running headless".to_owned(),
        },
        None if headless_requested => "disabled (--headless)".to_owned(),
        None => "starting".to_owned(),
    };
    lines.push(format!("Viewer: {viewer_line}"));
    if let Some(seed) = scramble_seed {
        lines.push(format!("Scramble seed: {seed}"));
    }
    if let Some(status) = status {
        lines.push(format!(
            "Status: state={} ticks={} sim_time={:.3}s viewer={}",
            status.state, status.ticks, status.sim_time_s, status.viewer
        ));
        lines.push(format!(
            "Cube: position_m=[{:.4}, {:.4}, {:.4}] speed_m_s={:.4}",
            status.cube_position_m[0],
            status.cube_position_m[1],
            status.cube_position_m[2],
            status.cube_speed_m_s
        ));
    }
    lines.push(format!("Log: {}", paths.log.display()));
    lines.push("Result: PASS".to_owned());
    DaemonReport {
        lines,
        passed: true,
    }
}

/// `simbot down`: ask the daemon to shut down and wait for exit.
pub fn run_down(runtime_dir: &Path) -> Result<DaemonReport, String> {
    let paths = DaemonPaths::new(runtime_dir.to_path_buf());
    paths.prepare()?;
    let mut lines = vec!["simbot down".to_owned()];
    let Some(pid) = paths.running_pid() else {
        paths.clean_stale()?;
        lines.push("Daemon: not running".to_owned());
        lines.push(format!("Log: {}", paths.log.display()));
        lines.push("Result: PASS".to_owned());
        return Ok(DaemonReport {
            lines,
            passed: true,
        });
    };

    let request_id = unique_request_id();
    let request = DaemonRequest::new(request_id, "shutdown");
    let request_path = paths.requests.join(format!("{}.json", request.id));
    write_json_atomic(&request_path, &request)?;

    let mut graceful = wait_for_exit(pid, SHUTDOWN_TIMEOUT);
    if !graceful {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        graceful = wait_for_exit(pid, Duration::from_secs(2));
    }
    if !graceful {
        return Err(format!(
            "daemon pid {pid} did not stop after graceful shutdown and SIGTERM"
        ));
    }
    paths.clean_stale()?;
    lines.push(format!("Daemon: stopped pid={pid}"));
    lines.push(format!("Log: {}", paths.log.display()));
    lines.push("Result: PASS".to_owned());
    Ok(DaemonReport {
        lines,
        passed: true,
    })
}

fn wait_for_exit(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !process_alive(pid) {
            return true;
        }
        thread::sleep(Duration::from_millis(20));
    }
    !process_alive(pid)
}

/// `simbot pick`: instruct the running robot to pick up the cube.
pub fn run_pick(
    runtime_dir: &Path,
    hand: ArmSide,
    lift_height_m: f64,
    timeout_s: f64,
) -> Result<DaemonReport, String> {
    if !lift_height_m.is_finite() || !(0.03..=0.18).contains(&lift_height_m) {
        return Err(format!(
            "--lift-height-m must be finite and in 0.03..=0.18 m, got {lift_height_m}"
        ));
    }
    if !timeout_s.is_finite() || timeout_s <= 0.0 {
        return Err(format!(
            "--timeout-s must be a positive finite number, got {timeout_s}"
        ));
    }
    let paths = DaemonPaths::new(runtime_dir.to_path_buf());
    paths.prepare()?;
    let Some(pid) = paths.running_pid() else {
        return Err(
            "no running simbot daemon; start one with `simbot up` first"
                .to_owned(),
        );
    };
    let status = read_status_snapshot(&paths).ok();
    if status.as_ref().is_some_and(|status| !status.ready) {
        return Err("simbot daemon is still starting; retry shortly".to_owned());
    }

    let request_id = unique_request_id();
    let request = DaemonRequest {
        id: request_id.clone(),
        command: "pick".to_owned(),
        hand: Some(hand.as_str().to_owned()),
        lift_height_m: Some(lift_height_m),
    };
    let request_path = paths.requests.join(format!("{request_id}.json"));
    let response_path = paths.responses.join(format!("{request_id}.json"));
    write_json_atomic(&request_path, &request)?;

    let deadline = Instant::now() + Duration::from_secs_f64(timeout_s);
    loop {
        if response_path.is_file() {
            let parsed = read_json::<DaemonResponse>(&response_path);
            let _ = fs::remove_file(&response_path);
            let response = parsed?;
            if response.id != request_id {
                return Err(format!(
                    "daemon response id mismatch: expected {request_id}, got {}",
                    response.id
                ));
            }
            return Ok(pick_report(&paths, pid, &response));
        }
        if !process_alive(pid) {
            let _ = fs::remove_file(&request_path);
            return Err(format!(
                "daemon pid {pid} stopped before pick completed"
            ));
        }
        if Instant::now() >= deadline {
            let _ = fs::remove_file(&request_path);
            let _ = fs::remove_file(&response_path);
            return Err(format!(
                "timed out after {timeout_s:.1} s waiting for pick result"
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn pick_report(
    paths: &DaemonPaths,
    pid: u32,
    response: &DaemonResponse,
) -> DaemonReport {
    let mut lines = vec!["simbot pick".to_owned()];
    lines.push(format!(
        "Daemon: pid={pid} runtime={}",
        paths.root.display()
    ));
    let passed = response.ok;
    if let Some(outcome) = &response.pick {
        lines.push(format!("Hand: {}", outcome.hand));
        lines.push(format!("Goal: id={}", outcome.goal_id));
        lines.push(format!("Result: {}", if passed { "PASS" } else { "FAIL" }));
        lines.push(format!("  status: {}", outcome.status));
        if let Some(message) = &outcome.message {
            lines.push(format!("  message: {message}"));
        }
        if let Some(error) = &response.error
            && outcome.message.as_deref() != Some(error.as_str())
        {
            lines.push(format!("  error: {error}"));
        }
        lines.push(format!("  elapsed_ms: {}", outcome.elapsed_ms));
        lines.push(format!("  progress: {:.3}", outcome.progress));
        lines.push(format!("  retries: {}", outcome.retries));
        lines.push(format!("  cube_start_m: {:?}", outcome.cube_start_m));
        lines.push(format!("  cube_final_m: {:?}", outcome.cube_final_m));
        lines.push(format!("  lift_height_m: {:.3}", outcome.lift_height_m));
        lines.push(format!("  lift_m: {:.4}", outcome.lift_m));
        lines.push(format!(
            "  hand_cube_contacts: {}",
            outcome.hand_cube_contacts
        ));
        lines.push(format!(
            "  max_contact_force_n: {:.3}",
            outcome.max_contact_force_n
        ));
        lines.push(format!(
            "  max_penetration_m: {:.6}",
            outcome.max_penetration_m
        ));
        lines.push(format!("  safety_faults: {}", outcome.safety_faults.len()));
        for fault in &outcome.safety_faults {
            lines.push(format!("    fault: {fault}"));
        }
    } else {
        lines.push(format!("Result: {}", if passed { "PASS" } else { "FAIL" }));
        if let Some(error) = &response.error {
            lines.push(format!("  error: {error}"));
        }
    }
    DaemonReport { lines, passed }
}

/// Foreground entry point used by `simbot up` (`simbot daemon`).
pub fn run_daemon_foreground(
    config_dir: &Path,
    runtime_dir: &Path,
    headless: bool,
    scramble_seed: u64,
) -> Result<DaemonReport, String> {
    let paths = DaemonPaths::new(runtime_dir.to_path_buf());
    paths.prepare()?;
    if let Some(pid) = paths.running_pid()
        && pid != std::process::id()
    {
        return Err(format!("daemon already running (pid {pid})"));
    }
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&paths.lock)
    {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            if paths.running_pid().is_some() {
                return Err("daemon already running".to_owned());
            }
        }
        Err(error) => {
            return Err(format!(
                "failed to create lock {}: {error}",
                paths.lock.display()
            ));
        }
    }
    let pid = std::process::id();
    fs::write(&paths.pid, format!("{pid}\n")).map_err(|error| {
        format!("failed to write pid file {}: {error}", paths.pid.display())
    })?;
    let _cleanup = DaemonCleanup {
        paths: paths.clone(),
    };

    crate::logging::init_logging(None);
    tracing::info!(
        "simbot daemon starting pid={pid} runtime={} config={}",
        paths.root.display(),
        config_dir.display()
    );

    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let simulation = &config.simbot.simulation;
    let scene_path =
        crate::sim_check::resolve_scene_path(config_dir, &simulation.scene);
    let mut runtime =
        ControlRuntime::load(&scene_path, simulation.seed, &config).map_err(
            |error| format!("failed to initialize control runtime: {error}"),
        )?;
    let scramble = runtime
        .scramble_cube_for_setup(scramble_seed)
        .map_err(|error| format!("failed to scramble cube: {error}"))?;
    tracing::info!(
        "cube initial scramble seed={} moves={}",
        scramble_seed,
        scramble
    );

    let viewer_control = ViewerControl::new();
    let slot = SnapshotSlot::new();
    let mut viewer = None;
    let mut viewer_error = None;
    let mut render_model: Option<Arc<MujocoModel>> = None;
    if !headless {
        match runtime.world().model().copy() {
            Ok(model) => {
                let model = Arc::new(model);
                match runtime
                    .world()
                    .render_snapshot_with_model(Arc::clone(&model))
                {
                    Ok(initial) => {
                        match Viewer::open(
                            initial,
                            1280,
                            720,
                            Arc::clone(&viewer_control),
                        ) {
                            Ok(opened) => {
                                viewer = Some(opened);
                                render_model = Some(model);
                            }
                            Err(error) => {
                                viewer_error = Some(format!("{error}"));
                            }
                        }
                    }
                    Err(error) => {
                        viewer_error =
                            Some(format!("initial render snapshot: {error}"));
                    }
                }
            }
            Err(error) => {
                viewer_error = Some(format!("render model copy: {error}"));
            }
        }
    }
    if let Some(error) = &viewer_error {
        tracing::warn!("viewer unavailable; running headless: {error}");
    }
    let viewer_active = viewer.is_some();

    let status = Arc::new(Mutex::new(ControlDaemonStatus::default()));
    let shutdown = Arc::new(AtomicBool::new(false));
    let handle = runtime.handle();
    let daemon_viewer = if viewer_active {
        let model = render_model
            .clone()
            .ok_or_else(|| "viewer active without a render model".to_owned())?;
        Some(ControlDaemonViewer {
            slot: slot.clone(),
            control: Arc::clone(&viewer_control),
            render_model: model,
            target_fps: config.simbot.viewer.target_fps,
        })
    } else {
        None
    };
    let daemon_options = ControlDaemonOptions {
        mode: TickMode::Paced,
        shutdown: Arc::clone(&shutdown),
        status: Arc::clone(&status),
        viewer: daemon_viewer,
    };

    let control_thread = thread::Builder::new()
        .name("simbot-control".to_owned())
        .spawn(move || runtime.run_daemon(daemon_options))
        .map_err(|error| format!("failed to spawn control thread: {error}"))?;

    let ipc_paths = paths.clone();
    let ipc_handle = handle.clone();
    let ipc_status = Arc::clone(&status);
    let ipc_shutdown = Arc::clone(&shutdown);
    let ipc_viewer_control = Arc::clone(&viewer_control);
    let ipc_viewer_error = viewer_error.clone();
    let ipc_thread = match thread::Builder::new()
        .name("simbot-ipc".to_owned())
        .spawn(move || {
            ipc_loop(
                ipc_paths,
                ipc_handle,
                ipc_status,
                ipc_shutdown,
                ipc_viewer_control,
                viewer_active,
                ipc_viewer_error,
            )
        }) {
        Ok(thread) => thread,
        Err(error) => {
            shutdown.store(true, Ordering::Relaxed);
            let _ = control_thread.join();
            return Err(format!("failed to spawn IPC thread: {error}"));
        }
    };

    if let Some(mut viewer) = viewer {
        while !shutdown.load(Ordering::Relaxed) && !viewer.is_closed() {
            if control_thread.is_finished() || ipc_thread.is_finished() {
                break;
            }
            if !viewer.poll() {
                break;
            }
            if let Err(error) = viewer.render_latest(&slot) {
                tracing::error!("viewer render failed: {error}");
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        shutdown.store(true, Ordering::Relaxed);
    } else {
        while !shutdown.load(Ordering::Relaxed) {
            if control_thread.is_finished() || ipc_thread.is_finished() {
                shutdown.store(true, Ordering::Relaxed);
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        shutdown.store(true, Ordering::Relaxed);
    }

    let ipc_result = ipc_thread
        .join()
        .map_err(|_| "IPC thread panicked".to_owned())?
        .map_err(|error| format!("IPC thread failed: {error}"));
    let control_result = control_thread
        .join()
        .map_err(|_| "control thread panicked".to_owned())?
        .map_err(|error| format!("control thread failed: {error}"));
    ipc_result?;
    let report = control_result?;

    tracing::info!(
        "simbot daemon stopped ticks={} sim_time={:.3}s hash={} faults={} qpos_writes={} setup_qpos_writes={} qvel_writes={}",
        report.ticks,
        report.sim_time_s,
        report.final_state_hash,
        report.safety_faults.len(),
        report.qpos_writes,
        report.setup_qpos_writes,
        report.qvel_writes
    );
    let lines = vec![
        "simbot daemon".to_owned(),
        format!("Pid: {pid}"),
        format!("Ticks: {}", report.ticks),
        format!("Simulation time: {:.3} s", report.sim_time_s),
        format!("Final cube position: {:?}", report.final_cube_position_m),
        format!("Safety faults: {}", report.safety_faults.len()),
        format!("No-cheat audit: {}", report.runtime_audit_passed),
        "Result: PASS".to_owned(),
    ];
    Ok(DaemonReport {
        lines,
        passed: true,
    })
}

struct DaemonCleanup {
    paths: DaemonPaths,
}

impl Drop for DaemonCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.paths.pid);
        let _ = fs::remove_file(&self.paths.lock);
        let _ = fs::remove_file(&self.paths.status);
    }
}

fn ipc_loop(
    paths: DaemonPaths,
    handle: ControlHandle,
    status: Arc<Mutex<ControlDaemonStatus>>,
    shutdown: Arc<AtomicBool>,
    viewer_control: Arc<ViewerControl>,
    viewer_active: bool,
    viewer_error: Option<String>,
) -> Result<(), String> {
    let daemon_pid = std::process::id();
    let mut next_goal_id = 1_u64;
    let mut pending: Option<PendingPick> = None;
    let mut last_status_write = Instant::now() - STATUS_WRITE_INTERVAL;
    let mut changed = true;

    loop {
        if shutdown.load(Ordering::Relaxed) {
            if let Some(pending_pick) = pending.take() {
                let response = pick_failure_response(
                    &pending_pick,
                    "daemon is shutting down before pick completed",
                    &status,
                    daemon_pid,
                );
                let _ = write_response(&paths, &response);
            }
            break;
        }

        while let Some(event) = handle.next_event() {
            match event {
                ControlEvent::Skill(event) => {
                    let terminal = pending.as_ref().is_some_and(|pending| {
                        pending.goal_id == event.goal_id
                            && matches!(
                                event.status,
                                SkillStatus::Done
                                    | SkillStatus::Failed
                                    | SkillStatus::Rejected
                            )
                    });
                    if terminal {
                        let pending_pick =
                            pending.take().expect("pending checked");
                        let response = {
                            let guard = status.lock().map_err(|_| {
                                "daemon status lock poisoned".to_owned()
                            })?;
                            pick_outcome_response(
                                &pending_pick,
                                &event,
                                &guard,
                                daemon_pid,
                            )
                        };
                        write_response(&paths, &response)?;
                        changed = true;
                    }
                }
                ControlEvent::Safety(fault) => {
                    tracing::warn!("safety event: {fault}");
                    changed = true;
                }
                ControlEvent::Tick { .. } => {}
            }
        }

        if let Some(pending_pick) = &pending
            && pending_pick.submitted_at.elapsed() > PENDING_PICK_TIMEOUT
        {
            let pending_pick = pending.take().expect("pending checked");
            let response = pick_failure_response(
                &pending_pick,
                "pick timed out waiting for the control loop",
                &status,
                daemon_pid,
            );
            write_response(&paths, &response)?;
            changed = true;
        }

        for path in list_request_files(&paths.requests)? {
            let request = match take_request_file(&path) {
                Ok(request) => request,
                Err(error) => {
                    tracing::warn!("ignored invalid request: {error}");
                    continue;
                }
            };
            match request.command.as_str() {
                "pick" => {
                    let ready = status
                        .lock()
                        .map(|guard| guard.ticks >= 1)
                        .unwrap_or(false);
                    if !ready {
                        write_response(
                            &paths,
                            &DaemonResponse::error(
                                &request,
                                "daemon is still starting; retry shortly",
                            ),
                        )?;
                        continue;
                    }
                    if let Err(error) = submit_pick(
                        &paths,
                        &handle,
                        &request,
                        &status,
                        &viewer_control,
                        &mut pending,
                        &mut next_goal_id,
                    ) {
                        tracing::warn!("pick request failed: {error}");
                    }
                    changed = true;
                }
                "status" => {
                    if request.hand.is_some() || request.lift_height_m.is_some()
                    {
                        write_response(
                            &paths,
                            &DaemonResponse::error(
                                &request,
                                "status request must not include pick fields",
                            ),
                        )?;
                        continue;
                    }
                    let snapshot = {
                        let guard = status.lock().map_err(|_| {
                            "daemon status lock poisoned".to_owned()
                        })?;
                        status_snapshot(
                            daemon_pid,
                            &guard,
                            viewer_active,
                            viewer_error.as_deref(),
                        )
                    };
                    write_response(
                        &paths,
                        &DaemonResponse {
                            id: request.id.clone(),
                            command: request.command.clone(),
                            ok: true,
                            error: None,
                            pick: None,
                            status: Some(snapshot),
                        },
                    )?;
                }
                "shutdown" => {
                    if request.hand.is_some() || request.lift_height_m.is_some()
                    {
                        write_response(
                            &paths,
                            &DaemonResponse::error(
                                &request,
                                "shutdown request must not include pick fields",
                            ),
                        )?;
                        continue;
                    }
                    tracing::info!("shutdown request received");
                    write_response(
                        &paths,
                        &DaemonResponse {
                            id: request.id.clone(),
                            command: request.command.clone(),
                            ok: true,
                            error: None,
                            pick: None,
                            status: None,
                        },
                    )?;
                    shutdown.store(true, Ordering::Relaxed);
                    break;
                }
                other => {
                    write_response(
                        &paths,
                        &DaemonResponse::error(
                            &request,
                            format!("unknown command `{other}`"),
                        ),
                    )?;
                }
            }
        }

        if changed || last_status_write.elapsed() >= STATUS_WRITE_INTERVAL {
            let snapshot = {
                let guard = status
                    .lock()
                    .map_err(|_| "daemon status lock poisoned".to_owned())?;
                status_snapshot(
                    daemon_pid,
                    &guard,
                    viewer_active,
                    viewer_error.as_deref(),
                )
            };
            write_json_atomic(&paths.status, &snapshot)?;
            last_status_write = Instant::now();
            changed = false;
        }
        thread::sleep(DAEMON_POLL_INTERVAL);
    }

    if let Some(pending_pick) = pending.take() {
        let response = pick_failure_response(
            &pending_pick,
            "daemon stopped before pick completed",
            &status,
            daemon_pid,
        );
        let _ = write_response(&paths, &response);
    }
    Ok(())
}

fn submit_pick(
    paths: &DaemonPaths,
    handle: &ControlHandle,
    request: &DaemonRequest,
    status: &Arc<Mutex<ControlDaemonStatus>>,
    viewer_control: &ViewerControl,
    pending: &mut Option<PendingPick>,
    next_goal_id: &mut u64,
) -> Result<(), String> {
    if pending.is_some() {
        return write_response(
            paths,
            &DaemonResponse::error(
                request,
                "robot is busy with another skill goal",
            ),
        );
    }
    if viewer_control.paused() {
        return write_response(
            paths,
            &DaemonResponse::error(
                request,
                "simulation is paused by the viewer; resume it before picking",
            ),
        );
    }
    let hand = match request.hand.as_deref() {
        Some("left") => ArmSide::Left,
        Some("right") => ArmSide::Right,
        Some(other) => {
            return write_response(
                paths,
                &DaemonResponse::error(
                    request,
                    format!(
                        "invalid hand `{other}`; expected `left` or `right`"
                    ),
                ),
            );
        }
        None => {
            return write_response(
                paths,
                &DaemonResponse::error(request, "pick request requires `hand`"),
            );
        }
    };
    let Some(lift_height_m) = request.lift_height_m else {
        return write_response(
            paths,
            &DaemonResponse::error(
                request,
                "pick request requires `lift_height_m`",
            ),
        );
    };
    if !lift_height_m.is_finite() || !(0.03..=0.18).contains(&lift_height_m) {
        return write_response(
            paths,
            &DaemonResponse::error(
                request,
                format!(
                    "lift_height_m must be finite and in 0.03..=0.18 m, got {lift_height_m}"
                ),
            ),
        );
    }
    let goal_id = *next_goal_id;
    *next_goal_id = next_goal_id.saturating_add(1);
    let cube_start_m = status
        .lock()
        .map(|guard| guard.cube_position_m)
        .unwrap_or([0.0; 3]);
    let goal = SkillGoal {
        id: goal_id,
        skill: SkillKind::PickCube,
        params: SkillParams::PickCube {
            side: hand,
            lift_height_m,
        },
        ttl_ms: PICK_TTL_MS,
    };
    match handle.submit_goal(goal) {
        Ok(()) => {
            tracing::info!(
                "pick goal {goal_id} submitted: hand={} lift={lift_height_m:.3}m",
                hand.as_str()
            );
            *pending = Some(PendingPick {
                request_id: request.id.clone(),
                goal_id,
                hand,
                lift_height_m,
                cube_start_m,
                submitted_at: Instant::now(),
            });
            Ok(())
        }
        Err(ControlHandleError::Busy) => write_response(
            paths,
            &DaemonResponse::error(
                request,
                "control loop goal slot is busy; retry shortly",
            ),
        ),
    }
}

fn pick_outcome_response(
    pending: &PendingPick,
    event: &simbot_core::skill::SkillEvent,
    status: &ControlDaemonStatus,
    daemon_pid: u32,
) -> DaemonResponse {
    let ok = event.status == SkillStatus::Done;
    let status_name = match event.status {
        SkillStatus::Done => "done",
        SkillStatus::Failed => "failed",
        SkillStatus::Rejected => "rejected",
        SkillStatus::Accepted | SkillStatus::Running => "running",
    };
    let message = event.failure.as_ref().map(format_skill_failure);
    let cube_final_m = status.cube_position_m;
    let lift_m = cube_final_m[2] - pending.cube_start_m[2];
    tracing::info!(
        "pick goal {} finished: status={} elapsed_ms={} lift={lift_m:.4}m",
        pending.goal_id,
        status_name,
        event.elapsed_ms
    );
    DaemonResponse {
        id: pending.request_id.clone(),
        command: "pick".to_owned(),
        ok,
        error: if ok { None } else { message.clone() },
        pick: Some(PickOutcome {
            goal_id: pending.goal_id,
            hand: pending.hand.as_str().to_owned(),
            status: status_name.to_owned(),
            message,
            elapsed_ms: event.elapsed_ms,
            progress: event.progress,
            retries: event.evidence.retries,
            cube_start_m: pending.cube_start_m,
            cube_final_m,
            lift_height_m: pending.lift_height_m,
            lift_m,
            hand_cube_contacts: status.hand_cube_contacts,
            max_contact_force_n: status.max_contact_force_n,
            max_penetration_m: status.max_penetration_m,
            safety_faults: status
                .safety_faults
                .iter()
                .map(ToString::to_string)
                .collect(),
            sim_time_s: status.sim_time_s,
            daemon_pid,
        }),
        status: None,
    }
}

fn pick_failure_response(
    pending: &PendingPick,
    message: &str,
    status: &Arc<Mutex<ControlDaemonStatus>>,
    daemon_pid: u32,
) -> DaemonResponse {
    let guard = status.lock().ok();
    let cube_final_m = guard
        .as_ref()
        .map(|guard| guard.cube_position_m)
        .unwrap_or(pending.cube_start_m);
    let safety_faults = guard
        .as_ref()
        .map(|guard| {
            guard
                .safety_faults
                .iter()
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    let sim_time_s =
        guard.as_ref().map(|guard| guard.sim_time_s).unwrap_or(0.0);
    let max_contact_force_n = guard
        .as_ref()
        .map(|guard| guard.max_contact_force_n)
        .unwrap_or(0.0);
    let max_penetration_m = guard
        .as_ref()
        .map(|guard| guard.max_penetration_m)
        .unwrap_or(0.0);
    let hand_cube_contacts = guard
        .as_ref()
        .map(|guard| guard.hand_cube_contacts)
        .unwrap_or(0);
    DaemonResponse {
        id: pending.request_id.clone(),
        command: "pick".to_owned(),
        ok: false,
        error: Some(message.to_owned()),
        pick: Some(PickOutcome {
            goal_id: pending.goal_id,
            hand: pending.hand.as_str().to_owned(),
            status: "failed".to_owned(),
            message: Some(message.to_owned()),
            elapsed_ms: pending.submitted_at.elapsed().as_millis() as u64,
            progress: 0.0,
            retries: 0,
            cube_start_m: pending.cube_start_m,
            cube_final_m,
            lift_height_m: pending.lift_height_m,
            lift_m: cube_final_m[2] - pending.cube_start_m[2],
            hand_cube_contacts,
            max_contact_force_n,
            max_penetration_m,
            safety_faults,
            sim_time_s,
            daemon_pid,
        }),
        status: None,
    }
}

fn format_skill_failure(failure: &SkillFailure) -> String {
    match failure {
        SkillFailure::Stopped(reason) => reason.clone(),
        SkillFailure::TtlExpired { ttl_ms } => {
            format!("skill TTL expired after {ttl_ms} ms")
        }
        SkillFailure::Timeout { timeout_ms } => {
            format!("skill timed out after {timeout_ms:.0} ms")
        }
        SkillFailure::Stalled { stalled_ms } => {
            format!("skill stalled for {stalled_ms:.0} ms")
        }
    }
}

fn status_snapshot(
    pid: u32,
    status: &ControlDaemonStatus,
    viewer_active: bool,
    viewer_error: Option<&str>,
) -> DaemonStatusSnapshot {
    let ready = status.ticks >= READY_TICKS || status.paused || status.faulted;
    let state = if status.faulted {
        "faulted"
    } else if status.paused {
        "paused"
    } else if !ready {
        "starting"
    } else {
        "running"
    };
    DaemonStatusSnapshot {
        pid,
        ready,
        state: state.to_owned(),
        viewer: viewer_active,
        viewer_error: viewer_error.map(ToOwned::to_owned),
        ticks: status.ticks,
        sim_time_s: status.sim_time_s,
        sequence: status.sequence,
        paused: status.paused,
        faulted: status.faulted,
        active_goal_id: status.active_goal_id,
        active_skill: status
            .active_skill
            .map(|skill| skill.manifest_name().to_owned()),
        active_phase: status.active_phase.map(phase_name),
        queued_goals: status.queued_goals,
        cube_position_m: status.cube_position_m,
        cube_speed_m_s: status.cube_speed_m_s,
        hand_cube_contacts: status.hand_cube_contacts,
        max_contact_force_n: status.max_contact_force_n,
        max_penetration_m: status.max_penetration_m,
        safety_faults: status
            .safety_faults
            .iter()
            .map(ToString::to_string)
            .collect(),
        stop_reason: status.stop_reason.as_ref().map(reason_text),
    }
}

fn phase_name(phase: SkillPhase) -> String {
    match phase {
        SkillPhase::Idle => "idle",
        SkillPhase::Approach => "approach",
        SkillPhase::Grasp => "grasp",
        SkillPhase::Execute => "execute",
        SkillPhase::Release => "release",
        SkillPhase::Verify => "verify",
        SkillPhase::Hold => "hold",
        SkillPhase::PausedBlocked => "paused_blocked",
        SkillPhase::Unwind => "unwind",
    }
    .to_owned()
}

fn reason_text(reason: &simbot_core::contracts::StopReason) -> String {
    match reason {
        simbot_core::contracts::StopReason::User => "user".to_owned(),
        simbot_core::contracts::StopReason::Shutdown => "shutdown".to_owned(),
        simbot_core::contracts::StopReason::External(text) => {
            format!("external: {text}")
        }
        simbot_core::contracts::StopReason::PlannerTimeout => {
            "planner_timeout".to_owned()
        }
        simbot_core::contracts::StopReason::Safety(text) => {
            format!("safety: {text}")
        }
    }
}

fn read_status_snapshot(
    paths: &DaemonPaths,
) -> Result<DaemonStatusSnapshot, String> {
    read_json::<DaemonStatusSnapshot>(&paths.status)
}

fn write_response(
    paths: &DaemonPaths,
    response: &DaemonResponse,
) -> Result<(), String> {
    let path = paths.responses.join(format!("{}.json", response.id));
    write_json_atomic(&path, response)
}

fn list_request_files(directory: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(files);
        }
        Err(error) => {
            return Err(format!(
                "failed to read request directory {}: {error}",
                directory.display()
            ));
        }
    };
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "failed to read request directory {}: {error}",
                directory.display()
            )
        })?;
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str())
            == Some("json")
            && entry
                .file_type()
                .map(|kind| kind.is_file())
                .unwrap_or(false)
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn take_request_file(path: &Path) -> Result<DaemonRequest, String> {
    let bytes = fs::read(path).map_err(|error| {
        format!("failed to read {}: {error}", path.display())
    })?;
    let _ = fs::remove_file(path);
    let request: DaemonRequest =
        serde_json::from_slice(&bytes).map_err(|error| {
            format!("failed to parse {}: {error}", path.display())
        })?;
    if !valid_request_id(&request.id) {
        return Err(format!("invalid request id `{}`", request.id));
    }
    let expected = format!("{}.json", request.id);
    if path.file_name().and_then(|name| name.to_str())
        != Some(expected.as_str())
    {
        return Err(format!(
            "request id `{}` does not match file name {}",
            request.id,
            path.display()
        ));
    }
    Ok(request)
}

fn log_tail(path: &Path, limit: usize) -> String {
    match fs::read_to_string(path) {
        Ok(contents) => {
            if contents.len() <= limit {
                contents
            } else {
                let start = contents.len() - limit;
                let boundary = contents[start..]
                    .char_indices()
                    .find(|(_, c)| c.is_ascii())
                    .map(|(offset, _)| start + offset)
                    .unwrap_or(contents.len());
                format!("...\n{}", &contents[boundary..])
            }
        }
        Err(error) => {
            format!("<could not read log {}: {error}>", path.display())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_ids_are_filename_safe() {
        let id = unique_request_id();
        assert!(valid_request_id(&id));
        assert!(!valid_request_id(""));
        assert!(!valid_request_id("../escape"));
        assert!(!valid_request_id("bad/id"));
        assert!(!valid_request_id(&"a".repeat(129)));
    }

    #[test]
    fn protocol_round_trip_and_strict_rejection() {
        let request = DaemonRequest {
            id: "req-1".to_owned(),
            command: "pick".to_owned(),
            hand: Some("right".to_owned()),
            lift_height_m: Some(0.08),
        };
        let json = serde_json::to_string(&request).expect("encode");
        let decoded: DaemonRequest =
            serde_json::from_str(&json).expect("decode");
        assert_eq!(decoded, request);

        let unknown = r#"{"id":"req-1","command":"pick","hand":"right","lift_height_m":0.08,"extra":true}"#;
        assert!(serde_json::from_str::<DaemonRequest>(unknown).is_err());

        let missing = r#"{"id":"req-1","command":"pick"}"#;
        let decoded: DaemonRequest =
            serde_json::from_str(missing).expect("decode");
        assert!(decoded.hand.is_none());
        assert!(decoded.lift_height_m.is_none());
    }

    #[test]
    fn take_request_file_requires_matching_valid_id() {
        let directory = tempfile::tempdir().expect("tempdir");
        let request = DaemonRequest::new("req-valid_1".to_owned(), "status");
        let path = directory.path().join("req-valid_1.json");
        write_json_atomic(&path, &request).expect("write");
        let parsed = take_request_file(&path).expect("take");
        assert_eq!(parsed, request);
        assert!(!path.exists());

        let bad_path = directory.path().join("other.json");
        write_json_atomic(&bad_path, &request).expect("write bad");
        assert!(take_request_file(&bad_path).is_err());
        assert!(!bad_path.exists());

        let traversal_path = directory.path().join("escape.json");
        let bad = DaemonRequest::new("../escape".to_owned(), "status");
        write_json_atomic(&traversal_path, &bad).expect("write traversal");
        assert!(take_request_file(&traversal_path).is_err());
        assert!(!traversal_path.exists());
    }

    #[test]
    fn status_snapshot_reports_readiness_and_phase_names() {
        let mut status = ControlDaemonStatus::default();
        let snapshot = status_snapshot(42, &status, false, Some("no display"));
        assert_eq!(snapshot.pid, 42);
        assert!(!snapshot.ready);
        assert_eq!(snapshot.state, "starting");
        assert_eq!(snapshot.viewer_error.as_deref(), Some("no display"));

        status.ticks = READY_TICKS;
        status.active_skill = Some(SkillKind::PickCube);
        status.active_phase = Some(SkillPhase::Grasp);
        let snapshot = status_snapshot(42, &status, true, None);
        assert!(snapshot.ready);
        assert_eq!(snapshot.state, "running");
        assert_eq!(snapshot.active_skill.as_deref(), Some("pick_cube"));
        assert_eq!(snapshot.active_phase.as_deref(), Some("grasp"));

        status.paused = true;
        assert_eq!(status_snapshot(42, &status, true, None).state, "paused");
        status.paused = false;
        status.faulted = true;
        assert_eq!(status_snapshot(42, &status, true, None).state, "faulted");
    }
}
