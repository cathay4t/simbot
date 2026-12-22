//! Optional desktop debug viewer command.
//!
//! The viewer runs outside the robot/perception path and consumes copied
//! snapshots through a non-blocking latest-wins slot. If a desktop/OpenGL
//! display is unavailable, the command fails cleanly without affecting
//! headless simulation or capture.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use simbot_core::config::ConfigBundle;
use simbot_sim::{
    FreeCamera, SnapshotSlot, Viewer, World, ffi::MujocoSnapshot,
};

use crate::sim_check::resolve_scene_path;

/// Result of a debug viewer run.
#[derive(Debug, Clone)]
pub struct ViewReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
}

impl ViewReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

#[derive(Debug, Default)]
struct ViewStats {
    control_ticks: u64,
    published_frames: u64,
    dropped_frames: u64,
    missed_deadlines: u64,
}

type ReadyMessage = Result<MujocoSnapshot, String>;

/// Run the optional debug viewer for up to `seconds` wall-clock seconds.
pub fn run_view(
    config_dir: &std::path::Path,
    seconds: f64,
) -> Result<ViewReport, String> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(format!(
            "--seconds must be a positive finite number, got {seconds}"
        ));
    }
    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let scene_path =
        resolve_scene_path(config_dir, &config.simbot.simulation.scene);
    let seed = config.simbot.simulation.seed;

    let slot = SnapshotSlot::new();
    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel::<ReadyMessage>();
    let (stats_tx, stats_rx) = mpsc::channel::<Result<ViewStats, String>>();

    let physics_slot = slot.clone();
    let physics_stop = Arc::clone(&stop);
    let physics_scene = scene_path.clone();
    let physics_handle = thread::Builder::new()
        .name("simbot-sim-view".to_owned())
        .spawn(move || {
            let mut world = match World::load_scene(&physics_scene, seed) {
                Ok(world) => world,
                Err(error) => {
                    let message = format!("failed to load scene: {error}");
                    let _ = ready_tx.send(Err(message.clone()));
                    let _ = stats_tx.send(Err(message));
                    return;
                }
            };
            world.apply_home_controls();
            let initial = match world.render_snapshot() {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    let message = format!("snapshot failed: {error}");
                    let _ = ready_tx.send(Err(message.clone()));
                    let _ = stats_tx.send(Err(message));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(initial));

            let period = Duration::from_millis(20);
            let mut next = Instant::now() + period;
            let mut stats = ViewStats::default();
            while !physics_stop.load(Ordering::Relaxed) {
                world.apply_home_controls();
                world.step_n(10);
                stats.control_ticks += 1;
                let snapshot = match world.render_snapshot() {
                    Ok(snapshot) => snapshot,
                    Err(error) => {
                        let _ = stats_tx
                            .send(Err(format!("snapshot failed: {error}")));
                        return;
                    }
                };
                if physics_slot.publish_try(snapshot) {
                    stats.published_frames += 1;
                } else {
                    stats.dropped_frames += 1;
                }
                let now = Instant::now();
                if now < next {
                    thread::sleep(next - now);
                    next += period;
                } else {
                    stats.missed_deadlines += 1;
                    next = now + period;
                }
            }
            let _ = stats_tx.send(Ok(stats));
        })
        .map_err(|error| {
            format!("failed to spawn simulation thread: {error}")
        })?;

    let mut initial_snapshot = match ready_rx
        .recv_timeout(Duration::from_secs(10))
    {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            stop.store(true, Ordering::Relaxed);
            let _ = physics_handle.join();
            return Err(error);
        }
        Err(error) => {
            stop.store(true, Ordering::Relaxed);
            let _ = physics_handle.join();
            return Err(format!("simulation thread did not start: {error}"));
        }
    };

    let mut viewer = match Viewer::open(&initial_snapshot, 1024, 768) {
        Ok(viewer) => viewer,
        Err(error) => {
            stop.store(true, Ordering::Relaxed);
            let _ = physics_handle.join();
            return Err(format!("debug viewer unavailable: {error}"));
        }
    };
    viewer.set_camera(FreeCamera {
        lookat: [0.0, -0.15, 0.20],
        distance: 1.45,
        azimuth: 150.0,
        elevation: -22.0,
        orthographic: false,
    });
    // Render the initial snapshot once, then always use copied snapshots from
    // the non-blocking slot.
    let mut view_error = None;
    if let Err(error) = viewer.render(&mut initial_snapshot) {
        view_error = Some(format!("viewer render failed: {error}"));
    }

    let start = Instant::now();
    let mut closed_by_user = false;
    while view_error.is_none() && start.elapsed().as_secs_f64() < seconds {
        if !viewer.poll() {
            closed_by_user = true;
            break;
        }
        match viewer.render_latest(&slot) {
            Ok(_) => {}
            Err(error) => {
                view_error = Some(format!("viewer render failed: {error}"));
                break;
            }
        }
        thread::sleep(Duration::from_millis(5));
    }

    stop.store(true, Ordering::Relaxed);
    let stats_result = stats_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|error| format!("simulation thread did not stop: {error}"));
    let join_result = physics_handle
        .join()
        .map_err(|_| "simulation thread panicked".to_owned());
    if let Some(error) = view_error {
        return Err(error);
    }
    let stats = stats_result?
        .map_err(|error| format!("simulation thread failed: {error}"))?;
    join_result?;

    let lines = vec![
        "simbot view (optional debug viewer; not part of perception)"
            .to_owned(),
        format!("Scene: {}", scene_path.display()),
        format!("Seed: {seed}"),
        format!(
            "Viewer: closed_by_user={} elapsed={:.2} s",
            closed_by_user,
            start.elapsed().as_secs_f64()
        ),
        format!(
            "Simulation thread: control_ticks={} frames_published={} frames_dropped={} missed_deadlines={}",
            stats.control_ticks,
            stats.published_frames,
            stats.dropped_frames,
            stats.missed_deadlines
        ),
        "Result: PASS".to_owned(),
    ];
    Ok(ViewReport { lines })
}
