//! Optional desktop debug viewer command.
//!
//! The viewer runs outside the robot/perception path and consumes copied
//! snapshots through a non-blocking latest-wins slot. If a desktop/OpenGL
//! display is unavailable, the command fails cleanly without affecting
//! headless simulation or capture.

use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use simbot_core::config::ConfigBundle;
use simbot_sim::{
    SnapshotSlot, Viewer, ViewerControl, World, ffi::MujocoSnapshot,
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

const BEHIND_REAL_TIME: Duration = Duration::from_millis(250);

/// Run the optional debug viewer. With `seconds = None`, the window stays
/// open until the user closes it.
pub fn run_view(
    config_dir: &std::path::Path,
    seconds: Option<f64>,
) -> Result<ViewReport, String> {
    if let Some(seconds) = seconds
        && (!seconds.is_finite() || seconds <= 0.0)
    {
        return Err(format!(
            "--seconds must be a positive finite number, got {seconds}"
        ));
    }
    let duration = if let Some(seconds) = seconds {
        Some(
            Duration::try_from_secs_f64(seconds)
                .map_err(|_| format!("--seconds is out of range: {seconds}"))?,
        )
    } else {
        None
    };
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
    let control = ViewerControl::new();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<ReadyMessage>(1);
    let (stats_tx, stats_rx) =
        mpsc::sync_channel::<Result<ViewStats, String>>(1);

    let physics_slot = slot.clone();
    let physics_control = Arc::clone(&control);
    let physics_scene = scene_path.clone();
    let physics_handle = thread::Builder::new()
        .name("simbot-sim-view".to_owned())
        .spawn(move || {
            let run = (|| -> Result<ViewStats, String> {
                let mut world = World::load_scene(&physics_scene, seed)
                    .map_err(|error| {
                        format!("failed to load scene: {error}")
                    })?;
                let render_model =
                    Arc::new(world.model().copy().map_err(|error| {
                        format!("failed to copy render model: {error}")
                    })?);
                world.apply_home_controls();
                let initial = world
                    .render_snapshot_with_model(Arc::clone(&render_model))
                    .map_err(|error| format!("snapshot failed: {error}"))?;
                let _ = ready_tx.send(Ok(initial));

                let period = Duration::from_millis(20);
                let mut next = Instant::now() + period;
                let mut stats = ViewStats::default();
                while !physics_control.stopping() {
                    let paused = physics_control.paused();
                    let step_requested = physics_control.take_step_request();
                    for (geom, friction) in
                        physics_control.take_friction_edits()
                    {
                        let _ = world.set_geom_friction(geom, friction);
                    }
                    if !paused || step_requested {
                        world.apply_home_controls();
                        world.step_n(10);
                        stats.control_ticks += 1;
                        let snapshot = world
                            .render_snapshot_with_model(Arc::clone(
                                &render_model,
                            ))
                            .map_err(|error| {
                                format!("snapshot failed: {error}")
                            })?;
                        if physics_slot.publish_try(snapshot) {
                            stats.published_frames += 1;
                        } else {
                            stats.dropped_frames += 1;
                        }
                    }
                    let now = Instant::now();
                    if now < next {
                        thread::sleep(next - now);
                        next += period;
                    } else if now.saturating_duration_since(next)
                        > BEHIND_REAL_TIME
                    {
                        next = now + period;
                    } else {
                        stats.missed_deadlines += 1;
                        next += period;
                    }
                }
                Ok(stats)
            })();
            if let Err(error) = &run {
                physics_control.fail();
                let _ = ready_tx.send(Err(error.clone()));
            }
            let _ = stats_tx.send(run);
        })
        .map_err(|error| {
            format!("failed to spawn simulation thread: {error}")
        })?;

    let initial_snapshot = match ready_rx.recv_timeout(Duration::from_secs(10))
    {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            control.stop();
            let _ = physics_handle.join();
            return Err(error);
        }
        Err(error) => {
            control.stop();
            let _ = physics_handle.join();
            return Err(format!("simulation thread did not start: {error}"));
        }
    };

    let mut viewer =
        match Viewer::open(initial_snapshot, 1280, 720, Arc::clone(&control)) {
            Ok(viewer) => viewer,
            Err(error) => {
                control.stop();
                let _ = physics_handle.join();
                return Err(format!("debug viewer unavailable: {error}"));
            }
        };

    let start = Instant::now();
    let mut closed_by_user = false;
    let mut view_error = None;
    while view_error.is_none() && !control.failed() {
        if duration.is_some_and(|duration| start.elapsed() >= duration) {
            break;
        }
        if !viewer.poll() {
            closed_by_user = true;
            break;
        }
        if let Err(error) = viewer.render_latest(&slot) {
            view_error = Some(format!("viewer render failed: {error}"));
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }

    control.stop();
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
