//! `simbot capture` command: move the neck through settled poses and render
//! both stereo eye cameras offscreen.

use std::{
    fs::{self, File},
    io::BufWriter,
    path::{Path, PathBuf},
};

use serde_json::{Value, json};
use simbot_core::config::ConfigBundle;
use simbot_sim::{
    CameraWorker, RenderOptions, World,
    camera::{CAPTURE_HEIGHT, CAPTURE_WIDTH},
    robot_spec,
};

use crate::sim_check::resolve_scene_path;

/// One commanded head pose.
#[derive(Debug, Clone, Copy)]
pub struct HeadPose {
    /// Stable pose name used in filenames and metadata.
    pub name: &'static str,
    /// Neck pan command (rad).
    pub pan_rad: f64,
    /// Neck tilt command (rad).
    pub tilt_rad: f64,
}

const HEAD_POSES: [HeadPose; 9] = [
    HeadPose {
        name: "center",
        pan_rad: 0.0,
        tilt_rad: 1.16,
    },
    HeadPose {
        name: "left",
        pan_rad: 0.32,
        tilt_rad: 1.14,
    },
    HeadPose {
        name: "right",
        pan_rad: -0.32,
        tilt_rad: 1.14,
    },
    HeadPose {
        name: "high_center",
        pan_rad: 0.0,
        tilt_rad: 1.00,
    },
    HeadPose {
        name: "high_left",
        pan_rad: 0.25,
        tilt_rad: 0.98,
    },
    HeadPose {
        name: "high_right",
        pan_rad: -0.25,
        tilt_rad: 0.98,
    },
    HeadPose {
        name: "low_center",
        pan_rad: 0.0,
        tilt_rad: 1.30,
    },
    HeadPose {
        name: "low_left",
        pan_rad: 0.25,
        tilt_rad: 1.28,
    },
    HeadPose {
        name: "low_right",
        pan_rad: -0.25,
        tilt_rad: 1.28,
    },
];

/// Build the requested pose sequence (3 to 9 poses).
pub fn capture_pose_sequence(count: usize) -> Result<Vec<HeadPose>, String> {
    if !(3..=HEAD_POSES.len()).contains(&count) {
        return Err(format!(
            "--poses must be between 3 and {}, got {count}",
            HEAD_POSES.len()
        ));
    }
    Ok(HEAD_POSES[..count].to_vec())
}

/// Result of a stereo capture run.
#[derive(Debug, Clone)]
pub struct CaptureReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
    /// Number of image frames written.
    pub frames_written: usize,
    /// True when every pose settled and every frame validated.
    pub passed: bool,
}

impl CaptureReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

struct CapturedPose {
    pose: HeadPose,
    measured_pan_rad: f64,
    measured_tilt_rad: f64,
    sim_time_s: f64,
    frames: Vec<simbot_sim::CameraFrame>,
}

/// Run `simbot capture`.
pub fn run_capture(
    config_dir: &Path,
    poses: usize,
    output_dir: &Path,
) -> Result<CaptureReport, String> {
    let pose_sequence = capture_pose_sequence(poses)?;
    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let scene_path =
        resolve_scene_path(config_dir, &config.simbot.simulation.scene);

    let mut world =
        World::load_scene(&scene_path, config.simbot.simulation.seed)
            .map_err(|error| format!("failed to load scene: {error}"))?;
    let topology = world.robot_topology().ok_or_else(|| {
        "the configured scene does not contain the simbot robot".to_owned()
    })?;
    if !topology.passes_m2_contract() {
        return Err(format!(
            "robot scene does not satisfy the M2 morphology contract: {topology:?}"
        ));
    }

    let worker = CameraWorker::spawn(
        world.model_arc(),
        CAPTURE_WIDTH,
        CAPTURE_HEIGHT,
    )
    .map_err(|error| format!("failed to start camera renderer: {error}"))?;

    let mut captured = Vec::with_capacity(pose_sequence.len());
    for pose in &pose_sequence {
        let (measured_pan_rad, measured_tilt_rad) =
            settle_neck_pose(&mut world, *pose)?;
        let sim_time_s = world.snapshot().sim_time;
        let snapshot = world.render_snapshot().map_err(|error| {
            format!("failed to copy render snapshot: {error}")
        })?;
        let frames = worker
            .render_snapshot(
                snapshot,
                &robot_spec::CAPTURE_CAMERAS,
                RenderOptions::default(),
            )
            .map_err(|error| {
                format!("failed to render pose `{}`: {error}", pose.name)
            })?;
        if frames.len() != robot_spec::CAPTURE_CAMERAS.len() {
            return Err(format!(
                "pose `{}` produced {} frames, expected {}",
                pose.name,
                frames.len(),
                robot_spec::CAPTURE_CAMERAS.len()
            ));
        }
        for frame in &frames {
            validate_frame(&frame.image, &frame.camera_name, pose.name)?;
        }
        captured.push(CapturedPose {
            pose: *pose,
            measured_pan_rad,
            measured_tilt_rad,
            sim_time_s,
            frames,
        });
    }

    fs::create_dir_all(output_dir).map_err(|error| {
        format!(
            "failed to create output directory {}: {error}",
            output_dir.display()
        )
    })?;

    let mut manifest_frames = Vec::new();
    let mut lines = Vec::new();
    lines.push("simbot capture".to_owned());
    lines.push(format!("Scene: {}", scene_path.display()));
    lines.push(format!(
        "MuJoCo: {} (pkg-config {})",
        simbot_sim::runtime_version_string(),
        simbot_sim::build_info().pkg_config_version
    ));
    lines.push(format!(
        "Resolution: {}x{} RGB PNG (eye_left, eye_right)",
        CAPTURE_WIDTH, CAPTURE_HEIGHT
    ));
    lines.push(format!("Requested poses: {poses}"));
    lines.push(format!("Poses settled: {}", captured.len()));
    lines.push(format!("Output: {}", output_dir.display()));

    for (pose_index, pose) in captured.iter().enumerate() {
        lines.push(format!(
            "  pose {pose_index:02} `{}`: pan={:.4} rad tilt={:.4} rad sim_time={:.4} s",
            pose.pose.name,
            pose.measured_pan_rad,
            pose.measured_tilt_rad,
            pose.sim_time_s
        ));
        for frame in &pose.frames {
            let view_id = format!(
                "pose_{pose_index:02}_{}_{}",
                pose.pose.name, frame.camera_name
            );
            let image_file = format!("{view_id}.png");
            let metadata_file = format!("{view_id}.json");
            write_png(&output_dir.join(&image_file), &frame.image)?;
            let metadata = json!({
                "view_id": view_id,
                "image_file": image_file,
                "metadata_file": metadata_file,
                "camera_id": frame.camera_id,
                "camera_name": frame.camera_name,
                "pose_index": pose_index,
                "pose_name": pose.pose.name,
                "head_pan_rad": pose.measured_pan_rad,
                "head_tilt_rad": pose.measured_tilt_rad,
                "sim_time_s": pose.sim_time_s,
                "width": frame.image.width,
                "height": frame.image.height,
            });
            write_json(&output_dir.join(&metadata_file), &metadata)?;
            manifest_frames.push(metadata);
            lines.push(format!(
                "    {image_file}: camera={} mean_luma={:.1} variance={:.1}",
                frame.camera_name,
                frame.image.mean_luma(),
                frame.image.luma_variance()
            ));
        }
    }

    let manifest = json!({
        "schema_version": 1,
        "scene": scene_path.display().to_string(),
        "poses_requested": poses,
        "pose_count": captured.len(),
        "frame_count": manifest_frames.len(),
        "cameras": robot_spec::CAPTURE_CAMERAS,
        "frames": manifest_frames,
    });
    write_json(&output_dir.join("manifest.json"), &manifest)?;

    let frames_written: usize =
        captured.iter().map(|pose| pose.frames.len()).sum();
    lines.push(format!("Frames written: {frames_written}"));
    lines.push("Result: PASS".to_owned());
    Ok(CaptureReport {
        lines,
        frames_written,
        passed: true,
    })
}

fn settle_neck_pose(
    world: &mut World,
    pose: HeadPose,
) -> Result<(f64, f64), String> {
    const CONTROL_SUBSTEPS: usize = 10;
    const MAX_CONTROL_TICKS: usize = 150;
    let mut settled_ticks = 0usize;
    let mut last = (f64::NAN, f64::NAN);
    for _ in 0..MAX_CONTROL_TICKS {
        world.set_neck_target(pose.pan_rad, pose.tilt_rad).map_err(
            |error| {
                format!("failed to command neck pose `{}`: {error}", pose.name)
            },
        )?;
        world.step_n(CONTROL_SUBSTEPS);
        if !world.state_is_finite() {
            return Err(format!(
                "simulation became non-finite while settling pose `{}`",
                pose.name
            ));
        }
        let (pan, tilt) = world.neck_pose().ok_or_else(|| {
            "robot scene is missing neck_pan/neck_tilt joints".to_owned()
        })?;
        let pan_velocity = world
            .joint_state("neck_pan")
            .map(|joint| joint.velocity_rad_s.abs())
            .unwrap_or(f64::INFINITY);
        let tilt_velocity = world
            .joint_state("neck_tilt")
            .map(|joint| joint.velocity_rad_s.abs())
            .unwrap_or(f64::INFINITY);
        last = (pan, tilt);
        let position_ok = (pan - pose.pan_rad).abs() < 0.02
            && (tilt - pose.tilt_rad).abs() < 0.02;
        let velocity_ok = pan_velocity < 0.04 && tilt_velocity < 0.04;
        if position_ok && velocity_ok {
            settled_ticks += 1;
            if settled_ticks >= 3 {
                let snapshot = world.snapshot();
                if snapshot.max_penetration_m > 0.001 {
                    return Err(format!(
                        "pose `{}` settled with excessive penetration {:.6} m",
                        pose.name, snapshot.max_penetration_m
                    ));
                }
                return Ok(last);
            }
        } else {
            settled_ticks = 0;
        }
    }
    Err(format!(
        "neck pose `{}` did not settle within {:.1} s (last pan={:.4}, tilt={:.4})",
        pose.name,
        MAX_CONTROL_TICKS as f64 * 0.02,
        last.0,
        last.1
    ))
}

fn validate_frame(
    image: &simbot_sim::RgbImage,
    camera_name: &str,
    pose_name: &str,
) -> Result<(), String> {
    if image.width as usize != CAPTURE_WIDTH
        || image.height as usize != CAPTURE_HEIGHT
    {
        return Err(format!(
            "pose `{pose_name}` camera `{camera_name}` produced {}x{}, expected {}x{}",
            image.width, image.height, CAPTURE_WIDTH, CAPTURE_HEIGHT
        ));
    }
    if !image.is_non_black() || image.luma_variance() < 50.0 {
        return Err(format!(
            "pose `{pose_name}` camera `{camera_name}` produced an empty or corrupt frame (mean luma {:.2}, variance {:.2})",
            image.mean_luma(),
            image.luma_variance()
        ));
    }
    Ok(())
}

fn write_png(path: &Path, image: &simbot_sim::RgbImage) -> Result<(), String> {
    let file = File::create(path).map_err(|error| {
        format!("failed to create {}: {error}", path.display())
    })?;
    let mut encoder =
        png::Encoder::new(BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|error| {
        format!("PNG header error for {}: {error}", path.display())
    })?;
    writer.write_image_data(&image.pixels).map_err(|error| {
        format!("PNG write error for {}: {error}", path.display())
    })?;
    writer.finish().map_err(|error| {
        format!("PNG finish error for {}: {error}", path.display())
    })?;
    Ok(())
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("JSON serialization failed: {error}"))?;
    fs::write(path, text + "\n").map_err(|error| {
        format!("failed to write {}: {error}", path.display())
    })?;
    Ok(())
}

/// Default output directory used by `simbot capture`.
pub fn default_output_dir() -> PathBuf {
    PathBuf::from("captures")
}
