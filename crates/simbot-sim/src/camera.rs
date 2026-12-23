//! Offscreen stereo eye rendering from copied MuJoCo snapshots.
//!
//! Rendering never touches the live [`crate::World`]: callers copy a
//! [`MujocoSnapshot`] and send it to an offscreen renderer, optionally on a
//! dedicated [`CameraWorker`] thread. The eye cameras are `eye_left` and
//! `eye_right` from the robot model; no extra perception cameras exist.

use std::{
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};

use thiserror::Error;

use crate::{
    ffi::{
        FreeCamera, MujocoModel, MujocoSnapshot, RenderContext, RenderScene,
        SurfacelessEglContext,
    },
    official_cube, robot_spec,
};

/// Maximum number of visualization geoms allocated per render scene.
pub const MAX_RENDER_GEOMS: i32 = 3000;

/// Renderer / camera worker error.
#[derive(Debug, Error)]
pub enum CameraError {
    /// OpenGL/EGL or MuJoCo render context setup failed.
    #[error("camera setup failed: {0}")]
    Setup(String),
    /// A frame could not be rendered or read back.
    #[error("camera render failed: {0}")]
    Render(String),
    /// A requested camera name does not exist in the model.
    #[error("unknown camera `{0}`")]
    UnknownCamera(String),
    /// The camera worker thread stopped unexpectedly.
    #[error("camera worker failed: {0}")]
    Worker(String),
}

/// Top-down RGB8 image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major RGB bytes, top row first.
    pub pixels: Vec<u8>,
}

impl RgbImage {
    /// Build a validated RGB image.
    pub fn new(
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> Result<Self, CameraError> {
        let expected = width as usize * height as usize * 3;
        if pixels.len() != expected {
            return Err(CameraError::Render(format!(
                "expected {expected} RGB bytes for {width}x{height}, got {}",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Mean luma in 0..=255.
    pub fn mean_luma(&self) -> f64 {
        if self.pixels.is_empty() {
            return 0.0;
        }
        let sum: f64 = self
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| luma(pixel[0], pixel[1], pixel[2]))
            .sum();
        sum / (self.pixels.len() / 3) as f64
    }

    /// Luma variance in 0..=65025.
    pub fn luma_variance(&self) -> f64 {
        if self.pixels.is_empty() {
            return 0.0;
        }
        let mean = self.mean_luma();
        let count = (self.pixels.len() / 3) as f64;
        let sum: f64 = self
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| {
                let value = luma(pixel[0], pixel[1], pixel[2]) - mean;
                value * value
            })
            .sum();
        sum / count
    }

    /// True when the image has more than trivial brightness.
    pub fn is_non_black(&self) -> bool {
        self.pixels
            .as_chunks::<3>()
            .0
            .iter()
            .any(|pixel| pixel[0] > 4 || pixel[1] > 4 || pixel[2] > 4)
    }

    /// Count pixels whose RGB values differ from `other` by more than
    /// `threshold` on at least one channel.
    pub fn differing_pixels(&self, other: &RgbImage, threshold: u8) -> usize {
        if self.width != other.width
            || self.height != other.height
            || self.pixels.len() != other.pixels.len()
        {
            return 0;
        }
        self.pixels
            .as_chunks::<3>()
            .0
            .iter()
            .zip(other.pixels.as_chunks::<3>().0.iter())
            .filter(|(left, right)| {
                (0..3).any(|channel| {
                    left[channel].abs_diff(right[channel]) > threshold
                })
            })
            .count()
    }
}

fn luma(r: u8, g: u8, b: u8) -> f64 {
    f64::from(r) * 0.299 + f64::from(g) * 0.587 + f64::from(b) * 0.114
}

/// Visualization geom-group selection for a render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOptions {
    /// Visibility of geom groups 0..5.
    pub geom_groups: [bool; 6],
}

impl Default for RenderOptions {
    fn default() -> Self {
        // Matches MuJoCo's mjv_defaultOption: groups 0-2 visible.
        Self {
            geom_groups: [true, true, true, false, false, false],
        }
    }
}

impl RenderOptions {
    /// Hide one geom group.
    pub fn hide_group(mut self, group: usize) -> Self {
        if let Some(slot) = self.geom_groups.get_mut(group) {
            *slot = false;
        }
        self
    }

    /// Show one geom group.
    pub fn show_group(mut self, group: usize) -> Self {
        if let Some(slot) = self.geom_groups.get_mut(group) {
            *slot = true;
        }
        self
    }
}

/// One rendered camera frame.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraFrame {
    /// Camera id in the MuJoCo model.
    pub camera_id: usize,
    /// Camera name (`eye_left` or `eye_right` in the runtime robot scene).
    pub camera_name: String,
    /// Simulation time of the snapshot used for this frame.
    pub sim_time: f64,
    /// Rendered image.
    pub image: RgbImage,
}

/// Offscreen MuJoCo renderer bound to one thread and one immutable model.
pub struct OffscreenRenderer {
    model: Arc<MujocoModel>,
    gl: SurfacelessEglContext,
    context: Option<RenderContext>,
    scene: Option<RenderScene>,
    width: usize,
    height: usize,
}

impl OffscreenRenderer {
    /// Create an offscreen renderer with a surfaceless EGL context.
    pub fn new(
        model: Arc<MujocoModel>,
        width: usize,
        height: usize,
    ) -> Result<Self, CameraError> {
        let gl = SurfacelessEglContext::new().map_err(CameraError::Setup)?;
        gl.make_current().map_err(CameraError::Setup)?;
        let mut context =
            RenderContext::new(&model).map_err(CameraError::Setup)?;
        context
            .resize_offscreen(width, height)
            .map_err(CameraError::Setup)?;
        context.select_offscreen();
        let scene = RenderScene::new(&model, MAX_RENDER_GEOMS);
        Ok(Self {
            model,
            gl,
            context: Some(context),
            scene: Some(scene),
            width,
            height,
        })
    }

    /// Rendered width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rendered height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Render a named camera from `snapshot` (which must use the renderer's
    /// model).
    pub fn render_camera_named(
        &mut self,
        snapshot: &mut MujocoSnapshot,
        camera_name: &str,
        options: RenderOptions,
    ) -> Result<CameraFrame, CameraError> {
        let camera_id =
            snapshot.model().find_camera(camera_name).ok_or_else(|| {
                CameraError::UnknownCamera(camera_name.to_owned())
            })?;
        self.render_camera(snapshot, camera_id, options)
    }

    /// Render a camera id from `snapshot`.
    pub fn render_camera(
        &mut self,
        snapshot: &mut MujocoSnapshot,
        camera_id: usize,
        options: RenderOptions,
    ) -> Result<CameraFrame, CameraError> {
        if !Arc::ptr_eq(&self.model, &snapshot.model_arc()) {
            return Err(CameraError::Render(
                "snapshot does not use the renderer's model".to_owned(),
            ));
        }
        let model = snapshot.model_arc();
        let data = snapshot.data_mut();
        let scene = self.scene.as_mut().ok_or_else(|| {
            CameraError::Render("render scene was released".to_owned())
        })?;
        scene.reset_default_option();
        for (group, visible) in options.geom_groups.iter().enumerate() {
            scene.set_geom_group_visible(group, *visible);
        }
        scene
            .update_fixed_camera(&model, data, camera_id)
            .map_err(CameraError::Render)?;
        let sim_time = data.time();
        let viewport = [0, 0, self.width as i32, self.height as i32];
        let context = self.context.as_mut().ok_or_else(|| {
            CameraError::Render("render context was released".to_owned())
        })?;
        context.select_offscreen();
        context.render(viewport, scene);
        let mut pixels =
            context.read_pixels(viewport).map_err(CameraError::Render)?;
        flip_vertical(&mut pixels, self.width, self.height);
        let camera_name = model
            .camera_name(camera_id)
            .unwrap_or_else(|| format!("camera_{camera_id}"));
        let image =
            RgbImage::new(self.width as u32, self.height as u32, pixels)?;
        Ok(CameraFrame {
            camera_id,
            camera_name,
            sim_time,
            image,
        })
    }
}

impl Drop for OffscreenRenderer {
    fn drop(&mut self) {
        // MuJoCo GL resources must be released while the EGL context is
        // current; take them out explicitly before `gl` is dropped.
        let _ = self.gl.make_current();
        self.scene.take();
        self.context.take();
    }
}

pub(crate) fn flip_vertical(rgb: &mut [u8], width: usize, height: usize) {
    let stride = width * 3;
    for row in 0..height / 2 {
        let top = row * stride;
        let bottom = (height - 1 - row) * stride;
        for offset in 0..stride {
            rgb.swap(top + offset, bottom + offset);
        }
    }
}

struct RenderRequest {
    snapshot: MujocoSnapshot,
    cameras: Vec<String>,
    options: RenderOptions,
    reply: mpsc::SyncSender<Result<Vec<CameraFrame>, CameraError>>,
}

/// Dedicated render thread that owns its EGL/MuJoCo render context.
///
/// Requests carry owned snapshots, so the simulation thread never shares its
/// `mjData` or holds a lock while OpenGL renders.
pub struct CameraWorker {
    tx: Option<mpsc::SyncSender<RenderRequest>>,
    handle: Option<JoinHandle<()>>,
}

impl CameraWorker {
    /// Spawn a camera worker using `model` and the requested output size.
    pub fn spawn(
        model: Arc<MujocoModel>,
        width: usize,
        height: usize,
    ) -> Result<Self, CameraError> {
        let (tx, rx) = mpsc::sync_channel::<RenderRequest>(1);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let handle = thread::Builder::new()
            .name("simbot-camera".to_owned())
            .spawn(move || {
                let mut renderer =
                    match OffscreenRenderer::new(model, width, height) {
                        Ok(renderer) => {
                            let _ = ready_tx.send(Ok(()));
                            renderer
                        }
                        Err(error) => {
                            let _ = ready_tx.send(Err(error.to_string()));
                            return;
                        }
                    };
                while let Ok(mut request) = rx.recv() {
                    let mut frames = Vec::with_capacity(request.cameras.len());
                    let mut failure = None;
                    for camera in &request.cameras {
                        match renderer.render_camera_named(
                            &mut request.snapshot,
                            camera,
                            request.options,
                        ) {
                            Ok(frame) => frames.push(frame),
                            Err(error) => {
                                failure = Some(error);
                                break;
                            }
                        }
                    }
                    let result = match failure {
                        Some(error) => Err(error),
                        None => Ok(frames),
                    };
                    let _ = request.reply.send(result);
                }
            })
            .map_err(|error| {
                CameraError::Worker(format!("spawn camera thread: {error}"))
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                handle: Some(handle),
            }),
            Ok(Err(error)) => {
                let _ = handle.join();
                Err(CameraError::Setup(error))
            }
            Err(error) => {
                let _ = handle.join();
                Err(CameraError::Worker(format!(
                    "camera worker did not start: {error}"
                )))
            }
        }
    }

    /// Queue a render without waiting for it to finish.
    pub fn submit(
        &self,
        snapshot: MujocoSnapshot,
        cameras: Vec<String>,
        options: RenderOptions,
    ) -> Result<
        mpsc::Receiver<Result<Vec<CameraFrame>, CameraError>>,
        CameraError,
    > {
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .as_ref()
            .ok_or_else(|| {
                CameraError::Worker("camera worker is not running".to_owned())
            })?
            .send(RenderRequest {
                snapshot,
                cameras,
                options,
                reply,
            })
            .map_err(|_| {
                CameraError::Worker("camera worker is not running".to_owned())
            })?;
        Ok(rx)
    }

    /// Render the requested cameras and wait for the result.
    pub fn render_snapshot(
        &self,
        snapshot: MujocoSnapshot,
        cameras: &[&str],
        options: RenderOptions,
    ) -> Result<Vec<CameraFrame>, CameraError> {
        let rx = self.submit(
            snapshot,
            cameras.iter().map(|name| (*name).to_owned()).collect(),
            options,
        )?;
        rx.recv().map_err(|_| {
            CameraError::Worker(
                "camera worker stopped before replying".to_owned(),
            )
        })?
    }
}

impl Drop for CameraWorker {
    fn drop(&mut self) {
        // Disconnect the queue before joining; otherwise the worker blocks in
        // `recv()` while we wait for it.
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Pixel-space bounding rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelRect {
    /// Minimum x pixel (inclusive).
    pub min_x: f64,
    /// Minimum y pixel (inclusive, top-down).
    pub min_y: f64,
    /// Maximum x pixel (inclusive).
    pub max_x: f64,
    /// Maximum y pixel (inclusive).
    pub max_y: f64,
}

impl PixelRect {
    /// Clamp to image bounds and return integer inclusive bounds.
    pub fn clamp(
        &self,
        width: usize,
        height: usize,
    ) -> (usize, usize, usize, usize) {
        let min_x = self.min_x.floor().max(0.0) as usize;
        let min_y = self.min_y.floor().max(0.0) as usize;
        let max_x = (self.max_x.ceil() as usize).min(width.saturating_sub(1));
        let max_y = (self.max_y.ceil() as usize).min(height.saturating_sub(1));
        (min_x, min_y, max_x, max_y)
    }
}

/// Project a world point through a fixed camera into top-down pixel
/// coordinates. Returns `(u, v, forward_depth_m)` when in front of the camera.
pub fn project_point(
    snapshot: &MujocoSnapshot,
    camera_id: usize,
    width: usize,
    height: usize,
    point: [f64; 3],
) -> Option<(f64, f64, f64)> {
    let model = snapshot.model();
    let data = snapshot.data();
    let camera_pos = data.camera_position(model, camera_id)?;
    let rotation = data.camera_rotation(model, camera_id)?;
    let fovy_deg = model.camera_fovy_deg(camera_id)?;
    // MuJoCo camera frame: +X right, +Y up, looks along -Z.
    let right = [rotation[0][0], rotation[1][0], rotation[2][0]];
    let up = [rotation[0][1], rotation[1][1], rotation[2][1]];
    let forward = [-rotation[0][2], -rotation[1][2], -rotation[2][2]];
    let delta = [
        point[0] - camera_pos[0],
        point[1] - camera_pos[1],
        point[2] - camera_pos[2],
    ];
    let depth = dot3(delta, forward);
    if !depth.is_finite() || depth <= 1.0e-6 {
        return None;
    }
    let x = dot3(delta, right);
    let y = dot3(delta, up);
    let v_tan = (0.5 * fovy_deg * std::f64::consts::PI / 180.0).tan();
    let h_tan = v_tan * width as f64 / height as f64;
    let u = (0.5 + 0.5 * (x / (depth * h_tan))) * width as f64;
    let v = (0.5 - 0.5 * (y / (depth * v_tan))) * height as f64;
    Some((u, v, depth))
}

/// Project the eight corners of the cube and return the bounding box of the
/// corners in front of the camera, plus how many corners are inside the frame.
pub fn cube_projection_bbox(
    snapshot: &MujocoSnapshot,
    camera_id: usize,
    width: usize,
    height: usize,
) -> Option<(PixelRect, usize)> {
    let model = snapshot.model();
    let data = snapshot.data();
    let core = model.find_body("core")?;
    let center = data.body_position(model, core)?;
    let rotation = data.body_rotation(model, core)?;
    let half = official_cube::EDGE_M * 0.5;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut visible = 0usize;
    for sx in [-half, half] {
        for sy in [-half, half] {
            for sz in [-half, half] {
                let local = [sx, sy, sz];
                let world = [
                    center[0]
                        + rotation[0][0] * local[0]
                        + rotation[0][1] * local[1]
                        + rotation[0][2] * local[2],
                    center[1]
                        + rotation[1][0] * local[0]
                        + rotation[1][1] * local[1]
                        + rotation[1][2] * local[2],
                    center[2]
                        + rotation[2][0] * local[0]
                        + rotation[2][1] * local[1]
                        + rotation[2][2] * local[2],
                ];
                if let Some((u, v, _)) =
                    project_point(snapshot, camera_id, width, height, world)
                {
                    min_x = min_x.min(u);
                    min_y = min_y.min(v);
                    max_x = max_x.max(u);
                    max_y = max_y.max(v);
                    if u >= 0.0
                        && v >= 0.0
                        && u < width as f64
                        && v < height as f64
                    {
                        visible += 1;
                    }
                }
            }
        }
    }
    if !min_x.is_finite() {
        return None;
    }
    Some((
        PixelRect {
            min_x,
            min_y,
            max_x,
            max_y,
        },
        visible,
    ))
}

/// Default debug viewer camera looking at the table and robot.
pub fn default_viewer_camera() -> FreeCamera {
    FreeCamera::default()
}

/// Capture resolution used by the stereo eye renderer.
pub const CAPTURE_WIDTH: usize = robot_spec::CAPTURE_WIDTH;
/// Capture height used by the stereo eye renderer.
pub const CAPTURE_HEIGHT: usize = robot_spec::CAPTURE_HEIGHT;

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}
