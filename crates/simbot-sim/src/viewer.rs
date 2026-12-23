//! Optional desktop debug viewer for simbot, modeled after microduck-rust-rl.
//!
//! This viewer is a developer aid only. It is not part of the robot model,
//! is never used by the perception or capture path, and reads copied
//! [`MujocoSnapshot`] values through a non-blocking latest-wins slot so a slow
//! or stalled desktop cannot block the simulation/control thread.
//!
//! The window uses winit/glutin with an egui control panel and MuJoCo's own
//! scene renderer and free-camera controls.

mod touch;
mod ui;

use std::{
    collections::VecDeque,
    num::NonZero,
    sync::{
        Arc, Mutex, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use egui_glow::glow;
use glutin::{
    config::{ConfigTemplateBuilder, GlConfig},
    context::{
        NotCurrentGlContext, PossiblyCurrentContext, PossiblyCurrentGlContext,
    },
    display::GetGlDisplay,
    surface::{
        GlSurface, Surface, SurfaceAttributesBuilder, SwapInterval,
        WindowSurface,
    },
};
use glutin_winit::{ApiPreference, DisplayBuilder, GlWindow};
use raw_window_handle::HasWindowHandle;
use thiserror::Error;
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalPosition},
    event::{
        ElementState, Modifiers, MouseButton, MouseScrollDelta, Touch,
        WindowEvent,
    },
    event_loop::{ActiveEventLoop, EventLoop},
    platform::pump_events::{EventLoopExtPumpEvents, PumpStatus},
    window::{Window, WindowId},
};

use touch::{TouchDelta, TouchTracker};
use ui::ViewerUi;

use crate::{
    camera::{MAX_RENDER_GEOMS, RgbImage, flip_vertical},
    ffi::{
        self, CameraAction, FreeCamera, FreeCameraController, MujocoModel,
        MujocoSnapshot, RenderContext, RenderScene, create_glutin_context,
        create_glutin_window_surface,
    },
    robot_spec,
};

// Touch pinch keeps its natural direction; mouse-wheel direction is requested
// to match the reference microduck-rust-rl viewer.
const SCROLL_ZOOM: f64 = 0.02;
const SCROLL_PIXEL_SCALE: f64 = 0.1;
const TOUCH_ZOOM_GAIN: f64 = 0.8;
const MAX_PENDING_FRICTION_EDITS: usize = 64;
const EYE_VIEW_WIDTH: usize = 320;
const EYE_VIEW_HEIGHT: usize = 240;

/// Shared pause/step/stop and friction-edit control for the viewer and the
/// simulation thread.
#[derive(Debug, Default)]
pub struct ViewerControl {
    paused: AtomicBool,
    step_requested: AtomicBool,
    stopping: AtomicBool,
    failed: AtomicBool,
    friction_edits: Mutex<VecDeque<(usize, [f64; 3])>>,
}

impl ViewerControl {
    /// Create shared viewer control state.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// True when the user paused the simulation.
    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// Consume a pending single-step request.
    pub fn take_step_request(&self) -> bool {
        self.step_requested.swap(false, Ordering::Relaxed)
    }

    /// Publish the viewer's pause and single-step state to the simulation.
    pub fn publish_viewer_state(&self, paused: bool, step_requested: bool) {
        self.paused.store(paused, Ordering::Relaxed);
        if paused && step_requested {
            self.step_requested.store(true, Ordering::Relaxed);
        } else if !paused {
            self.step_requested.store(false, Ordering::Relaxed);
        }
    }

    /// Ask the simulation thread to stop.
    pub fn stop(&self) {
        self.stopping.store(true, Ordering::Relaxed);
    }

    /// True when the simulation should stop.
    pub fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Relaxed)
    }

    /// Mark the simulation as failed and request a stop.
    pub fn fail(&self) {
        self.failed.store(true, Ordering::Relaxed);
        self.stop();
    }

    /// True after a failed simulation or renderer.
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    /// Queue a geom-friction edit for the simulation thread to apply.
    pub fn queue_friction(&self, geom: usize, friction: [f64; 3]) {
        if let Ok(mut edits) = self.friction_edits.lock() {
            if edits.len() >= MAX_PENDING_FRICTION_EDITS {
                edits.pop_front();
            }
            edits.push_back((geom, friction));
        }
    }

    /// Drain pending geom-friction edits in arrival order.
    pub fn take_friction_edits(&self) -> Vec<(usize, [f64; 3])> {
        self.friction_edits
            .lock()
            .map(|mut edits| edits.drain(..).collect())
            .unwrap_or_default()
    }
}

/// Viewer setup or rendering failure.
#[derive(Debug, Error)]
pub enum ViewerError {
    /// The desktop/OpenGL context could not be created.
    #[error("viewer setup failed: {0}")]
    Setup(String),
    /// Rendering or buffer swap failed.
    #[error("viewer render failed: {0}")]
    Render(String),
}

/// Latest-wins snapshot slot that never blocks the simulation publisher.
#[derive(Clone, Default)]
pub struct SnapshotSlot {
    slot: Arc<Mutex<Option<MujocoSnapshot>>>,
}

impl std::fmt::Debug for SnapshotSlot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SnapshotSlot")
            .field("pending", &!self.is_empty())
            .finish()
    }
}

impl SnapshotSlot {
    /// Create an empty slot.
    pub fn new() -> Self {
        Self::default()
    }

    /// Publish a copied snapshot without waiting for the viewer.
    ///
    /// Returns `false` if another thread currently holds the slot lock; the
    /// snapshot is then dropped and the caller continues immediately.
    pub fn publish_try(&self, snapshot: MujocoSnapshot) -> bool {
        match self.slot.try_lock() {
            Ok(mut guard) => {
                *guard = Some(snapshot);
                true
            }
            Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => false,
        }
    }

    /// Take the latest published snapshot, if any.
    pub fn take(&self) -> Option<MujocoSnapshot> {
        self.slot.lock().ok()?.take()
    }

    /// True when no unpublished snapshot is waiting.
    pub fn is_empty(&self) -> bool {
        self.slot
            .lock()
            .map(|guard| guard.is_none())
            .unwrap_or(true)
    }
}

fn touch_zoom_reldy(zoom_log: f64) -> f64 {
    // A fast pinch can produce a large per-frame ratio. Clamping keeps the
    // camera from jumping through the model.
    TOUCH_ZOOM_GAIN * zoom_log.clamp(-1.0, 1.0)
}

fn scroll_zoom_reldy(scroll: f64) -> f64 {
    SCROLL_ZOOM * scroll
}

/// Convert pointer/finger movement into MuJoCo's orbit/pan deltas.
fn pointer_camera_delta(dx: f64, dy: f64, viewport_height: f64) -> (f64, f64) {
    (dx / viewport_height, dy / viewport_height)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct MouseButtons {
    left: bool,
    right: bool,
    middle: bool,
}

impl MouseButtons {
    /// MuJoCo's own viewer gives the right button pan priority over the left
    /// button's orbit, and treats a middle drag as zoom.
    fn camera_action(self, shift: bool) -> Option<CameraAction> {
        if self.right {
            Some(if shift {
                CameraAction::MoveHorizontal
            } else {
                CameraAction::MoveVertical
            })
        } else if self.left {
            Some(if shift {
                CameraAction::RotateHorizontal
            } else {
                CameraAction::RotateVertical
            })
        } else if self.middle {
            Some(CameraAction::Zoom)
        } else {
            None
        }
    }
}

#[derive(Default)]
struct InputState {
    cursor: Option<(f64, f64)>,
    last_camera_cursor: Option<(f64, f64)>,
    buttons: MouseButtons,
    modifiers: Modifiers,
    scroll: f64,
    touch_tracker: TouchTracker,
    touch_delta: TouchDelta,
}

impl InputState {
    fn touch(&mut self, touch: &Touch, scene_rect: egui::Rect, scale: f64) {
        let logical = egui::pos2(
            (touch.location.x / scale) as f32,
            (touch.location.y / scale) as f32,
        );
        let inside = scene_rect.contains(logical);

        // Ignore touches that begin on the controls. Once a scene touch is
        // active, keep tracking it even if it crosses into the panel so the
        // release/cancel event cannot be lost.
        if touch.phase == winit::event::TouchPhase::Started && !inside {
            return;
        }
        if touch.phase != winit::event::TouchPhase::Started
            && !self.touch_tracker.is_active(touch.device_id, touch.id)
        {
            return;
        }

        let delta = self.touch_tracker.handle(touch);
        self.touch_delta.zoom_log += delta.zoom_log;
        self.touch_delta.orbit.0 += delta.orbit.0;
        self.touch_delta.orbit.1 += delta.orbit.1;
    }

    fn apply_camera(
        &mut self,
        model: &MujocoModel,
        camera: &mut FreeCameraController,
        scene_rect: egui::Rect,
        scale: f64,
        pointer_over_ui: bool,
        viewport_height: f64,
    ) {
        let cursor_in_scene = self.cursor.is_some_and(|(x, y)| {
            scene_rect
                .contains(egui::pos2((x / scale) as f32, (y / scale) as f32))
        });
        let active = cursor_in_scene && !pointer_over_ui;

        if active {
            if let (Some((x, y)), Some((last_x, last_y))) =
                (self.cursor, self.last_camera_cursor)
                && let Some(action) = self
                    .buttons
                    .camera_action(self.modifiers.state().shift_key())
            {
                let (dx, dy) = pointer_camera_delta(
                    x - last_x,
                    y - last_y,
                    viewport_height,
                );
                if dx != 0.0 || dy != 0.0 {
                    camera.move_by(model, action, dx, dy);
                }
            }
            self.last_camera_cursor = self.cursor;
        } else {
            self.last_camera_cursor = None;
        }

        let scroll = std::mem::take(&mut self.scroll);
        if active && scroll != 0.0 {
            camera.move_by(
                model,
                CameraAction::Zoom,
                0.0,
                scroll_zoom_reldy(scroll),
            );
        }

        let touch = std::mem::take(&mut self.touch_delta);
        // The tracker only starts gestures inside the scene, so it is safe to
        // apply the accumulated gesture even if the pointer is now over UI.
        if touch.zoom_log != 0.0 {
            camera.move_by(
                model,
                CameraAction::Zoom,
                0.0,
                touch_zoom_reldy(touch.zoom_log),
            );
        }
        if touch.orbit != (0.0, 0.0) {
            let (dx, dy) = pointer_camera_delta(
                touch.orbit.0,
                touch.orbit.1,
                viewport_height,
            );
            camera.move_by(model, CameraAction::RotateVertical, dx, dy);
        }
    }

    fn clear(&mut self) {
        self.cursor = None;
        self.last_camera_cursor = None;
        self.buttons = MouseButtons::default();
        self.modifiers = Modifiers::default();
        self.scroll = 0.0;
        self.touch_tracker.clear();
        self.touch_delta = TouchDelta::default();
    }

    fn add_scroll(&mut self, delta: MouseScrollDelta) {
        self.scroll += match delta {
            MouseScrollDelta::LineDelta(_, y) => y as f64,
            MouseScrollDelta::PixelDelta(PhysicalPosition { y, .. }) => {
                y * SCROLL_PIXEL_SCALE
            }
        };
    }
}

#[derive(Default)]
struct EventPump {
    queue: VecDeque<WindowEvent>,
    closed: bool,
}

impl ApplicationHandler for EventPump {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if matches!(event, WindowEvent::CloseRequested | WindowEvent::Destroyed)
        {
            self.closed = true;
        }
        self.queue.push_back(event);
    }
}

/// Minimal winit/glutin/egui debug window around MuJoCo's scene renderer.
pub struct Viewer {
    gl_context: PossiblyCurrentContext,
    gl_surface: Surface<WindowSurface>,
    gl: Arc<glow::Context>,
    context: Option<RenderContext>,
    scene: Option<RenderScene>,
    eye_scene: Option<RenderScene>,
    eye_cameras: [usize; 2],
    eye_frames: [Option<RgbImage>; 2],
    pump: EventPump,
    closed: bool,
    camera: FreeCameraController,
    input: InputState,
    ui: ViewerUi,
    paused: bool,
    step_requested: bool,
    control: Arc<ViewerControl>,
    latest: Option<MujocoSnapshot>,
    // Keep the native window after the GL context and surface so those are
    // released first, and the event loop after the window.
    window: Window,
    event_loop: EventLoop<()>,
}

impl Viewer {
    /// Open a debug window and render the supplied initial snapshot.
    pub fn open(
        initial: MujocoSnapshot,
        width: u32,
        height: u32,
        control: Arc<ViewerControl>,
    ) -> Result<Self, ViewerError> {
        let event_loop = EventLoop::new().map_err(|error| {
            ViewerError::Setup(format!("creating event loop: {error}"))
        })?;
        let attributes = Window::default_attributes()
            .with_title("simbot")
            .with_inner_size(LogicalSize::new(
                f64::from(width),
                f64::from(height),
            ));
        let template = ConfigTemplateBuilder::new()
            .with_alpha_size(0)
            .with_depth_size(24)
            .with_stencil_size(8);
        let (window, gl_config) = DisplayBuilder::new()
            .with_preference(ApiPreference::PreferEgl)
            .with_window_attributes(Some(attributes))
            .build(&event_loop, template, |configs| {
                configs
                    .max_by_key(|config| config.num_samples())
                    .expect("display produced no OpenGL configs")
            })
            .map_err(|error| {
                ViewerError::Setup(format!("creating display: {error}"))
            })?;
        let window = window.ok_or_else(|| {
            ViewerError::Setup("display produced no window".to_owned())
        })?;
        let raw_window_handle = Some(
            window
                .window_handle()
                .map_err(|error| {
                    ViewerError::Setup(format!("window handle: {error}"))
                })?
                .as_raw(),
        );
        let gl_display = gl_config.display();
        let not_current =
            create_glutin_context(&gl_display, &gl_config, raw_window_handle)
                .map_err(ViewerError::Setup)?;
        let surface_attributes = window
            .build_surface_attributes(
                SurfaceAttributesBuilder::<WindowSurface>::new(),
            )
            .map_err(|error| {
                ViewerError::Setup(format!(
                    "building surface attributes: {error}"
                ))
            })?;
        let gl_surface = create_glutin_window_surface(
            &gl_display,
            &gl_config,
            surface_attributes,
        )
        .map_err(ViewerError::Setup)?;
        let gl_context =
            not_current.make_current(&gl_surface).map_err(|error| {
                ViewerError::Setup(format!(
                    "making OpenGL context current: {error}"
                ))
            })?;
        gl_surface
            .set_swap_interval(
                &gl_context,
                SwapInterval::Wait(
                    NonZero::new(1).expect("non-zero swap interval"),
                ),
            )
            .map_err(|error| {
                ViewerError::Setup(format!("enabling vsync: {error}"))
            })?;

        let gl = ffi::create_glow_context(&gl_display);
        let model = initial.model_arc();
        let eye_cameras = [
            model
                .find_camera(robot_spec::CAPTURE_CAMERAS[0])
                .ok_or_else(|| {
                    ViewerError::Setup(format!(
                        "robot scene is missing camera `{}`",
                        robot_spec::CAPTURE_CAMERAS[0]
                    ))
                })?,
            model
                .find_camera(robot_spec::CAPTURE_CAMERAS[1])
                .ok_or_else(|| {
                    ViewerError::Setup(format!(
                        "robot scene is missing camera `{}`",
                        robot_spec::CAPTURE_CAMERAS[1]
                    ))
                })?,
        ];
        let mut context =
            RenderContext::new(&model).map_err(ViewerError::Setup)?;
        context
            .resize_offscreen(EYE_VIEW_WIDTH, EYE_VIEW_HEIGHT)
            .map_err(|error| {
                ViewerError::Setup(format!(
                    "resizing eye camera offscreen buffer: {error}"
                ))
            })?;
        context.select_window();
        let scene = RenderScene::new(&model, MAX_RENDER_GEOMS);
        let eye_scene = RenderScene::new(&model, MAX_RENDER_GEOMS);
        let ui = ViewerUi::new(&model, &window, &gl)?;
        let camera = FreeCameraController::new(&model);

        Ok(Self {
            gl_context,
            gl_surface,
            gl,
            context: Some(context),
            scene: Some(scene),
            eye_scene: Some(eye_scene),
            eye_cameras,
            eye_frames: [None, None],
            pump: EventPump::default(),
            closed: false,
            camera,
            input: InputState::default(),
            ui,
            paused: false,
            step_requested: false,
            control,
            latest: Some(initial),
            window,
            event_loop,
        })
    }

    /// True after the user closed the window.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Access the debug camera.
    pub fn camera(&self) -> FreeCamera {
        self.camera.get()
    }

    /// Replace the debug camera.
    pub fn set_camera(&mut self, camera: FreeCamera) {
        self.camera.set(camera);
    }

    /// Pump pending window events without blocking. Returns `false` after the
    /// window closes.
    pub fn poll(&mut self) -> bool {
        let status = self
            .event_loop
            .pump_app_events(Some(Duration::ZERO), &mut self.pump);
        if matches!(status, PumpStatus::Exit(_)) {
            self.closed = true;
        }
        while let Some(event) = self.pump.queue.pop_front() {
            self.handle_event(event);
        }
        if self.pump.closed {
            self.closed = true;
        }
        !self.closed
    }

    fn handle_event(&mut self, event: WindowEvent) {
        self.ui.handle_event(&self.window, &event);

        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                self.closed = true;
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.window
                    .resize_surface(&self.gl_surface, &self.gl_context);
            }
            WindowEvent::Focused(false) => self.input.clear(),
            WindowEvent::CursorLeft { .. } => {
                self.input.cursor = None;
                self.input.last_camera_cursor = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input.cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let value = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.input.buttons.left = value,
                    MouseButton::Right => self.input.buttons.right = value,
                    MouseButton::Middle => self.input.buttons.middle = value,
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.add_scroll(delta);
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.input.modifiers = modifiers;
            }
            WindowEvent::Touch(touch) => {
                let scale = self.window.scale_factor();
                self.input.touch(&touch, self.ui.scene_rect(), scale);
            }
            _ => {}
        }
    }

    /// Render one owned snapshot with the interactive camera and egui panel.
    pub fn render(
        &mut self,
        snapshot: &mut MujocoSnapshot,
    ) -> Result<(), ViewerError> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        self.gl_context
            .make_current(&self.gl_surface)
            .map_err(|error| {
                ViewerError::Render(format!(
                    "making OpenGL context current: {error}"
                ))
            })?;

        let mut eye_error = None;
        match self.render_eye_frames(snapshot) {
            Ok(frames) => self.eye_frames = frames,
            Err(error) => eye_error = Some(error.to_string()),
        }

        self.ui.run(
            &self.window,
            &mut self.paused,
            &mut self.step_requested,
            &self.control,
            &self.eye_frames,
            eye_error.as_deref(),
        );
        let step_requested =
            self.paused && std::mem::take(&mut self.step_requested);
        self.control
            .publish_viewer_state(self.paused, step_requested);

        let scale = self.window.scale_factor();
        let scene_rect = self.ui.scene_rect();
        let left = (scene_rect.left().max(0.0) * scale as f32)
            .round()
            .min((size.width.saturating_sub(1)) as f32)
            as i32;
        let width = (size.width as i32 - left).max(1);
        let viewport = [left, 0, width, size.height as i32];

        let model = snapshot.model_arc();
        let data = snapshot.data_mut();
        self.input.apply_camera(
            &model,
            &mut self.camera,
            scene_rect,
            scale,
            self.ui.is_pointer_over_ui(),
            f64::from(size.height),
        );

        ffi::prepare_gl_for_mujoco(&self.gl);

        self.context
            .as_mut()
            .ok_or_else(|| {
                ViewerError::Render("render context was released".to_owned())
            })?
            .select_window();
        let scene = self.scene.as_mut().ok_or_else(|| {
            ViewerError::Render("render scene was released".to_owned())
        })?;
        scene.update_free_camera_controller(&model, data, &mut self.camera);
        let context = self.context.as_mut().ok_or_else(|| {
            ViewerError::Render("render context was released".to_owned())
        })?;
        context.render(viewport, scene);
        self.ui.paint();
        self.gl_surface
            .swap_buffers(&self.gl_context)
            .map_err(|error| {
                ViewerError::Render(format!("swapping buffers: {error}"))
            })?;
        Ok(())
    }

    /// Render both eye-camera views offscreen into the window context's
    /// reusable framebuffer, then restore the window framebuffer.
    fn render_eye_frames(
        &mut self,
        snapshot: &mut MujocoSnapshot,
    ) -> Result<[Option<RgbImage>; 2], ViewerError> {
        let model = snapshot.model_arc();
        let data = snapshot.data_mut();
        let context = self.context.as_mut().ok_or_else(|| {
            ViewerError::Render("render context was released".to_owned())
        })?;
        context.select_offscreen();
        ffi::prepare_gl_for_mujoco(&self.gl);

        let viewport = [0, 0, EYE_VIEW_WIDTH as i32, EYE_VIEW_HEIGHT as i32];
        let result = (|| -> Result<[Option<RgbImage>; 2], ViewerError> {
            let scene = self.eye_scene.as_mut().ok_or_else(|| {
                ViewerError::Render("eye render scene was released".to_owned())
            })?;
            let mut frames = [None, None];
            for (index, camera_id) in
                self.eye_cameras.iter().copied().enumerate()
            {
                let camera_name = robot_spec::CAPTURE_CAMERAS[index];
                scene.reset_default_option();
                scene.update_fixed_camera(&model, data, camera_id).map_err(
                    |error| {
                        ViewerError::Render(format!(
                            "updating camera `{camera_name}`: {error}"
                        ))
                    },
                )?;
                context.render(viewport, scene);
                let mut pixels =
                    context.read_pixels(viewport).map_err(|error| {
                        ViewerError::Render(format!(
                            "reading camera `{camera_name}`: {error}"
                        ))
                    })?;
                flip_vertical(&mut pixels, EYE_VIEW_WIDTH, EYE_VIEW_HEIGHT);
                frames[index] = Some(
                    RgbImage::new(
                        EYE_VIEW_WIDTH as u32,
                        EYE_VIEW_HEIGHT as u32,
                        pixels,
                    )
                    .map_err(|error| {
                        ViewerError::Render(format!(
                            "validating camera `{camera_name}` frame: {error}"
                        ))
                    })?,
                );
            }
            Ok(frames)
        })();

        context.select_window();
        result
    }

    /// Render the newest snapshot waiting in `slot`, or redraw the current
    /// one so the UI and camera stay interactive while paused.
    pub fn render_latest(
        &mut self,
        slot: &SnapshotSlot,
    ) -> Result<bool, ViewerError> {
        let updated = if let Some(snapshot) = slot.take() {
            self.latest = Some(snapshot);
            true
        } else {
            false
        };
        let Some(mut snapshot) = self.latest.take() else {
            return Ok(false);
        };
        let result = self.render(&mut snapshot);
        self.latest = Some(snapshot);
        result?;
        Ok(updated)
    }
}

impl Drop for Viewer {
    fn drop(&mut self) {
        let _ = self.gl_context.make_current(&self.gl_surface);
        // Release MuJoCo and egui GL resources while the context is current.
        self.ui.destroy();
        self.scene.take();
        self.context.take();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::{Path, PathBuf},
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::World;

    fn robot_scene() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/robots/simbot/scene.xml")
    }

    #[test]
    fn snapshot_slot_publish_try_never_waits_for_a_stalled_consumer() {
        let world =
            World::load_scene(robot_scene(), 1).expect("load robot scene");
        let slot = SnapshotSlot::new();
        let held_slot = slot.clone();
        let (locked_tx, locked_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let holder = thread::spawn(move || {
            let _guard = held_slot.slot.lock().expect("slot lock");
            locked_tx.send(()).expect("locked signal");
            release_rx.recv().expect("release signal");
        });
        locked_rx.recv().expect("consumer holds lock");

        let snapshot = world.render_snapshot().expect("snapshot");
        let start = Instant::now();
        let published = slot.publish_try(snapshot);
        let elapsed = start.elapsed();
        assert!(!published);
        assert!(
            elapsed < Duration::from_millis(100),
            "publish_try blocked for {elapsed:?}"
        );

        release_tx.send(()).expect("release consumer");
        holder.join().expect("consumer joined");

        let snapshot = world.render_snapshot().expect("snapshot");
        assert!(slot.publish_try(snapshot));
        assert!(!slot.is_empty());
        assert!(slot.take().is_some());
        assert!(slot.is_empty());
        assert!(slot.take().is_none());
    }

    #[test]
    fn viewer_friction_edits_stay_off_the_visual_model() {
        let mut world =
            World::load_scene(robot_scene(), 1).expect("load robot scene");
        let render_model = Arc::new(world.model().copy().expect("copy model"));
        let snapshot = world
            .render_snapshot_with_model(Arc::clone(&render_model))
            .expect("snapshot");
        let geom = world.model().find_geom("table_mat").expect("table_mat");
        let original =
            world.model().geom_friction(geom).expect("geom friction");
        let changed = [1.25, 0.02, 0.002];
        assert!(world.set_geom_friction(geom, changed));
        assert_eq!(world.model().geom_friction(geom), Some(changed));
        assert_eq!(
            snapshot.model().geom_friction(geom),
            Some(original),
            "render model must not be mutated by physics friction edits"
        );
    }

    #[test]
    fn maps_left_drag_to_orbit() {
        let buttons = MouseButtons {
            left: true,
            ..MouseButtons::default()
        };

        assert_eq!(
            buttons.camera_action(false),
            Some(CameraAction::RotateVertical)
        );
        assert_eq!(
            buttons.camera_action(true),
            Some(CameraAction::RotateHorizontal)
        );
    }

    #[test]
    fn maps_right_drag_to_pan() {
        let buttons = MouseButtons {
            right: true,
            ..MouseButtons::default()
        };

        assert_eq!(
            buttons.camera_action(false),
            Some(CameraAction::MoveVertical)
        );
        assert_eq!(
            buttons.camera_action(true),
            Some(CameraAction::MoveHorizontal)
        );
    }

    #[test]
    fn maps_middle_drag_to_zoom() {
        let buttons = MouseButtons {
            middle: true,
            ..MouseButtons::default()
        };

        assert_eq!(buttons.camera_action(false), Some(CameraAction::Zoom));
    }

    #[test]
    fn right_drag_wins_when_buttons_overlap() {
        let buttons = MouseButtons {
            left: true,
            right: true,
            middle: true,
        };

        assert_eq!(
            buttons.camera_action(false),
            Some(CameraAction::MoveVertical)
        );
    }

    #[test]
    fn no_buttons_means_no_camera_motion() {
        assert_eq!(MouseButtons::default().camera_action(false), None);
    }

    #[test]
    fn scroll_accumulates_and_is_consumed() {
        let mut input = InputState::default();
        input.add_scroll(MouseScrollDelta::LineDelta(0.0, 1.0));
        input.add_scroll(MouseScrollDelta::LineDelta(0.0, -0.25));

        assert_eq!(std::mem::take(&mut input.scroll), 0.75);
        assert_eq!(input.scroll, 0.0);
    }

    #[test]
    fn mouse_wheel_zoom_uses_the_reversed_direction() {
        assert!(scroll_zoom_reldy(1.0) > 0.0);
        assert!(scroll_zoom_reldy(-1.0) < 0.0);
    }

    #[test]
    fn spreading_fingers_requests_zoom_in() {
        let zoom_log = 2.0_f64.ln();
        assert!(touch_zoom_reldy(zoom_log) > 0.0);
    }

    #[test]
    fn pinching_fingers_requests_zoom_out() {
        let zoom_log = 0.5_f64.ln();
        assert!(touch_zoom_reldy(zoom_log) < 0.0);
    }

    #[test]
    fn pointer_drag_maps_to_camera_delta() {
        assert_eq!(pointer_camera_delta(10.0, 0.0, 100.0), (0.1, 0.0));
        assert_eq!(pointer_camera_delta(0.0, 10.0, 100.0), (0.0, 0.1));
    }

    #[test]
    fn viewer_publishes_pause_and_one_step_at_a_time() {
        let control = ViewerControl::new();

        control.publish_viewer_state(true, false);
        assert!(control.paused());
        assert!(!control.take_step_request());

        control.publish_viewer_state(true, true);
        assert!(control.take_step_request());
        assert!(!control.take_step_request());

        control.publish_viewer_state(false, true);
        assert!(!control.paused());
        assert!(!control.take_step_request());
    }

    #[test]
    fn viewer_queues_friction_edits_for_the_simulator() {
        let control = ViewerControl::new();
        control.queue_friction(7, [1.0, 0.01, 0.001]);
        control.queue_friction(9, [0.5, 0.02, 0.002]);
        assert_eq!(
            control.take_friction_edits(),
            vec![(7, [1.0, 0.01, 0.001]), (9, [0.5, 0.02, 0.002])]
        );
        assert!(control.take_friction_edits().is_empty());
    }

    #[test]
    fn viewer_friction_handoff_stays_bounded() {
        let control = ViewerControl::new();
        for geom in 0..(MAX_PENDING_FRICTION_EDITS + 5) {
            control.queue_friction(geom, [1.0, 0.02, 0.002]);
        }
        let edits = control.take_friction_edits();
        assert_eq!(edits.len(), MAX_PENDING_FRICTION_EDITS);
        assert_eq!(edits.first().map(|edit| edit.0), Some(5));
        assert_eq!(
            edits.last().map(|edit| edit.0),
            Some(MAX_PENDING_FRICTION_EDITS + 4)
        );
    }

    #[test]
    fn a_failed_simulation_stops_the_viewer() {
        let control = ViewerControl::new();
        assert!(!control.failed());
        assert!(!control.stopping());

        control.fail();
        assert!(control.failed());
        assert!(control.stopping());
    }

    #[test]
    fn free_camera_controller_moves_with_mujoco_camera_actions() {
        let world =
            World::load_scene(robot_scene(), 1).expect("load robot scene");
        let mut camera = FreeCameraController::new(world.model());
        let before = camera.get();
        camera.move_by(world.model(), CameraAction::Zoom, 0.0, 0.2);
        let after = camera.get();
        assert!(
            (after.distance - before.distance).abs() > 1.0e-6,
            "zoom did not change camera distance: {before:?} -> {after:?}"
        );
        let azimuth_delta = (after.azimuth - before.azimuth).rem_euclid(360.0);
        assert!(
            azimuth_delta < 1.0e-9 || (360.0 - azimuth_delta).abs() < 1.0e-9
        );
    }

    #[test]
    fn default_free_camera_matches_the_robot_scene_view() {
        let world =
            World::load_scene(robot_scene(), 1).expect("load robot scene");
        let camera = FreeCameraController::new(world.model()).get();
        let expected = FreeCamera::default();

        assert!((camera.lookat[0] - expected.lookat[0]).abs() < 1.0e-9);
        assert!((camera.lookat[1] - expected.lookat[1]).abs() < 1.0e-9);
        assert!((camera.lookat[2] - expected.lookat[2]).abs() < 1.0e-9);
        assert!((camera.distance - expected.distance).abs() < 1.0e-9);
        assert!((camera.azimuth - expected.azimuth).abs() < 1.0e-9);
        assert!((camera.elevation - expected.elevation).abs() < 1.0e-9);
    }
}
