//! Optional desktop debug viewer for simbot.
//!
//! This viewer is a developer aid only. It is not part of the robot model,
//! is never used by the perception or capture path, and reads only copied
//! [`MujocoSnapshot`] values through a non-blocking latest-wins slot so a slow
//! or stalled desktop cannot block the simulation/control thread.

use std::{
    collections::VecDeque,
    num::NonZero,
    sync::{Arc, Mutex, TryLockError},
    time::Duration,
};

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
    dpi::LogicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    platform::pump_events::{EventLoopExtPumpEvents, PumpStatus},
    window::{Window, WindowId},
};

use crate::{
    camera::MAX_RENDER_GEOMS,
    ffi::{
        FreeCamera, MujocoSnapshot, RenderContext, RenderScene,
        create_glutin_context, create_glutin_window_surface,
    },
};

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

/// Minimal winit/glutin debug window around MuJoCo's scene renderer.
pub struct Viewer {
    gl_context: PossiblyCurrentContext,
    gl_surface: Surface<WindowSurface>,
    context: Option<RenderContext>,
    scene: Option<RenderScene>,
    pump: EventPump,
    closed: bool,
    camera: FreeCamera,
    cursor: Option<(f64, f64)>,
    left_down: bool,
    right_down: bool,
    // Window and event loop are declared after GL resources and are released
    // after them.
    window: Window,
    event_loop: EventLoop<()>,
}

impl Viewer {
    /// Open a debug window using `initial` only to create the GL context.
    pub fn open(
        initial: &MujocoSnapshot,
        width: u32,
        height: u32,
    ) -> Result<Self, ViewerError> {
        let event_loop = EventLoop::new().map_err(|error| {
            ViewerError::Setup(format!("creating event loop: {error}"))
        })?;
        let attributes = Window::default_attributes()
            .with_title("simbot debug viewer")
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

        let model = initial.model_arc();
        let context = RenderContext::new(&model).map_err(ViewerError::Setup)?;
        let scene = RenderScene::new(&model, MAX_RENDER_GEOMS);

        Ok(Self {
            gl_context,
            gl_surface,
            context: Some(context),
            scene: Some(scene),
            pump: EventPump::default(),
            closed: false,
            camera: FreeCamera::default(),
            cursor: None,
            left_down: false,
            right_down: false,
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
        self.camera
    }

    /// Replace the debug camera.
    pub fn set_camera(&mut self, camera: FreeCamera) {
        self.camera = camera;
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
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                self.closed = true;
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.window
                    .resize_surface(&self.gl_surface, &self.gl_context);
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((last_x, last_y)) = self.cursor {
                    let dx = position.x - last_x;
                    let dy = position.y - last_y;
                    if self.left_down {
                        self.camera.azimuth -= dx * 0.35;
                        self.camera.elevation = (self.camera.elevation
                            + dy * 0.35)
                            .clamp(-89.0, 89.0);
                    } else if self.right_down {
                        let scale = self.camera.distance * 0.0015;
                        self.camera.lookat[0] -= dx * scale;
                        self.camera.lookat[2] += dy * scale;
                    }
                }
                self.cursor = Some((position.x, position.y));
            }
            WindowEvent::CursorLeft { .. } => {
                self.cursor = None;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.left_down = pressed,
                    MouseButton::Right => self.right_down = pressed,
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(position) => position.y * 0.02,
                };
                self.camera.distance = (self.camera.distance
                    * (-scroll * 0.12).exp())
                .clamp(0.2, 8.0);
            }
            _ => {}
        }
    }

    /// Render one owned snapshot with the debug free camera.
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
        let model = snapshot.model_arc();
        let data = snapshot.data_mut();
        let Some(context) = self.context.as_mut() else {
            return Err(ViewerError::Render(
                "render context was released".to_owned(),
            ));
        };
        let Some(scene) = self.scene.as_mut() else {
            return Err(ViewerError::Render(
                "render scene was released".to_owned(),
            ));
        };
        scene.update_free_camera(&model, data, self.camera);
        let viewport = [0, 0, size.width as i32, size.height as i32];
        context.select_window();
        context.render(viewport, scene);
        self.gl_surface
            .swap_buffers(&self.gl_context)
            .map_err(|error| {
                ViewerError::Render(format!("swapping buffers: {error}"))
            })?;
        Ok(())
    }

    /// Render the newest snapshot waiting in `slot`, if any.
    pub fn render_latest(
        &mut self,
        slot: &SnapshotSlot,
    ) -> Result<bool, ViewerError> {
        let Some(mut snapshot) = slot.take() else {
            return Ok(false);
        };
        self.render(&mut snapshot)?;
        Ok(true)
    }
}

impl Drop for Viewer {
    fn drop(&mut self) {
        let _ = self.gl_context.make_current(&self.gl_surface);
        // Release MuJoCo GL resources while the context is current.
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
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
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
}
