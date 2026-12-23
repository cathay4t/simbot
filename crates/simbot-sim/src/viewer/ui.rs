//! egui controls painted on top of the MuJoCo scene.

use std::sync::Arc;

use egui_glow::glow;
use winit::{event::WindowEvent, window::Window};

use crate::{
    camera::RgbImage,
    ffi::{self, MujocoModel},
};

use super::{ViewerControl, ViewerError};

const EYE_PREVIEW_SIZE: [f32; 2] = [256.0, 192.0];

struct PendingPaint {
    primitives: Vec<egui::ClippedPrimitive>,
    textures_delta: egui::TexturesDelta,
    pixels_per_point: f32,
    screen_size: [u32; 2],
}

pub(crate) struct ViewerUi {
    egui_ctx: egui::Context,
    state: egui_winit::State,
    painter: egui_glow::Painter,
    gl: Arc<glow::Context>,
    pending: Option<PendingPaint>,
    scene_rect: egui::Rect,
    geom_names: Vec<String>,
    frictions: Vec<[f64; 3]>,
    timestep: f64,
    selected_geom: usize,
    controls_expanded: bool,
    eye_textures: [Option<egui::TextureHandle>; 2],
}

impl ViewerUi {
    pub(crate) fn new(
        model: &MujocoModel,
        window: &Window,
        gl: &Arc<glow::Context>,
    ) -> Result<Self, ViewerError> {
        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());

        let state = egui_winit::State::new(
            egui_ctx.clone(),
            egui_ctx.viewport_id(),
            window,
            None,
            None,
            None,
        );
        let painter = egui_glow::Painter::new(gl.clone(), "", None, false)
            .map_err(|error| {
                ViewerError::Setup(format!("egui painter: {error}"))
            })?;

        let scale = window.scale_factor() as f32;
        let size = window.inner_size();
        let scene_rect = egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(size.width as f32 / scale, size.height as f32 / scale),
        );
        let geom_names = model.geom_names();
        let frictions = (0..model.ngeom())
            .map(|geom| model.geom_friction(geom).unwrap_or([0.0; 3]))
            .collect();

        Ok(Self {
            egui_ctx,
            state,
            painter,
            gl: gl.clone(),
            pending: None,
            scene_rect,
            geom_names,
            frictions,
            timestep: model.timestep(),
            selected_geom: 0,
            controls_expanded: false,
            eye_textures: [None, None],
        })
    }

    pub(crate) fn handle_event(
        &mut self,
        window: &Window,
        event: &WindowEvent,
    ) {
        let _ = self.state.on_window_event(window, event);
    }

    /// Runs the egui pass. Updates `scene_rect` to the remaining 3D area.
    pub(crate) fn run(
        &mut self,
        window: &Window,
        paused: &mut bool,
        step_requested: &mut bool,
        control: &ViewerControl,
        eye_frames: &[Option<RgbImage>; 2],
        eye_error: Option<&str>,
    ) {
        let raw_input = self.state.take_egui_input(window);
        let egui_ctx = &self.egui_ctx;
        let geom_names = &self.geom_names;
        let frictions = &mut self.frictions;
        let selected_geom = &mut self.selected_geom;
        let eye_textures = &mut self.eye_textures;
        let mut controls_expanded = self.controls_expanded;
        let mut scene_rect = self.scene_rect;
        let timestep = self.timestep;

        let full_output = egui_ctx.run_ui(raw_input, |ui| {
            update_eye_textures(ui.ctx(), eye_textures, eye_frames);
            egui::Panel::left("simbot_controls")
                .default_size(290.0)
                .resizable(true)
                .show_collapsible(ui, &mut controls_expanded, |ui| {
                    ui.heading("simbot");
                    ui.label(
                        "Touch: one finger orbits, two fingers pinch to zoom.",
                    );
                    ui.label(
                        "Mouse: left drag orbits, right drag pans, scroll \
                         zooms.",
                    );
                    ui.separator();

                    ui.checkbox(paused, "Pause simulation");
                    if ui
                        .add_enabled(*paused, egui::Button::new("Step once"))
                        .clicked()
                    {
                        *step_requested = true;
                    }

                    ui.separator();
                    egui::CollapsingHeader::new("Geom friction")
                        .default_open(true)
                        .show(ui, |ui| {
                            if geom_names.is_empty() {
                                ui.label("This model has no geoms.");
                            } else {
                                if *selected_geom >= geom_names.len() {
                                    *selected_geom = 0;
                                }
                                egui::ComboBox::from_id_salt("geom_selector")
                                    .selected_text(&geom_names[*selected_geom])
                                    .show_ui(ui, |ui| {
                                        for (index, name) in
                                            geom_names.iter().enumerate()
                                        {
                                            ui.selectable_value(
                                                selected_geom,
                                                index,
                                                name,
                                            );
                                        }
                                    });

                                if let Some(friction) =
                                    frictions.get_mut(*selected_geom)
                                {
                                    let mut changed = false;
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut friction[0],
                                                0.0..=2.0,
                                            )
                                            .text("sliding"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut friction[1],
                                                0.0..=0.05,
                                            )
                                            .text("torsional"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut friction[2],
                                                0.0..=0.05,
                                            )
                                            .text("rolling"),
                                        )
                                        .changed();
                                    if changed {
                                        control.queue_friction(
                                            *selected_geom,
                                            *friction,
                                        );
                                    }
                                }
                            }
                        });

                    ui.separator();
                    ui.label(format!("timestep: {timestep:.4} s"));
                });

            scene_rect = ui.available_rect_before_wrap();

            // Keep the fold tab centered on the controls' right edge. Once
            // the panel is fully hidden, clamp it so the whole tab remains
            // visible at the left edge of the window.
            let toggle_size = egui::vec2(22.0, 56.0);
            let toggle_x = scene_rect.left().max(toggle_size.x / 2.0);
            let toggle =
                egui::Area::new(egui::Id::new("simbot_controls_toggle"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(egui::pos2(
                        toggle_x,
                        ui.ctx().content_rect().center().y,
                    ))
                    .pivot(egui::Align2::CENTER_CENTER)
                    .show(ui.ctx(), |ui| {
                        ui.add(
                            egui::Button::new(if controls_expanded {
                                "◀"
                            } else {
                                "▶"
                            })
                            .min_size(toggle_size),
                        )
                    });
            let hint = if controls_expanded {
                "Collapse controls"
            } else {
                "Expand controls"
            };
            if toggle.inner.on_hover_text(hint).clicked() {
                controls_expanded = !controls_expanded;
            }

            eye_camera_overlay(ui, eye_textures, eye_error);
        });

        self.scene_rect = scene_rect;
        self.controls_expanded = controls_expanded;
        self.state
            .handle_platform_output(window, full_output.platform_output);

        let pixels_per_point = full_output.pixels_per_point;
        let primitives =
            egui_ctx.tessellate(full_output.shapes, pixels_per_point);
        let mut textures_delta = full_output.textures_delta;

        if let Some(mut previous) = self.pending.take() {
            previous.textures_delta.append(textures_delta);
            textures_delta = previous.textures_delta;
        }

        let size = window.inner_size();
        self.pending = Some(PendingPaint {
            primitives,
            textures_delta,
            pixels_per_point,
            screen_size: [size.width, size.height],
        });
    }

    pub(crate) fn paint(&mut self) {
        let Some(mut pending) = self.pending.take() else {
            return;
        };

        // `mjr_render` can leave wireframe polygon mode enabled.
        ffi::reset_gl_polygon_fill(&self.gl);
        self.painter.paint_and_update_textures(
            pending.screen_size,
            pending.pixels_per_point,
            &pending.primitives,
            &mut pending.textures_delta,
        );
    }

    pub(crate) fn scene_rect(&self) -> egui::Rect {
        self.scene_rect
    }

    pub(crate) fn is_pointer_over_ui(&self) -> bool {
        self.egui_ctx.is_pointer_over_egui()
    }

    pub(crate) fn destroy(&mut self) {
        if let Some(pending) = &mut self.pending {
            pending.textures_delta.clear();
        }
        self.painter.destroy();
    }
}

fn update_eye_textures(
    ctx: &egui::Context,
    textures: &mut [Option<egui::TextureHandle>; 2],
    frames: &[Option<RgbImage>; 2],
) {
    for (index, frame) in frames.iter().enumerate() {
        let Some(frame) = frame else {
            continue;
        };
        let image = egui::ColorImage::from_rgb(
            [frame.width as usize, frame.height as usize],
            &frame.pixels,
        );
        if let Some(texture) = &mut textures[index] {
            texture.set(image, egui::TextureOptions::LINEAR);
        } else {
            textures[index] = Some(ctx.load_texture(
                format!("simbot_eye_camera_{index}"),
                image,
                egui::TextureOptions::LINEAR,
            ));
        }
    }
}

fn eye_camera_overlay(
    ui: &egui::Ui,
    textures: &[Option<egui::TextureHandle>; 2],
    error: Option<&str>,
) {
    if error.is_none() && textures.iter().all(Option::is_none) {
        return;
    }

    let margin = 12.0;
    let content_rect = ui.ctx().content_rect();
    let preview_size = egui::vec2(EYE_PREVIEW_SIZE[0], EYE_PREVIEW_SIZE[1]);
    egui::Area::new(egui::Id::new("simbot_eye_cameras"))
        .order(egui::Order::Foreground)
        .fixed_pos(egui::pos2(
            content_rect.right() - margin,
            content_rect.top() + margin,
        ))
        .pivot(egui::Align2::RIGHT_TOP)
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Robot eyes");
                    ui.label(
                        egui::RichText::new("live camera feed").small().weak(),
                    );
                });
                if let Some(error) = error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                ui.horizontal(|ui| {
                    for (index, label) in
                        ["eye_left", "eye_right"].into_iter().enumerate()
                    {
                        ui.vertical(|ui| {
                            if let Some(texture) = &textures[index] {
                                ui.add(
                                    egui::Image::new(texture)
                                        .fit_to_exact_size(preview_size)
                                        .corner_radius(6.0),
                                );
                            } else {
                                let (rect, _) = ui.allocate_exact_size(
                                    preview_size,
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(
                                    rect,
                                    6.0,
                                    ui.visuals().extreme_bg_color,
                                );
                                ui.painter().text(
                                    rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    "No frame",
                                    egui::FontId::proportional(13.0),
                                    ui.visuals().weak_text_color(),
                                );
                            }
                            ui.label(egui::RichText::new(label).small());
                        });
                    }
                });
            });
        });
}

impl Drop for ViewerUi {
    fn drop(&mut self) {
        if let Some(pending) = &mut self.pending {
            pending.textures_delta.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: u32, height: u32, byte: u8) -> RgbImage {
        RgbImage::new(
            width,
            height,
            vec![byte; width as usize * height as usize * 3],
        )
        .expect("test frame")
    }

    #[test]
    fn eye_frames_create_and_resize_egui_textures() {
        let ctx = egui::Context::default();
        let mut textures = [None, None];

        let frames = [Some(frame(4, 3, 16)), None];
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            update_eye_textures(ui.ctx(), &mut textures, &frames);
        });
        output.textures_delta.clear();
        assert_eq!(
            textures[0].as_ref().map(egui::TextureHandle::size),
            Some([4, 3])
        );
        assert!(textures[1].is_none());

        let frames = [Some(frame(2, 2, 32)), Some(frame(1, 2, 64))];
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            update_eye_textures(ui.ctx(), &mut textures, &frames);
        });
        output.textures_delta.clear();
        assert_eq!(
            textures[0].as_ref().map(egui::TextureHandle::size),
            Some([2, 2])
        );
        assert_eq!(
            textures[1].as_ref().map(egui::TextureHandle::size),
            Some([1, 2])
        );
    }
}
