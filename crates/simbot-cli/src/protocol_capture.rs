//! Fixed M3 protocol capture using the robot's two eye cameras.
//!
//! M3 has no physical reorientation skills yet. To obtain clear views of all
//! six cube faces outside a solve loop, this evaluation-only helper generates
//! temporary copies of the runtime scene with:
//!
//! - a passive stand (no joints or actuators) lifting the cube to eye level;
//! - a selectable solved baseline or fixed single-layer D test turn in the
//!   cubelet joints (test fixture, not a solver);
//! - six whole-cube presentations and one eye image per presentation.
//!
//! The committed runtime scene and assets are untouched, and the oracle is
//! used only for local evaluation, never included in a DeepSeek request.

use std::{
    f64::consts::{FRAC_PI_2, FRAC_PI_4},
    fs,
    path::{Path, PathBuf},
};

use simbot_core::deepseek::{
    CubeFaceGrids, CubeOrientation, Face, GroundTruthCube, ImageView,
    StickerColor,
};
use simbot_sim::{
    CameraFrame, CameraWorker, RenderOptions, RgbImage, World,
    camera::{CAPTURE_HEIGHT, CAPTURE_WIDTH, cube_projection_bbox},
    ffi::{JOINT_BALL, JOINT_HINGE, MujocoModel},
    oracle::{
        self, CubeFacelets, Face as OracleFace,
        StickerColor as OracleStickerColor,
    },
};

const CUBE_X: f64 = 0.0;
const CUBE_Y: f64 = -0.20;
const CUBE_Z: f64 = 0.40;
const MAX_SETTLE_TICKS: usize = 180;
const CUBE_CONTROL_SUBSTEPS: usize = 10;
const PROTOCOL_VIEW_COUNT: usize = 6;

/// Fixed test-scramble selector for M3 protocol capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolScramble {
    /// The cube is left in the solved state.
    Solved,
    /// A fixed single bottom-layer (D) quarter turn is applied as test data.
    DLayer,
}

impl ProtocolScramble {
    /// Stable lowercase name used by CLI and reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::DLayer => "d-layer",
        }
    }

    /// Human-readable description for the capture and report.
    pub fn label(self) -> &'static str {
        match self {
            Self::Solved => "solved cube (fixed protocol baseline)",
            Self::DLayer => {
                "fixed bottom-layer (D) test scramble (test fixture, not a solver)"
            }
        }
    }
}

/// Description of one fixed cube presentation for M3 protocol capture.
#[derive(Debug, Clone, Copy)]
struct Presentation {
    /// Internal test-only label; never sent to the model.
    name: &'static str,
    /// Whole-cube orientation quaternion in `w, x, y, z` order.
    quaternion: [f64; 4],
    /// Eye camera used for this presentation.
    camera_name: &'static str,
    /// Settled neck pan command (rad).
    pan_rad: f64,
    /// Settled neck tilt command (rad).
    tilt_rad: f64,
}

fn presentations() -> [Presentation; PROTOCOL_VIEW_COUNT] {
    let s = FRAC_PI_4.sin();
    let c = FRAC_PI_4.cos();
    [
        Presentation {
            name: "reference_u_f",
            quaternion: [1.0, 0.0, 0.0, 0.0],
            camera_name: "eye_left",
            pan_rad: 0.0,
            tilt_rad: 0.80,
        },
        Presentation {
            name: "yaw_90_u_side",
            quaternion: [c, 0.0, 0.0, s],
            camera_name: "eye_right",
            pan_rad: 0.0,
            tilt_rad: 0.80,
        },
        Presentation {
            name: "yaw_180_u_b",
            quaternion: [0.0, 0.0, 0.0, 1.0],
            camera_name: "eye_left",
            pan_rad: 0.0,
            tilt_rad: 0.80,
        },
        Presentation {
            name: "yaw_270_u_side",
            quaternion: [c, 0.0, 0.0, -s],
            camera_name: "eye_right",
            pan_rad: 0.0,
            tilt_rad: 0.80,
        },
        Presentation {
            name: "flip_y_d_f",
            quaternion: [0.0, 0.0, 1.0, 0.0],
            camera_name: "eye_left",
            pan_rad: 0.0,
            tilt_rad: 0.80,
        },
        Presentation {
            name: "flip_xy_d_b",
            quaternion: [0.0, -1.0, 0.0, 0.0],
            camera_name: "eye_right",
            pan_rad: 0.0,
            tilt_rad: 0.80,
        },
    ]
}

/// One captured protocol view plus test-only local metadata.
#[derive(Debug, Clone)]
pub struct ProtocolView {
    /// Image and metadata allowed in the DeepSeek request.
    pub image: ImageView,
    /// Internal test-only presentation label.
    pub presentation: &'static str,
    /// Canonical faces geometrically facing the camera in this view.
    pub visible_canonical_faces: Vec<Face>,
    /// Projected cube bounding box `(min_x, min_y, max_x, max_y)` in pixels.
    pub cube_bbox_px: [f64; 4],
}

/// Result of the fixed M3 protocol capture.
#[derive(Debug, Clone)]
pub struct ProtocolCapture {
    /// Six eye-camera views in prompt order.
    pub views: Vec<ProtocolView>,
    /// Test/evaluation-only ground truth for the fixed scene.
    pub truth: GroundTruthCube,
    /// Runtime scene used as the include source.
    pub source_scene: PathBuf,
    /// Fixed test fixture label (not a solve or solver).
    pub fixed_scramble: &'static str,
}

/// Capture six clear eye views covering all six canonical faces.
pub fn capture_protocol_views(
    scene_path: &Path,
    seed: u64,
    scramble: ProtocolScramble,
) -> Result<ProtocolCapture, String> {
    let source_scene = scene_path.canonicalize().map_err(|error| {
        format!(
            "failed to resolve runtime scene {}: {error}",
            scene_path.display()
        )
    })?;
    let assets_root = find_assets_root(&source_scene)?;
    let relative_scene =
        source_scene.strip_prefix(&assets_root).map_err(|_| {
            format!(
                "scene {} is not inside an assets directory",
                source_scene.display()
            )
        })?;
    let base_scene_text =
        fs::read_to_string(&source_scene).map_err(|error| {
            format!("failed to read {}: {error}", source_scene.display())
        })?;

    let base_world = World::load_scene(&source_scene, seed)
        .map_err(|error| format!("failed to load runtime scene: {error}"))?;
    let topology = base_world
        .robot_topology()
        .ok_or_else(|| "runtime scene does not contain the robot".to_owned())?;
    if !topology.passes_m2_contract() {
        return Err(format!(
            "runtime scene does not satisfy the M2 robot contract: {topology:?}"
        ));
    }
    let audit = base_world.audit_runtime_scene();
    if !audit.passes_runtime_contract() {
        return Err(format!(
            "runtime scene failed the motor-free audit: {audit:?}"
        ));
    }
    let home_qpos = base_world
        .home_qpos()
        .ok_or_else(|| "runtime scene has no home keyframe".to_owned())?;
    let free_adr = base_world
        .model()
        .joint_qposadr(base_world.free_joint_id())
        .ok_or_else(|| "cube free joint has no qpos address".to_owned())?;
    let mut base_scramble_qpos = home_qpos;
    if scramble == ProtocolScramble::DLayer {
        apply_fixed_test_scramble(
            base_world.model(),
            base_world.cubelet_body_ids(),
            &mut base_scramble_qpos,
        )?;
    }

    let temp = tempfile::tempdir().map_err(|error| {
        format!("failed to create protocol scene directory: {error}")
    })?;
    let temp_assets = temp.path().join("assets");
    copy_dir_recursive(&assets_root, &temp_assets)?;
    let temp_scene = temp_assets.join(relative_scene);
    let variant_dir = temp_scene
        .parent()
        .ok_or_else(|| "scene path has no parent directory".to_owned())?
        .to_path_buf();

    let mut views = Vec::with_capacity(PROTOCOL_VIEW_COUNT);
    let mut reference_truth: Option<(CubeFacelets, GroundTruthCube)> = None;
    let mut covered_faces = Vec::new();

    for (index, presentation) in presentations().into_iter().enumerate() {
        let mut qpos = base_scramble_qpos.clone();
        set_cube_free_qpos(
            &mut qpos,
            free_adr,
            [CUBE_X, CUBE_Y, CUBE_Z],
            presentation.quaternion,
        )?;
        let scene_text = build_variant_scene(&base_scene_text, &qpos)?;
        let variant_path =
            variant_dir.join(format!("m3_protocol_view_{:02}.xml", index + 1));
        fs::write(&variant_path, scene_text).map_err(|error| {
            format!(
                "failed to write protocol scene {}: {error}",
                variant_path.display()
            )
        })?;

        let mut world =
            World::load_scene(&variant_path, seed).map_err(|error| {
                format!(
                    "failed to load protocol scene {}: {error}",
                    presentation.name
                )
            })?;
        let audit = world.audit_runtime_scene();
        if !audit.passes_runtime_contract() {
            return Err(format!(
                "protocol scene {} failed the passive-scene audit: {audit:?}",
                presentation.name
            ));
        }
        let (measured_pan, measured_tilt) = settle_view(
            &mut world,
            presentation.pan_rad,
            presentation.tilt_rad,
        )?;
        let snapshot = world.snapshot();
        if !snapshot.finite {
            return Err(format!(
                "simulation became non-finite in protocol view {}",
                presentation.name
            ));
        }
        let facelets = oracle::extract_facelets(&world).map_err(|error| {
            format!(
                "oracle extraction failed in protocol view {}: {error}",
                presentation.name
            )
        })?;
        let orientation_truth = if index == 0 {
            orientation_from_world(&world)?
        } else {
            reference_truth
                .as_ref()
                .map(|(_, truth)| truth.orientation)
                .ok_or_else(|| "missing reference truth".to_owned())?
        };
        let truth = ground_truth_from_oracle(&facelets, orientation_truth)?;
        if let Some((reference_facelets, _)) = &reference_truth {
            if reference_facelets != &facelets {
                return Err(format!(
                    "fixed test scramble drifted in protocol view {}",
                    presentation.name
                ));
            }
        } else {
            reference_truth = Some((facelets, truth.clone()));
        }

        let camera_id = world
            .model()
            .find_camera(presentation.camera_name)
            .ok_or_else(|| {
                format!("missing camera {}", presentation.camera_name)
            })?;
        let (bbox, visible_corners) = cube_projection_bbox(
            &world.render_snapshot().map_err(|error| {
                format!("failed to copy render snapshot: {error}")
            })?,
            camera_id,
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
        )
        .ok_or_else(|| {
            format!(
                "could not project cube in protocol view {}",
                presentation.name
            )
        })?;
        if visible_corners != 8 {
            return Err(format!(
                "protocol view {} has only {visible_corners}/8 cube corners in frame",
                presentation.name
            ));
        }
        let width_px = bbox.max_x - bbox.min_x;
        let height_px = bbox.max_y - bbox.min_y;
        if width_px < 80.0 || height_px < 80.0 {
            return Err(format!(
                "cube is too small in protocol view {} ({:.1}x{:.1} px)",
                presentation.name, width_px, height_px
            ));
        }
        let visible_canonical = visible_canonical_faces(
            &world,
            presentation.quaternion,
            camera_id,
        )?;
        if visible_canonical.is_empty() {
            return Err(format!(
                "no canonical face faces the camera in protocol view {}",
                presentation.name
            ));
        }
        covered_faces.extend(visible_canonical.iter().copied());

        let sim_time_s = snapshot.sim_time;
        let worker = CameraWorker::spawn(
            world.model_arc(),
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
        )
        .map_err(|error| format!("failed to start camera renderer: {error}"))?;
        let render_snapshot = world.render_snapshot().map_err(|error| {
            format!("failed to copy render snapshot: {error}")
        })?;
        let mut frames = worker
            .render_snapshot(
                render_snapshot,
                &[presentation.camera_name],
                RenderOptions::default(),
            )
            .map_err(|error| {
                format!(
                    "failed to render protocol view {}: {error}",
                    presentation.name
                )
            })?;
        let frame: CameraFrame = frames
            .pop()
            .ok_or_else(|| "camera worker returned no frame".to_owned())?;
        validate_frame(&frame.image, presentation.camera_name)?;
        let image = ImageView::new(
            format!("m3_view_{:02}", index + 1),
            presentation.camera_name,
            measured_pan,
            measured_tilt,
            sim_time_s,
            frame.image.width,
            frame.image.height,
            frame.image.pixels,
        )
        .map_err(|error| {
            format!("invalid rendered protocol view image: {error}")
        })?;
        views.push(ProtocolView {
            image,
            presentation: presentation.name,
            visible_canonical_faces: visible_canonical,
            cube_bbox_px: [bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y],
        });
    }

    for face in Face::ALL {
        if !covered_faces.contains(&face) {
            return Err(format!(
                "protocol views do not cover canonical face {}",
                face
            ));
        }
    }
    let (_, truth) = reference_truth
        .ok_or_else(|| "no protocol reference truth captured".to_owned())?;
    Ok(ProtocolCapture {
        views,
        truth,
        source_scene,
        fixed_scramble: scramble.label(),
    })
}

fn settle_view(
    world: &mut World,
    pan_target: f64,
    tilt_target: f64,
) -> Result<(f64, f64), String> {
    let mut settled_ticks = 0usize;
    let mut last_pose = (f64::NAN, f64::NAN);
    let mut last_rotation = f64::NAN;
    for _ in 0..MAX_SETTLE_TICKS {
        world
            .set_neck_target(pan_target, tilt_target)
            .map_err(|error| {
                format!("failed to command protocol neck pose: {error}")
            })?;
        world.step_n(CUBE_CONTROL_SUBSTEPS);
        if !world.state_is_finite() {
            return Err(
                "simulation became non-finite while settling".to_owned()
            );
        }
        let (pan, tilt) = world
            .neck_pose()
            .ok_or_else(|| "robot scene is missing neck joints".to_owned())?;
        let pan_velocity = world
            .joint_state("neck_pan")
            .map(|joint| joint.velocity_rad_s.abs())
            .unwrap_or(f64::INFINITY);
        let tilt_velocity = world
            .joint_state("neck_tilt")
            .map(|joint| joint.velocity_rad_s.abs())
            .unwrap_or(f64::INFINITY);
        let snapshot = world.snapshot();
        let linear_speed = magnitude3(snapshot.cube.linear_velocity_m_s);
        let angular_speed = magnitude3(snapshot.cube.angular_velocity_rad_s);
        let cubelet_rotation = world.max_cubelet_rotation_rad();
        let cube_settled = linear_speed < 0.02
            && angular_speed < 0.02
            && (cubelet_rotation - last_rotation).abs() < 0.002
            && snapshot.max_penetration_m < 0.001;
        let neck_settled = (pan - pan_target).abs() < 0.02
            && (tilt - tilt_target).abs() < 0.02
            && pan_velocity < 0.04
            && tilt_velocity < 0.04;
        last_pose = (pan, tilt);
        last_rotation = cubelet_rotation;
        if cube_settled && neck_settled {
            settled_ticks += 1;
            if settled_ticks >= 4 {
                check_no_robot_contact(&snapshot)?;
                let cube_z = snapshot.cube.position_m[2];
                if !(CUBE_Z - 0.03..=CUBE_Z + 0.03).contains(&cube_z) {
                    return Err(format!(
                        "cube left the protocol stand (z={cube_z:.4} m)"
                    ));
                }
                return Ok(last_pose);
            }
        } else {
            settled_ticks = 0;
        }
    }
    Err(format!(
        "protocol view did not settle within {:.2} s (last pan={:.4}, tilt={:.4})",
        MAX_SETTLE_TICKS as f64 * 0.02,
        last_pose.0,
        last_pose.1
    ))
}

fn check_no_robot_contact(
    snapshot: &simbot_sim::StateSnapshot,
) -> Result<(), String> {
    for contact in &snapshot.contacts {
        for body in [&contact.body1, &contact.body2].into_iter().flatten() {
            if is_robot_body_name(body) {
                return Err(format!(
                    "unexpected robot contact during protocol capture: {contact:?}"
                ));
            }
        }
    }
    Ok(())
}

fn is_robot_body_name(name: &str) -> bool {
    name == "robot_base"
        || matches!(name, "neck_pan" | "neck_tilt" | "head")
        || name.starts_with("left_")
        || name.starts_with("right_")
}

fn apply_fixed_test_scramble(
    model: &MujocoModel,
    cubelet_bodies: &[usize],
    qpos: &mut [f64],
) -> Result<(), String> {
    let ball_quaternion = [FRAC_PI_4.cos(), 0.0, 0.0, FRAC_PI_4.sin()];
    let mut modified = 0usize;
    for &body in cubelet_bodies {
        let Some(name) = model.body_name(body) else {
            continue;
        };
        let parts: Vec<&str> = name.split('_').collect();
        if !parts.contains(&"nZ") {
            continue;
        }
        let joint_count = model.body_jntnum(body).unwrap_or(0);
        let Some(joint_start) = model.body_jntadr(body) else {
            continue;
        };
        for joint in joint_start..joint_start + joint_count {
            let adr = model
                .joint_qposadr(joint)
                .ok_or_else(|| format!("joint {joint} has no qpos address"))?;
            match model.joint_type(joint) {
                Some(JOINT_HINGE) => {
                    if let Some(slot) = qpos.get_mut(adr) {
                        // pZ axis is +Z; nZ axis is -Z. These angles rotate
                        // both center hinges +90 degrees around core +Z.
                        *slot = -FRAC_PI_2;
                        modified += 1;
                    }
                }
                Some(JOINT_BALL) => {
                    if let Some(slots) = qpos.get_mut(adr..adr + 4) {
                        slots.copy_from_slice(&ball_quaternion);
                        modified += 1;
                    }
                }
                _ => {}
            }
        }
    }
    if modified != 9 {
        return Err(format!(
            "fixed test scramble modified {modified} joints; expected 9"
        ));
    }
    Ok(())
}

fn set_cube_free_qpos(
    qpos: &mut [f64],
    free_adr: usize,
    position: [f64; 3],
    quaternion: [f64; 4],
) -> Result<(), String> {
    let slots = qpos.get_mut(free_adr..free_adr + 7).ok_or_else(|| {
        "home keyframe qpos does not contain the cube free joint".to_owned()
    })?;
    slots[0..3].copy_from_slice(&position);
    let norm = quaternion.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err("invalid protocol cube quaternion".to_owned());
    }
    for (slot, value) in slots[3..7].iter_mut().zip(quaternion) {
        *slot = value / norm;
    }
    Ok(())
}

fn build_variant_scene(
    base_scene: &str,
    qpos: &[f64],
) -> Result<String, String> {
    let mut scene = inject_passive_stand(base_scene)?;
    let key_pos = scene.find("<key name=\"home\"").ok_or_else(|| {
        "runtime scene has no home keyframe to modify".to_owned()
    })?;
    let qpos_attr = scene[key_pos..]
        .find("qpos=\"")
        .map(|offset| key_pos + offset)
        .ok_or_else(|| "home keyframe has no qpos attribute".to_owned())?;
    let value_start = qpos_attr + "qpos=\"".len();
    let value_end = scene[value_start..]
        .find('"')
        .map(|offset| value_start + offset)
        .ok_or_else(|| "unterminated home qpos attribute".to_owned())?;
    let original_tokens: Vec<&str> =
        scene[value_start..value_end].split_whitespace().collect();
    if original_tokens.len() != qpos.len() {
        return Err(format!(
            "home qpos has {} values but model expects {}",
            original_tokens.len(),
            qpos.len()
        ));
    }
    let formatted = qpos
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let original = original_tokens[index];
            let original_value = original.parse::<f64>().ok();
            if original_value
                .is_some_and(|existing| (existing - value).abs() < 1e-12)
            {
                original.to_owned()
            } else {
                format!("{value:.8}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    scene.replace_range(value_start..value_end, &formatted);
    Ok(scene)
}

fn inject_passive_stand(scene: &str) -> Result<String, String> {
    let end = scene
        .find("</worldbody>")
        .ok_or_else(|| "runtime scene has no root worldbody".to_owned())?;
    let stand_top_z = CUBE_Z - 0.0285;
    let top_center_z = stand_top_z - 0.0065;
    let post_top_z = stand_top_z - 0.013;
    let stand = format!(
        r#"    <!-- M3 test-only passive stand (no joints or actuators). -->
    <body name="m3_protocol_stand" pos="{CUBE_X:.4} {CUBE_Y:.4} 0">
      <geom name="m3_protocol_stand_post" type="cylinder" fromto="0 0 0 0 0 {post_top_z:.4}" size="0.012"
            rgba="0.12 0.13 0.15 1" friction="0.8 0.01 0.0002" contype="1" conaffinity="1"/>
      <geom name="m3_protocol_stand_top" type="box" pos="0 0 {top_center_z:.4}" size="0.045 0.045 0.0065"
            rgba="0.12 0.13 0.15 1" friction="0.9 0.01 0.0002" contype="1" conaffinity="1"
            solref="0.008 1.05" solimp="0.95 0.99 0.001 0.5 2" condim="4"/>
    </body>
"#
    );
    let mut output = String::with_capacity(scene.len() + stand.len());
    output.push_str(&scene[..end]);
    output.push_str(&stand);
    output.push_str(&scene[end..]);
    Ok(output)
}

fn find_assets_root(scene_path: &Path) -> Result<PathBuf, String> {
    for ancestor in scene_path.ancestors() {
        if ancestor.file_name().and_then(|name| name.to_str()) == Some("assets")
        {
            return Ok(ancestor.to_path_buf());
        }
    }
    Err(format!(
        "could not find an `assets` ancestor for {}",
        scene_path.display()
    ))
}

fn copy_dir_recursive(source: &Path, destination: &Path) -> Result<(), String> {
    fs::create_dir_all(destination).map_err(|error| {
        format!("failed to create {}: {error}", destination.display())
    })?;
    let entries = fs::read_dir(source).map_err(|error| {
        format!("failed to read {}: {error}", source.display())
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!("failed to read entry in {}: {error}", source.display())
        })?;
        let file_type = entry.file_type().map_err(|error| {
            format!("failed to inspect {}: {error}", entry.path().display())
        })?;
        let target = destination.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), &target).map_err(|error| {
                format!(
                    "failed to copy {} to {}: {error}",
                    entry.path().display(),
                    target.display()
                )
            })?;
        }
    }
    Ok(())
}

fn ground_truth_from_oracle(
    facelets: &CubeFacelets,
    orientation: CubeOrientation,
) -> Result<GroundTruthCube, String> {
    let to_core_color = |color: OracleStickerColor| match color {
        OracleStickerColor::White => StickerColor::White,
        OracleStickerColor::Yellow => StickerColor::Yellow,
        OracleStickerColor::Green => StickerColor::Green,
        OracleStickerColor::Blue => StickerColor::Blue,
        OracleStickerColor::Red => StickerColor::Red,
        OracleStickerColor::Orange => StickerColor::Orange,
    };
    let grid = |face: OracleFace| -> [[StickerColor; 3]; 3] {
        let stickers = facelets.face(face);
        let mut result = [[StickerColor::Unknown; 3]; 3];
        for (cell, color) in stickers.iter().enumerate() {
            result[cell / 3][cell % 3] = to_core_color(*color);
        }
        result
    };
    Ok(GroundTruthCube {
        faces: CubeFaceGrids {
            u: grid(OracleFace::U),
            d: grid(OracleFace::D),
            f: grid(OracleFace::F),
            b: grid(OracleFace::B),
            r: grid(OracleFace::R),
            l: grid(OracleFace::L),
        },
        orientation,
    })
}

fn orientation_from_world(world: &World) -> Result<CubeOrientation, String> {
    let rotation = world
        .data()
        .body_rotation(world.model(), world.core_body_id())
        .ok_or_else(|| "could not read cube core rotation".to_owned())?;
    Ok(CubeOrientation {
        top: color_for_world_axis(rotation, [0.0, 0.0, 1.0]),
        front: color_for_world_axis(rotation, [0.0, -1.0, 0.0]),
        right: color_for_world_axis(rotation, [1.0, 0.0, 0.0]),
    })
}

fn color_for_world_axis(
    local_to_world: [[f64; 3]; 3],
    world_axis: [f64; 3],
) -> StickerColor {
    // local = R^T * world
    let local = [
        local_to_world[0][0] * world_axis[0]
            + local_to_world[1][0] * world_axis[1]
            + local_to_world[2][0] * world_axis[2],
        local_to_world[0][1] * world_axis[0]
            + local_to_world[1][1] * world_axis[1]
            + local_to_world[2][1] * world_axis[2],
        local_to_world[0][2] * world_axis[0]
            + local_to_world[1][2] * world_axis[1]
            + local_to_world[2][2] * world_axis[2],
    ];
    let abs = [local[0].abs(), local[1].abs(), local[2].abs()];
    if abs[0] >= abs[1] && abs[0] >= abs[2] {
        if local[0] >= 0.0 {
            StickerColor::Red
        } else {
            StickerColor::Orange
        }
    } else if abs[1] >= abs[0] && abs[1] >= abs[2] {
        if local[1] >= 0.0 {
            StickerColor::Blue
        } else {
            StickerColor::Green
        }
    } else if local[2] >= 0.0 {
        StickerColor::White
    } else {
        StickerColor::Yellow
    }
}

fn visible_canonical_faces(
    world: &World,
    cube_quaternion: [f64; 4],
    camera_id: usize,
) -> Result<Vec<Face>, String> {
    let model = world.model();
    let data = world.data();
    let cube_center = data
        .body_position(model, world.core_body_id())
        .ok_or_else(|| "could not read cube position".to_owned())?;
    let camera_position = data
        .camera_position(model, camera_id)
        .ok_or_else(|| "could not read camera position".to_owned())?;
    let mut view = [
        camera_position[0] - cube_center[0],
        camera_position[1] - cube_center[1],
        camera_position[2] - cube_center[2],
    ];
    let length = magnitude3(view);
    if length <= 1e-9 {
        return Err("camera is at the cube center".to_owned());
    }
    for component in &mut view {
        *component /= length;
    }
    let rotation = quaternion_to_matrix(cube_quaternion);
    let mut visible = Vec::new();
    for face in Face::ALL {
        let normal = face.normal();
        let world_normal = [
            rotation[0][0] * f64::from(normal[0])
                + rotation[0][1] * f64::from(normal[1])
                + rotation[0][2] * f64::from(normal[2]),
            rotation[1][0] * f64::from(normal[0])
                + rotation[1][1] * f64::from(normal[1])
                + rotation[1][2] * f64::from(normal[2]),
            rotation[2][0] * f64::from(normal[0])
                + rotation[2][1] * f64::from(normal[1])
                + rotation[2][2] * f64::from(normal[2]),
        ];
        let dot = world_normal[0] * view[0]
            + world_normal[1] * view[1]
            + world_normal[2] * view[2];
        if dot > 0.20 {
            visible.push(face);
        }
    }
    Ok(visible)
}

fn quaternion_to_matrix(quaternion: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = quaternion;
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    let [w, x, y, z] = [w / norm, x / norm, y / norm, z / norm];
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn validate_frame(image: &RgbImage, camera_name: &str) -> Result<(), String> {
    if image.width as usize != CAPTURE_WIDTH
        || image.height as usize != CAPTURE_HEIGHT
    {
        return Err(format!(
            "camera `{camera_name}` produced {}x{}, expected {}x{}",
            image.width, image.height, CAPTURE_WIDTH, CAPTURE_HEIGHT
        ));
    }
    if !image.is_non_black() || image.luma_variance() < 100.0 {
        return Err(format!(
            "camera `{camera_name}` produced an empty or low-contrast frame (mean luma {:.2}, variance {:.2})",
            image.mean_luma(),
            image.luma_variance()
        ));
    }
    Ok(())
}

fn magnitude3(vector: [f64; 3]) -> f64 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
        .sqrt()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root")
    }

    #[test]
    fn six_protocol_views_cover_all_faces_and_match_oracle() {
        let scene = workspace_root().join("assets/robots/simbot/scene.xml");
        let capture =
            capture_protocol_views(&scene, 1, ProtocolScramble::DLayer)
                .expect("capture");

        assert_eq!(capture.views.len(), PROTOCOL_VIEW_COUNT);
        assert_eq!(capture.truth.orientation.top, StickerColor::White);
        assert_eq!(capture.truth.orientation.front, StickerColor::Green);
        assert_eq!(capture.truth.orientation.right, StickerColor::Red);
        let mut counts = [0usize; 6];
        for (_, _, color) in capture.truth.faces.stickers() {
            let index = match color {
                StickerColor::White => 0,
                StickerColor::Yellow => 1,
                StickerColor::Green => 2,
                StickerColor::Blue => 3,
                StickerColor::Red => 4,
                StickerColor::Orange => 5,
                StickerColor::Unknown => panic!("unknown oracle color"),
            };
            counts[index] += 1;
        }
        assert_eq!(counts, [9; 6]);
        // Fixed single-layer test scramble: not the solved cube.
        let solved_center_only = Face::ALL.iter().all(|&face| {
            capture
                .truth
                .faces
                .face(face)
                .iter()
                .flatten()
                .all(|color| *color == face.solved_color())
        });
        assert!(!solved_center_only, "test scramble did not change the cube");

        let mut covered = Vec::new();
        for view in &capture.views {
            assert_eq!(view.image.width, 640);
            assert_eq!(view.image.height, 480);
            covered.extend(view.visible_canonical_faces.iter().copied());
        }
        for face in Face::ALL {
            assert!(covered.contains(&face), "missing visible face {face}");
        }
    }

    #[test]
    fn solved_protocol_views_give_uniform_truth_and_cover_all_faces() {
        let scene = workspace_root().join("assets/robots/simbot/scene.xml");
        let capture =
            capture_protocol_views(&scene, 1, ProtocolScramble::Solved)
                .expect("capture solved");

        assert_eq!(capture.views.len(), PROTOCOL_VIEW_COUNT);
        assert_eq!(capture.truth.orientation.top, StickerColor::White);
        assert_eq!(capture.truth.orientation.front, StickerColor::Green);
        assert_eq!(capture.truth.orientation.right, StickerColor::Red);
        for face in Face::ALL {
            for color in capture.truth.faces.face(face).iter().flatten() {
                assert_eq!(*color, face.solved_color());
            }
        }
        let mut covered = Vec::new();
        for view in &capture.views {
            covered.extend(view.visible_canonical_faces.iter().copied());
        }
        for face in Face::ALL {
            assert!(covered.contains(&face), "missing visible face {face}");
        }
    }
}
