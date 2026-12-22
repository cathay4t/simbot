use std::path::{Path, PathBuf};

use simbot_sim::{
    CameraError, CameraWorker, OffscreenRenderer, RenderOptions, World,
    camera::{CAPTURE_HEIGHT, CAPTURE_WIDTH, cube_projection_bbox},
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn robot_scene() -> PathBuf {
    workspace_root().join("assets/robots/simbot/scene.xml")
}

fn settle_neck(world: &mut World, pan: f64, tilt: f64) {
    let mut settled = 0usize;
    for _ in 0..150 {
        world.set_neck_target(pan, tilt).expect("set neck target");
        world.step_n(10);
        let (actual_pan, actual_tilt) = world.neck_pose().expect("neck pose");
        let pan_v = world
            .joint_state("neck_pan")
            .expect("neck pan")
            .velocity_rad_s
            .abs();
        let tilt_v = world
            .joint_state("neck_tilt")
            .expect("neck tilt")
            .velocity_rad_s
            .abs();
        if (actual_pan - pan).abs() < 0.02
            && (actual_tilt - tilt).abs() < 0.02
            && pan_v < 0.04
            && tilt_v < 0.04
        {
            settled += 1;
            if settled >= 3 {
                return;
            }
        } else {
            settled = 0;
        }
    }
    panic!("neck pose ({pan}, {tilt}) did not settle");
}

fn differing_pixels_in_rect(
    left: &simbot_sim::RgbImage,
    right: &simbot_sim::RgbImage,
    threshold: u8,
    rect: (usize, usize, usize, usize),
) -> usize {
    let (min_x, min_y, max_x, max_y) = rect;
    let mut count = 0usize;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let index = (y * left.width as usize + x) * 3;
            let differs = (0..3).any(|channel| {
                left.pixels[index + channel]
                    .abs_diff(right.pixels[index + channel])
                    > threshold
            });
            if differs {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn three_neck_poses_render_six_valid_stereo_frames_showing_cube() {
    let mut world =
        World::load_scene(robot_scene(), 1).expect("load robot scene");
    world.apply_home_controls();
    world.step_n(50);
    let mut renderer = OffscreenRenderer::new(
        world.model_arc(),
        CAPTURE_WIDTH,
        CAPTURE_HEIGHT,
    )
    .expect("offscreen renderer");

    let poses = [
        ("center", 0.0, 1.16),
        ("left", 0.32, 1.14),
        ("right", -0.32, 1.14),
    ];
    let mut center_images = Vec::new();
    let mut rendered_count = 0usize;

    for (pose_name, pan, tilt) in poses {
        settle_neck(&mut world, pan, tilt);
        let mut snapshot = world.render_snapshot().expect("render snapshot");
        let mut pose_images = Vec::new();
        for camera in ["eye_left", "eye_right"] {
            let normal = renderer
                .render_camera_named(
                    &mut snapshot,
                    camera,
                    RenderOptions::default(),
                )
                .unwrap_or_else(|error| {
                    panic!("{pose_name}/{camera} render failed: {error}")
                });
            let without_cube = renderer
                .render_camera_named(
                    &mut snapshot,
                    camera,
                    RenderOptions::default().hide_group(2),
                )
                .unwrap_or_else(|error| {
                    panic!(
                        "{pose_name}/{camera} no-cube render failed: {error}"
                    )
                });

            assert_eq!(normal.image.width as usize, CAPTURE_WIDTH);
            assert_eq!(normal.image.height as usize, CAPTURE_HEIGHT);
            assert!(normal.image.is_non_black());
            assert!(
                normal.image.mean_luma() > 20.0,
                "{pose_name}/{camera} mean luma {}",
                normal.image.mean_luma()
            );
            assert!(
                normal.image.luma_variance() > 100.0,
                "{pose_name}/{camera} variance {}",
                normal.image.luma_variance()
            );

            let (bbox, visible) = cube_projection_bbox(
                &snapshot,
                normal.camera_id,
                CAPTURE_WIDTH,
                CAPTURE_HEIGHT,
            )
            .expect("cube projection");
            assert_eq!(
                visible, 8,
                "{pose_name}/{camera}: only {visible} cube corners in frame"
            );
            assert!(bbox.min_x >= 0.0 && bbox.max_x < CAPTURE_WIDTH as f64);
            assert!(bbox.min_y >= 0.0 && bbox.max_y < CAPTURE_HEIGHT as f64);
            assert!(
                bbox.max_x - bbox.min_x > 25.0
                    && bbox.max_y - bbox.min_y > 30.0,
                "{pose_name}/{camera}: cube bbox too small: {bbox:?}"
            );

            // Hiding geom group 2 removes only the textured cube; pixels that
            // change inside the projected cube box prove the cube is rendered.
            let rect = bbox.clamp(CAPTURE_WIDTH, CAPTURE_HEIGHT);
            let cube_pixels = differing_pixels_in_rect(
                &normal.image,
                &without_cube.image,
                8,
                rect,
            );
            assert!(
                cube_pixels > 300,
                "{pose_name}/{camera}: only {cube_pixels} cube pixels differ"
            );
            let total_changed =
                normal.image.differing_pixels(&without_cube.image, 8);
            assert!(
                total_changed > 1000,
                "{pose_name}/{camera}: only {total_changed} pixels changed"
            );
            println!(
                "{pose_name}/{camera}: bbox=({:.1},{:.1})-({:.1},{:.1}) cube_pixels={cube_pixels} total_changed={total_changed}",
                bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y
            );

            pose_images.push(normal.image);
            rendered_count += 1;
        }
        assert!(
            pose_images[0].differing_pixels(&pose_images[1], 8) > 1000,
            "{pose_name}: left/right stereo images are not distinct"
        );
        if pose_name == "center" {
            center_images = pose_images;
        } else {
            assert!(
                center_images[0].differing_pixels(&pose_images[0], 8) > 5000,
                "{pose_name}: head pose did not change the view"
            );
        }
    }
    assert_eq!(rendered_count, 6);
}

#[test]
fn render_worker_uses_copied_snapshot_without_mutating_or_blocking_world() {
    let mut world =
        World::load_scene(robot_scene(), 1).expect("load robot scene");
    let mut reference =
        World::load_scene(robot_scene(), 1).expect("load reference scene");
    world.apply_home_controls();
    reference.apply_home_controls();

    let worker = CameraWorker::spawn(world.model_arc(), 320, 240)
        .expect("camera worker");
    let old_snapshot = world.render_snapshot().expect("snapshot");
    assert_eq!(old_snapshot.data().time(), 0.0);

    world.step_n(500);
    reference.step_n(500);
    assert_eq!(world.snapshot(), reference.snapshot());

    // Rendering happens on the camera thread from the copied snapshot while
    // the simulation thread keeps stepping deterministically.
    let pending = worker
        .submit(
            old_snapshot,
            vec!["eye_left".to_owned(), "eye_right".to_owned()],
            RenderOptions::default(),
        )
        .expect("submit render");
    world.step_n(500);
    reference.step_n(500);
    let frames = pending
        .recv()
        .expect("worker reply")
        .expect("render result");
    assert_eq!(frames.len(), 2);
    for frame in &frames {
        assert_eq!(frame.sim_time, 0.0);
        assert_eq!(frame.image.width, 320);
        assert_eq!(frame.image.height, 240);
        assert!(frame.image.is_non_black());
    }
    assert_eq!(world.sequence(), 1000);
    assert_eq!(world.snapshot(), reference.snapshot());

    let snapshot = world.render_snapshot().expect("snapshot");
    let error = worker
        .render_snapshot(snapshot, &["wrist_camera"], RenderOptions::default())
        .expect_err("unknown camera must fail");
    assert!(matches!(error, CameraError::UnknownCamera(_)));
}
