# simbot

simbot is a self-contained Rust learning project for a virtual robot that lives
only in MuJoCo. The target robot has a human-like upper body with two hands and
two eyes, and solves a 3x3 Rubik's cube by physically turning it. DeepSeek is
the only source of vision observations and solve moves; this repository must
never contain a local deterministic cube solver or local color-recognition
fallback.

Current milestone: **M2 - Humanoid upper body: two arms, two hands, two eyes**
(implemented and verified 2026-12-22; M0 design-baseline acceptance remains
tracked separately in [docs/milestones/M0.md](docs/milestones/M0.md)). M2
provides the self-contained simbot robot above a passive table with the
motor-free calibrated cube, a stable 60-second home pose, model-derived arm IK
reachability checks, offscreen stereo eye capture, and an optional debug
viewer. It does **not** include DeepSeek observation/planning, control-layer
safety, grasping, or cube manipulation yet; those arrive in M3-M6. See
[docs/milestones/M2.md](docs/milestones/M2.md) and
[docs/design.md](docs/design.md).

## M2 highlights

- `assets/robots/simbot/` contains the self-contained, project-owned
  (Apache-2.0) robot:
  - `scene.xml`: runtime scene including the M1 passive table/cube scene and
    the robot, with a `home` keyframe and explicit structural collision
    filters;
  - `upper_body.xml`: fixed pedestal/torso at the table edge, 2-DoF neck and
    head, exactly two RGB cameras (`eye_left`, `eye_right`), materials,
    defaults, and 46 position actuators;
  - `arm_left.xml` / `arm_right.xml`: symmetric custom 7-DoF arms (3-DoF
    shoulder, elbow, forearm roll, 2-DoF wrist). This is the design's custom
    fallback because no MuJoCo Menagerie checkout is present locally;
  - `hand_left.xml` / `hand_right.xml`: custom `simbot_hand_v1` five-finger
    hands with 15 DoF each (four 3-joint fingers plus a 3-joint opposable
    thumb), capsule collisions, and high-friction fingertip pads.
- Robot contract verified by tests and `sim-check`:
  - 2 x 7-DoF arms, 2 x 15-DoF hands with 5 digits each, 2-DoF neck, and
    exactly 2 cameras on `head`: 65.000 mm baseline, 640x480 output, `fovy`
    55.5 degrees, 70.10 degrees horizontal FOV;
  - passive table/floor with zero joints and zero actuators; cube retains zero
    actuators, its free joint, 12 official body-pair excludes, and 1,054
    contact pairs;
  - fixed torso/pedestal, collision bits separating robot/cube/environment,
    and structural excludes only for directly connected arm-link joint
    housings; non-adjacent self-collision, arm/torso, arm/arm, and hand/cube
    contacts remain active;
  - home keyframe places the cube on the mat 0.31 m in front of the torso with
    the neck looking at it, both palms at `(±0.23, -0.12, 0.22) m`, and the
    head and hands clear of each other and the torso.
- `simbot-sim`:
  - sole `unsafe` FFI boundary in `src/ffi.rs`, now including owned render
    snapshots (`MujocoSnapshot`), MuJoCo `mjv_*`/`mjr_*` wrappers, and a
    surfaceless Mesa EGL context for headless offscreen rendering;
  - `camera.rs`: 640x480 RGB8 offscreen renderer from copied `mjData`
    snapshots, `CameraWorker` background thread, stereo frames, projection
    helpers, and test-only geom-group visibility checks;
  - `ik.rs`: model-derived arm forward kinematics, damped-least-squares IK with
    joint limits and elbow-out multi-start torso avoidance, and 8 verified
    cube-workspace targets (4 per hand);
  - `viewer.rs`: optional winit/glutin desktop viewer with a non-blocking
    latest-wins `SnapshotSlot`; it reads copied snapshots only and is never part
    of perception.
- `simbot-cli`:
  - `simbot sim-check` audits the M2 robot/cube/table contract, reports robot
    topology and IK reachability, and runs the 60-second 500 Hz home-pose
    stability check with 50 Hz hold controls (the M1 cube-only scene remains
    supported through `--config-dir`);
  - `simbot capture --poses 3` settles the neck at 3+ head poses, renders
    `eye_left` and `eye_right` from copied snapshots, and writes PNG frames
    with per-view JSON sidecars and a `manifest.json` containing camera id,
    measured head pose, and simulation time;
  - `simbot view` opens the optional debug viewer; on a headless host with no
    X11/Wayland compositor it fails cleanly with exit 1.

### M2 verified results (2026-12-22)

- `simbot sim-check` (default 60 s, 500 Hz) exited 0 with `Result: PASS`:
  - model: 80 bodies, 73 joints, 46 robot actuators (cube 0, table/floor 0),
    1,054 cube contact pairs, 12 cube excludes (23 total scene excludes);
  - robot: 2 arms (7/7 DoF), 2 hands (15/15 DoF, 5/5 digits), 2-DoF neck,
    cameras `eye_left`/`eye_right` on `head` with 65.000 mm baseline and
    70.10 degree horizontal FOV;
  - IK reachability: 8 cube-workspace poses reached by both hands within joint
    limits and collision clearances;
  - 60 s run: 30,000 steps, 3,000 control ticks at 50 Hz, all values finite,
    max robot joint drift 0.4314 deg (limit 1.0 deg), max joint speed
    0.074 rad/s, zero robot contacts, max penetration 0.075813 mm (limit
    0.5 mm), max contact force 0.505 N, cube position drift 0.040417 mm,
    cube orientation drift 0.0592 deg, max cubelet rotation 0.0074 deg,
    max center hinge angle 0.0007 deg.
- `simbot capture --poses 3` exited 0 with `Result: PASS` and wrote 6 frames
  (3 poses x 2 eyes), 6 sidecars, and `manifest.json`:
  - center: pan 0.0000 rad, tilt 1.1642 rad, sim time 0.1000 s; mean luma
    177.8 / 177.2, luma variance 3939.2 / 4004.0;
  - left: pan 0.3177 rad, tilt 1.1470 rad, sim time 0.6000 s; mean luma
    172.1 / 171.8, luma variance 3736.5 / 3646.8;
  - right: pan -0.3175 rad, tilt 1.1468 rad, sim time 1.1600 s; mean luma
    171.5 / 171.7, luma variance 3668.0 / 3740.6;
  - test-only visibility check (hiding the cube geom group and comparing
    rendered pixels) confirmed all 8 projected cube corners are in frame in all
    6 images, with 3,896-4,614 changed cube pixels per frame.
- `simbot view --seconds 2` verified under a temporary Xvfb virtual display:
  exited 0 with 129 published frames, 0 dropped frames, and 0 missed 50 Hz
  deadlines. The same command without a reachable X11/Wayland compositor exits
  1 with a clear `debug viewer unavailable` message; see
  [docs/milestones/M2.md](docs/milestones/M2.md).
- `CARGO_NET_OFFLINE=true scripts/check` passed (79 tests passed, 0 failed,
  1 ignored loopback mock-server test) on both the default nightly 1.103.0 and
  stable 1.100.1. The ignored test still requires loopback socket permission
  in this sandbox.

### DeepSeek vision probe result (M1, carried forward to M3)

`simbot probe deepseek` returned `image_input_supported` (HTTP 200, exit 0)
against `https://api.deepseek.com`. The models endpoint listed
`deepseek-flash` and `deepseek-v4-pro`; the configured `deepseek-v4-flash` was
accepted and reported as `deepseek-flash`. No key or account data is recorded
in the repository. Reconcile the configured model name with the listed
`deepseek-flash` before M3 live evaluation; see
[docs/milestones/M1.md](docs/milestones/M1.md).

## Requirements

- Rust 1.100 or newer with edition 2024 (`Cargo.toml` sets
  `rust-version = "1.100"`).
- MuJoCo 4.x development files discoverable through `pkg-config`
  (`mujoco.pc`, `mujoco/mujoco.h`, and `libmujoco`). M2 verification used
  MuJoCo 4.1.0.
- `clang` and `libclang` for bindgen.
- EGL 1.5 with surfaceless-context support (Mesa llvmpipe is sufficient) for
  headless offscreen stereo rendering. A desktop X11/Wayland compositor and
  libGL are needed only for the optional `simbot view` debug viewer.
- A DeepSeek API key at `~/.config/simbot_deepseek_key` or at the path in
  `SIMBOT_DEEPSEEK_KEY_FILE` for live probing/M3. Recommended permissions are
  `0600`; the loader warns (without failing) when permissions are wider.

## Workspace layout

```text
Cargo.toml                  workspace (edition 2024, MSRV 1.100)
configs/
  simbot.toml               runtime scene (M2 robot scene), seed, rates, viewer
  control.toml              control and safety skeleton (calibrated in M4/M5)
  skills.toml               skill manifest skeleton
  deepseek.toml             DeepSeek API and budget configuration (no key)
assets/
  cube/
    cube_physical.xml       motor-free physical cube with free joint
    scene.xml               passive table/mat/floor scene including the cube
    assets/*.png            official cube textures (27 files)
    LICENSE, NOTICE         upstream Apache-2.0 license and attribution
  robots/simbot/
    scene.xml               M2 runtime scene, home keyframe, collision filters
    upper_body.xml          body, neck/head, eye cameras, materials, actuators
    arm_left.xml, arm_right.xml      custom 7-DoF arms
    hand_left.xml, hand_right.xml    custom 15-DoF five-finger hands
crates/
  simbot-sim/               MuJoCo FFI, world/stepping, state, audit, oracle,
                            model-derived IK, offscreen cameras, debug viewer
  simbot-core/              config, key loader, redaction, DeepSeek probe
  simbot-cli/               `simbot` binary, doctor, sim-check, capture, view,
                            probe, logging
docs/
  design.md                 overall design baseline
  licensing.md              license and attribution record
  milestones/               M0-M8 exit-gated milestones
scripts/check               CI-ready formatting, lint, and test command
NOTICE                      third-party and project asset notices
```

## Checks and tests

The offline check commands are:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Or run the wrapper offline:

```sh
CARGO_NET_OFFLINE=true scripts/check
```

`cargo test` uses no external network and requires no live DeepSeek key. The
M2 suite covers robot topology and no-cheat audits, negative controls for
environment joints/actuators, 60-second home stability at 500 Hz, home
clearances, IK workspace reachability, three-pose stereo rendering with
test-only cube visibility checks, copied-snapshot/off-thread camera isolation,
and non-blocking viewer snapshot publication. M1 cube physics, calibration,
contact-turn, and oracle tests remain unchanged. One CLI mock-server test is
marked `#[ignore = "requires loopback socket permission"]`; it fails to bind a
loopback socket in this sandbox but can be run where loopback is allowed.

## CLI

```sh
cargo run -p simbot-cli -- --help
cargo run -p simbot-cli -- doctor
cargo run -p simbot-cli -- sim-check
cargo run -p simbot-cli -- capture --poses 3 --output captures
cargo run -p simbot-cli -- view --seconds 30
cargo run -p simbot-cli -- probe deepseek
```

### `sim-check` (M1/M2)

Loads `configs/simbot.toml` (or `--config-dir <DIR>`), validates the passive
table/cube contract and robot topology, checks IK reachability, and steps at
500 Hz. Default duration is 60 simulated seconds; `--seconds <SECONDS>`
overrides it. Exits 0 when all checks pass and 1 on failure.

Documented M2 home-stability limits live in `simbot_sim::robot_limits`:
maximum robot joint drift 1.0 degree from the home keyframe, joint-limit
violation tolerance `1e-4` rad, zero active robot contacts, and resting-cube
limits from M1 (position drift `<= 1.0 mm`, orientation drift `<= 0.5 deg`,
cubelet/hinge rotation `<= 0.5 deg`, penetration `<= 0.5 mm`).

### `capture` (M2)

`capture --poses <N>` (3 to 9, default 3) drives the neck with 50 Hz position
targets while holding the arms and hands at home, waits for each pose to
settle, copies a render snapshot, and renders `eye_left` and `eye_right`
(640x480 RGB PNG) on a dedicated camera worker thread. Frames are written to
`--output <DIR>` (default `captures/`) with:

- `pose_XX_<pose>_<camera>.png`: RGB frame;
- `pose_XX_<pose>_<camera>.json`: view metadata (view id, camera id/name,
  pose index/name, measured head pan/tilt, simulation time, dimensions);
- `manifest.json`: all frames and capture summary.

Exits 0 when all poses settle and all frames validate; exits 1 on invalid pose
count, missing robot/cameras, camera failure, or empty/corrupt frames.

### `view` (M2, optional debug viewer)

Opens a winit/glutin desktop window rendering a free debug camera from copied
snapshots. The physics thread publishes snapshots through a latest-wins slot
using `try_lock`, so a slow or stalled desktop cannot block simulation/control.
The viewer is **not** part of the robot or perception path. On a headless host
without a reachable X11/Wayland compositor it exits 1 with a clear
`debug viewer unavailable` message.

### `doctor`, `probe deepseek`, and later commands

`doctor` reports Rust/Cargo, MuJoCo FFI, clang/libclang, OpenGL/EGL, key file
presence/permission warnings (never the key), and config validation.
`probe deepseek` runs the M1 model-list and image-input capability probe.

`run`, `solve --seed <SEED>`, and `eval` remain later-milestone placeholders;
they parse arguments, state that they are not implemented, make no
simulation/network call, and exit with code 2.

## Configuration and key handling

The config directory defaults to `configs/` and can be overridden with
`--config-dir <DIR>`. `configs/simbot.toml` points at
`assets/robots/simbot/scene.xml`. Unknown config fields are rejected.

`configs/deepseek.toml` never contains the API key. The key is loaded by
`simbot-core` from `~/.config/simbot_deepseek_key`, or from
`SIMBOT_DEEPSEEK_KEY_FILE` when set. Surrounding whitespace is trimmed, and
`Debug`, `Display`, diagnostics, probe details, and the tracing writer redact
the key.

## License and attribution

Project code and custom assets are under the Apache License 2.0; see
[LICENSE](LICENSE). M1 vendors the official MuJoCo 3x3x3 cube model, textures,
and upstream Apache-2.0 license under `assets/cube/`; see
[assets/cube/NOTICE](assets/cube/NOTICE), [NOTICE](NOTICE), and
[docs/licensing.md](docs/licensing.md). M2 adds only project-owned robot, arm,
hand, and scene assets under `assets/robots/simbot/`; no third-party Menagerie
or Shadow Hand files are vendored, as recorded in [NOTICE](NOTICE).
