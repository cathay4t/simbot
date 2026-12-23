# simbot

simbot is a self-contained Rust learning project for a virtual robot that lives
only in MuJoCo. The target robot has a human-like upper body with two hands and
two eyes, and solves a 3x3 Rubik's cube by physically turning it. DeepSeek is
the only source of vision observations and solve moves; this repository must
never contain a local deterministic cube solver or local color-recognition
fallback.

Current milestone: **M6 - DeepSeek-driven end-to-end physical solve** (task
layer and offline replay started 2026-12-23), with **M5** still in progress
and gating physical execution. The deterministic `SolveCubeTask`, solve
budgets, trace schema, and `simbot solve --replay` exist; live `simbot solve`
reports the M5 bimanual-presentation and layer-turn gate without calling
DeepSeek or moving the robot. The production pad-grasp `pick_cube`, bimanual
`hold_cube`, and one-hand `place_cube` skills are complete, but physical layer
turns, slip recovery, held-cube six-view presentation, and the 18-move matrix
remain open. See [docs/milestones/M5.md](docs/milestones/M5.md),
[docs/milestones/M6.md](docs/milestones/M6.md), and
[docs/design.md](docs/design.md).

### M5 progress (2026-12-23)

- The hand model is now 16 DoF per hand (48 robot actuators), with an
  additional thumb base-flexion hinge, slimmer finger links, protruding
  high-friction thumb/pinky pads, and calibrated `pinch_open`/`pinch`
  synergies whose open-to-close path is self-collision free.
- `SkillKind::PickCube` drives a measured, state-dependent sequence through
  `SkillManager`, `ScriptedPolicy`, `SafetyLayer`, and `ControlRuntime`:
  approach, pre-shape, descend, align, close, lift, and settled pad hold.
- Both left- and right-hand runs pass through the full control runtime in 435
  ticks (8.70 simulated seconds), lifting the cube about 74 mm with
  `1.61/1.62 N` peak contact force and `0.068 mm` maximum penetration. The
  final grasp has exactly two hand/cube contacts, both on rubber pad geoms,
  with zero safety faults, zero qpos/qvel writes, and zero cube/environment
  actuators.
- A measured bimanual `HoldCube` skill now approaches with both `brace`
  hand postures and settles into a stable two-hand hold: 215 ticks
  (4.30 simulated seconds), left/right contact counts `3/2`, `8.24 N` peak
  contact force, `0.413 mm` maximum penetration, no self-contact or safety
  faults, and zero qpos/qvel or cube/environment-actuator writes. The cube
  remains table-supported; the brace contacts the upper side band, so a
  lower-layer anchor for face turns is still open.
- Production `SkillKind::PlaceCube` now returns a one-hand-held cube to a
  measured table pose from a 60 mm release clearance: both hands pass through
  the full control runtime in 295 ticks (5.90 simulated seconds), with
  `7.51/7.64 N` peak contact force, `0.155 mm` maximum penetration, final
  position within 5 mm, and zero safety faults or no-cheat writes.
- This is not yet an accepted M5 solve: attempts to turn the top layer with a
  single hand still yaw the whole cube, and a two-hand stabilizer/turner pose
  has not yet produced an oracle-verified face permutation. No success-rate
  or fixed-sequence claims are made yet.

- Layer-turn skills now emit measured end-effector trajectories rather than
  hand-synergy-only commands. The revised strategy follows the human
  arrangement: right-hand pick to a higher pose, left palm-up cradle, then a
  right-hand turn of the exposed top layer. The cradle pose and turner staging
  are reachable, but the handoff still traps the left thumb under the cube
  and can cause hand-hand contact or a cube-velocity fault during release.
  Both cradle-transfer and full-turn tests remain ignored, so no lower-anchor
  or face-turn claim is made.

### M6 progress (2026-12-23)

- `simbot-core::task` adds the deterministic M6 Task Layer: validated solve
  budgets, observe/plan/execute/replan cycles, DeepSeek-observed solved
  detection, command compilation, and typed safe aborts for low confidence,
  invalid responses, no progress, failed turns, drops, safety faults, and
  no-cheat violations. It contains no color recognition or cube solver.
- The versioned solve trace records seed, options, prompt versions, encoded
  image hashes, redacted call metadata, parsed observations and plans,
  compiled goals, measured skill events, per-move state hashes, replay calls,
  and optional oracle and no-cheat evidence.
- `simbot solve --replay <trace>` reruns the task from a recorded trace with
  per-move token and state-hash comparison. A CLI integration test replays a
  solved fixture trace offline, verifies the oracle and no-cheat evidence,
  and writes `trace.json` plus the captured JPEG images.
- `configs/deepseek.toml` now bounds wall time, consecutive invalid
  responses, consecutive failed turns, no-progress plans, drops, and regrasp
  attempts in addition to API calls and total moves.
- Live `simbot solve` is deliberately blocked: the M6 acceptance requires
  physical bimanual presentation and layer turns, which M5 has not produced
  yet. No physical solve or real solve trace is claimed.

## M4 highlights

- `simbot-core` now owns the pure M4 layer logic:
  - contracts for `StateSnapshot`, `PolicyCommand`, `RobotCommand`,
    `SkillGoal`, `SkillStatus`, `TaskObservation`, policy actions, and typed
    stop/fault reasons;
  - `CommandCompiler`, which maps each validated `CubeMove` through the
    measured cube orientation, assigns stabilizer/turner roles, inserts a
    staged reorientation when reachability requires it, decomposes 180-degree
    turns into two 90-degree turns with regrasp, rejects unsafe/unreachable
    moves, and never solves or repairs a plan;
  - `SkillManager`, with manifest capability validation, parameter/TTL checks,
    measured completion predicates, consecutive-tick settling, timeout/retry/
    unwind handling, stalled-skill detection, and measured pose re-anchoring
    after blocked motion; layer verification uses the pre-turn hinge baseline
    so nonzero resting hinge angles do not cause false failures;
  - `SafetyLayer`, which is authoritative over policy and skill output and
    latches safe hold on non-finite values, target/rate/velocity/torque limit
    violations, excess contact force or penetration, cube drop/velocity,
    stale snapshots, and stalled skills;
  - `ScriptedPolicy`'s shared trait, hand synergy tables, deterministic state
    hashing, 50 Hz absolute-deadline scheduling, p50/p95/p99/max timing
    telemetry, and bounded/latest-wins off-loop handoff primitives.
- `simbot-sim::ControlRuntime` owns the MuJoCo world on one thread:
  - converts `PolicyCommand` into bounded joint targets through damped
    least-squares IK (`nalgebra`), joint PD, gravity compensation, and hand
    synergies;
  - applies safety exactly once per tick through the sole
    `World::write_controls` vector path, then advances 10 x 2 ms physics
    substeps;
  - runs fast headless mode and 50 Hz paced mode with absolute deadlines,
    skipping and counting missed slots rather than catching up;
  - exposes a `ControlHandle` that cannot touch `mjData` and uses a
    latest-wins goal slot, producer/consumer capability split, non-cloneable
    stop-reset authority, and fixed-capacity event queue. Camera, viewer, and
    friction-edit handoffs are bounded/latest-wins as well.
- Measured hand/cube contact at `blocked_contact_force_n` enters
  `PausedBlocked`, freezes timeout accounting, and re-anchors to measured
  poses when the contact releases. The threshold must remain below the severe
  contact-force fault limit.
- `simbot run` executes `hand_open`, `hand_close`, `hand_open`, `move_ee`,
  `touch_cube`, and `home`, reports tick telemetry and no-cheat evidence, and
  supports `--verify-replay` for byte-stable state-hash comparison.

### M4 safe primitives re-verified (2026-12-23, M5 hand model)

- Headless `simbot run --verify-replay` completed all six safe-primitive goals
  (covering five distinct primitive kinds) in 165 ticks (3.300 simulated
  seconds) with:
  - primary-run p50/p95/p99/max tick work of
    `2.167/2.944/4.848/8.225 ms`; zero ticks exceeded the 20 ms budget;
  - final state hash
    `0f33545265c8ee01d4dd8f52c60e65a554c7e47671917615dfd70fb17672fc02`
    on both runs (`MATCH`), with no NaN/infinite state;
  - maximum contact force 1.693 N, maximum penetration 0.120 mm, zero safety
    faults, and zero failed/rejected skills;
  - runtime no-cheat audit pass: zero cube actuators, zero environment
    actuators, zero `qpos`/`qvel` writes, and exactly 165 control-vector
    writes through `World::write_controls`.
- Focused fault-injection tests cover NaN targets, out-of-range joint targets,
  excess torque/contact force/penetration, cube drop/velocity, action-rate and
  joint-velocity limits, stale snapshots, stalled skills, and latched stop
  priority. All produce a safe hold in the same tick.
- Paced-mode tests verify absolute deadlines, skip-on-any-late-start behavior,
  multi-slot skip counting, no catch-up burst, and deterministic percentile
  telemetry.
- The checked-in `simbot run --mode paced --idle-only --max-ticks 3`
  command reports deadline telemetry without sleeping beyond its three slots.
- `CARGO_NET_OFFLINE=true scripts/check` passes formatting, clippy with
  `-D warnings`, and the offline test suite (223 passed, 0 failed, 2 ignored).
  Loopback socket tests remain explicitly ignored in the sandbox and pass when
  socket permission is available.

## M3 baseline (completed)

- `simbot-core::deepseek` now provides:
  - strict `CubeObservation` and `SolvePlan` contracts with
    `deny_unknown_fields`, 3x3 canonical face grids (U=white, D=yellow,
    F=green, B=blue, R=red, L=orange), canonical color names, orientation
    centers (`top`, `front`, `right`), confidence/ambiguity/view fields, and
    Singmaster moves matching `^[UDLRFB](2|')?$`;
  - deterministic validation for JSON syntax, schema version, grid shape,
    distinct canonical centers, right-handed orientation agreement, exact
    color counts, `unknown` handling, `needs_more_views`/`ambiguous_views`,
    confidence thresholds, plan length, and observation-id binding;
  - uniform image downscaling, quality-controlled JPEG encoding, and image
    SHA-256 metadata;
  - prompt templates for `ObserveCube` and `PlanSolve` that include camera/head
    metadata only, never oracle facelets, simulator colors, or ground-truth
    cube orientation;
  - an OpenAI-compatible chat-completions client with bounded network/429/5xx
    retries, exponential backoff, `Retry-After` handling, 4xx rejection,
    redacted errors/logs, request/response hashes, latency, token usage, and
    finish-reason metadata;
  - recorded-response replay bundles and an offline-only oracle comparison
    helper reporting facelet and orientation accuracy separately.
- `simbot-cli observe`:
  - captures six settled 640x480 eye views covering all six canonical faces
    from a test-only passive stand using both `eye_left` and `eye_right`;
  - runs `ObserveCube` then `PlanSolve` (live or `--replay`), validates both
    strictly, scores the observation against the simulator oracle locally, and
    writes JPEG views, manifest, prompts, observation/plan JSON, evaluation,
    and report artifacts to `--output`;
  - supports `--scramble solved` (default protocol baseline) and
    `--scramble d-layer` (fixed single-layer D test turn, test fixture only);
  - supports bounded validation-feedback retries (`--validation-retries`,
    default 2 live / 0 replay). Structural/schema errors are retried with the
    previous rejected output and validation error; low-confidence and
    `needs_more_views` results abort instead of pressuring the model to inflate
    confidence. Validation never repairs or solves locally.
- `configs/deepseek.toml` is reconciled to the listed `deepseek-flash` model.
  M3 live calibration uses `reasoning_effort = "disabled"` (sent as
  `thinking.type = "disabled"`), `max_output_tokens = 4096`,
  `response_format = "json_object"`, `temperature = 0.1`,
  `min_confidence = 0.50`, and `max_moves_per_plan = 20`.
- No local color recognition, deterministic cube solver, joint-angle/torque
  planner output, or silent fallback exists. `simbot-core` has no MuJoCo
  dependency; the oracle is only used by the CLI evaluation step after
  responses arrive and is never present in a request.

### M3 verified results (2026-12-22)

- Model gate reconciliation: `simbot probe deepseek` with
  `configs/deepseek.toml` (`deepseek-flash`) returned
  `image_input_supported` (HTTP 200); the models endpoint listed the configured
  model.
- Live `simbot observe --scramble solved` (6 views, test-only protocol scenes):
  - `ObserveCube`: schema-valid, 54/54 facelets (100.0%), orientation 3/3
    exact (100.0%), confidence 0.99, 1 validation attempt, 2647 ms, 2641 tokens;
  - `PlanSolve`: schema-valid, empty moves for the solved cube, confidence
    1.00, 1 attempt, 928 ms, 1027 tokens;
  - `Result: PASS`.
- Live `simbot observe --scramble d-layer` (6 views, fixed single-layer D test
  turn):
  - `ObserveCube`: schema-valid, 54/54 facelets (100.0%), orientation 3/3
    exact (100.0%), confidence 0.98, 1 attempt, 2489 ms, 2641 tokens;
  - `PlanSolve`: schema-valid and legal, `F B R L` within budget, confidence
    0.55 (accepted under the calibrated 0.50 threshold), 1 attempt, 1180 ms,
    1066 tokens;
  - `Result: PASS`.
  - Honest limitation: the D-layer plan is legal and in-budget but is **not
    claimed to solve** the cube; the model itself noted it was not guaranteed.
    M3 only validates protocol structure and measures observation accuracy; M6
    must verify physical progress and replan from fresh observations.
- Calibration evidence: high-effort thinking with the original 2048-token
  budget and low-effort thinking with 4096 tokens returned
  `finish_reason=length` with no JSON content; disabling thinking produced
  complete JSON. The 0.75 skeleton confidence threshold rejected a legal 0.55
  plan; M3 calibrated it to 0.50 while 0.35/0.42 outputs remain rejected.
- Offline `CARGO_NET_OFFLINE=true scripts/check` passed on stable 1.100.1 and
  nightly 1.103.0 (formatting, clippy `-D warnings`, 152 passed / 0 failed /
  2 ignored tests). The two loopback-socket tests passed when run with loopback
  permission:
  - `cargo test -p simbot-core --test m3_mock_server -- --ignored` (real
    local HTTP server, 503 retry, image payload, auth handling, plan round
    trip);
  - CLI mock-server test:

    ```sh
    cargo test -p simbot-cli --test cli probe_deepseek_mock_server_supported_and_rejected -- --ignored
    ```
- Replay and CLI integration tests cover valid observation/plan, low-confidence
  observation rejection, illegal-move rejection, validation-feedback retries,
  key-redaction fail-fast behavior, artifact writing, and oracle scoring.

### Existing M1/M2 baseline

- M1 vendored the motor-free, calibrated 57 mm / 97.1 g official MuJoCo cube
  with free joint, detents, seam friction, passive table/mat, 500 Hz stepping,
  deterministic seeding, no-cheat audits, and an isolated facelet oracle.
  `simbot sim-check` runs the 60-second stability check; `simbot probe deepseek`
  records the DeepSeek capability probe.
- M2 added the self-contained humanoid upper body under
  `assets/robots/simbot/`: fixed torso/pedestal, two custom 7-DoF arms, two
  custom 16-DoF five-finger hands (`simbot_hand_v1`), 2-DoF neck/head, exactly
  two 65 mm-baseline eye cameras (`eye_left`, `eye_right`), 48 bounded position
  actuators, model-derived arm IK reachability, smooth capsule/ellipsoid/sphere
  robot geometry, offscreen stereo capture via `simbot capture`, and an
  optional `microduck-rust-rl`-style MuJoCo viewer via `simbot view`. See
  [docs/milestones/M1.md](docs/milestones/M1.md) and
  [docs/milestones/M2.md](docs/milestones/M2.md).

## Requirements

- Rust 1.100 or newer with edition 2024 (`Cargo.toml` sets
  `rust-version = "1.100"`).
- MuJoCo 4.x development files discoverable through `pkg-config`
  (`mujoco.pc`, `mujoco/mujoco.h`, and `libmujoco`). Verification used MuJoCo
  4.1.0.
- `clang` and `libclang` for bindgen.
- EGL 1.5 with surfaceless-context support (Mesa llvmpipe is sufficient) for
  headless offscreen eye rendering. A desktop X11/Wayland compositor and libGL
  are needed only for `simbot view` or MuJoCo's `simulate` viewer.
- A DeepSeek API key at `~/.config/simbot_deepseek_key` or at the path in
  `SIMBOT_DEEPSEEK_KEY_FILE` for live probing/`observe`. Recommended permissions
  are `0600`; the loader warns (without failing) when permissions are wider.
  No key is committed or logged.

## Workspace layout

```text
Cargo.toml                  workspace (edition 2024, MSRV 1.100)
configs/
  simbot.toml               runtime scene (M2 robot scene), seed, rates, viewer
  control.toml              calibrated M4 gains, limits, and safety thresholds
  skills.toml               trusted M4 skill capability manifest
  deepseek.toml             DeepSeek API, validation, and budget configuration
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
    hand_left.xml, hand_right.xml    custom 16-DoF five-finger hands
crates/
  simbot-sim/               MuJoCo FFI, world/stepping, state, audit, oracle,
                            model-derived IK, control runtime, scripted policy,
                            offscreen cameras, winit/glutin/egui debug viewer
  simbot-core/              contracts, compiler, skill manager, safety,
                            policy trait, hand synergies, state/hash, telemetry,
                            channels, config, redaction, DeepSeek M3 protocol
  simbot-cli/               `simbot` binary, doctor, sim-check, capture, view,
                            observe (M3), run (M4 control loop), up/down/pick
                            background daemon, probe
tests/
  recorded_deepseek/        synthetic replay bundles; no live keys/account data
docs/
  design.md                 overall design baseline
  licensing.md              license and attribution record
  milestones/               M0-M9 exit-gated milestones
scripts/check               CI-ready formatting, lint, and test command
NOTICE                      third-party and project asset notices
```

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
suite covers M1 cube physics/calibration/contact turn/oracle isolation, M2
robot topology/home stability/IK/stereo rendering/view isolation, and M3
protocol parsing/validation, JPEG encoding, prompt payloads, retries/backoff,
key redaction, replay, oracle scoring, retry feedback, and the `observe` CLI.
M4 coverage includes compiler orientation/role/decomposition rules, skill
preconditions/TTL/completion/timeout/blocked re-anchoring, every safety fault
class, deadline skipping and timing percentiles, scripted IK/PD/hand controls,
safe primitives, deterministic state hashes, stop priority, and no-cheat
writes.
Two loopback mock-server tests are marked
`#[ignore = "requires loopback socket permission"]` because this sandbox denies
loopback socket binding; both pass where loopback is allowed.

## CLI

```sh
cargo run -p simbot-cli -- --help
cargo run -p simbot-cli -- doctor
cargo run -p simbot-cli -- probe deepseek
cargo run -p simbot-cli -- sim-check
cargo run -p simbot-cli -- capture --poses 3 --output captures
cargo run -p simbot-cli -- observe --output captures/m3
cargo run -p simbot-cli -- observe --scramble d-layer --output captures/m3-d
cargo run -p simbot-cli -- observe --replay tests/recorded_deepseek/m3_valid_bundle.json --scramble d-layer --output captures/m3-replay
cargo run -p simbot-cli -- view
cargo run -p simbot-cli -- up
cargo run -p simbot-cli -- up --seed 42
cargo run -p simbot-cli -- pick --hand right
cargo run -p simbot-cli -- down
cargo run -p simbot-cli -- run
cargo run -p simbot-cli -- run --verify-replay
cargo run -p simbot-cli -- run --mode paced --idle-only --max-ticks 3
```

### Running the robot in MuJoCo

- Built-in debug viewer (opens the M2 robot + cube scene in a 1280x720 desktop
  window): `cargo run -p simbot-cli -- view`. It stays open until closed;
  `--seconds <N>` adds an optional timed exit. Like `microduck-rust-rl`, it uses
  winit/glutin, an egui control panel, MuJoCo free-camera controls, and a
  checker groundplane with the reference skybox, haze, and directional lighting.
  The floor remains 0.75 m below SimBot's mat top so table and robot physics are
  unchanged. It exits 1 with `debug viewer unavailable` if no X11/Wayland
  display is reachable.
- Viewer controls: left drag orbits, right drag pans, middle drag or the wheel
  zooms, one-finger touch orbits, and two-finger pinch zooms. The collapsed left
  panel opens for pause/single-step and per-geom sliding, torsional, and rolling
  friction sliders. Live `eye_left` and `eye_right` camera images are overlaid
  in the top-right corner and update with the simulation.
- MuJoCo's native viewer (if installed and a display is available):
  `simulate assets/robots/simbot/scene.xml`.
- Headless simulation check with the robot at home:
  `cargo run -p simbot-cli -- sim-check`.
- Headless stereo eye capture:
  `cargo run -p simbot-cli -- capture --poses 3 --output captures`.

### Background robot: `up`, `down`, and `pick`

`up`, `down`, and `pick` provide a small background development loop around the
same single-owner MuJoCo/control runtime:

```sh
cargo run -p simbot-cli -- up              # start MuJoCo + robot in background
cargo run -p simbot-cli -- pick --hand right
cargo run -p simbot-cli -- down            # stop the background daemon
```

- `up` launches a detached `simbot daemon` process that loads the configured
  scene, owns the only MuJoCo world, and runs the 50 Hz paced control loop. On
  every new launch it applies a seeded legal 20-move scramble to the cube while
  leaving it upright at the normal workspace position; `--seed <N>` reproduces
  the scramble, while omitting it draws a fresh seed. The seed is printed by
  `up`, and the seed plus move sequence are recorded in `daemon.log`.
  It waits for the daemon to report ready (after five settled ticks) and
  returns to the shell. By default it also opens the built-in debug viewer
  window showing the same live simulation; if no X11/Wayland display is
  reachable it logs the viewer error and runs headless instead. Pass
  `--headless` to skip the viewer entirely. Re-running `up` while the daemon
  is alive reports `already running` without starting a second simulation.
- `pick` instructs the running daemon to execute the production measured
  `pick_cube` skill, waits for the measured `Done`/`Failed`/`Rejected` result,
  and prints the final cube position, measured lift, pad-contact count,
  contact force, penetration, and safety faults. Options are
  `--hand left|right` (default `right`), `--lift-height-m <M>` (default
  `0.08`, valid range `0.03..=0.18`), and `--timeout-s <S>` (default `20`).
  A rejected pick (for example when the hands are already holding the cube or
  a safety fault is latched) reports `FAIL` honestly and exits 1.
- `down` asks the daemon to shut down through the request mailbox, waits for
  the process to exit (falling back to `SIGTERM` after five seconds), cleans
  stale runtime files, and reports `Result: PASS`. Running `down` when nothing
  is active is a successful no-op.
- Runtime state defaults to `$SIMBOT_RUNTIME_DIR`, then
  `$XDG_RUNTIME_DIR/simbot` when writable, otherwise a per-user directory in
  the system temp directory. Override it with the global `--runtime-dir <DIR>`
  option. The directory contains `daemon.pid`, `daemon.lock`, `status.json`,
  `daemon.log`, and the `requests/` and `responses/` mailboxes used for atomic
  JSON commands. The daemon and its IPC thread never write actuators or step
  physics; goals and events flow through the existing `ControlHandle`
  latest-wins slot and bounded event queue, and viewer snapshots use the
  non-blocking latest-wins slot.
- Closing the viewer window stops the daemon cleanly. A latched safety fault
  keeps the daemon alive in safe hold (status `faulted`) and rejects further
  motion goals; restart with `down`/`up` to clear it. Runtime files live under
  the selected runtime directory, not in the repository.

### `run` (M4)

`run` loads the robot scene and runs the 50 Hz control loop over 10 x 2 ms
physics substeps. By default it executes the deterministic safe-primitive
sequence (`hand_open`, `hand_close`, `hand_open`, `move_ee`, `touch_cube`,
`home`) and prints:

- tick work p50/p95/p99/max and the number of ticks over the 20 ms budget;
- paced missed/skipped slots, never replayed as catch-up bursts;
- completed/failed/rejected skill counts and any latched safety faults;
- maximum contact force/penetration and the strongest contact pair;
- the final SHA-256 state hash and complete no-cheat counters.

Options:

- `--mode headless|paced` selects fast execution or absolute-deadline pacing;
- `--max-ticks <N>` bounds normal ticks (a safety emergency hold may add at
  most one);
- `--idle-only` runs the safe hold without primitives (useful for pacing);
- `--verify-replay` executes the same seeded script twice and requires matching
  state hashes.

### `observe` (M3)

`observe` captures six settled eye views of the cube on a test-only passive
stand (solved baseline by default, or `--scramble d-layer` for a fixed
single-layer D test turn), calls DeepSeek `ObserveCube` and `PlanSolve`, and
validates both. It writes to `--output <DIR>` (default `captures/m3`):

- `view_XX.jpg`: the JPEG images sent to DeepSeek;
- `manifest.json`: view metadata and local test-only presentation notes;
- `observe_prompt.txt`, `observe_prompt_retry_N.txt`,
  `plan_prompt.txt`, `plan_prompt_retry_N.txt`: auditable text prompts (no
  image bytes, no oracle data);
- `observation.json`, `plan.json`: validated model outputs;
- `evaluation.json`: oracle comparison, per-attempt call metadata, token usage,
  latency, hashes, and retries;
- `report.txt`: human-readable summary.

Use `--replay <FILE>` to run without a key or network through the same strict
parser/validator, `--max-moves <N>` to bound the plan, and
`--validation-retries <N>` to control model-output retry attempts. The
capture/request path runs synchronously outside the robot control loop, and the
simulator oracle is used only for local evaluation, never in requests.

### `sim-check`, `capture`, `view`, and later commands

- `sim-check` loads `configs/simbot.toml` (or `--config-dir <DIR>`), audits the
  motor-free cube/table and M2 robot, checks IK reachability, and runs 500 Hz
  stability checks (default 60 simulated seconds). Exits 0 when all checks
  pass and 1 on failure.
- `capture --poses <N>` (3-9, default 3) settles the neck at each pose and
  writes `eye_left`/`eye_right` PNGs, per-view JSON sidecars, and
  `manifest.json` under `--output` (default `captures/`).
- `view` is an optional winit/glutin/egui debug viewer reading copied snapshots
  through a non-blocking latest-wins slot. It is not part of perception.
- `up`, `down`, and `pick` manage the background MuJoCo/robot daemon as
  described above. `daemon` is a hidden foreground entry point used by `up`.
- `run` executes the M4 control runtime in headless or paced mode as described
  above.
- `doctor` reports Rust/Cargo, MuJoCo FFI, clang/libclang, OpenGL/EGL, key
  presence/permission warnings (never the key), and config validation.
- `solve --seed <SEED>` and `eval` remain later-milestone placeholders and exit
  2 without simulation or network calls.

## Configuration and key handling

The config directory defaults to `configs/` and can be overridden with
`--config-dir <DIR>`. `configs/simbot.toml` points at
`assets/robots/simbot/scene.xml`; unknown config fields are rejected.
`configs/deepseek.toml` contains the reconciled `deepseek-flash` model, image
limits, JPEG quality, inference controls, validation thresholds, and solve
budgets, never the API key.

The key is loaded by `simbot-core` from `~/.config/simbot_deepseek_key`, or from
`SIMBOT_DEEPSEEK_KEY_FILE` when set. Surrounding whitespace is trimmed, and
`Debug`, `Display`, diagnostics, probe details, client metadata, reports, and
the tracing writer redact the key and never log authorization headers.

## License and attribution

Project code and custom assets are under the Apache License 2.0; see
[LICENSE](LICENSE). M1 vendors the official MuJoCo 3x3x3 cube model, textures,
and upstream Apache-2.0 license under `assets/cube/`; see
[assets/cube/NOTICE](assets/cube/NOTICE), [NOTICE](NOTICE), and
[docs/licensing.md](docs/licensing.md). M2 adds project-owned robot, arm, hand,
and scene assets under `assets/robots/simbot/`; no third-party Menagerie or
Shadow Hand files are vendored. M3 adds project-owned code and synthetic replay
fixtures under `tests/recorded_deepseek/`; no live account data or API keys are
stored in the repository. M4 adds only project-owned code, tests, and
configuration plus the external `nalgebra` Cargo dependency; no new asset or
test fixture is vendored.
