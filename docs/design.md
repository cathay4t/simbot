# simbot - Overall Design

Status: draft baseline, 2026-12-22
Scope: MuJoCo simulation only; self-contained Rust project
Supersedes: PLAN.md where noted in section 1.3

## 1. Purpose and relationship to PLAN.md

simbot is a self-contained Rust learning project for a virtual robot that lives
only in MuJoCo. The robot has a human-like upper body: two hands and two eyes.
It solves a 3x3 Rubik's cube by physically turning the cube with its hands.

The cube has no motors, no hidden actuators, and no motorized fixture. The
robot's arms and hands are the only things that may change the cube during a
solve.

Vision recognition and cube-solving plan generation are delegated to DeepSeek.
The project sends DeepSeek three or more camera shots of the cube and asks for
a structured cube observation and a sequence of solve moves. The project
converts those moves into typed robot commands and executes them in MuJoCo.

The project does not contain a deterministic Rubik's cube solver. It does not
use Kociemba, IDA*, BFS, pattern databases, lookup tables, a local learned
solver, or a hard-coded solution. If DeepSeek is unavailable, uncertain, or
wrong, the robot stops safely and reports the failure; it does not fall back to
a local solver.

### 1.1 Relation to reference repositories

- `PLAN.md` is the original research and draft plan. This document is the
  current design baseline.
- `~/Source/microduck` and `~/Source/microduck-rust-rl` are architectural
  references only. simbot does not depend on them at build time or runtime.
- simbot borrows these patterns from microduck and microduck-rust-rl:
  - one authoritative control loop and one actuator writer;
  - explicit safety authority, watchdogs, and fault handling;
  - a MuJoCo FFI boundary built with pkg-config and bindgen;
  - offscreen rendering on a separate cadence from physics and control;
  - truth rules that reject teleports, hidden motors, and kinematic cheats;
  - design docs that own mechanisms, with milestones as exit gates.

### 1.2 What "self-hosting" means here

- simbot is one repository containing its runtime code, robot and cube assets,
  configs, prompts, tests, and docs.
- The runtime is Rust. No Python process is required to run the simulator,
  camera pipeline, planner client, skills, or control loop.
- All robot and cube assets needed by a run are vendored in the repository
  with their licenses. Runtime runs do not fetch assets.
- The only required external network service is the configured DeepSeek API.
  A recorded-response replay mode allows evaluation without network access.

### 1.3 Changes from PLAN.md

The following decisions supersede the draft PLAN.md:

| Topic | PLAN.md draft | Current design |
| --- | --- | --- |
| Implementation language | Python 3.12 | Rust, edition 2024, MSRV 1.100 |
| Robot | Tier A arm + motorized fixture, Tier B two arms, Tier C dexterous hands | Two arms with two human-like hands and two eye cameras from the start; passive table; no motorized fixture |
| Cube solving | Kociemba/pycuber behind an adapter | No deterministic solver; DeepSeek generates all solve sequences |
| Vision | Later local/simulated perception | DeepSeek handles recognition from 3+ camera shots; no local CV in the solve loop |
| First physical solve | Tier A with fixture | Two-handed physical solve in MuJoCo |
| Ground truth | Used directly in the loop | Simulator oracle is for tests and evaluation only; never planner input |

Retained from PLAN.md: the layered Task/Skill/Control/State/Safety/Perception
architecture, 50 Hz control over 500 Hz physics, sole actuator writer, no
qpos teleports or cube face actuators, official MuJoCo cube physics, honest
evaluation, licensing care, and off-control-loop planning.

## 2. Requirements, scope, and non-goals

### 2.1 Hard requirements

| ID | Requirement | Design response |
| --- | --- | --- |
| R1 | Document the overall design in `docs/design.md` | This document |
| R2 | Robot with two hands and two eyes like a human | Humanoid upper body, 2 arms, 2 five-finger hands, 2-DoF neck, stereo eye cameras |
| R3 | Robot exists only in MuJoCo, no real hardware | MuJoCo 4.x simulation; no hardware drivers or sim-to-real claims |
| R4 | Two hands solve a 3x3 Rubik's cube | Bimanual skills hold, reorient, and turn layers |
| R5 | Cube has no motor; only arms change it; realistic friction and weight | Motor-free physical cube, free joint, calibrated mass/inertia/friction/detents; passive table only |
| R6 | DeepSeek handles vision and solve planning from 3+ shots; no deterministic cube solver | DeepSeek observer/planner + strict validation + command compiler |
| R7 | Milestones in `docs/milestones/M0.md` and later | `docs/milestones/README.md` and M0-M9 |

### 2.2 Non-goals for v1

- Real hardware, hardware drivers, sim-to-real transfer, or hardware
  calibration.
- A deterministic Rubik's cube solver or local color-recognition/CV algorithm.
- A cube with internal motors, a motorized turning table, or any fixture that
  changes the cube.
- Teleporting or pinning the cube with qpos writes or kinematic constraints
  during a solve.
- Putting network, vision, or DeepSeek calls inside the 50 Hz control loop.
- Letting an LLM output joint angles, motor torques, or arbitrary policy paths.
- Low-level LLM tool calls for raw motion, grip, or distance measurement in
  the autonomous solve loop (for example `move with speed and direction`,
  raw `grip_object`, or a hand rangefinder). Any raw debug/teleop controls
  must be a separate, human-supervised mode, never reachable by the solve
  agent.
- Feeding raw simulator ground-truth geometry (for example exact object
  distances or cube poses) to DeepSeek through synthetic sensing tools.
- Extra perception cameras beyond the robot's two eyes.
- Full in-hand speedcubing or research-grade dexterous manipulation benchmarks.
- Product-level robustness or polished UI.

### 2.3 No deterministic solver boundary

Allowed deterministic components:

- JSON/schema validation and facelet consistency checks (for example, nine of
  each color and six distinct centers).
- Parsing and validating Singmaster move syntax and bounds.
- Mapping validated moves to physical robot skills and commands.
- Physics simulation, state snapshots, inverse kinematics, control, and safety.
- Extracting simulator facelets as an evaluation/test oracle, isolated from the
  planner path.

Forbidden in this repository:

- Any function, crate, table, search, or model that maps a cube state to a
  solution sequence.
- Kociemba, pycuber, BFS/IDA*, pattern databases, or precomputed solutions.
- Local computer-vision color recognition used to determine the cube state in
  the solve loop.
- A silent local fallback solver when DeepSeek fails.

The plan/response validator may reject an invalid plan. It must never repair,
complete, or replace a plan by computing a solution.

## 3. Key decisions

| Area | Decision | Reason |
| --- | --- | --- |
| Language | Rust, edition 2024, MSRV 1.100, Cargo workspace | User requirement; self-contained runtime; strong safety for FFI |
| MuJoCo binding | Direct FFI from system MuJoCo 4.x via pkg-config + bindgen | Host has MuJoCo 4.1.0; `mujoco-rs` 7.2.1 targets 3.17.0 and is not used for runtime |
| Physics | 500 Hz (2 ms), control 50 Hz (20 ms), 10 substeps/tick | Matches cube model and real-time control budget |
| Robot | Fixed humanoid upper body; 2 x 7-DoF arms; 2 x 5-finger hands; 2-DoF neck; 2 eye cameras | Satisfies two hands and two eyes without a mobile base |
| Cube | Official MuJoCo 3x3x3 model, face motors removed, free joint, calibrated 57 mm/97.1 g/friction/detents | Realistic weight, friction, and detent behavior |
| Environment | Passive table with rubber mat; no motors | Only the robot changes the cube |
| Perception | Stereo RGB eyes; 3+ shots captured via head poses/cube reorientation | Meets multi-view DeepSeek requirement without extra cameras |
| Planning | DeepSeek API, key from `~/.config/simbot_deepseek_key` | User requirement; slow, off-control-loop planning is acceptable |
| Solver | None; DeepSeek is the only solve-sequence source | User requirement |
| Evaluation | Simulator facelet oracle only for tests/metrics | Keeps solve loop honest without a local solver |
| Task orchestration | Deterministic `SolveCubeTask` baseline; optional M9 Task-layer tool-calling agent using high-level semantic tools only | Keeps real-time control, validation, and safety deterministic while allowing a measured recovery experiment |

## 4. System architecture

### 4.1 Layer overview

```text
+---------------------- Task Layer (off the control loop) ----------------------+
| SolveCubeTask (M6 baseline): capture views -> DeepSeek observe -> validate   |
| -> DeepSeek plan -> validate -> CommandCompiler -> SkillGoal / RobotCommand  |
| Optional M9 agent: high-level tools only -> same compiler/skill path         |
| No solver. No actuators. No low-level LLM motion tools.                      |
+------------------------------------+-----------------------------------------+
                                     | RobotCommand / SkillGoal (typed, TTL)
                                     v
+---------------------- Skill Layer (deterministic) ----------------------------+
| SkillManager: preconditions, sequencing, progress, completion, timeouts      |
| expands moves into physical skills and PolicyCommand per tick                |
+------------------------------------+-----------------------------------------+
                                     | PolicyCommand
                                     v
+---------------------- Control Layer (50 Hz, 20 ms) ---------------------------+
| StateSnapshot + PolicyCommand -> scripted/ONNX policy -> limits -> data.ctrl |
+------------------------------------+-----------------------------------------+
                                     | actuator targets (sole writer)
                                     v
                        MuJoCo physics (500 Hz, 2 ms steps)

Supporting:
  State Layer:     StateSnapshot from MuJoCo; oracle facelets for eval only
  Perception:      left/right eye cameras; image capture; DeepSeek worker
  Safety Layer:    joint/contact/drop/watchdog checks; stop/hold authority
  DeepSeek worker: HTTP calls, JSON parsing, retries; never blocks 50 Hz loop
```

| Layer | Owns | Must not do |
| --- | --- | --- |
| Task | Goal, view capture orchestration, DeepSeek calls, plan validation, command compilation; optional M9 high-level tool agent | Write actuators, run in the control tick, contain a cube solver, expose raw motion/grip/distance tools to the LLM |
| Skill | Deterministic skill sequencing, preconditions, progress, completion, timeouts | Call DeepSeek, bypass safety, invent solutions |
| Control | 50 Hz loop, observation builder, scripted/ONNX policy, action scaling, sole `data.ctrl` writer | Block on network/rendering, modify qpos directly |
| State | Coherent `StateSnapshot` with timestamps and staleness | Fake freshness, expose oracle facelets to the planner |
| Perception | Two eye cameras, image capture, DeepSeek observer/planner client | Recognize cube colors locally, run inside the 50 Hz loop |
| Safety | Limits, contact/penetration/drop checks, watchdogs, stop/hold | Be bypassed by Task/Skill/Perception |
| Sim | MuJoCo model, physics stepping, contacts, state extraction, offscreen rendering | Be stepped or mutated from multiple threads |

### 4.2 Threads and ownership

- The sim/control thread owns the MuJoCo model and data, steps physics, runs
  the control tick, and is the only writer of `data.ctrl`.
- The DeepSeek worker thread performs HTTP calls, response parsing, retries,
  and logging. It communicates with the Task Layer through bounded channels
  and latest-wins slots. It never blocks the control tick.
- The camera thread renders left/right eye frames offscreen from a copied
  `mjData` snapshot, encodes them, and hands them to the Task Layer. It never
  holds the simulation lock during a render or buffer swap.
- The optional viewer thread reads copied state at display rate. A slow or
  missing desktop must not stall physics or control.
- No two threads access the same `mjData` concurrently. All cross-thread
  state is owned, copied, or handed off explicitly.

### 4.3 Timing and deadlines

| Component | Rate | Requirement |
| --- | --- | --- |
| Physics | 500 Hz (2 ms) | Fixed timestep; deterministic given seed and inputs |
| Control | 50 Hz (20 ms) | Hard logical deadline; skip missed ticks, never burst |
| Camera capture / render | 10-30 Hz or on demand | Off the control tick; capture only when cube is at rest |
| DeepSeek calls | Asynchronous, seconds to minutes | Off the control tick; bounded timeout and retries |
| Viewer | ~60 Hz optional | Off the control tick; droppable |
| Safety watchdogs | Every tick, plus wall-clock checks | Fault triggers safe hold/stop |

The control tick runs at 50 Hz. Each tick performs one control update and ten
2 ms physics substeps. A missed wall-clock deadline is skipped and counted; it
is never caught up by bursting physics steps.

## 5. Robot and world model

### 5.1 Morphology

simbot is a fixed humanoid upper body mounted on a pedestal at the edge of a
table. It has no legs and no mobile base. All motion is in MuJoCo.

| Part | Count | Design |
| --- | --- | --- |
| Torso / pedestal | 1 | Static or lightly actuated upper body; collision-filtered against the table |
| Arms | 2 | 7-DoF left and right arms; primary asset UFactory xArm7, custom 7-DoF fallback |
| Hands | 2 | Anthropomorphic five-finger hands with an opposable thumb; `simbot_hand_v1` target 12-16 DoF per hand |
| Neck | 1 | 2-DoF pan/tilt |
| Head | 1 | Holds exactly two RGB eye cameras; no mouth/extra perception cameras |
| Eyes | 2 | Stereo pair, baseline about 65 mm, 640x480 RGB, about 65-75 degree horizontal FOV |
| Table | 1 | Passive static table with high-friction rubber mat; no actuators, no turntable |

Target working dimensions, refined in M2:

- Cube edge: 57 mm (fixed by the official MuJoCo model).
- Table height: about 0.75 m.
- Eye height: about 1.25 m, looking down at the cube workspace.
- Shoulder separation: about 0.35-0.45 m.
- Reachable cube workspace: about 0.30-0.40 m in front of the torso.
- Eye baseline: about 65 mm, close to a human interpupillary distance.

Hands use a small set of deterministic synergies rather than treating every
finger joint as an independent control problem in v1:

- `open`: fingers extended for approach and release.
- `pinch`: thumb and index/middle pads close on a layer or cube edge.
- `brace`: all five pads curl into one compact side band for a bimanual hold.
- `power`: all fingers wrap a held cube.
- `hook`: one or two fingers hook a layer while the palm stabilizes.
- `pad`: thumb/index pads touch a face without closing around the cube.

Both hands are anthropomorphic five-finger hands with an opposable thumb, not
parallel-jaw grippers. The left and right hands are symmetric. Either hand may
stabilize while the other turns a layer. Hand role assignment is a Skill Layer
decision based on reachability, cube orientation, and the requested face.

The eyes are cameras, not local processors. Each eye produces an RGB frame.
The Task Layer moves the neck and/or has the hands reorient the cube to obtain
three or more distinct views before calling DeepSeek. A desktop viewer camera
may exist for debugging, but it is not part of the robot and is never passed
to the perception path.

### 5.2 World and passive support

- The cube begins on a passive table with a rubber mat. The table has no
  joints, motors, belts, turntables, or magnets.
- The robot may pick up the cube, hold it in one or both hands, reorient it,
  and place it back on the table.
- No fixture may change the cube. A passive rest surface is allowed because it
  does not actuate or constrain the cube during a turn.
- Contact with the table, hands, and gravity are the only external physical
  influences on the cube.

### 5.3 Physics realism

The goal is to mimic a real 57 mm, 97.1 g Rubik's cube held and turned by
compliant human-like hands, not to make manipulation artificially easy.

| Parameter | Target |
| --- | --- |
| Gravity | 9.81 m/s^2 |
| Physics timestep | 2 ms (500 Hz) |
| Integrator / cone | `discrete` / `elliptic`, matching the official cube model |
| Cube size / mass | 57 mm, 97.1 g total; calibrated per-cubelet masses |
| Cube inertia | Official calibrated whole-cube inertia, 4.9947e-5 kg m^2 |
| Cube detents | Official internal detent pairs retained; about 0.17 N m breakaway, 0.10 N m kinetic |
| Cube seam friction | Official `seam_glide` 0.1525 and `seam_glide_ce` 0.0885 contact pairs retained |
| Cube outer friction | Official outer-shell values (about 0.462 sliding) retained |
| Table mat friction | High friction, about 0.8-1.0 sliding; low restitution |
| Fingertip friction | High friction, about 0.8-1.0 sliding; compliant contact |
| Hand actuator limits | Realistic position/velocity/torque limits; no unbounded gains |
| Contact compliance | Soft `solref`/`solimp` on fingers and table; no rigid glue contacts |

Forbidden physics shortcuts: welding the cube to a hand, attaching a kinematic
constraint, disabling gravity, applying invisible forces, or changing contact
friction during a solve to make a turn succeed.

### 5.4 Arms, hands, and asset licensing

- Cube: vendor the official MuJoCo model from
  `~/Public_Sources/mujoco/model/cube/` together with its assets and the
  upstream Apache-2.0 license/attribution.
- Arms: primary candidate is `ufactory_xarm7` from MuJoCo Menagerie
  (BSD-3-Clause per Menagerie). A self-contained custom 7-DoF MJCF arm is the
  fallback if the Menagerie asset cannot be vendored. The arm model is
  identical on both sides.
- Hands: `simbot_hand_v1` is a custom, self-contained five-finger MJCF hand
  with capsule collisions, an opposable thumb, fingertip rubber pads, and
  realistic actuator limits. A Shadow Hand (24 DoF) is an optional later
  upgrade if simulation cost and licensing allow; it is not required for v1.
- Every third-party asset must carry its license file and an entry in
  `NOTICE`. Unlicensed assets are reference-only and are not copied.
- No Menagerie checkout was present on this host during M2. M2 therefore uses
  the custom 7-DoF arm fallback and custom `simbot_hand_v1`; runtime never
  fetches assets.

## 6. Cube model and truth rules

### 6.1 Runtime cube asset

The runtime cube is `assets/cube/cube_physical.xml`, derived from the official
MuJoCo 3x3x3 model:

- Remove the six face `<motor>` actuators and the `<actuator>` section. The
  runtime cube has zero actuators.
- Add a `<freejoint>` on the cube core so the whole cube can move under
  gravity and contact.
- Keep the 26 cubelets, 6 center hinges, 20 corner/edge ball joints, internal
  drive/detent contacts, seam friction pairs, textures, and calibrated masses.
- Keep the 57 mm dimensions, 97.1 g mass, and official outer collision hulls.
- Add pose/velocity sensors or read them directly from MuJoCo state.
- Use `timestep="0.002"`, `integrator="discrete"`, and `cone="elliptic"`.

The upstream motorized model may be kept under `tests/fixtures/` only for
calibration comparisons. It must never be referenced by a runtime scene. A
test asserts that every runtime scene loads a cube with zero actuators and a
free joint, and that the table/fixture has zero actuators.

### 6.2 Truth rules for a physical solve

A run counts as a physical robot solve only if all of these hold:

- The cube has no actuators and no internal motor force.
- The table and any support surface have no actuators or moving parts.
- During the solve segment, no qpos/qvel writes, teleports, resets, or
  kinematic attachments change the cube.
- Every layer turn comes from contact with the robot's hands.
- Cube motion comes from MuJoCo physics with gravity, mass, friction, and
  contact compliance.
- The simulator facelet oracle is used only for tests, evaluation, and
  logging; it is never an input to the Task Layer or DeepSeek.
- Any initial scramble or reset happens before the solve segment and is logged
  with its seed and method.

Negative-control tests inject a forbidden helper (for example, a face motor
or qpos write) and must fail the audit.

### 6.3 Face and move representation

Canonical color scheme used in prompts and logs:

| Face | Color | Opposite |
| --- | --- | --- |
| U | White | D (Yellow) |
| D | Yellow | U (White) |
| F | Green | B (Blue) |
| B | Blue | F (Green) |
| R | Red | L (Orange) |
| L | Orange | R (Red) |

DeepSeek returns moves in Singmaster notation: one of `U`, `D`, `L`, `R`,
`F`, `B`, optionally followed by `2` (180 degrees) or `'` (counter-clockwise
90 degrees). The parser accepts only this grammar.

The Skill Layer maps canonical faces to the physical layers using the current
cube orientation reported by DeepSeek and the simulator's physical cube pose
used for low-level control. The simulator pose supplies geometry for control;
it does not infer colors or generate a solve. No logical cube solver is
involved. If the cube is reoriented, the mapping changes; the parser and
command compiler are pure mapping/validation code.

## 7. DeepSeek perception and planning

### 7.1 Key and configuration

- The API key is read from `~/.config/simbot_deepseek_key` by default.
- `SIMBOT_DEEPSEEK_KEY_FILE` may override the path for tests.
- The key is trimmed, held only in memory, and never printed, logged, or
  included in error messages or request traces.
- Recommended file permissions are `0600`. The loader warns if the file is
  readable by group or others. The key file currently present on the host is
  readable by group/others, so `chmod 600 ~/.config/simbot_deepseek_key` is
  recommended before live use.
- Configuration lives in `configs/deepseek.toml` and may be overridden by
  environment variables or CLI flags. Fields include base URL, model, timeout,
  retry limits, image count/size, JPEG quality, temperature, output token
  limit, reasoning/thinking controls, confidence threshold, max plan length,
  replan interval, and solve budgets. M3 reconciles `configs/deepseek.toml` to
  `deepseek-flash`; live calibration uses `reasoning_effort = "disabled"`
  (wire `thinking.type = "disabled"`), `max_output_tokens = 4096`,
  `response_format = "json_object"`, `temperature = 0.1`, and a 0.50
  confidence threshold.

### 7.2 Capability gate: does DeepSeek accept images?

The user requirement is direct DeepSeek multimodal recognition: send 3+ camera
shots and ask DeepSeek for the cube observation and solve sequence.

Local evidence checked on 2026-12-22 was a warning, not a live verdict:

- `~/Public_Sources/DeepSeek-Reasonix/internal/config/vision.go` treats
  official DeepSeek endpoints as text-only and refuses to attach image input.
- The same source sets `visionModels` empty and
  `visionCapability = "unsupported"` for the official provider using
  `deepseek-v4-flash` and `deepseek-v4-pro`.
- This did not prove what the user's key, account, model, or current gateway
  accepted; a live probe was required.

**Live probe result (2026-12-22):** `simbot probe deepseek` returned
`image_input_supported` (HTTP 200, exit 0) against
`https://api.deepseek.com`. The models endpoint listed `deepseek-flash` and
`deepseek-v4-pro`; the configured `deepseek-v4-flash` was accepted and the
response reported `model: deepseek-flash`. The generated test PNG was sent as
an `image_url` data URL and the response reasoning described the image,
confirming image content was processed. The M3 vision gate is therefore
resolved in favor of the direct DeepSeek multimodal path. M3 reconciled the
configured model name to `deepseek-flash`; a fresh probe with that name
returned `image_input_supported` (HTTP 200), and the fixed-scene live M3
evaluation returned schema-valid observations (54/54 facelets and 3/3
orientation on both the solved baseline and a fixed D-layer test turn) and
legal plans.

The probe command (`simbot probe deepseek`) runs in M1 and checks:

1. Key file loading and redaction.
2. Model listing from the configured base URL.
3. A minimal image-input request containing a small generated test image.

Outcomes:

- **Image input accepted:** use the direct DeepSeek multimodal path described
  in this section for both observation and planning.
- **Image input rejected:** do not add a local color classifier or a local
  deterministic solver. Stop M3 and ask the user to choose one of:
  1. A split provider: a vision-capable model turns the 3+ images into a
     structured `CubeObservation`; DeepSeek (text) turns that observation into
     a `SolvePlan`. DeepSeek still handles solve planning, and the project
     still holds no solver.
  2. A different multimodal provider for both observation and planning.
  3. A DeepSeek multimodal endpoint, model, or gateway supplied by the user.

The interfaces are split into `CubeObserver` and `CubePlanner` so this choice
is a configuration decision rather than a rewrite. The project must not hide
the result of the probe or silently substitute a different provider.

### 7.3 View capture protocol

The robot has exactly two eyes. It obtains three or more shots by combining
the stereo pair with multiple gaze poses or cube reorientations:

- Move the neck to at least three settled poses (for example center, left,
  right, or high/low). At each pose, capture `eye_left` and `eye_right`.
  Three poses produce six images.
- Later, while the hands hold the cube, rotate the cube to present all faces
  to the eyes. A capture request can mix head poses and hand-held
  orientations.
- Capture only when the robot and cube are at rest, so images are sharp.
- Send between 3 and 6 images per observation call by default. More images can
  be requested by the model when a face is occluded or ambiguous.
- Each image is labelled with a view id, camera id, head pose, and capture
  time. Do not include oracle facelets, simulator colors, or ground-truth cube
  orientation in the prompt.
- Resize uniformly and JPEG-encode for transport. Keep the full camera frame;
  do not crop using simulator ground truth.
- One viewpoint sees at most three faces of a cube, and a cube resting on the
  table hides its bottom face. Full coverage therefore requires the hands to
  reorient the cube (or a test-only setup in M3).
- In early M3 protocol tests, the simulator may place the cube in known
  orientations outside the solve loop to obtain test views. `simbot observe`
  uses a test-only passive stand and six whole-cube presentations captured by
  `eye_left`/`eye_right` (a solved baseline or a fixed single-layer D test
  turn). Final solves must use robot hands and head motion to obtain all
  required views.
- Face grids are canonical cube coordinates (U white center, D yellow, F green,
  B blue, R red, L orange) with canonical row/column order. `orientation`
  reports the center colors physically on top, front (toward the robot), and
  right in the first view; orientation validation requires three distinct
  known colors forming a right-handed cube orientation.

### 7.4 Request and response protocol

The client uses an OpenAI-compatible chat-completions request containing text
parts and `image_url` data URLs. Model name, base URL, and optional thinking
or reasoning parameters are configuration.

Two DeepSeek calls are used in the direct path:

1. `ObserveCube`: 3+ images + cube-view instructions -> `CubeObservation`.
2. `PlanSolve`: validated `CubeObservation` + goal + move budget -> `SolvePlan`.

Both calls are DeepSeek calls. Separating observation from planning keeps the
vision task focused, allows rejecting a bad observation before planning, and
makes retries cheaper. A single combined call may be added later only if live
evaluation shows it is at least as reliable.

Illustrative request shape:

```json
{
  "model": "<configured-model>",
  "messages": [
    {
      "role": "system",
      "content": "You are a Rubik's cube vision and planning assistant. Follow the JSON schema exactly."
    },
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "View manifest and observation/planning instructions..." },
        { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,..." } }
      ]
    }
  ],
  "response_format": { "type": "json_object" },
  "temperature": 0.1
}
```

`response_format` is used when the endpoint supports it. Otherwise the prompt
requires a single JSON object and the parser rejects any extra prose.

`CubeObservation` contract:

```json
{
  "schema_version": 1,
  "observation_id": "obs-0001",
  "faces": {
    "U": [["white", "white", "white"], ["white", "white", "white"], ["white", "white", "white"]],
    "D": [["yellow", "yellow", "yellow"], ["yellow", "yellow", "yellow"], ["yellow", "yellow", "yellow"]],
    "F": [["green", "green", "green"], ["green", "green", "green"], ["green", "green", "green"]],
    "B": [["blue", "blue", "blue"], ["blue", "blue", "blue"], ["blue", "blue", "blue"]],
    "R": [["red", "red", "red"], ["red", "red", "red"], ["red", "red", "red"]],
    "L": [["orange", "orange", "orange"], ["orange", "orange", "orange"], ["orange", "orange", "orange"]]
  },
  "orientation": { "top": "white", "front": "green", "right": "red" },
  "confidence": 0.95,
  "ambiguous_views": [],
  "needs_more_views": false,
  "requested_views": []
}
```

Face grids are row-major from top-left to bottom-right when looking directly
at each face in the canonical orientation (U white on top, F green in front).
Colors are `white`, `yellow`, `green`, `blue`, `red`, and `orange`, or
`unknown` when the model cannot tell.

`SolvePlan` contract:

```json
{
  "schema_version": 1,
  "observation_id": "obs-0001",
  "moves": ["U", "R'", "F2"],
  "confidence": 0.88,
  "needs_more_views": false,
  "notes": "optional free-form note"
}
```

The `moves` array contains only Singmaster tokens matching
`^[UDLRFB](2|')?$`. The plan is not allowed to contain joint angles, torques,
or raw simulator commands.

### 7.5 Validation and closed-loop replanning

`PlanValidator` performs deterministic checks only:

- JSON syntax, strict schema fields, and schema version.
- Six faces, each a 3x3 grid of color strings; unknown centers and `unknown`
  facelets are rejected for planning.
- Six distinct canonical face centers (U=white, D=yellow, F=green, B=blue,
  R=red, L=orange), exact nine of each color, and a right-handed orientation
  triad matching the canonical center colors.
- `needs_more_views` and non-empty `ambiguous_views` reject the response.
- Move tokens match `^[UDLRFB](2|')?$`; length is within the configured bound;
  `observation_id` must match the validated observation.
- Confidence meets the configured threshold.

Invalid observations or plans are rejected, never repaired or solved locally.
The M3 client/CLI may retry structural or semantic validation failures by
sending the previous rejected output and validation error back to DeepSeek
(bounded retries; default 2 live, 0 replay). Low-confidence, `needs_more_views`,
and ambiguous-view responses abort instead of being retried to pressure the
model into inflating confidence. The Task Layer may also capture additional
views or abort safely.

Closed-loop solve flow in M6:

1. Pick up and hold the cube; present it to the eyes.
2. Capture 3+ views and call `ObserveCube`.
3. Validate the observation. If ambiguous, capture requested views or abort.
4. Call `PlanSolve` with the observation and solve budget.
5. Validate the plan. If invalid, retry within budget or abort.
6. Compile the first move or configured batch of moves into robot commands.
7. Execute the skill sequence and verify physical completion.
8. Capture new views and repeat from step 2 until DeepSeek's observation is
   solved and verified, or a budget is exhausted.
9. Place the cube safely on the table and report the result.

The initial default is one move per DeepSeek cycle (`replan_every_n_moves = 1`).
This is slow but maximises feedback and makes slip recovery simple. The value
is configurable and may be increased after evaluation shows it is reliable.

On a slip, drop, blocked turn, or failed skill, the Skill Layer reports failure;
the Task Layer returns to a safe hold, re-observes, and asks DeepSeek to replan
from the measured cube. There is no local solver fallback.

### 7.6 API failures and limits

| Failure | Behaviour |
| --- | --- |
| Key missing or unreadable | Fail before motion with a clear message; never print file contents |
| Network timeout or 5xx | Bounded retries with backoff on the planner thread; control loop unaffected |
| 429 rate limit | Honour retry delay if provided; bounded retries; otherwise abort safely |
| 4xx schema/request error | Do not retry blindly; log reason; abort or fix configuration |
| Invalid JSON or schema | Reject; optional re-prompt within budget; never execute |
| Low confidence / ambiguous views | Capture requested views or abort safely |
| Illegal move token | Reject plan; re-prompt or abort |
| Repeated no-progress plans | Stop after budget and report failure |
| Solve budget exhausted | Hold/secure cube if safe, stop, report partial trace |

All requests, responses, token counts, timings, and parsed plans are logged
with the API key redacted. Recorded responses can be replayed for deterministic
evaluation without network access.

### 7.7 Optional Task-layer tool-calling agent (M9)

The deterministic M6 `SolveCubeTask` flow above is the baseline. M9 may
evaluate an opt-in Task-layer agent that uses DeepSeek function calling to
choose high-level actions. It does not replace the Skill, Control, or Safety
layers, runs off the 50 Hz control tick, and is not required for v1.

Capability gate: before implementation, a live probe must confirm that the
configured DeepSeek model supports OpenAI-compatible `tools` / `tool_calls`
with strict argument validation. The preferred vision path is `observe_cube`,
which runs the existing camera capture and `ObserveCube` protocol internally
and returns a validated observation. If the agent must receive raw images
directly, image feedback in a tool result or an approved follow-up user
message must also be verified. If tool calling is absent or unreliable, M9
stops with the probe evidence and is not adopted.

Allowed high-level tool surface:

| Tool | Arguments / backing | Returned measured feedback |
| --- | --- | --- |
| `observe_cube` | optional requested canonical views; settled 3+ view capture + `ObserveCube` + validation | validated observation, confidence, needed views, image hashes |
| `turn_face` | `face` enum, `turns` in 1/2/3; `CommandCompiler` + turn skill | measured rotation, stability, contact/safety status, `SkillStatus`, failure reason |
| `reorient_cube` | valid `top`/`front`/`right` triad; reorient skill | measured orientation and `SkillStatus` |
| `pick_cube` / `place_cube` | bounded semantic arguments; physical skills | measured grasp/placement and `SkillStatus` |
| `get_task_status` | none; `TaskObservation` | busy, active skill/phase, last result, safety state, remaining budgets |

The tool executor is deterministic:

- It validates tool name, arguments, preconditions, TTL, and budgets before
  any skill runs; unknown or forbidden tools are rejected.
- It maps accepted calls to `RobotCommand` / `SkillGoal` and never writes
  actuators or qpos.
- It requires a fresh validated observation before motion and enforces a
  re-observation cadence; the model's memory is not trusted for cube state.
- It returns measured evidence from the Skill, State, and Safety layers; a
  model cannot declare a skill succeeded.
- It enforces tool-call, move, API, wall-time, consecutive-failure, and
  no-progress budgets; safety stop always preempts the agent.

Forbidden as solve-agent tools: raw motion with speed/direction, raw
`grip_object`, raw `hand_close`, joint targets, torques, actuator commands,
a nearest-object distance tool, or raw simulator geometry. Those remain
internal skills. If raw debug/teleop controls are ever added, they must be a
separate human-supervised mode and must not be reachable by the autonomous
solve agent. The M6 deterministic Task Layer remains the default and
fallback; M9 adoption requires the A/B comparison defined in
`docs/milestones/M9.md`.

## 8. Commands, skills, control, and safety

### 8.1 End-to-end command pipeline

```text
3+ eye images
    -> DeepSeek ObserveCube
    -> CubeObservation (validated)
    -> DeepSeek PlanSolve
    -> SolvePlan (validated)
    -> CommandCompiler
    -> RobotCommand / SkillGoal
    -> SkillManager
    -> PolicyCommand (50 Hz)
    -> Control Layer + Safety
    -> MuJoCo data.ctrl (sole writer)
    -> physics (500 Hz)
```

Core contracts, shown as Rust-like definitions:

```rust
pub struct CubeMove {
    pub face: Face, // U, D, L, R, F, B
    pub turns: u8,  // 1, 2, or 3 (3 means prime)
}

pub struct SolvePlan {
    pub observation_id: String,
    pub moves: Vec<CubeMove>,
    pub confidence: f32,
    pub needs_more_views: bool,
}

pub enum RobotCommand {
    Observe { poses: Vec<HeadPose> },
    PickAndHold { target: CubePose },
    TurnFace { face: Face, turns: u8, orientation: CubeOrientation },
    ReorientCube { target: CubeOrientation },
    PlaceCube { target: CubePose },
    Stop { reason: StopReason },
}

pub struct SkillGoal {
    pub id: CommandId,
    pub skill: SkillKind,
    pub params: SkillParams,
    pub ttl_ms: u64,
}

pub struct PolicyCommand {
    pub seq: u64,
    pub skill_id: u64,
    pub phase: SkillPhase,
    pub target_ee: [Pose; 2],
    pub target_hand: [HandSynergy; 2],
    pub desired_velocity: [f64; 6],
    pub ttl_ticks: u32,
}
```

- Task Layer emits `RobotCommand` / `SkillGoal`, never joint targets.
- The optional M9 Task agent, if adopted, sits above the CommandCompiler and
  can invoke only the high-level tools in section 7.7. It still emits
  `RobotCommand` / `SkillGoal` through the same deterministic compiler,
  skill, and safety path and never reaches `data.ctrl`.
- Skill Layer converts commands into per-tick `PolicyCommand`.
- Control Layer converts `PolicyCommand` plus `StateSnapshot` into actuator
  targets, applies safety, and writes `data.ctrl`.
- No layer above Control writes actuators. No LLM output reaches `data.ctrl`
  without skill compilation, validation, and safety filtering.

### 8.2 CommandCompiler

`CommandCompiler` is deterministic mapping code, not a solver. Given a
validated `CubeMove` and the current cube orientation:

- Map canonical face (for example `U` = white) to the physical layer in the
  robot's current hold.
- Assign one hand to stabilize the cube/opposite layer and the other hand to
  turn the target layer. Swap roles if reachability or collisions require it.
- Emit the skill sequence: `Stabilize`, `ApproachLayer`, `GraspLayer`,
  `RotateLayer(angle)`, `ReleaseLayer`, `VerifyLayer`.
- Decompose a 180-degree turn into two 90-degree turns or a regrasp sequence,
  depending on the skill's capability.
- Insert `ReorientCube` before a move when the target face is not reachable or
  not visible to the eyes.
- Reject moves whose preconditions cannot be met; the Task Layer asks DeepSeek
  for a new plan or stops.

The compiler never changes the move list into a different solution.

### 8.3 Skill Layer

`SkillManager` is the deterministic executive between Task and Control:

- Validates schema, capability, parameter bounds, TTL, and preconditions
  (cube present, hands free, robot not faulted, target layer reachable).
- Selects a scripted or ONNX policy from a trusted manifest. Arbitrary policy
  paths from the Task Layer are rejected.
- Sequences skill phases and publishes `SkillStatus` (`accepted`, `running`,
  `done`, `failed`, `rejected`) with measured evidence.
- Evaluates completion from measured state, not from issued commands:
  - `TurnFace`: measured layer rotation within tolerance for N consecutive
    ticks, no drop, no excess contact force.
  - `HoldCube`: both hands in contact and cube pose stable.
  - `ReorientCube`: cube orientation and layer angles within tolerance.
  - `PlaceCube`: cube supported by table, hands clear.
- Handles blocked motion: pause the current phase when a hand/cube is blocked,
  re-anchor to the measured pose when released, and never advance a wall-clock
  target that was not physically reached.
- Enforces timeouts, unwind/safe-release, retry limits, and failure reasons.

### 8.4 Control Layer

The Control Layer runs at a fixed 50 Hz (20 ms) and owns the actuator write:

```text
tick_start = now
snapshot = latest coherent StateSnapshot
command = active PolicyCommand from Skill Layer
obs = build_observation(snapshot, command, last_action)
action = policy.infer(obs)                # scripted or ONNX
targets = map_and_scale(action, manifest)
targets = safety.check_and_clamp(targets)
write_actuators(targets)                  # sole data.ctrl write
step_physics(10 x 2 ms)                   # 500 Hz physics
publish_state_and_telemetry()
```

- Scripted policies in v1: damped-least-squares inverse kinematics, task-space
  impedance or joint PD with gravity compensation, and hand synergies.
- ONNX policies are an optional later path with fixed shapes, preloaded
  sessions, and parity tests. Model loading never happens in the tick.
- No blocking I/O, network, JSON parsing, image encoding, or logging in the
  tick. Bounded, non-allocating hot path where practical.
- On missed deadlines: skip and count, never burst. On stale state or NaN:
  hold safe pose and report a fault.
- Only the Control/Safety path writes `data.ctrl`; only the sim loop calls
  `mj_step`.

### 8.5 Safety Layer

Safety is authoritative and always overrides Task, Skill, DeepSeek, and manual
commands:

- Joint position, velocity, and torque limits; actuator range checks.
- Action-rate limits and contact force/penetration limits.
- Cube drop detection and excessive cube velocity checks.
- Watchdogs for stale state, stalled skills, and planner/API timeouts.
- Non-finite (`NaN`/infinity) target rejection.
- Priority order: `stop/fault/hold` > fresh user stop > active skill >
  planner request > idle.
- On any severe fault: stop motion, hold a safe pose, report a reason, and
  refuse further motion until cleared. Never cover up a fault or clamp it
  silently without reporting.

### 8.6 State Layer and oracle isolation

`StateSnapshot` is a coherent physical snapshot containing:

- sequence number and simulation time;
- joint positions/velocities, gravity-bias torques, and actuator forces;
- left/right end-effector poses and scalar hand joints;
- cube physical pose, velocity, and typed center-hinge angles;
- contact summaries (force, penetration, bodies) and finite-state status.

The safety boundary receives a monotonic snapshot age and marks stale state;
the M4 `TaskObservation` adds active skill/phase and latched safety faults
without exposing any oracle facelets.

The simulator facelet oracle extracts actual cube facelets from MuJoCo for
tests, evaluation, and failure analysis only. It is a separate module and is
not reachable from the Task Layer, DeepSeek client, or `CubeObserver`
interfaces. The solve loop's semantic cube state comes only from DeepSeek
(or an explicitly approved vision provider).

## 9. Rust workspace and repository layout

### 9.1 Workspace layout

```text
simbot/
  Cargo.toml                 # workspace
  README.md
  LICENSE
  NOTICE                     # third-party asset and dependency notices
  PLAN.md                    # original research draft
  configs/
    simbot.toml              # scene, seed, rate, headless/viewer settings
    control.toml             # control gains, limits, safety thresholds
    skills.toml              # skill manifest, entry poses, timeouts
    deepseek.toml            # base URL, model, image, retry, budget settings
  assets/
    cube/
      cube_physical.xml      # runtime cube: no motors, free joint
      assets/                # official textures/meshes
      LICENSE
      NOTICE
    robots/
      simbot/
        scene.xml            # runtime scene, home keyframe, collision filters
        upper_body.xml       # torso, neck, head, eye cameras, actuators
        arm_left.xml         # custom 7-DoF left arm
        arm_right.xml        # custom 7-DoF right arm
        hand_left.xml        # custom 16-DoF left hand (simbot_hand_v1)
        hand_right.xml       # custom 16-DoF right hand (simbot_hand_v1)
  crates/
    simbot-sim/              # MuJoCo FFI, world, physics, state, cameras, viewer
      build.rs               # pkg-config + bindgen against MuJoCo 4.x
      src/ffi.rs             # the one unsafe FFI boundary
      src/model.rs           # model loading, joint/actuator lookup, stepping
      src/state.rs           # re-exports canonical core state contracts
      src/policy.rs          # scripted DLS IK/PD policy + hand synergies
      src/control.rs         # single-owner 50 Hz runtime + safe primitives
      src/oracle.rs          # eval/test facelet oracle, isolated
      src/camera.rs          # offscreen left/right eye rendering
      src/viewer.rs          # optional off-loop viewer
    simbot-core/             # pure domain and layer logic, network client
      src/config.rs          # typed config loading/validation
      src/contracts.rs       # State/Task/Skill/Control/Safety contracts
      src/state.rs           # canonical physical StateSnapshot types
      src/state_hash.rs      # deterministic SHA-256 state hashing
      src/compiler.rs        # CommandCompiler (orientation/roles/reorient)
      src/skill.rs           # SkillManager + completion/retry/re-anchoring
      src/safety.rs          # authoritative limits, faults, safe hold
      src/policy.rs          # Policy trait and error contract
      src/hands.rs           # deterministic hand synergy targets
      src/telemetry.rs       # headless/paced scheduler + timing telemetry
      src/control.rs         # latest-wins/bounded control handle
      src/task.rs            # deterministic M6 solve loop, budgets, trace, replay
      src/channel.rs         # bounded queue and latest-wins primitives
      src/deepseek/
        protocol.rs          # CubeObservation/SolvePlan contracts + validation
        encode.rs            # resize/JPEG/SHA-256 image payloads
        prompt.rs            # ObserveCube/PlanSolve prompts + request payloads
        client.rs, http.rs   # retrying chat client, metadata, redaction
        replay.rs            # recorded-response replay transport
        evaluation.rs        # offline oracle-scoring helper (not in requests)
    simbot-cli/              # binary `simbot`, composition root, eval harness
      src/run.rs             # M4 headless/paced safe-primitive runtime report
      src/observe.rs         # M3 ObserveCube/PlanSolve protocol command
      src/solve.rs           # M6 live gate and offline solve-trace replay
      src/protocol_capture.rs # M3 test-only six-view protocol capture
      src/main.rs            # CLI: run, observe, solve, eval, probe, doctor
  docs/
    design.md
    licensing.md             # license and attribution plan
    milestones/
      README.md
      M0.md ... M9.md
  scripts/
    check                    # CI-ready fmt/clippy/test wrapper
  tests/
    fixtures/
    recorded_deepseek/       # synthetic replay bundles (no live keys/account data)
```

### 9.2 Crate boundaries

| Crate | Responsibility | Must not contain |
| --- | --- | --- |
| `simbot-sim` | MuJoCo FFI, MJCF loading, physics, cameras/state extraction, scripted policy/control runtime, optional viewer | DeepSeek, task planning, cube solver, unguarded actuator writers |
| `simbot-core` | State/command contracts, Skill, Safety, compiler, telemetry, policy trait, DeepSeek client and validation | `unsafe` MuJoCo calls, direct rendering, deterministic cube solver |
| `simbot-cli` | Wiring, config, CLI, logging, evaluation, replay modes | Duplicated layer logic, solver code |

Keeping MuJoCo FFI behind `simbot-sim` follows the microduck-rust-rl pattern:
one documented unsafe boundary, build-time version detection, and typed Rust
wrappers above it. `simbot-core` can be tested without MuJoCo or network.

### 9.3 Dependencies and host environment

System requirements:

- Rust 1.100 or newer with edition 2024 support. The workspace declares
  `rust-version = "1.100"`. Host has stable `rustc 1.100.1` / `cargo 1.100.1`
  and `rustc 1.103.0-nightly`; M0 is verified on stable 1.100.1, and the
  workspace avoids nightly-only features.
- MuJoCo 4.x development files discoverable through pkg-config. Host has
  MuJoCo 4.1.0 (`libmujoco.so.4.1.0`, `/usr/include/mujoco/mujoco.h`). The
  official cube model requires MuJoCo 3.17+.
- `clang`/`libclang` for bindgen; present on host.
- OpenGL/EGL for offscreen stereo rendering; host has Mesa `libEGL` and
  `libGL`. A headless server may need EGL surfaceless support or a virtual
  display.
- A vendored arm/hand asset or a custom MJCF fallback. MuJoCo Menagerie is not
  currently present locally, and runtime must not fetch it.

Why not `mujoco-rs`: `~/Source/mujoco-rs` is version 7.2.1+mj-3.17.0 and binds
MuJoCo 3.17.0, while the host and cube model target MuJoCo 4.x. Linking it
against MuJoCo 4.1.0 risks ABI drift. simbot therefore uses direct bindgen
bindings via pkg-config, following `microduck-rust-rl/src/duck-body/build.rs`,
and pins the detected MuJoCo version in logs.

Expected Rust crates (added as milestones require them):

- CLI/config/errors: `clap`, `serde`, `serde_json`, `toml`, `anyhow`,
  `thiserror`, `tracing`.
- Math/control: `nalgebra`, `rand`, `rand_chacha`.
- Images/API: `image`, `base64`, and a blocking TLS-capable HTTP client
  (`ureq` or `reqwest::blocking`). The planner worker calls it off the control
  loop.
- MuJoCo FFI: `bindgen`, `pkg-config`.
- Offscreen rendering/viewer: `glutin`, `winit`, optional `egui`/`egui_glow`.
- Optional learned policies: `ort` (ONNX Runtime), only when M8 is attempted.

### 9.4 Build and check commands

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run -p simbot-cli -- doctor
cargo run -p simbot-cli -- sim-check
cargo run -p simbot-cli -- solve --seed 1
```

`scripts/check` runs the formatting, clippy, and test gates in one command.
Offline checks must not require network or a live DeepSeek key. Live API tests
are opt-in and read the key from `~/.config/simbot_deepseek_key`.

## 10. Testing and evaluation

### 10.1 Test layers

- **Unit tests (`simbot-core`)**: contracts, Singmaster parser, observation
  validation, plan validation, command compilation, key loading/redaction,
  skill preconditions, safety clamps, hand synergies, IK.
- **Simulation tests (`simbot-sim`)**: cube mass/inertia/dimensions, detent
  torque, seam/outer friction, 60 s rest stability, no spontaneous turns, zero
  cube actuators, zero fixture actuators, free joint present, robot home-pose
  stability, camera capture from exactly two eyes, no NaN.
- **DeepSeek tests**: local mock HTTP server, JSON schema rejection cases,
  recorded-response replay, retry/timeout handling, key redaction. Live tests
  are opt-in and never run by default.
- **Perception accuracy tests**: compare DeepSeek facelet observations against
  the simulator oracle on fixed test scenes. The oracle is used only to score
  the observation; it is never in the request.
- **Physical skill tests**: single face turns for all 18 moves, fixed short
  sequences (3-5 moves, used as test fixtures, not as a solver), contact
  force/penetration limits, drop rate, duration, retries.
- **End-to-end tests**: seeded scrambles, full solve loop, plan validity,
  replanning, recovery, safety trips, oracle final check, replay hash.
- **Optional tool-agent tests (M9)**: strict tool-schema and argument
  rejection, unknown/forbidden tool rejection, stale-observation checks,
  measured tool-result validation, deterministic budget and safety
  preemption, offline trace replay, and A/B comparison against the
  deterministic Task baseline.
- **No-cheat audit**: assert zero cube actuators, zero table actuators, no
  qpos/qvel writes during the solve segment, no kinematic pinning, no hidden
  forces, and no oracle input to the Task/DeepSeek path.

### 10.2 Metrics

- Cube physics: rest drift over 60 s, breakaway/kinetic torque, detent capture,
  maximum penetration, contact count, spontaneous turn count.
- Vision: 54-facelet accuracy, orientation accuracy, unknown/ambiguous rate,
  number of views required, per-face error breakdown.
- Planning: JSON validity, plan validity, moves per plan, confidence
  calibration, replan count, API latency, token usage.
- Manipulation: per-move success, sequence success, grip/regrasp success,
  drop rate, maximum contact force, maximum penetration, simulated time.
- End-to-end: solve rate, moves per solve, wall time, API calls, recoveries,
  safety trips, deterministic replay hash.
- Optional M9 tool agent: tool calls per solve, rejected/forbidden calls,
  observation freshness, recovery rate, context tokens, and comparison
  against the deterministic baseline.
- Honest reporting: failed and aborted runs are reported with their reason;
  no cherry-picking and no silent retries that hide failures.

## 11. Risks and mitigations

| Risk | Severity | Mitigation / gate |
| --- | --- | --- |
| Official DeepSeek API may not accept images | High | Live probe in M0/M1; local evidence says official endpoints are text-only; if rejected, stop and get user decision on split/alternate provider; never add local CV or solver |
| VLM facelet recognition or solve plans may be wrong | High | 3-6 clear views; separate observe/plan calls; strict validation; replan after each move; compare to oracle offline; iterate prompts/models; honest metrics; no deterministic fallback |
| Bimanual dexterous manipulation is research-grade | Very high | Start with simplified 5-finger hands and synergies; impedance control; staged M4/M5; passive table; optional learned skills in M8; report limitations honestly |
| Headless offscreen rendering may fail without a display | Medium | Test EGL/Mesa early; render from copied `mjData`; fallback to virtual display; viewer optional |
| MuJoCo version/ABI drift | Medium | Direct bindgen via pkg-config; pin host MuJoCo 4.1.0; log version; do not mix with `mujoco-rs` 3.17 or `bimanual-rubik` policies |
| Menagerie arm/hand assets not locally available | Medium | Vendor with licenses in M2 or use the custom arm/hand MJCF fallback; runtime never fetches assets |
| Scope creep into a product or hardware project | Medium | Milestones as exit gates; no hardware, no extra cameras, no fixture motors, no solver, no voice/UI in v1 |
| API cost/latency with slow replanning | Medium | Off-control-loop worker; one move per cycle initially; record/replay; batch moves only after evaluation |
| Rust FFI safety | Medium | Keep all `unsafe` in `simbot-sim::ffi`; one sim/control owner; copied snapshots; tests under Miri/ASan where practical |
| Contact tuning hides instability | Medium | Force/penetration guards, negative-control tests, no friction changes during solve, log all contact metrics |
| LLM tool-calling agent erodes real-time/safety layering | Medium | Optional M9 only; high-level semantic tools backed by deterministic Skill/Compiler/Safety; no raw motion/grip/distance tools; capability probe gate; deterministic Task baseline remains default |

## 12. Milestones

The full milestone files live under `docs/milestones/`. The index is
[`docs/milestones/README.md`](milestones/README.md).

| ID | Milestone | Exit gate |
| --- | --- | --- |
| M0 | Bootstrap and design baseline | Rust workspace builds and tests pass; CLI/doctor works; docs exist; no solver code |
| M1 | MuJoCo world and physical cube | Motor-free physical cube with realistic mass/friction/detents; physics tests pass; DeepSeek vision probe recorded |
| M2 | Humanoid upper body: two arms, two hands, two eyes | Stable robot; two hands; exactly two eye cameras; capture 3+ views |
| M3 | DeepSeek observation and solve-plan protocol | 3+ images -> validated observation + legal move plan; no local CV/solver; capability gate resolved (verified 2026-12-22) |
| M4 | Control, safety, and skill framework | 50 Hz loop, safety, skill manager, command compiler verified |
| M5 | Two-handed physical face turns and reorientation | All 6 faces turn physically; short fixed sequences; zero cheats (in progress: production `pick_cube`, brace hold, and `place_cube` verified; face turns pending) |
| M6 | DeepSeek-driven end-to-end physical solve | At least one full physical solve; every move from DeepSeek |
| M7 | Reliability, evaluation, and recovery | Batch evaluation with recovery, replay, honest metrics |
| M8 | Stretch: learned skills and speed | Optional learned skills/ONNX or speedups with no regressions |
| M9 | Optional: Task-layer high-level tool-calling agent | Probe-gated high-level tools only; measured A/B vs deterministic baseline; no safety regressions or low-level LLM motion tools |

## 13. Open decisions

1. **DeepSeek vision fallback (resolved 2026-12-22).** M1's live probe
   returned `image_input_supported` (HTTP 200) with the configured
   `deepseek-v4-flash` alias accepted as `deepseek-flash`. M3 reconciled
   `configs/deepseek.toml` to the listed `deepseek-flash` name, verified the
   probe with that name, and completed live fixed-scene observation/planning
   runs using the direct DeepSeek multimodal path. If a future endpoint
   rejects images, choose between a split vision provider + DeepSeek planner,
   a different multimodal provider, or a user-supplied DeepSeek multimodal
   endpoint. No local CV or deterministic solver will be added.
2. **Arm asset (resolved in M2).** No Menagerie checkout was available, so M2
   implemented the self-contained custom 7-DoF arm fallback
   (`assets/robots/simbot/arm_*.xml`); no third-party arm asset was vendored.
3. **Hand asset (resolved in M2).** Implemented custom `simbot_hand_v1`
   (five fingers, 16 DoF per hand, opposable thumb). Shadow Hand remains an
   optional later upgrade only if simulation cost and license review allow.
4. **MuJoCo target.** Host has 4.1.0; M2 was verified against 4.1.0. Upgrade
   to 4.2.x only as a deliberate version change with full regression and
   policy re-validation.
5. **Headless rendering (resolved in M2).** Host X11/Wayland EGL is
   unavailable in headless execution, while Mesa surfaceless EGL works. M2
   renders eyes offscreen from copied `mjData` snapshots with a surfaceless
   EGL context; the optional debug viewer uses winit/glutin.
6. **Key file permissions.** Recommendation is
   `chmod 600 ~/.config/simbot_deepseek_key`.
7. **Success targets.** M6 requires one complete physical solve. M7 initial
   target is at least 50% on 20 random scrambles, stretch 80%, with honest
   reporting; adjust only with user agreement and evidence.
8. **DeepSeek tool-calling support (M9 gate).** Not yet probed. M9 requires
   live evidence for OpenAI-compatible `tools` / `tool_calls` with strict
   argument validation, plus a workable vision feedback path. If unsupported
   or unreliable, skip M9 and keep the deterministic Task Layer; do not
   emulate an agent loop with raw motion tools or add local perception.

## 14. Glossary

- **Cubie / cubelet**: one of the 26 physical pieces of a 3x3 cube.
- **Facelet**: one of the 54 colored stickers.
- **Singmaster notation**: moves such as `U`, `R'`, `F2` for face turns.
- **Eye**: one of the robot's two RGB cameras, mounted in the head.
- **Stereo pair**: the left-eye and right-eye images captured together.
- **Passive table**: a static support surface with no actuators or moving
  parts.
- **Oracle**: simulator facelet extraction used only for tests and evaluation.
- **CubeObservation**: structured cube-state and orientation result from the
  vision model.
- **SolvePlan**: ordered list of Singmaster moves from the planner model.
- **RobotCommand / SkillGoal**: typed task-level request to the Skill Layer.
- **PolicyCommand**: per-tick desired input from Skill Layer to Control Layer.
- **StateSnapshot**: coherent, timestamped view of robot and cube physical
  state.
- **No-cheat truth rules**: constraints that forbid motors, qpos teleports,
  kinematic pinning, and oracle input to the planner.

## 15. References

Local references checked while writing this design:

- `PLAN.md` - original research draft and architecture source.
- `~/Public_Sources/mujoco/model/cube/README.md` and `cube_3x3x3.xml` -
  calibrated 3x3 cube model, detents, friction, 57 mm, 97.1 g.
- `~/Source/microduck` - single-writer control, safety, docs discipline, and
  simulation truth rules.
- `~/Source/microduck-rust-rl` - Rust MuJoCo FFI, offscreen camera, viewer,
  and 50 Hz loop patterns.
- `~/Source/mujoco-rs` - inspected; version 7.2.1 binds MuJoCo 3.17.0 and is
  not used for the MuJoCo 4.x runtime.
- `~/Public_Sources/DeepSeek-Reasonix` - local evidence that official DeepSeek
  endpoints are currently treated as text-only; live probe still required.
