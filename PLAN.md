# simbot: 3x3 Rubik's Cube MuJoCo Learning Project

Status: draft plan, 2026-12-22
Scope: MuJoCo simulation only, separate from `microduck`
Architecture: self-contained layered design in Section 3

## 1. Goal, scope, and non-goals

simbot is a from-scratch learning project for building a complete robot
software stack around a 3x3 Rubik's cube in MuJoCo. It is not a product and
does not target real hardware. The goal is to learn how each layer works
together:

- State: coherent, timestamped snapshots of robot and cube state.
- Task: decide what to solve and plan legal cube moves.
- Skill: validate requests, sequence physical skills, track completion.
- Control: fixed-rate 50 Hz ONNX policy loop with safety and actuator writes.
- Perception (later): simulated camera observations and cube-state estimates.
- Safety: joint/contact limits, drop detection, watchdogs, sole writer rule.

The immediate goal is a 3x3 cube, ground-truth state first, scripted skills
first, and learned ONNX skills later. In-hand dexterous manipulation is a
stretch goal, not the first milestone.

Non-goals for v1:

- No real hardware, no sim-to-real claim, and no hardware calibration.
- No end-to-end RL from scratch on a 26-cubie contact model.
- No LLM or voice model in the real-time control loop.
- No hidden face actuators, qpos teleports, or kinematic pinning counted as
  a robot solve.
- No vision-only start; perception is added after the ground-truth loop works.
- No requirement to use dexterous hands before simpler robot setups work.

## 2. Existing 3x3 Rubik's cube + MuJoCo projects

### 2.1 Search method and verdict

I searched local source trees and the internet on 2026-12-22. Local sources
checked included `~/Source`, `~/Public_Sources`, and the MuJoCo source at
`~/Public_Sources/mujoco` (local version 4.2.1, commit `51684e91f`, which
contains `model/cube`). Internet checks used GitHub repository search and
README/source inspection for the strongest candidates.

Verdict: there is no drop-in project that gives simbot's complete target
stack (modern MuJoCo, 3x3 cube, physical robot contact, deterministic Skill
Layer, fixed-rate ONNX Control Layer, and a learning path).

There are strong reusable pieces:

- The official MuJoCo 3x3x3 cube model is directly usable as the cube asset.
- `Leo-Mrl/bimanual-rubik` is the closest modern end-to-end 3x3 solving
  reference, but it simplifies the cube to 3 bodies and pins MuJoCo 3.14.0.
- `Abdullah-Muz/Rubiknetic` and DeepMind's `mujoco_mpc` Rubik task are
  references for 26-cubie physics and physical validation, not drop-in bases.
- `openai/robogym` is the historical 3x3 + Shadow Hand + Kociemba reference,
  but it is archived and built on legacy `mujoco-py` and Python 3.7.
- Robot assets can come from MuJoCo Menagerie, respecting each asset's
  license.

### 2.2 Main candidates

| Project | License | What it provides | Fit for simbot | Use decision |
| --- | --- | --- | --- | --- |
| [Official MuJoCo cube model][mujoco-cube] | Apache-2.0 | Calibrated 3x3x3 model: 26 cubelets, 6 face motors, detents, 57 mm, 97.1 g | Cube physics only, no robot | Adopt directly as cube asset |
| [kevinzakka/mujoco_cube][kevin-cube] | Apache-2.0 | Original 3x3x3 MJCF and generator, MuJoCo >= 3.1 | Superseded by official calibrated model | Keep as upstream reference |
| [DeepMind MuJoCo MPC Rubik task][mujoco-mpc-rubik] | Apache-2.0 | C++ MPC task with 3x3 cube + Shadow Hand; removes face motors, adds free joint | Not a Python/ONNX/skill-layer base | Reference for physical cube + hand + MPC |
| [Leo-Mrl/bimanual-rubik][bimanual-rubik] | Apache-2.0 | 2 Allegro hands, 3-body cube, Kociemba, BC+DAgger, 50 Hz, 122/128 solves | Best modern full-stack reference; simplified cube, MuJoCo 3.14.0 | Study and borrow architecture, do not fork blindly |
| [Abdullah-Muz/Rubiknetic][rubiknetic] | Apache-2.0 | 2 xArm7 arms, 26-cubie M7 cube, contact-driven turns, strong validation | Research-heavy; no complete solve yet | Reference for physical cube and validation |
| [openai/robogym][robogym] | MIT (archived) | Shadow Hand + 3x3 internal-DoF cube, Kociemba, full-solve goals | `mujoco-py` 2.0.2.13, gym 0.15.3, Python 3.7-era | Historical reference; porting required |
| [duccuongvu/rubiks-cube-planning][duccuongvu] | No license declared | Robotiq 2F-85 + rotate table, BFS over 24 cube orientations | Table contact not simulated; cube kinematically pinned | Read-only planning reference |
| [dualarm-cube/cube-solver][dualarm] | MIT | Dual stepper rig, MuJoCo controller, YOLOv8 + KNN, Kociemba | Tied to a specific capstone rig | Reference for fixed-rig pipeline and vision |
| [realrushil/cuber][cuber] | No license declared | Dual UR5e + ACT/PPO/MJX, Kociemba, 2-body top-cap cube | Simplified cube and no license | Read-only ML pipeline reference |

### 2.3 Detailed notes on the strongest candidates

**Official MuJoCo cube model.** This is the best cube asset. The README in
`~/Public_Sources/mujoco/model/cube` describes a 57 mm, 97.1 g cube with
26 cubelets, 26 joints, 6 face motors, 184 geoms, and 1,054 explicit contact
pairs. It models internal drive, 90-degree detents, seam friction, corner
cutting, and approximately 0.17 N m breakaway torque and 0.10 N m kinetic
torque. It requires MuJoCo 3.17+ (local source is 4.2.1). It is not a robot
environment: the 6 face motors drive layers directly, so physical mode must
remove or disable them.

**Leo-Mrl/bimanual-rubik.** This is the strongest modern end-to-end solving
reference. It uses two Allegro hands, Kociemba, a 50 Hz policy, and a
scripted teacher followed by behavior cloning and DAgger. Its README reports
122/128 (95%) solved on 32 random 20-move scrambles, with 3 recoveries per
run and a scripted reseat. Important limits: the cube is 3 bodies on 2 hinges
(top, core/middle, bottom) rather than 26 physical cubies; it uses top/bottom
turns plus tips; it is simulation-only; and it pins MuJoCo 3.14.0 because its
teacher is tuned to that contact physics. This is an excellent architecture
reference but not a drop-in physical cube.

**Abdullah-Muz/Rubiknetic.** This project studies two xArm7 arms turning a
26-cubie M7 cube with ball joints and magnets through contact forces. Its
README reports 204/204 Phase 1 physics trials and 128/128 Phase 2 two-arm
turning trials, with strong negative controls and audits. At the time of
this plan it has no complete solve claimed, no vision gate, and Phase 4 is
incomplete. It is a valuable reference for physical cube modeling, contact
turning, force guards, and validation discipline, but it is too large and
research-heavy to use as the simbot base.

**DeepMind MuJoCo MPC Rubik task.** `mjpc/tasks/rubik` includes a 3x3 cube
model and a Shadow Hand in a C++ MPC task. Its patch removes the six cube
face motors and adds a free joint and cube pose/velocity sensors; a separate
transition model keeps position actuators only for scramble/goal simulation.
This is useful evidence that contact-driven face turns work with the official
cube model and a hand. It is C++/MPC oriented, not a Python/ONNX skill/control
stack for learning.

**OpenAI Robogym.** Archived in 2023, Robogym provides Shadow Hand Dactyl
environments with a 3x3 internal-DoF cube, a Kociemba wrapper, and face-solve
goal generation. Its setup pins `mujoco-py==2.0.2.13`, `gym==0.15.3`,
`pycuber==0.2.2`, and Python 3.7.4+. Its cube model is an internal-joint
abstraction, not the calibrated 26-cubie model. It is useful for reading
solver-to-goal mappings and environment structure, but not for running on
current MuJoCo.

### 2.4 Other projects checked and not used

- [TeaganLi/RubikCube-InHandManipulation][teaganli]: 2019 dexterous-hand
  work, TensorFlow, `mujoco-py`, non-commercial license. Outdated and not
  reusable as a base.
- [jianglongye/dexterous-astra][astra]: Wuji hands in MuJoCo, but only a
  scripted two-move demonstration and a learned `U F L` solve; no license.
- [BenmaoNeko/Luwu_SpiDexHand_RL][luwu]: Apache-2.0, MuJoCo/MJLab tasks for
  a specific Luwu hand; checkpoints are excluded and no full solve is shown.
- [Akame9/Bidexterous-Manipulation-of-Rubiks-Cube][akame]: two Shadow Hands
  with PPO experiments on single/two/three face turns; no full solve, no
  license.
- [vctr-dng/manip-rubiks][vctr]: Apache-2.0 tactile manipulation research,
  but the cube is 2x2x2, not 3x3.
- [1mach0/rcube-compiler][rcube]: MIT state-to-MuJoCo visualization with
  mocap bodies; not physics-based manipulation.
- [Evan715823/xhand-pro-cube-demo][xhand]: public replay assets for one
  fixed scramble, no blanket open-source license, and no runnable simulator.
- [pthangeda/cube-real2sim][real2sim]: MIT smart-cube mirror, not robot
  manipulation.

### 2.5 Build vs adopt decision

- Adopt: official MuJoCo cube XML/assets, Menagerie robot assets, and a
  cube solver package behind a local adapter.
- Build: State, Task, Skill, Control, Safety, and Perception layers. This is
  the learning goal.
- Reference: `bimanual-rubik` (skill/policy training and 50 Hz loop),
  `mujoco_mpc` (contact-driven cube + hand setup), `Rubiknetic` (validation),
  and `robogym` (solver-to-goal mapping).
- License care: copy only Apache-2.0/MIT/BSD-compatible code and include
  `NOTICE`/license files. Treat unlicensed repos as read-only references.
  `kociemba` is GPLv2; either make simbot GPLv2-compatible or run it in a
  separate process/CLI, or use the older MIT `pycuber` instead.

## 3. Architecture Design

This section is the self-contained architecture design for simbot. It keeps the
layered separation between slow planning, deterministic skill execution, and
fixed-rate control, and adapts the contracts to a 3x3 cube manipulation robot.

### 3.1 Overview and core principles

simbot separates high-level task planning, deterministic skill/reference
generation, and real-time low-level control.

Core principles:

- Slow, untrusted AI/planning never sits in the real-time control loop.
- High-level commands are typed intents/skills, not raw motor or joint commands.
- A deterministic Skill Layer validates requests, selects a policy, and produces
  smooth per-tick references.
- The Control Layer owns the fixed-rate loop, ONNX inference, safety checks, and
  actuator writes.
- State, control, and perception have explicit timing, staleness, and
  arbitration rules.
- Only the Control/Safety layer writes actuators.

```text
+---------------------- Task Layer (slow, off control loop) ----------------------+
| SolveCubeTask / optional voice-LLM front end                                   |
| Reads TaskObservation; calls CubePlanner; emits typed SkillGoal/Intent requests |
+------------------------------------+--------------------------------------------+
                                     | Intent (validated, TTL, state version)
                                     v
+---------------------- Skill Layer (deterministic executive) --------------------+
| SkillManager, preconditions, manipulation planner, policy router, completion    |
| Builds skill sequences; emits PolicyCommand per tick; reports SkillStatus       |
+------------------------------------+--------------------------------------------+
                                     | PolicyCommand + active skill/phase
                                     v
+---------------------- Control Layer (50 Hz, 20 ms period) ----------------------+
| Coherent StateSnapshot -> observation -> ONNX/scripted policy -> scale/filter   |
| -> safety check -> actuator write (sole writer)                                 |
+------------------------------------+--------------------------------------------+
                                     | actuator targets
                                     v
                         MuJoCo simulation (500 Hz physics)

Supporting:
  State Layer      : MuJoCo sensors/state -> timestamped StateSnapshot
  Perception Layer : simulated cameras -> PerceptionObservation (later)
  Safety Layer     : joint/contact/drop limits, watchdogs, stop/hold
  Offline training : PyTorch BC/DAgger/RL -> ONNX export + parity tests
```

In synchronous MuJoCo simulation, physics, snapshot, and control can run in one
deterministic loop. Keep the interfaces and layer boundaries intact so the same
design can later move to threads or hardware. Add threads only where they teach
the real system (policy loading, rendering, perception, real-time pacing).

### 3.2 Layer naming

| Short name | Full name | Standard equivalent | Main role |
| --- | --- | --- | --- |
| **Task Layer** | Task Planning / Cognitive Layer | Deliberative layer | Understand goals, optional AI/voice planning, emit typed skills |
| **Skill Layer** | Skill Management & Reference Layer | Executive layer | Validate, sequence skills, select policy, generate PolicyCommand |
| **Control Layer** | Real-Time Control Layer | Reactive layer | 50 Hz ONNX inference, filtering, safety, actuator writes |
| **State Layer** | Sensor & State Estimation Layer | Perception/estimation | Acquire state, filter/estimate, publish StateSnapshot |
| **Perception Layer** | Perception & Interaction Layer | Perception/HMI | Camera, mic, gamepad, network, perception requests |
| **Safety Layer** | Safety & Actuation Layer | Safety supervisor | Limits, drop/contact checks, watchdogs, sole actuator writer |

### 3.3 Task Layer

#### 3.3.1 Role

The Task Layer is responsible for:

- understanding the goal (solve the cube, scramble, status, optional voice),
- decomposing a goal into available skills,
- incorporating high-level state and perception results,
- replanning after failures or state changes.

The Task Layer may be a deterministic state machine, a classical planner, an
LLM, a VLA model, or a combination. In simbot v1 it is a deterministic
`SolveCubeTask`; `CubePlanner` (Kociemba) is deterministic and runs off the
control loop.

#### 3.3.2 Output contract

The Task Layer emits typed intents/skill calls, never motor commands or joint
angles. Example:

```json
{
  "call": "do_skill",
  "name": "solve_cube",
  "params": { "max_moves": 25 },
  "expected_result": "cube_solved",
  "priority": "user",
  "ttl_ms": 600000
}
```

A sequence example (for example, scramble then solve):

```json
{
  "call": "do_sequence",
  "steps": [
    { "name": "scramble_cube", "params": { "moves": 20 } },
    { "name": "solve_cube" }
  ]
}
```

If the Task Layer turns solver output into face moves, it still emits
skill-level calls such as `turn_face(face="U", turns=1)`, not joint targets or
actuator commands.

#### 3.3.3 Inputs to the Task Layer

The Task Layer receives a sanitized, high-level `TaskObservation`:

- sim/robot mode (normal, busy, faulted, reset),
- whether a skill is running or the robot is busy,
- active skill, phase, progress, and last result,
- cube state and solved flag (ground truth in sim, perception later),
- available skills and their capabilities,
- recent events, perception summaries, and safety events.

The Task Layer must not receive raw noisy sensor streams, and must not depend
on a specific control tick.

#### 3.3.4 Task observation and completion feedback

Completion detection belongs to the Skill Layer (using measured data from the
Control/State layers), not to the Task Layer.

Data sources:

1. State Layer -> `StateSnapshot` (high rate, raw/filtered state).
2. Skill Layer -> `SkillStatus` events (`accepted`, `running`, `done`, `failed`,
   `rejected`, progress).
3. Perception Layer -> `PerceptionObservation` (cube state, confidence, events).
4. Safety Layer -> fault and fault-clear events.

`TaskObservation` / `RobotStatus` (latest-wins snapshot plus optional events):

```text
TaskObservation {
    seq, timestamp,
    mode, busy, active_skill, active_phase,
    progress (0..1), elapsed_s,
    last_result: accepted | running | done | failed(reason) | rejected(reason),
    measured_evidence (target vs measured pose, cube state, face angles),
    latest_perception: [...],
    available_skills / preconditions,
    safety_events: [...]
}
```

Completion criteria are declared in each `SkillManifest` entry:

- `turn_face`: measured face angle within tolerance for N consecutive ticks,
  with no drop and no excess contact force;
- `grasp`: gripper closed and cube/contact detected;
- `reorient`: cube pose and face angles within tolerance and stable;
- `solve_cube`: logical cube state is solved and verified.

The Control Layer provides measured state/action/safety status every tick; the
Skill Layer evaluates the skill-specific completion condition and emits
`SkillStatus` (with measured values, timestamp, and state version). The Task
Layer reads the latest `TaskObservation` at its own rate and/or subscribes to
`completed`/`failed` events. It may use perception to verify a result, but the
deterministic "this skill finished" decision is the Skill Layer's completion
check.

```text
StateSnapshot + SkillStatus + PerceptionObservation + SafetyEvents
        -> TaskObservation builder
        -> Task Layer (latest snapshot / event stream)
```

#### 3.3.5 Constraints

- Runs asynchronously and slowly (hundreds of milliseconds to seconds).
- Never blocks the 50 Hz control loop.
- Never accesses actuators or writes motor targets.
- Never chooses arbitrary ONNX paths; policies come from a trusted manifest.
- Tolerates the absence of network/cloud; local fallback keeps the robot safe.
- Emits schema-validated, TTL-checked, precondition-checked requests.
- For ambiguous or low-confidence input, asks for clarification or does nothing.
- Risky or long actions require confirmation or explicit user authority.

#### 3.3.6 Voice / ASR pipeline (optional)

Voice input belongs to the Task Layer as an asynchronous request producer:

```text
microphone -> VAD -> ASR -> transcript + confidence
           -> intent parser / LLM with high-level state summary
           -> typed request -> bounded queue / latest-value slot
```

Voice has no "button release", so continuous commands need an explicit duration,
a dead-man TTL renewed by repeated commands, or a matching "stop". "Stop",
"halt", and pad/joystick input always override voice commands. In simbot v1 this
pipeline is optional; typed commands are enough for the first complete solve.

### 3.4 Skill Layer

The Skill Layer is the deterministic middle layer between Task requests and the
real-time controller.

#### 3.4.1 Responsibilities

1. **Validate requests**
   - schema/allow-list validation,
   - capability check (skill, robot, fixture, policy available),
   - parameter range clamping,
   - precondition check against current state (cube present, gripper free,
     arm at entry pose, not busy, not faulted),
   - TTL/freshness check,
   - priority and arbitration against the current command owner.

2. **Select a policy/skill from a trusted manifest**
   - Each manifest entry declares:
     - ONNX policy file or scripted policy id,
     - policy family/shape (for example `obs[1,N] -> actions[1,M]`),
     - kind (perpetual / episodic / one-shot),
     - action scale and output interpretation,
     - duration / chain / unwind behavior,
     - required entry pose,
     - command encoding,
     - required sensors or perception inputs.
   - The Skill Layer matches the request to the manifest; arbitrary paths from
     the Task Layer are rejected.

3. **Manage model loading and swapping off the real-time path**
   - Loading an ONNX session takes far longer than one 20 ms tick.
   - Loading happens on a background thread, or policies are preloaded, and the
     swap happens at a tick boundary in a safe state.
   - If a requested policy is not ready, the Skill Layer reports
     `loading`/`queued`; it does not block the Control Layer.
   - Policy swaps are refused while a motion is in flight unless the policy
     supports in-place carry-over.

4. **Generate the per-tick reference / PolicyCommand**
   - Convert a high-level skill (for example `turn U face 90 degrees`) into a
     phase/waypoint sequence: approach, pre-grasp, grasp, turn slowly in steps,
     hold/verify, release, reorient/unwind.
   - Generate smooth reference motion using deterministic trajectories (easing,
     rate limits, waypoint progress), not by asking an AI model every tick.
   - Encode the command in the exact form expected by the selected policy.
   - Manage transitions, completion criteria, timeouts, and failure/unwind
     behavior.

5. **Report status back to the Task Layer**
   - `accepted`, `running`, `done`, `failed`, `rejected(reason)`, progress, and
     measured completion state.
   - This feedback is what lets the Task Layer verify outcomes and replan.

#### 3.4.2 State feedback in the Skill Layer

The Skill Layer reads the same `StateSnapshot` as the Control Layer for semantic
decisions, but all final execution checks use the current snapshot at execution
time.

For smooth or blocked motion, the Skill Layer must:

- gate trajectory progress on measured state and contact,
- pause or slow down when the cube/gripper is blocked, held, or under external
  force,
- re-anchor the trajectory to the measured pose when released,
- resume the remaining planned waypoints at the designed speed,
- never skip ahead to a wall-clock position that was not physically reached.

In simbot terms: if a gripper is blocked during a face turn, hold the current
phase instead of advancing to the next face; after release, continue toward the
planned face angle from the measured pose. If the cube slips, detect it from
state/perception and replan from the measured cube state.

### 3.5 Control Layer

#### 3.5.1 Role and per-tick flow

The Control Layer is the fixed-rate controller that turns `(current state,
PolicyCommand)` into actuator targets.

```text
tick_start = now
snapshot   = latest coherent StateSnapshot
command    = active PolicyCommand / skill phase state
observation = build_observation(snapshot, command, last_action)
action     = policy.infer(observation)      # ONNX or scripted policy
targets    = scale(action)                  # manifest-defined mapping
targets    = filter(targets)                # optional smoothing; match training
targets    = safety.check_and_clamp(targets)
actuator_write(targets)                     # sole writer; MuJoCo data.ctrl
publish_status(telemetry)                   # non-blocking
check_deadline()
```

For simbot, a policy may output joint targets, joint deltas, or normalized
actions; the mapping is declared in the manifest. `PolicyCommand` is an input
to the observation and must not be added on top of the policy output afterward.

#### 3.5.2 Rules

- Fixed 50 Hz rate: 20 ms period, not 25 ms.
- Hard deadline handling: absolute scheduling with skip-on-miss behavior;
  never burst missed ticks.
- No blocking calls: no file I/O, network, model loading, IPC waits, or
  unbounded logging.
- No model loading or policy scanning in the tick.
- No dynamic allocation in the hot path when avoidable; reuse buffers.
- ONNX sessions are preloaded and warmed up before use.
- Only the Control Layer, through the Safety Layer, writes actuators.
- On missing/stale state: coast on the last good sample for a bounded number of
  ticks, then hold/limp/stop.
- On inference failure: hold safe targets and report degraded health.
- Count and expose achieved rate and missed ticks.
- In simbot, no `qpos` writes during a solve; physics substeps run inside the
  control tick and rendering runs off-loop.

#### 3.5.3 Action post-processing order

1. Scale/normalize to actuator or joint targets using the manifest mapping.
2. Apply optional low-pass/smoothing only if the policy was trained with it;
   filtering must match training.
3. Safety check:
   - reject non-finite targets and hold the current or safe pose,
   - clamp to actuator travel/velocity/force limits,
   - enforce action-rate limits and watchdogs,
   - handle stop/drop/fault overrides.
4. Write actuator targets.
5. Apply servo-level or simulation-level limits: current, torque, impact,
   contact force, and penetration guards.

### 3.6 Supporting layers and threads

#### 3.6.1 State Layer (sensor and state estimation)

- Owns sensor acquisition and state estimation.
- Publishes an immutable, timestamped, coherent snapshot.
- Never waits for consumers; consumers read the latest snapshot lock-free
  (double/triple buffer, sequence lock, or atomic swap).
- Includes sequence number, read timestamp, freshness/staleness indication.
- Handles read failures by keeping the last good data with its old timestamp;
  never fakes freshness.

Suggested snapshot fields (canonical contract in 3.7.4):

- sequence number and read timestamp, plus a fresh/stale flag;
- joint positions and velocities, actuator forces;
- end-effector poses and gripper states;
- cube state, pose, and velocity;
- contact state (free / contact / blocked / dropped).

In simbot, `MuJoCoStateProvider` fills this from `mjData`. In a future hardware
version, a sensor thread fills the same interface.

#### 3.6.2 Control Layer thread / simulation loop

- Runs the fixed-rate 50 Hz loop (or the required policy rate).
- Reads one coherent snapshot per tick and uses it for skill/request
  arbitration, `PolicyCommand`, and the ONNX observation.
- Runs ONNX inference, action scaling/filtering, safety checks, and actuator
  writes.
- Highest priority on hardware; pinned/isolated CPU where possible; RT
  scheduling if hard deadlines are required.
- Non-blocking poll of requests/events; no waiting on clients.
- In simbot, a synchronous MuJoCo loop is deterministic. Use a fast headless
  mode for training/eval and a paced realtime mode to measure deadlines.

#### 3.6.3 Perception & Interaction Layer

- Camera, microphone, gamepad, network, autonomous planner, health/telemetry,
  etc.
- Produce typed requests/targets, never direct motor commands.
- Continuous commands: latest-wins slot with timestamp and TTL.
- Discrete events: bounded queue, edge trigger, consumed once, with
  acknowledgement/result channel.
- Stale requests expire; a dead or slow perception thread must not leave the
  robot driving.
- Bounded queues and drop-on-lag; no backlog of old frames or commands.
- Heavy compute runs in separate processes/threads with lower priority and CPU
  isolation.
- In simbot, perception renders off the control loop and feeds
  `PerceptionObservation` to the Task/Skill layers, not the 50 Hz loop.

#### 3.6.4 Safety & Actuation bus ownership

When the same serial bus carries both sensor reads and motor writes:

- Do not have two threads independently access the bus concurrently.
- Either keep combined read+write inside the control tick (simple,
  deterministic) or use a dedicated bus owner/arbiter thread with explicit
  read/write scheduling and lock-free handoff.
- Avoid holding a mutex across a slow bus transaction in the control path.

In MuJoCo simulation, the equivalent rule is: one writer for `data.ctrl`, one
stepper for `mj_step`, no concurrent `qpos` edits, and no rendering inside the
control tick.

### 3.7 Shared data and interfaces

#### 3.7.1 Intent (Task Layer -> Skill Layer)

```text
Intent {
    id, created_at, ttl,
    priority,
    source (user/voice/pad/autonomy),
    kind (command/skill/sequence/stop),
    name,
    params (typed, validated),
    expected_result,
    state_version / read_at,
}
```

#### 3.7.2 PolicyCommand (Skill Layer -> Control Layer)

The command is the physical desired input to the policy:

```text
PolicyCommand {
    seq, skill_id, phase,
    target_ee_pose, target_gripper,
    target_face, target_turns, target_angle,
    desired_velocity,
    ttl_ticks,
}
```

Plus active skill/phase state for skills that need time windows, unwinding, or
policy-specific encoding. The command block is robot-specific: a different robot
may use a different block (for example twist/head/body/mouth), while the layer
contract stays the same.

#### 3.7.3 Observation (Control Layer -> Policy)

The observation is built from the current state plus the command:

- joint positions and velocities relative to home/reference,
- end-effector pose and gripper state,
- cube pose, cube face angles, and cube state,
- contact forces/tactile readings if available,
- previous policy action,
- command block (skill/phase/target),
- policy-family-specific fields.

The policy family determines the width and layout. The command block must
match the trained encoding and must not be added on top of the policy output
afterward.

#### 3.7.4 Core data contracts

```text
CubeState:
    cubies (26 permutation/orientation) or 54 facelets
    cube_pose (position + quaternion)
    face_angles
    solved: bool
    source: ground_truth | perception
    confidence: float

CubeMove:
    face in {U, D, L, R, F, B}
    turns in {1, 2, 3}   # 1=90 deg, 2=180 deg, 3=-90 deg
    notation: str        # e.g. "U", "U2", "U'"

StateSnapshot:
    seq, sim_time, read_at
    qpos, qvel, actuator_force, contacts
    ee_poses, gripper_states, joint_limits
    cube: CubeState, cube_vel
    stale: bool

TaskObservation:
    seq, timestamp, mode, busy, active_skill, active_phase
    progress, elapsed_s
    last_result: accepted|running|done|failed|rejected
    cube_state, solved, measured_evidence, latest_perception
    available_skills, safety_events

SkillStatus:
    skill_id, phase, state: accepted|running|done|failed|rejected
    progress, measured, reason, timestamp

SkillManifest:
    name, policy (scripted or .onnx), obs_schema, action_schema
    action_scale, control_hz, preconditions, entry_pose, exit_pose
    completion predicate, timeout_ms, fallback, retry_policy

PerceptionObservation:
    timestamp, cube_state, confidence, events
```

### 3.8 Timing and deadline budget

#### 3.8.1 Rates

| Component | Typical rate | Requirement |
| --- | --- | --- |
| State sampling / estimation | 100-1000 Hz | Latest coherent snapshot; sim physics 500 Hz |
| Control Layer / ONNX | 50 Hz | 20 ms worst-case deadline |
| Vision / audio / perception | 10-30 Hz | Asynchronous, bounded latency |
| Battery / thermal / health | 1 Hz | Off control path |

#### 3.8.2 Per-tick budget example (measure on the target machine!)

| Stage | Illustrative budget |
| --- | --- |
| State snapshot + skill update | 1-3 ms |
| Observation build + ONNX inference | 1-5 ms |
| Action scale + filters + safety | < 0.5 ms |
| Actuator write + physics substeps | 1-5 ms |
| Scheduling jitter / margin | remainder |
| **Total deadline** | **20 ms** |

The exact numbers must be measured for the target machine. In headless
simulation, physics plus policy must fit in the same logical budget even when
the loop is not paced to wall time.

#### 3.8.3 Ensuring deadlines

- Use an absolute-time schedule (monotonic deadline timer; skip missed ticks
  instead of bursting).
- Priority/affinity: control thread highest, perception lower; avoid CPU
  starvation.
- Avoid locks, allocation, logging, file/network I/O in the tick.
- Keep model sessions warm; no loading in the tick.
- Measure p99 and maximum per-phase latency on the target machine; stress test
  with perception/network load.
- On overrun: skip missed ticks, do not burst; increment missed counter; degrade
  safely.
- On a non-RT Linux kernel, deadlines are designed margins, not hard guarantees.
  For hard RT, use a real-time kernel/RTOS and validate worst-case execution
  time.

### 3.9 Safety, arbitration, and failure behavior

#### 3.9.1 Priority

```text
Safety / fault / stop / hold
  > fresh user/pad/voice stop or command
  > active skill
  > autonomous / perception request
  > idle / hold / home behavior
```

- Only the Skill Layer arbitrates; Safety always overrides.
- Continuous user commands have a dead-man timeout.
- Stop/cancel always preempts.
- The Task Layer is untrusted and cannot bypass Skill Layer validation or
  Safety.

#### 3.9.2 Failure handling

| Failure | Expected behavior |
| --- | --- |
| Sensor/state read fails | Keep last good snapshot with old timestamp; coast up to N ticks; then hold/stop |
| State thread or sim stalls | Control sees stale age and degrades |
| Control tick overruns | Skip tick, no burst; count missed; degrade safely |
| ONNX inference fails or NaN | Hold safe pose, report degraded health |
| Perception/UI dies | Requests expire; fall back to hold/idle; local stop remains usable |
| Policy load fails | Keep previously working policy; report failure |
| Contact/overcurrent/overheat/impact | Limits + impact guard + health; persistent fault stops/holds |
| Cube drop or physics instability | Drop detection stops motion, reports failure, restores safe state |
| Fall/pickup on hardware | Safety state machine overrides normal control; in sim, stop/reset |

### 3.10 Simulation modes and truth rules

Define modes explicitly and never mix their results:

- `logical`: no physics; unit tests for cube moves, solver, skill manifests.
- `assisted_cube`: official cube with 6 face motors enabled; used to test state
  extraction, solver mapping, and the Control loop. Never reported as a robot
  solve.
- `physical_tier_a`: face motors removed; one robot arm + gripper + motorized
  cube fixture/rotate table; contact-driven layer turns. Counts as a physical
  robot solve with a fixture.
- `physical_tier_b`: face motors removed; two robot arms + grippers; holds,
  turns, handoffs, and reorientation without a rotate table.
- `dexterous_stretch`: Allegro/Shadow hands in-hand; optional research goal.

A run counts as a physical solve only if:

- no `qpos` writes are used during the solve segment;
- the cube has no face actuators in the scene;
- every layer turn comes from robot contact;
- cube state is extracted from physics (and later verified by perception);
- resets and scrambles are logged and happen outside the solve segment.

### 3.11 Worked examples

#### 3.11.1 Solving a Rubik's cube

```text
1. State/Perception:
     physics ground truth (v1) or camera perception (later)
     -> cube state and cube pose.

2. Task Layer:
     TaskObservation + goal "solve the Rubik's cube"
     -> CubePlanner (Kociemba) -> legal face-move sequence
     -> typed skill calls (e.g. turn_face), not motor commands.

3. Skill Layer:
     checks cube present, robot ready, policy available, preconditions;
     selects scripted or ONNX policy from the manifest;
     expands each face move into physical phases:
       approach -> pre-grasp -> grasp -> turn slowly -> hold/verify
       -> release -> reorient/reseat
     emits PolicyCommand each tick;
     returns progress and SkillStatus to the Task Layer.

4. Control Layer:
     StateSnapshot + PolicyCommand -> observation -> ONNX/scripted policy
     -> scale -> filter -> safety -> actuator write.

5. After each move:
     extract cube state from physics (and later perception);
     verify the move; on failure, replan from the measured cube state.
```

Notes:

- The cube solver is classical (Kociemba); the LLM is optional and is not needed
  for solving.
- High-level plans must be verified against measured state after each physical
  step.
- Multi-step manipulation needs skill feedback, failure detection, and
  unwind/retry logic.

#### 3.11.2 Blocked motion and external force pattern

This generalizes the idle-motion lesson from the previous microduck design:

```text
1. State Layer publishes current positions, velocities, and contact state.

2. Skill Layer state machine:
   - maintains a waypoint/phase sequence (target pose, travel time, hold time),
   - advances active progress only while the motion is not blocked and tracking
     is acceptable,
   - pauses/holds if blocked or under external force,
   - on release, re-anchors from the measured pose and resumes the current
     waypoint at the designed speed,
   - never skips ahead to a later wall-clock position.

3. PolicyCommand carries the current desired target.

4. Control Layer:
   - builds observation from current state + command,
   - runs ONNX -> actions -> scale/filter/safety -> actuators.
```

If a hand or fixture holds the cube during a turn, the Skill Layer pauses the
turn; on release, it continues slowly toward the planned face angle instead of
snapping to a later wall-clock target.

#### 3.11.3 Voice command (optional)

```text
Mic thread:
  audio -> VAD -> ASR -> transcript + confidence

Task Layer:
  transcript + TaskObservation
  -> structured intent, e.g. {"solve_cube": true}
     or {"scramble_cube": {"moves": 20}}
  -> schema-validated, TTL-bearing request

Skill Layer:
  state/precondition check
  -> deterministic skill sequence / policy selection
  -> PolicyCommand

Control Layer:
  StateSnapshot + PolicyCommand -> ONNX/scripted policy
  -> scale/filter/safety -> actuators
```

Rules:

- Voice runs off the real-time path.
- Low confidence or ambiguous wording -> ask for clarification or do nothing.
- Unknown/unsupported actions are refused with a reason.
- Continuous voice motion needs a duration/TTL or a stop command.
- Stop/pad/safety always preempts voice.

### 3.12 Anti-patterns to avoid

- Letting the LLM/VLA output joint angles, motor voltages, or arbitrary ONNX
  paths.
- Loading or unloading ONNX models inside the 50 Hz control tick.
- Blocking the control loop on network, speech, perception, logging, or IPC.
- Using unbounded request queues or replaying stale commands.
- Using raw noisy sensor feedback directly to generate the desired pose every
  tick.
- Letting the policy output be added on top of the command (double control).
- Having two threads access the same actuator/sensor bus without arbitration.
- Treating a skipped/blocked motion as a wall-clock target the robot must catch
  up to quickly.
- Using a safety clamp as the only mechanism for handling external force or
  blocked joints.
- In simbot: using `qpos` teleports, hidden face motors, or kinematic pinning as
  a "solve"; putting vision in the 50 Hz loop; mixing assisted and physical
  results.

### 3.13 Architecture summary

1. **Task Layer** (Cognitive/Deliberative): slow, asynchronous, untrusted high-
   level planner/VLA/voice interface; outputs typed intents/skill calls and
   receives TaskObservation feedback.
2. **Skill Layer** (Executive): deterministic skill manager, validator, policy
   router, and reference generator; checks state/preconditions, selects a
   manifest skill/policy, generates smooth PolicyCommand/waypoints, handles
   pauses/re-anchoring/transitions, and reports status.
3. **Control Layer** (Reactive): fixed-rate 50 Hz ONNX/scripted controller;
   builds observation from a coherent StateSnapshot and PolicyCommand, runs
   inference, scales/filters/safety-checks actions, and writes actuators.
4. **Supporting layers**: State Layer (timestamped snapshots), Perception Layer
   (camera/mic/UI requests), Safety Layer (limits/watchdogs/sole writer),
   Offline training (PyTorch -> ONNX + parity tests).

This keeps real-time safety and determinism in the Control Layer, makes behavior
predictable and testable, and lets AI or voice handle high-level understanding
without compromising the 20 ms control deadline.

## 4. Cube and robot modeling plan

### 4.1 Cube model

Copy the official model from `~/Public_Sources/mujoco/model/cube/` into
`simbot/assets/cube/` together with its assets and license/attribution. Keep
three variants:

- `cube_assisted.xml`: the official model with face motors enabled, used for
  calibration and state-extractor tests.
- `cube_physical.xml`: remove the 6 face motors, add a free joint (or attach
  the cube to a fixture) and pose/velocity sensors, following the pattern in
  `mujoco_mpc/mjpc/tasks/rubik/cube_3x3x3.xml.patch`.
- `cube_transition.xml`: position-controlled face joints for generating
  scrambles and reference states; never used as the physical solve model.

State extraction must read the simulation state, not replay issued commands.
Read the cube root pose and the 26 cubelet transforms (or the 6 hinge and
20 ball joint states), map them to the 26 cubies and 54 facelets, and verify
against the logical cube after thousands of legal move sequences. Track the
cube's pose and face angles separately from the logical state.

### 4.2 Robot tiers

Tier A (first complete solve): one 7-DoF arm (xArm7 or Panda) with a Robotiq
2F-85 gripper and a motorized fixture/rotate table. The arm picks, places,
grasps, and turns; the fixture presents faces. This avoids dexterous hands
and handoffs while still exercising real contact, state extraction, skills,
and safety.

Tier B (target physical solve): two 7-DoF arms with parallel-jaw grippers and
a fixed stand. One arm stabilizes while the other turns; handoffs and
reorientation happen without a rotate table. This is closer to a real
Rubik's cube robot and removes the fixture shortcut.

Tier C (stretch, research): dexterous hands (Allegro or Shadow Hand) turning
layers in-hand. Use only after Tier A/B work and after reading `bimanual-rubik`
and `mujoco_mpc` in detail.

Why not start with dexterous hands? Contact-rich in-hand turning is the
hardest part of the problem. `bimanual-rubik` needed a scripted teacher,
many DAgger rounds, and a scripted reseat to reach 95% on a simplified cube;
`Rubiknetic` still has no complete solve. Simpler arms and fixtures teach the
same layered architecture with far less contact risk.

### 4.3 Robot assets and licenses

Use MuJoCo Menagerie as the source for candidate robots and record each
asset's license in `simbot/NOTICE`:

- `ufactory_xarm7` (BSD-3-Clause per Menagerie)
- `franka_emika_panda` (Apache-2.0 per Menagerie)
- `robotiq_2f85` (BSD-2-Clause per Menagerie)
- `wonik_allegro` and `shadow_hand` (per-asset licenses; verify before use)

Do not bundle third-party meshes without their license files.

## 5. Technology stack and repository layout

Recommended stack:

- Python 3.12.
- MuJoCo 4.2.x, pinned to one tested version. The local reference source is
  4.2.1 (`51684e91f`). Do not mix with `bimanual-rubik`'s MuJoCo 3.14.0
  policies unless reusing that project's exact environment.
- NumPy and SciPy for math, transforms, and IK helpers.
- Cube solver: `kociemba` (fast, GPLv2) or `pycuber` (MIT, older). Put both
  behind a `CubeSolver` protocol; `kociemba` is the default for learning,
  with the license consequence documented.
- `onnxruntime` for Control Layer inference; PyTorch only for offline
  training and ONNX export.
- `pytest` and `ruff` for tests and style.
- Optional later: MuJoCo Warp / MJX for GPU training, `rsl_rl` or a small
  custom trainer if RL is needed.
- Rust alternative: `~/Source/mujoco-rs` (mujoco-rs 7.2.1 + MuJoCo 3.17.0)
  is available, but Python is a better fit for the first learning version
  because of PyTorch, ONNX, and the cube/robot example ecosystem.

Synchronous sim does not need threads. Keep layer interfaces clean and add
threads only where they teach the real design (policy loading, rendering,
perception, real-time pacing). For a real-time test, run the same layers
with a paced loop and measure deadlines.

Repository layout:

```text
simbot/
  PLAN.md
  README.md
  pyproject.toml
  configs/
    scenes.yaml
    skills.yaml
    control.yaml
  assets/
    cube/          # official cube XML, assets, LICENSE, NOTICE
    robots/        # Menagerie assets and their licenses
  src/simbot/
    task/          # SolveCubeTask, TaskObservation, optional voice/LLM
    skill/         # SkillManager, manifest, manipulation planner, completion
    control/       # 50 Hz loop, observation builder, ONNX/scripted policies
    state/         # StateSnapshot, state provider, cube-state extractor
    safety/        # limits, drop/contact/watchdog checks
    sim/           # MuJoCo scene loading, stepping, deterministic seeding
    cube/          # 3x3 logic, Singmaster moves, CubeSolver adapter
    perception/    # simulated cameras and cube-state estimation (later)
    training/      # PyTorch BC/DAgger/RL and ONNX export/parity
  scripts/
    hello_cube.py
    run_assisted_solve.py
    run_tier_a_solve.py
    evaluate.py
    train_skill.py
  tests/
    test_cube_logic.py
    test_cube_model.py
    test_control_loop.py
    test_safety.py
    test_skill_manifest.py
    test_onnx_parity.py
  docs/
    architecture.md
    research.md
```

## 6. Phased roadmap

Estimates assume part-time work and a first-time robotics/RL learning curve.
They are targets, not promises.

### Phase 0: Bootstrap (1-2 days)

Deliverables:

- Create the package, `pyproject.toml`, configs, and test skeleton.
- Copy the official cube model and licenses; document the MuJoCo version.
- `scripts/hello_cube.py`: load the cube, step 1,000 times, assert no NaNs,
  log bodies/joints/actuators/contacts.

Acceptance: reproducible headless run and passing `pytest`.

### Phase 1: Cube logic and solver (2-4 days)

Deliverables:

- `CubeState` with 26 cubies and 54 facelets, Singmaster moves and inverses,
  `is_solved()`, scramble generator, and serialization.
- `CubeSolver` adapter around Kociemba (and optional `pycuber` backend).
- Unit tests and 10,000 random-scramble solve checks.

Acceptance: 10,000/10,000 logical scrambles solve correctly; move parser and
inverse tests pass; no dependence on MuJoCo in this module.

### Phase 2: Official cube model and state extraction (3-6 days)

Deliverables:

- `cube_assisted.xml` loaded in MuJoCo with 500 Hz physics and 50 Hz control.
- `CubeStateExtractor` mapping cubelet poses/joints to `CubeState`.
- Tests for 90-degree detents, breakaway torque, rest stability, and known
  face-move sequences.

Acceptance: commanded face turns settle on detents; extracted facelets match
the logical cube for all 18 face moves and 1,000 random sequences; cube
remains stable for 60 simulated seconds; no spontaneous turns.

### Phase 3: Control Layer, Safety, and ONNX plumbing (3-5 days)

Deliverables:

- `StateSnapshot`, `PolicyCommand`, `Policy` interface (`ScriptedPolicy` and
  `OnnxPolicy`), observation builder, action scaling/filtering, safety clamp.
- 50 Hz control loop in fast and real-time modes; telemetry for tick time.
- A tiny ONNX model (or exported baseline) to verify shapes and parity.

Acceptance: deterministic replay; ONNX output matches PyTorch within 1e-5;
injected NaN/limit/drop faults trigger safe hold; control loop meets budget
in headless mode and reports p99 in real-time mode.

### Phase 4: Scripted skills and Tier A physical solve (2-4 weeks)

Deliverables:

- Skill manifest, SkillManager, preconditions, completion predicates, timeouts,
  and `SkillStatus`.
- Manipulation planner for face selection, grasp pose, arm trajectory, and
  fixture rotation; IK and collision checks.
- Scripted skills: `approach`, `grasp`, `turn_face`, `release`, `reorient`,
  `reseat` (if needed).
- Tier A scene: one arm + gripper + motorized cube fixture, physical cube
  (no face motors).

Acceptance: 20 random 20-move scrambles; target at least 80% solved without
drops, qpos teleports, or face actuators; measured cube state matches final
logical state; log contact forces and solve time.

### Phase 5: Learned ONNX skills (2-4 weeks)

Deliverables:

- Scripted expert rollouts for one skill (e.g. `turn_face`).
- PyTorch BC + DAgger training, domain randomization, ONNX export, parity
  test, and manifest entry.
- Skill Layer selects between scripted and learned policies with safe
  fallback; policy loading happens off the control tick.

Acceptance: learned skill meets or beats scripted success on held-out seeds;
full solve still meets Phase 4 criteria; ONNX model is small and runs within
the control budget.

### Phase 6: Perception and verification (1-2 weeks)

Deliverables:

- Simulated camera views rendered off the control loop.
- Cube-state estimator (colours, cubelet pose, or marker-assisted first
  version) and confidence score.
- `PerceptionObservation` feeding Task Layer and optional Skill completion.

Acceptance: >=95% 54-facelet accuracy on controlled scenes; low-confidence
estimates never count as solved; full solve starting from perceived state and
verified by perception.

### Phase 7: Task Layer and evaluation (1-2 weeks)

Deliverables:

- Deterministic `SolveCubeTask`: reads `TaskObservation`, calls `CubePlanner`,
  emits `SkillGoal`s, replans from measured/perceived cube state on failure.
- Optional voice/LLM front end emitting typed `Intent` objects with TTL and
  schema validation; never writes motors and never runs in the control loop.
- Evaluation script for 100 random scrambles and deterministic logs.

Acceptance: end-to-end `scramble -> solve` run; failure recovery logs;
reproducible replay from seed + command log.

### Phase 8: Tier B and stretch goals (multi-month, optional)

- Remove the rotate table and use two arms + grippers with handoffs.
- Add learned skills for reorientation and regrasp.
- Optional Tier C dexterous hands, following `bimanual-rubik` and `mujoco_mpc`.

This phase is research-grade. Do not let it block the completion of Phases
0-7.

## 7. Evaluation and metrics

- Logical cube: 10,000 random scrambles; 100% solved; move parser/inverses.
- Cube physics: rest drift over 60 s, breakaway/kinetic torque, detent capture,
  maximum penetration, contact count, no spontaneous layer turns.
- State extraction: exact match against logical cube for 1,000+ sequences;
  no dependence on issued commands.
- Control: per-stage p50/p95/p99 tick time, missed ticks, ONNX parity,
  safety fault injection.
- Skills: success rate, drop rate, max contact force, max penetration, time,
  number of retries.
- End-to-end: 100 random scrambles (10 and 20 moves): solve rate, moves per
  solve, simulated time, wall time, recoveries, safety trips, deterministic
  replay hash.
- Perception (if enabled): 54-facelet accuracy, unknown rate, calibration,
  and end-to-end solve rate with perceived state.

Suggested milestone thresholds:

- v0.1: logical cube 100%; assisted cube 100% on 20-move scrambles.
- v0.5: Tier A scripted physical solve >= 80% on 20 scrambles; zero drops
  or safety violations; no kinematic pinning or face actuators.
- v1.0: Tier A or B >= 90% on 100 scrambles (stretch 95%), with at least one
  learned ONNX skill, deterministic replay, and 20 ms control deadline met.

## 8. Risks and mitigations

- Contact instability: use the calibrated official cube, 2 ms physics, small
  gripper forces, compliant contacts, and force/penetration guards. Start
  with assisted cube and Tier A before in-hand.
- MuJoCo version drift: pin one version; official cube needs 3.17+; other
  projects pin 3.14.0. Never mix tuned policies and a different engine
  version.
- Scope creep: full contact-rich 3x3 solving is research-grade. Enforce the
  tier milestones and define "assisted" vs "physical" results explicitly.
- ONNX/control latency: keep policies small, fixed-shape, prewarmed, and
  off-loop for loading; measure per-stage budgets on the target machine.
- Licensing: prefer Apache-2.0/MIT/BSD assets; include NOTICE; avoid copying
  unlicensed repositories; document the GPLv2 consequence of `kociemba`.
- Perception/LLM distraction: keep ground truth and scripted Task Layer for
  v1; treat perception and LLM as optional front ends.
- Overfitting to one scramble: evaluate held-out seeds and randomized cube
  state, friction, mass, and initial pose; include recovery tests.
- Unrealistic "solved" claims: reject qpos teleports, face motors, kinematic
  pinning, and wall-clock-only progress in acceptance tests.

## 9. Definition of done for v1

- A 3x3 Rubik's cube is scrambled and solved in MuJoCo using physical robot
  contact, with no face actuators and no qpos edits during the solve.
- Cube state is extracted from physics and checked after every move.
- Task, Skill, Control, State, and Safety layers exist with clear interfaces;
  the Task Layer never writes actuators.
- Control runs at 50 Hz with a measured 20 ms budget; policies are fixed-shape
  ONNX sessions or scripted fallbacks; model swap is off the control tick.
- At least one learned ONNX skill is used in the end-to-end solve.
- Results are reproducible from a seed and logged command/state trace.
- The plan/README states limitations honestly (simulation only, fixture use,
  success rate, failure modes).

## 10. Research sources (checked 2026-12-22)

Local sources:

- MuJoCo source and cube model: `~/Public_Sources/mujoco/model/cube`
  (local version 4.2.1, commit `51684e91f`).
- Rust bindings: `~/Source/mujoco-rs` (mujoco-rs 7.2.1 + MuJoCo 3.17.0).

Internet sources:

- [Official MuJoCo cube model][mujoco-cube]
- [kevinzakka/mujoco_cube][kevin-cube]
- [DeepMind MuJoCo MPC Rubik task][mujoco-mpc-rubik]
- [Leo-Mrl/bimanual-rubik][bimanual-rubik]
- [Abdullah-Muz/Rubiknetic][rubiknetic]
- [openai/robogym][robogym]
- [duccuongvu/rubiks-cube-planning][duccuongvu]
- [dualarm-cube/cube-solver][dualarm]
- [realrushil/cuber][cuber]
- [TeaganLi/RubikCube-InHandManipulation][teaganli]
- [jianglongye/dexterous-astra][astra]
- [BenmaoNeko/Luwu_SpiDexHand_RL][luwu]
- [Akame9/Bidexterous-Manipulation-of-Rubiks-Cube][akame]
- [vctr-dng/manip-rubiks][vctr]
- [1mach0/rcube-compiler][rcube]
- [Evan715823/xhand-pro-cube-demo][xhand]
- [pthangeda/cube-real2sim][real2sim]
- [MuJoCo Menagerie][menagerie]
- [kociemba on PyPI][kociemba-pypi]
- [pycuber on PyPI][pycuber-pypi]
- [ONNX Runtime][onnxruntime]

[mujoco-cube]: https://github.com/google-deepmind/mujoco/tree/main/model/cube
[kevin-cube]: https://github.com/kevinzakka/mujoco_cube
[mujoco-mpc-rubik]: https://github.com/google-deepmind/mujoco_mpc/tree/main/mjpc/tasks/rubik
[bimanual-rubik]: https://github.com/Leo-Mrl/bimanual-rubik
[rubiknetic]: https://github.com/Abdullah-Muz/Rubiknetic
[robogym]: https://github.com/openai/robogym
[duccuongvu]: https://github.com/duccuongvu/rubiks-cube-planning
[dualarm]: https://github.com/dualarm-cube/cube-solver
[cuber]: https://github.com/realrushil/cuber
[teaganli]: https://github.com/TeaganLi/RubikCube-InHandManipulation
[astra]: https://github.com/jianglongye/dexterous-astra
[luwu]: https://github.com/BenmaoNeko/Luwu_SpiDexHand_RL
[akame]: https://github.com/Akame9/Bidexterous-Manipulation-of-Rubiks-Cube
[vctr]: https://github.com/vctr-dng/manip-rubiks
[rcube]: https://github.com/1mach0/rcube-compiler
[xhand]: https://github.com/Evan715823/xhand-pro-cube-demo
[real2sim]: https://github.com/pthangeda/cube-real2sim
[menagerie]: https://github.com/google-deepmind/mujoco_menagerie
[kociemba-pypi]: https://pypi.org/project/kociemba/
[pycuber-pypi]: https://pypi.org/project/pycuber/
[onnxruntime]: https://github.com/microsoft/onnxruntime
