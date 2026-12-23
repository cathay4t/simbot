# simbot Milestones

Status: M6 task layer started, physical solve blocked by M5, 2026-12-23
Design baseline: [../design.md](../design.md)

This directory contains the ordered milestones for simbot. Each milestone is
an exit-gated increment with concrete deliverables and measurable acceptance
criteria. The project is a learning project, so estimates and success targets
are goals, not promises; results must always be reported honestly.

## Status legend

- **Planned**: not started.
- **In progress**: work started; exit criteria not yet met.
- **Blocked**: waiting on a decision, asset, software, or external capability.
- **Done**: all exit criteria met and verified.

## Milestone map

| ID | Title | Depends on | Exit gate | Status |
| --- | --- | --- | --- | --- |
| [M0](M0.md) | Bootstrap and design baseline | - | Rust workspace builds; CLI/doctor works; docs baseline; no solver code | In progress (implementation verified; awaiting design acceptance) |
| [M1](M1.md) | MuJoCo world and physical cube | M0 | Motor-free calibrated cube; physics tests pass; DeepSeek vision probe recorded | Done (verified 2026-12-22) |
| [M2](M2.md) | Humanoid upper body: two arms, two hands, two eyes | M1 | Stable robot; two hands; exactly two eye cameras; capture 3+ views | Done (verified 2026-12-22) |
| [M3](M3.md) | DeepSeek observation and solve-plan protocol | M2, M1 probe | 3+ images -> validated observation and legal plan; no local CV/solver | Done (verified 2026-12-22) |
| [M4](M4.md) | Control, safety, and skill framework | M2 | 50 Hz loop, safety, skill manager, command compiler verified | Done (verified 2026-12-22) |
| [M5](M5.md) | Two-handed physical face turns and reorientation | M4 | All 6 faces turn physically; short fixed sequences; zero cheats | In progress (pad-grasp `pick_cube`, bimanual brace, and one-hand `place_cube` verified 2026-12-23; palm-cradle handoff and face turns pending) |
| [M6](M6.md) | DeepSeek-driven end-to-end physical solve | M3, M5 | At least one complete physical solve; every move from DeepSeek | In progress (task layer and replay scaffold; physical solve blocked by M5) |
| [M7](M7.md) | Reliability, evaluation, and recovery | M6 | Batch evaluation, recovery, replay, honest reporting | Planned |
| [M8](M8.md) | Stretch: learned skills and speed (optional) | M7 | Optional learned skills/speedups with no regressions | Planned |
| [M9](M9.md) | Optional: Task-layer high-level tool-calling agent | M7 | High-level tools only; probe-gated; measured A/B vs baseline; no safety regressions | Planned |

M8 and M9 are independent optional tracks after M7; neither is required for
v1.

## Rules

- A milestone starts only when its dependencies are Done or the user
  explicitly waives a dependency in writing.
- No milestone may introduce a deterministic Rubik's cube solver, a local
  color-recognition algorithm in the solve loop, a cube actuator, a motorized
  fixture, a qpos teleport, kinematic pinning, or extra perception cameras.
- LLM-facing tool calls, if introduced in M9, must be high-level semantic
  actions validated and executed by the deterministic compiler, skill, and
  safety layers. Low-level motion, grip, or range-measurement tools are
  forbidden in the autonomous solve loop; any raw debug/teleop controls must
  remain a separate, human-supervised mode.
- Acceptance evidence must be measured, reproducible, and recorded in the
  repository. Report failures and limitations with the result.
- If a gate fails (for example, DeepSeek rejects image input), stop and bring
  the decision to the user. Do not hide the failure or add a forbidden
  fallback.
- Update the status in this file and in the milestone file when work starts or
  finishes.
- A milestone is not Done while a known acceptance failure is unreported.

## Requirement traceability

| Requirement | Covered by |
| --- | --- |
| R1: overall design in `docs/design.md` | M0 |
| R2: robot with two hands and two eyes like a human | M2, M4, M5 |
| R3: MuJoCo only, no real hardware | M1, M2, all later milestones |
| R4: two hands solve a 3x3 Rubik's cube | M5, M6, M7 |
| R5: motor-free cube, arms-only changes, realistic friction/weight | M1, M5, M6 |
| R6: DeepSeek handles vision and solve plan from 3+ shots; no deterministic solver | M3, M6, M7, M9 (optional) |
| R7: milestones in `docs/milestones/M0.md` and later | This directory |

## Definition of done for v1

- M0 through M7 are Done, or any remaining gap is explicitly documented and
  accepted by the user.
- A motor-free 3x3 cube is solved in MuJoCo by the robot's two hands, using
  DeepSeek for vision recognition and solve planning from 3+ camera shots.
- The project contains no deterministic cube solver and no local CV in the
  solve loop.
- Every solve is reproducible from a seed and recorded API responses, with
  no cube or fixture actuators and no qpos edits during the solve segment.
- Success rates, failure modes, and limitations are reported honestly.
- M8 and M9 are optional and not required for v1.
