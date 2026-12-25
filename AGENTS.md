# Repository Guidelines

Rust 2024 workspace for a MuJoCo-only, DeepSeek-driven Rubik's cube robot.
Treat `docs/design.md` and `docs/milestones/` (status in
`docs/milestones/README.md`) as authoritative; `PLAN.md` is a superseded draft
and `README.md` mixes current with historical milestone notes. LeRobot is a
possible external reference project for the optional M8 learned-skill
pre-study (`pick_rl_pan.md`).

## Hard constraints

- Never add a deterministic cube solver, local color/CV recognition in the
  solve loop, or silent DeepSeek fallback; validators reject bad plans but
  never repair or solve them. The simulator facelet oracle
  (`simbot-sim::oracle`) is for tests/evaluation only and must never enter
  prompts or planner inputs.
- During control/solve: zero `qpos`/`qvel` writes, zero cube/table/fixture
  actuators, no kinematic pinning, and no extra perception cameras beyond
  `eye_left`/`eye_right`. No-cheat counters are part of test evidence.
- `World::write_controls` is the sole actuator write path; `ControlRuntime`
  owns `mjData` on one thread. Cross-thread handoffs use `ControlHandle`
  latest-wins slots/bounded queues, never shared `mjData`.
- `simbot-core` must stay independent of MuJoCo/`simbot-sim`. Workspace lints
  deny `unsafe_code`; only `crates/simbot-sim/src/ffi.rs` allows it and exposes
  safe wrappers.

## Layout

- `crates/simbot-core/`: pure config/contracts/compiler/skill/safety/control/
  telemetry/state-hash logic, `deepseek` client/protocol/replay, and M6 `task`
  layer.
- `crates/simbot-sim/`: MuJoCo 4.x FFI (`build.rs` via pkg-config + bindgen),
  `World`, single-owner `ControlRuntime`, IK/policy, EGL cameras, viewer,
  oracle, scramble.
- `crates/simbot-cli/`: `simbot` binary/composition root; each command has a
  module (`observe.rs`, `run.rs`, `solve.rs`, `daemon.rs`, ...); integration
  tests in `tests/cli.rs`.
- `configs/` has four validated TOML files with `deny_unknown_fields`;
  `assets/` vendors cube/robot MJCF; `tests/recorded_deepseek/` holds synthetic
  replay fixtures; `scripts/check` is the quality gate.

## Build, test, and toolchain

- `scripts/check` runs `cargo fmt --all -- --check`,
  `cargo clippy --all-targets -- -D warnings`, then `cargo test`. Offline:
  `CARGO_NET_OFFLINE=true scripts/check`.
- Requires Rust 1.100+ (edition 2024), MuJoCo 4.x via `pkg-config` (`build.rs`
  rejects non-4.x), and `clang`/libclang for bindgen; if discovery fails set
  `PKG_CONFIG_PATH`, `MUJOCO_INCLUDE`, or `LIBCLANG_PATH`.
- Headless rendering/capture needs EGL 1.5 surfaceless support (Mesa llvmpipe
  works); `simbot view`/viewer needs X11/Wayland.
  `cargo run -p simbot-cli -- doctor` checks toolchain, FFI, graphics, configs,
  and redacted key status.
- Focused tests: `cargo test -p simbot-core <test>`,
  `cargo test -p simbot-sim <test>`,
  `cargo test -p simbot-cli --test cli <test>`. Fast smoke:
  `cargo run -p simbot-cli -- run --verify-replay`.
- Tests are offline and keyless (`tempfile` for dirs) and can run on localhost
  outside the `dev` VM. Two loopback mock-server tests are `#[ignore]` for
  socket permission (`-- --ignored` where allowed); two M5 cradle/turn tests in
  `m5_manipulation.rs` are intentionally `#[ignore]` with blocker messages—not
  regressions.

## Current state and gotchas

- M5 (physical layer turns/presentation) gates M6. Live `simbot solve` is
  intentionally blocked: it prints the M5 gate and exits 2 without calling
  DeepSeek or moving the robot. `simbot solve --replay <trace>` works offline,
  writes `trace.json` + images, and checks replay hashes, oracle, and no-cheat
  evidence. `simbot eval` is still an M7 placeholder (exit 2).
- Adding a `SkillKind` requires a matching `configs/skills.toml` entry and
  runtime/scripted-policy mappings; config validation requires every
  `SkillKind::ALL` entry.
- DeepSeek config is calibrated: `reasoning_effort = "disabled"` (thinking
  modes exhausted the JSON output budget before content) and
  `min_confidence = 0.50`; change only with re-measured evidence. Replay paths
  need no key.
- `simbot up` starts detached `simbot daemon`; `pick`/`down` use JSON mailboxes
  in the runtime dir (`--runtime-dir`, `$SIMBOT_RUNTIME_DIR`,
  `$XDG_RUNTIME_DIR/simbot`, or per-user temp). A latched safety fault rejects
  goals until `down`/`up`; runtime files and `captures/` are gitignored.

## Style, tests, and workflow

- `.rustfmt.toml`: 80 columns, reordered imports, edition 2024; Clippy runs
  with `-D warnings`. Config structs use `deny_unknown_fields`; error/log/report
  paths must redact secrets.
- Put unit tests inline in `#[cfg(test)]` modules and CLI integration tests in
  `crates/simbot-cli/tests/cli.rs`, using descriptive `snake_case` test names.
  Keep tests deterministic/offline and assert secrets never appear in
  debug/display/logs/output.
- Keep changes milestone-scoped; update `docs/milestones/README.md` and the
  relevant milestone file when status/evidence changes. Report failures and
  limitations honestly.
- Do not create commits unless the user asks. When committing: concise
  imperative sentence-case subject (no type prefix), wrapped body if needed,
  and `Signed-off-by:` (`git commit -s`).

## Security and configuration

- DeepSeek key comes from `~/.config/simbot_deepseek_key` or
  `SIMBOT_DEEPSEEK_KEY_FILE` (mode `0600` recommended; wider perms warn but
  continue). Never commit, print, or log it; `configs/deepseek.toml` has no
  key, and tracing/client metadata/reports redact it. Never commit live API
  responses or private account data; use synthetic fixtures in
  `tests/recorded_deepseek/`.
- `--config-dir <DIR>` overrides `configs/`. Follow `docs/licensing.md`,
  `NOTICE`, and `assets/cube/NOTICE` for vendored assets/API data.
