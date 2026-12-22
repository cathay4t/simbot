# simbot

simbot is a self-contained Rust learning project for a virtual robot that lives
only in MuJoCo. The target robot has a human-like upper body with two hands and
two eyes, and solves a 3x3 Rubik's cube by physically turning it. DeepSeek is
the only source of vision observations and solve moves; this repository must
never contain a local deterministic cube solver or local color-recognition
fallback.

Current milestone: **M1 - MuJoCo world and physical cube** (implemented and
verified 2026-12-22; M0 design-baseline acceptance remains tracked separately
in [docs/milestones/M0.md](docs/milestones/M0.md)). M1 provides the motor-free
calibrated cube, a passive table/floor scene, 500 Hz physics and state
snapshots, an isolated facelet oracle for tests/evaluation, `simbot sim-check`,
and the live `simbot probe deepseek` capability probe. It does **not** include
robot arms, hands, eyes, DeepSeek observation/planning, or manipulation yet;
those arrive in M2-M6. See [docs/milestones/M1.md](docs/milestones/M1.md) and
[docs/design.md](docs/design.md).

## M1 highlights

- `assets/cube/cube_physical.xml`: official MuJoCo 3x3x3 cube model with the
  six face motors and actuator section removed, a `cube_free` free joint on the
  core, 26 cubelets, 6 center hinges, 20 ball joints, 184 geoms, 1054 explicit
  contact pairs, 12 excludes, calibrated masses, official whole-cube inertia,
  outer friction, seam friction, and 90-degree detents retained.
- `assets/cube/scene.xml`: passive table with a high-friction rubber mat and a
  floor. No table or floor element has a joint, actuator, turntable, or moving
  part.
- `simbot-sim`: safe wrappers around the sole `unsafe` MuJoCo FFI boundary,
  500 Hz stepping, deterministic seeding (`DeterministicRng`), a minimal
  physical `StateSnapshot` (cube pose, velocity, center hinge angles, contacts,
  time), a no-cheat scene audit, a rest-stability runner, and an isolated
  test/evaluation facelet oracle.
- `simbot sim-check`: loads the configured scene, logs bodies, joints,
  actuators, contacts, and cube state, checks the motor-free/free-joint/passive
  contract, and steps 60 simulated seconds at 500 Hz by default.
- `simbot probe deepseek`: loads the key without printing it, lists models,
  sends a generated 64x64 PNG in an OpenAI-compatible `image_url` content
  block, classifies the result, and prints a redacted summary.

### DeepSeek vision probe result (2026-12-22)

`simbot probe deepseek` returned `image_input_supported` (HTTP 200, exit 0)
against `https://api.deepseek.com`. The models endpoint listed
`deepseek-flash` and `deepseek-v4-pro`; the configured
`deepseek-v4-flash` was not literally listed but was accepted and the response
reported `model: deepseek-flash`. The generated test image was processed (the
response reasoning described its quadrants), so the M3 vision gate is resolved
in favor of the direct DeepSeek multimodal path. Reconcile the configured
model name with the listed `deepseek-flash` before M3 live evaluation. No key
or account data is recorded in the repository. The host key file had mode
`0644`; `chmod 600 ~/.config/simbot_deepseek_key` is recommended.

## Requirements

- Rust 1.100 or newer with edition 2024 (`Cargo.toml` sets
  `rust-version = "1.100"`).
- MuJoCo 4.x development files discoverable through `pkg-config`
  (`mujoco.pc`, `mujoco/mujoco.h`, and `libmujoco`). The M1 verification run
  used MuJoCo 4.1.0.
- `clang` and `libclang` for bindgen.
- OpenGL and EGL libraries for later offscreen stereo rendering.
- A DeepSeek API key at `~/.config/simbot_deepseek_key` or at the path in
  `SIMBOT_DEEPSEEK_KEY_FILE` for live probing. Recommended permissions are
  `0600`; the loader warns (without failing) when permissions are wider.

## Workspace layout

```text
Cargo.toml                  workspace (edition 2024, MSRV 1.100)
configs/
  simbot.toml               simulation/viewer configuration (scene, seed, rates)
  control.toml              control and safety skeleton
  skills.toml               skill manifest skeleton
  deepseek.toml             DeepSeek API and budget configuration (no key)
assets/
  cube/
    cube_physical.xml       motor-free physical cube with free joint
    scene.xml               passive table/mat/floor scene including the cube
    assets/*.png            official cube textures (27 files)
    LICENSE                 upstream Apache-2.0 license
    NOTICE                  source commit, attribution, and modifications
crates/
  simbot-sim/               MuJoCo FFI, world/stepping, state, audit, oracle
  simbot-core/              config, key loader, redaction, DeepSeek probe
  simbot-cli/               `simbot` binary, doctor, sim-check, probe, logging
docs/
  design.md                 overall design baseline
  licensing.md              license and attribution record
  milestones/               M0-M8 exit-gated milestones
scripts/check               CI-ready formatting, lint, and test command
NOTICE                      third-party asset notices
```

`crates/simbot-sim/tests/fixtures/` contains test-only fixtures:
`cube_3x3x3_upstream.xml` (the upstream motorized model for torque calibration
only) and `pusher_scene.xml` (a passive bottom/middle-layer bracket plus
test-only rotary fingers to verify contact-driven face turns). Neither fixture
is referenced by a runtime scene.

## Checks and tests

The M1 offline check commands are:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Or run the wrapper offline:

```sh
CARGO_NET_OFFLINE=true scripts/check
```

`cargo test` uses no external network and requires no live DeepSeek key. Key,
redaction, config, probe, and physics tests are deterministic; the 60-second
rest-stability test takes a few seconds. One CLI mock-server test is marked
`#[ignore = "requires loopback socket permission"]` because this sandbox
denies loopback socket binding. When loopback is permitted, verify the real
HTTP transport and probe exit codes with:

```sh
cargo test -p simbot-cli --offline --test cli \
  probe_deepseek_mock_server_supported_and_rejected -- --ignored
```

## CLI

```sh
cargo run -p simbot-cli -- --help
cargo run -p simbot-cli -- doctor
cargo run -p simbot-cli -- sim-check
cargo run -p simbot-cli -- probe deepseek
```

### `doctor` (M0)

Reports the active `rustc`/`cargo` versions against the workspace MSRV, MuJoCo
runtime/header/pkg-config versions via FFI, `clang`/`libclang`, OpenGL, EGL,
DeepSeek key file presence and permission warnings (never the key), and
validation of the four config files. Exits 0 when required checks pass
(permission warnings are non-fatal), 1 otherwise.

### `sim-check` (M1)

Loads `configs/simbot.toml` (or `--config-dir <DIR>`), resolves the configured
scene, logs bodies, joints, actuators, contacts, and cube physical state, and
steps at 500 Hz. The default is 60 simulated seconds; `--seconds <SECONDS>`
overrides the duration for quick diagnostics. Exits 0 when all checks pass and
1 on failure.

Checks include:

- zero actuators and zero cube actuators, a free joint on the core, 26
  cubelets, 6 center hinges, 20 ball joints, and zero joints on the passive
  table/floor;
- 500 Hz physics (`timestep = 0.002`), 50 Hz control, 10 substeps, discrete
  integrator, and elliptic friction cone;
- cube mass about 97.1 g, 57 mm edge length, official whole-cube inertia
  `4.9947e-5 kg m^2`, 1054 contact pairs, and 12 excludes;
- 60-second rest stability, finite values, no spontaneous layer turns, and
  bounded drift/penetration.

Documented M1 rest bounds (`simbot_sim::stability_limits`): position drift
`<= 1.0 mm`, orientation drift `<= 0.5 deg`, cubelet rotation relative to the
core `<= 0.5 deg`, center hinge angle `<= 0.5 deg`, and maximum penetration
`<= 0.5 mm`.

The verified 60-second run (2026-12-22) observed: 30,000 steps; 30 bodies, 27
joints, 0 actuators; cube mass `97.060 g`, edge `57.000 mm`, inertia
`4.994704e-5 kg m^2`; maximum penetration `0.075813 mm`; maximum contact force
`0.505 N`; position drift `0.040417 mm`; orientation drift `0.0592 deg`;
maximum cubelet rotation `0.0105 deg`; maximum hinge angle `0.0007 deg`; all
values finite; `Result: PASS`.

### `probe deepseek` (M1)

Loads the key file without logging it, queries `GET <base-url>/models`, sends
a generated 64x64 PNG through an OpenAI-compatible `POST
<base-url>/chat/completions` image content block, and prints a redacted
summary. The key is redacted from details and from the final summary; request
authorization headers are never printed.

Exit statuses:

| Outcome | Exit code |
| --- | --- |
| `image_input_supported` | 0 |
| `image_input_rejected` | 3 |
| `network_or_auth_error` (including missing key) | 4 |
| Local config load error | 1 |

The probe uses `ureq` with rustls (ring provider) and honors standard proxy
environment variables (`HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY`/`NO_PROXY`).

### Later milestones

`run` (planned after M4/M5), `solve --seed <SEED>` (M6), and `eval` (M7) parse
their arguments, state that they are not implemented yet, make no
simulation/network call, and exit with code 2.

## Configuration and key handling

The config directory defaults to `configs/` and can be overridden with
`--config-dir <DIR>`. `configs/simbot.toml` points at
`assets/cube/scene.xml` for M1; M2 will switch to the robot scene under
`assets/robots/simbot/`. Unknown config fields are rejected.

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
[docs/licensing.md](docs/licensing.md) for source commit, modifications, and
attribution. Arm and hand assets are not vendored yet; M2 will select and
license them before use.
