# simbot

simbot is a self-contained Rust learning project for a virtual robot that lives
only in MuJoCo. The target robot has a human-like upper body with two hands and
two eyes, and solves a 3x3 Rubik's cube by physically turning it. DeepSeek is
the only source of vision observations and solve moves; this repository must
never contain a local deterministic cube solver or local color-recognition
fallback.

Current milestone: **M0 - Bootstrap and design baseline**. M0 provides the
workspace, build/tooling checks, configuration skeletons, DeepSeek key loading,
and `simbot doctor`. It does **not** load scenes, run physics, call DeepSeek,
or manipulate a cube yet. See [docs/milestones/M0.md](docs/milestones/M0.md)
and the design baseline in [docs/design.md](docs/design.md).

## Requirements

- Rust 1.100 or newer with edition 2024 (`Cargo.toml` sets
  `rust-version = "1.100"`).
- MuJoCo 4.x development files discoverable through `pkg-config`
  (`mujoco.pc`, `mujoco/mujoco.h`, and `libmujoco`).
- `clang` and `libclang` for bindgen.
- OpenGL and EGL libraries for later offscreen stereo rendering.
- A DeepSeek API key at `~/.config/simbot_deepseek_key` or at the path in
  `SIMBOT_DEEPSEEK_KEY_FILE`. Recommended permissions are `0600`; the loader
  warns (without failing) when permissions are wider.

## Workspace layout

```text
Cargo.toml                  workspace (edition 2024, MSRV 1.100)
configs/
  simbot.toml               simulation/viewer skeleton
  control.toml              control and safety skeleton
  skills.toml               skill manifest skeleton
  deepseek.toml             DeepSeek API and budget skeleton
crates/
  simbot-sim/               MuJoCo 4.x pkg-config + bindgen FFI boundary
  simbot-core/              config, key loader, redaction primitives
  simbot-cli/               `simbot` binary, logging, doctor diagnostics
docs/
  design.md                 overall design baseline
  licensing.md              license and attribution plan
  milestones/               M0-M8 exit-gated milestones
scripts/check               CI-ready formatting, lint, and test command
NOTICE                      third-party asset placeholder
```

## Checks and tests

The offline M0 check commands are:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Or run the wrapper:

```sh
scripts/check
```

`cargo test` does not use the network or require a live DeepSeek key. The key
loader and log redaction tests use temporary files and in-memory buffers.

## CLI

```sh
cargo run -p simbot-cli -- --help
cargo run -p simbot-cli -- doctor
```

M0 implements `doctor`. It reports:

- the active `rustc` and `cargo` versions compared with the workspace MSRV;
- the MuJoCo version from FFI (`mj_versionString` and `mj_version`), the
  header version, and the pkg-config include/library paths and libraries;
- the presence of `clang`, `libclang`, OpenGL, and EGL;
- DeepSeek key file presence and a permission warning if the mode is wider
  than `0600` (the key value is never printed or logged);
- validation of the four files in `configs/`.

It exits zero when all required checks pass (permission warnings are
non-fatal) and non-zero if a required check fails.

The remaining subcommands are deliberate M0 skeletons: `probe`, `sim-check`,
`run`, `solve`, and `eval` parse their arguments, print what milestone will
implement them, make no network/simulation call, and exit with code 2.

## Configuration and key handling

The config directory defaults to `configs/` and can be overridden with
`--config-dir <DIR>`. `configs/deepseek.toml` never contains the API key.
The key is loaded by `simbot-core` from `~/.config/simbot_deepseek_key`, or
from `SIMBOT_DEEPSEEK_KEY_FILE` when set. Surrounding whitespace is trimmed,
and `Debug`, `Display`, diagnostics, and the tracing writer redact the key.

## License and attribution

Project code is under the Apache License 2.0; see [LICENSE](LICENSE). No
third-party assets are vendored in M0. See [NOTICE](NOTICE) and
[docs/licensing.md](docs/licensing.md) for the attribution policy and planned
M1/M2 assets.
