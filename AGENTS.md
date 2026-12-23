# Repository Guidelines

Rust 2024 workspace for a MuJoCo-only, DeepSeek-driven Rubik's cube robot. Start with `README.md`, `docs/design.md`, and `docs/milestones/`.

## Project Structure & Module Organization

- `crates/simbot-sim/`: MuJoCo 4.x FFI via `pkg-config`/bindgen (`build.rs`); keep `unsafe` isolated in `src/ffi.rs`, which exports safe wrappers.
- `crates/simbot-core/`: pure domain logic, configuration (`config.rs`), key loading (`deepseek/key.rs`), and redaction (`redaction.rs`); testable without MuJoCo or network.
- `crates/simbot-cli/`: `simbot` binary/composition root (`cli.rs`, `doctor.rs`, `probes.rs`, `logging.rs`); integration tests are in `tests/cli.rs`.
- `configs/`: validated TOML files; `docs/`: design, licensing, milestones; `scripts/check`: quality gate. Future assets go in `assets/` with attribution per `docs/licensing.md`.

## Build, Test, and Development Commands

- `scripts/check`: `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.
- `cargo build`: requires Rust 1.100+ (edition 2024), MuJoCo 4.x (`pkg-config`), and `clang`/`libclang`; set `PKG_CONFIG_PATH`, `MUJOCO_INCLUDE`, or `LIBCLANG_PATH` if needed.
- `cargo test`: offline unit/CLI tests; target one via `cargo test -p simbot-core <test>`.
- `cargo run -p simbot-cli -- doctor`: checks toolchain, FFI, graphics, configs, and redacted key status; other M0 commands exit 2 as placeholders.
- Tests can run on localhost even outside the `dev` VM.

## Coding Style & Naming Conventions

- Use `rustfmt` (`.rustfmt.toml`: 80 columns, reordered imports) and Clippy (`-D warnings`).
- Follow Rust conventions: `snake_case` functions/modules, `UpperCamelCase` types, `SCREAMING_SNAKE_CASE` constants. Configs reject unknown fields.
- Workspace lints deny `unsafe_code`; only `simbot-sim/src/ffi.rs` overrides this for generated bindings.

## Testing Guidelines

- Use inline `#[cfg(test)]` tests and CLI integration tests in `crates/simbot-cli/tests/cli.rs`; name tests as descriptive `snake_case` behaviors (e.g. `missing_key_fails_with_redacted_message`).
- Keep tests deterministic and offline with `tempfile`; assert secrets never appear in debug, display, logs, or output. No coverage threshold is configured.

## Commit & Pull Request Guidelines

- Commits use concise imperative, sentence-case subjects (no type prefix), wrapped bodies if needed, and `Signed-off-by:` (`git commit -s`).
- Keep changes milestone-scoped; update `docs/milestones/` status/evidence when gates change. Link PRs to the milestone/issue, summarize behavior, list checks run, and attach viewer/simulation evidence when applicable.
- Report failures honestly; never add a deterministic solver, local color recognition, or silent DeepSeek fallback. Do not create commits unless explicitly requested.

## Security & Configuration Tips

- DeepSeek keys live in `~/.config/simbot_deepseek_key` or `SIMBOT_DEEPSEEK_KEY_FILE` (mode `0600`) and must never be committed, printed, or logged; `configs/deepseek.toml` contains no key, and logs are redacted.
- Override `configs/` with `--config-dir`. Follow `docs/licensing.md` and `NOTICE` for assets/API data; never commit secrets or private account data.
