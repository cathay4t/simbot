//! Pure domain and configuration logic for simbot.
//!
//! This crate is intentionally independent of MuJoCo so it can be tested
//! without a simulator. It provides configuration loading, DeepSeek key
//! loading and redaction, the DeepSeek model-list / image-input probe, and the
//! M3 observation/plan protocol, JPEG payload builder, retrying chat client,
//! recorded-response replay, and offline oracle scoring helper. M4 adds the
//! pure state/control contracts, command compiler, skill state machine,
//! safety authority, hand synergies, scripted-policy trait, timing telemetry,
//! bounded handoff channels, and deterministic state hashing.

pub mod channel;
pub mod compiler;
pub mod config;
pub mod contracts;
pub mod control;
pub mod deepseek;
pub mod hands;
pub mod policy;
pub mod redaction;
pub mod safety;
pub mod skill;
pub mod state;
pub mod state_hash;
pub mod task;
pub mod telemetry;

/// Workspace minimum supported Rust version.
pub const MSRV: &str = env!("CARGO_PKG_RUST_VERSION");
