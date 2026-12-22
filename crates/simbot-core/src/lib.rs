//! Pure domain and configuration logic for simbot.
//!
//! This crate is intentionally independent of MuJoCo so it can be tested
//! without a simulator. It provides configuration loading, DeepSeek key
//! loading and redaction, the DeepSeek model-list / image-input probe, and the
//! M3 observation/plan protocol, JPEG payload builder, retrying chat client,
//! recorded-response replay, and offline oracle scoring helper.

pub mod config;
pub mod deepseek;
pub mod redaction;

/// Workspace minimum supported Rust version.
pub const MSRV: &str = env!("CARGO_PKG_RUST_VERSION");
