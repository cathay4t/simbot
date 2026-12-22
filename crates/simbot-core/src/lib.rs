//! Pure domain and configuration logic for simbot.
//!
//! This crate is intentionally independent of MuJoCo so it can be tested
//! without a simulator. M1 provides configuration loading, DeepSeek key
//! loading and redaction, and the DeepSeek model-list / image-input probe
//! client (tested with an in-memory transport and an opt-in loopback mock
//! server).

pub mod config;
pub mod deepseek;
pub mod redaction;

/// Workspace minimum supported Rust version.
pub const MSRV: &str = env!("CARGO_PKG_RUST_VERSION");
