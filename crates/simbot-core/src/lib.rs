//! Pure domain and configuration logic for simbot.
//!
//! This crate is intentionally independent of MuJoCo and network I/O so it
//! can be tested offline. M0 provides configuration skeletons, DeepSeek key
//! loading, and key-redaction primitives.

pub mod config;
pub mod deepseek;
pub mod redaction;

/// Workspace minimum supported Rust version.
pub const MSRV: &str = env!("CARGO_PKG_RUST_VERSION");
