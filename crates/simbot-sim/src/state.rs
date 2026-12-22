//! Simulation state snapshots shared with upper layers.
//!
//! The canonical M4 state contracts live in `simbot-core`; this module keeps
//! the existing simulator API path available to M1/M2 code and tests.

pub use simbot_core::state::*;
