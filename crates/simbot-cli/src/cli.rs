//! Command-line interface definition for the `simbot` binary.

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

/// Top-level `simbot` command-line arguments.
#[derive(Debug, Parser)]
#[command(
    name = "simbot",
    version,
    about = "self-contained MuJoCo Rubik's cube robot",
    long_about = "simbot is a self-contained Rust project for a MuJoCo-only \
                  robot with two hands and two eyes. M1 provides the motor-free \
                  calibrated 3x3 cube world, 500 Hz physics checks, state \
                  snapshots, an isolated facelet oracle, and a live DeepSeek \
                  vision capability probe. Robot, control, and manipulation \
                  arrive in later milestones."
)]
pub struct Cli {
    /// Directory containing simbot.toml, control.toml, skills.toml, and
    /// deepseek.toml.
    #[arg(long, global = true, value_name = "DIR", default_value = "configs")]
    pub config_dir: PathBuf,

    /// Subcommand to run.
    #[command(subcommand)]
    pub command: Commands,
}

/// Available `simbot` subcommands.
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Check the Rust toolchain, MuJoCo FFI, tooling, key file, and configs.
    Doctor,

    /// Probe an external capability (M1: DeepSeek model list and image input).
    Probe {
        /// Capability to probe.
        #[arg(value_enum, default_value = "deepseek")]
        target: ProbeTarget,
    },

    /// Load the simulation scene and run 500 Hz physics checks (M1).
    SimCheck {
        /// Simulated duration in seconds (default: 60).
        #[arg(long, default_value_t = 60.0, value_name = "SECONDS")]
        seconds: f64,
    },

    /// Run the simulator and robot control loop (planned after M4/M5).
    Run,

    /// Run a DeepSeek-planned physical solve (M6).
    Solve {
        /// Deterministic simulation seed.
        #[arg(long, default_value_t = 1, value_name = "SEED")]
        seed: u64,
    },

    /// Run evaluation over recorded runs (M7).
    Eval,
}

/// Targets supported by `simbot probe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProbeTarget {
    /// Probe DeepSeek model listing and image-input support.
    Deepseek,
}

impl ProbeTarget {
    /// Stable lowercase name for diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deepseek => "deepseek",
        }
    }
}
