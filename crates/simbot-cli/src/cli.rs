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
                  robot with two hands and two eyes. M2 provides the motor-free \
                  calibrated 3x3 cube world, a humanoid upper body with two \
                  7-DoF arms, two five-finger hands, a 2-DoF neck, and two \
                  stereo eye cameras. Commands cover simulation checks, \
                  offscreen stereo capture, and an optional debug viewer; \
                  control and manipulation arrive in later milestones."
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

    /// Load the simulation scene and run 500 Hz physics checks.
    SimCheck {
        /// Simulated duration in seconds (default: 60).
        #[arg(long, default_value_t = 60.0, value_name = "SECONDS")]
        seconds: f64,
    },

    /// Move the neck through settled poses and capture both stereo eyes (M2).
    Capture {
        /// Number of settled head poses (3-9, default: 3).
        #[arg(long, default_value_t = 3, value_name = "N")]
        poses: usize,
        /// Directory for PNG frames and JSON view metadata.
        #[arg(long, default_value = "captures", value_name = "DIR")]
        output: PathBuf,
    },

    /// Open the optional desktop debug viewer (never used for perception).
    View {
        /// Wall-clock duration in seconds (default: 30).
        #[arg(long, default_value_t = 30.0, value_name = "SECONDS")]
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
