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
                  M3 adds the DeepSeek observation and solve-plan protocol; \
                  M4 adds the 50 Hz control loop, safety, skills, command \
                  compiler, and safe robot primitives."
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
        /// Optional wall-clock duration in seconds; omit to keep the window
        /// open until closed.
        #[arg(long, value_name = "SECONDS")]
        seconds: Option<f64>,
    },

    /// Run the M3 DeepSeek ObserveCube + PlanSolve protocol on fixed views.
    Observe {
        /// Directory for JPEG views, prompts, JSON output, and report.
        #[arg(long, default_value = "captures/m3", value_name = "DIR")]
        output: PathBuf,
        /// Replay recorded DeepSeek responses instead of using the live API.
        #[arg(long, value_name = "FILE")]
        replay: Option<PathBuf>,
        /// Maximum moves requested from PlanSolve (default: config limit).
        #[arg(long, value_name = "N")]
        max_moves: Option<usize>,
        /// Maximum validation-feedback retries per call (default: 2 live, 0 replay).
        #[arg(long, value_name = "N")]
        validation_retries: Option<usize>,
        /// Fixed test-scramble used for the protocol capture.
        #[arg(long, value_enum, default_value_t = ObserveScramble::Solved)]
        scramble: ObserveScramble,
    },

    /// Run the M4 control loop and safe robot primitives.
    Run {
        /// Control-loop timing mode.
        #[arg(
            long,
            value_enum,
            default_value_t = ControlRunMode::Headless
        )]
        mode: ControlRunMode,
        /// Maximum normal 50 Hz ticks (a safety hold may add one).
        #[arg(long, default_value_t = 1200, value_name = "N")]
        max_ticks: usize,
        /// Hold the safe home pose instead of running the primitive sequence.
        #[arg(long)]
        idle_only: bool,
        /// Run the same seeded script twice and require identical state hashes.
        #[arg(long)]
        verify_replay: bool,
    },

    /// Run a DeepSeek-planned physical solve (M6).
    Solve {
        /// Deterministic simulation seed.
        #[arg(long, default_value_t = 1, value_name = "SEED")]
        seed: u64,
    },

    /// Run evaluation over recorded runs (M7).
    Eval,
}

/// Fixed test-scramble selector for `simbot observe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ObserveScramble {
    /// Leave the cube solved (protocol baseline).
    Solved,
    /// Apply a fixed single bottom-layer (D) test turn.
    DLayer,
}

/// Targets supported by `simbot probe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProbeTarget {
    /// Probe DeepSeek model listing and image-input support.
    Deepseek,
}

/// Timing mode for `simbot run`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ControlRunMode {
    /// Run physics/control as fast as possible without real-time sleeping.
    Headless,
    /// Pace control ticks to absolute 20 ms deadlines.
    Paced,
}

impl ProbeTarget {
    /// Stable lowercase name for diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deepseek => "deepseek",
        }
    }
}
