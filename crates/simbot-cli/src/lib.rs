//! Command-line composition root for simbot.

pub mod cli;
pub mod doctor;
pub mod logging;
pub mod probes;

use std::{path::Path, process::ExitCode};

use cli::{Cli, Commands};

/// Exit code for a successful command.
pub const EXIT_OK: u8 = 0;
/// Exit code for a failed command.
pub const EXIT_FAILURE: u8 = 1;
/// Exit code for a recognized command not yet implemented in this milestone.
pub const EXIT_NOT_IMPLEMENTED: u8 = 2;

/// Execute a parsed CLI command.
pub fn run(cli: Cli) -> ExitCode {
    match cli.command {
        Commands::Doctor => run_doctor(&cli.config_dir),
        Commands::Probe { target } => {
            logging::init_logging(None);
            eprintln!(
                "simbot probe {} is planned for M1; no network call was made.",
                target.as_str()
            );
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
        Commands::SimCheck => {
            logging::init_logging(None);
            eprintln!(
                "simbot sim-check is planned for M1; no scene was loaded and \
                 no physics was run."
            );
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
        Commands::Run => {
            logging::init_logging(None);
            eprintln!(
                "simbot run is planned for later milestones; no simulation or \
                 robot control was started."
            );
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
        Commands::Solve { seed } => {
            logging::init_logging(None);
            eprintln!(
                "simbot solve is planned for M6; seed {seed} was parsed but no \
                 simulation or DeepSeek call was made."
            );
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
        Commands::Eval => {
            logging::init_logging(None);
            eprintln!("simbot eval is planned for M7; no evaluation was run.");
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
    }
}

fn run_doctor(config_dir: &Path) -> ExitCode {
    let inputs = probes::collect(config_dir);
    let key = inputs.key.as_ref().ok().map(|loaded| &loaded.key);
    logging::init_logging(key);

    let report = doctor::build_report(&inputs);
    println!("simbot doctor");
    print!("{}", report.render());

    if report.has_failures() {
        ExitCode::from(EXIT_FAILURE)
    } else {
        ExitCode::from(EXIT_OK)
    }
}
