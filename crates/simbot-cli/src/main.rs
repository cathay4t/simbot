use std::process::ExitCode;

use clap::Parser;
use simbot_cli::{cli::Cli, run};

fn main() -> ExitCode {
    run(Cli::parse())
}
