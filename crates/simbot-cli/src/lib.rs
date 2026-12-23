//! Command-line composition root for simbot.

pub mod capture;
pub mod cli;
pub mod daemon;
pub mod doctor;
pub mod logging;
pub mod observe;
pub mod probes;
pub mod protocol_capture;
pub mod run;
pub mod sim_check;
pub mod solve;
pub mod view;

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
        Commands::Probe { target } => run_probe(&cli.config_dir, target),
        Commands::SimCheck { seconds } => {
            run_sim_check(&cli.config_dir, seconds)
        }
        Commands::Capture { poses, output } => {
            run_capture(&cli.config_dir, poses, &output)
        }
        Commands::View { seconds } => run_view(&cli.config_dir, seconds),
        Commands::Observe {
            output,
            replay,
            max_moves,
            validation_retries,
            scramble,
        } => run_observe_command(
            &cli.config_dir,
            &output,
            replay.as_deref(),
            max_moves,
            validation_retries,
            scramble,
        ),
        Commands::Up { headless, seed } => {
            run_up(&cli.config_dir, cli.runtime_dir.as_deref(), headless, seed)
        }
        Commands::Down => run_down(cli.runtime_dir.as_deref()),
        Commands::Pick {
            hand,
            lift_height_m,
            timeout_s,
        } => run_pick(
            cli.runtime_dir.as_deref(),
            hand.arm_side(),
            lift_height_m,
            timeout_s,
        ),
        Commands::Daemon { headless, seed } => run_daemon(
            &cli.config_dir,
            cli.runtime_dir.as_deref(),
            headless,
            seed,
        ),
        Commands::Run {
            mode,
            max_ticks,
            idle_only,
            verify_replay,
        } => run_control(
            &cli.config_dir,
            mode,
            max_ticks,
            idle_only,
            verify_replay,
        ),
        Commands::Solve {
            seed,
            output,
            replay,
        } => {
            run_solve_command(&cli.config_dir, &output, seed, replay.as_deref())
        }
        Commands::Eval => {
            logging::init_logging(None);
            eprintln!("simbot eval is planned for M7; no evaluation was run.");
            ExitCode::from(EXIT_NOT_IMPLEMENTED)
        }
    }
}

fn run_capture(config_dir: &Path, poses: usize, output: &Path) -> ExitCode {
    match capture::run_capture(config_dir, poses, output) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot capture failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_view(config_dir: &Path, seconds: Option<f64>) -> ExitCode {
    match view::run_view(config_dir, seconds) {
        Ok(report) => {
            print!("{}", report.render());
            ExitCode::from(EXIT_OK)
        }
        Err(error) => {
            eprintln!("simbot view failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_sim_check(config_dir: &Path, seconds: f64) -> ExitCode {
    match sim_check::run_sim_check(config_dir, seconds) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot sim-check failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_up(
    config_dir: &Path,
    runtime_dir: Option<&Path>,
    headless: bool,
    seed: Option<u64>,
) -> ExitCode {
    let runtime_dir = match daemon::resolve_runtime_dir(runtime_dir) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("simbot up failed: {error}");
            return ExitCode::from(EXIT_FAILURE);
        }
    };
    match daemon::run_up(config_dir, &runtime_dir, headless, seed) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot up failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_down(runtime_dir: Option<&Path>) -> ExitCode {
    let runtime_dir = match daemon::resolve_runtime_dir(runtime_dir) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("simbot down failed: {error}");
            return ExitCode::from(EXIT_FAILURE);
        }
    };
    match daemon::run_down(&runtime_dir) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot down failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_pick(
    runtime_dir: Option<&Path>,
    hand: simbot_core::contracts::ArmSide,
    lift_height_m: f64,
    timeout_s: f64,
) -> ExitCode {
    let runtime_dir = match daemon::resolve_runtime_dir(runtime_dir) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("simbot pick failed: {error}");
            return ExitCode::from(EXIT_FAILURE);
        }
    };
    match daemon::run_pick(&runtime_dir, hand, lift_height_m, timeout_s) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot pick failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_daemon(
    config_dir: &Path,
    runtime_dir: Option<&Path>,
    headless: bool,
    seed: u64,
) -> ExitCode {
    let runtime_dir = match daemon::resolve_runtime_dir(runtime_dir) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("simbot daemon failed: {error}");
            return ExitCode::from(EXIT_FAILURE);
        }
    };
    match daemon::run_daemon_foreground(
        config_dir,
        &runtime_dir,
        headless,
        seed,
    ) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot daemon failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_control(
    config_dir: &Path,
    mode: cli::ControlRunMode,
    max_ticks: usize,
    idle_only: bool,
    verify_replay: bool,
) -> ExitCode {
    match run::run_control(
        config_dir,
        mode,
        max_ticks,
        idle_only,
        verify_replay,
    ) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot run failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_probe(config_dir: &Path, target: cli::ProbeTarget) -> ExitCode {
    match target {
        cli::ProbeTarget::Deepseek => run_probe_deepseek(config_dir),
    }
}

fn run_probe_deepseek(config_dir: &Path) -> ExitCode {
    use simbot_core::{
        config::ConfigBundle,
        deepseek::{
            key::load_deepseek_key,
            probe::{
                ProbeOutcome, ProbeReport, build_probe_agent,
                probe_deepseek_image_support,
            },
        },
        redaction::Redactor,
    };

    let config = match ConfigBundle::load_from_dir(config_dir) {
        Ok(config) => config,
        Err(error) => {
            eprintln!(
                "simbot probe deepseek: failed to load configs from {}: {error}",
                config_dir.display()
            );
            return ExitCode::from(EXIT_FAILURE);
        }
    };
    let loaded = match load_deepseek_key() {
        Ok(loaded) => loaded,
        Err(error) => {
            let report = ProbeReport {
                base_url: config.deepseek.api.base_url.clone(),
                model: config.deepseek.api.model.clone(),
                models_count: None,
                configured_model_listed: None,
                image_http_status: None,
                response_model: None,
                detail: Some(format!("DeepSeek key unavailable: {error}")),
                outcome: ProbeOutcome::NetworkOrAuthError,
            };
            println!("simbot probe deepseek");
            print!("{}", report.render());
            return ExitCode::from(report.outcome.exit_code());
        }
    };

    let key = &loaded.key;
    logging::init_logging(Some(key));
    let mut warnings = String::new();
    for warning in &loaded.warnings {
        warnings.push_str(&format!("[warn] {warning}\n"));
    }

    let report = match build_probe_agent(&config.deepseek.api) {
        Ok(agent) => {
            probe_deepseek_image_support(&config.deepseek.api, key, &agent)
        }
        Err(error) => ProbeReport {
            base_url: config.deepseek.api.base_url.clone(),
            model: config.deepseek.api.model.clone(),
            models_count: None,
            configured_model_listed: None,
            image_http_status: None,
            response_model: None,
            detail: Some(format!("could not build probe client: {error}")),
            outcome: ProbeOutcome::NetworkOrAuthError,
        },
    };

    let mut summary = format!(
        "simbot probe deepseek\nKey file: {}\n",
        loaded.path.display()
    );
    summary.push_str(&warnings);
    summary.push_str(&report.render());
    let redactor = Redactor::from_secret(key.expose_secret());
    print!("{}", redactor.redact_str(&summary));
    ExitCode::from(report.outcome.exit_code())
}

fn run_observe_command(
    config_dir: &Path,
    output: &Path,
    replay: Option<&Path>,
    max_moves: Option<usize>,
    validation_retries: Option<usize>,
    scramble: cli::ObserveScramble,
) -> ExitCode {
    let scramble = match scramble {
        cli::ObserveScramble::Solved => {
            protocol_capture::ProtocolScramble::Solved
        }
        cli::ObserveScramble::DLayer => {
            protocol_capture::ProtocolScramble::DLayer
        }
    };
    match observe::run_observe(
        config_dir,
        output,
        replay,
        max_moves,
        validation_retries,
        scramble,
    ) {
        Ok(report) => {
            print!("{}", report.render());
            if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot observe failed: {error}");
            ExitCode::from(EXIT_FAILURE)
        }
    }
}

fn run_solve_command(
    config_dir: &Path,
    output: &Path,
    seed: u64,
    replay: Option<&Path>,
) -> ExitCode {
    logging::init_logging(None);
    match solve::run_solve(config_dir, output, seed, replay) {
        Ok(report) => {
            print!("{}", report.render());
            if report.blocked {
                ExitCode::from(EXIT_NOT_IMPLEMENTED)
            } else if report.passed {
                ExitCode::from(EXIT_OK)
            } else {
                ExitCode::from(EXIT_FAILURE)
            }
        }
        Err(error) => {
            eprintln!("simbot solve failed: {error}");
            ExitCode::from(EXIT_FAILURE)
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
