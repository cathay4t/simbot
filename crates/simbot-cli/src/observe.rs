//! `simbot observe`: M3 DeepSeek observation and solve-plan protocol.
//!
//! Captures six fixed, test-only eye views covering all cube faces (a solved
//! baseline or a fixed single-layer D test turn), runs `ObserveCube` and
//! `PlanSolve` (live or recorded replay), strictly
//! validates both responses with bounded validation-feedback retries, and
//! writes an offline oracle evaluation report. Validation retries send the
//! rejection reason back to the model; local code never repairs or solves.

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde_json::json;
use simbot_core::{
    config::ConfigBundle,
    deepseek::{
        CallMetadata, DeepSeekClient, DeepSeekError, DeepSeekErrorKind,
        DeepSeekResponse, DeepSeekTransport, ImageView,
        ObservationValidationError, ObserveCubeRequest, PlanSolveRequest,
        PlanValidationError, ReplayTransport, TokenUsage, UreqTransport,
        ValidatedCubeObservation, ValidatedSolvePlan, build_http_agent,
        encode_view_jpeg, load_deepseek_key, prepare_observe_request,
        prepare_plan_request, score_observation,
    },
    redaction::Redactor,
};
use simbot_sim::{
    camera::{CAPTURE_HEIGHT, CAPTURE_WIDTH},
    robot_spec,
};

use crate::{
    protocol_capture::{
        ProtocolCapture, ProtocolScramble, capture_protocol_views,
    },
    sim_check::resolve_scene_path,
};

/// Fixed observation identifier used by the M3 protocol command and replay
/// fixtures.
pub const M3_OBSERVATION_ID: &str = "m3-observe-0001";
/// Default validation-feedback retries for live calls.
pub const DEFAULT_LIVE_VALIDATION_RETRIES: usize = 2;
/// Maximum allowed validation-feedback retries per call.
pub const MAX_VALIDATION_RETRIES: usize = 5;

/// Result of one `simbot observe` run.
#[derive(Debug, Clone)]
pub struct ObserveReport {
    /// Human-readable report lines.
    pub lines: Vec<String>,
    /// True when observation and plan both passed validation.
    pub passed: bool,
    /// Directory containing written artifacts.
    pub output_dir: PathBuf,
}

impl ObserveReport {
    /// Render the report as text.
    pub fn render(&self) -> String {
        self.lines.join("\n") + "\n"
    }
}

/// Run `simbot observe` in live or recorded-replay mode.
pub fn run_observe(
    config_dir: &Path,
    output_dir: &Path,
    replay_path: Option<&Path>,
    max_moves: Option<usize>,
    validation_retries: Option<usize>,
    scramble: ProtocolScramble,
) -> Result<ObserveReport, String> {
    if max_moves == Some(0) {
        return Err("--max-moves must be greater than zero".to_owned());
    }
    let retries = validation_retries.unwrap_or(if replay_path.is_some() {
        0
    } else {
        DEFAULT_LIVE_VALIDATION_RETRIES
    });
    if retries > MAX_VALIDATION_RETRIES {
        return Err(format!(
            "--validation-retries must be at most {MAX_VALIDATION_RETRIES}"
        ));
    }
    let config = ConfigBundle::load_from_dir(config_dir).map_err(|error| {
        format!(
            "failed to load configs from {}: {error}",
            config_dir.display()
        )
    })?;
    let scene_path =
        resolve_scene_path(config_dir, &config.simbot.simulation.scene);

    if let Some(path) = replay_path {
        let transport = ReplayTransport::from_file(path).map_err(|error| {
            format!("failed to load replay bundle {}: {error}", path.display())
        })?;
        let total = transport.total();
        run_protocol(
            &config,
            &scene_path,
            output_dir,
            &transport,
            None,
            "replay",
            total,
            max_moves,
            retries,
            scramble,
            Vec::new(),
        )
    } else {
        let loaded = load_deepseek_key()
            .map_err(|error| format!("DeepSeek key unavailable: {error}"))?;
        crate::logging::init_logging(Some(&loaded.key));
        let warnings: Vec<String> = loaded
            .warnings
            .iter()
            .map(|warning| format!("[warn] {warning}"))
            .collect();
        let agent =
            build_http_agent(&config.deepseek.api).map_err(|error| {
                format!("could not build DeepSeek client: {error}")
            })?;
        let transport = UreqTransport::new(&agent);
        run_protocol(
            &config,
            &scene_path,
            output_dir,
            &transport,
            Some(&loaded.key),
            "live",
            0,
            max_moves,
            retries,
            scramble,
            warnings,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_protocol(
    config: &ConfigBundle,
    scene_path: &Path,
    output_dir: &Path,
    transport: &dyn DeepSeekTransport,
    key: Option<&simbot_core::deepseek::DeepSeekKey>,
    mode: &str,
    replay_total: usize,
    max_moves: Option<usize>,
    validation_retries: usize,
    scramble: ProtocolScramble,
    warnings: Vec<String>,
) -> Result<ObserveReport, String> {
    // Capture fixed protocol views only after configuration, key, and replay
    // input have been validated. Oracle data is used locally and never enters
    // ObserveCubeRequest or PlanSolveRequest.
    let capture = capture_protocol_views(
        scene_path,
        config.simbot.simulation.seed,
        scramble,
    )?;
    fs::create_dir_all(output_dir).map_err(|error| {
        format!(
            "failed to create output directory {}: {error}",
            output_dir.display()
        )
    })?;
    write_protocol_artifacts(
        output_dir, config, scene_path, &capture, mode, scramble, &warnings,
    )?;

    let views: Vec<ImageView> = capture
        .views
        .iter()
        .map(|view| view.image.clone())
        .collect();
    let client = DeepSeekClient::new(&config.deepseek, key, transport);
    let redactor = key.map_or_else(Redactor::default, |key| {
        Redactor::from_secret(key.expose_secret())
    });

    let mut observe_calls: Vec<CallMetadata> = Vec::new();
    let mut observe_rejections: Vec<String> = Vec::new();
    let mut observe_response: Option<
        DeepSeekResponse<ValidatedCubeObservation>,
    > = None;
    let mut observe_error: Option<DeepSeekError> = None;
    let mut observe_correction: Option<String> = None;
    let mut observe_prompt_version = String::new();

    for validation_attempt in 0..=validation_retries {
        let mut request =
            ObserveCubeRequest::new(M3_OBSERVATION_ID, views.clone())
                .map_err(|error| format!("invalid observe request: {error}"))?;
        if let Some(note) = &observe_correction {
            request = request.with_correction_note(note.clone());
        }
        let prepared = prepare_observe_request(&request, &config.deepseek)
            .map_err(|error| {
                format!("failed to build observe request: {error}")
            })?;
        observe_prompt_version = prepared.prompt_version.clone();
        let prompt_file = if validation_attempt == 0 {
            "observe_prompt.txt".to_owned()
        } else {
            format!("observe_prompt_retry_{validation_attempt}.txt")
        };
        write_text(&output_dir.join(prompt_file), &prepared.prompt_text)?;

        match client.observe_cube(&request) {
            Ok(response) => {
                observe_calls.push(response.metadata.clone());
                observe_response = Some(response);
                break;
            }
            Err(error) => {
                let attempt_index = validation_attempt + 1;
                let reason = redactor.redact_str(&error.to_string());
                observe_calls.push((*error.metadata).clone());
                if let Some(content) = &error.model_content {
                    write_text(
                        &output_dir.join(format!(
                            "rejected_observation_attempt_{attempt_index}.txt"
                        )),
                        content,
                    )?;
                }
                let retryable = observe_error_retryable(&error.kind);
                if retryable && validation_attempt < validation_retries {
                    observe_rejections.push(reason.clone());
                    observe_correction = Some(observe_correction_note(
                        error.model_content.as_deref(),
                        &reason,
                    ));
                    continue;
                }
                observe_error = Some(error);
                break;
            }
        }
    }

    let observe_response = match observe_response {
        Some(response) => response,
        None => {
            let error = observe_error.ok_or_else(|| {
                "observe loop ended without a response or error".to_owned()
            })?;
            let report = build_failure_report(
                mode,
                &capture,
                scene_path,
                output_dir,
                &config.deepseek,
                Some(&observe_prompt_version),
                None,
                None,
                &error,
                observe_calls.len(),
                &observe_rejections,
                replay_total,
                &warnings,
                &redactor,
            );
            let evaluation = json!({
                "schema_version": 1,
                "mode": mode,
                "result": "FAIL",
                "error": redactor.redact_str(&error.to_string()),
                "observe_calls": observe_calls,
                "observe_rejections": observe_rejections,
                "last_metadata": error.metadata,
            });
            write_evaluation_and_report(output_dir, &evaluation, &report)?;
            return Ok(report);
        }
    };

    let score =
        score_observation(observe_response.value.observation(), &capture.truth);
    let observation_json = observe_response
        .value
        .to_pretty_json()
        .map_err(|error| format!("failed to serialize observation: {error}"))?;
    write_text(&output_dir.join("observation.json"), &observation_json)?;

    let effective_max_moves = max_moves
        .unwrap_or(config.deepseek.validation.max_moves_per_plan as usize);
    let mut plan_calls: Vec<CallMetadata> = Vec::new();
    let mut plan_rejections: Vec<String> = Vec::new();
    let mut plan_response: Option<DeepSeekResponse<ValidatedSolvePlan>> = None;
    let mut plan_error: Option<DeepSeekError> = None;
    let mut plan_correction: Option<String> = None;
    let mut plan_prompt_version = String::new();

    for validation_attempt in 0..=validation_retries {
        let mut request = PlanSolveRequest::solve_cube(
            observe_response.value.clone(),
            effective_max_moves,
        )
        .map_err(|error| format!("invalid plan request: {error}"))?;
        if let Some(note) = &plan_correction {
            request = request.with_correction_note(note.clone());
        }
        let prepared = prepare_plan_request(&request, &config.deepseek)
            .map_err(|error| {
                format!("failed to build plan request: {error}")
            })?;
        plan_prompt_version = prepared.prompt_version.clone();
        let prompt_file = if validation_attempt == 0 {
            "plan_prompt.txt".to_owned()
        } else {
            format!("plan_prompt_retry_{validation_attempt}.txt")
        };
        write_text(&output_dir.join(prompt_file), &prepared.prompt_text)?;

        match client.plan_solve(&request) {
            Ok(response) => {
                plan_calls.push(response.metadata.clone());
                plan_response = Some(response);
                break;
            }
            Err(error) => {
                let attempt_index = validation_attempt + 1;
                let reason = redactor.redact_str(&error.to_string());
                plan_calls.push((*error.metadata).clone());
                if let Some(content) = &error.model_content {
                    write_text(
                        &output_dir.join(format!(
                            "rejected_plan_attempt_{attempt_index}.txt"
                        )),
                        content,
                    )?;
                }
                let retryable = plan_error_retryable(&error.kind);
                if retryable && validation_attempt < validation_retries {
                    plan_rejections.push(reason.clone());
                    plan_correction = Some(plan_correction_note(
                        error.model_content.as_deref(),
                        &reason,
                    ));
                    continue;
                }
                plan_error = Some(error);
                break;
            }
        }
    }

    let plan_response = match plan_response {
        Some(response) => response,
        None => {
            let error = plan_error.ok_or_else(|| {
                "plan loop ended without a response or error".to_owned()
            })?;
            let report = build_failure_report(
                mode,
                &capture,
                scene_path,
                output_dir,
                &config.deepseek,
                Some(&observe_prompt_version),
                Some(&plan_prompt_version),
                Some(&observe_response),
                &error,
                plan_calls.len(),
                &plan_rejections,
                replay_total,
                &warnings,
                &redactor,
            );
            let evaluation = json!({
                "schema_version": 1,
                "mode": mode,
                "result": "FAIL",
                "error": redactor.redact_str(&error.to_string()),
                "oracle": {
                    "faces": capture.truth.faces,
                    "orientation": capture.truth.orientation,
                },
                "observation_score": score,
                "observe_calls": observe_calls,
                "observe_rejections": observe_rejections,
                "plan_calls": plan_calls,
                "plan_rejections": plan_rejections,
                "plan_error_metadata": error.metadata,
            });
            write_evaluation_and_report(output_dir, &evaluation, &report)?;
            return Ok(report);
        }
    };

    let plan_json = plan_response
        .value
        .to_pretty_json()
        .map_err(|error| format!("failed to serialize solve plan: {error}"))?;
    write_text(&output_dir.join("plan.json"), &plan_json)?;

    let evaluation = json!({
        "schema_version": 1,
        "mode": mode,
        "result": "PASS",
        "observation_id": M3_OBSERVATION_ID,
        "source_scene": capture.source_scene.display().to_string(),
        "protocol_setup": "fixed test-only cube presentations on a passive stand; outside the solve loop",
        "fixed_scramble": capture.fixed_scramble,
        "scramble_mode": scramble.as_str(),
        "view_count": capture.views.len(),
        "oracle_note": "Oracle data is used only for offline scoring and is never included in DeepSeek requests.",
        "oracle": {
            "faces": capture.truth.faces,
            "orientation": capture.truth.orientation,
        },
        "observation_score": score,
        "observe_call": observe_response.metadata,
        "plan_call": plan_response.metadata,
        "observe_calls": observe_calls,
        "observe_rejections": observe_rejections,
        "plan_calls": plan_calls,
        "plan_rejections": plan_rejections,
        "plan_moves": plan_response.value.move_tokens(),
    });
    write_text(
        &output_dir.join("evaluation.json"),
        &serde_json::to_string_pretty(&evaluation).map_err(|error| {
            format!("failed to serialize evaluation: {error}")
        })?,
    )?;

    let lines = build_success_lines(
        mode,
        &capture,
        scene_path,
        &config.deepseek,
        &observe_prompt_version,
        &plan_prompt_version,
        &observe_response,
        &plan_response,
        &observe_calls,
        &plan_calls,
        &observe_rejections,
        &plan_rejections,
        &score,
        output_dir,
        replay_total,
        &warnings,
    );
    write_text(&output_dir.join("report.txt"), &(lines.join("\n") + "\n"))?;
    Ok(ObserveReport {
        lines,
        passed: true,
        output_dir: output_dir.to_path_buf(),
    })
}

fn observe_error_retryable(kind: &DeepSeekErrorKind) -> bool {
    match kind {
        DeepSeekErrorKind::InvalidModelJson(_) => true,
        DeepSeekErrorKind::ObservationRejected(error) => !matches!(
            error,
            ObservationValidationError::LowConfidence { .. }
                | ObservationValidationError::NeedsMoreViews { .. }
                | ObservationValidationError::AmbiguousViews(_)
        ),
        _ => false,
    }
}

fn plan_error_retryable(kind: &DeepSeekErrorKind) -> bool {
    match kind {
        DeepSeekErrorKind::InvalidModelJson(_) => true,
        DeepSeekErrorKind::PlanRejected(error) => !matches!(
            error,
            PlanValidationError::LowConfidence { .. }
                | PlanValidationError::NeedsMoreViews
        ),
        _ => false,
    }
}

fn observe_correction_note(
    previous_response: Option<&str>,
    reason: &str,
) -> String {
    let mut note = String::new();
    if let Some(previous) = previous_response {
        note.push_str("Previous rejected response:\n");
        note.push_str(previous.trim());
        note.push_str("\n\n");
    }
    note.push_str(&format!(
        "Validation error: {reason}\nReturn a corrected CubeObservation JSON object for the same images. Every face value must be an array of exactly 3 rows, and each row must be an array of exactly 3 color strings; do not output a flat 9-element array. If the previous response read the stickers correctly, keep those colors and only fix the JSON structure. Also verify every sticker and face center against the images."
    ));
    note
}

fn plan_correction_note(
    previous_response: Option<&str>,
    reason: &str,
) -> String {
    let mut note = String::new();
    if let Some(previous) = previous_response {
        note.push_str("Previous rejected response:\n");
        note.push_str(previous.trim());
        note.push_str("\n\n");
    }
    note.push_str(&format!(
        "Validation error: {reason}\nReturn a corrected SolvePlan JSON object for the same observation and move budget. Use only Singmaster tokens matching ^[UDLRFB](2|')?$, keep the move count within budget, and copy observation_id exactly. If the previous response was otherwise legal, keep its structure and fix only the reported problem."
    ));
    note
}

fn write_evaluation_and_report(
    output_dir: &Path,
    evaluation: &serde_json::Value,
    report: &ObserveReport,
) -> Result<(), String> {
    write_text(
        &output_dir.join("evaluation.json"),
        &serde_json::to_string_pretty(evaluation).map_err(|error| {
            format!("failed to serialize evaluation: {error}")
        })?,
    )?;
    write_text(
        &output_dir.join("report.txt"),
        &(report.lines.join("\n") + "\n"),
    )
}

fn write_protocol_artifacts(
    output_dir: &Path,
    config: &ConfigBundle,
    scene_path: &Path,
    capture: &ProtocolCapture,
    mode: &str,
    scramble: ProtocolScramble,
    warnings: &[String],
) -> Result<(), String> {
    let mut frames = Vec::with_capacity(capture.views.len());
    for (index, view) in capture.views.iter().enumerate() {
        let encoded = encode_view_jpeg(&view.image, &config.deepseek.images)
            .map_err(|error| {
                format!(
                    "failed to encode protocol view {}: {error}",
                    view.image.view_id
                )
            })?;
        let file_name = format!("view_{:02}.jpg", index + 1);
        fs::write(output_dir.join(&file_name), &encoded.jpeg).map_err(
            |error| {
                format!(
                    "failed to write {}: {error}",
                    output_dir.join(&file_name).display()
                )
            },
        )?;
        frames.push(json!({
            "view_id": view.image.view_id,
            "file": file_name,
            "camera_name": view.image.camera_name,
            "head_pan_rad": view.image.head_pan_rad,
            "head_tilt_rad": view.image.head_tilt_rad,
            "sim_time_s": view.image.sim_time_s,
            "source_width": view.image.width,
            "source_height": view.image.height,
            "encoded_width": encoded.width,
            "encoded_height": encoded.height,
            "jpeg_bytes": encoded.jpeg.len(),
            "jpeg_sha256": encoded.sha256,
            "local_test_only_presentation": view.presentation,
            "local_test_only_visible_faces": view
                .visible_canonical_faces
                .iter()
                .map(|face| face.as_str())
                .collect::<Vec<_>>(),
            "local_test_only_cube_bbox_px": view.cube_bbox_px,
        }));
    }
    let manifest = json!({
        "schema_version": 1,
        "mode": mode,
        "observation_id": M3_OBSERVATION_ID,
        "source_scene": capture.source_scene.display().to_string(),
        "scene_used_for_capture": scene_path.display().to_string(),
        "fixed_scramble": capture.fixed_scramble,
        "scramble_mode": scramble.as_str(),
        "note": "Fixed M3 protocol test-only cube presentations; local manifest is not sent to DeepSeek.",
        "resolution": [CAPTURE_WIDTH, CAPTURE_HEIGHT],
        "cameras": robot_spec::CAPTURE_CAMERAS,
        "view_count": frames.len(),
        "frames": frames,
    });
    write_text(
        &output_dir.join("manifest.json"),
        &serde_json::to_string_pretty(&manifest).map_err(|error| {
            format!("failed to serialize manifest: {error}")
        })?,
    )?;
    if !warnings.is_empty() {
        write_text(
            &output_dir.join("warnings.txt"),
            &(warnings.join("\n") + "\n"),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_success_lines(
    mode: &str,
    capture: &ProtocolCapture,
    scene_path: &Path,
    deepseek: &simbot_core::config::DeepSeekConfig,
    observe_prompt_version: &str,
    plan_prompt_version: &str,
    observe_response: &DeepSeekResponse<ValidatedCubeObservation>,
    plan_response: &DeepSeekResponse<ValidatedSolvePlan>,
    observe_calls: &[CallMetadata],
    plan_calls: &[CallMetadata],
    observe_rejections: &[String],
    plan_rejections: &[String],
    score: &simbot_core::deepseek::ObservationScore,
    output_dir: &Path,
    replay_total: usize,
    warnings: &[String],
) -> Vec<String> {
    let mut lines = vec![
        "simbot observe (M3 DeepSeek observation and solve-plan protocol)"
            .to_owned(),
        format!("Mode: {mode}"),
        format!("Scene: {}", scene_path.display()),
        format!(
            "Protocol setup: {} fixed test-only cube presentations on a passive stand (outside solve loop)",
            capture.views.len()
        ),
        format!("Test scramble: {}", capture.fixed_scramble),
        format!("Observation id: {M3_OBSERVATION_ID}"),
        format!("Model: {} ({})", deepseek.api.model, deepseek.api.base_url),
        format!("Observe prompt: {observe_prompt_version}"),
        format!("Plan prompt: {plan_prompt_version}"),
    ];
    lines.extend(warnings.iter().cloned());
    lines.push(format!(
        "ObserveCube: accepted after {} validation attempt(s) (confidence {:.3}, model={}, latency={} ms, tokens={})",
        observe_calls.len(),
        observe_response.value.observation().confidence,
        observe_response
            .metadata
            .observed_model
            .as_deref()
            .unwrap_or("unknown"),
        observe_response.metadata.latency_ms,
        token_summary(&observe_response.metadata.usage),
    ));
    for (index, reason) in observe_rejections.iter().enumerate() {
        lines.push(format!(
            "  rejected observation attempt {}: {reason}",
            index + 1
        ));
    }
    lines.push(format!(
        "Oracle facelets: {}/{} correct ({:.1}%), wrong={}, unknown={}",
        score.correct_facelets,
        score.total_facelets,
        score.facelet_accuracy * 100.0,
        score.wrong_facelets,
        score.unknown_facelets,
    ));
    let per_face = ["U", "D", "F", "B", "R", "L"]
        .iter()
        .filter_map(|face| {
            score.per_face.get(*face).map(|entry| {
                format!("{face}={}/{}", entry.correct, entry.total)
            })
        })
        .collect::<Vec<_>>()
        .join(" ");
    lines.push(format!("Oracle per face: {per_face}"));
    lines.push(format!(
        "Oracle orientation: {}/{} correct ({:.1}%; exact={}), top={} front={} right={}",
        score.orientation.correct,
        score.orientation.total,
        score.orientation_accuracy * 100.0,
        score.orientation.exact,
        score.orientation.top,
        score.orientation.front,
        score.orientation.right,
    ));
    lines.push(format!(
        "PlanSolve: accepted after {} validation attempt(s) (confidence {:.3}, moves={} [{}], latency={} ms, tokens={})",
        plan_calls.len(),
        plan_response.value.plan().confidence,
        plan_response.value.moves().len(),
        plan_response.value.move_tokens().join(" "),
        plan_response.metadata.latency_ms,
        token_summary(&plan_response.metadata.usage),
    ));
    for (index, reason) in plan_rejections.iter().enumerate() {
        lines.push(format!("  rejected plan attempt {}: {reason}", index + 1));
    }
    lines.push(format!(
        "API metadata: observe_sha256={} plan_sha256={}",
        observe_response
            .metadata
            .response_sha256
            .as_deref()
            .unwrap_or(""),
        plan_response
            .metadata
            .response_sha256
            .as_deref()
            .unwrap_or(""),
    ));
    if mode == "replay" && replay_total > 0 {
        lines.push(format!(
            "Replay bundle: {} responses registered",
            replay_total
        ));
    }
    lines.push(format!("Output: {}", output_dir.display()));
    lines.push("Result: PASS".to_owned());
    lines
}

#[allow(clippy::too_many_arguments)]
fn build_failure_report(
    mode: &str,
    capture: &ProtocolCapture,
    scene_path: &Path,
    output_dir: &Path,
    deepseek: &simbot_core::config::DeepSeekConfig,
    observe_prompt_version: Option<&str>,
    plan_prompt_version: Option<&str>,
    observe_response: Option<&DeepSeekResponse<ValidatedCubeObservation>>,
    error: &DeepSeekError,
    validation_attempts: usize,
    rejection_reasons: &[String],
    replay_total: usize,
    warnings: &[String],
    redactor: &Redactor,
) -> ObserveReport {
    let mut lines = vec![
        "simbot observe (M3 DeepSeek observation and solve-plan protocol)"
            .to_owned(),
        format!("Mode: {mode}"),
        format!("Scene: {}", scene_path.display()),
        format!(
            "Protocol setup: {} fixed test-only cube presentations on a passive stand (outside solve loop)",
            capture.views.len()
        ),
        format!("Test scramble: {}", capture.fixed_scramble),
        format!("Observation id: {M3_OBSERVATION_ID}"),
        format!("Model: {} ({})", deepseek.api.model, deepseek.api.base_url),
    ];
    lines.extend(warnings.iter().cloned());
    if let Some(version) = observe_prompt_version {
        lines.push(format!("Observe prompt: {version}"));
    }
    if let Some(version) = plan_prompt_version {
        lines.push(format!("Plan prompt: {version}"));
    }
    if let Some(observe) = observe_response {
        lines.push(format!(
            "ObserveCube: accepted (confidence {:.3})",
            observe.value.observation().confidence
        ));
    } else {
        lines.push(format!(
            "ObserveCube: rejected after {validation_attempts} validation attempt(s): {}",
            redactor.redact_str(&error.to_string())
        ));
    }
    for (index, reason) in rejection_reasons.iter().enumerate() {
        lines.push(format!("  rejected attempt {}: {reason}", index + 1));
    }
    lines.push(format!(
        "PlanSolve: {}",
        if observe_response.is_some() {
            format!(
                "rejected after {validation_attempts} validation attempt(s): {}",
                redactor.redact_str(&error.to_string())
            )
        } else {
            "not run".to_owned()
        }
    ));
    if mode == "replay" && replay_total > 0 {
        lines.push(format!(
            "Replay bundle: {} responses registered",
            replay_total
        ));
    }
    lines.push(format!(
        "API attempts in final call: {} (latency {} ms)",
        error.metadata.attempts, error.metadata.latency_ms
    ));
    lines.push("Result: FAIL".to_owned());
    ObserveReport {
        lines,
        passed: false,
        output_dir: output_dir.to_path_buf(),
    }
}

fn token_summary(usage: &TokenUsage) -> String {
    match (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    ) {
        (Some(prompt), Some(completion), Some(total)) => {
            format!("{total} total ({prompt} prompt, {completion} completion)")
        }
        (_, _, Some(total)) => format!("{total} total"),
        _ => "n/a".to_owned(),
    }
}

fn write_text(path: &Path, contents: &str) -> Result<(), String> {
    fs::write(path, contents)
        .map_err(|error| format!("failed to write {}: {error}", path.display()))
}
