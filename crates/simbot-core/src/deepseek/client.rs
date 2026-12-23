//! DeepSeek chat-completions client for `ObserveCube` and `PlanSolve`.
//!
//! The client owns retry/backoff policy, request metadata, response hashing,
//! strict model-output validation, and token/timing accounting. It never logs
//! request bodies, image payloads, authorization headers, or API keys.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tracing::{info, warn};
use ureq::Agent;

use crate::{
    config::DeepSeekConfig,
    deepseek::{
        encode::sha256_hex,
        key::DeepSeekKey,
        prompt::{
            ObserveCubeRequest, PlanSolveRequest, PreparedImageView,
            RequestError, prepare_observe_request, prepare_plan_request,
        },
        protocol::{
            ObservationValidationError, PlanValidationError,
            ValidatedCubeObservation, ValidatedSolvePlan, ValidationPolicy,
        },
    },
    redaction::Redactor,
};

/// DeepSeek protocol operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeepSeekOperation {
    /// Images to structured cube observation.
    ObserveCube,
    /// Validated observation to Singmaster solve plan.
    PlanSolve,
}

impl DeepSeekOperation {
    /// Stable snake_case operation label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ObserveCube => "observe_cube",
            Self::PlanSolve => "plan_solve",
        }
    }
}

/// Token accounting reported by the API, when present.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize,
)]
pub struct TokenUsage {
    /// Input/prompt tokens.
    pub prompt_tokens: Option<u64>,
    /// Output/completion tokens.
    pub completion_tokens: Option<u64>,
    /// Total tokens.
    pub total_tokens: Option<u64>,
}

/// One HTTP response returned by a DeepSeek transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekHttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response headers with lowercase names.
    pub headers: BTreeMap<String, String>,
    /// Raw response body.
    pub body: String,
}

/// Minimal HTTP transport abstraction for live, mock, and replay tests.
pub trait DeepSeekTransport {
    /// Send one JSON POST request.
    fn post_json(
        &self,
        url: &str,
        authorization: Option<&str>,
        body: &str,
    ) -> Result<DeepSeekHttpResponse, String>;

    /// Whether the transport requires a real API key.
    fn requires_authorization(&self) -> bool {
        true
    }
}

/// Live HTTP transport backed by a `ureq` agent.
pub struct UreqTransport<'a> {
    agent: &'a Agent,
}

impl<'a> UreqTransport<'a> {
    /// Wrap an existing agent.
    pub fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }
}

impl DeepSeekTransport for UreqTransport<'_> {
    fn post_json(
        &self,
        url: &str,
        authorization: Option<&str>,
        body: &str,
    ) -> Result<DeepSeekHttpResponse, String> {
        let authorization = authorization.ok_or_else(|| {
            "missing API key for live DeepSeek request".to_owned()
        })?;
        let response = self
            .agent
            .post(url)
            .header("Authorization", authorization)
            .header("Accept", "application/json")
            .header("Content-Type", "application/json")
            .send(body)
            .map_err(|error| error.to_string())?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .map(|(name, value)| {
                (
                    name.as_str().to_ascii_lowercase(),
                    value.to_str().unwrap_or_default().to_owned(),
                )
            })
            .collect();
        let body = response
            .into_body()
            .read_to_string()
            .map_err(|error| error.to_string())?;
        Ok(DeepSeekHttpResponse {
            status,
            headers,
            body,
        })
    }
}

/// Metadata recorded for one DeepSeek call. It never contains the API key,
/// authorization header, request body, or image bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallMetadata {
    /// Operation performed.
    pub operation: DeepSeekOperation,
    /// Prompt template version.
    pub prompt_version: String,
    /// Request URL.
    pub url: String,
    /// Configured model.
    pub model: String,
    /// Model id reported by the response, when present.
    pub observed_model: Option<String>,
    /// Serialized request body byte count.
    pub request_bytes: usize,
    /// SHA-256 of the serialized request body.
    pub request_sha256: String,
    /// HTTP status of the final response.
    pub response_http_status: Option<u16>,
    /// Raw response byte count of the final response.
    pub response_bytes: usize,
    /// SHA-256 of the raw final response body.
    pub response_sha256: Option<String>,
    /// Number of HTTP attempts made.
    pub attempts: u32,
    /// End-to-end call latency in milliseconds.
    pub latency_ms: u64,
    /// Token usage reported by the API.
    pub usage: TokenUsage,
    /// Chat-completion finish reason, when present.
    pub finish_reason: Option<String>,
    /// Encoded image metadata (empty for `PlanSolve`).
    pub images: Vec<PreparedImageView>,
    /// Sanitized reasons for each retry.
    pub retry_reasons: Vec<String>,
    /// Delay applied before each retry in milliseconds.
    pub retry_delays_ms: Vec<u64>,
    /// Sanitized final error, when the call failed.
    pub error: Option<String>,
}

impl CallMetadata {
    /// Construct metadata with only operation, prompt, URL, and model set.
    pub fn minimal(
        operation: DeepSeekOperation,
        prompt_version: &str,
        url: &str,
        model: &str,
    ) -> Self {
        Self {
            operation,
            prompt_version: prompt_version.to_owned(),
            url: url.to_owned(),
            model: model.to_owned(),
            observed_model: None,
            request_bytes: 0,
            request_sha256: String::new(),
            response_http_status: None,
            response_bytes: 0,
            response_sha256: None,
            attempts: 0,
            latency_ms: 0,
            usage: TokenUsage::default(),
            finish_reason: None,
            images: Vec::new(),
            retry_reasons: Vec::new(),
            retry_delays_ms: Vec::new(),
            error: None,
        }
    }

    /// Render a safe, redacted summary for reports and logs.
    pub fn render(&self) -> String {
        let mut lines = Vec::new();
        lines.push(format!("Operation: {}", self.operation.as_str()));
        lines.push(format!("Prompt version: {}", self.prompt_version));
        lines.push(format!("URL: {}", self.url));
        lines.push(format!("Model: {}", self.model));
        if let Some(model) = &self.observed_model {
            lines.push(format!("Response model: {model}"));
        }
        lines.push(format!(
            "Attempts: {} (retries: {})",
            self.attempts,
            self.retry_reasons.len()
        ));
        lines.push(format!("Latency: {} ms", self.latency_ms));
        lines.push(format!(
            "Request: {} bytes sha256={}",
            self.request_bytes, self.request_sha256
        ));
        match self.response_http_status {
            Some(status) => lines.push(format!(
                "Response: HTTP {status}, {} bytes sha256={}",
                self.response_bytes,
                self.response_sha256.as_deref().unwrap_or("")
            )),
            None => lines.push("Response: none".to_owned()),
        }
        if !self.images.is_empty() {
            let total_bytes: usize =
                self.images.iter().map(|image| image.jpeg_bytes).sum();
            lines.push(format!(
                "Images: {} ({} JPEG bytes)",
                self.images.len(),
                total_bytes
            ));
        }
        lines.push(format!(
            "Tokens: prompt={:?} completion={:?} total={:?}",
            self.usage.prompt_tokens,
            self.usage.completion_tokens,
            self.usage.total_tokens
        ));
        if let Some(reason) = &self.finish_reason {
            lines.push(format!("Finish reason: {reason}"));
        }
        for (index, reason) in self.retry_reasons.iter().enumerate() {
            let delay = self.retry_delays_ms.get(index).copied().unwrap_or(0);
            lines.push(format!("Retry {}: {reason} ({delay} ms)", index + 1));
        }
        if let Some(error) = &self.error {
            lines.push(format!("Error: {error}"));
        }
        lines.join("\n")
    }
}

/// Successful call result and its metadata.
#[derive(Debug, Clone)]
pub struct DeepSeekResponse<T> {
    /// Validated model output.
    pub value: T,
    /// Redacted call metadata.
    pub metadata: CallMetadata,
    /// Model message content that was parsed and validated.
    pub model_content: String,
}

/// DeepSeek client failure with safe metadata attached.
#[derive(Debug, Error)]
#[error("{kind}")]
pub struct DeepSeekError {
    /// Categorized error.
    pub kind: DeepSeekErrorKind,
    /// Redacted call metadata.
    pub metadata: Box<CallMetadata>,
    /// Redacted model message content, when a response was parsed.
    pub model_content: Option<String>,
}

/// Categorized DeepSeek client error.
#[derive(Debug, Error)]
pub enum DeepSeekErrorKind {
    /// Request construction failed before any network call.
    #[error("invalid DeepSeek request: {0}")]
    InvalidRequest(#[from] RequestError),
    /// No API key was available for a live transport.
    #[error("missing DeepSeek API key")]
    MissingKey,
    /// Transport-level failure after retries.
    #[error("DeepSeek network error: {0}")]
    Network(String),
    /// Non-retryable or retry-exhausted HTTP error.
    #[error("DeepSeek endpoint returned HTTP {status}: {detail}")]
    HttpStatus {
        /// Final HTTP status.
        status: u16,
        /// Sanitized error detail.
        detail: String,
    },
    /// The API envelope was not valid JSON or lacked required fields.
    #[error("DeepSeek response was not a valid chat completion: {0}")]
    InvalidApiResponse(String),
    /// The chat completion contained no message content.
    #[error(
        "DeepSeek response contained no message content (finish_reason={finish_reason:?})"
    )]
    EmptyContent {
        /// Finish reason reported by the API, when present.
        finish_reason: Option<String>,
    },
    /// Message content was not a valid protocol JSON object.
    #[error("DeepSeek model output was not valid JSON: {0}")]
    InvalidModelJson(String),
    /// Observation parsing or validation failed.
    #[error("DeepSeek observation was rejected: {0}")]
    ObservationRejected(#[from] ObservationValidationError),
    /// Plan parsing or validation failed.
    #[error("DeepSeek plan was rejected: {0}")]
    PlanRejected(#[from] PlanValidationError),
}

/// Client for the two M3 DeepSeek calls.
pub struct DeepSeekClient<'a> {
    config: &'a DeepSeekConfig,
    key: Option<&'a DeepSeekKey>,
    transport: &'a dyn DeepSeekTransport,
}

impl<'a> DeepSeekClient<'a> {
    /// Build a client over a configured transport.
    ///
    /// `key` is required for live transports and optional for recorded-response
    /// replay transports.
    pub fn new(
        config: &'a DeepSeekConfig,
        key: Option<&'a DeepSeekKey>,
        transport: &'a dyn DeepSeekTransport,
    ) -> Self {
        Self {
            config,
            key,
            transport,
        }
    }

    /// Run `ObserveCube` and validate the returned observation.
    pub fn observe_cube(
        &self,
        request: &ObserveCubeRequest,
    ) -> Result<DeepSeekResponse<ValidatedCubeObservation>, DeepSeekError> {
        let url = chat_url(&self.config.api.base_url);
        let prepared = match prepare_observe_request(request, self.config) {
            Ok(prepared) => prepared,
            Err(error) => {
                let mut metadata = CallMetadata::minimal(
                    DeepSeekOperation::ObserveCube,
                    crate::deepseek::prompt::OBSERVE_PROMPT_VERSION,
                    &url,
                    &self.config.api.model,
                );
                metadata.error = Some(error.to_string());
                return Err(DeepSeekError {
                    kind: DeepSeekErrorKind::InvalidRequest(error),
                    metadata: Box::new(metadata),
                    model_content: None,
                });
            }
        };
        let mut metadata = CallMetadata::minimal(
            DeepSeekOperation::ObserveCube,
            &prepared.prompt_version,
            &url,
            &prepared.model,
        );
        metadata.request_bytes = prepared.body_json.len();
        metadata.request_sha256 = sha256_hex(prepared.body_json.as_bytes());
        metadata.images = prepared.images.clone();

        let response = match self.send_with_retries(
            &url,
            &prepared.body_json,
            &mut metadata,
        ) {
            Ok(response) => response,
            Err(kind) => {
                self.record_error(&mut metadata, &kind);
                return Err(DeepSeekError {
                    kind,
                    metadata: Box::new(metadata),
                    model_content: None,
                });
            }
        };
        let content = match parse_chat_content(
            &response.body,
            &mut metadata,
            &self.redactor(),
        ) {
            Ok(content) => content,
            Err(kind) => {
                self.record_error(&mut metadata, &kind);
                return Err(DeepSeekError {
                    kind,
                    metadata: Box::new(metadata),
                    model_content: None,
                });
            }
        };
        let policy = ValidationPolicy::from_config(&self.config.validation);
        let observation: crate::deepseek::protocol::CubeObservation =
            match serde_json::from_str(&content) {
                Ok(observation) => observation,
                Err(error) => {
                    let kind = DeepSeekErrorKind::InvalidModelJson(sanitize(
                        &self.redactor(),
                        &error.to_string(),
                    ));
                    self.record_error(&mut metadata, &kind);
                    return Err(DeepSeekError {
                        kind,
                        metadata: Box::new(metadata),
                        model_content: Some(sanitize_model_content(
                            &self.redactor(),
                            &content,
                        )),
                    });
                }
            };
        let validated =
            match ValidatedCubeObservation::new(observation, &policy) {
                Ok(validated) => validated,
                Err(error) => {
                    let kind = DeepSeekErrorKind::ObservationRejected(error);
                    self.record_error(&mut metadata, &kind);
                    return Err(DeepSeekError {
                        kind,
                        metadata: Box::new(metadata),
                        model_content: Some(sanitize_model_content(
                            &self.redactor(),
                            &content,
                        )),
                    });
                }
            };
        self.log_success(&metadata);
        Ok(DeepSeekResponse {
            value: validated,
            metadata,
            model_content: content,
        })
    }

    /// Run `PlanSolve` from a validated observation and validate the plan.
    pub fn plan_solve(
        &self,
        request: &PlanSolveRequest,
    ) -> Result<DeepSeekResponse<ValidatedSolvePlan>, DeepSeekError> {
        let url = chat_url(&self.config.api.base_url);
        let prepared = match prepare_plan_request(request, self.config) {
            Ok(prepared) => prepared,
            Err(error) => {
                let mut metadata = CallMetadata::minimal(
                    DeepSeekOperation::PlanSolve,
                    crate::deepseek::prompt::PLAN_PROMPT_VERSION,
                    &url,
                    &self.config.api.model,
                );
                metadata.error = Some(error.to_string());
                return Err(DeepSeekError {
                    kind: DeepSeekErrorKind::InvalidRequest(error),
                    metadata: Box::new(metadata),
                    model_content: None,
                });
            }
        };
        let mut metadata = CallMetadata::minimal(
            DeepSeekOperation::PlanSolve,
            &prepared.prompt_version,
            &url,
            &prepared.model,
        );
        metadata.request_bytes = prepared.body_json.len();
        metadata.request_sha256 = sha256_hex(prepared.body_json.as_bytes());

        let response = match self.send_with_retries(
            &url,
            &prepared.body_json,
            &mut metadata,
        ) {
            Ok(response) => response,
            Err(kind) => {
                self.record_error(&mut metadata, &kind);
                return Err(DeepSeekError {
                    kind,
                    metadata: Box::new(metadata),
                    model_content: None,
                });
            }
        };
        let content = match parse_chat_content(
            &response.body,
            &mut metadata,
            &self.redactor(),
        ) {
            Ok(content) => content,
            Err(kind) => {
                self.record_error(&mut metadata, &kind);
                return Err(DeepSeekError {
                    kind,
                    metadata: Box::new(metadata),
                    model_content: None,
                });
            }
        };
        let policy = ValidationPolicy {
            min_confidence: self.config.validation.min_confidence,
            max_moves_per_plan: prepared.max_moves,
        };
        let validated = match ValidatedSolvePlan::from_json(
            &content,
            &prepared.observation_id,
            &policy,
        ) {
            Ok(validated) => validated,
            Err(error) => {
                let kind = DeepSeekErrorKind::PlanRejected(error);
                self.record_error(&mut metadata, &kind);
                return Err(DeepSeekError {
                    kind,
                    metadata: Box::new(metadata),
                    model_content: Some(sanitize_model_content(
                        &self.redactor(),
                        &content,
                    )),
                });
            }
        };
        self.log_success(&metadata);
        Ok(DeepSeekResponse {
            value: validated,
            metadata,
            model_content: content,
        })
    }

    fn redactor(&self) -> Redactor {
        self.key.map_or_else(Redactor::default, |key| {
            Redactor::from_secret(key.expose_secret())
        })
    }

    fn send_with_retries(
        &self,
        url: &str,
        body: &str,
        metadata: &mut CallMetadata,
    ) -> Result<DeepSeekHttpResponse, DeepSeekErrorKind> {
        let redactor = self.redactor();
        if self.key.is_none() && self.transport.requires_authorization() {
            return Err(DeepSeekErrorKind::MissingKey);
        }
        let authorization = self
            .key
            .map(|key| format!("Bearer {}", key.expose_secret()));
        let max_attempts = self.config.api.max_retries.saturating_add(1);
        let started = Instant::now();

        for attempt in 0..max_attempts {
            metadata.attempts = attempt + 1;
            let attempt_result =
                self.transport
                    .post_json(url, authorization.as_deref(), body);
            match attempt_result {
                Ok(response) => {
                    metadata.response_http_status = Some(response.status);
                    metadata.response_bytes = response.body.len();
                    metadata.response_sha256 =
                        Some(sha256_hex(response.body.as_bytes()));
                    if (200..300).contains(&response.status) {
                        metadata.latency_ms = elapsed_ms(started);
                        return Ok(response);
                    }
                    let summary =
                        sanitize(&redactor, &api_error_summary(&response.body));
                    let retryable = response.status == 429
                        || (500..=599).contains(&response.status);
                    if retryable && attempt + 1 < max_attempts {
                        let delay_s = if response.status == 429 {
                            retry_after_seconds(&response.headers).unwrap_or(
                                backoff_delay_s(
                                    self.config.api.retry_backoff_s,
                                    attempt,
                                ),
                            )
                        } else {
                            backoff_delay_s(
                                self.config.api.retry_backoff_s,
                                attempt,
                            )
                        };
                        let delay_ms = seconds_to_ms(delay_s);
                        metadata.retry_reasons.push(format!(
                            "HTTP {}: {}",
                            response.status, summary
                        ));
                        metadata.retry_delays_ms.push(delay_ms);
                        warn!(
                            operation = metadata.operation.as_str(),
                            attempt = attempt + 1,
                            status = response.status,
                            delay_ms,
                            "retrying DeepSeek request after HTTP error"
                        );
                        sleep_ms(delay_ms);
                        continue;
                    }
                    metadata.latency_ms = elapsed_ms(started);
                    return Err(DeepSeekErrorKind::HttpStatus {
                        status: response.status,
                        detail: summary,
                    });
                }
                Err(error) => {
                    metadata.response_http_status = None;
                    metadata.response_bytes = 0;
                    metadata.response_sha256 = None;
                    let summary = sanitize(&redactor, &error);
                    if attempt + 1 < max_attempts {
                        let delay_s = backoff_delay_s(
                            self.config.api.retry_backoff_s,
                            attempt,
                        );
                        let delay_ms = seconds_to_ms(delay_s);
                        metadata
                            .retry_reasons
                            .push(format!("network error: {summary}"));
                        metadata.retry_delays_ms.push(delay_ms);
                        warn!(
                            operation = metadata.operation.as_str(),
                            attempt = attempt + 1,
                            delay_ms,
                            "retrying DeepSeek request after network error"
                        );
                        sleep_ms(delay_ms);
                        continue;
                    }
                    metadata.latency_ms = elapsed_ms(started);
                    return Err(DeepSeekErrorKind::Network(summary));
                }
            }
        }
        metadata.latency_ms = elapsed_ms(started);
        Err(DeepSeekErrorKind::Network(
            "retry loop exhausted without a response".to_owned(),
        ))
    }

    fn record_error(
        &self,
        metadata: &mut CallMetadata,
        kind: &DeepSeekErrorKind,
    ) {
        let detail = sanitize(&self.redactor(), &kind.to_string());
        metadata.error = Some(detail);
        warn!(
            operation = metadata.operation.as_str(),
            attempts = metadata.attempts,
            error = %metadata.error.as_deref().unwrap_or(""),
            "DeepSeek call failed"
        );
    }

    fn log_success(&self, metadata: &CallMetadata) {
        info!(
            operation = metadata.operation.as_str(),
            attempts = metadata.attempts,
            latency_ms = metadata.latency_ms,
            status = metadata.response_http_status.unwrap_or(0),
            prompt_tokens = metadata.usage.prompt_tokens.unwrap_or(0),
            completion_tokens = metadata.usage.completion_tokens.unwrap_or(0),
            total_tokens = metadata.usage.total_tokens.unwrap_or(0),
            request_sha256 = %metadata.request_sha256,
            response_sha256 = %metadata.response_sha256.as_deref().unwrap_or(""),
            "DeepSeek call completed"
        );
    }
}

fn chat_url(base_url: &str) -> String {
    format!("{}/chat/completions", base_url.trim_end_matches('/'))
}

fn parse_chat_content(
    body: &str,
    metadata: &mut CallMetadata,
    redactor: &Redactor,
) -> Result<String, DeepSeekErrorKind> {
    let value: Value = serde_json::from_str(body).map_err(|error| {
        DeepSeekErrorKind::InvalidApiResponse(sanitize(
            redactor,
            &error.to_string(),
        ))
    })?;
    if let Some(error) = value.get("error") {
        return Err(DeepSeekErrorKind::InvalidApiResponse(sanitize(
            redactor,
            &format!("API error object: {error}"),
        )));
    }
    metadata.observed_model = value
        .get("model")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    if let Some(usage) = value.get("usage") {
        metadata.usage = TokenUsage {
            prompt_tokens: usage
                .get("prompt_tokens")
                .or_else(|| usage.get("input_tokens"))
                .and_then(Value::as_u64),
            completion_tokens: usage
                .get("completion_tokens")
                .or_else(|| usage.get("output_tokens"))
                .and_then(Value::as_u64),
            total_tokens: usage.get("total_tokens").and_then(Value::as_u64),
        };
    }
    let choice = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| {
            DeepSeekErrorKind::InvalidApiResponse(
                "response is missing a non-empty `choices` array".to_owned(),
            )
        })?;
    metadata.finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let finish_reason = metadata.finish_reason.clone();
    let content = choice
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| DeepSeekErrorKind::EmptyContent {
            finish_reason: finish_reason.clone(),
        })?;
    if content.trim().is_empty() {
        return Err(DeepSeekErrorKind::EmptyContent { finish_reason });
    }
    Ok(content.to_owned())
}

fn api_error_summary(body: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        if let Some(error) = value.get("error") {
            if let Some(message) = error.get("message").and_then(Value::as_str)
            {
                let code = error
                    .get("code")
                    .and_then(Value::as_str)
                    .or_else(|| error.get("type").and_then(Value::as_str));
                return match code {
                    Some(code) if !code.is_empty() => {
                        format!("{message} ({code})")
                    }
                    _ => message.to_owned(),
                };
            }
            if let Some(message) = error.as_str() {
                return message.to_owned();
            }
        }
        if let Some(message) = value.get("message").and_then(Value::as_str) {
            return message.to_owned();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "empty response body".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn sanitize(redactor: &Redactor, text: &str) -> String {
    let redacted = redactor.redact_str(text);
    let cleaned: String = redacted
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.chars().count() > 320 {
        let truncated: String = trimmed.chars().take(320).collect();
        format!("{truncated}...")
    } else {
        trimmed.to_owned()
    }
}

fn sanitize_model_content(redactor: &Redactor, text: &str) -> String {
    let redacted = redactor.redact_str(text);
    let cleaned: String = redacted
        .chars()
        .map(|character| {
            if character.is_control() && character != '\n' && character != '\t'
            {
                ' '
            } else {
                character
            }
        })
        .collect();
    if cleaned.chars().count() > 16_384 {
        let truncated: String = cleaned.chars().take(16_384).collect();
        format!("{truncated}...")
    } else {
        cleaned
    }
}

fn retry_after_seconds(headers: &BTreeMap<String, String>) -> Option<f64> {
    headers
        .get("retry-after")
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
        .map(|seconds| seconds.min(60.0))
}

fn backoff_delay_s(base_s: f64, failed_attempt: u32) -> f64 {
    if !base_s.is_finite() || base_s <= 0.0 {
        return 0.0;
    }
    let factor = 2.0_f64.powi(failed_attempt.min(16) as i32);
    (base_s * factor).min(60.0)
}

fn seconds_to_ms(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        0
    } else {
        (seconds * 1000.0).round() as u64
    }
}

fn sleep_ms(milliseconds: u64) {
    if milliseconds > 0 {
        std::thread::sleep(Duration::from_millis(milliseconds));
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, collections::VecDeque};

    use super::*;
    use crate::{
        config::{
            DeepSeekApiConfig, DeepSeekBudgetConfig, DeepSeekImageConfig,
            DeepSeekInferenceConfig, DeepSeekValidationConfig,
        },
        deepseek::{
            encode::ImageView,
            protocol::{
                CubeFaceGrids, CubeObservation, CubeOrientation,
                OBSERVATION_SCHEMA_VERSION, StickerColor,
            },
        },
    };

    const SECRET: &str = "sk-test-m3-client-secret-1234567890";

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        url: String,
        authorization: Option<String>,
        body: String,
    }

    struct FakeTransport {
        responses: RefCell<VecDeque<Result<DeepSeekHttpResponse, String>>>,
        requests: RefCell<Vec<RecordedRequest>>,
        requires_auth: bool,
    }

    impl FakeTransport {
        fn new(responses: Vec<Result<DeepSeekHttpResponse, String>>) -> Self {
            Self {
                responses: RefCell::new(responses.into()),
                requests: RefCell::new(Vec::new()),
                requires_auth: true,
            }
        }

        fn replay(
            responses: Vec<Result<DeepSeekHttpResponse, String>>,
        ) -> Self {
            let mut transport = Self::new(responses);
            transport.requires_auth = false;
            transport
        }

        fn take_requests(&self) -> Vec<RecordedRequest> {
            self.requests.borrow().clone()
        }
    }

    impl DeepSeekTransport for FakeTransport {
        fn post_json(
            &self,
            url: &str,
            authorization: Option<&str>,
            body: &str,
        ) -> Result<DeepSeekHttpResponse, String> {
            self.requests.borrow_mut().push(RecordedRequest {
                url: url.to_owned(),
                authorization: authorization.map(ToOwned::to_owned),
                body: body.to_owned(),
            });
            self.responses
                .borrow_mut()
                .pop_front()
                .unwrap_or_else(|| Err("no fake response".to_owned()))
        }

        fn requires_authorization(&self) -> bool {
            self.requires_auth
        }
    }

    fn test_config(base_url: &str) -> DeepSeekConfig {
        DeepSeekConfig {
            api: DeepSeekApiConfig {
                base_url: base_url.to_owned(),
                model: "deepseek-flash".to_owned(),
                connect_timeout_s: 2.0,
                request_timeout_s: 5.0,
                max_retries: 2,
                retry_backoff_s: 0.0,
            },
            images: DeepSeekImageConfig {
                min_per_observation: 3,
                max_per_observation: 6,
                max_width_px: 640,
                max_height_px: 480,
                jpeg_quality: 85,
            },
            inference: DeepSeekInferenceConfig {
                temperature: 0.1,
                max_output_tokens: 1024,
                response_format: "json_object".to_owned(),
                reasoning_effort: "high".to_owned(),
            },
            validation: DeepSeekValidationConfig {
                min_confidence: 0.75,
                max_moves_per_plan: 20,
            },
            budgets: DeepSeekBudgetConfig {
                replan_every_n_moves: 1,
                max_api_calls_per_solve: 120,
                max_total_moves_per_solve: 200,
                max_wall_time_s: 1800.0,
                max_consecutive_invalid_responses: 2,
                max_consecutive_failed_turns: 1,
                max_no_progress_plans: 3,
                max_drops: 0,
                max_regrasp_attempts: 1,
            },
        }
    }

    fn view(index: usize) -> ImageView {
        let mut rgb8 = vec![20_u8; 16 * 12 * 3];
        for (offset, value) in rgb8.iter_mut().enumerate() {
            *value = ((offset * 3 + index * 29) % 240) as u8;
        }
        ImageView::new(
            format!("view_{index:02}"),
            if index.is_multiple_of(2) {
                "eye_left"
            } else {
                "eye_right"
            },
            0.0,
            0.8,
            0.1 * index as f64,
            16,
            12,
            rgb8,
        )
        .expect("view")
    }

    fn observe_request() -> ObserveCubeRequest {
        ObserveCubeRequest::new("obs-0001", (0..3).map(view).collect())
            .expect("request")
    }

    fn observation_content() -> String {
        let grid = [[StickerColor::White; 3]; 3];
        let observation = CubeObservation {
            schema_version: OBSERVATION_SCHEMA_VERSION,
            observation_id: "obs-0001".to_owned(),
            faces: CubeFaceGrids {
                u: grid,
                d: [[StickerColor::Yellow; 3]; 3],
                f: [[StickerColor::Green; 3]; 3],
                b: [[StickerColor::Blue; 3]; 3],
                r: [[StickerColor::Red; 3]; 3],
                l: [[StickerColor::Orange; 3]; 3],
            },
            orientation: CubeOrientation {
                top: StickerColor::White,
                front: StickerColor::Green,
                right: StickerColor::Red,
            },
            confidence: 0.94,
            ambiguous_views: Vec::new(),
            needs_more_views: false,
            requested_views: Vec::new(),
        };
        serde_json::to_string(&observation).expect("json")
    }

    fn chat_response(content: &str) -> DeepSeekHttpResponse {
        let body = serde_json::json!({
            "id": "chatcmpl-test",
            "model": "deepseek-flash",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 340,
                "total_tokens": 1540
            }
        })
        .to_string();
        DeepSeekHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body,
        }
    }

    fn error_response(status: u16, message: &str) -> DeepSeekHttpResponse {
        DeepSeekHttpResponse {
            status,
            headers: BTreeMap::new(),
            body: serde_json::json!({
                "error": {"message": message, "type": "test_error"}
            })
            .to_string(),
        }
    }

    #[test]
    fn observe_happy_path_sends_auth_and_returns_validated_observation() {
        let config = test_config("https://api.deepseek.com/");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let transport =
            FakeTransport::new(vec![Ok(chat_response(&observation_content()))]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);

        let response =
            client.observe_cube(&observe_request()).expect("observe");

        let requests = transport.take_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0].url,
            "https://api.deepseek.com/chat/completions"
        );
        let expected_authorization = format!("Bearer {SECRET}");
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(expected_authorization.as_str())
        );
        let request_body: Value =
            serde_json::from_str(&requests[0].body).expect("request JSON");
        assert_eq!(request_body["model"], "deepseek-flash");
        assert_eq!(response.value.observation_id(), "obs-0001");
        assert_eq!(response.metadata.attempts, 1);
        assert_eq!(response.metadata.response_http_status, Some(200));
        assert_eq!(
            response.metadata.observed_model.as_deref(),
            Some("deepseek-flash")
        );
        assert_eq!(response.metadata.usage.prompt_tokens, Some(1200));
        assert_eq!(response.metadata.usage.completion_tokens, Some(340));
        assert_eq!(response.metadata.usage.total_tokens, Some(1540));
        assert_eq!(response.metadata.images.len(), 3);
        assert_eq!(response.metadata.request_sha256.len(), 64);
        let response_hash = response
            .metadata
            .response_sha256
            .as_deref()
            .expect("response hash");
        assert_eq!(response_hash.len(), 64);
        assert!(!response.metadata.render().contains(SECRET));
    }

    #[test]
    fn retries_network_and_5xx_errors_then_succeeds() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let transport = FakeTransport::new(vec![
            Err("connection reset".to_owned()),
            Ok(error_response(503, "temporarily unavailable")),
            Ok(chat_response(&observation_content())),
        ]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);

        let response = client
            .observe_cube(&observe_request())
            .expect("observe after retries");

        assert_eq!(response.metadata.attempts, 3);
        assert_eq!(response.metadata.retry_reasons.len(), 2);
        assert_eq!(transport.take_requests().len(), 3);
    }

    #[test]
    fn retries_429_and_honors_retry_after() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let mut rate_limited = error_response(429, "rate limit");
        rate_limited
            .headers
            .insert("retry-after".to_owned(), "0".to_owned());
        let transport = FakeTransport::new(vec![
            Ok(rate_limited),
            Ok(chat_response(&observation_content())),
        ]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);

        let response = client
            .observe_cube(&observe_request())
            .expect("observe after 429");

        assert_eq!(response.metadata.attempts, 2);
        assert_eq!(response.metadata.retry_delays_ms, vec![0]);
        assert!(response.metadata.retry_reasons[0].contains("HTTP 429"));
    }

    #[test]
    fn four_xx_errors_are_not_retried_and_redact_the_key() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let transport = FakeTransport::new(vec![Ok(error_response(
            401,
            &format!("invalid api key {SECRET}"),
        ))]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);

        let error = client
            .observe_cube(&observe_request())
            .expect_err("must reject");

        assert!(matches!(
            error.kind,
            DeepSeekErrorKind::HttpStatus { status: 401, .. }
        ));
        assert_eq!(error.metadata.attempts, 1);
        assert_eq!(transport.take_requests().len(), 1);
        let combined = format!("{error}\n{}", error.metadata.render());
        assert!(!combined.contains(SECRET));
        assert!(combined.contains("[REDACTED]"));
    }

    #[test]
    fn exhausted_retries_return_network_and_http_errors() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let transport = FakeTransport::new(vec![
            Err("timeout".to_owned()),
            Err("timeout".to_owned()),
            Err("timeout".to_owned()),
        ]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);
        let error = client
            .observe_cube(&observe_request())
            .expect_err("must fail");
        assert!(matches!(error.kind, DeepSeekErrorKind::Network(_)));
        assert_eq!(error.metadata.attempts, 3);

        let transport = FakeTransport::new(vec![
            Ok(error_response(500, "server error")),
            Ok(error_response(500, "server error")),
            Ok(error_response(500, "server error")),
        ]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);
        let error = client
            .observe_cube(&observe_request())
            .expect_err("must fail");
        assert!(matches!(
            error.kind,
            DeepSeekErrorKind::HttpStatus { status: 500, .. }
        ));
        assert_eq!(error.metadata.attempts, 3);
    }

    #[test]
    fn invalid_model_json_and_prose_are_rejected() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        for content in ["not json", "```json\n{}\n```"] {
            let transport =
                FakeTransport::new(vec![Ok(chat_response(content))]);
            let client = DeepSeekClient::new(&config, Some(&key), &transport);
            let error = client
                .observe_cube(&observe_request())
                .expect_err("must reject");
            assert!(matches!(
                error.kind,
                DeepSeekErrorKind::InvalidModelJson(_)
            ));
            assert_eq!(transport.take_requests().len(), 1);
        }
    }

    #[test]
    fn invalid_observation_is_rejected_without_planning() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let mut value: Value =
            serde_json::from_str(&observation_content()).expect("json");
        value["confidence"] = serde_json::json!(0.2);
        let transport =
            FakeTransport::new(vec![Ok(chat_response(&value.to_string()))]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);

        let error = client
            .observe_cube(&observe_request())
            .expect_err("must reject");

        assert!(matches!(
            error.kind,
            DeepSeekErrorKind::ObservationRejected(
                ObservationValidationError::LowConfidence { .. }
            )
        ));
        assert_eq!(transport.take_requests().len(), 1);
    }

    #[test]
    fn plan_happy_path_validates_moves_and_observation_id() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let observation = ValidatedCubeObservation::from_json(
            &observation_content(),
            &ValidationPolicy {
                min_confidence: 0.75,
                max_moves_per_plan: 20,
            },
        )
        .expect("valid observation");
        let transport = FakeTransport::new(vec![Ok(chat_response(
            r#"{"schema_version":1,"observation_id":"obs-0001","moves":["U","R'","F2"],"confidence":0.9,"needs_more_views":false,"notes":"fixed fixture"}"#,
        ))]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);
        let request = PlanSolveRequest::solve_cube(observation, 10)
            .expect("plan request");

        let response = client.plan_solve(&request).expect("plan");

        assert_eq!(response.value.move_tokens(), vec!["U", "R'", "F2"]);
        let requests = transport.take_requests();
        assert_eq!(requests.len(), 1);
        let body: Value =
            serde_json::from_str(&requests[0].body).expect("request JSON");
        let content = body["messages"][1]["content"].as_str().expect("content");
        assert!(content.contains("at most 10 moves"));
        assert!(content.contains("obs-0001"));
    }

    #[test]
    fn illegal_plan_move_and_mismatched_id_are_rejected() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let policy = ValidationPolicy {
            min_confidence: 0.75,
            max_moves_per_plan: 20,
        };
        let observation = ValidatedCubeObservation::from_json(
            &observation_content(),
            &policy,
        )
        .expect("valid observation");
        let request = PlanSolveRequest::solve_cube(observation, 10)
            .expect("plan request");

        for content in [
            r#"{"schema_version":1,"observation_id":"obs-0001","moves":["X"],"confidence":0.9,"needs_more_views":false}"#,
            r#"{"schema_version":1,"observation_id":"wrong","moves":["U"],"confidence":0.9,"needs_more_views":false}"#,
        ] {
            let transport =
                FakeTransport::new(vec![Ok(chat_response(content))]);
            let client = DeepSeekClient::new(&config, Some(&key), &transport);
            let error = client.plan_solve(&request).expect_err("must reject");
            assert!(matches!(error.kind, DeepSeekErrorKind::PlanRejected(_)));
            assert_eq!(transport.take_requests().len(), 1);
        }
    }

    #[test]
    fn missing_key_fails_before_live_transport() {
        let config = test_config("https://api.deepseek.com");
        let transport = FakeTransport::new(vec![]);
        let client = DeepSeekClient::new(&config, None, &transport);
        let error = client
            .observe_cube(&observe_request())
            .expect_err("must fail");
        assert!(matches!(error.kind, DeepSeekErrorKind::MissingKey));
        assert!(transport.take_requests().is_empty());
    }

    #[test]
    fn replay_transport_works_without_key() {
        let config = test_config("https://api.deepseek.com");
        let transport = FakeTransport::replay(vec![Ok(chat_response(
            &observation_content(),
        ))]);
        let client = DeepSeekClient::new(&config, None, &transport);
        let response = client.observe_cube(&observe_request()).expect("replay");
        assert_eq!(response.value.observation_id(), "obs-0001");
        assert!(transport.take_requests()[0].authorization.is_none());
    }

    #[test]
    fn empty_chat_content_is_rejected() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let transport = FakeTransport::new(vec![Ok(chat_response("  \n "))]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);
        let error = client
            .observe_cube(&observe_request())
            .expect_err("must reject");
        assert!(matches!(error.kind, DeepSeekErrorKind::EmptyContent { .. }));
    }

    #[test]
    fn observe_request_image_limits_fail_before_transport() {
        let config = test_config("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");
        let transport = FakeTransport::new(vec![]);
        let client = DeepSeekClient::new(&config, Some(&key), &transport);
        let request =
            ObserveCubeRequest::new("obs-0001", vec![view(0), view(1)])
                .expect("request");
        let error = client.observe_cube(&request).expect_err("too few images");
        assert!(matches!(
            error.kind,
            DeepSeekErrorKind::InvalidRequest(
                RequestError::TooFewImages { .. }
            )
        ));
        assert!(transport.take_requests().is_empty());
    }
}
