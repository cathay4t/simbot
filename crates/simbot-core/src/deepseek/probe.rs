//! Live DeepSeek vision-capability probe for M1.
//!
//! The probe loads the API key via [`crate::deepseek::key`], lists models, and
//! sends one tiny generated PNG through an OpenAI-compatible multimodal chat
//! completion request. It never logs the key or request authorization header.
//! Outcomes are limited to the three states required by the M1 capability
//! gate: supported, rejected, or network/auth error.

use std::{sync::Arc, time::Duration};

use base64::Engine;
use serde_json::{Value, json};
use ureq::config::ConfigBuilder;
use ureq::typestate::AgentScope;
use ureq::{
    Agent,
    tls::{TlsConfig, TlsProvider},
};

use crate::{
    config::DeepSeekApiConfig, deepseek::key::DeepSeekKey, redaction::Redactor,
};

/// Exit status for `simbot probe deepseek` when image input is supported.
pub const PROBE_EXIT_IMAGE_INPUT_SUPPORTED: u8 = 0;
/// Exit status for `simbot probe deepseek` when image input is rejected.
pub const PROBE_EXIT_IMAGE_INPUT_REJECTED: u8 = 3;
/// Exit status for `simbot probe deepseek` on network or auth failure.
pub const PROBE_EXIT_NETWORK_OR_AUTH_ERROR: u8 = 4;

/// Capability outcome of the DeepSeek image probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeOutcome {
    /// The configured endpoint and model accepted an image content block.
    ImageInputSupported,
    /// The endpoint responded and rejected the image content block.
    ImageInputRejected,
    /// Network, authentication, model, or protocol error prevented a verdict.
    NetworkOrAuthError,
}

impl ProbeOutcome {
    /// Stable lowercase label for summaries and recorded evidence.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ImageInputSupported => "image_input_supported",
            Self::ImageInputRejected => "image_input_rejected",
            Self::NetworkOrAuthError => "network_or_auth_error",
        }
    }

    /// Distinct process exit code for this outcome.
    pub fn exit_code(self) -> u8 {
        match self {
            Self::ImageInputSupported => PROBE_EXIT_IMAGE_INPUT_SUPPORTED,
            Self::ImageInputRejected => PROBE_EXIT_IMAGE_INPUT_REJECTED,
            Self::NetworkOrAuthError => PROBE_EXIT_NETWORK_OR_AUTH_ERROR,
        }
    }
}

/// Result of one DeepSeek capability probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    /// Configured OpenAI-compatible base URL.
    pub base_url: String,
    /// Configured model name.
    pub model: String,
    /// Number of models returned by the models endpoint, when available.
    pub models_count: Option<usize>,
    /// Whether the configured model appeared in the models endpoint.
    pub configured_model_listed: Option<bool>,
    /// HTTP status of the image chat-completion request, when attempted.
    pub image_http_status: Option<u16>,
    /// Model id reported by a successful chat-completion response.
    pub response_model: Option<String>,
    /// Sanitized, redacted detail for an error or rejection.
    pub detail: Option<String>,
    /// Final capability classification.
    pub outcome: ProbeOutcome,
}

impl ProbeReport {
    /// Render a safe human-readable summary. The key is never included.
    pub fn render(&self) -> String {
        let mut output = String::new();
        output.push_str(&format!("Base URL: {}\n", self.base_url));
        output.push_str(&format!("Model: {}\n", self.model));
        match (self.models_count, self.configured_model_listed) {
            (Some(count), Some(listed)) => {
                output.push_str(&format!(
                    "Models endpoint: ok ({count} listed; configured model listed: {})\n",
                    if listed { "yes" } else { "no" }
                ));
            }
            (Some(count), None) => {
                output.push_str(&format!(
                    "Models endpoint: ok ({count} listed)\n"
                ));
            }
            _ => {
                output.push_str("Models endpoint: failed\n");
            }
        }
        if let Some(model) = &self.response_model
            && model != &self.model
        {
            output.push_str(&format!("Response model: {model}\n"));
        }
        let status_suffix = self
            .image_http_status
            .map(|status| format!(" (HTTP {status})"))
            .unwrap_or_default();
        match self.outcome {
            ProbeOutcome::ImageInputSupported => {
                output.push_str(&format!(
                    "Image input probe: supported{status_suffix}\n"
                ));
            }
            ProbeOutcome::ImageInputRejected => {
                output.push_str(&format!(
                    "Image input probe: rejected{status_suffix}\n"
                ));
            }
            ProbeOutcome::NetworkOrAuthError => {
                output.push_str(&format!(
                    "Image input probe: error{status_suffix}\n"
                ));
            }
        }
        if let Some(detail) = &self.detail {
            output.push_str(&format!("Detail: {detail}\n"));
        }
        output.push_str(&format!("Outcome: {}\n", self.outcome.as_str()));
        output
    }
}

/// Build the production probe agent using the configured timeouts and
/// environment proxy settings.
pub fn build_probe_agent(api: &DeepSeekApiConfig) -> Result<Agent, String> {
    build_probe_agent_with_config(
        api.connect_timeout_s,
        api.request_timeout_s,
        true,
    )
}

/// Build a probe agent with explicit timeout and proxy behavior.
///
/// This is public for deterministic loopback tests without environment proxy
/// interference.
pub fn build_probe_agent_with_config(
    connect_timeout_s: f64,
    request_timeout_s: f64,
    use_env_proxy: bool,
) -> Result<Agent, String> {
    let config = base_agent_builder(connect_timeout_s, request_timeout_s);
    let config = if use_env_proxy {
        config
    } else {
        config.proxy(None)
    };
    // The ring provider is used instead of aws-lc-rs so M1's probe stays
    // self-contained on hosts without the AWS-LC build toolchain.
    // Post-quantum key exchange is not required for this API client.
    #[allow(deprecated)]
    let crypto = Arc::new(rustls::crypto::ring::default_provider());
    let tls = TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(crypto)
        .build();
    Ok(config.tls_config(tls).build().new_agent())
}

fn base_agent_builder(
    connect_timeout_s: f64,
    request_timeout_s: f64,
) -> ConfigBuilder<AgentScope> {
    let connect = Duration::from_secs_f64(connect_timeout_s.max(0.1));
    let request = Duration::from_secs_f64(request_timeout_s.max(0.1));
    Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(connect))
        .timeout_global(Some(request))
}

/// One HTTP response used by the probe transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProbeHttpResponse {
    pub status: u16,
    pub body: String,
}

/// Minimal HTTP transport abstraction so probe classification is testable
/// without opening sockets.
pub(crate) trait ProbeTransport {
    fn get(
        &self,
        url: &str,
        authorization: &str,
        accept: &str,
    ) -> Result<ProbeHttpResponse, String>;

    fn post_json(
        &self,
        url: &str,
        authorization: &str,
        accept: &str,
        body: &str,
    ) -> Result<ProbeHttpResponse, String>;
}

struct UreqTransport<'a> {
    agent: &'a Agent,
}

impl ProbeTransport for UreqTransport<'_> {
    fn get(
        &self,
        url: &str,
        authorization: &str,
        accept: &str,
    ) -> Result<ProbeHttpResponse, String> {
        let response = self
            .agent
            .get(url)
            .header("Authorization", authorization)
            .header("Accept", accept)
            .call()
            .map_err(|error| error.to_string())?;
        let status = response.status().as_u16();
        let body = response
            .into_body()
            .read_to_string()
            .map_err(|error| error.to_string())?;
        Ok(ProbeHttpResponse { status, body })
    }

    fn post_json(
        &self,
        url: &str,
        authorization: &str,
        accept: &str,
        body: &str,
    ) -> Result<ProbeHttpResponse, String> {
        let response = self
            .agent
            .post(url)
            .header("Authorization", authorization)
            .header("Accept", accept)
            .header("Content-Type", "application/json")
            .send(body)
            .map_err(|error| error.to_string())?;
        let status = response.status().as_u16();
        let body = response
            .into_body()
            .read_to_string()
            .map_err(|error| error.to_string())?;
        Ok(ProbeHttpResponse { status, body })
    }
}

/// Run the DeepSeek model-list and image-input probe.
///
/// The key is only used in the `Authorization` header and to redact any
/// accidental echo in returned details.
pub fn probe_deepseek_image_support(
    api: &DeepSeekApiConfig,
    key: &DeepSeekKey,
    agent: &Agent,
) -> ProbeReport {
    let transport = UreqTransport { agent };
    run_probe_with_transport(api, key, &transport)
}

pub(crate) fn run_probe_with_transport(
    api: &DeepSeekApiConfig,
    key: &DeepSeekKey,
    transport: &dyn ProbeTransport,
) -> ProbeReport {
    let redactor = Redactor::from_secret(key.expose_secret());
    let base_url = api.base_url.trim_end_matches('/').to_owned();
    let mut report = ProbeReport {
        base_url: base_url.clone(),
        model: api.model.clone(),
        models_count: None,
        configured_model_listed: None,
        image_http_status: None,
        response_model: None,
        detail: None,
        outcome: ProbeOutcome::NetworkOrAuthError,
    };

    match list_models(transport, &base_url, &api.model, key, &redactor) {
        Ok((count, listed)) => {
            report.models_count = Some(count);
            report.configured_model_listed = Some(listed);
        }
        Err(detail) => {
            report.detail = Some(detail);
            return report;
        }
    }

    let png = match generate_test_png() {
        Ok(png) => png,
        Err(error) => {
            report.detail = Some(sanitize_detail(&redactor, &error));
            return report;
        }
    };
    let image_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png)
    );
    let payload = json!({
        "model": api.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is the dominant color in this image? Reply with one word."
                    },
                    {
                        "type": "image_url",
                        "image_url": { "url": image_url }
                    }
                ]
            }
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": false
    });
    let payload = serde_json::to_string(&payload).unwrap_or_default();
    let url = format!("{base_url}/chat/completions");
    let auth = format!("Bearer {}", key.expose_secret());
    let response =
        match transport.post_json(&url, &auth, "application/json", &payload) {
            Ok(response) => response,
            Err(error) => {
                report.detail = Some(sanitize_detail(
                    &redactor,
                    &format!("image probe request failed: {error}"),
                ));
                return report;
            }
        };
    report.image_http_status = Some(response.status);
    if (200..300).contains(&response.status)
        && let Ok(value) = serde_json::from_str::<Value>(&response.body)
    {
        report.response_model = value
            .get("model")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
    }

    let (outcome, detail) =
        classify_image_probe(response.status, &response.body, &redactor);
    report.outcome = outcome;
    report.detail = detail;
    report
}

fn list_models(
    transport: &dyn ProbeTransport,
    base_url: &str,
    model: &str,
    key: &DeepSeekKey,
    redactor: &Redactor,
) -> Result<(usize, bool), String> {
    let url = format!("{base_url}/models");
    let auth = format!("Bearer {}", key.expose_secret());
    let response =
        transport
            .get(&url, &auth, "application/json")
            .map_err(|error| {
                sanitize_detail(
                    redactor,
                    &format!("models request failed: {error}"),
                )
            })?;
    if !(200..300).contains(&response.status) {
        let suffix = error_summary(&response.body)
            .map(|summary| format!(": {summary}"))
            .unwrap_or_default();
        return Err(sanitize_detail(
            redactor,
            &format!(
                "models request returned HTTP {}{suffix}",
                response.status
            ),
        ));
    }
    let value: Value =
        serde_json::from_str(&response.body).map_err(|error| {
            sanitize_detail(
                redactor,
                &format!("models response was not valid JSON: {error}"),
            )
        })?;
    let models =
        value.get("data").and_then(Value::as_array).ok_or_else(|| {
            sanitize_detail(
                redactor,
                "models response is missing a `data` array",
            )
        })?;
    let listed = models
        .iter()
        .any(|entry| entry.get("id").and_then(Value::as_str) == Some(model));
    Ok((models.len(), listed))
}

fn classify_image_probe(
    status: u16,
    body: &str,
    redactor: &Redactor,
) -> (ProbeOutcome, Option<String>) {
    if (200..300).contains(&status) {
        match serde_json::from_str::<Value>(body) {
            Ok(value) => {
                if value.get("choices").is_some()
                    && value.get("error").is_none()
                {
                    return (ProbeOutcome::ImageInputSupported, None);
                }
                if let Some(summary) = error_summary(body) {
                    let lower = summary.to_lowercase();
                    if let Some(outcome) = classify_error_text(&lower) {
                        return (
                            outcome,
                            Some(sanitize_detail(
                                redactor,
                                &format!("HTTP {status}: {summary}"),
                            )),
                        );
                    }
                    return (
                        ProbeOutcome::NetworkOrAuthError,
                        Some(sanitize_detail(
                            redactor,
                            &format!("HTTP {status}: {summary}"),
                        )),
                    );
                }
                (
                    ProbeOutcome::NetworkOrAuthError,
                    Some(sanitize_detail(
                        redactor,
                        &format!(
                            "HTTP {status}: chat response had neither choices nor error"
                        ),
                    )),
                )
            }
            Err(error) => (
                ProbeOutcome::NetworkOrAuthError,
                Some(sanitize_detail(
                    redactor,
                    &format!(
                        "HTTP {status}: chat response was not valid JSON: {error}"
                    ),
                )),
            ),
        }
    } else if matches!(status, 401 | 403 | 404 | 429) || status >= 500 {
        let suffix = error_summary(body)
            .map(|summary| format!(": {summary}"))
            .unwrap_or_default();
        (
            ProbeOutcome::NetworkOrAuthError,
            Some(sanitize_detail(redactor, &format!("HTTP {status}{suffix}"))),
        )
    } else if matches!(status, 400 | 415 | 422) {
        let summary = error_summary(body).unwrap_or_else(|| {
            format!("image request rejected with HTTP {status}")
        });
        let lower = summary.to_lowercase();
        let outcome = classify_error_text(&lower)
            .unwrap_or(ProbeOutcome::ImageInputRejected);
        (
            outcome,
            Some(sanitize_detail(
                redactor,
                &format!("HTTP {status}: {summary}"),
            )),
        )
    } else {
        let suffix = error_summary(body)
            .map(|summary| format!(": {summary}"))
            .unwrap_or_default();
        (
            ProbeOutcome::NetworkOrAuthError,
            Some(sanitize_detail(redactor, &format!("HTTP {status}{suffix}"))),
        )
    }
}

fn classify_error_text(lower: &str) -> Option<ProbeOutcome> {
    let image_keyword = lower.contains("image")
        || lower.contains("vision")
        || lower.contains("multimodal")
        || lower.contains("image_url")
        || lower.contains("content part");
    let rejection_keyword = lower.contains("not support")
        || lower.contains("unsupported")
        || lower.contains("invalid")
        || lower.contains("expected")
        || lower.contains("must be")
        || lower.contains("unknown")
        || lower.contains("does not accept")
        || lower.contains("not allowed")
        || lower.contains("unrecognized");
    if image_keyword && rejection_keyword {
        return Some(ProbeOutcome::ImageInputRejected);
    }
    let auth_or_model_keyword = lower.contains("api key")
        || lower.contains("unauthorized")
        || lower.contains("authentication")
        || lower.contains("permission")
        || lower.contains("forbidden")
        || lower.contains("invalid model")
        || lower.contains("model not found")
        || lower.contains("model_not_found")
        || lower.contains("no such model")
        || lower.contains("model does not exist")
        || lower.contains("model not exist")
        || lower.contains("quota")
        || lower.contains("balance");
    if auth_or_model_keyword {
        return Some(ProbeOutcome::NetworkOrAuthError);
    }
    if lower.contains("content")
        && (lower.contains("string")
            || lower.contains("array")
            || lower.contains("object")
            || lower.contains("type"))
    {
        return Some(ProbeOutcome::ImageInputRejected);
    }
    None
}

fn error_summary(body: &str) -> Option<String> {
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        if let Some(error) = value.get("error") {
            if let Some(message) = error.get("message").and_then(Value::as_str)
            {
                let code = error
                    .get("code")
                    .and_then(Value::as_str)
                    .or_else(|| error.get("type").and_then(Value::as_str));
                return Some(match code {
                    Some(code) if !code.is_empty() => {
                        format!("{message} ({code})")
                    }
                    _ => message.to_owned(),
                });
            }
            if let Some(message) = error.as_str() {
                return Some(message.to_owned());
            }
        }
        if let Some(message) = value.get("message").and_then(Value::as_str) {
            return Some(message.to_owned());
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn sanitize_detail(redactor: &Redactor, text: &str) -> String {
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
    if trimmed.chars().count() > 240 {
        let truncated: String = trimmed.chars().take(240).collect();
        format!("{truncated}...")
    } else {
        trimmed.to_owned()
    }
}

/// Generate a tiny, valid RGB PNG for the image-input probe.
pub fn generate_test_png() -> Result<Vec<u8>, String> {
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;
    let mut pixels = Vec::with_capacity((WIDTH * HEIGHT * 3) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let pixel = if x < WIDTH / 2 {
                if y < HEIGHT / 2 {
                    [220, 30, 30]
                } else {
                    [240, 240, 240]
                }
            } else if y < HEIGHT / 2 {
                [30, 60, 220]
            } else {
                [30, 170, 80]
            };
            pixels.extend_from_slice(&pixel);
        }
    }
    let mut output = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut output, WIDTH, HEIGHT);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|error| format!("PNG header error: {error}"))?;
        writer
            .write_image_data(&pixels)
            .map_err(|error| format!("PNG write error: {error}"))?;
        writer
            .finish()
            .map_err(|error| format!("PNG finish error: {error}"))?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, collections::VecDeque};

    use super::*;

    const SECRET: &str = "sk-test-probe-secret-1234567890";

    struct FakeTransport {
        responses: RefCell<VecDeque<Result<ProbeHttpResponse, String>>>,
        requests: RefCell<Vec<RecordedRequest>>,
    }

    impl FakeTransport {
        fn new(responses: Vec<Result<ProbeHttpResponse, String>>) -> Self {
            Self {
                responses: RefCell::new(responses.into()),
                requests: RefCell::new(Vec::new()),
            }
        }

        fn take_requests(&self) -> Vec<RecordedRequest> {
            self.requests.borrow().clone()
        }
    }

    impl ProbeTransport for FakeTransport {
        fn get(
            &self,
            url: &str,
            authorization: &str,
            accept: &str,
        ) -> Result<ProbeHttpResponse, String> {
            self.requests.borrow_mut().push(RecordedRequest {
                method: "GET".to_owned(),
                url: url.to_owned(),
                authorization: authorization.to_owned(),
                accept: accept.to_owned(),
                body: String::new(),
            });
            self.responses
                .borrow_mut()
                .pop_front()
                .unwrap_or_else(|| Err("no fake response".to_owned()))
        }

        fn post_json(
            &self,
            url: &str,
            authorization: &str,
            accept: &str,
            body: &str,
        ) -> Result<ProbeHttpResponse, String> {
            self.requests.borrow_mut().push(RecordedRequest {
                method: "POST".to_owned(),
                url: url.to_owned(),
                authorization: authorization.to_owned(),
                accept: accept.to_owned(),
                body: body.to_owned(),
            });
            self.responses
                .borrow_mut()
                .pop_front()
                .unwrap_or_else(|| Err("no fake response".to_owned()))
        }
    }

    #[derive(Clone)]
    struct RecordedRequest {
        method: String,
        url: String,
        authorization: String,
        accept: String,
        body: String,
    }

    fn test_api(base_url: &str) -> DeepSeekApiConfig {
        DeepSeekApiConfig {
            base_url: base_url.to_owned(),
            model: "deepseek-v4-flash".to_owned(),
            connect_timeout_s: 2.0,
            request_timeout_s: 5.0,
            max_retries: 0,
            retry_backoff_s: 0.0,
        }
    }

    fn json_response(status: u16, body: &str) -> ProbeHttpResponse {
        ProbeHttpResponse {
            status,
            body: body.to_owned(),
        }
    }

    #[test]
    fn generated_png_has_png_signature() {
        let png = generate_test_png().expect("png");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 100);
    }

    #[test]
    fn probe_agent_builds_for_loopback_tests() {
        let agent =
            build_probe_agent_with_config(2.0, 5.0, false).expect("agent");
        // Force a cheap clone to ensure the agent is usable ownership-wise.
        let _ = agent;
    }

    #[test]
    fn supported_probe_reports_models_and_image_support() {
        let transport = FakeTransport::new(vec![
            Ok(json_response(
                200,
                r#"{"object":"list","data":[{"id":"deepseek-v4-flash"}]}"#,
            )),
            Ok(json_response(
                200,
                r#"{"model":"deepseek-flash","choices":[{"message":{"role":"assistant","content":"red"}}]}"#,
            )),
        ]);
        let api = test_api("https://api.deepseek.com/");
        let key = DeepSeekKey::new(SECRET).expect("key");

        let report = run_probe_with_transport(&api, &key, &transport);

        let requests = transport.take_requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].method, "GET");
        assert_eq!(requests[0].url, "https://api.deepseek.com/models");
        assert_eq!(
            requests[0].authorization,
            "Bearer sk-test-probe-secret-1234567890"
        );
        assert_eq!(requests[0].accept, "application/json");
        assert_eq!(requests[1].method, "POST");
        assert_eq!(
            requests[1].url,
            "https://api.deepseek.com/chat/completions"
        );
        assert!(requests[1].body.contains("\"image_url\""));
        assert!(requests[1].body.contains("data:image/png;base64,"));

        assert_eq!(report.outcome, ProbeOutcome::ImageInputSupported);
        assert_eq!(report.models_count, Some(1));
        assert_eq!(report.configured_model_listed, Some(true));
        assert_eq!(report.image_http_status, Some(200));
        assert_eq!(report.response_model.as_deref(), Some("deepseek-flash"));
        assert!(report.render().contains("Response model: deepseek-flash"));
        assert_eq!(report.outcome.exit_code(), 0);
        assert!(!report.render().contains(SECRET));
    }

    #[test]
    fn rejected_image_probe_reports_rejection() {
        let transport = FakeTransport::new(vec![
            Ok(json_response(
                200,
                r#"{"data":[{"id":"deepseek-v4-flash"}]}"#,
            )),
            Ok(json_response(
                400,
                r#"{"error":{"message":"image_url is not supported for this model","type":"invalid_request_error"}}"#,
            )),
        ]);
        let api = test_api("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");

        let report = run_probe_with_transport(&api, &key, &transport);
        let _ = transport.take_requests();

        assert_eq!(report.outcome, ProbeOutcome::ImageInputRejected);
        assert_eq!(report.image_http_status, Some(400));
        assert_eq!(report.outcome.exit_code(), 3);
        let detail = report.detail.as_ref().expect("detail");
        assert!(detail.contains("not supported"));
        assert!(!detail.contains(SECRET));
    }

    #[test]
    fn auth_error_on_models_is_network_or_auth_error() {
        let transport = FakeTransport::new(vec![Ok(json_response(
            401,
            &format!(r#"{{"error":{{"message":"invalid api key {SECRET}"}}}}"#),
        ))]);
        let api = test_api("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");

        let report = run_probe_with_transport(&api, &key, &transport);
        let _ = transport.take_requests();

        assert_eq!(report.outcome, ProbeOutcome::NetworkOrAuthError);
        assert_eq!(report.outcome.exit_code(), 4);
        let detail = report.detail.as_ref().expect("detail");
        assert!(detail.contains("[REDACTED]"));
        assert!(!detail.contains(SECRET));
        assert!(!report.render().contains(SECRET));
    }

    #[test]
    fn network_error_on_chat_is_network_or_auth_error() {
        let transport = FakeTransport::new(vec![
            Ok(json_response(
                200,
                r#"{"data":[{"id":"deepseek-v4-flash"}]}"#,
            )),
            Err("connection refused".to_owned()),
        ]);
        let api = test_api("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");

        let report = run_probe_with_transport(&api, &key, &transport);

        assert_eq!(report.outcome, ProbeOutcome::NetworkOrAuthError);
        assert_eq!(report.image_http_status, None);
        assert_eq!(report.outcome.exit_code(), 4);
        assert!(
            report
                .detail
                .as_deref()
                .unwrap_or_default()
                .contains("connection refused")
        );
    }

    #[test]
    fn missing_configured_model_still_attempts_image_probe() {
        let transport = FakeTransport::new(vec![
            Ok(json_response(200, r#"{"data":[{"id":"other-model"}]}"#)),
            Ok(json_response(200, r#"{"choices":[]}"#)),
        ]);
        let api = test_api("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");

        let report = run_probe_with_transport(&api, &key, &transport);
        let requests = transport.take_requests();

        assert_eq!(report.outcome, ProbeOutcome::ImageInputSupported);
        assert_eq!(report.configured_model_listed, Some(false));
        assert_eq!(requests.len(), 2);
    }

    #[test]
    fn model_not_found_error_is_not_misclassified_as_image_rejection() {
        let transport = FakeTransport::new(vec![
            Ok(json_response(
                200,
                r#"{"data":[{"id":"deepseek-v4-flash"}]}"#,
            )),
            Ok(json_response(
                404,
                r#"{"error":{"message":"model does not exist"}}"#,
            )),
        ]);
        let api = test_api("https://api.deepseek.com");
        let key = DeepSeekKey::new(SECRET).expect("key");

        let report = run_probe_with_transport(&api, &key, &transport);

        assert_eq!(report.outcome, ProbeOutcome::NetworkOrAuthError);
        assert_eq!(report.outcome.exit_code(), 4);
    }
}
