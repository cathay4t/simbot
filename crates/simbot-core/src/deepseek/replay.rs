//! Recorded-response replay transport for offline DeepSeek evaluation.
//!
//! Replay bundles contain ordered OpenAI-compatible response bodies recorded
//! without API keys, authorization headers, or private account data. They
//! exercise the same parsing and validation path as live requests.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    fs, io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::deepseek::client::{
    DeepSeekHttpResponse, DeepSeekOperation, DeepSeekTransport,
};

/// Schema version accepted for replay bundles.
pub const REPLAY_SCHEMA_VERSION: u32 = 1;

/// One recorded HTTP response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedResponse {
    /// Operation expected to consume this response.
    pub operation: DeepSeekOperation,
    /// HTTP status code to replay.
    pub status: u16,
    /// Response headers (never include authorization or account data).
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// OpenAI-compatible response JSON body.
    pub body: Value,
}

/// Ordered replay bundle for an observe + plan or single-call test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayBundle {
    /// Bundle schema version; must be [`REPLAY_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Model name used when the responses were recorded.
    pub model: String,
    /// Recording date or fixture date.
    pub recorded_at: String,
    /// Short sanitized description.
    pub description: String,
    /// Ordered responses.
    pub responses: Vec<RecordedResponse>,
}

impl ReplayBundle {
    /// Parse and validate a replay bundle from JSON text.
    pub fn from_json(json: &str) -> Result<Self, ReplayError> {
        let bundle: Self = serde_json::from_str(json)
            .map_err(|error| ReplayError::Json(error.to_string()))?;
        if bundle.schema_version != REPLAY_SCHEMA_VERSION {
            return Err(ReplayError::UnsupportedSchemaVersion(
                bundle.schema_version,
            ));
        }
        if bundle.responses.is_empty() {
            return Err(ReplayError::EmptyResponses);
        }
        Ok(bundle)
    }

    /// Load and validate a replay bundle from a file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ReplayError> {
        let path = path.as_ref();
        let contents =
            fs::read_to_string(path).map_err(|source| ReplayError::Read {
                path: path.to_path_buf(),
                source,
            })?;
        Self::from_json(&contents)
    }
}

/// Error loading a replay bundle.
#[derive(Debug, Error)]
pub enum ReplayError {
    /// The file could not be read.
    #[error("failed to read replay file {path}: {source}")]
    Read {
        /// Replay path.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// JSON did not match the replay schema.
    #[error("invalid replay bundle JSON: {0}")]
    Json(String),
    /// Unsupported schema version.
    #[error("unsupported replay schema_version {0}; expected 1")]
    UnsupportedSchemaVersion(u32),
    /// No responses were present.
    #[error("replay bundle must contain at least one response")]
    EmptyResponses,
}

/// In-memory replay transport that returns recorded responses in order.
pub struct ReplayTransport {
    responses: RefCell<VecDeque<RecordedResponse>>,
    total: usize,
    consumed: Cell<usize>,
}

impl ReplayTransport {
    /// Build a replay transport from a parsed bundle.
    pub fn new(bundle: ReplayBundle) -> Result<Self, ReplayError> {
        if bundle.responses.is_empty() {
            return Err(ReplayError::EmptyResponses);
        }
        let total = bundle.responses.len();
        Ok(Self {
            responses: RefCell::new(bundle.responses.into()),
            total,
            consumed: Cell::new(0),
        })
    }

    /// Load a replay transport from a file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ReplayError> {
        Self::new(ReplayBundle::from_file(path)?)
    }

    /// Build a replay transport from JSON text.
    pub fn from_json(json: &str) -> Result<Self, ReplayError> {
        Self::new(ReplayBundle::from_json(json)?)
    }

    /// Number of responses not yet consumed.
    pub fn remaining(&self) -> usize {
        self.responses.borrow().len()
    }

    /// Total number of responses in the bundle.
    pub fn total(&self) -> usize {
        self.total
    }

    /// Number of responses consumed so far.
    pub fn consumed(&self) -> usize {
        self.consumed.get()
    }
}

impl DeepSeekTransport for ReplayTransport {
    fn post_json(
        &self,
        _url: &str,
        _authorization: Option<&str>,
        _body: &str,
    ) -> Result<DeepSeekHttpResponse, String> {
        let Some(recorded) = self.responses.borrow_mut().pop_front() else {
            return Err(format!(
                "replay bundle exhausted after {} responses",
                self.consumed.get()
            ));
        };
        self.consumed.set(self.consumed.get() + 1);
        let body = serde_json::to_string(&recorded.body).map_err(|error| {
            format!("replay body serialization failed: {error}")
        })?;
        Ok(DeepSeekHttpResponse {
            status: recorded.status,
            headers: recorded.headers,
            body,
        })
    }

    fn requires_authorization(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_parses_and_replays_in_order() {
        let json = r#"{
            "schema_version": 1,
            "model": "deepseek-flash",
            "recorded_at": "2026-12-22",
            "description": "unit test fixture",
            "responses": [
                {
                    "operation": "observe_cube",
                    "status": 200,
                    "body": {"choices": [{"message": {"content": "{}"}}]}
                },
                {
                    "operation": "plan_solve",
                    "status": 200,
                    "headers": {"retry-after": "0"},
                    "body": {"choices": [{"message": {"content": "{}"}}]}
                }
            ]
        }"#;
        let transport =
            ReplayTransport::from_json(json).expect("replay transport");
        assert_eq!(transport.total(), 2);
        assert_eq!(transport.remaining(), 2);
        let first = transport
            .post_json("https://example.test", None, "{}")
            .expect("first");
        assert_eq!(first.status, 200);
        assert!(first.body.contains("choices"));
        assert_eq!(transport.consumed(), 1);
        assert_eq!(transport.remaining(), 1);
        let second = transport
            .post_json("https://example.test", None, "{}")
            .expect("second");
        assert_eq!(second.headers["retry-after"], "0");
        assert_eq!(transport.remaining(), 0);
        assert!(transport.post_json("", None, "").is_err());
    }

    #[test]
    fn invalid_bundles_are_rejected() {
        assert!(matches!(
            ReplayBundle::from_json("{}"),
            Err(ReplayError::Json(_))
        ));
        assert!(matches!(
            ReplayBundle::from_json(
                r#"{"schema_version":2,"model":"m","recorded_at":"d","description":"x","responses":[{"operation":"observe_cube","status":200,"body":{}}]}"#
            ),
            Err(ReplayError::UnsupportedSchemaVersion(2))
        ));
        assert!(matches!(
            ReplayBundle::from_json(
                r#"{"schema_version":1,"model":"m","recorded_at":"d","description":"x","responses":[]}"#
            ),
            Err(ReplayError::EmptyResponses)
        ));
        assert!(matches!(
            ReplayBundle::from_json(
                r#"{"schema_version":1,"model":"m","recorded_at":"d","description":"x","responses":[{"operation":"other","status":200,"body":{}}]}"#
            ),
            Err(ReplayError::Json(_))
        ));
    }
}
