//! Shared HTTP agent construction for DeepSeek requests.

use std::{sync::Arc, time::Duration};

use ureq::config::ConfigBuilder;
use ureq::typestate::AgentScope;
use ureq::{
    Agent,
    tls::{TlsConfig, TlsProvider},
};

use crate::config::DeepSeekApiConfig;

/// Build a production DeepSeek HTTP agent using configured timeouts and
/// environment proxy settings.
pub fn build_http_agent(api: &DeepSeekApiConfig) -> Result<Agent, String> {
    build_http_agent_with_config(
        api.connect_timeout_s,
        api.request_timeout_s,
        true,
    )
}

/// Build an HTTP agent with explicit timeout and proxy behavior.
///
/// This is public for deterministic loopback tests without environment proxy
/// interference.
pub fn build_http_agent_with_config(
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
    // The ring provider is used instead of aws-lc-rs so simbot stays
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
