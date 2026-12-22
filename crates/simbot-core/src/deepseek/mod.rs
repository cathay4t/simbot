//! DeepSeek integration support.
//!
//! M0 provides the secure API-key loader; M1 adds the live capability probe
//! for model listing and image input support. Cube observation and solve
//! planning arrive in M3.

pub mod key;
pub mod probe;

pub use key::{
    DEFAULT_KEY_PATH, DeepSeekKey, KEY_FILE_ENV, KeyError, KeyWarning,
    LoadedDeepSeekKey, load_deepseek_key, load_deepseek_key_from_path,
    resolve_key_path, resolve_key_path_with,
};
pub use probe::{
    PROBE_EXIT_IMAGE_INPUT_REJECTED, PROBE_EXIT_IMAGE_INPUT_SUPPORTED,
    PROBE_EXIT_NETWORK_OR_AUTH_ERROR, ProbeOutcome, ProbeReport,
    build_probe_agent, build_probe_agent_with_config, generate_test_png,
    probe_deepseek_image_support,
};
