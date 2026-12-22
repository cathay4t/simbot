//! DeepSeek integration support.
//!
//! M0 owns only the secure API-key loader; the HTTP client and protocol types
//! arrive in M1/M3.

pub mod key;

pub use key::{
    DEFAULT_KEY_PATH, DeepSeekKey, KEY_FILE_ENV, KeyError, KeyWarning,
    LoadedDeepSeekKey, load_deepseek_key, load_deepseek_key_from_path,
    resolve_key_path, resolve_key_path_with,
};
