//! Secure DeepSeek API-key loading and redaction.
//!
//! The key is read from `~/.config/simbot_deepseek_key` unless
//! `SIMBOT_DEEPSEEK_KEY_FILE` overrides the path. Its value is trimmed and
//! kept in memory. It must never be printed, logged, formatted, or included
//! in an error message; only [`DeepSeekKey::expose_secret`] exposes the raw
//! value for the HTTP authorization header.

use std::{
    env,
    ffi::OsString,
    fmt, fs, io,
    path::{Path, PathBuf},
};

use thiserror::Error;

/// Environment variable that overrides the default key-file path.
pub const KEY_FILE_ENV: &str = "SIMBOT_DEEPSEEK_KEY_FILE";

/// Default key location relative to `$HOME`.
pub const DEFAULT_KEY_PATH: &str = ".config/simbot_deepseek_key";

/// An API key whose `Debug` and `Display` representations are always redacted.
#[derive(Clone)]
pub struct DeepSeekKey(String);

impl DeepSeekKey {
    /// Create a key from arbitrary text, trimming leading and trailing
    /// whitespace.
    pub fn new(value: impl Into<String>) -> Result<Self, KeyError> {
        let value = value.into();
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return Err(KeyError::EmptyKey);
        }
        Ok(Self(trimmed.to_owned()))
    }

    /// Expose the raw secret only to the HTTP authorization layer.
    ///
    /// Never format, log, or serialize the returned value.
    pub fn expose_secret(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for DeepSeekKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("DeepSeekKey([REDACTED])")
    }
}

impl fmt::Display for DeepSeekKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("[REDACTED]")
    }
}

/// A non-fatal warning emitted while loading a key file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyWarning {
    /// The file mode grants permissions wider than `0600`.
    PermissionsTooWide {
        /// Path of the key file.
        path: PathBuf,
        /// Permission bits after masking to `0777`.
        mode: u32,
    },
}

impl fmt::Display for KeyWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PermissionsTooWide { path, mode } => write!(
                formatter,
                "key file {} has mode {mode:04o}; expected 0600 or stricter. \
                 Run: chmod 600 {}",
                path.display(),
                path.display(),
            ),
        }
    }
}

/// Result of successfully loading a DeepSeek key file.
#[derive(Debug, Clone)]
pub struct LoadedDeepSeekKey {
    /// The loaded, trimmed key. Its `Debug` representation is redacted.
    pub key: DeepSeekKey,
    /// Path from which the key was loaded.
    pub path: PathBuf,
    /// Non-fatal permission warnings.
    pub warnings: Vec<KeyWarning>,
}

/// Errors returned while locating or reading the DeepSeek key.
///
/// Error messages contain paths and OS error details only, never key
/// contents.
#[derive(Debug, Error)]
pub enum KeyError {
    /// `$HOME` was unavailable while resolving the default path.
    #[error(
        "HOME is not set; cannot locate the default DeepSeek key file \
         (~/.config/simbot_deepseek_key)"
    )]
    HomeNotSet,
    /// `SIMBOT_DEEPSEEK_KEY_FILE` was present but empty.
    #[error("SIMBOT_DEEPSEEK_KEY_FILE is set to an empty path")]
    EmptyOverride,
    /// No file exists at the resolved path.
    #[error(
        "DeepSeek key file not found: {0}. Set SIMBOT_DEEPSEEK_KEY_FILE \
         or create the file."
    )]
    Missing(PathBuf),
    /// The file metadata or contents could not be read.
    #[error("failed to read DeepSeek key file {path}: {source}")]
    Read {
        /// Path of the unreadable key file.
        path: PathBuf,
        /// Underlying I/O error (never contains file contents).
        #[source]
        source: io::Error,
    },
    /// The file contained only whitespace.
    #[error("DeepSeek key file {0} is empty")]
    EmptyFile(PathBuf),
    /// A key value was empty after trimming.
    #[error("DeepSeek key value is empty")]
    EmptyKey,
}

/// Resolve the key-file path from the process environment.
pub fn resolve_key_path() -> Result<PathBuf, KeyError> {
    resolve_key_path_with(|name| env::var_os(name))
}

/// Resolve the key-file path using a caller-supplied environment lookup.
///
/// This is public for deterministic tests without mutating the process
/// environment.
pub fn resolve_key_path_with<F>(lookup: F) -> Result<PathBuf, KeyError>
where
    F: Fn(&str) -> Option<OsString>,
{
    if let Some(override_path) = lookup(KEY_FILE_ENV) {
        if override_path.is_empty() {
            return Err(KeyError::EmptyOverride);
        }
        return Ok(PathBuf::from(override_path));
    }

    let home = lookup("HOME")
        .filter(|value| !value.is_empty())
        .ok_or(KeyError::HomeNotSet)?;
    Ok(PathBuf::from(home).join(DEFAULT_KEY_PATH))
}

/// Resolve and load the configured DeepSeek key file.
pub fn load_deepseek_key() -> Result<LoadedDeepSeekKey, KeyError> {
    let path = resolve_key_path()?;
    load_deepseek_key_from_path(path)
}

/// Load a DeepSeek key from an explicit path, trimming surrounding whitespace.
pub fn load_deepseek_key_from_path(
    path: impl AsRef<Path>,
) -> Result<LoadedDeepSeekKey, KeyError> {
    let path = path.as_ref();
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(KeyError::Missing(path.to_path_buf()));
        }
        Err(source) => {
            return Err(KeyError::Read {
                path: path.to_path_buf(),
                source,
            });
        }
    };

    if !metadata.is_file() {
        return Err(KeyError::Read {
            path: path.to_path_buf(),
            source: io::Error::new(
                io::ErrorKind::InvalidInput,
                "path is not a regular file",
            ),
        });
    }

    let contents =
        fs::read_to_string(path).map_err(|source| KeyError::Read {
            path: path.to_path_buf(),
            source,
        })?;
    let key = DeepSeekKey::new(contents)
        .map_err(|_| KeyError::EmptyFile(path.to_path_buf()))?;
    let warnings = permission_warnings(path, &metadata);

    Ok(LoadedDeepSeekKey {
        key,
        path: path.to_path_buf(),
        warnings,
    })
}

#[cfg(unix)]
fn permission_warnings(
    path: &Path,
    metadata: &fs::Metadata,
) -> Vec<KeyWarning> {
    use std::os::unix::fs::PermissionsExt;

    let mode = metadata.permissions().mode() & 0o777;
    if mode & !0o600 != 0 {
        vec![KeyWarning::PermissionsTooWide {
            path: path.to_path_buf(),
            mode,
        }]
    } else {
        Vec::new()
    }
}

#[cfg(not(unix))]
fn permission_warnings(
    _path: &Path,
    _metadata: &fs::Metadata,
) -> Vec<KeyWarning> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use tempfile::tempdir;

    use super::*;

    const TEST_SECRET: &str = "sk-test-secret-value-1234567890";

    fn write_key(path: &Path, contents: &str) {
        fs::write(path, contents).expect("write temporary key file");
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;

        let mut permissions =
            fs::metadata(path).expect("metadata").permissions();
        permissions.set_mode(mode);
        fs::set_permissions(path, permissions).expect("set permissions");
    }

    #[test]
    fn trims_whitespace_and_keeps_private_mode_warning_free() {
        let directory = tempdir().expect("tempdir");
        let path = directory.path().join("key");
        write_key(&path, &format!(" \n\t{TEST_SECRET}\r\n "));
        #[cfg(unix)]
        set_mode(&path, 0o600);

        let loaded = load_deepseek_key_from_path(&path).expect("load key");

        assert_eq!(loaded.key.expose_secret(), TEST_SECRET);
        assert_eq!(loaded.path, path);
        assert!(loaded.warnings.is_empty());
    }

    #[test]
    fn debug_and_display_never_expose_the_key() {
        let key = DeepSeekKey::new(TEST_SECRET).expect("key");
        let debug = format!("{key:?}");
        let display = format!("{key}");

        assert!(!debug.contains(TEST_SECRET));
        assert!(!display.contains(TEST_SECRET));
        assert!(debug.contains("[REDACTED]"));
        assert!(display.contains("[REDACTED]"));

        let loaded = LoadedDeepSeekKey {
            key,
            path: PathBuf::from("/tmp/example-key"),
            warnings: Vec::new(),
        };
        let loaded_debug = format!("{loaded:?}");
        assert!(!loaded_debug.contains(TEST_SECRET));
        assert!(loaded_debug.contains("[REDACTED]"));
    }

    #[cfg(unix)]
    #[test]
    fn permissive_mode_warns_without_leaking_the_key() {
        let directory = tempdir().expect("tempdir");
        let path = directory.path().join("key");
        write_key(&path, TEST_SECRET);
        set_mode(&path, 0o644);

        let loaded = load_deepseek_key_from_path(&path).expect("load key");

        assert_eq!(loaded.warnings.len(), 1);
        let warning = loaded.warnings[0].to_string();
        assert!(warning.contains("0644"));
        assert!(warning.contains("0600"));
        assert!(!warning.contains(TEST_SECRET));
        assert!(!format!("{:?}", loaded.warnings).contains(TEST_SECRET));
    }

    #[cfg(unix)]
    #[test]
    fn narrower_mode_does_not_warn() {
        let directory = tempdir().expect("tempdir");
        let path = directory.path().join("key");
        write_key(&path, TEST_SECRET);
        set_mode(&path, 0o400);

        let loaded = load_deepseek_key_from_path(&path).expect("load key");

        assert!(loaded.warnings.is_empty());
    }

    #[test]
    fn missing_file_returns_clear_error_without_secret() {
        let directory = tempdir().expect("tempdir");
        let path = directory.path().join("missing-key");

        let error = load_deepseek_key_from_path(&path).expect_err("must fail");
        let message = error.to_string();

        assert!(matches!(error, KeyError::Missing(_)));
        assert!(message.contains(&path.display().to_string()));
        assert!(message.contains("SIMBOT_DEEPSEEK_KEY_FILE"));
        assert!(!message.contains(TEST_SECRET));
    }

    #[test]
    fn empty_file_is_rejected() {
        let directory = tempdir().expect("tempdir");
        let path = directory.path().join("key");
        write_key(&path, " \n\t\r\n");

        let error = load_deepseek_key_from_path(&path).expect_err("must fail");

        assert!(matches!(error, KeyError::EmptyFile(_)));
        assert!(!error.to_string().contains(TEST_SECRET));
    }

    #[test]
    fn env_override_takes_precedence() {
        let path = resolve_key_path_with(|name| match name {
            KEY_FILE_ENV => Some(OsString::from("/tmp/custom-simbot-key")),
            "HOME" => Some(OsString::from("/home/example")),
            _ => None,
        })
        .expect("resolve override");

        assert_eq!(path, PathBuf::from("/tmp/custom-simbot-key"));
    }

    #[test]
    fn default_path_uses_home_config_directory() {
        let path = resolve_key_path_with(|name| match name {
            "HOME" => Some(OsString::from("/home/example")),
            _ => None,
        })
        .expect("resolve default");

        assert_eq!(
            path,
            PathBuf::from("/home/example/.config/simbot_deepseek_key")
        );
    }

    #[test]
    fn empty_override_is_rejected() {
        let error = resolve_key_path_with(|name| match name {
            KEY_FILE_ENV => Some(OsString::new()),
            _ => None,
        })
        .expect_err("must fail");

        assert!(matches!(error, KeyError::EmptyOverride));
    }

    #[test]
    fn missing_home_is_rejected() {
        let error = resolve_key_path_with(|_| None)
            .expect_err("must fail")
            .to_string();

        assert!(error.contains("HOME"));
    }

    #[test]
    fn empty_key_value_is_rejected_without_leaking() {
        let error = DeepSeekKey::new(" \t\n ").expect_err("must fail");
        assert!(matches!(error, KeyError::EmptyKey));
        assert!(!error.to_string().contains(TEST_SECRET));
    }
}
