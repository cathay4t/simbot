//! Logging setup with defense-in-depth secret redaction.

use std::io::{self, IsTerminal};

use simbot_core::{
    deepseek::key::DeepSeekKey,
    redaction::{RedactingWriter, Redactor},
};
use tracing_subscriber::{EnvFilter, fmt::MakeWriter};

/// A `MakeWriter` that wraps each event writer in [`RedactingWriter`].
#[derive(Clone)]
pub struct RedactingMakeWriter<M> {
    inner: M,
    redactor: Redactor,
}

impl<M> RedactingMakeWriter<M> {
    /// Wrap `inner`, redacting the supplied DeepSeek key when present.
    pub fn new(inner: M, key: Option<&DeepSeekKey>) -> Self {
        let redactor = key.map_or_else(Redactor::default, |key| {
            Redactor::from_secret(key.expose_secret())
        });
        Self::with_redactor(inner, redactor)
    }

    /// Wrap `inner` with an explicit redactor.
    pub fn with_redactor(inner: M, redactor: Redactor) -> Self {
        Self { inner, redactor }
    }
}

impl<'a, M> MakeWriter<'a> for RedactingMakeWriter<M>
where
    M: MakeWriter<'a>,
{
    type Writer = RedactingWriter<M::Writer>;

    fn make_writer(&'a self) -> Self::Writer {
        RedactingWriter::new(self.inner.make_writer(), self.redactor.clone())
    }
}

/// Initialise stderr tracing with optional secret redaction.
///
/// `RUST_LOG` controls the filter and defaults to `info`. Calling this more
/// than once in one process is safe; subsequent calls are ignored.
pub fn init_logging(key: Option<&DeepSeekKey>) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info"));
    let writer = RedactingMakeWriter::new(io::stderr, key);
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(writer)
        .with_ansi(io::stderr().is_terminal())
        .try_init();
}

#[cfg(test)]
mod tests {
    use std::{
        io::Write,
        sync::{Arc, Mutex},
    };

    use tracing_subscriber::fmt::MakeWriter;

    use super::*;

    #[derive(Clone, Default)]
    struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

    struct BufferWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for BufferWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().expect("buffer lock").extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for SharedBuffer {
        type Writer = BufferWriter;

        fn make_writer(&'a self) -> Self::Writer {
            BufferWriter(self.0.clone())
        }
    }

    #[test]
    fn tracing_output_redacts_raw_key_and_key_debug() {
        let secret = "sk-test-super-secret-key-123456";
        let key = DeepSeekKey::new(secret).expect("key");
        let buffer = SharedBuffer::default();
        let writer = RedactingMakeWriter::new(buffer.clone(), Some(&key));
        let subscriber = tracing_subscriber::fmt()
            .with_writer(writer)
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .finish();

        tracing::subscriber::with_default(subscriber, || {
            tracing::info!("accidental raw secret: {}", key.expose_secret());
            tracing::info!(?key, "structured key");
            tracing::info!(
                "split message: {}{}",
                "sk-test-super-",
                "secret-key-123456"
            );
        });

        let output =
            String::from_utf8(buffer.0.lock().expect("buffer lock").clone())
                .expect("utf8 log output");

        assert!(!output.contains(secret), "leaked secret in log:\n{output}");
        assert!(!output.contains("sk-test-super-"));
        assert!(output.contains("[REDACTED]"));
    }
}
