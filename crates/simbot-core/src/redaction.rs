//! Secret-redaction primitives for logs and user-facing diagnostics.
//!
//! [`Redactor`] replaces every occurrence of a registered secret with
//! `[REDACTED]`. [`RedactingWriter`] applies the same replacement to a byte
//! stream even when a secret spans multiple `write` calls.

use std::{
    fmt,
    io::{self, Write},
    sync::Arc,
};

const REDACTED: &[u8] = b"[REDACTED]";

/// A set of secrets to replace in text and byte streams.
///
/// The secrets are private and are never exposed by `Debug`.
#[derive(Clone, Default)]
pub struct Redactor {
    secrets: Arc<[Vec<u8>]>,
}

impl Redactor {
    /// Build a redactor from one or more secrets.
    ///
    /// Empty secrets are ignored. Secrets are sorted longest-first so a
    /// longer secret is not partially hidden by a shorter overlapping one.
    pub fn new<I, S>(secrets: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<[u8]>,
    {
        let mut secrets: Vec<Vec<u8>> = secrets
            .into_iter()
            .map(|secret| secret.as_ref().to_vec())
            .filter(|secret| !secret.is_empty())
            .collect();
        secrets.sort_by(|left, right| {
            right.len().cmp(&left.len()).then_with(|| left.cmp(right))
        });
        secrets.dedup();
        Self {
            secrets: secrets.into(),
        }
    }

    /// Build a redactor for a single secret.
    pub fn from_secret(secret: &str) -> Self {
        Self::new([secret])
    }

    /// Return true when no non-empty secrets are registered.
    pub fn is_empty(&self) -> bool {
        self.secrets.is_empty()
    }

    /// Replace all secret occurrences in a byte slice.
    pub fn redact(&self, input: &[u8]) -> Vec<u8> {
        if self.secrets.is_empty() {
            return input.to_vec();
        }

        let mut output = Vec::with_capacity(input.len());
        let mut index = 0;
        while index < input.len() {
            if let Some(secret) = self.match_at(&input[index..]) {
                output.extend_from_slice(REDACTED);
                index += secret.len();
            } else {
                output.push(input[index]);
                index += 1;
            }
        }
        output
    }

    /// Replace all secret occurrences in a UTF-8 string.
    pub fn redact_str(&self, input: &str) -> String {
        String::from_utf8(self.redact(input.as_bytes())).unwrap_or_else(
            |error| String::from_utf8_lossy(error.as_bytes()).into_owned(),
        )
    }

    fn match_at<'a>(&'a self, input: &[u8]) -> Option<&'a [u8]> {
        self.secrets
            .iter()
            .find(|secret| input.starts_with(secret))
            .map(Vec::as_slice)
    }

    fn max_secret_len(&self) -> usize {
        self.secrets.first().map_or(0, Vec::len)
    }
}

impl fmt::Debug for Redactor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Redactor")
            .field("secret_count", &self.secrets.len())
            .finish()
    }
}

/// A writer that redacts secrets before forwarding bytes to an inner writer.
///
/// A trailing prefix of a possible secret is held until the next write or
/// until the writer is dropped, so secrets split across writes are still
/// redacted.
pub struct RedactingWriter<W: Write> {
    inner: W,
    redactor: Redactor,
    pending: Vec<u8>,
}

impl<W: Write> RedactingWriter<W> {
    /// Wrap `inner` with `redactor`.
    pub fn new(inner: W, redactor: Redactor) -> Self {
        Self {
            inner,
            redactor,
            pending: Vec::new(),
        }
    }

    fn process_pending(&mut self, final_chunk: bool) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }

        let max_secret_len = self.redactor.max_secret_len();
        if max_secret_len == 0 {
            self.inner.write_all(&self.pending)?;
            self.pending.clear();
            return Ok(());
        }

        let mut output = Vec::with_capacity(self.pending.len());
        let mut index = 0;
        while index < self.pending.len() {
            if !final_chunk && self.pending.len() - index < max_secret_len {
                break;
            }
            if let Some(secret) = self.redactor.match_at(&self.pending[index..])
            {
                output.extend_from_slice(REDACTED);
                index += secret.len();
            } else {
                output.push(self.pending[index]);
                index += 1;
            }
        }

        if !output.is_empty() {
            self.inner.write_all(&output)?;
        }
        self.pending.drain(..index);
        Ok(())
    }
}

impl<W: Write> Write for RedactingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(buf);
        self.process_pending(false)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        // Keep the possible secret prefix buffered until the writer is dropped.
        self.inner.flush()
    }
}

impl<W: Write> Drop for RedactingWriter<W> {
    fn drop(&mut self) {
        let _ = self.process_pending(true);
        let _ = self.inner.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &str = "sk-test-super-secret";

    #[test]
    fn redacts_a_secret_occurrence() {
        let redactor = Redactor::from_secret(SECRET);
        let input = format!("before {SECRET} after");

        let output = redactor.redact_str(&input);

        assert_eq!(output, "before [REDACTED] after");
        assert!(!output.contains(SECRET));
    }

    #[test]
    fn chooses_the_longest_overlapping_secret() {
        let redactor = Redactor::new(["abc", "abcdef"]);
        let output = redactor.redact(b"xabcdefyabcz");

        assert_eq!(output, b"x[REDACTED]y[REDACTED]z");
    }

    #[test]
    fn ignores_empty_secrets() {
        let redactor = Redactor::from_secret("");
        assert!(redactor.is_empty());
        assert_eq!(
            redactor.redact_str("visible text"),
            "visible text".to_owned()
        );
    }

    #[test]
    fn debug_representation_does_not_expose_secrets() {
        let redactor = Redactor::from_secret(SECRET);
        let debug = format!("{redactor:?}");

        assert!(!debug.contains(SECRET));
        assert!(debug.contains("secret_count"));
    }

    #[test]
    fn redacting_writer_handles_secret_split_across_writes() {
        let mut output = Vec::new();
        {
            let mut writer = RedactingWriter::new(
                &mut output,
                Redactor::from_secret(SECRET),
            );
            writer.write_all(b"prefix sk-test-").expect("write 1");
            writer.write_all(b"super-secret suffix").expect("write 2");
        }

        assert_eq!(
            String::from_utf8(output).expect("utf8"),
            "prefix [REDACTED] suffix"
        );
    }

    #[test]
    fn redacting_writer_holds_potential_secret_prefix_until_drop() {
        use std::sync::{Arc, Mutex};

        struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

        impl Write for SharedBuffer {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().expect("lock").extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let buffer = SharedBuffer(Arc::new(Mutex::new(Vec::new())));
        let mut writer = RedactingWriter::new(
            SharedBuffer(buffer.0.clone()),
            Redactor::from_secret("secret"),
        );
        writer.write_all(b"sec").expect("write");
        writer.flush().expect("flush");
        assert!(buffer.0.lock().expect("lock").is_empty());
        drop(writer);
        assert_eq!(*buffer.0.lock().expect("lock"), b"sec");
    }

    #[test]
    fn redacting_writer_passes_through_when_no_secrets_registered() {
        let mut output = Vec::new();
        {
            let mut writer =
                RedactingWriter::new(&mut output, Redactor::default());
            writer.write_all(b"plain text").expect("write");
        }
        assert_eq!(output, b"plain text");
    }
}
