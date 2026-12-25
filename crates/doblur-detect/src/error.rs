use std::path::PathBuf;

use thiserror::Error;

/// Errors produced by `doblur-detect` pattern compilation, OCR, ONNX PII, or model management.
#[derive(Debug, Error)]
pub enum DetectError {
    /// Failed to compile a built-in or user-supplied regular expression.
    #[error("failed to compile regex pattern: {0}")]
    RegexCompile(#[from] regex::Error),

    /// Failed to build the Aho-Corasick custom blocklist automaton.
    #[error("failed to compile custom blocklist matcher: {0}")]
    BlocklistBuild(String),

    /// Required local OCR/vision model file is not installed on disk.
    #[error("local model not found at {path} (run `doblur models download`)")]
    ModelMissing { path: PathBuf },

    /// Downloaded or existing model file failed SHA-256 verification.
    #[error("SHA-256 checksum mismatch for {name}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        name: String,
        expected: String,
        actual: String,
    },

    /// Local OCR inference failed.
    #[error("OCR inference error: {0}")]
    Ocr(String),

    /// Optional ONNX Vision PII inference failed.
    #[error("ONNX vision PII error: {0}")]
    Vision(String),

    /// Model download failed (only reachable from `doblur models download` CLI).
    #[error("model download failed for {name}: {reason}")]
    Download { name: String, reason: String },

    /// Filesystem I/O error during model loading or verification.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
