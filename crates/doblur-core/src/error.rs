use thiserror::Error;

/// Errors produced by `doblur-core` pipeline and frame operations.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Frame dimensions are zero or overflow RGBA buffer size calculations.
    #[error("invalid frame dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    /// Provided RGBA byte slice does not match expected `width * height * 4` length.
    #[error("frame buffer size mismatch: expected at least {expected} bytes, got {actual}")]
    BufferSizeMismatch { expected: usize, actual: usize },

    /// Detector exceeded its allotted per-frame budget; fail-closed triggered.
    #[error("detector exceeded timeout budget of {budget_ms} ms")]
    DetectorTimeout { budget_ms: u64 },

    /// Detector panicked during frame inspection; fail-closed triggered.
    #[error("detector panicked while processing frame {frame_id}")]
    DetectorPanic { frame_id: u64 },

    /// Detector returned an error; fail-closed triggered.
    #[error("detector error: {message}")]
    DetectorFailed { message: String },

    /// Pipeline channel closed unexpectedly.
    #[error("pipeline channel closed")]
    ChannelClosed,
}
