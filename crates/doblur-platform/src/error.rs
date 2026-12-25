use thiserror::Error;

/// Errors produced by `doblur-platform` OS capture, window inspection, and virtual camera adapters.
#[derive(Debug, Error)]
pub enum PlatformError {
    /// No display monitors could be enumerated or the requested index is out of range.
    #[error("monitor {index} not found ({available} monitor(s) available)")]
    MonitorNotFound { index: usize, available: usize },

    /// Screen capture failed (e.g., missing macOS Screen Recording permission or Wayland portal denial).
    #[error("screen capture failed: {message}")]
    CaptureFailed { message: String },

    /// Window enumeration failed.
    #[error("window inspection failed: {message}")]
    WindowInspectionFailed { message: String },

    /// Virtual camera device or driver is unavailable, with an actionable OS setup hint.
    #[error("virtual camera unavailable: {message}\nSetup hint: {setup_hint}")]
    VirtualCamUnavailable {
        message: String,
        setup_hint: &'static str,
    },

    /// Failed to push a redacted frame to an output sink.
    #[error("output sink `{sink}` failed: {message}")]
    OutputSinkFailed { sink: String, message: String },

    /// Core frame error.
    #[error(transparent)]
    Core(#[from] doblur_core::CoreError),
}
