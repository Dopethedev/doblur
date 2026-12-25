use doblur_core::{Frame, OutputFrame, VisibleWindow};

use crate::error::PlatformError;

/// OS-agnostic monitor metadata.
#[derive(Debug, Clone)]
pub struct MonitorInfo {
    pub index: usize,
    pub id: u32,
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

/// Platform screen-capture backend trait.
///
/// Uses `xcap` as the unified cross-platform baseline (Linux X11/Wayland PipeWire, macOS,
/// Windows) while allowing OS-native high-FPS backends (`windows-capture` WGC, macOS
/// `ScreenCaptureKit`) to plug in behind feature flags without touching `doblur-core`.
pub trait ScreenCapturer: Send {
    /// Metadata for the target monitor being captured.
    fn monitor_info(&self) -> &MonitorInfo;

    /// Captures a single RGBA8 frame with sequence identifier `frame_id`.
    fn capture_frame(&mut self, frame_id: u64) -> Result<Frame, PlatformError>;

    /// Human-readable backend name.
    fn backend_name(&self) -> &str;
}

/// Platform window-enumeration trait powering instant `< 1 ms` sensitive-app blackout.
pub trait WindowInspector: Send + Sync {
    /// Lists currently visible non-minimized windows, translating coordinates relative to
    /// `monitor_origin = (monitor_x, monitor_y)`.
    fn visible_windows(
        &self,
        monitor_origin: (i32, i32),
    ) -> Result<Vec<VisibleWindow>, PlatformError>;

    /// Human-readable backend name.
    fn backend_name(&self) -> &str;
}

/// Output sink trait for consuming verified safe redacted frames.
///
/// Implemented by the Virtual Camera sink, Live Preview bridge, and extensible for OBS plugins
/// or local AI computer-use agents (`Freefall`, `DeskDive`, etc.).
pub trait VideoOutputSink: Send {
    /// Pushes a verified safe redacted frame to this output sink.
    fn send_frame(&mut self, output: &OutputFrame) -> Result<(), PlatformError>;

    /// Human-readable sink name.
    fn name(&self) -> &str;
}
