use std::fmt;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

use crate::error::CoreError;

/// RGBA8 video frame whose pixel buffer is securely zeroized in RAM on drop.
///
/// The `Debug` implementation intentionally omits raw pixel bytes so frame contents
/// can never leak into logs or crash diagnostics.
pub struct Frame {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    timestamp: Instant,
    frame_id: u64,
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("frame_id", &self.frame_id)
            .field("byte_len", &self.data.len())
            .finish_non_exhaustive()
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.data.zeroize();
    }
}

impl Frame {
    /// Allocates a new zero-filled RGBA8 frame.
    pub fn new_blank(width: u32, height: u32, frame_id: u64) -> Result<Self, CoreError> {
        let byte_len = Self::expected_byte_len(width, height)?;
        let stride = (width as usize)
            .checked_mul(4)
            .ok_or(CoreError::InvalidDimensions { width, height })?;
        Ok(Self {
            data: vec![0u8; byte_len],
            width,
            height,
            stride,
            timestamp: Instant::now(),
            frame_id,
        })
    }

    /// Creates a frame from an existing RGBA8 buffer.
    pub fn from_rgba(
        width: u32,
        height: u32,
        data: Vec<u8>,
        frame_id: u64,
    ) -> Result<Self, CoreError> {
        Self::from_rgba_with_timestamp(width, height, data, frame_id, Instant::now())
    }

    /// Creates a frame from an RGBA8 buffer with an explicit capture timestamp.
    pub fn from_rgba_with_timestamp(
        width: u32,
        height: u32,
        data: Vec<u8>,
        frame_id: u64,
        timestamp: Instant,
    ) -> Result<Self, CoreError> {
        let expected = Self::expected_byte_len(width, height)?;
        if data.len() < expected {
            return Err(CoreError::BufferSizeMismatch {
                expected,
                actual: data.len(),
            });
        }
        let stride = (width as usize)
            .checked_mul(4)
            .ok_or(CoreError::InvalidDimensions { width, height })?;
        Ok(Self {
            data,
            width,
            height,
            stride,
            timestamp,
            frame_id,
        })
    }

    /// Computes required byte length for an RGBA8 frame.
    pub fn expected_byte_len(width: u32, height: u32) -> Result<usize, CoreError> {
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidDimensions { width, height });
        }
        (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(CoreError::InvalidDimensions { width, height })
    }

    /// Frame width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Row stride in bytes (at least `width * 4`).
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Monotonic capture timestamp.
    #[inline]
    pub fn timestamp(&self) -> Instant {
        self.timestamp
    }

    /// Monotonic frame sequence identifier.
    #[inline]
    pub fn frame_id(&self) -> u64 {
        self.frame_id
    }

    /// Updates frame metadata when recycling a pooled frame.
    pub fn reset_metadata(&mut self, frame_id: u64, timestamp: Instant) {
        self.frame_id = frame_id;
        self.timestamp = timestamp;
    }

    /// Immutable access to raw RGBA8 bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Mutable access to raw RGBA8 bytes.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Reads an RGBA pixel at `(x, y)` if in bounds.
    #[inline]
    pub fn pixel_at(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = (y as usize) * self.stride + (x as usize) * 4;
        if idx + 4 <= self.data.len() {
            Some([
                self.data[idx],
                self.data[idx + 1],
                self.data[idx + 2],
                self.data[idx + 3],
            ])
        } else {
            None
        }
    }

    /// Sets an RGBA pixel at `(x, y)` if in bounds.
    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y as usize) * self.stride + (x as usize) * 4;
        if idx + 4 <= self.data.len() {
            self.data[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    /// Securely wipes the pixel buffer in place without deallocating capacity or resetting length.
    pub fn zeroize_buffer(&mut self) {
        self.data.as_mut_slice().zeroize();
    }

    /// Securely zeroizes all pixel bytes and returns the backing `Vec<u8>` allocation for
    /// zero-allocation buffer pool recycling (avoiding repeated 8+ MB heap alloc/free churn).
    pub fn into_zeroized_vec(mut self) -> Vec<u8> {
        self.data.as_mut_slice().zeroize();
        std::mem::take(&mut self.data)
    }

    /// Copies pixels and metadata from another frame of identical dimensions.
    pub fn copy_from(&mut self, other: &Frame) -> Result<(), CoreError> {
        if self.width != other.width || self.height != other.height {
            return Err(CoreError::InvalidDimensions {
                width: other.width,
                height: other.height,
            });
        }
        let expected = Self::expected_byte_len(self.width, self.height)?;
        if self.data.len() < expected || other.data.len() < expected {
            return Err(CoreError::BufferSizeMismatch {
                expected,
                actual: self.data.len().min(other.data.len()),
            });
        }
        self.data[..expected].copy_from_slice(&other.data[..expected]);
        self.frame_id = other.frame_id;
        self.timestamp = other.timestamp;
        Ok(())
    }

    /// Explicitly clones the frame (only used for safe-frame retention or testing).
    pub fn clone_frame(&self) -> Self {
        Self {
            data: self.data.clone(),
            width: self.width,
            height: self.height,
            stride: self.stride,
            timestamp: self.timestamp,
            frame_id: self.frame_id,
        }
    }

    /// Returns true if all bytes in the pixel buffer are currently zero.
    pub fn is_all_zero(&self) -> bool {
        self.data.iter().all(|&b| b == 0)
    }

    /// Internal pointer for memory-hygiene verification tests.
    #[cfg(test)]
    pub(crate) fn buffer_ptr_and_len(&self) -> (*const u8, usize) {
        (self.data.as_ptr(), self.data.len())
    }
}

/// Axis-aligned rectangle in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    /// Constructs a new rectangle.
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns true if width or height is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Right edge (`x + width`), saturating on overflow.
    #[inline]
    pub const fn right(&self) -> i32 {
        self.x.saturating_add(self.width as i32)
    }

    /// Bottom edge (`y + height`), saturating on overflow.
    #[inline]
    pub const fn bottom(&self) -> i32 {
        self.y.saturating_add(self.height as i32)
    }

    /// Area in square pixels.
    #[inline]
    pub const fn area(&self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }

    /// Clamps rectangle to `[0, frame_w) x [0, frame_h)`. Returns `None` if empty.
    pub fn clamp_to(&self, frame_w: u32, frame_h: u32) -> Option<Self> {
        if self.is_empty() || frame_w == 0 || frame_h == 0 {
            return None;
        }
        let x0 = self.x.clamp(0, frame_w as i32);
        let y0 = self.y.clamp(0, frame_h as i32);
        let x1 = self.right().clamp(0, frame_w as i32);
        let y1 = self.bottom().clamp(0, frame_h as i32);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Self {
            x: x0,
            y: y0,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        })
    }

    /// Expands rectangle by `(pad_x, pad_y)` on each side and clamps to frame bounds.
    pub fn expand(&self, pad_x: u32, pad_y: u32, frame_w: u32, frame_h: u32) -> Option<Self> {
        if self.is_empty() {
            return None;
        }
        let px = pad_x as i32;
        let py = pad_y as i32;
        let expanded = Self {
            x: self.x.saturating_sub(px),
            y: self.y.saturating_sub(py),
            width: self.width.saturating_add(pad_x.saturating_mul(2)),
            height: self.height.saturating_add(pad_y.saturating_mul(2)),
        };
        expanded.clamp_to(frame_w, frame_h)
    }

    /// Returns true if two rectangles overlap or are within `gap` pixels of each other.
    pub fn intersects_with_gap(&self, other: &Self, gap: i32) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.x.saturating_sub(gap) < other.right()
            && self.right().saturating_add(gap) > other.x
            && self.y.saturating_sub(gap) < other.bottom()
            && self.bottom().saturating_add(gap) > other.y
    }

    /// Returns true if two rectangles overlap.
    pub fn intersects(&self, other: &Self) -> bool {
        self.intersects_with_gap(other, 0)
    }

    /// Computes the bounding union of two rectangles.
    pub fn union(&self, other: &Self) -> Self {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Self {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0) as u32,
            height: (y1 - y0).max(0) as u32,
        }
    }
}

/// Visual style used to mask detected sensitive regions.
///
/// Solid masking (`Solid` / `SolidLabel`) is the default because Gaussian blur and
/// pixelation can be attacked on fixed-width terminal/IDE fonts (e.g., Depix).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "style", rename_all = "snake_case")]
pub enum MaskStyle {
    /// Irreversible solid dark rounded pill.
    Solid { color: [u8; 4], corner_radius: u32 },
    /// Irreversible solid dark rounded pill with subtle `[REDACTED]` label.
    SolidLabel {
        color: [u8; 4],
        text_color: [u8; 4],
        corner_radius: u32,
        label: String,
    },
    /// Opt-in block pixelation (NOT cryptographically irreversible against Depix).
    Pixelate { block_size: u32 },
    /// Opt-in separable box/Kawase blur (NOT cryptographically irreversible against AI deblurring).
    Blur { radius: u32 },
}

impl Default for MaskStyle {
    fn default() -> Self {
        Self::SolidLabel {
            color: [18, 20, 28, 255],
            text_color: [156, 168, 190, 255],
            corner_radius: 6,
            label: "[REDACTED]".to_string(),
        }
    }
}

impl MaskStyle {
    /// Default solid pill without text label.
    pub fn solid_default() -> Self {
        Self::Solid {
            color: [18, 20, 28, 255],
            corner_radius: 6,
        }
    }

    /// Returns `true` if the redaction style destroys original pixel information irreversibly.
    pub fn is_irreversible(&self) -> bool {
        matches!(self, Self::Solid { .. } | Self::SolidLabel { .. })
    }

    /// Returns a security warning if the user selected a reversible visual style.
    pub fn security_warning(&self) -> Option<&'static str> {
        match self {
            Self::Solid { .. } | Self::SolidLabel { .. } => None,
            Self::Pixelate { .. } => Some(
                "SECURITY WARNING: Pixelation on monospace fonts can be reversed by Depix-style attacks. Use solid masking for real secrets.",
            ),
            Self::Blur { .. } => Some(
                "SECURITY WARNING: Blur on monospace fonts can be partially recovered by AI de-blurring models. Use solid masking for real secrets.",
            ),
        }
    }
}

/// Classification category for a redacted region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionCategory {
    ApiKey,
    EnvSecret,
    Jwt,
    DbUrl,
    PrivateKey,
    Email,
    CreditCard,
    Phone,
    IpAddress,
    SensitiveApp,
    UnapprovedApp,
    UserPath,
    CryptoWallet,
    CustomRule,
    VisualPii,
    NotificationRegion,
    PinnedZone,
}

/// Which detection layer produced a redaction box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionSource {
    WindowInspector,
    PatternOcr,
    VisionPii,
    StaticRegion,
    StickyCarry,
}

/// A detected sensitive bounding box.
///
/// Intentionally stores NO raw matched text so secrets can never appear in logs,
/// traces, or debug dumps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RedactionBox {
    pub rect: Rect,
    pub category: DetectionCategory,
    pub confidence: f32,
    pub source: DetectionSource,
}

impl RedactionBox {
    /// Creates a new redaction box.
    pub fn new(
        rect: Rect,
        category: DetectionCategory,
        confidence: f32,
        source: DetectionSource,
    ) -> Self {
        Self {
            rect,
            category,
            confidence,
            source,
        }
    }
}

/// OS-agnostic description of a visible desktop window for instant `< 1 ms` app blackout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibleWindow {
    pub title: String,
    pub app_name: String,
    pub rect: Rect,
    pub is_focused: bool,
}

/// Per-frame telemetry emitted alongside each safe output frame (contains zero secrets).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RedactionMetadata {
    pub frame_id: u64,
    pub redaction_count: usize,
    pub detect_latency_ms: f32,
    pub fail_closed: bool,
    pub panic_active: bool,
    pub dirty_tiles: usize,
    pub total_tiles: usize,
    pub retained_clean_boxes: usize,
}

/// A verified safe frame ready for virtual camera or live preview output.
#[derive(Debug)]
pub struct OutputFrame {
    pub frame: Frame,
    pub metadata: RedactionMetadata,
    pub boxes: Vec<RedactionBox>,
}
