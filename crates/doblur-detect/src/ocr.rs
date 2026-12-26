use std::fmt;
#[cfg(feature = "ocr")]
use std::path::Path;
#[cfg(feature = "ocr")]
use std::sync::{Mutex, MutexGuard};

use doblur_core::{Frame, Rect};
use zeroize::{Zeroize, Zeroizing};

use crate::error::DetectError;
#[cfg(feature = "ocr")]
use crate::models::{load_verified_model_bytes, OCR_DETECTION_MODEL, OCR_RECOGNITION_MODEL};

/// A single OCR-recognized character with its bounding rectangle in full-frame coordinates.
#[derive(Clone, Copy)]
pub struct RecognizedChar {
    pub ch: char,
    pub rect: Rect,
}

impl Zeroize for RecognizedChar {
    fn zeroize(&mut self) {
        self.ch = '\0';
        std::hint::black_box(&self.ch);
        self.rect.x.zeroize();
        self.rect.y.zeroize();
        self.rect.width.zeroize();
        self.rect.height.zeroize();
    }
}

impl fmt::Debug for RecognizedChar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Deliberately omit `ch` so OCR characters can never appear in logs.
        f.debug_struct("RecognizedChar")
            .field("rect", &self.rect)
            .finish()
    }
}

/// A recognized line of text whose string buffer and character array are zeroized on drop.
///
/// The `Debug` implementation intentionally omits the recognized text string.
pub struct RecognizedLine {
    text: Zeroizing<String>,
    pub chars: Vec<RecognizedChar>,
    pub line_rect: Rect,
}

impl RecognizedLine {
    /// Zeroizes all recognized characters and bounding coordinates in place.
    /// Called automatically on [`Drop`].
    pub(crate) fn zeroize_chars(&mut self) {
        for rc in &mut self.chars {
            rc.zeroize();
        }
        self.line_rect.x.zeroize();
        self.line_rect.y.zeroize();
        self.line_rect.width.zeroize();
        self.line_rect.height.zeroize();
    }
}

impl Drop for RecognizedLine {
    fn drop(&mut self) {
        self.zeroize_chars();
    }
}

impl fmt::Debug for RecognizedLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecognizedLine")
            .field("char_count", &self.chars.len())
            .field("line_rect", &self.line_rect)
            .finish_non_exhaustive()
    }
}

impl RecognizedLine {
    /// Creates a recognized line from per-character detections.
    pub fn from_chars(chars: Vec<RecognizedChar>) -> Option<Self> {
        if chars.is_empty() {
            return None;
        }
        let mut s = String::with_capacity(chars.len());
        let mut union = chars[0].rect;
        for c in &chars {
            s.push(c.ch);
            union = union.union(&c.rect);
        }
        Some(Self {
            text: Zeroizing::new(s),
            chars,
            line_rect: union,
        })
    }

    /// Borrowed view of the recognized line text (never log this!).
    #[inline]
    pub fn text(&self) -> &str {
        self.text.as_str()
    }

    /// Maps a byte range `[start_byte..end_byte)` in `self.text()` to its exact pixel bounding
    /// box in full-frame coordinates. If `extend_to_line_end` is true, extends right edge to
    /// `self.line_rect.right()` to defeat OCR mid-token character confusion (`0`/`O`, `l`/`1`).
    pub fn span_to_rect(
        &self,
        start_byte: usize,
        end_byte: usize,
        extend_to_line_end: bool,
    ) -> Option<Rect> {
        if self.chars.is_empty() || start_byte >= end_byte {
            return None;
        }

        let mut byte_pos = 0usize;
        let mut rect_opt: Option<Rect> = None;

        for rc in &self.chars {
            let char_len = rc.ch.len_utf8();
            let char_end = byte_pos + char_len;
            if char_end > start_byte && byte_pos < end_byte {
                rect_opt = Some(match rect_opt {
                    Some(acc) => acc.union(&rc.rect),
                    None => rc.rect,
                });
            }
            byte_pos = char_end;
        }

        let mut rect = rect_opt?;
        if extend_to_line_end {
            let new_right = rect.right().max(self.line_rect.right());
            rect.width = (new_right - rect.x).max(0) as u32;
            rect.y = rect.y.min(self.line_rect.y);
            let new_bottom = rect.bottom().max(self.line_rect.bottom());
            rect.height = (new_bottom - rect.y).max(0) as u32;
        }
        Some(rect)
    }
}

/// Abstraction over local OCR engines (`OcrsBackend` for production, `BitmapOcrBackend` for
/// deterministic offline testing).
pub trait OcrBackend: Send + Sync {
    /// Recognizes text lines strictly within `region` of `frame`, returning bounding boxes
    /// translated back into full-frame pixel coordinates.
    fn recognize_region(
        &self,
        frame: &Frame,
        region: Rect,
    ) -> Result<Vec<RecognizedLine>, DetectError>;

    /// Human-readable backend name.
    fn name(&self) -> &str;
}

/// Maximum retained capacity of the reusable RGB tile scratch buffer (6 MiB).
#[cfg(feature = "ocr")]
const MAX_RGB_SCRATCH_BYTES: usize = 6 * 1024 * 1024;

/// Pure-Rust neural OCR backend powered by `ocrs` + `rten` running 100% locally on-device.
#[cfg(feature = "ocr")]
pub struct OcrsBackend {
    engine: ocrs::OcrEngine,
    rgb_scratch: Mutex<Zeroizing<Vec<u8>>>,
}

#[cfg(feature = "ocr")]
impl fmt::Debug for OcrsBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OcrsBackend").finish_non_exhaustive()
    }
}

#[cfg(feature = "ocr")]
impl OcrsBackend {
    /// Loads and cryptographically verifies `text-detection.onnx` and `text-recognition.onnx`
    /// from `models_dir` in a single TOCTOU-free read, constructing `rten::Model` directly from
    /// the verified in-memory bytes.
    pub fn from_model_dir_verified(models_dir: &Path) -> Result<Self, DetectError> {
        let det_bytes = load_verified_model_bytes(&OCR_DETECTION_MODEL, models_dir)?;
        let rec_bytes = load_verified_model_bytes(&OCR_RECOGNITION_MODEL, models_dir)?;
        Self::load_from_bytes(det_bytes, rec_bytes)
    }

    /// Loads `ocrs` detection and recognition models directly from verified in-memory bytes.
    pub fn load_from_bytes(
        detection_model_bytes: Vec<u8>,
        recognition_model_bytes: Vec<u8>,
    ) -> Result<Self, DetectError> {
        let detection_model = rten::Model::load(detection_model_bytes)
            .map_err(|e| DetectError::Ocr(format!("failed to load detection model: {e}")))?;
        let recognition_model = rten::Model::load(recognition_model_bytes)
            .map_err(|e| DetectError::Ocr(format!("failed to load recognition model: {e}")))?;

        let engine = ocrs::OcrEngine::new(ocrs::OcrEngineParams {
            detection_model: Some(detection_model),
            recognition_model: Some(recognition_model),
            ..Default::default()
        })
        .map_err(|e| DetectError::Ocr(format!("failed to initialize ocrs engine: {e}")))?;

        Ok(Self {
            engine,
            rgb_scratch: Mutex::new(Zeroizing::new(Vec::new())),
        })
    }

    /// Loads `ocrs` detection and recognition `.onnx` models from disk.
    pub fn load_from_files(
        detection_model_path: &Path,
        recognition_model_path: &Path,
    ) -> Result<Self, DetectError> {
        if !detection_model_path.exists() {
            return Err(DetectError::ModelMissing {
                path: detection_model_path.to_path_buf(),
            });
        }
        if !recognition_model_path.exists() {
            return Err(DetectError::ModelMissing {
                path: recognition_model_path.to_path_buf(),
            });
        }

        let detection_model = rten::Model::load_file(detection_model_path)
            .map_err(|e| DetectError::Ocr(format!("failed to load detection model: {e}")))?;
        let recognition_model = rten::Model::load_file(recognition_model_path)
            .map_err(|e| DetectError::Ocr(format!("failed to load recognition model: {e}")))?;

        let engine = ocrs::OcrEngine::new(ocrs::OcrEngineParams {
            detection_model: Some(detection_model),
            recognition_model: Some(recognition_model),
            ..Default::default()
        })
        .map_err(|e| DetectError::Ocr(format!("failed to initialize ocrs engine: {e}")))?;

        Ok(Self {
            engine,
            rgb_scratch: Mutex::new(Zeroizing::new(Vec::new())),
        })
    }
}

/// Selects the pre-OCR downscale factor for `OcrsBackend`.
///
/// Uses native `1x` resolution for all normal crops and displays up to 2560px wide
/// (`area <= 4_500_000` and `width <= 2600`) so 12–16pt UI/code text remains crisp.
/// Uses `2x` only for huge 4K+ frames where HiDPI glyphs are already 2x tall, and never `3x`.
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) const fn select_ocrs_downscale(width: u32, height: u32) -> u32 {
    let area = (width as u64) * (height as u64);
    if area > 4_500_000 || width > 2600 {
        2
    } else {
        1
    }
}

/// Normalizes dark-mode OCR tiles in-place into crisp black-on-white grayscale using HSV Value
/// (`max(r, g, b)`), preserving 100% of colored syntax highlighting brightness (VS Code Dark+
/// orange, Dracula green/pink/cyan, Alacritty red/blue/gray) against dark backgrounds.
///
/// Leaves light-mode tiles (`p50 >= 115`) untouched. Performs zero heap allocations.
///
/// Returns `true` (`has_text_contrast`) when the tile has enough luminance contrast (`>= 12`) to
/// potentially contain readable text; returns `false` for flat/uniform tiles so neural OCR can
/// skip DBNet + CRNN inference immediately (`< 0.05 ms`).
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) fn normalize_dark_mode_tile(rgb: &mut [u8]) -> bool {
    let pixel_count = rgb.len() / 3;
    if pixel_count == 0 {
        return false;
    }

    // Fast strided min/max contrast check (~0.03 ms on a 1000x640 tile) so even a single
    // sparse line of text is never falsely skipped while completely uniform tiles exit immediately.
    let contrast_step = if pixel_count > 16_384 { 4 } else { 1 };
    let mut min_v = u8::MAX;
    let mut max_v = 0u8;
    let mut c_idx = 0usize;
    while c_idx < pixel_count {
        let off = c_idx * 3;
        let v = rgb[off].max(rgb[off + 1]).max(rgb[off + 2]);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        c_idx += contrast_step;
    }

    let target_samples = pixel_count.min(1024);
    let step = (pixel_count / target_samples).max(1);
    let mut samples = [0u8; 1024];
    let mut count = 0usize;
    let mut idx = 0usize;
    while idx < pixel_count && count < target_samples {
        let off = idx * 3;
        let v = rgb[off].max(rgb[off + 1]).max(rgb[off + 2]);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        samples[count] = v;
        count += 1;
        idx += step;
    }

    let slice = &mut samples[..count];
    slice.sort_unstable();
    let p25 = slice[count / 4];
    let p50 = slice[count / 2];
    let p99 = slice[(count.saturating_mul(99)) / 100];

    let has_text_contrast = p99.saturating_sub(p25) >= 12 || max_v.saturating_sub(min_v) >= 12;
    if !has_text_contrast {
        return false;
    }

    if p50 >= 115 {
        return true;
    }

    let bg = p25;
    let fg = p99.max(bg.saturating_add(70));
    let span = u32::from(fg.saturating_sub(bg)).max(1);

    for px in rgb.as_chunks_mut::<3>().0 {
        let v = px[0].max(px[1]).max(px[2]);
        let norm = ((u32::from(v.saturating_sub(bg)) * 255) / span).min(255) as u8;
        let ink = 255u8.saturating_sub(norm);
        px[0] = ink;
        px[1] = ink;
        px[2] = ink;
    }

    true
}

#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) const OCRS_MAX_TILE_WIDTH: u32 = 1000;
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) const OCRS_MAX_TILE_HEIGHT: u32 = 640;
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) const OCRS_TILE_OVERLAP: u32 = 120;
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) const OCRS_VERT_OVERLAP: u32 = 80;

/// Extracts a tile from `frame` as tightly packed RGB bytes into `out` (applying 2x2 box-filter
/// downscaling when `downscale > 1`) and applies adaptive dark-mode contrast inversion.
///
/// Returns `(dst_w, dst_h, has_text_contrast)`.
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) fn extract_normalized_tile_rgb_into(
    frame: &Frame,
    tile: Rect,
    downscale: u32,
    out: &mut Vec<u8>,
) -> (u32, u32, bool) {
    let dst_w = (tile.width / downscale).max(1);
    let dst_h = (tile.height / downscale).max(1);
    let needed = (dst_w as usize)
        .saturating_mul(dst_h as usize)
        .saturating_mul(3);

    out.clear();
    if out.capacity() < needed {
        out.reserve(needed - out.len());
    }

    let x0 = tile.x as u32;
    let y0 = tile.y as u32;

    if downscale == 1 {
        let data = frame.as_slice();
        let stride = frame.stride();
        let row_x_off = (x0 as usize).saturating_mul(4);
        let row_bytes = (dst_w as usize).saturating_mul(4);
        for dy in 0..dst_h {
            let row_start = ((y0 + dy) as usize)
                .saturating_mul(stride)
                .saturating_add(row_x_off);
            let row_end = row_start.saturating_add(row_bytes);
            if let Some(row) = data.get(row_start..row_end) {
                for px in row.as_chunks::<4>().0 {
                    out.push(px[0]);
                    out.push(px[1]);
                    out.push(px[2]);
                }
            } else {
                out.resize(
                    out.len().saturating_add((dst_w as usize).saturating_mul(3)),
                    0,
                );
            }
        }
    } else {
        // Fast 2x2 box-filter downscale for crisp text edges on 4K+ HiDPI frames.
        let samples = downscale * downscale;
        for dy in 0..dst_h {
            let sy0 = y0 + dy * downscale;
            for dx in 0..dst_w {
                let sx0 = x0 + dx * downscale;
                let mut acc = [0u32; 3];
                for ky in 0..downscale {
                    for kx in 0..downscale {
                        let px = frame.pixel_at(sx0 + kx, sy0 + ky).unwrap_or([0, 0, 0, 255]);
                        acc[0] += u32::from(px[0]);
                        acc[1] += u32::from(px[1]);
                        acc[2] += u32::from(px[2]);
                    }
                }
                out.push((acc[0] / samples) as u8);
                out.push((acc[1] / samples) as u8);
                out.push((acc[2] / samples) as u8);
            }
        }
    }

    // Adaptive dark-mode polarity & contrast normalization: converts dark-theme tiles into
    // crisp black-on-white text while preserving colored syntax highlighting.
    let has_text_contrast = normalize_dark_mode_tile(out);

    (dst_w, dst_h, has_text_contrast)
}

/// Extracts a tile from `frame` as a freshly allocated zeroizing RGB buffer.
///
/// Returns `(rgb, dst_w, dst_h, has_text_contrast)`.
#[cfg_attr(not(feature = "gpu-ocr"), allow(dead_code))]
pub(crate) fn extract_normalized_tile_rgb(
    frame: &Frame,
    tile: Rect,
    downscale: u32,
) -> (Zeroizing<Vec<u8>>, u32, u32, bool) {
    let mut rgb = Zeroizing::new(Vec::new());
    let (dst_w, dst_h, has_text_contrast) =
        extract_normalized_tile_rgb_into(frame, tile, downscale, &mut rgb);
    (rgb, dst_w, dst_h, has_text_contrast)
}

#[cfg(feature = "ocr")]
struct ScratchGuard<'a> {
    buf: MutexGuard<'a, Zeroizing<Vec<u8>>>,
}

#[cfg(feature = "ocr")]
impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        self.buf.as_mut_slice().zeroize();
        self.buf.clear();
        if self.buf.capacity() > MAX_RGB_SCRATCH_BYTES {
            self.buf.shrink_to(MAX_RGB_SCRATCH_BYTES);
        }
    }
}

#[cfg(feature = "ocr")]
impl OcrsBackend {
    fn recognize_single_tile(
        &self,
        frame: &Frame,
        tile: Rect,
        downscale: u32,
    ) -> Result<Vec<RecognizedLine>, DetectError> {
        use ocrs::TextItem;

        let src_w = tile.width;
        let src_h = tile.height;

        let ocr_input = {
            let mut scratch = ScratchGuard {
                buf: self
                    .rgb_scratch
                    .lock()
                    .map_err(|_| DetectError::Ocr("rgb_scratch mutex poisoned".to_string()))?,
            };
            let (dst_w, dst_h, has_text_contrast) =
                extract_normalized_tile_rgb_into(frame, tile, downscale, &mut scratch.buf);
            if !has_text_contrast {
                return Ok(Vec::new());
            }

            let img_source = ocrs::ImageSource::from_bytes(&scratch.buf, (dst_w, dst_h))
                .map_err(|e| DetectError::Ocr(format!("invalid image source: {e}")))?;
            self.engine
                .prepare_input(img_source)
                .map_err(|e| DetectError::Ocr(format!("failed to prepare OCR input: {e}")))?
        };

        let word_rects = self
            .engine
            .detect_words(&ocr_input)
            .map_err(|e| DetectError::Ocr(format!("word detection failed: {e}")))?;
        if word_rects.is_empty() {
            return Ok(Vec::new());
        }

        let line_rects = self.engine.find_text_lines(&ocr_input, &word_rects);
        let line_texts = self
            .engine
            .recognize_text(&ocr_input, &line_rects)
            .map_err(|e| DetectError::Ocr(format!("text recognition failed: {e}")))?;

        let scale_i32 = downscale as i32;
        let max_w = src_w as i32;
        let max_h = src_h as i32;
        let mut lines = Vec::new();
        for text_line in line_texts.into_iter().flatten() {
            let mut chars = Vec::with_capacity(text_line.chars().len());
            for tc in text_line.chars() {
                let r = tc.rect;
                let left = (r.left().max(0) * scale_i32).min(max_w.saturating_sub(1));
                let top = (r.top().max(0) * scale_i32).min(max_h.saturating_sub(1));
                let right = (r.right().max(r.left().max(0)) * scale_i32).min(max_w);
                let bottom = (r.bottom().max(r.top().max(0)) * scale_i32).min(max_h);
                let full_rect = Rect::new(
                    tile.x + left,
                    tile.y + top,
                    (right - left).max(scale_i32) as u32,
                    (bottom - top).max(scale_i32) as u32,
                );
                chars.push(RecognizedChar {
                    ch: tc.char,
                    rect: full_rect,
                });
            }
            if let Some(line) = RecognizedLine::from_chars(chars) {
                lines.push(line);
            }
        }

        Ok(lines)
    }
}

/// Stitches lines recognized across two overlapping horizontal OCR tiles at `seam_x` so long
/// tokens (150-char JWTs, DB URLs, API keys) crossing the tile seam remain single continuous lines.
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) fn stitch_horizontal_tile_lines(
    left_lines: Vec<RecognizedLine>,
    right_lines: Vec<RecognizedLine>,
    seam_x: i32,
) -> Vec<RecognizedLine> {
    let mut right_used = vec![false; right_lines.len()];
    let mut out = Vec::with_capacity(left_lines.len() + right_lines.len());

    for left in left_lines {
        let lr = left.line_rect;
        let l_right = lr.right();
        let crosses_seam = l_right > seam_x - 32;

        let mut matched_idx = None;
        if crosses_seam {
            for (idx, right) in right_lines.iter().enumerate() {
                if right_used[idx] {
                    continue;
                }
                let rr = right.line_rect;
                if rr.x >= seam_x + 32 {
                    continue;
                }
                let v_overlap = lr.bottom().min(rr.bottom()) - lr.y.max(rr.y);
                let min_h = lr.height.min(rr.height).max(1) as i32;
                if v_overlap * 2 >= min_h {
                    matched_idx = Some(idx);
                    break;
                }
            }
        }

        if let Some(idx) = matched_idx {
            right_used[idx] = true;
            let right = &right_lines[idx];
            let mut merged_chars = Vec::with_capacity(left.chars.len() + right.chars.len());
            for ch in &left.chars {
                let cx = ch.rect.x + (ch.rect.width as i32) / 2;
                if cx <= seam_x {
                    merged_chars.push(*ch);
                }
            }
            for ch in &right.chars {
                let cx = ch.rect.x + (ch.rect.width as i32) / 2;
                if cx > seam_x {
                    merged_chars.push(*ch);
                }
            }
            if let Some(merged) = RecognizedLine::from_chars(merged_chars) {
                out.push(merged);
            } else {
                out.push(left);
            }
        } else {
            out.push(left);
        }
    }

    for (idx, right) in right_lines.into_iter().enumerate() {
        if !right_used[idx] {
            out.push(right);
        }
    }

    out
}

/// Deduplicates lines that appear in both vertical bands inside their overlap zone.
#[cfg_attr(not(any(feature = "ocr", feature = "gpu-ocr")), allow(dead_code))]
pub(crate) fn merge_vertical_band_lines(
    mut top_lines: Vec<RecognizedLine>,
    bottom_lines: Vec<RecognizedLine>,
) -> Vec<RecognizedLine> {
    for cand in bottom_lines {
        let cr = cand.line_rect;
        let dup = top_lines.iter().any(|existing| {
            let er = existing.line_rect;
            let v_ov = er.bottom().min(cr.bottom()) - er.y.max(cr.y);
            let h_ov = er.right().min(cr.right()) - er.x.max(cr.x);
            let min_h = er.height.min(cr.height).max(1) as i32;
            let min_w = er.width.min(cr.width).max(1) as i32;
            v_ov * 2 >= min_h && h_ov * 2 >= min_w
        });
        if !dup {
            top_lines.push(cand);
        }
    }
    top_lines
}

#[cfg(feature = "ocr")]
impl OcrsBackend {
    fn recognize_horizontal_band(
        &self,
        frame: &Frame,
        band: Rect,
        downscale: u32,
    ) -> Result<Vec<RecognizedLine>, DetectError> {
        let eff_w = (band.width / downscale).max(1);
        if eff_w > OCRS_MAX_TILE_WIDTH {
            let half_w = band.width / 2;
            let half_overlap = (OCRS_TILE_OVERLAP * downscale) / 2;
            let left_w = (half_w + half_overlap).min(band.width);
            let right_offset = half_w.saturating_sub(half_overlap);
            let right_w = band.width.saturating_sub(right_offset);

            let left_tile = Rect::new(band.x, band.y, left_w, band.height);
            let right_tile = Rect::new(band.x + right_offset as i32, band.y, right_w, band.height);
            let seam_x = band.x + half_w as i32;

            let left_lines = self.recognize_single_tile(frame, left_tile, downscale)?;
            let right_lines = self.recognize_single_tile(frame, right_tile, downscale)?;
            return Ok(stitch_horizontal_tile_lines(
                left_lines,
                right_lines,
                seam_x,
            ));
        }

        self.recognize_single_tile(frame, band, downscale)
    }
}

#[cfg(feature = "ocr")]
impl OcrBackend for OcrsBackend {
    fn recognize_region(
        &self,
        frame: &Frame,
        region: Rect,
    ) -> Result<Vec<RecognizedLine>, DetectError> {
        let Some(clamped) = region.clamp_to(frame.width(), frame.height()) else {
            return Ok(Vec::new());
        };
        if clamped.width < 8 || clamped.height < 8 {
            return Ok(Vec::new());
        }

        // Preserve native 1x resolution up to 2560px wide (1080p / 1440p) so 12–16pt text is never
        // destroyed; only downscale 2x on huge 4K+ regions.
        let downscale = select_ocrs_downscale(clamped.width, clamped.height);
        let eff_h = (clamped.height / downscale).max(1);

        // `ocrs`'s internal DBNet text detector scales images so `max(w, h) <= 800`.
        // Splitting tall full-screen regions into 2 overlapping vertical bands (and wide bands
        // into 2 overlapping horizontal tiles) keeps DBNet near 1:1 pixel scale so long 150-char
        // JWTs and thin PEM dashes are reliably detected without hurting small dirty-band speed.
        if eff_h > OCRS_MAX_TILE_HEIGHT {
            let half_h = clamped.height / 2;
            let half_v_ov = (OCRS_VERT_OVERLAP * downscale) / 2;
            let top_h = (half_h + half_v_ov).min(clamped.height);
            let bot_offset = half_h.saturating_sub(half_v_ov);
            let bot_h = clamped.height.saturating_sub(bot_offset);

            let top_band = Rect::new(clamped.x, clamped.y, clamped.width, top_h);
            let bot_band = Rect::new(
                clamped.x,
                clamped.y + bot_offset as i32,
                clamped.width,
                bot_h,
            );
            let top_lines = self.recognize_horizontal_band(frame, top_band, downscale)?;
            let bot_lines = self.recognize_horizontal_band(frame, bot_band, downscale)?;
            return Ok(merge_vertical_band_lines(top_lines, bot_lines));
        }

        self.recognize_horizontal_band(frame, clamped, downscale)
    }

    fn name(&self) -> &str {
        "ocrs-local-neural"
    }
}

/// Deterministic, zero-weight pure-Rust monospace bitmap OCR backend used for offline
/// verification, `doblur doctor` benchmarks, and airgapped CI end-to-end pixel tests.
///
/// Decodes real pixels rendered with the built-in 5x7 terminal font (supporting scale 1x–4x)
/// back into characters and exact pixel bounding boxes.
#[derive(Debug, Default, Clone, Copy)]
pub struct BitmapOcrBackend {
    pub scale: u32,
}

impl BitmapOcrBackend {
    /// Creates a bitmap OCR backend tuned for `scale`x 5x7 glyphs (default: 2x).
    pub const fn new(scale: u32) -> Self {
        Self { scale }
    }
}

impl OcrBackend for BitmapOcrBackend {
    fn recognize_region(
        &self,
        frame: &Frame,
        region: Rect,
    ) -> Result<Vec<RecognizedLine>, DetectError> {
        let Some(clamped) = region.clamp_to(frame.width(), frame.height()) else {
            return Ok(Vec::new());
        };
        let scale = self.scale.max(1);
        let glyph_w = 5 * scale;
        let glyph_h = 7 * scale;
        let x0 = clamped.x as u32;
        let y0 = clamped.y as u32;
        let x1 = x0 + clamped.width;
        let y1 = y0 + clamped.height;

        // Estimate background luminance from corner pixels of the region.
        let bg_luma = sample_luma(frame, x0, y0);
        let is_fg = |x: u32, y: u32| -> bool {
            let l = sample_luma(frame, x, y);
            l.abs_diff(bg_luma) > 45
        };

        // Find horizontal text bands (contiguous y ranges containing foreground pixels).
        let mut bands: Vec<(u32, u32)> = Vec::new();
        let mut in_band: Option<u32> = None;
        for y in y0..y1 {
            let row_has_fg = (x0..x1).any(|x| is_fg(x, y));
            match (in_band, row_has_fg) {
                (None, true) => in_band = Some(y),
                (Some(start), false) => {
                    if y - start >= glyph_h / 2 {
                        bands.push((start, y));
                    }
                    in_band = None;
                }
                _ => {}
            }
        }
        if let Some(start) = in_band {
            if y1 - start >= glyph_h / 2 {
                bands.push((start, y1));
            }
        }

        let mut lines = Vec::new();
        for (band_y0, band_y1) in bands {
            // Segment connected foreground columns inside this band.
            let mut cols: Vec<(u32, u32)> = Vec::new();
            let mut in_col: Option<u32> = None;
            for x in x0..x1 {
                let col_has_fg = (band_y0..band_y1).any(|y| is_fg(x, y));
                match (in_col, col_has_fg) {
                    (None, true) => in_col = Some(x),
                    (Some(start), false) => {
                        cols.push((start, x));
                        in_col = None;
                    }
                    _ => {}
                }
            }
            if let Some(start) = in_col {
                cols.push((start, x1));
            }

            let mut chars = Vec::new();
            let mut prev_right: Option<u32> = None;

            for (cx0, cx1) in cols {
                let w = cx1 - cx0;
                if w > glyph_w + scale {
                    continue;
                }
                // Insert a space if gap exceeds 1.5 character spacings.
                if let Some(pr) = prev_right {
                    if cx0.saturating_sub(pr) >= scale * 4 {
                        chars.push(RecognizedChar {
                            ch: ' ',
                            rect: Rect::new(pr as i32, band_y0 as i32, cx0 - pr, glyph_h),
                        });
                    }
                }

                // Sample 5x7 bitmap centered horizontally in a glyph cell anchored at band_y0.
                let cell_x0 = if w < glyph_w {
                    cx0.saturating_sub((glyph_w - w) / 2)
                } else {
                    cx0
                };
                let mut sampled = [0u8; 7];
                for (row_idx, slot) in sampled.iter_mut().enumerate() {
                    let py = band_y0 + (row_idx as u32) * scale + scale / 2;
                    let mut bits = 0u8;
                    for col_idx in 0..5u32 {
                        let px = cell_x0 + col_idx * scale + scale / 2;
                        if px < x1 && py < y1 && is_fg(px, py) {
                            bits |= 1 << (4 - col_idx);
                        }
                    }
                    *slot = bits;
                }

                if let Some(ch) = match_bitmap_glyph(&sampled) {
                    chars.push(RecognizedChar {
                        ch,
                        rect: Rect::new(
                            cx0 as i32,
                            band_y0 as i32,
                            (cx1 - cx0).max(scale),
                            (band_y1 - band_y0).max(glyph_h),
                        ),
                    });
                    prev_right = Some(cx1);
                }
            }

            if let Some(line) = RecognizedLine::from_chars(chars) {
                lines.push(line);
            }
        }

        Ok(lines)
    }

    fn name(&self) -> &str {
        "bitmap-5x7-local"
    }
}

fn sample_luma(frame: &Frame, x: u32, y: u32) -> u8 {
    match frame.pixel_at(x, y) {
        Some([r, g, b, _]) => {
            ((u16::from(r) * 77 + u16::from(g) * 150 + u16::from(b) * 29) >> 8) as u8
        }
        None => 0,
    }
}

/// Renders crisp monospace 5x7 text lines onto a `Frame` (used by end-to-end verification
/// tests and `doblur doctor` offline benchmarks).
pub fn render_synthetic_terminal_frame(
    width: u32,
    height: u32,
    lines: &[&str],
    scale: u32,
) -> Result<Frame, doblur_core::CoreError> {
    let mut frame = Frame::new_blank(width, height, 1)?;
    let bg = [18, 22, 30, 255];
    let fg = [235, 240, 248, 255];
    for y in 0..height {
        for x in 0..width {
            frame.set_pixel(x, y, bg);
        }
    }

    let scale = scale.max(1);
    let char_step = 6 * scale;
    let line_step = 12 * scale;
    let margin_x = 24u32;
    let margin_y = 24u32;

    for (line_idx, text) in lines.iter().enumerate() {
        let y0 = margin_y + (line_idx as u32) * line_step;
        for (char_idx, ch) in text.chars().enumerate() {
            if let Some(glyph) = bitmap_glyph(ch) {
                let x0 = margin_x + (char_idx as u32) * char_step;
                for (row_idx, &bits) in glyph.iter().enumerate() {
                    for col_idx in 0..5u32 {
                        if (bits >> (4 - col_idx)) & 1 == 1 {
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    frame.set_pixel(
                                        x0 + col_idx * scale + sx,
                                        y0 + (row_idx as u32) * scale + sy,
                                        fg,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(frame)
}

/// Built-in 5x7 bitmap font covering printable ASCII used by both `render_synthetic_terminal_frame`
/// and `BitmapOcrBackend` (distinct lowercase/uppercase/digit/punctuation bitmaps for unambiguous decode).
fn bitmap_glyph(ch: char) -> Option<[u8; 7]> {
    let g = match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0F, 0x10, 0x10, 0x10, 0x0F],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        _ => return None,
    };
    Some(g)
}

const PRINTABLE_CANDIDATES: &str =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789=-_:/.,@+";

fn match_bitmap_glyph(sampled: &[u8; 7]) -> Option<char> {
    let mut best: Option<(char, u32)> = None;
    for ch in PRINTABLE_CANDIDATES.chars() {
        let Some(ref_glyph) = bitmap_glyph(ch) else {
            continue;
        };
        // Check exact alignment and +/- 1-bit horizontal shift for narrow glyphs like `.` and `i`.
        for shift in [-1i8, 0, 1] {
            let mut dist = 0u32;
            for i in 0..7 {
                let shifted = match shift {
                    -1 => (ref_glyph[i] << 1) & 0x1F,
                    1 => ref_glyph[i] >> 1,
                    _ => ref_glyph[i],
                };
                dist += (sampled[i] ^ shifted).count_ones();
            }
            if dist == 0 && shift == 0 {
                return Some(ch);
            }
            let penalty = if shift == 0 { 0 } else { 1 };
            let score = dist + penalty;
            if dist <= 2 {
                match best {
                    Some((_, best_s)) if score < best_s => best = Some((ch, score)),
                    None => best = Some((ch, score)),
                    _ => {}
                }
            }
        }
    }
    best.map(|(c, _)| c)
}
