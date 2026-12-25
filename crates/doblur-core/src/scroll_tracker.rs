//! Sub-millisecond vertical scroll-offset tracker (`< 0.3 ms` at 1080p).
//!
//! Between local OCR keyframes, scrolling in IDEs (VS Code), terminals, or browsers
//! shifts on-screen text vertically. This module computes a lightweight 4-bucket horizontal
//! luminance fingerprint (`[u8; 4]`) per scanline across the central viewport band and
//! estimates integer pixel displacement `dy` via coarse-to-fine 1D SAD matching so active
//! redaction boxes glide smoothly with scrolling text at 60 FPS with zero lag.

use crate::types::{DetectionSource, Frame, Rect, RedactionBox};

/// Maximum vertical scroll displacement tracked per frame in pixels.
const MAX_SCROLL_DY: i32 = 180;
/// Horizontal pixel sampling stride when computing per-row fingerprints.
const X_SAMPLE_STEP: usize = 8;

/// Lightweight 4-bucket 1D row-fingerprint tracker that estimates vertical scroll offsets
/// (`dy`) between consecutive frames in `< 0.3 ms`.
#[derive(Debug, Clone)]
pub struct ScrollTracker {
    width: u32,
    height: u32,
    /// Per-row 4-quadrant luminance fingerprint `[q0, q1, q2, q3]` for the previous frame.
    prev_rows: Vec<[u8; 4]>,
    /// Reusable scratch buffer for the current frame's row fingerprints.
    curr_rows: Vec<[u8; 4]>,
}

impl Default for ScrollTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ScrollTracker {
    /// Creates a new scroll tracker (returns `0` on the first frame).
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            prev_rows: Vec::new(),
            curr_rows: Vec::new(),
        }
    }

    /// Resets stored row fingerprints (e.g., on an abrupt full-screen scene cut).
    pub fn reset(&mut self) {
        self.width = 0;
        self.height = 0;
        self.prev_rows.clear();
        self.curr_rows.clear();
    }

    /// Estimates the vertical pixel displacement `dy` from the previous frame to `frame`.
    ///
    /// Sign convention:
    /// - `dy < 0`: on-screen content moved **up** (user scrolled down); `curr[y + dy] ≈ prev[y]`.
    /// - `dy > 0`: on-screen content moved **down** (user scrolled up); `curr[y + dy] ≈ prev[y]`.
    /// - `dy == 0`: static frame, non-scroll animation, or insufficient match confidence.
    pub fn estimate_scroll_dy(&mut self, frame: &Frame) -> i32 {
        let w = frame.width();
        let h = frame.height();
        if w < 64 || h < 64 {
            self.reset();
            return 0;
        }

        compute_row_fingerprints(frame, &mut self.curr_rows);

        if self.width != w || self.height != h || self.prev_rows.len() != self.curr_rows.len() {
            self.width = w;
            self.height = h;
            self.prev_rows.clear();
            self.prev_rows.extend_from_slice(&self.curr_rows);
            return 0;
        }

        let dy = match_vertical_shift(&self.prev_rows, &self.curr_rows);
        std::mem::swap(&mut self.prev_rows, &mut self.curr_rows);
        dy
    }
}

/// Computes a 4-bucket horizontal luminance fingerprint `[q0, q1, q2, q3]` for each scanline
/// across the central `15%..85%` horizontal band (ignoring fixed sidebars and scrollbars).
///
/// Using 4 horizontal buckets cleanly distinguishes code lines even when scrolling by exact
/// multiples of the editor's line height (where text aligns on top of different text).
fn compute_row_fingerprints(frame: &Frame, out: &mut Vec<[u8; 4]>) {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let stride = frame.stride();
    let data = frame.as_slice();

    out.clear();
    out.resize(h, [0u8; 4]);

    let x_start = (w * 15) / 100;
    let x_end = ((w * 85) / 100).max(x_start + X_SAMPLE_STEP * 4);
    let band_w = (x_end - x_start).max(4);
    let q_width = (band_w / 4).max(1);

    for (y, slot) in out.iter_mut().enumerate() {
        let row_base = y * stride;
        if row_base + w * 4 > data.len() {
            break;
        }
        let mut sums = [0u32; 4];
        let mut counts = [0u32; 4];

        let mut x = x_start;
        while x < x_end {
            let bucket = ((x - x_start) / q_width).min(3);
            let idx = row_base + x * 4;
            // Fast integer luminance approximation: (R + 2*G + B) >> 2
            let luma =
                (u32::from(data[idx]) + (u32::from(data[idx + 1]) << 1) + u32::from(data[idx + 2]))
                    >> 2;
            sums[bucket] += luma;
            counts[bucket] += 1;
            x += X_SAMPLE_STEP;
        }

        for b in 0..4 {
            slot[b] = sums[b].checked_div(counts[b]).unwrap_or(0) as u8;
        }
    }
}

/// Coarse-to-fine 1D SAD shift estimator over the central `12%..88%` vertical viewport band
/// (ignoring fixed top titlebars / browser tabs and bottom taskbars / status bars).
fn match_vertical_shift(prev: &[[u8; 4]], curr: &[[u8; 4]]) -> i32 {
    let h = prev.len() as i32;
    let margin_y = (h * 12) / 100;
    let y_min = margin_y;
    let y_max = h - margin_y;
    let band_h = y_max - y_min;
    if band_h < 32 {
        return 0;
    }

    let max_shift = MAX_SCROLL_DY.min(band_h / 2);
    let Some((sad_zero, count_zero)) = shift_sad(prev, curr, y_min, y_max, 0, 2) else {
        return 0;
    };

    // Completely static frame: skip search in microseconds.
    if sad_zero == 0 {
        return 0;
    }

    // Anti-false-positive guard for localized edits / secret pastes / solid backgrounds:
    // 1. A real scroll shifts text across a large vertical span (>= 20% of viewport rows change).
    // 2. Both `prev` and `curr` must have genuine vertical texture (row-to-row variation), so
    //    pasting a small box onto a blank/solid terminal can never achieve SAD=0 by shifting
    //    uniform background rows over the pasted region.
    let mut changed_rows = 0u64;
    let mut prev_variation = 0u64;
    let mut curr_variation = 0u64;
    for y in (y_min as usize)..(y_max as usize) {
        if prev[y] != curr[y] {
            changed_rows += 1;
        }
        if y > y_min as usize {
            let p0 = prev[y - 1];
            let p1 = prev[y];
            prev_variation += u64::from(p0[0].abs_diff(p1[0]))
                + u64::from(p0[1].abs_diff(p1[1]))
                + u64::from(p0[2].abs_diff(p1[2]))
                + u64::from(p0[3].abs_diff(p1[3]));
            let c0 = curr[y - 1];
            let c1 = curr[y];
            curr_variation += u64::from(c0[0].abs_diff(c1[0]))
                + u64::from(c0[1].abs_diff(c1[1]))
                + u64::from(c0[2].abs_diff(c1[2]))
                + u64::from(c0[3].abs_diff(c1[3]));
        }
    }
    let band_rows = band_h as u64;
    if changed_rows * 5 < band_rows
        || prev_variation < band_rows * 2
        || curr_variation < band_rows * 2
    {
        return 0;
    }

    // Coarse pass: test every integer `dy` (sampling every 4th row) so narrow 1-2px
    // text baselines are NEVER skipped, then refine around the winner at full row resolution.
    let mut best_dy = 0i32;
    let mut best_norm = (sad_zero * 1024) / count_zero.max(1);

    for dy in -max_shift..=max_shift {
        if dy == 0 {
            continue;
        }
        if let Some((sad, cnt)) = shift_sad(prev, curr, y_min, y_max, dy, 4) {
            let norm = (sad * 1024) / cnt.max(1);
            if norm < best_norm {
                best_norm = norm;
                best_dy = dy;
            }
        }
    }

    if best_dy == 0 {
        return 0;
    }

    // Fine verification around the winning offset (+/- 2 px, checking every row).
    let fine_lo = (best_dy - 2).max(-max_shift);
    let fine_hi = (best_dy + 2).min(max_shift);
    let Some((zero_full_sad, zero_full_cnt)) = shift_sad(prev, curr, y_min, y_max, 0, 1) else {
        return 0;
    };
    let zero_full_norm = (zero_full_sad * 1024) / zero_full_cnt.max(1);

    let mut final_dy = 0i32;
    let mut final_norm = zero_full_norm;

    for cand in fine_lo..=fine_hi {
        if cand == 0 {
            continue;
        }
        if let Some((sad, cnt)) = shift_sad(prev, curr, y_min, y_max, cand, 1) {
            let norm = (sad * 1024) / cnt.max(1);
            if norm < final_norm {
                final_norm = norm;
                final_dy = cand;
            }
        }
    }

    // Strict anti-false-positive gate:
    // 1. Shifted rows must match at least 45% better than unshifted (`dy = 0`).
    // 2. Average 4-bucket row error must be small (rejects random video/game motion or Alt+Tab cuts).
    // 3. Ignore sub-2px jitter.
    let avg_row_err = final_norm / 1024;
    if final_dy.abs() >= 2 && final_norm * 100 < zero_full_norm * 55 && avg_row_err <= 16 {
        final_dy
    } else {
        0
    }
}

#[inline]
fn shift_sad(
    prev: &[[u8; 4]],
    curr: &[[u8; 4]],
    y_min: i32,
    y_max: i32,
    dy: i32,
    step: usize,
) -> Option<(u64, u64)> {
    let start_y = y_min.max(y_min - dy);
    let end_y = y_max.min(y_max - dy);
    if end_y - start_y < 24 {
        return None;
    }

    let mut sad = 0u64;
    let mut cnt = 0u64;
    let mut y = start_y;
    while y < end_y {
        let p = prev[y as usize];
        let c = curr[(y + dy) as usize];
        sad += u64::from(p[0].abs_diff(c[0]))
            + u64::from(p[1].abs_diff(c[1]))
            + u64::from(p[2].abs_diff(c[2]))
            + u64::from(p[3].abs_diff(c[3]));
        cnt += 1;
        y += step as i32;
    }

    (cnt > 0).then_some((sad, cnt))
}

/// Translates OCR / Vision-PII redaction boxes vertically by `delta_y` pixels (clamped to
/// `(frame_w, frame_h)`), dropping boxes that have scrolled completely off-screen.
///
/// Static screen regions and OS window blackout boxes are left unchanged.
pub fn shift_boxes_vertically(
    boxes: &[RedactionBox],
    delta_y: i32,
    frame_w: u32,
    frame_h: u32,
) -> Vec<RedactionBox> {
    shift_boxes_vertically_if(boxes, delta_y, frame_w, frame_h, |_| true)
}

/// Translates OCR / Vision-PII redaction boxes vertically by `delta_y` pixels ONLY for boxes
/// where `should_shift(&b.rect)` returns `true` (preserving stationary split-pane masks).
///
/// Static screen regions and OS window blackout boxes are always left unchanged.
pub fn shift_boxes_vertically_if<F>(
    boxes: &[RedactionBox],
    delta_y: i32,
    frame_w: u32,
    frame_h: u32,
    should_shift: F,
) -> Vec<RedactionBox>
where
    F: Fn(&Rect) -> bool,
{
    if delta_y == 0 {
        return boxes.to_vec();
    }

    let mut shifted = Vec::with_capacity(boxes.len());
    for b in boxes {
        match b.source {
            DetectionSource::PatternOcr
            | DetectionSource::VisionPii
            | DetectionSource::StickyCarry => {
                if !should_shift(&b.rect) {
                    shifted.push(b.clone());
                    continue;
                }
                let moved = Rect::new(
                    b.rect.x,
                    b.rect.y.saturating_add(delta_y),
                    b.rect.width,
                    b.rect.height,
                );
                if let Some(clamped) = moved.clamp_to(frame_w, frame_h) {
                    shifted.push(RedactionBox::new(
                        clamped,
                        b.category,
                        b.confidence,
                        b.source,
                    ));
                }
            }
            DetectionSource::WindowInspector | DetectionSource::StaticRegion => {
                shifted.push(b.clone());
            }
        }
    }
    shifted
}
