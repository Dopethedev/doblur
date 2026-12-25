use std::time::{Duration, Instant};

use crate::types::{DetectionSource, Rect, RedactionBox};

/// Expands every box by `(pad_x, pad_y)`, clamps to frame bounds, and transitively
/// merges overlapping or nearly-touching boxes to prevent edge-pixel leaks.
pub fn merge_and_pad_boxes(
    boxes: &[RedactionBox],
    pad_x: u32,
    pad_y: u32,
    frame_w: u32,
    frame_h: u32,
) -> Vec<RedactionBox> {
    let mut padded: Vec<RedactionBox> = boxes
        .iter()
        .filter_map(|b| {
            let rect = b.rect.expand(pad_x, pad_y, frame_w, frame_h)?;
            Some(RedactionBox::new(rect, b.category, b.confidence, b.source))
        })
        .collect();

    if padded.len() <= 1 {
        return padded;
    }

    // Iterative fixed-point union merge (gap of 2px avoids hairline leaks between adjacent tokens).
    const MERGE_GAP_PX: i32 = 2;
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < padded.len() {
            let mut j = i + 1;
            while j < padded.len() {
                if padded[i]
                    .rect
                    .intersects_with_gap(&padded[j].rect, MERGE_GAP_PX)
                {
                    let other = padded.swap_remove(j);
                    padded[i].rect = padded[i].rect.union(&other.rect);
                    if other.confidence > padded[i].confidence {
                        padded[i].confidence = other.confidence;
                        padded[i].category = other.category;
                    }
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }

    // Deterministic top-to-bottom, left-to-right ordering.
    padded.sort_by_key(|b| (b.rect.y, b.rect.x));
    padded
}

#[derive(Debug, Clone)]
struct TrackedBox {
    redaction: RedactionBox,
    last_seen: Instant,
}

/// Applies sticky-TTL smoothing so redaction boxes do not flicker during scrolling or
/// brief single-frame OCR drops.
#[derive(Debug, Clone)]
pub struct StickyBoxTracker {
    ttl: Duration,
    active: Vec<TrackedBox>,
}

impl StickyBoxTracker {
    /// Creates a sticky tracker with the given grace period (recommended: 150–250 ms).
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            active: Vec::new(),
        }
    }

    /// Clears all tracked sticky boxes.
    pub fn clear(&mut self) {
        self.active.clear();
    }

    /// Translates currently tracked OCR / Vision-PII sticky boxes vertically by `delta_y`
    /// pixels so carried masks glide smoothly with scrolling text instead of leaving trails.
    pub fn shift_ocr_boxes(&mut self, delta_y: i32, frame_w: u32, frame_h: u32) {
        self.shift_ocr_boxes_if(delta_y, frame_w, frame_h, |_| true);
    }

    /// Translates tracked OCR / Vision-PII sticky boxes vertically by `delta_y` pixels ONLY
    /// when `should_shift(&rect)` returns `true` (keeping stationary split-pane masks pinned).
    pub fn shift_ocr_boxes_if<F>(
        &mut self,
        delta_y: i32,
        frame_w: u32,
        frame_h: u32,
        should_shift: F,
    ) where
        F: Fn(&Rect) -> bool,
    {
        if delta_y == 0 {
            return;
        }
        self.active
            .retain_mut(|entry| match entry.redaction.source {
                DetectionSource::PatternOcr
                | DetectionSource::VisionPii
                | DetectionSource::StickyCarry => {
                    if !should_shift(&entry.redaction.rect) {
                        return true;
                    }
                    let moved = Rect::new(
                        entry.redaction.rect.x,
                        entry.redaction.rect.y.saturating_add(delta_y),
                        entry.redaction.rect.width,
                        entry.redaction.rect.height,
                    );
                    if let Some(clamped) = moved.clamp_to(frame_w, frame_h) {
                        entry.redaction.rect = clamped;
                        true
                    } else {
                        false
                    }
                }
                DetectionSource::WindowInspector | DetectionSource::StaticRegion => true,
            });
    }

    /// Updates tracked boxes with detections from the current frame at timestamp `now`
    /// and returns the merged active box set (including sticky-carried boxes).
    pub fn update(
        &mut self,
        fresh_boxes: &[RedactionBox],
        now: Instant,
        pad_x: u32,
        pad_y: u32,
        frame_w: u32,
        frame_h: u32,
    ) -> Vec<RedactionBox> {
        // Expire boxes older than TTL.
        self.active
            .retain(|entry| now.saturating_duration_since(entry.last_seen) <= self.ttl);

        // Refresh matching *existing* boxes at most once each; newly pushed boxes from the
        // current frame are collected separately so subsequent fresh boxes can never overwrite them.
        let existing_len = self.active.len();
        let mut matched_existing = vec![false; existing_len];
        let mut new_entries = Vec::new();

        for fresh in fresh_boxes {
            let matched_idx = (0..existing_len).find(|&idx| {
                !matched_existing[idx]
                    && boxes_closely_match(&self.active[idx].redaction.rect, &fresh.rect)
            });
            if let Some(idx) = matched_idx {
                matched_existing[idx] = true;
                self.active[idx].redaction = fresh.clone();
                self.active[idx].last_seen = now;
            } else {
                new_entries.push(TrackedBox {
                    redaction: fresh.clone(),
                    last_seen: now,
                });
            }
        }
        self.active.extend(new_entries);

        // Build output list: fresh boxes keep their source; carried boxes are tagged `StickyCarry`.
        let combined: Vec<RedactionBox> = self
            .active
            .iter()
            .map(|entry| {
                let mut b = entry.redaction.clone();
                if entry.last_seen < now {
                    b.source = DetectionSource::StickyCarry;
                }
                b
            })
            .collect();

        merge_and_pad_boxes(&combined, pad_x, pad_y, frame_w, frame_h)
    }
}

fn boxes_closely_match(a: &Rect, b: &Rect) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    // Require horizontal overlap or tight proximity (<= 8px).
    let horiz_close = a.x.saturating_sub(8) < b.right() && a.right().saturating_add(8) > b.x;
    if !horiz_close {
        return false;
    }
    // Require actual vertical overlap so adjacent text lines (e.g., 14px tall with a 6px gap)
    // never collide and overwrite each other.
    let vert_overlap = a.y < b.bottom() && a.bottom() > b.y;
    if !vert_overlap {
        return false;
    }
    // Guard against matching a tiny OCR line against a large window/block region.
    let min_h = i64::from(a.height.min(b.height));
    let max_h = i64::from(a.height.max(b.height));
    if max_h > min_h.saturating_mul(3) {
        return false;
    }
    // Require center-Y difference <= min(h1, h2) / 2 (doubled for exact integer arithmetic).
    let center_a_2x = i64::from(a.y) * 2 + i64::from(a.height);
    let center_b_2x = i64::from(b.y) * 2 + i64::from(b.height);
    (center_a_2x - center_b_2x).abs() <= min_h
}
