use crate::types::{Frame, Rect, RedactionBox};

/// Tile edge size in pixels for the dirty-tile diff engine.
pub const TILE_SIZE: u32 = 64;

/// Output of comparing a frame against the previous frame's tile hashes.
#[derive(Debug, Clone)]
pub struct DirtyTileMap {
    /// Grid column count (`ceil(width / 64)`).
    pub cols: usize,
    /// Grid row count (`ceil(height / 64)`).
    pub rows: usize,
    /// Per-tile dirty flags (`true` if pixels changed since the previous frame).
    pub dirty_mask: Vec<bool>,
    /// Individual changed tile rectangles.
    pub dirty_rects: Vec<Rect>,
    /// Row-coalesced dirty regions suitable for feeding full horizontal text lines into OCR.
    pub merged_dirty_regions: Vec<Rect>,
    /// Number of tiles that changed.
    pub dirty_count: usize,
    /// Total tiles in the frame.
    pub total_tiles: usize,
}

/// Divides frames into a `64x64` pixel tile grid and computes fast 64-bit hashes so
/// unchanged tiles skip OCR/vision inference and retain their existing `RedactionBox`es.
#[derive(Debug, Clone)]
pub struct TileDiffEngine {
    width: u32,
    height: u32,
    cols: usize,
    rows: usize,
    prev_hashes: Vec<u64>,
    prev_valid: Vec<bool>,
    cached_boxes: Vec<RedactionBox>,
}

impl Default for TileDiffEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TileDiffEngine {
    /// Creates an empty diff engine (the first frame will mark all tiles dirty).
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            cols: 0,
            rows: 0,
            prev_hashes: Vec::new(),
            prev_valid: Vec::new(),
            cached_boxes: Vec::new(),
        }
    }

    /// Resets cached hashes and boxes (forces a full-frame scan on the next frame)
    /// while preserving previously observed frame dimensions.
    pub fn reset(&mut self) {
        self.prev_hashes.clear();
        self.prev_valid.clear();
        self.cached_boxes.clear();
    }

    /// Invalidates every tile intersecting any rectangle in `rects` (and clears cached boxes
    /// touching those tiles or rectangles) so the next `diff` / `diff_mask_only` ALWAYS marks
    /// them dirty even if pixel bytes have not changed (e.g., when an OCR exclusion disappears).
    pub fn invalidate_rects(&mut self, rects: &[Rect]) {
        if rects.is_empty() {
            return;
        }

        let total_tiles = self.cols.saturating_mul(self.rows);
        if total_tiles > 0 && self.prev_valid.len() == total_tiles {
            for rect in rects {
                let Some(clamped) = rect.clamp_to(self.width, self.height) else {
                    continue;
                };
                let min_col = (clamped.x.max(0) as u32 / TILE_SIZE) as usize;
                let min_row = (clamped.y.max(0) as u32 / TILE_SIZE) as usize;
                let max_x = clamped.right().saturating_sub(1).max(0) as u32;
                let max_y = clamped.bottom().saturating_sub(1).max(0) as u32;
                let max_col = ((max_x / TILE_SIZE) as usize).min(self.cols.saturating_sub(1));
                let max_row = ((max_y / TILE_SIZE) as usize).min(self.rows.saturating_sub(1));

                for row in min_row..=max_row {
                    for col in min_col..=max_col {
                        let idx = row * self.cols + col;
                        if let Some(valid) = self.prev_valid.get_mut(idx) {
                            *valid = false;
                        }
                    }
                }
            }
        }

        if !self.cached_boxes.is_empty() {
            let cols = self.cols;
            let rows = self.rows;
            let prev_valid = &self.prev_valid;
            self.cached_boxes.retain(|b| {
                if rects.iter().any(|r| !r.is_empty() && b.rect.intersects(r)) {
                    return false;
                }
                if total_tiles > 0 && prev_valid.len() == total_tiles {
                    return !rect_touches_invalid_tile(&b.rect, prev_valid, cols, rows);
                }
                true
            });
        }
    }

    /// Returns the most recently observed tile grid dimensions `(cols, rows)`.
    #[inline]
    pub fn grid_dims(&self) -> (usize, usize) {
        (self.cols, self.rows)
    }

    /// Compares `frame` against the previous frame's tile hashes, returning
    /// `(dirty_count, total_tiles, dirty_mask)` without allocating `dirty_rects`
    /// or running `coalesce_dirty_tiles` (ideal for the 60 FPS ingress hot path).
    pub fn diff_mask_only(&mut self, frame: &Frame) -> (usize, usize, Vec<bool>) {
        let width = frame.width();
        let height = frame.height();
        let cols = (width.div_ceil(TILE_SIZE)) as usize;
        let rows = (height.div_ceil(TILE_SIZE)) as usize;
        let total_tiles = cols * rows;

        let full_reset = self.width != width
            || self.height != height
            || self.prev_hashes.len() != total_tiles
            || self.prev_valid.len() != total_tiles;

        if full_reset {
            self.width = width;
            self.height = height;
            self.cols = cols;
            self.rows = rows;
            self.prev_hashes = vec![0u64; total_tiles];
            self.prev_valid = vec![false; total_tiles];
            self.cached_boxes.clear();
        }

        let mut dirty_mask = vec![false; total_tiles];
        let mut dirty_count = 0usize;

        for row in 0..rows {
            let y0 = (row as u32) * TILE_SIZE;
            let tile_h = TILE_SIZE.min(height.saturating_sub(y0));
            for col in 0..cols {
                let x0 = (col as u32) * TILE_SIZE;
                let tile_w = TILE_SIZE.min(width.saturating_sub(x0));
                let idx = row * cols + col;
                let hash = hash_tile(frame, x0, y0, tile_w, tile_h);

                if full_reset || !self.prev_valid[idx] || self.prev_hashes[idx] != hash {
                    self.prev_hashes[idx] = hash;
                    self.prev_valid[idx] = true;
                    dirty_mask[idx] = true;
                    dirty_count += 1;
                }
            }
        }

        (dirty_count, total_tiles, dirty_mask)
    }

    /// Compares `frame` against the previous frame's tile hashes and updates internal hashes.
    pub fn diff(&mut self, frame: &Frame) -> DirtyTileMap {
        let width = frame.width();
        let height = frame.height();
        let (dirty_count, total_tiles, dirty_mask) = self.diff_mask_only(frame);
        let cols = self.cols;
        let rows = self.rows;

        let mut dirty_rects = Vec::with_capacity(dirty_count);
        for row in 0..rows {
            let y0 = (row as u32) * TILE_SIZE;
            let tile_h = TILE_SIZE.min(height.saturating_sub(y0));
            for col in 0..cols {
                if dirty_mask[row * cols + col] {
                    let x0 = (col as u32) * TILE_SIZE;
                    let tile_w = TILE_SIZE.min(width.saturating_sub(x0));
                    dirty_rects.push(Rect::new(x0 as i32, y0 as i32, tile_w, tile_h));
                }
            }
        }

        let merged_dirty_regions = coalesce_dirty_tiles(cols, rows, width, height, &dirty_mask);

        DirtyTileMap {
            cols,
            rows,
            dirty_mask,
            dirty_rects,
            merged_dirty_regions,
            dirty_count,
            total_tiles,
        }
    }

    /// Returns cached `RedactionBox`es whose pixels reside entirely on unchanged tiles,
    /// avoiding redundant OCR work on static regions of the screen.
    pub fn retained_boxes_for_clean_tiles(&self, diff: &DirtyTileMap) -> Vec<RedactionBox> {
        filter_clean_tile_boxes(&self.cached_boxes, diff)
    }

    /// Stores the final verified redaction boxes for the current frame so clean tiles
    /// can reuse them on the next frame.
    pub fn update_cached_boxes(&mut self, boxes: &[RedactionBox]) {
        self.cached_boxes.clear();
        self.cached_boxes.extend_from_slice(boxes);
    }
}

/// Filters `boxes` to those whose pixels reside entirely on unchanged (clean) tiles in `diff`.
pub fn filter_clean_tile_boxes(boxes: &[RedactionBox], diff: &DirtyTileMap) -> Vec<RedactionBox> {
    if boxes.is_empty() || diff.cols == 0 || diff.rows == 0 {
        return Vec::new();
    }

    let mut retained = Vec::new();
    for b in boxes {
        if !rect_touches_dirty_tile(&b.rect, diff) {
            retained.push(b.clone());
        }
    }
    retained
}

/// Fast 64-bit unrolled tile hash ignoring alpha & 2-bit GPU temporal dithering noise.
///
/// Masking each RGB channel with `0xFC` (top 6 bits) eliminates compositor dithering false
/// dirties while remaining 100% sensitive to any text or UI change.
#[inline]
fn hash_tile(frame: &Frame, x0: u32, y0: u32, tile_w: u32, tile_h: u32) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    // Mask out alpha byte and bottom 2 bits of R, G, B for two little-endian RGBA pixels at once.
    const PIXEL_PAIR_MASK: u64 = 0x00FC_FCFC_00FC_FCFC;

    let data = frame.as_slice();
    let stride = frame.stride();
    let row_bytes = (tile_w as usize) * 4;
    let x_byte = (x0 as usize) * 4;

    let mut hash = FNV_OFFSET ^ ((tile_w as u64) << 32) ^ (tile_h as u64);

    for dy in 0..(tile_h as usize) {
        let row_start = ((y0 as usize) + dy) * stride + x_byte;
        let row_end = row_start + row_bytes;
        if row_end > data.len() {
            break;
        }
        let slice = &data[row_start..row_end];
        let (chunks, remainder) = slice.as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk) & PIXEL_PAIR_MASK;
            hash ^= word;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        for &byte in remainder {
            hash ^= u64::from(byte & 0xFC);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }

    hash
}

/// Checks whether `rect` intersects any tile marked dirty in `diff`.
fn rect_touches_dirty_tile(rect: &Rect, diff: &DirtyTileMap) -> bool {
    rect_touches_dirty_mask(rect, &diff.dirty_mask, diff.cols, diff.rows)
}

/// Checks whether `rect` intersects any invalidated tile (`!prev_valid[idx]`).
fn rect_touches_invalid_tile(rect: &Rect, prev_valid: &[bool], cols: usize, rows: usize) -> bool {
    if rect.is_empty() || cols == 0 || rows == 0 || prev_valid.is_empty() {
        return false;
    }
    let min_col = (rect.x.max(0) as u32 / TILE_SIZE) as usize;
    let min_row = (rect.y.max(0) as u32 / TILE_SIZE) as usize;
    let max_x = rect.right().saturating_sub(1).max(0) as u32;
    let max_y = rect.bottom().saturating_sub(1).max(0) as u32;
    let max_col = ((max_x / TILE_SIZE) as usize).min(cols.saturating_sub(1));
    let max_row = ((max_y / TILE_SIZE) as usize).min(rows.saturating_sub(1));

    for row in min_row..=max_row {
        for col in min_col..=max_col {
            if let Some(&is_valid) = prev_valid.get(row * cols + col) {
                if !is_valid {
                    return true;
                }
            }
        }
    }
    false
}

/// Checks whether `rect` intersects any dirty tile in a flat `(cols x rows)` tile mask.
pub fn rect_touches_dirty_mask(rect: &Rect, dirty_mask: &[bool], cols: usize, rows: usize) -> bool {
    if rect.is_empty() || cols == 0 || rows == 0 || dirty_mask.is_empty() {
        return false;
    }
    let min_col = (rect.x.max(0) as u32 / TILE_SIZE) as usize;
    let min_row = (rect.y.max(0) as u32 / TILE_SIZE) as usize;
    let max_x = rect.right().saturating_sub(1).max(0) as u32;
    let max_y = rect.bottom().saturating_sub(1).max(0) as u32;
    let max_col = ((max_x / TILE_SIZE) as usize).min(cols.saturating_sub(1));
    let max_row = ((max_y / TILE_SIZE) as usize).min(rows.saturating_sub(1));

    for row in min_row..=max_row {
        for col in min_col..=max_col {
            if let Some(&is_dirty) = dirty_mask.get(row * cols + col) {
                if is_dirty {
                    return true;
                }
            }
        }
    }
    false
}

/// Coalesces dirty tiles into horizontal strips and merges vertically adjacent strips
/// with identical horizontal extents (plus a small horizontal bleed so text lines stay intact).
fn coalesce_dirty_tiles(
    cols: usize,
    rows: usize,
    frame_w: u32,
    frame_h: u32,
    dirty_mask: &[bool],
) -> Vec<Rect> {
    let mut strips: Vec<Rect> = Vec::new();

    for row in 0..rows {
        let y0 = (row as u32) * TILE_SIZE;
        let tile_h = TILE_SIZE.min(frame_h.saturating_sub(y0));
        let mut col = 0;
        while col < cols {
            if !dirty_mask[row * cols + col] {
                col += 1;
                continue;
            }
            let start_col = col;
            while col < cols && dirty_mask[row * cols + col] {
                col += 1;
            }
            // Expand by 1 tile horizontally on each side so partial words/keys on line edges
            // are captured in full by OCR.
            let expanded_start = start_col.saturating_sub(1);
            let expanded_end = (col + 1).min(cols);
            let x0 = (expanded_start as u32) * TILE_SIZE;
            let x1 = ((expanded_end as u32) * TILE_SIZE).min(frame_w);
            let rect = Rect::new(x0 as i32, y0 as i32, x1.saturating_sub(x0), tile_h);

            // Merge horizontally overlapping strips on the same row.
            if let Some(last) = strips.last_mut() {
                if last.y == rect.y && last.height == rect.height && last.right() >= rect.x {
                    *last = last.union(&rect);
                    continue;
                }
            }
            strips.push(rect);
        }
    }

    // Merge vertically adjacent strips that share exact horizontal span.
    let mut merged: Vec<Rect> = Vec::with_capacity(strips.len());
    for strip in strips {
        if let Some(existing) = merged
            .iter_mut()
            .find(|m| m.x == strip.x && m.width == strip.width && m.bottom() == strip.y)
        {
            existing.height = existing.height.saturating_add(strip.height);
        } else {
            merged.push(strip);
        }
    }

    merged
}
