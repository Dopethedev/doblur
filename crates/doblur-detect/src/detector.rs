use std::fmt::Write as _;
use std::sync::{Arc, RwLock, RwLockReadGuard};

use doblur_core::{
    CoreError, DetectionCategory, DetectionSource, Frame, FrameDetector, Rect, RedactionBox,
    VisibleWindow,
};

use crate::error::DetectError;
use crate::ocr::{OcrBackend, RecognizedLine};
use crate::patterns::{
    has_mixed_char_classes, is_nontrivial_table_value, is_pem_base64_line, is_seed_word_list_line,
    is_short_pem_tail_line, is_wrapped_secret_continuation, SecretClassifier, SecretRuleConfig,
    TextSpanMatch,
};
use crate::vision::VisionPiiDetector;

/// Stacked 100% local multi-layer detector implementing `doblur_core::FrameDetector`:
/// - Layer 1: Compiled pattern + `.env` context + Shannon entropy + Luhn + custom blocklist
/// - Layer 2: Pure-Rust local OCR (`ocrs` or `BitmapOcrBackend`) scoped strictly to dirty regions
/// - Layer 3: Optional local ONNX pixel-space Vision PII (`--features onnx-pii`)
pub struct LayeredDetector {
    classifier: Arc<RwLock<SecretClassifier>>,
    ocr: Option<Arc<dyn OcrBackend>>,
    vision: Option<Arc<VisionPiiDetector>>,
}

impl std::fmt::Debug for LayeredDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayeredDetector")
            .field("ocr", &self.ocr.as_ref().map(|o| o.name()))
            .field("has_vision", &self.vision.is_some())
            .finish()
    }
}

impl LayeredDetector {
    /// Creates a layered detector with Layer 1 classifier and optional Layer 2 OCR / Layer 3 Vision.
    pub fn new(
        classifier: SecretClassifier,
        ocr: Option<Arc<dyn OcrBackend>>,
        vision: Option<Arc<VisionPiiDetector>>,
    ) -> Self {
        Self {
            classifier: Arc::new(RwLock::new(classifier)),
            ocr,
            vision,
        }
    }

    /// Returns a handle to the live hot-swappable Layer 1 secret classifier lock.
    pub fn classifier(&self) -> Arc<RwLock<SecretClassifier>> {
        Arc::clone(&self.classifier)
    }

    fn read_classifier(&self) -> RwLockReadGuard<'_, SecretClassifier> {
        match self.classifier.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Hot-swaps the active Layer 1 detection rules at runtime.
    ///
    /// Compiles the new [`SecretClassifier`] outside the write lock and swaps it in `< 1 µs`.
    pub fn update_rules(&self, config: SecretRuleConfig) -> Result<(), DetectError> {
        let compiled = SecretClassifier::new(config)?;
        match self.classifier.write() {
            Ok(mut guard) => *guard = compiled,
            Err(poisoned) => *poisoned.into_inner() = compiled,
        }
        Ok(())
    }

    /// Scans `text` line-by-line with the live classifier, replacing every matched secret span
    /// with `[REDACTED:<Category>]` and returning `(redacted_text, matched_categories)`.
    ///
    /// Never returns or logs raw matched secret substrings.
    pub fn scan_text_redacted(&self, text: &str) -> (String, Vec<DetectionCategory>) {
        if text.is_empty() {
            return (String::new(), Vec::new());
        }
        let classifier = self.read_classifier();
        let mut out = String::with_capacity(text.len());
        let mut categories = Vec::new();
        let mut pos = 0usize;

        while pos < text.len() {
            let line_end = text[pos..].find('\n').map_or(text.len(), |i| pos + i);
            let line_slice = &text[pos..line_end];
            let (content, cr) = match line_slice.strip_suffix('\r') {
                Some(stripped) => (stripped, "\r"),
                None => (line_slice, ""),
            };

            let spans = classifier.scan_line(content);
            let mut cursor = 0usize;
            for span in spans {
                if span.start_byte < cursor
                    || span.end_byte > content.len()
                    || span.start_byte >= span.end_byte
                    || !content.is_char_boundary(span.start_byte)
                    || !content.is_char_boundary(span.end_byte)
                {
                    continue;
                }
                out.push_str(&content[cursor..span.start_byte]);
                let _ = write!(out, "[REDACTED:{:?}]", span.category);
                categories.push(span.category);
                cursor = span.end_byte;
            }
            out.push_str(&content[cursor..]);
            out.push_str(cr);

            if line_end < text.len() {
                out.push('\n');
                pos = line_end + 1;
            } else {
                break;
            }
        }

        (out, categories)
    }

    /// Returns whether a local OCR backend is active.
    pub fn has_ocr(&self) -> bool {
        self.ocr.is_some()
    }

    /// Runs multi-layer detection on `dirty_regions`, skipping any dirty tile or clustered scan
    /// band that is completely covered by a rect in `excluded_rects` (such as already-blacked-out
    /// sensitive apps like 1Password or pinned mask zones) so they are never fed into neural OCR.
    pub fn detect_with_exclusions_impl(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        _windows: &[VisibleWindow],
        excluded_rects: &[Rect],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        let mut results = Vec::new();
        let fw = frame.width();
        let fh = frame.height();

        let filtered_dirty: Vec<Rect> = if excluded_rects.is_empty() {
            dirty_regions.to_vec()
        } else {
            dirty_regions
                .iter()
                .copied()
                .filter(|r| !is_rect_fully_covered(r, excluded_rects))
                .collect()
        };

        // Cluster nearby dirty regions tightly so two small animations in opposite corners of
        // the screen NEVER collapse into a full 1080p bounding box!
        let scan_regions: Vec<Rect> = cluster_dirty_regions(&filtered_dirty, fw, fh)
            .into_iter()
            .filter(|band| !is_rect_fully_covered(band, excluded_rects))
            .collect();

        if scan_regions.is_empty() {
            return Ok(results);
        }

        // Layer 2 (OCR) -> Layer 1 (Pattern/Entropy/Luhn/Custom + multi-line context pass)
        if let Some(ref ocr) = self.ocr {
            let mut all_lines: Vec<RecognizedLine> = Vec::new();
            for &region in &scan_regions {
                let lines =
                    ocr.recognize_region(frame, region)
                        .map_err(|e| CoreError::DetectorFailed {
                            message: e.to_string(),
                        })?;
                all_lines.extend(lines);
            }
            self.scan_recognized_lines(&all_lines, &mut results);
        }

        // Layer 3 (Optional ONNX Vision PII)
        if let Some(ref vision) = self.vision {
            let visual_boxes = vision.detect_regions(frame, &scan_regions).map_err(|e| {
                CoreError::DetectorFailed {
                    message: e.to_string(),
                }
            })?;
            results.extend(visual_boxes);
        }

        Ok(results)
    }
}

fn is_rect_fully_covered(inner: &Rect, excluded_rects: &[Rect]) -> bool {
    excluded_rects.iter().any(|outer| {
        outer.width > 0
            && outer.height > 0
            && outer.x <= inner.x
            && outer.y <= inner.y
            && outer.right() >= inner.right()
            && outer.bottom() >= inner.bottom()
    })
}

impl FrameDetector for LayeredDetector {
    fn detect(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        windows: &[VisibleWindow],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        self.detect_with_exclusions_impl(frame, dirty_regions, windows, &[])
    }

    fn detect_with_exclusions(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        windows: &[VisibleWindow],
        excluded_rects: &[Rect],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        self.detect_with_exclusions_impl(frame, dirty_regions, windows, excluded_rects)
    }

    fn name(&self) -> &str {
        match &self.ocr {
            Some(ocr) => ocr.name(),
            None => "pattern-only-no-ocr",
        }
    }
}

impl LayeredDetector {
    /// Scans extracted OCR lines in reading order, applying single-line Layer 1 classification
    /// plus multi-line passes for PEM private key bodies, wrapped secret continuations,
    /// multi-line seed/recovery phrases, and two-column key-value table rows.
    pub(crate) fn scan_recognized_lines(
        &self,
        lines: &[RecognizedLine],
        results: &mut Vec<RedactionBox>,
    ) {
        if lines.is_empty() {
            return;
        }

        let classifier = self.read_classifier();

        let rows = group_lines_into_reading_rows(lines);
        let ordered: Vec<usize> = rows.iter().flatten().copied().collect();
        let mut ord_row_pos: Vec<(usize, usize)> = Vec::with_capacity(ordered.len());
        for (row_idx, row) in rows.iter().enumerate() {
            for col_idx in 0..row.len() {
                ord_row_pos.push((row_idx, col_idx));
            }
        }

        // Pass 1: Single-line Layer 1 classification per OCR line, with same-row right-edge
        // fragment extension so long URLs/webhooks/JWTs split across OCR boxes never leak tails.
        let mut line_spans: Vec<Vec<TextSpanMatch>> = Vec::with_capacity(ordered.len());
        let mut line_full_redacted = vec![false; ordered.len()];
        let mut trigger_value_x: Vec<Option<(DetectionCategory, i32)>> = vec![None; ordered.len()];
        let mut line_effective_right: Vec<i32> = ordered
            .iter()
            .map(|&li| lines[li].line_rect.right())
            .collect();

        for (ord_idx, &line_idx) in ordered.iter().enumerate() {
            let line = &lines[line_idx];
            let (row_idx, col_idx) = ord_row_pos[ord_idx];
            // `line.text()` is backed by `Zeroizing<String>` and wiped on drop.
            let spans = classifier.scan_line(line.text());
            for span in &spans {
                if let Some(mut rect) =
                    line.span_to_rect(span.start_byte, span.end_byte, span.redact_to_line_end)
                {
                    if span.redact_to_line_end {
                        rect = extend_rect_across_same_row_fragments(
                            rect,
                            lines,
                            &rows[row_idx][col_idx + 1..],
                        );
                        line_effective_right[ord_idx] =
                            line_effective_right[ord_idx].max(rect.right());
                    }
                    if span.redact_to_line_end
                        && matches!(
                            span.category,
                            DetectionCategory::ApiKey
                                | DetectionCategory::Jwt
                                | DetectionCategory::EnvSecret
                                | DetectionCategory::DbUrl
                        )
                    {
                        trigger_value_x[ord_idx] = Some((span.category, rect.x));
                    }
                    results.push(RedactionBox::new(
                        rect,
                        span.category,
                        span.confidence,
                        DetectionSource::PatternOcr,
                    ));
                }
            }
            line_spans.push(spans);
        }

        // Pass 2: Table / two-column key-value rows (same horizontal row, label on left, value on right).
        for row in &rows {
            if row.len() < 2 {
                continue;
            }
            for pair in row.windows(2) {
                let left_line = &lines[pair[0]];
                let right_line = &lines[pair[1]];
                if !classifier.is_table_secret_label(left_line.text()) {
                    continue;
                }
                if right_line.line_rect.x < left_line.line_rect.right().saturating_sub(4) {
                    continue;
                }
                if is_nontrivial_table_value(right_line.text()) {
                    results.push(RedactionBox::new(
                        right_line.line_rect,
                        DetectionCategory::EnvSecret,
                        0.93,
                        DetectionSource::PatternOcr,
                    ));
                }
            }
        }

        // Pass 3: Multi-line PEM private key bodies, wrapped continuations, and multi-line seed phrases.
        // Tracks horizontal column anchors so IDE sidebars, line-number gutters, and split panes
        // never prematurely cancel an active multi-line secret block.
        let mut in_pem_body = false;
        let mut pem_prev_rect: Option<Rect> = None;
        let mut pem_anchor_x: i32 = 0;
        let mut pem_max_right: i32 = 0;

        let mut cont_category: Option<DetectionCategory> = None;
        let mut cont_prev_rect: Option<Rect> = None;
        let mut cont_anchor_x: (i32, i32) = (0, 0);
        let mut cont_max_right: i32 = 0;
        let mut cont_remaining: usize = 0;

        let mut seed_remaining: usize = 0;
        let mut seed_prev_rect: Option<Rect> = None;
        let mut seed_anchor_x: i32 = 0;
        let mut seed_max_right: i32 = 0;

        for (ord_idx, &line_idx) in ordered.iter().enumerate() {
            let line = &lines[line_idx];
            let text = line.text();
            let rect = line.line_rect;
            let (row_idx, col_idx) = ord_row_pos[ord_idx];

            // 3a. PEM private key body masking
            if classifier.is_pem_begin_line(text) {
                if !line_full_redacted[ord_idx] {
                    results.push(RedactionBox::new(
                        rect,
                        DetectionCategory::PrivateKey,
                        1.0,
                        DetectionSource::PatternOcr,
                    ));
                    line_full_redacted[ord_idx] = true;
                }
                let anchor_x = line_spans[ord_idx]
                    .iter()
                    .find(|s| s.category == DetectionCategory::PrivateKey)
                    .and_then(|s| line.span_to_rect(s.start_byte, s.end_byte, false))
                    .map_or_else(|| content_start_x(line), |r| r.x);
                in_pem_body = true;
                pem_prev_rect = Some(rect);
                pem_anchor_x = anchor_x;
                pem_max_right = line_effective_right[ord_idx];
                cont_remaining = 0;
                seed_remaining = 0;
                continue;
            }

            if in_pem_body {
                if let Some(prev) = pem_prev_rect {
                    if !is_unrelated_column(&rect, text, pem_anchor_x, pem_max_right) {
                        let ref_h = (prev.height.max(rect.height) as i32).max(10);
                        let v_gap = rect.y - prev.bottom();
                        let gap_ok = v_gap <= ref_h.saturating_mul(4);
                        if !gap_ok {
                            in_pem_body = false;
                            pem_prev_rect = None;
                        } else if classifier.is_pem_end_line(text) {
                            results.push(RedactionBox::new(
                                rect,
                                DetectionCategory::PrivateKey,
                                1.0,
                                DetectionSource::PatternOcr,
                            ));
                            line_full_redacted[ord_idx] = true;
                            in_pem_body = false;
                            pem_prev_rect = None;
                            continue;
                        } else {
                            let next_is_pem_end = ordered[ord_idx + 1..]
                                .iter()
                                .find(|&&ni| {
                                    let nl = &lines[ni];
                                    !is_unrelated_column(
                                        &nl.line_rect,
                                        nl.text(),
                                        pem_anchor_x,
                                        pem_max_right,
                                    )
                                })
                                .is_some_and(|&ni| classifier.is_pem_end_line(lines[ni].text()));
                            if is_pem_base64_line(text)
                                || (next_is_pem_end && is_short_pem_tail_line(text))
                            {
                                let ext_rect = extend_rect_across_same_row_fragments(
                                    rect,
                                    lines,
                                    &rows[row_idx][col_idx + 1..],
                                );
                                results.push(RedactionBox::new(
                                    ext_rect,
                                    DetectionCategory::PrivateKey,
                                    0.98,
                                    DetectionSource::PatternOcr,
                                ));
                                line_full_redacted[ord_idx] = true;
                                pem_prev_rect = Some(ext_rect);
                                pem_max_right = pem_max_right.max(ext_rect.right());
                                continue;
                            } else if !same_horizontal_row(&prev, &rect) {
                                in_pem_body = false;
                                pem_prev_rect = None;
                            }
                        }
                    }
                }
            }

            // 3b. Multi-line seed / recovery phrase body masking
            if seed_remaining > 0 {
                if let Some(prev) = seed_prev_rect {
                    if !is_unrelated_column(&rect, text, seed_anchor_x, seed_max_right)
                        && !same_horizontal_row(&prev, &rect)
                    {
                        let ref_h = (prev.height.max(rect.height) as i32).max(10);
                        let v_gap = rect.y - prev.bottom();
                        let gap_ok = v_gap >= -(ref_h / 2) && v_gap <= ref_h.saturating_mul(4);
                        if gap_ok && is_seed_word_list_line(text) {
                            let ext_rect = extend_rect_across_same_row_fragments(
                                rect,
                                lines,
                                &rows[row_idx][col_idx + 1..],
                            );
                            results.push(RedactionBox::new(
                                ext_rect,
                                DetectionCategory::CryptoWallet,
                                0.96,
                                DetectionSource::PatternOcr,
                            ));
                            line_full_redacted[ord_idx] = true;
                            seed_prev_rect = Some(ext_rect);
                            seed_max_right = seed_max_right.max(ext_rect.right());
                            seed_remaining -= 1;
                            continue;
                        } else {
                            seed_remaining = 0;
                            seed_prev_rect = None;
                        }
                    }
                }
            }

            if classifier.is_seed_header_line(text) {
                seed_remaining = 4;
                seed_prev_rect = Some(rect);
                seed_anchor_x = content_start_x(line);
                seed_max_right = line_effective_right[ord_idx];
                cont_remaining = 0;
                continue;
            }

            // 3c. Wrapped secret continuation (ApiKey, Jwt, EnvSecret, DbUrl with redact_to_line_end)
            if cont_remaining > 0 {
                if let Some(prev) = cont_prev_rect {
                    if !is_unrelated_column(&rect, text, cont_anchor_x.0, cont_max_right) {
                        if same_horizontal_row(&prev, &rect) {
                            // Same-row fragment already covered or trailing; do not cancel wrapped continuation.
                            cont_max_right = cont_max_right.max(rect.right());
                        } else if line_spans[ord_idx].is_empty() {
                            let ref_h = (prev.height.max(rect.height) as i32).max(10);
                            let v_gap = rect.y - prev.bottom();
                            let margin_tol = (ref_h.saturating_mul(3)).max(48);
                            let line_content_x = content_start_x(line);
                            let margin_ok = (line_content_x - cont_anchor_x.0).abs() <= margin_tol
                                || (line_content_x - cont_anchor_x.1).abs() <= margin_tol
                                || (rect.x - cont_anchor_x.0).abs() <= margin_tol
                                || (rect.x - cont_anchor_x.1).abs() <= margin_tol;
                            let geom_ok = v_gap >= -(ref_h / 2)
                                && v_gap <= ref_h.saturating_mul(4)
                                && margin_ok;
                            if geom_ok && is_wrapped_secret_continuation(text) {
                                if let Some(cat) = cont_category {
                                    let content_rect = content_rect_without_gutter(line);
                                    let ext_rect = extend_rect_across_same_row_fragments(
                                        content_rect,
                                        lines,
                                        &rows[row_idx][col_idx + 1..],
                                    );
                                    results.push(RedactionBox::new(
                                        ext_rect,
                                        cat,
                                        0.92,
                                        DetectionSource::PatternOcr,
                                    ));
                                    line_full_redacted[ord_idx] = true;
                                    cont_prev_rect = Some(ext_rect);
                                    cont_max_right = cont_max_right.max(ext_rect.right());
                                    cont_remaining -= 1;
                                    continue;
                                }
                            } else {
                                cont_remaining = 0;
                                cont_category = None;
                                cont_prev_rect = None;
                            }
                        } else {
                            cont_remaining = 0;
                            cont_category = None;
                            cont_prev_rect = None;
                        }
                    }
                }
            }

            if let Some((cat, val_x)) = trigger_value_x[ord_idx] {
                cont_category = Some(cat);
                cont_prev_rect = Some(rect);
                cont_anchor_x = (content_start_x(line), val_x);
                cont_max_right = line_effective_right[ord_idx];
                cont_remaining = 4;
            }
        }
    }
}

/// Returns the bounding rect of `line` excluding any fused leading line-number gutter
/// (e.g. `"10 4lM3nO2p..."` -> rect covering `"4lM3nO2p..."`).
fn content_rect_without_gutter(line: &RecognizedLine) -> Rect {
    let text = line.text();
    let trimmed_start = text.trim_start();
    let leading_ws = text.len() - trimmed_start.len();
    let digit_end = trimmed_start.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=5).contains(&digit_end) {
        let after_digits = &trimmed_start[digit_end..];
        let ws_after = after_digits
            .bytes()
            .take_while(u8::is_ascii_whitespace)
            .count();
        if ws_after > 0 && ws_after < after_digits.len() {
            let content_byte = leading_ws + digit_end + ws_after;
            if let Some(r) = line.span_to_rect(content_byte, text.len(), true) {
                return r;
            }
        }
    }
    line.line_rect
}

/// Returns the left `x` coordinate of the first non-gutter content token on `line`.
fn content_start_x(line: &RecognizedLine) -> i32 {
    content_rect_without_gutter(line).x
}

/// Returns `true` if `rect`/`text` belongs to an unrelated horizontal column (IDE file-explorer
/// sidebar, line-number gutter, or far-right split pane) relative to an active multi-line block.
fn is_unrelated_column(rect: &Rect, text: &str, anchor_x: i32, max_right: i32) -> bool {
    // 1. Sidebar / file explorer strictly to the left of the active editor column
    if rect.right() < anchor_x.saturating_sub(16) {
        return true;
    }
    // 2. Line-number gutter immediately to the left of the active editor column
    let trimmed = text.trim();
    if rect.right() <= anchor_x.saturating_add(4)
        && !trimmed.is_empty()
        && trimmed.len() <= 5
        && trimmed.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    // 3. Unrelated far-right split pane or floating overlay card
    if rect.x > max_right.saturating_add(140) {
        return true;
    }
    false
}

/// Extends a `redact_to_line_end` redaction rect across any adjacent same-row OCR fragments
/// strictly to the right that look like a continuation of the same URL/token/webhook/JWT.
fn extend_rect_across_same_row_fragments(
    mut rect: Rect,
    lines: &[RecognizedLine],
    right_siblings: &[usize],
) -> Rect {
    for &sib_idx in right_siblings {
        let sib = &lines[sib_idx];
        let nr = sib.line_rect;
        let gap = nr.x - rect.right();
        let line_h = (rect.height.max(nr.height) as i32).max(10);
        let max_gap = 48.max(line_h.saturating_mul(3));
        if gap > max_gap {
            break;
        }
        if is_same_row_token_continuation(sib.text(), gap, line_h) {
            rect = rect.union(&nr);
        } else {
            break;
        }
    }
    rect
}

fn is_same_row_token_continuation(text: &str, gap: i32, line_h: i32) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Reject inline comments, CLI flags, and separate JSON key-value fields.
    if trimmed.starts_with('#')
        || trimmed.starts_with("//")
        || trimmed.starts_with("--")
        || trimmed.contains("\":")
        || trimmed.contains("':")
    {
        return false;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() == 1 {
        return true;
    }
    // Allow a small OCR-induced split (up to 2 pieces) directly after the split when it looks
    // like a URL/token continuation rather than English prose.
    if words.len() == 2
        && gap <= line_h.saturating_mul(2)
        && (has_mixed_char_classes(trimmed)
            || trimmed.contains('/')
            || trimmed.contains('_')
            || trimmed.contains('.'))
    {
        return true;
    }
    false
}

fn same_horizontal_row(a: &Rect, b: &Rect) -> bool {
    let v_overlap = (a.bottom().min(b.bottom()) - a.y.max(b.y)).max(0);
    let min_h = (a.height.min(b.height) as i32).max(1);
    v_overlap.saturating_mul(2) >= min_h
}

/// Groups OCR lines into visual horizontal rows (top-to-bottom), sorting left-to-right within each row.
fn group_lines_into_reading_rows(lines: &[RecognizedLine]) -> Vec<Vec<usize>> {
    let mut indices: Vec<usize> = (0..lines.len()).collect();
    indices.sort_by_key(|&i| (lines[i].line_rect.y, lines[i].line_rect.x));

    let mut rows: Vec<(Rect, Vec<usize>)> = Vec::new();
    for idx in indices {
        let r = lines[idx].line_rect;
        if let Some((row_rect, row_items)) = rows.last_mut() {
            if same_horizontal_row(row_rect, &r) {
                *row_rect = row_rect.union(&r);
                row_items.push(idx);
                continue;
            }
        }
        rows.push((r, vec![idx]));
    }

    rows.into_iter()
        .map(|(_, mut items)| {
            items.sort_by_key(|&i| lines[i].line_rect.x);
            items
        })
        .collect()
}

/// Expands dirty regions into full-width horizontal bands (`x = 0`, `width = frame_w`) with
/// `+/- 24 px` vertical padding so `.env` prefixes on the left, long keys on the right, and
/// HiDPI glyphs crossing 64px tile boundaries are never sliced.
///
/// Merges vertically overlapping or close bands (`<= 48 px` apart) and retains up to 4 separate
/// horizontal bands so distant animations (e.g., top clock + bottom terminal cursor) never
/// collapse into a single full-screen OCR scan.
pub(crate) fn cluster_dirty_regions(
    dirty_regions: &[Rect],
    frame_w: u32,
    frame_h: u32,
) -> Vec<Rect> {
    if dirty_regions.is_empty() || frame_w == 0 || frame_h == 0 {
        return Vec::new();
    }

    const PAD_Y: i32 = 24;
    const MERGE_GAP_Y: i32 = 48;
    const MAX_BANDS: usize = 4;

    let mut bands: Vec<Rect> = Vec::with_capacity(dirty_regions.len());
    for r in dirty_regions {
        let Some(clamped) = r.clamp_to(frame_w, frame_h) else {
            continue;
        };
        let y0 = clamped.y.saturating_sub(PAD_Y).max(0);
        let y1 = clamped.bottom().saturating_add(PAD_Y).min(frame_h as i32);
        if y1 > y0 {
            bands.push(Rect::new(0, y0, frame_w, (y1 - y0) as u32));
        }
    }

    if bands.is_empty() {
        return Vec::new();
    }

    // Step 1: Sort top-to-bottom and merge bands within `MERGE_GAP_Y` vertically.
    bands.sort_by_key(|b| (b.y, b.bottom()));
    let mut merged: Vec<Rect> = Vec::with_capacity(bands.len());
    for band in bands {
        if let Some(last) = merged.last_mut() {
            if band.y <= last.bottom().saturating_add(MERGE_GAP_Y) {
                let new_bottom = last.bottom().max(band.bottom());
                last.height = (new_bottom - last.y).max(0) as u32;
                continue;
            }
        }
        merged.push(band);
    }

    // Step 2: If more than `MAX_BANDS` remain, greedily merge the closest adjacent vertical pair.
    while merged.len() > MAX_BANDS {
        let mut best_idx = 0usize;
        let mut best_gap = i32::MAX;
        for i in 0..(merged.len() - 1) {
            let gap = merged[i + 1].y.saturating_sub(merged[i].bottom());
            if gap < best_gap {
                best_gap = gap;
                best_idx = i;
            }
        }
        let next = merged.remove(best_idx + 1);
        let cur = &mut merged[best_idx];
        let new_bottom = cur.bottom().max(next.bottom());
        cur.height = (new_bottom - cur.y).max(0) as u32;
    }

    merged
}
