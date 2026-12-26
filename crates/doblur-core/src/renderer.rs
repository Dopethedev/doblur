use zeroize::Zeroizing;

use crate::types::{DetectionSource, Frame, MaskStyle, Rect, RedactionBox};

const SOLID_BORDER_COLOR: [u8; 4] = [34, 40, 56, 255];
const SOLID_LABEL_BORDER_COLOR: [u8; 4] = [58, 68, 92, 255];
const LABEL_PIP_ACCENT: [u8; 4] = [139, 92, 246, 255];
const SHIELD_BG_COLOR: [u8; 4] = [10, 12, 18, 255];
const SHIELD_DOT_COLOR: [u8; 4] = [22, 26, 38, 255];
const SHIELD_CARD_COLOR: [u8; 4] = [20, 24, 34, 255];
const SHIELD_CARD_BORDER: [u8; 4] = [52, 62, 84, 255];
const SHIELD_ACCENT_PANIC: [u8; 4] = [239, 68, 68, 255];
const SHIELD_ACCENT_PRIVACY: [u8; 4] = [139, 92, 246, 255];

/// High-speed pure-Rust redaction renderer supporting irreversible solid rounded pills,
/// optional `[REDACTED]` labels, block pixelation, fast separable blur, and fail-closed
/// privacy shield frames.
#[derive(Debug, Default, Clone, Copy)]
pub struct RedactionRenderer;

impl RedactionRenderer {
    /// Applies all redaction boxes to `frame` in place using `style`.
    pub fn render_redactions(frame: &mut Frame, boxes: &[RedactionBox], style: &MaskStyle) {
        let fw = frame.width();
        let fh = frame.height();

        for b in boxes {
            let Some(rect) = b.rect.clamp_to(fw, fh) else {
                continue;
            };
            let unpadded = matches!(
                b.source,
                DetectionSource::WindowInspector | DetectionSource::StaticRegion
            );
            match style {
                MaskStyle::Solid {
                    color,
                    corner_radius,
                } => {
                    let radius = if unpadded { 0 } else { *corner_radius };
                    fill_rounded_rect_with_border(
                        frame,
                        rect,
                        *color,
                        Some(SOLID_BORDER_COLOR),
                        radius,
                        true,
                    );
                }
                MaskStyle::SolidLabel {
                    color,
                    text_color,
                    corner_radius,
                    label,
                } => {
                    let radius = if unpadded { 0 } else { *corner_radius };
                    fill_rounded_rect_with_border(
                        frame,
                        rect,
                        *color,
                        Some(SOLID_LABEL_BORDER_COLOR),
                        radius,
                        true,
                    );
                    draw_centered_label_with_pip(frame, rect, label, *text_color, LABEL_PIP_ACCENT);
                }
                MaskStyle::Pixelate { block_size } => {
                    pixelate_rect(frame, rect, (*block_size).max(2));
                }
                MaskStyle::Blur { radius } => {
                    separable_box_blur(frame, rect, (*radius).max(2));
                }
            }
        }
    }

    /// Overwrites the entire frame with an irreversible fail-closed Privacy Shield screen.
    pub fn render_privacy_shield(frame: &mut Frame, headline: &str, subtitle: &str) {
        let fw = frame.width();
        let fh = frame.height();
        let full = Rect::new(0, 0, fw, fh);

        // Wipe entire frame with deep slate background so zero raw pixels survive.
        fill_solid_rect(frame, full, SHIELD_BG_COLOR);

        // Subtle 24px architectural dot grid.
        for y in (12..fh).step_by(24) {
            for x in (12..fw).step_by(24) {
                frame.set_pixel(x, y, SHIELD_DOT_COLOR);
            }
        }

        let accent = if headline.contains("PANIC") {
            SHIELD_ACCENT_PANIC
        } else {
            SHIELD_ACCENT_PRIVACY
        };

        // Centered rounded card.
        let card_w = (fw * 3 / 4).clamp(240.min(fw), 680.min(fw));
        let card_h = (fh / 2).clamp(150.min(fh), 240.min(fh));
        let card = Rect::new(
            ((fw.saturating_sub(card_w)) / 2) as i32,
            ((fh.saturating_sub(card_h)) / 2) as i32,
            card_w,
            card_h,
        );
        let card_radius = 16u32.min(card.width.min(card.height) / 2);
        fill_rounded_rect_with_border(
            frame,
            card,
            SHIELD_CARD_COLOR,
            Some(SHIELD_CARD_BORDER),
            card_radius,
            false,
        );

        // Crisp 3px top accent bar clipped cleanly inside the card's rounded top edge.
        draw_card_top_accent_bar(frame, card, card_radius, accent, 3);

        let scale = if card.width >= 520 { 2 } else { 1 };

        if card.height >= 128 && card.width >= 120 {
            let icon_w = 36u32;
            let icon_h = 42u32;
            let icon_x = (card.x.max(0) as u32) + (card.width.saturating_sub(icon_w)) / 2;
            let icon_y = (card.y.max(0) as u32) + 18;
            draw_shield_keyhole_icon(frame, icon_x, icon_y, icon_w, icon_h, accent);

            let content_top = card.y + 66;
            let remaining_h = (card.bottom() - content_top).max(0) as u32;
            let headline_h = (remaining_h * 55) / 100;
            let subtitle_h = remaining_h.saturating_sub(headline_h);
            let headline_rect = Rect::new(card.x, content_top, card.width, headline_h);
            let subtitle_rect = Rect::new(
                card.x,
                content_top + headline_h as i32,
                card.width,
                subtitle_h,
            );
            draw_centered_text(frame, headline_rect, headline, [240, 246, 252, 255], scale);
            draw_centered_text(frame, subtitle_rect, subtitle, [148, 163, 184, 255], 1);
        } else {
            let top_half = Rect::new(card.x, card.y + 6, card.width, card.height / 2);
            let bottom_half = Rect::new(
                card.x,
                card.y + (card.height / 2) as i32,
                card.width,
                card.height / 2,
            );
            draw_centered_text(frame, top_half, headline, [240, 246, 252, 255], scale);
            draw_centered_text(frame, bottom_half, subtitle, [148, 163, 184, 255], 1);
        }
    }
}

#[inline]
fn lerp_channel(a: u8, b: u8, t: f32) -> u8 {
    let af = f32::from(a);
    let bf = f32::from(b);
    (af + (bf - af) * t).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    [
        lerp_channel(a[0], b[0], t),
        lerp_channel(a[1], b[1], t),
        lerp_channel(a[2], b[2], t),
        255,
    ]
}

#[inline]
fn blend_over_slice(dst: &mut [u8], src: [u8; 4], cov: f32) {
    if cov <= 0.0 {
        return;
    }
    if cov >= 1.0 {
        dst.copy_from_slice(&src);
        return;
    }
    dst[0] = lerp_channel(dst[0], src[0], cov);
    dst[1] = lerp_channel(dst[1], src[1], cov);
    dst[2] = lerp_channel(dst[2], src[2], cov);
    dst[3] = 255;
}

#[inline]
fn fill_row_span(
    data: &mut [u8],
    row_start: usize,
    start_dx: usize,
    end_dx: usize,
    color: [u8; 4],
) {
    if start_dx >= end_dx {
        return;
    }
    let byte_start = row_start + start_dx * 4;
    let byte_end = row_start + end_dx * 4;
    if byte_end <= data.len() {
        for px in data[byte_start..byte_end].as_chunks_mut::<4>().0 {
            *px = color;
        }
    }
}

fn fill_solid_rect(frame: &mut Frame, rect: Rect, color: [u8; 4]) {
    let stride = frame.stride();
    let data = frame.as_mut_slice();
    let x0 = rect.x.max(0) as usize;
    let y0 = rect.y.max(0) as usize;
    let w = rect.width as usize;
    let h = rect.height as usize;

    for dy in 0..h {
        let row_start = (y0 + dy) * stride + x0 * 4;
        fill_row_span(data, row_start, 0, w, color);
    }
}

/// Fills a rounded rectangle with fast O(W) center scanlines, smooth 1px anti-aliased corner SDF,
/// a matching rounded 1px hairline border (zero 90-degree corner bleed), and an optional subtle
/// top specular hairline. The entire interior (`sdf <= -1.5`) is 100% opaque solid fill.
fn fill_rounded_rect_with_border(
    frame: &mut Frame,
    rect: Rect,
    fill: [u8; 4],
    border: Option<[u8; 4]>,
    corner_radius: u32,
    top_specular: bool,
) {
    let w = rect.width as usize;
    let h = rect.height as usize;
    if w == 0 || h == 0 {
        return;
    }

    let draw_border = border.filter(|_| w >= 4 && h >= 4);
    let r = if w < 4 || h < 4 {
        0
    } else {
        let max_r = (rect.width.min(rect.height)) / 2;
        corner_radius.min(max_r) as usize
    };
    let specular_color = [
        fill[0].saturating_add(12),
        fill[1].saturating_add(14),
        fill[2].saturating_add(18),
        255,
    ];
    let use_specular = top_specular && w >= 6 && h >= 6;

    let stride = frame.stride();
    let data = frame.as_mut_slice();
    let x0 = rect.x.max(0) as usize;
    let y0 = rect.y.max(0) as usize;

    if r == 0 {
        for dy in 0..h {
            let row_start = (y0 + dy) * stride + x0 * 4;
            if let Some(b_col) = draw_border {
                if dy == 0 || dy == h - 1 {
                    fill_row_span(data, row_start, 0, w, b_col);
                } else {
                    fill_row_span(data, row_start, 0, 1, b_col);
                    let inner = if use_specular && dy == 1 {
                        specular_color
                    } else {
                        fill
                    };
                    fill_row_span(data, row_start, 1, w - 1, inner);
                    fill_row_span(data, row_start, w - 1, w, b_col);
                }
            } else {
                let row_col = if use_specular && dy == 0 {
                    specular_color
                } else {
                    fill
                };
                fill_row_span(data, row_start, 0, w, row_col);
            }
        }
        return;
    }

    let rf = r as f32;
    let wf = w as f32;
    let hf = h as f32;
    let inner_left = r;
    let inner_right = w.saturating_sub(r);

    for dy in 0..h {
        let row_start = (y0 + dy) * stride + x0 * 4;
        let in_corner_band = dy < r || dy >= h - r;

        if !in_corner_band {
            // Fast O(W) center scanline: straight left/right edges, 100% opaque interior fill.
            if let Some(b_col) = draw_border {
                fill_row_span(data, row_start, 0, 1, b_col);
                let inner = if use_specular && dy == 1 {
                    specular_color
                } else {
                    fill
                };
                fill_row_span(data, row_start, 1, w - 1, inner);
                fill_row_span(data, row_start, w - 1, w, b_col);
            } else {
                fill_row_span(data, row_start, 0, w, fill);
            }
            continue;
        }

        // Flat center span between left and right corner quadrants.
        let center_col = if let Some(b_col) = draw_border {
            if dy == 0 || dy == h - 1 {
                b_col
            } else if use_specular && dy == 1 {
                specular_color
            } else {
                fill
            }
        } else if use_specular && dy == 0 {
            specular_color
        } else {
            fill
        };
        fill_row_span(data, row_start, inner_left, inner_right, center_col);

        // Anti-aliased SDF evaluation only inside the left & right corner quadrants.
        let py = dy as f32 + 0.5;
        let qy = if dy < r { rf - py } else { py - (hf - rf) };
        let interior_color = if use_specular && dy == 1 {
            specular_color
        } else {
            fill
        };

        for dx in (0..inner_left).chain(inner_right..w) {
            let px = dx as f32 + 0.5;
            let qx = if dx < r { rf - px } else { px - (wf - rf) };
            let dist = (qx * qx + qy * qy).sqrt() - rf;
            if dist >= 0.5 {
                continue;
            }
            let idx = row_start + dx * 4;
            if idx + 4 > data.len() {
                continue;
            }
            if let Some(b_col) = draw_border {
                if dist <= -1.5 {
                    data[idx..idx + 4].copy_from_slice(&interior_color);
                } else if dist <= -0.5 {
                    let t = (dist + 1.5).clamp(0.0, 1.0);
                    let blended = lerp_rgba(interior_color, b_col, t);
                    data[idx..idx + 4].copy_from_slice(&blended);
                } else {
                    let cov = (0.5 - dist).clamp(0.0, 1.0);
                    blend_over_slice(&mut data[idx..idx + 4], b_col, cov);
                }
            } else if dist <= -0.5 {
                data[idx..idx + 4].copy_from_slice(&interior_color);
            } else {
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                blend_over_slice(&mut data[idx..idx + 4], interior_color, cov);
            }
        }
    }
}

/// Draws a crisp horizontal accent bar along the top interior of a rounded card,
/// clipped cleanly against the card's corner radius.
fn draw_card_top_accent_bar(
    frame: &mut Frame,
    card: Rect,
    corner_radius: u32,
    accent: [u8; 4],
    bar_height: u32,
) {
    let w = card.width as usize;
    let h = card.height as usize;
    let bh = (bar_height as usize).min(h.saturating_sub(2));
    if w < 8 || bh == 0 {
        return;
    }
    let r = (corner_radius as usize).min(w / 2).min(h / 2);
    let rf = r as f32;
    let wf = w as f32;
    let x0 = card.x.max(0) as usize;
    let y0 = card.y.max(0) as usize;
    let stride = frame.stride();
    let data = frame.as_mut_slice();

    for dy in 1..=(bh) {
        let row_start = (y0 + dy) * stride + x0 * 4;
        let py = dy as f32 + 0.5;
        for dx in 1..(w - 1) {
            let inside = if r > 0 && dy < r && (dx < r || dx >= w - r) {
                let px = dx as f32 + 0.5;
                let qx = if dx < r { rf - px } else { px - (wf - rf) };
                let qy = rf - py;
                (qx * qx + qy * qy).sqrt() <= rf - 1.0
            } else {
                true
            };
            if inside {
                let idx = row_start + dx * 4;
                if idx + 4 <= data.len() {
                    data[idx..idx + 4].copy_from_slice(&accent);
                }
            }
        }
    }
}

/// Draws a clean geometric vector shield + keyhole icon (~36x42 px) using analytic SDF sampling.
fn draw_shield_keyhole_icon(
    frame: &mut Frame,
    x0: u32,
    y0: u32,
    icon_w: u32,
    icon_h: u32,
    accent: [u8; 4],
) {
    let wf = icon_w as f32;
    let hf = icon_h as f32;
    let half_w = wf * 0.5;
    let body_fill = lerp_rgba(SHIELD_CARD_COLOR, accent, 0.22);
    let keyhole_col = [240, 246, 252, 255];

    for dy in 0..icon_h {
        let py = dy as f32 + 0.5;
        let v = py / hf; // 0.0 (top) .. 1.0 (bottom tip)

        for dx in 0..icon_w {
            let px = dx as f32 + 0.5;
            let u = (px - half_w).abs() / half_w; // 0.0 (center) .. 1.0 (side edge)

            // Shield outer contour: subtle crest along top, gentle taper to bottom apex.
            let top_edge = 0.07 * u;
            let side_limit = if v <= 0.48 {
                0.96 - 0.04 * ((v - top_edge).max(0.0) / 0.48)
            } else {
                let t = ((v - 0.48) / 0.52).clamp(0.0, 1.0);
                0.92 * (1.0 - t.powf(1.55))
            };

            if v < top_edge || v > 0.98 || u > side_limit {
                continue;
            }

            // Approximate inward pixel distance from shield edges for a crisp 2px border.
            let d_top = (v - top_edge) * hf;
            let d_side = (side_limit - u) * half_w;
            let d_bottom = (0.98 - v) * hf;
            let edge_dist = d_top.min(d_side).min(d_bottom);

            // Keyhole geometry centered inside shield body.
            let kx = px - half_w;
            let ky_circle = py - hf * 0.41;
            let in_key_circle = (kx * kx + ky_circle * ky_circle) <= (3.8 * 3.8);
            let stem_top = hf * 0.44;
            let stem_bot = hf * 0.67;
            let in_key_stem = py >= stem_top && py <= stem_bot && {
                let st = (py - stem_top) / (stem_bot - stem_top);
                kx.abs() <= (1.7 + st * 1.4)
            };

            let col = if in_key_circle || in_key_stem {
                keyhole_col
            } else if edge_dist <= 2.2 {
                accent
            } else {
                body_fill
            };

            frame.set_pixel(x0 + dx, y0 + dy, col);
        }
    }
}

fn pixelate_rect(frame: &mut Frame, rect: Rect, block_size: u32) {
    let block_size = block_size.clamp(2, rect.width.max(rect.height).max(2));
    let x0 = rect.x.max(0) as u32;
    let y0 = rect.y.max(0) as u32;
    let x1 = x0.saturating_add(rect.width);
    let y1 = y0.saturating_add(rect.height);

    let mut by = y0;
    while by < y1 {
        let bh = block_size.min(y1 - by);
        let mut bx = x0;
        while bx < x1 {
            let bw = block_size.min(x1 - bx);
            let mut sum = [0u64; 4];
            let count = (bw as u64) * (bh as u64);

            for y in by..(by + bh) {
                for x in bx..(bx + bw) {
                    if let Some(px) = frame.pixel_at(x, y) {
                        sum[0] += u64::from(px[0]);
                        sum[1] += u64::from(px[1]);
                        sum[2] += u64::from(px[2]);
                        sum[3] += u64::from(px[3]);
                    }
                }
            }

            if let (Some(r), Some(g), Some(b), Some(a)) = (
                sum[0].checked_div(count),
                sum[1].checked_div(count),
                sum[2].checked_div(count),
                sum[3].checked_div(count),
            ) {
                let avg = [r as u8, g as u8, b as u8, a as u8];
                for y in by..(by + bh) {
                    for x in bx..(bx + bw) {
                        frame.set_pixel(x, y, avg);
                    }
                }
            }
            bx = bx.saturating_add(block_size);
        }
        by = by.saturating_add(block_size);
    }
}

/// Fast 3-pass separable box blur approximating Gaussian blur in O(W*H) independent of radius.
fn separable_box_blur(frame: &mut Frame, rect: Rect, radius: u32) {
    let w = rect.width as usize;
    let h = rect.height as usize;
    if w < 2 || h < 2 {
        return;
    }
    let x0 = rect.x.max(0) as u32;
    let y0 = rect.y.max(0) as u32;
    let r = (radius as usize).min(w.max(h));

    let mut buf = Zeroizing::new(vec![0u8; w * h * 4]);
    let mut scratch = Zeroizing::new(vec![0u8; w * h * 4]);

    for y in 0..h {
        for x in 0..w {
            if let Some(px) = frame.pixel_at(x0 + x as u32, y0 + y as u32) {
                let idx = (y * w + x) * 4;
                buf[idx..idx + 4].copy_from_slice(&px);
            }
        }
    }

    for _ in 0..3 {
        // Horizontal pass: buf -> scratch
        for y in 0..h {
            let row = y * w;
            let mut acc = [0u32; 4];
            let win = (2 * r + 1) as u32;
            for k in 0..=r {
                let sx = k.min(w - 1);
                let idx = (row + sx) * 4;
                for c in 0..4 {
                    acc[c] += u32::from(buf[idx + c]);
                }
            }
            // Left mirror edge
            let left_idx = row * 4;
            for c in 0..4 {
                acc[c] += u32::from(buf[left_idx + c]) * (r as u32);
            }

            for x in 0..w {
                let dst = (row + x) * 4;
                for c in 0..4 {
                    scratch[dst + c] = (acc[c] / win) as u8;
                }
                let remove_x = x.saturating_sub(r);
                let add_x = (x + r + 1).min(w - 1);
                let rem_idx = (row + remove_x) * 4;
                let add_idx = (row + add_x) * 4;
                for c in 0..4 {
                    acc[c] = acc[c] + u32::from(buf[add_idx + c]) - u32::from(buf[rem_idx + c]);
                }
            }
        }

        // Vertical pass: scratch -> buf
        for x in 0..w {
            let mut acc = [0u32; 4];
            let win = (2 * r + 1) as u32;
            for k in 0..=r {
                let sy = k.min(h - 1);
                let idx = (sy * w + x) * 4;
                for c in 0..4 {
                    acc[c] += u32::from(scratch[idx + c]);
                }
            }
            let top_idx = x * 4;
            for c in 0..4 {
                acc[c] += u32::from(scratch[top_idx + c]) * (r as u32);
            }

            for y in 0..h {
                let dst = (y * w + x) * 4;
                for c in 0..4 {
                    buf[dst + c] = (acc[c] / win) as u8;
                }
                let remove_y = y.saturating_sub(r);
                let add_y = (y + r + 1).min(h - 1);
                let rem_idx = (remove_y * w + x) * 4;
                let add_idx = (add_y * w + x) * 4;
                for c in 0..4 {
                    acc[c] =
                        acc[c] + u32::from(scratch[add_idx + c]) - u32::from(scratch[rem_idx + c]);
                }
            }
        }
    }

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            frame.set_pixel(
                x0 + x as u32,
                y0 + y as u32,
                [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]],
            );
        }
    }
}

/// Renders a centered label with a crisp 4x4 accent pip to its left when `rect.width` has room.
fn draw_centered_label_with_pip(
    frame: &mut Frame,
    rect: Rect,
    text: &str,
    text_color: [u8; 4],
    pip_color: [u8; 4],
) {
    if text.is_empty() {
        return;
    }
    let char_w = 5u32;
    let spacing = 1u32;
    let char_h = 7u32;
    let chars: Vec<char> = text.chars().collect();
    let text_w = (chars.len() as u32)
        .saturating_mul(char_w + spacing)
        .saturating_sub(spacing);

    let pip_size = 4u32;
    let pip_gap = 5u32;
    let combined_w = pip_size + pip_gap + text_w;

    if combined_w + 10 <= rect.width && char_h + 4 <= rect.height {
        let block_x = rect.x.max(0) as u32 + (rect.width - combined_w) / 2;
        let pip_y = rect.y.max(0) as u32 + (rect.height - pip_size) / 2;
        for py in 0..pip_size {
            for px in 0..pip_size {
                frame.set_pixel(block_x + px, pip_y + py, pip_color);
            }
        }
        let text_x = block_x + pip_size + pip_gap;
        let text_y = rect.y.max(0) as u32 + (rect.height - char_h) / 2;
        draw_text_at(frame, text_x, text_y, &chars, text_color, 1);
    } else {
        draw_centered_text(frame, rect, text, text_color, 1);
    }
}

fn draw_text_at(
    frame: &mut Frame,
    start_x: u32,
    start_y: u32,
    chars: &[char],
    color: [u8; 4],
    scale: u32,
) {
    let char_w = 5 * scale;
    let spacing = scale;
    for (i, ch) in chars.iter().enumerate() {
        let glyph = glyph_5x7(*ch);
        let gx = start_x + (i as u32) * (char_w + spacing);
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..5u32 {
                if (bits >> (4 - col_idx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            frame.set_pixel(
                                gx + col_idx * scale + sx,
                                start_y + (row_idx as u32) * scale + sy,
                                color,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Renders centered crisp ASCII 5x7 bitmap text inside `rect` if it fits comfortably.
fn draw_centered_text(frame: &mut Frame, rect: Rect, text: &str, color: [u8; 4], scale: u32) {
    if text.is_empty() || scale == 0 {
        return;
    }
    let char_w = 5 * scale;
    let spacing = scale;
    let char_h = 7 * scale;
    let chars: Vec<char> = text.chars().collect();
    let total_w = (chars.len() as u32)
        .saturating_mul(char_w + spacing)
        .saturating_sub(spacing);

    if total_w + 6 > rect.width || char_h + 4 > rect.height {
        return;
    }

    let start_x = rect.x.max(0) as u32 + (rect.width - total_w) / 2;
    let start_y = rect.y.max(0) as u32 + (rect.height - char_h) / 2;
    draw_text_at(frame, start_x, start_y, &chars, color, scale);
}

/// Minimal embedded 5x7 uppercase ASCII bitmap font (no external font files required).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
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
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '-' | '—' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        _ => [0x00; 7],
    }
}
