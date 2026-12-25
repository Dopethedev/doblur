use zeroize::Zeroize;

use crate::types::{Frame, MaskStyle, Rect, RedactionBox};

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
            match style {
                MaskStyle::Solid {
                    color,
                    corner_radius,
                } => {
                    fill_rounded_rect(frame, rect, *color, *corner_radius);
                }
                MaskStyle::SolidLabel {
                    color,
                    text_color,
                    corner_radius,
                    label,
                } => {
                    fill_rounded_rect(frame, rect, *color, *corner_radius);
                    // Draw a subtle border for visual clarity on dark terminals.
                    draw_rect_border(frame, rect, [56, 66, 86, 255]);
                    draw_centered_text(frame, rect, label, *text_color, 1);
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
        fill_solid_rect(frame, full, [14, 17, 24, 255]);

        // Centered banner card.
        let card_w = (fw * 3 / 4).clamp(240.min(fw), 720.min(fw));
        let card_h = (fh / 3).clamp(90.min(fh), 180.min(fh));
        let card = Rect::new(
            ((fw.saturating_sub(card_w)) / 2) as i32,
            ((fh.saturating_sub(card_h)) / 2) as i32,
            card_w,
            card_h,
        );
        fill_rounded_rect(frame, card, [24, 30, 44, 255], 12);
        draw_rect_border(frame, card, [88, 166, 255, 255]);

        let top_half = Rect::new(card.x, card.y + 8, card.width, card.height / 2);
        let bottom_half = Rect::new(
            card.x,
            card.y + (card.height / 2) as i32,
            card.width,
            card.height / 2,
        );

        let scale = if card.width >= 520 { 2 } else { 1 };
        draw_centered_text(frame, top_half, headline, [240, 246, 252, 255], scale);
        draw_centered_text(frame, bottom_half, subtitle, [148, 163, 184, 255], 1);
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
        for dx in 0..w {
            let idx = row_start + dx * 4;
            if idx + 4 <= data.len() {
                data[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }
}

fn fill_rounded_rect(frame: &mut Frame, rect: Rect, color: [u8; 4], corner_radius: u32) {
    let max_r = (rect.width.min(rect.height)) / 2;
    let r = corner_radius.min(max_r) as i32;
    if r <= 0 {
        fill_solid_rect(frame, rect, color);
        return;
    }

    let r_sq = r * r;
    let stride = frame.stride();
    let data = frame.as_mut_slice();
    let x0 = rect.x.max(0) as usize;
    let y0 = rect.y.max(0) as usize;
    let w = rect.width as i32;
    let h = rect.height as i32;

    for dy in 0..h {
        let row_start = (y0 + dy as usize) * stride + x0 * 4;
        let cy = if dy < r {
            r - dy - 1
        } else if dy >= h - r {
            dy - (h - r)
        } else {
            0
        };

        for dx in 0..w {
            if cy > 0 {
                let cx = if dx < r {
                    r - dx - 1
                } else if dx >= w - r {
                    dx - (w - r)
                } else {
                    0
                };
                if cx > 0 && cx * cx + cy * cy > r_sq {
                    continue;
                }
            }
            let idx = row_start + (dx as usize) * 4;
            if idx + 4 <= data.len() {
                data[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }
}

fn draw_rect_border(frame: &mut Frame, rect: Rect, color: [u8; 4]) {
    if rect.width < 4 || rect.height < 4 {
        return;
    }
    let x0 = rect.x.max(0) as u32;
    let y0 = rect.y.max(0) as u32;
    let x1 = x0 + rect.width - 1;
    let y1 = y0 + rect.height - 1;

    for x in (x0 + 1)..x1 {
        frame.set_pixel(x, y0, color);
        frame.set_pixel(x, y1, color);
    }
    for y in (y0 + 1)..y1 {
        frame.set_pixel(x0, y, color);
        frame.set_pixel(x1, y, color);
    }
}

fn pixelate_rect(frame: &mut Frame, rect: Rect, block_size: u32) {
    let x0 = rect.x.max(0) as u32;
    let y0 = rect.y.max(0) as u32;
    let x1 = x0 + rect.width;
    let y1 = y0 + rect.height;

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
            bx += block_size;
        }
        by += block_size;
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

    let mut buf = vec![0u8; w * h * 4];
    let mut scratch = vec![0u8; w * h * 4];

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

    // Zeroize temporary pixel buffers before freeing to preserve RAM hygiene.
    buf.zeroize();
    scratch.zeroize();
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
