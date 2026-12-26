#![cfg(feature = "gui")]

use std::collections::VecDeque;

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, Pos2, Rect, Response, RichText,
    Sense, Shape, Stroke, StrokeKind, TextStyle, Ui, Vec2,
};

// ── Obsidian / Zinc Slate Surface & Typography Palette ────────────────────────────────────────

pub const BG_CANVAS: Color32 = Color32::from_rgb(9, 10, 15); // #090A0F
pub const BG_CHROME: Color32 = Color32::from_rgb(17, 19, 26); // #11131A
pub const BG_CARD: Color32 = Color32::from_rgb(24, 27, 36); // #181B24
pub const BG_ELEVATED: Color32 = Color32::from_rgb(33, 37, 51); // #212533
pub const BG_TRACK: Color32 = Color32::from_rgb(13, 15, 21); // #0D0F15
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(39, 44, 61); // #272C3D
pub const BORDER_STRONG: Color32 = Color32::from_rgb(58, 66, 90);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249); // #F1F5F9
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(148, 163, 184); // #94A3B8
pub const TEXT_MUTED: Color32 = Color32::from_rgb(100, 116, 139); // #64748B

pub const ACCENT_SKY: Color32 = Color32::from_rgb(56, 189, 248); // #38BDF8
pub const ACCENT_SKY_FILL: Color32 = Color32::from_rgba_premultiplied(11, 38, 50, 255);
pub const ACCENT_SKY_BORDER: Color32 = Color32::from_rgb(34, 115, 156);

pub const KBD_FILL: Color32 = Color32::from_rgb(15, 17, 24); // #0F1118
pub const KBD_BORDER: Color32 = Color32::from_rgb(46, 52, 72); // #2E3448

// ── Semantic Status Tokens ────────────────────────────────────────────────────────────────────

/// Foreground, translucent fill, and crisp border triple for semantic status states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatusTone {
    pub fg: Color32,
    pub fill: Color32,
    pub border: Color32,
}

pub const TONE_CLEAN: StatusTone = StatusTone {
    fg: Color32::from_rgb(34, 197, 94), // #22C55E
    fill: Color32::from_rgba_premultiplied(12, 34, 24, 255),
    border: Color32::from_rgb(27, 94, 55),
};

pub const TONE_REDACTING: StatusTone = StatusTone {
    fg: Color32::from_rgb(245, 158, 11), // #F59E0B
    fill: Color32::from_rgba_premultiplied(40, 29, 13, 255),
    border: Color32::from_rgb(122, 82, 20),
};

pub const TONE_PANIC: StatusTone = StatusTone {
    fg: Color32::from_rgb(239, 68, 68), // #EF4444
    fill: Color32::from_rgba_premultiplied(45, 16, 20, 255),
    border: Color32::from_rgb(138, 37, 42),
};

pub const TONE_FROZEN: StatusTone = StatusTone {
    fg: Color32::from_rgb(56, 189, 248), // #38BDF8
    fill: Color32::from_rgba_premultiplied(13, 33, 46, 255),
    border: Color32::from_rgb(32, 108, 148),
};

pub const TONE_FAIL_CLOSED: StatusTone = StatusTone {
    fg: Color32::from_rgb(167, 139, 250), // #A78BFA
    fill: Color32::from_rgba_premultiplied(32, 25, 49, 255),
    border: Color32::from_rgb(95, 76, 154),
};

pub const BTN_PANIC_BG: Color32 = Color32::from_rgb(220, 38, 38);
pub const BTN_RESUME_BG: Color32 = Color32::from_rgb(22, 163, 74);
pub const BTN_FREEZE_BG: Color32 = Color32::from_rgb(2, 132, 199);

/// Installs the Obsidian / Zinc Slate studio theme, crisp radii, typography scale, and spacing.
pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(16.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(12.5, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        ),
        (
            TextStyle::Small,
            FontId::new(11.0, FontFamily::Proportional),
        ),
    ]
    .into();

    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.indent = 14.0;
    style.spacing.scroll.bar_width = 6.0;
    style.spacing.scroll.floating = true;

    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_CHROME;
    visuals.window_fill = BG_CARD;
    visuals.faint_bg_color = BG_TRACK;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.code_bg_color = BG_TRACK;
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.popup_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 20,
        spread: 0,
        color: Color32::from_black_alpha(140),
    };
    visuals.window_shadow = egui::epaint::Shadow {
        offset: [0, 12],
        blur: 28,
        spread: 0,
        color: Color32::from_black_alpha(165),
    };
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(56, 189, 248, 56);
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT_SKY);
    visuals.hyperlink_color = ACCENT_SKY;
    visuals.warn_fg_color = TONE_REDACTING.fg;
    visuals.error_fg_color = TONE_PANIC.fg;

    let radius = CornerRadius::same(7);

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_TRACK;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = radius;

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = radius;

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(43, 49, 67);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(43, 49, 67);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = radius;
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = Color32::from_rgb(51, 58, 80);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(51, 58, 80);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_SKY);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = radius;
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.bg_fill = BG_ELEVATED;
    visuals.widgets.open.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = radius;

    style.visuals = visuals;
    ctx.set_style(style);
}

/// Renders a rounded dark studio card with an uppercase eyebrow title and optional right badge.
pub fn card<R>(
    ui: &mut Ui,
    title: &str,
    right_badge: Option<(&str, Color32)>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(title.to_uppercase())
                        .size(10.5)
                        .strong()
                        .color(TEXT_MUTED),
                );
                if let Some((badge_text, badge_color)) = right_badge {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        Frame::new()
                            .fill(BG_TRACK)
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(Margin::symmetric(6, 1))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(badge_text)
                                        .monospace()
                                        .size(10.5)
                                        .strong()
                                        .color(badge_color),
                                );
                            });
                    });
                }
            });
            ui.add_space(6.0);
            add_contents(ui)
        })
        .inner
}

/// Renders a rounded status capsule with a painted glowing indicator dot (optionally pulsing).
pub fn status_pill(
    ui: &mut Ui,
    color: Color32,
    fill: Color32,
    border: Color32,
    pulsing: bool,
    label: &str,
) {
    let pulse = if pulsing {
        let t = ui.input(|i| i.time);
        ((t * 3.6).sin() * 0.5 + 0.5) as f32
    } else {
        0.0
    };

    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(9, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                let center = dot_rect.center();
                let painter = ui.painter();

                if pulsing {
                    let halo_radius = 4.2 + pulse * 2.8;
                    let halo_alpha = (30.0 + pulse * 70.0) as u8;
                    let halo = Color32::from_rgba_unmultiplied(
                        color.r(),
                        color.g(),
                        color.b(),
                        halo_alpha,
                    );
                    painter.circle_filled(center, halo_radius, halo);
                } else {
                    let halo = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 44);
                    painter.circle_filled(center, 5.2, halo);
                }

                painter.circle_filled(center, 3.3, color);
                ui.label(RichText::new(label).size(11.5).strong().color(color));
            });
        });
}

/// Renders a tiny crisp monospace keyboard shortcut keycap chip.
pub fn kbd_chip(ui: &mut Ui, text: &str) {
    Frame::new()
        .fill(KBD_FILL)
        .stroke(Stroke::new(1.0_f32, KBD_BORDER))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .monospace()
                    .size(10.5)
                    .color(TEXT_SECONDARY),
            );
        });
}

/// Renders a compact neutral pill badge (e.g. profile tag or telemetry chip).
pub fn subtle_badge(ui: &mut Ui, text: &str, text_color: Color32, fill: Color32, border: Color32) {
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .monospace()
                    .size(11.0)
                    .strong()
                    .color(text_color),
            );
        });
}

/// Renders one segment button inside a recessed segmented control track.
pub fn segment_button(ui: &mut Ui, label: &str, selected: bool, width: f32) -> Response {
    let (fill, text_color, stroke) = if selected {
        (
            BG_ELEVATED,
            TEXT_PRIMARY,
            Stroke::new(1.0_f32, ACCENT_SKY_BORDER),
        )
    } else {
        (Color32::TRANSPARENT, TEXT_SECONDARY, Stroke::NONE)
    };

    let btn = egui::Button::new(RichText::new(label).size(11.5).strong().color(text_color))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(6))
        .min_size(Vec2::new(width, 25.0));
    ui.add(btn)
}

/// Paints a crisp vector shield emblem centered at `center` with overall height `size`.
pub fn draw_shield_icon(painter: &egui::Painter, center: Pos2, size: f32, accent_color: Color32) {
    let half_w = size * 0.42;
    let top_y = center.y - size * 0.48;
    let shoulder_y = center.y - size * 0.30;
    let mid_y = center.y + size * 0.08;
    let bottom_y = center.y + size * 0.50;

    let outline = vec![
        Pos2::new(center.x, top_y),
        Pos2::new(center.x + half_w, shoulder_y),
        Pos2::new(center.x + half_w * 0.92, mid_y),
        Pos2::new(center.x, bottom_y),
        Pos2::new(center.x - half_w * 0.92, mid_y),
        Pos2::new(center.x - half_w, shoulder_y),
    ];

    let fill =
        Color32::from_rgba_unmultiplied(accent_color.r(), accent_color.g(), accent_color.b(), 42);
    let stroke_w = (size * 0.08).clamp(1.3, 2.4);
    painter.add(Shape::convex_polygon(
        outline,
        fill,
        Stroke::new(stroke_w, accent_color),
    ));

    // Inner verification checkmark inside the shield.
    let ck_left = Pos2::new(center.x - half_w * 0.36, center.y + size * 0.02);
    let ck_mid = Pos2::new(center.x - half_w * 0.06, center.y + size * 0.22);
    let ck_right = Pos2::new(center.x + half_w * 0.42, center.y - size * 0.16);
    painter.line_segment([ck_left, ck_mid], Stroke::new(stroke_w, accent_color));
    painter.line_segment([ck_mid, ck_right], Stroke::new(stroke_w, accent_color));
}

/// Paints a dashed rectangular outline directly with `painter` (for pinned zone overlays).
pub fn draw_dashed_rect(
    painter: &egui::Painter,
    rect: Rect,
    stroke: Stroke,
    dash_len: f32,
    gap_len: f32,
) {
    let corners = [
        rect.left_top(),
        rect.right_top(),
        rect.right_bottom(),
        rect.left_bottom(),
    ];
    for edge in 0..4 {
        let a = corners[edge];
        let b = corners[(edge + 1) % 4];
        let delta = b - a;
        let total = delta.length();
        if total < 1.0 {
            continue;
        }
        let dir = delta / total;
        let step = (dash_len + gap_len).max(2.0);
        let mut dist = 0.0;
        while dist < total {
            let end = (dist + dash_len).min(total);
            painter.line_segment([a + dir * dist, a + dir * end], stroke);
            dist += step;
        }
    }
}

/// Paints a 60-sample detection latency sparkline with translucent area fill and a budget guide.
pub fn latency_sparkline(ui: &mut Ui, samples: &VecDeque<f32>, budget_ms: f32) {
    let width = ui.available_width().max(120.0);
    let height = 52.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let painter = ui.painter();

    painter.rect(
        rect,
        CornerRadius::same(7),
        BG_TRACK,
        Stroke::new(1.0_f32, BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let inner = rect.shrink2(Vec2::new(6.0, 6.0));
    if inner.width() <= 4.0 || inner.height() <= 4.0 {
        return;
    }

    let max_sample = samples.iter().copied().fold(0.0_f32, f32::max);
    let y_max = max_sample.max(budget_ms * 1.35).max(60.0);

    // Horizontal budget guide line.
    let budget_t = (budget_ms / y_max).clamp(0.0, 1.0);
    let budget_y = inner.bottom() - budget_t * inner.height();
    let guide_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(148, 163, 184, 58));
    let mut x = inner.left();
    while x < inner.right() {
        let x_end = (x + 4.0).min(inner.right());
        painter.line_segment(
            [Pos2::new(x, budget_y), Pos2::new(x_end, budget_y)],
            guide_stroke,
        );
        x += 8.0;
    }
    painter.text(
        Pos2::new(inner.right() - 2.0, (budget_y - 2.0).max(inner.top() + 8.0)),
        egui::Align2::RIGHT_BOTTOM,
        format!("{budget_ms:.0}ms"),
        FontId::new(9.5, FontFamily::Monospace),
        TEXT_MUTED,
    );

    if samples.len() < 2 {
        painter.text(
            inner.center(),
            egui::Align2::CENTER_CENTER,
            "Collecting samples...",
            FontId::new(10.5, FontFamily::Proportional),
            TEXT_MUTED,
        );
        return;
    }

    let latest = samples.back().copied().unwrap_or(0.0);
    let line_color = if latest > 150.0 {
        TONE_PANIC.fg
    } else if latest >= 50.0 {
        TONE_REDACTING.fg
    } else {
        ACCENT_SKY
    };
    let area_fill =
        Color32::from_rgba_unmultiplied(line_color.r(), line_color.g(), line_color.b(), 34);

    let count = samples.len();
    let x_step = inner.width() / (count - 1).max(1) as f32;
    let mut points: Vec<Pos2> = Vec::with_capacity(count);
    for (idx, &val) in samples.iter().enumerate() {
        let norm = (val.max(0.0) / y_max).clamp(0.0, 1.0);
        let px = inner.left() + idx as f32 * x_step;
        let py = inner.bottom() - norm * inner.height();
        points.push(Pos2::new(px, py));
    }

    // Per-segment trapezoids guarantee convex polygons for crisp translucent area fill.
    for pair in points.windows(2) {
        let p0 = pair[0];
        let p1 = pair[1];
        let quad = vec![
            p0,
            p1,
            Pos2::new(p1.x, inner.bottom()),
            Pos2::new(p0.x, inner.bottom()),
        ];
        painter.add(Shape::convex_polygon(quad, area_fill, Stroke::NONE));
    }

    painter.add(Shape::line(
        points.clone(),
        Stroke::new(1.6_f32, line_color),
    ));

    if let Some(&last_pt) = points.last() {
        let glow =
            Color32::from_rgba_unmultiplied(line_color.r(), line_color.g(), line_color.b(), 72);
        painter.circle_filled(last_pt, 4.5, glow);
        painter.circle_filled(last_pt, 2.3, line_color);
    }
}
