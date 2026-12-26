#[cfg(feature = "gui")]
use std::collections::VecDeque;
#[cfg(feature = "gui")]
use std::time::{Duration, Instant};

#[cfg(feature = "gui")]
use doblur_core::{DetectionCategory, MaskStyle, PanicMode, Rect, RedactionBox, RedactionMetadata};
#[cfg(feature = "gui")]
use eframe::egui::{
    self, Align, Color32, CornerRadius, CursorIcon, FontId, Frame, Layout, Margin, Pos2, RichText,
    Sense, Stroke, StrokeKind, Vec2,
};
#[cfg(feature = "gui")]
use zeroize::{Zeroize, Zeroizing};

#[cfg(feature = "gui")]
use crate::config::{AppConfig, MaskStyleArg, NotificationCorner, ProfileName};
#[cfg(feature = "gui")]
use crate::hotkey::GlobalPanicHotkey;
#[cfg(feature = "gui")]
use crate::session::LiveSession;
#[cfg(feature = "gui")]
use crate::theme::{self, StatusTone};
#[cfg(feature = "gui")]
use crate::tray::{TrayIndicator, TrayStatus};

#[cfg(feature = "gui")]
const INSPECTOR_WIDTH: f32 = 312.0;
#[cfg(feature = "gui")]
const LATENCY_HISTORY_LEN: usize = 60;
#[cfg(feature = "gui")]
const MIN_PINNED_ZONE_PX: i32 = 16;

/// Launches the zero-setup native `eframe`/`egui` Live Preview Window showing the exact
/// redacted video feed, real-time status telemetry, interactive pinned-zone controls,
/// live profile/mask/blocklist controls, self-check tester, and instant Freeze/Panic buttons.
#[cfg(feature = "gui")]
pub fn run_preview_window(session: LiveSession) -> anyhow::Result<()> {
    let panic_hotkey = GlobalPanicHotkey::register(
        Some(&session.panic_hotkey),
        session.panic_controller.clone(),
    );
    let tray = TrayIndicator::start(TrayStatus::ActiveClean, session.panic_controller.clone());

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("doblur — Zero-Flash Local Privacy Shield")
            .with_inner_size([1240.0, 760.0])
            .with_min_inner_size([760.0, 480.0]),
        ..Default::default()
    };

    eframe::run_native(
        "doblur",
        native_options,
        Box::new(move |cc| {
            theme::apply_studio_theme(&cc.egui_ctx);
            Ok(Box::new(PreviewApp::new(session, panic_hotkey, tray)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("GUI runtime error: {e}"))
}

#[cfg(feature = "gui")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResizeCorner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

#[cfg(feature = "gui")]
#[derive(Debug, Clone, Copy)]
enum ZoneDrag {
    Move {
        index: usize,
        orig: Rect,
        start_pos: Pos2,
    },
    Resize {
        index: usize,
        corner: ResizeCorner,
        orig: Rect,
        start_pos: Pos2,
    },
}

#[cfg(feature = "gui")]
#[derive(Debug, Clone)]
struct CanaryReport {
    passed: usize,
    total: usize,
    preview_lines: Vec<String>,
}

#[cfg(feature = "gui")]
struct PreviewApp {
    session: LiveSession,
    _panic_hotkey: GlobalPanicHotkey,
    tray: TrayIndicator,
    texture: Option<egui::TextureHandle>,
    last_uploaded_epoch: Option<(u64, u32, u32)>,

    // Live telemetry
    last_meta: RedactionMetadata,
    last_boxes: Vec<RedactionBox>,
    frame_times: VecDeque<Instant>,
    latency_samples: VecDeque<f32>,
    measured_fps: f32,
    display_fps: f32,
    display_latency_ms: f32,
    last_hud_refresh: Instant,

    // UI layout & overlays
    inspector_open: bool,
    show_guides: bool,
    draw_mode: bool,
    drag_start: Option<Pos2>,
    zone_drag: Option<ZoneDrag>,
    hovered_zone_inspector: Option<usize>,
    hovered_zone_canvas: Option<usize>,

    // Pinned zones persistence
    pinned_dirty: bool,
    pinned_toast: Option<(String, bool, Instant)>,

    // Profile / quick controls feedback
    profile_error: Option<String>,

    // Custom blocklist quick-add (input zeroized in RAM)
    blocklist_input: Zeroizing<String>,
    reveal_blocklist: bool,
    blocklist_dirty: bool,
    blocklist_toast: Option<(String, bool, Instant)>,

    // Self-Check & Rule Tester modal (input zeroized immediately on close)
    self_check_open: bool,
    self_check_input: Zeroizing<String>,
    canary_report: Option<CanaryReport>,
}

#[cfg(feature = "gui")]
impl PreviewApp {
    fn new(session: LiveSession, panic_hotkey: GlobalPanicHotkey, tray: TrayIndicator) -> Self {
        Self {
            session,
            _panic_hotkey: panic_hotkey,
            tray,
            texture: None,
            last_uploaded_epoch: None,
            last_meta: RedactionMetadata::default(),
            last_boxes: Vec::new(),
            frame_times: VecDeque::with_capacity(64),
            latency_samples: VecDeque::with_capacity(LATENCY_HISTORY_LEN),
            measured_fps: 0.0,
            display_fps: 0.0,
            display_latency_ms: 0.0,
            last_hud_refresh: Instant::now(),
            inspector_open: true,
            show_guides: true,
            draw_mode: false,
            drag_start: None,
            zone_drag: None,
            hovered_zone_inspector: None,
            hovered_zone_canvas: None,
            pinned_dirty: false,
            pinned_toast: None,
            profile_error: None,
            blocklist_input: Zeroizing::new(String::new()),
            reveal_blocklist: false,
            blocklist_dirty: false,
            blocklist_toast: None,
            self_check_open: false,
            self_check_input: Zeroizing::new(String::new()),
            canary_report: None,
        }
    }

    fn close_self_check_modal(&mut self) {
        self.self_check_open = false;
        self.self_check_input.zeroize();
        self.canary_report = None;
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Panic Blackout shortcut works even if an input box has keyboard focus.
        let panic_pressed = ctx.input(|i| {
            i.modifiers.shift
                && (i.modifiers.ctrl || i.modifiers.mac_cmd)
                && i.key_pressed(egui::Key::P)
        });
        if panic_pressed {
            self.session
                .panic_controller
                .toggle_mode(PanicMode::Blackout);
        }

        // Esc closes Self-Check modal (wiping input) or cancels Pin Mask draw mode.
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.self_check_open {
                self.close_self_check_modal();
            } else if self.draw_mode {
                self.draw_mode = false;
                self.drag_start = None;
            } else if self.zone_drag.is_some() {
                self.zone_drag = None;
            }
        }

        if ctx.wants_keyboard_input() {
            return;
        }

        let (m_pressed, i_pressed, h_pressed) = ctx.input(|i| {
            let no_mods = !i.modifiers.ctrl && !i.modifiers.alt && !i.modifiers.command;
            if !no_mods {
                return (false, false, false);
            }
            (
                i.key_pressed(egui::Key::M),
                i.key_pressed(egui::Key::I),
                i.key_pressed(egui::Key::H),
            )
        });

        if m_pressed {
            self.draw_mode = !self.draw_mode;
            self.drag_start = None;
            self.zone_drag = None;
        }
        if i_pressed {
            self.inspector_open = !self.inspector_open;
        }
        if h_pressed {
            self.show_guides = !self.show_guides;
        }
    }

    fn drain_preview_frames(&mut self, ctx: &egui::Context) {
        let mut latest = None;
        while let Ok(pkt) = self.session.preview_rx.try_recv() {
            if let Some(mut prev) = latest.replace(pkt) {
                prev.take_rgba_into_pool(&self.session.preview_buf_return_tx);
            }
        }

        let Some(mut pkt) = latest else {
            return;
        };

        let now = Instant::now();
        self.frame_times.push_back(now);
        while let Some(&front) = self.frame_times.front() {
            if now.saturating_duration_since(front).as_secs_f32() > 1.0 {
                self.frame_times.pop_front();
            } else {
                break;
            }
        }
        self.measured_fps = self.frame_times.len() as f32;
        self.last_meta = pkt.metadata;
        self.last_boxes = pkt.boxes.clone();

        if self.latency_samples.len() >= LATENCY_HISTORY_LEN {
            self.latency_samples.pop_front();
        }
        self.latency_samples
            .push_back(pkt.metadata.detect_latency_ms.max(0.0));

        if now.saturating_duration_since(self.last_hud_refresh) >= Duration::from_millis(350) {
            self.display_fps = self.measured_fps;
            self.display_latency_ms = pkt.metadata.detect_latency_ms;
            self.last_hud_refresh = now;
        }

        let expected_bytes = (pkt.width as usize)
            .saturating_mul(pkt.height as usize)
            .saturating_mul(4);
        let can_skip_upload = self.texture.is_some()
            && pkt.metadata.render_epoch != 0
            && self.last_uploaded_epoch == Some((pkt.metadata.render_epoch, pkt.width, pkt.height));

        if !can_skip_upload && expected_bytes > 0 && pkt.rgba.len() >= expected_bytes {
            let color_img = egui::ColorImage::from_rgba_unmultiplied(
                [pkt.width as usize, pkt.height as usize],
                &pkt.rgba[..expected_bytes],
            );
            if let Some(ref mut tex) = self.texture {
                tex.set(color_img, egui::TextureOptions::LINEAR);
            } else {
                self.texture = Some(ctx.load_texture(
                    "doblur-live-feed",
                    color_img,
                    egui::TextureOptions::LINEAR,
                ));
            }
            self.last_uploaded_epoch = if pkt.metadata.render_epoch != 0 {
                Some((pkt.metadata.render_epoch, pkt.width, pkt.height))
            } else {
                None
            };
        }

        pkt.take_rgba_into_pool(&self.session.preview_buf_return_tx);
    }

    fn current_status(&self) -> (TrayStatus, StatusTone, String, bool) {
        let panic_active = self.session.panic_controller.is_active();
        let panic_mode = self.session.panic_controller.mode();
        if panic_active && panic_mode == PanicMode::FreezeSafeFrame {
            (
                TrayStatus::PanicOrShield,
                theme::TONE_FROZEN,
                "STREAM FROZEN".to_string(),
                true,
            )
        } else if panic_active {
            (
                TrayStatus::PanicOrShield,
                theme::TONE_PANIC,
                "PANIC BLACKOUT".to_string(),
                true,
            )
        } else if self.last_meta.fail_closed {
            (
                TrayStatus::FailClosed,
                theme::TONE_FAIL_CLOSED,
                "FAIL-CLOSED".to_string(),
                true,
            )
        } else if self.last_meta.redaction_count > 0 {
            (
                TrayStatus::Redacting,
                theme::TONE_REDACTING,
                format!("REDACTING · {}", self.last_meta.redaction_count),
                true,
            )
        } else {
            (
                TrayStatus::ActiveClean,
                theme::TONE_CLEAN,
                "SHIELD ACTIVE".to_string(),
                false,
            )
        }
    }

    fn render_top_bar(
        &mut self,
        ctx: &egui::Context,
        tone: StatusTone,
        status_label: &str,
        pulsing: bool,
    ) {
        let panic_active = self.session.panic_controller.is_active();
        let panic_mode = self.session.panic_controller.mode();
        let is_frozen = panic_active && panic_mode == PanicMode::FreezeSafeFrame;
        let is_blackout = panic_active && panic_mode == PanicMode::Blackout;
        let active_profile = self.session.current_profile();

        let top_frame = Frame::new()
            .fill(theme::BG_CHROME)
            .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
            .inner_margin(Margin::symmetric(14, 9));

        egui::TopBottomPanel::top("doblur_top_bar")
            .exact_height(50.0)
            .frame(top_frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    // Left cluster: vector shield emblem + wordmark + profile pill + status pill
                    let (shield_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(22.0), Sense::hover());
                    theme::draw_shield_icon(ui.painter(), shield_rect.center(), 20.0, tone.fg);

                    ui.label(
                        RichText::new("doblur")
                            .size(15.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );

                    theme::subtle_badge(
                        ui,
                        profile_badge_label(active_profile),
                        theme::TEXT_SECONDARY,
                        theme::BG_ELEVATED,
                        theme::BORDER_SUBTLE,
                    );

                    theme::status_pill(ui, tone.fg, tone.fill, tone.border, pulsing, status_label);

                    ui.add_space(6.0);

                    // Center cluster: compact monospace telemetry badges
                    let latency_color = if self.display_latency_ms > 150.0 {
                        theme::TONE_PANIC.fg
                    } else if self.display_latency_ms >= 50.0 {
                        theme::TONE_REDACTING.fg
                    } else {
                        theme::TONE_CLEAN.fg
                    };

                    Frame::new()
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.label(
                                    RichText::new(format!("{:.0} FPS", self.display_fps))
                                        .monospace()
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                                ui.label(RichText::new("·").color(theme::TEXT_MUTED));
                                ui.label(
                                    RichText::new(format!("{:.0} ms", self.display_latency_ms))
                                        .monospace()
                                        .size(11.5)
                                        .strong()
                                        .color(latency_color),
                                );
                                ui.label(RichText::new("·").color(theme::TEXT_MUTED));
                                ui.label(
                                    RichText::new(format!(
                                        "{} ms buf",
                                        self.session.buffer_delay_ms
                                    ))
                                    .monospace()
                                    .size(11.5)
                                    .color(theme::TEXT_SECONDARY),
                                );
                            });
                        });

                    if self.session.allowlist_count > 0 {
                        theme::subtle_badge(
                            ui,
                            &format!("ALLOWLIST ({})", self.session.allowlist_count),
                            theme::ACCENT_SKY,
                            theme::ACCENT_SKY_FILL,
                            theme::ACCENT_SKY_BORDER,
                        );
                    }

                    // Right cluster: distinct PANIC, Freeze, Inspector, Test, + Pin
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;

                        let hk = if self.session.panic_hotkey.trim().is_empty() {
                            "Ctrl+Shift+P"
                        } else {
                            self.session.panic_hotkey.as_str()
                        };

                        // Distinct PANIC / RESUME button
                        let (panic_text, panic_bg) = if is_blackout {
                            ("RESUME", theme::BTN_RESUME_BG)
                        } else {
                            ("PANIC", theme::BTN_PANIC_BG)
                        };
                        let panic_btn = egui::Button::new(
                            RichText::new(panic_text)
                                .size(12.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(panic_bg)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(7))
                        .min_size(Vec2::new(76.0, 28.0));
                        if ui
                            .add(panic_btn)
                            .on_hover_text(format!("Toggle Panic Blackout ({hk})"))
                            .clicked()
                        {
                            self.session
                                .panic_controller
                                .toggle_mode(PanicMode::Blackout);
                        }

                        // Distinct Freeze / Resume button
                        let (freeze_text, freeze_fill, freeze_border, freeze_fg) = if is_frozen {
                            (
                                "Resume",
                                theme::BTN_FREEZE_BG,
                                theme::ACCENT_SKY,
                                Color32::WHITE,
                            )
                        } else {
                            (
                                "Freeze",
                                theme::TONE_FROZEN.fill,
                                theme::TONE_FROZEN.border,
                                theme::TONE_FROZEN.fg,
                            )
                        };
                        let freeze_btn = egui::Button::new(
                            RichText::new(freeze_text)
                                .size(12.0)
                                .strong()
                                .color(freeze_fg),
                        )
                        .fill(freeze_fill)
                        .stroke(Stroke::new(1.0_f32, freeze_border))
                        .corner_radius(CornerRadius::same(7))
                        .min_size(Vec2::new(72.0, 28.0));
                        if ui
                            .add(freeze_btn)
                            .on_hover_text("Hold output on the last verified safe frame")
                            .clicked()
                        {
                            self.session
                                .panic_controller
                                .toggle_mode(PanicMode::FreezeSafeFrame);
                        }

                        // Inspector toggle (I)
                        let insp_btn =
                            egui::Button::new(RichText::new("Inspector").size(12.0).color(
                                if self.inspector_open {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_SECONDARY
                                },
                            ))
                            .fill(if self.inspector_open {
                                theme::BG_ELEVATED
                            } else {
                                theme::BG_CARD
                            })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if self.inspector_open {
                                    theme::BORDER_STRONG
                                } else {
                                    theme::BORDER_SUBTLE
                                },
                            ))
                            .corner_radius(CornerRadius::same(7))
                            .min_size(Vec2::new(74.0, 28.0));
                        if ui
                            .add(insp_btn)
                            .on_hover_text("Toggle Inspector drawer (I)")
                            .clicked()
                        {
                            self.inspector_open = !self.inspector_open;
                        }

                        // Test (Self-Check modal)
                        let test_btn = egui::Button::new(RichText::new("Test").size(12.0).color(
                            if self.self_check_open {
                                theme::ACCENT_SKY
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        ))
                        .fill(if self.self_check_open {
                            theme::ACCENT_SKY_FILL
                        } else {
                            theme::BG_CARD
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if self.self_check_open {
                                theme::ACCENT_SKY_BORDER
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(7))
                        .min_size(Vec2::new(54.0, 28.0));
                        if ui
                            .add(test_btn)
                            .on_hover_text("Open Self-Check Canary & Rule Tester")
                            .clicked()
                        {
                            if self.self_check_open {
                                self.close_self_check_modal();
                            } else {
                                self.self_check_open = true;
                            }
                        }

                        // + Pin toggle (M)
                        let pin_btn = egui::Button::new(
                            RichText::new(if self.draw_mode {
                                "Drawing..."
                            } else {
                                "+ Pin"
                            })
                            .size(12.0)
                            .strong()
                            .color(if self.draw_mode {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            }),
                        )
                        .fill(if self.draw_mode {
                            theme::BTN_FREEZE_BG
                        } else {
                            theme::BG_CARD
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if self.draw_mode {
                                theme::ACCENT_SKY
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(7))
                        .min_size(Vec2::new(66.0, 28.0));
                        if ui
                            .add(pin_btn)
                            .on_hover_text("Draw a permanent pinned mask zone (M)")
                            .clicked()
                        {
                            self.draw_mode = !self.draw_mode;
                            self.drag_start = None;
                            self.zone_drag = None;
                        }
                    });
                });
            });

        // Persistent Missing-OCR warning strip (ONLY shown when `!session.ocr_active`)
        if !self.session.ocr_active {
            let warn_frame = Frame::new()
                .fill(theme::TONE_REDACTING.fill)
                .stroke(Stroke::new(1.0_f32, theme::TONE_REDACTING.border))
                .inner_margin(Margin::symmetric(14, 5));
            egui::TopBottomPanel::top("doblur_missing_ocr_strip")
                .frame(warn_frame)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("⚠")
                                .size(12.5)
                                .strong()
                                .color(theme::TONE_REDACTING.fg),
                        );
                        ui.label(
                            RichText::new(
                                "OCR MODELS MISSING — Only sensitive apps & pinned zones are redacted. Run: doblur models download",
                            )
                            .size(11.5)
                            .strong()
                            .color(theme::TONE_REDACTING.fg),
                        );
                    });
                });
        }
    }

    fn render_inspector(&mut self, ctx: &egui::Context) {
        if !self.inspector_open {
            return;
        }

        let panel_frame = Frame::new()
            .fill(theme::BG_CHROME)
            .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
            .inner_margin(Margin::symmetric(10, 10));

        egui::SidePanel::right("doblur_inspector")
            .exact_width(INSPECTOR_WIDTH)
            .resizable(false)
            .frame(panel_frame)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 10.0;
                        self.render_quick_controls_card(ui);
                        self.render_live_redactions_card(ui);
                        self.render_pinned_zones_card(ui);
                        self.render_blocklist_card(ui);
                        self.render_telemetry_card(ui);
                        self.render_shortcuts_card(ui);
                    });
            });
    }

    fn render_quick_controls_card(&mut self, ui: &mut egui::Ui) {
        let active_profile = self.session.current_profile();
        let current_mask = self.session.current_mask_style();
        let (mut notif_enabled, notif_corner) = self.session.current_notification_state();

        theme::card(ui, "Quick Controls", None, |ui| {
            // 1. Profile Switcher
            ui.label(
                RichText::new("Security Profile")
                    .size(11.5)
                    .color(theme::TEXT_SECONDARY),
            );
            Frame::new()
                .fill(theme::BG_TRACK)
                .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(3))
                .show(ui, |ui| {
                    let seg_w = ((ui.available_width() - 9.0) / 4.0).max(52.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for (prof, label) in [
                            (ProfileName::Dev, "Dev"),
                            (ProfileName::Streamer, "Stream"),
                            (ProfileName::Strict, "Strict"),
                            (ProfileName::AiAgent, "AI Agent"),
                        ] {
                            let selected = active_profile == prof;
                            if theme::segment_button(ui, label, selected, seg_w).clicked()
                                && !selected
                            {
                                match self.session.switch_profile(prof) {
                                    Ok(()) => {
                                        self.profile_error = None;
                                    }
                                    Err(err) => {
                                        self.profile_error =
                                            Some(format!("Profile switch failed: {err}"));
                                    }
                                }
                            }
                        }
                    });
                });

            if let Some(ref err_msg) = self.profile_error {
                ui.label(
                    RichText::new(err_msg)
                        .size(11.0)
                        .color(theme::TONE_PANIC.fg),
                );
            }

            ui.add_space(4.0);

            // 2. Mask Style Switcher
            ui.label(
                RichText::new("Mask Style")
                    .size(11.5)
                    .color(theme::TEXT_SECONDARY),
            );
            let active_mask_idx = match current_mask {
                MaskStyle::SolidLabel { .. } => 0,
                MaskStyle::Solid { .. } => 1,
                MaskStyle::Pixelate { .. } => 2,
                MaskStyle::Blur { .. } => 3,
            };
            Frame::new()
                .fill(theme::BG_TRACK)
                .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(3))
                .show(ui, |ui| {
                    let seg_w = ((ui.available_width() - 9.0) / 4.0).max(52.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for (idx, (arg, label)) in [
                            (MaskStyleArg::SolidLabel, "Solid+Tag"),
                            (MaskStyleArg::Solid, "Solid"),
                            (MaskStyleArg::Pixelate, "Pixelate"),
                            (MaskStyleArg::Blur, "Blur"),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let selected = active_mask_idx == idx;
                            if theme::segment_button(ui, label, selected, seg_w).clicked()
                                && !selected
                            {
                                self.session.set_mask_style_arg(arg);
                            }
                        }
                    });
                });

            // Inline security warning banner whenever reversible style is chosen
            if let Some(warning) = current_mask.security_warning() {
                ui.add_space(2.0);
                Frame::new()
                    .fill(theme::TONE_REDACTING.fill)
                    .stroke(Stroke::new(1.0_f32, theme::TONE_REDACTING.border))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(warning)
                                .size(11.0)
                                .color(theme::TONE_REDACTING.fg),
                        );
                    });
            }

            ui.add_space(4.0);

            // 3. Notification Shield
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut notif_enabled, "Mask OS Notifications")
                    .changed()
                {
                    self.session
                        .set_notification_mask(notif_enabled, notif_corner);
                }
            });

            Frame::new()
                .fill(theme::BG_TRACK)
                .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(3))
                .show(ui, |ui| {
                    let seg_w = ((ui.available_width() - 9.0) / 4.0).max(52.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for (corner, label) in [
                            (NotificationCorner::TopLeft, "TL"),
                            (NotificationCorner::TopRight, "TR"),
                            (NotificationCorner::BottomLeft, "BL"),
                            (NotificationCorner::BottomRight, "BR"),
                        ] {
                            let selected = notif_corner == corner;
                            if theme::segment_button(ui, label, selected, seg_w).clicked() {
                                self.session.set_notification_mask(true, corner);
                            }
                        }
                    });
                });
        });
    }

    fn render_live_redactions_card(&mut self, ui: &mut egui::Ui) {
        let active_count = self.last_boxes.len();
        let badge_text = format!("{active_count}");
        let badge_color = if active_count > 0 {
            theme::TONE_REDACTING.fg
        } else {
            theme::TONE_CLEAN.fg
        };

        theme::card(
            ui,
            "Live Redactions",
            Some((badge_text.as_str(), badge_color)),
            |ui| {
                if self.last_boxes.is_empty() {
                    ui.horizontal(|ui| {
                        let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_r.center(), 3.2, theme::TONE_CLEAN.fg);
                        ui.label(
                            RichText::new("No secrets detected in frame")
                                .size(12.0)
                                .color(theme::TONE_CLEAN.fg),
                        );
                    });
                } else {
                    let grouped = group_live_boxes(&self.last_boxes);
                    for (label, count) in grouped {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(label).size(12.0).color(theme::TEXT_PRIMARY));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                theme::subtle_badge(
                                    ui,
                                    &count.to_string(),
                                    theme::TONE_REDACTING.fg,
                                    theme::TONE_REDACTING.fill,
                                    theme::TONE_REDACTING.border,
                                );
                            });
                        });
                    }
                }

                ui.add_space(4.0);
                ui.separator();
                ui.add_space(2.0);

                // Privacy-safe Session Audit counters (zero secret text!)
                let snap = self.session.audit_counters.snapshot();
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("SESSION AUDIT")
                            .size(10.0)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let reset_btn = egui::Button::new(
                            RichText::new("Reset")
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        )
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(5))
                        .min_size(Vec2::new(42.0, 20.0));
                        if ui.add(reset_btn).clicked() {
                            self.session.audit_counters.reset();
                        }
                    });
                });

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{} frames masked", snap.frames_redacted))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.label(RichText::new("·").color(theme::TEXT_MUTED));
                    ui.label(
                        RichText::new(format!("{} fail-closed", snap.fail_closed_events))
                            .monospace()
                            .size(11.0)
                            .color(if snap.fail_closed_events > 0 {
                                theme::TONE_FAIL_CLOSED.fg
                            } else {
                                theme::TEXT_MUTED
                            }),
                    );
                });

                let mut top_groups = group_audit_counts(&snap.counts);
                top_groups.sort_by_key(|a| std::cmp::Reverse(a.1));
                if !top_groups.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                        for (name, count) in top_groups.into_iter().take(4) {
                            theme::subtle_badge(
                                ui,
                                &format!("{name}: {count}"),
                                theme::TEXT_SECONDARY,
                                theme::BG_TRACK,
                                theme::BORDER_SUBTLE,
                            );
                        }
                    });
                }
            },
        );
    }

    fn render_pinned_zones_card(&mut self, ui: &mut egui::Ui) {
        let zones: Vec<Rect> = self
            .session
            .pinned_regions
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let count_str = format!("{}", zones.len());
        let badge_color = if zones.is_empty() {
            theme::TEXT_MUTED
        } else {
            theme::ACCENT_SKY
        };

        self.hovered_zone_inspector = None;
        let mut delete_idx: Option<usize> = None;

        theme::card(
            ui,
            "Pinned Mask Zones",
            Some((count_str.as_str(), badge_color)),
            |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    let draw_btn = egui::Button::new(
                        RichText::new(if self.draw_mode { "Cancel" } else { "+ Draw" })
                            .size(11.5)
                            .strong()
                            .color(if self.draw_mode {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            }),
                    )
                    .fill(if self.draw_mode {
                        theme::BTN_FREEZE_BG
                    } else {
                        theme::BG_ELEVATED
                    })
                    .corner_radius(CornerRadius::same(6));
                    if ui.add(draw_btn).clicked() {
                        self.draw_mode = !self.draw_mode;
                        self.drag_start = None;
                        self.zone_drag = None;
                    }

                    let save_label = if self.pinned_dirty {
                        "● Save"
                    } else {
                        "Save"
                    };
                    let save_btn =
                        egui::Button::new(RichText::new(save_label).size(11.5).strong().color(
                            if self.pinned_dirty {
                                theme::ACCENT_SKY
                            } else {
                                theme::TEXT_SECONDARY
                            },
                        ))
                        .fill(if self.pinned_dirty {
                            theme::ACCENT_SKY_FILL
                        } else {
                            theme::BG_TRACK
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if self.pinned_dirty {
                                theme::ACCENT_SKY_BORDER
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(6));
                    if ui.add(save_btn).clicked() {
                        let res = AppConfig::save_pinned_regions(&self.session.config_path, &zones);
                        match res {
                            Ok(()) => {
                                self.pinned_dirty = false;
                                self.pinned_toast =
                                    Some(("Saved".to_string(), true, Instant::now()));
                            }
                            Err(err) => {
                                self.pinned_toast =
                                    Some((format!("Err: {err}"), false, Instant::now()));
                            }
                        }
                    }

                    if !zones.is_empty() {
                        let clear_btn = egui::Button::new(
                            RichText::new("Clear")
                                .size(11.5)
                                .color(theme::TEXT_SECONDARY),
                        )
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(6));
                        if ui.add(clear_btn).clicked() {
                            if let Ok(mut g) = self.session.pinned_regions.write() {
                                g.clear();
                                self.pinned_dirty = true;
                            }
                        }
                    }

                    if let Some((ref msg, ok, ts)) = self.pinned_toast {
                        if ts.elapsed() < Duration::from_millis(2500) {
                            ui.label(RichText::new(msg).size(11.0).strong().color(if ok {
                                theme::TONE_CLEAN.fg
                            } else {
                                theme::TONE_PANIC.fg
                            }));
                        }
                    }
                });

                if zones.is_empty() {
                    ui.label(
                        RichText::new("Press M or click + Draw, then drag on the preview.")
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                    );
                } else {
                    for (idx, rect) in zones.iter().enumerate() {
                        let is_hovered = self.hovered_zone_canvas == Some(idx);
                        let row_resp = Frame::new()
                            .fill(if is_hovered {
                                theme::ACCENT_SKY_FILL
                            } else {
                                theme::BG_TRACK
                            })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if is_hovered {
                                    theme::ACCENT_SKY_BORDER
                                } else {
                                    theme::BORDER_SUBTLE
                                },
                            ))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(8, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "#{} · {}×{} @ ({}, {})",
                                            idx + 1,
                                            rect.width,
                                            rect.height,
                                            rect.x,
                                            rect.y
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        let del_btn = egui::Button::new(
                                            RichText::new("×")
                                                .size(12.5)
                                                .strong()
                                                .color(theme::TEXT_SECONDARY),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(Stroke::NONE)
                                        .min_size(Vec2::new(20.0, 18.0));
                                        if ui
                                            .add(del_btn)
                                            .on_hover_text("Remove pinned zone")
                                            .clicked()
                                        {
                                            delete_idx = Some(idx);
                                        }
                                    });
                                });
                            })
                            .response;

                        if row_resp.hovered() {
                            self.hovered_zone_inspector = Some(idx);
                        }
                    }
                }
            },
        );

        if let Some(idx) = delete_idx {
            if let Ok(mut g) = self.session.pinned_regions.write() {
                if idx < g.len() {
                    g.remove(idx);
                    self.pinned_dirty = true;
                }
            }
        }
    }

    fn render_blocklist_card(&mut self, ui: &mut egui::Ui) {
        let words = self.session.current_blocklist();
        let count_str = format!("{}", words.len());
        let badge_color = if words.is_empty() {
            theme::TEXT_MUTED
        } else {
            theme::ACCENT_SKY
        };

        let mut word_to_remove: Option<String> = None;

        theme::card(
            ui,
            "Custom Blocklist",
            Some((count_str.as_str(), badge_color)),
            |ui| {
                let mut submit_add = false;
                ui.horizontal(|ui| {
                    let input_w = (ui.available_width() - 56.0).max(120.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut *self.blocklist_input)
                            .desired_width(input_w)
                            .hint_text("Add secret word / client / domain..."),
                    );
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        submit_add = true;
                    }
                    let add_btn = egui::Button::new(
                        RichText::new("+ Add")
                            .size(11.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_ELEVATED)
                    .corner_radius(CornerRadius::same(6))
                    .min_size(Vec2::new(48.0, 24.0));
                    if ui.add(add_btn).clicked() {
                        submit_add = true;
                    }
                });

                if submit_add {
                    let candidate = self.blocklist_input.trim().to_string();
                    self.blocklist_input.zeroize();
                    if !candidate.is_empty() {
                        match self.session.add_blocklist_word(candidate) {
                            Ok(()) => {
                                self.blocklist_dirty = true;
                                self.blocklist_toast =
                                    Some(("Added".to_string(), true, Instant::now()));
                            }
                            Err(err) => {
                                self.blocklist_toast =
                                    Some((format!("Err: {err}"), false, Instant::now()));
                            }
                        }
                    }
                }

                // Privacy-by-default summary: hide raw custom terms unless user explicitly reveals
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if words.is_empty() {
                            "0 custom rules active".to_string()
                        } else if self.reveal_blocklist {
                            format!("{} custom rule(s) visible", words.len())
                        } else {
                            format!("{} custom rule(s) active (hidden)", words.len())
                        })
                        .size(11.5)
                        .color(theme::TEXT_SECONDARY),
                    );
                });

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    if !words.is_empty() {
                        let toggle_label = if self.reveal_blocklist {
                            "Hide"
                        } else {
                            "Show / Manage"
                        };
                        let rev_btn = egui::Button::new(
                            RichText::new(toggle_label)
                                .size(11.0)
                                .color(theme::TEXT_SECONDARY),
                        )
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(6));
                        if ui.add(rev_btn).clicked() {
                            self.reveal_blocklist = !self.reveal_blocklist;
                        }
                    }

                    if !words.is_empty() || self.blocklist_dirty {
                        let save_lbl = if self.blocklist_dirty {
                            "● Save"
                        } else {
                            "Save"
                        };
                        let save_btn =
                            egui::Button::new(RichText::new(save_lbl).size(11.0).strong().color(
                                if self.blocklist_dirty {
                                    theme::ACCENT_SKY
                                } else {
                                    theme::TEXT_SECONDARY
                                },
                            ))
                            .fill(if self.blocklist_dirty {
                                theme::ACCENT_SKY_FILL
                            } else {
                                theme::BG_TRACK
                            })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if self.blocklist_dirty {
                                    theme::ACCENT_SKY_BORDER
                                } else {
                                    theme::BORDER_SUBTLE
                                },
                            ))
                            .corner_radius(CornerRadius::same(6));
                        if ui.add(save_btn).clicked() {
                            let latest = self.session.current_blocklist();
                            match AppConfig::save_custom_blocklist(
                                &self.session.config_path,
                                &latest,
                            ) {
                                Ok(()) => {
                                    self.blocklist_dirty = false;
                                    self.blocklist_toast =
                                        Some(("Saved".to_string(), true, Instant::now()));
                                }
                                Err(err) => {
                                    self.blocklist_toast =
                                        Some((format!("Err: {err}"), false, Instant::now()));
                                }
                            }
                        }
                    }

                    if let Some((ref msg, ok, ts)) = self.blocklist_toast {
                        if ts.elapsed() < Duration::from_millis(2500) {
                            ui.label(RichText::new(msg).size(11.0).strong().color(if ok {
                                theme::TONE_CLEAN.fg
                            } else {
                                theme::TONE_PANIC.fg
                            }));
                        }
                    }
                });

                if self.reveal_blocklist && !words.is_empty() {
                    ui.add_space(2.0);
                    for word in &words {
                        Frame::new()
                            .fill(theme::BG_TRACK)
                            .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(word)
                                            .monospace()
                                            .size(11.0)
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        let del = egui::Button::new(
                                            RichText::new("×")
                                                .size(12.0)
                                                .strong()
                                                .color(theme::TEXT_SECONDARY),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(Stroke::NONE)
                                        .min_size(Vec2::new(18.0, 16.0));
                                        if ui.add(del).clicked() {
                                            word_to_remove = Some(word.clone());
                                        }
                                    });
                                });
                            });
                    }
                }
            },
        );

        if let Some(word) = word_to_remove {
            match self.session.remove_blocklist_word(&word) {
                Ok(()) => {
                    self.blocklist_dirty = true;
                }
                Err(err) => {
                    self.blocklist_toast = Some((format!("Err: {err}"), false, Instant::now()));
                }
            }
        }
    }

    fn render_telemetry_card(&self, ui: &mut egui::Ui) {
        let peak_ms = self.latency_samples.iter().copied().fold(0.0_f32, f32::max);
        let badge = format!("peak {:.0}ms", peak_ms);

        theme::card(
            ui,
            "Pipeline Telemetry",
            Some((badge.as_str(), theme::TEXT_SECONDARY)),
            |ui| {
                theme::latency_sparkline(ui, &self.latency_samples, 50.0);
                ui.add_space(4.0);

                egui::Grid::new("doblur_telemetry_grid")
                    .num_columns(2)
                    .spacing([10.0, 5.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Source").size(11.0).color(theme::TEXT_MUTED));
                        ui.label(
                            RichText::new(&self.session.monitor_label)
                                .monospace()
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.end_row();

                        ui.label(RichText::new("Output").size(11.0).color(theme::TEXT_MUTED));
                        ui.label(
                            RichText::new(&self.session.output_label)
                                .monospace()
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.end_row();

                        ui.label(RichText::new("OCR").size(11.0).color(theme::TEXT_MUTED));
                        ui.label(
                            RichText::new(&self.session.ocr_engine_label)
                                .monospace()
                                .size(11.0)
                                .color(if self.session.ocr_active {
                                    theme::TONE_CLEAN.fg
                                } else {
                                    theme::TONE_REDACTING.fg
                                }),
                        );
                        ui.end_row();

                        ui.label(
                            RichText::new("Dirty Tiles")
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        let dirty = self.last_meta.dirty_tiles;
                        let total = self.last_meta.total_tiles.max(1);
                        let frac = (dirty as f32 / total as f32).clamp(0.0, 1.0);
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width(86.0)
                                    .desired_height(7.0)
                                    .fill(theme::ACCENT_SKY),
                            );
                            ui.label(
                                RichText::new(format!("{dirty}/{}", self.last_meta.total_tiles))
                                    .monospace()
                                    .size(10.5)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });
                        ui.end_row();
                    });
            },
        );
    }

    fn render_shortcuts_card(&self, ui: &mut egui::Ui) {
        theme::card(ui, "Shortcuts", None, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                for (key, desc) in [
                    ("Ctrl+Shift+P", "Panic"),
                    ("M", "Pin Mask"),
                    ("I", "Inspector"),
                    ("H", "Guides"),
                    ("Esc", "Cancel"),
                    ("Right-Click", "Delete Zone"),
                ] {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        theme::kbd_chip(ui, key);
                        ui.label(RichText::new(desc).size(11.0).color(theme::TEXT_SECONDARY));
                    });
                }
            });
        });
    }

    fn render_preview_stage(&mut self, ctx: &egui::Context, tone: StatusTone, pulsing: bool) {
        let stage_frame = Frame::new()
            .fill(theme::BG_CANVAS)
            .inner_margin(Margin::same(12));

        egui::CentralPanel::default()
            .frame(stage_frame)
            .show(ctx, |ui| {
                let Some(tex_id) = self.texture.as_ref().map(|t| t.id()) else {
                    self.render_arming_state(ui);
                    return;
                };
                let tex_size = self
                    .texture
                    .as_ref()
                    .map(|t| t.size_vec2())
                    .unwrap_or(Vec2::new(1280.0, 720.0));

                let avail = ui.available_rect_before_wrap();
                let scale = (avail.width() / tex_size.x.max(1.0))
                    .min(avail.height() / tex_size.y.max(1.0))
                    .max(0.01);
                let draw_size = tex_size * scale;
                let img_rect = egui::Rect::from_center_size(avail.center(), draw_size);

                let img_resp = ui.allocate_rect(img_rect, Sense::click_and_drag());

                // Draw live redacted texture
                ui.painter().image(
                    tex_id,
                    img_rect,
                    egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                // Semantic outer viewport border
                let pulse = if pulsing {
                    let t = ui.input(|i| i.time);
                    ((t * 3.6).sin() * 0.5 + 0.5) as f32
                } else {
                    0.0
                };
                let (border_color, border_w) =
                    if self.session.panic_controller.is_active() || self.last_meta.fail_closed {
                        let alpha = (155.0 + pulse * 100.0) as u8;
                        (
                            Color32::from_rgba_unmultiplied(
                                tone.fg.r(),
                                tone.fg.g(),
                                tone.fg.b(),
                                alpha,
                            ),
                            2.0_f32,
                        )
                    } else if self.last_meta.redaction_count > 0 {
                        (tone.fg, 1.5_f32)
                    } else {
                        (theme::BORDER_SUBTLE, 1.0_f32)
                    };
                ui.painter().rect_stroke(
                    img_rect,
                    CornerRadius::same(4),
                    Stroke::new(border_w, border_color),
                    StrokeKind::Outside,
                );

                // Interactive Pinned Mask Zone Overlay
                self.render_pinned_overlay(ui, img_rect, &img_resp);

                // Floating Freeze / Panic Blackout banner at top-center of preview canvas
                self.render_floating_stage_banners(ui, img_rect);
            });
    }

    fn render_arming_state(&self, ui: &mut egui::Ui) {
        ui.centered_and_justified(|ui| {
            Frame::new()
                .fill(theme::BG_CARD)
                .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::symmetric(34, 28))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.spacing_mut().item_spacing.y = 10.0;
                        let (icon_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(48.0), Sense::hover());
                        theme::draw_shield_icon(
                            ui.painter(),
                            icon_rect.center(),
                            44.0,
                            theme::ACCENT_SKY,
                        );
                        ui.add(egui::Spinner::new().size(18.0).color(theme::ACCENT_SKY));
                        ui.label(
                            RichText::new("Arming Zero-Flash Privacy Shield")
                                .size(16.0)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("Buffering first verified safe frame...")
                                .size(12.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{} · {} ms ring buffer",
                                self.session.monitor_label, self.session.buffer_delay_ms
                            ))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                        );
                    });
                });
        });
    }

    fn render_pinned_overlay(
        &mut self,
        ui: &mut egui::Ui,
        img_rect: egui::Rect,
        img_resp: &egui::Response,
    ) {
        let (phys_w, phys_h) = self.session.physical_dims;
        let frame_w = phys_w.max(1) as f32;
        let frame_h = phys_h.max(1) as f32;
        let sx = img_rect.width().max(1.0) / frame_w;
        let sy = img_rect.height().max(1.0) / frame_h;

        let frame_to_screen = |r: Rect| -> egui::Rect {
            let min = Pos2::new(
                img_rect.min.x + r.x as f32 * sx,
                img_rect.min.y + r.y as f32 * sy,
            );
            let max = Pos2::new(
                img_rect.min.x + r.right() as f32 * sx,
                img_rect.min.y + r.bottom() as f32 * sy,
            );
            egui::Rect::from_min_max(min, max).intersect(img_rect)
        };

        let mut zones: Vec<Rect> = self
            .session
            .pinned_regions
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();

        let pointer_pos = ui.input(|i| i.pointer.hover_pos());
        let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
        let primary_down = ui.input(|i| i.pointer.primary_down());
        let secondary_clicked = img_resp.secondary_clicked();

        let canvas_interactive = !self.self_check_open && img_resp.hovered();

        // Update hover state on canvas (gated so floating modals never click through to zones)
        self.hovered_zone_canvas = None;
        if !self.draw_mode && canvas_interactive {
            if let Some(pos) = pointer_pos {
                if img_rect.contains(pos) {
                    for (idx, &zr) in zones.iter().enumerate().rev() {
                        if frame_to_screen(zr).expand(6.0).contains(pos) {
                            self.hovered_zone_canvas = Some(idx);
                            break;
                        }
                    }
                }
            }
        }

        let active_hover = self
            .zone_drag
            .map(|d| match d {
                ZoneDrag::Move { index, .. } | ZoneDrag::Resize { index, .. } => index,
            })
            .or(self.hovered_zone_inspector)
            .or(self.hovered_zone_canvas);

        let show_zones = self.show_guides
            || self.draw_mode
            || active_hover.is_some()
            || self.zone_drag.is_some();

        let mut zones_modified = false;
        let mut delete_idx: Option<usize> = None;

        // Draw existing pinned zones & handle move/resize/delete when not in draw mode
        if show_zones {
            let painter = ui.painter();
            for (idx, &zr) in zones.iter().enumerate() {
                let srect = frame_to_screen(zr);
                if srect.width() < 2.0 || srect.height() < 2.0 {
                    continue;
                }
                let highlighted = active_hover == Some(idx);

                let fill = if highlighted {
                    Color32::from_rgba_unmultiplied(56, 189, 248, 36)
                } else {
                    Color32::from_rgba_unmultiplied(56, 189, 248, 14)
                };
                painter.rect_filled(srect, CornerRadius::same(4), fill);

                let stroke = Stroke::new(
                    if highlighted { 2.0_f32 } else { 1.3_f32 },
                    if highlighted {
                        theme::ACCENT_SKY
                    } else {
                        Color32::from_rgba_unmultiplied(56, 189, 248, 175)
                    },
                );
                theme::draw_dashed_rect(painter, srect, stroke, 6.0, 4.0);

                // #N badge at top-left
                let badge_pos = Pos2::new(srect.min.x + 4.0, srect.min.y + 4.0);
                let badge_rect = egui::Rect::from_min_size(badge_pos, Vec2::new(24.0, 16.0));
                painter.rect_filled(
                    badge_rect,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(9, 10, 15, 220),
                );
                painter.text(
                    badge_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    format!("#{}", idx + 1),
                    FontId::monospace(10.0),
                    theme::ACCENT_SKY,
                );

                // Hover controls: 4 corner resize handles + top-right × delete button
                if highlighted && !self.draw_mode {
                    for corner_pt in [
                        srect.left_top(),
                        srect.right_top(),
                        srect.left_bottom(),
                        srect.right_bottom(),
                    ] {
                        let handle = egui::Rect::from_center_size(corner_pt, Vec2::splat(8.0));
                        painter.rect(
                            handle,
                            CornerRadius::same(2),
                            theme::ACCENT_SKY,
                            Stroke::new(1.0_f32, theme::BG_CANVAS),
                            StrokeKind::Outside,
                        );
                    }

                    let del_rect = egui::Rect::from_min_size(
                        Pos2::new(srect.max.x - 20.0, srect.min.y + 4.0),
                        Vec2::splat(16.0),
                    );
                    let del_hovered =
                        canvas_interactive && pointer_pos.is_some_and(|p| del_rect.contains(p));
                    painter.rect_filled(
                        del_rect,
                        CornerRadius::same(4),
                        if del_hovered {
                            theme::BTN_PANIC_BG
                        } else {
                            Color32::from_rgba_unmultiplied(9, 10, 15, 225)
                        },
                    );
                    painter.text(
                        del_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "×",
                        FontId::proportional(12.5),
                        Color32::WHITE,
                    );

                    if del_hovered && primary_pressed {
                        delete_idx = Some(idx);
                    }
                }
            }
        }

        // Right-click on a zone deletes it immediately
        if !self.draw_mode && canvas_interactive && secondary_clicked && delete_idx.is_none() {
            if let Some(idx) = self.hovered_zone_canvas {
                delete_idx = Some(idx);
            }
        }

        if let Some(idx) = delete_idx {
            if idx < zones.len() {
                zones.remove(idx);
                zones_modified = true;
                self.zone_drag = None;
            }
        } else if !self.draw_mode {
            // Handle move / 4-corner resize interactions
            if self.zone_drag.is_none() {
                if canvas_interactive {
                    if let Some(pos) = pointer_pos {
                        if let Some(idx) = self.hovered_zone_canvas {
                            if let Some(&zr) = zones.get(idx) {
                                let srect = frame_to_screen(zr);
                                let del_rect = egui::Rect::from_min_size(
                                    Pos2::new(srect.max.x - 20.0, srect.min.y + 4.0),
                                    Vec2::splat(16.0),
                                );
                                let del_hovered = del_rect.contains(pos);
                                if del_hovered {
                                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                } else if let Some(corner) = hit_resize_corner(srect, pos) {
                                    let icon = match corner {
                                        ResizeCorner::TopLeft | ResizeCorner::BottomRight => {
                                            CursorIcon::ResizeNwSe
                                        }
                                        ResizeCorner::TopRight | ResizeCorner::BottomLeft => {
                                            CursorIcon::ResizeNeSw
                                        }
                                    };
                                    ui.ctx().set_cursor_icon(icon);
                                    if primary_pressed {
                                        self.zone_drag = Some(ZoneDrag::Resize {
                                            index: idx,
                                            corner,
                                            orig: zr,
                                            start_pos: pos,
                                        });
                                    }
                                } else if srect.contains(pos) {
                                    ui.ctx().set_cursor_icon(CursorIcon::Grab);
                                    if primary_pressed {
                                        self.zone_drag = Some(ZoneDrag::Move {
                                            index: idx,
                                            orig: zr,
                                            start_pos: pos,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            } else if primary_down {
                if let (Some(drag), Some(curr)) = (self.zone_drag, pointer_pos) {
                    let fw_i32 = phys_w.max(1) as i32;
                    let fh_i32 = phys_h.max(1) as i32;
                    match drag {
                        ZoneDrag::Move {
                            index,
                            orig,
                            start_pos,
                        } => {
                            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                            if let Some(slot) = zones.get_mut(index) {
                                let dx = ((curr.x - start_pos.x) / sx).round() as i32;
                                let dy = ((curr.y - start_pos.y) / sy).round() as i32;
                                let max_x = fw_i32.saturating_sub(orig.width as i32).max(0);
                                let max_y = fh_i32.saturating_sub(orig.height as i32).max(0);
                                let nx = orig.x.saturating_add(dx).clamp(0, max_x);
                                let ny = orig.y.saturating_add(dy).clamp(0, max_y);
                                let next = Rect::new(nx, ny, orig.width, orig.height);
                                if *slot != next {
                                    *slot = next;
                                    zones_modified = true;
                                }
                            }
                        }
                        ZoneDrag::Resize {
                            index,
                            corner,
                            orig,
                            start_pos,
                        } => {
                            let icon = match corner {
                                ResizeCorner::TopLeft | ResizeCorner::BottomRight => {
                                    CursorIcon::ResizeNwSe
                                }
                                ResizeCorner::TopRight | ResizeCorner::BottomLeft => {
                                    CursorIcon::ResizeNeSw
                                }
                            };
                            ui.ctx().set_cursor_icon(icon);
                            if let Some(slot) = zones.get_mut(index) {
                                let dx = ((curr.x - start_pos.x) / sx).round() as i32;
                                let dy = ((curr.y - start_pos.y) / sy).round() as i32;
                                let mut x0 = orig.x.clamp(0, fw_i32);
                                let mut y0 = orig.y.clamp(0, fh_i32);
                                let mut x1 = orig.right().clamp(x0, fw_i32);
                                let mut y1 = orig.bottom().clamp(y0, fh_i32);
                                let max_x0 =
                                    x1.saturating_sub(MIN_PINNED_ZONE_PX).max(0).min(fw_i32);
                                let min_x1 = x0.saturating_add(MIN_PINNED_ZONE_PX).clamp(0, fw_i32);
                                let max_y0 =
                                    y1.saturating_sub(MIN_PINNED_ZONE_PX).max(0).min(fh_i32);
                                let min_y1 = y0.saturating_add(MIN_PINNED_ZONE_PX).clamp(0, fh_i32);
                                match corner {
                                    ResizeCorner::TopLeft => {
                                        x0 = orig.x.saturating_add(dx).clamp(0, max_x0);
                                        y0 = orig.y.saturating_add(dy).clamp(0, max_y0);
                                    }
                                    ResizeCorner::TopRight => {
                                        x1 = orig.right().saturating_add(dx).clamp(min_x1, fw_i32);
                                        y0 = orig.y.saturating_add(dy).clamp(0, max_y0);
                                    }
                                    ResizeCorner::BottomLeft => {
                                        x0 = orig.x.saturating_add(dx).clamp(0, max_x0);
                                        y1 = orig.bottom().saturating_add(dy).clamp(min_y1, fh_i32);
                                    }
                                    ResizeCorner::BottomRight => {
                                        x1 = orig.right().saturating_add(dx).clamp(min_x1, fw_i32);
                                        y1 = orig.bottom().saturating_add(dy).clamp(min_y1, fh_i32);
                                    }
                                }
                                let min_w = MIN_PINNED_ZONE_PX.min(fw_i32);
                                let min_h = MIN_PINNED_ZONE_PX.min(fh_i32);
                                let width = x1.saturating_sub(x0).max(min_w).min(fw_i32) as u32;
                                let height = y1.saturating_sub(y0).max(min_h).min(fh_i32) as u32;
                                let nx = x0.clamp(0, fw_i32.saturating_sub(width as i32).max(0));
                                let ny = y0.clamp(0, fh_i32.saturating_sub(height as i32).max(0));
                                let next = Rect::new(nx, ny, width, height);
                                if *slot != next {
                                    *slot = next;
                                    zones_modified = true;
                                }
                            }
                        }
                    }
                }
            } else {
                self.zone_drag = None;
            }
        }

        // Draw Mode (M): crosshair + marquee + live pixel dimensions tooltip
        if self.draw_mode && !self.self_check_open {
            if img_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            }

            if img_resp.drag_started() {
                self.drag_start = img_resp.interact_pointer_pos();
            }

            if let (Some(start), Some(curr)) = (self.drag_start, img_resp.interact_pointer_pos()) {
                let preview = egui::Rect::from_two_pos(start, curr).intersect(img_rect);
                let painter = ui.painter();
                painter.rect_filled(
                    preview,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(56, 189, 248, 42),
                );
                painter.rect_stroke(
                    preview,
                    CornerRadius::same(4),
                    Stroke::new(2.0_f32, theme::ACCENT_SKY),
                    StrokeKind::Inside,
                );

                // Live pixel dimension tooltip next to marquee
                let fw = (preview.width() / sx).round().max(1.0) as u32;
                let fh = (preview.height() / sy).round().max(1.0) as u32;
                let dim_text = format!("{fw} × {fh} px");
                let tip_pos = Pos2::new(
                    (preview.max.x + 8.0).min(img_rect.max.x - 96.0),
                    (preview.max.y + 6.0).min(img_rect.max.y - 24.0),
                );
                let tip_rect = egui::Rect::from_min_size(tip_pos, Vec2::new(90.0, 20.0));
                painter.rect(
                    tip_rect,
                    CornerRadius::same(5),
                    Color32::from_rgba_unmultiplied(13, 15, 21, 235),
                    Stroke::new(1.0_f32, theme::ACCENT_SKY_BORDER),
                    StrokeKind::Inside,
                );
                painter.text(
                    tip_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    dim_text,
                    FontId::monospace(10.5),
                    theme::ACCENT_SKY,
                );
            }

            if img_resp.drag_stopped() {
                if let (Some(start), Some(end)) =
                    (self.drag_start.take(), img_resp.interact_pointer_pos())
                {
                    let sel = egui::Rect::from_two_pos(start, end).intersect(img_rect);
                    if sel.width() >= 6.0 && sel.height() >= 6.0 {
                        let max_w = phys_w.max(1);
                        let max_h = phys_h.max(1);
                        let fw = ((sel.width() / sx).round().max(MIN_PINNED_ZONE_PX as f32) as u32)
                            .min(max_w);
                        let fh = ((sel.height() / sy).round().max(MIN_PINNED_ZONE_PX as f32)
                            as u32)
                            .min(max_h);
                        let fx = (((sel.min.x - img_rect.min.x) / sx)
                            .round()
                            .clamp(0.0, frame_w) as i32)
                            .min((max_w as i32).saturating_sub(fw as i32).max(0));
                        let fy = (((sel.min.y - img_rect.min.y) / sy)
                            .round()
                            .clamp(0.0, frame_h) as i32)
                            .min((max_h as i32).saturating_sub(fh as i32).max(0));
                        zones.push(Rect::new(fx, fy, fw, fh));
                        zones_modified = true;
                        self.draw_mode = false;
                    }
                }
            }
        }

        if zones_modified {
            if let Ok(mut g) = self.session.pinned_regions.write() {
                *g = zones;
                self.pinned_dirty = true;
            }
        }
    }

    fn render_floating_stage_banners(&mut self, ui: &mut egui::Ui, img_rect: egui::Rect) {
        let panic_active = self.session.panic_controller.is_active();
        let panic_mode = self.session.panic_controller.mode();

        // Top-centered Frozen / Panic Blackout floating status banner
        if panic_active {
            let (tone, text, btn_bg) = if panic_mode == PanicMode::FreezeSafeFrame {
                (
                    theme::TONE_FROZEN,
                    "STREAM FROZEN · HOLDING LAST VERIFIED SAFE FRAME",
                    theme::BTN_FREEZE_BG,
                )
            } else {
                (
                    theme::TONE_PANIC,
                    "PANIC BLACKOUT ACTIVE — Output Replaced With Privacy Shield",
                    theme::BTN_RESUME_BG,
                )
            };

            let area_pos = Pos2::new(img_rect.center().x, img_rect.min.y + 14.0);
            egui::Area::new(egui::Id::new("doblur_stage_status_banner"))
                .pivot(egui::Align2::CENTER_TOP)
                .fixed_pos(area_pos)
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(11, 13, 20, 238))
                        .stroke(Stroke::new(1.5_f32, tone.fg))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(14, 7))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 10.0;
                                ui.label(RichText::new(text).size(12.0).strong().color(tone.fg));
                                let resume_btn = egui::Button::new(
                                    RichText::new("Resume")
                                        .size(11.5)
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(btn_bg)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(62.0, 22.0));
                                if ui.add(resume_btn).clicked() {
                                    self.session.panic_controller.set_active(false);
                                }
                            });
                        });
                });
        }

        // Draw mode instruction pill
        if self.draw_mode {
            let y_pos = if panic_active {
                img_rect.max.y - 16.0
            } else {
                img_rect.min.y + 14.0
            };
            let pivot = if panic_active {
                egui::Align2::CENTER_BOTTOM
            } else {
                egui::Align2::CENTER_TOP
            };
            egui::Area::new(egui::Id::new("doblur_draw_mode_pill"))
                .pivot(pivot)
                .fixed_pos(Pos2::new(img_rect.center().x, y_pos))
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(11, 16, 26, 238))
                        .stroke(Stroke::new(1.0_f32, theme::ACCENT_SKY))
                        .corner_radius(CornerRadius::same(16))
                        .inner_margin(Margin::symmetric(14, 6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("Drag to pin a permanent mask · Esc to cancel")
                                    .size(12.0)
                                    .strong()
                                    .color(theme::ACCENT_SKY),
                            );
                        });
                });
        }
    }

    fn render_self_check_modal(&mut self, ctx: &egui::Context) {
        if !self.self_check_open {
            return;
        }

        let mut open = self.self_check_open;
        let mut close_requested = false;

        egui::Window::new("Self-Check & Rule Tester")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(540.0)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(
                Frame::new()
                    .fill(theme::BG_CARD)
                    .stroke(Stroke::new(1.0_f32, theme::BORDER_STRONG))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 10.0;

                // Section 1: 1-Click Built-In Synthetic Canary
                ui.horizontal(|ui| {
                    let run_btn = egui::Button::new(
                        RichText::new("Run Built-In Canary Check")
                            .size(12.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(theme::BTN_FREEZE_BG)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(7))
                    .min_size(Vec2::new(180.0, 30.0));
                    if ui.add(run_btn).clicked() {
                        self.canary_report = Some(run_builtin_canary(&self.session));
                    }

                    if let Some(ref rep) = self.canary_report {
                        let all_pass = rep.passed == rep.total;
                        let tone = if all_pass {
                            theme::TONE_CLEAN
                        } else {
                            theme::TONE_REDACTING
                        };
                        theme::status_pill(
                            ui,
                            tone.fg,
                            tone.fill,
                            tone.border,
                            false,
                            &format!("PASS: {}/{} canary secrets masked", rep.passed, rep.total),
                        );
                    }
                });

                if let Some(ref rep) = self.canary_report {
                    Frame::new()
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            for line in &rep.preview_lines {
                                ui.label(
                                    RichText::new(line)
                                        .monospace()
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                            }
                        });
                }

                ui.separator();

                // Section 2: Live Text Tester backed by Zeroizing<String>
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("LIVE RULE TESTER")
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let clear_btn = egui::Button::new(
                            RichText::new("Clear & Wipe")
                                .size(11.0)
                                .color(theme::TEXT_SECONDARY),
                        )
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(5));
                        if ui.add(clear_btn).clicked() {
                            self.self_check_input.zeroize();
                        }
                    });
                });

                ui.label(
                    RichText::new(
                        "Tests against the active security profile + custom blocklist locally. Input is zeroized from RAM immediately on close.",
                    )
                    .size(11.5)
                    .color(theme::TEXT_SECONDARY),
                );

                ui.add(
                    egui::TextEdit::multiline(&mut *self.self_check_input)
                        .desired_width(f32::INFINITY)
                        .desired_rows(4)
                        .font(egui::TextStyle::Monospace)
                        .hint_text("Type or paste sample text (e.g. MY_TOKEN=..., email, custom word)..."),
                );

                let (redacted_preview, matched_cats) = if self.self_check_input.is_empty() {
                    (String::new(), Vec::new())
                } else {
                    self.session
                        .detector
                        .scan_text_redacted(&self.self_check_input)
                };

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    if self.self_check_input.is_empty() {
                        ui.label(
                            RichText::new("Enter text above to inspect redacted output.")
                                .size(11.5)
                                .color(theme::TEXT_MUTED),
                        );
                    } else if matched_cats.is_empty() {
                        theme::subtle_badge(
                            ui,
                            "0 matches",
                            theme::TONE_CLEAN.fg,
                            theme::TONE_CLEAN.fill,
                            theme::TONE_CLEAN.border,
                        );
                    } else {
                        theme::subtle_badge(
                            ui,
                            &format!("{} match(es)", matched_cats.len()),
                            theme::TONE_REDACTING.fg,
                            theme::TONE_REDACTING.fill,
                            theme::TONE_REDACTING.border,
                        );
                        for (name, count) in group_category_slice(&matched_cats) {
                            theme::subtle_badge(
                                ui,
                                &format!("{name} ×{count}"),
                                theme::TEXT_PRIMARY,
                                theme::BG_ELEVATED,
                                theme::BORDER_SUBTLE,
                            );
                        }
                    }
                });

                if !redacted_preview.is_empty() {
                    Frame::new()
                        .fill(theme::BG_TRACK)
                        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(redacted_preview)
                                    .monospace()
                                    .size(11.5)
                                    .color(theme::TONE_CLEAN.fg),
                            );
                        });
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let close_btn = egui::Button::new(
                        RichText::new("Close & Wipe")
                            .size(12.0)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_ELEVATED)
                    .corner_radius(CornerRadius::same(7));
                    if ui.add(close_btn).clicked() {
                        close_requested = true;
                    }
                });
            });

        if !open || close_requested {
            self.close_self_check_modal();
        }
    }
}

#[cfg(feature = "gui")]
impl eframe::App for PreviewApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_shortcuts(ctx);
        self.drain_preview_frames(ctx);

        let (tray_status, tone, status_label, pulsing) = self.current_status();
        self.tray.set_status(tray_status);

        self.render_top_bar(ctx, tone, &status_label, pulsing);
        self.render_inspector(ctx);
        self.render_preview_stage(ctx, tone, pulsing);
        self.render_self_check_modal(ctx);

        let animating =
            pulsing || self.draw_mode || self.zone_drag.is_some() || self.texture.is_none();
        let interval_ms = if animating {
            16
        } else {
            (1000 / self.session.target_fps.max(15)).clamp(16, 50) as u64
        };
        ctx.request_repaint_after(Duration::from_millis(interval_ms));
    }
}

#[cfg(feature = "gui")]
fn profile_badge_label(profile: ProfileName) -> &'static str {
    match profile {
        ProfileName::Dev => "DEV",
        ProfileName::Streamer => "STREAMER",
        ProfileName::Strict => "STRICT",
        ProfileName::AiAgent => "AI-AGENT",
    }
}

#[cfg(feature = "gui")]
fn hit_resize_corner(rect: egui::Rect, pos: Pos2) -> Option<ResizeCorner> {
    let tol = 7.0;
    let corners = [
        (ResizeCorner::TopLeft, rect.left_top()),
        (ResizeCorner::TopRight, rect.right_top()),
        (ResizeCorner::BottomLeft, rect.left_bottom()),
        (ResizeCorner::BottomRight, rect.right_bottom()),
    ];
    for (corner, pt) in corners {
        if (pos.x - pt.x).abs() <= tol && (pos.y - pt.y).abs() <= tol {
            return Some(corner);
        }
    }
    None
}

#[cfg(feature = "gui")]
fn category_ux_bucket(cat: DetectionCategory) -> &'static str {
    match cat {
        DetectionCategory::ApiKey => "API Keys",
        DetectionCategory::EnvSecret => ".env Secrets",
        DetectionCategory::Jwt => "JWT / Auth",
        DetectionCategory::DbUrl | DetectionCategory::PrivateKey => "DB / Private Keys",
        DetectionCategory::Email
        | DetectionCategory::CreditCard
        | DetectionCategory::Phone
        | DetectionCategory::IpAddress
        | DetectionCategory::UserPath
        | DetectionCategory::CryptoWallet
        | DetectionCategory::VisualPii => "PII (Email/Card/Phone/IP)",
        DetectionCategory::SensitiveApp | DetectionCategory::UnapprovedApp => "Sensitive Apps",
        DetectionCategory::PinnedZone => "Pinned Zones",
        DetectionCategory::NotificationRegion => "Notifications",
        DetectionCategory::CustomRule => "Custom Rules",
    }
}

#[cfg(feature = "gui")]
const BUCKET_ORDER: &[&str] = &[
    "API Keys",
    ".env Secrets",
    "JWT / Auth",
    "DB / Private Keys",
    "PII (Email/Card/Phone/IP)",
    "Sensitive Apps",
    "Pinned Zones",
    "Notifications",
    "Custom Rules",
];

#[cfg(feature = "gui")]
fn group_live_boxes(boxes: &[RedactionBox]) -> Vec<(&'static str, usize)> {
    let mut counts = [0usize; 9];
    for b in boxes {
        let bucket = category_ux_bucket(b.category);
        if let Some(pos) = BUCKET_ORDER.iter().position(|&k| k == bucket) {
            counts[pos] = counts[pos].saturating_add(1);
        }
    }
    BUCKET_ORDER
        .iter()
        .copied()
        .zip(counts)
        .filter(|&(_, c)| c > 0)
        .collect()
}

#[cfg(feature = "gui")]
fn group_category_slice(cats: &[DetectionCategory]) -> Vec<(&'static str, usize)> {
    let mut counts = [0usize; 9];
    for &c in cats {
        let bucket = category_ux_bucket(c);
        if let Some(pos) = BUCKET_ORDER.iter().position(|&k| k == bucket) {
            counts[pos] = counts[pos].saturating_add(1);
        }
    }
    BUCKET_ORDER
        .iter()
        .copied()
        .zip(counts)
        .filter(|&(_, c)| c > 0)
        .collect()
}

#[cfg(feature = "gui")]
fn group_audit_counts(raw: &[(DetectionCategory, u64)]) -> Vec<(&'static str, u64)> {
    let mut counts = [0u64; 9];
    for &(cat, n) in raw {
        let bucket = category_ux_bucket(cat);
        if let Some(pos) = BUCKET_ORDER.iter().position(|&k| k == bucket) {
            counts[pos] = counts[pos].saturating_add(n);
        }
    }
    BUCKET_ORDER
        .iter()
        .copied()
        .zip(counts)
        .filter(|&(_, c)| c > 0)
        .collect()
}

#[cfg(feature = "gui")]
fn run_builtin_canary(session: &LiveSession) -> CanaryReport {
    // Synthetic canary strings constructed via `concat!()` so static secret scanners never flag them.
    let canaries: [&str; 5] = [
        concat!(
            "OPENAI_API_KEY=sk-proj-",
            "AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPp"
        ),
        concat!("AWS_ACCESS_KEY_ID=AKIA", "IOSFODNN7EXAMPLE"),
        concat!("GITHUB_TOKEN=ghp_", "0123456789abcdefghijklmnopqrstuvwxyz"),
        concat!(
            "DATABASE_URL=postgres://admin:",
            "SyntheticPass99@db.local:5432/app"
        ),
        concat!("CONTACT=alice.dev", "@example.com"),
    ];

    let mut passed = 0usize;
    let mut preview_lines = Vec::with_capacity(canaries.len());
    for line in canaries {
        let (redacted, cats) = session.detector.scan_text_redacted(line);
        if !cats.is_empty() {
            passed += 1;
        }
        preview_lines.push(redacted);
    }

    CanaryReport {
        passed,
        total: canaries.len(),
        preview_lines,
    }
}

#[cfg(not(feature = "gui"))]
pub fn run_preview_window(_session: crate::session::LiveSession) -> anyhow::Result<()> {
    anyhow::bail!("Live Preview GUI was disabled at compile time (rebuild with `--features gui`)")
}
