#[cfg(feature = "gui")]
use std::time::Instant;

#[cfg(feature = "gui")]
use doblur_core::{PanicMode, Rect, RedactionMetadata};
#[cfg(feature = "gui")]
use eframe::egui;

#[cfg(feature = "gui")]
use crate::config::AppConfig;
#[cfg(feature = "gui")]
use crate::hotkey::GlobalPanicHotkey;
#[cfg(feature = "gui")]
use crate::session::LiveSession;
#[cfg(feature = "gui")]
use crate::tray::{TrayIndicator, TrayStatus};

/// Launches the zero-setup native `eframe`/`egui` Live Preview Window showing the exact
/// redacted video feed, real-time status indicator (green/amber/red), FPS, detection latency,
/// active redaction count, and instant Panic toggle.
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
            .with_inner_size([1080.0, 680.0])
            .with_min_inner_size([640.0, 420.0]),
        ..Default::default()
    };

    eframe::run_native(
        "doblur",
        native_options,
        Box::new(move |_cc| {
            Ok(Box::new(PreviewApp {
                session,
                _panic_hotkey: panic_hotkey,
                tray,
                texture: None,
                last_meta: RedactionMetadata::default(),
                frame_times: std::collections::VecDeque::with_capacity(60),
                measured_fps: 0.0,
                display_fps: 0.0,
                display_latency_ms: 0.0,
                last_hud_refresh: Instant::now(),
                draw_mode: false,
                drag_start: None,
                pinned_dirty: false,
                save_notice: None,
            }))
        }),
    )
    .map_err(|e| anyhow::anyhow!("GUI runtime error: {e}"))
}

#[cfg(feature = "gui")]
struct PreviewApp {
    session: LiveSession,
    _panic_hotkey: GlobalPanicHotkey,
    tray: TrayIndicator,
    texture: Option<egui::TextureHandle>,
    last_meta: RedactionMetadata,
    frame_times: std::collections::VecDeque<Instant>,
    measured_fps: f32,
    display_fps: f32,
    display_latency_ms: f32,
    last_hud_refresh: Instant,
    draw_mode: bool,
    drag_start: Option<egui::Pos2>,
    pinned_dirty: bool,
    save_notice: Option<(String, Instant)>,
}

#[cfg(feature = "gui")]
impl eframe::App for PreviewApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // In-window shortcut fallback (Ctrl+Shift+P / Cmd+Shift+P) even on Wayland sessions.
        if ctx.input(|i| {
            i.modifiers.shift
                && (i.modifiers.ctrl || i.modifiers.mac_cmd)
                && i.key_pressed(egui::Key::P)
        }) {
            self.session.panic_controller.toggle();
        }

        // Drain to the latest verified safe redacted frame.
        let mut latest = None;
        while let Ok(pkt) = self.session.preview_rx.try_recv() {
            latest = Some(pkt);
        }

        if let Some(pkt) = latest {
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
            if now.saturating_duration_since(self.last_hud_refresh)
                >= std::time::Duration::from_millis(500)
            {
                self.display_fps = self.measured_fps;
                self.display_latency_ms = pkt.metadata.detect_latency_ms;
                self.last_hud_refresh = now;
            }

            let color_img = egui::ColorImage::from_rgba_unmultiplied(
                [pkt.width as usize, pkt.height as usize],
                &pkt.rgba,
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
        }

        let panic_active = self.session.panic_controller.is_active();
        let (tray_status, status_color, status_text) = if panic_active {
            (
                TrayStatus::PanicOrShield,
                egui::Color32::from_rgb(239, 68, 68),
                "PANIC BLACKOUT ACTIVE",
            )
        } else if self.last_meta.fail_closed {
            (
                TrayStatus::PanicOrShield,
                egui::Color32::from_rgb(239, 68, 68),
                "FAIL-CLOSED SHIELD",
            )
        } else if self.last_meta.redaction_count > 0 {
            (
                TrayStatus::Redacting,
                egui::Color32::from_rgb(245, 158, 11),
                "REDACTING SECRETS",
            )
        } else {
            (
                TrayStatus::ActiveClean,
                egui::Color32::from_rgb(34, 197, 94),
                "ACTIVE & CLEAN",
            )
        };
        self.tray.set_status(tray_status);

        egui::TopBottomPanel::top("doblur_status_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                // Status indicator pill (Green / Amber / Red — mirrors tray indicator semantics)
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 6.0, status_color);
                ui.colored_label(status_color, egui::RichText::new(status_text).strong());

                ui.separator();
                ui.label(format!("Source: {}", self.session.monitor_label));
                ui.separator();
                ui.label(format!("FPS: {:.0}", self.display_fps));
                ui.separator();
                ui.label(format!("Detect: {:.0} ms", self.display_latency_ms));
                ui.separator();
                ui.label(format!("Redactions: {}", self.last_meta.redaction_count));
                ui.separator();
                ui.label(format!("Buffer: {} ms", self.session.buffer_delay_ms));
                if self.session.allowlist_count > 0 {
                    ui.separator();
                    ui.colored_label(
                        egui::Color32::from_rgb(56, 189, 248),
                        egui::RichText::new(format!(
                            "ALLOWLIST ({})",
                            self.session.allowlist_count
                        ))
                        .strong(),
                    );
                }

                ui.separator();
                let pinned_count = self
                    .session
                    .pinned_regions
                    .read()
                    .map(|g| g.len())
                    .unwrap_or(0);
                let pin_btn = egui::Button::new(if self.draw_mode {
                    "Drawing Mask... (drag)"
                } else {
                    "+ Pin Mask"
                })
                .fill(if self.draw_mode {
                    egui::Color32::from_rgb(14, 165, 233)
                } else {
                    egui::Color32::from_rgb(45, 50, 65)
                });
                if ui.add(pin_btn).clicked() {
                    self.draw_mode = !self.draw_mode;
                    self.drag_start = None;
                }
                if pinned_count > 0 {
                    if ui.button(format!("Undo ({pinned_count})")).clicked() {
                        if let Ok(mut g) = self.session.pinned_regions.write() {
                            if g.pop().is_some() {
                                self.pinned_dirty = true;
                            }
                        }
                    }
                    if ui.button("Clear").clicked() {
                        if let Ok(mut g) = self.session.pinned_regions.write() {
                            g.clear();
                            self.pinned_dirty = true;
                        }
                    }
                }
                if (pinned_count > 0 || self.pinned_dirty) && ui.button("Save").clicked() {
                    if let Ok(g) = self.session.pinned_regions.read() {
                        let msg =
                            match AppConfig::save_pinned_regions(&self.session.config_path, &g) {
                                Ok(()) => {
                                    self.pinned_dirty = false;
                                    format!("Saved {} zone(s)", g.len())
                                }
                                Err(err) => format!("Save failed: {err}"),
                            };
                        self.save_notice = Some((msg, Instant::now()));
                    }
                }
                if let Some((ref msg, ts)) = self.save_notice {
                    if ts.elapsed() < std::time::Duration::from_secs(3) {
                        ui.colored_label(egui::Color32::from_rgb(34, 197, 94), msg);
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let hk = if self.session.panic_hotkey.trim().is_empty() {
                        "Ctrl+Shift+P"
                    } else {
                        self.session.panic_hotkey.as_str()
                    };
                    let btn_label = if panic_active {
                        format!("RESUME STREAM ({hk})")
                    } else {
                        format!("PANIC BLACKOUT ({hk})")
                    };
                    let btn = egui::Button::new(
                        egui::RichText::new(btn_label)
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(if panic_active {
                        egui::Color32::from_rgb(22, 163, 74)
                    } else {
                        egui::Color32::from_rgb(220, 38, 38)
                    });
                    if ui.add(btn).clicked() {
                        self.session.panic_controller.toggle();
                    }

                    let mut is_freeze =
                        self.session.panic_controller.mode() == PanicMode::FreezeSafeFrame;
                    if ui.checkbox(&mut is_freeze, "Freeze on Panic").changed() {
                        self.session.panic_controller.set_mode(if is_freeze {
                            PanicMode::FreezeSafeFrame
                        } else {
                            PanicMode::Blackout
                        });
                    }
                });
            });

            if let Some(warning) = self.session.mask_warning {
                ui.add_space(4.0);
                ui.colored_label(egui::Color32::from_rgb(251, 191, 36), warning);
            }
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(ref tex) = self.texture {
                let avail = ui.available_size();
                let tex_size = tex.size_vec2();
                let scale = (avail.x / tex_size.x.max(1.0)).min(avail.y / tex_size.y.max(1.0));
                let draw_size = tex_size * scale;
                ui.centered_and_justified(|ui| {
                    let img_resp = ui.add(
                        egui::Image::new((tex.id(), draw_size))
                            .sense(egui::Sense::click_and_drag()),
                    );
                    if self.draw_mode {
                        let img_rect =
                            egui::Rect::from_center_size(img_resp.rect.center(), draw_size);
                        if img_resp.drag_started() {
                            self.drag_start = img_resp.interact_pointer_pos();
                        }
                        if let (Some(start), Some(curr)) =
                            (self.drag_start, img_resp.interact_pointer_pos())
                        {
                            let preview_rect =
                                egui::Rect::from_two_pos(start, curr).intersect(img_rect);
                            ui.painter().rect_stroke(
                                preview_rect,
                                4.0,
                                egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(56, 189, 248)),
                                egui::StrokeKind::Inside,
                            );
                        }
                        if img_resp.drag_stopped() {
                            if let (Some(start), Some(end)) =
                                (self.drag_start.take(), img_resp.interact_pointer_pos())
                            {
                                let sel = egui::Rect::from_two_pos(start, end).intersect(img_rect);
                                if sel.width() >= 6.0 && sel.height() >= 6.0 {
                                    let sx = tex_size.x / img_rect.width().max(1.0);
                                    let sy = tex_size.y / img_rect.height().max(1.0);
                                    let fx = ((sel.min.x - img_rect.min.x) * sx).round() as i32;
                                    let fy = ((sel.min.y - img_rect.min.y) * sy).round() as i32;
                                    let fw = (sel.width() * sx).round().max(1.0) as u32;
                                    let fh = (sel.height() * sy).round().max(1.0) as u32;
                                    if let Ok(mut g) = self.session.pinned_regions.write() {
                                        g.push(Rect::new(fx, fy, fw, fh));
                                        self.pinned_dirty = true;
                                    }
                                    self.draw_mode = false;
                                }
                            }
                        }
                    }
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.heading("Initializing Zero-Flash Privacy Shield...");
                });
            }
        });

        ctx.request_repaint_after(std::time::Duration::from_millis(16));
    }
}

#[cfg(not(feature = "gui"))]
pub fn run_preview_window(_session: crate::session::LiveSession) -> anyhow::Result<()> {
    anyhow::bail!("Live Preview GUI was disabled at compile time (rebuild with `--features gui`)")
}
