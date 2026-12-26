//! Cross-platform System Tray status indicator (Green / Amber / Red / Standby).
//!
//! On Linux (Wayland & X11 — Niri/Waybar, Hyprland, Sway, KDE, GNOME AppIndicator),
//! exposes a pure-Rust `org.kde.StatusNotifierItem` D-Bus tray icon with zero GTK/C
//! dependencies and live click-to-toggle Panic Blackout. On headless sessions without a
//! tray host, degrades gracefully to a no-op with zero errors.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use doblur_core::PanicController;

/// Live visual state reflected by the System Tray indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TrayStatus {
    /// Auto-arm watchdog idle — waiting for OBS/Zoom/Discord/Meet to launch.
    Standby = 0,
    /// Zero-Flash Privacy Shield active & clean (Green).
    ActiveClean = 1,
    /// Actively redacting secrets on screen (Amber).
    Redacting = 2,
    /// Panic blackout or fail-closed shield engaged (Red).
    PanicOrShield = 3,
}

#[cfg(target_os = "linux")]
impl TrayStatus {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ActiveClean,
            2 => Self::Redacting,
            3 => Self::PanicOrShield,
            _ => Self::Standby,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standby => "doblur — Auto-Arm Standby",
            Self::ActiveClean => "doblur — Active & Clean",
            Self::Redacting => "doblur — Redacting Secrets",
            Self::PanicOrShield => "doblur — PANIC / SHIELD ACTIVE",
        }
    }

    /// Solid ARGB32 circle color `[A, R, G, B]` for the 22×22 tray icon.
    pub const fn argb_color(self) -> [u8; 4] {
        match self {
            Self::Standby => [255, 100, 116, 139],     // Slate
            Self::ActiveClean => [255, 34, 197, 94],   // Green
            Self::Redacting => [255, 245, 158, 11],    // Amber
            Self::PanicOrShield => [255, 239, 68, 68], // Red
        }
    }
}

/// Handle to update the live System Tray icon status in `< 1 µs` from any thread.
#[derive(Debug, Clone)]
pub struct TrayIndicator {
    status: Arc<AtomicU8>,
    #[cfg(target_os = "linux")]
    notify_tx: Option<crossbeam_channel::Sender<TrayStatus>>,
}

impl TrayIndicator {
    /// Starts the OS System Tray indicator (best-effort; never fails headless sessions).
    pub fn start(initial: TrayStatus, panic_controller: PanicController) -> Self {
        let status = Arc::new(AtomicU8::new(initial as u8));

        #[cfg(target_os = "linux")]
        let notify_tx = linux_sni::spawn_sni_tray(Arc::clone(&status), panic_controller);

        #[cfg(not(target_os = "linux"))]
        let _ = panic_controller;

        Self {
            status,
            #[cfg(target_os = "linux")]
            notify_tx,
        }
    }

    /// Updates the tray icon state (lock-free fast path when state did not change).
    pub fn set_status(&self, next: TrayStatus) {
        let prev = self.status.swap(next as u8, Ordering::AcqRel);
        #[cfg(target_os = "linux")]
        if prev != next as u8 {
            if let Some(ref tx) = self.notify_tx {
                let _ = tx.try_send(next);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = prev;
    }
}

/// Renders a crisp 22×22 anti-aliased shield/dot icon in network-byte-order ARGB32
/// as required by the FreeDesktop `StatusNotifierItem` `IconPixmap` specification.
#[cfg(target_os = "linux")]
fn render_sni_icon_argb(status: TrayStatus) -> (i32, i32, Vec<u8>) {
    const SIZE: i32 = 22;
    let [a, r, g, b] = status.argb_color();
    let mut pixels = vec![0u8; (SIZE * SIZE * 4) as usize];
    let center = (SIZE as f32 - 1.0) / 2.0;
    let outer_r = 9.0f32;
    let inner_r = 7.2f32;

    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt();
            let idx = ((y * SIZE + x) * 4) as usize;
            if dist <= inner_r {
                pixels[idx] = a;
                pixels[idx + 1] = r;
                pixels[idx + 2] = g;
                pixels[idx + 3] = b;
            } else if dist <= outer_r {
                // Dark crisp ring border
                pixels[idx] = 240;
                pixels[idx + 1] = 18;
                pixels[idx + 2] = 22;
                pixels[idx + 3] = 32;
            }
        }
    }
    (SIZE, SIZE, pixels)
}

#[cfg(target_os = "linux")]
mod linux_sni {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Arc;
    use std::thread;

    use crossbeam_channel::{bounded, Sender};
    use doblur_core::PanicController;
    use tracing::{debug, info};
    use zbus::blocking::Connection;
    use zbus::interface;

    use super::{render_sni_icon_argb, TrayStatus};

    type SniPixmap = (i32, i32, Vec<u8>);
    type SniToolTip = (&'static str, Vec<SniPixmap>, String, String);

    struct DoblurSni {
        status: Arc<AtomicU8>,
        panic_controller: PanicController,
        notify_tx: Sender<TrayStatus>,
    }

    #[interface(name = "org.kde.StatusNotifierItem")]
    impl DoblurSni {
        #[zbus(property)]
        fn category(&self) -> &'static str {
            "ApplicationStatus"
        }

        #[zbus(property)]
        fn id(&self) -> &'static str {
            "doblur"
        }

        #[zbus(property)]
        fn title(&self) -> &'static str {
            TrayStatus::from_u8(self.status.load(Ordering::Acquire)).label()
        }

        #[zbus(property)]
        fn status(&self) -> &'static str {
            "Active"
        }

        #[zbus(property)]
        fn icon_pixmap(&self) -> Vec<SniPixmap> {
            let st = TrayStatus::from_u8(self.status.load(Ordering::Acquire));
            vec![render_sni_icon_argb(st)]
        }

        #[zbus(property)]
        fn tool_tip(&self) -> SniToolTip {
            let st = TrayStatus::from_u8(self.status.load(Ordering::Acquire));
            (
                "",
                Vec::new(),
                st.label().to_string(),
                "Click tray icon to toggle Panic Blackout (Ctrl+Shift+P)".to_string(),
            )
        }

        #[zbus(property)]
        fn item_is_menu(&self) -> bool {
            false
        }

        fn activate(&self, _x: i32, _y: i32) {
            let now_active = self.panic_controller.toggle();
            let next = if now_active {
                TrayStatus::PanicOrShield
            } else {
                TrayStatus::ActiveClean
            };
            self.status.store(next as u8, Ordering::Release);
            let _ = self.notify_tx.try_send(next);
            info!(
                panic_active = now_active,
                "toggled Panic Blackout from system tray icon"
            );
        }

        #[zbus(signal)]
        async fn new_icon(ctx: &zbus::SignalContext<'_>) -> zbus::Result<()>;

        #[zbus(signal)]
        async fn new_tool_tip(ctx: &zbus::SignalContext<'_>) -> zbus::Result<()>;

        #[zbus(signal)]
        async fn new_title(ctx: &zbus::SignalContext<'_>) -> zbus::Result<()>;
    }

    pub(super) fn spawn_sni_tray(
        status: Arc<AtomicU8>,
        panic_controller: PanicController,
    ) -> Option<Sender<TrayStatus>> {
        let (tx, rx) = bounded::<TrayStatus>(8);
        let sni_notify_tx = tx.clone();
        let spawned = thread::Builder::new()
            .name("doblur-sni-tray".to_string())
            .spawn(move || {
                let conn = match Connection::session() {
                    Ok(c) => c,
                    Err(err) => {
                        debug!(error = %err, "D-Bus session bus unavailable; skipping system tray");
                        return;
                    }
                };
                let bus_name = format!("org.kde.StatusNotifierItem-{}-1", std::process::id());
                if conn.request_name(bus_name.as_str()).is_err() {
                    return;
                }
                let sni = DoblurSni {
                    status,
                    panic_controller,
                    notify_tx: sni_notify_tx,
                };
                if conn.object_server().at("/StatusNotifierItem", sni).is_err() {
                    return;
                }
                // Register with StatusNotifierWatcher (Waybar / KDE / GNOME AppIndicator).
                let _ = conn.call_method(
                    Some("org.kde.StatusNotifierWatcher"),
                    "/StatusNotifierWatcher",
                    Some("org.kde.StatusNotifierWatcher"),
                    "RegisterStatusNotifierItem",
                    &(bus_name.as_str(),),
                );
                info!(bus_name = %bus_name, "registered native StatusNotifierItem system tray icon");

                while let Ok(_next) = rx.recv() {
                    if let Ok(iface_ref) = conn
                        .object_server()
                        .interface::<_, DoblurSni>("/StatusNotifierItem")
                    {
                        let ctx = iface_ref.signal_context();
                        let _ = zbus::block_on(DoblurSni::new_icon(ctx));
                        let _ = zbus::block_on(DoblurSni::new_title(ctx));
                        let _ = zbus::block_on(DoblurSni::new_tool_tip(ctx));
                    }
                }
            });

        spawned.ok().map(|_| tx)
    }
}
