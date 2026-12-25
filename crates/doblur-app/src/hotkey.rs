use doblur_core::PanicController;
use tracing::info;
#[cfg(feature = "gui")]
use tracing::warn;

/// Active handle keeping the OS global panic hotkey registered.
#[cfg(feature = "gui")]
pub struct GlobalPanicHotkey {
    _manager: Option<global_hotkey::GlobalHotKeyManager>,
    _hotkey_id: Option<u32>,
}

#[cfg(feature = "gui")]
impl std::fmt::Debug for GlobalPanicHotkey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalPanicHotkey")
            .field("active", &self._manager.is_some())
            .finish()
    }
}

#[cfg(feature = "gui")]
fn default_hotkey_spec() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "Cmd+Shift+P"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "Ctrl+Shift+P"
    }
}

#[cfg(feature = "gui")]
pub(crate) fn parse_panic_hotkey(spec: Option<&str>) -> (global_hotkey::hotkey::HotKey, String) {
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};

    let fallback = || {
        #[cfg(target_os = "macos")]
        let mods = Modifiers::SUPER | Modifiers::SHIFT;
        #[cfg(not(target_os = "macos"))]
        let mods = Modifiers::CONTROL | Modifiers::SHIFT;
        (
            HotKey::new(Some(mods), Code::KeyP),
            default_hotkey_spec().to_string(),
        )
    };

    let raw = match spec.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => s,
        None => return fallback(),
    };

    match raw.parse::<HotKey>() {
        Ok(hk) => (hk, raw.to_string()),
        Err(err) => {
            warn!(
                hotkey = raw,
                error = %err,
                fallback = default_hotkey_spec(),
                "invalid panic.hotkey in config; falling back to default shortcut"
            );
            fallback()
        }
    }
}

#[cfg(feature = "gui")]
impl GlobalPanicHotkey {
    /// Registers the configured global panic hotkey (e.g. `"Ctrl+Shift+P"`, `"Ctrl+Alt+X"`,
    /// `"Cmd+Shift+P"`), defaulting to `Ctrl+Shift+P` (or `Cmd+Shift+P` on macOS).
    ///
    /// Never fails fatally on Wayland or headless systems: logs a clear warning while keeping
    /// the in-window shortcut, system tray toggle, and UI panic button active.
    pub fn register(hotkey_spec: Option<&str>, panic_controller: PanicController) -> Self {
        use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

        let (hotkey, label) = parse_panic_hotkey(hotkey_spec);

        #[cfg(target_os = "linux")]
        {
            let is_wayland = std::env::var("XDG_SESSION_TYPE")
                .map(|v| v.eq_ignore_ascii_case("wayland"))
                .unwrap_or(false)
                || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
            if is_wayland {
                warn!(
                    hotkey = %label,
                    "Wayland session detected: X11/XWayland global hotkeys may not fire when native Wayland windows are focused; click the System Tray icon or bind a compositor shortcut for guaranteed global Panic Blackout"
                );
            }
        }

        let manager = match GlobalHotKeyManager::new() {
            Ok(m) => m,
            Err(err) => {
                warn!(
                    error = %err,
                    hotkey = %label,
                    "global panic hotkey unavailable in this display session (System Tray click, in-window shortcut & Panic button remain active)"
                );
                return Self {
                    _manager: None,
                    _hotkey_id: None,
                };
            }
        };

        let hotkey_id = hotkey.id();

        if let Err(err) = manager.register(hotkey) {
            warn!(
                error = %err,
                hotkey = %label,
                "could not register global panic hotkey (shortcut may be in use; System Tray click & in-window Panic button remain active)"
            );
            return Self {
                _manager: None,
                _hotkey_id: None,
            };
        }

        GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
            if event.id() == hotkey_id && event.state() == HotKeyState::Pressed {
                let now_active = panic_controller.toggle();
                info!(
                    panic_active = now_active,
                    "instant panic hotkey toggled privacy shield"
                );
            }
        }));

        info!(hotkey = %label, "registered global panic hotkey");

        Self {
            _manager: Some(manager),
            _hotkey_id: Some(hotkey_id),
        }
    }
}

/// Headless placeholder when built without `--features gui`.
#[cfg(not(feature = "gui"))]
#[derive(Debug)]
pub struct GlobalPanicHotkey;

#[cfg(not(feature = "gui"))]
impl GlobalPanicHotkey {
    pub fn register(_hotkey_spec: Option<&str>, _panic_controller: PanicController) -> Self {
        info!("global hotkey disabled (compiled without `--features gui`)");
        Self
    }
}

#[cfg(all(test, feature = "gui"))]
mod tests {
    use super::*;
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};

    #[test]
    fn parses_custom_panic_hotkeys_and_falls_back_on_invalid() {
        let (hk, label) = parse_panic_hotkey(Some("Ctrl+Alt+X"));
        assert_eq!(label, "Ctrl+Alt+X");
        assert_eq!(
            hk,
            HotKey::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyX)
        );

        let (cmd_hk, cmd_label) = parse_panic_hotkey(Some("Cmd+Shift+P"));
        assert_eq!(cmd_label, "Cmd+Shift+P");
        assert_eq!(
            cmd_hk,
            HotKey::new(Some(Modifiers::SUPER | Modifiers::SHIFT), Code::KeyP)
        );

        let (fallback_hk, fallback_label) = parse_panic_hotkey(Some("Not+A+Real+Key"));
        assert_eq!(fallback_label, default_hotkey_spec());
        assert_eq!(fallback_hk.key, Code::KeyP);
    }
}
