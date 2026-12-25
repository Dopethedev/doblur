use std::env;

use crate::capture::list_monitors;
use crate::traits::WindowInspector;
use crate::vcam::virtual_cam_setup_hint;
use crate::windows::XcapWindowInspector;

/// Structured environment health report for `doblur doctor`.
#[derive(Debug, Clone)]
pub struct PlatformDiagnostics {
    pub os: &'static str,
    pub display_session: String,
    pub monitor_count: usize,
    pub monitor_summary: Vec<String>,
    pub capture_ok: bool,
    pub capture_detail: String,
    pub window_inspector_ok: bool,
    pub window_inspector_detail: String,
    pub virtualcam_feature_enabled: bool,
    pub virtualcam_ready: bool,
    pub virtualcam_detail: String,
    pub virtualcam_setup_hint: &'static str,
}

/// Runs non-intrusive OS permission, display, window-inspector, and virtual camera checks.
pub fn run_platform_diagnostics() -> PlatformDiagnostics {
    let os = env::consts::OS;
    let display_session = detect_display_session();

    let (capture_ok, monitor_count, monitor_summary, capture_detail) = match list_monitors() {
        Ok(mons) if !mons.is_empty() => {
            let summary = mons
                .iter()
                .map(|m| {
                    format!(
                        "[{}] {} ({}x{} at {},{}{})",
                        m.index,
                        m.name,
                        m.width,
                        m.height,
                        m.x,
                        m.y,
                        if m.is_primary { ", primary" } else { "" }
                    )
                })
                .collect();
            (
                true,
                mons.len(),
                summary,
                format!("Detected {} display(s) via xcap", mons.len()),
            )
        }
        Ok(_) => (
            false,
            0,
            Vec::new(),
            "No displays detected (headless session or missing display permissions)".to_string(),
        ),
        Err(err) => (false, 0, Vec::new(), format!("Display check failed: {err}")),
    };

    let (window_inspector_ok, window_inspector_detail) =
        match XcapWindowInspector.visible_windows((0, 0)) {
            Ok(wins) if !wins.is_empty() => (
                true,
                format!(
                    "Enumerated {} visible window(s) via {} for <1ms app blackout",
                    wins.len(),
                    XcapWindowInspector.backend_name()
                ),
            ),
            Ok(_) => (
                false,
                format!(
                    "Window inspector ({}) returned 0 visible windows — <1ms sensitive-app blackout & auto-arm window triggers may not work on this display session",
                    XcapWindowInspector.backend_name()
                ),
            ),
            Err(err) => (false, format!("Window inspection unavailable: {err}")),
        };

    let virtualcam_feature_enabled = cfg!(feature = "virtualcam");
    let (virtualcam_ready, virtualcam_detail) = check_virtual_cam_status();

    PlatformDiagnostics {
        os,
        display_session,
        monitor_count,
        monitor_summary,
        capture_ok,
        capture_detail,
        window_inspector_ok,
        window_inspector_detail,
        virtualcam_feature_enabled,
        virtualcam_ready,
        virtualcam_detail,
        virtualcam_setup_hint: virtual_cam_setup_hint(),
    }
}

fn detect_display_session() -> String {
    #[cfg(target_os = "linux")]
    {
        let session = env::var("XDG_SESSION_TYPE").unwrap_or_else(|_| "unknown".to_string());
        let wayland = env::var("WAYLAND_DISPLAY").ok();
        let x11 = env::var("DISPLAY").ok();
        format!(
            "XDG_SESSION_TYPE={session}, WAYLAND_DISPLAY={}, DISPLAY={}",
            wayland.as_deref().unwrap_or("unset"),
            x11.as_deref().unwrap_or("unset")
        )
    }
    #[cfg(target_os = "macos")]
    {
        "macOS Quartz / Screen Recording TCC".to_string()
    }
    #[cfg(target_os = "windows")]
    {
        "Windows Desktop Window Manager (DXGI / WGC)".to_string()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        "unknown".to_string()
    }
}

fn check_virtual_cam_status() -> (bool, String) {
    #[cfg(all(feature = "virtualcam", target_os = "linux"))]
    {
        crate::vcam::linux_vcam_diagnostics()
    }

    #[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
    {
        let backends = virtualcam::available_backends();
        let available: Vec<&str> = backends.iter().map(|b| b.name).collect();
        if !available.is_empty() {
            return (
                true,
                format!(
                    "Available virtual camera backend(s): {}",
                    available.join(", ")
                ),
            );
        }
        (
            false,
            "No virtual camera backend ready (load OS virtual camera driver)".to_string(),
        )
    }

    #[cfg(not(feature = "virtualcam"))]
    {
        #[cfg(target_os = "linux")]
        {
            let has_v4l2 = std::path::Path::new("/sys/module/v4l2loopback").exists();
            let detail = if has_v4l2 {
                "v4l2loopback kernel module loaded; rebuild with `--features virtualcam` to enable vcam output".to_string()
            } else {
                "v4l2loopback kernel module not loaded and binary built without `--features virtualcam`".to_string()
            };
            (false, detail)
        }
        #[cfg(not(target_os = "linux"))]
        {
            (
                false,
                "Built without `--features virtualcam` (Live Preview Window is always available)"
                    .to_string(),
            )
        }
    }
}
