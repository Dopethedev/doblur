//! Auto-Arm Watchdog (`doblur watch`) — automatically arms Zero-Flash Virtual Camera
//! protection when OBS, Zoom, Discord, Teams, Google Meet, Slack, or Loom starts, and
//! disarms cleanly (releasing RAM & `/dev/videoX`) once all trigger apps close.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::Result;
use doblur_core::{PanicController, VisibleWindow};
use doblur_platform::{WindowInspector, XcapWindowInspector};
use tracing::{info, warn};

use crate::config::AppConfig;
use crate::hotkey::GlobalPanicHotkey;
use crate::session::{format_audit_summary, LiveSession, StartOptions};
use crate::tray::{TrayIndicator, TrayStatus};

const WATCHDOG_WINDOW_ERR_LOG_COOLDOWN: Duration = Duration::from_secs(30);

/// Default streaming / video-call apps that trigger Auto-Arm protection.
pub const DEFAULT_AUTO_ARM_APPS: &[&str] = &[
    "obs",
    "zoom",
    "discord",
    "teams",
    "google meet",
    "meet.google.com",
    "slack",
    "loom",
    "skype",
    "webex",
];

/// Matches `needle_lower` inside `haystack_lower` only on non-alphanumeric word boundaries
/// so `"obs"` matches `"OBS 30.2 - Profile"` and `"obs-studio"` without false-arming on
/// `"obsidian"`, `"jobs"`, `"blobs"`, or `"bloom"`.
fn matches_word_boundary(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() || haystack_lower.len() < needle_lower.len() {
        return false;
    }
    let mut search_from = 0usize;
    while let Some(rel) = haystack_lower[search_from..].find(needle_lower) {
        let start = search_from + rel;
        let end = start + needle_lower.len();
        let left_ok = haystack_lower[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack_lower[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        // Advance past the first character of this match to keep searching.
        let step = haystack_lower[start..]
            .chars()
            .next()
            .map(char::len_utf8)
            .unwrap_or(1);
        search_from = start + step;
    }
    false
}

/// Matches a running process name (`comm` / executable stem) against `pat_lower` using exact
/// match or prefix + separator/digit (e.g. `"obs"`, `"obs64"`, `"obs-studio"`, `"zoom.real"`),
/// preventing substring false-arms such as `"obsidian"`, `"jobs"`, `"blobs"`, or `"bloom"`.
fn matches_process_name(proc_lower: &str, pat_lower: &str) -> bool {
    if pat_lower.is_empty() {
        return false;
    }
    let base = proc_lower
        .trim()
        .trim_end_matches(".exe")
        .trim_end_matches(".bin")
        .trim_end_matches(".appimage");

    if base == pat_lower {
        return true;
    }
    base.strip_prefix(pat_lower).is_some_and(|rest| {
        rest.starts_with(|c: char| matches!(c, '-' | '_' | '.' | ' ') || c.is_ascii_digit())
    })
}

/// Checks whether any visible window or running process matches a configured trigger app.
pub fn find_active_trigger(
    triggers_lower: &[String],
    windows: &[VisibleWindow],
    process_names: &[String],
) -> Option<String> {
    if triggers_lower.is_empty() {
        return None;
    }
    for win in windows {
        let title_l = win.title.to_ascii_lowercase();
        let app_l = win.app_name.to_ascii_lowercase();
        for pat in triggers_lower {
            if matches_word_boundary(&title_l, pat)
                || matches_process_name(&app_l, pat)
                || matches_word_boundary(&app_l, pat)
            {
                return Some(pat.clone());
            }
        }
    }
    for proc_name in process_names {
        let proc_l = proc_name.to_ascii_lowercase();
        for pat in triggers_lower {
            if matches_process_name(&proc_l, pat) {
                return Some(pat.clone());
            }
        }
    }
    None
}

/// Lists running process names cheaply (`< 0.5 ms` via `/proc` on Linux; empty fallback on other OSes
/// where `XcapWindowInspector` provides live window titles & app names).
fn list_running_process_names() -> Vec<String> {
    #[cfg(target_os = "linux")]
    {
        let mut names = Vec::new();
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return names;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(s) = fname.to_str() else {
                continue;
            };
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) {
                let trimmed = comm.trim();
                if !trimmed.is_empty() && trimmed != "doblur" {
                    names.push(trimmed.to_string());
                }
            }
        }
        names
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

/// Runs the Auto-Arm Watchdog loop until interrupted (`Ctrl+C` / `SIGTERM`).
pub fn run_auto_arm_watchdog(cfg: &AppConfig, opts: &StartOptions) -> Result<()> {
    let triggers_lower: Vec<String> = cfg
        .auto_arm
        .trigger_apps
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    if triggers_lower.is_empty() {
        anyhow::bail!(
            "auto_arm.trigger_apps is empty — configure at least one trigger app in config.toml"
        );
    }

    let poll_interval = Duration::from_millis(cfg.auto_arm.poll_interval_ms.clamp(250, 10_000));
    let disarm_grace = Duration::from_secs(cfg.auto_arm.disarm_grace_secs.max(1));

    let shutdown = crate::install_shutdown_handler();
    let shared_panic = PanicController::new(cfg.panic_mode());
    let _hotkey = GlobalPanicHotkey::register(Some(&cfg.panic.hotkey), shared_panic.clone());
    let tray = TrayIndicator::start(TrayStatus::Standby, shared_panic.clone());
    let inspector = XcapWindowInspector;

    println!(
        "doblur Auto-Arm Watchdog active (watching {} app(s): {}). Press Ctrl+C to stop.",
        triggers_lower.len(),
        triggers_lower.join(", ")
    );

    let mut active_session: Option<LiveSession> = None;
    let mut last_trigger_seen: Option<Instant> = None;
    let mut last_window_err_log: Option<Instant> = None;

    while !shutdown.load(Ordering::Acquire) {
        let windows = match inspector.visible_windows((0, 0)) {
            Ok(list) => list,
            Err(err) => {
                if last_window_err_log
                    .is_none_or(|t| t.elapsed() >= WATCHDOG_WINDOW_ERR_LOG_COOLDOWN)
                {
                    warn!(
                        error = %err,
                        "Auto-Arm Watchdog failed to enumerate visible windows; falling back to process list"
                    );
                    last_window_err_log = Some(Instant::now());
                }
                Vec::new()
            }
        };
        let procs = list_running_process_names();
        let matched = find_active_trigger(&triggers_lower, &windows, &procs);

        match (&mut active_session, matched) {
            (None, Some(trigger)) => {
                info!(trigger = %trigger, "Auto-Arm trigger detected — arming Zero-Flash Privacy Shield");
                println!("[AUTO-ARM] Detected `{trigger}` — starting doblur protection...");
                match LiveSession::start_with_panic(cfg, opts, shared_panic.clone()) {
                    Ok(sess) => {
                        tray.set_status(sess.tray_status());
                        active_session = Some(sess);
                        last_trigger_seen = Some(Instant::now());
                    }
                    Err(err) => {
                        warn!(error = %err, "Auto-Arm failed to start live session; retrying next poll");
                        tray.set_status(TrayStatus::PanicOrShield);
                    }
                }
            }
            (Some(sess), Some(_)) => {
                last_trigger_seen = Some(Instant::now());
                tray.set_status(sess.tray_status());
            }
            (Some(sess), None) => {
                tray.set_status(sess.tray_status());
                let elapsed = last_trigger_seen
                    .map(|t| t.elapsed())
                    .unwrap_or(disarm_grace);
                if elapsed >= disarm_grace {
                    info!("all Auto-Arm trigger apps closed — disarming doblur to standby");
                    println!(
                        "[AUTO-ARM] All call/stream apps closed — returning to low-RAM standby."
                    );
                    if let Some(mut sess) = active_session.take() {
                        sess.stop();
                        println!("{}", format_audit_summary(&sess.audit_counters.snapshot()));
                    }
                    tray.set_status(TrayStatus::Standby);
                }
            }
            (None, None) => {
                tray.set_status(TrayStatus::Standby);
            }
        }

        // Sleep in short slices so tray status (Redacting/FailClosed/Panic) and Ctrl+C/SIGTERM
        // respond within <= 100 ms instead of waiting the full watchdog poll interval.
        let wake_at = Instant::now() + poll_interval;
        while !shutdown.load(Ordering::Acquire) {
            if let Some(ref sess) = active_session {
                tray.set_status(sess.tray_status());
            }
            let now = Instant::now();
            if now >= wake_at {
                break;
            }
            std::thread::sleep((wake_at - now).min(Duration::from_millis(100)));
        }
    }

    info!("shutdown signal received — stopping Auto-Arm Watchdog cleanly");
    if let Some(mut sess) = active_session.take() {
        sess.stop();
        println!("{}", format_audit_summary(&sess.audit_counters.snapshot()));
    }
    Ok(())
}
