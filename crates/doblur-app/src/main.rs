mod commands;
mod config;
mod gui;
mod hotkey;
mod ipc;
mod session;
mod theme;
mod tray;
mod watchdog;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use doblur_detect::{default_models_dir, verify_all_models, ModelVerificationState};
use tracing_subscriber::EnvFilter;

use crate::commands::{run_doctor, run_test_image, run_test_text};
use crate::config::{
    atomic_write_private, default_config_path, AppConfig, MaskStyleArg, OutputTarget, ProfileName,
    DEFAULT_CONFIG_TOML,
};
use crate::ipc::{default_socket_path, send_command};
use crate::session::{format_audit_summary, LiveSession, StartOptions};

/// Applies OS-level anti-core-dump and anti-ptrace hardening immediately on startup before
/// CLI parsing or spawning threads so unredacted frames in RAM are never dumped to disk or
/// inspected by unprivileged same-UID processes.
///
/// Set `DOBLUR_ALLOW_DEBUG=1` in release builds if you intentionally need to attach a profiler
/// or debugger.
fn harden_process() {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let _ = rustix::process::setrlimit(
            rustix::process::Resource::Core,
            rustix::process::Rlimit {
                current: Some(0),
                maximum: Some(0),
            },
        );
    }

    #[cfg(all(target_os = "linux", not(debug_assertions)))]
    {
        let allow_debug = std::env::var_os("DOBLUR_ALLOW_DEBUG")
            .as_deref()
            .is_some_and(|v| v == std::ffi::OsStr::new("1"));
        if !allow_debug {
            let _ = rustix::process::set_dumpable_behavior(
                rustix::process::DumpableBehavior::NotDumpable,
            );
        }
    }

    #[cfg(all(target_os = "macos", not(debug_assertions)))]
    {
        let allow_debug = std::env::var_os("DOBLUR_ALLOW_DEBUG")
            .as_deref()
            .is_some_and(|v| v == std::ffi::OsStr::new("1"));
        if !allow_debug {
            #[allow(unsafe_code)]
            unsafe {
                libc::ptrace(libc::PT_DENY_ATTACH, 0, std::ptr::null_mut(), 0);
            }
        }
    }
}

/// Installs a cross-platform `SIGINT` / `SIGTERM` handler returning a shared shutdown flag
/// so long-running loops (`vcam` and `watch`) exit cleanly and run `Drop` (zeroizing all frames).
pub(crate) fn install_shutdown_handler() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let flag_worker = Arc::clone(&flag);

    #[cfg(unix)]
    let watched = [async_signal::Signal::Int, async_signal::Signal::Term];
    #[cfg(not(unix))]
    let watched = [async_signal::Signal::Int];

    match async_signal::Signals::new(watched) {
        Ok(mut signals) => {
            let _ = std::thread::Builder::new()
                .name("doblur-signal-watch".to_string())
                .spawn(move || {
                    use futures_lite::StreamExt;
                    futures_lite::future::block_on(async {
                        if signals.next().await.is_some() {
                            flag_worker.store(true, Ordering::Release);
                        }
                    });
                });
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed to install OS signal handler for clean shutdown");
        }
    }

    flag
}

/// `doblur` — 100% local, zero-flash, fail-closed real-time screen-sharing redaction & virtual camera.
#[derive(Debug, Parser)]
#[command(name = "doblur", version, about, long_about = None)]
struct Cli {
    /// Path to custom TOML configuration file.
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start live zero-flash screen redaction to Live Preview Window and/or Virtual Camera.
    Start {
        /// Zero-based monitor index (defaults to primary monitor).
        #[arg(long)]
        monitor: Option<usize>,

        /// Security profile preset.
        #[arg(long, value_enum)]
        profile: Option<ProfileName>,

        /// Output destination (preview window, virtual camera, or both).
        #[arg(long, value_enum, default_value_t = OutputTarget::Preview)]
        output: OutputTarget,

        /// Masking style (default: solid-label, irreversible).
        #[arg(long, value_enum)]
        mask: Option<MaskStyleArg>,

        /// Zero-flash ring buffer delay in milliseconds (recommended: 100-150).
        #[arg(long)]
        delay_ms: Option<u64>,

        /// Target capture & output FPS (1-60).
        #[arg(long)]
        fps: Option<u32>,

        /// Explicit virtual camera device path (e.g. `/dev/video10` on Linux).
        #[arg(long)]
        vcam_device: Option<String>,

        /// Enable OS notification corner masking for this session.
        #[arg(long)]
        mask_notifications: bool,

        /// Safe-Apps Allowlist (comma-separated or repeatable, e.g. `--allow-app code,alacritty,firefox`).
        /// When set, EVERY visible window not matching an allowed app is blacked out in `< 1 ms`.
        #[arg(long = "allow-app", value_delimiter = ',')]
        allow_apps: Vec<String>,

        /// Disable sub-millisecond vertical scroll-offset tracking for this session.
        #[arg(long)]
        no_scroll_tracking: bool,
    },

    /// Run Auto-Arm Watchdog + System Tray: automatically arms Virtual Camera protection whenever
    /// OBS, Zoom, Discord, Teams, Google Meet, or Slack is running, and returns to low-RAM standby
    /// when they close.
    Watch {
        /// Zero-based monitor index (defaults to primary monitor).
        #[arg(long)]
        monitor: Option<usize>,

        /// Security profile preset (defaults to config `active_profile`).
        #[arg(long, value_enum)]
        profile: Option<ProfileName>,

        /// Masking style override.
        #[arg(long, value_enum)]
        mask: Option<MaskStyleArg>,

        /// Zero-flash ring buffer delay in milliseconds.
        #[arg(long)]
        delay_ms: Option<u64>,

        /// Target capture & output FPS (1-60).
        #[arg(long)]
        fps: Option<u32>,

        /// Explicit virtual camera device path (e.g. `/dev/video10` on Linux).
        #[arg(long)]
        vcam_device: Option<String>,

        /// Safe-Apps Allowlist (comma-separated or repeatable).
        #[arg(long = "allow-app", value_delimiter = ',')]
        allow_apps: Vec<String>,
    },

    /// Inspect OS permissions, displays, window inspection, OCR model SHA-256s, vcam, and benchmark latency.
    Doctor,

    /// Manage local on-device OCR models (never downloaded silently during live sessions).
    Models {
        #[command(subcommand)]
        action: ModelCommands,
    },

    /// Run the exact detection + redaction pipeline on a static image offline (ideal for CI & testing).
    TestImage {
        /// Input PNG/JPEG image path.
        input: PathBuf,
        /// Redacted output PNG path.
        output: PathBuf,
        /// Security profile preset.
        #[arg(long, value_enum)]
        profile: Option<ProfileName>,
        /// Masking style override.
        #[arg(long, value_enum)]
        mask: Option<MaskStyleArg>,
        /// Force built-in 5x7 bitmap OCR backend (useful for synthetic test images).
        #[arg(long)]
        bitmap_ocr: bool,
    },

    /// Test secret & PII classification rules on text, stdin, or built-in canary (never prints raw secrets).
    TestText {
        /// Security profile preset.
        #[arg(long, value_enum)]
        profile: Option<ProfileName>,
        /// Test against built-in synthetic multi-secret canary text.
        #[arg(long)]
        canary: bool,
        /// Read input text from standard input (`stdin`).
        #[arg(long)]
        stdin: bool,
        /// Exit with non-zero status if zero secrets are matched.
        #[arg(long)]
        expect_redacted: bool,
        /// Text to scan (omit when using `--canary` or `--stdin`).
        text: Option<String>,
    },

    /// Control a running local `doblur` session over its private Unix domain socket
    /// (ideal for Wayland compositor shortcuts and Stream Deck / macro buttons).
    Ctl {
        #[command(subcommand)]
        action: CtlCommands,
    },

    /// Initialize or inspect `~/.config/doblur/config.toml`.
    Config {
        #[command(subcommand)]
        action: ConfigCommands,
    },
}

#[derive(Debug, Subcommand)]
enum CtlCommands {
    /// Engage instant Panic Blackout shield.
    Panic,
    /// Engage Freeze-Safe-Frame panic shield.
    Freeze,
    /// Disengage panic shield and resume live redaction.
    Resume,
    /// Toggle Panic Blackout on/off.
    TogglePanic,
    /// Toggle Freeze-Safe-Frame on/off.
    ToggleFreeze,
    /// Toggle OS notification corner mask on/off.
    ToggleNotif,
    /// Hot-switch active security profile (`dev`, `streamer`, `strict`, `ai-agent`).
    Profile {
        #[arg(value_enum)]
        name: ProfileName,
    },
    /// Query live session status as 1-line JSON (zero secret text).
    Status,
}

#[derive(Debug, Subcommand)]
enum ModelCommands {
    /// Download local `ocrs` ONNX weights and verify their pinned SHA-256 digests.
    Download {
        /// Re-download even if verified models already exist.
        #[arg(long)]
        force: bool,
        /// Custom models directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Verify SHA-256 integrity of installed local models.
    Verify {
        /// Custom models directory override.
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigCommands {
    /// Write the default configuration template to `~/.config/doblur/config.toml`.
    Init {
        /// Overwrite existing config file if present.
        #[arg(long)]
        force: bool,
    },
    /// Print the resolved configuration file path.
    Path,
}

fn main() -> Result<()> {
    harden_process();

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Start {
            monitor,
            profile,
            output,
            mask,
            delay_ms,
            fps,
            vcam_device,
            mask_notifications,
            allow_apps,
            no_scroll_tracking,
        } => {
            let mut cfg = AppConfig::load(cli.config.as_deref())?;
            if let Some(p) = profile {
                cfg.apply_profile(p);
            }
            if !allow_apps.is_empty() {
                cfg.detection.allowed_apps = allow_apps;
            }
            if no_scroll_tracking {
                cfg.pipeline.scroll_tracking = false;
            }
            // Cap rten's Rayon OCR thread pool before any worker threads spawn so live 60 FPS
            // streaming keeps CPU and per-thread malloc arenas low for games, OBS, and calls.
            if std::env::var_os("RTEN_NUM_THREADS").is_none() && cfg.pipeline.ocr_threads > 0 {
                std::env::set_var("RTEN_NUM_THREADS", cfg.pipeline.ocr_threads.to_string());
            }

            let opts = StartOptions {
                monitor_index: monitor,
                output_target: output,
                mask_override: mask,
                delay_ms_override: delay_ms,
                fps_override: fps,
                vcam_device,
                mask_notifications,
                config_path: cli.config.clone().unwrap_or_else(default_config_path),
            };
            let session = LiveSession::start(&cfg, &opts)?;

            match output {
                OutputTarget::Preview | OutputTarget::Both => {
                    gui::run_preview_window(session)?;
                }
                OutputTarget::Vcam => {
                    let mut session = session;
                    let shutdown = install_shutdown_handler();
                    let _hotkey = hotkey::GlobalPanicHotkey::register(
                        Some(&cfg.panic.hotkey),
                        session.panic_controller.clone(),
                    );
                    let tray = tray::TrayIndicator::start(
                        session.tray_status(),
                        session.panic_controller.clone(),
                    );
                    println!(
                        "doblur streaming redacted feed from {} to Virtual Camera (buffer={} ms). Press Ctrl+C to stop.",
                        session.monitor_label, session.buffer_delay_ms
                    );
                    while !shutdown.load(Ordering::Acquire) {
                        tray.set_status(session.tray_status());
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                    tracing::info!(
                        "shutdown signal received — stopping Virtual Camera session cleanly"
                    );
                    session.stop();
                    println!(
                        "{}",
                        format_audit_summary(&session.audit_counters.snapshot())
                    );
                    drop(session);
                }
            }
        }
        Commands::Watch {
            monitor,
            profile,
            mask,
            delay_ms,
            fps,
            vcam_device,
            allow_apps,
        } => {
            let mut cfg = AppConfig::load(cli.config.as_deref())?;
            if let Some(p) = profile {
                cfg.apply_profile(p);
            }
            if !allow_apps.is_empty() {
                cfg.detection.allowed_apps = allow_apps;
            }
            if std::env::var_os("RTEN_NUM_THREADS").is_none() && cfg.pipeline.ocr_threads > 0 {
                std::env::set_var("RTEN_NUM_THREADS", cfg.pipeline.ocr_threads.to_string());
            }

            let opts = StartOptions {
                monitor_index: monitor,
                output_target: OutputTarget::Vcam,
                mask_override: mask,
                delay_ms_override: delay_ms,
                fps_override: fps,
                vcam_device,
                mask_notifications: cfg.notification_mask.enabled,
                config_path: cli.config.clone().unwrap_or_else(default_config_path),
            };
            watchdog::run_auto_arm_watchdog(&cfg, &opts)?;
        }
        Commands::Doctor => {
            run_doctor(cli.config.as_deref())?;
        }
        Commands::Models { action } => match action {
            ModelCommands::Download { force, dir } => {
                let target_dir = dir.unwrap_or_else(default_models_dir);
                println!(
                    "Downloading & verifying local OCR models into {}...",
                    target_dir.display()
                );
                let results = doblur_detect::download_all_models(&target_dir, force)?;
                for res in results {
                    println!(
                        "  [OK] {} -> {} (sha256: {}...)",
                        res.spec.filename,
                        res.path.display(),
                        &res.spec.sha256[..16]
                    );
                }
            }
            ModelCommands::Verify { dir } => {
                let target_dir = dir.unwrap_or_else(default_models_dir);
                let results = verify_all_models(&target_dir)?;
                let mut all_ok = true;
                for res in results {
                    match res.state {
                        ModelVerificationState::Verified => {
                            println!("  [OK]      {} ({})", res.spec.filename, res.path.display());
                        }
                        ModelVerificationState::Missing => {
                            all_ok = false;
                            println!("  [MISSING] {} ({})", res.spec.filename, res.path.display());
                        }
                        ModelVerificationState::ChecksumMismatch { actual } => {
                            all_ok = false;
                            println!(
                                "  [MISMATCH] {} expected={} actual={}",
                                res.spec.filename, res.spec.sha256, actual
                            );
                        }
                    }
                }
                if !all_ok {
                    anyhow::bail!(
                        "one or more local OCR models are missing or failed SHA-256 verification"
                    );
                }
            }
        },
        Commands::TestImage {
            input,
            output,
            profile,
            mask,
            bitmap_ocr,
        } => {
            run_test_image(
                &input,
                &output,
                cli.config.as_deref(),
                profile,
                mask,
                bitmap_ocr,
            )?;
        }
        Commands::TestText {
            profile,
            canary,
            stdin,
            expect_redacted,
            text,
        } => {
            run_test_text(
                cli.config.as_deref(),
                profile,
                canary,
                stdin,
                expect_redacted,
                text,
            )?;
        }
        Commands::Ctl { action } => {
            let cmd = match action {
                CtlCommands::Panic => "panic".to_string(),
                CtlCommands::Freeze => "freeze".to_string(),
                CtlCommands::Resume => "resume".to_string(),
                CtlCommands::TogglePanic => "toggle-panic".to_string(),
                CtlCommands::ToggleFreeze => "toggle-freeze".to_string(),
                CtlCommands::ToggleNotif => "toggle-notif".to_string(),
                CtlCommands::Profile { name } => format!("profile {}", name.as_str()),
                CtlCommands::Status => "status".to_string(),
            };
            let reply = send_command(&default_socket_path(), &cmd)?;
            println!("{reply}");
            if reply.starts_with("ERR ") {
                anyhow::bail!("{reply}");
            }
        }
        Commands::Config { action } => match action {
            ConfigCommands::Init { force } => {
                let path = cli.config.unwrap_or_else(default_config_path);
                if fs::symlink_metadata(&path).is_ok() && !force {
                    anyhow::bail!(
                        "config already exists at {} (pass `--force` to overwrite)",
                        path.display()
                    );
                }
                atomic_write_private(&path, DEFAULT_CONFIG_TOML.as_bytes())?;
                println!("Wrote default config to {}", path.display());
            }
            ConfigCommands::Path => {
                let path = cli.config.unwrap_or_else(default_config_path);
                println!("{}", path.display());
            }
        },
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn embedded_default_toml_parses_cleanly() {
        let cfg: AppConfig = toml::from_str(DEFAULT_CONFIG_TOML).unwrap();
        assert_eq!(cfg.active_profile, ProfileName::Dev);
        assert_eq!(cfg.pipeline.buffer_delay_ms, 120);
        assert_eq!(cfg.pipeline.detect_timeout_ms, 1200);
        assert!(cfg.build_mask_style(None).is_irreversible());
    }

    #[test]
    fn config_load_applies_active_profile_without_clobbering_explicit_overrides() {
        let dir = std::env::temp_dir().join(format!("doblur-cfg-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");

        // User set active_profile = "strict" and customized pad_x = 24.
        fs::write(
            &path,
            "active_profile = \"strict\"\n\n[pipeline]\npad_x = 24\n",
        )
        .unwrap();

        let cfg = AppConfig::load(Some(&path)).unwrap();
        assert_eq!(cfg.active_profile, ProfileName::Strict);
        assert!(
            cfg.detection.detect_ips,
            "strict profile should enable detect_ips"
        );
        assert!(!cfg.detection.ignore_localhost_ips);
        assert!(cfg.notification_mask.enabled);
        assert_eq!(cfg.mask.style, MaskStyleArg::Solid);
        assert_eq!(
            cfg.pipeline.pad_x, 24,
            "explicit user override must be preserved"
        );
        assert_eq!(
            cfg.pipeline.pad_y, 8,
            "default pad_y should receive strict profile value"
        );

        // Also test atomic save_pinned_regions including clearing back to empty.
        let r = doblur_core::Rect::new(10, 20, 300, 120);
        AppConfig::save_pinned_regions(&path, &[r]).unwrap();
        let loaded = AppConfig::load(Some(&path)).unwrap();
        assert_eq!(loaded.detection.pinned_regions, vec![[10, 20, 300, 120]]);

        AppConfig::save_pinned_regions(&path, &[]).unwrap();
        let cleared = AppConfig::load(Some(&path)).unwrap();
        assert!(cleared.detection.pinned_regions.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_presets_configure_expected_security_settings() {
        let mut cfg = AppConfig::default();
        cfg.apply_profile(ProfileName::Strict);
        assert!(cfg.detection.detect_ips);
        assert!(!cfg.detection.ignore_localhost_ips);
        assert!(cfg.detection.detect_user_paths);
        assert!((cfg.detection.entropy_threshold - 3.9).abs() < f64::EPSILON);
        assert!(cfg.notification_mask.enabled);
        assert!(cfg.pipeline.pad_x >= 14);

        // Switching Strict -> Dev must restore true Dev defaults!
        cfg.apply_profile(ProfileName::Dev);
        assert!(!cfg.detection.detect_ips);
        assert!(cfg.detection.ignore_localhost_ips);
        assert!(!cfg.detection.detect_user_paths);
        assert!((cfg.detection.entropy_threshold - 4.2).abs() < f64::EPSILON);
        assert!(!cfg.notification_mask.enabled);
    }

    #[test]
    fn test_image_pipeline_end_to_end_png_redaction() {
        let dir = std::env::temp_dir().join(format!("doblur-e2e-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input_path = dir.join("input.png");
        let output_path = dir.join("output.png");

        let fake_key = format!("sk-proj-{}", "ZzYyXxWwVvUuTtSsRrQqPpOo");
        let env_line = format!("OPENAI_API_KEY={fake_key}");
        let frame = doblur_detect::render_synthetic_terminal_frame(
            760,
            140,
            &[env_line.as_str(), "const SAFE = 42"],
            2,
        )
        .unwrap();

        let img =
            image::RgbaImage::from_raw(frame.width(), frame.height(), frame.as_slice().to_vec())
                .unwrap();
        img.save(&input_path).unwrap();

        run_test_image(
            &input_path,
            &output_path,
            None,
            Some(ProfileName::Dev),
            Some(MaskStyleArg::Solid),
            true,
        )
        .unwrap();

        let redacted = image::open(&output_path).unwrap().into_rgba8();
        let redacted_frame = doblur_core::Frame::from_rgba(
            redacted.width(),
            redacted.height(),
            redacted.into_raw(),
            1,
        )
        .unwrap();

        // Confirm zero secrets remain readable via pixel OCR on the saved PNG!
        let backend = doblur_detect::BitmapOcrBackend::new(2);
        let lines = doblur_detect::OcrBackend::recognize_region(
            &backend,
            &redacted_frame,
            doblur_core::Rect::new(0, 0, redacted_frame.width(), redacted_frame.height()),
        )
        .unwrap();
        let clf = doblur_detect::SecretClassifier::new(Default::default()).unwrap();
        for line in &lines {
            assert!(
                clf.scan_line(line.text()).is_empty(),
                "secret text survived PNG test-image redaction"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_arm_watchdog_matches_streaming_and_call_apps() {
        let triggers: Vec<String> = watchdog::DEFAULT_AUTO_ARM_APPS
            .iter()
            .map(|s| s.to_string())
            .collect();

        let benign_windows = vec![doblur_core::VisibleWindow {
            title: "main.rs — Visual Studio Code".to_string(),
            app_name: "code".to_string(),
            rect: doblur_core::Rect::new(0, 0, 1200, 800),
            is_focused: true,
        }];
        assert!(watchdog::find_active_trigger(&triggers, &benign_windows, &[]).is_none());

        let meet_windows = vec![doblur_core::VisibleWindow {
            title: "Google Meet - abc-defg-hij — Firefox".to_string(),
            app_name: "firefox".to_string(),
            rect: doblur_core::Rect::new(0, 0, 1200, 800),
            is_focused: true,
        }];
        assert_eq!(
            watchdog::find_active_trigger(&triggers, &meet_windows, &[]),
            Some("google meet".to_string())
        );

        let procs = vec!["systemd".to_string(), "obs".to_string()];
        assert_eq!(
            watchdog::find_active_trigger(&triggers, &benign_windows, &procs),
            Some("obs".to_string())
        );

        let obs64 = vec!["obs64.exe".to_string()];
        assert_eq!(
            watchdog::find_active_trigger(&triggers, &benign_windows, &obs64),
            Some("obs".to_string())
        );

        let obs_studio = vec!["obs-studio".to_string()];
        assert_eq!(
            watchdog::find_active_trigger(&triggers, &benign_windows, &obs_studio),
            Some("obs".to_string())
        );

        // False-arm regression checks: obsidian, jobs, blobs, bloom must NEVER trigger!
        let false_arm_windows = vec![
            doblur_core::VisibleWindow {
                title: "Daily Notes — Obsidian".to_string(),
                app_name: "obsidian".to_string(),
                rect: doblur_core::Rect::new(0, 0, 1200, 800),
                is_focused: true,
            },
            doblur_core::VisibleWindow {
                title: "GitHub Actions jobs & Azure Blobs — Bloom Filter Docs".to_string(),
                app_name: "brave-browser".to_string(),
                rect: doblur_core::Rect::new(0, 0, 1200, 800),
                is_focused: false,
            },
        ];
        let false_arm_procs = vec![
            "obsidian".to_string(),
            "jobs".to_string(),
            "blobs".to_string(),
            "bloom".to_string(),
        ];
        assert!(
            watchdog::find_active_trigger(&triggers, &false_arm_windows, &false_arm_procs)
                .is_none(),
            "obsidian/jobs/blobs/bloom must never false-arm the watchdog"
        );
    }

    #[test]
    fn detection_section_debug_hides_sensitive_terms_and_apps() {
        let mut cfg = AppConfig::default();
        cfg.detection.custom_blocklist = vec!["UltraSecretClientCodename".to_string()];
        cfg.detection.custom_regexes = vec![r"SECRET_REGEX_TOKEN_\d+".to_string()];
        cfg.detection.sensitive_apps = vec!["MyPrivateVaultApp".to_string()];
        cfg.detection.allowed_apps = vec!["MyInternalEditorApp".to_string()];

        let det_dbg = format!("{:?}", cfg.detection);
        let cfg_dbg = format!("{cfg:?}");

        for secret in [
            "UltraSecretClientCodename",
            "SECRET_REGEX_TOKEN_",
            "MyPrivateVaultApp",
            "MyInternalEditorApp",
        ] {
            assert!(
                !det_dbg.contains(secret),
                "DetectionSection Debug leaked `{secret}`: {det_dbg}"
            );
            assert!(
                !cfg_dbg.contains(secret),
                "AppConfig Debug leaked `{secret}`: {cfg_dbg}"
            );
        }

        assert!(det_dbg.contains("custom_blocklist_count: 1"));
        assert!(det_dbg.contains("custom_regexes_count: 1"));
        assert!(det_dbg.contains("sensitive_apps_count: 1"));
        assert!(det_dbg.contains("allowed_apps_count: 1"));
    }

    #[test]
    fn config_clamps_extreme_pipeline_and_detection_bounds() {
        let mut cfg = AppConfig::default();
        cfg.pipeline.buffer_delay_ms = 99_999;
        cfg.pipeline.target_fps = 60;
        cfg.pipeline.detect_timeout_ms = 5;
        cfg.pipeline.ocr_min_interval_ms = 99_999;
        cfg.pipeline.pad_x = 9_999;
        cfg.pipeline.pad_y = 5_000;
        cfg.detection.entropy_min_len = 1;

        let p_low = cfg.build_pipeline_config(1920, 1080, None, None, false);
        assert_eq!(p_low.buffer_delay, std::time::Duration::from_millis(2000));
        assert!((4..=64).contains(&p_low.ring_capacity));
        assert_eq!(p_low.detect_timeout, std::time::Duration::from_millis(50));
        assert_eq!(
            p_low.ocr_min_interval,
            std::time::Duration::from_millis(5000)
        );
        assert_eq!(p_low.pad_x, 200);
        assert_eq!(p_low.pad_y, 200);
        assert!(!p_low.strict_window_fail_closed);
        assert_eq!(cfg.build_secret_rules().entropy_min_len, 4);

        cfg.pipeline.detect_timeout_ms = 999_999;
        cfg.detection.entropy_min_len = 9_999;
        cfg.active_profile = ProfileName::Strict;
        let p_high = cfg.build_pipeline_config(1920, 1080, None, None, false);
        assert_eq!(
            p_high.detect_timeout,
            std::time::Duration::from_millis(10_000)
        );
        assert!(p_high.strict_window_fail_closed);
        assert_eq!(cfg.build_secret_rules().entropy_min_len, 256);

        let tr =
            config::notification_rect_for_corner(config::NotificationCorner::TopRight, 1920, 1080);
        assert_eq!(tr, doblur_core::Rect::new(1500, 0, 420, 180));
        let bl =
            config::notification_rect_for_corner(config::NotificationCorner::BottomLeft, 300, 100);
        assert_eq!(bl, doblur_core::Rect::new(0, 0, 300, 100));
    }

    #[test]
    fn atomic_write_private_enforces_0600_refuses_symlinks_and_caps_load_size() {
        let dir = std::env::temp_dir().join(format!("doblur-sec-io-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let target = dir.join("config.toml");
        atomic_write_private(&target, b"active_profile = \"dev\"\n").unwrap();
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "active_profile = \"dev\"\n"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let mode = fs::metadata(&target).unwrap().mode() & 0o777;
            assert_eq!(mode, 0o600, "atomic_write_private must create 0600 files");

            let link_path = dir.join("symlink.toml");
            std::os::unix::fs::symlink(&target, &link_path).unwrap();
            let err = atomic_write_private(&link_path, b"evil = true\n").unwrap_err();
            assert!(
                err.to_string().contains("symlink"),
                "expected symlink refusal error, got: {err}"
            );
        }

        AppConfig::save_custom_blocklist(
            &target,
            &["AcmeSecret".to_string(), "internal.corp".to_string()],
        )
        .unwrap();
        let reloaded = AppConfig::load(Some(&target)).unwrap();
        assert_eq!(
            reloaded.detection.custom_blocklist,
            vec!["AcmeSecret".to_string(), "internal.corp".to_string()]
        );

        // Oversized config (> 1 MiB) must be rejected cleanly.
        let huge = dir.join("huge.toml");
        let payload = vec![b'#'; (config::MAX_CONFIG_BYTES as usize) + 64];
        fs::write(&huge, payload).unwrap();
        let err = AppConfig::load(Some(&huge)).unwrap_err();
        assert!(
            err.to_string().contains("1 MiB"),
            "expected 1 MiB cap error, got: {err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_text_canary_masks_secrets_and_never_echoes_raw_tokens() {
        let canary = commands::build_canary_text();
        let report = commands::evaluate_text_redaction(&canary, &AppConfig::default()).unwrap();

        assert!(
            report.total_matches >= 8,
            "expected >= 8 canary matches, got {}",
            report.total_matches
        );
        assert!(report.redacted.contains("[REDACTED:"));
        assert!(
            report.redacted.contains("const SAFE_PORT: u16 = 8080;"),
            "benign line should remain intact"
        );

        for raw_token in [
            "AbCdEfGhIjKlMnOpQrStUvWxYz012345",
            "IOSFODNN7EXAMPLE",
            "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
            "eyJhbGciOiJIUzI1NiJ9",
            "superSecretPass99",
            "alice.dev@example.com",
            "4111-1111-1111-1111",
        ] {
            assert!(
                !report.redacted.contains(raw_token),
                "raw secret token `{raw_token}` leaked into test-text output:\n{}",
                report.redacted
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn local_unix_ipc_roundtrip_controls_and_status() {
        use std::io::{Read, Write};
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::{AtomicU32, AtomicU8};
        use std::sync::RwLock;

        let sock_dir =
            std::env::temp_dir().join(format!("doblur-ipc-test-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&sock_dir);
        let sock_path = sock_dir.join("doblur.sock");

        let cfg = AppConfig::default();
        let clf = doblur_detect::SecretClassifier::new(cfg.build_secret_rules()).unwrap();
        let detector = Arc::new(doblur_detect::LayeredDetector::new(clf, None, None));
        let panic_ctrl = doblur_core::PanicController::new(doblur_core::PanicMode::Blackout);
        let live_status = Arc::new(AtomicU8::new(session::LIVE_STATUS_CLEAN));
        let active_profile = Arc::new(RwLock::new(ProfileName::Dev));
        let mask_style = Arc::new(RwLock::new(doblur_core::MaskStyle::Blur { radius: 10 }));
        let strict_window_fail_closed = Arc::new(AtomicBool::new(false));
        let force_rescan = Arc::new(AtomicBool::new(false));
        let notif_enabled = Arc::new(AtomicBool::new(false));
        let notif_mask = Arc::new(RwLock::new(None));

        let controls = ipc::IpcControls {
            panic_controller: panic_ctrl.clone(),
            live_status: Arc::clone(&live_status),
            live_fps_x10: Arc::new(AtomicU32::new(300)),
            audit_counters: Arc::new(doblur_core::SessionAuditCounters::new()),
            detector,
            active_profile: Arc::clone(&active_profile),
            custom_blocklist: Arc::new(RwLock::new(Vec::new())),
            mask_style: Arc::clone(&mask_style),
            strict_window_fail_closed: Arc::clone(&strict_window_fail_closed),
            notification_enabled: Arc::clone(&notif_enabled),
            notification_corner: Arc::new(RwLock::new(config::NotificationCorner::TopRight)),
            notification_mask: Arc::clone(&notif_mask),
            force_rescan: Arc::clone(&force_rescan),
            ocr_active: true,
            physical_dims: (1920, 1080),
            base_config: cfg,
        };

        let mut server = ipc::IpcServer::start(sock_path.clone(), controls).unwrap();

        let dir_mode = fs::symlink_metadata(&sock_dir).unwrap().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "IPC socket dir must have 0700 permissions");
        let mode = fs::symlink_metadata(&sock_path).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600, "IPC socket must have 0600 permissions");

        let status1 = ipc::send_command(&sock_path, "status").unwrap();
        assert_eq!(
            status1,
            r#"{"state":"active","profile":"dev","redactions":0,"fps":30.0,"ocr_active":true,"notif":false}"#
        );

        // Even if live_status transiently held LIVE_STATUS_REDACTING with 0 redactions,
        // status must report "state":"active" (never "redacting" with redactions == 0).
        live_status.store(session::LIVE_STATUS_REDACTING, Ordering::Release);
        assert!(ipc::send_command(&sock_path, "status")
            .unwrap()
            .contains(r#""state":"active""#));
        live_status.store(session::LIVE_STATUS_CLEAN, Ordering::Release);

        assert_eq!(
            ipc::send_command(&sock_path, "freeze").unwrap(),
            "OK freeze"
        );
        assert!(panic_ctrl.is_active());
        assert_eq!(panic_ctrl.mode(), doblur_core::PanicMode::FreezeSafeFrame);
        assert!(ipc::send_command(&sock_path, "status")
            .unwrap()
            .contains(r#""state":"freeze""#));

        assert_eq!(ipc::send_command(&sock_path, "panic").unwrap(), "OK panic");
        assert!(panic_ctrl.is_active());
        assert_eq!(panic_ctrl.mode(), doblur_core::PanicMode::Blackout);
        assert!(ipc::send_command(&sock_path, "status")
            .unwrap()
            .contains(r#""state":"panic""#));

        assert_eq!(
            ipc::send_command(&sock_path, "resume").unwrap(),
            "OK resume"
        );
        assert!(!panic_ctrl.is_active());
        assert!(ipc::send_command(&sock_path, "status")
            .unwrap()
            .contains(r#""state":"active""#));

        assert_eq!(
            ipc::send_command(&sock_path, "toggle-notif").unwrap(),
            "OK notif=on"
        );
        assert!(notif_enabled.load(Ordering::Acquire));
        assert!(notif_mask.read().unwrap().is_some());
        assert!(ipc::send_command(&sock_path, "status")
            .unwrap()
            .contains(r#""notif":true"#));

        // Switching to strict must enable strict_window_fail_closed, force irreversible mask
        // style (replacing Blur), enable notification mask, and set force_rescan.
        assert_eq!(
            ipc::send_command(&sock_path, "profile strict").unwrap(),
            "OK profile=strict"
        );
        assert_eq!(*active_profile.read().unwrap(), ProfileName::Strict);
        assert!(strict_window_fail_closed.load(Ordering::Acquire));
        assert!(mask_style.read().unwrap().is_irreversible());
        assert!(notif_enabled.load(Ordering::Acquire));
        assert!(force_rescan.load(Ordering::Acquire));

        let status2 = ipc::send_command(&sock_path, "status").unwrap();
        assert!(status2.contains(r#""profile":"strict""#));
        assert!(status2.contains(r#""notif":true"#));

        // Switching back to dev must disable strict_window_fail_closed and notification mask.
        assert_eq!(
            ipc::send_command(&sock_path, "profile dev").unwrap(),
            "OK profile=dev"
        );
        assert_eq!(*active_profile.read().unwrap(), ProfileName::Dev);
        assert!(!strict_window_fail_closed.load(Ordering::Acquire));
        assert!(!notif_enabled.load(Ordering::Acquire));
        assert!(ipc::send_command(&sock_path, "status")
            .unwrap()
            .contains(r#""notif":false"#));

        // Oversized command (> 512 bytes) must return an explicit `ERR ...` reply.
        {
            let mut s = UnixStream::connect(&sock_path).unwrap();
            let oversized = format!("{}\n", "a".repeat(600));
            s.write_all(oversized.as_bytes()).unwrap();
            s.flush().unwrap();
            let mut reply = String::new();
            s.read_to_string(&mut reply).unwrap();
            assert!(
                reply.starts_with("ERR "),
                "expected ERR for oversized command, got: {reply:?}"
            );
        }

        // Invalid UTF-8 command must return an explicit `ERR ...` reply.
        {
            let mut s = UnixStream::connect(&sock_path).unwrap();
            s.write_all(&[0xFF, 0xFE, b'\n']).unwrap();
            s.flush().unwrap();
            let mut reply = String::new();
            s.read_to_string(&mut reply).unwrap();
            assert!(
                reply.starts_with("ERR "),
                "expected ERR for non-UTF-8 command, got: {reply:?}"
            );
        }

        server.stop();
        assert!(
            !sock_path.exists(),
            "IPC socket should be cleaned up on server stop"
        );
        let _ = fs::remove_dir_all(&sock_dir);
    }
}
