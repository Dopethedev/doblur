mod commands;
mod config;
mod gui;
mod hotkey;
mod session;
mod tray;
mod watchdog;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use doblur_detect::{default_models_dir, verify_all_models, ModelVerificationState};
use tracing_subscriber::EnvFilter;

use crate::commands::{run_doctor, run_test_image};
use crate::config::{
    default_config_path, AppConfig, MaskStyleArg, OutputTarget, ProfileName, DEFAULT_CONFIG_TOML,
};
use crate::session::{LiveSession, StartOptions};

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

    /// Initialize or inspect `~/.config/doblur/config.toml`.
    Config {
        #[command(subcommand)]
        action: ConfigCommands,
    },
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
        Commands::Config { action } => match action {
            ConfigCommands::Init { force } => {
                let path = cli.config.unwrap_or_else(default_config_path);
                if path.exists() && !force {
                    anyhow::bail!(
                        "config already exists at {} (pass `--force` to overwrite)",
                        path.display()
                    );
                }
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, DEFAULT_CONFIG_TOML)
                    .with_context(|| format!("failed to write {}", path.display()))?;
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
        assert!(cfg.notification_mask.enabled);
        assert!(cfg.pipeline.pad_x >= 14);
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
}
