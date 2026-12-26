use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use crossbeam_channel::{bounded, Receiver, Sender};
use doblur_core::{
    AuditSnapshot, FrameDetector, FramePool, MaskStyle, OutputFrame, PanicController,
    PipelineConfig, Rect, SessionAuditCounters, VisibleWindow, ZeroFlashPipeline,
};
use doblur_detect::{
    default_models_dir, DetectError, LayeredDetector, OcrBackend, SecretClassifier,
};
use doblur_platform::{
    MultiOutputSink, PlatformError, RedactedFramePacket, ScreenCapturer, VideoOutputSink,
    VirtualCamSink, WindowInspector, XcapCapturer, XcapWindowInspector,
};
use tracing::{error, info, warn};

use crate::config::{
    compute_notification_rect, notification_rect_for_corner, AppConfig, MaskStyleArg,
    NotificationCorner, OutputTarget, ProfileName,
};
use crate::ipc::{default_socket_path, IpcControls, IpcServer};
use crate::tray::TrayStatus;

pub(crate) const LIVE_STATUS_CLEAN: u8 = 0;
pub(crate) const LIVE_STATUS_REDACTING: u8 = 1;
pub(crate) const LIVE_STATUS_FAIL_CLOSED: u8 = 2;

const WINDOW_POLL_INTERVAL: Duration = Duration::from_millis(33);
const WINDOW_STALE_THRESHOLD: Duration = Duration::from_millis(500);
const WINDOW_ERROR_LOG_COOLDOWN: Duration = Duration::from_secs(5);
const PREVIEW_MAX_WIDTH: u32 = 1920;

/// Built detector together with OCR readiness metadata for UI/CLI/IPC diagnostics.
#[derive(Debug)]
pub struct BuiltDetector {
    pub detector: Arc<LayeredDetector>,
    pub ocr_active: bool,
    pub ocr_engine_label: String,
}

/// Builds the local multi-layer detector (`SecretClassifier` + local `ocrs` / GPU OCR if models
/// are verified in a single TOCTOU-free read).
///
/// - Fails closed with an explicit error if local OCR model files fail SHA-256 verification.
/// - Fails closed on startup in `ProfileName::Strict` if local OCR models are missing.
pub fn build_live_detector(config: &AppConfig, force_bitmap_ocr: bool) -> Result<BuiltDetector> {
    let classifier = SecretClassifier::new(config.build_secret_rules())?;

    if force_bitmap_ocr {
        return Ok(BuiltDetector {
            detector: Arc::new(LayeredDetector::new(
                classifier,
                Some(Arc::new(doblur_detect::BitmapOcrBackend::new(2))),
                None,
            )),
            ocr_active: true,
            ocr_engine_label: "Bitmap OCR (5x7)".to_string(),
        });
    }

    match load_verified_ocrs_backend()? {
        Some((ocr_backend, label)) => Ok(BuiltDetector {
            detector: Arc::new(LayeredDetector::new(classifier, Some(ocr_backend), None)),
            ocr_active: true,
            ocr_engine_label: label,
        }),
        None => {
            if config.active_profile == ProfileName::Strict {
                let dir = default_models_dir();
                bail!(
                    "FAIL-CLOSED (strict profile): local OCR models are missing in {}. Refusing to start without on-screen text secret detection — run `doblur models download` first.",
                    dir.display()
                );
            }
            warn!(
                "local OCR models not installed yet — running with <1ms sensitive-app blackout only; run `doblur models download` for full on-screen text secret detection"
            );
            Ok(BuiltDetector {
                detector: Arc::new(LayeredDetector::new(classifier, None, None)),
                ocr_active: false,
                ocr_engine_label: "Window-Only (OCR models missing)".to_string(),
            })
        }
    }
}

fn load_verified_ocrs_backend() -> Result<Option<(Arc<dyn OcrBackend>, String)>> {
    let dir = default_models_dir();

    // Prefer hardware GPU OCR (`CUDA` / `CoreML` / `DirectML`) when built with `--features gpu-ocr`,
    // seamlessly falling back to pure-Rust CPU `ocrs` if GPU execution provider is unavailable.
    // Both backends perform single-read TOCTOU-free SHA-256 verification before loading weights.
    if doblur_detect::gpu_ocr_compiled() {
        match doblur_detect::OrtGpuOcrBackend::from_model_dir_verified(&dir) {
            Ok(gpu_backend) => {
                let label = format!("GPU OCR ({})", gpu_backend.name());
                info!(
                    backend = gpu_backend.name(),
                    models_dir = %dir.display(),
                    "loaded verified GPU-accelerated local OCR models"
                );
                return Ok(Some((Arc::new(gpu_backend), label)));
            }
            Err(DetectError::ModelMissing { .. }) => {
                return Ok(None);
            }
            Err(DetectError::ChecksumMismatch {
                name,
                expected,
                actual,
            }) => {
                bail!(
                    "FAIL-CLOSED: local OCR model `{name}` failed SHA-256 verification (expected {expected}, got {actual}). Refusing to start with unverified/tampered weights — run `doblur models download --force` to repair."
                );
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "GPU OCR unavailable at runtime; falling back cleanly to CPU ocrs"
                );
            }
        }
    }

    match doblur_detect::OcrsBackend::from_model_dir_verified(&dir) {
        Ok(backend) => {
            info!(models_dir = %dir.display(), "loaded verified local ocrs neural models");
            Ok(Some((Arc::new(backend), "CPU OCR (ocrs)".to_string())))
        }
        Err(DetectError::ModelMissing { .. }) => Ok(None),
        Err(DetectError::ChecksumMismatch {
            name,
            expected,
            actual,
        }) => {
            bail!(
                "FAIL-CLOSED: local OCR model `{name}` failed SHA-256 verification (expected {expected}, got {actual}). Refusing to start with unverified/tampered weights — run `doblur models download --force` to repair."
            );
        }
        Err(err) => {
            bail!(
                "FAIL-CLOSED: failed to load verified local OCR models from {}: {err}",
                dir.display()
            );
        }
    }
}

/// Snapshot of visible OS windows with freshness & consecutive-error tracking for fail-closed handling.
struct WindowSnapshot {
    windows: Option<Arc<Vec<VisibleWindow>>>,
    updated_at: Instant,
    consecutive_errors: u32,
}

/// Zero-churn non-blocking preview output sink that recycles RGBA buffers from a 2-slot pool
/// and downscales >1920px frames for crisp, low-RAM Live Preview rendering.
struct NonBlockingPreviewSink {
    tx: Sender<RedactedFramePacket>,
    pool_rx: Receiver<Vec<u8>>,
}

impl std::fmt::Debug for NonBlockingPreviewSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonBlockingPreviewSink").finish()
    }
}

impl VideoOutputSink for NonBlockingPreviewSink {
    fn send_frame(&mut self, output: &OutputFrame) -> std::result::Result<(), PlatformError> {
        if !self.tx.is_full() {
            let reuse_buf = self.pool_rx.try_recv().ok();
            let pkt = RedactedFramePacket::from_output_reusing(
                output,
                reuse_buf,
                Some(PREVIEW_MAX_WIDTH),
            );
            let _ = self.tx.try_send(pkt);
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "live-preview"
    }
}

/// Formats a privacy-safe category redaction summary from an [`AuditSnapshot`] (zero secret text).
pub fn format_audit_summary(snapshot: &AuditSnapshot) -> String {
    if snapshot.counts.is_empty() {
        return format!(
            "Session redaction summary: 0 redactions across {} frame(s), {} fail-closed event(s)",
            snapshot.frames_redacted, snapshot.fail_closed_events
        );
    }
    let breakdown: Vec<String> = snapshot
        .counts
        .iter()
        .map(|(cat, count)| format!("{cat:?}: {count}"))
        .collect();
    format!(
        "Session redaction summary: {} redaction(s) across {} frame(s), {} fail-closed event(s) [{}]",
        snapshot.total_redactions,
        snapshot.frames_redacted,
        snapshot.fail_closed_events,
        breakdown.join(", ")
    )
}

/// Running live redaction session managing capture, zero-flash pipeline, live controls, local IPC,
/// and output sinks.
#[allow(dead_code)]
pub struct LiveSession {
    pub preview_rx: Receiver<RedactedFramePacket>,
    pub preview_buf_return_tx: Sender<Vec<u8>>,
    pub panic_controller: PanicController,
    pub panic_hotkey: String,
    pub monitor_label: String,
    pub buffer_delay_ms: u64,
    pub mask_warning: Option<&'static str>,
    pub allowlist_count: usize,
    pub pinned_regions: Arc<RwLock<Vec<Rect>>>,
    pub config_path: PathBuf,
    pub mask_style: Arc<RwLock<MaskStyle>>,
    pub notification_mask: Arc<RwLock<Option<Rect>>>,
    pub notification_enabled: Arc<AtomicBool>,
    pub notification_corner: Arc<RwLock<NotificationCorner>>,
    pub force_rescan: Arc<AtomicBool>,
    pub strict_window_fail_closed: Arc<AtomicBool>,
    pub audit_counters: Arc<SessionAuditCounters>,
    pub detector: Arc<LayeredDetector>,
    pub active_profile: Arc<RwLock<ProfileName>>,
    pub custom_blocklist: Arc<RwLock<Vec<String>>>,
    pub ocr_active: bool,
    pub ocr_engine_label: String,
    pub output_label: String,
    pub target_fps: u32,
    pub physical_dims: (u32, u32),
    base_config: AppConfig,
    live_status: Arc<AtomicU8>,
    stop_flag: Arc<AtomicBool>,
    window_thread: Option<JoinHandle<()>>,
    capture_thread: Option<JoinHandle<()>>,
    ipc_server: Option<IpcServer>,
}

impl std::fmt::Debug for LiveSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveSession")
            .field("monitor_label", &self.monitor_label)
            .field("output_label", &self.output_label)
            .field("buffer_delay_ms", &self.buffer_delay_ms)
            .field("target_fps", &self.target_fps)
            .field("physical_dims", &self.physical_dims)
            .field("ocr_active", &self.ocr_active)
            .field("ocr_engine_label", &self.ocr_engine_label)
            .finish_non_exhaustive()
    }
}

/// Launch options for a live zero-flash screen redaction session.
#[derive(Debug, Clone)]
pub struct StartOptions {
    pub monitor_index: Option<usize>,
    pub output_target: OutputTarget,
    pub mask_override: Option<MaskStyleArg>,
    pub delay_ms_override: Option<u64>,
    pub fps_override: Option<u32>,
    pub vcam_device: Option<String>,
    pub mask_notifications: bool,
    pub config_path: PathBuf,
}

impl LiveSession {
    /// Starts the real-time capture -> zero-flash ring buffer -> output session with a new
    /// [`PanicController`].
    pub fn start(config: &AppConfig, opts: &StartOptions) -> Result<Self> {
        let panic_controller = PanicController::new(config.panic_mode());
        Self::start_with_panic(config, opts, panic_controller)
    }

    /// Starts the real-time capture -> zero-flash ring buffer -> output session wired directly
    /// to an externally owned [`PanicController`] (for instant `< 1 ms` hotkey/tray response in
    /// Auto-Arm Watchdog mode).
    pub fn start_with_panic(
        config: &AppConfig,
        opts: &StartOptions,
        panic_controller: PanicController,
    ) -> Result<Self> {
        let target_fps = opts
            .fps_override
            .unwrap_or(config.pipeline.target_fps)
            .clamp(1, 60);

        let delay_ms = opts
            .delay_ms_override
            .unwrap_or(config.pipeline.buffer_delay_ms)
            .clamp(0, 2000);
        let ring_capacity = (((u64::from(target_fps) * delay_ms) / 1000) + 6)
            .max(12)
            .clamp(4, 64) as usize;
        let pool_capacity = (ring_capacity + 4).clamp(8, 72);

        // Open capturer first and probe one initial frame so HiDPI/Retina physical pixel
        // dimensions (not logical monitor points) size the FramePool, VirtualCamSink, and
        // notification corner mask accurately.
        let mut capturer = XcapCapturer::open_with_pool(opts.monitor_index, target_fps, None)?;
        let mon = capturer.monitor_info().clone();
        let (phys_w, phys_h) = match capturer.capture_frame(0) {
            Ok(probe) if probe.width() > 0 && probe.height() > 0 => {
                let dims = (probe.width(), probe.height());
                drop(probe); // Frame zeroizes its RGBA buffer on drop.
                dims
            }
            Ok(probe) => {
                drop(probe);
                (mon.width.max(1), mon.height.max(1))
            }
            Err(err) => {
                warn!(
                    error = %err,
                    logical_w = mon.width,
                    logical_h = mon.height,
                    "initial physical resolution probe failed; falling back to reported monitor dimensions"
                );
                (mon.width.max(1), mon.height.max(1))
            }
        };

        let frame_pool = FramePool::new(pool_capacity, phys_w, phys_h).ok();
        if let Some(ref pool) = frame_pool {
            capturer.set_frame_pool(pool.clone());
        }

        info!(
            backend = capturer.backend_name(),
            monitor = %mon.name,
            logical_width = mon.width,
            logical_height = mon.height,
            physical_width = phys_w,
            physical_height = phys_h,
            target_fps,
            pooled_frames = frame_pool.as_ref().map(|p| p.available()).unwrap_or(0),
            "capture backend initialized"
        );
        let monitor_label = format!("{} ({}x{})", mon.name, phys_w, phys_h);
        let mut pipeline_cfg: PipelineConfig = config.build_pipeline_config(
            phys_w,
            phys_h,
            opts.mask_override,
            opts.delay_ms_override,
            opts.mask_notifications,
        );
        pipeline_cfg.ring_capacity = ring_capacity;

        let mask_style = Arc::new(RwLock::new(pipeline_cfg.mask_style.clone()));
        let notification_mask = Arc::new(RwLock::new(pipeline_cfg.notification_mask_rect));
        let notification_enabled = Arc::new(AtomicBool::new(
            pipeline_cfg.notification_mask_rect.is_some(),
        ));
        let notification_corner = Arc::new(RwLock::new(config.notification_mask.corner));
        let force_rescan = Arc::new(AtomicBool::new(false));
        let strict_window_fail_closed = Arc::new(AtomicBool::new(
            config.active_profile == ProfileName::Strict,
        ));

        pipeline_cfg.live_mask_style = Some(Arc::clone(&mask_style));
        pipeline_cfg.live_notification_mask = Some(Arc::clone(&notification_mask));
        pipeline_cfg.force_rescan = Some(Arc::clone(&force_rescan));
        pipeline_cfg.live_strict_window_fail_closed = Some(Arc::clone(&strict_window_fail_closed));

        let mask_warning = pipeline_cfg.mask_style.security_warning();
        if let Some(warning) = mask_warning {
            warn!("{warning}");
        }
        let allowlist_count = pipeline_cfg.allowed_apps.len();
        if allowlist_count > 0 {
            info!(
                allowlist_count,
                "Safe-Apps Allowlist mode active — unapproved windows will be blacked out in < 1 ms"
            );
        }

        let buffer_delay_ms = pipeline_cfg.buffer_delay.as_millis() as u64;
        let pinned_regions = Arc::clone(&pipeline_cfg.pinned_regions);

        let built = build_live_detector(config, false)?;
        let detector = built.detector;
        let ocr_active = built.ocr_active;
        let ocr_engine_label = built.ocr_engine_label;

        let (preview_tx, preview_rx): (Sender<RedactedFramePacket>, Receiver<RedactedFramePacket>) =
            bounded(4);
        let (preview_buf_return_tx, preview_buf_pool_rx): (Sender<Vec<u8>>, Receiver<Vec<u8>>) =
            bounded(2);

        let mut sinks = MultiOutputSink::new();
        if matches!(
            opts.output_target,
            OutputTarget::Preview | OutputTarget::Both
        ) {
            sinks.add_sink(Box::new(NonBlockingPreviewSink {
                tx: preview_tx.clone(),
                pool_rx: preview_buf_pool_rx,
            }));
        }

        let mut vcam_sink_name: Option<String> = None;
        if matches!(opts.output_target, OutputTarget::Vcam | OutputTarget::Both) {
            let vcam = VirtualCamSink::open(
                phys_w,
                phys_h,
                f64::from(target_fps),
                opts.vcam_device.as_deref(),
            )?;
            let sink_name = vcam.name().to_string();
            info!(
                sink = %sink_name,
                width = phys_w,
                height = phys_h,
                "virtual camera output active"
            );
            vcam_sink_name = Some(sink_name);
            sinks.add_sink(Box::new(vcam));
        }

        let output_label = match opts.output_target {
            OutputTarget::Preview => "Live Preview".to_string(),
            OutputTarget::Vcam => vcam_sink_name
                .as_deref()
                .map(|n| format!("Virtual Camera ({n})"))
                .unwrap_or_else(|| "Virtual Camera".to_string()),
            OutputTarget::Both => vcam_sink_name
                .as_deref()
                .map(|n| format!("Preview + {n}"))
                .unwrap_or_else(|| "Preview + Virtual Camera".to_string()),
        };

        let live_status = Arc::new(AtomicU8::new(LIVE_STATUS_CLEAN));
        let status_writer = Arc::clone(&live_status);
        let live_fps_x10 = Arc::new(AtomicU32::new(0));
        let fps_writer = Arc::clone(&live_fps_x10);

        let active_profile = Arc::new(RwLock::new(config.active_profile));
        let custom_blocklist = Arc::new(RwLock::new(config.detection.custom_blocklist.clone()));
        let physical_dims = (phys_w, phys_h);

        // Start ZeroFlashPipeline before spawning the capture thread so `audit_counters()` is
        // immediately available on `LiveSession` and the local IPC server.
        let detector_trait: Arc<dyn FrameDetector> =
            Arc::clone(&detector) as Arc<dyn FrameDetector>;
        let mut pipeline = ZeroFlashPipeline::start_with_pool(
            detector_trait,
            pipeline_cfg,
            panic_controller.clone(),
            frame_pool.clone(),
        );
        let audit_counters = pipeline.audit_counters();

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let stop_windows = Arc::clone(&stop_flag);
        let frame_interval = Duration::from_secs_f64(1.0 / f64::from(target_fps));
        let mon_origin = (mon.x, mon.y);

        // Background 30 Hz window inspector with fail-closed freshness & error tracking so the hot
        // 30-60 FPS capture loop clones only an `Arc` (< 50 ns) without blocking on OS IPC.
        let initial_snapshot = match XcapWindowInspector.visible_windows(mon_origin) {
            Ok(list) => WindowSnapshot {
                windows: Some(Arc::new(list)),
                updated_at: Instant::now(),
                consecutive_errors: 0,
            },
            Err(err) => {
                warn!(
                    error = %err,
                    "initial window inspection failed; window snapshot marked unavailable"
                );
                WindowSnapshot {
                    windows: None,
                    updated_at: Instant::now(),
                    consecutive_errors: 1,
                }
            }
        };
        let latest_windows = Arc::new(RwLock::new(initial_snapshot));
        let windows_writer = Arc::clone(&latest_windows);
        let window_thread = thread::Builder::new()
            .name("doblur-window-watch".to_string())
            .spawn(move || {
                let inspector = XcapWindowInspector;
                let mut last_err_log: Option<Instant> = None;
                while !stop_windows.load(Ordering::Relaxed) {
                    match inspector.visible_windows(mon_origin) {
                        Ok(list) => {
                            let arc_list = Arc::new(list);
                            if let Ok(mut guard) = windows_writer.write() {
                                guard.windows = Some(arc_list);
                                guard.updated_at = Instant::now();
                                guard.consecutive_errors = 0;
                            }
                        }
                        Err(err) => {
                            let should_log = last_err_log
                                .is_none_or(|t| t.elapsed() >= WINDOW_ERROR_LOG_COOLDOWN);
                            let err_count = if let Ok(mut guard) = windows_writer.write() {
                                guard.consecutive_errors =
                                    guard.consecutive_errors.saturating_add(1);
                                if guard.consecutive_errors >= 3
                                    || guard.updated_at.elapsed() > WINDOW_STALE_THRESHOLD
                                {
                                    guard.windows = None;
                                }
                                guard.consecutive_errors
                            } else {
                                1
                            };
                            if should_log {
                                warn!(
                                    error = %err,
                                    consecutive_errors = err_count,
                                    "window inspector failed; marking snapshot unavailable after 3 errors or 500 ms"
                                );
                                last_err_log = Some(Instant::now());
                            }
                        }
                    }
                    thread::sleep(WINDOW_POLL_INTERVAL);
                }
            })?;

        let pool_loop = frame_pool.clone();
        let capture_thread = thread::Builder::new()
            .name("doblur-capture-loop".to_string())
            .spawn(move || {
                let mut frame_id = 1u64;
                let mut stat_window = Instant::now();
                let mut next_tick = Instant::now();
                let mut captured_count = 0u32;
                let mut emitted_count = 0u32;
                let mut total_capture_ms = 0.0f64;
                let mut last_detect_ms = 0.0f32;
                let mut last_dirty_tiles = 0usize;

                while !stop_clone.load(Ordering::Relaxed) {
                    // Zero-alloc `Arc::clone` of fresh window list, or `None` if stale/failing.
                    let snapshot: Option<Arc<Vec<VisibleWindow>>> =
                        latest_windows.read().ok().and_then(|g| {
                            if g.consecutive_errors >= 3
                                || g.updated_at.elapsed() > WINDOW_STALE_THRESHOLD
                            {
                                None
                            } else {
                                g.windows.as_ref().map(Arc::clone)
                            }
                        });

                    let cap_t0 = Instant::now();
                    match capturer.capture_frame(frame_id) {
                        Ok(frame) => {
                            total_capture_ms += cap_t0.elapsed().as_secs_f64() * 1000.0;
                            captured_count += 1;
                            frame_id = frame_id.wrapping_add(1);
                            if pipeline
                                .submit_frame_checked(frame, snapshot.as_deref().map(Vec::as_slice))
                                .is_err()
                            {
                                // Backpressure: ring buffer full; skip submitting this tick.
                            }
                        }
                        Err(err) => {
                            error!(error = %err, "screen capture error; retrying next tick");
                        }
                    }

                    // Drain all ready redacted frames whose zero-flash buffer delay elapsed.
                    while let Some(output) = pipeline.poll_output() {
                        emitted_count += 1;
                        last_detect_ms = output.metadata.detect_latency_ms;
                        last_dirty_tiles = output.metadata.dirty_tiles;
                        let st = if output.metadata.panic_active {
                            LIVE_STATUS_CLEAN
                        } else if output.metadata.fail_closed {
                            LIVE_STATUS_FAIL_CLOSED
                        } else if output.metadata.redaction_count > 0 {
                            LIVE_STATUS_REDACTING
                        } else {
                            LIVE_STATUS_CLEAN
                        };
                        status_writer.store(st, Ordering::Release);

                        if let Err(err) = sinks.send_frame(&output) {
                            error!(error = %err, "output sink error");
                        }
                        // Zeroize and return frame buffer to the shared pool (zero alloc churn).
                        if let Some(ref pool) = pool_loop {
                            pool.release(output.frame);
                        }
                    }

                    if stat_window.elapsed() >= Duration::from_secs(2) {
                        let secs = stat_window.elapsed().as_secs_f64();
                        let out_fps = if secs > 0.0 {
                            f64::from(emitted_count) / secs
                        } else {
                            0.0
                        };
                        fps_writer
                            .store((out_fps * 10.0).round().max(0.0) as u32, Ordering::Release);
                        let avg_cap = if captured_count > 0 {
                            total_capture_ms / f64::from(captured_count)
                        } else {
                            0.0
                        };
                        info!(
                            cap_fps = format!("{:.1}", f64::from(captured_count) / secs),
                            out_fps = format!("{out_fps:.1}"),
                            avg_cap_ms = format!("{avg_cap:.1}"),
                            detect_ms = format!("{last_detect_ms:.1}"),
                            dirty_tiles = last_dirty_tiles,
                            "pipeline throughput"
                        );
                        stat_window = Instant::now();
                        captured_count = 0;
                        emitted_count = 0;
                        total_capture_ms = 0.0;
                    }

                    next_tick += frame_interval;
                    let now = Instant::now();
                    if next_tick > now {
                        thread::sleep(next_tick - now);
                    } else if now.saturating_duration_since(next_tick) > frame_interval * 2 {
                        next_tick = now;
                    }
                }
            })?;

        let ipc_controls = IpcControls {
            panic_controller: panic_controller.clone(),
            live_status: Arc::clone(&live_status),
            live_fps_x10,
            audit_counters: Arc::clone(&audit_counters),
            detector: Arc::clone(&detector),
            active_profile: Arc::clone(&active_profile),
            custom_blocklist: Arc::clone(&custom_blocklist),
            mask_style: Arc::clone(&mask_style),
            strict_window_fail_closed: Arc::clone(&strict_window_fail_closed),
            notification_enabled: Arc::clone(&notification_enabled),
            notification_corner: Arc::clone(&notification_corner),
            notification_mask: Arc::clone(&notification_mask),
            force_rescan: Arc::clone(&force_rescan),
            ocr_active,
            physical_dims,
            base_config: config.clone(),
        };
        let ipc_server = match IpcServer::start(default_socket_path(), ipc_controls) {
            Ok(srv) => Some(srv),
            Err(err) => {
                warn!(
                    error = %err,
                    "local Unix IPC listener unavailable (live session continues normally)"
                );
                None
            }
        };

        Ok(Self {
            preview_rx,
            preview_buf_return_tx,
            panic_controller,
            panic_hotkey: config.panic.hotkey.clone(),
            monitor_label,
            buffer_delay_ms,
            mask_warning,
            allowlist_count,
            pinned_regions,
            config_path: opts.config_path.clone(),
            mask_style,
            notification_mask,
            notification_enabled,
            notification_corner,
            force_rescan,
            strict_window_fail_closed,
            audit_counters,
            detector,
            active_profile,
            custom_blocklist,
            ocr_active,
            ocr_engine_label,
            output_label,
            target_fps,
            physical_dims,
            base_config: config.clone(),
            live_status,
            stop_flag,
            window_thread: Some(window_thread),
            capture_thread: Some(capture_thread),
            ipc_server,
        })
    }

    /// Updates the live mask rendering style immediately (`< 1 ms`).
    #[allow(dead_code)]
    pub fn set_mask_style(&self, style: MaskStyle) {
        if let Ok(mut guard) = self.mask_style.write() {
            *guard = style;
        }
    }

    /// Updates the live mask rendering style from a [`MaskStyleArg`] preset while preserving
    /// custom colors, label, corner radius, blur radius, and pixelate block size from `config.toml`.
    #[allow(dead_code)]
    pub fn set_mask_style_arg(&self, arg: MaskStyleArg) {
        self.set_mask_style(self.base_config.build_mask_style(Some(arg)));
    }

    /// Updates the OS notification corner mask immediately (`< 1 ms`).
    #[allow(dead_code)]
    pub fn set_notification_mask(&self, enabled: bool, corner: NotificationCorner) {
        apply_live_notification_mask(
            enabled,
            corner,
            &self.base_config,
            self.physical_dims,
            &self.notification_enabled,
            &self.notification_corner,
            &self.notification_mask,
        );
    }

    /// Toggles the OS notification corner mask on/off and returns the new enabled state.
    #[allow(dead_code)]
    pub fn toggle_notification_mask(&self) -> bool {
        let next = !self.notification_enabled.load(Ordering::Acquire);
        let corner = self
            .notification_corner
            .read()
            .map(|g| *g)
            .unwrap_or(self.base_config.notification_mask.corner);
        self.set_notification_mask(next, corner);
        next
    }

    /// Hot-switches the active security profile while preserving the live custom blocklist,
    /// atomically synchronizing detection rules, strict fail-closed state, irreversible mask
    /// enforcement, OS notification masking, and triggering an immediate full-frame rescan.
    #[allow(dead_code)]
    pub fn switch_profile(&self, profile: ProfileName) -> Result<()> {
        apply_live_profile_switch(
            profile,
            &ProfileSwitchContext {
                base_config: &self.base_config,
                detector: &self.detector,
                active_profile: &self.active_profile,
                custom_blocklist: &self.custom_blocklist,
                strict_window_fail_closed: &self.strict_window_fail_closed,
                mask_style: &self.mask_style,
                notification_enabled: &self.notification_enabled,
                notification_corner: &self.notification_corner,
                notification_mask: &self.notification_mask,
                physical_dims: self.physical_dims,
                force_rescan: &self.force_rescan,
            },
        )
    }

    /// Adds a custom blocklist term at runtime, recompiles detection rules atomically, and
    /// triggers an immediate full-frame rescan.
    #[allow(dead_code)]
    pub fn add_blocklist_word(&self, word: String) -> Result<()> {
        let trimmed = word.trim().to_string();
        if trimmed.is_empty() {
            return Ok(());
        }
        let mut next_list = self.current_blocklist();
        if next_list
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&trimmed))
        {
            return Ok(());
        }
        next_list.push(trimmed);

        let mut updated_cfg = self.base_config.clone();
        updated_cfg.apply_profile(self.current_profile());
        updated_cfg.detection.custom_blocklist = next_list.clone();
        self.detector
            .update_rules(updated_cfg.build_secret_rules())?;

        if let Ok(mut guard) = self.custom_blocklist.write() {
            *guard = next_list;
        }
        self.force_rescan.store(true, Ordering::Release);
        Ok(())
    }

    /// Removes a custom blocklist term at runtime, recompiles detection rules atomically, and
    /// triggers an immediate full-frame rescan.
    #[allow(dead_code)]
    pub fn remove_blocklist_word(&self, word: &str) -> Result<()> {
        let needle = word.trim();
        let mut next_list = self.current_blocklist();
        let before = next_list.len();
        next_list.retain(|existing| !existing.eq_ignore_ascii_case(needle));
        if next_list.len() == before {
            return Ok(());
        }

        let mut updated_cfg = self.base_config.clone();
        updated_cfg.apply_profile(self.current_profile());
        updated_cfg.detection.custom_blocklist = next_list.clone();
        self.detector
            .update_rules(updated_cfg.build_secret_rules())?;

        if let Ok(mut guard) = self.custom_blocklist.write() {
            *guard = next_list;
        }
        self.force_rescan.store(true, Ordering::Release);
        Ok(())
    }

    /// Returns the currently active mask rendering style.
    #[allow(dead_code)]
    pub fn current_mask_style(&self) -> MaskStyle {
        self.mask_style
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| self.base_config.build_mask_style(None))
    }

    /// Returns the currently active security profile.
    #[allow(dead_code)]
    pub fn current_profile(&self) -> ProfileName {
        self.active_profile
            .read()
            .map(|g| *g)
            .unwrap_or(self.base_config.active_profile)
    }

    /// Returns a snapshot of the live custom blocklist terms.
    #[allow(dead_code)]
    pub fn current_blocklist(&self) -> Vec<String> {
        self.custom_blocklist
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Returns `(enabled, corner)` for the live OS notification corner mask.
    #[allow(dead_code)]
    pub fn current_notification_state(&self) -> (bool, NotificationCorner) {
        let enabled = self.notification_enabled.load(Ordering::Acquire);
        let corner = self
            .notification_corner
            .read()
            .map(|g| *g)
            .unwrap_or(self.base_config.notification_mask.corner);
        (enabled, corner)
    }

    /// Computes the live System Tray color state (Green / Amber / Violet / Red) from the panic
    /// controller and the most recently emitted pipeline frame metadata.
    pub fn tray_status(&self) -> TrayStatus {
        if self.panic_controller.is_active() {
            return TrayStatus::PanicOrShield;
        }
        match self.live_status.load(Ordering::Acquire) {
            LIVE_STATUS_FAIL_CLOSED => TrayStatus::FailClosed,
            LIVE_STATUS_REDACTING => TrayStatus::Redacting,
            _ => TrayStatus::ActiveClean,
        }
    }

    /// Signals the background capture, window-watch, IPC, and pipeline threads to stop cleanly.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(mut ipc) = self.ipc_server.take() {
            ipc.stop();
        }
        if let Some(handle) = self.capture_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.window_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Shared handles required to synchronize a live profile switch across GUI and local IPC.
#[allow(dead_code)]
pub(crate) struct ProfileSwitchContext<'a> {
    pub base_config: &'a AppConfig,
    pub detector: &'a LayeredDetector,
    pub active_profile: &'a RwLock<ProfileName>,
    pub custom_blocklist: &'a RwLock<Vec<String>>,
    pub strict_window_fail_closed: &'a AtomicBool,
    pub mask_style: &'a RwLock<MaskStyle>,
    pub notification_enabled: &'a AtomicBool,
    pub notification_corner: &'a RwLock<NotificationCorner>,
    pub notification_mask: &'a RwLock<Option<Rect>>,
    pub physical_dims: (u32, u32),
    pub force_rescan: &'a AtomicBool,
}

/// Shared helper to update the live OS notification corner mask atomically.
#[allow(dead_code)]
pub(crate) fn apply_live_notification_mask(
    enabled: bool,
    corner: NotificationCorner,
    base_config: &AppConfig,
    physical_dims: (u32, u32),
    notification_enabled: &AtomicBool,
    notification_corner: &RwLock<NotificationCorner>,
    notification_mask: &RwLock<Option<Rect>>,
) {
    notification_enabled.store(enabled, Ordering::Release);
    if let Ok(mut guard) = notification_corner.write() {
        *guard = corner;
    }
    let rect = if enabled {
        let (fw, fh) = physical_dims;
        let cfg_w = base_config.notification_mask.width;
        let cfg_h = base_config.notification_mask.height;
        if cfg_w == 420 && cfg_h == 180 {
            Some(notification_rect_for_corner(corner, fw, fh))
        } else {
            Some(compute_notification_rect(corner, cfg_w, cfg_h, fw, fh))
        }
    } else {
        None
    };
    if let Ok(mut guard) = notification_mask.write() {
        *guard = rect;
    }
}

/// Shared helper used by both [`LiveSession::switch_profile`] and
/// [`crate::ipc::IpcControls::switch_profile`] to atomically synchronize every security knob on a
/// live profile change.
#[allow(dead_code)]
pub(crate) fn apply_live_profile_switch(
    profile: ProfileName,
    ctx: &ProfileSwitchContext<'_>,
) -> Result<()> {
    let mut updated_cfg = ctx.base_config.clone();
    updated_cfg.apply_profile(profile);
    if let Ok(list) = ctx.custom_blocklist.read() {
        updated_cfg.detection.custom_blocklist = list.clone();
    }
    let rules = updated_cfg.build_secret_rules();
    ctx.detector.update_rules(rules)?;

    if let Ok(mut guard) = ctx.active_profile.write() {
        *guard = profile;
    }

    ctx.strict_window_fail_closed
        .store(profile == ProfileName::Strict, Ordering::Release);

    if matches!(profile, ProfileName::Strict | ProfileName::AiAgent) {
        if let Ok(mut guard) = ctx.mask_style.write() {
            if !guard.is_irreversible() {
                *guard = ctx.base_config.build_mask_style(Some(MaskStyleArg::Solid));
            }
        }
    }

    let notif_enabled = !matches!(profile, ProfileName::Dev);
    let corner = ctx
        .notification_corner
        .read()
        .map(|g| *g)
        .unwrap_or(ctx.base_config.notification_mask.corner);
    apply_live_notification_mask(
        notif_enabled,
        corner,
        ctx.base_config,
        ctx.physical_dims,
        ctx.notification_enabled,
        ctx.notification_corner,
        ctx.notification_mask,
    );

    ctx.force_rescan.store(true, Ordering::Release);
    Ok(())
}
