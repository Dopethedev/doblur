use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use crossbeam_channel::{bounded, Receiver, Sender};
use doblur_core::{
    FrameDetector, FramePool, OutputFrame, PanicController, PipelineConfig, Rect, VisibleWindow,
    ZeroFlashPipeline,
};
use doblur_detect::{
    default_models_dir, verify_all_models, LayeredDetector, ModelVerificationState, OcrBackend,
    SecretClassifier, OCR_DETECTION_MODEL, OCR_RECOGNITION_MODEL,
};
use doblur_platform::{
    MultiOutputSink, PlatformError, RedactedFramePacket, ScreenCapturer, VideoOutputSink,
    VirtualCamSink, WindowInspector, XcapCapturer, XcapWindowInspector,
};
use tracing::{error, info, warn};

use crate::config::{AppConfig, MaskStyleArg, OutputTarget};
use crate::tray::TrayStatus;

const LIVE_STATUS_CLEAN: u8 = 0;
const LIVE_STATUS_REDACTING: u8 = 1;
const LIVE_STATUS_FAIL_CLOSED: u8 = 2;

/// Builds the local multi-layer detector (`SecretClassifier` + local `ocrs` if models are verified).
///
/// Fails closed with an explicit error if local OCR model files exist but fail SHA-256 verification
/// (corrupted or tampered weights), rather than silently disabling text secret detection.
pub fn build_live_detector(
    config: &AppConfig,
    force_bitmap_ocr: bool,
) -> Result<Arc<dyn FrameDetector>> {
    let classifier = SecretClassifier::new(config.build_secret_rules())?;

    if force_bitmap_ocr {
        return Ok(Arc::new(LayeredDetector::new(
            classifier,
            Some(Arc::new(doblur_detect::BitmapOcrBackend::new(2))),
            None,
        )));
    }

    let ocr_backend: Option<Arc<dyn OcrBackend>> = load_verified_ocrs_backend()?;
    if ocr_backend.is_none() {
        warn!(
            "local OCR models not installed yet — running with <1ms sensitive-app blackout only; run `doblur models download` for full on-screen text secret detection"
        );
    }

    Ok(Arc::new(LayeredDetector::new(
        classifier,
        ocr_backend,
        None,
    )))
}

fn load_verified_ocrs_backend() -> Result<Option<Arc<dyn OcrBackend>>> {
    let dir = default_models_dir();
    let checks = verify_all_models(&dir)?;

    let mut any_missing = false;
    for check in &checks {
        match &check.state {
            ModelVerificationState::Verified => {}
            ModelVerificationState::Missing => {
                any_missing = true;
            }
            ModelVerificationState::ChecksumMismatch { actual } => {
                bail!(
                    "FAIL-CLOSED: local OCR model `{}` at {} failed SHA-256 verification (expected {}, got {}). Refusing to start with unverified/tampered weights — run `doblur models download --force` to repair.",
                    check.spec.filename,
                    check.path.display(),
                    check.spec.sha256,
                    actual
                );
            }
        }
    }
    if any_missing {
        return Ok(None);
    }

    let det_path = dir.join(OCR_DETECTION_MODEL.filename);
    let rec_path = dir.join(OCR_RECOGNITION_MODEL.filename);

    // Prefer hardware GPU OCR (`CUDA` / `CoreML` / `DirectML`) when built with `--features gpu-ocr`,
    // seamlessly falling back to pure-Rust CPU `ocrs` if GPU execution provider is unavailable.
    if doblur_detect::gpu_ocr_compiled() {
        match doblur_detect::OrtGpuOcrBackend::load_from_files(&det_path, &rec_path) {
            Ok(gpu_backend) => {
                info!(
                    backend = gpu_backend.name(),
                    models_dir = %dir.display(),
                    "loaded verified GPU-accelerated local OCR models"
                );
                return Ok(Some(Arc::new(gpu_backend)));
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "GPU OCR unavailable at runtime; falling back cleanly to CPU ocrs"
                );
            }
        }
    }

    match doblur_detect::OcrsBackend::load_from_files(&det_path, &rec_path) {
        Ok(backend) => {
            info!(models_dir = %dir.display(), "loaded verified local ocrs neural models");
            Ok(Some(Arc::new(backend)))
        }
        Err(err) => {
            bail!(
                "FAIL-CLOSED: failed to load verified local OCR models from {}: {err}",
                dir.display()
            );
        }
    }
}

/// Non-blocking preview output sink that skips allocating an 8 MB RGBA copy when the UI channel is full.
struct NonBlockingPreviewSink {
    tx: Sender<RedactedFramePacket>,
}

impl std::fmt::Debug for NonBlockingPreviewSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonBlockingPreviewSink").finish()
    }
}

impl VideoOutputSink for NonBlockingPreviewSink {
    fn send_frame(&mut self, output: &OutputFrame) -> std::result::Result<(), PlatformError> {
        if !self.tx.is_full() {
            let _ = self.tx.try_send(RedactedFramePacket::from_output(output));
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "live-preview"
    }
}

/// Running live redaction session managing capture, zero-flash pipeline, and output sinks.
pub struct LiveSession {
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub preview_rx: Receiver<RedactedFramePacket>,
    pub panic_controller: PanicController,
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub panic_hotkey: String,
    pub monitor_label: String,
    pub buffer_delay_ms: u64,
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub mask_warning: Option<&'static str>,
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub allowlist_count: usize,
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub pinned_regions: Arc<RwLock<Vec<Rect>>>,
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub config_path: PathBuf,
    live_status: Arc<AtomicU8>,
    stop_flag: Arc<AtomicBool>,
    window_thread: Option<JoinHandle<()>>,
    capture_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for LiveSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveSession")
            .field("monitor_label", &self.monitor_label)
            .field("buffer_delay_ms", &self.buffer_delay_ms)
            .finish()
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
            .unwrap_or(config.pipeline.buffer_delay_ms);
        let pool_capacity = (((u64::from(target_fps) * delay_ms) / 1000) + 8).max(12) as usize;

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
        pipeline_cfg.ring_capacity =
            (((u64::from(target_fps) * delay_ms) / 1000) + 6).max(12) as usize;
        let mask_warning = pipeline_cfg.mask_style.security_warning();
        if let Some(warning) = mask_warning {
            warn!("{warning}");
        }
        let allowlist_count = pipeline_cfg.allowed_apps.len();
        if allowlist_count > 0 {
            info!(
                allowed_apps = ?pipeline_cfg.allowed_apps,
                "Safe-Apps Allowlist mode active — unapproved windows will be blacked out in < 1 ms"
            );
        }

        let buffer_delay_ms = pipeline_cfg.buffer_delay.as_millis() as u64;
        let pinned_regions = Arc::clone(&pipeline_cfg.pinned_regions);
        let detector = build_live_detector(config, false)?;

        let (preview_tx, preview_rx): (Sender<RedactedFramePacket>, Receiver<RedactedFramePacket>) =
            bounded(4);

        let mut sinks = MultiOutputSink::new();
        if matches!(
            opts.output_target,
            OutputTarget::Preview | OutputTarget::Both
        ) {
            sinks.add_sink(Box::new(NonBlockingPreviewSink {
                tx: preview_tx.clone(),
            }));
        }

        if matches!(opts.output_target, OutputTarget::Vcam | OutputTarget::Both) {
            let vcam = VirtualCamSink::open(
                phys_w,
                phys_h,
                f64::from(target_fps),
                opts.vcam_device.as_deref(),
            )?;
            info!(
                sink = vcam.name(),
                width = phys_w,
                height = phys_h,
                "virtual camera output active"
            );
            sinks.add_sink(Box::new(vcam));
        }

        let live_status = Arc::new(AtomicU8::new(LIVE_STATUS_CLEAN));
        let status_writer = Arc::clone(&live_status);

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let stop_windows = Arc::clone(&stop_flag);
        let panic_clone = panic_controller.clone();
        let frame_interval = Duration::from_secs_f64(1.0 / f64::from(target_fps));
        let mon_origin = (mon.x, mon.y);

        // Background 60 Hz window inspector so the hot 60 FPS capture loop reads visible windows
        // in < 0.01 ms without blocking on OS IPC / Wayland roundtrips.
        let latest_windows: Arc<RwLock<Vec<VisibleWindow>>> = Arc::new(RwLock::new(
            XcapWindowInspector
                .visible_windows(mon_origin)
                .unwrap_or_default(),
        ));
        let windows_writer = Arc::clone(&latest_windows);
        let window_thread = thread::Builder::new()
            .name("doblur-window-watch".to_string())
            .spawn(move || {
                let inspector = XcapWindowInspector;
                let poll_interval = Duration::from_millis(16);
                while !stop_windows.load(Ordering::Relaxed) {
                    if let Ok(list) = inspector.visible_windows(mon_origin) {
                        if let Ok(mut guard) = windows_writer.write() {
                            *guard = list;
                        }
                    }
                    thread::sleep(poll_interval);
                }
            })?;

        let pool_loop = frame_pool.clone();
        let capture_thread = thread::Builder::new()
            .name("doblur-capture-loop".to_string())
            .spawn(move || {
                let mut pipeline = ZeroFlashPipeline::start_with_pool(
                    detector,
                    pipeline_cfg,
                    panic_clone,
                    pool_loop.clone(),
                );
                let mut frame_id = 1u64;
                let mut stat_window = Instant::now();
                let mut next_tick = Instant::now();
                let mut captured_count = 0u32;
                let mut emitted_count = 0u32;
                let mut total_capture_ms = 0.0f64;
                let mut last_detect_ms = 0.0f32;
                let mut last_dirty_tiles = 0usize;

                while !stop_clone.load(Ordering::Relaxed) {
                    // Instant (< 0.01 ms) snapshot of visible windows for sensitive-app blackout.
                    let windows = latest_windows.read().map(|g| g.clone()).unwrap_or_default();

                    let cap_t0 = Instant::now();
                    match capturer.capture_frame(frame_id) {
                        Ok(frame) => {
                            total_capture_ms += cap_t0.elapsed().as_secs_f64() * 1000.0;
                            captured_count += 1;
                            frame_id = frame_id.wrapping_add(1);
                            if pipeline.submit_frame(frame, windows).is_err() {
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
                        let st = if output.metadata.fail_closed {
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
                        let avg_cap = if captured_count > 0 {
                            total_capture_ms / f64::from(captured_count)
                        } else {
                            0.0
                        };
                        info!(
                            cap_fps = format!("{:.1}", f64::from(captured_count) / secs),
                            out_fps = format!("{:.1}", f64::from(emitted_count) / secs),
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

        Ok(Self {
            preview_rx,
            panic_controller,
            panic_hotkey: config.panic.hotkey.clone(),
            monitor_label,
            buffer_delay_ms,
            mask_warning,
            allowlist_count,
            pinned_regions,
            config_path: opts.config_path.clone(),
            live_status,
            stop_flag,
            window_thread: Some(window_thread),
            capture_thread: Some(capture_thread),
        })
    }

    /// Computes the live System Tray color state (Green / Amber / Red) from the panic controller
    /// and the most recently emitted pipeline frame metadata.
    pub fn tray_status(&self) -> TrayStatus {
        if self.panic_controller.is_active() {
            return TrayStatus::PanicOrShield;
        }
        match self.live_status.load(Ordering::Acquire) {
            LIVE_STATUS_FAIL_CLOSED => TrayStatus::PanicOrShield,
            LIVE_STATUS_REDACTING => TrayStatus::Redacting,
            _ => TrayStatus::ActiveClean,
        }
    }

    /// Signals the background capture & pipeline threads to stop cleanly.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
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
