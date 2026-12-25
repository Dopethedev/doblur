use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use tracing::{error, warn};

use crate::box_tracker::{merge_and_pad_boxes, StickyBoxTracker};
use crate::error::CoreError;
use crate::pool::FramePool;
use crate::renderer::RedactionRenderer;
use crate::scroll_tracker::{shift_boxes_vertically_if, ScrollTracker};
use crate::sensitive_app::SensitiveAppMatcher;
use crate::tile_diff::{rect_touches_dirty_mask, TileDiffEngine};
use crate::types::{
    DetectionCategory, DetectionSource, Frame, MaskStyle, OutputFrame, Rect, RedactionBox,
    RedactionMetadata, VisibleWindow,
};

/// Behavior when the instant panic hotkey is engaged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PanicMode {
    /// Emit a solid dark Privacy Shield blackout frame.
    Blackout = 0,
    /// Freeze the output stream on the last verified safe frame (falls back to blackout if none).
    FreezeSafeFrame = 1,
}

/// Lock-free atomic panic control shared across hotkey listener, GUI, and pipeline (`< 1 ms`).
#[derive(Debug, Clone)]
pub struct PanicController {
    active: Arc<AtomicBool>,
    mode: Arc<AtomicU8>,
}

impl Default for PanicController {
    fn default() -> Self {
        Self::new(PanicMode::Blackout)
    }
}

impl PanicController {
    /// Creates a new panic controller (initially disengaged).
    pub fn new(mode: PanicMode) -> Self {
        Self {
            active: Arc::new(AtomicBool::new(false)),
            mode: Arc::new(AtomicU8::new(mode as u8)),
        }
    }

    /// Toggles panic state and returns the new active state.
    pub fn toggle(&self) -> bool {
        let prev = self.active.fetch_xor(true, Ordering::SeqCst);
        !prev
    }

    /// Explicitly engages or disengages panic blackout/freeze.
    pub fn set_active(&self, active: bool) {
        self.active.store(active, Ordering::SeqCst);
    }

    /// Returns `true` if panic protection is currently engaged.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    /// Updates panic mode (`Blackout` or `FreezeSafeFrame`).
    pub fn set_mode(&self, mode: PanicMode) {
        self.mode.store(mode as u8, Ordering::SeqCst);
    }

    /// Reads the current panic mode.
    #[inline]
    pub fn mode(&self) -> PanicMode {
        match self.mode.load(Ordering::SeqCst) {
            1 => PanicMode::FreezeSafeFrame,
            _ => PanicMode::Blackout,
        }
    }
}

/// Trait implemented by detection backends (`doblur-detect` or mock detectors in tests).
pub trait FrameDetector: Send + Sync {
    /// Inspects the frame (optionally scoped to `dirty_regions`) and returns sensitive bounding
    /// boxes. Implementations MUST NOT log raw secrets or write frames to disk.
    fn detect(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        windows: &[VisibleWindow],
    ) -> Result<Vec<RedactionBox>, CoreError>;

    /// Human-readable detector name for diagnostics.
    fn name(&self) -> &str;
}

/// Configuration for the zero-flash buffered redaction pipeline.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Ring buffer hold duration (default: 120 ms). Frame `N` is never emitted before both
    /// detection finishes and this buffer delay elapses.
    pub buffer_delay: Duration,
    /// Hard per-frame detection deadline (default: 250 ms). Exceeding it triggers fail-closed.
    pub detect_timeout: Duration,
    /// Maximum frames buffered in flight.
    pub ring_capacity: usize,
    /// Mask rendering style (defaults to irreversible solid rounded pill with `[REDACTED]`).
    pub mask_style: MaskStyle,
    /// Horizontal safety padding added to every detected box (default: 10 px).
    pub pad_x: u32,
    /// Vertical safety padding added to every detected box (default: 6 px).
    pub pad_y: u32,
    /// Sticky box grace TTL to eliminate flicker while scrolling (default: 200 ms).
    pub sticky_ttl: Duration,
    /// Optional OS notification corner region to mask continuously (e.g., top-right corner).
    pub notification_mask_rect: Option<Rect>,
    /// Live-mutable user-pinned static mask zones (e.g., drawn in the preview UI or loaded from
    /// `config.toml`) masked continuously in `< 0.1 ms` on every emitted frame.
    pub pinned_regions: Arc<RwLock<Vec<Rect>>>,
    /// Sensitive app / private browser window patterns (always blacked out in `< 1 ms`).
    pub sensitive_apps: Vec<String>,
    /// Optional Safe-Apps Allowlist: when non-empty, ANY visible window NOT matching at least
    /// one entry here is automatically blacked out in `< 1 ms`.
    pub allowed_apps: Vec<String>,
    /// Enables sub-millisecond vertical scroll-offset tracking so active OCR redaction boxes
    /// glide smoothly with scrolling text between OCR keyframes (default: `true`).
    pub scroll_tracking: bool,
    /// When fail-closed triggers, prefer last verified safe frame if one exists; otherwise shield.
    pub fail_closed_prefer_last_safe: bool,
    /// Number of parallel detection worker threads for high-FPS throughput while preserving
    /// strict in-order zero-flash redaction (0 = auto based on CPU cores, clamped to 1..=4).
    pub worker_threads: usize,
    /// Minimum pacing interval between consecutive OCR scans during continuous motion
    /// (default: 0 ms in tests, 250 ms in live sessions). Frame 0, abrupt >75% scene cuts,
    /// and the first change after an idle screen always scan immediately with 0 ms delay.
    pub ocr_min_interval: Duration,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            buffer_delay: Duration::from_millis(120),
            detect_timeout: Duration::from_millis(250),
            ring_capacity: 16,
            mask_style: MaskStyle::default(),
            pad_x: 10,
            pad_y: 6,
            sticky_ttl: Duration::from_millis(200),
            notification_mask_rect: None,
            pinned_regions: Arc::new(RwLock::new(Vec::new())),
            sensitive_apps: crate::sensitive_app::DEFAULT_SENSITIVE_APPS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            allowed_apps: Vec::new(),
            scroll_tracking: true,
            fail_closed_prefer_last_safe: false,
            worker_threads: 0,
            ocr_min_interval: Duration::ZERO,
        }
    }
}

/// Synchronous, fail-closed redaction engine that processes individual frames deterministically.
///
/// Used directly by `ZeroFlashPipeline`'s worker thread, `doblur test-image`, and unit tests.
pub struct RedactionEngine {
    config: PipelineConfig,
    detector: Arc<dyn FrameDetector>,
    app_matcher: SensitiveAppMatcher,
    tile_diff: TileDiffEngine,
    sticky_tracker: StickyBoxTracker,
    last_safe_frame: Option<Frame>,
    panic_controller: PanicController,
}

impl std::fmt::Debug for RedactionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedactionEngine")
            .field("detector", &self.detector.name())
            .field("config", &self.config)
            .field("has_last_safe_frame", &self.last_safe_frame.is_some())
            .finish()
    }
}

impl RedactionEngine {
    /// Creates a new redaction engine with the given detector and configuration.
    pub fn new(
        detector: Arc<dyn FrameDetector>,
        config: PipelineConfig,
        panic_controller: PanicController,
    ) -> Self {
        let app_matcher =
            SensitiveAppMatcher::new(config.sensitive_apps.clone(), config.allowed_apps.clone());
        let sticky_tracker = StickyBoxTracker::new(config.sticky_ttl);
        Self {
            config,
            detector,
            app_matcher,
            tile_diff: TileDiffEngine::new(),
            sticky_tracker,
            last_safe_frame: None,
            panic_controller,
        }
    }

    /// Updates mask style at runtime (e.g., from GUI controls).
    pub fn set_mask_style(&mut self, style: MaskStyle) {
        self.config.mask_style = style;
    }

    /// Processes a single frame synchronously with strict fail-closed protection.
    ///
    /// Never returns an unredacted frame: if detection panics, errors, or exceeds
    /// `config.detect_timeout`, this returns either the last verified safe frame or a solid
    /// Privacy Shield frame.
    pub fn process_frame(&mut self, mut frame: Frame, windows: &[VisibleWindow]) -> OutputFrame {
        let frame_id = frame.frame_id();
        let fw = frame.width();
        let fh = frame.height();

        // 1. Instant panic hotkey check (< 1 ms).
        if self.panic_controller.is_active() {
            let safe = self.build_panic_frame(fw, fh, frame_id);
            return OutputFrame {
                frame: safe,
                metadata: RedactionMetadata {
                    frame_id,
                    redaction_count: 1,
                    detect_latency_ms: 0.0,
                    fail_closed: false,
                    panic_active: true,
                    dirty_tiles: 0,
                    total_tiles: 0,
                    retained_clean_boxes: 0,
                },
                boxes: Vec::new(),
            };
        }

        let start = Instant::now();

        // 2. Instant sensitive-app window blackout (< 1 ms) — kept direct, never cached in
        //    TileDiffEngine or fed into StickyBoxTracker so small OCR boxes cannot overwrite
        //    window blackouts and clearing pinned zones takes effect immediately.
        let mut direct_boxes = self.app_matcher.match_windows(windows, fw, fh);

        // 3. Optional static OS notification corner mask + user-pinned static zones.
        if let Some(notif_rect) = self.config.notification_mask_rect {
            if let Some(clamped) = notif_rect.clamp_to(fw, fh) {
                direct_boxes.push(RedactionBox::new(
                    clamped,
                    DetectionCategory::NotificationRegion,
                    1.0,
                    DetectionSource::StaticRegion,
                ));
            }
        }
        if let Ok(pinned) = self.config.pinned_regions.read() {
            for &rect in pinned.iter() {
                if let Some(clamped) = rect.clamp_to(fw, fh) {
                    direct_boxes.push(RedactionBox::new(
                        clamped,
                        DetectionCategory::PinnedZone,
                        1.0,
                        DetectionSource::StaticRegion,
                    ));
                }
            }
        }

        // 4. Dirty-tile diff to skip unchanged regions and retain their cached OCR/Vision boxes.
        let diff = self.tile_diff.diff(&frame);
        let retained_boxes = self.tile_diff.retained_boxes_for_clean_tiles(&diff);
        let retained_count = retained_boxes.len();
        let mut ocr_vision_boxes = retained_boxes;

        // 5. Run detector ONLY on dirty regions (with panic & timeout fail-closed guard).
        let detect_outcome = if diff.merged_dirty_regions.is_empty() {
            Ok(Vec::new())
        } else {
            self.run_detector_guarded(&frame, &diff.merged_dirty_regions, windows)
        };

        let elapsed = start.elapsed();
        let latency_ms = elapsed.as_secs_f32() * 1000.0;

        let new_boxes = match detect_outcome {
            Ok(boxes) if elapsed <= self.config.detect_timeout => boxes,
            Ok(_) => {
                // Reset tile hashes so the next identical frame cannot see dirty_count == 0
                // and fail open after a timed-out scan.
                self.tile_diff.reset();
                warn!(
                    frame_id,
                    elapsed_ms = latency_ms,
                    budget_ms = self.config.detect_timeout.as_millis() as u64,
                    "detector exceeded frame budget; engaging fail-closed shield"
                );
                return self.build_fail_closed_output(
                    fw,
                    fh,
                    frame_id,
                    latency_ms,
                    diff.dirty_count,
                    diff.total_tiles,
                );
            }
            Err(err) => {
                // Reset tile hashes so the next identical frame is guaranteed a full re-scan.
                self.tile_diff.reset();
                error!(
                    frame_id,
                    error = %err,
                    "detector failed or panicked; engaging fail-closed shield"
                );
                return self.build_fail_closed_output(
                    fw,
                    fh,
                    frame_id,
                    latency_ms,
                    diff.dirty_count,
                    diff.total_tiles,
                );
            }
        };

        for b in new_boxes {
            if matches!(
                b.source,
                DetectionSource::PatternOcr | DetectionSource::VisionPii
            ) {
                ocr_vision_boxes.push(b);
            } else {
                direct_boxes.push(b);
            }
        }

        // Update tile cache with ONLY pre-padded OCR/Vision boxes so window/static masks never
        // duplicate across frames or persist after being removed.
        self.tile_diff.update_cached_boxes(&ocr_vision_boxes);

        // 6. Sticky-TTL smoothing + safety padding for OCR/Vision boxes only, then merge directly
        //    with instant window/static blackouts.
        let now = Instant::now();
        let sticky_ocr_boxes = self.sticky_tracker.update(
            &ocr_vision_boxes,
            now,
            self.config.pad_x,
            self.config.pad_y,
            fw,
            fh,
        );
        direct_boxes.extend(sticky_ocr_boxes);
        let final_boxes = merge_and_pad_boxes(&direct_boxes, 0, 0, fw, fh);

        // 7. Render irreversible redactions in place.
        RedactionRenderer::render_redactions(&mut frame, &final_boxes, &self.config.mask_style);

        // Retain a verified safe copy for fail-closed fallback / panic freeze.
        self.last_safe_frame = Some(frame.clone_frame());

        OutputFrame {
            frame,
            metadata: RedactionMetadata {
                frame_id,
                redaction_count: final_boxes.len(),
                detect_latency_ms: latency_ms,
                fail_closed: false,
                panic_active: false,
                dirty_tiles: diff.dirty_count,
                total_tiles: diff.total_tiles,
                retained_clean_boxes: retained_count,
            },
            boxes: final_boxes,
        }
    }

    fn run_detector_guarded(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        windows: &[VisibleWindow],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        let detector = Arc::clone(&self.detector);
        let frame_id = frame.frame_id();

        let result = catch_unwind(AssertUnwindSafe(|| {
            detector.detect(frame, dirty_regions, windows)
        }));

        match result {
            Ok(inner) => inner,
            Err(_) => Err(CoreError::DetectorPanic { frame_id }),
        }
    }

    fn build_fail_closed_output(
        &self,
        fw: u32,
        fh: u32,
        frame_id: u64,
        latency_ms: f32,
        dirty_tiles: usize,
        total_tiles: usize,
    ) -> OutputFrame {
        let frame = if self.config.fail_closed_prefer_last_safe {
            if let Some(ref safe) = self.last_safe_frame {
                if safe.width() == fw && safe.height() == fh {
                    safe.clone_frame()
                } else {
                    Self::make_shield_frame(
                        fw,
                        fh,
                        frame_id,
                        "DOBLUR PRIVACY SHIELD ACTIVE",
                        "RE-SYNCING...",
                    )
                }
            } else {
                Self::make_shield_frame(
                    fw,
                    fh,
                    frame_id,
                    "DOBLUR PRIVACY SHIELD ACTIVE",
                    "RE-SYNCING...",
                )
            }
        } else {
            Self::make_shield_frame(
                fw,
                fh,
                frame_id,
                "DOBLUR PRIVACY SHIELD ACTIVE",
                "RE-SYNCING...",
            )
        };

        OutputFrame {
            frame,
            metadata: RedactionMetadata {
                frame_id,
                redaction_count: 0,
                detect_latency_ms: latency_ms,
                fail_closed: true,
                panic_active: false,
                dirty_tiles,
                total_tiles,
                retained_clean_boxes: 0,
            },
            boxes: Vec::new(),
        }
    }

    fn build_panic_frame(&self, fw: u32, fh: u32, frame_id: u64) -> Frame {
        if self.panic_controller.mode() == PanicMode::FreezeSafeFrame {
            if let Some(ref safe) = self.last_safe_frame {
                if safe.width() == fw && safe.height() == fh {
                    return safe.clone_frame();
                }
            }
        }
        Self::make_shield_frame(
            fw,
            fh,
            frame_id,
            "DOBLUR PANIC SHIELD ACTIVE",
            "STREAM BLACKED OUT BY HOTKEY",
        )
    }

    fn make_shield_frame(fw: u32, fh: u32, frame_id: u64, headline: &str, subtitle: &str) -> Frame {
        let mut frame = Frame::new_blank(fw.max(1), fh.max(1), frame_id).unwrap_or_else(|_| {
            match Frame::new_blank(640, 360, frame_id) {
                Ok(f) => f,
                Err(_) => unreachable!("640x360 is always valid"),
            }
        });
        RedactionRenderer::render_privacy_shield(&mut frame, headline, subtitle);
        frame
    }
}

/// Computes the OCR detection timeout budget for a frame.
///
/// Cold-start / full-frame scans receive a 3× budget so initial full-screen OCR completes
/// reliably, while still enforcing tight fail-closed deadlines in tests and strict profiles.
#[inline]
fn ocr_budget(detect_timeout: Duration, is_full_scan: bool) -> Duration {
    if is_full_scan {
        detect_timeout.saturating_mul(3)
    } else {
        detect_timeout
    }
}

struct RingSlot {
    seq: u64,
    /// Monotonic scene epoch incremented on frame 1, abrupt scene cuts, and non-scroll dirty
    /// changes so frames can never borrow OCR boxes across scene cuts or unscanned dirty barriers.
    scene_epoch: u64,
    frame: Frame,
    windows: Vec<VisibleWindow>,
    submitted_at: Instant,
    release_at: Instant,
    /// Minimum `last_scanned_seq` required before this frame may be released.
    required_seq: u64,
    /// True if this frame had non-scroll pixel changes (`dirty_tiles > 0 && !is_pure_scroll`).
    had_dirty_change: bool,
    /// True if all tiles were dirty (cold start or full-frame cut), used for OCR timeout budget.
    is_full_scan: bool,
    dirty_tiles: usize,
    total_tiles: usize,
    /// Per-tile dirty mask from `ingress_diff` so scroll shifting only moves boxes on dirty panes.
    dirty_mask: Vec<bool>,
    diff_cols: usize,
    diff_rows: usize,
    /// Per-frame vertical scroll displacement `dy` detected on this frame.
    scroll_dy: i32,
    /// Cumulative vertical scroll coordinate (in pixels) captured at `seq`.
    scroll_y: i32,
}

struct OcrPendingJob {
    seq: u64,
    scene_epoch: u64,
    scroll_y: i32,
    frame: Frame,
    windows: Vec<VisibleWindow>,
}

struct LatestOcrSlot {
    pending: Option<OcrPendingJob>,
    shutdown: bool,
}

struct ScannedKeyframe {
    seq: u64,
    scene_epoch: u64,
    scroll_y: i32,
    boxes: Vec<RedactionBox>,
}

struct LatestDetectionState {
    last_scanned_seq: u64,
    latest_scene_epoch: u64,
    has_scanned_any: bool,
    boxes: Vec<RedactionBox>,
    boxes_scroll_y: i32,
    /// Bounded history of directly scanned keyframes so already-scanned ring slots keep their
    /// exact boxes while overwritten/skipped dirty slots or cross-epoch frames are detected and
    /// failed closed.
    scanned_history: VecDeque<ScannedKeyframe>,
    last_detect_ms: f32,
    fail_closed: bool,
    last_dirty_tiles: usize,
    last_total_tiles: usize,
    /// Start timestamp and timeout budget of an OCR call currently running in the worker thread.
    in_flight_started_at: Option<Instant>,
    in_flight_budget: Duration,
}

/// True Zero-Flash 30 FPS buffered pipeline using the industry-standard decoupled
/// **Keyframe OCR + Zero-Flash Ring Buffer** architecture:
///
/// - Capture & output flow at full **30–60 FPS** through a bounded ring buffer (`~120–200 ms`).
/// - A dedicated OCR worker continuously scans the **latest** captured keyframe via a 1-slot
///   mailbox (zero FIFO backlog!), using 64×64 dirty-tile diffing & clean-tile box retention.
/// - Because frames wait inside the ring buffer (`~120–200 ms`), OCR completes **before** frames
///   are released — providing lookahead redaction with smooth 30 FPS output.
/// - Frame 0, abrupt scene cuts, and non-scroll dirty changes are strictly held until OCR scans
///   `>= seq` (Zero-Flash invariant), surviving ring-buffer eviction via `min_scanned_seq_required`.
/// - If OCR exceeds its budget, errors, or panics (`catch_unwind`), the pipeline engages
///   Fail-Closed Privacy Shield immediately — raw frames never leak.
pub struct ZeroFlashPipeline {
    ocr_mailbox: Arc<(Mutex<LatestOcrSlot>, Condvar)>,
    ocr_busy: Arc<AtomicBool>,
    /// Set by the OCR worker on error/panic/timeout so `submit_frame` / `poll_output` retries
    /// scanning even on a completely static screen.
    needs_retry_scan: Arc<AtomicBool>,
    /// Latched whenever a dirty frame could not be pushed to `ocr_mailbox` (due to `ocr_busy`
    /// or pacing); cleared only once a subsequent scan is actually pushed.
    pending_dirty_rescan: bool,
    last_ocr_push: Instant,
    was_idle_last_frame: bool,
    frame_pool: Option<FramePool>,
    detection_state: Arc<Mutex<LatestDetectionState>>,
    worker_handle: Option<JoinHandle<()>>,
    ring_buffer: VecDeque<RingSlot>,
    ring_capacity: usize,
    buffer_delay: Duration,
    next_seq: u64,
    /// Monotonically increasing scene epoch incremented on frame 1, abrupt scene cuts, and
    /// non-scroll dirty change barriers; inherited by subsequent static and pure-scroll frames.
    scene_epoch: u64,
    /// Most recent `seq` that required a synchronous OCR scan (inherited by subsequent static
    /// frames so eviction of the dirty/cut frame can never bypass the Zero-Flash gate).
    latest_sync_seq: u64,
    /// Pipeline-level sync-scan floor latched from any evicted `RingSlot` so ring-buffer
    /// eviction can never bypass the Zero-Flash gate.
    min_scanned_seq_required: u64,
    ingress_diff: TileDiffEngine,
    scroll_tracker: ScrollTracker,
    cumulative_scroll_y: i32,
    prev_emitted_scroll_y: i32,
    /// Cumulative dirty tile mask during scrolling since `emitted_scroll_dirty_base_seq` so
    /// stationary split panes never have their redaction boxes shifted by adjacent scrolling.
    emitted_scroll_dirty_mask: Vec<bool>,
    emitted_scroll_dirty_cols: usize,
    emitted_scroll_dirty_rows: usize,
    emitted_scroll_dirty_base_seq: u64,
    config: PipelineConfig,
    app_matcher: SensitiveAppMatcher,
    sticky_tracker: StickyBoxTracker,
    panic_controller: PanicController,
    last_emitted_safe: Option<Frame>,
    last_frame_dims: Option<(u32, u32, u64)>,
    /// Tracks latest seq submitted for diagnostics.
    submitted_seq: Arc<AtomicU64>,
}

impl std::fmt::Debug for ZeroFlashPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroFlashPipeline")
            .field("buffered", &self.ring_buffer.len())
            .field("ring_capacity", &self.ring_capacity)
            .field("panic_active", &self.panic_controller.is_active())
            .finish()
    }
}

impl ZeroFlashPipeline {
    /// Spawns a new 30–60 FPS zero-flash buffered pipeline with a decoupled keyframe OCR worker.
    pub fn start(
        detector: Arc<dyn FrameDetector>,
        config: PipelineConfig,
        panic_controller: PanicController,
    ) -> Self {
        Self::start_with_pool(detector, config, panic_controller, None)
    }

    /// Spawns a zero-flash buffered pipeline backed by a shared zero-allocation [`FramePool`].
    pub fn start_with_pool(
        detector: Arc<dyn FrameDetector>,
        config: PipelineConfig,
        panic_controller: PanicController,
        frame_pool: Option<FramePool>,
    ) -> Self {
        let ring_capacity = config.ring_capacity.max(4);
        let buffer_delay = config.buffer_delay;
        let detect_timeout = config.detect_timeout;
        let ocr_min_interval = config.ocr_min_interval;

        let ocr_mailbox = Arc::new((
            Mutex::new(LatestOcrSlot {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let max_history = ring_capacity.saturating_add(8).max(64);
        let detection_state = Arc::new(Mutex::new(LatestDetectionState {
            last_scanned_seq: 0,
            latest_scene_epoch: 0,
            has_scanned_any: false,
            boxes: Vec::new(),
            boxes_scroll_y: 0,
            scanned_history: VecDeque::with_capacity(max_history),
            last_detect_ms: 0.0,
            fail_closed: false,
            last_dirty_tiles: 0,
            last_total_tiles: 0,
            in_flight_started_at: None,
            in_flight_budget: detect_timeout,
        }));

        let mailbox_worker = Arc::clone(&ocr_mailbox);
        let ocr_busy = Arc::new(AtomicBool::new(false));
        let busy_worker = Arc::clone(&ocr_busy);
        let needs_retry_scan = Arc::new(AtomicBool::new(false));
        let needs_retry_worker = Arc::clone(&needs_retry_scan);
        let state_worker = Arc::clone(&detection_state);
        let pool_worker = frame_pool.clone();
        let worker_handle = thread::Builder::new()
            .name("doblur-keyframe-ocr".to_string())
            .spawn(move || {
                let mut ocr_diff = TileDiffEngine::new();
                loop {
                    let next_job = {
                        let (lock, cvar) = &*mailbox_worker;
                        let Ok(mut guard) = lock.lock() else {
                            break;
                        };
                        while guard.pending.is_none() && !guard.shutdown {
                            let Ok(g) = cvar.wait(guard) else {
                                return;
                            };
                            guard = g;
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.pending.take()
                    };

                    let Some(OcrPendingJob {
                        seq,
                        scene_epoch,
                        scroll_y: keyframe_scroll_y,
                        frame,
                        windows,
                    }) = next_job
                    else {
                        continue;
                    };

                    busy_worker.store(true, Ordering::Release);
                    let start = Instant::now();
                    let diff = ocr_diff.diff(&frame);
                    let is_full_scan = diff.total_tiles > 0 && diff.dirty_count == diff.total_tiles;
                    let budget = ocr_budget(detect_timeout, is_full_scan);

                    if let Ok(mut st) = state_worker.lock() {
                        st.in_flight_started_at = Some(start);
                        st.in_flight_budget = budget;
                    }

                    let retained = ocr_diff.retained_boxes_for_clean_tiles(&diff);

                    let detect_res = if diff.merged_dirty_regions.is_empty() {
                        Ok(Vec::new())
                    } else {
                        let fid = frame.frame_id();
                        match catch_unwind(AssertUnwindSafe(|| {
                            detector.detect(&frame, &diff.merged_dirty_regions, &windows)
                        })) {
                            Ok(r) => r,
                            Err(_) => Err(CoreError::DetectorPanic { frame_id: fid }),
                        }
                    };

                    let elapsed = start.elapsed();
                    let latency_ms = elapsed.as_secs_f32() * 1000.0;

                    match detect_res {
                        Ok(new_boxes) if elapsed <= budget => {
                            let mut combined = retained;
                            combined.extend(new_boxes);
                            let cacheable: Vec<RedactionBox> = combined
                                .iter()
                                .filter(|b| {
                                    matches!(
                                        b.source,
                                        DetectionSource::PatternOcr | DetectionSource::VisionPii
                                    )
                                })
                                .cloned()
                                .collect();
                            ocr_diff.update_cached_boxes(&cacheable);
                            if let Ok(mut st) = state_worker.lock() {
                                st.last_scanned_seq = seq;
                                st.latest_scene_epoch = scene_epoch;
                                st.has_scanned_any = true;
                                st.boxes = combined.clone();
                                st.boxes_scroll_y = keyframe_scroll_y;
                                while st.scanned_history.len() >= max_history {
                                    st.scanned_history.pop_front();
                                }
                                st.scanned_history.push_back(ScannedKeyframe {
                                    seq,
                                    scene_epoch,
                                    scroll_y: keyframe_scroll_y,
                                    boxes: combined,
                                });
                                st.last_detect_ms = latency_ms;
                                st.fail_closed = false;
                                st.last_dirty_tiles = diff.dirty_count;
                                st.last_total_tiles = diff.total_tiles;
                                st.in_flight_started_at = None;
                            }
                            needs_retry_worker.store(false, Ordering::Release);
                        }
                        Ok(_) => {
                            // Reset tile hashes so the retry scan on a static screen runs a full
                            // scan instead of seeing dirty_count == 0 and failing open.
                            ocr_diff.reset();
                            warn!(
                                frame_id = frame.frame_id(),
                                elapsed_ms = latency_ms,
                                budget_ms = budget.as_millis() as u64,
                                "keyframe OCR exceeded budget; engaging fail-closed shield"
                            );
                            if let Ok(mut st) = state_worker.lock() {
                                st.last_scanned_seq = seq;
                                st.latest_scene_epoch = scene_epoch;
                                st.has_scanned_any = true;
                                st.last_detect_ms = latency_ms;
                                st.fail_closed = true;
                                st.last_dirty_tiles = diff.dirty_count;
                                st.last_total_tiles = diff.total_tiles;
                                st.in_flight_started_at = None;
                            }
                            needs_retry_worker.store(true, Ordering::Release);
                        }
                        Err(err) => {
                            ocr_diff.reset();
                            error!(
                                frame_id = frame.frame_id(),
                                error = %err,
                                "keyframe OCR failed or panicked; engaging fail-closed shield"
                            );
                            if let Ok(mut st) = state_worker.lock() {
                                st.last_scanned_seq = seq;
                                st.latest_scene_epoch = scene_epoch;
                                st.has_scanned_any = true;
                                st.last_detect_ms = latency_ms;
                                st.fail_closed = true;
                                st.last_dirty_tiles = diff.dirty_count;
                                st.last_total_tiles = diff.total_tiles;
                                st.in_flight_started_at = None;
                            }
                            needs_retry_worker.store(true, Ordering::Release);
                        }
                    }

                    // Securely zeroize and return scanned keyframe to the pool (zero heap churn).
                    if let Some(ref pool) = pool_worker {
                        pool.release(frame);
                    }
                    let done_at = Instant::now();
                    busy_worker.store(false, Ordering::Release);

                    // Adaptive pacing during continuous motion so CPU stays cool for games/OBS.
                    if !ocr_min_interval.is_zero() {
                        let wait = ocr_min_interval.saturating_sub(done_at.elapsed());
                        if !wait.is_zero() {
                            let (lock, cvar) = &*mailbox_worker;
                            if let Ok(guard) = lock.lock() {
                                if !guard.shutdown && guard.pending.is_none() {
                                    let _ = cvar.wait_timeout(guard, wait);
                                }
                            }
                        }
                    }
                }
            })
            .ok();

        let app_matcher =
            SensitiveAppMatcher::new(config.sensitive_apps.clone(), config.allowed_apps.clone());
        let sticky_tracker = StickyBoxTracker::new(config.sticky_ttl);

        Self {
            ocr_mailbox,
            ocr_busy,
            needs_retry_scan,
            pending_dirty_rescan: false,
            last_ocr_push: Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
            was_idle_last_frame: true,
            frame_pool,
            detection_state,
            worker_handle,
            ring_buffer: VecDeque::with_capacity(ring_capacity),
            ring_capacity,
            buffer_delay,
            next_seq: 1,
            scene_epoch: 0,
            latest_sync_seq: 1,
            min_scanned_seq_required: 1,
            ingress_diff: TileDiffEngine::new(),
            scroll_tracker: ScrollTracker::new(),
            cumulative_scroll_y: 0,
            prev_emitted_scroll_y: 0,
            emitted_scroll_dirty_mask: Vec::new(),
            emitted_scroll_dirty_cols: 0,
            emitted_scroll_dirty_rows: 0,
            emitted_scroll_dirty_base_seq: 0,
            config,
            app_matcher,
            sticky_tracker,
            panic_controller,
            last_emitted_safe: None,
            last_frame_dims: None,
            submitted_seq: Arc::new(AtomicU64::new(0)),
        }
    }

    fn push_to_ocr_mailbox(
        &mut self,
        seq: u64,
        scene_epoch: u64,
        scroll_y: i32,
        frame: &Frame,
        windows: &[VisibleWindow],
    ) -> bool {
        let ocr_frame = match self.frame_pool {
            Some(ref pool) => pool
                .clone_frame_pooled(frame)
                .unwrap_or_else(|_| frame.clone_frame()),
            None => frame.clone_frame(),
        };
        let (lock, cvar) = &*self.ocr_mailbox;
        if let Ok(mut guard) = lock.lock() {
            if let Some(old_job) = guard.pending.replace(OcrPendingJob {
                seq,
                scene_epoch,
                scroll_y,
                frame: ocr_frame,
                windows: windows.to_vec(),
            }) {
                if let Some(ref pool) = self.frame_pool {
                    pool.release(old_job.frame);
                }
            }
            self.last_ocr_push = Instant::now();
            self.pending_dirty_rescan = false;
            self.needs_retry_scan.store(false, Ordering::Release);
            cvar.notify_one();
            true
        } else {
            false
        }
    }

    /// Flushes a deferred dirty rescan (or a fail-closed retry scan for a *newer* buffered frame)
    /// once the OCR worker is free (handles static/damage-driven streams with no new submissions
    /// without spin-retrying an already-failed frame during its buffer_delay window).
    fn maybe_flush_pending_ocr(&mut self) {
        if self.ocr_busy.load(Ordering::Acquire) {
            return;
        }
        let needs_retry = self.needs_retry_scan.load(Ordering::Acquire);
        if !self.pending_dirty_rescan && !needs_retry {
            return;
        }
        let pace = self.config.ocr_min_interval;
        if !needs_retry && self.last_ocr_push.elapsed() < pace {
            return;
        }
        let last_scanned_seq = self
            .detection_state
            .lock()
            .map(|st| st.last_scanned_seq)
            .unwrap_or(0);
        // Only push a frame newer than `last_scanned_seq` so we never spin-retry the exact
        // same failed frame inside its buffer_delay window.
        let latest = self
            .ring_buffer
            .back()
            .filter(|slot| slot.seq > last_scanned_seq)
            .map(|slot| {
                let cloned = match self.frame_pool {
                    Some(ref pool) => pool
                        .clone_frame_pooled(&slot.frame)
                        .unwrap_or_else(|_| slot.frame.clone_frame()),
                    None => slot.frame.clone_frame(),
                };
                OcrPendingJob {
                    seq: slot.seq,
                    scene_epoch: slot.scene_epoch,
                    scroll_y: slot.scroll_y,
                    frame: cloned,
                    windows: slot.windows.clone(),
                }
            });
        if let Some(job) = latest {
            let seq = job.seq;
            let (lock, cvar) = &*self.ocr_mailbox;
            if let Ok(mut guard) = lock.lock() {
                if let Some(old_job) = guard.pending.replace(job) {
                    if let Some(ref pool) = self.frame_pool {
                        pool.release(old_job.frame);
                    }
                }
                self.last_ocr_push = Instant::now();
                self.pending_dirty_rescan = false;
                self.needs_retry_scan.store(false, Ordering::Release);
                if needs_retry {
                    self.latest_sync_seq = self.latest_sync_seq.max(seq);
                    if let Some(back) = self.ring_buffer.back_mut() {
                        back.required_seq = back.required_seq.max(seq);
                    }
                }
                cvar.notify_one();
            }
        }
    }

    /// Submits a captured frame at full 30–60 FPS into the bounded ring buffer and updates
    /// the 1-slot OCR keyframe mailbox whenever pixels changed.
    pub fn submit_frame(
        &mut self,
        frame: Frame,
        windows: Vec<VisibleWindow>,
    ) -> Result<(), CoreError> {
        let now = Instant::now();
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.submitted_seq.store(seq, Ordering::Relaxed);

        let diff = self.ingress_diff.diff(&frame);
        let dirty_tiles = diff.dirty_count;
        let total_tiles = diff.total_tiles;
        let is_first = seq == 1;
        let is_full_scan = total_tiles > 0 && dirty_tiles == total_tiles;
        // Major abrupt scene switch (>75% of tiles changed at once, e.g. Alt+Tab to a new window)
        // must wait for OCR verification before release (Zero-Flash guarantee).
        let is_abrupt_scene_cut = total_tiles > 0 && (dirty_tiles * 4 >= total_tiles * 3);

        // Sub-millisecond vertical scroll-offset tracking so active OCR boxes glide smoothly
        // with scrolling code/terminals between OCR keyframes.
        let scroll_dy = if self.config.scroll_tracking {
            if is_first || is_abrupt_scene_cut {
                self.scroll_tracker.reset();
                let _ = self.scroll_tracker.estimate_scroll_dy(&frame);
                0
            } else if dirty_tiles > 0 {
                let dy = self.scroll_tracker.estimate_scroll_dy(&frame);
                self.cumulative_scroll_y = self.cumulative_scroll_y.saturating_add(dy);
                dy
            } else {
                0
            }
        } else {
            0
        };
        let current_scroll_y = self.cumulative_scroll_y;
        let is_pure_scroll =
            self.config.scroll_tracking && scroll_dy != 0 && !is_first && !is_abrupt_scene_cut;
        let had_dirty_change = dirty_tiles > 0 && !is_pure_scroll;

        // Advance scene epoch on frame 1, abrupt scene cuts, and non-scroll dirty barriers so
        // pre-cut scroll/static frames can never borrow OCR boxes from a different scene epoch.
        if is_first || is_abrupt_scene_cut || had_dirty_change {
            self.scene_epoch = self.scene_epoch.saturating_add(1);
        }
        let slot_scene_epoch = self.scene_epoch;

        // Push latest dirty frame into the 1-slot OCR mailbox (overwrites unstarted older keyframe
        // so OCR NEVER builds up a multi-second FIFO backlog!).
        // Frame 1, abrupt >75% scene cuts, and the first dirty frame after an idle screen push
        // immediately; during continuous motion we pace pushes to `ocr_min_interval` while latching
        // `pending_dirty_rescan` so skipped dirty frames are ALWAYS scanned once OCR is free.
        let pace = self.config.ocr_min_interval;
        let first_change_after_idle = dirty_tiles > 0 && self.was_idle_last_frame;
        self.was_idle_last_frame = dirty_tiles == 0;

        let ocr_busy = self.ocr_busy.load(Ordering::Acquire);
        let needs_retry = self.needs_retry_scan.load(Ordering::Acquire);
        let pace_ready = self.last_ocr_push.elapsed() >= pace;

        let should_push_ocr = is_first
            || is_abrupt_scene_cut
            || first_change_after_idle
            || (!ocr_busy && needs_retry)
            || ((dirty_tiles > 0 || self.pending_dirty_rescan) && !ocr_busy && pace_ready);

        if should_push_ocr {
            if !self.push_to_ocr_mailbox(seq, slot_scene_epoch, current_scroll_y, &frame, &windows)
                && dirty_tiles > 0
            {
                self.pending_dirty_rescan = true;
            }
        } else if dirty_tiles > 0 {
            self.pending_dirty_rescan = true;
        }

        // Latch pipeline-level sync-scan barrier for frame 1, scene cuts, non-scroll dirty
        // changes (e.g., pasting a secret or clicking "Reveal API Key"), and fail-closed retries
        // so ring-buffer eviction can NEVER bypass the Zero-Flash gate.
        let requires_sync_scan = is_first || is_abrupt_scene_cut || had_dirty_change || needs_retry;
        if requires_sync_scan {
            self.latest_sync_seq = self.latest_sync_seq.max(seq);
        }
        let slot_required_seq = self.latest_sync_seq;

        let slot = RingSlot {
            seq,
            scene_epoch: slot_scene_epoch,
            frame,
            windows,
            submitted_at: now,
            release_at: now + self.buffer_delay,
            required_seq: slot_required_seq,
            had_dirty_change,
            is_full_scan,
            dirty_tiles,
            total_tiles,
            dirty_mask: diff.dirty_mask,
            diff_cols: diff.cols,
            diff_rows: diff.rows,
            scroll_dy,
            scroll_y: current_scroll_y,
        };

        while self.ring_buffer.len() >= self.ring_capacity {
            // Keep ring strictly bounded (evicted frame zeroizes and recycles into pool) while
            // preserving its sync-scan barrier in `min_scanned_seq_required`.
            if let Some(evicted) = self.ring_buffer.pop_front() {
                self.min_scanned_seq_required =
                    self.min_scanned_seq_required.max(evicted.required_seq);
                if let Some(ref pool) = self.frame_pool {
                    pool.release(evicted.frame);
                }
            }
        }
        self.ring_buffer.push_back(slot);
        Ok(())
    }

    /// Pops the next verified safe frame whose zero-flash buffer delay has elapsed and applies
    /// instant `< 1 ms` app blackout + verified OCR redaction boxes + sticky smoothing.
    pub fn poll_output(&mut self) -> Option<OutputFrame> {
        // Instant panic override (< 1 ms).
        if self.panic_controller.is_active() {
            if let Some(front) = self.ring_buffer.pop_front() {
                let w = front.frame.width();
                let h = front.frame.height();
                let id = front.frame.frame_id();
                if let Some(ref pool) = self.frame_pool {
                    pool.release(front.frame);
                }
                return Some(self.immediate_panic_output(w, h, id));
            }
            if let Some(ref safe) = self.last_emitted_safe {
                return Some(self.immediate_panic_output(
                    safe.width(),
                    safe.height(),
                    safe.frame_id(),
                ));
            }
            if let Some((w, h, id)) = self.last_frame_dims {
                return Some(self.immediate_panic_output(w, h, id));
            }
            return None;
        }

        // Flush any deferred dirty rescan or fail-closed retry scan once OCR is idle.
        self.maybe_flush_pending_ocr();

        let now = Instant::now();
        let front = self.ring_buffer.front()?;
        if now < front.release_at {
            return None;
        }

        let front_seq = front.seq;
        let front_scene_epoch = front.scene_epoch;
        let front_had_dirty_change = front.had_dirty_change;
        let front_is_pure_scroll = front.scroll_dy != 0 && !front.had_dirty_change;
        let front_is_full_scan = front.is_full_scan;
        let front_submitted_at = front.submitted_at;
        let required_seq = front.required_seq.max(self.min_scanned_seq_required);

        let (
            has_scanned,
            last_scanned_seq,
            latest_scene_epoch,
            exact_scan,
            epoch_le_scan,
            latest_boxes,
            latest_boxes_scroll_y,
            detect_ms,
            fail_closed,
            in_flight_started_at,
            in_flight_budget,
        ) = {
            let Ok(st) = self.detection_state.lock() else {
                return None;
            };
            let exact = st
                .scanned_history
                .iter()
                .rev()
                .find(|k| k.seq == front_seq && k.scene_epoch == front_scene_epoch)
                .map(|k| (k.seq, k.scroll_y, k.boxes.clone()));
            let epoch_le = st
                .scanned_history
                .iter()
                .rev()
                .find(|k| {
                    k.seq <= front_seq
                        && k.seq >= required_seq
                        && k.scene_epoch == front_scene_epoch
                })
                .map(|k| (k.seq, k.scroll_y, k.boxes.clone()));
            (
                st.has_scanned_any,
                st.last_scanned_seq,
                st.latest_scene_epoch,
                exact,
                epoch_le,
                st.boxes.clone(),
                st.boxes_scroll_y,
                st.last_detect_ms,
                st.fail_closed,
                st.in_flight_started_at,
                st.in_flight_budget,
            )
        };

        // Detect an in-flight synchronous OCR call that has already exceeded its timeout budget
        // so poll_output engages fail-closed immediately instead of hanging indefinitely.
        let in_flight_exceeded = in_flight_started_at
            .map(|started| now.saturating_duration_since(started) > in_flight_budget)
            .unwrap_or(false);

        let front_budget = ocr_budget(self.config.detect_timeout, front_is_full_scan);
        let front_wait_exceeded = now.saturating_duration_since(front_submitted_at)
            > front_budget
                .saturating_add(self.buffer_delay)
                .saturating_add(self.config.ocr_min_interval);

        // Zero-Flash Gate: NEVER release frames before OCR finishes scanning at least
        // `required_seq` (survives ring-buffer eviction), unless OCR already exceeded its budget.
        if !has_scanned || last_scanned_seq < required_seq {
            if in_flight_exceeded || front_wait_exceeded {
                let slot = self.ring_buffer.pop_front()?;
                let frame_id = slot.frame.frame_id();
                let fw = slot.frame.width();
                let fh = slot.frame.height();
                let dirty_tiles = slot.dirty_tiles;
                let total_tiles = slot.total_tiles;
                if let Some(ref pool) = self.frame_pool {
                    pool.release(slot.frame);
                }
                let elapsed_ms = in_flight_started_at
                    .map(|s| now.saturating_duration_since(s).as_secs_f32() * 1000.0)
                    .unwrap_or(detect_ms);
                let shield = self.build_fail_closed_frame(fw, fh, frame_id);
                return Some(OutputFrame {
                    frame: shield,
                    metadata: RedactionMetadata {
                        frame_id,
                        redaction_count: 0,
                        detect_latency_ms: elapsed_ms,
                        fail_closed: true,
                        panic_active: false,
                        dirty_tiles,
                        total_tiles,
                        retained_clean_boxes: 0,
                    },
                    boxes: Vec::new(),
                });
            }
            return None;
        }

        let mut slot = self.ring_buffer.pop_front()?;
        let frame_id = slot.frame.frame_id();
        let fw = slot.frame.width();
        let fh = slot.frame.height();

        // Select verified OCR boxes strictly matching `front_scene_epoch` and `>= required_seq`:
        // - Exact scan (`entry.seq == slot.seq`): always safe to use.
        // - Dirty change (`front_had_dirty_change`): MUST have an exact scan (if superseded or
        //   unscanned, fail closed).
        // - Pure scroll (`front_is_pure_scroll`): latest scan in `slot.scene_epoch` with
        //   `required_seq <= seq <= slot.seq` (or latest only if `last_scanned_seq == slot.seq`
        //   in `slot.scene_epoch`). Never borrow boxes from a different `scene_epoch`.
        // - Static carry: latest scan in `slot.scene_epoch` with `required_seq <= seq <= slot.seq`
        //   (or latest only if `latest_scene_epoch == slot.scene_epoch` and
        //   `required_seq <= last_scanned_seq <= slot.seq`).
        let selected_scan = if let Some(exact) = exact_scan {
            Some(exact)
        } else if front_had_dirty_change {
            None
        } else if front_is_pure_scroll {
            epoch_le_scan.or_else(|| {
                (latest_scene_epoch == front_scene_epoch
                    && last_scanned_seq == slot.seq
                    && last_scanned_seq >= required_seq)
                    .then_some((last_scanned_seq, latest_boxes_scroll_y, latest_boxes))
            })
        } else {
            epoch_le_scan.or_else(|| {
                (latest_scene_epoch == front_scene_epoch
                    && last_scanned_seq >= required_seq
                    && last_scanned_seq <= slot.seq)
                    .then_some((last_scanned_seq, latest_boxes_scroll_y, latest_boxes))
            })
        };

        // Fail-Closed Guarantee:
        // - If OCR timed out, errored, or panicked (`fail_closed || in_flight_exceeded`), OR
        // - If no verified scan exists in `slot.scene_epoch` satisfying `>= required_seq`
        //   (e.g. dirty frame superseded in `ocr_mailbox`, or pre-cut scroll/static slot whose
        //   epoch was superseded before scanning),
        // NEVER emit raw pixels with mismatched or cross-epoch boxes — emit a fail-closed frame.
        let Some((boxes_seq, boxes_scroll_y, ocr_boxes)) = (!fail_closed && !in_flight_exceeded)
            .then_some(selected_scan)
            .flatten()
        else {
            let dirty_tiles = slot.dirty_tiles;
            let total_tiles = slot.total_tiles;
            if let Some(ref pool) = self.frame_pool {
                pool.release(slot.frame);
            }
            let shield = self.build_fail_closed_frame(fw, fh, frame_id);
            return Some(OutputFrame {
                frame: shield,
                metadata: RedactionMetadata {
                    frame_id,
                    redaction_count: 0,
                    detect_latency_ms: detect_ms,
                    fail_closed: true,
                    panic_active: false,
                    dirty_tiles,
                    total_tiles,
                    retained_clean_boxes: 0,
                },
                boxes: Vec::new(),
            });
        };

        // Accumulate dirty tiles during scrolling since `boxes_seq` so stationary split panes
        // never have their redaction boxes shifted when another window scrolls.
        let expected_mask_len = slot.diff_cols.saturating_mul(slot.diff_rows);
        if boxes_seq != self.emitted_scroll_dirty_base_seq
            || self.emitted_scroll_dirty_cols != slot.diff_cols
            || self.emitted_scroll_dirty_rows != slot.diff_rows
            || self.emitted_scroll_dirty_mask.len() != expected_mask_len
        {
            self.emitted_scroll_dirty_base_seq = boxes_seq;
            self.emitted_scroll_dirty_cols = slot.diff_cols;
            self.emitted_scroll_dirty_rows = slot.diff_rows;
            self.emitted_scroll_dirty_mask.clear();
            self.emitted_scroll_dirty_mask
                .resize(expected_mask_len, false);
        }
        if slot.scroll_dy != 0 && slot.dirty_mask.len() == self.emitted_scroll_dirty_mask.len() {
            for (acc, &dirty) in self
                .emitted_scroll_dirty_mask
                .iter_mut()
                .zip(slot.dirty_mask.iter())
            {
                *acc |= dirty;
            }
        }

        // 1. Instant < 1 ms sensitive-app / unapproved-app window blackout (kept direct, never
        //    fed through StickyBoxTracker so small OCR boxes can never overwrite them).
        let mut direct_boxes = self.app_matcher.match_windows(&slot.windows, fw, fh);

        // 2. Optional static OS notification corner mask + live user-pinned mask zones.
        if let Some(notif_rect) = self.config.notification_mask_rect {
            if let Some(clamped) = notif_rect.clamp_to(fw, fh) {
                direct_boxes.push(RedactionBox::new(
                    clamped,
                    DetectionCategory::NotificationRegion,
                    1.0,
                    DetectionSource::StaticRegion,
                ));
            }
        }
        if let Ok(pinned) = self.config.pinned_regions.read() {
            for &rect in pinned.iter() {
                if let Some(clamped) = rect.clamp_to(fw, fh) {
                    direct_boxes.push(RedactionBox::new(
                        clamped,
                        DetectionCategory::PinnedZone,
                        1.0,
                        DetectionSource::StaticRegion,
                    ));
                }
            }
        }

        // 3. Verified OCR boxes translated vertically ONLY on regions that actually overlapped
        //    dirty scroll tiles (stationary split panes stay pinned in place).
        let step_dy = slot.scroll_y.saturating_sub(self.prev_emitted_scroll_y);
        self.prev_emitted_scroll_y = slot.scroll_y;
        if self.config.scroll_tracking && step_dy != 0 {
            let slot_mask = &slot.dirty_mask;
            let cols = slot.diff_cols;
            let rows = slot.diff_rows;
            self.sticky_tracker
                .shift_ocr_boxes_if(step_dy, fw, fh, |rect| {
                    rect_touches_dirty_mask(rect, slot_mask, cols, rows)
                });
        }
        let ocr_delta_y = if self.config.scroll_tracking {
            slot.scroll_y.saturating_sub(boxes_scroll_y)
        } else {
            0
        };
        let tracked_ocr_boxes = if ocr_delta_y != 0 {
            let slot_mask = &slot.dirty_mask;
            let acc_mask = &self.emitted_scroll_dirty_mask;
            let cols = slot.diff_cols;
            let rows = slot.diff_rows;
            shift_boxes_vertically_if(&ocr_boxes, ocr_delta_y, fw, fh, |rect| {
                rect_touches_dirty_mask(rect, slot_mask, cols, rows)
                    || rect_touches_dirty_mask(rect, acc_mask, cols, rows)
            })
        } else {
            ocr_boxes
        };

        let mut sticky_input = Vec::new();
        for b in tracked_ocr_boxes {
            if matches!(
                b.source,
                DetectionSource::PatternOcr | DetectionSource::VisionPii
            ) {
                sticky_input.push(b);
            } else {
                direct_boxes.push(b);
            }
        }

        // 4. Sticky-TTL smoothing + safety padding for OCR/Vision boxes only, then merge directly
        //    with window/static masks.
        let sticky_ocr_boxes = self.sticky_tracker.update(
            &sticky_input,
            now,
            self.config.pad_x,
            self.config.pad_y,
            fw,
            fh,
        );
        direct_boxes.extend(sticky_ocr_boxes);
        let final_boxes = merge_and_pad_boxes(&direct_boxes, 0, 0, fw, fh);

        // 5. Render irreversible solid masks in place (< 0.5 ms).
        RedactionRenderer::render_redactions(
            &mut slot.frame,
            &final_boxes,
            &self.config.mask_style,
        );
        self.last_frame_dims = Some((fw, fh, frame_id));
        if self.config.fail_closed_prefer_last_safe
            || self.panic_controller.mode() == PanicMode::FreezeSafeFrame
        {
            match self.last_emitted_safe {
                Some(ref mut prev) if prev.width() == fw && prev.height() == fh => {
                    if prev.copy_from(&slot.frame).is_ok() {
                        prev.reset_metadata(frame_id, now);
                    } else {
                        self.last_emitted_safe = Some(slot.frame.clone_frame());
                    }
                }
                _ => {
                    self.last_emitted_safe = Some(slot.frame.clone_frame());
                }
            }
        }

        Some(OutputFrame {
            frame: slot.frame,
            metadata: RedactionMetadata {
                frame_id,
                redaction_count: final_boxes.len(),
                detect_latency_ms: detect_ms,
                fail_closed: false,
                panic_active: false,
                dirty_tiles: slot.dirty_tiles,
                total_tiles: slot.total_tiles,
                retained_clean_boxes: final_boxes.len(),
            },
            boxes: final_boxes,
        })
    }

    /// Blocks up to `timeout` waiting for the next verified safe frame whose buffer delay
    /// has elapsed.
    pub fn recv_output_timeout(&mut self, timeout: Duration) -> Option<OutputFrame> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(out) = self.poll_output() {
                return Some(out);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let wait = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(5));
            thread::sleep(wait);
        }
    }

    /// Number of frames currently held in the delay ring buffer.
    pub fn buffered_count(&self) -> usize {
        self.ring_buffer.len()
    }

    /// Returns a handle to the shared panic controller.
    pub fn panic_controller(&self) -> PanicController {
        self.panic_controller.clone()
    }

    fn build_fail_closed_frame(&self, fw: u32, fh: u32, frame_id: u64) -> Frame {
        if self.config.fail_closed_prefer_last_safe {
            if let Some(ref safe) = self.last_emitted_safe {
                if safe.width() == fw && safe.height() == fh {
                    return safe.clone_frame();
                }
            }
        }
        RedactionEngine::make_shield_frame(
            fw,
            fh,
            frame_id,
            "DOBLUR PRIVACY SHIELD ACTIVE",
            "RE-SYNCING...",
        )
    }

    fn immediate_panic_output(&self, fw: u32, fh: u32, frame_id: u64) -> OutputFrame {
        let frame = if self.panic_controller.mode() == PanicMode::FreezeSafeFrame {
            if let Some(ref safe) = self.last_emitted_safe {
                if safe.width() == fw && safe.height() == fh {
                    safe.clone_frame()
                } else {
                    RedactionEngine::make_shield_frame(
                        fw,
                        fh,
                        frame_id,
                        "DOBLUR PANIC SHIELD ACTIVE",
                        "STREAM BLACKED OUT BY HOTKEY",
                    )
                }
            } else {
                RedactionEngine::make_shield_frame(
                    fw,
                    fh,
                    frame_id,
                    "DOBLUR PANIC SHIELD ACTIVE",
                    "STREAM BLACKED OUT BY HOTKEY",
                )
            }
        } else {
            RedactionEngine::make_shield_frame(
                fw,
                fh,
                frame_id,
                "DOBLUR PANIC SHIELD ACTIVE",
                "STREAM BLACKED OUT BY HOTKEY",
            )
        };

        OutputFrame {
            frame,
            metadata: RedactionMetadata {
                frame_id,
                redaction_count: 1,
                detect_latency_ms: 0.0,
                fail_closed: false,
                panic_active: true,
                dirty_tiles: 0,
                total_tiles: 0,
                retained_clean_boxes: 0,
            },
            boxes: Vec::new(),
        }
    }
}

impl Drop for ZeroFlashPipeline {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.ocr_mailbox;
            if let Ok(mut guard) = lock.lock() {
                guard.shutdown = true;
                cvar.notify_all();
            }
        }
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.ring_buffer.clear();
    }
}
