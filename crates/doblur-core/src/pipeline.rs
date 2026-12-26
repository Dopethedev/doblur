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
    RedactionMetadata, SessionAuditCounters, VisibleWindow,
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
///
/// Encodes `(active, mode)` into a single `AtomicU8` so `engage_with_mode` and `toggle_mode`
/// transition atomically with zero race window between mode and active state.
#[derive(Clone)]
pub struct PanicController {
    state: Arc<AtomicU8>,
}

const PANIC_ACTIVE_BIT: u8 = 0x80;
const PANIC_MODE_MASK: u8 = 0x01;

impl std::fmt::Debug for PanicController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PanicController")
            .field("active", &self.is_active())
            .field("mode", &self.mode())
            .finish()
    }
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
            state: Arc::new(AtomicU8::new((mode as u8) & PANIC_MODE_MASK)),
        }
    }

    /// Toggles panic state and returns the new active state.
    pub fn toggle(&self) -> bool {
        let prev = self.state.fetch_xor(PANIC_ACTIVE_BIT, Ordering::SeqCst);
        (prev & PANIC_ACTIVE_BIT) == 0
    }

    /// Explicitly engages or disengages panic blackout/freeze.
    pub fn set_active(&self, active: bool) {
        if active {
            self.state.fetch_or(PANIC_ACTIVE_BIT, Ordering::SeqCst);
        } else {
            self.state.fetch_and(!PANIC_ACTIVE_BIT, Ordering::SeqCst);
        }
    }

    /// Returns `true` if panic protection is currently engaged.
    #[inline]
    pub fn is_active(&self) -> bool {
        (self.state.load(Ordering::SeqCst) & PANIC_ACTIVE_BIT) != 0
    }

    /// Updates panic mode (`Blackout` or `FreezeSafeFrame`).
    pub fn set_mode(&self, mode: PanicMode) {
        let mode_bits = (mode as u8) & PANIC_MODE_MASK;
        let mut cur = self.state.load(Ordering::SeqCst);
        loop {
            let next = (cur & PANIC_ACTIVE_BIT) | mode_bits;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Sets the panic mode and engages panic protection atomically (`< 1 ms`).
    pub fn engage_with_mode(&self, mode: PanicMode) {
        let next = PANIC_ACTIVE_BIT | ((mode as u8) & PANIC_MODE_MASK);
        self.state.store(next, Ordering::SeqCst);
    }

    /// Atomically toggles panic protection for a specific `mode`:
    /// - If already active in that same `mode`, disengages and returns `false`.
    /// - If inactive or active in a different mode, switches to `mode`, engages, and returns `true`.
    pub fn toggle_mode(&self, mode: PanicMode) -> bool {
        let target_mode = (mode as u8) & PANIC_MODE_MASK;
        let mut cur = self.state.load(Ordering::SeqCst);
        loop {
            let was_active = (cur & PANIC_ACTIVE_BIT) != 0;
            let cur_mode = cur & PANIC_MODE_MASK;
            let (next, engaged) = if was_active && cur_mode == target_mode {
                (target_mode, false)
            } else {
                (PANIC_ACTIVE_BIT | target_mode, true)
            };
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return engaged,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Reads the current panic mode.
    #[inline]
    pub fn mode(&self) -> PanicMode {
        match self.state.load(Ordering::SeqCst) & PANIC_MODE_MASK {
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

    /// Inspects the frame while skipping regions already covered by instant blackout rects
    /// (sensitive apps, pinned zones, notification masks).
    fn detect_with_exclusions(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        windows: &[VisibleWindow],
        _excluded_rects: &[Rect],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        self.detect(frame, dirty_regions, windows)
    }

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
    /// Optional runtime-mutable mask style handle shared across GUI/CLI and pipeline.
    pub live_mask_style: Option<Arc<RwLock<MaskStyle>>>,
    /// Optional runtime-mutable OS notification mask region handle shared across GUI/CLI and pipeline.
    pub live_notification_mask: Option<Arc<RwLock<Option<Rect>>>>,
    /// Optional atomic flag that triggers an immediate full-frame OCR rescan (e.g., on rule/profile change).
    pub force_rescan: Option<Arc<AtomicBool>>,
    /// When `true`, missing/unavailable window lists (`None`) trigger a full-frame `SensitiveApp`
    /// fail-closed blackout whenever sensitive app patterns are configured (default: `false`).
    pub strict_window_fail_closed: bool,
    /// Optional runtime-mutable handle for `strict_window_fail_closed` shared across GUI/CLI and pipeline.
    pub live_strict_window_fail_closed: Option<Arc<AtomicBool>>,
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
            live_mask_style: None,
            live_notification_mask: None,
            force_rescan: None,
            strict_window_fail_closed: false,
            live_strict_window_fail_closed: None,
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
        if let Some(ref live) = self.config.live_mask_style {
            if let Ok(mut guard) = live.write() {
                *guard = style.clone();
            }
        }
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
                    render_epoch: 0,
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
        let active_notif_rect = self
            .config
            .live_notification_mask
            .as_ref()
            .and_then(|lock| lock.read().ok().map(|g| *g))
            .unwrap_or(self.config.notification_mask_rect);
        if let Some(notif_rect) = active_notif_rect {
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

        let excluded_rects: Vec<Rect> = direct_boxes.iter().map(|b| b.rect).collect();

        // 4. Dirty-tile diff to skip unchanged regions and retain their cached OCR/Vision boxes.
        if self
            .config
            .force_rescan
            .as_ref()
            .is_some_and(|flag| flag.swap(false, Ordering::AcqRel))
        {
            self.tile_diff.reset();
        }
        let diff = self.tile_diff.diff(&frame);
        let retained_boxes = self.tile_diff.retained_boxes_for_clean_tiles(&diff);
        let retained_count = retained_boxes.len();
        let mut ocr_vision_boxes = retained_boxes;

        // 5. Run detector ONLY on dirty regions (with panic & timeout fail-closed guard).
        let detect_outcome = if diff.merged_dirty_regions.is_empty() {
            Ok(Vec::new())
        } else {
            self.run_detector_guarded(&frame, &diff.merged_dirty_regions, windows, &excluded_rects)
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
        // duplicate across frames or persist after being removed. Invalidate excluded tiles so
        // regions skipped by OCR are NEVER marked clean when an exclusion disappears.
        self.tile_diff.update_cached_boxes(&ocr_vision_boxes);
        self.tile_diff.invalidate_rects(&excluded_rects);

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
        let active_style = self
            .config
            .live_mask_style
            .as_ref()
            .and_then(|lock| lock.read().ok().map(|g| g.clone()))
            .unwrap_or_else(|| self.config.mask_style.clone());
        RedactionRenderer::render_redactions(&mut frame, &final_boxes, &active_style);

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
                render_epoch: 0,
            },
            boxes: final_boxes,
        }
    }

    fn run_detector_guarded(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        windows: &[VisibleWindow],
        excluded_rects: &[Rect],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        let detector = Arc::clone(&self.detector);
        let frame_id = frame.frame_id();

        let result = catch_unwind(AssertUnwindSafe(|| {
            detector.detect_with_exclusions(frame, dirty_regions, windows, excluded_rects)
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
                render_epoch: 0,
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
    windows: Option<Vec<VisibleWindow>>,
    /// Direct exclusion boxes (sensitive app + notification + pinned) snapshotted at submit time
    /// so `poll_output` and the OCR worker use the exact same exclusions (zero intra-frame race).
    direct_boxes: Vec<RedactionBox>,
    /// Rectangles excluded from OCR for this frame (matching `direct_boxes`).
    excluded_rects: Vec<Rect>,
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
    windows: Option<Vec<VisibleWindow>>,
    excluded_rects: Vec<Rect>,
    force_full: bool,
}

struct LatestOcrSlot {
    pending: Option<OcrPendingJob>,
    shutdown: bool,
}

struct ScannedKeyframe {
    seq: u64,
    scene_epoch: u64,
    scroll_y: i32,
    boxes: Arc<[RedactionBox]>,
}

struct LatestDetectionState {
    last_scanned_seq: u64,
    latest_scene_epoch: u64,
    has_scanned_any: bool,
    boxes: Arc<[RedactionBox]>,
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
    /// Latched when `force_rescan` is triggered or panic resumes, guaranteeing the next OCR job
    /// resets `ocr_diff` and scans the entire frame.
    pending_force_rescan: bool,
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
    mask_style: Arc<RwLock<MaskStyle>>,
    notification_mask: Arc<RwLock<Option<Rect>>>,
    force_rescan: Arc<AtomicBool>,
    strict_window_fail_closed: Arc<AtomicBool>,
    audit_counters: Arc<SessionAuditCounters>,
    app_matcher: SensitiveAppMatcher,
    sticky_tracker: StickyBoxTracker,
    panic_controller: PanicController,
    prev_excluded_rects: Vec<Rect>,
    last_emitted_safe: Option<Frame>,
    last_safe_boxes: Vec<RedactionBox>,
    last_safe_style: Option<MaskStyle>,
    last_safe_contiguous: bool,
    render_epoch: u64,
    last_emitted_special: Option<(bool, bool, Option<PanicMode>, u32, u32)>,
    cached_shield: Option<(u32, u32, bool, Frame)>,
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

        let mask_style = config
            .live_mask_style
            .clone()
            .unwrap_or_else(|| Arc::new(RwLock::new(config.mask_style.clone())));
        let notification_mask = config
            .live_notification_mask
            .clone()
            .unwrap_or_else(|| Arc::new(RwLock::new(config.notification_mask_rect)));
        let force_rescan = config
            .force_rescan
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let strict_window_fail_closed = config
            .live_strict_window_fail_closed
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(config.strict_window_fail_closed)));
        let audit_counters = Arc::new(SessionAuditCounters::new());

        let app_matcher =
            SensitiveAppMatcher::new(config.sensitive_apps.clone(), config.allowed_apps.clone());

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
            boxes: Arc::from([] as [RedactionBox; 0]),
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
        let force_rescan_worker = Arc::clone(&force_rescan);

        let worker_handle = match thread::Builder::new()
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
                        excluded_rects,
                        force_full,
                    }) = next_job
                    else {
                        continue;
                    };

                    busy_worker.store(true, Ordering::Release);
                    let start = Instant::now();

                    if force_full || force_rescan_worker.swap(false, Ordering::AcqRel) {
                        ocr_diff.reset();
                    }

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
                        let win_slice = windows.as_deref().unwrap_or(&[]);
                        let fid = frame.frame_id();
                        match catch_unwind(AssertUnwindSafe(|| {
                            detector.detect_with_exclusions(
                                &frame,
                                &diff.merged_dirty_regions,
                                win_slice,
                                &excluded_rects,
                            )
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
                            // Invalidate tiles covered by excluded_rects so regions skipped by
                            // OCR are NEVER poisoned as clean when an exclusion disappears.
                            ocr_diff.invalidate_rects(&excluded_rects);
                            let combined_arc: Arc<[RedactionBox]> = Arc::from(combined);
                            if let Ok(mut st) = state_worker.lock() {
                                st.last_scanned_seq = seq;
                                st.latest_scene_epoch = scene_epoch;
                                st.has_scanned_any = true;
                                st.boxes = Arc::clone(&combined_arc);
                                st.boxes_scroll_y = keyframe_scroll_y;
                                while st.scanned_history.len() >= max_history {
                                    st.scanned_history.pop_front();
                                }
                                st.scanned_history.push_back(ScannedKeyframe {
                                    seq,
                                    scene_epoch,
                                    scroll_y: keyframe_scroll_y,
                                    boxes: combined_arc,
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
            }) {
            Ok(handle) => Some(handle),
            Err(err) => {
                error!(
                    error = %err,
                    "failed to spawn doblur-keyframe-ocr worker thread; engaging fail-closed shield"
                );
                if let Ok(mut st) = detection_state.lock() {
                    st.fail_closed = true;
                    st.has_scanned_any = true;
                }
                None
            }
        };

        let sticky_tracker = StickyBoxTracker::new(config.sticky_ttl);

        Self {
            ocr_mailbox,
            ocr_busy,
            needs_retry_scan,
            pending_dirty_rescan: false,
            pending_force_rescan: false,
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
            mask_style,
            notification_mask,
            force_rescan,
            strict_window_fail_closed,
            audit_counters,
            app_matcher,
            sticky_tracker,
            panic_controller,
            prev_excluded_rects: Vec::new(),
            last_emitted_safe: None,
            last_safe_boxes: Vec::new(),
            last_safe_style: None,
            last_safe_contiguous: false,
            render_epoch: 1,
            last_emitted_special: None,
            cached_shield: None,
            last_frame_dims: None,
            submitted_seq: Arc::new(AtomicU64::new(0)),
        }
    }

    fn compute_direct_boxes(
        &self,
        windows: Option<&[VisibleWindow]>,
        fw: u32,
        fh: u32,
    ) -> Vec<RedactionBox> {
        let strict = self.strict_window_fail_closed.load(Ordering::Acquire);
        let mut direct_boxes = self
            .app_matcher
            .match_windows_checked(windows, fw, fh, strict);

        let active_notif_rect = self
            .notification_mask
            .read()
            .ok()
            .map(|g| *g)
            .unwrap_or(self.config.notification_mask_rect);
        if let Some(notif_rect) = active_notif_rect {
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
        direct_boxes
    }

    fn reset_for_panic(&mut self) {
        while let Some(evicted) = self.ring_buffer.pop_front() {
            self.last_frame_dims = Some((
                evicted.frame.width(),
                evicted.frame.height(),
                evicted.frame.frame_id(),
            ));
            if let Some(ref pool) = self.frame_pool {
                pool.release(evicted.frame);
            }
        }
        let (lock, _) = &*self.ocr_mailbox;
        if let Ok(mut guard) = lock.lock() {
            if let Some(old_job) = guard.pending.take() {
                if let Some(ref pool) = self.frame_pool {
                    pool.release(old_job.frame);
                }
            }
        }
        self.ingress_diff.reset();
        self.scroll_tracker.reset();
        self.sticky_tracker.clear();
        self.pending_dirty_rescan = false;
        self.pending_force_rescan = true;
        self.last_safe_contiguous = false;
        self.prev_excluded_rects.clear();
    }

    fn bump_special_render_epoch(
        &mut self,
        fail_closed: bool,
        panic_active: bool,
        panic_mode: Option<PanicMode>,
        w: u32,
        h: u32,
    ) -> u64 {
        let special = Some((fail_closed, panic_active, panic_mode, w, h));
        if self.last_emitted_special != special {
            self.render_epoch = self.render_epoch.wrapping_add(1).max(1);
            self.last_emitted_special = special;
        }
        self.render_epoch
    }

    #[allow(clippy::too_many_arguments)]
    fn push_to_ocr_mailbox(
        &mut self,
        seq: u64,
        scene_epoch: u64,
        scroll_y: i32,
        frame: &Frame,
        windows: Option<&[VisibleWindow]>,
        excluded_rects: Vec<Rect>,
        force_full: bool,
    ) -> bool {
        let ocr_frame = match self.frame_pool {
            Some(ref pool) => pool
                .clone_frame_pooled(frame)
                .unwrap_or_else(|_| frame.clone_frame()),
            None => frame.clone_frame(),
        };
        let (lock, cvar) = &*self.ocr_mailbox;
        if let Ok(mut guard) = lock.lock() {
            let merged_force =
                force_full || guard.pending.as_ref().is_some_and(|old| old.force_full);
            if let Some(old_job) = guard.pending.replace(OcrPendingJob {
                seq,
                scene_epoch,
                scroll_y,
                frame: ocr_frame,
                windows: windows.map(|w| w.to_vec()),
                excluded_rects,
                force_full: merged_force,
            }) {
                if let Some(ref pool) = self.frame_pool {
                    pool.release(old_job.frame);
                }
            }
            self.last_ocr_push = Instant::now();
            self.pending_dirty_rescan = false;
            self.pending_force_rescan = false;
            self.needs_retry_scan.store(false, Ordering::Release);
            cvar.notify_one();
            true
        } else {
            false
        }
    }

    /// Flushes a deferred dirty rescan (or a fail-closed retry / forced rescan) once the OCR
    /// worker is free (handles static/damage-driven streams with no new submissions without
    /// spin-retrying an already-failed frame during its buffer_delay window).
    fn maybe_flush_pending_ocr(&mut self) {
        if self.force_rescan.swap(false, Ordering::AcqRel) {
            self.pending_force_rescan = true;
        }
        let force_full = self.pending_force_rescan;
        if !force_full && self.ocr_busy.load(Ordering::Acquire) {
            return;
        }
        let needs_retry = self.needs_retry_scan.load(Ordering::Acquire);
        if !self.pending_dirty_rescan && !needs_retry && !force_full {
            return;
        }
        let pace = self.config.ocr_min_interval;
        if !needs_retry && !force_full && self.last_ocr_push.elapsed() < pace {
            return;
        }
        let last_scanned_seq = self
            .detection_state
            .lock()
            .map(|st| st.last_scanned_seq)
            .unwrap_or(0);
        // Only push a frame newer than `last_scanned_seq` (unless forced rescan) so we never
        // spin-retry the exact same failed frame inside its buffer_delay window.
        let Some(back) = self
            .ring_buffer
            .back()
            .filter(|slot| force_full || slot.seq > last_scanned_seq)
        else {
            return;
        };
        let cloned = match self.frame_pool {
            Some(ref pool) => pool
                .clone_frame_pooled(&back.frame)
                .unwrap_or_else(|_| back.frame.clone_frame()),
            None => back.frame.clone_frame(),
        };
        let back_scroll_y = back.scroll_y;
        let back_windows = back.windows.clone();
        let back_excluded = back.excluded_rects.clone();
        let back_seq = back.seq;
        let back_epoch = back.scene_epoch;

        let (job_seq, job_epoch) = if force_full {
            let rescan_seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);
            self.scene_epoch = self.scene_epoch.saturating_add(1);
            (rescan_seq, self.scene_epoch)
        } else {
            (back_seq, back_epoch)
        };

        let mut job = OcrPendingJob {
            seq: job_seq,
            scene_epoch: job_epoch,
            scroll_y: back_scroll_y,
            frame: cloned,
            windows: back_windows,
            excluded_rects: back_excluded.clone(),
            force_full,
        };

        let (lock, cvar) = &*self.ocr_mailbox;
        if let Ok(mut guard) = lock.lock() {
            if let Some(old_job) = guard.pending.take() {
                job.force_full |= old_job.force_full;
                if let Some(ref pool) = self.frame_pool {
                    pool.release(old_job.frame);
                }
            }
            guard.pending = Some(job);
            self.last_ocr_push = Instant::now();
            self.pending_dirty_rescan = false;
            self.pending_force_rescan = false;
            self.needs_retry_scan.store(false, Ordering::Release);
            if force_full {
                self.latest_sync_seq = self.latest_sync_seq.max(job_seq);
                let len = self.ring_buffer.len();
                let mut identical_to_back = true;
                for idx in (0..len).rev() {
                    if let Some(slot) = self.ring_buffer.get_mut(idx) {
                        slot.scene_epoch = job_epoch;
                        slot.required_seq = slot.required_seq.max(job_seq);
                        if identical_to_back && slot.excluded_rects == back_excluded {
                            slot.seq = job_seq;
                            if slot.dirty_tiles > 0 {
                                identical_to_back = false;
                            }
                        } else {
                            identical_to_back = false;
                        }
                    }
                }
            } else if needs_retry {
                self.latest_sync_seq = self.latest_sync_seq.max(job_seq);
                if let Some(back_mut) = self.ring_buffer.back_mut() {
                    back_mut.required_seq = back_mut.required_seq.max(job_seq);
                }
            }
            cvar.notify_one();
        } else if let Some(ref pool) = self.frame_pool {
            pool.release(job.frame);
        }
    }

    /// Submits a captured frame at full 30–60 FPS into the bounded ring buffer and updates
    /// the 1-slot OCR keyframe mailbox whenever pixels changed.
    pub fn submit_frame(
        &mut self,
        frame: Frame,
        windows: Vec<VisibleWindow>,
    ) -> Result<(), CoreError> {
        self.submit_frame_inner(frame, Some(windows))
    }

    /// Submits a captured frame with an optional window list (`None` indicates window enumeration
    /// failed or is stale, enabling fail-closed window protection).
    pub fn submit_frame_checked(
        &mut self,
        frame: Frame,
        windows: Option<&[VisibleWindow]>,
    ) -> Result<(), CoreError> {
        self.submit_frame_inner(frame, windows.map(|w| w.to_vec()))
    }

    fn submit_frame_inner(
        &mut self,
        frame: Frame,
        windows: Option<Vec<VisibleWindow>>,
    ) -> Result<(), CoreError> {
        // Panic suppression: immediately drop/recycle incoming frame, drain the ring buffer &
        // pending OCR job, and reset ingress_diff so resuming after Panic forces a fresh
        // Zero-Flash full scan.
        if self.panic_controller.is_active() {
            let dims = (frame.width(), frame.height(), frame.frame_id());
            if let Some(ref pool) = self.frame_pool {
                pool.release(frame);
            }
            self.reset_for_panic();
            self.last_frame_dims = Some(dims);
            return Ok(());
        }

        let now = Instant::now();
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.submitted_seq.store(seq, Ordering::Relaxed);

        if self.force_rescan.swap(false, Ordering::AcqRel) {
            self.pending_force_rescan = true;
        }
        let force_rescan_active = self.pending_force_rescan;

        // Snapshot direct blackout boxes and excluded_rects ONCE for this frame so the OCR
        // worker and `poll_output` share the exact same snapshot (zero intra-frame race).
        let fw = frame.width();
        let fh = frame.height();
        let direct_boxes = self.compute_direct_boxes(windows.as_deref(), fw, fh);
        let excluded_rects: Vec<Rect> = direct_boxes.iter().map(|b| b.rect).collect();

        // Whenever any previously excluded region is no longer fully covered by current
        // `excluded_rects`, invalidate those tiles BEFORE diffing so newly uncovered static
        // pixels ALWAYS trigger `had_dirty_change = true` + a synchronous Zero-Flash scan.
        let uncovered: Vec<Rect> = self
            .prev_excluded_rects
            .iter()
            .copied()
            .filter(|prev| !rect_fully_covered_by(prev, &excluded_rects))
            .collect();
        if !uncovered.is_empty() {
            self.ingress_diff.invalidate_rects(&uncovered);
        }
        self.prev_excluded_rects = excluded_rects.clone();

        let (dirty_tiles, total_tiles, dirty_mask) = self.ingress_diff.diff_mask_only(&frame);
        let (diff_cols, diff_rows) = self.ingress_diff.grid_dims();
        let is_first = seq == 1;
        let is_full_scan = force_rescan_active || (total_tiles > 0 && dirty_tiles == total_tiles);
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

        // Advance scene epoch on frame 1, abrupt scene cuts, non-scroll dirty barriers, and forced
        // rescans so frames can never borrow OCR boxes across scene cuts or stale rule sets.
        if is_first || is_abrupt_scene_cut || had_dirty_change || force_rescan_active {
            self.scene_epoch = self.scene_epoch.saturating_add(1);
        }
        let slot_scene_epoch = self.scene_epoch;

        // Push latest dirty frame into the 1-slot OCR mailbox (overwrites unstarted older keyframe
        // so OCR NEVER builds up a multi-second FIFO backlog!).
        // Frame 1, abrupt >75% scene cuts, forced rescans, and the first dirty frame after an idle
        // screen push immediately; during continuous motion we pace pushes to `ocr_min_interval`
        // while latching `pending_dirty_rescan` so skipped dirty frames are ALWAYS scanned once
        // OCR is free.
        let pace = self.config.ocr_min_interval;
        let first_change_after_idle = dirty_tiles > 0 && self.was_idle_last_frame;
        self.was_idle_last_frame = dirty_tiles == 0;

        let ocr_busy = self.ocr_busy.load(Ordering::Acquire);
        let needs_retry = self.needs_retry_scan.load(Ordering::Acquire);
        let pace_ready = self.last_ocr_push.elapsed() >= pace;

        let should_push_ocr = is_first
            || is_abrupt_scene_cut
            || force_rescan_active
            || !uncovered.is_empty()
            || first_change_after_idle
            || (!ocr_busy && needs_retry)
            || ((dirty_tiles > 0 || self.pending_dirty_rescan) && !ocr_busy && pace_ready);

        if should_push_ocr {
            if !self.push_to_ocr_mailbox(
                seq,
                slot_scene_epoch,
                current_scroll_y,
                &frame,
                windows.as_deref(),
                excluded_rects.clone(),
                force_rescan_active,
            ) && dirty_tiles > 0
            {
                self.pending_dirty_rescan = true;
            }
        } else if dirty_tiles > 0 {
            self.pending_dirty_rescan = true;
        }

        // Latch pipeline-level sync-scan barrier for frame 1, scene cuts, non-scroll dirty
        // changes (e.g., pasting a secret or clicking "Reveal API Key"), forced rescans, and
        // fail-closed retries so ring-buffer eviction can NEVER bypass the Zero-Flash gate.
        let requires_sync_scan = is_first
            || is_abrupt_scene_cut
            || had_dirty_change
            || needs_retry
            || force_rescan_active;
        if requires_sync_scan {
            self.latest_sync_seq = self.latest_sync_seq.max(seq);
        }
        let slot_required_seq = self.latest_sync_seq;

        let slot = RingSlot {
            seq,
            scene_epoch: slot_scene_epoch,
            frame,
            windows,
            direct_boxes,
            excluded_rects,
            submitted_at: now,
            release_at: now + self.buffer_delay,
            required_seq: slot_required_seq,
            had_dirty_change,
            is_full_scan,
            dirty_tiles,
            total_tiles,
            dirty_mask,
            diff_cols,
            diff_rows,
            scroll_dy,
            scroll_y: current_scroll_y,
        };

        while self.ring_buffer.len() >= self.ring_capacity {
            // Keep ring strictly bounded (evicted frame zeroizes and recycles into pool) while
            // preserving its sync-scan barrier in `min_scanned_seq_required`.
            if let Some(evicted) = self.ring_buffer.pop_front() {
                self.min_scanned_seq_required =
                    self.min_scanned_seq_required.max(evicted.required_seq);
                self.last_safe_contiguous = false;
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
        // Instant panic override (< 1 ms): drain any buffered frames and reset trackers so
        // resuming after Panic guarantees a fresh Zero-Flash full scan.
        if self.panic_controller.is_active() {
            self.reset_for_panic();
            let dims = self.last_frame_dims.or_else(|| {
                self.last_emitted_safe
                    .as_ref()
                    .map(|safe| (safe.width(), safe.height(), safe.frame_id()))
            });
            if let Some((w, h, id)) = dims {
                let out = self.immediate_panic_output(w, h, id);
                self.audit_counters.record_frame(&out.boxes, false);
                return Some(out);
            }
            return None;
        }

        // Flush any deferred dirty rescan, forced rescan, or fail-closed retry scan once OCR is idle.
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
                .map(|k| (k.seq, k.scroll_y, Arc::clone(&k.boxes)));
            let epoch_le = st
                .scanned_history
                .iter()
                .rev()
                .find(|k| {
                    k.seq <= front_seq
                        && k.seq >= required_seq
                        && k.scene_epoch == front_scene_epoch
                })
                .map(|k| (k.seq, k.scroll_y, Arc::clone(&k.boxes)));
            (
                st.has_scanned_any,
                st.last_scanned_seq,
                st.latest_scene_epoch,
                exact,
                epoch_le,
                Arc::clone(&st.boxes),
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
        let worker_unavailable = self.worker_handle.is_none();

        // Zero-Flash Gate: NEVER release frames before OCR finishes scanning at least
        // `required_seq` (survives ring-buffer eviction), unless OCR already exceeded its budget
        // or the OCR worker failed to spawn.
        if !has_scanned || last_scanned_seq < required_seq || worker_unavailable {
            if worker_unavailable || in_flight_exceeded || front_wait_exceeded {
                let slot = self.ring_buffer.pop_front()?;
                let frame_id = slot.frame.frame_id();
                let fw = slot.frame.width();
                let fh = slot.frame.height();
                let dirty_tiles = slot.dirty_tiles;
                let total_tiles = slot.total_tiles;
                if let Some(ref pool) = self.frame_pool {
                    pool.release(slot.frame);
                }
                self.last_safe_contiguous = false;
                self.last_frame_dims = Some((fw, fh, frame_id));
                let elapsed_ms = in_flight_started_at
                    .map(|s| now.saturating_duration_since(s).as_secs_f32() * 1000.0)
                    .unwrap_or(detect_ms);
                let shield = self.build_fail_closed_frame(fw, fh, frame_id);
                let render_epoch = self.bump_special_render_epoch(true, false, None, fw, fh);
                self.audit_counters.record_frame(&[], true);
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
                        render_epoch,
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
            self.last_safe_contiguous = false;
            self.last_frame_dims = Some((fw, fh, frame_id));
            let shield = self.build_fail_closed_frame(fw, fh, frame_id);
            let render_epoch = self.bump_special_render_epoch(true, false, None, fw, fh);
            self.audit_counters.record_frame(&[], true);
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
                    render_epoch,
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

        // 1 & 2. Instant < 1 ms sensitive-app, notification, and pinned-zone blackouts:
        //    Start from the exact snapshot taken in `submit_frame_inner` (so regions excluded
        //    from OCR for this frame are ALWAYS masked on emit — zero intra-frame race), and
        //    union any newly-added live masks so newly enabled shields take effect immediately.
        let mut direct_boxes = slot.direct_boxes;
        for live in self.compute_direct_boxes(slot.windows.as_deref(), fw, fh) {
            if !direct_boxes
                .iter()
                .any(|b| b.rect == live.rect && b.category == live.category)
            {
                direct_boxes.push(live);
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
        let mut sticky_input = Vec::new();
        if ocr_delta_y != 0 {
            let slot_mask = &slot.dirty_mask;
            let acc_mask = &self.emitted_scroll_dirty_mask;
            let cols = slot.diff_cols;
            let rows = slot.diff_rows;
            let tracked = shift_boxes_vertically_if(&ocr_boxes, ocr_delta_y, fw, fh, |rect| {
                rect_touches_dirty_mask(rect, slot_mask, cols, rows)
                    || rect_touches_dirty_mask(rect, acc_mask, cols, rows)
            });
            for b in tracked {
                if matches!(
                    b.source,
                    DetectionSource::PatternOcr | DetectionSource::VisionPii
                ) {
                    sticky_input.push(b);
                } else {
                    direct_boxes.push(b);
                }
            }
        } else {
            for b in ocr_boxes.iter() {
                if matches!(
                    b.source,
                    DetectionSource::PatternOcr | DetectionSource::VisionPii
                ) {
                    sticky_input.push(b.clone());
                } else {
                    direct_boxes.push(b.clone());
                }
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

        // 5. Render irreversible solid masks in place (< 0.5 ms) using live-mutable mask style.
        let active_mask_style = self
            .mask_style
            .read()
            .ok()
            .map(|g| g.clone())
            .unwrap_or_else(|| self.config.mask_style.clone());
        RedactionRenderer::render_redactions(&mut slot.frame, &final_boxes, &active_mask_style);
        self.last_frame_dims = Some((fw, fh, frame_id));

        // Always keep `last_emitted_safe` warm for instant Freeze Screen hotkey transitions,
        // skipping the 8-33 MB memcpy whenever a contiguous static frame has identical boxes & style.
        let same_static_safe = self.last_safe_contiguous
            && slot.dirty_tiles == 0
            && self
                .last_emitted_safe
                .as_ref()
                .is_some_and(|prev| prev.width() == fw && prev.height() == fh)
            && self.last_safe_boxes == final_boxes
            && self.last_safe_style.as_ref() == Some(&active_mask_style);

        if same_static_safe {
            if let Some(ref mut prev) = self.last_emitted_safe {
                prev.reset_metadata(frame_id, now);
            }
        } else {
            self.render_epoch = self.render_epoch.wrapping_add(1).max(1);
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
            self.last_safe_boxes = final_boxes.clone();
            self.last_safe_style = Some(active_mask_style);
        }
        self.last_emitted_special = None;
        self.last_safe_contiguous = true;

        self.audit_counters.record_frame(&final_boxes, false);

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
                render_epoch: self.render_epoch,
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

    /// Returns a handle to the runtime-mutable mask style.
    pub fn mask_style_handle(&self) -> Arc<RwLock<MaskStyle>> {
        Arc::clone(&self.mask_style)
    }

    /// Returns a handle to the runtime-mutable OS notification mask region.
    pub fn notification_mask_handle(&self) -> Arc<RwLock<Option<Rect>>> {
        Arc::clone(&self.notification_mask)
    }

    /// Returns a handle to the atomic full-frame rescan trigger.
    pub fn force_rescan_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.force_rescan)
    }

    /// Returns a handle to the runtime-mutable strict fail-closed window enumeration flag.
    pub fn strict_window_fail_closed_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.strict_window_fail_closed)
    }

    /// Returns a handle to the lock-free session redaction audit counters.
    pub fn audit_counters(&self) -> Arc<SessionAuditCounters> {
        Arc::clone(&self.audit_counters)
    }

    fn clone_pooled(&self, src: &Frame, frame_id: u64) -> Frame {
        let mut out = match self.frame_pool {
            Some(ref pool) => pool
                .clone_frame_pooled(src)
                .unwrap_or_else(|_| src.clone_frame()),
            None => src.clone_frame(),
        };
        out.reset_metadata(frame_id, Instant::now());
        out
    }

    fn acquire_shield_frame(&mut self, fw: u32, fh: u32, frame_id: u64, is_panic: bool) -> Frame {
        let w = fw.max(1);
        let h = fh.max(1);
        let needs_rebuild = match self.cached_shield {
            Some((cw, ch, cp, _)) => cw != w || ch != h || cp != is_panic,
            None => true,
        };
        if needs_rebuild {
            let (headline, subtitle) = if is_panic {
                ("DOBLUR PANIC SHIELD ACTIVE", "STREAM BLACKED OUT BY HOTKEY")
            } else {
                ("DOBLUR PRIVACY SHIELD ACTIVE", "RE-SYNCING...")
            };
            let rendered = RedactionEngine::make_shield_frame(w, h, frame_id, headline, subtitle);
            self.cached_shield = Some((w, h, is_panic, rendered));
        }
        if let Some((_, _, _, ref cached)) = self.cached_shield {
            self.clone_pooled(cached, frame_id)
        } else {
            RedactionEngine::make_shield_frame(
                w,
                h,
                frame_id,
                "DOBLUR PRIVACY SHIELD ACTIVE",
                "RE-SYNCING...",
            )
        }
    }

    fn build_fail_closed_frame(&mut self, fw: u32, fh: u32, frame_id: u64) -> Frame {
        if self.config.fail_closed_prefer_last_safe {
            if let Some(ref safe) = self.last_emitted_safe {
                if safe.width() == fw && safe.height() == fh {
                    return self.clone_pooled(safe, frame_id);
                }
            }
        }
        self.acquire_shield_frame(fw, fh, frame_id, false)
    }

    fn immediate_panic_output(&mut self, fw: u32, fh: u32, frame_id: u64) -> OutputFrame {
        let mode = self.panic_controller.mode();
        let frame = if mode == PanicMode::FreezeSafeFrame {
            if let Some(ref safe) = self.last_emitted_safe {
                if safe.width() == fw && safe.height() == fh {
                    self.clone_pooled(safe, frame_id)
                } else {
                    self.acquire_shield_frame(fw, fh, frame_id, true)
                }
            } else {
                self.acquire_shield_frame(fw, fh, frame_id, true)
            }
        } else {
            self.acquire_shield_frame(fw, fh, frame_id, true)
        };
        let render_epoch = self.bump_special_render_epoch(false, true, Some(mode), fw, fh);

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
                render_epoch,
            },
            boxes: Vec::new(),
        }
    }
}

/// Returns `true` if `target` is completely enclosed by at least one rectangle in `covers`.
#[inline]
fn rect_fully_covered_by(target: &Rect, covers: &[Rect]) -> bool {
    if target.is_empty() {
        return true;
    }
    covers.iter().any(|c| {
        !c.is_empty()
            && c.x <= target.x
            && c.y <= target.y
            && c.right() >= target.right()
            && c.bottom() >= target.bottom()
    })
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
