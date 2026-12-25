#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! 500-frame adversarial pipeline soak & fuzz test for `ZeroFlashPipeline`.
//!
//! Uses a deterministic seeded PRNG (zero external crates) to hammer `ZeroFlashPipeline` with:
//! 1. Static safe frames (no secrets)
//! 2. Partial dirty paste of a secret (< 15% screen change)
//! 3. Abrupt 100% scene cut to a secret screen
//! 4. Quick Alt+Tab flash (secret frame immediately followed by clean frame 1 frame later)
//! 5. Smooth vertical scrolling (including split-pane stationary secret + scrolling pane)
//! 6. Random detector timeout spikes (`sleep > detect_timeout`), detector `Err`, and `panic!`
//! 7. Random `PanicController` toggles (`Blackout` and `FreezeSafeFrame`)
//!
//! Hard security invariant verified on EVERY SINGLE emitted `OutputFrame`:
//! - If `!output.metadata.fail_closed && !output.metadata.panic_active`, ZERO raw secret marker
//!   pixels may survive unmasked anywhere in `output.frame`.
//! - Even on `fail_closed` / `panic_active` outputs (including `FreezeSafeFrame`), ZERO raw secret
//!   marker pixels may appear.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use doblur_core::{
    CoreError, DetectionCategory, DetectionSource, Frame, FrameDetector, FramePool, MaskStyle,
    OutputFrame, PanicController, PanicMode, PipelineConfig, Rect, RedactionBox, VisibleWindow,
    ZeroFlashPipeline,
};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 320;
const TOTAL_FRAMES: usize = 500;

/// Unique bright sentinel color stamped ONLY into secret regions (never used by backgrounds,
/// code-line texture, solid redaction masks, or privacy shield banners).
const SECRET_MARKER_RGBA: [u8; 4] = [255, 0, 255, 255];

/// Deterministic xorshift64* PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn range_u32(&mut self, lo: u32, hi_exclusive: u32) -> u32 {
        lo + (self.next_u64() % u64::from(hi_exclusive - lo)) as u32
    }

    fn range_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        lo + (self.next_u64() as usize % (hi_exclusive - lo))
    }

    fn chance(&mut self, pct: u32) -> bool {
        (self.next_u64() % 100) < u64::from(pct)
    }
}

#[derive(Debug, Clone, Copy)]
enum FaultKind {
    Timeout(Duration),
    Error,
    Panic,
}

/// Pixel-inspecting adversarial detector that scans ONLY `dirty_regions` for `SECRET_MARKER_RGBA`
/// clusters and injects scheduled timeouts, errors, and panics.
struct AdversarialMarkerDetector {
    faults: Arc<Mutex<HashMap<u64, FaultKind>>>,
    detect_calls: Arc<AtomicU64>,
    timeout_injections: Arc<AtomicU64>,
    error_injections: Arc<AtomicU64>,
    panic_injections: Arc<AtomicU64>,
}

impl FrameDetector for AdversarialMarkerDetector {
    fn detect(
        &self,
        frame: &Frame,
        dirty_regions: &[Rect],
        _windows: &[VisibleWindow],
    ) -> Result<Vec<RedactionBox>, CoreError> {
        self.detect_calls.fetch_add(1, Ordering::Relaxed);
        let fid = frame.frame_id();

        let fault = self.faults.lock().ok().and_then(|mut map| map.remove(&fid));

        if let Some(kind) = fault {
            match kind {
                FaultKind::Timeout(dur) => {
                    self.timeout_injections.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(dur);
                    // Still return valid boxes after sleeping so timeout detection is tested honestly.
                }
                FaultKind::Error => {
                    self.error_injections.fetch_add(1, Ordering::Relaxed);
                    return Err(CoreError::DetectorFailed {
                        message: format!("adversarial injected error on frame {fid}"),
                    });
                }
                FaultKind::Panic => {
                    self.panic_injections.fetch_add(1, Ordering::Relaxed);
                    panic!("adversarial injected panic on frame {fid}");
                }
            }
        }

        let boxes = find_secret_marker_boxes(frame, dirty_regions);
        Ok(boxes)
    }

    fn name(&self) -> &str {
        "adversarial-marker-detector"
    }
}

/// Scans `dirty_regions` in `frame` for `SECRET_MARKER_RGBA` pixels and clusters adjacent runs
/// into tight `RedactionBox`es (preserving separate split-pane regions cleanly).
fn find_secret_marker_boxes(frame: &Frame, dirty_regions: &[Rect]) -> Vec<RedactionBox> {
    let fw = frame.width();
    let fh = frame.height();
    let stride = frame.stride();
    let data = frame.as_slice();

    let mut rects: Vec<Rect> = Vec::new();

    for region in dirty_regions {
        let Some(clamped) = region.clamp_to(fw, fh) else {
            continue;
        };
        let x0 = clamped.x as u32;
        let y0 = clamped.y as u32;
        let x1 = clamped.right() as u32;
        let y1 = clamped.bottom() as u32;

        for y in y0..y1 {
            let row = (y as usize) * stride;
            let mut x = x0;
            while x < x1 {
                let idx = row + (x as usize) * 4;
                if data[idx..idx + 4] == SECRET_MARKER_RGBA {
                    let run_start = x;
                    while x < x1 {
                        let i2 = row + (x as usize) * 4;
                        if data[i2..i2 + 4] != SECRET_MARKER_RGBA {
                            break;
                        }
                        x += 1;
                    }
                    let run_rect = Rect::new(run_start as i32, y as i32, x - run_start, 1);
                    let mut merged = false;
                    for existing in &mut rects {
                        if existing.intersects_with_gap(&run_rect, 4) {
                            *existing = existing.union(&run_rect);
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        rects.push(run_rect);
                    }
                } else {
                    x += 1;
                }
            }
        }
    }

    // Final transitive merge pass for boxes touching within 4 px.
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < rects.len() {
            let mut j = i + 1;
            while j < rects.len() {
                if rects[i].intersects_with_gap(&rects[j], 4) {
                    let other = rects.swap_remove(j);
                    rects[i] = rects[i].union(&other);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }

    rects
        .into_iter()
        .map(|r| {
            RedactionBox::new(
                r,
                DetectionCategory::ApiKey,
                0.99,
                DetectionSource::PatternOcr,
            )
        })
        .collect()
}

/// Fills the entire frame with a solid color (never `SECRET_MARKER_RGBA`).
fn fill_background(frame: &mut Frame, rgba: [u8; 4]) {
    assert_ne!(rgba, SECRET_MARKER_RGBA);
    let data = frame.as_mut_slice();
    for px in data.as_chunks_mut::<4>().0 {
        *px = rgba;
    }
}

/// Stamps a bright secret marker rectangle into `frame`.
fn stamp_secret_marker(frame: &mut Frame, rect: Rect) {
    let Some(r) = rect.clamp_to(frame.width(), frame.height()) else {
        return;
    };
    let stride = frame.stride();
    let data = frame.as_mut_slice();
    for y in (r.y as usize)..(r.bottom() as usize) {
        let row = y * stride;
        for x in (r.x as usize)..(r.right() as usize) {
            let idx = row + x * 4;
            data[idx..idx + 4].copy_from_slice(&SECRET_MARKER_RGBA);
        }
    }
}

/// Builds a split-pane frame:
/// - Left pane (`x = 0..128`): stationary dark sidebar with a stationary secret marker at
///   `left_secret_rect`.
/// - Right pane (`x = 128..512`): rich vertically textured scrolling code lines shifted by
///   `right_scroll_offset`, plus a scrolling secret marker at `y = base_right_y + right_scroll_offset`.
fn render_split_pane_scroll_frame(
    frame: &mut Frame,
    left_secret: Rect,
    right_secret_base_y: i32,
    right_scroll_offset: i32,
) {
    fill_background(frame, [22, 26, 36, 255]);

    // Left pane subtle divider + stationary secret marker.
    for y in 0..frame.height() {
        frame.set_pixel(127, y, [55, 65, 85, 255]);
    }
    stamp_secret_marker(frame, left_secret);

    // Right pane richly textured code lines (ensures ScrollTracker locks onto exact `dy`).
    for line_idx in -10..34i32 {
        let y = line_idx * 18 + right_scroll_offset;
        if !(0..(frame.height() as i32 - 8)).contains(&y) {
            continue;
        }
        let seed = line_idx.wrapping_mul(37).unsigned_abs();
        let r = (70 + (seed % 140)) as u8;
        let g = (90 + ((seed * 3) % 130)) as u8;
        let b = (110 + ((seed * 7) % 120)) as u8;
        let line_len = 150 + ((seed * 11) % 190);
        for dy in 0..6u32 {
            for x in 140..(140 + line_len).min(frame.width() - 12) {
                if ((x as i32 + line_idx * 7).rem_euclid(11)) < 7 {
                    frame.set_pixel(x, (y as u32) + dy, [r, g, b, 255]);
                }
            }
        }
    }

    // Scrolling secret marker inside right pane.
    let scrolled_y = right_secret_base_y + right_scroll_offset;
    let right_secret = Rect::new(208, scrolled_y, 76, 18);
    stamp_secret_marker(frame, right_secret);
}

/// Counts any unmasked `SECRET_MARKER_RGBA` pixels remaining in `frame`.
fn count_leaked_secret_pixels(frame: &Frame) -> usize {
    frame
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| **px == SECRET_MARKER_RGBA)
        .count()
}

#[derive(Default, Debug)]
struct SoakStats {
    submitted: usize,
    emitted: usize,
    emitted_normal_clean: usize,
    emitted_normal_redacted: usize,
    emitted_fail_closed: usize,
    emitted_panic: usize,
    leaked_frames: usize,
    leaked_pixels_total: usize,
    static_safe_frames: usize,
    partial_paste_frames: usize,
    scene_cut_secret_frames: usize,
    alt_tab_flashes: usize,
    scroll_frames: usize,
    panic_toggles: usize,
    min_pool_avail: usize,
    max_pool_avail: usize,
}

#[test]
fn stress_soak_500_frames_zero_secret_leaks_and_bounded_pool() {
    let mut rng = Rng::new(0xD0B1_005E_50A4_2026);
    let pool_cap = 24usize;
    let pool = FramePool::new(pool_cap, WIDTH, HEIGHT).unwrap();

    let faults: Arc<Mutex<HashMap<u64, FaultKind>>> = Arc::new(Mutex::new(HashMap::new()));
    let detect_calls = Arc::new(AtomicU64::new(0));
    let timeout_injections = Arc::new(AtomicU64::new(0));
    let error_injections = Arc::new(AtomicU64::new(0));
    let panic_injections = Arc::new(AtomicU64::new(0));

    let detector = Arc::new(AdversarialMarkerDetector {
        faults: Arc::clone(&faults),
        detect_calls: Arc::clone(&detect_calls),
        timeout_injections: Arc::clone(&timeout_injections),
        error_injections: Arc::clone(&error_injections),
        panic_injections: Arc::clone(&panic_injections),
    });

    let detect_timeout = Duration::from_millis(25);
    let config = PipelineConfig {
        buffer_delay: Duration::from_millis(8),
        detect_timeout,
        ring_capacity: 12,
        mask_style: MaskStyle::Solid {
            color: [18, 20, 28, 255],
            corner_radius: 4,
        },
        pad_x: 10,
        pad_y: 6,
        sticky_ttl: Duration::from_millis(60),
        scroll_tracking: true,
        fail_closed_prefer_last_safe: true,
        ocr_min_interval: Duration::from_millis(20),
        ..PipelineConfig::default()
    };

    let panic_ctrl = PanicController::new(PanicMode::Blackout);
    let mut pipeline = ZeroFlashPipeline::start_with_pool(
        detector,
        config,
        panic_ctrl.clone(),
        Some(pool.clone()),
    );

    let mut stats = SoakStats {
        min_pool_avail: pool.available(),
        max_pool_avail: pool.available(),
        ..SoakStats::default()
    };

    // Keep track of current base background for static & partial-paste scenarios.
    let mut current_bg = [30u8, 34, 46, 255];
    let mut frame_id = 0u64;
    let mut frame_scenarios: HashMap<u64, &'static str> = HashMap::new();

    let inspect_output = |out: OutputFrame,
                          stats: &mut SoakStats,
                          pool: &FramePool,
                          frame_scenarios: &HashMap<u64, &'static str>| {
        stats.emitted += 1;
        let leaked = count_leaked_secret_pixels(&out.frame);

        if out.metadata.panic_active {
            stats.emitted_panic += 1;
        } else if out.metadata.fail_closed {
            stats.emitted_fail_closed += 1;
        } else if out.metadata.redaction_count > 0 {
            stats.emitted_normal_redacted += 1;
        } else {
            stats.emitted_normal_clean += 1;
        }

        if leaked > 0 {
            stats.leaked_frames += 1;
            stats.leaked_pixels_total += leaked;
        }

        // HARD SECURITY INVARIANT: ZERO raw secret marker pixels may leak unmasked!
        if leaked > 0 {
            let fid = out.metadata.frame_id;
            let scenario = frame_scenarios.get(&fid).copied().unwrap_or("unknown");
            let prev_scenario = frame_scenarios
                .get(&fid.saturating_sub(1))
                .copied()
                .unwrap_or("none");
            let next_scenario = frame_scenarios.get(&(fid + 1)).copied().unwrap_or("none");
            eprintln!(
                "LEAK DIAGNOSTIC: frame_id={fid} (prev={prev_scenario}, curr={scenario}, next={next_scenario}) \
                 leaked_px={leaked} fail_closed={} panic_active={} dirty_tiles={}/{} boxes={:?}",
                out.metadata.fail_closed,
                out.metadata.panic_active,
                out.metadata.dirty_tiles,
                out.metadata.total_tiles,
                out.boxes
            );
        }
        if !out.metadata.fail_closed && !out.metadata.panic_active {
            assert_eq!(
                leaked, 0,
                "SECURITY VIOLATION: {leaked} raw secret marker pixels leaked unmasked on frame_id={} (boxes={:?})",
                out.metadata.frame_id, out.boxes
            );
        } else {
            assert_eq!(
                leaked, 0,
                "SECURITY VIOLATION: {leaked} raw secret marker pixels leaked on fail_closed/panic frame_id={} (fail_closed={}, panic_active={})",
                out.metadata.frame_id, out.metadata.fail_closed, out.metadata.panic_active
            );
        }

        pool.release(out.frame);
        let avail = pool.available();
        stats.min_pool_avail = stats.min_pool_avail.min(avail);
        stats.max_pool_avail = stats.max_pool_avail.max(avail);
        assert!(
            avail <= pool_cap,
            "FramePool exceeded capacity: {avail} > {pool_cap}"
        );
    };

    let schedule_random_fault = |fid: u64, rng: &mut Rng| {
        // ~12% total adversarial fault rate across frames: 4% timeout, 4% error, 4% panic.
        let roll = rng.next_u64() % 100;
        let fault = if roll < 4 {
            // Exceeds even the 3x full-scan budget (`25ms * 3 = 75ms`) so fail-closed fires reliably.
            Some(FaultKind::Timeout(Duration::from_millis(95)))
        } else if roll < 8 {
            Some(FaultKind::Error)
        } else if roll < 12 {
            Some(FaultKind::Panic)
        } else {
            None
        };
        if let Some(f) = fault {
            faults.lock().unwrap().insert(fid, f);
        }
    };

    let soak_start = Instant::now();

    while stats.submitted < TOTAL_FRAMES {
        // Scenario 7: Random PanicController toggles (Blackout & FreezeSafeFrame).
        if rng.chance(7) {
            let mode = if rng.chance(50) {
                PanicMode::Blackout
            } else {
                PanicMode::FreezeSafeFrame
            };
            panic_ctrl.set_mode(mode);
            panic_ctrl.toggle();
            stats.panic_toggles += 1;
        } else if panic_ctrl.is_active() && rng.chance(45) {
            panic_ctrl.set_active(false);
        }

        let remaining = TOTAL_FRAMES - stats.submitted;
        let scenario = rng.range_usize(0, 5);

        match scenario {
            // 1. Static safe frame (no secrets)
            0 => {
                frame_id += 1;
                frame_scenarios.insert(frame_id, "static_safe");
                let mut f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                fill_background(&mut f, current_bg);
                schedule_random_fault(frame_id, &mut rng);
                pipeline.submit_frame(f, Vec::new()).unwrap();
                stats.submitted += 1;
                stats.static_safe_frames += 1;
            }

            // 2. Partial dirty paste of a secret (< 15% screen change)
            1 => {
                frame_id += 1;
                frame_scenarios.insert(frame_id, "partial_paste_secret");
                let mut f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                fill_background(&mut f, current_bg);
                let sx = rng.range_u32(20, WIDTH - 96) as i32;
                let sy = rng.range_u32(20, HEIGHT - 40) as i32;
                stamp_secret_marker(&mut f, Rect::new(sx, sy, 64, 18));
                schedule_random_fault(frame_id, &mut rng);
                pipeline.submit_frame(f, Vec::new()).unwrap();
                stats.submitted += 1;
                stats.partial_paste_frames += 1;
            }

            // 3. Abrupt 100% scene cut to a secret screen
            2 => {
                frame_id += 1;
                frame_scenarios.insert(frame_id, "scene_cut_secret");
                current_bg = [
                    rng.range_u32(15, 90) as u8,
                    rng.range_u32(20, 100) as u8,
                    rng.range_u32(25, 110) as u8,
                    255,
                ];
                let mut f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                fill_background(&mut f, current_bg);
                let sx1 = rng.range_u32(24, 180) as i32;
                let sy1 = rng.range_u32(24, 120) as i32;
                let sx2 = rng.range_u32(240, WIDTH - 96) as i32;
                let sy2 = rng.range_u32(160, HEIGHT - 40) as i32;
                stamp_secret_marker(&mut f, Rect::new(sx1, sy1, 72, 18));
                stamp_secret_marker(&mut f, Rect::new(sx2, sy2, 68, 18));
                schedule_random_fault(frame_id, &mut rng);
                pipeline.submit_frame(f, Vec::new()).unwrap();
                stats.submitted += 1;
                stats.scene_cut_secret_frames += 1;
            }

            // 4. Quick Alt+Tab flash: secret frame immediately followed by clean frame 1 frame later
            3 if remaining >= 2 => {
                // Frame A: abrupt secret screen
                frame_id += 1;
                frame_scenarios.insert(frame_id, "alt_tab_secret");
                let mut secret_f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                fill_background(&mut secret_f, [42, 24, 52, 255]);
                stamp_secret_marker(&mut secret_f, Rect::new(140, 120, 90, 22));
                schedule_random_fault(frame_id, &mut rng);
                pipeline.submit_frame(secret_f, Vec::new()).unwrap();
                stats.submitted += 1;

                // Frame B: immediate clean Alt+Tab back (zero delay -> stresses mailbox overwrite!)
                frame_id += 1;
                frame_scenarios.insert(frame_id, "alt_tab_clean");
                current_bg = [24, 38, 56, 255];
                let mut clean_f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                fill_background(&mut clean_f, current_bg);
                pipeline.submit_frame(clean_f, Vec::new()).unwrap();
                stats.submitted += 1;
                stats.alt_tab_flashes += 1;
            }

            // 5. Smooth vertical scrolling (split-pane stationary secret + scrolling pane!)
            _ if remaining >= 6 => {
                let steps = rng.range_usize(4, 7).min(remaining);
                let left_secret = Rect::new(20, 140, 64, 18);
                let right_base_y = 200i32;
                let step_dy = -10i32;

                // Ensure frame 0 of the split-pane scroll sequence is submitted & scanned cleanly,
                // then smoothly scroll the right pane while keeping the left pane stationary.
                for step in 0..steps {
                    frame_id += 1;
                    frame_scenarios.insert(
                        frame_id,
                        if step == 0 {
                            "split_scroll_start"
                        } else {
                            "split_scroll_step"
                        },
                    );
                    let offset = (step as i32) * step_dy;
                    let mut f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                    render_split_pane_scroll_frame(&mut f, left_secret, right_base_y, offset);
                    if step > 0 {
                        schedule_random_fault(frame_id, &mut rng);
                    }
                    pipeline.submit_frame(f, Vec::new()).unwrap();
                    stats.submitted += 1;
                    stats.scroll_frames += 1;

                    // Small realistic inter-frame pacing + bounded drain of ready frames
                    // (bounded because `poll_output()` emits continuously while panic is active).
                    thread::sleep(Duration::from_millis(3));
                    let drain_cap = pipeline.buffered_count().max(1);
                    for _ in 0..drain_cap {
                        if let Some(out) = pipeline.poll_output() {
                            inspect_output(out, &mut stats, &pool, &frame_scenarios);
                        } else {
                            break;
                        }
                    }
                }
                continue;
            }

            // Fallback near end of 500 frames: static safe frame
            _ => {
                frame_id += 1;
                frame_scenarios.insert(frame_id, "static_safe_tail");
                let mut f = pool.acquire(WIDTH, HEIGHT, frame_id).unwrap();
                fill_background(&mut f, current_bg);
                pipeline.submit_frame(f, Vec::new()).unwrap();
                stats.submitted += 1;
                stats.static_safe_frames += 1;
            }
        }

        // Bounded drain of frames whose buffer_delay & OCR have completed
        // (bounded because `poll_output()` emits continuously while panic is active).
        if rng.chance(60) {
            thread::sleep(Duration::from_millis(2));
        }
        let drain_cap = pipeline.buffered_count().max(1);
        for _ in 0..drain_cap {
            if let Some(out) = pipeline.poll_output() {
                inspect_output(out, &mut stats, &pool, &frame_scenarios);
            } else {
                break;
            }
        }
    }

    // Disengage panic and drain all remaining buffered frames cleanly.
    panic_ctrl.set_active(false);
    let drain_deadline = Instant::now() + Duration::from_secs(3);
    while pipeline.buffered_count() > 0 && Instant::now() < drain_deadline {
        if let Some(out) = pipeline.recv_output_timeout(Duration::from_millis(50)) {
            inspect_output(out, &mut stats, &pool, &frame_scenarios);
        }
    }
    while let Some(out) = pipeline.poll_output() {
        inspect_output(out, &mut stats, &pool, &frame_scenarios);
    }

    // Verify clean, prompt Drop shutdown.
    let drop_start = Instant::now();
    drop(pipeline);
    let drop_elapsed = drop_start.elapsed();
    let total_elapsed = soak_start.elapsed();

    let final_pool_avail = pool.available();

    println!("\n======================================================================");
    println!("DOBLUR-CORE 500-FRAME ADVERSARIAL STRESS SOAK REPORT");
    println!("======================================================================");
    println!(
        "Elapsed time           : {:.2}s",
        total_elapsed.as_secs_f64()
    );
    println!(
        "Drop shutdown time     : {:.2}ms",
        drop_elapsed.as_secs_f64() * 1000.0
    );
    println!("Frames submitted       : {}", stats.submitted);
    println!("Frames emitted         : {}", stats.emitted);
    println!("  - Normal clean       : {}", stats.emitted_normal_clean);
    println!("  - Normal redacted    : {}", stats.emitted_normal_redacted);
    println!("  - Fail-closed shield : {}", stats.emitted_fail_closed);
    println!("  - Panic shield/freeze: {}", stats.emitted_panic);
    println!("Scenario breakdown     :");
    println!("  - Static safe        : {}", stats.static_safe_frames);
    println!("  - Partial paste      : {}", stats.partial_paste_frames);
    println!("  - Abrupt scene cut   : {}", stats.scene_cut_secret_frames);
    println!("  - Alt+Tab flashes    : {}", stats.alt_tab_flashes);
    println!("  - Split-pane scroll  : {}", stats.scroll_frames);
    println!("  - Panic toggles      : {}", stats.panic_toggles);
    println!(
        "Detector invocations   : {} (timeouts={}, errors={}, panics={})",
        detect_calls.load(Ordering::Relaxed),
        timeout_injections.load(Ordering::Relaxed),
        error_injections.load(Ordering::Relaxed),
        panic_injections.load(Ordering::Relaxed)
    );
    println!(
        "FramePool bounded      : min_avail={}, max_avail={}, final_avail={}/{}",
        stats.min_pool_avail, stats.max_pool_avail, final_pool_avail, pool_cap
    );
    println!(
        "SECRET LEAKS           : {} frames, {} pixels",
        stats.leaked_frames, stats.leaked_pixels_total
    );
    println!("======================================================================\n");

    assert_eq!(stats.submitted, TOTAL_FRAMES);
    assert!(
        stats.emitted >= 150,
        "pipeline should emit a healthy stream of verified frames, got {}",
        stats.emitted
    );
    assert_eq!(stats.leaked_frames, 0, "ZERO secret frames may leak");
    assert_eq!(stats.leaked_pixels_total, 0, "ZERO secret pixels may leak");
    assert!(
        stats.emitted_normal_redacted > 0,
        "soak must exercise normal redacted outputs"
    );
    assert!(
        stats.emitted_fail_closed > 0,
        "soak must exercise fail-closed outputs under faults/overwrites"
    );
    assert!(stats.emitted_panic > 0, "soak must exercise panic outputs");
    assert!(
        drop_elapsed < Duration::from_secs(2),
        "ZeroFlashPipeline::drop took too long: {drop_elapsed:?}"
    );
    assert!(
        final_pool_avail <= pool_cap && final_pool_avail >= pool_cap / 2,
        "FramePool must stay bounded and recycle frames on drop (final={final_pool_avail}/{pool_cap})"
    );
}
