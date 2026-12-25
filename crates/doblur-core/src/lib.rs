//! `doblur-core` — 100% platform-agnostic, zero-flash, fail-closed redaction pipeline.
//!
//! Core security invariants:
//! - Frame `N` is never emitted until detection and redaction on Frame `N` have completed.
//! - Detector timeouts, errors, or panics fail closed (never pass raw pixels through).
//! - Default redaction is irreversible solid masking.
//! - Frame buffers are zeroized in RAM on drop and never written to disk or logs.

pub mod box_tracker;
pub mod error;
pub mod pipeline;
pub mod pool;
pub mod renderer;
pub mod scroll_tracker;
pub mod sensitive_app;
pub mod tile_diff;
pub mod types;

pub use box_tracker::{merge_and_pad_boxes, StickyBoxTracker};
pub use error::CoreError;
pub use pipeline::{
    FrameDetector, PanicController, PanicMode, PipelineConfig, RedactionEngine, ZeroFlashPipeline,
};
pub use pool::FramePool;
pub use renderer::RedactionRenderer;
pub use scroll_tracker::{shift_boxes_vertically, shift_boxes_vertically_if, ScrollTracker};
pub use sensitive_app::{SensitiveAppMatcher, DEFAULT_SENSITIVE_APPS};
pub use tile_diff::{rect_touches_dirty_mask, DirtyTileMap, TileDiffEngine, TILE_SIZE};
pub use types::{
    DetectionCategory, DetectionSource, Frame, MaskStyle, OutputFrame, Rect, RedactionBox,
    RedactionMetadata, VisibleWindow,
};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    struct StaticBoxDetector {
        boxes: Vec<RedactionBox>,
        delay: Duration,
        completed: Arc<AtomicBool>,
    }

    impl FrameDetector for StaticBoxDetector {
        fn detect(
            &self,
            _frame: &Frame,
            _dirty_regions: &[Rect],
            _windows: &[VisibleWindow],
        ) -> Result<Vec<RedactionBox>, CoreError> {
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            self.completed.store(true, Ordering::SeqCst);
            Ok(self.boxes.clone())
        }

        fn name(&self) -> &str {
            "static-mock"
        }
    }

    struct FailingDetector;

    impl FrameDetector for FailingDetector {
        fn detect(
            &self,
            _frame: &Frame,
            _dirty_regions: &[Rect],
            _windows: &[VisibleWindow],
        ) -> Result<Vec<RedactionBox>, CoreError> {
            Err(CoreError::DetectorFailed {
                message: "simulated OCR engine crash".to_string(),
            })
        }

        fn name(&self) -> &str {
            "failing-mock"
        }
    }

    struct PanickingDetector;

    impl FrameDetector for PanickingDetector {
        fn detect(
            &self,
            _frame: &Frame,
            _dirty_regions: &[Rect],
            _windows: &[VisibleWindow],
        ) -> Result<Vec<RedactionBox>, CoreError> {
            panic!("simulated unexpected panic inside detector");
        }

        fn name(&self) -> &str {
            "panicking-mock"
        }
    }

    fn make_solid_frame(w: u32, h: u32, rgba: [u8; 4], frame_id: u64) -> Frame {
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            data.extend_from_slice(&rgba);
        }
        Frame::from_rgba(w, h, data, frame_id).unwrap()
    }

    #[test]
    fn zero_flash_never_emits_before_detection_completes_and_buffer_delay_elapses() {
        let completed = Arc::new(AtomicBool::new(false));
        let detector = Arc::new(StaticBoxDetector {
            boxes: vec![RedactionBox::new(
                Rect::new(20, 20, 60, 20),
                DetectionCategory::ApiKey,
                0.99,
                DetectionSource::PatternOcr,
            )],
            delay: Duration::from_millis(60),
            completed: Arc::clone(&completed),
        });

        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(120),
            detect_timeout: Duration::from_millis(250),
            mask_style: MaskStyle::Solid {
                color: [10, 12, 16, 255],
                corner_radius: 0,
            },
            ..PipelineConfig::default()
        };

        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());
        let secret_frame = make_solid_frame(200, 120, [255, 0, 0, 255], 42);
        let submit_time = Instant::now();
        pipeline.submit_frame(secret_frame, Vec::new()).unwrap();

        // Immediately after submit, frame MUST NOT be emitted (zero-flash invariant).
        assert!(pipeline.poll_output().is_none());
        assert!(!completed.load(Ordering::SeqCst));

        // Even at 30 ms (mid-detection), frame MUST NOT be emitted.
        thread::sleep(Duration::from_millis(30));
        assert!(pipeline.poll_output().is_none());

        // Wait for output; verify detection completed AND >= 115ms elapsed AND secret region is masked.
        let output = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("frame should be released once detection + buffer delay complete");

        assert!(completed.load(Ordering::SeqCst));
        assert!(submit_time.elapsed() >= Duration::from_millis(110));
        assert_eq!(output.metadata.frame_id, 42);
        assert!(!output.metadata.fail_closed);
        assert_eq!(output.frame.pixel_at(40, 30), Some([10, 12, 16, 255]));
    }

    #[test]
    fn fail_closed_on_slow_detector_never_leaks_raw_pixels() {
        let completed = Arc::new(AtomicBool::new(false));
        let detector = Arc::new(StaticBoxDetector {
            boxes: Vec::new(),
            delay: Duration::from_millis(80),
            completed,
        });
        let config = PipelineConfig {
            detect_timeout: Duration::from_millis(25),
            ..PipelineConfig::default()
        };

        let mut engine = RedactionEngine::new(detector, config, PanicController::default());
        // Bright red raw frame simulating unredacted secret screen.
        let raw_frame = make_solid_frame(320, 180, [255, 0, 0, 255], 1);
        let out = engine.process_frame(raw_frame, &[]);

        assert!(out.metadata.fail_closed);
        // Verify zero red raw pixels leaked anywhere in the frame.
        for y in 0..180 {
            for x in 0..320 {
                let px = out.frame.pixel_at(x, y).unwrap();
                assert_ne!(px, [255, 0, 0, 255], "raw pixel leaked at ({x},{y})");
            }
        }
    }

    #[test]
    fn fail_closed_on_error_and_panic_never_leaks_raw_pixels() {
        for detector in [
            Arc::new(FailingDetector) as Arc<dyn FrameDetector>,
            Arc::new(PanickingDetector) as Arc<dyn FrameDetector>,
        ] {
            let mut engine = RedactionEngine::new(
                detector,
                PipelineConfig::default(),
                PanicController::default(),
            );
            let raw_frame = make_solid_frame(320, 180, [0, 255, 0, 255], 7);
            let out = engine.process_frame(raw_frame, &[]);
            assert!(out.metadata.fail_closed);
            assert_ne!(out.frame.pixel_at(10, 10), Some([0, 255, 0, 255]));
            assert_ne!(out.frame.pixel_at(160, 90), Some([0, 255, 0, 255]));
        }
    }

    #[test]
    fn instant_sensitive_app_blackout_and_panic_hotkey() {
        let detector = Arc::new(StaticBoxDetector {
            boxes: Vec::new(),
            delay: Duration::ZERO,
            completed: Arc::new(AtomicBool::new(false)),
        });
        let panic_ctrl = PanicController::new(PanicMode::Blackout);
        let config = PipelineConfig {
            mask_style: MaskStyle::Solid {
                color: [5, 5, 5, 255],
                corner_radius: 0,
            },
            ..PipelineConfig::default()
        };

        let mut engine = RedactionEngine::new(detector, config, panic_ctrl.clone());
        let frame = make_solid_frame(400, 300, [200, 200, 200, 255], 1);
        let windows = vec![VisibleWindow {
            title: "Vault — 1Password".to_string(),
            app_name: "1Password".to_string(),
            rect: Rect::new(50, 40, 200, 150),
            is_focused: true,
        }];

        let out = engine.process_frame(frame, &windows);
        assert_eq!(out.metadata.redaction_count, 1);
        assert_eq!(out.frame.pixel_at(100, 100), Some([5, 5, 5, 255]));
        // Outside window remains visible.
        assert_eq!(out.frame.pixel_at(5, 5), Some([200, 200, 200, 255]));

        // Engage panic hotkey (< 1 ms) and verify entire screen blacks out.
        panic_ctrl.set_active(true);
        let frame2 = make_solid_frame(400, 300, [200, 200, 200, 255], 2);
        let out2 = engine.process_frame(frame2, &[]);
        assert!(out2.metadata.panic_active);
        assert_ne!(out2.frame.pixel_at(5, 5), Some([200, 200, 200, 255]));
    }

    #[test]
    fn dirty_tile_diff_skips_unchanged_tiles_and_retains_cached_boxes() {
        let mut diff_engine = TileDiffEngine::new();
        let frame1 = make_solid_frame(256, 128, [30, 30, 30, 255], 1);
        let d1 = diff_engine.diff(&frame1);
        assert_eq!(d1.total_tiles, 8); // 4x2 grid of 64x64 tiles
        assert_eq!(d1.dirty_count, 8); // first frame is all dirty

        let cached_box = RedactionBox::new(
            Rect::new(10, 10, 40, 20),
            DetectionCategory::EnvSecret,
            1.0,
            DetectionSource::PatternOcr,
        );
        diff_engine.update_cached_boxes(std::slice::from_ref(&cached_box));

        // Frame 2: completely identical -> 0 dirty tiles, cached box retained!
        let frame2 = make_solid_frame(256, 128, [30, 30, 30, 255], 2);
        let d2 = diff_engine.diff(&frame2);
        assert_eq!(d2.dirty_count, 0);
        assert!(d2.merged_dirty_regions.is_empty());
        let retained = diff_engine.retained_boxes_for_clean_tiles(&d2);
        assert_eq!(retained.len(), 1);
        assert_eq!(retained[0].rect, cached_box.rect);

        // Frame 3: mutate only bottom-right tile (x=200, y=100) -> 1 dirty tile, top-left box still retained!
        let mut frame3 = make_solid_frame(256, 128, [30, 30, 30, 255], 3);
        frame3.set_pixel(200, 100, [255, 255, 255, 255]);
        let d3 = diff_engine.diff(&frame3);
        assert_eq!(d3.dirty_count, 1);
        let retained3 = diff_engine.retained_boxes_for_clean_tiles(&d3);
        assert_eq!(retained3.len(), 1);
    }

    #[test]
    fn box_merger_applies_safety_padding_and_merges_overlaps() {
        let b1 = RedactionBox::new(
            Rect::new(50, 50, 40, 16),
            DetectionCategory::ApiKey,
            0.9,
            DetectionSource::PatternOcr,
        );
        let b2 = RedactionBox::new(
            Rect::new(85, 52, 40, 16),
            DetectionCategory::ApiKey,
            0.95,
            DetectionSource::PatternOcr,
        );
        let b3 = RedactionBox::new(
            Rect::new(300, 200, 30, 15),
            DetectionCategory::Email,
            0.85,
            DetectionSource::PatternOcr,
        );

        let merged = merge_and_pad_boxes(&[b1, b2, b3], 10, 6, 640, 480);
        assert_eq!(merged.len(), 2);
        // b1 padded: [40..100, 44..72], b2 padded: [75..135, 46..74] -> merged: [40..135, 44..74]
        assert_eq!(merged[0].rect, Rect::new(40, 44, 95, 30));
        // b3 padded: [290..340, 194..221]
        assert_eq!(merged[1].rect, Rect::new(290, 194, 50, 27));
    }

    #[test]
    fn frame_pool_and_memory_hygiene_zeroize_on_release_and_drop() {
        let pool = FramePool::new(2, 64, 64).unwrap();
        assert_eq!(pool.available(), 2);

        let mut frame = pool.acquire(64, 64, 1).unwrap();
        assert_eq!(pool.available(), 1);
        frame.as_mut_slice().fill(0xAB);
        assert!(!frame.is_all_zero());

        // Debug representation must never dump raw pixel bytes.
        let dbg = format!("{frame:?}");
        assert!(!dbg.contains("171")); // 0xAB
        assert!(dbg.contains("Frame"));

        // Release zeroizes in place and returns to pool.
        pool.release(frame);
        assert_eq!(pool.available(), 2);

        let reused = pool.acquire(64, 64, 2).unwrap();
        assert_eq!(
            reused.as_slice().len(),
            64 * 64 * 4,
            "pooled frame must retain full pixel buffer length after zeroize"
        );
        assert!(
            reused.is_all_zero(),
            "pooled frame was not zeroized before reuse"
        );
        let cloned = pool.clone_frame_pooled(&reused).unwrap();
        assert_eq!(cloned.as_slice().len(), 64 * 64 * 4);
        pool.release(cloned);
        pool.release(reused);

        // Verify acquire_vec / release_vec preserve full length and zeroize.
        let mut raw = pool.acquire_vec(64 * 64 * 4);
        assert_eq!(raw.len(), 64 * 64 * 4);
        raw.fill(0x55);
        pool.release_vec(raw);
        let raw2 = pool.acquire_vec(64 * 64 * 4);
        assert_eq!(raw2.len(), 64 * 64 * 4);
        assert!(raw2.iter().all(|&b| b == 0));

        // Explicit zeroize verification.
        let mut standalone = make_solid_frame(16, 16, [0xDE, 0xAD, 0xBE, 0xEF], 99);
        assert!(!standalone.is_all_zero());
        let (_ptr, len) = standalone.buffer_ptr_and_len();
        assert_eq!(len, 16 * 16 * 4);
        standalone.zeroize_buffer();
        assert_eq!(standalone.as_slice().len(), 16 * 16 * 4);
        assert!(standalone.is_all_zero());
    }

    #[test]
    fn mask_styles_pixelate_blur_and_warnings() {
        assert!(MaskStyle::default().is_irreversible());
        assert!(MaskStyle::default().security_warning().is_none());

        let pix = MaskStyle::Pixelate { block_size: 8 };
        assert!(!pix.is_irreversible());
        assert!(pix.security_warning().is_some());

        let blur = MaskStyle::Blur { radius: 6 };
        assert!(!blur.is_irreversible());
        assert!(blur.security_warning().is_some());

        let mut frame = make_solid_frame(120, 80, [40, 80, 120, 255], 1);
        // Paint a high-contrast stripe inside the target box.
        for x in 20..80 {
            frame.set_pixel(x, 40, [255, 255, 255, 255]);
        }
        let bx = vec![RedactionBox::new(
            Rect::new(15, 25, 70, 30),
            DetectionCategory::CustomRule,
            1.0,
            DetectionSource::StaticRegion,
        )];
        RedactionRenderer::render_redactions(&mut frame, &bx, &blur);
        // After blur, white stripe should have diffused (no longer pure 255).
        let center = frame.pixel_at(50, 40).unwrap();
        assert!(
            center[0] < 220,
            "blur did not diffuse center pixel: {center:?}"
        );
    }

    #[test]
    fn scroll_tracker_detects_exact_vertical_shift_and_translates_ocr_boxes() {
        // Synthesize a 320x300 editor-like frame with distinct horizontal "code lines"
        // (unique brightness & dash patterns per line) scrolled upward by 36 pixels.
        let build_scrolled_code_frame = |scroll_offset: i32, frame_id: u64| -> Frame {
            let mut f = make_solid_frame(320, 300, [24, 26, 34, 255], frame_id);
            for line_idx in 0..24i32 {
                let y = line_idx * 18 + scroll_offset;
                if !(0..294).contains(&y) {
                    continue;
                }
                let r = (80 + (line_idx * 37) % 160) as u8;
                let g = (100 + (line_idx * 53) % 140) as u8;
                let b = (120 + (line_idx * 29) % 120) as u8;
                let line_len = 80 + ((line_idx * 43) % 140) as u32;
                for dy in 0..6u32 {
                    for x in 50..(50 + line_len).min(290) {
                        if ((x as i32 + line_idx * 7) % 11) < 7 {
                            f.set_pixel(x, (y as u32) + dy, [r, g, b, 255]);
                        }
                    }
                }
            }
            f
        };

        let mut tracker = ScrollTracker::new();
        let f1 = build_scrolled_code_frame(0, 1);
        assert_eq!(tracker.estimate_scroll_dy(&f1), 0);

        // Static identical frame -> 0 shift.
        let f1_dup = build_scrolled_code_frame(0, 2);
        assert_eq!(tracker.estimate_scroll_dy(&f1_dup), 0);

        // User scrolls down -> content shifts UP by 36 pixels (dy == -36).
        let f2 = build_scrolled_code_frame(-36, 3);
        let dy_down = tracker.estimate_scroll_dy(&f2);
        assert!(
            (dy_down - (-36)).abs() <= 1,
            "expected scroll dy ≈ -36, got {dy_down}"
        );

        // User scrolls back up -> content shifts DOWN by 24 pixels (dy == +24).
        let f3 = build_scrolled_code_frame(-12, 4);
        let dy_up = tracker.estimate_scroll_dy(&f3);
        assert!(
            (dy_up - 24).abs() <= 1,
            "expected scroll dy ≈ +24, got {dy_up}"
        );

        // Verify shift_boxes_vertically translates OCR boxes but pins WindowInspector boxes.
        let boxes = vec![
            RedactionBox::new(
                Rect::new(60, 140, 120, 18),
                DetectionCategory::ApiKey,
                0.99,
                DetectionSource::PatternOcr,
            ),
            RedactionBox::new(
                Rect::new(10, 10, 100, 80),
                DetectionCategory::SensitiveApp,
                1.0,
                DetectionSource::WindowInspector,
            ),
        ];
        let shifted = shift_boxes_vertically(&boxes, -36, 320, 300);
        assert_eq!(shifted.len(), 2);
        assert_eq!(shifted[0].rect.y, 104); // 140 - 36
        assert_eq!(shifted[1].rect.y, 10); // Window blackout stays pinned!
    }

    #[test]
    fn safe_apps_allowlist_blacks_out_unapproved_and_still_blocks_incognito() {
        let matcher = SensitiveAppMatcher::new(
            DEFAULT_SENSITIVE_APPS.iter().map(|s| (*s).to_string()),
            vec![
                "code".to_string(),
                "alacritty".to_string(),
                "firefox".to_string(),
            ],
        );
        assert!(matcher.is_allowlist_active());

        let windows = vec![
            VisibleWindow {
                title: "main.rs — Visual Studio Code".to_string(),
                app_name: "code".to_string(),
                rect: Rect::new(0, 0, 800, 600),
                is_focused: true,
            },
            VisibleWindow {
                title: "Slack — Direct Messages".to_string(),
                app_name: "slack".to_string(),
                rect: Rect::new(820, 0, 400, 600),
                is_focused: false,
            },
            VisibleWindow {
                title: "Firefox (Private Browsing)".to_string(),
                app_name: "firefox".to_string(),
                rect: Rect::new(100, 100, 500, 400),
                is_focused: false,
            },
        ];

        let boxes = matcher.match_windows(&windows, 1920, 1080);
        // VS Code is allowed -> NOT redacted.
        // Slack is not on allowlist -> UnapprovedApp blackout.
        // Firefox Private Browsing is on allowlist, BUT matches sensitive blocklist -> SensitiveApp blackout!
        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0].category, DetectionCategory::UnapprovedApp);
        assert_eq!(boxes[0].rect, Rect::new(820, 0, 400, 600));
        assert_eq!(boxes[1].category, DetectionCategory::SensitiveApp);
        assert_eq!(boxes[1].rect, Rect::new(100, 100, 500, 400));
    }

    #[test]
    fn skipped_dirty_frame_rescan_latch_scans_on_subsequent_static_frame() {
        use std::sync::atomic::AtomicUsize;

        // Detector returns a secret box whenever pixel (20, 20) is bright red.
        struct ColorTriggeredDetector {
            calls: Arc<AtomicUsize>,
        }
        impl FrameDetector for ColorTriggeredDetector {
            fn detect(
                &self,
                frame: &Frame,
                _dirty_regions: &[Rect],
                _windows: &[VisibleWindow],
            ) -> Result<Vec<RedactionBox>, CoreError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if frame.pixel_at(20, 20) == Some([255, 0, 0, 255]) {
                    Ok(vec![RedactionBox::new(
                        Rect::new(10, 10, 40, 20),
                        DetectionCategory::ApiKey,
                        0.99,
                        DetectionSource::PatternOcr,
                    )])
                } else {
                    Ok(Vec::new())
                }
            }
            fn name(&self) -> &str {
                "color-triggered"
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let detector = Arc::new(ColorTriggeredDetector {
            calls: Arc::clone(&calls),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(15),
            detect_timeout: Duration::from_millis(300),
            ocr_min_interval: Duration::from_millis(90),
            mask_style: MaskStyle::Solid {
                color: [7, 8, 9, 255],
                corner_radius: 0,
            },
            ..PipelineConfig::default()
        };

        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());

        // Frame 1: clean screen -> pushed immediately and scanned.
        let f1 = make_solid_frame(256, 256, [30, 30, 30, 255], 1);
        pipeline.submit_frame(f1, Vec::new()).unwrap();
        let out1 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("frame 1 should emit");
        assert!(!out1.metadata.fail_closed);
        assert_eq!(out1.frame.pixel_at(20, 20), Some([30, 30, 30, 255]));

        // Frame 2: secret pasted in top-left tile immediately (< ocr_min_interval) so it is NOT
        // pushed right away — must set pending_dirty_rescan latch instead of leaking forever.
        let mut f2 = make_solid_frame(256, 256, [30, 30, 30, 255], 2);
        for y in 10..30 {
            for x in 10..50 {
                f2.set_pixel(x, y, [255, 0, 0, 255]);
            }
        }
        let f3 = f2.clone_frame(); // Identical static screen (0 dirty tiles on frame 3!)
        pipeline.submit_frame(f2, Vec::new()).unwrap();

        // Wait until ocr_min_interval elapses, then submit static Frame 3 (dirty_tiles == 0).
        thread::sleep(Duration::from_millis(100));
        pipeline.submit_frame(f3, Vec::new()).unwrap();

        let out2 = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("frame 2 should emit safely");
        // Frame 2 must NEVER leak raw red pixels (either redacted directly or fail-closed).
        assert_ne!(out2.frame.pixel_at(20, 20), Some([255, 0, 0, 255]));

        let out3 = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("frame 3 should emit redacted after deferred rescan");
        assert!(!out3.metadata.fail_closed);
        assert_eq!(
            out3.frame.pixel_at(20, 20),
            Some([7, 8, 9, 255]),
            "deferred dirty rescan must catch secret on subsequent static frame"
        );
        assert!(calls.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn fail_closed_resets_tile_diff_and_recovers_on_static_screen() {
        use std::sync::atomic::AtomicUsize;

        // Fails on call 1, succeeds with secret box on call 2+.
        struct FlakyDetector {
            calls: Arc<AtomicUsize>,
        }
        impl FrameDetector for FlakyDetector {
            fn detect(
                &self,
                _frame: &Frame,
                _dirty_regions: &[Rect],
                _windows: &[VisibleWindow],
            ) -> Result<Vec<RedactionBox>, CoreError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Err(CoreError::DetectorFailed {
                        message: "transient failure".to_string(),
                    })
                } else {
                    Ok(vec![RedactionBox::new(
                        Rect::new(20, 20, 60, 20),
                        DetectionCategory::ApiKey,
                        0.99,
                        DetectionSource::PatternOcr,
                    )])
                }
            }
            fn name(&self) -> &str {
                "flaky"
            }
        }

        // 1. Verify RedactionEngine resets TileDiffEngine on error so identical Frame 2 rescans.
        let calls_sync = Arc::new(AtomicUsize::new(0));
        let mut engine = RedactionEngine::new(
            Arc::new(FlakyDetector {
                calls: Arc::clone(&calls_sync),
            }),
            PipelineConfig {
                mask_style: MaskStyle::Solid {
                    color: [11, 12, 13, 255],
                    corner_radius: 0,
                },
                ..PipelineConfig::default()
            },
            PanicController::default(),
        );
        let raw1 = make_solid_frame(200, 120, [255, 0, 0, 255], 1);
        let out1 = engine.process_frame(raw1, &[]);
        assert!(out1.metadata.fail_closed);
        assert_ne!(out1.frame.pixel_at(40, 30), Some([255, 0, 0, 255]));

        let raw2 = make_solid_frame(200, 120, [255, 0, 0, 255], 2);
        let out2 = engine.process_frame(raw2, &[]);
        assert!(!out2.metadata.fail_closed);
        assert_eq!(out2.frame.pixel_at(40, 30), Some([11, 12, 13, 255]));
        assert_eq!(calls_sync.load(Ordering::SeqCst), 2);

        // 2. Verify ZeroFlashPipeline resets ocr_diff AND retries automatically on static screen.
        let calls_async = Arc::new(AtomicUsize::new(0));
        let mut pipeline = ZeroFlashPipeline::start(
            Arc::new(FlakyDetector {
                calls: Arc::clone(&calls_async),
            }),
            PipelineConfig {
                buffer_delay: Duration::from_millis(15),
                detect_timeout: Duration::from_millis(250),
                mask_style: MaskStyle::Solid {
                    color: [11, 12, 13, 255],
                    corner_radius: 0,
                },
                ..PipelineConfig::default()
            },
            PanicController::default(),
        );

        pipeline
            .submit_frame(make_solid_frame(200, 120, [255, 0, 0, 255], 1), Vec::new())
            .unwrap();
        let p_out1 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("frame 1 should fail closed");
        assert!(p_out1.metadata.fail_closed);
        assert_ne!(p_out1.frame.pixel_at(40, 30), Some([255, 0, 0, 255]));

        // Frame 2 is 100% pixel-identical (0 dirty tiles) -> retry latch must still rescan it!
        pipeline
            .submit_frame(make_solid_frame(200, 120, [255, 0, 0, 255], 2), Vec::new())
            .unwrap();
        let p_out2 = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("frame 2 should recover from fail-closed on static screen");
        assert!(!p_out2.metadata.fail_closed);
        assert_eq!(p_out2.frame.pixel_at(40, 30), Some([11, 12, 13, 255]));
        assert!(calls_async.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn poll_output_engages_fail_closed_while_slow_ocr_is_still_in_flight() {
        let detector = Arc::new(StaticBoxDetector {
            boxes: Vec::new(),
            delay: Duration::from_millis(350),
            completed: Arc::new(AtomicBool::new(false)),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(15),
            detect_timeout: Duration::from_millis(25), // 3x full-scan budget = 75ms < 350ms
            ..PipelineConfig::default()
        };

        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());
        let start = Instant::now();
        pipeline
            .submit_frame(make_solid_frame(160, 120, [255, 0, 0, 255], 1), Vec::new())
            .unwrap();

        let out = pipeline
            .recv_output_timeout(Duration::from_millis(250))
            .expect("poll_output should fail closed once in-flight OCR exceeds budget");
        let elapsed = start.elapsed();
        assert!(out.metadata.fail_closed);
        assert!(
            elapsed < Duration::from_millis(250),
            "should fail closed before 350ms detector returns, took {elapsed:?}"
        );
        assert_ne!(out.frame.pixel_at(40, 40), Some([255, 0, 0, 255]));
    }

    #[test]
    fn zero_flash_gate_survives_ring_eviction_and_blocks_partial_dirty_paste() {
        // Part A: Ring-buffer eviction of an abrupt scene cut must NEVER bypass sync scan.
        let detector = Arc::new(StaticBoxDetector {
            boxes: vec![RedactionBox::new(
                Rect::new(20, 20, 60, 20),
                DetectionCategory::ApiKey,
                0.99,
                DetectionSource::PatternOcr,
            )],
            delay: Duration::from_millis(90),
            completed: Arc::new(AtomicBool::new(false)),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(10),
            detect_timeout: Duration::from_millis(400),
            ring_capacity: 4,
            mask_style: MaskStyle::Solid {
                color: [9, 9, 9, 255],
                corner_radius: 0,
            },
            ..PipelineConfig::default()
        };

        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());
        // Frame 1 (blue) scans and emits so `has_scanned == true`.
        pipeline
            .submit_frame(make_solid_frame(192, 192, [0, 0, 200, 255], 1), Vec::new())
            .unwrap();
        let _ = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("frame 1 should emit");

        // Abrupt full-screen cut to red (seq=2), immediately followed by 5 identical frames so
        // seq=2 is evicted from the 4-slot ring buffer before OCR finishes!
        pipeline
            .submit_frame(make_solid_frame(192, 192, [255, 0, 0, 255], 2), Vec::new())
            .unwrap();
        for id in 3..=7u64 {
            pipeline
                .submit_frame(make_solid_frame(192, 192, [255, 0, 0, 255], id), Vec::new())
                .unwrap();
        }

        // At 25ms (> buffer_delay 10ms, < 90ms OCR delay), front is seq=4 (dirty_tiles == 0),
        // yet min_scanned_seq_required == 2 MUST block release!
        thread::sleep(Duration::from_millis(25));
        assert!(
            pipeline.poll_output().is_none(),
            "evicted scene-cut frame must not allow unscanned static successor to leak"
        );

        let after_cut = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("post-cut frame should emit once OCR completes");
        assert!(!after_cut.metadata.fail_closed);
        assert_eq!(after_cut.frame.pixel_at(40, 30), Some([9, 9, 9, 255]));

        // Part B: Small (<75%) dirty paste must also wait for OCR instead of flashing raw.
        let mut paste_frame = make_solid_frame(192, 192, [255, 0, 0, 255], 8);
        // Mutate just 1 of 9 tiles (11% < 75%).
        for y in 10..30 {
            for x in 10..50 {
                paste_frame.set_pixel(x, y, [0, 255, 0, 255]);
            }
        }
        pipeline.submit_frame(paste_frame, Vec::new()).unwrap();
        // Drain any remaining old static frames (ids <= 7), then check frame 8 is held.
        let mut saw_frame_8_early = false;
        thread::sleep(Duration::from_millis(20));
        while let Some(out) = pipeline.poll_output() {
            if out.metadata.frame_id == 8 {
                saw_frame_8_early = true;
            }
        }
        assert!(
            !saw_frame_8_early,
            "partial <75% dirty paste frame must be held until OCR completes"
        );
        let out8 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("frame 8 should emit once scanned");
        assert_eq!(out8.metadata.frame_id, 8);
        assert_eq!(out8.frame.pixel_at(40, 30), Some([9, 9, 9, 255]));
    }

    #[test]
    fn superseded_unscanned_dirty_slot_in_mailbox_fails_closed_never_leaks_secret() {
        use std::sync::{Condvar, Mutex};

        // Blocks the first OCR call until signaled so we deterministically overwrite slot 2
        // with slot 3 inside the 1-slot ocr_mailbox (`cat .env && clear`).
        struct GatedDetector {
            gate: Arc<(Mutex<bool>, Condvar)>,
            first_started: Arc<AtomicBool>,
        }
        impl FrameDetector for GatedDetector {
            fn detect(
                &self,
                frame: &Frame,
                _dirty_regions: &[Rect],
                _windows: &[VisibleWindow],
            ) -> Result<Vec<RedactionBox>, CoreError> {
                if frame.frame_id() == 1 {
                    self.first_started.store(true, Ordering::SeqCst);
                    let (lock, cvar) = &*self.gate;
                    if let Ok(mut open) = lock.lock() {
                        while !*open {
                            open = cvar.wait(open).unwrap();
                        }
                    }
                    return Ok(Vec::new());
                }
                if frame.pixel_at(30, 30) == Some([255, 0, 0, 255]) {
                    Ok(vec![RedactionBox::new(
                        Rect::new(10, 10, 50, 30),
                        DetectionCategory::EnvSecret,
                        0.99,
                        DetectionSource::PatternOcr,
                    )])
                } else {
                    Ok(Vec::new())
                }
            }
            fn name(&self) -> &str {
                "gated"
            }
        }

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let first_started = Arc::new(AtomicBool::new(false));
        let detector = Arc::new(GatedDetector {
            gate: Arc::clone(&gate),
            first_started: Arc::clone(&first_started),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(15),
            detect_timeout: Duration::from_millis(500),
            ..PipelineConfig::default()
        };

        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());

        // Frame 1: clean screen; wait until worker starts scanning it and blocks on gate.
        pipeline
            .submit_frame(make_solid_frame(192, 192, [20, 20, 20, 255], 1), Vec::new())
            .unwrap();
        while !first_started.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(2));
        }

        // Frame 2 (`cat .env`): bright red secret fills screen -> placed into ocr_mailbox.
        pipeline
            .submit_frame(make_solid_frame(192, 192, [255, 0, 0, 255], 2), Vec::new())
            .unwrap();
        // Frame 3 (`clear`): clean screen -> OVERWRITES Frame 2 in ocr_mailbox!
        pipeline
            .submit_frame(make_solid_frame(192, 192, [20, 20, 20, 255], 3), Vec::new())
            .unwrap();

        // Release gate: worker finishes Frame 1, then scans Frame 3 (never scanning Frame 2!).
        {
            let (lock, cvar) = &*gate;
            let mut open = lock.lock().unwrap();
            *open = true;
            cvar.notify_all();
        }

        let out1 = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("frame 1 should emit");
        assert_eq!(out1.metadata.frame_id, 1);
        assert!(!out1.metadata.fail_closed);

        let out2 = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("superseded frame 2 should fail closed");
        assert_eq!(out2.metadata.frame_id, 2);
        assert!(
            out2.metadata.fail_closed,
            "superseded unscanned dirty frame MUST fail closed"
        );
        assert_ne!(
            out2.frame.pixel_at(30, 30),
            Some([255, 0, 0, 255]),
            "raw .env pixels must NEVER leak"
        );

        let out3 = pipeline
            .recv_output_timeout(Duration::from_millis(500))
            .expect("frame 3 should emit cleanly");
        assert_eq!(out3.metadata.frame_id, 3);
        assert!(!out3.metadata.fail_closed);
    }

    #[test]
    fn sticky_tracker_preserves_adjacent_lines_and_sensitive_app_blackout() {
        let mut tracker = StickyBoxTracker::new(Duration::from_millis(200));
        let now = Instant::now();

        // Two distinct adjacent secret lines: 14px tall with a 6px vertical gap.
        let line1 = RedactionBox::new(
            Rect::new(50, 10, 120, 14),
            DetectionCategory::ApiKey,
            0.99,
            DetectionSource::PatternOcr,
        );
        let line2 = RedactionBox::new(
            Rect::new(50, 30, 120, 14),
            DetectionCategory::EnvSecret,
            0.99,
            DetectionSource::PatternOcr,
        );
        let res = tracker.update(&[line1.clone(), line2.clone()], now, 0, 0, 640, 480);
        assert_eq!(
            res.len(),
            2,
            "adjacent text lines must NOT overwrite each other in StickyBoxTracker"
        );
        assert_eq!(res[0].rect, Rect::new(50, 10, 120, 14));
        assert_eq!(res[1].rect, Rect::new(50, 30, 120, 14));

        // Verify a small OCR box inside an 800x600 1Password blackout never overwrites the window.
        let detector = Arc::new(StaticBoxDetector {
            boxes: vec![RedactionBox::new(
                Rect::new(200, 300, 100, 16),
                DetectionCategory::ApiKey,
                0.99,
                DetectionSource::PatternOcr,
            )],
            delay: Duration::ZERO,
            completed: Arc::new(AtomicBool::new(false)),
        });
        let config = PipelineConfig {
            mask_style: MaskStyle::Solid {
                color: [4, 4, 4, 255],
                corner_radius: 0,
            },
            ..PipelineConfig::default()
        };
        let mut engine = RedactionEngine::new(detector, config, PanicController::default());
        let windows = vec![VisibleWindow {
            title: "1Password".to_string(),
            app_name: "1password".to_string(),
            rect: Rect::new(50, 40, 800, 600),
            is_focused: true,
        }];
        let out = engine.process_frame(
            make_solid_frame(900, 700, [200, 200, 200, 255], 1),
            &windows,
        );
        assert_eq!(out.frame.pixel_at(60, 50), Some([4, 4, 4, 255]));
        assert_eq!(out.frame.pixel_at(800, 600), Some([4, 4, 4, 255]));
        assert_eq!(out.frame.pixel_at(250, 308), Some([4, 4, 4, 255]));
    }

    #[test]
    fn redaction_engine_does_not_duplicate_static_boxes_and_clears_pinned_zones_immediately() {
        let detector = Arc::new(StaticBoxDetector {
            boxes: Vec::new(),
            delay: Duration::ZERO,
            completed: Arc::new(AtomicBool::new(false)),
        });
        let config = PipelineConfig {
            mask_style: MaskStyle::Solid {
                color: [3, 3, 3, 255],
                corner_radius: 0,
            },
            ..PipelineConfig::default()
        };
        config
            .pinned_regions
            .write()
            .unwrap()
            .push(Rect::new(20, 20, 80, 40));
        let pinned_handle = Arc::clone(&config.pinned_regions);

        let mut engine = RedactionEngine::new(detector, config, PanicController::default());
        for i in 1..=5u64 {
            let out =
                engine.process_frame(make_solid_frame(200, 120, [180, 180, 180, 255], i), &[]);
            assert_eq!(
                out.boxes.len(),
                1,
                "pinned zone must not duplicate on frame {i}"
            );
            assert_eq!(out.frame.pixel_at(40, 35), Some([3, 3, 3, 255]));
        }

        // Clearing pinned_regions must remove the mask immediately even on an identical static frame.
        pinned_handle.write().unwrap().clear();
        let out_cleared =
            engine.process_frame(make_solid_frame(200, 120, [180, 180, 180, 255], 6), &[]);
        assert!(
            out_cleared.boxes.is_empty(),
            "cleared pinned zone must not linger in TileDiffEngine or StickyBoxTracker"
        );
        assert_eq!(
            out_cleared.frame.pixel_at(40, 35),
            Some([180, 180, 180, 255])
        );
    }

    #[test]
    fn split_pane_scroll_keeps_stationary_pane_box_pinned_while_shifting_scrolling_pane() {
        // 512x300 split-pane screen:
        // - Left pane (x = 0..128): stationary terminal with secret box at (16, 140, 80, 18).
        // - Right pane (x = 128..512): scrolling code editor with secret box at (200, 140, 100, 18).
        let build_split_frame = |right_scroll_offset: i32, frame_id: u64| -> Frame {
            let mut f = make_solid_frame(512, 300, [24, 26, 34, 255], frame_id);
            // Stationary left pane stripe.
            for y in 140..158 {
                for x in 16..96 {
                    f.set_pixel(x, y, [220, 60, 60, 255]);
                }
            }
            // Scrolling right pane code lines.
            for line_idx in 0..24i32 {
                let y = line_idx * 18 + right_scroll_offset;
                if !(0..294).contains(&y) {
                    continue;
                }
                let r = (80 + (line_idx * 37) % 160) as u8;
                let g = (100 + (line_idx * 53) % 140) as u8;
                let b = (120 + (line_idx * 29) % 120) as u8;
                let line_len = 140 + ((line_idx * 43) % 200) as u32;
                for dy in 0..6u32 {
                    for x in 140..(140 + line_len).min(490) {
                        if ((x as i32 + line_idx * 7) % 11) < 7 {
                            f.set_pixel(x, (y as u32) + dy, [r, g, b, 255]);
                        }
                    }
                }
            }
            f
        };

        let left_box = RedactionBox::new(
            Rect::new(16, 140, 80, 18),
            DetectionCategory::EnvSecret,
            0.99,
            DetectionSource::PatternOcr,
        );
        let right_box = RedactionBox::new(
            Rect::new(200, 140, 100, 18),
            DetectionCategory::ApiKey,
            0.99,
            DetectionSource::PatternOcr,
        );

        let detector = Arc::new(StaticBoxDetector {
            boxes: vec![left_box, right_box],
            delay: Duration::ZERO,
            completed: Arc::new(AtomicBool::new(false)),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(10),
            detect_timeout: Duration::from_millis(300),
            ocr_min_interval: Duration::from_millis(400), // keep keyframe 1 boxes active during scroll
            pad_x: 0,
            pad_y: 0,
            scroll_tracking: true,
            sticky_ttl: Duration::ZERO,
            ..PipelineConfig::default()
        };

        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());

        // Frame 1: scanned keyframe with both left and right boxes at y=140.
        pipeline
            .submit_frame(build_split_frame(0, 1), Vec::new())
            .unwrap();
        let out1 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("frame 1 should emit");
        assert_eq!(out1.boxes.len(), 2);

        // Frame 2: right pane scrolls up by 36px while left pane is completely stationary.
        pipeline
            .submit_frame(build_split_frame(-36, 2), Vec::new())
            .unwrap();
        let out2 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("frame 2 should emit");
        let left_out = out2
            .boxes
            .iter()
            .find(|b| b.rect.x < 128)
            .expect("left box must remain present");
        let right_out = out2
            .boxes
            .iter()
            .find(|b| b.rect.x >= 128)
            .expect("right box must remain present");

        assert_eq!(
            left_out.rect.y, 140,
            "stationary split-pane box must NOT shift when adjacent pane scrolls"
        );
        assert!(
            (right_out.rect.y - 104).abs() <= 2,
            "scrolling pane box should shift to y≈104, got {}",
            right_out.rect.y
        );
    }

    #[test]
    fn sensitive_app_matcher_blocks_title_allowlist_bypass_and_fails_closed_on_unknown_geometry() {
        let matcher = SensitiveAppMatcher::new(
            DEFAULT_SENSITIVE_APPS.iter().map(|s| (*s).to_string()),
            vec!["code".to_string()],
        );

        // App-name exact and token/segment matches are allowed.
        for app in [
            "code",
            "code-oss",
            "Visual Studio Code",
            "com.visualstudio.code",
        ] {
            let win = VisibleWindow {
                title: "main.rs".to_string(),
                app_name: app.to_string(),
                rect: Rect::new(0, 0, 800, 600),
                is_focused: true,
            };
            assert!(matcher.is_allowed(&win), "{app} should be allowed");
        }

        // Untrusted window title containing "code" MUST NOT bypass allowlist when app_name is set.
        let gmail_2fa = VisibleWindow {
            title: "Your 2FA code — Gmail".to_string(),
            app_name: "Google Chrome".to_string(),
            rect: Rect::new(0, 0, 800, 600),
            is_focused: true,
        };
        assert!(!matcher.is_allowed(&gmail_2fa));

        // Substring inside another app name ("xcode") must NOT match token "code".
        let xcode = VisibleWindow {
            title: "Project".to_string(),
            app_name: "xcode".to_string(),
            rect: Rect::new(0, 0, 800, 600),
            is_focused: true,
        };
        assert!(!matcher.is_allowed(&xcode));

        // Fallback to title ONLY when app_name is empty, using whole-word token match.
        let empty_app_allowed = VisibleWindow {
            title: "code".to_string(),
            app_name: String::new(),
            rect: Rect::new(0, 0, 800, 600),
            is_focused: true,
        };
        assert!(matcher.is_allowed(&empty_app_allowed));
        let empty_app_denied = VisibleWindow {
            title: "barcode scanner".to_string(),
            app_name: String::new(),
            rect: Rect::new(0, 0, 800, 600),
            is_focused: true,
        };
        assert!(!matcher.is_allowed(&empty_app_denied));

        // Allowlist active + empty window list -> fail-closed full-frame UnapprovedApp blackout.
        let empty_res = matcher.match_windows(&[], 1920, 1080);
        assert_eq!(empty_res.len(), 1);
        assert_eq!(empty_res[0].category, DetectionCategory::UnapprovedApp);
        assert_eq!(empty_res[0].rect, Rect::new(0, 0, 1920, 1080));

        // Wayland foreign-toplevel unknown geometry (0x0) -> fail-closed full-frame blackout.
        let wayland_1p = vec![VisibleWindow {
            title: "1Password".to_string(),
            app_name: "1password".to_string(),
            rect: Rect::new(0, 0, 0, 0),
            is_focused: true,
        }];
        let wayland_res = matcher.match_windows(&wayland_1p, 1920, 1080);
        assert_eq!(wayland_res.len(), 1);
        assert_eq!(wayland_res[0].category, DetectionCategory::SensitiveApp);
        assert_eq!(wayland_res[0].rect, Rect::new(0, 0, 1920, 1080));

        let wayland_unapproved = vec![VisibleWindow {
            title: "Direct Messages".to_string(),
            app_name: "slack".to_string(),
            rect: Rect::new(0, 0, 0, 0),
            is_focused: true,
        }];
        let wayland_unapp_res = matcher.match_windows(&wayland_unapproved, 1920, 1080);
        assert_eq!(wayland_unapp_res.len(), 1);
        assert_eq!(
            wayland_unapp_res[0].category,
            DetectionCategory::UnapprovedApp
        );
        assert_eq!(wayland_unapp_res[0].rect, Rect::new(0, 0, 1920, 1080));
    }

    #[test]
    fn last_emitted_safe_copy_handles_oversized_frame_buffer_without_panicking() {
        let detector = Arc::new(StaticBoxDetector {
            boxes: Vec::new(),
            delay: Duration::ZERO,
            completed: Arc::new(AtomicBool::new(false)),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(5),
            fail_closed_prefer_last_safe: true,
            ..PipelineConfig::default()
        };
        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());

        // Frame 1 has exact buffer size; Frame 2 has extra trailing bytes (valid per Frame::from_rgba).
        let f1 = Frame::from_rgba(64, 64, vec![10u8; 64 * 64 * 4], 1).unwrap();
        let f2 = Frame::from_rgba(64, 64, vec![20u8; 64 * 64 * 4 + 64], 2).unwrap();

        pipeline.submit_frame(f1, Vec::new()).unwrap();
        let out1 = pipeline
            .recv_output_timeout(Duration::from_millis(300))
            .expect("frame 1 should emit");
        assert_eq!(out1.metadata.frame_id, 1);

        pipeline.submit_frame(f2, Vec::new()).unwrap();
        let out2 = pipeline
            .recv_output_timeout(Duration::from_millis(300))
            .expect("frame 2 with oversized buffer must not panic");
        assert_eq!(out2.metadata.frame_id, 2);
    }

    #[test]
    fn pure_scroll_and_static_frames_never_borrow_boxes_across_scene_epochs() {
        use std::sync::{Condvar, Mutex};

        const SECRET_RGBA: [u8; 4] = [255, 0, 255, 255];

        // Builds a richly textured scrollable frame with a secret marker at `y = 140 + scroll_offset`.
        let build_scroll_frame = |scroll_offset: i32, frame_id: u64| -> Frame {
            let mut f = make_solid_frame(512, 300, [24, 26, 34, 255], frame_id);
            for line_idx in -4..24i32 {
                let y = line_idx * 18 + scroll_offset;
                if !(0..294).contains(&y) {
                    continue;
                }
                let r = (80 + (line_idx.unsigned_abs() * 37) % 160) as u8;
                let g = (100 + (line_idx.unsigned_abs() * 53) % 140) as u8;
                let b = (120 + (line_idx.unsigned_abs() * 29) % 120) as u8;
                for dy in 0..6u32 {
                    for x in 100..440u32 {
                        if ((x as i32 + line_idx * 7).rem_euclid(11)) < 7 {
                            f.set_pixel(x, (y as u32) + dy, [r, g, b, 255]);
                        }
                    }
                }
            }
            let sy = (140 + scroll_offset) as u32;
            for y in sy..(sy + 18) {
                for x in 180..260 {
                    f.set_pixel(x, y, SECRET_RGBA);
                }
            }
            f
        };

        // Detector returns a box at the secret marker's Y for scroll frames, empty for clean screens.
        // Supports gating frame 10 so a dirty frame + static follower can be superseded by a clean cut.
        struct EpochRaceDetector {
            gate: Arc<(Mutex<bool>, Condvar)>,
            gate_frame_id: u64,
            gated_started: Arc<AtomicBool>,
        }
        impl FrameDetector for EpochRaceDetector {
            fn detect(
                &self,
                frame: &Frame,
                _dirty_regions: &[Rect],
                _windows: &[VisibleWindow],
            ) -> Result<Vec<RedactionBox>, CoreError> {
                if frame.frame_id() == self.gate_frame_id {
                    self.gated_started.store(true, Ordering::SeqCst);
                    let (lock, cvar) = &*self.gate;
                    if let Ok(mut open) = lock.lock() {
                        while !*open {
                            open = cvar.wait(open).unwrap();
                        }
                    }
                }
                let stride = frame.stride();
                let data = frame.as_slice();
                let mut min_y = u32::MAX;
                let mut max_y = 0u32;
                let mut min_x = u32::MAX;
                let mut max_x = 0u32;
                for y in 0..frame.height() {
                    let row = (y as usize) * stride;
                    for x in 0..frame.width() {
                        let i = row + (x as usize) * 4;
                        if data[i..i + 4] == SECRET_RGBA {
                            min_x = min_x.min(x);
                            max_x = max_x.max(x);
                            min_y = min_y.min(y);
                            max_y = max_y.max(y);
                        }
                    }
                }
                if min_x <= max_x && min_y <= max_y {
                    Ok(vec![RedactionBox::new(
                        Rect::new(
                            min_x as i32,
                            min_y as i32,
                            max_x - min_x + 1,
                            max_y - min_y + 1,
                        ),
                        DetectionCategory::ApiKey,
                        0.99,
                        DetectionSource::PatternOcr,
                    )])
                } else {
                    Ok(Vec::new())
                }
            }
            fn name(&self) -> &str {
                "epoch-race-detector"
            }
        }

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let gated_started = Arc::new(AtomicBool::new(false));
        let detector = Arc::new(EpochRaceDetector {
            gate: Arc::clone(&gate),
            gate_frame_id: 10,
            gated_started: Arc::clone(&gated_started),
        });
        let config = PipelineConfig {
            buffer_delay: Duration::from_millis(35),
            detect_timeout: Duration::from_millis(500),
            ocr_min_interval: Duration::from_millis(200),
            mask_style: MaskStyle::Solid {
                color: [10, 10, 10, 255],
                corner_radius: 0,
            },
            sticky_ttl: Duration::ZERO,
            ..PipelineConfig::default()
        };
        let mut pipeline = ZeroFlashPipeline::start(detector, config, PanicController::default());

        // Part A: Pure scroll frame sitting in ring_buffer while an immediate Alt+Tab clean frame
        // scans with `boxes = []` in a newer scene_epoch.
        pipeline
            .submit_frame(build_scroll_frame(0, 1), Vec::new())
            .unwrap();
        let out1 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("scroll start frame 1 should emit");
        assert!(!out1.metadata.fail_closed);
        assert_eq!(out1.frame.pixel_at(200, 148), Some([10, 10, 10, 255]));

        // Frame 2: pure scroll (-12 px), NOT scanned due to ocr_min_interval.
        pipeline
            .submit_frame(build_scroll_frame(-12, 2), Vec::new())
            .unwrap();
        // Frame 3: immediate Alt+Tab to clean screen (abrupt cut -> pushes & scans with boxes=[]).
        pipeline
            .submit_frame(make_solid_frame(512, 300, [40, 60, 80, 255], 3), Vec::new())
            .unwrap();

        // Wait so Frame 3 finishes OCR with `boxes = []` BEFORE Frame 2 is popped!
        thread::sleep(Duration::from_millis(45));

        let out2 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("pre-cut scroll frame 2 should emit");
        assert_eq!(out2.metadata.frame_id, 2);
        // Secret marker at shifted y=128..146 must NEVER leak raw SECRET_RGBA!
        assert_ne!(
            out2.frame.pixel_at(200, 136),
            Some(SECRET_RGBA),
            "pre-cut pure scroll frame must never borrow empty boxes from post-cut scene_epoch"
        );

        let out3 = pipeline
            .recv_output_timeout(Duration::from_millis(400))
            .expect("clean post-cut frame 3 should emit");
        assert_eq!(out3.metadata.frame_id, 3);
        assert!(!out3.metadata.fail_closed);

        // Part B: Static frame following a superseded unscanned dirty frame must fail closed,
        // never borrowing boxes from before `required_seq` or from a later clean scene_epoch.
        pipeline
            .submit_frame(
                make_solid_frame(512, 300, [15, 25, 35, 255], 10),
                Vec::new(),
            )
            .unwrap();
        while !gated_started.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(2));
        }

        // Frame 11: dirty secret frame (placed in mailbox while frame 10 is gated).
        let mut dirty_secret = make_solid_frame(512, 300, [15, 25, 35, 255], 11);
        for y in 40..60 {
            for x in 40..120 {
                dirty_secret.set_pixel(x, y, SECRET_RGBA);
            }
        }
        // Frame 12: pixel-identical static successor to frame 11 (still has SECRET_RGBA!).
        let mut static_secret = dirty_secret.clone_frame();
        static_secret.reset_metadata(12, Instant::now());

        pipeline.submit_frame(dirty_secret, Vec::new()).unwrap();
        pipeline.submit_frame(static_secret, Vec::new()).unwrap();
        // Frame 13: abrupt clean Alt+Tab -> overwrites Frame 11 in ocr_mailbox!
        pipeline
            .submit_frame(
                make_solid_frame(512, 300, [70, 80, 90, 255], 13),
                Vec::new(),
            )
            .unwrap();

        // Release gate so worker scans Frame 10, skips 11 & 12, and scans clean Frame 13.
        {
            let (lock, cvar) = &*gate;
            let mut open = lock.lock().unwrap();
            *open = true;
            cvar.notify_all();
        }

        let mut outputs = Vec::new();
        for _ in 0..4 {
            outputs.push(
                pipeline
                    .recv_output_timeout(Duration::from_millis(500))
                    .expect("expected 4 outputs for frames 10..=13"),
            );
        }
        assert_eq!(outputs[0].metadata.frame_id, 10);
        assert_eq!(outputs[1].metadata.frame_id, 11);
        assert!(outputs[1].metadata.fail_closed);
        assert_ne!(outputs[1].frame.pixel_at(60, 50), Some(SECRET_RGBA));
        assert_eq!(outputs[2].metadata.frame_id, 12);
        assert!(
            outputs[2].metadata.fail_closed,
            "static frame after superseded unscanned dirty frame MUST fail closed"
        );
        assert_ne!(
            outputs[2].frame.pixel_at(60, 50),
            Some(SECRET_RGBA),
            "raw secret pixels must NEVER leak on static successor of unscanned dirty frame"
        );
        assert_eq!(outputs[3].metadata.frame_id, 13);
        assert!(!outputs[3].metadata.fail_closed);
    }
}
