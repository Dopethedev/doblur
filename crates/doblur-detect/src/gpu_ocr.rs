//! Optional GPU-accelerated local OCR backend powered by ONNX Runtime (`ort`).
//!
//! Runs the exact same SHA-256-verified `text-detection.onnx` and `text-recognition.onnx`
//! weights on hardware accelerators:
//! - **NVIDIA CUDA** (`--features gpu-cuda`, e.g., RTX 3050 / 4090)
//! - **Apple CoreML / Neural Engine** (`--features gpu-coreml`)
//! - **Windows DirectML** (`--features gpu-directml`)
//! - **ONNX Runtime CPU fallback** (`--features gpu-ocr`)
//!
//! Preprocessing (dark-mode contrast normalization, 2x2 overlapping tiling, bilinear resizing,
//! `ocrs` detection padding/unpadding, and cross-tile batched CTC greedy decoding) mirrors
//! `ocrs 0.14` for visual accuracy parity with CPU `OcrsBackend`.
//!
//! Zero network calls, zero disk writes, and all recognized text lines are wrapped in
//! `Zeroizing<String>` via [`RecognizedLine`].

#[cfg(not(feature = "gpu-ocr"))]
use std::path::Path;

#[cfg(not(feature = "gpu-ocr"))]
use doblur_core::{Frame, Rect};

#[cfg(not(feature = "gpu-ocr"))]
use crate::error::DetectError;
#[cfg(not(feature = "gpu-ocr"))]
use crate::ocr::{OcrBackend, RecognizedLine};

/// Returns `true` when compiled with `--features gpu-ocr`.
pub const fn gpu_ocr_compiled() -> bool {
    cfg!(feature = "gpu-ocr")
}

/// Active hardware execution provider reported by [`OrtGpuOcrBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuProviderKind {
    Cuda,
    CoreMl,
    DirectMl,
    OrtCpu,
}

impl GpuProviderKind {
    /// Human-readable label for diagnostics and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "ort-cuda",
            Self::CoreMl => "ort-coreml",
            Self::DirectMl => "ort-directml",
            Self::OrtCpu => "ort-cpu",
        }
    }
}

#[cfg(feature = "gpu-ocr")]
mod enabled {
    use std::collections::{BTreeMap, VecDeque};
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};

    use doblur_core::{Frame, Rect};
    use ort::logging::LogLevel;
    use ort::session::Session;
    use ort::value::TensorRef;
    use zeroize::{Zeroize, Zeroizing};

    use super::GpuProviderKind;
    use crate::error::DetectError;
    use crate::models::{load_verified_model_bytes, OCR_DETECTION_MODEL, OCR_RECOGNITION_MODEL};
    use crate::ocr::{
        extract_normalized_tile_rgb, merge_vertical_band_lines, select_ocrs_downscale,
        stitch_horizontal_tile_lines, OcrBackend, RecognizedChar, RecognizedLine,
        OCRS_MAX_TILE_HEIGHT, OCRS_MAX_TILE_WIDTH, OCRS_TILE_OVERLAP, OCRS_VERT_OVERLAP,
    };

    /// Exact character alphabet used by the pinned `ocrs` `text-recognition.onnx` model.
    const OCRS_ALPHABET: &str =
        " 0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~EABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    /// Value representing pure black in `ocrs` normalized grayscale tensors (`[-0.5, +0.5]`).
    const BLACK_VALUE: f32 = -0.5;

    /// Detection probability threshold matching `ocrs 0.14` `TextDetectorParams::default()`.
    const DET_TEXT_THRESHOLD: f32 = 0.2;

    /// Horizontal bounding box expansion around detected word components (pixels in tile coords),
    /// matching `ocrs 0.14` `detect_words` (`expand_dist = 3.0`).
    const DET_EXPAND_X_PX: usize = 3;

    /// Vertical bounding box expansion (top=4px, bottom=4px) matching `ocrs 0.14` contour+polygon
    /// line heights so ascenders, descenders, and `=` bars stay crisp under JPEG compression.
    const DET_EXPAND_Y_TOP_PX: usize = 4;
    const DET_EXPAND_Y_BOT_PX: usize = 4;

    /// Minimum expanded word box area (pixels^2 in tile coordinates), matching `ocrs 0.14`.
    const DET_MIN_AREA: u32 = 100;

    /// Maximum number of lines packed into a single GPU recognition batch across all tiles.
    const REC_MAX_BATCH: usize = 32;

    /// Coarse width-tier boundaries for cross-tile batched line recognition.
    /// Keeps total GPU launches to 2–4 per 1080p frame while padding each batch only to its
    /// actual `max_resized_w` rounded up to 32px (eliminating wasted right-padding GRU steps).
    const REC_WIDTH_TIER_BOUNDS: [usize; 3] = [384, 768, 1280];

    /// Shared process-wide ONNX Runtime environment (ORT permits only one live environment
    /// per process, so caching allows safe repeated `OrtGpuOcrBackend::load_from_files` calls).
    static SHARED_ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

    fn get_or_init_ort_env() -> Result<ort::environment::Environment, DetectError> {
        if let Some(env) = SHARED_ORT_ENV.get() {
            return Ok(env.clone());
        }
        let env = ort::init()
            .with_name("doblur-local-ocr")
            .with_telemetry(false)
            .build()
            .map_err(|e| DetectError::Ocr(format!("ONNX Runtime init failed: {e}")))?;
        // Silence ORT C++ INFO/VERBOSE graph-transformer spam.
        env.set_log_level(LogLevel::Warning);
        let _ = SHARED_ORT_ENV.set(env.clone());
        Ok(env)
    }

    /// ONNX Runtime GPU-accelerated OCR backend (`CUDA` / `CoreML` / `DirectML` / CPU fallback).
    pub struct OrtGpuOcrBackend {
        _env: ort::environment::Environment,
        det_session: Mutex<Session>,
        rec_session: Mutex<Session>,
        det_input_h: usize,
        det_input_w: usize,
        rec_input_h: usize,
        provider: GpuProviderKind,
        alphabet: Vec<char>,
    }

    impl std::fmt::Debug for OrtGpuOcrBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("OrtGpuOcrBackend")
                .field("provider", &self.provider)
                .field("det_input", &(self.det_input_w, self.det_input_h))
                .field("rec_input_h", &self.rec_input_h)
                .finish_non_exhaustive()
        }
    }

    impl OrtGpuOcrBackend {
        /// Loads and cryptographically verifies `text-detection.onnx` and `text-recognition.onnx`
        /// from `models_dir` in a single TOCTOU-free read, committing sessions directly from
        /// the verified in-memory bytes.
        pub fn from_model_dir_verified(models_dir: &Path) -> Result<Self, DetectError> {
            let det_bytes = load_verified_model_bytes(&OCR_DETECTION_MODEL, models_dir)?;
            let rec_bytes = load_verified_model_bytes(&OCR_RECOGNITION_MODEL, models_dir)?;
            Self::load_from_bytes(&det_bytes, &rec_bytes)
        }

        /// Loads ONNX Runtime sessions directly from verified in-memory model bytes onto the
        /// highest-priority available GPU execution provider.
        pub fn load_from_bytes(det_bytes: &[u8], rec_bytes: &[u8]) -> Result<Self, DetectError> {
            let env = get_or_init_ort_env()?;

            let (det_session, det_provider) =
                load_session_from_bytes_with_best_ep(&env, det_bytes, "det")?;
            let (rec_session, rec_provider) =
                load_session_from_bytes_with_best_ep(&env, rec_bytes, "rec")?;

            let provider = if det_provider == rec_provider {
                det_provider
            } else {
                tracing::warn!(
                    det = det_provider.as_str(),
                    rec = rec_provider.as_str(),
                    "GPU OCR sessions initialized on mismatched providers; reporting CPU fallback"
                );
                GpuProviderKind::OrtCpu
            };

            // Read fixed input dimensions from the ONNX models (matches `ocrs` defaults).
            let (det_input_h, det_input_w) = infer_det_hw(&det_session).unwrap_or((800, 600));
            let rec_input_h = infer_rec_h(&rec_session).unwrap_or(50);

            Ok(Self {
                _env: env,
                det_session: Mutex::new(det_session),
                rec_session: Mutex::new(rec_session),
                det_input_h,
                det_input_w,
                rec_input_h,
                provider,
                alphabet: OCRS_ALPHABET.chars().collect(),
            })
        }

        /// Loads `text-detection.onnx` and `text-recognition.onnx` from file paths
        /// onto the highest-priority available GPU execution provider.
        pub fn load_from_files(
            detection_model_path: &Path,
            recognition_model_path: &Path,
        ) -> Result<Self, DetectError> {
            if !detection_model_path.exists() {
                return Err(DetectError::ModelMissing {
                    path: detection_model_path.to_path_buf(),
                });
            }
            if !recognition_model_path.exists() {
                return Err(DetectError::ModelMissing {
                    path: recognition_model_path.to_path_buf(),
                });
            }

            let det_bytes = std::fs::read(detection_model_path)?;
            let rec_bytes = std::fs::read(recognition_model_path)?;
            Self::load_from_bytes(&det_bytes, &rec_bytes)
        }

        /// Returns the active hardware execution provider.
        pub fn provider(&self) -> GpuProviderKind {
            self.provider
        }

        /// Runs text detection on every planned tile, then packs all detected lines across all
        /// tiles into coarse GPU-aligned width batches (2–4 GPU calls per 1080p frame instead of
        /// 30–40 fragmented per-tile launches), and finally stitches/merges tiles identically to
        /// `OcrsBackend`.
        fn recognize_tiled_plan(
            &self,
            frame: &Frame,
            plan: &TilePlan,
            downscale: u32,
        ) -> Result<Vec<RecognizedLine>, DetectError> {
            let in_h = self.det_input_h;
            let in_w = self.det_input_w;
            let rec_h = self.rec_input_h;

            let mut prepared_tiles: Vec<PreparedTile> = Vec::with_capacity(plan.tiles.len());
            let mut buckets: BTreeMap<usize, Vec<PendingRecLine>> = BTreeMap::new();

            // Stage 1: Preprocess tiles & run GPU text detection.
            {
                let mut det = self
                    .det_session
                    .lock()
                    .map_err(|_| DetectError::Ocr("det_session mutex poisoned".to_string()))?;

                for (tile_idx, &tile) in plan.tiles.iter().enumerate() {
                    let (rgb, dst_w_u32, dst_h_u32, has_text_contrast) =
                        extract_normalized_tile_rgb(frame, tile, downscale);
                    let tile_w = dst_w_u32 as usize;
                    let tile_h = dst_h_u32 as usize;
                    if !has_text_contrast || tile_w < 4 || tile_h < 4 {
                        prepared_tiles.push(PreparedTile {
                            tile,
                            tile_w: 0,
                            tile_h: 0,
                            gray: Zeroizing::new(Vec::new()),
                        });
                        continue;
                    }

                    let gray = Zeroizing::new(rgb_to_ocrs_gray(&rgb, tile_w, tile_h));
                    let pad_bottom = in_h.saturating_sub(tile_h);
                    let pad_right = in_w.saturating_sub(tile_w);
                    let det_buf =
                        Zeroizing::new(preprocess_det_ocrs(&gray, tile_w, tile_h, in_w, in_h));
                    let det_tensor =
                        TensorRef::from_array_view(([1usize, 1, in_h, in_w], det_buf.as_slice()))
                            .map_err(|e| DetectError::Ocr(e.to_string()))?;

                    let outputs = det
                        .run(ort::inputs![det_tensor])
                        .map_err(|e| DetectError::Ocr(e.to_string()))?;
                    let (_, raw_probs) = outputs[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| DetectError::Ocr(e.to_string()))?;

                    if raw_probs.len() >= in_w * in_h {
                        let active_det_h = in_h.saturating_sub(pad_bottom).max(1);
                        let active_det_w = in_w.saturating_sub(pad_right).max(1);
                        let tile_probs = resize_probs_to_tile(
                            raw_probs,
                            in_w,
                            active_det_w,
                            active_det_h,
                            tile_w,
                            tile_h,
                        );
                        let word_boxes = extract_text_boxes(
                            &tile_probs,
                            tile_w,
                            tile_w,
                            tile_h,
                            DET_TEXT_THRESHOLD,
                            DET_EXPAND_X_PX,
                            DET_EXPAND_Y_TOP_PX,
                            DET_EXPAND_Y_BOT_PX,
                            DET_MIN_AREA,
                        );
                        let line_boxes = group_words_into_lines(word_boxes);
                        for (order, lb) in line_boxes.into_iter().enumerate() {
                            let Some(clamped_lb) = lb.clamp_to(dst_w_u32, dst_h_u32) else {
                                continue;
                            };
                            if clamped_lb.width < 2 || clamped_lb.height < 2 {
                                continue;
                            }
                            let aspect = clamped_lb.width as f32 / clamped_lb.height.max(1) as f32;
                            let resized_w = ((rec_h as f32 * aspect) as usize).clamp(10, 2400);
                            let tier = select_rec_width_tier(resized_w);
                            buckets.entry(tier).or_default().push(PendingRecLine {
                                tile_idx,
                                order,
                                tile_rect: clamped_lb,
                                resized_w,
                            });
                        }
                    }

                    prepared_tiles.push(PreparedTile {
                        tile,
                        tile_w,
                        tile_h,
                        gray,
                    });
                }
            }

            if buckets.is_empty() {
                return Ok(Vec::new());
            }

            // Stage 2: Cross-tile batched GPU text recognition.
            let scale_i32 = downscale as i32;
            let mut per_tile_decoded: Vec<Vec<(usize, RecognizedLine)>> =
                (0..plan.tiles.len()).map(|_| Vec::new()).collect();

            {
                let mut rec = self
                    .rec_session
                    .lock()
                    .map_err(|_| DetectError::Ocr("rec_session mutex poisoned".to_string()))?;

                for (_tier, mut pending_lines) in buckets {
                    pending_lines.sort_by_key(|l| l.resized_w);
                    for chunk in pending_lines.chunks(REC_MAX_BATCH) {
                        let batch_size = chunk.len();
                        let max_w = chunk.iter().map(|l| l.resized_w).max().unwrap_or(32);
                        let bucket_w = max_w.next_multiple_of(32).clamp(32, 2400);
                        let mut batch_buf =
                            Zeroizing::new(vec![BLACK_VALUE; batch_size * rec_h * bucket_w]);

                        for (b_idx, item) in chunk.iter().enumerate() {
                            let pt = &prepared_tiles[item.tile_idx];
                            let dst_offset = b_idx * rec_h * bucket_w;
                            bilinear_crop_into(
                                &pt.gray,
                                pt.tile_w,
                                pt.tile_h,
                                item.tile_rect,
                                &mut batch_buf[dst_offset..dst_offset + rec_h * bucket_w],
                                bucket_w,
                                item.resized_w,
                                rec_h,
                            );
                        }

                        let rec_tensor = TensorRef::from_array_view((
                            [batch_size, 1usize, rec_h, bucket_w],
                            batch_buf.as_slice(),
                        ))
                        .map_err(|e| DetectError::Ocr(e.to_string()))?;

                        let outputs = rec
                            .run(ort::inputs![rec_tensor])
                            .map_err(|e| DetectError::Ocr(e.to_string()))?;
                        let (shape, logits) = outputs[0]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| DetectError::Ocr(e.to_string()))?;

                        for (b_idx, item) in chunk.iter().enumerate() {
                            let pt = &prepared_tiles[item.tile_idx];
                            if let Some(rec_line) = ctc_greedy_decode_batch_item(
                                shape,
                                logits,
                                batch_size,
                                b_idx,
                                &self.alphabet,
                                item.tile_rect,
                                item.resized_w,
                                bucket_w,
                                pt.tile,
                                scale_i32,
                                pt.tile.width as i32,
                                pt.tile.height as i32,
                            ) {
                                per_tile_decoded[item.tile_idx].push((item.order, rec_line));
                            }
                        }
                    }
                }
            }

            let mut tile_lines: Vec<Vec<RecognizedLine>> = per_tile_decoded
                .into_iter()
                .map(|mut list| {
                    list.sort_by_key(|(order, _)| *order);
                    list.into_iter().map(|(_, line)| line).collect()
                })
                .collect();

            // Stage 3: Stitch horizontal tiles & merge vertical bands identically to `OcrsBackend`.
            let mut band_results: Vec<Vec<RecognizedLine>> = Vec::with_capacity(plan.bands.len());
            for band in &plan.bands {
                match *band {
                    BandSpec::Single(idx) => {
                        band_results.push(std::mem::take(&mut tile_lines[idx]));
                    }
                    BandSpec::HorizontalPair {
                        left_idx,
                        right_idx,
                        seam_x,
                    } => {
                        let left = std::mem::take(&mut tile_lines[left_idx]);
                        let right = std::mem::take(&mut tile_lines[right_idx]);
                        band_results.push(stitch_horizontal_tile_lines(left, right, seam_x));
                    }
                }
            }

            let mut iter = band_results.into_iter();
            let Some(mut merged) = iter.next() else {
                return Ok(Vec::new());
            };
            for next_band in iter {
                merged = merge_vertical_band_lines(merged, next_band);
            }
            Ok(merged)
        }
    }

    struct PreparedTile {
        tile: Rect,
        tile_w: usize,
        tile_h: usize,
        gray: Zeroizing<Vec<f32>>,
    }

    #[derive(Clone, Copy)]
    struct PendingRecLine {
        tile_idx: usize,
        order: usize,
        tile_rect: Rect,
        resized_w: usize,
    }

    #[derive(Clone, Copy)]
    enum BandSpec {
        Single(usize),
        HorizontalPair {
            left_idx: usize,
            right_idx: usize,
            seam_x: i32,
        },
    }

    struct TilePlan {
        tiles: Vec<Rect>,
        bands: Vec<BandSpec>,
    }

    fn build_tile_plan(clamped: Rect, downscale: u32) -> TilePlan {
        let mut plan = TilePlan {
            tiles: Vec::with_capacity(4),
            bands: Vec::with_capacity(2),
        };

        let mut push_band = |band: Rect| {
            let eff_w = (band.width / downscale).max(1);
            if eff_w > OCRS_MAX_TILE_WIDTH {
                let half_w = band.width / 2;
                let half_overlap = (OCRS_TILE_OVERLAP * downscale) / 2;
                let left_w = (half_w + half_overlap).min(band.width);
                let right_offset = half_w.saturating_sub(half_overlap);
                let right_w = band.width.saturating_sub(right_offset);

                let left_idx = plan.tiles.len();
                plan.tiles
                    .push(Rect::new(band.x, band.y, left_w, band.height));
                let right_idx = plan.tiles.len();
                plan.tiles.push(Rect::new(
                    band.x + right_offset as i32,
                    band.y,
                    right_w,
                    band.height,
                ));
                plan.bands.push(BandSpec::HorizontalPair {
                    left_idx,
                    right_idx,
                    seam_x: band.x + half_w as i32,
                });
            } else {
                let idx = plan.tiles.len();
                plan.tiles.push(band);
                plan.bands.push(BandSpec::Single(idx));
            }
        };

        let eff_h = (clamped.height / downscale).max(1);
        if eff_h > OCRS_MAX_TILE_HEIGHT {
            let half_h = clamped.height / 2;
            let half_v_ov = (OCRS_VERT_OVERLAP * downscale) / 2;
            let top_h = (half_h + half_v_ov).min(clamped.height);
            let bot_offset = half_h.saturating_sub(half_v_ov);
            let bot_h = clamped.height.saturating_sub(bot_offset);

            push_band(Rect::new(clamped.x, clamped.y, clamped.width, top_h));
            push_band(Rect::new(
                clamped.x,
                clamped.y + bot_offset as i32,
                clamped.width,
                bot_h,
            ));
        } else {
            push_band(clamped);
        }

        plan
    }

    #[inline]
    fn select_rec_width_tier(resized_w: usize) -> usize {
        for (idx, &bound) in REC_WIDTH_TIER_BOUNDS.iter().enumerate() {
            if resized_w <= bound {
                return idx;
            }
        }
        REC_WIDTH_TIER_BOUNDS.len()
    }

    /// Patches the ONNX ModelProto's default-domain `opset_import` version from `22..=127`
    /// down to `21` strictly in memory (never modifying the SHA-256-verified file on disk).
    ///
    /// Why: `ocrs` models export with ONNX opset 23 while using only opset <= 18 operators
    /// (`Conv`, `MaxPool`, `GRU`, etc.). In ONNX Runtime's CUDA EP, `MaxPool` is registered for
    /// opset 12..=21 (`ver12_21`), so opset 23 causes all `MaxPool` layers to fall back to CPU
    /// with 20 GPU<->CPU `Memcpy` sync stalls per forward pass. Clamping the in-memory opset header
    /// to 21 unlocks 100% GPU-resident execution (~2.4x faster on RTX 3050).
    fn patch_onnx_opset_for_gpu(raw: &[u8]) -> Option<Vec<u8>> {
        let mut out = raw.to_vec();
        let mut i = 0usize;
        let mut patched = false;

        let read_varint = |b: &[u8], pos: &mut usize| -> Option<u64> {
            let mut val = 0u64;
            let mut shift = 0u32;
            while *pos < b.len() && shift < 64 {
                let byte = b[*pos];
                *pos += 1;
                val |= u64::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    return Some(val);
                }
                shift += 7;
            }
            None
        };

        while i < out.len() {
            let tag = read_varint(&out, &mut i)?;
            let field_num = tag >> 3;
            let wire_type = tag & 7;
            match wire_type {
                0 => {
                    let _ = read_varint(&out, &mut i)?;
                }
                1 => {
                    i = i.checked_add(8)?;
                }
                5 => {
                    i = i.checked_add(4)?;
                }
                2 => {
                    let len = read_varint(&out, &mut i)? as usize;
                    let end = i.checked_add(len)?.min(out.len());
                    if field_num == 8 {
                        // OperatorSetIdProto { field 1: domain (string), field 2: version (int64) }
                        let mut j = i;
                        let mut is_default_domain = true;
                        let mut ver_pos: Option<usize> = None;
                        while j < end {
                            let stag = read_varint(&out, &mut j)?;
                            let sfn = stag >> 3;
                            let swt = stag & 7;
                            match swt {
                                0 => {
                                    let vstart = j;
                                    let val = read_varint(&out, &mut j)?;
                                    if sfn == 2 && val > 21 && val < 128 && j == vstart + 1 {
                                        ver_pos = Some(vstart);
                                    }
                                }
                                2 => {
                                    let slen = read_varint(&out, &mut j)? as usize;
                                    if sfn == 1 && slen > 0 {
                                        is_default_domain = false;
                                    }
                                    j = j.checked_add(slen)?.min(end);
                                }
                                1 => j = j.checked_add(8)?.min(end),
                                5 => j = j.checked_add(4)?.min(end),
                                _ => break,
                            }
                        }
                        if is_default_domain {
                            if let Some(vp) = ver_pos {
                                out[vp] = 21;
                                patched = true;
                            }
                        }
                    }
                    i = end;
                }
                _ => return None,
            }
        }

        patched.then_some(out)
    }

    #[allow(clippy::vec_init_then_push, unused_mut)]
    fn load_session_from_bytes_with_best_ep(
        env: &ort::environment::Environment,
        raw_bytes: &[u8],
        label: &str,
    ) -> Result<(Session, GpuProviderKind), DetectError> {
        let mut candidates: Vec<(GpuProviderKind, ort::ep::ExecutionProviderDispatch)> = Vec::new();

        #[cfg(feature = "gpu-cuda")]
        candidates.push((
            GpuProviderKind::Cuda,
            // Enable Ampere+ TF32 Tensor Cores and Heuristic cuDNN Conv search so dynamic
            // recognition widths never stall running exhaustive per-shape kernel benchmarks.
            ort::ep::CUDA::default()
                .with_tf32(true)
                .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                .build()
                .error_on_failure(),
        ));
        #[cfg(feature = "gpu-coreml")]
        candidates.push((
            GpuProviderKind::CoreMl,
            ort::ep::CoreML::default().build().error_on_failure(),
        ));
        #[cfg(feature = "gpu-directml")]
        candidates.push((
            GpuProviderKind::DirectMl,
            ort::ep::DirectML::default().build().error_on_failure(),
        ));

        let patched_bytes = if !candidates.is_empty() {
            patch_onnx_opset_for_gpu(raw_bytes)
        } else {
            None
        };

        for (kind, ep) in candidates {
            let attempt = if let Some(ref bytes) = patched_bytes {
                Session::builder(env)
                    .and_then(|b| b.with_log_level(LogLevel::Warning).map_err(|e| e.into()))
                    .and_then(|b| {
                        b.with_execution_providers([ep.clone()])
                            .map_err(|e| e.into())
                    })
                    .and_then(|mut b| b.commit_from_memory(bytes))
                    .or_else(|_| {
                        Session::builder(env)
                            .and_then(|b| b.with_log_level(LogLevel::Warning).map_err(|e| e.into()))
                            .and_then(|b| b.with_execution_providers([ep]).map_err(|e| e.into()))
                            .and_then(|mut b| b.commit_from_memory(raw_bytes))
                    })
            } else {
                Session::builder(env)
                    .and_then(|b| b.with_log_level(LogLevel::Warning).map_err(|e| e.into()))
                    .and_then(|b| b.with_execution_providers([ep]).map_err(|e| e.into()))
                    .and_then(|mut b| b.commit_from_memory(raw_bytes))
            };

            match attempt {
                Ok(session) => return Ok((session, kind)),
                Err(err) => {
                    tracing::warn!(
                        provider = kind.as_str(),
                        model = label,
                        error = %err,
                        "GPU execution provider initialization failed; falling back to ONNX Runtime CPU"
                    );
                }
            }
        }

        let cpu_session = Session::builder(env)
            .map_err(|e| DetectError::Ocr(e.to_string()))?
            .with_log_level(LogLevel::Warning)
            .map_err(|e| DetectError::Ocr(e.to_string()))?
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|e| DetectError::Ocr(e.to_string()))?
            .commit_from_memory(raw_bytes)
            .map_err(|e| {
                DetectError::Ocr(format!("ONNX Runtime failed to load {label} model: {e}"))
            })?;

        Ok((cpu_session, GpuProviderKind::OrtCpu))
    }

    fn infer_det_hw(session: &Session) -> Option<(usize, usize)> {
        let input = session.inputs().first()?;
        let shape = input.dtype().tensor_shape()?;
        if shape.len() >= 4 && shape[2] > 0 && shape[3] > 0 {
            Some((shape[2] as usize, shape[3] as usize))
        } else {
            None
        }
    }

    fn infer_rec_h(session: &Session) -> Option<usize> {
        let input = session.inputs().first()?;
        let shape = input.dtype().tensor_shape()?;
        if shape.len() >= 4 && shape[2] > 0 {
            Some(shape[2] as usize)
        } else {
            None
        }
    }

    impl OcrBackend for OrtGpuOcrBackend {
        fn recognize_region(
            &self,
            frame: &Frame,
            region: Rect,
        ) -> Result<Vec<RecognizedLine>, DetectError> {
            let Some(clamped) = region.clamp_to(frame.width(), frame.height()) else {
                return Ok(Vec::new());
            };
            if clamped.width < 8 || clamped.height < 8 {
                return Ok(Vec::new());
            }

            // Match `OcrsBackend`: native 1x resolution up to 1440p/2560w, 2x downscale on 4K+,
            // and 2x2 overlapping tiles so text detection stays near 1:1 pixel resolution.
            let downscale = select_ocrs_downscale(clamped.width, clamped.height);
            let plan = build_tile_plan(clamped, downscale);
            self.recognize_tiled_plan(frame, &plan, downscale)
        }

        fn name(&self) -> &str {
            self.provider.as_str()
        }
    }

    /// Converts packed RGB bytes to `ocrs`-exact normalized grayscale (`[-0.5, +0.5]`)
    /// using ITU BT.601 weights (`0.299, 0.587, 0.114`).
    fn rgb_to_ocrs_gray(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
        const W_R: f32 = 0.299 / 255.0;
        const W_G: f32 = 0.587 / 255.0;
        const W_B: f32 = 0.114 / 255.0;

        let mut out = Vec::with_capacity(width * height);
        for px in rgb.as_chunks::<3>().0 {
            out.push(
                BLACK_VALUE
                    + f32::from(px[0]) * W_R
                    + f32::from(px[1]) * W_G
                    + f32::from(px[2]) * W_B,
            );
        }
        out
    }

    /// Bilinearly samples a 2D f32 buffer with half-pixel centers (`align_corners = false`),
    /// returning `pad_val` if an index is out of range.
    #[inline]
    fn sample_bilinear_padded(
        src: &[f32],
        src_stride: usize,
        src_w: usize,
        src_h: usize,
        sx: f32,
        sy: f32,
        pad_val: f32,
    ) -> f32 {
        let sx = sx.clamp(0.0, (src_w.saturating_sub(1)) as f32);
        let sy = sy.clamp(0.0, (src_h.saturating_sub(1)) as f32);
        let x0 = sx.floor() as usize;
        let y0 = sy.floor() as usize;
        let x1 = (x0 + 1).min(src_w.saturating_sub(1));
        let y1 = (y0 + 1).min(src_h.saturating_sub(1));
        let fx = sx - x0 as f32;
        let fy = sy - y0 as f32;

        let get =
            |x: usize, y: usize| -> f32 { src.get(y * src_stride + x).copied().unwrap_or(pad_val) };
        let v00 = get(x0, y0);
        let v10 = get(x1, y0);
        let v01 = get(x0, y1);
        let v11 = get(x1, y1);

        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        top + (bot - top) * fy
    }

    /// Preprocesses a normalized grayscale tile for `text-detection.onnx` matching `ocrs 0.14`:
    /// pads bottom/right with `BLACK_VALUE` (`-0.5`) if smaller than `dst_w x dst_h`,
    /// then bilinearly resizes `[padded_h, padded_w]` -> `[dst_h, dst_w]`.
    fn preprocess_det_ocrs(
        gray: &[f32],
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
    ) -> Vec<f32> {
        let padded_w = src_w.max(dst_w);
        let padded_h = src_h.max(dst_h);
        let mut out = vec![BLACK_VALUE; dst_w * dst_h];

        let scale_x = padded_w as f32 / dst_w.max(1) as f32;
        let scale_y = padded_h as f32 / dst_h.max(1) as f32;

        let active_dst_h = if src_h < dst_h { src_h } else { dst_h };
        let active_dst_w = if src_w < dst_w { src_w } else { dst_w };

        for dy in 0..active_dst_h {
            let sy = if padded_h == dst_h {
                dy as f32
            } else {
                (dy as f32 + 0.5) * scale_y - 0.5
            };
            let dst_row = dy * dst_w;
            for dx in 0..active_dst_w {
                let sx = if padded_w == dst_w {
                    dx as f32
                } else {
                    (dx as f32 + 0.5) * scale_x - 0.5
                };
                out[dst_row + dx] =
                    sample_bilinear_padded(gray, src_w, src_w, src_h, sx, sy, BLACK_VALUE);
            }
        }

        out
    }

    /// Bilinearly resizes the unpadded `[active_det_h, active_det_w]` probability mask back to
    /// `[tile_h, tile_w]`, matching `ocrs 0.14` `TextDetector::detect_text_pixels`.
    fn resize_probs_to_tile(
        raw_probs: &[f32],
        det_stride_w: usize,
        active_det_w: usize,
        active_det_h: usize,
        tile_w: usize,
        tile_h: usize,
    ) -> Vec<f32> {
        if active_det_w == tile_w && active_det_h == tile_h && det_stride_w == tile_w {
            return raw_probs[..tile_w * tile_h].to_vec();
        }
        let mut out = vec![0.0f32; tile_w * tile_h];
        let scale_x = active_det_w as f32 / tile_w.max(1) as f32;
        let scale_y = active_det_h as f32 / tile_h.max(1) as f32;

        for ty in 0..tile_h {
            let sy = if active_det_h == tile_h {
                ty as f32
            } else {
                (ty as f32 + 0.5) * scale_y - 0.5
            };
            let row = ty * tile_w;
            for tx in 0..tile_w {
                let sx = if active_det_w == tile_w {
                    tx as f32
                } else {
                    (tx as f32 + 0.5) * scale_x - 0.5
                };
                out[row + tx] = sample_bilinear_padded(
                    raw_probs,
                    det_stride_w,
                    active_det_w,
                    active_det_h,
                    sx,
                    sy,
                    0.0,
                );
            }
        }
        out
    }

    /// Bilinearly resizes a line crop from `gray_tile` into `dst` (stride `dst_stride`, active width `dst_w`, height `dst_h`).
    #[allow(clippy::too_many_arguments)]
    fn bilinear_crop_into(
        gray_tile: &[f32],
        tile_w: usize,
        tile_h: usize,
        crop: Rect,
        dst: &mut [f32],
        dst_stride: usize,
        dst_w: usize,
        dst_h: usize,
    ) {
        let rx = crop.x.max(0) as usize;
        let ry = crop.y.max(0) as usize;
        let rw = (crop.width as usize).min(tile_w.saturating_sub(rx)).max(1);
        let rh = (crop.height as usize).min(tile_h.saturating_sub(ry)).max(1);

        let scale_x = rw as f32 / dst_w.max(1) as f32;
        let scale_y = rh as f32 / dst_h.max(1) as f32;

        for dy in 0..dst_h {
            let sy = ry as f32 + ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (rh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(ry + rh - 1);
            let fy = sy - y0 as f32;
            let row0 = y0 * tile_w;
            let row1 = y1 * tile_w;
            let dst_row = dy * dst_stride;

            for dx in 0..dst_w {
                let sx =
                    rx as f32 + ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (rw - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(rx + rw - 1);
                let fx = sx - x0 as f32;

                let v00 = gray_tile[row0 + x0];
                let v10 = gray_tile[row0 + x1];
                let v01 = gray_tile[row1 + x0];
                let v11 = gray_tile[row1 + x1];
                let top = v00 + (v10 - v00) * fx;
                let bot = v01 + (v11 - v01) * fx;
                dst[dst_row + dx] = top + (bot - top) * fy;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_text_boxes(
        probs: &[f32],
        stride_w: usize,
        active_w: usize,
        active_h: usize,
        threshold: f32,
        expand_x: usize,
        expand_y_top: usize,
        expand_y_bot: usize,
        min_area: u32,
    ) -> Vec<Rect> {
        let mut visited = vec![false; active_w * active_h];
        let mut boxes = Vec::new();
        let mut queue = VecDeque::new();

        for y in 0..active_h {
            for x in 0..active_w {
                let v_idx = y * active_w + x;
                let p_idx = y * stride_w + x;
                if visited[v_idx] || probs[p_idx] <= threshold {
                    continue;
                }
                visited[v_idx] = true;
                queue.push_back((x, y));

                let mut min_x = x;
                let mut max_x = x;
                let mut min_y = y;
                let mut max_y = y;
                let mut count = 0usize;

                while let Some((cx, cy)) = queue.pop_front() {
                    count += 1;
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);

                    let neighbors = [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ];
                    for (nx, ny) in neighbors {
                        if nx < active_w && ny < active_h {
                            let nv_idx = ny * active_w + nx;
                            let np_idx = ny * stride_w + nx;
                            if !visited[nv_idx] && probs[np_idx] > threshold {
                                visited[nv_idx] = true;
                                queue.push_back((nx, ny));
                            }
                        }
                    }
                }

                let x0 = min_x.saturating_sub(expand_x);
                let y0 = min_y.saturating_sub(expand_y_top);
                let x1 = (max_x + expand_x + 1).min(active_w);
                let y1 = (max_y + expand_y_bot + 1).min(active_h);
                let bw = x1.saturating_sub(x0) as u32;
                let bh = y1.saturating_sub(y0) as u32;
                if count >= 4 && bw >= 4 && bh >= 4 && bw.saturating_mul(bh) >= min_area {
                    boxes.push(Rect::new(x0 as i32, y0 as i32, bw, bh));
                }
            }
        }
        boxes
    }

    fn group_words_into_lines(mut words: Vec<Rect>) -> Vec<Rect> {
        words.sort_by_key(|r| (r.x, r.y));
        let mut lines: Vec<Rect> = Vec::new();
        for w in words {
            let mut best_line: Option<(usize, i32)> = None;
            for (idx, line) in lines.iter().enumerate() {
                let v_overlap = (line.bottom().min(w.bottom()) - line.y.max(w.y)).max(0);
                let min_h = (line.height.min(w.height) as i32).max(1);
                if v_overlap * 2 < min_h {
                    continue;
                }
                let h_gap = (w.x - line.right()).max(line.x - w.right()).max(0);
                let max_h_gap = (line.height.max(w.height) as i32).saturating_mul(3).max(24);
                if h_gap <= max_h_gap {
                    match best_line {
                        Some((_, best_gap)) if h_gap < best_gap => best_line = Some((idx, h_gap)),
                        None => best_line = Some((idx, h_gap)),
                        _ => {}
                    }
                }
            }
            if let Some((idx, _)) = best_line {
                lines[idx] = lines[idx].union(&w);
            } else {
                lines.push(w);
            }
        }
        lines.sort_by_key(|r| (r.y, r.x));
        lines
    }

    /// CTC greedy decoder supporting batched `[seq_len, batch, classes]` outputs from
    /// `text-recognition.onnx` (and single-item `[1, seq_len, classes]` tensors),
    /// matching `ocrs 0.14` `text_lines_from_recognition_results` coordinate mapping.
    #[allow(clippy::too_many_arguments)]
    fn ctc_greedy_decode_batch_item(
        shape: &ort::value::Shape,
        logits: &[f32],
        batch_size: usize,
        batch_idx: usize,
        alphabet: &[char],
        tile_line_rect: Rect,
        resized_w: usize,
        bucket_w: usize,
        tile: Rect,
        scale_i32: i32,
        max_src_w: i32,
        max_src_h: i32,
    ) -> Option<RecognizedLine> {
        if shape.len() != 3 || batch_size == 0 || batch_idx >= batch_size {
            return None;
        }
        let d0 = shape[0].max(0) as usize;
        let d1 = shape[1].max(0) as usize;
        let classes = shape[2].max(0) as usize;
        if classes < 2 {
            return None;
        }

        // Standard `ocrs` output is `[seq_len, batch, classes]`; also accept `[1, seq_len, classes]` for batch=1.
        let (seq_len, seq_major) = if batch_size == 1 && d0 == 1 && d1 > 1 {
            (d1, false)
        } else if d1 == batch_size {
            (d0, true)
        } else if d0 == batch_size {
            (d1, false)
        } else {
            return None;
        };

        if seq_len == 0 || logits.len() < seq_len * batch_size * classes {
            return None;
        }

        let mut emitted: Vec<(usize, char)> = Vec::new();
        let mut prev_label = 0usize;

        for t in 0..seq_len {
            let row_start = if seq_major {
                (t * batch_size + batch_idx) * classes
            } else {
                (batch_idx * seq_len + t) * classes
            };
            let row = &logits[row_start..row_start + classes];
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = c;
                }
            }
            if best_idx != 0 && best_idx != prev_label {
                if let Some(&ch) = alphabet.get(best_idx - 1) {
                    emitted.push((t, ch));
                }
            }
            prev_label = best_idx;
        }

        if emitted.is_empty() {
            return None;
        }

        // Exact `ocrs 0.14` X-coordinate projection accounting for right-side batch padding.
        let downsample_factor = (bucket_w as f32 / seq_len as f32).round().max(1.0);
        let x_scale_factor = tile_line_rect.width as f32 / resized_w.max(1) as f32;

        let line_top = (tile_line_rect.y.max(0) * scale_i32).min(max_src_h.saturating_sub(1));
        let line_bot =
            (tile_line_rect.bottom().max(tile_line_rect.y.max(0)) * scale_i32).min(max_src_h);
        let full_y = tile.y + line_top;
        let full_h = (line_bot - line_top).max(scale_i32) as u32;

        let mut chars = Vec::with_capacity(emitted.len());
        for (i, &(t, ch)) in emitted.iter().enumerate() {
            let start_x_resized = t as f32 * downsample_factor;
            let end_x_resized = if let Some(&(next_t, _)) = emitted.get(i + 1) {
                next_t as f32 * downsample_factor
            } else {
                resized_w as f32
            };

            let tile_start_x = tile_line_rect.x + (start_x_resized * x_scale_factor) as i32;
            // Ignore spurious predictions emitted in the right-padded region of the batch.
            if tile_start_x >= tile_line_rect.right() {
                continue;
            }
            let tile_end_x = (tile_line_rect.x + (end_x_resized * x_scale_factor) as i32)
                .min(tile_line_rect.right())
                .max(tile_start_x + 1);

            let left = (tile_start_x.max(0) * scale_i32).min(max_src_w.saturating_sub(1));
            let right = (tile_end_x.max(tile_start_x.max(0)) * scale_i32).min(max_src_w);
            let full_rect = Rect::new(
                tile.x + left,
                full_y,
                (right - left).max(scale_i32) as u32,
                full_h,
            );

            chars.push(RecognizedChar {
                ch,
                rect: full_rect,
            });
        }

        // Zeroize temporary decoded character buffer before returning.
        for (t, ch) in &mut emitted {
            t.zeroize();
            *ch = '\0';
            std::hint::black_box(&*ch);
        }
        emitted.clear();

        RecognizedLine::from_chars(chars)
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    mod tests {
        use super::*;

        #[test]
        fn preprocess_det_ocrs_pads_without_vertical_stretch_for_wide_strips() {
            let gray = vec![0.5f32; 1000 * 120];
            let buf = preprocess_det_ocrs(&gray, 1000, 120, 600, 800);
            assert_eq!(buf.len(), 600 * 800);
            assert!(buf[10 * 600 + 10] > 0.4);
            assert!(buf[119 * 600 + 599] > 0.4);
            assert!(buf[120 * 600 + 10] < -0.4);
            assert!(buf[500 * 600 + 10] < -0.4);
        }

        #[test]
        fn group_words_keeps_side_by_side_split_panes_separate() {
            let words = vec![
                Rect::new(20, 100, 60, 16),
                Rect::new(90, 100, 50, 16),
                Rect::new(500, 100, 70, 16),
            ];
            let lines = group_words_into_lines(words);
            assert_eq!(lines.len(), 2, "split panes should not merge: {lines:?}");
            assert_eq!(lines[0], Rect::new(20, 100, 120, 16));
            assert_eq!(lines[1], Rect::new(500, 100, 70, 16));
        }

        #[test]
        fn extract_text_boxes_preserves_thin_strokes() {
            let w = 40usize;
            let h = 20usize;
            let mut probs = vec![0.0f32; w * h];
            for y in 5..7 {
                for x in 5..20 {
                    probs[y * w + x] = 0.9;
                }
            }
            let boxes = extract_text_boxes(&probs, w, w, h, 0.2, 3, 4, 3, 100);
            assert_eq!(boxes.len(), 1);
            assert!(boxes[0].width >= 15);
        }

        #[test]
        fn patch_onnx_opset_clamps_default_domain_23_to_21() {
            // Minimal ModelProto with field 8 (opset_import): { field 2 (version) = 23 }.
            let raw = vec![0x42, 0x02, 0x10, 23];
            let patched = patch_onnx_opset_for_gpu(&raw).unwrap();
            assert_eq!(patched, vec![0x42, 0x02, 0x10, 21]);
            // Already opset 21 -> no patch needed.
            assert!(patch_onnx_opset_for_gpu(&patched).is_none());
        }

        #[test]
        fn ctc_greedy_decode_batch_ignores_right_padding_and_maps_spans() {
            let alphabet: Vec<char> = OCRS_ALPHABET.chars().collect();
            let classes = alphabet.len() + 1;
            let seq_len = 32usize;
            let batch_size = 2usize;
            let mut logits = vec![-10.0f32; seq_len * batch_size * classes];
            for t in 0..seq_len {
                for b in 0..batch_size {
                    logits[(t * batch_size + b) * classes] = 5.0;
                }
            }
            let a_cls = alphabet.iter().position(|&c| c == 'A').unwrap() + 1;
            let b_cls = alphabet.iter().position(|&c| c == 'B').unwrap() + 1;
            let z_cls = alphabet.iter().position(|&c| c == 'Z').unwrap() + 1;

            for (t, cls) in [(2usize, a_cls), (8, b_cls), (20, z_cls)] {
                let base = (t * batch_size + 1) * classes;
                logits[base] = -10.0;
                logits[base + cls] = 10.0;
            }

            let shape = ort::value::Shape::new([seq_len as i64, batch_size as i64, classes as i64]);
            let tile = Rect::new(100, 200, 400, 200);
            let line = ctc_greedy_decode_batch_item(
                &shape,
                &logits,
                batch_size,
                1,
                &alphabet,
                Rect::new(10, 20, 128, 20),
                128,
                256,
                tile,
                1,
                400,
                200,
            )
            .unwrap();
            assert_eq!(line.text(), "AB", "padding prediction 'Z' must be ignored");
            assert_eq!(line.chars[0].rect.x, 100 + 10 + 16);
            assert_eq!(line.chars[0].rect.width, 48);
            assert_eq!(line.chars[1].rect.x, 100 + 10 + 64);
            assert_eq!(line.chars[1].rect.width, 64);
        }

        #[test]
        #[ignore]
        fn bench_cuda_vs_cpu_warm() {
            let models_dir = crate::default_models_dir();
            let det_path = models_dir.join("text-detection.onnx");
            let rec_path = models_dir.join("text-recognition.onnx");
            let rgba_path = std::env::var("DOBLUR_BENCH_RGBA").expect("DOBLUR_BENCH_RGBA env var");
            let raw = std::fs::read(&rgba_path).expect("read raw rgba");
            let frame = Frame::from_rgba(1920, 1080, raw, 1).expect("frame");
            let full = Rect::new(0, 0, 1920, 1080);

            let gpu = OrtGpuOcrBackend::load_from_files(&det_path, &rec_path).expect("load gpu");
            let t0 = std::time::Instant::now();
            let gpu_lines = gpu.recognize_region(&frame, full).expect("gpu cold");
            let gpu_cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut gpu_warm = Vec::new();
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let _ = gpu.recognize_region(&frame, full).expect("gpu warm");
                gpu_warm.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let gpu_warm_avg = gpu_warm.iter().sum::<f64>() / gpu_warm.len() as f64;
            println!(
                "GPU ({}): cold={gpu_cold_ms:.1} ms, warm_avg={gpu_warm_avg:.1} ms (runs={gpu_warm:.1?}), lines={}",
                gpu.name(),
                gpu_lines.len()
            );

            // Also benchmark a realistic 1920x160 dirty band (typing/scrolling in an editor)
            let band = Rect::new(0, 100, 1920, 160);
            let _ = gpu.recognize_region(&frame, band).expect("band warm");
            let mut band_runs = Vec::new();
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let _ = gpu.recognize_region(&frame, band).expect("band");
                band_runs.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let band_avg = band_runs.iter().sum::<f64>() / band_runs.len() as f64;
            println!(
                "GPU ({}) 1920x160 dirty-band warm_avg={band_avg:.1} ms",
                gpu.name()
            );

            #[cfg(feature = "ocr")]
            {
                let cpu = crate::OcrsBackend::load_from_files(&det_path, &rec_path).expect("cpu");
                let tc0 = std::time::Instant::now();
                let _ = cpu.recognize_region(&frame, full).expect("cpu cold");
                let cpu_cold_ms = tc0.elapsed().as_secs_f64() * 1000.0;
                let mut cpu_warm = Vec::new();
                for _ in 0..3 {
                    let t = std::time::Instant::now();
                    let _ = cpu.recognize_region(&frame, full).expect("cpu warm");
                    cpu_warm.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                let cpu_warm_avg = cpu_warm.iter().sum::<f64>() / cpu_warm.len() as f64;
                println!("CPU (ocrs): cold={cpu_cold_ms:.1} ms, warm_avg={cpu_warm_avg:.1} ms");

                let _ = cpu.recognize_region(&frame, band).expect("cpu band warm");
                let mut cpu_band = Vec::new();
                for _ in 0..3 {
                    let t = std::time::Instant::now();
                    let _ = cpu.recognize_region(&frame, band).expect("cpu band");
                    cpu_band.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                let cpu_band_avg = cpu_band.iter().sum::<f64>() / cpu_band.len() as f64;
                println!("CPU (ocrs) 1920x160 dirty-band warm_avg={cpu_band_avg:.1} ms");
            }
        }
    }
}

#[cfg(feature = "gpu-ocr")]
pub use enabled::OrtGpuOcrBackend;

/// Zero-cost stub when compiled without `--features gpu-ocr`.
#[cfg(not(feature = "gpu-ocr"))]
#[derive(Debug)]
pub struct OrtGpuOcrBackend;

#[cfg(not(feature = "gpu-ocr"))]
impl OrtGpuOcrBackend {
    /// Returns an actionable error explaining how to compile with GPU OCR acceleration.
    pub fn from_model_dir_verified(_models_dir: &Path) -> Result<Self, DetectError> {
        Err(DetectError::Ocr(
            "doblur was built without `--features gpu-ocr` (rebuild with `--features gpu-cuda`, `--features gpu-coreml`, or `--features gpu-directml`)".to_string(),
        ))
    }

    /// Returns an actionable error explaining how to compile with GPU OCR acceleration.
    pub fn load_from_bytes(_det_bytes: &[u8], _rec_bytes: &[u8]) -> Result<Self, DetectError> {
        Err(DetectError::Ocr(
            "doblur was built without `--features gpu-ocr` (rebuild with `--features gpu-cuda`, `--features gpu-coreml`, or `--features gpu-directml`)".to_string(),
        ))
    }

    /// Returns an actionable error explaining how to compile with GPU OCR acceleration.
    pub fn load_from_files(
        _detection_model_path: &Path,
        _recognition_model_path: &Path,
    ) -> Result<Self, DetectError> {
        Err(DetectError::Ocr(
            "doblur was built without `--features gpu-ocr` (rebuild with `--features gpu-cuda`, `--features gpu-coreml`, or `--features gpu-directml`)".to_string(),
        ))
    }

    /// Returns the fallback execution provider kind.
    pub fn provider(&self) -> GpuProviderKind {
        GpuProviderKind::OrtCpu
    }
}

#[cfg(not(feature = "gpu-ocr"))]
impl OcrBackend for OrtGpuOcrBackend {
    fn recognize_region(
        &self,
        _frame: &Frame,
        _region: Rect,
    ) -> Result<Vec<RecognizedLine>, DetectError> {
        Ok(Vec::new())
    }

    fn name(&self) -> &str {
        "gpu-ocr-disabled"
    }
}
