use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use doblur_core::{DetectionCategory, Frame, FrameDetector, PanicController, RedactionEngine};
use doblur_detect::{
    default_models_dir, render_synthetic_terminal_frame, verify_all_models, BitmapOcrBackend,
    LayeredDetector, ModelVerificationState, SecretClassifier,
};
use doblur_platform::run_platform_diagnostics;
use zeroize::Zeroizing;

use crate::config::{default_config_path, AppConfig, MaskStyleArg, ProfileName, MAX_CONFIG_BYTES};
use crate::session::build_live_detector;

/// Executes `doblur doctor`: checks OS capture permissions, window inspection, local OCR
/// model integrity (SHA-256), virtual camera readiness, and runs an offline redaction benchmark.
pub fn run_doctor(config_path: Option<&Path>) -> Result<()> {
    println!("=== doblur doctor ===\n");

    let cfg_path = config_path
        .map(Path::to_path_buf)
        .unwrap_or_else(default_config_path);
    println!(
        "[Config]  {} ({})",
        cfg_path.display(),
        if cfg_path.exists() {
            "loaded"
        } else {
            "using built-in defaults; run `doblur config init` to customize"
        }
    );

    let diag = run_platform_diagnostics();
    println!("[OS]      {} ({})", diag.os, diag.display_session);
    println!(
        "[Capture] {} — {}",
        if diag.capture_ok { "OK" } else { "WARN" },
        diag.capture_detail
    );
    for mon in &diag.monitor_summary {
        println!("          • {mon}");
    }
    println!(
        "[Windows] {} — {}",
        if diag.window_inspector_ok {
            "OK"
        } else {
            "WARN"
        },
        diag.window_inspector_detail
    );

    // Local OCR model verification (SHA-256)
    let models_dir = default_models_dir();
    println!(
        "[OCR]     GPU Acceleration: {}",
        if doblur_detect::gpu_ocr_compiled() {
            "ENABLED (ONNX Runtime CUDA/CoreML/DirectML with CPU fallback)"
        } else {
            "CPU (`ocrs`/`rten`) — rebuild with `--features gpu-cuda` / `gpu-coreml` / `gpu-directml` for GPU"
        }
    );
    println!("[Models]  Directory: {}", models_dir.display());
    let model_checks = verify_all_models(&models_dir)?;
    let mut all_models_ok = true;
    for res in &model_checks {
        let status = match &res.state {
            ModelVerificationState::Verified => "OK (SHA-256 verified)".to_string(),
            ModelVerificationState::Missing => {
                all_models_ok = false;
                "MISSING (run `doblur models download`)".to_string()
            }
            ModelVerificationState::ChecksumMismatch { actual } => {
                all_models_ok = false;
                format!(
                    "CORRUPTED (expected {}, got {}; run `doblur models download --force`)",
                    &res.spec.sha256[..12],
                    &actual[..12.min(actual.len())]
                )
            }
        };
        println!("          • {}: {}", res.spec.filename, status);
    }

    println!(
        "[VCam]    {} — {}",
        if diag.virtualcam_ready { "OK" } else { "INFO" },
        diag.virtualcam_detail
    );
    if !diag.virtualcam_ready {
        println!(
            "          {}",
            diag.virtualcam_setup_hint.replace('\n', "\n          ")
        );
    }

    // Run local offline redaction latency benchmark (zero network, zero display needed).
    println!("\n[Benchmark] Running local redaction pipeline benchmark (1280x720)...");
    let sample_key = format!("sk-proj-{}", "AbCdEfGhIjKlMnOpQrStUvWxYz012345");
    let env_line = format!("OPENAI_API_KEY={sample_key}");
    let frame1 = render_synthetic_terminal_frame(
        1280,
        720,
        &[
            env_line.as_str(),
            "DATABASE_URL=postgres://admin:secretPass99@prod.db:5432/app",
            "const PORT: u16 = 8080;",
        ],
        2,
    )?;
    let frame2 = frame1.clone_frame();

    let cfg = AppConfig::load(config_path)?;
    let detector = Arc::new(LayeredDetector::new(
        SecretClassifier::new(cfg.build_secret_rules())?,
        Some(Arc::new(BitmapOcrBackend::new(2))),
        None,
    ));
    let pipeline_cfg = cfg.build_pipeline_config(1280, 720, None, None, false);
    let mut engine = RedactionEngine::new(detector, pipeline_cfg, PanicController::default());

    let t1 = Instant::now();
    let out1 = engine.process_frame(frame1, &[]);
    let cold_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let out2 = engine.process_frame(frame2, &[]);
    let warm_ms = t2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "          • Cold full-frame scan:  {cold_ms:.2} ms ({} secret region(s) redacted, {}/{} dirty tiles)",
        out1.metadata.redaction_count, out1.metadata.dirty_tiles, out1.metadata.total_tiles
    );
    println!(
        "          • Static dirty-tile hit: {warm_ms:.2} ms ({} cached box(es) retained, {}/{} dirty tiles)",
        out2.metadata.retained_clean_boxes, out2.metadata.dirty_tiles, out2.metadata.total_tiles
    );

    if !all_models_ok {
        println!("\nNext step: run `doblur models download` to install verified local neural OCR models.");
    } else {
        println!("\nAll local security components verified and ready.");
    }
    Ok(())
}

/// Executes `doblur test-image <input.png> <output.png>` offline without requiring a display.
pub fn run_test_image(
    input_path: &Path,
    output_path: &Path,
    config_path: Option<&Path>,
    profile: Option<ProfileName>,
    mask_override: Option<MaskStyleArg>,
    force_bitmap_ocr: bool,
) -> Result<()> {
    let mut cfg = AppConfig::load(config_path)?;
    if let Some(p) = profile {
        cfg.apply_profile(p);
    }

    let img = image::open(input_path)
        .with_context(|| format!("failed to open input image {}", input_path.display()))?
        .into_rgba8();
    let (w, h) = img.dimensions();
    let frame = Frame::from_rgba(w, h, img.into_raw(), 1)?;

    // Use real verified `ocrs` models if installed; fail closed if weights are corrupted/tampered,
    // and only fall back to `BitmapOcrBackend` when requested or when models are not yet downloaded.
    let models_verified = if force_bitmap_ocr {
        false
    } else {
        let checks = verify_all_models(&default_models_dir())?;
        for check in &checks {
            if let ModelVerificationState::ChecksumMismatch { actual } = &check.state {
                anyhow::bail!(
                    "FAIL-CLOSED: local OCR model `{}` failed SHA-256 verification (expected {}, got {}). Run `doblur models download --force` to repair.",
                    check.spec.filename,
                    check.spec.sha256,
                    actual
                );
            }
        }
        checks
            .iter()
            .all(|c| c.state == ModelVerificationState::Verified)
    };

    let use_bitmap = force_bitmap_ocr || !models_verified;
    if use_bitmap && !force_bitmap_ocr {
        eprintln!(
            "Note: local neural OCR models not installed yet; using built-in 5x7 bitmap OCR fallback.\n      Run `doblur models download` for full neural OCR on arbitrary desktop screenshots."
        );
    }

    let built = build_live_detector(&cfg, use_bitmap)?;
    let detector: Arc<dyn FrameDetector> = built.detector;
    let mut pipeline_cfg = cfg.build_pipeline_config(w, h, mask_override, None, false);
    // Allow generous timeout for cold single-image CLI runs (debug builds of neural OCR can take >250 ms).
    pipeline_cfg.detect_timeout = std::time::Duration::from_secs(30);

    if let Some(warning) = pipeline_cfg.mask_style.security_warning() {
        eprintln!("{warning}");
    }

    let mut engine = RedactionEngine::new(detector, pipeline_cfg, PanicController::default());
    let output = engine.process_frame(frame, &[]);

    let out_img = image::RgbaImage::from_raw(
        output.frame.width(),
        output.frame.height(),
        output.frame.as_slice().to_vec(),
    )
    .context("failed to assemble output RGBA image")?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    out_img.save(output_path).with_context(|| {
        format!(
            "failed to save redacted output to {}",
            output_path.display()
        )
    })?;

    println!(
        "Redacted {} -> {} ({}x{}, {} region(s) masked in {:.2} ms, fail_closed={})",
        input_path.display(),
        output_path.display(),
        w,
        h,
        output.metadata.redaction_count,
        output.metadata.detect_latency_ms,
        output.metadata.fail_closed
    );
    for (idx, b) in output.boxes.iter().enumerate() {
        println!(
            "  [{idx}] {:?} at ({}, {}, {}x{}) conf={:.2}",
            b.category, b.rect.x, b.rect.y, b.rect.width, b.rect.height, b.confidence
        );
    }

    Ok(())
}

/// Privacy-safe summary produced by `doblur test-text` (contains only redacted text & counts).
#[derive(Debug, Clone)]
pub struct TestTextReport {
    pub redacted: String,
    pub total_matches: usize,
    pub category_counts: Vec<(DetectionCategory, usize)>,
}

/// Builds a built-in synthetic multi-secret canary payload for `doblur test-text --canary`.
///
/// All synthetic tokens are constructed via `concat!()` so static repository scanners never
/// flag them as live credentials, and the buffer is wrapped in `Zeroizing<String>`.
pub fn build_canary_text() -> Zeroizing<String> {
    let lines = [
        concat!(
            "OPENAI_API_KEY=",
            "sk-proj-",
            "AbCdEfGhIjKlMnOpQrStUvWxYz012345"
        ),
        concat!("AWS_ACCESS_KEY_ID=", "AKIA", "IOSFODNN7EXAMPLE"),
        concat!(
            "GITHUB_TOKEN=",
            "ghp_",
            "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789"
        ),
        concat!(
            "JWT=",
            "eyJhbGciOiJIUzI1NiJ9.",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0.",
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        ),
        concat!(
            "DATABASE_URL=postgres://",
            "admin:superSecretPass99",
            "@db.prod.internal:5432/app"
        ),
        "Contact: alice.dev@example.com",
        concat!("Card: ", "4111-1111-", "1111-1111"),
        concat!("-----BEGIN RSA ", "PRIVATE KEY-----"),
        "const SAFE_PORT: u16 = 8080;",
    ];
    Zeroizing::new(lines.join("\n"))
}

/// Evaluates `input` using `SecretClassifier` + `LayeredDetector::scan_text_redacted` and returns
/// ONLY the redacted output and per-category hit counts (never echoes raw secret spans).
pub fn evaluate_text_redaction(input: &str, cfg: &AppConfig) -> Result<TestTextReport> {
    let classifier = SecretClassifier::new(cfg.build_secret_rules())?;
    let detector = LayeredDetector::new(classifier, None, None);
    let (redacted, matched_categories) = detector.scan_text_redacted(input);

    let mut counts_by_idx = [0usize; DetectionCategory::ALL.len()];
    for cat in &matched_categories {
        if let Some(slot) = counts_by_idx.get_mut(cat.index()) {
            *slot = slot.saturating_add(1);
        }
    }
    let category_counts: Vec<(DetectionCategory, usize)> = DetectionCategory::ALL
        .iter()
        .copied()
        .filter_map(|cat| {
            let n = counts_by_idx[cat.index()];
            (n > 0).then_some((cat, n))
        })
        .collect();

    Ok(TestTextReport {
        redacted,
        total_matches: matched_categories.len(),
        category_counts,
    })
}

/// Executes `doblur test-text`: tests secret classification rules on synthetic canary, stdin, or
/// CLI text, printing ONLY redacted output and per-category counts.
pub fn run_test_text(
    config_path: Option<&Path>,
    profile: Option<ProfileName>,
    canary: bool,
    from_stdin: bool,
    expect_redacted: bool,
    text: Option<String>,
) -> Result<()> {
    let mut cfg = AppConfig::load(config_path)?;
    if let Some(p) = profile {
        cfg.apply_profile(p);
    }

    let input: Zeroizing<String> = if canary {
        build_canary_text()
    } else if from_stdin {
        let mut buf = Zeroizing::new(Vec::new());
        io::stdin()
            .lock()
            .take(MAX_CONFIG_BYTES + 1)
            .read_to_end(&mut buf)
            .context("failed to read input from stdin")?;
        if buf.len() as u64 > MAX_CONFIG_BYTES {
            anyhow::bail!("stdin input exceeds maximum allowed size of 1 MiB");
        }
        let s = String::from_utf8(std::mem::take(&mut *buf))
            .context("stdin input is not valid UTF-8")?;
        Zeroizing::new(s)
    } else if let Some(raw) = text {
        Zeroizing::new(raw)
    } else {
        anyhow::bail!("provide TEXT, `--canary`, or `--stdin`")
    };

    let report = evaluate_text_redaction(&input, &cfg)?;
    // Explicitly drop `input` before printing so raw secret text is zeroized immediately.
    drop(input);

    println!("{}", report.redacted);
    if report.category_counts.is_empty() {
        println!(
            "\nSummary (profile={}): 0 secret(s) redacted",
            cfg.active_profile.as_str()
        );
    } else {
        let breakdown: Vec<String> = report
            .category_counts
            .iter()
            .map(|(cat, count)| format!("{cat:?}: {count}"))
            .collect();
        println!(
            "\nSummary (profile={}): {} secret(s) redacted [{}]",
            cfg.active_profile.as_str(),
            report.total_matches,
            breakdown.join(", ")
        );
    }

    if expect_redacted && report.total_matches == 0 {
        anyhow::bail!(
            "expected at least one secret to be redacted (`--expect-redacted`), but matched 0"
        );
    }
    Ok(())
}
