use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use sha2::{Digest, Sha256};

use crate::error::DetectError;

/// Descriptor for a locally stored ML model with a pinned SHA-256 digest.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub approx_bytes: u64,
}

/// Official `ocrs` local text-detection ONNX model (2.5 MB).
pub const OCR_DETECTION_MODEL: ModelSpec = ModelSpec {
    name: "ocrs-text-detection",
    filename: "text-detection.onnx",
    url: "https://ocrs-models.s3-accelerate.amazonaws.com/text-detection.onnx",
    sha256: "a917b23dbd9524b465df7e922641b3ff2981623df4ded5a0234004ef2fee7cfe",
    approx_bytes: 2_499_479,
};

/// Official `ocrs` local text-recognition ONNX model (9.7 MB).
pub const OCR_RECOGNITION_MODEL: ModelSpec = ModelSpec {
    name: "ocrs-text-recognition",
    filename: "text-recognition.onnx",
    url: "https://ocrs-models.s3-accelerate.amazonaws.com/text-recognition.onnx",
    sha256: "86c145c2edb96c8caed5b1ebb8f44d706408922211451c309c625157dd6061c5",
    approx_bytes: 9_713_177,
};

/// All default local OCR models managed by `doblur models download` / `verify`.
pub const DEFAULT_OCR_MODELS: &[ModelSpec] = &[OCR_DETECTION_MODEL, OCR_RECOGNITION_MODEL];

/// Verification status for a single local model file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelVerificationState {
    Verified,
    Missing,
    ChecksumMismatch { actual: String },
}

/// Result of checking a single model on disk.
#[derive(Debug, Clone)]
pub struct ModelCheckResult {
    pub spec: ModelSpec,
    pub path: PathBuf,
    pub state: ModelVerificationState,
}

/// Returns the platform-appropriate user data directory for local `doblur` models:
/// - Linux: `~/.local/share/doblur/models`
/// - macOS: `~/Library/Application Support/io.doblur.doblur/models`
/// - Windows: `%APPDATA%\doblur\doblur\data\models`
pub fn default_models_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("DOBLUR_MODELS_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Some(proj) = ProjectDirs::from("io", "doblur", "doblur") {
        return proj.data_local_dir().join("models");
    }
    PathBuf::from(".doblur-models")
}

/// Computes the hex-encoded lowercase SHA-256 digest of a file on disk.
pub fn compute_file_sha256(path: &Path) -> Result<String, DetectError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verifies a single model file against its pinned SHA-256 digest.
pub fn verify_model(models_dir: &Path, spec: ModelSpec) -> Result<ModelCheckResult, DetectError> {
    let path = models_dir.join(spec.filename);
    if !path.exists() {
        return Ok(ModelCheckResult {
            spec,
            path,
            state: ModelVerificationState::Missing,
        });
    }
    let actual = compute_file_sha256(&path)?;
    let state = if actual.eq_ignore_ascii_case(spec.sha256) {
        ModelVerificationState::Verified
    } else {
        ModelVerificationState::ChecksumMismatch { actual }
    };
    Ok(ModelCheckResult { spec, path, state })
}

/// Verifies all default local OCR models inside `models_dir`.
pub fn verify_all_models(models_dir: &Path) -> Result<Vec<ModelCheckResult>, DetectError> {
    DEFAULT_OCR_MODELS
        .iter()
        .map(|&spec| verify_model(models_dir, spec))
        .collect()
}

/// Downloads and cryptographically verifies all default OCR models into `models_dir`.
///
/// NOTE: Only invoked explicitly by the `doblur models download` CLI subcommand — NEVER
/// called automatically during live screen-sharing sessions.
#[cfg(feature = "model-download")]
pub fn download_all_models(
    models_dir: &Path,
    force: bool,
) -> Result<Vec<ModelCheckResult>, DetectError> {
    use std::io::Write;

    fs::create_dir_all(models_dir)?;
    let mut results = Vec::with_capacity(DEFAULT_OCR_MODELS.len());

    for &spec in DEFAULT_OCR_MODELS {
        let existing = verify_model(models_dir, spec)?;
        if !force && existing.state == ModelVerificationState::Verified {
            results.push(existing);
            continue;
        }

        let target_path = models_dir.join(spec.filename);
        let tmp_path = models_dir.join(format!("{}.tmp", spec.filename));

        let response = ureq::get(spec.url)
            .call()
            .map_err(|e| DetectError::Download {
                name: spec.name.to_string(),
                reason: e.to_string(),
            })?;

        let mut reader = response.into_body().into_reader();
        let mut tmp_file = File::create(&tmp_path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            tmp_file.write_all(&buf[..n])?;
        }
        tmp_file.flush()?;
        drop(tmp_file);

        let actual = hex::encode(hasher.finalize());
        if !actual.eq_ignore_ascii_case(spec.sha256) {
            let _ = fs::remove_file(&tmp_path);
            return Err(DetectError::ChecksumMismatch {
                name: spec.name.to_string(),
                expected: spec.sha256.to_string(),
                actual,
            });
        }

        fs::rename(&tmp_path, &target_path)?;
        results.push(ModelCheckResult {
            spec,
            path: target_path,
            state: ModelVerificationState::Verified,
        });
    }

    Ok(results)
}
