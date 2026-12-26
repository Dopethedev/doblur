use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use sha2::{Digest, Sha256};

use crate::error::DetectError;

/// Safety slack above `ModelSpec::approx_bytes` for model downloads and verified loads (5 MiB).
const MODEL_SIZE_SLACK_BYTES: u64 = 5 * 1024 * 1024;

/// Returns the hard maximum allowed file size for `spec`.
pub(crate) const fn max_model_bytes(spec: &ModelSpec) -> u64 {
    spec.approx_bytes.saturating_add(MODEL_SIZE_SLACK_BYTES)
}

#[cfg(unix)]
const fn unix_o_nofollow() -> i32 {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "m68k",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        )
    ))]
    {
        0o100_000
    }
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "m68k",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ))]
    {
        0o400_000
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        0x0100
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )))]
    {
        0
    }
}

fn reject_if_symlink(path: &Path) -> Result<(), DetectError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(DetectError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to follow symlink at {}", path.display()),
                )))
            } else {
                Ok(())
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(DetectError::Io(err)),
    }
}

fn open_regular_file_nofollow(path: &Path) -> Result<File, DetectError> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(DetectError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("refusing to follow symlink at {}", path.display()),
        )));
    }
    if !meta.file_type().is_file() {
        return Err(DetectError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected regular file at {}", path.display()),
        )));
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(unix_o_nofollow());
    }
    let file = opts.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(DetectError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("opened path is not a regular file: {}", path.display()),
        )));
    }
    Ok(file)
}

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
    compute_file_sha256_capped(path, None)
}

fn compute_file_sha256_capped(path: &Path, max_bytes: Option<u64>) -> Result<String, DetectError> {
    let file = open_regular_file_nofollow(path)?;
    if let Some(limit) = max_bytes {
        let file_len = file.metadata()?.len();
        if file_len > limit {
            return Err(DetectError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "file {} exceeds maximum allowed size of {} bytes",
                    path.display(),
                    limit
                ),
            )));
        }
    }
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    match max_bytes {
        Some(limit) => {
            let mut reader = file.take(limit.saturating_add(1));
            let mut total = 0u64;
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                total = total.saturating_add(n as u64);
                if total > limit {
                    return Err(DetectError::Io(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "file {} exceeds maximum allowed size of {} bytes",
                            path.display(),
                            limit
                        ),
                    )));
                }
                hasher.update(&buf[..n]);
            }
        }
        None => {
            let mut reader = file;
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Reads a pinned model file ONCE into memory without following symlinks, enforces the
/// hard size cap (`approx_bytes + 5 MiB`), verifies its SHA-256 digest over those exact bytes,
/// and returns the verified byte buffer (eliminating verify-to-load TOCTOU races).
pub fn load_verified_model_bytes(spec: &ModelSpec, dir: &Path) -> Result<Vec<u8>, DetectError> {
    let path = dir.join(spec.filename);
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(DetectError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to follow symlinked models dir {}", dir.display()),
                )));
            }
            if !meta.file_type().is_dir() {
                return Err(DetectError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("models dir is not a directory: {}", dir.display()),
                )));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err(DetectError::ModelMissing { path });
        }
        Err(err) => return Err(DetectError::Io(err)),
    }

    let file = match open_regular_file_nofollow(&path) {
        Ok(f) => f,
        Err(DetectError::Io(err)) if err.kind() == io::ErrorKind::NotFound => {
            return Err(DetectError::ModelMissing { path });
        }
        Err(err) => return Err(err),
    };

    let max_bytes = max_model_bytes(spec);
    let file_len = file.metadata()?.len();
    if file_len > max_bytes {
        return Err(DetectError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "model {} exceeds maximum allowed size of {} bytes",
                spec.name, max_bytes
            ),
        )));
    }

    let mut bytes = Vec::with_capacity(file_len as usize);
    let mut limited = file.take(max_bytes.saturating_add(1));
    limited.read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > max_bytes {
        return Err(DetectError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "model {} exceeds maximum allowed size of {} bytes",
                spec.name, max_bytes
            ),
        )));
    }

    let actual = hex::encode(Sha256::digest(&bytes));
    if !actual.eq_ignore_ascii_case(spec.sha256) {
        return Err(DetectError::ChecksumMismatch {
            name: spec.name.to_string(),
            expected: spec.sha256.to_string(),
            actual,
        });
    }

    Ok(bytes)
}

/// Verifies a single model file against its pinned SHA-256 digest.
pub fn verify_model(models_dir: &Path, spec: ModelSpec) -> Result<ModelCheckResult, DetectError> {
    reject_if_symlink(models_dir)?;
    let path = models_dir.join(spec.filename);
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(DetectError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to verify symlinked model at {}", path.display()),
                )));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok(ModelCheckResult {
                spec,
                path,
                state: ModelVerificationState::Missing,
            });
        }
        Err(err) => return Err(DetectError::Io(err)),
    }
    let actual = compute_file_sha256_capped(&path, Some(max_model_bytes(&spec)))?;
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
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    reject_if_symlink(models_dir)?;
    fs::create_dir_all(models_dir)?;
    reject_if_symlink(models_dir)?;

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .into();

    let mut results = Vec::with_capacity(DEFAULT_OCR_MODELS.len());

    for (idx, &spec) in DEFAULT_OCR_MODELS.iter().enumerate() {
        let target_path = models_dir.join(spec.filename);
        reject_if_symlink(&target_path)?;

        let existing = verify_model(models_dir, spec)?;
        if !force && existing.state == ModelVerificationState::Verified {
            results.push(existing);
            continue;
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp_path = models_dir.join(format!(
            "{}.tmp.{}.{}.{}",
            spec.filename,
            std::process::id(),
            nanos,
            idx
        ));

        let response = agent
            .get(spec.url)
            .call()
            .map_err(|e| DetectError::Download {
                name: spec.name.to_string(),
                reason: e.to_string(),
            })?;

        let max_bytes = max_model_bytes(&spec);
        let mut reader = response
            .into_body()
            .into_reader()
            .take(max_bytes.saturating_add(1));

        let mut tmp_opts = OpenOptions::new();
        tmp_opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            tmp_opts.mode(0o600).custom_flags(unix_o_nofollow());
        }
        let mut tmp_file = tmp_opts.open(&tmp_path)?;

        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut total_bytes = 0u64;

        let stream_result: Result<(), DetectError> = (|| {
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                total_bytes = total_bytes.saturating_add(n as u64);
                if total_bytes > max_bytes {
                    return Err(DetectError::Download {
                        name: spec.name.to_string(),
                        reason: format!("download exceeded hard size limit of {} bytes", max_bytes),
                    });
                }
                hasher.update(&buf[..n]);
                tmp_file.write_all(&buf[..n])?;
            }
            tmp_file.flush()?;
            tmp_file.sync_all()?;
            Ok(())
        })();

        drop(tmp_file);
        if let Err(err) = stream_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        let actual = hex::encode(hasher.finalize());
        if !actual.eq_ignore_ascii_case(spec.sha256) {
            let _ = fs::remove_file(&tmp_path);
            return Err(DetectError::ChecksumMismatch {
                name: spec.name.to_string(),
                expected: spec.sha256.to_string(),
                actual,
            });
        }

        if let Err(err) = reject_if_symlink(&target_path).and_then(|()| {
            fs::rename(&tmp_path, &target_path)?;
            Ok(())
        }) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        results.push(ModelCheckResult {
            spec,
            path: target_path,
            state: ModelVerificationState::Verified,
        });
    }

    Ok(results)
}
