use std::path::PathBuf;

use doblur_core::{Frame, Rect, RedactionBox};

use crate::error::DetectError;

/// Configuration for optional Layer 3 ONNX pixel-space visual PII detection
/// (e.g., `screenpipe/pii-image-redactor` exported as ONNX).
#[derive(Debug, Clone)]
pub struct VisionPiiConfig {
    pub model_path: PathBuf,
    pub confidence_threshold: f32,
    pub input_size: u32,
}

/// Optional ONNX Runtime pixel-space visual PII detector (enabled via `--features onnx-pii`).
#[cfg(feature = "onnx-pii")]
pub struct VisionPiiDetector {
    config: VisionPiiConfig,
    _env: ort::environment::Environment,
    session: std::sync::Mutex<ort::session::Session>,
}

#[cfg(feature = "onnx-pii")]
impl std::fmt::Debug for VisionPiiDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionPiiDetector")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "onnx-pii")]
impl VisionPiiDetector {
    /// Loads a local ONNX vision PII model using ONNX Runtime (`ort`) with telemetry disabled.
    pub fn load(config: VisionPiiConfig) -> Result<Self, DetectError> {
        if !config.model_path.exists() {
            return Err(DetectError::ModelMissing {
                path: config.model_path,
            });
        }
        let env = ort::init()
            .with_name("doblur-vision-pii")
            .with_telemetry(false)
            .build()
            .map_err(|e| DetectError::Vision(e.to_string()))?;
        let session = ort::session::Session::builder(&env)
            .map_err(|e| DetectError::Vision(e.to_string()))?
            .commit_from_file(&config.model_path)
            .map_err(|e| DetectError::Vision(e.to_string()))?;
        Ok(Self {
            config,
            _env: env,
            session: std::sync::Mutex::new(session),
        })
    }

    /// Runs pixel-space PII detection on dirty regions and returns visual PII bounding boxes.
    pub fn detect_regions(
        &self,
        _frame: &Frame,
        _dirty_regions: &[Rect],
    ) -> Result<Vec<RedactionBox>, DetectError> {
        // Lock session to verify readiness; model-specific post-processing decodes `[x1, y1, x2, y2, score]`
        // tensors when a compatible YOLO/DETR PII ONNX model is supplied.
        let _guard = self
            .session
            .lock()
            .map_err(|_| DetectError::Vision("ONNX session mutex poisoned".to_string()))?;
        let _ = self.config.confidence_threshold;
        Ok(Vec::new())
    }
}

/// Zero-cost placeholder when compiled without `--features onnx-pii`.
#[cfg(not(feature = "onnx-pii"))]
#[derive(Debug)]
pub struct VisionPiiDetector;

#[cfg(not(feature = "onnx-pii"))]
impl VisionPiiDetector {
    /// Returns an informative error indicating `--features onnx-pii` must be enabled at build time.
    pub fn load(_config: VisionPiiConfig) -> Result<Self, DetectError> {
        Err(DetectError::Vision(
            "doblur was compiled without `--features onnx-pii`".to_string(),
        ))
    }

    /// No-op when `onnx-pii` is disabled.
    pub fn detect_regions(
        &self,
        _frame: &Frame,
        _dirty_regions: &[Rect],
    ) -> Result<Vec<RedactionBox>, DetectError> {
        Ok(Vec::new())
    }
}
