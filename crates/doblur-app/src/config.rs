use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::ValueEnum;
use directories::ProjectDirs;
use doblur_core::{MaskStyle, PanicMode, PipelineConfig, Rect, DEFAULT_SENSITIVE_APPS};
use doblur_detect::SecretRuleConfig;
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use tracing::warn;

/// Maximum permitted size for a `config.toml` file (1 MiB) to prevent memory exhaustion.
pub const MAX_CONFIG_BYTES: u64 = 1_048_576;

const DEFAULT_NOTIF_WIDTH: u32 = 420;
const DEFAULT_NOTIF_HEIGHT: u32 = 180;

/// Embedded default configuration template (`config/default.toml`).
pub const DEFAULT_CONFIG_TOML: &str = include_str!("../../../config/default.toml");

/// Named security/redaction profiles selectable via CLI (`--profile`) or config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileName {
    Dev,
    Streamer,
    Strict,
    AiAgent,
}

impl ProfileName {
    /// Canonical lowercase kebab-case name used in CLI, config, and IPC status output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::Streamer => "streamer",
            Self::Strict => "strict",
            Self::AiAgent => "ai-agent",
        }
    }

    /// Parses a profile name case-insensitively (`dev`, `streamer`, `strict`, `ai-agent`).
    #[cfg_attr(not(unix), allow(dead_code))]
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dev" => Some(Self::Dev),
            "streamer" => Some(Self::Streamer),
            "strict" => Some(Self::Strict),
            "ai-agent" | "ai_agent" | "aiagent" => Some(Self::AiAgent),
            _ => None,
        }
    }
}

/// Mask style selector exposed on CLI and config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskStyleArg {
    Solid,
    SolidLabel,
    Pixelate,
    Blur,
}

/// Output target selector exposed on CLI (`--output`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputTarget {
    Preview,
    Vcam,
    Both,
}

/// Notification corner preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotificationCorner {
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub active_profile: ProfileName,
    pub pipeline: PipelineSection,
    pub mask: MaskSection,
    pub panic: PanicSection,
    pub notification_mask: NotificationMaskSection,
    pub auto_arm: AutoArmSection,
    pub detection: DetectionSection,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            active_profile: ProfileName::Dev,
            pipeline: PipelineSection::default(),
            mask: MaskSection::default(),
            panic: PanicSection::default(),
            notification_mask: NotificationMaskSection::default(),
            auto_arm: AutoArmSection::default(),
            detection: DetectionSection::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineSection {
    pub buffer_delay_ms: u64,
    pub detect_timeout_ms: u64,
    pub target_fps: u32,
    pub ocr_min_interval_ms: u64,
    pub ocr_threads: usize,
    pub pad_x: u32,
    pub pad_y: u32,
    pub sticky_ttl_ms: u64,
    pub scroll_tracking: bool,
    pub fail_closed_prefer_last_safe: bool,
}

impl Default for PipelineSection {
    fn default() -> Self {
        Self {
            buffer_delay_ms: 120,
            detect_timeout_ms: 1200,
            target_fps: 30,
            ocr_min_interval_ms: 250,
            ocr_threads: 2,
            pad_x: 10,
            pad_y: 6,
            sticky_ttl_ms: 200,
            scroll_tracking: true,
            fail_closed_prefer_last_safe: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskSection {
    pub style: MaskStyleArg,
    pub label: String,
    pub corner_radius: u32,
    pub color: [u8; 4],
    pub text_color: [u8; 4],
    pub pixelate_block_size: u32,
    pub blur_radius: u32,
}

impl Default for MaskSection {
    fn default() -> Self {
        Self {
            style: MaskStyleArg::SolidLabel,
            label: "[REDACTED]".to_string(),
            corner_radius: 6,
            color: [18, 20, 28, 255],
            text_color: [156, 168, 190, 255],
            pixelate_block_size: 12,
            blur_radius: 12,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PanicSection {
    pub hotkey: String,
    pub mode: String,
}

impl Default for PanicSection {
    fn default() -> Self {
        Self {
            hotkey: "Ctrl+Shift+P".to_string(),
            mode: "blackout".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NotificationMaskSection {
    pub enabled: bool,
    pub corner: NotificationCorner,
    pub width: u32,
    pub height: u32,
}

impl Default for NotificationMaskSection {
    fn default() -> Self {
        Self {
            enabled: false,
            corner: NotificationCorner::TopRight,
            width: DEFAULT_NOTIF_WIDTH,
            height: DEFAULT_NOTIF_HEIGHT,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoArmSection {
    pub enabled: bool,
    pub poll_interval_ms: u64,
    pub disarm_grace_secs: u64,
    pub trigger_apps: Vec<String>,
}

impl Default for AutoArmSection {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_interval_ms: 1500,
            disarm_grace_secs: 5,
            trigger_apps: crate::watchdog::DEFAULT_AUTO_ARM_APPS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectionSection {
    pub detect_api_keys: bool,
    pub detect_env_secrets: bool,
    pub detect_jwts: bool,
    pub detect_db_urls: bool,
    pub detect_private_keys: bool,
    pub detect_emails: bool,
    pub detect_credit_cards: bool,
    pub detect_phones: bool,
    pub detect_ips: bool,
    pub ignore_localhost_ips: bool,
    pub detect_user_paths: bool,
    pub detect_crypto_wallets: bool,
    pub detect_high_entropy: bool,
    pub entropy_min_len: usize,
    pub entropy_threshold: f64,
    pub custom_blocklist: Vec<String>,
    pub custom_regexes: Vec<String>,
    pub pinned_regions: Vec<[i32; 4]>,
    pub sensitive_apps: Vec<String>,
    pub allowed_apps: Vec<String>,
}

impl fmt::Debug for DetectionSection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Privacy-safe Debug: NEVER prints raw custom blocklist terms, regex patterns,
        // sensitive app names, or allowlist strings into logs or diagnostics.
        f.debug_struct("DetectionSection")
            .field("detect_api_keys", &self.detect_api_keys)
            .field("detect_env_secrets", &self.detect_env_secrets)
            .field("detect_jwts", &self.detect_jwts)
            .field("detect_db_urls", &self.detect_db_urls)
            .field("detect_private_keys", &self.detect_private_keys)
            .field("detect_emails", &self.detect_emails)
            .field("detect_credit_cards", &self.detect_credit_cards)
            .field("detect_phones", &self.detect_phones)
            .field("detect_ips", &self.detect_ips)
            .field("ignore_localhost_ips", &self.ignore_localhost_ips)
            .field("detect_user_paths", &self.detect_user_paths)
            .field("detect_crypto_wallets", &self.detect_crypto_wallets)
            .field("detect_high_entropy", &self.detect_high_entropy)
            .field("entropy_min_len", &self.entropy_min_len)
            .field("entropy_threshold", &self.entropy_threshold)
            .field("custom_blocklist_count", &self.custom_blocklist.len())
            .field("custom_regexes_count", &self.custom_regexes.len())
            .field("pinned_regions_count", &self.pinned_regions.len())
            .field("sensitive_apps_count", &self.sensitive_apps.len())
            .field("allowed_apps_count", &self.allowed_apps.len())
            .finish()
    }
}

impl Default for DetectionSection {
    fn default() -> Self {
        Self {
            detect_api_keys: true,
            detect_env_secrets: true,
            detect_jwts: true,
            detect_db_urls: true,
            detect_private_keys: true,
            detect_emails: true,
            detect_credit_cards: true,
            detect_phones: true,
            detect_ips: false,
            ignore_localhost_ips: true,
            detect_user_paths: false,
            detect_crypto_wallets: true,
            detect_high_entropy: true,
            entropy_min_len: 20,
            entropy_threshold: 4.2,
            custom_blocklist: Vec::new(),
            custom_regexes: Vec::new(),
            pinned_regions: Vec::new(),
            sensitive_apps: DEFAULT_SENSITIVE_APPS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            allowed_apps: Vec::new(),
        }
    }
}

/// Default config path (`~/.config/doblur/config.toml` on Linux).
pub fn default_config_path() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("io", "doblur", "doblur") {
        return proj.config_dir().join("config.toml");
    }
    PathBuf::from("doblur.toml")
}

/// Reads a config file bounded to [`MAX_CONFIG_BYTES`] (1 MiB), verifying it is a regular file
/// and warning on Unix if group/world permission bits (`0o077`) are set.
fn read_config_file_bounded(path: &Path) -> Result<Option<String>> {
    let file = match fs::File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open config file {}", path.display()));
        }
    };

    let meta = file
        .metadata()
        .with_context(|| format!("failed to inspect config metadata {}", path.display()))?;
    if !meta.is_file() {
        anyhow::bail!("config path is not a regular file: {}", path.display());
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mode = meta.mode() & 0o777;
        if (mode & 0o077) != 0 {
            warn!(
                path = %path.display(),
                mode = format!("{mode:03o}"),
                "config file has overly permissive permissions (group/other access); recommend `chmod 600`"
            );
        }
    }

    let mut raw = Vec::new();
    file.take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut raw)
        .with_context(|| format!("failed to read config file {}", path.display()))?;
    if raw.len() as u64 > MAX_CONFIG_BYTES {
        anyhow::bail!(
            "config file {} exceeds maximum allowed size of {} bytes (1 MiB)",
            path.display(),
            MAX_CONFIG_BYTES
        );
    }

    let content = String::from_utf8(raw)
        .with_context(|| format!("config file {} is not valid UTF-8", path.display()))?;
    Ok(Some(content))
}

/// Atomically writes `contents` to `path` with private permissions (`0o600` file, `0o700` parent
/// directories on Unix), refusing to write through symlinks.
pub fn atomic_write_private(path: &Path, contents: &[u8]) -> Result<()> {
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            anyhow::bail!("refusing to write through symlink: {}", path.display());
        }
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        if !parent.exists() {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(parent).with_context(|| {
                format!("failed to create config directory {}", parent.display())
            })?;
        }
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create config directory {}", parent.display()))?;
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let ts_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".{file_name}.tmp.{}.{ts_nanos}.{seq}",
        std::process::id()
    ));

    let write_result = (|| -> Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600)
                .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32);
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create temporary file {}", tmp_path.display()))?;
        file.write_all(contents)
            .with_context(|| format!("failed to write temporary file {}", tmp_path.display()))?;
        file.flush()
            .with_context(|| format!("failed to flush temporary file {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to sync temporary file {}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    // Re-verify destination is not a symlink immediately before rename.
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(&tmp_path);
            anyhow::bail!("refusing to replace symlink: {}", path.display());
        }
    }

    fs::rename(&tmp_path, path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to atomically replace {} with {}",
            path.display(),
            tmp_path.display()
        )
    })?;
    Ok(())
}

impl AppConfig {
    /// Loads configuration from `explicit_path` or the OS default path, falling back to built-in defaults.
    pub fn load(explicit_path: Option<&Path>) -> Result<Self> {
        let path = match explicit_path {
            Some(p) => p.to_path_buf(),
            None => default_config_path(),
        };

        let Some(content) = read_config_file_bounded(&path)? else {
            if explicit_path.is_some() {
                anyhow::bail!("config file not found: {}", path.display());
            }
            return Ok(Self::default());
        };

        let mut cfg: Self = toml::from_str(&content)
            .with_context(|| format!("failed to parse TOML config {}", path.display()))?;
        cfg.apply_profile_defaults(cfg.active_profile);
        Ok(cfg)
    }

    /// Applies `profile` settings for any field still at the built-in default value, so setting
    /// `active_profile = "strict"` (or `"streamer"` / `"ai-agent"`) in `config.toml` takes effect
    /// automatically without clobbering fields explicitly customized by the user.
    pub fn apply_profile_defaults(&mut self, profile: ProfileName) {
        self.active_profile = profile;
        let d = Self::default();
        match profile {
            ProfileName::Dev => {
                // Default baseline already matches `dev`; preserve any explicit user overrides.
            }
            ProfileName::Streamer => {
                if self.pipeline.target_fps == d.pipeline.target_fps {
                    self.pipeline.target_fps = 60;
                }
                if self.detection.detect_ips == d.detection.detect_ips {
                    self.detection.detect_ips = true;
                }
                if self.detection.detect_phones == d.detection.detect_phones {
                    self.detection.detect_phones = true;
                }
                if self.detection.detect_user_paths == d.detection.detect_user_paths {
                    self.detection.detect_user_paths = true;
                }
                if self.notification_mask.enabled == d.notification_mask.enabled {
                    self.notification_mask.enabled = true;
                }
                if self.pipeline.buffer_delay_ms == d.pipeline.buffer_delay_ms {
                    self.pipeline.buffer_delay_ms = 140;
                }
            }
            ProfileName::Strict => {
                if self.detection.detect_ips == d.detection.detect_ips {
                    self.detection.detect_ips = true;
                }
                if self.detection.ignore_localhost_ips == d.detection.ignore_localhost_ips {
                    self.detection.ignore_localhost_ips = false;
                }
                if self.detection.detect_user_paths == d.detection.detect_user_paths {
                    self.detection.detect_user_paths = true;
                }
                if (self.detection.entropy_threshold - d.detection.entropy_threshold).abs()
                    < f64::EPSILON
                {
                    self.detection.entropy_threshold = 3.9;
                }
                if self.notification_mask.enabled == d.notification_mask.enabled {
                    self.notification_mask.enabled = true;
                }
                if self.mask.style == d.mask.style {
                    self.mask.style = MaskStyleArg::Solid;
                }
                if self.pipeline.pad_x == d.pipeline.pad_x {
                    self.pipeline.pad_x = 14;
                }
                if self.pipeline.pad_y == d.pipeline.pad_y {
                    self.pipeline.pad_y = 8;
                }
                if self.pipeline.buffer_delay_ms == d.pipeline.buffer_delay_ms {
                    self.pipeline.buffer_delay_ms = 150;
                }
            }
            ProfileName::AiAgent => {
                if self.notification_mask.enabled == d.notification_mask.enabled {
                    self.notification_mask.enabled = true;
                }
                if self.mask.style == d.mask.style {
                    self.mask.style = MaskStyleArg::Solid;
                }
                if self.pipeline.buffer_delay_ms == d.pipeline.buffer_delay_ms {
                    self.pipeline.buffer_delay_ms = 100;
                }
            }
        }
    }

    /// Applies profile overrides (`dev`, `streamer`, `strict`, `ai-agent`) cleanly.
    pub fn apply_profile(&mut self, profile: ProfileName) {
        self.active_profile = profile;
        match profile {
            ProfileName::Dev => {
                self.detection.detect_ips = false;
                self.detection.ignore_localhost_ips = true;
                self.detection.detect_user_paths = false;
                self.detection.entropy_threshold = 4.2;
                self.notification_mask.enabled = false;
            }
            ProfileName::Streamer => {
                self.pipeline.target_fps = 60;
                self.detection.detect_ips = true;
                self.detection.detect_phones = true;
                self.detection.detect_user_paths = true;
                self.notification_mask.enabled = true;
                self.pipeline.buffer_delay_ms = self.pipeline.buffer_delay_ms.max(140);
            }
            ProfileName::Strict => {
                self.detection.detect_ips = true;
                self.detection.ignore_localhost_ips = false;
                self.detection.detect_user_paths = true;
                self.detection.entropy_threshold = 3.9;
                self.notification_mask.enabled = true;
                self.mask.style = MaskStyleArg::Solid;
                self.pipeline.pad_x = self.pipeline.pad_x.max(14);
                self.pipeline.pad_y = self.pipeline.pad_y.max(8);
                self.pipeline.buffer_delay_ms = self.pipeline.buffer_delay_ms.max(150);
            }
            ProfileName::AiAgent => {
                self.detection.detect_ips = false;
                self.notification_mask.enabled = true;
                self.mask.style = MaskStyleArg::Solid;
                self.pipeline.buffer_delay_ms = 100;
            }
        }
    }

    /// Builds `doblur_core::MaskStyle` from config (or optional CLI override).
    pub fn build_mask_style(&self, override_style: Option<MaskStyleArg>) -> MaskStyle {
        let style = override_style.unwrap_or(self.mask.style);
        match style {
            MaskStyleArg::Solid => MaskStyle::Solid {
                color: self.mask.color,
                corner_radius: self.mask.corner_radius,
            },
            MaskStyleArg::SolidLabel => MaskStyle::SolidLabel {
                color: self.mask.color,
                text_color: self.mask.text_color,
                corner_radius: self.mask.corner_radius,
                label: self.mask.label.clone(),
            },
            MaskStyleArg::Pixelate => MaskStyle::Pixelate {
                block_size: self.mask.pixelate_block_size.max(4),
            },
            MaskStyleArg::Blur => MaskStyle::Blur {
                radius: self.mask.blur_radius.max(4),
            },
        }
    }

    /// Builds `SecretRuleConfig` for `doblur-detect`.
    pub fn build_secret_rules(&self) -> SecretRuleConfig {
        SecretRuleConfig {
            detect_api_keys: self.detection.detect_api_keys,
            detect_env_secrets: self.detection.detect_env_secrets,
            detect_jwts: self.detection.detect_jwts,
            detect_db_urls: self.detection.detect_db_urls,
            detect_private_keys: self.detection.detect_private_keys,
            detect_emails: self.detection.detect_emails,
            detect_credit_cards: self.detection.detect_credit_cards,
            detect_phones: self.detection.detect_phones,
            detect_ips: self.detection.detect_ips,
            ignore_localhost_ips: self.detection.ignore_localhost_ips,
            detect_user_paths: self.detection.detect_user_paths,
            detect_crypto_wallets: self.detection.detect_crypto_wallets,
            detect_high_entropy: self.detection.detect_high_entropy,
            entropy_min_len: self.detection.entropy_min_len.clamp(4, 256),
            entropy_threshold: self.detection.entropy_threshold,
            custom_blocklist: self.detection.custom_blocklist.clone(),
            custom_regexes: self.detection.custom_regexes.clone(),
        }
    }

    /// Builds `PipelineConfig` for a target frame size `(frame_w, frame_h)`.
    pub fn build_pipeline_config(
        &self,
        frame_w: u32,
        frame_h: u32,
        mask_override: Option<MaskStyleArg>,
        delay_ms_override: Option<u64>,
        mask_notifications_override: bool,
    ) -> PipelineConfig {
        let notif_enabled = self.notification_mask.enabled || mask_notifications_override;
        let notification_mask_rect = if notif_enabled {
            Some(compute_notification_rect(
                self.notification_mask.corner,
                self.notification_mask.width,
                self.notification_mask.height,
                frame_w,
                frame_h,
            ))
        } else {
            None
        };

        let delay_ms = delay_ms_override
            .unwrap_or(self.pipeline.buffer_delay_ms)
            .clamp(0, 2000);
        let clamped_fps = self.pipeline.target_fps.clamp(1, 60);
        let ring_capacity = (((u64::from(clamped_fps.max(30)) * delay_ms) / 1000) + 6)
            .max(12)
            .clamp(4, 64) as usize;
        let detect_timeout_ms = self.pipeline.detect_timeout_ms.clamp(50, 10_000);
        let ocr_min_interval_ms = self.pipeline.ocr_min_interval_ms.clamp(0, 5000);
        let pad_x = self.pipeline.pad_x.clamp(0, 200);
        let pad_y = self.pipeline.pad_y.clamp(0, 200);

        let pinned_rects: Vec<Rect> = self
            .detection
            .pinned_regions
            .iter()
            .filter_map(|&[x, y, w, h]| {
                if w > 0 && h > 0 {
                    Some(Rect::new(x, y, w as u32, h as u32))
                } else {
                    None
                }
            })
            .collect();

        PipelineConfig {
            buffer_delay: Duration::from_millis(delay_ms),
            detect_timeout: Duration::from_millis(detect_timeout_ms),
            ring_capacity,
            mask_style: self.build_mask_style(mask_override),
            pad_x,
            pad_y,
            sticky_ttl: Duration::from_millis(self.pipeline.sticky_ttl_ms),
            notification_mask_rect,
            pinned_regions: Arc::new(RwLock::new(pinned_rects)),
            sensitive_apps: self.detection.sensitive_apps.clone(),
            allowed_apps: self.detection.allowed_apps.clone(),
            scroll_tracking: self.pipeline.scroll_tracking,
            fail_closed_prefer_last_safe: self.pipeline.fail_closed_prefer_last_safe,
            worker_threads: 0,
            ocr_min_interval: Duration::from_millis(ocr_min_interval_ms),
            live_mask_style: None,
            live_notification_mask: None,
            force_rescan: None,
            strict_window_fail_closed: self.active_profile == ProfileName::Strict,
            live_strict_window_fail_closed: None,
        }
    }

    /// Persists updated `pinned_regions` atomically with `0o600` permissions into the TOML config
    /// file at `path`.
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub fn save_pinned_regions(path: &Path, regions: &[Rect]) -> Result<()> {
        let mut cfg = match read_config_file_bounded(path)? {
            Some(content) => toml::from_str(&content)
                .with_context(|| format!("failed to parse TOML config {}", path.display()))?,
            None => Self::default(),
        };
        cfg.detection.pinned_regions = regions
            .iter()
            .map(|r| [r.x, r.y, r.width as i32, r.height as i32])
            .collect();
        let serialized = toml::to_string_pretty(&cfg)
            .context("failed to serialize config with pinned_regions")?;
        atomic_write_private(path, serialized.as_bytes())
    }

    /// Persists updated `custom_blocklist` terms atomically with `0o600` permissions into the TOML
    /// config file at `path`.
    #[allow(dead_code)]
    pub fn save_custom_blocklist(path: &Path, words: &[String]) -> Result<()> {
        let mut cfg = match read_config_file_bounded(path)? {
            Some(content) => toml::from_str(&content)
                .with_context(|| format!("failed to parse TOML config {}", path.display()))?,
            None => Self::default(),
        };
        cfg.detection.custom_blocklist = words.to_vec();
        let serialized = toml::to_string_pretty(&cfg)
            .context("failed to serialize config with custom_blocklist")?;
        atomic_write_private(path, serialized.as_bytes())
    }

    /// Parses panic mode (`blackout` vs `freeze`).
    pub fn panic_mode(&self) -> PanicMode {
        if self.panic.mode.eq_ignore_ascii_case("freeze") {
            PanicMode::FreezeSafeFrame
        } else {
            PanicMode::Blackout
        }
    }
}

/// Computes the default OS notification corner mask rectangle (`420x180`, clamped to the frame)
/// for `corner` on a frame of `(frame_width, frame_height)`.
pub fn notification_rect_for_corner(
    corner: NotificationCorner,
    frame_width: u32,
    frame_height: u32,
) -> Rect {
    compute_notification_rect(
        corner,
        DEFAULT_NOTIF_WIDTH,
        DEFAULT_NOTIF_HEIGHT,
        frame_width,
        frame_height,
    )
}

/// Computes an OS notification corner mask rectangle of dimensions `(w, h)` clamped to `(frame_w, frame_h)`.
pub fn compute_notification_rect(
    corner: NotificationCorner,
    w: u32,
    h: u32,
    frame_w: u32,
    frame_h: u32,
) -> Rect {
    let rw = w.min(frame_w);
    let rh = h.min(frame_h);
    match corner {
        NotificationCorner::TopRight => Rect::new((frame_w.saturating_sub(rw)) as i32, 0, rw, rh),
        NotificationCorner::TopLeft => Rect::new(0, 0, rw, rh),
        NotificationCorner::BottomRight => Rect::new(
            (frame_w.saturating_sub(rw)) as i32,
            (frame_h.saturating_sub(rh)) as i32,
            rw,
            rh,
        ),
        NotificationCorner::BottomLeft => Rect::new(0, (frame_h.saturating_sub(rh)) as i32, rw, rh),
    }
}
