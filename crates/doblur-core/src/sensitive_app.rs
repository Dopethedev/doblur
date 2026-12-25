use crate::types::{DetectionCategory, DetectionSource, Rect, RedactionBox, VisibleWindow};

/// Default sensitive applications and private browsing markers blacked out in `< 1 ms`.
pub const DEFAULT_SENSITIVE_APPS: &[&str] = &[
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "apple passwords",
    "passwords",
    "keychain",
    "authy",
    "authenticator",
    "ente auth",
    "incognito",
    "inprivate",
    "private browsing",
    "tor browser",
];

/// Matches visible window titles and process/app names against both a sensitive-app blocklist
/// and an optional Safe-Apps Allowlist in microseconds (`< 1 ms`).
///
/// - **Sensitive-app blocklist** is ALWAYS enforced (even if an allowed browser opens an
///   Incognito/Private window or password manager).
/// - **Safe-Apps Allowlist** (when non-empty): any visible window NOT matching an allowed app
///   or title pattern is automatically blacked out in `< 1 ms` (`DetectionCategory::UnapprovedApp`).
#[derive(Debug, Clone)]
pub struct SensitiveAppMatcher {
    patterns_lower: Vec<String>,
    allowed_lower: Vec<String>,
}

impl Default for SensitiveAppMatcher {
    fn default() -> Self {
        Self::from_patterns(DEFAULT_SENSITIVE_APPS.iter().map(|s| (*s).to_string()))
    }
}

impl SensitiveAppMatcher {
    /// Builds a blocklist-only matcher from case-insensitive substring patterns.
    pub fn from_patterns<I: IntoIterator<Item = String>>(patterns: I) -> Self {
        Self::new(patterns, std::iter::empty())
    }

    /// Builds a matcher with both a sensitive-app blocklist and an optional Safe-Apps Allowlist.
    pub fn new<I1, I2>(sensitive_patterns: I1, allowed_apps: I2) -> Self
    where
        I1: IntoIterator<Item = String>,
        I2: IntoIterator<Item = String>,
    {
        let patterns_lower = sensitive_patterns
            .into_iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        let allowed_lower = allowed_apps
            .into_iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        Self {
            patterns_lower,
            allowed_lower,
        }
    }

    /// Returns `true` when Safe-Apps Allowlist mode is enabled.
    #[inline]
    pub fn is_allowlist_active(&self) -> bool {
        !self.allowed_lower.is_empty()
    }

    /// Returns `RedactionBox`es covering any sensitive window or (when Allowlist mode is enabled)
    /// any unapproved window.
    ///
    /// Fail-closed invariants:
    /// - If allowlist mode is active and `windows` is empty, returns a full-frame `UnapprovedApp`
    ///   blackout so failed/unavailable window enumeration can never fail open.
    /// - If a matched sensitive or unapproved window has unknown geometry (`width == 0 || height == 0`,
    ///   as on Wayland `foreign-toplevel` compositors), returns a full-frame blackout.
    pub fn match_windows(
        &self,
        windows: &[VisibleWindow],
        frame_w: u32,
        frame_h: u32,
    ) -> Vec<RedactionBox> {
        let mut boxes = Vec::new();
        let allowlist_active = !self.allowed_lower.is_empty();
        if allowlist_active && windows.is_empty() {
            if frame_w > 0 && frame_h > 0 {
                boxes.push(RedactionBox::new(
                    Rect::new(0, 0, frame_w, frame_h),
                    DetectionCategory::UnapprovedApp,
                    1.0,
                    DetectionSource::WindowInspector,
                ));
            }
            return boxes;
        }
        for win in windows {
            let category = if self.is_sensitive(win) {
                Some(DetectionCategory::SensitiveApp)
            } else if allowlist_active && !self.is_allowed(win) {
                Some(DetectionCategory::UnapprovedApp)
            } else {
                None
            };

            if let Some(cat) = category {
                if win.rect.width == 0 || win.rect.height == 0 {
                    // Unknown window geometry (e.g., Wayland foreign-toplevel): fail closed.
                    if frame_w > 0 && frame_h > 0 {
                        boxes.push(RedactionBox::new(
                            Rect::new(0, 0, frame_w, frame_h),
                            cat,
                            1.0,
                            DetectionSource::WindowInspector,
                        ));
                    }
                } else if let Some(clamped) = win.rect.clamp_to(frame_w, frame_h) {
                    boxes.push(RedactionBox::new(
                        clamped,
                        cat,
                        1.0,
                        DetectionSource::WindowInspector,
                    ));
                }
            }
        }
        boxes
    }

    /// Checks whether a single window matches any sensitive pattern.
    pub fn is_sensitive(&self, win: &VisibleWindow) -> bool {
        let title_lower = win.title.to_ascii_lowercase();
        let app_lower = win.app_name.to_ascii_lowercase();
        self.patterns_lower
            .iter()
            .any(|pat| title_lower.contains(pat.as_str()) || app_lower.contains(pat.as_str()))
    }

    /// Checks whether a window matches at least one Safe-Apps Allowlist pattern.
    /// Returns `true` when allowlist mode is disabled (`allowed_apps` is empty).
    ///
    /// Matches primarily against `app_name` (exact or token/segment boundary match such as
    /// `"code"` matching `"code"`, `"code-oss"`, `"visual studio code"`, `"com.visualstudio.code"`),
    /// so arbitrary words in untrusted window titles (e.g. `"Your 2FA code — Gmail"`) cannot
    /// bypass the allowlist. Falls back to whole-word/token matching on `title` ONLY when
    /// `app_name` is empty.
    pub fn is_allowed(&self, win: &VisibleWindow) -> bool {
        if self.allowed_lower.is_empty() {
            return true;
        }
        let app_lower = win.app_name.trim().to_ascii_lowercase();
        if !app_lower.is_empty() {
            return self
                .allowed_lower
                .iter()
                .any(|pat| matches_token_boundary(&app_lower, pat.as_str()));
        }
        let title_lower = win.title.trim().to_ascii_lowercase();
        if title_lower.is_empty() {
            return false;
        }
        self.allowed_lower
            .iter()
            .any(|pat| matches_token_boundary(&title_lower, pat.as_str()))
    }
}

/// Returns `true` when `needle` matches `haystack` exactly or on token/segment boundaries
/// (bounded by start/end or non-alphanumeric separators like `-`, `_`, `.`, `/`, or whitespace).
fn matches_token_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let mut search_from = 0;
    while let Some(rel_idx) = haystack[search_from..].find(needle) {
        let start = search_from + rel_idx;
        let end = start + needle.len();
        let left_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        search_from = start + step;
        if search_from >= haystack.len() {
            break;
        }
    }
    false
}
