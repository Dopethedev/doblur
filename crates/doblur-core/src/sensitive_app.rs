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
            .map(|p| normalize_for_match(p.trim()))
            .filter(|p| !p.is_empty())
            .collect();
        let allowed_lower = allowed_apps
            .into_iter()
            .map(|p| normalize_for_match(p.trim()))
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

    /// Matches visible windows when available, or fails closed with a full-frame `SensitiveApp`
    /// blackout when `windows` is `None` (inspector failed/stale) and either allowlist mode is
    /// active or `fail_closed_on_missing` is enabled with non-empty sensitive patterns.
    pub fn match_windows_checked(
        &self,
        windows: Option<&[VisibleWindow]>,
        frame_width: u32,
        frame_height: u32,
        fail_closed_on_missing: bool,
    ) -> Vec<RedactionBox> {
        match windows {
            Some(w) => self.match_windows(w, frame_width, frame_height),
            None => {
                let should_fail_closed = !self.allowed_lower.is_empty()
                    || (fail_closed_on_missing && !self.patterns_lower.is_empty());
                if should_fail_closed && frame_width > 0 && frame_height > 0 {
                    vec![RedactionBox::new(
                        Rect::new(0, 0, frame_width, frame_height),
                        DetectionCategory::SensitiveApp,
                        1.0,
                        DetectionSource::WindowInspector,
                    )]
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Checks whether a single window matches any sensitive pattern.
    pub fn is_sensitive(&self, win: &VisibleWindow) -> bool {
        let title_norm = normalize_for_match(&win.title);
        let app_norm = normalize_for_match(&win.app_name);
        self.patterns_lower
            .iter()
            .any(|pat| title_norm.contains(pat.as_str()) || app_norm.contains(pat.as_str()))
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
        let app_norm = normalize_for_match(&win.app_name);
        let app_trimmed = app_norm.trim();
        if !app_trimmed.is_empty() {
            return self
                .allowed_lower
                .iter()
                .any(|pat| matches_token_boundary(app_trimmed, pat.as_str()));
        }
        let title_norm = normalize_for_match(&win.title);
        let title_trimmed = title_norm.trim();
        if title_trimmed.is_empty() {
            return false;
        }
        self.allowed_lower
            .iter()
            .any(|pat| matches_token_boundary(title_trimmed, pat.as_str()))
    }
}

/// Zero-dependency Unicode sanitizer that defeats obfuscated window titles/app names before
/// case-insensitive matching:
/// - Strips `Cc` control characters, zero-width spaces/joiners, soft hyphens, and bidi overrides.
/// - Folds fullwidth ASCII (`U+FF01..=U+FF5E`) to standard ASCII.
/// - Folds common Cyrillic & Greek Latin-lookalike homoglyphs to lowercase ASCII.
pub fn normalize_for_match(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if is_invisible_or_control(ch) {
            continue;
        }
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            if let Some(ascii) = char::from_u32((ch as u32) - 0xFF01 + 0x21) {
                out.push(ascii.to_ascii_lowercase());
                continue;
            }
        }
        if let Some(folded) = fold_homoglyph(ch) {
            out.push(folded);
            continue;
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

#[inline]
fn is_invisible_or_control(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{00AD}'
                | '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{FEFF}'
        )
}

#[inline]
fn fold_homoglyph(ch: char) -> Option<char> {
    match ch {
        // Cyrillic Latin-lookalike homoglyphs (uppercase + lowercase)
        '\u{0410}' | '\u{0430}' => Some('a'), // А, а
        '\u{0412}' | '\u{0432}' => Some('b'), // В, в
        '\u{0421}' | '\u{0441}' => Some('c'), // С, с
        '\u{0500}' | '\u{0501}' => Some('d'), // Ԁ, ԁ
        '\u{0415}' | '\u{0435}' => Some('e'), // Е, е
        '\u{041D}' | '\u{043D}' | '\u{04BB}' => Some('h'), // Н, н, һ
        '\u{0406}' | '\u{0456}' => Some('i'), // І, і
        '\u{0408}' | '\u{0458}' => Some('j'), // Ј, ј
        '\u{041A}' | '\u{043A}' => Some('k'), // К, к
        '\u{04CF}' => Some('l'),              // ӏ
        '\u{041C}' | '\u{043C}' => Some('m'), // М, м
        '\u{041E}' | '\u{043E}' => Some('o'), // О, о
        '\u{0420}' | '\u{0440}' => Some('p'), // Р, р
        '\u{0405}' | '\u{0455}' => Some('s'), // Ѕ, ѕ
        '\u{0422}' | '\u{0442}' => Some('t'), // Т, т
        '\u{0475}' => Some('v'),              // ѵ
        '\u{051C}' | '\u{051D}' => Some('w'), // Ԝ, ԝ
        '\u{0425}' | '\u{0445}' => Some('x'), // Х, х
        '\u{0423}' | '\u{0443}' => Some('y'), // У, у
        // Greek Latin-lookalike homoglyphs (uppercase + lowercase)
        '\u{0391}' | '\u{03B1}' => Some('a'), // Α, α
        '\u{0392}' => Some('b'),              // Β
        '\u{0395}' | '\u{03B5}' => Some('e'), // Ε, ε
        '\u{0396}' => Some('z'),              // Ζ
        '\u{0397}' => Some('h'),              // Η
        '\u{0399}' | '\u{03B9}' => Some('i'), // Ι, ι
        '\u{039A}' | '\u{03BA}' => Some('k'), // Κ, κ
        '\u{039C}' => Some('m'),              // Μ
        '\u{039D}' => Some('n'),              // Ν
        '\u{039F}' | '\u{03BF}' => Some('o'), // Ο, ο
        '\u{03A1}' | '\u{03C1}' => Some('p'), // Ρ, ρ
        '\u{03A4}' => Some('t'),              // Τ
        '\u{03A5}' | '\u{03C5}' => Some('y'), // Υ, υ
        '\u{03BD}' => Some('v'),              // ν
        '\u{03A7}' | '\u{03C7}' => Some('x'), // Χ, χ
        _ => None,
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
