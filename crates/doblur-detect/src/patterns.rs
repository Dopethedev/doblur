use std::collections::HashMap;
use std::fmt;
use std::net::Ipv6Addr;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use doblur_core::DetectionCategory;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, Zeroizing};

use crate::error::DetectError;

/// Maximum number of user-defined custom regex patterns permitted.
pub const MAX_CUSTOM_REGEXES: usize = 128;
/// Maximum byte length of a single user-defined custom regex pattern.
pub const MAX_CUSTOM_REGEX_LEN: usize = 2048;
/// Maximum number of user-defined custom blocklist entries permitted.
pub const MAX_CUSTOM_BLOCKLIST: usize = 2048;
const CUSTOM_REGEX_SIZE_LIMIT: usize = 256 * 1024;
const CUSTOM_REGEX_DFA_SIZE_LIMIT: usize = 256 * 1024;
const CUSTOM_REGEX_NEST_LIMIT: u32 = 32;

const fn default_true() -> bool {
    true
}

const fn default_entropy_min_len() -> usize {
    20
}

const fn default_entropy_threshold() -> f64 {
    4.2
}

/// Configuration controlling Layer 1 secret, PII, entropy, and custom blocklist detection.
///
/// The manual `Debug` implementation intentionally prints only counts for `custom_blocklist`
/// and `custom_regexes` so user-supplied sensitive keywords or patterns never leak into logs,
/// and `Drop` zeroizes every string in `custom_blocklist` and `custom_regexes`.
#[derive(Clone, Serialize, Deserialize)]
pub struct SecretRuleConfig {
    #[serde(default = "default_true")]
    pub detect_api_keys: bool,
    #[serde(default = "default_true")]
    pub detect_env_secrets: bool,
    #[serde(default = "default_true")]
    pub detect_jwts: bool,
    #[serde(default = "default_true")]
    pub detect_db_urls: bool,
    #[serde(default = "default_true")]
    pub detect_private_keys: bool,
    #[serde(default = "default_true")]
    pub detect_emails: bool,
    #[serde(default = "default_true")]
    pub detect_credit_cards: bool,
    #[serde(default = "default_true")]
    pub detect_phones: bool,
    #[serde(default)]
    pub detect_ips: bool,
    #[serde(default = "default_true")]
    pub ignore_localhost_ips: bool,
    #[serde(default)]
    pub detect_user_paths: bool,
    #[serde(default = "default_true")]
    pub detect_crypto_wallets: bool,
    #[serde(default = "default_true")]
    pub detect_high_entropy: bool,
    #[serde(default = "default_entropy_min_len")]
    pub entropy_min_len: usize,
    #[serde(default = "default_entropy_threshold")]
    pub entropy_threshold: f64,
    #[serde(default)]
    pub custom_blocklist: Vec<String>,
    #[serde(default)]
    pub custom_regexes: Vec<String>,
}

impl fmt::Debug for SecretRuleConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretRuleConfig")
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
            .finish()
    }
}

impl Drop for SecretRuleConfig {
    fn drop(&mut self) {
        for entry in &mut self.custom_blocklist {
            entry.zeroize();
        }
        for pattern in &mut self.custom_regexes {
            pattern.zeroize();
        }
    }
}

impl Default for SecretRuleConfig {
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
        }
    }
}

/// A matched sensitive byte range inside a single line of text.
///
/// Intentionally stores NO matched substring so raw secrets can never leak into logs.
#[derive(Debug, Clone, PartialEq)]
pub struct TextSpanMatch {
    /// Start byte index (inclusive) in the scanned line.
    pub start_byte: usize,
    /// End byte index (exclusive) in the scanned line.
    pub end_byte: usize,
    /// Classification category.
    pub category: DetectionCategory,
    /// Detection confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// When `true`, OCR box mapping extends through the end of the current token/line
    /// so mid-secret OCR typos (`0`/`O`, `l`/`1`) cannot leak trailing characters.
    pub redact_to_line_end: bool,
}

struct CompiledPattern {
    regex: Regex,
    category: DetectionCategory,
    confidence: f32,
    /// Optional capture group index whose span should be masked (None = full match).
    value_group: Option<usize>,
    redact_to_line_end: bool,
}

/// Layer 1 compiled pattern + context + Shannon entropy + Luhn + custom blocklist classifier.
///
/// Zero regex compilation occurs on the hot path; all patterns are compiled once on construction.
pub struct SecretClassifier {
    config: SecretRuleConfig,
    api_key_patterns: Vec<CompiledPattern>,
    aws_key_pattern: Regex,
    auth_infra_patterns: Vec<CompiledPattern>,
    pem_begin_pattern: Regex,
    pem_end_pattern: Regex,
    env_pattern: Regex,
    email_pattern: Regex,
    credit_card_pattern: Regex,
    phone_pattern: Regex,
    intl_phone_pattern: Regex,
    ipv4_pattern: Regex,
    ipv6_pattern: Regex,
    user_path_pattern: Regex,
    eth_wallet_pattern: Regex,
    btc_bech32_pattern: Regex,
    seed_phrase_pattern: Regex,
    numbered_seed_pattern: Regex,
    seed_header_pattern: Regex,
    table_key_label_pattern: Regex,
    uuid_pattern: Regex,
    hex_hash_pattern: Regex,
    context_keywords: AhoCorasick,
    custom_blocklist: Option<AhoCorasick>,
    custom_regexes: Vec<Regex>,
}

impl std::fmt::Debug for SecretClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecretClassifier")
            .field("config", &self.config)
            .field("api_key_patterns", &self.api_key_patterns.len())
            .field("custom_regexes", &self.custom_regexes.len())
            .finish()
    }
}

impl SecretClassifier {
    /// Builds and compiles all Layer 1 patterns from `config`.
    pub fn new(config: SecretRuleConfig) -> Result<Self, DetectError> {
        let api_key_specs: &[(&str, DetectionCategory, f32, bool)] = &[
            // OpenAI (standard, project, service account, admin; tolerates OCR case `S` and space after hyphen)
            (
                r"\b[sS]k-\s?(?:proj|svcacct|admin|live|test)-\s?[A-Za-z0-9_?-]{12,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\b[sS]k-\s?[A-Za-z0-9]{20,}",
                DetectionCategory::ApiKey,
                0.96,
                true,
            ),
            // Anthropic (tolerates OCR case `S` and space after hyphen)
            (
                r"\b[sS]k-\s?ant-\s?[A-Za-z0-9_?-]{12,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Google API Key
            (
                r"\bAIza[0-9A-Za-z_-]{20,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // GitHub PATs & OAuth tokens (tolerates OCR `_` -> `-`/space and minor mid-token OCR glitches)
            (
                r"\b(?:ghp|gho|ghu|ghs|ghr)[_\-\s]{1,2}[A-Za-z0-9]{4,}[A-Za-z0-9\\?$]{16,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bgithub_pat_[A-Za-z0-9_]{20,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Stripe live / restricted / publishable / test keys (tolerates OCR case `Live`, `_` -> `-`/space, `l` -> `1`)
            (
                r"(?i)\b(?:sk|rk|pk)[_\-\s]{0,2}(?:[l1]ive|test)[_\-\s]{0,2}[0-9A-Za-z?$]{16,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Stripe webhook signing secret
            (
                r"\bwhsec[_\-]\s?[A-Za-z0-9]{24,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Slack bot / user / legacy / app tokens
            (
                r"\bxox[bpoas]-[0-9A-Za-z-]{10,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bxapp-\d-[0-9A-Za-z-]{20,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // SendGrid
            (
                r"\bSG\.[A-Za-z0-9_-]{14,}\.[A-Za-z0-9_-]{14,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Hugging Face
            (
                r"\bhf_[A-Za-z0-9]{20,}",
                DetectionCategory::ApiKey,
                0.98,
                true,
            ),
            // Groq, Perplexity, xAI, Replicate
            (
                r"\bgsk_[A-Za-z0-9]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bpplx-[A-Za-z0-9]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bxai-[A-Za-z0-9]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\br8_[A-Za-z0-9]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Cloud / Infra: DigitalOcean, Supabase, Vercel, Databricks
            (
                r"\bdo[por]_v1_[a-fA-F0-9]{48,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bsbp_[a-fA-F0-9]{32,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bsb_secret_[A-Za-z0-9_-]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bvercel_[A-Za-z0-9_-]{20,}\b",
                DetectionCategory::ApiKey,
                0.98,
                true,
            ),
            (
                r"\bdapi[a-fA-F0-9]{32}\b",
                DetectionCategory::ApiKey,
                0.98,
                true,
            ),
            // VCS & Package Registries: GitLab, npm, PyPI, Docker Hub, crates.io, Postman, Linear
            (
                r"\bgl(?:pat|rt|oas|cbt|dt)-\s?[A-Za-z0-9_-]{18,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bnpm_\s?[A-Za-z0-9]{24,}",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bpypi-[A-Za-z0-9_-]{32,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bdckr_pat_[A-Za-z0-9_-]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bcio[A-Za-z0-9]{28,}\b",
                DetectionCategory::ApiKey,
                0.97,
                true,
            ),
            (
                r"\bPMAK-[a-fA-F0-9]{24}-[a-fA-F0-9]{34}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\blin_api_[A-Za-z0-9]{24,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Payments / SaaS: Square, Shopify, Resend, Mailgun
            (
                r"\bsq0(?:atp|csp)-[A-Za-z0-9_-]{20,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bsh(?:pat|pss|pca|ppa)_[a-fA-F0-9]{24,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\bre_[A-Za-z0-9_]{20,}\b",
                DetectionCategory::ApiKey,
                0.97,
                true,
            ),
            (
                r"\bkey-[a-fA-F0-9]{32}\b",
                DetectionCategory::ApiKey,
                0.98,
                true,
            ),
            // Chat & Webhooks: Slack Webhook, Discord Webhook, Discord Bot Token, Telegram Bot Token
            (
                r"https?\s*[:;]?/{1,2}\s*hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"https?\s*[:;]?/{1,2}\s*(?:ptb\.|canary\.)?discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            (
                r"\b[MN][A-Za-z\d]{23,28}\.[A-Za-z\d_-]{6}\.[A-Za-z\d_-]{27,}\b",
                DetectionCategory::ApiKey,
                0.98,
                true,
            ),
            (
                r"\b\d{8,11}:AA[A-Za-z0-9_-]{30,}\b",
                DetectionCategory::ApiKey,
                0.99,
                true,
            ),
            // Twilio Account SID / API Key SID
            (
                r"\b(?:AC|SK)[0-9a-f]{32}\b",
                DetectionCategory::ApiKey,
                0.94,
                true,
            ),
        ];

        let mut api_key_patterns = Vec::with_capacity(api_key_specs.len());
        for &(pat, cat, conf, to_end) in api_key_specs {
            api_key_patterns.push(CompiledPattern {
                regex: Regex::new(pat)?,
                category: cat,
                confidence: conf,
                value_group: None,
                redact_to_line_end: to_end,
            });
        }

        // AWS Access Key ID: exact `AKIA`/`ASIA` prefix + 16 chars (validated for mostly upper/digit
        // so minor OCR case confusion like `l`/`o` still matches without false-positiving words).
        let aws_key_pattern = Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Za-z]{16}\b")?;

        // Tolerant of OCR collapsing `-----` into a single `—` or dropping thin dashes entirely.
        let pem_begin_pattern =
            Regex::new(r"(?i)(?:[-–—_=]*\s*)?\bBEGIN\s+(?:[A-Z0-9-]+\s+){0,3}PRIVATE\s+KEY\b")?;
        let pem_end_pattern =
            Regex::new(r"(?i)(?:[-–—_=]*\s*)?\bEND\s+(?:[A-Z0-9-]+\s+){0,3}PRIVATE\s+KEY\b")?;

        let auth_infra_patterns = vec![
            // JWTs (header.payload[.signature], tolerant of OCR `.`/`,` or spacing)
            CompiledPattern {
                regex: Regex::new(
                    r"\bey[Jj][A-Za-z0-9_-]{6,}\s*[.,]\s*ey[Jj][A-Za-z0-9_-]{6,}(?:\s*[.,]\s*[A-Za-z0-9_-]*)?",
                )?,
                category: DetectionCategory::Jwt,
                confidence: 0.99,
                value_group: None,
                redact_to_line_end: true,
            },
            // Standard JWT base64 headers (`{"alg":` = `eyJhbGci`, `{"typ":` = `eyJ0eXAi`)
            // catches JWTs even when OCR garbles the inner `.eyJ` separator or `J`/`l`/`1`
            CompiledPattern {
                regex: Regex::new(r"\bey[JjIl1](?:hbGci|0eXAi)[A-Za-z0-9_.,-]{10,}")?,
                category: DetectionCategory::Jwt,
                confidence: 0.98,
                value_group: None,
                redact_to_line_end: true,
            },
            // Structural JWT fallback (base64url.base64url.base64url, each segment >= 16 chars)
            // catches JWTs even when OCR corrupts the `eyJ` prefix
            CompiledPattern {
                regex: Regex::new(
                    r"\b[A-Za-z0-9_-]{18,}\.[A-Za-z0-9_-]{18,}\.[A-Za-z0-9_-]{16,}\b",
                )?,
                category: DetectionCategory::Jwt,
                confidence: 0.95,
                value_group: None,
                redact_to_line_end: true,
            },
            // Bearer token header value (tolerates OCR converting `_` inside prefixed tokens like `tkn_live_...` to spaces)
            CompiledPattern {
                regex: Regex::new(
                    r"(?i)\bBearer\s+((?:[A-Za-z0-9._~+/=-]{2,12}\s+){0,2}[A-Za-z0-9._~+/=?-]{12,})",
                )?,
                category: DetectionCategory::Jwt,
                confidence: 0.95,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // Basic auth header value
            CompiledPattern {
                regex: Regex::new(r"(?i)\bBasic\s+([A-Za-z0-9+/]{12,}={0,2})")?,
                category: DetectionCategory::EnvSecret,
                confidence: 0.95,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // Database URLs with embedded credentials (supports password-only `redis://:pass@host`
            // and tolerates JetBrainsMono `://` ligature & OCR space glitches)
            CompiledPattern {
                regex: Regex::new(
                    r#"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps)\s*[:;]?\s*/{1,2}\s*([^:\s/@]*(?: [^:\s/@]+)?:\s*[^@\s/]+@[^\s"']+)"#,
                )?,
                category: DetectionCategory::DbUrl,
                confidence: 0.99,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // OCR-resilient Database URL fallback when `@` is misread as `0`/`Q`/`?`:
            // matches `scheme://:password...` or `scheme://user:non_port_password...` (requires non-digit
            // password chars after `:` so credential-free `postgres://host:5432/db` never false-positives)
            CompiledPattern {
                regex: Regex::new(
                    r#"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps)\s*[:;]?\s*/{1,2}\s*([^:\s/@]*(?: [^:\s/@]+)?:\s*[^/\s"']*?[A-Za-z!$&*|,?][^/\s"']*(?:/[^\s"']*)?)"#,
                )?,
                category: DetectionCategory::DbUrl,
                confidence: 0.97,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // HTTP/HTTPS URLs with embedded basic-auth credentials (`https://user:pass@host`)
            CompiledPattern {
                regex: Regex::new(
                    r#"(?i)\bhttps?\s*[:;]?\s*/{1,2}\s*([^:\s/@]+:[^@\s/]+@[^\s"']+)"#,
                )?,
                category: DetectionCategory::DbUrl,
                confidence: 0.98,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // PEM private key block headers (tolerant of OCR dash count and spacing)
            CompiledPattern {
                regex: pem_begin_pattern.clone(),
                category: DetectionCategory::PrivateKey,
                confidence: 1.0,
                value_group: None,
                redact_to_line_end: true,
            },
            // HTTP Cookie / Set-Cookie header values (keeps header name readable)
            CompiledPattern {
                regex: Regex::new(r"(?i)\b(?:Set-)?Cookie\s*:\s*([^\s][^\n]{5,})")?,
                category: DetectionCategory::EnvSecret,
                confidence: 0.94,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // HTTP X-API-Key / X-Auth-Token header values
            CompiledPattern {
                regex: Regex::new(
                    r"(?i)\bX-(?:Api-Key|Auth-Token|Access-Token)\s*:\s*([^\s]{8,})",
                )?,
                category: DetectionCategory::ApiKey,
                confidence: 0.96,
                value_group: Some(1),
                redact_to_line_end: true,
            },
            // CLI `curl` basic auth `-u` / `--user` credentials
            CompiledPattern {
                regex: Regex::new(
                    r#"(?i)\bcurl\b[^\n]*?\s(?:-u|--user)(?:=|\s+)["']?([^\s"']+:[^\s"']+)["']?"#,
                )?,
                category: DetectionCategory::EnvSecret,
                confidence: 0.95,
                value_group: Some(1),
                redact_to_line_end: false,
            },
            // CLI long secret flags (`--password`, `--token`, `--api-key`, `--secret`)
            CompiledPattern {
                regex: Regex::new(
                    r#"(?i)(?:^|\s)--(?:password|token|api-key|secret)(?:=|\s+)["']?([^\s"']{8,})["']?"#,
                )?,
                category: DetectionCategory::EnvSecret,
                confidence: 0.94,
                value_group: Some(1),
                redact_to_line_end: false,
            },
            // CLI `docker login`, `mysql`, `psql`, `redis-cli` short password flags (`-p` / `-a`)
            CompiledPattern {
                regex: Regex::new(
                    r#"(?i)\b(?:docker\s+login|mysql|psql|redis-cli)\b[^\n]*?\s(?:-p|-a)\s+["']?([^\s"']{6,})["']?"#,
                )?,
                category: DetectionCategory::EnvSecret,
                confidence: 0.95,
                value_group: Some(1),
                redact_to_line_end: false,
            },
            // Uppercase env-var DB/admin password line where JPEG/OCR dropped the `=` delimiter
            CompiledPattern {
                regex: Regex::new(
                    r"\b(?:DB|DATABASE|ADMIN|ROOT|PG|REDIS|MYSQL)[_ ]PASS[WV]ORD\s+([^\s=:]{6,}(?:\s+[^\s]{4,})?)",
                )?,
                category: DetectionCategory::EnvSecret,
                confidence: 0.93,
                value_group: Some(1),
                redact_to_line_end: true,
            },
        ];

        // `.env`, JSON, JS, Python, YAML & config key-value secret assignments:
        // supports quoted keys (`"api_key": "..."`, `'password': '...'`), hyphenated keys
        // (`api-key: ...`, `private-key: ...`), OCR space-for-underscore compound keys
        // (`OPENAI API KEY=`, `STRIPE SECRET KEY=`, `DATABASE URL=`, `ADMIN EMAIL=`, `GH PAT=`,
        // `AWS ACCESS KEY ID=`, `"api key":`), and `#` inside passwords.
        let env_pattern = Regex::new(
            r#"(?i)(?:^|[^A-Za-z0-9_-])["']?((?:[A-Za-z0-9_-]*(?:AP[I1?][_\-\s]{1,2}KEY|SECRET|TOKEN|PASS[WV]ORD|PASSWD|[_\-\s]{1,2}PASS\b|PWD|PRIVATE[_\-\s]{1,2}KEY|DATABASE[_\-\s]{1,2}UR[IL]|PG[_\-\s]{1,2}UR[IL]|DB[_\-\s]{1,2}UR[IL]|MONGO(?:DB)?[_\-\s]{1,2}UR[IL]|REDIS[_\-\s]{1,2}UR[IL]|ACCESS[_\-\s]{1,2}KEY(?:[_\-\s]{1,2}ID)?|CLIENT[_\-\s]{1,2}SECRET|AUTH[_\-\s]{1,2}KEY|WEBHOOK(?:[_\-\s]{1,2}(?:SECRET|URL|URI))?|SIGNING[_\-\s]{1,2}KEY|(?:STRIPE|OPENAI|ANTHROPIC|AWS|LIVE|MASTER)[_\-\s]{1,2}(?:[A-Z0-9]+[_\-\s]{1,2}){0,2}KEY(?:[_\-\s]{1,2}ID)?|JWT|BEARER|CREDENTIAL|(?:GH|GITHUB|GITLAB|DOCKER|NPM|PERSONAL|ACCESS|AUTH)[_\-\s]{1,2}PAT|(?:ADMIN|BILLING|PERSONAL|PRIVATE|USER|CONTACT|SUPPORT|WORK|ACCOUNT|ALERT|SPEAKER|OWNER|DEVOPS|OPS|PRIMARY|RECOVERY|LOGIN)[_\-\s]{1,2}EMAIL|KEY)[A-Za-z0-9_-]*))["']?\s*[:=]\s*("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|[^\s][^\n]*)"#,
        )?;

        let email_pattern = Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")?;

        // Candidate credit card digit groups (13–19 digits: hyphenated / spaced-hyphen,
        // space-grouped 4-4-4-4 or 4-6-5 Amex, or bare 13–19 digits).
        // Structured by delimiter style with non-consuming Rust boundary checks so adjacent
        // cards separated by a single space never bleed into each other.
        let credit_card_pattern = Regex::new(
            r"\d{3,6}(?:[ ]{0,2}-[ ]{0,2}\d{2,6}){2,4}|\d{4}(?: \d{4}){2,3}|\d{4} \d{6} \d{5}|\d{13,19}",
        )?;

        // Formatted NANP/US phone numbers (boundary checks performed in Rust without consuming separators).
        let phone_pattern = Regex::new(
            r"(?:\+[1-9]\d{0,2}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}",
        )?;
        // International E.164-style formatted phone numbers (validated to 8–15 total digits).
        let intl_phone_pattern =
            Regex::new(r"\+[1-9]\d{0,2}[\s.-](?:\(?\d{2,4}\)?[\s.-]){1,3}\d{3,6}")?;

        let ipv4_pattern = Regex::new(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b",
        )?;

        // Full and compressed (`::`) IPv6 candidates, validated with `std::net::Ipv6Addr::parse`.
        let ipv6_pattern = Regex::new(r"(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}")?;

        // OS home directory username paths (`/home/<user>`, `/Users/<user>`, `C:\Users\<user>`)
        let user_path_pattern =
            Regex::new(r"(?:/home/|/Users/|[A-Za-z]:\\Users\\)([A-Za-z0-9._-]{2,64})")?;

        // Ethereum / EVM 40-hex wallet addresses & Bitcoin Bech32 addresses
        let eth_wallet_pattern = Regex::new(r"\b0x[a-fA-F0-9]{40}\b")?;
        let btc_bech32_pattern = Regex::new(r"\bbc1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{25,59}\b")?;
        // Contextual crypto seed / recovery / secret / mnemonic / backup phrases (plain or numbered)
        let seed_phrase_pattern = Regex::new(
            r"(?i)\b(?:seed|recovery|secret|mnemonic|backup)\s*(?:phrase|words?)?\s*[:=]?\s*((?:\d{1,2}[.)]\s*)?[a-z]{3,12}(?:\s+(?:\d{1,2}[.)]\s*)?[a-z]{3,12}){5,})",
        )?;
        // Standalone numbered seed phrase (e.g. `1. witch 2. collapse 3. practice ...`)
        let numbered_seed_pattern =
            Regex::new(r"(?i)\b\d{1,2}[.)]\s*[a-z]{3,12}(?:\s+\d{1,2}[.)]\s*[a-z]{3,12}){5,}\b")?;
        // Header line introducing a multi-line seed/recovery phrase block
        let seed_header_pattern = Regex::new(
            r"(?i)\b(?:seed\s+phrase|recovery\s+phrase|secret\s+phrase|mnemonic(?:\s+phrase|\s+words?)?|backup\s+words?|recovery\s+words?|seed\s+words?)\b",
        )?;
        // Left-column label for two-column / table key-value UI layouts
        let table_key_label_pattern = Regex::new(
            r"(?i)^\s*(?:(?:my|aws|app|db|database|client|webhook|signing|private|master|root|admin|api|secret|service|oauth|personal)\s+){0,2}(?:secret\s+key|api\s+key|access\s+token|auth\s+token|refresh\s+token|bearer\s+token|password|passwd|private\s+key|client\s+secret|signing\s+secret|webhook\s+secret|access\s+key(?:\s+id)?|secret\s+access\s+key|connection\s+string|recovery\s+key|api\s+token)\s*:?\s*$",
        )?;

        let uuid_pattern =
            Regex::new(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")?;
        let hex_hash_pattern = Regex::new(r"^[0-9a-f]{32,64}$")?;

        let context_keywords = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "secret", "token", "key", "auth", "pass", "pwd", "cred", "bearer", "api",
                "private", "signing", "webhook", "session", "cookie", "jwt",
            ])
            .map_err(|e| DetectError::BlocklistBuild(e.to_string()))?;

        let filtered_blocklist: Vec<&str> = config
            .custom_blocklist
            .iter()
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty())
            .collect();
        if filtered_blocklist.len() > MAX_CUSTOM_BLOCKLIST {
            return Err(DetectError::BlocklistBuild(format!(
                "custom_blocklist exceeds maximum of {MAX_CUSTOM_BLOCKLIST} entries"
            )));
        }
        let custom_blocklist = if filtered_blocklist.is_empty() {
            None
        } else {
            Some(
                AhoCorasickBuilder::new()
                    .ascii_case_insensitive(true)
                    .build(filtered_blocklist)
                    .map_err(|e| DetectError::BlocklistBuild(e.to_string()))?,
            )
        };

        let non_empty_regexes: Vec<&str> = config
            .custom_regexes
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if non_empty_regexes.len() > MAX_CUSTOM_REGEXES {
            return Err(DetectError::RegexCompile(regex::Error::Syntax(format!(
                "custom_regexes exceeds maximum of {MAX_CUSTOM_REGEXES} patterns"
            ))));
        }
        let mut custom_regexes = Vec::with_capacity(non_empty_regexes.len());
        for trimmed in non_empty_regexes {
            if trimmed.len() > MAX_CUSTOM_REGEX_LEN {
                return Err(DetectError::RegexCompile(regex::Error::Syntax(format!(
                    "custom regex exceeds maximum length of {MAX_CUSTOM_REGEX_LEN} bytes"
                ))));
            }
            let re = RegexBuilder::new(trimmed)
                .size_limit(CUSTOM_REGEX_SIZE_LIMIT)
                .dfa_size_limit(CUSTOM_REGEX_DFA_SIZE_LIMIT)
                .nest_limit(CUSTOM_REGEX_NEST_LIMIT)
                .build()?;
            custom_regexes.push(re);
        }

        Ok(Self {
            config,
            api_key_patterns,
            aws_key_pattern,
            auth_infra_patterns,
            pem_begin_pattern,
            pem_end_pattern,
            env_pattern,
            email_pattern,
            credit_card_pattern,
            phone_pattern,
            intl_phone_pattern,
            ipv4_pattern,
            ipv6_pattern,
            user_path_pattern,
            eth_wallet_pattern,
            btc_bech32_pattern,
            seed_phrase_pattern,
            numbered_seed_pattern,
            seed_header_pattern,
            table_key_label_pattern,
            uuid_pattern,
            hex_hash_pattern,
            context_keywords,
            custom_blocklist,
            custom_regexes,
        })
    }

    /// Borrows the active rule configuration.
    pub fn config(&self) -> &SecretRuleConfig {
        &self.config
    }

    /// Returns `true` if `line` is a PEM private key `BEGIN` header.
    pub(crate) fn is_pem_begin_line(&self, line: &str) -> bool {
        self.config.detect_private_keys && self.pem_begin_pattern.is_match(line)
    }

    /// Returns `true` if `line` is a PEM private key `END` footer.
    pub(crate) fn is_pem_end_line(&self, line: &str) -> bool {
        self.config.detect_private_keys && self.pem_end_pattern.is_match(line)
    }

    /// Returns `true` if `line` introduces a multi-line seed/recovery phrase block.
    pub(crate) fn is_seed_header_line(&self, line: &str) -> bool {
        self.config.detect_crypto_wallets && self.seed_header_pattern.is_match(line)
    }

    /// Returns `true` if `line` is a left-column label for a sensitive table/two-column row.
    pub(crate) fn is_table_secret_label(&self, line: &str) -> bool {
        (self.config.detect_env_secrets || self.config.detect_api_keys)
            && self.table_key_label_pattern.is_match(line)
    }

    /// Scans a single line of text and returns merged, non-overlapping sensitive byte spans.
    ///
    /// When `line` contains non-ASCII characters, also runs a normalized shadow scan stripping
    /// zero-width/bidi/soft-hyphen obfuscators and folding fullwidth ASCII + non-ASCII spaces,
    /// translating matched spans cleanly back to original UTF-8 byte boundaries.
    ///
    /// Never logs or retains the input text.
    pub fn scan_line(&self, line: &str) -> Vec<TextSpanMatch> {
        if line.is_empty() {
            return Vec::new();
        }
        let mut matches = Vec::new();
        self.scan_line_raw(line, &mut matches);

        if !line.is_ascii() {
            if let Some(shadow) = build_normalized_shadow(line) {
                let mut shadow_matches = Vec::new();
                self.scan_line_raw(&shadow.text, &mut shadow_matches);
                for sm in shadow_matches {
                    if sm.start_byte < sm.end_byte && sm.end_byte <= shadow.byte_map.len() {
                        let orig_start = shadow.byte_map[sm.start_byte].0;
                        let orig_end = shadow.byte_map[sm.end_byte - 1].1;
                        if orig_start < orig_end
                            && orig_end <= line.len()
                            && line.is_char_boundary(orig_start)
                            && line.is_char_boundary(orig_end)
                        {
                            matches.push(TextSpanMatch {
                                start_byte: orig_start,
                                end_byte: orig_end,
                                category: sm.category,
                                confidence: sm.confidence,
                                redact_to_line_end: sm.redact_to_line_end,
                            });
                        }
                    }
                }
            }
        }

        merge_overlapping_spans(matches)
    }

    fn scan_line_raw(&self, line: &str, matches: &mut Vec<TextSpanMatch>) {
        // 1. Cloud / AI API keys
        if self.config.detect_api_keys {
            for pat in &self.api_key_patterns {
                self.collect_pattern_matches(line, pat, matches);
            }
            for m in self.aws_key_pattern.find_iter(line) {
                let suffix = &m.as_str()[4..];
                let upper_or_digit = suffix
                    .bytes()
                    .filter(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    .count();
                if upper_or_digit >= 12 {
                    matches.push(TextSpanMatch {
                        start_byte: m.start(),
                        end_byte: m.end(),
                        category: DetectionCategory::ApiKey,
                        confidence: 0.99,
                        redact_to_line_end: true,
                    });
                }
            }
        }

        // 2. Auth & infrastructure (JWT, Bearer, Basic, DB URLs, PEM headers)
        for pat in &self.auth_infra_patterns {
            let enabled = match pat.category {
                DetectionCategory::ApiKey => self.config.detect_api_keys,
                DetectionCategory::Jwt => self.config.detect_jwts,
                DetectionCategory::DbUrl => self.config.detect_db_urls,
                DetectionCategory::PrivateKey => self.config.detect_private_keys,
                DetectionCategory::EnvSecret => self.config.detect_env_secrets,
                _ => true,
            };
            if enabled {
                self.collect_pattern_matches(line, pat, matches);
            }
        }

        // 3. `.env`, JSON, YAML & config secret assignments (preserve variable name, mask value only!)
        if self.config.detect_env_secrets {
            for caps in self.env_pattern.captures_iter(line) {
                if let (Some(key_m), Some(val_m)) = (caps.get(1), caps.get(2)) {
                    let key_upper = key_m.as_str().to_ascii_uppercase();
                    // Avoid false positives on benign UI/code keys like `PRIMARY_KEY`, `FOREIGN_KEY`, `SORT_KEY`, `HOTKEY`.
                    if is_benign_key_name(&key_upper) {
                        continue;
                    }
                    let raw_val = val_m.as_str();
                    let is_quoted =
                        (raw_val.starts_with('"') && raw_val.ends_with('"') && raw_val.len() >= 2)
                            || (raw_val.starts_with('\'')
                                && raw_val.ends_with('\'')
                                && raw_val.len() >= 2);
                    let val_clean = if is_quoted {
                        raw_val
                    } else {
                        strip_unquoted_inline_comment(raw_val).trim_end()
                    };
                    if val_clean.is_empty()
                        || is_trivial_placeholder_value(val_clean)
                        || is_non_secret_code_value(val_clean, is_quoted, &key_upper)
                    {
                        continue;
                    }
                    let end = val_m.start() + val_clean.len();
                    let rest = line[val_m.end()..].trim();
                    let has_trailing_fields = is_quoted
                        && !rest.is_empty()
                        && !matches!(rest, "," | ";" | "}" | "}," | "};")
                        && !rest.starts_with('#')
                        && !rest.starts_with("//");
                    let category = if key_upper.ends_with("EMAIL") {
                        DetectionCategory::Email
                    } else {
                        DetectionCategory::EnvSecret
                    };
                    matches.push(TextSpanMatch {
                        start_byte: val_m.start(),
                        end_byte: end,
                        category,
                        confidence: 0.95,
                        redact_to_line_end: !has_trailing_fields,
                    });
                }
            }
        }

        // 4. Emails
        if self.config.detect_emails {
            for m in self.email_pattern.find_iter(line) {
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::Email,
                    confidence: 0.92,
                    redact_to_line_end: false,
                });
            }
        }

        // 5. Credit cards with strict Luhn checksum validation (non-consuming boundaries)
        if self.config.detect_credit_cards {
            for m in self.credit_card_pattern.find_iter(line) {
                let prev_is_digit = line[..m.start()]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_digit());
                let next_is_digit = line[m.end()..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit());
                if !prev_is_digit && !next_is_digit && is_valid_credit_card(m.as_str()) {
                    matches.push(TextSpanMatch {
                        start_byte: m.start(),
                        end_byte: m.end(),
                        category: DetectionCategory::CreditCard,
                        confidence: 0.98,
                        redact_to_line_end: false,
                    });
                }
            }
        }

        // 6. Phone numbers (NANP + international E.164 formatted, non-consuming boundaries)
        if self.config.detect_phones {
            for m in self.phone_pattern.find_iter(line) {
                let prev_is_alnum = line[..m.start()]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                let next_is_alnum = line[m.end()..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                if !prev_is_alnum && !next_is_alnum {
                    matches.push(TextSpanMatch {
                        start_byte: m.start(),
                        end_byte: m.end(),
                        category: DetectionCategory::Phone,
                        confidence: 0.85,
                        redact_to_line_end: false,
                    });
                }
            }
            for m in self.intl_phone_pattern.find_iter(line) {
                let prev_is_alnum = line[..m.start()]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                let next_is_alnum = line[m.end()..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                let digit_count = m.as_str().bytes().filter(u8::is_ascii_digit).count();
                if !prev_is_alnum && !next_is_alnum && (8..=15).contains(&digit_count) {
                    matches.push(TextSpanMatch {
                        start_byte: m.start(),
                        end_byte: m.end(),
                        category: DetectionCategory::Phone,
                        confidence: 0.86,
                        redact_to_line_end: false,
                    });
                }
            }
        }

        // 7. IP addresses (optional)
        if self.config.detect_ips {
            for m in self.ipv4_pattern.find_iter(line) {
                let ip = m.as_str();
                if self.config.ignore_localhost_ips && (ip == "127.0.0.1" || ip == "0.0.0.0") {
                    continue;
                }
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::IpAddress,
                    confidence: 0.85,
                    redact_to_line_end: false,
                });
            }
            for m in self.ipv6_pattern.find_iter(line) {
                let candidate = m.as_str();
                if candidate == "::" {
                    continue;
                }
                let prev_invalid = line[..m.start()]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == ':' || c == '_');
                let next_invalid = line[m.end()..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == ':' || c == '_');
                if prev_invalid || next_invalid {
                    continue;
                }
                // Guard against Rust `::` paths like `dead::beef` or `a::b`: require either >=3 colons
                // or at least one ASCII digit.
                let colon_count = candidate.bytes().filter(|&b| b == b':').count();
                let has_digit = candidate.bytes().any(|b| b.is_ascii_digit());
                if colon_count < 3 && !has_digit {
                    continue;
                }
                let Ok(addr) = candidate.parse::<Ipv6Addr>() else {
                    continue;
                };
                if self.config.ignore_localhost_ips && (addr.is_loopback() || addr.is_unspecified())
                {
                    continue;
                }
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::IpAddress,
                    confidence: 0.85,
                    redact_to_line_end: false,
                });
            }
        }

        // 7b. OS home directory usernames (`/home/<user>`, `/Users/<user>`, `C:\Users\<user>`)
        if self.config.detect_user_paths {
            for caps in self.user_path_pattern.captures_iter(line) {
                if let Some(m) = caps.get(1) {
                    if !is_generic_placeholder_username(m.as_str()) {
                        matches.push(TextSpanMatch {
                            start_byte: m.start(),
                            end_byte: m.end(),
                            category: DetectionCategory::UserPath,
                            confidence: 0.92,
                            redact_to_line_end: false,
                        });
                    }
                }
            }
        }

        // 7c. Crypto wallets (ETH/EVM, BTC Bech32) and contextual/numbered seed phrases
        if self.config.detect_crypto_wallets {
            for m in self.eth_wallet_pattern.find_iter(line) {
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::CryptoWallet,
                    confidence: 0.94,
                    redact_to_line_end: false,
                });
            }
            for m in self.btc_bech32_pattern.find_iter(line) {
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::CryptoWallet,
                    confidence: 0.96,
                    redact_to_line_end: false,
                });
            }
            for caps in self.seed_phrase_pattern.captures_iter(line) {
                if let Some(m) = caps.get(1) {
                    matches.push(TextSpanMatch {
                        start_byte: m.start(),
                        end_byte: m.end(),
                        category: DetectionCategory::CryptoWallet,
                        confidence: 0.97,
                        redact_to_line_end: true,
                    });
                }
            }
            for m in self.numbered_seed_pattern.find_iter(line) {
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::CryptoWallet,
                    confidence: 0.96,
                    redact_to_line_end: true,
                });
            }
        }

        // 8. High-entropy secret heuristic (only when a secret context keyword appears on the line)
        if self.config.detect_high_entropy && self.context_keywords.is_match(line) {
            self.scan_high_entropy_tokens(line, matches);
        }

        // 9. User custom blocklist (exact case-insensitive words/domains + custom regexes)
        if let Some(ref ac) = self.custom_blocklist {
            for m in ac.find_iter(line) {
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::CustomRule,
                    confidence: 1.0,
                    redact_to_line_end: false,
                });
            }
        }
        for re in &self.custom_regexes {
            for m in re.find_iter(line) {
                matches.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: DetectionCategory::CustomRule,
                    confidence: 1.0,
                    redact_to_line_end: false,
                });
            }
        }
    }

    fn collect_pattern_matches(
        &self,
        line: &str,
        pat: &CompiledPattern,
        out: &mut Vec<TextSpanMatch>,
    ) {
        if let Some(group_idx) = pat.value_group {
            for caps in pat.regex.captures_iter(line) {
                if let Some(m) = caps.get(group_idx) {
                    out.push(TextSpanMatch {
                        start_byte: m.start(),
                        end_byte: m.end(),
                        category: pat.category,
                        confidence: pat.confidence,
                        redact_to_line_end: pat.redact_to_line_end,
                    });
                }
            }
        } else {
            for m in pat.regex.find_iter(line) {
                out.push(TextSpanMatch {
                    start_byte: m.start(),
                    end_byte: m.end(),
                    category: pat.category,
                    confidence: pat.confidence,
                    redact_to_line_end: pat.redact_to_line_end,
                });
            }
        }
    }

    fn scan_high_entropy_tokens(&self, line: &str, out: &mut Vec<TextSpanMatch>) {
        let base_ptr = line.as_ptr() as usize;
        // First split on whitespace and non-colon delimiters so `http://`/`https://` URLs
        // without embedded credentials can be cleanly exempted BEFORE splitting on `:`.
        for outer in line.split(|c: char| c.is_whitespace() || matches!(c, '=' | ',' | ';')) {
            let outer_trimmed = trim_token_delimiters(outer);
            let outer_lower = outer_trimmed.to_ascii_lowercase();
            if (outer_lower.starts_with("http://") || outer_lower.starts_with("https://"))
                && !outer_trimmed.contains('@')
            {
                continue;
            }

            for raw_piece in outer.split(':') {
                let trimmed = trim_token_delimiters(raw_piece);
                if trimmed.is_empty() || trimmed.len() < self.config.entropy_min_len {
                    continue;
                }
                if trimmed.starts_with('#') && trimmed.len() <= 9 {
                    continue;
                }
                if self.uuid_pattern.is_match(trimmed) || self.hex_hash_pattern.is_match(trimmed) {
                    continue;
                }
                // Require at least two character classes (e.g., digits + letters) so long English words
                // or snake_case identifiers do not false-positive.
                if !has_mixed_char_classes(trimmed) {
                    continue;
                }

                let entropy = shannon_entropy(trimmed);
                if entropy >= self.config.entropy_threshold {
                    // Exact UTF-8 byte offset even in the presence of multi-byte whitespace (e.g. NBSP).
                    let start = trimmed.as_ptr() as usize - base_ptr;
                    let end = (start + trimmed.len()).min(line.len());
                    out.push(TextSpanMatch {
                        start_byte: start,
                        end_byte: end,
                        category: DetectionCategory::EnvSecret,
                        confidence: 0.88,
                        redact_to_line_end: false,
                    });
                }
            }
        }
    }
}

/// Computes Shannon entropy (in bits per character) for `s`.
pub fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<u8, usize> = HashMap::new();
    let bytes = s.as_bytes();
    for &b in bytes {
        *counts.entry(b).or_insert(0) += 1;
    }
    let len = bytes.len() as f64;
    let mut entropy = 0.0;
    for &count in counts.values() {
        let p = (count as f64) / len;
        entropy -= p * p.log2();
    }
    entropy
}

/// Validates a candidate credit card string using the Luhn checksum algorithm.
///
/// Rejects strings with fewer than 13 or more than 19 digits, as well as repeated
/// single-digit strings (e.g. `0000-0000-0000-0000`).
pub fn is_valid_credit_card(candidate: &str) -> bool {
    let mut digits = Vec::with_capacity(19);
    for ch in candidate.chars() {
        if let Some(d) = ch.to_digit(10) {
            digits.push(d);
        } else if ch != ' ' && ch != '-' {
            return false;
        }
    }
    if digits.len() < 13 || digits.len() > 19 {
        return false;
    }
    if digits.iter().all(|&d| d == digits[0]) {
        return false;
    }

    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut val = d;
        if double {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        sum += val;
        double = !double;
    }
    sum.is_multiple_of(10)
}

pub(crate) fn has_mixed_char_classes(s: &str) -> bool {
    let has_digit = s.bytes().any(|b| b.is_ascii_digit());
    let has_upper = s.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = s.bytes().any(|b| b.is_ascii_lowercase());
    let classes = usize::from(has_digit) + usize::from(has_upper) + usize::from(has_lower);
    classes >= 2
}

fn trim_token_delimiters(s: &str) -> &str {
    s.trim_matches(|c: char| {
        matches!(
            c,
            '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>'
        )
    })
}

/// Strips an inline `# ...` comment from an unquoted value ONLY when `#` is preceded by
/// ASCII whitespace (or starts a comment like `# note`), preserving `#` inside passwords.
fn strip_unquoted_inline_comment(val: &str) -> &str {
    let bytes = val.as_bytes();
    if bytes.first() == Some(&b'#')
        && (bytes.len() == 1 || bytes.get(1).is_some_and(u8::is_ascii_whitespace))
    {
        return "";
    }
    for i in 1..bytes.len() {
        if bytes[i] == b'#' && bytes[i - 1].is_ascii_whitespace() {
            return &val[..i];
        }
    }
    val
}

fn is_benign_key_name(key_upper: &str) -> bool {
    let compact: String = key_upper
        .bytes()
        .filter(|&b| b != b'_' && b != b'-')
        .map(char::from)
        .collect();
    if compact.starts_with("KEYBOARD")
        || compact.ends_with("KEYCODE")
        || compact.ends_with("HOTKEY")
    {
        return true;
    }
    matches!(
        compact.as_str(),
        "KEY"
            | "KEYNAME"
            | "KEYS"
            | "PRIMARYKEY"
            | "FOREIGNKEY"
            | "SORTKEY"
            | "PARTITIONKEY"
            | "GROUPKEY"
            | "MAPKEY"
            | "CACHEKEY"
            | "INDEXKEY"
            | "SHORTCUTKEY"
            | "KEYMAP"
            | "KEYBINDING"
            | "KEYEVENT"
            | "MONKEY"
            | "DONKEY"
            | "TURKEY"
            | "TOKENLIMIT"
            | "TOKENCOUNT"
            | "MAXTOKENS"
            | "MINTOKENS"
            | "PROMPTTOKENS"
            | "COMPLETIONTOKENS"
            | "TOTALTOKENS"
            | "NUMTOKENS"
            | "INPUTTOKENS"
            | "OUTPUTTOKENS"
            | "TOKENIZER"
            | "EXAMPLETOKEN"
            | "EXAMPLEENV"
            | "EXAMPLEKEY"
            | "EXAMPLESECRET"
    )
}

fn trim_trailing_code_delims(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let next = cur.trim_end_matches([',', ';']).trim();
        let next = if let Some(stripped) = next.strip_suffix('}') {
            let opens = next.bytes().filter(|&b| b == b'{').count();
            let closes = next.bytes().filter(|&b| b == b'}').count();
            if closes > opens {
                stripped.trim()
            } else {
                next
            }
        } else {
            next
        };
        if next.len() == cur.len() {
            return next;
        }
        cur = next;
    }
}

fn is_non_secret_code_value(val: &str, is_quoted: bool, key_upper: &str) -> bool {
    let trimmed = trim_trailing_code_delims(val);
    if trimmed.is_empty() {
        return true;
    }

    // Pure template interpolations (`${MY_API_KEY}`, `` `${tenantId}:${workspaceId}` ``)
    // without mixed secret literals (so `DB_PASS=P@ss${1}word!` is NEVER exempted).
    if is_pure_template_reference(trimmed) {
        return true;
    }

    if !is_quoted {
        // Pure numeric literals (e.g. `128000`, `42`, `3.14`)
        if trimmed
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'_'))
            && trimmed.bytes().any(|b| b.is_ascii_digit())
        {
            return true;
        }

        // TypeScript / Rust / Python type annotations (e.g. `sortKey: string; }`, `count: usize`)
        if !trimmed.contains('=') {
            let first = trimmed
                .split(|c: char| c.is_whitespace() || matches!(c, ';' | '}' | ',' | ')' | '|'))
                .next()
                .unwrap_or("");
            if matches!(
                first.to_ascii_lowercase().as_str(),
                "string"
                    | "number"
                    | "boolean"
                    | "bool"
                    | "usize"
                    | "isize"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "u128"
                    | "i8"
                    | "i16"
                    | "i32"
                    | "i64"
                    | "i128"
                    | "f32"
                    | "f64"
                    | "str"
                    | "&str"
                    | "void"
                    | "any"
                    | "unknown"
                    | "never"
                    | "object"
                    | "int"
                    | "float"
                    | "bytes"
                    | "char"
                    | "undefined"
            ) {
                return true;
            }
        }

        // Method calls / arrow callbacks / property chains (`tableSchema.columns.find(...)`)
        if trimmed.contains("=>")
            || (trimmed.contains('.') && trimmed.contains('(') && trimmed.contains(')'))
        {
            return true;
        }
    }

    // For generic `*KEY` variable names (not explicitly SECRET/PASSWORD/API_KEY/PRIVATE_KEY/etc.),
    // ignore simple lowercase snake_case display labels or keyboard shortcuts like `"Cmd+Shift+P"`.
    let explicit_secret_key = key_upper.contains("SECRET")
        || key_upper.contains("PASSWORD")
        || key_upper.contains("PASSVORD")
        || key_upper.contains("PASSWD")
        || key_upper.contains("PWD")
        || key_upper.contains("API_KEY")
        || key_upper.contains("API-KEY")
        || key_upper.contains("API KEY")
        || key_upper.contains("AP? KEY")
        || key_upper.contains("APIKEY")
        || key_upper.contains("PRIVATE_KEY")
        || key_upper.contains("PRIVATE-KEY")
        || key_upper.contains("PRIVATE KEY")
        || key_upper.contains("PRIVATEKEY")
        || key_upper.contains("ACCESS_KEY")
        || key_upper.contains("ACCESS-KEY")
        || key_upper.contains("ACCESS KEY")
        || key_upper.contains("ACCESSKEY")
        || key_upper.contains("SIGNING_KEY")
        || key_upper.contains("SIGNING-KEY")
        || key_upper.contains("SIGNING KEY")
        || key_upper.contains("AUTH_KEY")
        || key_upper.contains("AUTH-KEY")
        || key_upper.contains("AUTH KEY")
        || key_upper.contains("STRIPE")
        || key_upper.contains("TOKEN");
    if !explicit_secret_key {
        let inner = trimmed.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
        let is_short_snake = inner.len() <= 24
            && inner.contains('_')
            && inner.bytes().all(|b| b.is_ascii_lowercase() || b == b'_');
        let is_hotkey_combo = inner.contains('+')
            && ["ctrl+", "cmd+", "alt+", "shift+", "meta+", "super+"]
                .iter()
                .any(|p| inner.to_ascii_lowercase().starts_with(p));
        if is_short_snake || is_hotkey_combo {
            return true;
        }
    }

    false
}

fn is_generic_placeholder_username(user: &str) -> bool {
    matches!(
        user.to_ascii_lowercase().as_str(),
        "user"
            | "username"
            | "yourname"
            | "your_name"
            | "example"
            | "ubuntu"
            | "root"
            | "runner"
            | "runneradmin"
            | "default"
            | "public"
            | "shared"
    )
}

pub(crate) fn is_trivial_placeholder_value(val: &str) -> bool {
    let stripped = trim_trailing_code_delims(val)
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'))
        .trim();
    if stripped.len() < 4 {
        return true;
    }
    // Angle-bracket placeholders (`<your-token-here>`, `<your-openai-key>`, `<SECRET>`)
    if stripped.starts_with('<') && stripped.ends_with('>') {
        return true;
    }
    // Pure template placeholders (`${API_KEY}`, `{{SECRET}}`) without mixed secret literals
    if is_pure_template_reference(stripped)
        || (stripped.starts_with("{{")
            && stripped.ends_with("}}")
            && stripped.len() > 4
            && !stripped[2..stripped.len() - 2].contains("}}"))
    {
        return true;
    }
    let lower = stripped.to_ascii_lowercase();
    if lower.starts_with("your_")
        || lower.starts_with("your-")
        || lower.starts_with("your ")
        || lower.ends_with("_here")
        || lower.ends_with("-here")
        || lower.ends_with(" here")
        || lower.starts_with("example_")
        || lower.starts_with("example-")
        || lower.starts_with("example ")
        || lower.starts_with("placeholder_")
        || lower.starts_with("placeholder-")
        || lower.starts_with("placeholder ")
    {
        return true;
    }
    matches!(
        lower.as_str(),
        "true"
            | "false"
            | "null"
            | "none"
            | "todo"
            | "changeme"
            | "change_me"
            | "change-me"
            | "replace_me"
            | "replace-me"
            | "insert_here"
            | "insert-here"
            | "example"
            | "placeholder"
            | "dummy"
            | "your_key_here"
    )
}

/// Returns `true` if `line` looks like a PEM private key base64 body line (or PEM header metadata).
pub(crate) fn is_pem_base64_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Encrypted PEM metadata lines immediately following BEGIN (e.g. `Proc-Type:`, `DEK-Info:`)
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("proc-type:") || lower.starts_with("dek-info:") {
        return true;
    }
    // Reject prose sentences with many space-separated words.
    let space_count = trimmed.bytes().filter(|&b| b == b' ').count();
    if space_count > 2 {
        return false;
    }
    let non_ws: Vec<u8> = trimmed
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if non_ws.len() < 16 {
        return false;
    }
    let valid_b64 = non_ws
        .iter()
        .filter(|&&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
        .count();
    valid_b64 * 10 >= non_ws.len() * 9
}

/// Returns `true` if `line` is a short final base64 chunk immediately before `-----END ...-----`.
pub(crate) fn is_short_pem_tail_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= 4
        && trimmed.len() < 16
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

/// Returns `true` if `line` looks like a wrapped continuation of a long API key, JWT, DB URL, or env secret.
pub(crate) fn is_wrapped_secret_continuation(line: &str) -> bool {
    let mut trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
        return false;
    }
    // Strip an optional fused IDE line-number gutter prefix (e.g. `"10 4lM3nO2p..."`).
    let digit_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=5).contains(&digit_end) {
        let rest = &trimmed[digit_end..];
        if rest.starts_with(char::is_whitespace) {
            let after = rest.trim_start();
            if !after.is_empty() {
                trimmed = after;
            }
        }
    }
    // Reject lines containing whitespace (normal prose sentences or code statements).
    if trimmed.chars().any(char::is_whitespace) {
        return false;
    }
    let token = trimmed
        .trim_end_matches([',', ';'])
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
    if token.len() < 12 {
        return false;
    }
    // Reject standalone URLs without credentials.
    let lower = token.to_ascii_lowercase();
    if (lower.starts_with("http://") || lower.starts_with("https://")) && !token.contains('@') {
        return false;
    }
    // Reject new `KEY=value` assignments (allow only trailing `=`/`==` base64 padding).
    if let Some(eq_pos) = token.find('=') {
        let is_trailing_b64_pad =
            token[eq_pos..].bytes().all(|b| b == b'=') && token.len() - eq_pos <= 2;
        if !is_trailing_b64_pad {
            return false;
        }
    }
    // Require dense token characters (alphanumeric + URL/base64/token punctuation).
    let token_chars = token
        .bytes()
        .filter(|&b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'_' | b'-'
                        | b'.'
                        | b'+'
                        | b'/'
                        | b'='
                        | b'~'
                        | b':'
                        | b'@'
                        | b'%'
                        | b'?'
                        | b'&'
                )
        })
        .count();
    if token_chars * 10 < token.len() * 9 {
        return false;
    }
    has_mixed_char_classes(token) || shannon_entropy(token) >= 3.2
}

/// Returns `true` if `line` looks like a line of plain or numbered crypto seed phrase words.
pub(crate) fn is_seed_word_list_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Reject code/config punctuation unlikely to appear in a mnemonic word list.
    if trimmed.bytes().any(|b| {
        matches!(
            b,
            b'=' | b'{' | b'}' | b'[' | b']' | b';' | b'/' | b'\\' | b'@' | b'$'
        )
    }) {
        return false;
    }

    let mut word_count = 0usize;
    let mut numbered_count = 0usize;
    for raw in trimmed.split_whitespace() {
        // Check standalone number prefix like `1.` or `12)`
        if let Some(num_part) = raw.strip_suffix('.').or_else(|| raw.strip_suffix(')')) {
            if !num_part.is_empty()
                && num_part.len() <= 2
                && num_part.bytes().all(|b| b.is_ascii_digit())
            {
                numbered_count += 1;
                continue;
            }
        }
        // Check fused number+word like `1.witch` or `2)collapse`
        let word = if let Some(idx) = raw.find(['.', ')']) {
            let prefix = &raw[..idx];
            if !prefix.is_empty() && prefix.len() <= 2 && prefix.bytes().all(|b| b.is_ascii_digit())
            {
                numbered_count += 1;
                &raw[idx + 1..]
            } else {
                raw
            }
        } else {
            raw
        };
        let clean = word.trim_end_matches(',');
        if clean.len() < 3 || clean.len() > 12 || !clean.bytes().all(|b| b.is_ascii_alphabetic()) {
            return false;
        }
        word_count += 1;
    }

    // Require at least 2 words (or 1 numbered word) and at most 16 words per line.
    (word_count >= 2 || (numbered_count >= 1 && word_count >= 1)) && word_count <= 16
}

/// Returns `true` if `val` looks like a non-trivial right-column secret value in a two-column table.
pub(crate) fn is_nontrivial_table_value(val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.len() < 6 || is_trivial_placeholder_value(trimmed) {
        return false;
    }
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "created"
            | "updated"
            | "status"
            | "actions"
            | "action"
            | "last used"
            | "expires"
            | "expiration"
            | "description"
            | "permissions"
            | "scopes"
            | "enabled"
            | "disabled"
            | "active"
            | "revoked"
            | "delete"
            | "revoke"
            | "reveal"
            | "masked"
            | "hidden"
            | "not set"
            | "never"
    )
}

fn is_obfuscation_ignorable(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{115F}'
            | '\u{1160}'
            | '\u{17B4}'
            | '\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
    )
}

fn fold_unicode_char(ch: char) -> char {
    match ch {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32((ch as u32) - 0xFF01 + 0x21).unwrap_or(ch),
        '\u{00A0}'
        | '\u{1680}'
        | '\u{2000}'..='\u{200A}'
        | '\u{202F}'
        | '\u{205F}'
        | '\u{3000}' => ' ',
        _ => ch,
    }
}

struct NormalizedShadow {
    text: Zeroizing<String>,
    byte_map: Vec<(usize, usize)>,
}

/// Builds a normalized shadow copy of a non-ASCII line by stripping zero-width/bidi/soft-hyphen
/// obfuscators and folding fullwidth ASCII + non-ASCII whitespace to ASCII, returning both the
/// zeroized shadow string and a per-byte mapping back to original `(start, end)` UTF-8 boundaries.
///
/// Returns `None` if no characters were stripped or folded.
fn build_normalized_shadow(line: &str) -> Option<NormalizedShadow> {
    let mut shadow = String::with_capacity(line.len());
    let mut byte_map: Vec<(usize, usize)> = Vec::with_capacity(line.len());
    let mut changed = false;

    for (orig_start, ch) in line.char_indices() {
        let orig_end = orig_start + ch.len_utf8();
        if is_obfuscation_ignorable(ch) {
            changed = true;
            continue;
        }
        let mapped = fold_unicode_char(ch);
        if mapped != ch {
            changed = true;
        }
        let mapped_len = mapped.len_utf8();
        shadow.push(mapped);
        for _ in 0..mapped_len {
            byte_map.push((orig_start, orig_end));
        }
    }

    if !changed || shadow.is_empty() {
        return None;
    }

    Some(NormalizedShadow {
        text: Zeroizing::new(shadow),
        byte_map,
    })
}

/// Returns `true` ONLY if `val` consists exclusively of template variable references
/// (`${VAR}`, `$VAR`) and benign path/key delimiters (`:`, `/`, `-`, `_`, `.`, space),
/// with NO mixed literal secret characters (so `DB_PASS=P@ss${1}word!` is NOT exempted).
fn is_pure_template_reference(val: &str) -> bool {
    let inner = val
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'))
        .trim();
    if !inner.contains("${") {
        return false;
    }

    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let mut template_count = 0usize;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'{' {
            let start = i + 2;
            let Some(rel_end) = inner[start..].find('}') else {
                return false;
            };
            let expr = &inner[start..start + rel_end];
            if expr.is_empty() || expr.contains("${") {
                return false;
            }
            template_count += 1;
            i = start + rel_end + 1;
        } else if bytes[i] == b'$'
            && i + 1 < bytes.len()
            && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_')
        {
            i += 2;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            template_count += 1;
        } else if matches!(bytes[i], b':' | b'/' | b'-' | b'_' | b'.' | b' ') {
            i += 1;
        } else {
            return false;
        }
    }

    template_count > 0
}

fn merge_overlapping_spans(mut spans: Vec<TextSpanMatch>) -> Vec<TextSpanMatch> {
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_by_key(|s| (s.start_byte, s.end_byte));

    let mut merged: Vec<TextSpanMatch> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut() {
            if span.start_byte <= last.end_byte {
                last.end_byte = last.end_byte.max(span.end_byte);
                last.redact_to_line_end |= span.redact_to_line_end;
                if span.confidence > last.confidence {
                    last.confidence = span.confidence;
                    last.category = span.category;
                }
                continue;
            }
        }
        merged.push(span);
    }
    merged
}
