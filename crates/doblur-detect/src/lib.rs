//! `doblur-detect` — 100% local, zero-telemetry multi-layer secret, PII, and OCR detection.

pub mod detector;
pub mod error;
pub mod gpu_ocr;
pub mod models;
pub mod ocr;
pub mod patterns;
pub mod vision;

pub use detector::LayeredDetector;
pub use error::DetectError;
pub use gpu_ocr::{gpu_ocr_compiled, GpuProviderKind, OrtGpuOcrBackend};
#[cfg(feature = "model-download")]
pub use models::download_all_models;
pub use models::{
    compute_file_sha256, default_models_dir, load_verified_model_bytes, verify_all_models,
    verify_model, ModelCheckResult, ModelSpec, ModelVerificationState, DEFAULT_OCR_MODELS,
    OCR_DETECTION_MODEL, OCR_RECOGNITION_MODEL,
};
#[cfg(feature = "ocr")]
pub use ocr::OcrsBackend;
pub use ocr::{
    render_synthetic_terminal_frame, BitmapOcrBackend, OcrBackend, RecognizedChar, RecognizedLine,
};
pub use patterns::{
    is_valid_credit_card, shannon_entropy, SecretClassifier, SecretRuleConfig, TextSpanMatch,
    MAX_CUSTOM_BLOCKLIST, MAX_CUSTOM_REGEXES, MAX_CUSTOM_REGEX_LEN,
};
pub use vision::{VisionPiiConfig, VisionPiiDetector};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::Arc;

    use doblur_core::{
        DetectionCategory, MaskStyle, PanicController, PipelineConfig, RedactionEngine,
    };

    use super::*;

    fn default_classifier() -> SecretClassifier {
        SecretClassifier::new(SecretRuleConfig::default()).unwrap()
    }

    #[test]
    fn detects_all_cloud_ai_and_auth_secret_patterns() {
        let clf = default_classifier();

        // Construct test fixtures dynamically so no static scanner flags them as real keys.
        let openai_proj = format!("sk-proj-{}", "AbCdEfGhIjKlMnOpQrStUvWxYz012345");
        let anthropic = format!("sk-ant-{}", "api03-1234567890abcdefABCDEF123456");
        let google = format!("AIza{}", "SyDaB1234567890abcdefGHIJKLMNOPQRST");
        let aws = format!("AKIA{}", "IOSFODNN7EXAMPLE");
        let github = format!("ghp_{}", "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789");
        let stripe = format!("sk_live_{}", "51H9xYzAbCdEfGhIjKlMnOpQr");
        let slack = format!("xoxb-{}", "123456789012-123456789012-aBcDeFgHiJkLmN");
        let sendgrid = format!("SG.{}.{}", "abcdefghijklmnop", "1234567890abcdef");
        let hf = format!("hf_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz1234");
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let db_url = "postgres://admin:superSecretPass99@db.prod.internal:5432/app";
        let pem = concat!("-----BEGIN RSA ", "PRIVATE KEY-----");

        for (sample, expected_cat) in [
            (openai_proj.as_str(), DetectionCategory::ApiKey),
            (anthropic.as_str(), DetectionCategory::ApiKey),
            (google.as_str(), DetectionCategory::ApiKey),
            (aws.as_str(), DetectionCategory::ApiKey),
            (github.as_str(), DetectionCategory::ApiKey),
            (stripe.as_str(), DetectionCategory::ApiKey),
            (slack.as_str(), DetectionCategory::ApiKey),
            (sendgrid.as_str(), DetectionCategory::ApiKey),
            (hf.as_str(), DetectionCategory::ApiKey),
            (jwt, DetectionCategory::Jwt),
            (db_url, DetectionCategory::DbUrl),
            (pem, DetectionCategory::PrivateKey),
        ] {
            let matches = clf.scan_line(sample);
            assert!(
                !matches.is_empty(),
                "expected match for category {expected_cat:?}"
            );
            assert_eq!(matches[0].category, expected_cat);
        }
    }

    #[test]
    fn env_assignment_preserves_variable_name_and_masks_value_only() {
        let clf = default_classifier();
        let line = "MY_SERVICE_SECRET=xK9pQ2mR7vL4nW8zT3bF6jH1";
        let matches = clf.scan_line(line);
        assert_eq!(matches.len(), 1);
        let m = &matches[0];
        // The masked span must start AFTER `MY_SERVICE_SECRET=` so viewers still see the var name!
        let eq_pos = line.find('=').unwrap();
        assert!(
            m.start_byte > eq_pos,
            "variable name should remain visible (start={}, eq={})",
            m.start_byte,
            eq_pos
        );
        assert_eq!(&line[m.start_byte..m.end_byte], "xK9pQ2mR7vL4nW8zT3bF6jH1");
    }

    #[test]
    fn detects_emails_luhn_credit_cards_high_entropy_and_custom_blocklist() {
        let mut cfg = SecretRuleConfig::default();
        cfg.custom_blocklist = vec!["ProjectOrion".to_string(), "acme-internal.corp".to_string()];
        cfg.custom_regexes = vec![r"\bCUST-\d{6}\b".to_string()];
        let clf = SecretClassifier::new(cfg).unwrap();

        // Email
        let m = clf.scan_line("Contact: alice.dev@example.com for access");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].category, DetectionCategory::Email);

        // Luhn-valid test Visa number (4111-1111-1111-1111 passes Luhn)
        assert!(is_valid_credit_card("4111-1111-1111-1111"));
        let cc_ok = clf.scan_line("Card: 4111-1111-1111-1111");
        assert_eq!(cc_ok.len(), 1);
        assert_eq!(cc_ok[0].category, DetectionCategory::CreditCard);

        // Luhn-invalid 16-digit ID (4111-1111-1111-1112 fails Luhn!)
        assert!(!is_valid_credit_card("4111-1111-1111-1112"));
        let cc_bad = clf.scan_line("Order ID: 4111-1111-1111-1112");
        assert!(
            cc_bad.is_empty(),
            "Luhn-invalid number must NOT false-positive"
        );

        // High-entropy random token near secret keyword
        let hi = clf.scan_line("webhook signing_val a9F3kL8mQ2xR7vP1zW6bN4cT");
        assert!(
            !hi.is_empty(),
            "high-entropy token near secret keyword should be caught"
        );

        // Custom blocklist exact word & custom regex
        let custom = clf.scan_line("Deploying ProjectOrion for CUST-984321");
        assert_eq!(custom.len(), 2);
        assert_eq!(custom[0].category, DetectionCategory::CustomRule);
        assert_eq!(custom[1].category, DetectionCategory::CustomRule);
    }

    #[test]
    fn detects_user_paths_http_cookies_and_crypto_wallets() {
        let mut cfg = SecretRuleConfig::default();
        cfg.detect_user_paths = true;
        cfg.detect_crypto_wallets = true;
        let clf = SecretClassifier::new(cfg).unwrap();

        // OS user paths: masks username only, keeps `/home/` prefix visible
        let path_line = "cd /home/alice_dev/projects/doblur";
        let path_hits = clf.scan_line(path_line);
        assert_eq!(path_hits.len(), 1);
        assert_eq!(path_hits[0].category, DetectionCategory::UserPath);
        assert_eq!(
            &path_line[path_hits[0].start_byte..path_hits[0].end_byte],
            "alice_dev"
        );

        // Generic placeholder usernames must NOT false-positive
        assert!(clf.scan_line("cd /home/username/projects").is_empty());

        // HTTP Cookie & X-API-Key headers: masks value only
        let cookie_line = "Cookie: session_id=abc987654321xyz; theme=dark";
        let cookie_hits = clf.scan_line(cookie_line);
        assert_eq!(cookie_hits.len(), 1);
        assert_eq!(cookie_hits[0].category, DetectionCategory::EnvSecret);
        assert!(cookie_hits[0].start_byte >= "Cookie: ".len());

        let xapi_line = "X-API-Key: live_secret_header_value_99";
        let xapi_hits = clf.scan_line(xapi_line);
        assert_eq!(xapi_hits.len(), 1);
        assert_eq!(xapi_hits[0].category, DetectionCategory::ApiKey);

        // Ethereum / EVM address
        let eth_hits = clf.scan_line("wallet 0x71C7656EC7ab88b098defB751B7401B5f6d8976F");
        assert_eq!(eth_hits.len(), 1);
        assert_eq!(eth_hits[0].category, DetectionCategory::CryptoWallet);

        // Bitcoin Bech32 address
        let btc_hits = clf.scan_line("addr bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4");
        assert_eq!(btc_hits.len(), 1);
        assert_eq!(btc_hits[0].category, DetectionCategory::CryptoWallet);

        // Seed phrase context
        let seed_line = "recovery phrase: witch collapse practice feed shame open despair creek";
        let seed_hits = clf.scan_line(seed_line);
        assert_eq!(seed_hits.len(), 1);
        assert_eq!(seed_hits[0].category, DetectionCategory::CryptoWallet);
        assert!(seed_hits[0].redact_to_line_end);
    }

    #[test]
    fn zero_false_positives_on_normal_code_uuids_git_hashes_and_css_colors() {
        let clf = default_classifier();
        let safe_lines = [
            "let request_id = \"550e8400-e29b-41d4-a716-446655440000\";",
            "git commit 4a8f9b2c1d3e5f6a7b8c9d0e1f2a3b4c5d6e7f8a",
            "background-color: #1e293b; border-color: #38bdf8;",
            "fn calculate_rolling_average_latency(samples: &[f64]) -> f64 {",
            "const PRIMARY_KEY: &str = \"user_id\";",
            "let url = \"https://github.com/doblur/doblur/releases/latest\";",
        ];

        for line in safe_lines {
            let matches = clf.scan_line(line);
            assert!(
                matches.is_empty(),
                "false positive on benign line `{line}`: {matches:?}"
            );
        }
    }

    #[test]
    fn end_to_end_pixel_verification_redacts_secret_and_preserves_env_key_name() {
        // Construct a synthetic code screenshot containing an `.env` line with a fake OpenAI key
        // and a benign code line underneath.
        let fake_key = format!("sk-proj-{}", "AaBbCcDdEeFfGgHhIiJjKkLl");
        let env_line = format!("OPENAI_API_KEY={fake_key}");
        let benign_line = "let port = 8080";

        let frame = render_synthetic_terminal_frame(760, 160, &[env_line.as_str(), benign_line], 2)
            .unwrap();

        // Confirm the rendered frame actually contains bright foreground pixels in the secret region
        // BEFORE redaction (starting around x = 24 + 15 * 12 = 204, y = 24..38).
        let secret_x_start = 24 + 15 * 12;
        let secret_x_end = 24 + (env_line.len() as u32) * 12;
        let has_raw_secret_pixels_before = (24..38).any(|y| {
            (secret_x_start..secret_x_end)
                .any(|x| frame.pixel_at(x, y) == Some([235, 240, 248, 255]))
        });
        assert!(
            has_raw_secret_pixels_before,
            "synthetic test image should contain visible bright glyphs in secret region before redaction"
        );

        let mask_color = [18, 20, 28, 255];
        let detector = Arc::new(LayeredDetector::new(
            default_classifier(),
            Some(Arc::new(BitmapOcrBackend::new(2))),
            None,
        ));
        let config = PipelineConfig {
            mask_style: MaskStyle::Solid {
                color: mask_color,
                corner_radius: 0,
            },
            pad_x: 6,
            pad_y: 4,
            ..PipelineConfig::default()
        };

        let mut engine = RedactionEngine::new(detector, config, PanicController::default());
        let out = engine.process_frame(frame, &[]);

        assert!(!out.metadata.fail_closed);
        assert!(
            out.metadata.redaction_count >= 1,
            "expected secret value to be detected and redacted via pixel OCR"
        );

        // ASSERTION 1: 100% of pixels in the secret value region MUST be overwritten with mask_color!
        for y in 24..38 {
            for x in secret_x_start..secret_x_end {
                let px = out.frame.pixel_at(x, y).unwrap();
                assert_eq!(
                    px, mask_color,
                    "unredacted secret pixel survived at ({x}, {y}): {px:?}"
                );
            }
        }

        // ASSERTION 2: Re-running OCR on the redacted output MUST find zero secrets!
        let post_lines = BitmapOcrBackend::new(2)
            .recognize_region(&out.frame, doblur_core::Rect::new(0, 0, 760, 160))
            .unwrap();
        let clf = default_classifier();
        for line in &post_lines {
            assert!(
                clf.scan_line(line.text()).is_empty(),
                "secret text still readable in redacted output!"
            );
        }

        // ASSERTION 3: Benign line below MUST remain visible (not over-redacted).
        let benign_visible = (48..64)
            .any(|y| (24..180).any(|x| out.frame.pixel_at(x, y) == Some([235, 240, 248, 255])));
        assert!(benign_visible, "benign code line should remain visible");
    }

    #[test]
    fn debug_formatting_never_leaks_recognized_ocr_text() {
        let secret = concat!("sk-", "proj-TOPSECRETVALUE1234567890");
        let chars: Vec<RecognizedChar> = secret
            .chars()
            .enumerate()
            .map(|(i, ch)| RecognizedChar {
                ch,
                rect: doblur_core::Rect::new((i * 10) as i32, 10, 8, 14),
            })
            .collect();
        let line = RecognizedLine::from_chars(chars).unwrap();
        let dbg = format!("{line:?}");
        assert!(!dbg.contains("TOPSECRET"), "Debug output leaked OCR text!");
        assert!(!dbg.contains("sk-proj"), "Debug output leaked OCR prefix!");
    }

    fn synthetic_line(text: &str, x: i32, y: i32, char_w: u32, height: u32) -> RecognizedLine {
        let chars: Vec<RecognizedChar> = text
            .chars()
            .enumerate()
            .map(|(i, ch)| RecognizedChar {
                ch,
                rect: doblur_core::Rect::new(x + (i as i32) * (char_w as i32), y, char_w, height),
            })
            .collect();
        RecognizedLine::from_chars(chars).unwrap()
    }

    #[test]
    fn detects_all_14_mousepad_test_lines_and_ocr_variants() {
        let clf = default_classifier();

        let openai_proj = format!("OPENAI_API_KEY=sk-proj-{}", "FakeOpenAIProjKey1234567890");
        let openai_admin = format!(
            "OPENAI_ADMIN_KEY=sk-admin-{}",
            "FakeOpenAIAdminKey1234567890"
        );
        let anthropic = format!(
            "ANTHROPIC_API_KEY=sk-ant-{}",
            "api03-FakeAnthropicKey12345678"
        );
        let github = format!("GITHUB_TOKEN=ghp_{}", "FakeGitHubToken1234567890abcdef");
        let stripe_bare = format!("sk_live_{}", "51FakeStripeKey998877665544332211");
        let stripe_env = format!("STRIPE_SECRET_KEY={stripe_bare}");
        let aws = format!("AWS_ACCESS_KEY_ID=AKIA{}", "IOSFODNN7EXAMPLE");
        let jwt = "JWT=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let db_url = "DATABASE_URL=postgres://admin:superSecretPass99@db.prod.internal:5432/app";
        let db_pass = "DB_PASSWORD=MyUltraSecretPassword2026!";
        let email = "john.doe.private@company-secret.com";
        let card = "4532-0151-1283-0366";
        let phone = "+1 (415) 555-0199";
        let pem = concat!("-----BEGIN RSA ", "PRIVATE KEY-----");
        let seed = "1. witch 2. collapse 3. practice 4. feed 5. shame 6. open 7. despair 8. creek";

        let cases: &[(&str, DetectionCategory)] = &[
            (&openai_proj, DetectionCategory::ApiKey),
            (&openai_admin, DetectionCategory::ApiKey),
            (&anthropic, DetectionCategory::ApiKey),
            (&github, DetectionCategory::ApiKey),
            (&stripe_env, DetectionCategory::ApiKey),
            (&aws, DetectionCategory::ApiKey),
            (jwt, DetectionCategory::Jwt),
            (db_url, DetectionCategory::DbUrl),
            (db_pass, DetectionCategory::EnvSecret),
            (email, DetectionCategory::Email),
            (card, DetectionCategory::CreditCard),
            (phone, DetectionCategory::Phone),
            (pem, DetectionCategory::PrivateKey),
            (seed, DetectionCategory::CryptoWallet),
        ];

        for &(line, expected_cat) in cases {
            let hits = clf.scan_line(line);
            assert!(!hits.is_empty(), "expected detection for line: {line}");
            assert_eq!(
                hits[0].category, expected_cat,
                "wrong category for line `{line}`: {hits:?}"
            );
        }

        // Stripe key MUST match as ApiKey covering the entire token, NEVER falling through to CreditCard!
        let stripe_hits = clf.scan_line(&stripe_bare);
        assert_eq!(stripe_hits.len(), 1);
        assert_eq!(stripe_hits[0].category, DetectionCategory::ApiKey);
        assert_eq!(
            &stripe_bare[stripe_hits[0].start_byte..stripe_hits[0].end_byte],
            stripe_bare
        );

        // OCR-tolerated variants: hyphen/space in Stripe, space after hyphen in OpenAI/Anthropic,
        // minor OCR lowercase confusion in AWS key, spaced dashes in PEM.
        for ocr_variant in [
            format!("sk-live-{}", "51FakeStripeKey998877665544332211"),
            format!("rk_live_{}", "51FakeStripeKey998877665544332211"),
            format!("pk_live_{}", "51FakeStripeKey998877665544332211"),
            format!("sk_test_{}", "51FakeStripeKey998877665544332211"),
            format!("sk-proj- {}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123"),
            format!("sk-ant- {}", "api03-AbCdEfGhIjKlMnOpQrStUvWx"),
            format!("AKIA{}", "IOSFODNN7ExAMPle"),
        ] {
            let hits = clf.scan_line(&ocr_variant);
            assert!(
                hits.iter().any(|h| h.category == DetectionCategory::ApiKey),
                "expected ApiKey for OCR variant `{ocr_variant}`, got {hits:?}"
            );
        }

        let pem_ocr = clf.scan_line(concat!("--- BEGIN RSA ", "PRIVATE KEY ---"));
        assert_eq!(pem_ocr.len(), 1);
        assert_eq!(pem_ocr[0].category, DetectionCategory::PrivateKey);
    }

    #[test]
    fn detects_quoted_json_hyphenated_hash_passwords_and_auth_urls() {
        let clf = default_classifier();

        // Quoted JSON / JS / Python keys
        for line in [
            r#"  "api_key": "MyProdSecret99!""#,
            "  'password': 'CorrectHorse99!'",
            r#"  "client_secret": "SuperSecretClientVal99""#,
        ] {
            let hits = clf.scan_line(line);
            assert_eq!(hits.len(), 1, "expected 1 hit for `{line}`, got {hits:?}");
            assert_eq!(hits[0].category, DetectionCategory::EnvSecret);
            let colon = line.find(':').unwrap();
            assert!(
                hits[0].start_byte > colon,
                "key should remain visible for `{line}`"
            );
        }

        // Single-line JSON with two secrets
        let two_json = r#"{"api_key": "MyProdSecret99!", "client_secret": "AnotherSecret88!"}"#;
        let two_hits = clf.scan_line(two_json);
        assert_eq!(two_hits.len(), 2, "expected 2 JSON hits: {two_hits:?}");
        assert_eq!(
            &two_json[two_hits[0].start_byte..two_hits[0].end_byte],
            "\"MyProdSecret99!\""
        );
        assert_eq!(
            &two_json[two_hits[1].start_byte..two_hits[1].end_byte],
            "\"AnotherSecret88!\""
        );

        // Hyphenated config keys must NOT be truncated to `KEY` and dropped
        for line in [
            "api-key: MyHyphenSecret99!",
            "private-key: MyPrivKeyVal99!",
            "secret-key: MySecretKeyVal99!",
            "access-key: MyAccessKeyVal99!",
            "signing-key: MySigningKeyVal99!",
        ] {
            let hits = clf.scan_line(line);
            assert_eq!(hits.len(), 1, "expected hit for hyphenated key `{line}`");
            assert_eq!(hits[0].category, DetectionCategory::EnvSecret);
        }

        // Passwords containing `#` are preserved; whitespace-preceded `# ...` comments are stripped
        let hash_pw = "DB_PASSWORD=P@ss#Word#2026! # production database";
        let pw_hits = clf.scan_line(hash_pw);
        assert_eq!(pw_hits.len(), 1);
        assert_eq!(
            &hash_pw[pw_hits[0].start_byte..pw_hits[0].end_byte],
            "P@ss#Word#2026!"
        );

        // Redis password-only URL and HTTP/HTTPS basic-auth URLs
        let redis_line = "redis://:mySecretPass@host:6379/0";
        let redis_hits = clf.scan_line(redis_line);
        assert_eq!(redis_hits.len(), 1);
        assert_eq!(redis_hits[0].category, DetectionCategory::DbUrl);
        assert_eq!(
            &redis_line[redis_hits[0].start_byte..redis_hits[0].end_byte],
            ":mySecretPass@host:6379/0"
        );

        let http_auth = "curl https://alice:SuperPass99@api.internal.corp/v1/data";
        let http_hits = clf.scan_line(http_auth);
        assert_eq!(http_hits.len(), 1);
        assert_eq!(http_hits[0].category, DetectionCategory::DbUrl);
        assert_eq!(
            &http_auth[http_hits[0].start_byte..http_hits[0].end_byte],
            "alice:SuperPass99@api.internal.corp/v1/data"
        );
    }

    #[test]
    fn detects_adjacent_cards_spaced_cards_adjacent_phones_and_compressed_ipv6() {
        let mut cfg = SecretRuleConfig::default();
        cfg.detect_ips = true;
        cfg.ignore_localhost_ips = true;
        let clf = SecretClassifier::new(cfg).unwrap();

        // Adjacent credit cards separated by a single space (both hyphenated and space-grouped)
        let two_cards = "4111-1111-1111-1111 4532-0151-1283-0366";
        let card_hits = clf.scan_line(two_cards);
        assert_eq!(
            card_hits.len(),
            2,
            "both adjacent cards must match: {card_hits:?}"
        );

        let two_spaced_cards = "4111 1111 1111 1111 4532 0151 1283 0366";
        let spaced_pair_hits = clf.scan_line(two_spaced_cards);
        assert_eq!(
            spaced_pair_hits.len(),
            2,
            "both adjacent space-grouped cards must match: {spaced_pair_hits:?}"
        );

        // Credit card with spaced hyphens
        let spaced_card = "Card: 4111 - 1111 - 1111 - 1111";
        let spaced_hits = clf.scan_line(spaced_card);
        assert_eq!(spaced_hits.len(), 1);
        assert_eq!(spaced_hits[0].category, DetectionCategory::CreditCard);

        // Adjacent phone numbers separated by a single space
        let two_phones = "+1 (415) 555-0199 +1 (212) 555-0188";
        let phone_hits = clf.scan_line(two_phones);
        assert_eq!(
            phone_hits.len(),
            2,
            "both adjacent phones must match: {phone_hits:?}"
        );

        // Compressed IPv6 addresses match; localhost `::1` and Rust `::` paths do NOT
        for ipv6 in [
            "2001:db8::1",
            "fe80::1ff:fe23:4567:890a",
            "[2001:db8::42]:8080",
        ] {
            let hits = clf.scan_line(ipv6);
            assert_eq!(
                hits.len(),
                1,
                "expected IPv6 match for `{ipv6}`, got {hits:?}"
            );
            assert_eq!(hits[0].category, DetectionCategory::IpAddress);
        }
        for safe in [
            "std::io::Error",
            "dead::beef",
            "a::b",
            "::1",
            "foo::bar::baz",
        ] {
            let hits = clf.scan_line(safe);
            assert!(hits.is_empty(), "false positive IPv6 on `{safe}`: {hits:?}");
        }
    }

    #[test]
    fn unicode_nbsp_entropy_offset_and_url_exemption_are_exact() {
        let clf = default_classifier();

        // Multi-byte NBSP (`\u{00A0}`) before high-entropy token must produce exact UTF-8 byte offsets
        let nbsp_line = "webhook\u{00A0}signing_val\u{00A0}a9F3kL8mQ2xR7vP1zW6bN4cT";
        let hits = clf.scan_line(nbsp_line);
        assert_eq!(hits.len(), 1);
        assert_eq!(
            &nbsp_line[hits[0].start_byte..hits[0].end_byte],
            "a9F3kL8mQ2xR7vP1zW6bN4cT"
        );

        // Plain `https://` URL on a line containing a secret context keyword (`token`) must NOT false-positive
        let url_line = "docs for token rotation: https://docs.example.com/aBcDeFgH1234567890XyZaBc";
        assert!(
            clf.scan_line(url_line).is_empty(),
            "credential-free https URL should be exempted from high-entropy scanning"
        );
    }

    #[test]
    fn multiline_pem_body_wrapped_continuation_seed_and_table_kv() {
        let detector = LayeredDetector::new(default_classifier(), None, None);

        // 1. Multi-line PEM private key block (header + base64 body + short tail + END + benign after)
        let pem_lines = vec![
            synthetic_line(
                concat!("-----BEGIN RSA ", "PRIVATE KEY-----"),
                20,
                10,
                8,
                16,
            ),
            synthetic_line("MIIEpAIBAAKCAQEA7V5k9x2mN8pQ3rT6vW1yZ4bC", 20, 32, 8, 16),
            synthetic_line("9fG2hJ5kL8mN0pQ3rS6tU9vW2xY5zA8bC1dE4fG7", 20, 54, 8, 16),
            synthetic_line("QIDAQAB==", 20, 76, 8, 16),
            synthetic_line(concat!("-----END RSA ", "PRIVATE KEY-----"), 20, 98, 8, 16),
            synthetic_line("normal code after key", 20, 120, 8, 16),
        ];
        let mut pem_boxes = Vec::new();
        detector.scan_recognized_lines(&pem_lines, &mut pem_boxes);
        for line in &pem_lines[..5] {
            assert!(
                pem_boxes
                    .iter()
                    .any(|b| b.category == DetectionCategory::PrivateKey
                        && b.rect.intersects(&line.line_rect)),
                "expected PEM line `{}` to be masked",
                line.text()
            );
        }
        assert!(
            !pem_boxes
                .iter()
                .any(|b| b.rect.intersects(&pem_lines[5].line_rect)),
            concat!("benign line after END ", "PRIVATE KEY must NOT be masked")
        );

        // 2. Wrapped secret continuation (masks wrapped token, does NOT mask adjacent benign `.env` line)
        let wrapped_lines = vec![
            synthetic_line(
                &format!("OPENAI_API_KEY=sk-proj-{}", "AbCdEfGhIjKlMnOpQrStUvWx"),
                20,
                10,
                8,
                16,
            ),
            synthetic_line("Yz0123456789AbCdEfGhIjKlMnOpQr", 20, 32, 8, 16),
            synthetic_line("APP_HOST=localhost", 20, 54, 8, 16),
        ];
        let mut wrap_boxes = Vec::new();
        detector.scan_recognized_lines(&wrapped_lines, &mut wrap_boxes);
        assert!(
            wrap_boxes
                .iter()
                .any(|b| b.rect.intersects(&wrapped_lines[1].line_rect)),
            "wrapped secret continuation line should be masked"
        );
        assert!(
            !wrap_boxes
                .iter()
                .any(|b| b.rect.intersects(&wrapped_lines[2].line_rect)),
            "benign APP_HOST=localhost after wrapped secret must NOT be masked"
        );

        // 3. Multi-line seed phrase under header
        let seed_lines = vec![
            synthetic_line("Recovery Phrase:", 20, 10, 8, 16),
            synthetic_line("1. witch 2. collapse 3. practice 4. feed", 20, 32, 8, 16),
            synthetic_line("5. shame 6. open 7. despair 8. creek", 20, 54, 8, 16),
            synthetic_line("let done = true;", 20, 76, 8, 16),
        ];
        let mut seed_boxes = Vec::new();
        detector.scan_recognized_lines(&seed_lines, &mut seed_boxes);
        assert!(seed_boxes
            .iter()
            .any(|b| b.category == DetectionCategory::CryptoWallet
                && b.rect.intersects(&seed_lines[1].line_rect)));
        assert!(seed_boxes
            .iter()
            .any(|b| b.category == DetectionCategory::CryptoWallet
                && b.rect.intersects(&seed_lines[2].line_rect)));
        assert!(!seed_boxes
            .iter()
            .any(|b| b.rect.intersects(&seed_lines[3].line_rect)));

        // 4. Two-column table key-value row (masks value, ignores benign table header)
        let table_lines = vec![
            synthetic_line("API Key", 20, 10, 8, 16),
            synthetic_line("Created", 260, 10, 8, 16),
            synthetic_line("Secret Key", 20, 40, 8, 16),
            synthetic_line("k9x8m7p6q5r4s3t2", 260, 40, 8, 16),
        ];
        let mut table_boxes = Vec::new();
        detector.scan_recognized_lines(&table_lines, &mut table_boxes);
        assert!(
            !table_boxes
                .iter()
                .any(|b| b.rect.intersects(&table_lines[1].line_rect)),
            "table header column `Created` must NOT be masked"
        );
        assert!(
            table_boxes
                .iter()
                .any(|b| b.rect.intersects(&table_lines[3].line_rect)),
            "two-column right-side secret value must be masked"
        );
    }

    #[test]
    fn full_width_dirty_band_clustering_and_ocrs_downscale_policy() {
        // Full-width horizontal expansion with pad_y = 24 and up to 4 separate bands
        let dirty = vec![
            doblur_core::Rect::new(1800, 10, 64, 32),  // top-right clock
            doblur_core::Rect::new(400, 300, 64, 32),  // editor cursor line 1
            doblur_core::Rect::new(420, 360, 64, 32),  // close to line 1 -> merges!
            doblur_core::Rect::new(100, 700, 64, 32),  // mid-lower pane
            doblur_core::Rect::new(100, 1020, 64, 32), // bottom terminal cursor
        ];
        let bands = detector::cluster_dirty_regions(&dirty, 1920, 1080);
        assert_eq!(
            bands.len(),
            4,
            "should keep 4 separate horizontal bands: {bands:?}"
        );
        for band in &bands {
            assert_eq!(band.x, 0, "band must span full frame width from x=0");
            assert_eq!(band.width, 1920, "band must span full frame width");
        }
        // Check pad_y = 24 on top band (clamped at 0) and bottom band (1020 + 32 + 24 = 1076)
        assert_eq!(bands[0].y, 0);
        assert_eq!(bands[0].bottom(), 66);
        assert_eq!(bands[3].y, 996);
        assert_eq!(bands[3].bottom(), 1076);

        // Downscale policy: 1x up to 1440p/2560w, 2x for 4K+, never 3x
        assert_eq!(ocr::select_ocrs_downscale(1920, 1080), 1);
        assert_eq!(ocr::select_ocrs_downscale(2560, 1440), 1);
        assert_eq!(ocr::select_ocrs_downscale(2560, 1600), 1);
        assert_eq!(ocr::select_ocrs_downscale(3840, 2160), 2);
        assert_eq!(ocr::select_ocrs_downscale(3840, 200), 2);
    }

    #[test]
    fn dark_mode_tile_normalization_inverts_dark_and_preserves_light() {
        // Dark VS Code tile (#1E1E1E bg with #CE9178 orange syntax ink)
        let mut dark = Vec::with_capacity(2000 * 3);
        for i in 0..2000 {
            if i < 40 {
                dark.extend_from_slice(&[0xCE, 0x91, 0x78]);
            } else {
                dark.extend_from_slice(&[0x1E, 0x1E, 0x1E]);
            }
        }
        assert!(ocr::normalize_dark_mode_tile(&mut dark));
        // Orange foreground pixel becomes dark ink (< 60), dark background becomes white (255)
        assert!(dark[0] < 60 && dark[0] == dark[1] && dark[1] == dark[2]);
        let bg_off = 100 * 3;
        assert_eq!(&dark[bg_off..bg_off + 3], &[255, 255, 255]);

        // Light mode tile (#FFFFFF bg with #111111 ink) has text contrast (`true`) and remains untouched
        let mut light = Vec::with_capacity(2000 * 3);
        for i in 0..2000 {
            if i < 40 {
                light.extend_from_slice(&[0x11, 0x11, 0x11]);
            } else {
                light.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
            }
        }
        let light_orig = light.clone();
        assert!(ocr::normalize_dark_mode_tile(&mut light));
        assert_eq!(light, light_orig);

        // Uniform flat tiles (both dark and light) report `has_text_contrast == false`
        let mut flat_dark = vec![0x1E; 2000 * 3];
        assert!(!ocr::normalize_dark_mode_tile(&mut flat_dark));
        let mut flat_light = vec![0xFF; 2000 * 3];
        assert!(!ocr::normalize_dark_mode_tile(&mut flat_light));

        // Low-contrast dark-mode text (delta 18 >= 12) is NOT falsely skipped
        let mut low_contrast_dark = Vec::with_capacity(2000 * 3);
        for i in 0..2000 {
            if i < 40 {
                low_contrast_dark.extend_from_slice(&[0x30, 0x30, 0x30]);
            } else {
                low_contrast_dark.extend_from_slice(&[0x1E, 0x1E, 0x1E]);
            }
        }
        assert!(ocr::normalize_dark_mode_tile(&mut low_contrast_dark));
    }

    #[test]
    fn ide_sidebar_gutter_immunity_and_same_row_fragment_extension() {
        let detector = LayeredDetector::new(default_classifier(), None, None);

        // 1. Multi-line PEM with interleaved sidebar explorer items and gutter line numbers
        let ide_pem_lines = vec![
            synthetic_line("main.rs", 70, 120, 7, 14),
            synthetic_line("2", 290, 120, 8, 16),
            synthetic_line(
                concat!("-----BEGIN RSA ", "PRIVATE KEY-----"),
                332,
                120,
                8,
                16,
            ),
            synthetic_line("auth.ts", 70, 152, 7, 14),
            synthetic_line("3", 290, 152, 8, 16),
            synthetic_line("MIIEpAIBAAKCAQEA7V5k9x2mN8pQ3rT6vW1yZ4bC", 332, 152, 8, 16),
            synthetic_line("config.json", 70, 184, 7, 14),
            synthetic_line("4", 290, 184, 8, 16),
            synthetic_line("QIDAQAB==", 332, 184, 8, 16),
            synthetic_line("5", 290, 216, 8, 16),
            synthetic_line(
                concat!("-----END RSA ", "PRIVATE KEY-----"),
                332,
                216,
                8,
                16,
            ),
        ];
        let mut pem_boxes = Vec::new();
        detector.scan_recognized_lines(&ide_pem_lines, &mut pem_boxes);
        for idx in [2, 5, 8, 10] {
            assert!(
                pem_boxes
                    .iter()
                    .any(|b| b.category == DetectionCategory::PrivateKey
                        && b.rect.intersects(&ide_pem_lines[idx].line_rect)),
                "expected IDE PEM line `{}` to be masked despite sidebar/gutter",
                ide_pem_lines[idx].text()
            );
        }
        for sidebar_idx in [0, 3, 6] {
            assert!(
                !pem_boxes
                    .iter()
                    .any(|b| b.rect.intersects(&ide_pem_lines[sidebar_idx].line_rect)),
                "sidebar entry `{}` must NOT be masked",
                ide_pem_lines[sidebar_idx].text()
            );
        }

        // 2. Same-row right-edge fragment extension + wrapped continuation with fused line number
        let split_and_wrap = vec![
            synthetic_line("9 OPENAI API KEY=sk-proj", 296, 380, 8, 18),
            synthetic_line(
                "-V7xK9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH",
                496,
                380,
                8,
                18,
            ),
            synthetic_line(
                "10 4lM3nO2pQ1rS0tU9vW8xY7zA6bC5dE4fG3hI2jK1lM0nO9pQ8rS7tU",
                288,
                414,
                8,
                18,
            ),
        ];
        let mut wrap_boxes = Vec::new();
        detector.scan_recognized_lines(&split_and_wrap, &mut wrap_boxes);
        assert!(
            wrap_boxes
                .iter()
                .any(|b| b.rect.intersects(&split_and_wrap[1].line_rect)),
            "same-row right-edge fragment must be unioned into redaction box"
        );
        assert!(
            wrap_boxes
                .iter()
                .any(|b| b.rect.intersects(&split_and_wrap[2].line_rect)),
            "wrapped continuation line with fused gutter number must be masked"
        );
    }

    #[test]
    fn ocr_glitched_db_urls_stripe_and_space_placeholders() {
        let clf = default_classifier();

        // OCR space-for-underscore and ligature variants
        for secret in [
            "DATABASE URL=postgres: //prod admin:V3ryStr0ngP4ss!920pg-prod.internal:5432/billing",
            "redis-cli -u redis://:R3disP4ssw0rd!20260redis-prod.internal:6379/0",
            "STRIPE LIVE KEY=sk Live 42MxK9mQ2pR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX",
            "ADMIN EMAIL=elena.rostova?acme-cloud.io",
            "GH PAT=ghp 4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ9xK",
            "Authorization: Bearer tkn Live 9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ",
        ] {
            let hits = clf.scan_line(secret);
            assert!(!hits.is_empty(), "expected detection for `{secret}`");
        }

        // Credential-free DB URLs & OCR-spaced placeholders must NOT false-positive
        for safe in [
            "postgres://localhost:5432/payments",
            "redis://cache.internal:6379/0",
            "API KEY=YOUR API KEY HERE",
            "SECRET_TOKEN=<your-token-here>",
            "const EXAMPLE_TOKEN: &str = \"SECRET_TOKEN=<your-token-here>\";",
        ] {
            let hits = clf.scan_line(safe);
            assert!(hits.is_empty(), "false positive on `{safe}`: {hits:?}");
        }
    }

    #[test]
    fn recognized_line_zeroizes_chars_on_drop() {
        use zeroize::Zeroize;

        let mut rc = RecognizedChar {
            ch: 'S',
            rect: doblur_core::Rect::new(10, 20, 8, 14),
        };
        rc.zeroize();
        assert_eq!(rc.ch, '\0');
        assert_eq!(rc.rect, doblur_core::Rect::new(0, 0, 0, 0));

        let mut line = synthetic_line("SECRET_TOKEN_99", 12, 34, 8, 16);
        line.zeroize_chars();
        assert!(line
            .chars
            .iter()
            .all(|c| c.ch == '\0' && c.rect == doblur_core::Rect::new(0, 0, 0, 0)));
        assert_eq!(line.line_rect, doblur_core::Rect::new(0, 0, 0, 0));
        drop(line);
    }

    #[test]
    fn secret_rule_config_debug_never_leaks_custom_rules() {
        let mut cfg = SecretRuleConfig::default();
        cfg.custom_blocklist = vec!["UltraSecretProjectCodename".to_string()];
        cfg.custom_regexes = vec![r"TOPSECRET-\d{8}".to_string()];
        let dbg = format!("{cfg:?}");
        assert!(
            !dbg.contains("UltraSecretProjectCodename"),
            "Debug output leaked custom_blocklist entry: {dbg}"
        );
        assert!(
            !dbg.contains("TOPSECRET"),
            "Debug output leaked custom_regexes pattern: {dbg}"
        );
        assert!(dbg.contains("custom_blocklist_count: 1"));
        assert!(dbg.contains("custom_regexes_count: 1"));
    }

    #[test]
    fn custom_regex_and_blocklist_limits_reject_abuse() {
        // Too many custom regexes (> 128)
        let mut too_many_re = SecretRuleConfig::default();
        too_many_re.custom_regexes = (0..=MAX_CUSTOM_REGEXES)
            .map(|i| format!(r"TOK_{i}"))
            .collect();
        assert!(matches!(
            SecretClassifier::new(too_many_re),
            Err(DetectError::RegexCompile(_))
        ));

        // Single custom regex exceeding 2048 bytes
        let mut too_long_re = SecretRuleConfig::default();
        too_long_re.custom_regexes = vec!["a".repeat(MAX_CUSTOM_REGEX_LEN + 1)];
        assert!(matches!(
            SecretClassifier::new(too_long_re),
            Err(DetectError::RegexCompile(_))
        ));

        // Compiled NFA size exceeding 256 KiB size_limit
        let mut giant_nfa_re = SecretRuleConfig::default();
        giant_nfa_re.custom_regexes = vec!["(?:[a-zA-Z0-9]{100}){100}".to_string()];
        assert!(matches!(
            SecretClassifier::new(giant_nfa_re),
            Err(DetectError::RegexCompile(_))
        ));

        // Excessive nesting depth exceeding nest_limit(32)
        let mut deep_nest_re = SecretRuleConfig::default();
        deep_nest_re.custom_regexes = vec![format!("{}a{}", "(".repeat(40), ")".repeat(40))];
        assert!(matches!(
            SecretClassifier::new(deep_nest_re),
            Err(DetectError::RegexCompile(_))
        ));

        // Too many custom blocklist entries (> 2048)
        let mut too_many_bl = SecretRuleConfig::default();
        too_many_bl.custom_blocklist = (0..=MAX_CUSTOM_BLOCKLIST)
            .map(|i| format!("word_{i}"))
            .collect();
        assert!(matches!(
            SecretClassifier::new(too_many_bl),
            Err(DetectError::BlocklistBuild(_))
        ));
    }

    #[test]
    fn env_mixed_template_password_redacted_while_pure_template_stays_safe() {
        let clf = default_classifier();

        // Mixed real passwords containing `${...}` MUST be redacted
        for secret_line in [
            "DB_PASS=P@ss${1}word!",
            "DB_PASSWORD=${1}UltraSecret99!${2}",
            "API_SECRET=live_${env}_9876543210",
        ] {
            let hits = clf.scan_line(secret_line);
            assert!(
                !hits.is_empty(),
                "mixed password with template syntax MUST be redacted: `{secret_line}`"
            );
            assert_eq!(hits[0].category, DetectionCategory::EnvSecret);
        }

        // Pure template references MUST stay unredacted
        for safe_line in [
            "API_KEY=${MY_API_KEY}",
            "DB_PASSWORD=\"${DB_SECRET_REF}\"",
            "const mapKey = `${tenantId}:${workspaceId}`;",
        ] {
            let hits = clf.scan_line(safe_line);
            assert!(
                hits.is_empty(),
                "pure template reference should stay safe: `{safe_line}` -> {hits:?}"
            );
        }
    }

    #[test]
    fn unicode_obfuscated_secrets_detected_with_valid_utf8_spans() {
        let clf = default_classifier();

        // Zero-width space inside OpenAI key
        let zw_openai = format!(
            "token sk-proj-\u{200B}{}",
            "AbCdEfGhIjKlMnOpQrStUvWxYz012345"
        );
        let hits = clf.scan_line(&zw_openai);
        assert_eq!(
            hits.len(),
            1,
            "expected zero-width OpenAI key match: {hits:?}"
        );
        assert_eq!(hits[0].category, DetectionCategory::ApiKey);
        assert!(zw_openai.is_char_boundary(hits[0].start_byte));
        assert!(zw_openai.is_char_boundary(hits[0].end_byte));
        assert_eq!(
            &zw_openai[hits[0].start_byte..hits[0].end_byte],
            &zw_openai["token ".len()..]
        );

        // Fullwidth ASCII AWS access key ID fixture
        let fw_aws = "key \u{FF21}\u{FF2B}\u{FF29}\u{FF21}IOSFODNN7EXAMPLE end";
        let fw_hits = clf.scan_line(fw_aws);
        assert_eq!(
            fw_hits.len(),
            1,
            "expected fullwidth AWS key match: {fw_hits:?}"
        );
        assert_eq!(fw_hits[0].category, DetectionCategory::ApiKey);
        assert!(fw_aws.is_char_boundary(fw_hits[0].start_byte));
        assert!(fw_aws.is_char_boundary(fw_hits[0].end_byte));
        assert_eq!(
            &fw_aws[fw_hits[0].start_byte..fw_hits[0].end_byte],
            "\u{FF21}\u{FF2B}\u{FF29}\u{FF21}IOSFODNN7EXAMPLE"
        );

        // Bidi override + soft hyphen inside GitHub token
        let bidi_gh = format!(
            "ghp_\u{202E}\u{00AD}{}",
            "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789"
        );
        let bidi_hits = clf.scan_line(&bidi_gh);
        assert_eq!(bidi_hits.len(), 1);
        assert_eq!(bidi_hits[0].category, DetectionCategory::ApiKey);
        assert_eq!(
            &bidi_gh[bidi_hits[0].start_byte..bidi_hits[0].end_byte],
            bidi_gh
        );
    }

    #[test]
    fn layered_detector_hot_swap_rules_scan_text_and_exclusions() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingOcr {
            calls: Arc<AtomicUsize>,
        }

        impl OcrBackend for CountingOcr {
            fn recognize_region(
                &self,
                _frame: &doblur_core::Frame,
                _region: doblur_core::Rect,
            ) -> Result<Vec<RecognizedLine>, DetectError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(Vec::new())
            }

            fn name(&self) -> &str {
                "counting-mock-ocr"
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let detector = LayeredDetector::new(
            default_classifier(),
            Some(Arc::new(CountingOcr {
                calls: Arc::clone(&calls),
            })),
            None,
        );

        // Before hot-swap: custom keyword is not masked
        let sample = concat!(
            "Deploying PhoenixVaultProd with ",
            "sk-proj-",
            "AbCdEfGhIjKlMnOpQrStUvWxYz012345\nbenign line"
        );
        let (redacted_before, cats_before) = detector.scan_text_redacted(sample);
        assert!(redacted_before.contains("PhoenixVaultProd"));
        assert!(!redacted_before.contains("sk-proj-"));
        assert!(redacted_before.contains("[REDACTED:ApiKey]"));
        assert!(redacted_before.ends_with("\nbenign line"));
        assert_eq!(cats_before, vec![DetectionCategory::ApiKey]);

        // Hot-swap rules with new custom blocklist word
        let mut updated_rules = SecretRuleConfig::default();
        updated_rules.custom_blocklist = vec!["PhoenixVaultProd".to_string()];
        detector.update_rules(updated_rules).unwrap();

        let (redacted_after, cats_after) = detector.scan_text_redacted(sample);
        assert!(!redacted_after.contains("PhoenixVaultProd"));
        assert!(redacted_after.contains("[REDACTED:CustomRule]"));
        assert!(redacted_after.contains("[REDACTED:ApiKey]"));
        assert_eq!(
            cats_after,
            vec![DetectionCategory::CustomRule, DetectionCategory::ApiKey]
        );

        // Exclusions skip OCR completely when dirty regions are covered by excluded_rects
        let frame = doblur_core::Frame::new_blank(1920, 1080, 1).unwrap();
        let dirty = vec![doblur_core::Rect::new(200, 200, 128, 64)];
        let excluded_window = vec![doblur_core::Rect::new(100, 100, 600, 400)];
        let _ = detector
            .detect_with_exclusions_impl(&frame, &dirty, &[], &excluded_window)
            .unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "dirty tiles inside excluded app window must NOT invoke OCR"
        );

        // Uncovered dirty region DOES invoke OCR
        let uncovered_dirty = vec![doblur_core::Rect::new(900, 700, 128, 64)];
        let _ = detector
            .detect_with_exclusions_impl(&frame, &uncovered_dirty, &[], &excluded_window)
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn load_verified_model_bytes_verifies_sha256_and_rejects_bad_files() {
        use sha2::{Digest, Sha256};

        let tmp_dir =
            std::env::temp_dir().join(format!("doblur-model-verify-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let payload = b"doblur verified model payload bytes";
        let expected_sha = hex::encode(Sha256::digest(payload));
        let sha_static: &'static str = Box::leak(expected_sha.into_boxed_str());
        let spec = ModelSpec {
            name: "test-model",
            filename: "test.onnx",
            url: "https://example.invalid/test.onnx",
            sha256: sha_static,
            approx_bytes: payload.len() as u64,
        };

        // Missing file -> ModelMissing
        assert!(matches!(
            load_verified_model_bytes(&spec, &tmp_dir),
            Err(DetectError::ModelMissing { .. })
        ));

        // Valid file -> exact verified bytes returned
        let model_path = tmp_dir.join("test.onnx");
        std::fs::write(&model_path, payload).unwrap();
        let loaded = load_verified_model_bytes(&spec, &tmp_dir).unwrap();
        assert_eq!(loaded, payload);

        // Tampered file -> ChecksumMismatch
        std::fs::write(&model_path, b"tampered").unwrap();
        assert!(matches!(
            load_verified_model_bytes(&spec, &tmp_dir),
            Err(DetectError::ChecksumMismatch { .. })
        ));

        // Symlinked model file -> rejected on Unix
        #[cfg(unix)]
        {
            let real_path = tmp_dir.join("real.onnx");
            std::fs::write(&real_path, payload).unwrap();
            std::fs::remove_file(&model_path).unwrap();
            std::os::unix::fs::symlink(&real_path, &model_path).unwrap();
            assert!(matches!(
                load_verified_model_bytes(&spec, &tmp_dir),
                Err(DetectError::Io(_))
            ));
        }

        // Oversized file exceeding max_model_bytes(spec) -> rejected immediately by verify_model
        let oversized_path = tmp_dir.join("test.onnx");
        let _ = std::fs::remove_file(&oversized_path);
        {
            let f = std::fs::File::create(&oversized_path).unwrap();
            // max_model_bytes(spec) = payload.len() + 5 MiB; set_len creates a sparse oversized file.
            f.set_len(payload.len() as u64 + 6 * 1024 * 1024).unwrap();
        }
        assert!(
            matches!(verify_model(&tmp_dir, spec), Err(DetectError::Io(_))),
            "verify_model must reject oversized sparse model files without unbounded hashing"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
