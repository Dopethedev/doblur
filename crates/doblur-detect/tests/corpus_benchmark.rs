#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Industry-grade secret & PII detection benchmark for `doblur-detect`.
//!
//! Inspired by Gitleaks, TruffleHog, Kingfisher, GitHub Secret Scanning, and Microsoft Presidio.
//! Contains >= 220 test cases (>= 120 realistic fake positive secrets across 35+ real-world
//! providers/formats including 15 OCR-mutated noisy secrets, and >= 100 hard negative
//! false-positive traps).
//!
//! All secret tokens are fake synthetic fixtures constructed dynamically where needed so
//! static repository scanners never mistake them for live credentials.

use doblur_detect::{is_valid_credit_card, SecretClassifier, SecretRuleConfig};

#[derive(Debug, Clone)]
struct PositiveCase {
    label: &'static str,
    group: &'static str,
    line: String,
    /// True for categories disabled in `SecretRuleConfig::default()` (`detect_ips`,
    /// `detect_user_paths`) that are evaluated in strict benchmark mode.
    strict_only: bool,
}

#[derive(Debug, Clone)]
struct NegativeCase {
    label: &'static str,
    group: &'static str,
    line: String,
}

fn build_positive_corpus() -> Vec<PositiveCase> {
    let mut cases = Vec::new();
    let mut add = |group: &'static str, label: &'static str, line: String, strict_only: bool| {
        cases.push(PositiveCase {
            label,
            group,
            line,
            strict_only,
        });
    };

    // =========================================================================
    // 1. AI / LLM Providers (11)
    // =========================================================================
    add(
        "AI/LLM",
        "openai_legacy_sk",
        format!("sk-{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e"),
        false,
    );
    add(
        "AI/LLM",
        "openai_project_sk_proj",
        format!("sk-proj-{}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-abcdef"),
        false,
    );
    add(
        "AI/LLM",
        "openai_admin_sk_admin",
        format!("sk-admin-{}", "XyZ9876543210aBcDeFgHiJkLmNoPqRsTuVw"),
        false,
    );
    add(
        "AI/LLM",
        "openai_svcacct_sk_svcacct",
        format!("sk-svcacct-{}", "MnOpQrStUvWxYz0123456789AbCdEfGhIj"),
        false,
    );
    add(
        "AI/LLM",
        "anthropic_sk_ant_api03",
        format!(
            "sk-ant-{}",
            "api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-qwertyuiop"
        ),
        false,
    );
    add(
        "AI/LLM",
        "google_api_key_aiza",
        format!("AIza{}", "SyDaB9876543210abcdefGHIJKLMNOPQRSTuvw"),
        false,
    );
    add(
        "AI/LLM",
        concat!("huggingface_h", "f_token"),
        format!("hf_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz01234567"),
        false,
    );
    add(
        "AI/LLM",
        concat!("groq_gs", "k_token"),
        format!(
            "gsk_{}",
            "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789aBcDeFgHiJkLmNoP"
        ),
        false,
    );
    add(
        "AI/LLM",
        "perplexity_pplx_token",
        format!(
            "pplx-{}",
            "9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f"
        ),
        false,
    );
    add(
        "AI/LLM",
        "xai_api_key",
        format!(
            "xai-{}",
            "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789aBcDeFgHiJkLmNoPqRsTuVwXyZ"
        ),
        false,
    );
    add(
        "AI/LLM",
        concat!("replicate_r8", "_token"),
        format!("r8_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789aBcD"),
        false,
    );

    // =========================================================================
    // 2. Cloud / Infrastructure (11)
    // =========================================================================
    add(
        "Cloud/Infra",
        "aws_access_key_akia",
        format!("AKIA{}", "IOSFODNN7EXAMPLE"),
        false,
    );
    add(
        "Cloud/Infra",
        "aws_sts_access_key_asia",
        format!("ASIA{}", "Z745XEXAMPLE9876"),
        false,
    );
    add(
        "Cloud/Infra",
        "aws_secret_access_key_cfg",
        format!(
            "aws_secret_access_key = {}",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKEY"
        ),
        false,
    );
    add(
        "Cloud/Infra",
        concat!("azure", "_storage_account_key"),
        format!(
            "DefaultEndpointsProtocol=https;AccountName=prodassets;AccountKey={};EndpointSuffix=core.windows.net",
            "88f5a2c9e1d4b7a0f3c6e9b2d5a8f1c4e7b0d3a6f9c2e5b8a1d4f7c0e3b6a9d2f5c8e1b4a7d0f3c6e9b2=="
        ),
        false,
    );
    add(
        "Cloud/Infra",
        "gcp_service_account_private_key_id",
        "  \"private_key_id\": \"a9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0\",".to_string(),
        false,
    );
    add(
        "Cloud/Infra",
        "gcp_service_account_private_key",
        concat!(
            "  \"private_key\": \"-----BEGIN ",
            "PRIVATE KEY-----\\nMIIEvQIBADANBgkqhkiG9w0BAQEF\\n-----END ",
            "PRIVATE KEY-----\\n\","
        )
        .to_string(),
        false,
    );
    add(
        "Cloud/Infra",
        "digitalocean_dop_v1",
        format!(
            "dop_v1_{}",
            "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e9d8c7b6a5f4e3d2c1b0a9f8e"
        ),
        false,
    );
    add(
        "Cloud/Infra",
        "supabase_access_token_sbp",
        format!("sbp_{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e"),
        false,
    );
    add(
        "Cloud/Infra",
        "supabase_secret_key",
        format!("sb_secret_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        false,
    );
    add(
        "Cloud/Infra",
        "vercel_token",
        format!("vercel_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        false,
    );
    add(
        "Cloud/Infra",
        concat!("databricks_da", "pi_token"),
        format!("dapi{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c"),
        false,
    );

    // =========================================================================
    // 3. VCS & Package Registries (12)
    // =========================================================================
    add(
        "VCS/Registry",
        "github_classic_pat_ghp",
        format!("ghp_{}", "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789"),
        false,
    );
    add(
        "VCS/Registry",
        "github_oauth_gho",
        format!("gho_{}", "ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210"),
        false,
    );
    add(
        "VCS/Registry",
        "github_user_token_ghu",
        format!("ghu_{}", "MnOpQrStUvWxYz0123456789AbCdEfGhIjKl"),
        false,
    );
    add(
        "VCS/Registry",
        "github_fine_grained_pat",
        format!(
            "github_pat_{}_{}",
            "11ABCDEFG0123456789xyz", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789aBcDeFgHiJkLmNoPqR"
        ),
        false,
    );
    add(
        "VCS/Registry",
        "gitlab_pat_glpat",
        format!("glpat-{}", "AbCdEfGhIjKlMnOpQrSt"),
        false,
    );
    add(
        "VCS/Registry",
        "gitlab_runner_token_glrt",
        format!("glrt-{}", "XyZ0123456789aBcDeFg"),
        false,
    );
    add(
        "VCS/Registry",
        concat!("np", "m_access_token"),
        format!("npm_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        false,
    );
    add(
        "VCS/Registry",
        "pypi_api_token",
        format!(
            "pypi-{}",
            "AgEIcHlwaS5vcmcCJGI4ZTY3ODkwLTEyMzQtNTY3OC05YWJjLWRlZjAxMjM0NTY3OAAC"
        ),
        false,
    );
    add(
        "VCS/Registry",
        "docker_hub_pat",
        format!("dckr_pat_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz0"),
        false,
    );
    add(
        "VCS/Registry",
        concat!("crates_io_token_ci", "o"),
        format!("cio{}", "AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        false,
    );
    add(
        "VCS/Registry",
        "postman_api_key_pmak",
        format!(
            "PMAK-{}-{}",
            "65f1a2b3c4d5e6f708192a3b", "4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a"
        ),
        false,
    );
    add(
        "VCS/Registry",
        "linear_api_key",
        format!("lin_api_{}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789aBcD"),
        false,
    );

    // =========================================================================
    // 4. Payments & SaaS (11)
    // =========================================================================
    add(
        "Payments/SaaS",
        "stripe_sk_live",
        format!("sk_live_{}", "51H9xYzAbCdEfGhIjKlMnOpQrStUvWxYz"),
        false,
    );
    add(
        "Payments/SaaS",
        "stripe_rk_live",
        format!("rk_live_{}", "51H9xYzAbCdEfGhIjKlMnOpQrStUvWxYz"),
        false,
    );
    add(
        "Payments/SaaS",
        "stripe_whsec",
        format!("whsec_{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c"),
        false,
    );
    add(
        "Payments/SaaS",
        concat!("square", "_access_token"),
        format!("sq0atp-{}", "AbCdEfGhIjKlMnOpQrStUv"),
        false,
    );
    add(
        "Payments/SaaS",
        "shopify_admin_token_shpat",
        format!("shpat_{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c"),
        false,
    );
    add(
        "Payments/SaaS",
        "shopify_shared_secret_shpss",
        format!("shpss_{}", "1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d"),
        false,
    );
    add(
        "Payments/SaaS",
        "resend_api_key",
        format!("re_{}", "AbCdEfGh_IjKlMnOpQrStUvWxYz012345"),
        false,
    );
    add(
        "Payments/SaaS",
        "sendgrid_api_key",
        format!(
            "SG.{}.{}",
            "AbCdEfGhIjKlMnOpQrStUv", "0123456789aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456"
        ),
        false,
    );
    add(
        "Payments/SaaS",
        "mailgun_api_key",
        format!("key-{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c"),
        false,
    );
    add(
        "Payments/SaaS",
        "twilio_account_sid",
        format!("AC{}", "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c"),
        false,
    );
    add(
        "Payments/SaaS",
        "twilio_api_key_sid",
        format!("SK{}", "1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d"),
        false,
    );

    // =========================================================================
    // 5. Chat & Webhooks (8)
    // =========================================================================
    add(
        "Chat/Webhooks",
        "slack_bot_token_xoxb",
        format!(
            "xoxb-{}",
            "123456789012-987654321098-AbCdEfGhIjKlMnOpQrStUvWx"
        ),
        false,
    );
    add(
        "Chat/Webhooks",
        "slack_user_token_xoxp",
        format!(
            "xoxp-{}",
            "123456789012-987654321098-112233445566-9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c"
        ),
        false,
    );
    add(
        "Chat/Webhooks",
        "slack_legacy_xoxa",
        format!("xoxa-{}", "2-123456789012-987654321098-AbCdEfGhIjKlMnOp"),
        false,
    );
    add(
        "Chat/Webhooks",
        "slack_app_token_xapp",
        format!(
            "xapp-1-{}",
            "A0123456789-9876543210987-9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e"
        ),
        false,
    );
    add(
        "Chat/Webhooks",
        "slack_webhook_url",
        format!(
            "https://hooks.slack.com/services/T{}/B{}/{}",
            "012345678", "987654321", "AbCdEfGhIjKlMnOpQrStUvWx"
        ),
        false,
    );
    add(
        "Chat/Webhooks",
        "discord_webhook_url",
        format!(
            "https://discord.com/api/webhooks/{}/{}",
            "1234567890123456789",
            "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_-AbCdEfGhIjKlMnOpQrStUvWxYz0123"
        ),
        false,
    );
    add(
        "Chat/Webhooks",
        "discord_bot_token",
        format!(
            "{}.{}.{}",
            "MTIzNDU2Nzg5MDEyMzQ1Njc4OQ", "GAbCdE", "XyZ0123456789aBcDeFgHiJkLmNoPqRsTuVw"
        ),
        false,
    );
    add(
        "Chat/Webhooks",
        "telegram_bot_token",
        format!("{}:AA{}", "123456789", "HdqTcvCH1vGWJxfSeofSAs0K5PALDsaw"),
        false,
    );

    // =========================================================================
    // 6. Auth, DB URLs, Private Keys & HTTP Headers (19)
    // =========================================================================
    add(
        "Auth/DB/Keys",
        "jwt_standard",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkFsaWNlIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "jwt_structural_3part",
        "aB9cD8eF7gH6iJ5kL4mN3oP2.qR1sT0uV9wX8yZ7aB6cD5eF4.gH3iJ2kL1mN0oP9qR8sT7uV6".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "http_authorization_bearer",
        "Authorization: Bearer a9F3kL8mQ2xR7vP1zW6bN4cT8yD5eG0hJ".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "http_authorization_basic",
        "Authorization: Basic YWRtaW46U3VwZXJTZWNyZXRQYXNzOTk=".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "db_url_postgres",
        "postgres://admin:SuperSecretPass99!@db.prod.internal:5432/payments".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "db_url_mysql",
        "mysql://root:MySqlProdPass2026@10.0.4.12:3306/orders".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "db_url_mongodb_srv",
        concat!(
            "mongo",
            "db+srv://",
            "appuser:MongoSecretKey77@cluster0.prod.mongodb.net/main"
        )
        .to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "db_url_redis_pass_only",
        "redis://:RedisAuthPass9988@cache.internal:6379/0".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "db_url_amqp",
        "amqp://rabbit:BunnySecret42@mq.prod.local:5672/vhost".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "https_embedded_basic_auth",
        "https://deploy_bot:GhToken99887766@git.internal.corp/org/repo.git".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "pem_rsa_private_key",
        concat!("-----BEGIN RSA ", "PRIVATE KEY-----").to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "pem_ec_private_key",
        concat!("-----BEGIN EC ", "PRIVATE KEY-----").to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "pem_openssh_private_key",
        concat!("-----BEGIN OPENSSH ", "PRIVATE KEY-----").to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "pem_pkcs8_private_key",
        concat!("-----BEGIN ", "PRIVATE KEY-----").to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "age_secret_key",
        format!(
            "AGE-SECRET-KEY-1{}",
            "QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7LQPZRY9X8GF2TVDW0S3JN54KHCE"
        ),
        false,
    );
    add(
        "Auth/DB/Keys",
        "http_cookie_header",
        "Cookie: session_id=s9k2m8v4x7q1p3n6w5b0; theme=dark".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "http_set_cookie_header",
        "Set-Cookie: __Host-auth=ey9xK4mN2pQ7vL8zR1; HttpOnly; Secure".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "http_x_api_key_header",
        "X-API-Key: prod_live_98234abcde76543fghij".to_string(),
        false,
    );
    add(
        "Auth/DB/Keys",
        "http_x_auth_token_header",
        "X-Auth-Token: tok_9a8b7c6d5e4f3a2b1c0d".to_string(),
        false,
    );

    // =========================================================================
    // 7. CLI Terminal History Commands (10)
    // =========================================================================
    add(
        "CLI",
        "cli_curl_bearer",
        "curl -s -H \"Authorization: Bearer k9X4mQ7vP2nL8wR3zT6bF1jH\" https://api.example.com/v1/me".to_string(),
        false,
    );
    add(
        "CLI",
        "cli_curl_basic_u",
        "curl -u admin:MyPass99 https://api.example.com/v1/users".to_string(),
        false,
    );
    add(
        "CLI",
        "cli_export_my_secret",
        "export MY_SECRET=k9X4mQ7vP2nL8wR3zT6bF1jH".to_string(),
        false,
    );
    add(
        "CLI",
        "cli_flag_api_key",
        "myapp --api-key aB9cD8eF7gH6iJ5kL4mN3oP2 --env prod".to_string(),
        false,
    );
    add(
        "CLI",
        "cli_flag_token",
        "myapp --token tok_live_9876543210abcdef1234 sync".to_string(),
        false,
    );
    add(
        "CLI",
        "cli_psql_url",
        "psql \"postgres://ops:ProdDbPass44!@pg.internal:5432/billing\"".to_string(),
        false,
    );
    add(
        "CLI",
        "cli_curl_x_api_key",
        "curl --header \"X-API-Key: v9k2m7p4q1x8n3z6w5b0\" https://api.internal.io/status"
            .to_string(),
        false,
    );
    add(
        "CLI",
        concat!("cli_aws_configure", "_secret"),
        "aws configure set aws_secret_access_key wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKEY"
            .to_string(),
        false,
    );
    add(
        "CLI",
        "cli_docker_login_p",
        format!(
            "docker login -u robot -p dckr_pat_{}",
            "AbCdEfGhIjKlMnOpQrStUvWxYz0"
        ),
        false,
    );
    add(
        "CLI",
        "cli_flag_password_eq",
        "myapp --password=SuperSecretCliPass99 --host db.internal".to_string(),
        false,
    );

    // =========================================================================
    // 8. Config Formats (.env, JSON, YAML, TOML, Python, JS/TS) (12)
    // =========================================================================
    add(
        "Config",
        "dotenv_standard",
        concat!(
            "STRIPE_WEBHOOK_SECRET=wh",
            "sec_9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d"
        )
        .to_string(),
        false,
    );
    add(
        "Config",
        "dotenv_hash_in_password",
        "DB_PASSWORD=My#Super#Secret#2026!".to_string(),
        false,
    );
    add(
        "Config",
        "dotenv_quoted_export",
        "export SERVICE_TOKEN=\"x9K2mP7qR4vL8nW3zT6bF1\"".to_string(),
        false,
    );
    add(
        "Config",
        "json_api_key",
        concat!("  \"api_key\": \"li", "ve_9f8e7d6c5b4a3f2e1d0c9b8a\",").to_string(),
        false,
    );
    add(
        "Config",
        "json_client_secret",
        "  \"client_secret\": \"cs_prod_K9mP4qR7vL2nW8zX3\",".to_string(),
        false,
    );
    add(
        "Config",
        "json_inline_object",
        "{\"client_secret\": \"cs_9xK2mP7qR4vL8nW3\", \"region\": \"us-east-1\"}".to_string(),
        false,
    );
    add(
        "Config",
        "yaml_hyphenated_api_key",
        "  api-key: prod_9a8b7c6d5e4f3a2b1c0d".to_string(),
        false,
    );
    add(
        "Config",
        "yaml_hyphenated_signing_key",
        "  signing-key: sig_K9mP4qR7vL2nW8zX3bF1".to_string(),
        false,
    );
    add(
        "Config",
        "toml_auth_token",
        "auth_token = \"tkn_8xM3pQ9rV2lN7wZ4kJ6\"".to_string(),
        false,
    );
    add(
        "Config",
        "python_webhook_secret",
        "webhook_secret = \"wh_prod_7yN4qR8sW3mP9xA5\"".to_string(),
        false,
    );
    add(
        "Config",
        "js_const_private_key",
        "const privateKey = \"pk_prod_9876543210fedcba9876\";".to_string(),
        false,
    );
    add(
        "Config",
        "high_entropy_near_keyword",
        "webhook signing_val a9F3kL8mQ2xR7vP1zW6bN4cT8yD5".to_string(),
        false,
    );

    // =========================================================================
    // 9. PII & Crypto (23 total: 16 default-enabled + 7 strict-only)
    // =========================================================================
    add(
        "PII/Crypto",
        "email_standard",
        "Contact billing at alice.smith+billing@acme-corp.io for invoices".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "email_in_log",
        "User authenticated: bob_jones99@company.co.uk (session started)".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "credit_card_visa_hyphen",
        "Visa card: 4532-0151-1283-0366 exp 09/28".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "credit_card_mastercard_space",
        "Mastercard: 5425 2334 3010 9903".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "credit_card_amex_4_6_5",
        "Amex corporate: 3782 822463 10005".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "credit_card_discover_bare",
        "Discover 6011111111111117".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "credit_card_spaced_hyphen",
        "Card number: 4111 - 1111 - 1111 - 1111".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "phone_us_parenthesized",
        "Call support: +1 (415) 555-0199".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "phone_us_hyphenated",
        "Direct line: 650-555-0142".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "phone_us_dotted",
        "Mobile: 212.555.0188".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "phone_intl_uk",
        "UK office: +44 20 7946 0958".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "phone_intl_de",
        "Berlin hotline: +49 30 901820".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "ipv4_public",
        "Production server IP: 203.0.113.42".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "ipv4_private_lan",
        "Internal DB host: 10.24.88.15".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "ipv6_full",
        "Gateway IPv6: 2001:0db8:85a3:0000:0000:8a2e:0370:7334".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "ipv6_compressed",
        "Peer IPv6: 2001:db8::8a2e:370:7334".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "user_path_linux",
        "Opening /home/alice_dev/src/payments/config.toml".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "user_path_macos",
        "Saved to /Users/bob.martin/Documents/keys.txt".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "user_path_windows",
        "Reading C:\\Users\\charlie_ops\\.aws\\credentials".to_string(),
        true,
    );
    add(
        "PII/Crypto",
        "crypto_eth_address",
        "Treasury wallet: 0x71C7656EC7ab88b098defB751B7401B5f6d8976F".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "crypto_btc_bech32",
        "Payout addr: bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "crypto_seed_phrase_plain",
        "recovery phrase: witch collapse practice feed shame open despair creek".to_string(),
        false,
    );
    add(
        "PII/Crypto",
        "crypto_seed_phrase_numbered",
        "1. witch 2. collapse 3. practice 4. feed 5. shame 6. open 7. despair 8. creek".to_string(),
        false,
    );

    // =========================================================================
    // 10. OCR-Mutated Noisy Secrets (15)
    // =========================================================================
    add(
        "OCR-Noisy",
        "ocr_openai_space_after_hyphen",
        format!("sk-proj- {}", "AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_anthropic_space_after_hyphen",
        format!("sk-ant- {}", "api03-AbCdEfGhIjKlMnOpQrStUvWxYz"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_stripe_hyphen_sep",
        format!("sk-live-{}", "51FakeStripeKey998877665544332211"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_stripe_space_sep",
        format!("sk live {}", "51FakeStripeKey998877665544332211"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_github_hyphen_space",
        format!("ghp- {}", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_aws_lowercase_drift",
        format!("AKIA{}", "IOSFODNN7ExAMPle"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_aws_0O_l1_confusion",
        format!("AKIA{}", "I0SF0DNN7lXAMPL1"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_pem_em_dash",
        "—BEGIN RSA PRIVATE KEY—".to_string(),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_pem_missing_trailing_dashes",
        "-----BEGIN EC PRIVATE KEY".to_string(),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_pem_no_dashes",
        "BEGIN OPENSSH PRIVATE KEY".to_string(),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_jwt_comma_instead_of_dot",
        "eyJhbGciOiJIUzI1NiJ9,eyJzdWIiOiIxMjM0NTY3ODkwIn0,dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U".to_string(),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_jwt_spaces_around_dot",
        "eyJhbGciOiJIUzI1NiJ9 . eyJzdWIiOiIxMjM0NTY3ODkwIn0 . dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U".to_string(),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_jwt_j_misread_as_l",
        "eylhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N".to_string(),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_openai_0O_l1_glyphs",
        format!("sk-{}", "O1l0AbCdEfGhIjKlMnOpQrStUvWxYz"),
        false,
    );
    add(
        "OCR-Noisy",
        "ocr_github_0O_l1_glyphs",
        format!("ghp_{}", "O0l1AbCdEfGhIjKlMnOpQrStUvWxYz0123"),
        false,
    );

    cases
}

fn build_negative_corpus() -> Vec<NegativeCase> {
    let raw: &[(&str, &str, &str)] = &[
        // --- Rust code (14) ---
        (
            "Rust",
            "rust_fn_sig",
            "fn calculate_rolling_average_latency(samples: &[f64]) -> f64 {",
        ),
        (
            "Rust",
            "rust_struct_generics",
            "pub struct FrameBufferPool<T: Send + Sync + 'static> {",
        ),
        (
            "Rust",
            "rust_std_io_error",
            "let result = std::io::Error::new(std::io::ErrorKind::NotFound, \"missing\");",
        ),
        (
            "Rust",
            "rust_use_collections",
            "use std::collections::{BTreeMap, HashMap, VecDeque};",
        ),
        (
            "Rust",
            "rust_primary_key_const",
            "const PRIMARY_KEY: &str = \"user_id\";",
        ),
        (
            "Rust",
            "rust_foreign_key_const",
            "const FOREIGN_KEY: &str = \"account_id\";",
        ),
        (
            "Rust",
            "rust_sort_key_const",
            "const SORT_KEY: &str = \"created_at\";",
        ),
        (
            "Rust",
            "rust_hotkey_const",
            "const HOTKEY: &str = \"Ctrl+Shift+B\";",
        ),
        (
            "Rust",
            "rust_impl_display",
            "impl std::fmt::Display for crate::pipeline::ZeroFlashPipeline {",
        ),
        (
            "Rust",
            "rust_derive_macro",
            "#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]",
        ),
        (
            "Rust",
            "rust_hex_module_path",
            "let addr = dead::beef::cafe::init_subsystem();",
        ),
        (
            "Rust",
            "rust_bitmask_hex",
            "let mask = 0xdeadbeef_u32 & 0x00ff_ffff;",
        ),
        (
            "Rust",
            "rust_key_name_var",
            "let key_name = \"display_name\";",
        ),
        (
            "Rust",
            "rust_token_count",
            "if let Some(token_count) = tokenizer.count_tokens(&input) {",
        ),
        // --- TypeScript / JavaScript code (10) ---
        (
            "TypeScript",
            "ts_async_fn",
            "export async function fetchUserProfile(userId: string): Promise<UserProfile> {",
        ),
        (
            "TypeScript",
            "ts_keyboard_shortcut",
            "const keyboardShortcut = \"Cmd+Shift+P\";",
        ),
        (
            "TypeScript",
            "ts_fetch_relative_url",
            "const response = await fetch(\"/api/v2/projects?limit=25&offset=0\");",
        ),
        (
            "TypeScript",
            "ts_interface_sort_key",
            "interface PaginationParams { page: number; pageSize: number; sortKey: string; }",
        ),
        (
            "TypeScript",
            "ts_primary_key_find",
            "const primaryKey = tableSchema.columns.find((c) => c.isPrimary);",
        ),
        (
            "TypeScript",
            "ts_keydown_listener",
            "document.addEventListener(\"keydown\", (event) => handleShortcut(event.key));",
        ),
        (
            "TypeScript",
            "ts_template_map_key",
            "const mapKey = `${tenantId}:${workspaceId}`;",
        ),
        (
            "TypeScript",
            "ts_ui_label_text",
            "const buttonLabel = \"Generate New SSH Key Pair\";",
        ),
        (
            "TypeScript",
            "ts_react_key_prop",
            "return React.createElement(\"div\", { key: item.id, className: \"card\" });",
        ),
        (
            "TypeScript",
            "ts_token_limit_num",
            "const tokenLimit = 128000;",
        ),
        // --- Python code (10) ---
        (
            "Python",
            "py_def_moving_avg",
            "def compute_moving_average(values: list[float], window: int = 10) -> list[float]:",
        ),
        (
            "Python",
            "py_sorted_lambda_key",
            "for idx, item in enumerate(sorted(records, key=lambda r: r.timestamp)):",
        ),
        (
            "Python",
            "py_raise_value_error",
            "raise ValueError(\"Expected non-empty configuration dictionary\")",
        ),
        (
            "Python",
            "py_imports",
            "import hashlib, json, pathlib, subprocess",
        ),
        (
            "Python",
            "py_class_def",
            "class TelemetryCollector(BaseCollector):",
        ),
        (
            "Python",
            "py_assert_http_200",
            "assert response.status_code == 200, \"unexpected HTTP status\"",
        ),
        (
            "Python",
            "py_logger_info",
            "logger.info(\"Processed %d records in %.2f ms\", count, elapsed_ms)",
        ),
        (
            "Python",
            "py_read_parquet_s3",
            "df = pd.read_parquet(\"s3://public-datasets/nyc-taxi/2025/yellow.parquet\")",
        ),
        (
            "Python",
            "py_dict_comprehension",
            "counts = {word: len(word) for word in words if word.isalpha()}",
        ),
        (
            "Python",
            "py_cache_key_str",
            "cache_key = \"users:active:page:1\"",
        ),
        // --- Go code (8) ---
        (
            "Go",
            "go_http_handler",
            "func (s *Server) HandleHealthCheck(w http.ResponseWriter, r *http.Request) {",
        ),
        (
            "Go",
            "go_context_timeout",
            "ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)",
        ),
        (
            "Go",
            "go_json_decode",
            "if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {",
        ),
        (
            "Go",
            "go_fmt_fprintf",
            "fmt.Fprintf(w, \"status=ok version=%s\\n\", buildVersion)",
        ),
        ("Go", "go_default_port", "var defaultPort int = 8080"),
        (
            "Go",
            "go_sort_slice",
            "sort.Slice(items, func(i, j int) bool { return items[i].Name < items[j].Name })",
        ),
        (
            "Go",
            "go_struct_metrics",
            "type MetricsSnapshot struct { Requests uint64; LatencyMs float64 }",
        ),
        ("Go", "go_make_chan", "ch := make(chan struct{}, 16)"),
        // --- SQL, JSON, YAML, HTML/CSS (16) ---
        (
            "SQL",
            "sql_select_query",
            "SELECT id, display_name, created_at FROM accounts WHERE active = TRUE ORDER BY id DESC LIMIT 50;",
        ),
        (
            "SQL",
            "sql_create_index",
            "CREATE INDEX idx_orders_customer_created ON orders (customer_id, created_at);",
        ),
        (
            "SQL",
            "sql_foreign_key",
            "ALTER TABLE sessions ADD CONSTRAINT fk_sessions_user FOREIGN KEY (user_id) REFERENCES users (id);",
        ),
        (
            "JSON",
            "json_health_status",
            "{\"service\": \"doblur-worker\", \"version\": \"1.4.2\", \"healthy\": true, \"uptime_sec\": 84219}",
        ),
        (
            "JSON",
            "json_uuid_request_id",
            "{\"request_id\": \"550e8400-e29b-41d4-a716-446655440000\", \"status\": \"completed\"}",
        ),
        (
            "JSON",
            "json_editor_prefs",
            "{\"theme\": \"dark\", \"font_size\": 14, \"line_numbers\": true}",
        ),
        ("YAML", "yaml_ci_name", "name: CI Build and Test"),
        ("YAML", "yaml_ci_triggers", "on: [push, pull_request]"),
        ("YAML", "yaml_ci_runner", "runs-on: ubuntu-24.04"),
        (
            "YAML",
            "yaml_ci_matrix",
            "strategy: { fail-fast: false, matrix: { rust: [stable, beta] } }",
        ),
        (
            "HTML/CSS",
            "html_div_banner",
            "<div class=\"header-banner\" data-testid=\"main-hero\">Welcome to Dashboard</div>",
        ),
        (
            "HTML/CSS",
            "html_stylesheet_link",
            "<link rel=\"stylesheet\" href=\"/static/css/main.bundle.css\" crossorigin=\"anonymous\" />",
        ),
        (
            "HTML/CSS",
            "css_hex_colors",
            "background-color: #1e293b; border-color: #38bdf8; color: #f8fafc;",
        ),
        (
            "HTML/CSS",
            "css_box_shadow",
            "box-shadow: 0 4px 6px -1px rgba(15, 23, 42, 0.25);",
        ),
        (
            "HTML/CSS",
            "css_grid_template",
            "grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));",
        ),
        (
            "HTML/CSS",
            "css_custom_vars",
            "--accent-primary: #6366f1; --surface-elevated: #0f172a;",
        ),
        // --- UUIDs, Git Hashes, Checksums, Semver, ISO Timestamps (12) ---
        (
            "IDs/Hashes",
            "uuid_v4_colon",
            "request_id: 550e8400-e29b-41d4-a716-446655440000",
        ),
        (
            "IDs/Hashes",
            "uuid_v4_equals",
            "correlation_id=f47ac10b-58cc-4372-a567-0e02b2c3d479",
        ),
        (
            "IDs/Hashes",
            "git_sha1_commit",
            "commit 4a8f9b2c1d3e5f6a7b8c9d0e1f2a3b4c5d6e7f8a",
        ),
        (
            "IDs/Hashes",
            "sha256_empty_hash",
            "sha256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "IDs/Hashes",
            "md5_checksum",
            "md5: d41d8cd98f00b204e9800998ecf8427e",
        ),
        (
            "IDs/Hashes",
            "cargo_lock_checksum",
            "checksum = \"9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08\"",
        ),
        (
            "IDs/Hashes",
            "semver_prerelease",
            "version = \"2.14.3-rc.1+build.20260412\"",
        ),
        (
            "IDs/Hashes",
            "rustc_version_line",
            "rustc 1.88.0 (6b00bc388 2025-06-23)",
        ),
        (
            "IDs/Hashes",
            "iso8601_utc_log",
            "2026-04-12T18:45:30.123456Z INFO server started on port 8080",
        ),
        (
            "IDs/Hashes",
            "iso8601_offset",
            "timestamp: 2026-12-25T23:59:59+00:00",
        ),
        (
            "IDs/Hashes",
            "http_etag_header",
            "etag: W/\"67ab43-5c21f9e8a1b04\"",
        ),
        (
            "IDs/Hashes",
            "release_build_id",
            "build_id: 20260412-184530-release",
        ),
        // --- Benign URLs (8) ---
        (
            "URLs",
            "url_github_releases",
            "https://github.com/doblur/doblur/releases/latest",
        ),
        (
            "URLs",
            "url_docs_rs_tokio",
            "https://docs.rs/tokio/1.40.0/tokio/sync/struct.Mutex.html",
        ),
        (
            "URLs",
            "url_crates_io",
            "https://crates.io/crates/aho-corasick",
        ),
        (
            "URLs",
            "url_mdn_canvas",
            "https://developer.mozilla.org/en-US/docs/Web/API/CanvasRenderingContext2D",
        ),
        (
            "URLs",
            "url_rust_lang",
            "https://www.rust-lang.org/learn/get-started",
        ),
        (
            "URLs",
            "url_github_api_issues",
            "https://api.github.com/repos/rust-lang/rust/issues?state=open&per_page=30",
        ),
        (
            "URLs",
            "url_jsdelivr_cdn",
            "https://cdn.jsdelivr.net/npm/tailwindcss@3.4.1/dist/tailwind.min.css",
        ),
        (
            "URLs",
            "url_localhost_dev",
            "http://localhost:3000/dashboard/overview",
        ),
        // --- Placeholders & Docs Examples (10) ---
        (
            "Placeholders",
            "placeholder_your_api_key_here",
            "API_KEY=YOUR_API_KEY_HERE",
        ),
        (
            "Placeholders",
            "placeholder_changeme",
            "PASSWORD=changeme",
        ),
        ("Placeholders", "placeholder_example", "SECRET=example"),
        ("Placeholders", "placeholder_xxx", "TOKEN=xxx"),
        (
            "Placeholders",
            "placeholder_angle_brackets",
            "OPENAI_API_KEY=<your-openai-key>",
        ),
        (
            "Placeholders",
            "placeholder_word",
            "DB_PASSWORD=placeholder",
        ),
        ("Placeholders", "placeholder_todo", "AUTH_TOKEN=TODO"),
        ("Placeholders", "placeholder_none", "CLIENT_SECRET=none"),
        ("Placeholders", "placeholder_false", "WEBHOOK_SECRET=false"),
        ("Placeholders", "placeholder_empty_quotes", "SIGNING_KEY=\"\""),
        // --- Non-Luhn 16-digit IDs, Localhost IPs, Generic User Paths, Rust :: Paths (12) ---
        (
            "Traps",
            "non_luhn_order_id",
            "Order ID: 4111-1111-1111-1112",
        ),
        (
            "Traps",
            "non_luhn_tracking",
            "Tracking Number: 5425 2334 3010 9904",
        ),
        (
            "Traps",
            "non_luhn_invoice_ref",
            "Invoice Ref: 6011111111111118",
        ),
        (
            "Traps",
            "non_luhn_shipment_batch",
            "Shipment Batch: 4532-0151-1283-0367",
        ),
        (
            "Traps",
            "localhost_ipv4",
            "Listening on 127.0.0.1:8080",
        ),
        (
            "Traps",
            "unspecified_ipv4",
            "Binding loopback 127.0.0.1 and 0.0.0.0",
        ),
        (
            "Traps",
            "localhost_ipv6",
            "IPv6 loopback ::1 on port 5432",
        ),
        (
            "Traps",
            "generic_path_home_user",
            "cd /home/user/projects/demo",
        ),
        (
            "Traps",
            "generic_path_home_username",
            "cd /home/username/workspace/app",
        ),
        (
            "Traps",
            "generic_path_macos_runner",
            "open /Users/runner/work/repo/target",
        ),
        (
            "Traps",
            "rust_std_atomic_path",
            "std::sync::atomic::Ordering::SeqCst",
        ),
        (
            "Traps",
            "rust_dead_beef_path",
            "dead::beef::cafe",
        ),
        // --- Normal English Sentences & Log Lines (10) ---
        (
            "Prose/Logs",
            "english_pangram",
            "The quick brown fox jumps over the lazy dog in the quiet meadow.",
        ),
        (
            "Prose/Logs",
            "english_security_policy",
            "Please rotate your credentials every ninety days according to security policy.",
        ),
        (
            "Prose/Logs",
            "english_git_advice",
            "Remember to never commit production API keys or passwords to version control.",
        ),
        (
            "Prose/Logs",
            "log_worker_fps",
            "2026-04-12 10:15:02 [INFO] worker-03: processed 482 frames at 59.8 fps (avg 2.1ms)",
        ),
        (
            "Prose/Logs",
            "log_cache_miss",
            "2026-04-12 10:15:03 [WARN] cache miss rate reached 12.4% on shard-04",
        ),
        (
            "Prose/Logs",
            "log_dirty_tiles",
            "2026-04-12 10:15:04 [DEBUG] dirty tile diff: 3/240 tiles modified (1.25%)",
        ),
        (
            "Prose/Logs",
            "english_meeting_notes",
            "Meeting notes: Q3 roadmap review scheduled for Thursday at 14:00 UTC.",
        ),
        (
            "Prose/Logs",
            "log_build_succeeded",
            "Build succeeded in 14.32s with 0 warnings and 128 passing unit tests.",
        ),
        (
            "Prose/Logs",
            "log_disk_usage",
            "Disk usage on /var/log/syslog is at 42% (18.4 GB free of 44.0 GB).",
        ),
        (
            "Prose/Logs",
            "log_connection_refused",
            "Error: connection refused while dialing upstream proxy after 3 retries.",
        ),
    ];

    raw.iter()
        .map(|&(group, label, line)| NegativeCase {
            label,
            group,
            line: line.to_string(),
        })
        .collect()
}

struct BenchmarkSummary {
    total_pos: usize,
    tp: usize,
    fn_cases: Vec<(&'static str, &'static str)>,
    total_neg: usize,
    tn: usize,
    fp_cases: Vec<(&'static str, &'static str, String)>,
}

fn evaluate(
    clf: &SecretClassifier,
    positives: &[PositiveCase],
    negatives: &[NegativeCase],
    include_strict_only: bool,
) -> BenchmarkSummary {
    let mut total_pos = 0usize;
    let mut tp = 0usize;
    let mut fn_cases = Vec::new();

    for case in positives {
        if case.strict_only && !include_strict_only {
            continue;
        }
        total_pos += 1;
        let hits = clf.scan_line(&case.line);
        if hits.is_empty() {
            fn_cases.push((case.group, case.label));
        } else {
            tp += 1;
        }
    }

    let mut total_neg = 0usize;
    let mut tn = 0usize;
    let mut fp_cases = Vec::new();

    for case in negatives {
        total_neg += 1;
        let hits = clf.scan_line(&case.line);
        if hits.is_empty() {
            tn += 1;
        } else {
            let cats: Vec<String> = hits.iter().map(|h| format!("{:?}", h.category)).collect();
            fp_cases.push((case.group, case.label, cats.join(", ")));
        }
    }

    BenchmarkSummary {
        total_pos,
        tp,
        fn_cases,
        total_neg,
        tn,
        fp_cases,
    }
}

fn print_report(title: &str, s: &BenchmarkSummary) {
    let fn_count = s.fn_cases.len();
    let fp_count = s.fp_cases.len();
    let recall = if s.total_pos > 0 {
        (s.tp as f64) * 100.0 / (s.total_pos as f64)
    } else {
        100.0
    };
    let precision = if s.tp + fp_count > 0 {
        (s.tp as f64) * 100.0 / ((s.tp + fp_count) as f64)
    } else {
        100.0
    };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };

    println!("\n======================================================================");
    println!("{title}");
    println!("======================================================================");
    println!(
        "Total Cases     : {} ({} positives + {} negatives)",
        s.total_pos + s.total_neg,
        s.total_pos,
        s.total_neg
    );
    println!(
        "Positives       : TP = {:3} | FN = {:3} | Recall    = {:6.2}%",
        s.tp, fn_count, recall
    );
    println!(
        "Negatives       : TN = {:3} | FP = {:3} | Precision = {:6.2}%",
        s.tn, fp_count, precision
    );
    println!("F1 Score        : {:6.2}%", f1);

    println!("\n--- MISSED POSITIVES ({fn_count}) ---");
    if s.fn_cases.is_empty() {
        println!("  (none)");
    } else {
        for (i, (group, label)) in s.fn_cases.iter().enumerate() {
            println!("  {:2}. [{group}] {label}", i + 1);
        }
    }

    println!("\n--- FALSE POSITIVES ({fp_count}) ---");
    if s.fp_cases.is_empty() {
        println!("  (none)");
    } else {
        for (i, (group, label, cats)) in s.fp_cases.iter().enumerate() {
            println!("  {:2}. [{group}] {label} -> {cats}", i + 1);
        }
    }
    println!("======================================================================\n");
}

#[test]
fn corpus_sanity_and_luhn_fixtures_are_valid() {
    let positives = build_positive_corpus();
    let negatives = build_negative_corpus();

    assert!(
        positives.len() >= 120,
        "expected >= 120 positive cases, got {}",
        positives.len()
    );
    assert!(
        negatives.len() >= 100,
        "expected >= 100 negative cases, got {}",
        negatives.len()
    );
    assert!(
        positives.len() + negatives.len() >= 220,
        "expected >= 220 total corpus cases, got {}",
        positives.len() + negatives.len()
    );

    // Verify our credit-card fixtures genuinely pass/fail Luhn so benchmark labels are exact.
    for valid in [
        "4532-0151-1283-0366",
        "5425 2334 3010 9903",
        "3782 822463 10005",
        "6011111111111117",
        "4111 - 1111 - 1111 - 1111",
    ] {
        assert!(
            is_valid_credit_card(valid),
            "positive CC fixture should pass Luhn: {valid}"
        );
    }
    for invalid in [
        "4111-1111-1111-1112",
        "5425 2334 3010 9904",
        "6011111111111118",
        "4532-0151-1283-0367",
    ] {
        assert!(
            !is_valid_credit_card(invalid),
            "negative CC trap should fail Luhn: {invalid}"
        );
    }
}

#[test]
fn corpus_benchmark_report() {
    let positives = build_positive_corpus();
    let negatives = build_negative_corpus();

    // 1. Strict Benchmark Mode (`detect_user_paths`, `detect_crypto_wallets`, `detect_ips` = true)
    let strict_cfg = SecretRuleConfig {
        detect_user_paths: true,
        detect_crypto_wallets: true,
        detect_ips: true,
        ..SecretRuleConfig::default()
    };
    let strict_clf = SecretClassifier::new(strict_cfg).unwrap();
    let strict_summary = evaluate(&strict_clf, &positives, &negatives, true);
    print_report(
        "DOBLUR-DETECT BASELINE BENCHMARK — STRICT MODE (ips + user_paths + crypto_wallets)",
        &strict_summary,
    );

    // 2. Default Mode (`SecretRuleConfig::default()`)
    let default_clf = SecretClassifier::new(SecretRuleConfig::default()).unwrap();
    let default_summary = evaluate(&default_clf, &positives, &negatives, false);
    print_report(
        "DOBLUR-DETECT BASELINE BENCHMARK — DEFAULT MODE (SecretRuleConfig::default())",
        &default_summary,
    );
}
