# doblur

**100% local, zero-token, zero-telemetry, 60 FPS zero-flash real-time screen-sharing redaction and Virtual Camera in Rust.**

Stop leaking `.env` files, OpenAI/Anthropic/AWS/GitHub/Stripe API keys, JWTs, HTTP `Cookie:` headers, database URLs, private keys, OS user paths, crypto wallets/seed phrases, emails, credit cards, password managers, and OS notifications during live calls (Zoom, Google Meet, Discord, Teams, OBS) or while running AI computer-use agents.

Dual-licensed under **MIT OR Apache-2.0**.

---

## Highlights

- **Locked 60 FPS @ 1080p + Native Linux V4L2 `YUYV`:** Persistent native Linux Wayland streaming (`ext-image-copy-capture-v1` / `zwlr-screencopy-v1` with reused `wl_shm` `memfd` buffers, `< 0.5 ms` wait), X11/macOS/Windows streaming (`xcap`), native Linux **`YUYV` 4:2:2** virtual camera output (33% lower bandwidth than RGB24; verified in Chrome, Discord, Meet, Zoom, OBS, and `ffmpeg`), and zero-allocation `FramePool` recycling (~308 MB RAM at 60 FPS).
- **Dark-Mode + Syntax-Highlight OCR Accuracy (100% Visual Recall):** Automatic per-tile HSV-Value dark-mode contrast inversion + 2×2 overlapping tile stitching turns dark terminals (`VS Code Dark+`, `Dracula`, `Alacritty`) and 10pt code into crisp black-on-white text for OCR — with IDE sidebar/line-number immunity for multi-line PEM private keys and wrapped 164-char keys.
- **40+ Modern Providers & Zero False Positives:** Detects OpenAI, Anthropic, AWS, GCP, Azure, GitHub, GitLab, Stripe (`sk_live_`/`whsec_`), Slack & Discord webhooks/bots, Telegram, Groq, Perplexity, xAI, Replicate, Supabase, Vercel, DigitalOcean, Databricks, npm, PyPI, Docker, crates.io, Postman, Linear, Resend, Square, Shopify, Mailgun, JWTs, DB URLs (including JetBrainsMono `://` ligatures), PEM bodies, CLI flags (`curl -u`, `docker login -p`), HTTP cookies, emails, Luhn cards, international phones, IPs, user paths, and crypto wallets/seed phrases.
- **True Zero-Flash Scene-Epoch Pipeline + Fail-Closed Shield:** Frames wait in a bounded ring buffer (~120–140 ms). Scene-epoch isolation prevents scroll/static frames from ever borrowing empty boxes across Alt+Tab cuts; timeouts, errors, or panics emit a solid Privacy Shield instead of raw pixels.
- **Sub-Millisecond Vertical Scroll-Tracking (`< 0.3 ms`):** 4-bucket row-fingerprint tracking glides active `[REDACTED]` bars smoothly with scrolling text while keeping stationary split panes pinned.
- **Native Wayland & Cross-Platform Sensitive-App Blackout + Safe-Apps Allowlist (`--allow-app`):** Native `niri` Wayland IPC + universal Wayland fail-closed fallback blacks out password managers, Incognito tabs, and unapproved apps in `< 1 ms`.
- **Click-to-Mask Pinned Zones + Auto-Arm Watchdog (`doblur watch`) + Native System Tray:** Draw permanent masks in the Live Preview window, auto-arm `/dev/video10` when OBS/Zoom/Discord/Meet launches, and monitor Green/Amber/Red status in the pure-Rust D-Bus tray icon.
- **Optional GPU-Accelerated Local OCR (`--features gpu-cuda` / `gpu-coreml` / `gpu-directml`):** Runs the exact same SHA-256-verified ONNX OCR models with TF32 Tensor Cores & cross-tile batched recognition (**2.88× faster** on NVIDIA RTX 3050: `305 ms` full-screen / `143 ms` dirty band) with automatic CPU `ocrs` fallback.

---

## Core Security Architecture

```text
  Monitor Capture (Linux Wayland ext-image-copy/wlr-screencopy · X11 · macOS · Windows)
         │  [Shared Zero-Allocation FramePool — Zeroized on Release]
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  Zero-Flash Ring Buffer (~120–140 ms delay, 30–60 FPS)                  │
  │  Abrupt scene cuts (>75% dirty) & frame 0 strictly wait for OCR scan.   │
  │                                                                         │
  │   1. Instant Panic Hotkey Check (< 1 ms)      [Ctrl/Cmd+Shift+P]       │
  │   2. Sensitive App + Allowlist Blackout       [< 1 ms window check]    │
  │   3. Static Notification Corner + Pin Zones   [< 0.1 ms]               │
  │   4. 64×64 Dirty-Tile Diff + Scroll Tracker   [< 0.3 ms 4-bucket SAD]  │
  │   5. Local Neural OCR (`ocrs` CPU or `ort` GPU)[Zeroized RAM strings]  │
  │   6. Layer 1 Secret/PII/Path/Crypto/Luhn      [Keeps ENV_KEY= name]    │
  │   7. Optional Layer 3 ONNX Vision PII (`ort`) [--features onnx-pii]    │
  │   8. Sticky-TTL + Padding (+10px/+6px) Merge  [Zero edge leaks]        │
  │   9. Irreversible Solid Pill Renderer         [Default; anti-Depix]    │
  │                                                                         │
  │  Fail-Closed Guard: timeout, error, or panic NEVER leaks raw pixels —   │
  │  emits solid Privacy Shield or last verified safe frame.                │
  └─────────────────────────────────────────────────────────────────────────┘
         │
         ├──► Live Preview Window (`eframe`/`egui` + interactive Pin Mask)
         ├──► Virtual Camera (`virtualcam`: v4l2loopback / Media Foundation / OBS)
         └──► Local Redacted Frame Stream Hook (OBS plugins / AI desktop agents)
```

---

## Threat Model & Non-Negotiable Guarantees

| Threat | `doblur` Defense |
|---|---|
| **3–6 frame "flash leak" on live monitor overlays** | **Zero-Flash Buffered Pipeline**: frames are held in a bounded ring buffer (~120–140 ms); frame 0 and abrupt scene cuts never emit until OCR verification completes. |
| **OCR lag while scrolling in VS Code / terminal** | **Sub-ms Scroll-Tracking**: 4-bucket 1D row fingerprints translate active OCR boxes pixel-for-pixel at 60 FPS between OCR keyframes. |
| **OCR slow-down, crash, or panic** | **Fail-Closed Guarantee**: exceeding the deadline, erroring, or panicking (`catch_unwind`) NEVER leaks raw pixels — emits a solid `"DOBLUR PRIVACY SHIELD ACTIVE"` frame. |
| **Depix / AI de-blurring attacks on terminal fonts** | **Irreversible Solid Masking by Default**: dark rounded pill with optional `[REDACTED]` tag. `blur` and `pixelate` are strictly opt-in with explicit security warnings. |
| **Cloud leaks / telemetry / disk artifacts** | **Zero Network, Zero Disk, Zeroize RAM**: zero live network calls, ONNX Runtime telemetry disabled, zero raw frames or OCR strings in logs/disk, full `zeroize` RAM wiping. |
| **Password managers, Incognito tabs, or stray popups** | **Instant `< 1 ms` Blocklist + Safe-Apps Allowlist**: always blacks out `1Password`, `Bitwarden`, `KeePassXC`, `Keychain`, `Incognito`, etc., plus optional `--allow-app` whitelist mode. |
| **Sudden on-screen emergency** | **Instant Panic Hotkey (`Ctrl+Shift+P` / `Cmd+Shift+P`)** + clickable System Tray icon. |
| **OCR typos (`0`/`O`, `l`/`1`)** | **Prefix-to-End Redaction**: secret prefixes (`sk-proj-`, `AKIA`, `ghp_`, `eyJ`, `Cookie:`, `KEY=`) mask to the end of the token/line. |

---

## Quick Start

### 1. Build from Source

```bash
# Default build (CLI + zero-setup Live Preview Window + System Tray + CPU neural OCR)
cargo build --release

# With Virtual Camera output (Linux v4l2loopback / Windows Media Foundation & OBS)
cargo build --release --features virtualcam

# With GPU-accelerated local OCR (pick your platform's accelerator)
cargo build --release --features "virtualcam,gpu-cuda"      # NVIDIA CUDA (Linux/Windows)
cargo build --release --features "virtualcam,gpu-coreml"    # Apple Silicon CoreML (macOS)
cargo build --release --features "virtualcam,gpu-directml"  # Windows DirectML (DX12)
```

> **Performance note:** Always build with `--release` — debug builds of `rten` neural OCR are 50–100× slower.

### 2. Download & Verify Local OCR Models (One-Time, SHA-256 Pinned)

`doblur` **never** downloads anything silently during a live session. Fetch the ~12 MB local ONNX OCR models once:

```bash
doblur models download
doblur models verify
```

### 3. Check Your System (`doblur doctor`)

```bash
doblur doctor
```

### 4. Start Protecting Your Screen

```bash
# Zero-setup Live Preview Window (share this window in Zoom / Meet / Discord!)
doblur start --profile dev --output preview

# 60 FPS Streamer Mode to Virtual Camera + Preview (OBS / Twitch / YouTube)
doblur start --profile streamer --output both --vcam-device /dev/video10

# Safe-Apps Allowlist Mode (ONLY VS Code, Alacritty, and Firefox visible; everything else blacked out)
doblur start --profile streamer --allow-app code,alacritty,firefox --output both --vcam-device /dev/video10

# Auto-Arm Watchdog + System Tray (sleeps at low RAM until OBS/Zoom/Discord/Meet launches)
doblur watch --profile streamer --vcam-device /dev/video10
```

### 5. Offline Verification Without a Display (`doblur test-image`)

```bash
doblur test-image screenshot.png redacted.png --profile dev
```

### 6. Customize Configuration

```bash
doblur config init
```

Edits `~/.config/doblur/config.toml` (Linux), `~/Library/Application Support/io.doblur.doblur/config.toml` (macOS), or `%APPDATA%\doblur\doblur\config\config.toml` (Windows) — configure profiles, `allowed_apps`, `pinned_regions`, `custom_blocklist`, `custom_regexes`, `auto_arm.trigger_apps`, `ocr_threads`, and `ocr_min_interval_ms`.

---

## OS Setup Guides

### Linux (Arch / Ubuntu / Fedora — Wayland & X11)

1. **System dependencies (for building from source):**
   - **Arch Linux:** `sudo pacman -S libxcb pipewire clang gtk3`
   - **Ubuntu / Debian:** `sudo apt install libxcb1-dev libxcb-randr0-dev libxcb-shm0-dev libxcb-xfixes0-dev libpipewire-0.3-dev libclang-dev pkg-config libxdo-dev libgtk-3-dev`
2. **Virtual Camera (`v4l2loopback`):**
   - **Arch Linux:** `sudo pacman -S linux-headers dkms v4l2loopback-dkms`
   - **Ubuntu / Debian:** `sudo apt install v4l2loopback-dkms`
   - Load the kernel module:
     ```bash
     sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="doblur Virtual Camera" exclusive_caps=1
     ```
   - Run `doblur start --profile streamer --output vcam --vcam-device /dev/video10`.
3. **Wayland Notes:**
   - Compositors supporting `ext-image-copy-capture-v1` or `zwlr-screencopy-manager-v1` (Niri, Hyprland, Sway, COSMIC, River, Labwc) automatically get **60 FPS zero-prompt native Wayland streaming**.
   - The native System Tray uses pure-Rust D-Bus `StatusNotifierItem` (works on Waybar, KDE, GNOME AppIndicator with zero GTK/libappindicator dependencies).

### macOS

1. Grant **Screen Recording** permission in **System Settings → Privacy & Security → Screen & System Audio Recording** to your terminal or `doblur` app.
2. For Virtual Camera output, install **OBS Studio** (Virtual Camera) or share the zero-setup **Live Preview Window** (`--output preview`).
3. Global panic hotkey defaults to `Cmd+Shift+P`.

### Windows

1. Works out of the box on Windows 10/11 via `xcap` persistent streaming.
2. Build with `--features virtualcam` to stream directly to **Windows 11 Media Foundation Virtual Camera** or **OBS Virtual Camera**.
3. Global panic hotkey defaults to `Ctrl+Shift+P`.

---

## Measured Benchmarks (Arch Linux Wayland · 1920×1080 · `--release`)

### Accuracy & Security Suites (Reproducible in Repo)

| Benchmark Suite | Scope | Result | Command |
|---|---|---|---|
| **Secret & PII Text Corpus** | **242 cases** (132 secrets across 40+ providers + 15 OCR-mutated keys + 110 hard code/placeholder traps) | **100.0% Recall · 100.0% Precision · 100.0% F1** (0 FN, 0 FP) | `cargo test -p doblur-detect --test corpus_benchmark -- --nocapture` |
| **12-Theme Visual Real-OCR Suite (`1920×1080`, CPU `ocrs`)** | **85 visual secrets + 61 safe lines** across VS Code Dark+, Dracula, Alacritty Black, Light, 10pt/18pt, Split-Pane, Multi-line PEM/JWT/Seed, Chat Popup, JPEG Stream Artifacts, Clean Code | **100.0% Visual Recall (85/85)** · **0/61 Safe FP** · `860 ms` avg | `python3 scripts/visual_benchmark.py --profile dev` |
| **12-Theme Visual Real-OCR Suite (`1920×1080`, RTX 3050 CUDA)** | Same 12 realistic `1920×1080` scenarios (`--features "virtualcam,gpu-cuda"`) | **98.8% Visual Recall (84/85)** · **0/61 Safe FP** · **`305 ms` warm full / `143 ms` dirty band (2.88× faster)** | `python3 scripts/visual_benchmark.py --profile dev` |
| **Adversarial Pipeline Stress Soak** | **2,500 frames** (5 × 500 random pastes, split-pane scroll, quick Alt+Tab, timeouts, errors, panics) | **0 leaked pixels** · `24/24` `FramePool` recycled | `cargo test -p doblur-core --test stress_soak -- --nocapture` |

### Live Streaming & Virtual Camera Performance

| Workload | Output FPS | Capture Wait | Resident RAM (`VmRSS`) | Notes |
|---|---|---|---|---|
| **60 FPS Streamer VCam (`/dev/video10`, `YUYV`) + Local OCR** | **60.0 FPS** | **0.3–0.4 ms** | **~308 MB** | Native Linux `YUYV` 4:2:2 (4.15 MB/frame, `ffmpeg` capture in `88.9 ms`) |
| **60 FPS Live Preview + VCam simultaneously** | **59.7 FPS** | **1.4 ms** | **~340 MB** | Full 1080p VCam + live `egui` preview |
| **Dirty-tile static reuse (`1280×720`)** | — | — | — | **~1.7 ms** (`doblur doctor` benchmark) |
| **Window blackout (`niri` IPC) / Allowlist / Scroll / Panic** | — | — | — | **`< 1 ms`** per frame |

---

## Workspace Layout

```text
doblur/
├── Cargo.toml                  # Workspace definition, shared deps & strict lints
├── config/default.toml         # Default config + dev/streamer/strict/ai-agent profiles
├── scripts/visual_benchmark.py # 12-theme 1920×1080 PangoCairo real-OCR visual benchmark
├── crates/
│   ├── doblur-core/            # Zeroize Frame/FramePool, scene-epoch ring buffer, tile diff, scroll tracker, allowlist, soak tests
│   ├── doblur-detect/          # Layer 1 40+ provider rules/entropy/Luhn, Layer 2 dark-mode tiled ocrs + ort CUDA GPU OCR, 242-case corpus
│   ├── doblur-platform/        # Native Wayland 60 FPS stream, niri IPC + xcap window inspector, native Linux V4L2 YUYV + Windows virtualcam
│   └── doblur-app/             # CLI (`start`/`watch`/`doctor`/`models`/`test-image`), config, egui preview, SNI tray, hotkey
└── .github/workflows/          # Cross-platform CI & release binaries + SHA-256 checksums
```

---

## License

Licensed under either of:
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
