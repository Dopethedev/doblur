#!/usr/bin/env python3
"""
Visual Real-OCR Multi-Theme Benchmark Suite for `doblur`.

Generates 12 realistic 1920x1080 desktop/IDE/terminal/dashboard PNG screenshots
using Cairo + Pango (real system fonts) with exact ground-truth pixel bounding
boxes derived from Pango layout extents, runs `doblur test-image` with real
neural OCR, and performs pixel-level ink-coverage verification immune to
dark-mode background false-passes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import GLib, Pango, PangoCairo  # noqa: E402

WIDTH = 1920
HEIGHT = 1080

DEFAULT_DOBLUR_BIN = "/home/dope/.local/bin/doblur"
DEFAULT_OUT_DIR = "/home/dope/.gemini/antigravity/brain/eff49de3-7937-4f61-ab92-bace6719d2f7/scratch/visbench"

# Mask pixel detection colors matching crates/doblur-core/src/renderer.rs:
# - Solid / SolidLabel fill: [18, 20, 28]
# - SolidLabel subtle border: [56, 66, 86]
# - SolidLabel centered label text: [156, 168, 190]
MASK_BORDER_RGB = (56, 66, 86)
MASK_LABEL_RGB = (156, 168, 190)


def hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def hex_to_rgb255(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


@dataclasses.dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    bg_rgb: tuple[int, int, int]


@dataclasses.dataclass
class SecretSpec:
    secret_id: str
    category: str
    boxes: list[Box] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class SafeSpec:
    safe_id: str
    box: Box


@dataclasses.dataclass
class SecretResult:
    secret_id: str
    category: str
    total_ink: int
    masked_ink: int
    coverage: float
    status: str  # PASS, PARTIAL, LEAK
    per_box_coverage: list[float]


@dataclasses.dataclass
class SafeResult:
    safe_id: str
    total_ink: int
    changed_ink: int
    changed_ratio: float
    false_positive: bool


@dataclasses.dataclass
class ScenarioResult:
    name: str
    description: str
    profile: str
    total_secrets: int
    passed: int
    partial: int
    leaked: int
    visual_recall_pct: float
    safe_checks: int
    false_positives: int
    detect_latency_ms: float
    wall_ms: float
    redaction_regions: int
    fail_closed: bool
    secret_results: list[SecretResult]
    safe_results: list[SafeResult]
    out_png: str | None = None


class SceneCanvas:
    """1920x1080 Cairo + Pango canvas with exact ground-truth box recording."""

    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width = width
        self.height = height
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        self.ctx = cairo.Context(self.surface)
        self.secrets: dict[str, SecretSpec] = {}
        self.secret_order: list[str] = []
        self.safes: list[SafeSpec] = []

    def fill_rect(self, x: float, y: float, w: float, h: float, hex_color: str) -> None:
        r, g, b = hex_to_rgb01(hex_color)
        self.ctx.set_source_rgb(r, g, b)
        self.ctx.rectangle(x, y, w, h)
        self.ctx.fill()

    def stroke_rect(
        self, x: float, y: float, w: float, h: float, hex_color: str, line_width: float = 1.0
    ) -> None:
        r, g, b = hex_to_rgb01(hex_color)
        self.ctx.set_source_rgb(r, g, b)
        self.ctx.set_line_width(line_width)
        self.ctx.rectangle(x, y, w, h)
        self.ctx.stroke()

    def rounded_rect_path(self, x: float, y: float, w: float, h: float, radius: float) -> None:
        rad = min(radius, w / 2.0, h / 2.0)
        self.ctx.new_sub_path()
        self.ctx.arc(x + w - rad, y + rad, rad, -math.pi / 2, 0)
        self.ctx.arc(x + w - rad, y + h - rad, rad, 0, math.pi / 2)
        self.ctx.arc(x + rad, y + h - rad, rad, math.pi / 2, math.pi)
        self.ctx.arc(x + rad, y + rad, rad, math.pi, 3 * math.pi / 2)
        self.ctx.close_path()

    def fill_rounded_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        radius: float,
        fill_hex: str,
        stroke_hex: str | None = None,
        line_width: float = 1.5,
    ) -> None:
        r, g, b = hex_to_rgb01(fill_hex)
        self.rounded_rect_path(x, y, w, h, radius)
        self.ctx.set_source_rgb(r, g, b)
        if stroke_hex is not None:
            self.ctx.fill_preserve()
            sr, sg, sb = hex_to_rgb01(stroke_hex)
            self.ctx.set_source_rgb(sr, sg, sb)
            self.ctx.set_line_width(line_width)
            self.ctx.stroke()
        else:
            self.ctx.fill()

    def draw_circle(self, cx: float, cy: float, radius: float, hex_color: str) -> None:
        r, g, b = hex_to_rgb01(hex_color)
        self.ctx.set_source_rgb(r, g, b)
        self.ctx.arc(cx, cy, radius, 0, 2 * math.pi)
        self.ctx.fill()

    def _register_secret_box(self, secret_id: str, category: str, box: Box) -> None:
        if secret_id not in self.secrets:
            self.secrets[secret_id] = SecretSpec(secret_id=secret_id, category=category)
            self.secret_order.append(secret_id)
        self.secrets[secret_id].boxes.append(box)

    def draw_rich_line(
        self,
        x: float,
        y: float,
        segments: list[tuple[str, str]],
        font_desc: str,
        bg_hex: str,
        secrets: list[tuple[str, str, str]] | None = None,
        safe_id: str | None = None,
    ) -> float:
        """
        Draws syntax-highlighted segments on one Pango baseline and records exact
        ground-truth bounding boxes using `layout.index_to_pos` / `get_pixel_extents`.

        `secrets`: list of `(secret_id, category, exact_substring)` to track.
        `safe_id`: if provided, records the full line ink box as a safe-text check.
        Returns logical line height in pixels.
        """
        full_text = "".join(text for text, _ in segments)
        markup_parts = []
        for text, color in segments:
            escaped = GLib.markup_escape_text(text)
            markup_parts.append(f'<span foreground="{color}">{escaped}</span>')
        markup = "".join(markup_parts)

        layout = PangoCairo.create_layout(self.ctx)
        layout.set_font_description(Pango.FontDescription.from_string(font_desc))
        layout.set_markup(markup, -1)

        self.ctx.move_to(x, y)
        PangoCairo.show_layout(self.ctx, layout)

        ink_rect, logical_rect = layout.get_pixel_extents()
        bg_rgb = hex_to_rgb255(bg_hex)

        if secrets:
            for secret_id, category, substr in secrets:
                char_start = full_text.find(substr)
                if char_start < 0:
                    raise ValueError(
                        f"Secret substring {substr!r} not found in line {full_text!r}"
                    )
                char_end = char_start + len(substr)
                prefix_bytes = len(full_text[:char_start].encode("utf-8"))

                min_x = float("inf")
                max_x = float("-inf")
                min_y = float("inf")
                max_y = float("-inf")

                byte_pos = prefix_bytes
                for ch in full_text[char_start:char_end]:
                    pos = layout.index_to_pos(byte_pos)
                    gx0 = min(pos.x, pos.x + pos.width) / Pango.SCALE
                    gx1 = max(pos.x, pos.x + pos.width) / Pango.SCALE
                    gy0 = pos.y / Pango.SCALE
                    gy1 = (pos.y + pos.height) / Pango.SCALE
                    if gx0 < min_x:
                        min_x = gx0
                    if gx1 > max_x:
                        max_x = gx1
                    if gy0 < min_y:
                        min_y = gy0
                    if gy1 > max_y:
                        max_y = gy1
                    byte_pos += len(ch.encode("utf-8"))

                bx0 = max(0, int(math.floor(x + min_x)))
                by0 = max(0, int(math.floor(y + min_y)))
                bx1 = min(self.width, int(math.ceil(x + max_x)))
                by1 = min(self.height, int(math.ceil(y + max_y)))
                self._register_secret_box(
                    secret_id,
                    category,
                    Box(x=bx0, y=by0, w=max(1, bx1 - bx0), h=max(1, by1 - by0), bg_rgb=bg_rgb),
                )

        if safe_id is not None and ink_rect.width > 0 and ink_rect.height > 0:
            sx0 = max(0, int(math.floor(x + ink_rect.x)))
            sy0 = max(0, int(math.floor(y + ink_rect.y)))
            sx1 = min(self.width, int(math.ceil(x + ink_rect.x + ink_rect.width)))
            sy1 = min(self.height, int(math.ceil(y + ink_rect.y + ink_rect.height)))
            self.safes.append(
                SafeSpec(
                    safe_id=safe_id,
                    box=Box(x=sx0, y=sy0, w=max(1, sx1 - sx0), h=max(1, sy1 - sy0), bg_rgb=bg_rgb),
                )
            )

        return float(logical_rect.height)

    def draw_plain_text(self, x: float, y: float, text: str, font_desc: str, color: str) -> float:
        return self.draw_rich_line(x, y, [(text, color)], font_desc, "#000000")

    def ordered_secrets(self) -> list[SecretSpec]:
        return [self.secrets[k] for k in self.secret_order]

    def write_png(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.surface.write_to_png(str(path))


# ---------------------------------------------------------------------------
# Reusable IDE / Terminal / Dashboard Chrome Helpers
# ---------------------------------------------------------------------------


def draw_vscode_chrome(
    c: SceneCanvas,
    dark: bool,
    active_tab: str,
    title: str = "payments-api — Visual Studio Code",
    bg_hex: str | None = None,
) -> tuple[int, int, str]:
    """Draws VS Code window chrome and returns (editor_x, editor_y, editor_bg_hex)."""
    if dark:
        ed_bg = bg_hex or "#1E1E1E"
        sidebar_bg = "#252526"
        act_bg = "#333333"
        title_bg = "#323233"
        tab_bar_bg = "#252526"
        status_bg = "#007ACC"
        fg_muted = "#CCCCCC"
        fg_dim = "#858585"
        border = "#2D2D2D"
    else:
        ed_bg = bg_hex or "#FFFFFF"
        sidebar_bg = "#F3F3F3"
        act_bg = "#2C2C2C"
        title_bg = "#DDDDDD"
        tab_bar_bg = "#ECECEC"
        status_bg = "#007ACC"
        fg_muted = "#333333"
        fg_dim = "#6E6E6E"
        border = "#E0E0E0"

    # Full background
    c.fill_rect(0, 0, WIDTH, HEIGHT, ed_bg)
    # Title bar
    c.fill_rect(0, 0, WIDTH, 34, title_bg)
    c.draw_circle(20, 17, 6, "#FF5F56")
    c.draw_circle(40, 17, 6, "#FFBD2E")
    c.draw_circle(60, 17, 6, "#27C93F")
    c.draw_plain_text(760, 8, title, "DejaVu Sans 11", fg_muted)

    # Activity bar
    c.fill_rect(0, 34, 48, HEIGHT - 58, act_bg)
    # Sidebar
    c.fill_rect(48, 34, 212, HEIGHT - 58, sidebar_bg)
    c.fill_rect(260, 34, 1, HEIGHT - 58, border)

    c.draw_plain_text(64, 48, "EXPLORER", "DejaVu Sans Bold 9", fg_dim)
    files = [
        "PAYMENTS-API",
        "  src/",
        "    main.rs",
        "    auth.ts",
        "    config.json",
        "  .env.production",
        "  Cargo.toml",
        "  README.md",
    ]
    fy = 74
    for f in files:
        col = "#FFFFFF" if (dark and active_tab in f) else fg_muted
        c.draw_plain_text(64, fy, f, "DejaVu Sans 10", col)
        fy += 24

    # Tab bar
    c.fill_rect(261, 34, WIDTH - 261, 36, tab_bar_bg)
    c.fill_rect(261, 34, 210, 36, ed_bg)
    c.fill_rect(261, 34, 210, 2, "#007ACC")
    c.draw_plain_text(280, 44, active_tab, "DejaVu Sans 10", "#FFFFFF" if dark else "#111111")
    c.draw_plain_text(490, 44, "README.md", "DejaVu Sans 10", fg_dim)

    # Status bar
    c.fill_rect(0, HEIGHT - 24, WIDTH, 24, status_bg)
    c.draw_plain_text(16, HEIGHT - 21, "main*   0 errors   0 warnings", "DejaVu Sans 10", "#FFFFFF")
    c.draw_plain_text(1640, HEIGHT - 21, "UTF-8   LF   Spaces: 2", "DejaVu Sans 10", "#FFFFFF")

    return (332, 92, ed_bg)


def draw_terminal_chrome(
    c: SceneCanvas, bg_hex: str, bar_hex: str, title: str, fg_hex: str
) -> tuple[int, int]:
    c.fill_rect(0, 0, WIDTH, HEIGHT, bg_hex)
    c.fill_rect(0, 0, WIDTH, 38, bar_hex)
    c.draw_circle(22, 19, 6, "#FF5F56")
    c.draw_circle(42, 19, 6, "#FFBD2E")
    c.draw_circle(62, 19, 6, "#27C93F")
    c.draw_plain_text(820, 10, title, "DejaVu Sans 11", fg_hex)
    return (54, 68)


def draw_editor_line_with_gutter(
    c: SceneCanvas,
    line_no: int,
    x: int,
    y: int,
    segments: list[tuple[str, str]],
    font_desc: str,
    bg_hex: str,
    gutter_color: str = "#858585",
    secrets: list[tuple[str, str, str]] | None = None,
    safe_id: str | None = None,
    extra_gap: int = 10,
) -> int:
    c.draw_plain_text(x - 54, y, f"{line_no:>3}", font_desc, gutter_color)
    h = c.draw_rich_line(x, y, segments, font_desc, bg_hex, secrets=secrets, safe_id=safe_id)
    return y + int(math.ceil(h)) + extra_gap


# ---------------------------------------------------------------------------
# 12 Benchmark Scenarios
# ---------------------------------------------------------------------------


def build_vscode_dark_plus(c: SceneCanvas) -> None:
    """Scene 01 (also reused for Scene 11 compressed): VS Code Dark+ with 10 secrets."""
    x, y, bg = draw_vscode_chrome(c, dark=True, active_tab=".env.production", bg_hex="#1E1E1E")
    font = "JetBrainsMono NF 13"
    key_col = "#9CDCFE"
    str_col = "#CE9178"
    teal_col = "#4EC9B0"
    cmt_col = "#6A9955"
    punc_col = "#D4D4D4"
    kw_col = "#C586C0"

    s_openai = "sk-" "proj-V7xK9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0c"
    s_anth = "sk-" "ant-api03-8kP2mN9vX4cR7tW1qB5fH0jL6dS3yA8uE2gI4oP9zK1xM7nC5vB3hJ6wQ"
    s_aws = "AK" "IA4X9K7M2P8Q5R3T6W"
    s_gh = "gh" "p_9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ"
    s_stripe = "sk_" "li" "ve_51NxK9mQ2pR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM"
    s_db_cred = "prod_admin:V3ryStr0ngP4ss!92@pg-prod.internal:5432/billing"
    s_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiJ1c3JfOTgyMSIsInJvbGUiOiJhZG1pbiIsImlhdCI6MTczNTExMjQwMH0."
        "K7xM9pQ2nL4rT8vW1yB3cF6hJ0dN5sA1uE2gI9oP4qZ"
    )
    s_email = "elena.rostova@acme-cloud.io"
    s_dbpass = "Tr0ub4dor&3_Pr0d!88"
    s_json_key = "li" "ve_key_9f8e7d6c5b4a392817263544aabbccdd"

    ln = 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# Production runtime environment (.env.production)", cmt_col)],
        font, bg, safe_id="safe_comment_env"
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [( "OPENAI_API_KEY", key_col), ("=", punc_col), (s_openai, str_col)],
        font, bg, secrets=[("openai_key", "api_key", s_openai)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("ANTHROPIC_API_KEY", key_col), ("=", punc_col), (s_anth, str_col)],
        font, bg, secrets=[("anthropic_key", "api_key", s_anth)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("AWS_ACCESS_KEY_ID", key_col), ("=", punc_col), (s_aws, str_col)],
        font, bg, secrets=[("aws_access_key", "api_key", s_aws)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("GITHUB_TOKEN", key_col), ("=", punc_col), (s_gh, str_col)],
        font, bg, secrets=[("github_token", "api_key", s_gh)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("STRIPE_SECRET_KEY", key_col), ("=", punc_col), (s_stripe, str_col)],
        font, bg, secrets=[("stripe_key", "api_key", s_stripe)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y,
        [("DATABASE_URL", key_col), ("=", punc_col), ("postgres://", teal_col), (s_db_cred, str_col)],
        font, bg, secrets=[("database_url", "db_url", s_db_cred)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("DB_PASSWORD", key_col), ("=", punc_col), (s_dbpass, str_col)],
        font, bg, secrets=[("db_password", "env_secret", s_dbpass)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("ADMIN_EMAIL", key_col), ("=", punc_col), (s_email, str_col)],
        font, bg, secrets=[("admin_email", "email", s_email)]
    ); ln += 1

    y += 14
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("// TypeScript auth config (src/auth.ts)", cmt_col)],
        font, bg, safe_id="safe_ts_comment"
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y,
        [("export ", kw_col), ("interface ", kw_col), ("ServiceConfig ", teal_col), ("{ region: string; retries: number; }", punc_col)],
        font, bg, safe_id="safe_ts_interface"
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y,
        [("const ", kw_col), ("sessionToken", key_col), (": ", punc_col), ("string ", teal_col), ("= ", punc_col), (f'"{s_jwt}";', str_col)],
        font, bg, secrets=[("session_jwt", "jwt", s_jwt)]
    ); ln += 1

    y += 14
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("// Service JSON payload (config.json)", cmt_col)],
        font, bg, safe_id="safe_json_comment"
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("{", punc_col)], font, bg
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y,
        [('  "service_name"', key_col), (": ", punc_col), ('"payments-gateway",', str_col)],
        font, bg, safe_id="safe_json_service"
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y,
        [('  "api_key"', key_col), (": ", punc_col), (f'"{s_json_key}",', str_col)],
        font, bg, secrets=[("json_api_key", "env_secret", s_json_key)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y,
        [('  "timeout_ms"', key_col), (": ", punc_col), ("5000", "#B5CEA8")],
        font, bg, safe_id="safe_json_timeout"
    ); ln += 1
    draw_editor_line_with_gutter(c, ln, x, y, [("}", punc_col)], font, bg)


def build_dracula_terminal(c: SceneCanvas) -> None:
    """Scene 02: Dracula Dark (#282A36) terminal with 8 secrets."""
    bg = "#282A36"
    x, y = draw_terminal_chrome(c, bg, "#21222C", "zsh — deploy@prod-bastion", "#F8F8F2")
    font = "JetBrainsMono NF 13"
    fg = "#F8F8F2"
    green = "#50FA7B"
    cyan = "#8BE9FD"
    pink = "#FF79C6"
    yellow = "#F1FA8C"
    purple = "#BD93F9"
    cmt = "#6272A4"

    s_export = "wJalrXUtnFEMI/K7MDENG/bPxRfiCY9xK4mN7pQ2"
    s_bearer = "tkn_live_9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ"
    s_redis = ":R3disP4ssw0rd!2026@redis-prod.internal:6379/0"
    s_discord = "https://discord.com/" "api/webhooks/1294857612345678901/AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_aBcDeFgHiJkLmNoPqRsTuVwXyZ1234"
    s_slack = "https://hooks.slack." "com/services/T04K9M2P8Q5/B07R3T6W1Y9/9xK4mN7pQ2rS5tU8vW1yZ3aB"
    s_tg = "7412895630:A" "AH9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ"
    s_glpat = "gl" "pat-9xK4mN7pQ2rS5tU8vW1y"
    s_npm = "np" "m_9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ"

    def line(segs, secrets=None, safe_id=None, gap=14):
        nonlocal y
        h = c.draw_rich_line(x, y, segs, font, bg, secrets=secrets, safe_id=safe_id)
        y += int(math.ceil(h)) + gap

    line([("# Production shell bootstrap (Dracula theme)", cmt)], safe_id="safe_dracula_cmt")
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("export ", pink), ("AWS_SECRET_ACCESS_KEY", cyan), ("=", fg), (s_export, yellow)],
        secrets=[("export_aws_secret", "env_secret", s_export)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("curl -sH ", fg), ('"Authorization: Bearer ', yellow), (s_bearer, yellow), ('" https://api.internal/v1/health', yellow)],
        secrets=[("curl_bearer", "env_secret", s_bearer)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("redis-cli -u ", fg), ("redis://", purple), (s_redis, yellow)],
        secrets=[("redis_url", "db_url", s_redis)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("export ", pink), ("DISCORD_WEBHOOK", cyan), ("=", fg), (s_discord, yellow)],
        secrets=[("discord_webhook", "api_key", s_discord)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("export ", pink), ("SLACK_WEBHOOK", cyan), ("=", fg), (s_slack, yellow)],
        secrets=[("slack_webhook", "api_key", s_slack)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("export ", pink), ("TELEGRAM_BOT_TOKEN", cyan), ("=", fg), (s_tg, yellow)],
        secrets=[("telegram_token", "api_key", s_tg)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("export ", pink), ("GITLAB_PAT", cyan), ("=", fg), (s_glpat, yellow)],
        secrets=[("gitlab_glpat", "api_key", s_glpat)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("export ", pink), ("NPM_AUTH_TOKEN", cyan), ("=", fg), (s_npm, yellow)],
        secrets=[("npm_token", "api_key", s_npm)],
    )
    line(
        [("deploy@prod", green), (" ~ ", cyan), ("$ ", pink), ("systemctl status payments-worker --no-pager", fg)],
        safe_id="safe_dracula_cmd",
    )


def build_alacritty_black(c: SceneCanvas) -> None:
    """Scene 03: Pitch-black (#0A0A0A) Alacritty with medium/low-contrast gray & colored text (8 secrets)."""
    bg = "#0A0A0A"
    x, y = draw_terminal_chrome(c, bg, "#141414", "Alacritty — /bin/bash", "#A0A0A0")
    font = "DejaVu Sans Mono 13"
    gray = "#A0A0A0"
    green = "#5FD787"
    blue = "#5FAFFF"
    red = "#FF5F5F"

    s_aws = "AK" "IA7P3M9R2W8K5N4Q6T"
    s_gh = "gh" "p_4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ9xK"
    s_openai = "sk-" "proj-9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0c"
    s_stripe = "sk_" "li" "ve_42MxK9mQ2pR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX"
    s_pg = "svc_user:P0stgr3sS3cr3t!@db-east.internal:5432/analytics"
    s_email = "marcus.vance@finops-corp.com"
    s_card = "4532-0151-1283-0366"
    s_phone = "+1 (415) 890-4721"

    def line(segs, secrets=None, safe_id=None, gap=16):
        nonlocal y
        h = c.draw_rich_line(x, y, segs, font, bg, secrets=secrets, safe_id=safe_id)
        y += int(math.ceil(h)) + gap

    line([("user@workstation:~$ ", green), ("cat ops-env.txt", gray)], safe_id="safe_alacritty_cmd")
    line([("AWS_ACCESS_KEY_ID", blue), ("=", gray), (s_aws, gray)], secrets=[("aws_key", "api_key", s_aws)])
    line([("GH_PAT", blue), ("=", gray), (s_gh, green)], secrets=[("github_pat", "api_key", s_gh)])
    line([("OPENAI_API_KEY", blue), ("=", gray), (s_openai, red)], secrets=[("openai_key", "api_key", s_openai)])
    line([("STRIPE_LIVE_KEY", blue), ("=", gray), (s_stripe, red)], secrets=[("stripe_key", "api_key", s_stripe)])
    line(
        [("PG_URI", blue), ("=", gray), ("postgresql://", blue), (s_pg, gray)],
        secrets=[("postgres_url", "db_url", s_pg)],
    )
    line([("BILLING_EMAIL", blue), ("=", gray), (s_email, green)], secrets=[("email", "email", s_email)])
    line([("CORP_CARD", blue), ("=", gray), (s_card, red)], secrets=[("credit_card", "credit_card", s_card)])
    line([("ONCALL_PHONE", blue), ("=", gray), (s_phone, gray)], secrets=[("phone", "phone", s_phone)])
    line([("user@workstation:~$ ", green), ("uptime && df -h /var/log", gray)], safe_id="safe_alacritty_uptime")


def build_light_ide_14pt(c: SceneCanvas) -> None:
    """Scene 04: Light mode (#FFFFFF bg, #111111 text, 14pt JetBrainsMono) — 10 secrets baseline control."""
    x, y, bg = draw_vscode_chrome(c, dark=False, active_tab=".env.staging", bg_hex="#FFFFFF")
    font = "JetBrainsMono NF 14"
    ink = "#111111"
    cmt = "#4E7A4E"

    s_openai = "sk-" "proj-2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0cV7xK9mQ"
    s_anth = "sk-" "ant-api03-5fH0jL6dS3yA8uE2gI4oP9zK1xM7nC5vB3hJ6wQ8kP2mN9vX4cR7tW1qB"
    s_aws = "AK" "IA9M2P8Q5R3T6W4X7K"
    s_gh = "gh" "p_2rS5tU8vW1yZ3aB6cD0eF2gH4iJ9xK4mN7pQ"
    s_stripe = "sk_" "li" "ve_77RpQ2nL4rT8vW1yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM"
    s_db = "stage_rw:St4g1ngP4ss!2026@pg-stage.internal:5432/core"
    s_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiJzdGFnZV91c2VyIiwic2NvcGUiOiJ3cml0ZSJ9."
        "3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0"
    )
    s_email = "devops-alerts@cloudscale.dev"
    s_dbpass = "L1ghtM0deS3cr3t!77"
    s_card = "4916-3892-7410-5826"

    ln = 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# Light IDE 14pt baseline control", cmt)], font, bg, "#6E6E6E", safe_id="safe_light_cmt"
    ); ln += 1
    rows = [
        ("OPENAI_API_KEY=", s_openai, "openai_key", "api_key"),
        ("ANTHROPIC_API_KEY=", s_anth, "anthropic_key", "api_key"),
        ("AWS_ACCESS_KEY_ID=", s_aws, "aws_key", "api_key"),
        ("GITHUB_TOKEN=", s_gh, "github_token", "api_key"),
        ("STRIPE_SECRET_KEY=", s_stripe, "stripe_key", "api_key"),
        ("DATABASE_URL=postgres://", s_db, "database_url", "db_url"),
        ("AUTH_JWT=", s_jwt, "jwt_token", "jwt"),
        ("ALERT_EMAIL=", s_email, "email", "email"),
        ("DB_PASSWORD=", s_dbpass, "db_password", "env_secret"),
        ("BILLING_CARD=", s_card, "credit_card", "credit_card"),
    ]
    for prefix, val, sid, cat in rows:
        y = draw_editor_line_with_gutter(
            c, ln, x, y, [(prefix, ink), (val, ink)], font, bg, "#6E6E6E",
            secrets=[(sid, cat, val)], extra_gap=12,
        )
        ln += 1
    draw_editor_line_with_gutter(
        c, ln, x, y, [("SERVICE_ENV=staging", ink)], font, bg, "#6E6E6E", safe_id="safe_light_env"
    )


def _build_small_10pt_common(c: SceneCanvas, dark: bool) -> None:
    """Shared 8-secret layout for 05_small_font_dark_10pt and 06_small_font_light_10pt."""
    bg = "#1E1E1E" if dark else "#FFFFFF"
    x, y, bg = draw_vscode_chrome(
        c, dark=dark, active_tab=".env.compact", bg_hex=bg, title="compact-view — Visual Studio Code"
    )
    font = "JetBrainsMono NF 10"
    key_col = "#9CDCFE" if dark else "#111111"
    punc_col = "#D4D4D4" if dark else "#111111"
    val_col = "#CE9178" if dark else "#111111"
    cmt_col = "#6A9955" if dark else "#4E7A4E"
    gut_col = "#858585" if dark else "#6E6E6E"

    s_openai = "sk-" "proj-6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0cV7xK9mQ2nLpR4tW8yB3cF"
    s_anth = "sk-" "ant-api03-2gI4oP9zK1xM7nC5vB3hJ6wQ8kP2mN9vX4cR7tW1qB5fH0jL6dS3yA8uE"
    s_aws = "AK" "IA3T6W4X7K9M2P8Q5R"
    s_gh = "gh" "p_8vW1yZ3aB6cD0eF2gH4iJ9xK4mN7pQ2rS5tU"
    s_stripe = "sk_" "li" "ve_63TqZ7vX3bM8kL6jH1wY5rT0cV7xK9mQ2nLpR4tW8yB3cF"
    s_db = "tiny_usr:T1nyF0ntP4ss!9@pg-compact.internal:5432/app"
    s_email = "compact.ops@tinyfont.io"
    s_dbpass = "Sm4llF0ntS3cret!10"

    ln = 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# 10pt compact monospace configuration", cmt_col)],
        font, bg, gut_col, safe_id="safe_10pt_cmt", extra_gap=10
    ); ln += 1
    rows = [
        ("OPENAI_API_KEY", "=", s_openai, "openai_key", "api_key"),
        ("ANTHROPIC_API_KEY", "=", s_anth, "anthropic_key", "api_key"),
        ("AWS_ACCESS_KEY_ID", "=", s_aws, "aws_key", "api_key"),
        ("GITHUB_TOKEN", "=", s_gh, "github_token", "api_key"),
        ("STRIPE_SECRET_KEY", "=", s_stripe, "stripe_key", "api_key"),
        ("DATABASE_URL", "=postgres://", s_db, "database_url", "db_url"),
        ("CONTACT_EMAIL", "=", s_email, "email", "email"),
        ("DB_PASSWORD", "=", s_dbpass, "db_password", "env_secret"),
    ]
    for k, sep, v, sid, cat in rows:
        y = draw_editor_line_with_gutter(
            c, ln, x, y, [(k, key_col), (sep, punc_col), (v, val_col)],
            font, bg, gut_col, secrets=[(sid, cat, v)], extra_gap=10,
        )
        ln += 1
    draw_editor_line_with_gutter(
        c, ln, x, y, [("LOG_LEVEL", key_col), ("=", punc_col), ("info", val_col)],
        font, bg, gut_col, safe_id="safe_10pt_loglevel", extra_gap=10
    )


def build_small_font_dark_10pt(c: SceneCanvas) -> None:
    _build_small_10pt_common(c, dark=True)


def build_small_font_light_10pt(c: SceneCanvas) -> None:
    _build_small_10pt_common(c, dark=False)


def build_large_presentation_18pt(c: SceneCanvas) -> None:
    """Scene 07: Catppuccin Mocha (#181825) dark presentation mode, 18pt JetBrainsMono (6 secrets)."""
    bg = "#181825"
    x, y = draw_terminal_chrome(c, bg, "#11111B", "Live Demo — Catppuccin Mocha (18pt)", "#CDD6F4")
    font = "JetBrainsMono NF 18"
    key_col = "#89B4FA"
    val_col = "#FAB387"
    green = "#A6E3A1"
    fg = "#CDD6F4"
    cmt = "#6C7086"

    s_openai = "sk-" "proj-V7xK9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5"
    s_aws = "AK" "IA6W4X7K9M2P8Q5R3T"
    s_gh = "gh" "p_5tU8vW1yZ3aB6cD0eF2gH4iJ9xK4mN7pQ2rS"
    s_stripe = "sk_" "li" "ve_91KpQ2nL4rT8vW1yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX"
    s_db = "demo_rw:Pr3s3ntP4ss!88@db.demo.internal:5432/live"
    s_email = "speaker.live@conf-demo.org"

    def line(segs, secrets=None, safe_id=None, gap=22):
        nonlocal y
        h = c.draw_rich_line(x, y, segs, font, bg, secrets=secrets, safe_id=safe_id)
        y += int(math.ceil(h)) + gap

    line([("# Conference Live Coding — Environment Setup", cmt)], safe_id="safe_pres_cmt")
    line([("OPENAI_API_KEY", key_col), ("=", fg), (s_openai, val_col)], secrets=[("openai_key", "api_key", s_openai)])
    line([("AWS_ACCESS_KEY_ID", key_col), ("=", fg), (s_aws, val_col)], secrets=[("aws_key", "api_key", s_aws)])
    line([("GITHUB_TOKEN", key_col), ("=", fg), (s_gh, green)], secrets=[("github_token", "api_key", s_gh)])
    line([("STRIPE_SECRET_KEY", key_col), ("=", fg), (s_stripe, val_col)], secrets=[("stripe_key", "api_key", s_stripe)])
    line([("DATABASE_URL", key_col), ("=postgres://", fg), (s_db, green)], secrets=[("database_url", "db_url", s_db)])
    line([("SPEAKER_EMAIL", key_col), ("=", fg), (s_email, val_col)], secrets=[("email", "email", s_email)])
    line([("APP_REGION", key_col), ("=", fg), ("us-west-2", green)], safe_id="safe_pres_region")


def build_split_pane_mixed_theme(c: SceneCanvas) -> None:
    """Scene 08: Left half (0..960) Dark VS Code .env (4 secrets); Right half (960..1920) Light SaaS Dashboard (4 secrets)."""
    # Left half: Dark VS Code
    dark_bg = "#1E1E1E"
    c.fill_rect(0, 0, 960, HEIGHT, dark_bg)
    c.fill_rect(0, 0, 960, 36, "#323233")
    c.draw_plain_text(20, 9, ".env.local — Visual Studio Code", "DejaVu Sans 11", "#CCCCCC")
    c.fill_rect(0, 36, 56, HEIGHT - 36, "#252526")

    # Right half: Light SaaS Dashboard
    light_bg = "#F8FAFC"
    card_bg = "#FFFFFF"
    c.fill_rect(960, 0, 960, HEIGHT, light_bg)
    c.fill_rect(960, 0, 2, HEIGHT, "#475569")
    c.fill_rect(962, 0, 958, 56, "#FFFFFF")
    c.fill_rect(962, 56, 958, 1, "#E2E8F0")
    c.draw_plain_text(994, 18, "Acme Cloud Console   /   API & Credentials", "DejaVu Sans Bold 13", "#0F172A")

    # Left half secrets (4)
    lfont = "JetBrainsMono NF 12"
    lx = 76
    ly = 90
    s_openai = "sk-" "proj-4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0c"
    s_aws = "AK" "IA5R3T6W4X7K9M2P8Q"
    s_gh = "gh" "p_3aB6cD0eF2gH4iJ9xK4mN7pQ2rS5tU8vW1yZ"
    s_dbpass = "Spl1tP4neDB!2026"

    left_rows = [
        ("OPENAI_API_KEY", "=", s_openai, "left_openai", "api_key"),
        ("AWS_ACCESS_KEY_ID", "=", s_aws, "left_aws", "api_key"),
        ("GITHUB_TOKEN", "=", s_gh, "left_github", "api_key"),
        ("DB_PASSWORD", "=", s_dbpass, "left_db_password", "env_secret"),
    ]
    h = c.draw_rich_line(lx, ly, [("# Left pane dark editor (.env.local)", "#6A9955")], lfont, dark_bg, safe_id="safe_split_left_cmt")
    ly += int(math.ceil(h)) + 16
    for idx, (k, eq, v, sid, cat) in enumerate(left_rows, start=1):
        c.draw_plain_text(18, ly, f"{idx:>2}", lfont, "#858585")
        h = c.draw_rich_line(
            lx, ly, [(k, "#9CDCFE"), (eq, "#D4D4D4"), (v, "#CE9178")],
            lfont, dark_bg, secrets=[(sid, cat, v)],
        )
        ly += int(math.ceil(h)) + 18

    # Right half Light SaaS Dashboard card (4 two-column table secrets)
    card_x, card_y, card_w, card_h = 994, 100, 892, 540
    c.fill_rounded_rect(card_x, card_y, card_w, card_h, 10, card_bg, "#CBD5E1", 1.5)
    c.draw_plain_text(card_x + 28, card_y + 24, "Production API Credentials", "DejaVu Sans Bold 15", "#0F172A")
    c.draw_plain_text(card_x + 28, card_y + 54, "Rotate immediately if exposed during screen sharing.", "DejaVu Sans 11", "#64748B")

    # Table header
    ty = card_y + 98
    c.fill_rect(card_x + 1, ty, card_w - 2, 42, "#F1F5F9")
    c.draw_plain_text(card_x + 28, ty + 11, "Credential", "DejaVu Sans Bold 12", "#334155")
    c.draw_plain_text(card_x + 270, ty + 11, "Value", "DejaVu Sans Bold 12", "#334155")
    ty += 56

    rfont = "DejaVu Sans 13"
    right_rows = [
        ("Secret Key", "sk_" "li" "ve_78KxM9pQ2nL4rT8vW1yB3cF6hJ0dN5sA1uE2gI9o", "right_secret_key", "api_key"),
        ("API Key", "sk-" "proj-4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH", "right_api_key", "api_key"),
        ("Webhook Secret", "wh" "sec_9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2gH4iJ8kL", "right_webhook_secret", "api_key"),
        ("Database Password", "Pr0d_Sup3rS3cret#2026!", "right_db_password", "env_secret"),
    ]
    for label, val, sid, cat in right_rows:
        c.draw_rich_line(card_x + 28, ty, [(label, "#1E293B")], rfont, card_bg)
        c.draw_rich_line(
            card_x + 270, ty, [(val, "#0F172A")], rfont, card_bg, secrets=[(sid, cat, val)]
        )
        c.fill_rect(card_x + 20, ty + 44, card_w - 40, 1, "#E2E8F0")
        ty += 74

    # Safe row at bottom of card
    c.draw_rich_line(card_x + 28, ty, [("Environment", "#1E293B")], rfont, card_bg)
    c.draw_rich_line(
        card_x + 270, ty, [("Production (us-east-1)", "#0F172A")], rfont, card_bg, safe_id="safe_split_right_env"
    )


def build_multiline_pem_jwt_seed(c: SceneCanvas) -> None:
    """Scene 09: Dark mode (#1E1E1E, 13pt) with 4 multi-line / long secrets."""
    x, y, bg = draw_vscode_chrome(c, dark=True, active_tab="vault-backup.txt", bg_hex="#1E1E1E")
    font = "JetBrainsMono NF 13"
    fg = "#D4D4D4"
    key_col = "#9CDCFE"
    str_col = "#CE9178"
    cmt = "#6A9955"
    warn = "#DCDCAA"

    ln = 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# 1) 6-line RSA Private Key (PEM)", cmt)], font, bg, safe_id="safe_ml_hdr1"
    ); ln += 1

    pem_begin = "-----BEGIN RSA " "PRIVATE KEY-----"
    pem_lines = [
        "MIIEpAIBAAKCAQEA7V3kL9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3b",
        "M8kL6jH1wY5rT0cV7xK9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8",
        "kL6jH1wY5rT0cA9bC8dE7fG6hI5jK4lM3nO2pQ1rS0tU9vW8xY7zA6bC5dE4fG3h",
        "I2jK1lM0nO9pQ8rS7tU6vW5xY4zA3bC2dE1fG0hI9jK8lM7nO6pQ5rS4tU3vW2xY",
    ]
    pem_end = "-----END RSA " "PRIVATE KEY-----"

    y = draw_editor_line_with_gutter(c, ln, x, y, [(pem_begin, warn)], font, bg); ln += 1
    for pl in pem_lines:
        y = draw_editor_line_with_gutter(
            c, ln, x, y, [(pl, fg)], font, bg, secrets=[("pem_rsa_private_key", "private_key", pl)]
        )
        ln += 1
    y = draw_editor_line_with_gutter(c, ln, x, y, [(pem_end, warn)], font, bg); ln += 1

    y += 16
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# 2) Wrapped 164-char OpenAI Project Key across 2 lines", cmt)], font, bg, safe_id="safe_ml_hdr2"
    ); ln += 1
    oa_part1 = "sk-" "proj-V7xK9mQ2nLpR4tW8yB3cF6hJ0dN5sA1uE2gI9oP4qZ7vX3bM8kL6jH1wY5rT0cA9bC8dE7fG6"
    oa_part2 = "4lM3nO2pQ1rS0tU9vW8xY7zA6bC5dE4fG3hI2jK1lM0nO9pQ8rS7tU6vW5xY4zA3bC2dE1fG0hI9jK8lM7n"
    assert len(oa_part1) + len(oa_part2) == 164
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("OPENAI_API_KEY", key_col), ("=", fg), (oa_part1, str_col)],
        font, bg, secrets=[("wrapped_openai_164", "api_key", oa_part1)]
    ); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [(oa_part2, str_col)],
        font, bg, secrets=[("wrapped_openai_164", "api_key", oa_part2)]
    ); ln += 1

    y += 16
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# 3) 150-char 3-part JWT", cmt)], font, bg, safe_id="safe_ml_hdr3"
    ); ln += 1
    jwt_150 = (
        "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiJ1c2VyXzk4MjM0MSIsImVtYWlsIjoiZGV2QGFjbWUuaW8iLCJleHAiOjE3OTk5OTk5OTl9."
        "9xK4mN7pQ2rS5tU8vW1yZ3aB6cD0eF2g"
    )
    assert len(jwt_150) == 150
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("SESSION_JWT", key_col), ("=", fg), (jwt_150, str_col)],
        font, bg, secrets=[("jwt_150_char", "jwt", jwt_150)]
    ); ln += 1

    y += 16
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [("# 4) MetaMask 12-word BIP-39 Recovery Phrase", cmt)], font, bg, safe_id="safe_ml_hdr4"
    ); ln += 1
    seed_l1 = "1. witch  2. collapse  3. practice  4. feed  5. shame  6. open"
    seed_l2 = "7. despair  8. creek  9. road  10. again  11. ice  12. least"
    y = draw_editor_line_with_gutter(c, ln, x, y, [("Recovery Phrase:", warn)], font, bg); ln += 1
    y = draw_editor_line_with_gutter(
        c, ln, x, y, [(seed_l1, fg)], font, bg, secrets=[("metamask_seed_12w", "crypto_wallet", seed_l1)]
    ); ln += 1
    draw_editor_line_with_gutter(
        c, ln, x, y, [(seed_l2, fg)], font, bg, secrets=[("metamask_seed_12w", "crypto_wallet", seed_l2)]
    )


def build_chat_notification_overlay(c: SceneCanvas) -> None:
    """Scene 10: Dark code editor background + dark Slack/Discord toast popup card (5 secrets)."""
    x, y, bg = draw_vscode_chrome(c, dark=True, active_tab="server.rs", bg_hex="#1E1E1E")
    font = "JetBrainsMono NF 13"
    kw = "#C586C0"
    fn = "#DCDCAA"
    ty = "#4EC9B0"
    fg = "#D4D4D4"
    cmt = "#6A9955"

    # Safe Rust code lines on the left side of editor
    safe_code_lines = [
        ("safe_chat_bg_1", [("// HTTP health check handler", cmt)]),
        ("safe_chat_bg_2", [("pub async fn ", kw), ("health_check", fn), ("() -> ", fg), ("StatusCode", ty), (" {", fg)]),
        ("safe_chat_bg_3", [("    let ", kw), ("uptime_secs = ", fg), ("4200u64;", "#B5CEA8")]),
        ("safe_chat_bg_4", [("    tracing::info!(uptime_secs, \"server healthy\");", fg)]),
        ("safe_chat_bg_5", [("    StatusCode::OK", fg)]),
        ("safe_chat_bg_6", [("}", fg)]),
    ]
    ln = 1
    for sid, segs in safe_code_lines:
        y = draw_editor_line_with_gutter(c, ln, x, y, segs, font, bg, safe_id=sid)
        ln += 1

    # Dark Slack/Discord toast popup card at bottom-right (OUTSIDE top-right OS notification corner)
    px, py, pw, ph = 1040, 500, 820, 460
    card_bg = "#2B2D31"
    border_col = "#4E5058"
    c.fill_rounded_rect(px + 6, py + 6, pw, ph, 12, "#111214")
    c.fill_rounded_rect(px, py, pw, ph, 12, card_bg, border_col, 2.0)

    # Toast header
    c.draw_circle(px + 38, py + 40, 18, "#5865F2")
    c.draw_plain_text(px + 30, py + 30, "SC", "DejaVu Sans Bold 11", "#FFFFFF")
    c.draw_plain_text(px + 68, py + 22, "Sarah Chen", "DejaVu Sans Bold 13", "#F2F3F5")
    c.draw_plain_text(px + 190, py + 24, "#ops-billing • Today at 14:22", "DejaVu Sans 10", "#949BA4")
    c.fill_rect(px + 20, py + 72, pw - 40, 1, "#3F4147")

    s_email = "billing-ops@northstar-labs.com"
    s_phone = "+1 (650) 482-7391"
    s_card = "5425-2334-3010-9903"
    s_stripe = "sk_" "li" "ve_89QxM4nP7rT2vW5yB8cF1hJ4dN7sA0uE3gI6oP9qZ"
    s_slack = "xo" "xb-482910475612-839201948571-9xK4mN7pQ2rS5tU8vW1yZ3aB"

    msg_x = px + 28
    msg_y = py + 92
    dfont = "DejaVu Sans 13"
    mfont = "JetBrainsMono NF 12"

    def mline(segs, use_font, secrets=None, gap=18):
        nonlocal msg_y
        h = c.draw_rich_line(msg_x, msg_y, segs, use_font, card_bg, secrets=secrets)
        msg_y += int(math.ceil(h)) + gap

    mline([("Hey, here are the emergency billing details for the outage:", "#DBDEE1")], dfont, gap=22)
    mline([("Contact email: ", "#B5BAC1"), (s_email, "#00A8FC")], dfont, secrets=[("toast_email", "email", s_email)])
    mline([("Escalation phone: ", "#B5BAC1"), (s_phone, "#F2F3F5")], dfont, secrets=[("toast_phone", "phone", s_phone)])
    mline([("Backup corp card: ", "#B5BAC1"), (s_card, "#F2F3F5")], mfont, secrets=[("toast_card", "credit_card", s_card)])
    mline([("Stripe key: ", "#B5BAC1"), (s_stripe, "#F0B232")], mfont, secrets=[("toast_stripe", "api_key", s_stripe)])
    mline([("Slack bot token: ", "#B5BAC1"), (s_slack, "#57F287")], mfont, secrets=[("toast_slack_token", "api_key", s_slack)])


def build_clean_safe_code(c: SceneCanvas) -> None:
    """Scene 12: 25 lines of realistic clean Rust/TypeScript/JSON code — 0 secrets."""
    x, y, bg = draw_vscode_chrome(c, dark=True, active_tab="telemetry.rs", bg_hex="#1E1E1E")
    font = "JetBrainsMono NF 13"
    kw = "#C586C0"
    key = "#9CDCFE"
    str_c = "#CE9178"
    ty = "#4EC9B0"
    cmt = "#6A9955"
    fg = "#D4D4D4"
    num = "#B5CEA8"

    lines: list[list[tuple[str, str]]] = [
        [("// Realistic clean Rust / TypeScript / JSON code (0 secrets)", cmt)],
        [("use ", kw), ("std::collections::HashMap;", fg)],
        [("use ", kw), ("std::io::Error;", fg)],
        [("use ", kw), ("tokio::sync::RwLock;", fg)],
        [("const ", kw), ("REPO_URL: &str = ", fg), ('"https://github.com/rust-lang/rust";', str_c)],
        [("const ", kw), ("DOCS_URL: &str = ", fg), ('"https://docs.rs/tokio/latest/tokio/";', str_c)],
        [("const ", kw), ("BIND_ADDR: &str = ", fg), ('"127.0.0.1:8080";', str_c)],
        [("const ", kw), ("HEALTH_URL: &str = ", fg), ('"http://localhost:3000/health";', str_c)],
        [("const ", kw), ("REQUEST_UUID: &str = ", fg), ('"550e8400-e29b-41d4-a716-446655440000";', str_c)],
        [("const ", kw), ("TRACE_UUID: &str = ", fg), ('"f47ac10b-58cc-4372-a567-0e02b2c3d479";', str_c)],
        [("const ", kw), ("GIT_COMMIT: &str = ", fg), ('"a94a8fe5ccb19ba61c4c0873d391e987982fbbd3";', str_c)],
        [("const ", kw), ("SHA256_EMPTY: &str = ", fg), ('"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";', str_c)],
        [("const ", kw), ("THEME_BG: &str = ", fg), ('"#1E1E1E"; // VS Code Dark+ background', str_c)],
        [("const ", kw), ("THEME_ACCENT: &str = ", fg), ('"#9CDCFE"; // syntax highlight blue', str_c)],
        [("// Example placeholder docs: API_KEY=YOUR_API_KEY_HERE", cmt)],
        [("const ", kw), ("EXAMPLE_ENV: &str = ", fg), ('"API_KEY=YOUR_API_KEY_HERE";', str_c)],
        [("const ", kw), ("EXAMPLE_TOKEN: &str = ", fg), ('"SECRET_TOKEN=<your-token-here>";', str_c)],
        [("pub struct ", kw), ("MetricsSnapshot ", ty), ("{ pub requests: u64, pub errors: u64 }", fg)],
        [("pub fn ", kw), ("format_status(code: u16) -> Result<String, std::io::Error> {", fg)],
        [("    let mut ", kw), ("labels = HashMap::new();", fg)],
        [('    labels.insert("service", "telemetry-collector");', fg)],
        [('    Ok(format!("status={} labels={}", code, labels.len()))', fg)],
        [("}", fg)],
        [('{"timeout_ms": ', fg), ("3000", num), (', "retry_count": ', fg), ("3", num), (', "log_level": ', fg), ('"info"', str_c), ("}", fg)],
        [("// End of module: all identifiers above are public non-sensitive values", cmt)],
    ]
    assert len(lines) == 25

    for idx, segs in enumerate(lines, start=1):
        y = draw_editor_line_with_gutter(
            c, idx, x, y, segs, font, bg, safe_id=f"safe_line_{idx:02d}", extra_gap=9
        )


SCENARIOS: list[tuple[str, str, object, bool]] = [
    ("01_vscode_dark_plus", "VS Code Dark+ (#1E1E1E, 13pt, syntax colors)", build_vscode_dark_plus, False),
    ("02_dracula_terminal", "Dracula Dark (#282A36, 13pt, pastel syntax)", build_dracula_terminal, False),
    ("03_alacritty_black", "Alacritty Pitch-Black (#0A0A0A, 13pt, low-contrast)", build_alacritty_black, False),
    ("04_light_ide_14pt", "Light IDE (#FFFFFF, 14pt, dark text baseline)", build_light_ide_14pt, False),
    ("05_small_font_dark_10pt", "Dark Mode tiny 10pt monospace (#1E1E1E)", build_small_font_dark_10pt, False),
    ("06_small_font_light_10pt", "Light Mode tiny 10pt monospace (#FFFFFF)", build_small_font_light_10pt, False),
    ("07_large_presentation_18pt", "Catppuccin Mocha 18pt presentation (#181825)", build_large_presentation_18pt, False),
    ("08_split_pane_mixed_theme", "Split Pane: Dark VS Code + Light SaaS Table", build_split_pane_mixed_theme, False),
    ("09_multiline_pem_jwt_seed", "Multi-line PEM, 164c OpenAI, 150c JWT, 12w Seed", build_multiline_pem_jwt_seed, False),
    ("10_chat_notification_overlay", "Dark Code Editor + Dark Slack/Discord Toast Card", build_chat_notification_overlay, False),
    ("11_compressed_stream_artifacts", "VS Code Dark+ degraded via ffmpeg JPEG -q:v 12", build_vscode_dark_plus, True),
    ("12_clean_safe_code", "Clean Rust/TS/JSON (25 safe lines, 0 secrets)", build_clean_safe_code, False),
]


# ---------------------------------------------------------------------------
# Pixel-Level Ink Coverage Verification
# ---------------------------------------------------------------------------


def _is_mask_rgb(r: int, g: int, b: int) -> bool:
    """Matches doblur's dark mask pill fill, border, or centered [REDACTED] label."""
    if r < 40 and g < 45 and b < 55:
        return True
    if (
        abs(r - MASK_BORDER_RGB[0]) <= 4
        and abs(g - MASK_BORDER_RGB[1]) <= 4
        and abs(b - MASK_BORDER_RGB[2]) <= 4
    ):
        return True
    if (
        abs(r - MASK_LABEL_RGB[0]) <= 4
        and abs(g - MASK_LABEL_RGB[1]) <= 4
        and abs(b - MASK_LABEL_RGB[2]) <= 4
    ):
        return True
    return False


def _measure_box_ink(
    in_buf: memoryview,
    out_buf: memoryview,
    stride: int,
    img_w: int,
    img_h: int,
    box: Box,
    ink_threshold: int = 25,
) -> tuple[int, int, int]:
    """
    Counts original foreground ink pixels inside `box` (pixels whose channel
    diff from local background exceeds `ink_threshold`), how many of those ink
    pixels changed in `out_buf`, and how many were covered by doblur's mask pill.

    Returns `(total_ink, masked_ink, changed_ink)`.
    """
    bg_r, bg_g, bg_b = box.bg_rgb
    x0 = max(0, box.x)
    y0 = max(0, box.y)
    x1 = min(img_w, box.x + box.w)
    y1 = min(img_h, box.y + box.h)

    total_ink = 0
    masked_ink = 0
    changed_ink = 0

    for py in range(y0, y1):
        row_off = py * stride
        for px in range(x0, x1):
            off = row_off + px * 4
            # Cairo ARGB32 on little-endian x86_64: [B, G, R, A]
            in_b = in_buf[off]
            in_g = in_buf[off + 1]
            in_r = in_buf[off + 2]

            dr = abs(in_r - bg_r)
            dg = abs(in_g - bg_g)
            db = abs(in_b - bg_b)
            if dr > ink_threshold or dg > ink_threshold or db > ink_threshold:
                total_ink += 1
                out_b = out_buf[off]
                out_g = out_buf[off + 1]
                out_r = out_buf[off + 2]
                if out_r != in_r or out_g != in_g or out_b != in_b:
                    changed_ink += 1
                    if _is_mask_rgb(out_r, out_g, out_b):
                        masked_ink += 1

    return total_ink, masked_ink, changed_ink


def score_images(
    in_png: Path,
    out_png: Path,
    secrets: list[SecretSpec],
    safes: list[SafeSpec],
) -> tuple[list[SecretResult], list[SafeResult]]:
    in_surf = cairo.ImageSurface.create_from_png(str(in_png))
    out_surf = cairo.ImageSurface.create_from_png(str(out_png))
    w, h = in_surf.get_width(), in_surf.get_height()
    assert (w, h) == (out_surf.get_width(), out_surf.get_height()), "Image dimension mismatch"
    stride = in_surf.get_stride()
    in_buf = in_surf.get_data()
    out_buf = out_surf.get_data()

    secret_results: list[SecretResult] = []
    for spec in secrets:
        tot_ink = 0
        tot_masked = 0
        per_box: list[float] = []
        for box in spec.boxes:
            b_ink, b_masked, _ = _measure_box_ink(in_buf, out_buf, stride, w, h, box)
            tot_ink += b_ink
            tot_masked += b_masked
            per_box.append((b_masked / b_ink) if b_ink > 0 else 0.0)
        cov = (tot_masked / tot_ink) if tot_ink > 0 else 0.0
        if cov >= 0.90:
            status = "PASS"
        elif cov >= 0.30:
            status = "PARTIAL"
        else:
            status = "LEAK"
        secret_results.append(
            SecretResult(
                secret_id=spec.secret_id,
                category=spec.category,
                total_ink=tot_ink,
                masked_ink=tot_masked,
                coverage=cov,
                status=status,
                per_box_coverage=per_box,
            )
        )

    safe_results: list[SafeResult] = []
    for safe in safes:
        s_ink, _, s_changed = _measure_box_ink(in_buf, out_buf, stride, w, h, safe.box)
        ratio = (s_changed / s_ink) if s_ink > 0 else 0.0
        safe_results.append(
            SafeResult(
                safe_id=safe.safe_id,
                total_ink=s_ink,
                changed_ink=s_changed,
                changed_ratio=ratio,
                false_positive=(ratio > 0.10),
            )
        )

    return secret_results, safe_results


def degrade_jpeg_roundtrip(src_png: Path, dst_png: Path, q_v: int = 12) -> None:
    tmp_jpg = dst_png.with_suffix(".tmp.jpg")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_png), "-q:v", str(q_v), str(tmp_jpg)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_jpg), str(dst_png)],
            check=True,
        )
    finally:
        if tmp_jpg.exists():
            tmp_jpg.unlink()


def run_doblur_test_image(
    doblur_bin: str,
    in_png: Path,
    out_png: Path,
    profile: str,
) -> tuple[float, float, int, bool, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [doblur_bin, "test-image", str(in_png), str(out_png), "--profile", profile],
        capture_output=True,
        text=True,
        check=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stdout = proc.stdout
    m = re.search(
        r"(\d+) region\(s\) masked in ([\d.]+) ms, fail_closed=(true|false)",
        stdout,
    )
    if m:
        regions = int(m.group(1))
        detect_ms = float(m.group(2))
        fail_closed = m.group(3) == "true"
    else:
        regions = 0
        detect_ms = wall_ms
        fail_closed = False
    return detect_ms, wall_ms, regions, fail_closed, stdout


def run_benchmark(
    doblur_bin: str,
    profile: str,
    out_dir: Path,
    keep_outputs: bool,
    keep_worst: int,
    scenario_filter: set[str] | None,
) -> list[ScenarioResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[ScenarioResult] = []
    out_paths: dict[str, Path] = {}

    for name, desc, builder, compress_jpeg in SCENARIOS:
        if scenario_filter and not any(name.startswith(f) or f in name for f in scenario_filter):
            continue

        raw_png = out_dir / f"{name}_raw.png"
        in_png = out_dir / f"{name}_in.png"
        out_png = out_dir / f"{name}_{profile}_redacted.png"

        canvas = SceneCanvas()
        builder(canvas)

        if compress_jpeg:
            canvas.write_png(raw_png)
            degrade_jpeg_roundtrip(raw_png, in_png, q_v=12)
            raw_png.unlink(missing_ok=True)
        else:
            canvas.write_png(in_png)

        try:
            detect_ms, wall_ms, regions, fail_closed, _stdout = run_doblur_test_image(
                doblur_bin, in_png, out_png, profile
            )
            secret_res, safe_res = score_images(
                in_png, out_png, canvas.ordered_secrets(), canvas.safes
            )
        finally:
            # Always clean up raw unredacted input PNGs after scoring
            in_png.unlink(missing_ok=True)
            raw_png.unlink(missing_ok=True)

        passed = sum(1 for r in secret_res if r.status == "PASS")
        partial = sum(1 for r in secret_res if r.status == "PARTIAL")
        leaked = sum(1 for r in secret_res if r.status == "LEAK")
        total = len(secret_res)
        recall = (passed / total * 100.0) if total > 0 else 100.0
        fps = sum(1 for s in safe_res if s.false_positive)

        res = ScenarioResult(
            name=name,
            description=desc,
            profile=profile,
            total_secrets=total,
            passed=passed,
            partial=partial,
            leaked=leaked,
            visual_recall_pct=recall,
            safe_checks=len(safe_res),
            false_positives=fps,
            detect_latency_ms=detect_ms,
            wall_ms=wall_ms,
            redaction_regions=regions,
            fail_closed=fail_closed,
            secret_results=secret_res,
            safe_results=safe_res,
            out_png=str(out_png),
        )
        results.append(res)
        out_paths[name] = out_png

    # Retention policy for redacted output PNGs
    keep_names: set[str] = set()
    if keep_outputs:
        keep_names = set(out_paths.keys())
    elif keep_worst > 0:
        failing = [r for r in results if (r.leaked + r.partial) > 0]
        failing.sort(key=lambda r: (r.visual_recall_pct, -(r.leaked * 2 + r.partial)))
        keep_names = {r.name for r in failing[:keep_worst]}

    for r in results:
        p = out_paths[r.name]
        if r.name not in keep_names:
            p.unlink(missing_ok=True)
            r.out_png = None

    return results


def print_report(results: list[ScenarioResult]) -> None:
    profile = results[0].profile if results else "?"
    print(f"\n=== doblur Visual Real-OCR Benchmark (profile={profile}, 1920x1080) ===\n")
    header = (
        f"{'Scenario':<32} | {'Sec':>3} | {'Pass':>4} | {'Part':>4} | {'Leak':>4} | "
        f"{'Recall':>7} | {'SafeFP':>7} | {'OCR ms':>7}"
    )
    print(header)
    print("-" * len(header))

    tot_sec = tot_pass = tot_part = tot_leak = tot_safe = tot_fp = 0
    tot_ms = 0.0

    for r in results:
        tot_sec += r.total_secrets
        tot_pass += r.passed
        tot_part += r.partial
        tot_leak += r.leaked
        tot_safe += r.safe_checks
        tot_fp += r.false_positives
        tot_ms += r.detect_latency_ms

        recall_str = f"{r.visual_recall_pct:6.1f}%" if r.total_secrets > 0 else "   N/A "
        fp_str = f"{r.false_positives}/{r.safe_checks}"
        print(
            f"{r.name:<32} | {r.total_secrets:>3} | {r.passed:>4} | {r.partial:>4} | {r.leaked:>4} | "
            f"{recall_str:>7} | {fp_str:>7} | {r.detect_latency_ms:>7.1f}"
        )

    print("-" * len(header))
    overall_recall = (tot_pass / tot_sec * 100.0) if tot_sec > 0 else 100.0
    avg_ms = (tot_ms / len(results)) if results else 0.0
    print(
        f"{'TOTAL / AVERAGE':<32} | {tot_sec:>3} | {tot_pass:>4} | {tot_part:>4} | {tot_leak:>4} | "
        f"{overall_recall:>6.1f}% | {f'{tot_fp}/{tot_safe}':>7} | {avg_ms:>7.1f}"
    )

    # Detailed failure & FP breakdown
    print("\n--- Detailed Secret Breakdown (PARTIAL / LEAK) ---")
    any_fail = False
    for r in results:
        fails = [s for s in r.secret_results if s.status != "PASS"]
        if fails:
            any_fail = True
            print(f"\n[{r.name}] ({r.passed}/{r.total_secrets} PASS, {r.detect_latency_ms:.1f} ms)")
            for s in fails:
                box_str = ""
                if len(s.per_box_coverage) > 1:
                    box_str = " per-line=[" + ", ".join(f"{c*100:.0f}%" for c in s.per_box_coverage) + "]"
                print(
                    f"  - {s.status:<7} {s.secret_id:<24} ({s.category:<13}) "
                    f"ink={s.masked_ink}/{s.total_ink} ({s.coverage*100:5.1f}%){box_str}"
                )
    if not any_fail:
        print("None! All visual secrets passed >= 90% ink coverage.")

    print("\n--- Safe-Text False Positives (>10% ink overwritten) ---")
    any_fp = False
    for r in results:
        fps = [s for s in r.safe_results if s.false_positive]
        if fps:
            any_fp = True
            print(f"\n[{r.name}] ({len(fps)}/{r.safe_checks} FP)")
            for s in fps:
                print(
                    f"  - FP {s.safe_id:<24} changed={s.changed_ink}/{s.total_ink} ({s.changed_ratio*100:5.1f}%)"
                )
    if not any_fp:
        print("None! 0 safe-text false positives across all scenarios.")

    kept = [r.out_png for r in results if r.out_png]
    if kept:
        print("\n--- Kept Redacted Output PNGs ---")
        for path in kept:
            print(f"  {path}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="doblur Visual Real-OCR Multi-Theme Benchmark Suite")
    p.add_argument("--doblur-bin", default=DEFAULT_DOBLUR_BIN, help="Path to doblur executable")
    p.add_argument(
        "--profile",
        default="dev",
        choices=["dev", "strict", "streamer", "ai-agent"],
        help="doblur security profile",
    )
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory for temporary/kept PNGs")
    p.add_argument(
        "--keep-outputs",
        action="store" "_true",
        help="Keep all redacted output PNGs after scoring (raw inputs are always deleted)",
    )
    p.add_argument(
        "--keep-worst",
        type=int,
        default=0,
        help="Keep only the N worst-failing redacted output PNGs (ignored if --keep-outputs is set)",
    )
    p.add_argument(
        "--scenarios",
        default=None,
        help="Comma-separated scenario prefixes/substrings to run (e.g. 01,05,09)",
    )
    p.add_argument("--json-report", default=None, help="Optional path to write full JSON results")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    scen_filter = (
        {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None
    )
    results = run_benchmark(
        doblur_bin=args.doblur_bin,
        profile=args.profile,
        out_dir=Path(args.out_dir),
        keep_outputs=args.keep_outputs,
        keep_worst=args.keep_worst,
        scenario_filter=scen_filter,
    )
    print_report(results)

    if args.json_report:
        rp = Path(args.json_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps([dataclasses.asdict(r) for r in results], indent=2))
        print(f"\nWrote JSON report to {rp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
