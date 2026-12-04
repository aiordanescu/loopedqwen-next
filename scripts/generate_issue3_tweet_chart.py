#!/usr/bin/env python3
"""Generate the 16:9 2x Retina Tweetable & Blog Chart (`1200x675` logical -> `2400x1350` PNG)
for the Dec 4 Issue #3 Post-Update Audit & Independent 3-Bit DGX Spark Replication.
"""
from __future__ import annotations

import argparse
import html
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1200, 675
PANEL = "#111A2E"
PANEL_ALT = "#16223B"
BORDER = "#28395E"
GRID = "#1E2D4D"

TEXT = "#F8FAFC"
LIGHT = "#E2E8F0"
SUB = "#94A3B8"

C_STOCK = "#475569"
C_AMBER = "#FBBF24"
C_CYAN = "#38BDF8"
C_VIOLET = "#A78BFA"
C_GREEN = "#34D399"

FONT_SANS = "SF Pro Display, Inter, -apple-system, Helvetica Neue, Arial, sans-serif"
FONT_MONO = "SF Mono, JetBrains Mono, Menlo, monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def build_tweet_svg() -> str:
    parts = []

    # Left Panel: H200 FP8 Pre-Update vs Post-Update (Symmetric Stop-Grading, 336 Items)
    parts.append(f'<rect x="32" y="118" width="558" height="404" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="48" y="145" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="0.7" fill="{C_CYAN}">1. H200 FP8 (336 ITEMS): PRE-UPDATE VS. POST-FIX (A6 STOP RULE)</text>')
    # Mini legend
    parts.append(f'<rect x="48" y="156" width="11" height="10" rx="2" fill="{C_STOCK}"/>')
    parts.append(f'<text x="64" y="165" font-family="{FONT_SANS}" font-size="11.2" fill="{SUB}">Stock T=1</text>')
    parts.append(f'<rect x="138" y="156" width="11" height="10" rx="2" fill="url(#cyanGrad)"/>')
    parts.append(f'<text x="154" y="165" font-family="{FONT_SANS}" font-size="11.2" fill="{LIGHT}">Pre-Update (Dec 1)</text>')
    parts.append(f'<rect x="280" y="156" width="11" height="10" rx="2" fill="url(#greenGrad)"/>')
    parts.append(f'<text x="296" y="165" font-family="{FONT_SANS}" font-size="11.2" font-weight="700" fill="{C_GREEN}">Post-Update (Dec 4, Symmetric Stop)</text>')
    parts.append(f'<line x1="48" y1="175" x2="574" y2="175" stroke="{BORDER}" stroke-width="1"/>')

    # Scale: 50% -> x=196, 100% -> x=361 (3.3 px per 1%; max bar+label ends at x~404; right notes live in x=416..574)
    for pct in (50, 75, 100):
        gx = 196 + (pct - 50) * 3.3
        parts.append(f'<line x1="{gx:.1f}" y1="182" x2="{gx:.1f}" y2="466" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="482" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="{SUB}">{pct}%</text>')

    left_rows = [
        ("AIME 2025", "n=30 · <think> 24k", 63.3, 86.7, 86.7, "0 delta (+23.3 pp)"),
        ("GPQA-Diamond", "n=50 · <think> 24k", 80.0, 92.0, 92.0, "0 delta (+12.0 pp)"),
        ("LiveCodeBench v6", "n=40 · <think> 24k", 57.5, 80.0, 80.0, "0 delta (+22.5 pp)"),
        ("HumanEval+ Direct", "n=164 · no <think>", 95.1, 93.9, 93.9, "0 delta (+4W/0L vs v3)"),
        ("All 336 Pooled", "Merged v3.1 (T=3/2)", 79.5, 85.4, 85.4, "0/336 shift (+5.9 pp)"),
    ]
    for idx, (name, sub, st_v, pre_v, post_v, note) in enumerate(left_rows):
        y = 188 + idx * 55
        if idx == 4:
            parts.append(f'<rect x="40" y="{y - 4}" width="540" height="50" rx="8" fill="{PANEL_ALT}" opacity="0.72"/>')
        parts.append(f'<text x="48" y="{y + 16}" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="48" y="{y + 32}" font-family="{FONT_SANS}" font-size="10.6" fill="{SUB}">{esc(sub)}</text>')
        for bi, (val, fill, col, fw) in enumerate([
            (st_v, C_STOCK, SUB, "500"),
            (pre_v, "url(#cyanGrad)", LIGHT, "600"),
            (post_v, "url(#greenGrad)", C_GREEN, "700"),
        ]):
            by = y + 3 + bi * 13
            bw = max(5.0, (val - 50.0) * 3.3)
            parts.append(f'<rect x="196" y="{by}" width="{bw:.1f}" height="10" rx="2.5" fill="{fill}"/>')
            parts.append(f'<text x="{201 + bw:.1f}" y="{by + 8.8}" font-family="{FONT_MONO}" font-size="9.6" font-weight="{fw}" fill="{col}">{val:.1f}%</text>')
        parts.append(f'<text x="574" y="{y + 25}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" font-weight="700" fill="{C_GREEN}">{esc(note)}</text>')

    parts.append(f'<text x="48" y="507" font-family="{FONT_MONO}" font-size="9.0" fill="{SUB}">Ablation check: Option-A ckpt_0025 Direct52 31/52 -&gt; 30/52 (-1 cap); SFT-v2.1 32/52 unchanged.</text>')

    # Right Panel: Independent 3-Bit DGX Spark Replication (@tedinoue Hibana Engine)
    parts.append(f'<rect x="610" y="118" width="558" height="404" rx="14" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.2"/>')
    parts.append(f'<text x="626" y="145" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" letter-spacing="0.7" fill="{C_VIOLET}">2. INDEPENDENT 3-BIT DGX SPARK REPLICATION (@TEDINOUE HIBANA)</text>')
    parts.append(f'<rect x="626" y="156" width="11" height="10" rx="2" fill="{C_STOCK}"/>')
    parts.append(f'<text x="642" y="165" font-family="{FONT_SANS}" font-size="11.2" fill="{SUB}">3-Bit T=1 Control</text>')
    parts.append(f'<rect x="754" y="156" width="11" height="10" rx="2" fill="url(#violetGrad)"/>')
    parts.append(f'<text x="770" y="165" font-family="{FONT_SANS}" font-size="11.2" font-weight="700" fill="{C_VIOLET}">3-Bit Looped T=2 (Greedy)</text>')
    parts.append(f'<rect x="942" y="156" width="11" height="10" rx="2" fill="url(#amberGrad)"/>')
    parts.append(f'<text x="958" y="165" font-family="{FONT_SANS}" font-size="11.2" font-weight="700" fill="{C_AMBER}">Patched Auto (temp=1.0)</text>')
    parts.append(f'<line x1="626" y1="175" x2="1152" y2="175" stroke="{BORDER}" stroke-width="1"/>')

    # Scale: 30% -> x=772, 100% -> x=940 (2.4 px per 1%; max bar+label ends at x~982; right notes live in x=995..1152)
    for pct in (40, 70, 100):
        gx = 772 + (pct - 30) * 2.4
        parts.append(f'<line x1="{gx:.1f}" y1="182" x2="{gx:.1f}" y2="466" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>')
        parts.append(f'<text x="{gx:.1f}" y="482" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.2" fill="{SUB}">{pct}%</text>')

    right_rows = [
        ("LiveCodeBench v6", "n=40 · W3 + fp32 SSM", 37.5, 65.0, 92.5, "+27.5 pp · 37/40 samp."),
        ("AIME 2025", "n=30 · W3 + fp32 SSM", 80.0, 86.7, 90.0, "26/30 grd · 27/30 samp."),
        ("GPQA-Diamond", "n=50 · W3 + fp32 SSM", 86.0, 92.0, 92.0, "46/50 (92.0%) in 3-bit!"),
        ("Deep <think> (120)", "AIME + GPQA + LCBv6", 68.3, 81.7, 91.7, "+13.3 pp (p=0.0025)"),
        ("All 336 (Auto-Route)", "Direct->T=1, Think->T=2", 81.2, 86.0, 86.9, "289/336 · 292/336 samp."),
    ]
    for idx, (name, sub, t1_v, t2_v, smp_v, note) in enumerate(right_rows):
        y = 188 + idx * 55
        if idx >= 3:
            parts.append(f'<rect x="618" y="{y - 4}" width="540" height="50" rx="8" fill="{PANEL_ALT}" opacity="0.72"/>')
        parts.append(f'<text x="626" y="{y + 16}" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{TEXT}">{esc(name)}</text>')
        parts.append(f'<text x="626" y="{y + 32}" font-family="{FONT_SANS}" font-size="10.6" fill="{SUB}">{esc(sub)}</text>')
        for bi, (val, fill, col, fw) in enumerate([
            (t1_v, C_STOCK, SUB, "500"),
            (t2_v, "url(#violetGrad)", C_VIOLET, "700"),
            (smp_v, "url(#amberGrad)", C_AMBER, "700"),
        ]):
            by = y + 3 + bi * 13
            bw = max(5.0, (val - 30.0) * 2.4)
            parts.append(f'<rect x="772" y="{by}" width="{bw:.1f}" height="10" rx="2.5" fill="{fill}"/>')
            parts.append(f'<text x="{777 + bw:.1f}" y="{by + 8.8}" font-family="{FONT_MONO}" font-size="9.6" font-weight="{fw}" fill="{col}">{val:.1f}%</text>')
        parts.append(f'<text x="1152" y="{y + 25}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.0" font-weight="700" fill="{C_VIOLET}">{esc(note)}</text>')

    parts.append(f'<text x="626" y="507" font-family="{FONT_MONO}" font-size="9.0" fill="{SUB}">1x DGX Spark (GB10, 3-bit experts): LCBv6 sampled = 10/10 Easy, 12/12 Med, 15/18 Hard (-37% tok).</text>')

    # Bottom Strip: 3 Fix & Takeaway Cards (y=536..632)
    cards = [
        (
            32,
            368,
            C_GREEN,
            "11/11 AUDIT FIXES MERGED & PUSHED",
            "A1 neg-LR guard, A2 rms_match anchor_only, A3 RLVR spread,",
            "A5 TP [Q|K|V] slice, A6 symmetric 'stop', A8-A11.",
        ),
        (
            416,
            368,
            C_CYAN,
            "DAY-0 HIBANA SIDECAR CONTRACT: OK",
            "Re-exported default_t2 & default_t3 with v4 keys,",
            "loop_cd_ref='first', loop_cd_omega=0.0, check_loop_sidecar.py.",
        ),
        (
            800,
            368,
            C_VIOLET,
            "DYNAMIC ROUTER + QWEN4-35B 40L WINDOW",
            "Single-server Direct->T=1 / Think->T=2 hits 86.0%-86.9%;",
            "Qwen4-35B adopts L12..27, mixers 15/19/23/27, coda_lora=4.",
        ),
    ]
    for cx, cw, accent, ctitle, l1, l2 in cards:
        parts.append(f'<rect x="{cx}" y="536" width="{cw}" height="96" rx="11" fill="{PANEL}" stroke="{accent}" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx + 15}" y="560" font-family="{FONT_MONO}" font-size="11.0" font-weight="700" fill="{accent}">{esc(ctitle)}</text>')
        parts.append(f'<text x="{cx + 15}" y="585" font-family="{FONT_SANS}" font-size="11.6" fill="{LIGHT}">{esc(l1)}</text>')
        parts.append(f'<text x="{cx + 15}" y="606" font-family="{FONT_SANS}" font-size="11.6" fill="{LIGHT}">{esc(l2)}</text>')

    body_svg = "\n  ".join(parts)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090F1D"/>
      <stop offset="55%" stop-color="#0E172B"/>
      <stop offset="100%" stop-color="#091020"/>
    </linearGradient>
    <radialGradient id="topGlow" cx="25%" cy="0%" r="65%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="cyanGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284C7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="greenGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#D97706"/>
      <stop offset="100%" stop-color="#FBBF24"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bgGrad)"/>
  <rect width="{W}" height="{H}" fill="url(#topGlow)"/>
  <rect x="32" y="22" width="10" height="10" rx="2.5" fill="{C_CYAN}"/>
  <text x="50" y="31" font-family="{FONT_MONO}" font-size="12" font-weight="700" letter-spacing="1.2" fill="{C_CYAN}">OPEN-SOURCE AUDIT &amp; REPLICATION · JASONTITUS/LOOPEDQWEN-NEXT#3</text>
  <rect x="786" y="14" width="382" height="25" rx="12.5" fill="#064E3B" stroke="{C_GREEN}" stroke-width="1.2"/>
  <text x="977" y="30.5" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" letter-spacing="0.5" fill="{C_GREEN}">POST-UPDATE DATA · DEC 4 PATCH + 3-BIT SPARK</text>
  <text x="32" y="64" font-family="{FONT_SANS}" font-size="25.5" font-weight="800" fill="{TEXT}" letter-spacing="-0.4">Looped Qwen3.8-Flash-Next: Post-Fix Audit &amp; 3-Bit DGX Spark Results</text>
  <text x="32" y="90" font-family="{FONT_SANS}" font-size="14.5" fill="{LIGHT}">0/336 headline score shift under symmetric finish_reason == "stop" · +13.3 pp greedy &amp; 92.5% LCBv6 on 1x 3-bit DGX Spark (@tedinoue)</text>
  <line x1="32" y1="104" x2="1168" y2="104" stroke="{BORDER}" stroke-width="1"/>
  {body_svg}
  <text x="32" y="656" font-family="{FONT_MONO}" font-size="11" fill="{SUB}">Weights &amp; Day-0 Hibana/MLX sidecars: huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next · Code &amp; 11 fixes: github.com/jasontitus/loopedqwen-next</text>
</svg>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-dir", action="append", default=[], help="Optional extra output directories for PNG")
    args = ap.parse_args()

    stem = "02_issue3_audit_and_3bit_spark_tweet"
    svg_p = OUT / f"{stem}.svg"
    png_p = OUT / f"{stem}.png"
    svg_p.write_text(build_tweet_svg(), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-z", "2.0", str(svg_p), "-o", str(png_p)], check=True)
    print(f"Rendered {png_p} ({png_p.stat().st_size // 1024} KB)")
    for raw_d in args.extra_dir:
        ed = Path(raw_d)
        if ed.is_dir():
            shutil.copy2(png_p, ed / png_p.name)


if __name__ == "__main__":
    main()
