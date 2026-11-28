"""Generate the AI Glassbox course map (assets/course-map.svg) shown in the README.

To change the layout or labels, edit PHASES below, then run from the repo root:

    python3 assets/make_course_map.py

Standard library only. Pass a path to write somewhere else.
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

DEFAULT_OUT = Path(__file__).with_name("course-map.svg")

PHASES: list[tuple[str, str | None, list[tuple[str, str]]]] = [
    ("Foundations", None, [
        ("M0", "The Landscape"),
        ("M1", "How We Got Here"),
    ]),
    ("Build the model", "minigpt", [
        ("M2", "Transformer Internals"),
        ("M3", "Pretraining"),
        ("M4", "Post-Training"),
        ("M5", "Inference Serving"),
    ]),
    ("Reason, evaluate, act", "minigpt", [
        ("M6", "Reasoning"),
        ("M7", "Evaluation"),
        ("M8", "Agents"),
        ("M9", "Safety & Security"),
    ]),
    ("Build beyond it", None, [
        ("M10", "Applied Systems"),
        ("M11", "Beyond LLMs"),
    ]),
    ("The industry", None, [
        ("M12", "Compute & Economics"),
        ("M13", "Labs & Ecosystem"),
        ("M14", "Startups"),
    ]),
    ("Society & the future", None, [
        ("M15", "Society & Policy"),
        ("M16", "AGI & ASI"),
        ("M17", "Horizons"),
    ]),
]

W = 1040
SPINE_X = 64
LABEL_X = 92
CARD_X0 = 300
CARD_W = 164
CARD_H = 52
CARD_GAP = 14
ROW_H = 76
TOP = 132

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def build() -> str:
    rows_h = len(PHASES) * ROW_H
    spike_y = TOP + rows_h + 8
    legend_y = spike_y + 64
    H = legend_y + 40
    out: list[str] = []
    a = out.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
      f'font-family="{FONT}" role="img" aria-label="AI Glassbox course map">')
    a('<defs>'
      '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
      '<stop offset="0" stop-color="#0d1326"/><stop offset="1" stop-color="#151a35"/></linearGradient>'
      f'<linearGradient id="spine" gradientUnits="userSpaceOnUse" x1="0" y1="{TOP}" x2="0" y2="{TOP + len(PHASES) * ROW_H + 30}">'
      '<stop offset="0" stop-color="#3fb950"/><stop offset="0.28" stop-color="#58a6ff"/>'
      '<stop offset="1" stop-color="#a371f7"/></linearGradient>'
      '<linearGradient id="title" x1="0" y1="0" x2="1" y2="0">'
      '<stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#b6c3ff"/></linearGradient>'
      '<radialGradient id="glow" cx="0.85" cy="0" r="0.7">'
      '<stop offset="0" stop-color="#6e7bff" stop-opacity="0.22"/>'
      '<stop offset="1" stop-color="#6e7bff" stop-opacity="0"/></radialGradient>'
      '</defs>')
    a(f'<rect width="{W}" height="{H}" rx="18" fill="url(#bg)"/>')
    a(f'<rect width="{W}" height="{H}" rx="18" fill="url(#glow)"/>')
    a(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="18" fill="none" stroke="rgba(255,255,255,0.08)"/>')

    # header
    a(f'<text x="40" y="60" font-size="28" font-weight="700" fill="url(#title)" letter-spacing="-0.5">AI Glassbox</text>')
    a(f'<text x="40" y="88" font-size="14" fill="#8b95b5">The course map · 18 modules · one model built from scratch, then the field around it</text>')

    # spine
    first_y = TOP + CARD_H / 2
    a(f'<line x1="{SPINE_X}" y1="{first_y}" x2="{SPINE_X}" y2="{spike_y + 18}" '
      f'stroke="url(#spine)" stroke-width="2" stroke-linecap="round" opacity="0.7"/>')

    for i, (name, tag, mods) in enumerate(PHASES):
        y = TOP + i * ROW_H
        cy = y + CARD_H / 2
        # station
        a(f'<circle cx="{SPINE_X}" cy="{cy}" r="9" fill="#0d1326" stroke="url(#spine)" stroke-width="2"/>')
        a(f'<text x="{SPINE_X}" y="{cy + 3.5}" font-size="9.5" font-weight="700" fill="#c9d1ff" '
          f'text-anchor="middle" font-family="{MONO}">{i + 1}</text>')
        a(f'<text x="{LABEL_X}" y="{cy + (-2 if tag else 5)}" font-size="15" font-weight="600" fill="#e6edf3">{escape(name)}</text>')
        if tag:
            a(f'<rect x="{LABEL_X}" y="{cy + 7}" width="58" height="17" rx="8.5" fill="rgba(88,166,255,0.14)" stroke="rgba(88,166,255,0.45)"/>')
            a(f'<text x="{LABEL_X + 29}" y="{cy + 19}" font-size="10" fill="#79c0ff" text-anchor="middle" font-family="{MONO}">{tag}</text>')
        # connector from spine label area to cards
        a(f'<line x1="{CARD_X0 - 22}" y1="{cy}" x2="{CARD_X0 + (len(mods) - 1) * (CARD_W + CARD_GAP) + CARD_W / 2}" y2="{cy}" '
          f'stroke="rgba(255,255,255,0.10)" stroke-width="1.5" stroke-dasharray="2 5" stroke-linecap="round"/>')
        for j, (code, title) in enumerate(mods):
            x = CARD_X0 + j * (CARD_W + CARD_GAP)
            a(f'<rect x="{x}" y="{y}" width="{CARD_W}" height="{CARD_H}" rx="11" fill="#121833"/>')
            a(f'<rect x="{x}" y="{y}" width="{CARD_W}" height="{CARD_H}" rx="11" fill="rgba(255,255,255,0.045)" stroke="rgba(255,255,255,0.14)"/>')
            a(f'<text x="{x + 14}" y="{y + 21}" font-size="10.5" font-weight="600" fill="#8b95b5" '
              f'font-family="{MONO}" letter-spacing="0.5">{code}</text>')
            a(f'<text x="{x + 14}" y="{y + 39}" font-size="13" font-weight="500" fill="#e6edf3">{escape(title)}</text>')

    # depth spike
    a(f'<g transform="translate({SPINE_X} {spike_y + 18}) rotate(45)">'
      f'<rect x="-8" y="-8" width="16" height="16" rx="3" fill="#a371f7"/></g>')
    a(f'<circle cx="{SPINE_X}" cy="{spike_y + 18}" r="16" fill="#a371f7" opacity="0.15"/>')
    a(f'<text x="{LABEL_X}" y="{spike_y + 23}" font-size="15" font-weight="600" fill="#d2a8ff">Depth spike</text>')
    a(f'<text x="{LABEL_X + 98}" y="{spike_y + 23}" font-size="13" fill="#8b95b5">'
      f'one module taken three times deeper, ending in a public result</text>')

    # legend
    a(f'<line x1="40" y1="{legend_y - 14}" x2="{W - 40}" y2="{legend_y - 14}" stroke="rgba(255,255,255,0.07)"/>')
    lx = 40
    a(f'<rect x="{lx}" y="{legend_y - 2.5}" width="58" height="17" rx="8.5" fill="rgba(88,166,255,0.14)" stroke="rgba(88,166,255,0.45)"/>')
    a(f'<text x="{lx + 29}" y="{legend_y + 9.5}" font-size="10" fill="#79c0ff" text-anchor="middle" font-family="{MONO}">minigpt</text>')
    a(f'<text x="{lx + 68}" y="{legend_y + 10.5}" font-size="12" fill="#8b95b5">extends one codebase</text>')
    a('</svg>')
    return "\n".join(out)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out.write_text(build() + "\n", encoding="utf-8")
    print(f"Wrote {out}")
