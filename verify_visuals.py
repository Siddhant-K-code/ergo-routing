"""Verify the blog visuals against styles/theme.json, then write a contact sheet.

Checks the rendered files, not the scripts that made them:
  * every expected chart and screen exists and is at least 1600 px wide,
  * the outer edge of every image is the paper colour, so nothing is clipped,
  * every saturated pixel belongs to the teal family or the terminal warning colour,
  * the text fed to the screen renderer contains no IP address, password or GPU serial.

Usage: uv run -q --with pillow python verify_visuals.py
Writes build/contact-sheet.png (gitignored). Exits 1 on any failure.
"""
from __future__ import annotations

import colorsys
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
THEME = json.loads((HERE / "styles" / "theme.json").read_text())
CHARTS = ["routing-specialists", "routing-probe", "routing-abstraction", "routing-depth", "routing-heatmap",
          "tokenizer-languages", "routing-overlap", "selfhost-decode",
          "agent-leak-timeline", "agent-hidden-tests", "agent-effort", "agent-cache-cost"]
SCREENS = ["gpu", "selftest", "preflight", "monitor", "bench", "probe", "agent-leak"]
MIN_WIDTH = 1600
EDGE = 6
SATURATED = 0.35
# Hue bands (degrees) allowed for saturated pixels: the teal ramp and the terminal warning colour.
ALLOWED_HUES = [(150, 190), (5, 30)]
MAX_OFF_PALETTE = 0.001
SECRETS = [
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "IPv4 address"),
    (re.compile(r"ASIC_SERIAL:\s*(?!\[redacted\])\S+"), "GPU serial"),
    (re.compile(r"passw(?:or)?d\s*[:=]", re.I), "password"),
]


def rgb(hex_colour: str) -> tuple[int, int, int]:
    return tuple(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))


def check_image(path: Path) -> list[str]:
    if not path.exists():
        return ["missing"]
    img = Image.open(path).convert("RGB")
    w, h = img.size
    errors = [] if w >= MIN_WIDTH else [f"width {w}px < {MIN_WIDTH}px"]

    paper = rgb(THEME["colors"]["paper"])
    small = img.resize((w // 2, h // 2), Image.NEAREST)
    sw, sh = small.size
    px = small.load()
    band = EDGE // 2
    edge = [px[x, y] for x in range(sw) for y in (*range(band), *range(sh - band, sh))]
    edge += [px[x, y] for y in range(sh) for x in (*range(band), *range(sw - band, sw))]
    bad_edge = sum(1 for p in edge if max(abs(a - b) for a, b in zip(p, paper)) > 6)
    if bad_edge:
        errors.append(f"{bad_edge} edge pixels differ from paper {THEME['colors']['paper']} (clipped content?)")

    off = total = 0
    data = small.tobytes()
    for i in range(0, len(data), 3):
        p = data[i:i + 3]
        total += 1
        hue, light, sat = colorsys.rgb_to_hls(*(c / 255 for c in p))
        if sat < SATURATED or not 0.12 < light < 0.92:
            continue
        deg = hue * 360
        if not any(lo <= deg <= hi for lo, hi in ALLOWED_HUES):
            off += 1
    if off / total > MAX_OFF_PALETTE:
        errors.append(f"{off / total:.2%} of pixels are saturated and off-palette")
    return errors


def check_screen_text() -> list[str]:
    sys.path.insert(0, str(HERE))
    import render_screens as rs

    errors = []
    for name, src, keep, _ in rs.SCREENS_SPEC:
        text = "\n".join(rs.lines_of(src, keep))
        errors += [f"{name}: {label} in rendered text" for rx, label in SECRETS if rx.search(text)]
    return errors


def contact_sheet(paths: list[Path], out: Path) -> None:
    thumb_w, cols, pad, label_h = 600, 2, 28, 34
    thumbs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        thumbs.append((p.stem, im.resize((thumb_w, round(im.height * thumb_w / im.width)), Image.LANCZOS)))
    rows = [thumbs[i:i + cols] for i in range(0, len(thumbs), cols)]
    heights = [max(t.height for _, t in r) + label_h for r in rows]
    sheet = Image.new("RGB", (cols * thumb_w + (cols + 1) * pad, sum(heights) + (len(rows) + 1) * pad),
                      THEME["colors"]["paper"])
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("Helvetica", 18)
    except OSError:
        font = ImageFont.load_default()
    y = pad
    for row, rh in zip(rows, heights):
        for i, (name, t) in enumerate(row):
            x = pad + i * (thumb_w + pad)
            draw.text((x, y), name, fill=THEME["colors"]["ink"], font=font)
            sheet.paste(t, (x, y + label_h))
            draw.rectangle([x - 1, y + label_h - 1, x + t.width, y + label_h + t.height],
                           outline=THEME["colors"]["rule"])
        y += rh + pad
    out.parent.mkdir(exist_ok=True)
    sheet.save(out)


def main() -> int:
    paths = [HERE / "results" / "charts" / f"{n}.png" for n in CHARTS]
    paths += [HERE / "results" / "screens" / f"{n}.png" for n in SCREENS]
    failures = 0
    for p in paths:
        errors = check_image(p)
        failures += bool(errors)
        print(f"{'FAIL' if errors else 'ok  '} {p.relative_to(HERE)}" + "".join(f"\n     - {e}" for e in errors))
    text_errors = check_screen_text()
    failures += len(text_errors)
    print("ok   screen text has no IP, password or serial" if not text_errors else
          "FAIL screen text\n" + "\n".join(f"     - {e}" for e in text_errors))
    if all(p.exists() for p in paths):
        out = HERE / "build" / "contact-sheet.png"
        contact_sheet(paths, out)
        print(f"wrote {out.relative_to(HERE)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
