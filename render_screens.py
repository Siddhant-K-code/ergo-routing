"""Render the terminal captures in results/selfhost-1x/captures/ as terminal-window PNGs.

    uv run --with playwright python render_screens.py [--fonts DIR]

Text comes from the captures unchanged, except that ASIC_SERIAL is redacted and compiler warnings are dropped.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

HERE = Path(__file__).parent
CAPTURES = HERE / "results" / "selfhost-1x" / "captures"
SCREENS = HERE / "results" / "screens"
PROMPT = "riftuser@riftvm:~/ergo"

NOISE = re.compile(r"^(W\d{4} |/usr/local/lib/|  warn_once|'CTRL'|WARNING: AMD GPU device)")


def lines_of(name: str, keep=None) -> list[str]:
    out = []
    for line in (CAPTURES / name).read_text().splitlines():
        line = re.sub(r"ASIC_SERIAL: \S+", "ASIC_SERIAL: [redacted]", line)
        if NOISE.match(line):
            continue
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return keep(out) if keep else out


def monitor(lines):
    # The capture repeats the header for each sample; keep one header and the samples.
    header = next(l for l in lines if "TIMESTAMP" in l)
    rows = [l for l in lines if l.strip() and "TIMESTAMP" not in l and not l.startswith("$")]
    return [lines[0], header, *rows]


def bench(lines):
    loaded = [l for l in lines if l.startswith("loaded ")]
    tail = [l for l in lines if l.startswith(("ttft", "decode", "wrote"))]
    shards = [l for l in lines if l.startswith("  loaded")]
    return [shards[0], "  ...", shards[-1], *loaded, *tail]


SCREENS_SPEC = [
    ("gpu", "amd-smi-static.txt", None, "amd-smi static: one AMD Instinct MI350X, 288 GB HBM3E"),
    ("selftest", "selftest.txt", None, "ergo_rocm.py selftest on 2 layers"),
    ("preflight", "preflight.txt", None, "00_preflight.sh: one GPU holds half the model"),
    ("monitor", "amd-smi-monitor.txt", monitor, "amd-smi monitor during the 16-layer benchmark"),
    ("bench", "bench16c.txt", bench, "ergo_rocm.py bench --layers 16 --compile-dequant"),
    ("probe", "routing-probe.txt", None, "routing_probe.py: share of each probe's tokens routed to eight experts"),
]


def colour(line: str) -> str:
    e = html.escape(line)
    if line.startswith("$ "):
        return f'<span class="p">{html.escape(PROMPT)}</span><span class="d">$</span> {e[2:]}'
    e = re.sub(r"^(PASS)", r'<span class="ok">\1</span>', e)
    e = re.sub(r"^(FAIL)", r'<span class="bad">\1</span>', e)
    e = re.sub(r"(SELFTEST PASS|exact=True|finite=True)", r'<span class="ok">\1</span>', e)
    e = re.sub(r"(MARKET_NAME: )(.*)", r'\1<span class="hl">\2</span>', e)
    e = re.sub(r"(\[redacted\])", r'<span class="dim">\1</span>', e)
    e = re.sub(r"(&#x27;total_tok_s&#x27;: [\d.]+|&#x27;prefill_tok_s&#x27;: [\d.]+)", r'<span class="hl">\1</span>', e)
    e = re.sub(r"(100 %|660 W|181508 MB)", r'<span class="hl">\1</span>', e)
    e = re.sub(r"(L\d+/E\d+=0\.[5-9]\d)", r'<span class="hl">\1</span>', e)
    return e


PAGE = """<!doctype html><meta charset="utf-8"><style>
@font-face {{ font-family: Mono; src: url("{mono}"); }}
@font-face {{ font-family: Mono; font-weight: bold; src: url("{mono_bold}"); }}
@font-face {{ font-family: UI; font-weight: 600; src: url("{ui}"); }}
html, body {{ margin: 0; background: #E2E8F0; }}
.wrap {{ display: inline-block; padding: 36px; }}
.win {{ background: #0F172A; border-radius: 12px; box-shadow: 0 18px 40px rgba(15,23,42,.35); overflow: hidden;
        min-width: 760px; }}
.bar {{ background: #1E293B; padding: 11px 16px; display: flex; align-items: center; gap: 8px; }}
.dot {{ width: 12px; height: 12px; border-radius: 50%; }}
.t {{ font: 600 14px UI, sans-serif; color: #94A3B8; margin-left: 14px; }}
pre {{ margin: 0; padding: 18px 22px 22px; font: 14.5px/1.55 Mono, monospace; color: #E2E8F0; white-space: pre; }}
.p {{ color: #5EEAD4; font-weight: bold; }} .d {{ color: #94A3B8; }}
.ok {{ color: #4ADE80; font-weight: bold; }} .bad {{ color: #F87171; font-weight: bold; }}
.hl {{ color: #FDE68A; font-weight: bold; }} .dim {{ color: #64748B; }}
</style><div class="wrap"><div class="win"><div class="bar">
<span class="dot" style="background:#F87171"></span><span class="dot" style="background:#FBBF24"></span>
<span class="dot" style="background:#4ADE80"></span><span class="t">{title}</span></div><pre>{body}</pre></div></div>"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", type=Path, required=True)
    args = p.parse_args(argv)
    from playwright.sync_api import sync_playwright

    SCREENS.mkdir(parents=True, exist_ok=True)
    fonts = args.fonts.resolve()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(device_scale_factor=2)
        for name, src, keep, title in SCREENS_SPEC:
            body = "\n".join(colour(l) for l in lines_of(src, keep))
            doc = PAGE.format(mono=(fonts / "DejaVuSansMono.ttf").as_uri(),
                              mono_bold=(fonts / "DejaVuSansMono-Bold.ttf").as_uri(),
                              ui=(fonts / "SourceSans3-Semibold.ttf").as_uri(), title=html.escape(title), body=body)
            tmp = SCREENS / f".{name}.html"
            tmp.write_text(doc)
            page.goto(tmp.as_uri())
            page.wait_for_load_state("networkidle")
            page.evaluate("document.fonts.ready")
            page.locator(".wrap").screenshot(path=str(SCREENS / f"{name}.png"))
            tmp.unlink()
            print("wrote", SCREENS / f"{name}.png")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
