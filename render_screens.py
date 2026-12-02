"""Render the terminal captures in results/selfhost-1x/captures/ as terminal-window PNGs.

    uv run --with playwright python render_screens.py [--fonts DIR]

Text comes from the captures unchanged, except that ASIC_SERIAL is redacted and compiler warnings are dropped.
"""

from __future__ import annotations

import argparse
import html
import json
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

# Screens whose long lines wrap. Tables (probe, monitor) keep their columns.
WRAP = {"selftest", "bench"}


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


# Tokens come from styles/theme.json, shared with selfhost_charts.py.
THEME = json.loads((HERE / "styles" / "theme.json").read_text())
PAGE = """<!doctype html><meta charset="utf-8"><style>
@font-face {{ font-family: Mono; src: url("{mono}"); }}
@font-face {{ font-family: Mono; font-weight: bold; src: url("{mono_bold}"); }}
@font-face {{ font-family: UI; font-weight: 600; src: url("{ui}"); }}
:root {{ {tokens} }}
html, body {{ margin: 0; background: var(--paper); }}
.wrap {{ display: inline-block; padding: 34px 36px 22px; }}
.win {{ background: var(--term_bg); border-radius: 10px; overflow: hidden; min-width: 760px;
        box-shadow: 0 1px 0 rgba(27,26,23,.08), 0 16px 36px rgba(60,50,35,.22); }}
.bar {{ background: var(--term_bar); padding: 11px 16px; display: flex; align-items: center; gap: 8px;
        border-bottom: 1px solid var(--term_line); }}
.dot {{ width: 12px; height: 12px; border-radius: 50%; background: var(--ink2); }}
.t {{ font: 600 14px UI, sans-serif; color: var(--stone); margin-left: 14px; }}
pre {{ margin: 0; padding: 18px 22px 22px; font: 14.5px/1.55 Mono, monospace; color: var(--term_text);
       white-space: pre; }}
.p, .ok {{ color: var(--term_accent); font-weight: bold; }} .d {{ color: var(--muted); }}
.bad {{ color: var(--term_warn); font-weight: bold; }} .dim {{ color: var(--term_dim); }}
/* A halo instead of padding, so highlighted cells keep the monospace column grid. */
.hl {{ color: var(--term_bg); background: var(--term_accent); font-weight: bold; border-radius: 2px;
       box-shadow: 0 0 0 2px var(--term_accent); }}
/* Long log lines wrap like a terminal does, so the capture stays readable in a 72rem column. */
.wrapped {{ max-width: 1100px; }} .wrapped pre {{ white-space: pre-wrap; overflow-wrap: anywhere; }}
.foot {{ display: flex; justify-content: space-between; font: 600 14px UI, sans-serif; color: var(--muted);
         margin-top: 16px; padding-top: 10px; border-top: 1px solid var(--rule); }}
.foot b {{ color: var(--ink); }}
</style><div class="wrap"><div class="win {cls}"><div class="bar">
<span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="t">{title}</span></div>
<pre>{body}</pre></div><div class="foot"><b>{credit}</b><span>Captured on 1x AMD Instinct MI350X, 2 Dec 2026</span></div></div>"""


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
            doc = PAGE.format(mono=(fonts / THEME["fonts"]["Mono"]).as_uri(),
                              mono_bold=(fonts / THEME["fonts"]["Mono-Bold"]).as_uri(),
                              ui=(fonts / THEME["fonts"]["Body-Semibold"]).as_uri(), title=html.escape(title), body=body,
                              tokens=" ".join(f"--{k}: {v};" for k, v in THEME["colors"].items()),
                              credit=html.escape(THEME["credit"]), cls="wrapped" if name in WRAP else "")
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
