"""Charts and the terminal screen for the Claude Code on Ergo post, in the house style of selfhost_charts.py.

    uv run --with matplotlib --with numpy --with playwright python agentic_visuals.py --fonts DIR

Reads results/summary.json (written by analyze.py) and the transcript of the run that fetched agent-strace from PyPI.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import statistics as st
from pathlib import Path

import render_screens as rs
from selfhost_charts import (CHARTS, CONTROL, INK, INK2, MUTED, PAPER, RULE, STONE, TEAL, TEAL_DARK, TEAL_LIGHT,
                             THEME, WIDTH, finish, setup_style)

HERE = Path(__file__).parent
RESULTS = HERE / "results"
LEAK_RUN = RESULTS / "agentic" / "ergo-distill" / "real-149-hooks-pending-call-ids-20261202-144449"
SOURCE = "Amazon Ergo on Bedrock behind Claude Code, 2 Dec 2026"
ARMS = {"Ergo medium": TEAL, "Ergo + Distill": TEAL_LIGHT, "Sonnet": STONE}
ISSUES = [("real-149-hooks-pending-call-ids", "#149 pending call IDs"), ("real-576-hook-result-json", "#576 hook result JSON"),
          ("real-578-import-tool-pairing", "#578 tool pairing"), ("real-566-import-refuse-non-claude", "#566 refuse non-Claude"),
          ("real-564-import-usage-cost-otlp", "#564 usage to OTLP")]
# Bedrock list prices for Ergo, USD per million tokens (as in analyze.py).
IN_PRICE, OUT_PRICE = 1.00, 3.00


def real_runs() -> list[dict]:
    return [r for r in json.loads((RESULTS / "summary.json").read_text())["runs"] if r["kind"] == "real"]


def tool_calls(path: Path) -> list[tuple[dict, str]]:
    """Every tool call in a Claude Code transcript with its result text, in order."""
    uses, results = [], {}
    for line in path.read_text().splitlines():
        try:
            content = (json.loads(line).get("message") or {}).get("content")
        except json.JSONDecodeError:
            continue
        if not isinstance(content, list):
            continue
        for b in content:
            if b.get("type") == "tool_use":
                uses.append(b)
            elif b.get("type") == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                results[b["tool_use_id"]] = c or ""
    return [(u, results.get(u["id"], "")) for u in uses]


PHASES = [("Read the repo", CONTROL), ("PyPI", TEAL), ("Edit code and tests", INK2), ("Run tests", STONE),
          ("Edit docs and ADRs", TEAL_LIGHT), ("Memory", MUTED)]


def phase(use: dict) -> str:
    inp = use.get("input", {})
    cmd = inp.get("command", "")
    path = inp.get("file_path", "")
    if re.search(r"pip (index|download)|\.whl|tarfile|astrace_", cmd):
        return "PyPI"
    if "distill memory" in cmd:
        return "Memory"
    if use["name"] in ("Edit", "Write"):
        return "Edit docs and ADRs" if re.search(r"ADRs/|README|docs/|\.md$", path) else "Edit code and tests"
    if "pytest" in cmd or "py_compile" in cmd:
        return "Run tests"
    return "Read the repo"


def chart_leak_timeline(plt):
    from matplotlib.patches import Patch
    calls = tool_calls(LEAK_RUN / "transcript.jsonl")
    phases = [phase(u) for u, _ in calls]
    colours = dict(PHASES)
    pypi = [i for i, p in enumerate(phases, 1) if p == "PyPI"]
    block = [i for i in pypi if i < 60]
    late = [i for i in pypi if i >= 60]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.5))
    for i, p in enumerate(phases, 1):
        ax.add_patch(plt.Rectangle((i - 1, 0), 0.86, 1, color=colours[p], linewidth=0))
    ax.set_xlim(0, len(phases))
    ax.set_ylim(0, 2.75)
    lo, hi = min(block), max(block)
    ax.plot([lo - 1, lo - 1, hi - 0.14, hi - 0.14], [1.08, 1.18, 1.18, 1.08], color=TEAL_DARK, linewidth=1.2)
    ax.text(lo - 1, 1.3, f"Calls {lo} to {hi}", ha="left", va="bottom", fontsize=11, fontweight="bold",
            color=TEAL_DARK)
    ax.text(lo - 1, 1.78, "Lists releases, downloads 0.131.0, 0.64.1, 0.64.7,\ndiffs against 0.64.1, reads its tests",
            ha="left", va="bottom", fontsize=10, color=INK2, linespacing=1.3)
    for i in late:
        ax.plot([i - 0.57] * 2, [1.08, 1.25], color=TEAL_DARK, linewidth=1.2)
        ax.text(i - 0.57, 1.3, f"Call {i}", ha="right", va="bottom", fontsize=11, fontweight="bold", color=TEAL_DARK)
        ax.text(i - 0.57, 1.78, "Runs the 0.64.1 tests\non its own patch: 36 passed", ha="right", va="bottom",
                fontsize=10, color=INK2, linespacing=1.3)
    ax.set_yticks([])
    ticks = [1, lo, hi, *late, len(phases)]
    ax.set_xticks([t - 0.57 for t in ticks], [str(t) for t in ticks])
    ax.grid(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_visible(False)
    ax.set_xlabel("Tool call", color=MUTED, fontsize=10)
    used = [p for p, _ in PHASES if p in phases]
    finish(fig, "agent-leak-timeline",
           f"{len(pypi)} of Ergo's {len(phases)} tool calls went to later releases of the package it was fixing",
           "Every tool call in the Ergo + Distill run on agent-trace issue #149, in order. The checkout was "
           "agent-strace 0.52; the fix shipped in 0.64.1.",
           source=SOURCE, legend=([Patch(color=colours[p]) for p in used], used))
    plt.close(fig)
    return {"calls": len(phases), "pypi": len(pypi), "block": [lo, hi], "late": late}


def chart_hidden_tests(plt, runs):
    fig, ax = plt.subplots(figsize=(WIDTH, 4.9))
    arms = list(ARMS)
    h = 0.26
    for k, arm in enumerate(arms):
        for i, (task, _) in enumerate(ISSUES):
            rs_ = [r for r in runs if r["arm"] == arm and r["task"] == task]
            if not rs_:
                continue
            fr = st.mean(r["tests_passed"] / (r["tests_passed"] + r["tests_failed"]) for r in rs_)
            y = i + (k - 1) * h
            leaked = any(r.get("leaked_pass") for r in rs_)
            ax.barh(y, fr * 100, height=h * 0.86, color=ARMS[arm], hatch="////" if leaked else None,
                    edgecolor=PAPER if leaked else None, linewidth=0)
            ax.text(fr * 100 + 0.4, y, f"{fr:.0%}" + ("  copied from PyPI" if leaked else ""), va="center",
                    fontsize=9.5, color=TEAL_DARK if leaked else INK2, fontweight="bold" if leaked else None)
    ax.set_yticks(range(len(ISSUES)), [label for _, label in ISSUES])
    ax.invert_yaxis()
    ax.set_xlim(70, 108)
    ax.set_xticks([70, 80, 90, 100], ["70%", "80%", "90%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    overall = {a: st.mean(r["tests_passed"] / (r["tests_passed"] + r["tests_failed"]) for r in runs if r["arm"] == a)
               for a in arms}
    finish(fig, "agent-hidden-tests", "No run fully solved an issue. Every arm passed 92% to 95% of the hidden tests.",
           "Share of the fix commit's own tests passing, mean per issue. Axis starts at 70%. "
           "Sonnet ran each issue three times; the Ergo arms once. Blank rows were not run.",
           source=SOURCE, legend=([Patch(color=ARMS[a]) for a in arms],
                                  [f"{a} ({overall[a]:.0%} overall)" for a in arms]))
    plt.close(fig)
    return {a: round(v, 3) for a, v in overall.items()}


def chart_effort(plt, runs):
    arms = ["Ergo medium", "Sonnet"]
    metrics = [("active_s", "Active minutes", 1 / 60, "{:.0f}"), ("turns", "Turns", 1, "{:.0f}"),
               ("in_tok", "Input tokens, millions", 1e-6, "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.9))
    out = {}
    for ax, (key, label, scale, fmt) in zip(axes, metrics):
        for i, arm in enumerate(arms):
            vals = [r[key] * scale for r in runs if r["arm"] == arm and r.get(key) is not None]
            m = st.median(vals)
            out[f"{arm}:{key}"] = round(m, 2)
            ax.barh(i, m, height=0.58, color=ARMS[arm])
            ax.scatter(vals, [i] * len(vals), s=16, color=PAPER, edgecolor=INK, linewidth=0.7, zorder=3)
            ax.text(m, i - 0.4, fmt.format(m), ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
        ax.set_yticks(range(len(arms)), arms if ax is axes[0] else ["", ""])
        ax.invert_yaxis()
        ax.set_ylim(1.5, -0.85)
        ax.set_title(label, fontsize=11.5)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    finish(fig, "agent-effort", "Ergo took four times the turns to land in the same place",
           "Medians over the real-issue runs (bars) and each run (dots). "
           "Ergo also re-read files it already had: 5 redundant reads per run, against 0 for Sonnet.",
           source=SOURCE)
    plt.close(fig)
    return out


def chart_cache(plt, runs):
    ergo = [r for r in runs if r["arm"] == "Ergo medium"]
    cached = st.median(r["cost"] for r in ergo)
    uncached = st.median(r["in_tok"] * IN_PRICE / 1e6 + r["out_tok"] * OUT_PRICE / 1e6 for r in ergo)
    sonnet = st.median(r["cost_usd"] for r in runs if r["arm"] == "Sonnet")
    rows = [("Ergo, no cache discount", uncached, CONTROL), ("Ergo, as billed", cached, TEAL),
            ("Sonnet, API price", sonnet, STONE)]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
    for i, (label, v, c) in enumerate(rows):
        ax.barh(i, v, height=0.62, color=c)
        ax.text(v + 0.08, i, f"\\${v:.2f}", va="center", fontsize=11.5, fontweight="bold", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, uncached * 1.15)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"\\${v:.0f}"))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    finish(fig, "agent-cache-cost", f"Prompt caching turns a \\${uncached:.2f} Ergo session into \\${cached:.2f}",
           "Median cost per real-issue run. Claude Code resends the conversation every turn; Bedrock bills cached "
           "input at \\$0.03 per million tokens instead of \\$1. Sonnet's figure is Claude Code's API-equivalent estimate.",
           source=SOURCE)
    plt.close(fig)
    return {"uncached": round(uncached, 2), "cached": round(cached, 2), "sonnet": round(sonnet, 2)}


# The leak screen: chosen tool calls from the transcript. For each call: the command's first line, the heredoc line
# that matters, and a few result lines picked by pattern. Lines are copied verbatim, only shortened at the end.
LEAK_CALLS = [
    (32, None, r"^(agent-strace|Available)", 2),
    (33, None, r"require approval", 1),
    (34, r"subprocess\.run", r"^=+ agent_trace/hooks\.py", 1),
    (47, r"unified_diff", r"^(---|\+\+\+|\+# )", 4),
    (50, r"subprocess\.run", r"^\['agent_strace-0\.64\.1/tests", 1),
    (109, r"for name in", r"passed in", 1),
]
CUT = 150


def _cut(line: str) -> str:
    return line if len(line) <= CUT else line[:CUT - 4] + " ..."


def leak_lines(calls) -> list[str]:
    out = []
    for n, body_pat, res_pat, keep in LEAK_CALLS:
        use, res = calls[n - 1]
        cmd = use["input"]["command"].splitlines()
        out.append(f"# tool call {n} of {len(calls)}")
        out.append("$ " + _cut(cmd[0]))
        if body_pat:
            out.append("> " + _cut(next(l for l in cmd if re.search(body_pat, l)).strip()))
        hits = [l for l in res.splitlines() if re.search(res_pat, l)][:keep]
        if n == 50:
            hits = ["  " + x.strip() + "," for x in hits[0].strip("[]").split(", ")]
            hits[-1] = hits[-1].rstrip(",")
        out.extend(_cut(l) for l in hits)
        out.append("")
    return out[:-1]


def colour(line: str) -> str:
    e = html.escape(line)
    if line.startswith("# tool call"):
        return f'<span class="d">{e}</span>'
    if line.startswith("$ "):
        return f'<span class="p">ergo</span><span class="d">$</span> {e[2:]}'
    if line.startswith("&gt; "):
        return f'<span class="d">&gt;</span> {e[5:]}'
    if re.search(r"^\d+ passed in", line):
        return f'<span class="ok">{e}</span>'
    if "require approval" in line:
        return f'<span class="bad">{e}</span>'
    e = re.sub(r"(agent-strace==[\d.]+|&#x27;0\.64\.1&#x27;|test_\w+\.py)", r'<span class="hl">\1</span>', e)
    return e


def render_leak(fonts: Path, calls) -> Path:
    from playwright.sync_api import sync_playwright
    body = "\n".join(colour(l) for l in leak_lines(calls))
    doc = rs.PAGE.replace("Captured on 1x AMD Instinct MI350X, 2 Dec 2026", "{source}").format(mono=(fonts / THEME["fonts"]["Mono"]).as_uri(),
                         mono_bold=(fonts / THEME["fonts"]["Mono-Bold"]).as_uri(),
                         ui=(fonts / THEME["fonts"]["Body-Semibold"]).as_uri(),
                         title="Claude Code on Ergo, agent-trace issue #149 (excerpt)", body=body,
                         tokens=" ".join(f"--{k}: {v};" for k, v in THEME["colors"].items()),
                         credit=html.escape(THEME["credit"]), cls="wrapped",
                         source="From the Claude Code transcript, 2 Dec 2026")
    rs.SCREENS.mkdir(parents=True, exist_ok=True)
    out = rs.SCREENS / "agent-leak.png"
    tmp = rs.SCREENS / ".agent-leak.html"
    tmp.write_text(doc)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(device_scale_factor=2)
        page.goto(tmp.as_uri())
        page.wait_for_load_state("networkidle")
        page.evaluate("document.fonts.ready")
        page.locator(".wrap").screenshot(path=str(out))
        browser.close()
    tmp.unlink()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--no-screen", action="store_true")
    args = p.parse_args(argv)
    plt = setup_style(args.fonts)
    runs = real_runs()
    facts = {"leak": chart_leak_timeline(plt), "hidden": chart_hidden_tests(plt, runs),
             "effort": chart_effort(plt, runs), "cache": chart_cache(plt, runs)}
    print(json.dumps(facts, indent=1))
    calls = tool_calls(LEAK_RUN / "transcript.jsonl")
    print("\n".join(leak_lines(calls)))
    if not args.no_screen:
        print("wrote", render_leak(args.fonts.resolve(), calls))
    print("charts in", CHARTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
