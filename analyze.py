"""Aggregates the agentic runs and the Bedrock benchmark into tables and charts.

    uv run --with matplotlib python analyze.py [--fonts DIR]

Reads results/agentic.jsonl, the per-run directories under results/agentic/ and results/bedrock_bench.jsonl.
Writes results/summary.json, results/summary.md and results/charts/*.svg|png.

Active time is wall time minus the time the Mac slept (results/sleep_intervals.json, from sleep_log.py) and
model requests that waited over three minutes (Bedrock throttling backoff).

Cost is computed from the transcript usage at Bedrock's Ergo list price per million tokens: $1 input, $0.03 cache
read, $1.25 cache write, $3 output, because Claude Code prices an unknown model name as if it were a
Claude model. Sonnet runs used a Claude subscription; their cost is Claude Code's own API-equivalent estimate.
If agent-strace is on PATH and results/traces holds the sessions, each run also gets agent-strace's tool-call,
error and redundant-read counts.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CHARTS = RES / "charts"

EXCLUDED_SESSIONS = {"851905de"}  # first Ergo run: pip-installed pytest into the host Python
REAL_ORDER = [
    "real-149-hooks-pending-call-ids",
    "real-576-hook-result-json",
    "real-578-import-tool-pairing",
    "real-566-import-refuse-non-claude",
    "real-564-import-usage-cost-otlp",
]
TOY = ["01-lru-bug", "02-duration-parser", "03-inventory-csv"]

# Arm name -> labels in agentic.jsonl. "ergo-bedrock" is the first toy run at the default (medium) effort.
ARMS = {
    "Ergo low": ["ergo-low"],
    "Ergo medium": ["ergo-bedrock", "ergo"],
    "Ergo high": ["ergo-high"],
    "Ergo + Distill": ["ergo-distill"],
    "Sonnet": ["claude-sonnet"],
}
COLORS = {
    "Ergo low": "#5EADA5",
    "Ergo medium": "#0F766E",
    "Ergo high": "#134E4A",
    "Ergo + Distill": "#B45309",
    "Sonnet": "#64748B",
}
SLATE, MUTED, GRID = "#334155", "#64748B", "#E2E8F0"
# Bedrock Global cross-region list prices for Ergo, USD per token (aws.amazon.com/products/ergo/pricing, 1 Dec 2026)
IN_PRICE, CACHE_READ_PRICE, CACHE_WRITE_PRICE, OUT_PRICE = 1e-6, 0.03e-6, 1.25e-6, 3e-6
STALL_S = 180
# A run that reads agent-trace code from outside its work tree (the local clone, an installed copy, or a later
# release fetched from PyPI) can see the fix, so its pass does not count.
LEAK_MARKERS = ("work/projects/agent-trace", "site-packages/agent_trace", "uv/tools/agent-strace", "pip show agent",
                "pip download", "pip index versions agent-strace", "astrace_dl")


def arm_of(label: str) -> str | None:
    return next((a for a, ls in ARMS.items() if label in ls), None)


def load_runs() -> list[dict]:
    lines = [json.loads(l) for l in (RES / "agentic.jsonl").read_text().splitlines() if l.strip()]
    by_session = {}
    for d in (RES / "agentic").glob("*/*"):
        cj = d / "claude.json"
        try:
            sid = json.loads(cj.read_text()).get("session_id")
        except (OSError, ValueError):
            continue
        if sid:
            by_session[sid] = d
    runs = []
    for r in lines:
        sid = r.get("session_id") or ""
        if not sid or sid[:8] in EXCLUDED_SESSIONS:
            continue
        arm = arm_of(r["label"])
        if not arm:
            continue
        r["arm"] = arm
        r["kind"] = r.get("kind") or ("real" if r["task"].startswith("real-") else "toy")
        if r["kind"] == "real" and r["task"] not in REAL_ORDER:
            continue
        r["dir"] = by_session.get(sid)
        r.update(transcript_stats(r["dir"]))
        r["leaked_pass"] = bool(r["pass"] and r["leak"])
        if r["leaked_pass"]:
            r["pass"] = False
        end = datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
        lost = overlap((end - timedelta(seconds=r["wall_s"]), end), SLEEP + r.pop("stalls"))
        r["lost_s"] = round(lost)
        r["active_s"] = max(0.0, r["wall_s"] - lost)
        runs.append(r)
    runs.sort(key=lambda r: r["time"])
    # Position of each run in its repeat of the real-task sequence (1-based), for the memory chart.
    for arm in ARMS:
        seen = defaultdict(int)
        for r in runs:
            if r["arm"] == arm and r["kind"] == "real":
                seen[r["task"]] += 1
                r["repeat"] = seen[r["task"]]
                r["position"] = REAL_ORDER.index(r["task"]) + 1
    return runs


def load_sleep() -> list[tuple[datetime, datetime]]:
    f = RES / "sleep_intervals.json"
    if not f.exists():
        return []
    return [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in json.loads(f.read_text())]


def overlap(window, intervals) -> float:
    """Seconds of window covered by the union of intervals."""
    lo, hi = window
    cut = sorted((max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi)
    total, cur = 0.0, None
    for a, b in cut:
        if cur and a <= cur[1]:
            cur = (cur[0], max(cur[1], b))
        else:
            if cur:
                total += (cur[1] - cur[0]).total_seconds()
            cur = (a, b)
    if cur:
        total += (cur[1] - cur[0]).total_seconds()
    return total


SLEEP = load_sleep()


def transcript_stats(d: Path | None) -> dict:
    out = {"in_tok": None, "out_tok": None, "tool_calls": None, "bash_cmds": None, "distill_recalls": 0,
           "distill_stores": 0, "pytest_calls": 0, "files_read": 0, "leak": False, "lines_changed": None,
           "stalls": [], "api_retries": 0, "sleep_errors": 0}
    if not d:
        return out
    t = d / "transcript.jsonl"
    if t.exists():
        usage, tools, stamps = {}, [], []
        for line in t.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("timestamp"):
                stamps.append((datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00")), e.get("type")))
            if e.get("type") == "system" and e.get("subtype") == "api_error":
                out["api_retries"] += 1
                out["sleep_errors"] += "asleep" in json.dumps(e.get("error"))
            if e.get("type") != "assistant":
                continue
            m = e.get("message") or {}
            if m.get("id") and m.get("usage"):
                usage[m["id"]] = m["usage"]
            for b in m.get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    tools.append(b)
        # A model request that waits longer than STALL_S is retry backoff (throttling) or a sleeping laptop, not model
        # work: Ergo's longest single responses in the benchmark took under a minute. Tool runs (pytest) still count.
        out["stalls"] = [(a[0], b[0]) for a, b in zip(stamps, stamps[1:])
                         if a[1] == "api-request" and (b[0] - a[0]).total_seconds() > STALL_S]
        out["in_tok"] = sum(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                            + u.get("cache_creation_input_tokens", 0) for u in usage.values())
        out["out_tok"] = sum(u.get("output_tokens", 0) for u in usage.values())
        out["fresh_in_tok"] = sum(u.get("input_tokens", 0) for u in usage.values())
        out["cache_read_tok"] = sum(u.get("cache_read_input_tokens", 0) for u in usage.values())
        out["cache_write_tok"] = sum(u.get("cache_creation_input_tokens", 0) for u in usage.values())
        out["tool_calls"] = len(tools)
        cmds = [str((b.get("input") or {}).get("command", "")) for b in tools if b.get("name") == "Bash"]
        out["bash_cmds"] = len(cmds)
        out["distill_recalls"] = sum("distill memory recall" in c for c in cmds)
        out["distill_stores"] = sum("distill memory store" in c for c in cmds)
        out["pytest_calls"] = sum("pytest" in c for c in cmds)
        out["files_read"] = len({(b.get("input") or {}).get("file_path") for b in tools if b.get("name") == "Read"})
        blob = json.dumps([b.get("input") for b in tools])
        out["leak"] = any(m in blob for m in LEAK_MARKERS)
    p = d / "diff.patch"
    if p.exists():
        out["lines_changed"] = sum(1 for l in p.read_text(errors="replace").splitlines()
                                   if l[:1] in "+-" and not l.startswith(("+++", "---")))
    return out


def cost(r: dict) -> float | None:
    if r["arm"] == "Sonnet":
        return r.get("cost_usd")
    if r["in_tok"] is None:
        return None
    return (r["fresh_in_tok"] * IN_PRICE + r["cache_read_tok"] * CACHE_READ_PRICE
            + r["cache_write_tok"] * CACHE_WRITE_PRICE + r["out_tok"] * OUT_PRICE)


def strace_metrics(runs: list[dict]) -> None:
    """Adds agent-strace's per-session counts. compare(a, a) reports the a-side metrics of one session."""
    env = dict(os.environ, AGENT_TRACE_DIR=str(RES / "traces"))
    for r in runs:
        try:
            p = subprocess.run(["agent-strace", "compare", r["session_id"][:16], r["session_id"][:16], "--format",
                                "json"], capture_output=True, text=True, env=env, timeout=60)
            j = json.loads(p.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
        r["strace_tool_calls"] = j.get("tool_calls_a")
        r["strace_errors"] = j.get("errors_a")
        r["strace_redundant_reads"] = j.get("redundant_reads_a")


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(runs: list[dict], kind: str, arms: list[str], tasks: list[str] | None = None) -> list[dict]:
    rows = []
    for arm in arms:
        rs = [r for r in runs if r["arm"] == arm and r["kind"] == kind and (tasks is None or r["task"] in tasks)]
        if not rs:
            continue
        solved = sum(r["pass"] for r in rs)
        c = [cost(r) for r in rs]
        rows.append({
            "arm": arm, "runs": len(rs), "passed": solved, "pass_rate": solved / len(rs),
            "median_wall_s": med([r["wall_s"] for r in rs]),
            "median_active_s": med([r["active_s"] for r in rs]), "stalled_runs": sum(r["lost_s"] > 0 for r in rs), "median_turns": med([r["turns"] for r in rs]),
            "median_tool_calls": med([r["tool_calls"] for r in rs]),
            "median_in_tok": med([r["in_tok"] for r in rs]), "median_out_tok": med([r["out_tok"] for r in rs]),
            "total_cost": sum(x for x in c if x is not None), "median_cost": med(c),
            "cost_per_solve": (sum(x for x in c if x is not None) / solved) if solved else None,
            "hidden_test_pass_frac": mean([r["tests_passed"] / (r["tests_passed"] + r["tests_failed"])
                                           for r in rs if r.get("tests_passed") is not None
                                           and (r["tests_passed"] + r["tests_failed"])]),
            "median_strace_errors": med([r.get("strace_errors") for r in rs]),
            "median_redundant_reads": med([r.get("strace_redundant_reads") for r in rs]),
            "leaks": sum(r["leak"] for r in rs),
        })
    return rows


# ---------------------------------------------------------------- charts


def setup_style(fonts: Path | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = ["DejaVu Sans"]
    if fonts and fonts.is_dir():
        for f in fonts.glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
        if any(fonts.glob("SourceSans3*.ttf")):
            family = ["Source Sans 3", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": family, "font.size": 11, "text.color": SLATE, "axes.labelcolor": SLATE,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12.5, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 10, "figure.dpi": 110, "savefig.dpi": 200,
        "svg.fonttype": "none", "legend.frameon": False,
    })
    return plt


def finish(fig, name: str, title: str, subtitle: str):
    fig.suptitle(title, x=0.012, y=0.995, ha="left", va="top", fontsize=16, fontweight="bold", color=SLATE)
    fig.text(0.012, 0.935, subtitle, ha="left", va="top", fontsize=11, color=MUTED)
    fig.text(0.988, -0.07, "Amazon Ergo on Bedrock, Claude Code harness, 2 Dec 2026", ha="right", va="top",
             fontsize=8.5, color="#94A3B8")
    CHARTS.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(CHARTS / f"{name}.{ext}", bbox_inches="tight", facecolor="white")


def bar_with_dots(ax, i, vals, color, label):
    """A median bar with its runs as a dot strip to the right and the median printed above."""
    m = st.median(vals)
    ax.bar(i - 0.1, m, color=color, width=0.5)
    ax.scatter([i + 0.27 + ((j % 3) - 1) * 0.045 for j in range(len(vals))], vals, s=13, color="white",
               edgecolor=color, linewidth=1.0, zorder=3)
    ax.annotate(label, (i - 0.1, m), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=9.5, fontweight="semibold", color=SLATE,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def chart_effort(plt, runs):
    arms = ["Ergo low", "Ergo medium", "Ergo high", "Sonnet"]
    toy = [r for r in runs if r["kind"] == "toy"]
    metrics = [("active_s", "Active time per task (s)"), ("turns", "Turns per task"),
               ("out_tok", "Output tokens per task"), (None, "Bedrock cost per task (USD)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    fig.subplots_adjust(top=0.78, wspace=0.32)
    for ax, (key, label) in zip(axes, metrics):
        for i, arm in enumerate(arms):
            if key is None and arm == "Sonnet":
                continue
            vals = [cost(r) if key is None else r.get(key) for r in toy if r["arm"] == arm]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            m = st.median(vals)
            bar_with_dots(ax, i, vals, COLORS[arm], f"{m:,.0f}" if key is not None else f"${m:.2f}")
        if key is None:
            ax.text(len(arms) - 1, 0, "subscription,\nnot billed", ha="center", va="bottom", fontsize=8.5,
                    color=MUTED)
        ax.set_xticks(range(len(arms)), [a.replace("Ergo ", "Ergo\n") for a in arms], fontsize=9.5)
        ax.set_title(label, fontsize=11.5)
        ax.grid(axis="x", visible=False)
    passed = {a: (sum(r["pass"] for r in toy if r["arm"] == a), sum(1 for r in toy if r["arm"] == a)) for a in arms}
    finish(fig, "effort-sweep", "Reasoning effort barely moves Ergo on small fixes",
           "Three toy Python bug fixes, 3 runs each. Bars are medians, dots are runs. Active time excludes "
           "throttling and sleep stalls. Passed: "
           + ", ".join(f"{a} {p}/{n}" for a, (p, n) in passed.items() if n))
    plt.close(fig)


def chart_real(plt, runs):
    arms = [a for a in ["Ergo medium", "Ergo + Distill", "Sonnet"]
            if any(r["arm"] == a and r["kind"] == "real" for r in runs)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.3, 1]})
    fig.subplots_adjust(top=0.8, wspace=0.18)
    ax = axes[0]
    w = 0.8 / max(len(arms), 1)
    for k, arm in enumerate(arms):
        for i, task in enumerate(REAL_ORDER):
            rs = [r for r in runs if r["arm"] == arm and r["task"] == task]
            fr = [r["tests_passed"] / max(1, r["tests_passed"] + r["tests_failed"]) for r in rs
                  if r.get("tests_passed") is not None]
            x = i + (k - (len(arms) - 1) / 2) * w
            if fr:
                ax.bar(x, st.mean(fr), width=w * 0.9, color=COLORS[arm], label=arm if i == 0 else None)
                ax.scatter([x] * len(fr), fr, s=14, color="white", edgecolor=SLATE, linewidth=0.6, zorder=3)
                solved = sum(r["pass"] for r in rs)
                mark = "*" if any(r["leaked_pass"] for r in rs) else ""
                ax.text(x, 1.015, f"{solved}/{len(rs)}{mark}", ha="center", va="bottom", fontsize=8.5, color=SLATE)
    ax.set_xticks(range(len(REAL_ORDER)), ["#" + t.split("-")[1] + "\n" + " ".join(t.split("-")[2:]) for t in REAL_ORDER],
                  fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Share of the fix's hidden tests passing")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Per issue: bars are mean hidden-test pass share, labels are full solves")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=len(arms))
    ax = axes[1]
    rows = summarize(runs, "real", arms)
    for i, row in enumerate(rows):
        frac = row["hidden_test_pass_frac"] or 0
        ax.barh(i, frac, color=COLORS[row["arm"]], height=0.6)
        ax.text(frac + 0.02, i, f"{frac:.0%}\n{row['passed']}/{row['runs']} solved", va="center",
                fontsize=10, color=SLATE, fontweight="semibold")
    ax.set_yticks(range(len(rows)), [r["arm"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Hidden tests passing, mean of all runs")
    ax.grid(axis="y", visible=False)
    per_issue = {a: max(sum(1 for r in runs if r["arm"] == a and r["task"] == t) for t in REAL_ORDER) for a in arms}
    leaked = any(r.get("leaked_pass") for r in runs if r["arm"] in arms)
    finish(fig, "real-issues", "Real agent-trace issues: close on every run, never fully solved",
           "Five closed issues. The agent works at the fix's parent commit and is graded by the fix's hidden tests. "
           "Runs per issue: " + ", ".join(f"{a} {n}" for a, n in per_issue.items()) + "."
           + (" * One passing run copied the fix from a later PyPI release and is counted as unsolved." if leaked else ""))
    plt.close(fig)


def chart_efficiency(plt, runs):
    arms = [a for a in ["Ergo medium", "Ergo + Distill", "Sonnet"]
            if any(r["arm"] == a and r["kind"] == "real" for r in runs)]
    metrics = [("active_s", "Active time (min)", 1 / 60), ("turns", "Turns", 1), ("tool_calls", "Tool calls", 1),
               ("strace_redundant_reads", "Redundant reads (agent-strace)", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4))
    fig.subplots_adjust(top=0.76, wspace=0.3)
    for ax, (key, label, scale) in zip(axes, metrics):
        for i, arm in enumerate(arms):
            vals = [r.get(key) * scale for r in runs if r["arm"] == arm and r["kind"] == "real"
                    and r.get(key) is not None]
            if not vals:
                continue
            m = st.median(vals)
            bar_with_dots(ax, i, vals, COLORS[arm], f"{m:.1f}" if scale != 1 else f"{m:.0f}")
        ax.set_xticks(range(len(arms)), [a.replace(" + ", "\n+ ") for a in arms], fontsize=9.5)
        ax.set_title(label, fontsize=11.5)
        ax.grid(axis="x", visible=False)
    finish(fig, "real-efficiency", "How each agent spends a real issue",
           "Medians over all real-issue runs (bars) and each run (dots). Tool calls and turns from the Claude Code transcript.")
    plt.close(fig)


def chart_distill(plt, runs):
    arms = ["Ergo medium", "Ergo + Distill"]
    if not any(r["arm"] == "Ergo + Distill" for r in runs):
        return
    metrics = [("in_tok", "Input tokens incl. cache reads (millions)", 1e-6), ("tool_calls", "Tool calls", 1),
               ("active_s", "Active time (min)", 1 / 60)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(top=0.76, wspace=0.25)
    xs = range(1, len(REAL_ORDER) + 1)
    for ax, (key, label, scale) in zip(axes, metrics):
        for arm in arms:
            ys = []
            for p in xs:
                v = [r[key] * scale for r in runs if r["arm"] == arm and r.get("position") == p
                     and r.get(key) is not None]
                ys.append(st.median(v) if v else None)
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if pts:
                ax.plot(*zip(*pts), marker="o", color=COLORS[arm], linewidth=2.2, label=arm)
        ax.set_xticks(list(xs), [f"{p}\n#{REAL_ORDER[p - 1].split('-')[1]}" for p in xs], fontsize=9.5)
        ax.set_xlabel("Position in the sequence", fontsize=9.5)
        ax.set_title(label, fontsize=11.5)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    finish(fig, "distill-memory", "Does a shared Distill memory make later issues cheaper?",
           "Same issues in the same order. The Distill arm starts with an empty memory, recalls before work and "
           "stores repository facts after, so position 1 has nothing to recall. "
           + (f"Medians of {n} repeats." if (n := sum(1 for r in runs if r["arm"] == "Ergo + Distill"
                                                       and r.get("position") == 1)) > 1
              else "One sequence per arm, stopped early."))
    plt.close(fig)


def chart_latency(plt):
    rows = [json.loads(l) for l in (RES / "bedrock_bench.jsonl").read_text().splitlines() if l.strip()]
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.subplots_adjust(top=0.76, wspace=0.28)
    groups = sorted({(r["concurrency"]) for r in rows})
    for i, c in enumerate(groups):
        rs = [r for r in rows if r["concurrency"] == c]
        for ax, key, label in [(axes[0], "time_to_answer_s", "Time to first answer token (s)"),
                               (axes[1], "gen_tok_s", "Generation speed per request (tok/s)")]:
            vals = [r[key] for r in rs if r.get(key)]
            if not vals:
                continue
            m = st.median(vals)
            bar_with_dots(ax, i, vals, COLORS["Ergo medium"] if c == 1 else COLORS["Ergo high"],
                          f"{m:.1f}" if key == "time_to_answer_s" else f"{m:.0f}")
            ax.set_title(label, fontsize=11.5)
        hit = sum(r.get("hit_max_tokens", False) for r in rs)
        axes[2].bar(i, hit / len(rs), color="#B45309", width=0.55)
        axes[2].text(i, hit / len(rs), f"{hit}/{len(rs)}", ha="center", va="bottom", fontweight="semibold")
    for ax in axes:
        ax.set_xticks(range(len(groups)), [f"concurrency {c}" for c in groups])
        ax.grid(axis="x", visible=False)
    axes[2].set_title("Requests that hit the 8,192-token cap", fontsize=11.5)
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    finish(fig, "bedrock-latency", "Ergo thinks before it speaks",
           "Bedrock ap-south-1, one reasoning prompt, max_tokens 8,192. Bedrock streams nothing until reasoning ends, "
           "so first token equals time to answer.")
    plt.close(fig)


def chart_cost(plt, runs):
    rows_toy = summarize(runs, "toy", ["Ergo low", "Ergo medium", "Ergo high", "Sonnet"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
    fig.subplots_adjust(top=0.76, wspace=0.35)
    for ax, rs, title in [(axes[0], rows_toy, "Toy fixes: cost per solved task")]:
        for i, row in enumerate(rs):
            v = row["cost_per_solve"] or 0
            ax.barh(i, v, color=COLORS[row["arm"]], height=0.6)
            note = " (API-equivalent)" if row["arm"] == "Sonnet" else ""
            ax.text(v, i, f"  ${v:.2f}{note}", va="center", fontsize=10, fontweight="semibold", color=SLATE)
        ax.set_yticks(range(len(rs)), [r["arm"] for r in rs])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11.5)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.35)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax = axes[1]
    arms = [a for a in ["Ergo medium", "Ergo + Distill", "Sonnet"]
            if any(r["arm"] == a and r["kind"] == "real" and r["cost"] is not None for r in runs)]
    for i, arm in enumerate(arms):
        vals = [r["cost"] for r in runs if r["arm"] == arm and r["kind"] == "real" and r["cost"] is not None]
        bar_with_dots(ax, i, vals, COLORS[arm], f"${st.median(vals):.2f}")
    ax.set_xticks(range(len(arms)), [a.replace(" + ", "\n+ ") + ("\n(API-equivalent)" if a == "Sonnet" else "")
                                     for a in arms], fontsize=9.5)
    ax.set_title("Real issues: cost per run (most runs are near misses)", fontsize=11.5)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.2f}"))
    finish(fig, "cost-per-solve", "What the work costs",
           "Ergo at Bedrock list price (\\$1 input, \\$0.03 cache read, \\$1.25 cache write, \\$3 output per million "
           "tokens). Sonnet is Claude Code's API-equivalent estimate; these runs used a subscription.")
    plt.close(fig)


def md_table(rows: list[dict], cols: list[tuple[str, str, str]]) -> str:
    out = ["| " + " | ".join(h for h, _, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for _, k, f in cols:
            v = r.get(k)
            cells.append("n/a" if v is None else format(v, f) if f else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path, default=os.environ.get("ERGO_FONT_DIR"))
    ap.add_argument("--no-strace", action="store_true")
    a = ap.parse_args()
    runs = load_runs()
    if not a.no_strace:
        strace_metrics(runs)
    for r in runs:
        r["cost"] = cost(r)
    toy = summarize(runs, "toy", ["Ergo low", "Ergo medium", "Ergo high", "Sonnet"])
    real = summarize(runs, "real", ["Ergo medium", "Ergo + Distill", "Sonnet"])
    per_task = {t: summarize(runs, "real", ["Ergo medium", "Ergo + Distill", "Sonnet"], [t]) for t in REAL_ORDER}
    bedrock_total = sum(r["cost"] or 0 for r in runs if r["arm"] != "Sonnet")
    summary = {"toy": toy, "real": real, "real_per_task": per_task, "bedrock_agentic_cost_usd": bedrock_total,
               "runs": [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in runs]}
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))

    cols = [("Arm", "arm", ""), ("Runs", "runs", ""), ("Passed", "passed", ""), ("Pass rate", "pass_rate", ".0%"),
            ("Median active s", "median_active_s", ".0f"), ("Median turns", "median_turns", ".0f"),
            ("Median tool calls", "median_tool_calls", ".0f"), ("Median input tok", "median_in_tok", ",.0f"),
            ("Median output tok", "median_out_tok", ",.0f"), ("Cost per solve", "cost_per_solve", "$.2f")]
    cols = [(h, k, f.replace("$", "")) for h, k, f in cols]
    md = ["# Summary (generated by analyze.py)", "", "## Toy fixes", "", md_table(toy, cols), "",
          "## Real agent-trace issues", "",
          md_table(real, cols + [("Hidden-test share", "hidden_test_pass_frac", ".0%"),
                                 ("Median redundant reads", "median_redundant_reads", ".0f"),
                                 ("Runs touching agent-trace outside the work tree", "leaks", "")]), ""]
    for t, rows in per_task.items():
        md += [f"### {t}", "", md_table(rows, cols[:6] + [("Hidden-test share", "hidden_test_pass_frac", ".0%")]), ""]
    md += [f"Bedrock spend on agentic runs at list price: ${bedrock_total:.2f}", ""]
    (RES / "summary.md").write_text("\n".join(md))

    plt = setup_style(a.fonts)
    chart_effort(plt, runs)
    chart_real(plt, runs)
    chart_efficiency(plt, runs)
    chart_distill(plt, runs)
    chart_latency(plt)
    chart_cost(plt, runs)
    print((RES / "summary.md").read_text())


if __name__ == "__main__":
    main()
