"""Charts for the self-hosted MI350X runs: expert routing and the layer benchmarks.

    uv run --with matplotlib --with numpy python selfhost_charts.py [--fonts DIR]

Reads results/routing/routing.json (routing_map.py), results/routing/probe.json (routing_probe.py) and
results/selfhost-1x/bench-1x-*.json (ergo_rocm.py bench).
Writes results/routing/summary.json and results/charts/{routing-*,selfhost-*}.svg|png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CHARTS = HERE / "results" / "charts"
ROUTING = HERE / "results" / "routing"
BENCH = HERE / "results" / "selfhost-1x"
# House style lives in styles/theme.json (shared with render_screens.py): Source Sans 3 on the paper colour of
# siddhantkhare.com, warm neutrals, one teal accent for the finding. Flat fills only.
THEME = json.loads((HERE / "styles" / "theme.json").read_text())
_C = THEME["colors"]
PAPER, INK, INK2, MUTED = _C["paper"], _C["ink"], _C["ink2"], _C["muted"]
GRID, RULE, CONTROL, STONE, TRACK = _C["grid"], _C["rule"], _C["control"], _C["stone"], _C["track"]
TEAL, TEAL_DARK, TEAL_MID, TEAL_LIGHT, TEAL_WASH = (_C["teal"], _C["teal_dark"], _C["teal_mid"],
                                                    _C["teal_light"], _C["teal_wash"])
SLATE = INK
LABELS = {"english": "English", "hindi": "Hindi", "japanese": "Japanese", "chinese": "Chinese",
          "python": "Python", "maths": "LaTeX maths", "json": "JSON tool calls"}
SOURCE = "Amazon Ergo, 16 of 64 layers on 1x AMD Instinct MI350X, 2 Dec 2026"
CREDIT = THEME["credit"]
WIDTH = THEME["chart_width_in"]  # inches; the post column is about 770 CSS px, so 11 pt text renders near 14 px
DPI = THEME["chart_dpi"]
TOP_N = 32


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
        "font.family": family, "font.size": 11.5, "text.color": INK, "axes.labelcolor": INK2,
        "axes.labelsize": 11, "axes.edgecolor": RULE, "axes.linewidth": 0.9, "axes.facecolor": PAPER,
        "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 10.5, "ytick.labelsize": 11, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 9, "figure.dpi": 110,
        "savefig.dpi": DPI, "svg.fonttype": "none", "legend.frameon": False, "legend.fontsize": 10.5,
        "legend.handlelength": 1.0, "legend.handleheight": 0.9, "legend.columnspacing": 1.4,
    })
    return plt


def _wrap(text: str, size: float, width_in: float) -> list[str]:
    """Wrap into the fewest lines that fit, with balanced line lengths (no orphaned last word)."""
    import math
    import textwrap
    chars = int(width_in * 72 / (size * 0.44))
    n = max(1, math.ceil(len(text) / chars))
    for width in range(math.ceil(len(text) / n), chars + 1):
        lines = textwrap.wrap(text, width)
        if len(lines) <= n:
            return lines
    return textwrap.wrap(text, chars) or [""]


def finish(fig, name: str, title: str, subtitle: str, source: str = SOURCE, legend=None):
    """Lay out the header (rule, accent bar, title, subtitle), the plot area and the footer, then save."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    w, h = fig.get_size_inches()
    m = 0.32  # outer margin, inches
    tlines = _wrap(title, 19, w - 2 * m)
    slines = _wrap(subtitle, 11.5, w - 2 * m)
    header = 0.30 + len(tlines) * 0.33 + 0.10 + len(slines) * 0.22 + (0.34 if legend else 0) + 0.18
    footer = 0.48
    fig.tight_layout(rect=(m / w, footer / h, 1 - m / w, 1 - header / h), w_pad=2.2, h_pad=1.6)
    fx, fy = (lambda x: x / w), (lambda y: 1 - y / h)
    fig.add_artist(Line2D([fx(m), fx(w - m)], [fy(0.12)] * 2, color=INK, linewidth=1.1))
    fig.add_artist(Rectangle((fx(m), fy(0.30)), fx(0.62), 0.045 / h, color=TEAL, linewidth=0))
    y = 0.42
    for line in tlines:
        fig.text(fx(m), fy(y), line, ha="left", va="top", fontsize=19, fontweight="bold", color=INK)
        y += 0.33
    y += 0.08
    for line in slines:
        fig.text(fx(m), fy(y), line, ha="left", va="top", fontsize=11.5, color=INK2)
        y += 0.22
    if legend:
        handles, labels = legend
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(fx(m) - 0.006, fy(y + 0.04)),
                   ncols=len(labels), borderaxespad=0, handletextpad=0.5)
    fig.add_artist(Line2D([fx(m), fx(w - m)], [footer / h - 0.16 / h] * 2, color=RULE, linewidth=0.8))
    fig.text(fx(m), (footer - 0.24) / h, CREDIT, ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(fx(w - m), (footer - 0.24) / h, source, ha="right", va="top", fontsize=9.5, color=MUTED)
    CHARTS.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(CHARTS / f"{name}.{ext}", metadata={"Date": None} if ext == "svg" else None)


def _bar_axis(ax, labels, xmax=100, pct=True):
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    if pct:
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)


def _teal_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("house", [PAPER, TEAL_WASH, TEAL_LIGHT, TEAL_MID, TEAL, TEAL_DARK])


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return (kl(p, m) + kl(q, m)) / 2


def routing_stats() -> dict:
    d = json.loads((ROUTING / "routing.json").read_text())
    names = list(d["domains"])
    k = d["top_k"]
    counts = np.array([d["domains"][n]["counts"] for n in names], float)  # domain, layer, expert
    tokens = np.array([d["domains"][n]["tokens"] for n in names], float)
    rate = counts / tokens[:, None, None]  # share of the domain's tokens that pick each expert
    share = counts / counts.sum(2, keepdims=True)
    layers = counts.shape[1]
    first_moe = 1  # layer 0 is the dense block (num_dense_blocks = 1)

    specialisation = [
        float(np.mean([js_divergence(share[a, l], share[b, l]) for a in range(len(names)) for b in range(a + 1, len(names))]))
        for l in range(layers)
    ]

    def top(i, l):
        return set(np.argsort(share[i, l])[::-1][:TOP_N].tolist())

    overlap = [[float(np.mean([len(top(a, l) & top(b, l)) / TOP_N for l in range(layers)])) for b in range(len(names))]
               for a in range(len(names))]

    # An expert's preference: its firing rate on one domain as a share of its summed rates over all domains, so
    # each domain counts equally whatever its token count.
    specialists = []
    for l in range(layers):
        for e in range(counts.shape[2]):
            r = rate[:, l, e]
            if r.max() < 0.10:
                continue
            i = int(r.argmax())
            others = np.delete(r, i)
            specialists.append({
                "layer": l + first_moe, "expert": e, "domain": names[i], "rate": float(r[i]),
                "preference": float(r[i] / r.sum()), "max_other_rate": float(others.max()),
                "rates": {n: float(x) for n, x in zip(names, r)},
            })
    specialists.sort(key=lambda s: (-s["preference"], -s["rate"]))
    best_per_domain = {}
    for s in sorted(specialists, key=lambda s: -(s["rate"] * s["preference"])):
        if s["preference"] >= 0.9:
            best_per_domain.setdefault(s["domain"], s)

    return {
        "domains": names, "tokens_per_domain": tokens.tolist(), "top_k": k, "num_experts": counts.shape[2],
        "layers": list(range(first_moe, first_moe + layers)), "specialisation_js": specialisation,
        "top_n": TOP_N, "top_overlap": overlap, "best_specialist_per_domain": best_per_domain,
        "specialists_top20": specialists[:20], "tokenizer": d["tokenizer"],
        "experts_used": {n: [int((counts[i, l] > 0).sum()) for l in range(layers)] for i, n in enumerate(names)},
        "_rate": rate,
    }


def chart_specialists(plt, s: dict):
    order = ["maths", "python", "hindi", "json", "japanese"]
    picks = [s["best_specialist_per_domain"][d] for d in order if d in s["best_specialist_per_domain"]]
    names = s["domains"]
    m = np.array([[p["rates"][n] * 100 for n in names] for p in picks])
    fig, ax = plt.subplots(figsize=(WIDTH, 4.9))
    ax.grid(False)
    ax.imshow(m, cmap=_teal_cmap(), vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(names)), [LABELS[n] for n in names])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(picks)), [f"Layer {p['layer']}, expert {p['expert']}" for p in picks])
    for i, p in enumerate(picks):
        for j, n in enumerate(names):
            v = m[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=12 if n == p["domain"] else 10.5,
                    fontweight="bold" if n == p["domain"] else "normal",
                    color="white" if v > 45 else (INK if v >= 10 else MUTED))
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(picks)), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=3)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, "routing-specialists",
           "Some of Ergo's experts fire for one kind of text and almost nothing else",
           "Share of each domain's tokens routed to the expert. Each token picks 8 of 256 experts, so chance is 3%. "
           "2,048 tokens per domain.")
    plt.close(fig)


def chart_overlap(plt, s: dict):
    names = s["domains"]
    m = np.array(s["top_overlap"]) * 100
    np.fill_diagonal(m, np.nan)
    fig, ax = plt.subplots(figsize=(WIDTH, 7.2))
    ax.grid(False)
    ax.imshow(m, cmap=_teal_cmap(), vmin=0, vmax=80)
    ax.set_xticks(range(len(names)), [LABELS[n] for n in names])
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="left", rotation_mode="anchor")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=12,
                        fontweight="bold" if m[i, j] >= 38 else "normal",
                        color="white" if m[i, j] > 42 else (INK if m[i, j] >= 15 else INK2))
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    langs = sum(1 for n in names if n in ("english", "hindi", "japanese", "chinese"))
    ax.axhline(langs - 0.5, color=INK, linewidth=1.4)
    ax.axvline(langs - 0.5, color=INK, linewidth=1.4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, "routing-overlap",
           "Languages share experts. Code, maths and JSON do not",
           f"% of the {TOP_N} busiest experts two domains have in common, mean over MoE layers 1 to 15. "
           "The black lines split human languages from the rest.")
    plt.close(fig)


def chart_heatmap(plt, s: dict, layer: int):
    names = s["domains"]
    li = s["layers"].index(layer)
    rate = s["_rate"][:, li, :] * 100
    dom = rate.argmax(0)
    order = sorted(range(rate.shape[1]), key=lambda e: (dom[e], -rate[dom[e], e]))
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
    ax.grid(False)
    ax.imshow(rate[:, order], aspect="auto", cmap=_teal_cmap(), vmin=0, vmax=40, interpolation="nearest")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.set_xticks([])
    ax.set_xlabel(f"The 256 routed experts of layer {layer}, grouped by the domain that uses each one most", labelpad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, "routing-heatmap",
           f"Each kind of text lights up its own block of experts (layer {layer})",
           "Share of a domain's tokens routed to each expert. Darker is more, capped at 40%.")
    plt.close(fig)


def chart_depth(plt, s: dict):
    xs, ys = s["layers"], s["specialisation_js"]
    fig, ax = plt.subplots(figsize=(WIDTH, 4.8))
    ax.fill_between(xs, ys, 0, color=TEAL, alpha=0.08, linewidth=0)
    ax.plot(xs, ys, color=TEAL, linewidth=2.4, solid_capstyle="round")
    ax.scatter(xs, ys, s=22, color=TEAL, zorder=3, edgecolor=PAPER, linewidth=1.2)
    lo, hi = int(np.argmin(ys)), int(np.argmax(ys))
    for i, text, dy in ((lo, f"Layer {xs[lo]}: {ys[lo]:.3f}, the most alike", -26), (hi, f"Layer {xs[hi]}: {ys[hi]:.3f}, the widest split", 14)):
        ax.scatter([xs[i]], [ys[i]], s=60, color=TEAL_DARK, zorder=4, edgecolor=PAPER, linewidth=1.5)
        ax.annotate(text, (xs[i], ys[i]), xytext=(0, dy), textcoords="offset points",
                    ha="right" if i == hi else "center", fontsize=10.5, fontweight="bold", color=TEAL_DARK)
    ax.set_xlabel("MoE layer (of 64; layer 0 is dense)")
    ax.set_ylabel("Mean Jensen-Shannon divergence")
    ax.set_xticks(xs)
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_ylim(0, 0.52)
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_visible(False)
    finish(fig, "routing-depth",
           "Routing splits further by domain as text moves deeper",
           "How different the 7 domains' expert choices are at each layer (0 = identical, 1 = disjoint)")
    plt.close(fig)


def chart_tokenizer(plt, s: dict):
    langs = ["english", "hindi", "japanese", "chinese"]
    toks = [s["tokenizer"][l]["tokens"] for l in langs]
    base = toks[0]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    colors = [TEAL if l == "hindi" else CONTROL for l in langs]
    ax.barh(range(len(langs)), toks, color=colors, height=0.62)
    _bar_axis(ax, [LABELS[l] for l in langs], xmax=max(toks) * 1.4, pct=False)
    ax.set_xticks([0, 25, 50, 75, 100])
    for i, (l, t) in enumerate(zip(langs, toks)):
        note = "baseline" if i == 0 else f"{t / base:.2f}x English"
        ax.text(t + 1.5, i, f"{t} tokens", va="center", fontsize=11.5, fontweight="bold",
                color=TEAL_DARK if l == "hindi" else INK)
        ax.text(t + 1.5 + 0.16 * max(toks), i, note, va="center", fontsize=10.5,
                bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.5),
                color=TEAL_DARK if l == "hindi" else INK2)
    ax.set_xlabel("Ergo tokens for the same paragraph")
    finish(fig, "tokenizer-languages",
           "The same paragraph costs Hindi speakers 53% more tokens",
           "One paragraph about the Moon, translated by hand, counted with Ergo's tokenizer")
    plt.close(fig)


def bench_rows() -> dict:
    rows = {}
    for f in sorted(BENCH.glob("bench-1x-L*.json")):
        d = json.loads(f.read_text())
        layers = int(f.stem.split("-L")[1].split("-")[0])
        for x in d["decode"]:
            rows.setdefault((d["compile_dequant"], x["batch"]), {})[layers] = x["decode_s"] / x["new_tokens"] * 1000
    return rows


def chart_bench(plt):
    rows = bench_rows()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.9))
    proj = {}
    handles = {}
    for ax, batch in zip(axes, (1, 32)):
        for compiled, color, label in ((False, STONE, "Eager dequantisation"), (True, TEAL, "Compiled dequantisation")):
            pts = rows.get((compiled, batch), {})
            if not pts:
                continue
            xs = sorted(pts)
            (line,) = ax.plot(xs, [pts[x] for x in xs], color=color, marker="o", markersize=5, linewidth=2.2,
                              markeredgecolor=PAPER, markeredgewidth=1.2)
            handles[label] = line
            a, b = max(xs), sorted(xs)[-2]
            slope = (pts[a] - pts[b]) / (a - b)
            t64 = pts[a] + (64 - a) * slope
            proj[(compiled, batch)] = t64
            ax.plot([a, 64], [pts[a], t64], color=color, linestyle=(0, (3, 2.5)), linewidth=1.8)
            ax.scatter([64], [t64], s=34, facecolor=PAPER, edgecolor=color, linewidth=1.8, zorder=3)
            ax.annotate(f"{batch * 1000 / t64:.0f} tok/s", (64, t64), xytext=(-8, 6), textcoords="offset points",
                        ha="right", va="bottom", fontsize=11, color=TEAL_DARK if compiled else INK2, fontweight="bold")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_title(f"Batch {batch}")
        ax.set_xlabel("Layers loaded (of 64)")
        ax.set_xticks([2, 8, 16, 32, 64])
        ax.grid(axis="x", visible=False)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Decode time per step (ms)")
    finish(fig, "selfhost-decode",
           "Decode time grows in a straight line with layers, so 16 layers predict all 64",
           "Measured on 2, 8 and 16 layers of one MI350X. Dashed lines project to the full model; labels give the projected speed.",
           legend=(list(handles.values()), list(handles)))
    plt.close(fig)
    return {f"{'compiled' if c else 'eager'}_batch{b}_ms_per_step_64": round(v, 1) for (c, b), v in proj.items()}


PROBE_PANELS = [
    ("L11/E179", "Layer 11, expert 179", "maths", [
        ("maths: LaTeX", "Maths in LaTeX", True), ("maths: Unicode", "Maths in Unicode", True),
        ("maths: plain English", "Maths in English words", True), ("maths: Python", "Maths in Python", True),
        ("LaTeX without maths", "LaTeX, no maths", False), ("code: python", "Python, no maths", False)]),
    ("L8/E56", "Layer 8, expert 56", "hindi", [
        ("Hindi, Devanagari", "Hindi in Devanagari", True), ("Hindi, Latin letters", "Hindi in Latin letters", True),
        ("Nepali, Devanagari", "Nepali", True), ("Marathi, Devanagari", "Marathi (Devanagari)", False),
        ("English (same paragraph)", "Same text in English", False)]),
    ("L14/E196", "Layer 14, expert 196", "json", [
        ("JSON tool calls", "JSON tool calls", True), ("JSON config", "JSON config file", True),
        ("code: javascript", "JavaScript", False), ("code: python", "Python", False)]),
    ("L6/E121", "Layer 6, expert 121", "python", [
        ("code: python", "Python", True), ("code: javascript", "Same code in JavaScript", False),
        ("code: go", "Same code in Go", False), ("code: rust", "Same code in Rust", False)]),
]


def chart_probe(plt) -> dict | None:
    path = ROUTING / "probe.json"
    if not path.exists():
        return None
    probes = json.loads(path.read_text())["probes"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 7.4), gridspec_kw={"height_ratios": [6, 5]})
    out = {}
    for ax, (key, title, domain, rows) in zip(axes.flat, PROBE_PANELS):
        vals = [probes[p]["rate"][key] * 100 for p, _, _ in rows]
        out[key] = {p: round(v, 1) for (p, _, _), v in zip(rows, vals)}
        ax.barh(range(len(rows)), [100] * len(rows), height=0.66, color=TRACK, zorder=0)
        ax.barh(range(len(rows)), vals, height=0.66, color=[TEAL if hit else STONE for _, _, hit in rows])
        _bar_axis(ax, [label for _, label, _ in rows], xmax=118)
        ax.set_xticks([])
        ax.grid(False)
        ax.set_title(title)
        for i, ((_, _, hit), v) in enumerate(zip(rows, vals)):
            ax.text(101.5, i, f"{v:.0f}%", va="center", ha="left", fontsize=11.5 if hit else 10.5,
                    fontweight="bold" if hit else "normal", color=TEAL_DARK if hit else INK2)
    from matplotlib.patches import Patch
    finish(fig, "routing-probe",
           "Change the notation and the same expert fires. Change the subject and it goes quiet.",
           "Share of each probe's tokens routed to the expert. Chance is 3%.",
           legend=([Patch(color=TEAL), Patch(color=STONE)], ["Same subject as the expert", "Control"]))
    plt.close(fig)
    return out


def chart_abstraction(plt) -> None:
    path = ROUTING / "probe.json"
    if not path.exists():
        return
    probes = json.loads(path.read_text())["probes"]
    forms = [("maths: LaTeX", "LaTeX"), ("maths: Unicode", "Unicode"), ("maths: plain English", "English words"),
             ("maths: Python", "Python")]
    experts = [("L4/E197", "Layer 4, expert 197", TEAL_LIGHT), ("L7/E218", "Layer 7, expert 218", TEAL_MID),
               ("L11/E179", "Layer 11, expert 179", TEAL_DARK)]
    fig, ax = plt.subplots(figsize=(WIDTH, 5.0))
    w = 0.26
    bars = []
    for j, (key, label, color) in enumerate(experts):
        vals = [probes[p]["rate"][key] * 100 for p, _ in forms]
        xs = np.arange(len(forms)) + (j - 1) * w
        bars.append(ax.bar(xs, vals, width=w * 0.9, color=color, label=label))
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.8, f"{v:.0f}", ha="center", fontsize=10.5, color=INK,
                    fontweight="bold" if key == "L11/E179" else "normal")
    ax.set_xticks(range(len(forms)), [f for _, f in forms])
    ax.tick_params(axis="x", labelsize=11.5, labelcolor=INK)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_visible(False)
    ax.axvspan(1.5, 3.5, color=TRACK, zorder=0, linewidth=0)
    ax.text(2.5, 97, "No maths symbols", ha="center", va="top", fontsize=10.5, color=INK2, fontweight="bold")
    finish(fig, "routing-abstraction",
           "Early maths experts read symbols. By layer 11, an expert reads the maths.",
           "Share of tokens routed to each expert for the same ten identities written four ways.",
           legend=(bars, [label for _, label, _ in experts]))
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", type=Path, default=None)
    args = p.parse_args(argv)
    plt = setup_style(args.fonts)
    s = routing_stats()
    chart_specialists(plt, s)
    chart_overlap(plt, s)
    best_layer = s["layers"][int(np.argmax(s["specialisation_js"]))]
    chart_heatmap(plt, s, best_layer)
    chart_depth(plt, s)
    chart_tokenizer(plt, s)
    proj = chart_bench(plt)
    probe = chart_probe(plt)
    chart_abstraction(plt)
    out = {k: v for k, v in s.items() if not k.startswith("_")}
    if probe:
        out["probe_rates_pct"] = probe
    out["heatmap_layer"] = best_layer
    out["decode_projection"] = proj
    (ROUTING / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"best_specialist_per_domain": {k: {x: v[x] for x in ("layer", "expert", "rate", "max_other_rate", "preference")}
                                                     for k, v in s["best_specialist_per_domain"].items()},
                      "heatmap_layer": best_layer, "decode_projection": proj}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
