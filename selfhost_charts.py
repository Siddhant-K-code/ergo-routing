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
SLATE, MUTED, GRID, TEAL = "#334155", "#64748B", "#E2E8F0", "#0F766E"
LABELS = {"english": "English", "hindi": "Hindi", "japanese": "Japanese", "chinese": "Chinese",
          "python": "Python", "maths": "LaTeX maths", "json": "JSON tool calls"}
DOMAIN_COLORS = {"english": "#0F766E", "hindi": "#B45309", "japanese": "#BE123C", "chinese": "#7C3AED",
                 "python": "#1D4ED8", "maths": "#334155", "json": "#64748B"}
FOOTER = "Amazon Ergo, 1x AMD Instinct MI350X, ROCm runtime from this kit, 2 Dec 2026"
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
        "font.family": family, "font.size": 11, "text.color": SLATE, "axes.labelcolor": SLATE,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12.5, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 10, "figure.dpi": 110, "savefig.dpi": 200,
        "svg.fonttype": "none", "legend.frameon": False,
    })
    return plt


def finish(fig, name: str, title: str, subtitle: str, footer: str = FOOTER):
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / h))
    fig.suptitle(title, x=0.012, y=0.995, ha="left", va="top", fontsize=16, fontweight="bold", color=SLATE)
    fig.text(0.012, 1 - 0.42 / h, subtitle, ha="left", va="top", fontsize=11, color=MUTED)
    fig.text(0.988, -0.02, footer, ha="right", va="top", fontsize=8.5, color="#94A3B8")
    CHARTS.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(CHARTS / f"{name}.{ext}", bbox_inches="tight", facecolor="white")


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
    order = ["maths", "hindi", "python", "json", "japanese"]
    picks = [s["best_specialist_per_domain"][d] for d in order if d in s["best_specialist_per_domain"]]
    fig, axes = plt.subplots(1, len(picks), figsize=(3.0 * len(picks), 4.4), sharey=True)
    for ax, p in zip(np.atleast_1d(axes), picks):
        names = s["domains"]
        vals = [p["rates"][n] * 100 for n in names]
        colors = [DOMAIN_COLORS[n] if n == p["domain"] else "#CBD5E1" for n in names]
        ax.barh(range(len(names)), vals, color=colors, height=0.7)
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Layer {p['layer']}, expert {p['expert']}", fontsize=11.5)
        for i, v in enumerate(vals):
            ax.text(v + 2, i, f"{v:.0f}%", va="center", fontsize=9, color=SLATE if v >= 1 else MUTED)
    finish(fig, "routing-specialists",
           "Some of Ergo's experts fire for one kind of text and almost nothing else",
           "Share of each domain's tokens that route to the expert (each token picks 8 of 256). 2,048 tokens per domain.")
    plt.close(fig)


def chart_overlap(plt, s: dict):
    names = s["domains"]
    m = np.array(s["top_overlap"]) * 100
    np.fill_diagonal(m, np.nan)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.grid(False)
    im = ax.imshow(m, cmap="BuGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)), [LABELS[n] for n in names], rotation=35, ha="right")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if m[i, j] > 55 else SLATE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, "routing-overlap",
           "Languages share experts. Code, maths and JSON do not",
           f"% of the {TOP_N} busiest experts two domains have in common, mean over MoE layers 1-15")
    plt.close(fig)


def chart_heatmap(plt, s: dict, layer: int):
    names = s["domains"]
    li = s["layers"].index(layer)
    rate = s["_rate"][:, li, :] * 100
    dom = rate.argmax(0)
    order = sorted(range(rate.shape[1]), key=lambda e: (dom[e], -rate[dom[e], e]))
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.grid(False)
    ax.imshow(rate[:, order], aspect="auto", cmap="BuGn", vmin=0, vmax=40, interpolation="nearest")
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.set_xticks([])
    ax.set_xlabel(f"The 256 routed experts of layer {layer}, grouped by the domain that uses each most")
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, "routing-heatmap",
           f"Each kind of text lights up its own block of experts (layer {layer})",
           "Share of a domain's tokens routed to each expert; darker is more, capped at 40%")
    plt.close(fig)


def chart_depth(plt, s: dict):
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(s["layers"], s["specialisation_js"], color=TEAL, marker="o", markersize=4.5, linewidth=2)
    ax.set_xlabel("MoE layer (of 64; layer 0 is dense)")
    ax.set_ylabel("Mean Jensen-Shannon divergence")
    ax.set_xticks(s["layers"])
    ax.set_ylim(0, 0.5)
    finish(fig, "routing-depth",
           "Routing splits further by domain as text moves deeper",
           "How different the 7 domains' expert choices are, per layer (0 = identical, 1 = disjoint)")
    plt.close(fig)


def chart_tokenizer(plt, s: dict):
    langs = ["english", "hindi", "japanese", "chinese"]
    toks = [s["tokenizer"][l]["tokens"] for l in langs]
    base = toks[0]
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.barh(range(len(langs)), toks, color=[DOMAIN_COLORS[l] for l in langs], height=0.6)
    ax.set_yticks(range(len(langs)), [LABELS[l] for l in langs])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, t in enumerate(toks):
        ax.text(t + 1.5, i, f"{t} tokens ({t / base:.2f}x)", va="center", fontsize=10, color=SLATE)
    ax.set_xlim(0, max(toks) * 1.35)
    ax.set_xlabel("Ergo tokens")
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
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    proj = {}
    for ax, batch in zip(axes, (1, 32)):
        for compiled, color, label in ((False, "#94A3B8", "eager dequant"), (True, TEAL, "--compile-dequant")):
            pts = rows.get((compiled, batch), {})
            if not pts:
                continue
            xs = sorted(pts)
            ax.plot(xs, [pts[x] for x in xs], color=color, marker="o", linewidth=2, label=f"{label}, measured")
            a, b = max(xs), sorted(xs)[-2]
            slope = (pts[a] - pts[b]) / (a - b)
            t64 = pts[a] + (64 - a) * slope
            proj[(compiled, batch)] = t64
            ax.plot([a, 64], [pts[a], t64], color=color, linestyle="--", linewidth=1.5)
            ax.annotate(f"{t64:.0f} ms/step, {batch * 1000 / t64:.1f} tok/s", (64, t64), xytext=(-10, 8),
                        textcoords="offset points", ha="right", va="bottom", fontsize=9.5, color=color,
                        fontweight="semibold", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_title(f"Batch {batch}")
        ax.set_xlabel("Layers loaded (of 64)")
        ax.set_xticks([2, 8, 16, 32, 64])
        ax.set_ylabel("Decode time per step (ms)")
        ax.legend(loc="upper left", fontsize=9)
    finish(fig, "selfhost-decode",
           "Decode time grows in a straight line with layers, so 16 layers predict all 64",
           "Measured on 2, 8 and 16 layers of one MI350X; dashed lines project to the full model")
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
    fig, axes = plt.subplots(1, len(PROBE_PANELS), figsize=(3.55 * len(PROBE_PANELS), 4.0))
    out = {}
    for ax, (key, title, domain, rows) in zip(axes, PROBE_PANELS):
        vals = [probes[p]["rate"][key] * 100 for p, _, _ in rows]
        out[key] = {p: round(v, 1) for (p, _, _), v in zip(rows, vals)}
        ax.barh(range(len(rows)), vals, height=0.68,
                color=[DOMAIN_COLORS[domain] if hit else "#CBD5E1" for _, _, hit in rows])
        ax.set_yticks(range(len(rows)), [label for _, label, _ in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=11.5)
        for i, v in enumerate(vals):
            ax.text(v + 2, i, f"{v:.0f}%", va="center", fontsize=9, color=SLATE if v >= 10 else MUTED)
    finish(fig, "routing-probe",
           "Change the notation and the same expert fires. Change the subject and it goes quiet.",
           "Share of each probe's tokens routed to the expert. Coloured bars share the expert's subject; grey bars are controls.")
    plt.close(fig)
    return out


def chart_abstraction(plt) -> None:
    path = ROUTING / "probe.json"
    if not path.exists():
        return
    probes = json.loads(path.read_text())["probes"]
    forms = [("maths: LaTeX", "LaTeX"), ("maths: Unicode", "Unicode"), ("maths: plain English", "English words"),
             ("maths: Python", "Python")]
    experts = [("L4/E197", "Layer 4, expert 197", "#CBD5E1"), ("L7/E218", "Layer 7, expert 218", "#94A3B8"),
               ("L11/E179", "Layer 11, expert 179", SLATE)]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    w = 0.26
    for j, (key, label, color) in enumerate(experts):
        vals = [probes[p]["rate"][key] * 100 for p, _ in forms]
        xs = np.arange(len(forms)) + (j - 1) * w
        ax.bar(xs, vals, width=w * 0.92, color=color, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=SLATE)
    ax.set_xticks(range(len(forms)), [f for _, f in forms])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=3, bbox_to_anchor=(1, 1.08), fontsize=9.5)
    finish(fig, "routing-abstraction",
           "Early maths experts read symbols. By layer 11, an expert reads the maths.",
           "Share of tokens routed to each expert for the same ten identities written four ways.")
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
