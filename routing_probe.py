"""Probe what Ergo's specialist experts respond to: the content or the form.

    python3 routing_probe.py --layers 16 --out results/routing/probe.json

Each group holds the meaning fixed and changes the form: the same identities in LaTeX, Unicode, plain English and
Python; the same Hindi paragraph in Devanagari and in Latin letters, beside Marathi and Nepali, which also use
Devanagari; the same functions in Python, JavaScript, Go and Rust; JSON tool calls beside JSON config. The experts
are the strongest specialists found by routing_map.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ergo_rocm  # noqa: E402
from routing_map import PARALLEL, tool_calls, wiki_text  # noqa: E402

# (layer, expert) -> the domain it specialises in, from results/routing/summary.json
EXPERTS = {(11, 179): "maths", (7, 218): "maths", (4, 197): "maths", (6, 121): "python", (8, 56): "hindi",
           (14, 196): "json", (8, 35): "japanese", (9, 54): "chinese"}

IDENTITIES = [
    # (LaTeX, Unicode, English, Python)
    (r"\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}", "∫₋∞^∞ e^(−x²) dx = √π",
     "The integral of e to the minus x squared over the whole real line equals the square root of pi.",
     "assert math.isclose(quad(lambda x: math.exp(-x**2), -math.inf, math.inf)[0], math.sqrt(math.pi))"),
    (r"e^{i\pi} + 1 = 0", "e^(iπ) + 1 = 0", "e raised to i times pi, plus one, equals zero.",
     "assert abs(cmath.exp(1j * math.pi) + 1) < 1e-12"),
    (r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", "x = (−b ± √(b² − 4ac)) / 2a",
     "x equals minus b plus or minus the square root of b squared minus four a c, all over two a.",
     "x = (-b + math.sqrt(b**2 - 4*a*c)) / (2*a)"),
    (r"P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}", "P(A | B) = P(B | A) · P(A) / P(B)",
     "The probability of A given B equals the probability of B given A, times the probability of A, divided by the probability of B.",
     "p_a_given_b = p_b_given_a * p_a / p_b"),
    (r"\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}", "∑ₙ₌₁^∞ 1/n² = π²/6",
     "The sum over all positive whole numbers n of one over n squared equals pi squared over six.",
     "assert math.isclose(sum(1 / n**2 for n in range(1, 10**6)), math.pi**2 / 6, rel_tol=1e-5)"),
    (r"a^2 + b^2 = c^2", "a² + b² = c²", "The square of a plus the square of b equals the square of c.",
     "assert a**2 + b**2 == c**2"),
    (r"f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}", "f′(x) = lim_(h→0) (f(x+h) − f(x)) / h",
     "The derivative of f at x is the limit, as h goes to zero, of f of x plus h minus f of x, all over h.",
     "def derivative(f, x, h=1e-6):\n    return (f(x + h) - f(x)) / h"),
    (r"(x+y)^n = \sum_{k=0}^{n} \binom{n}{k} x^{n-k} y^k", "(x+y)ⁿ = ∑ₖ₌₀ⁿ C(n,k) xⁿ⁻ᵏ yᵏ",
     "x plus y to the n equals the sum, for k from zero to n, of n choose k times x to the n minus k times y to the k.",
     "assert (x + y)**n == sum(math.comb(n, k) * x**(n - k) * y**k for k in range(n + 1))"),
    (r"\hat{f}(\xi) = \int_{-\infty}^{\infty} f(x)\, e^{-2\pi i x \xi}\,dx", "f̂(ξ) = ∫₋∞^∞ f(x) e^(−2πixξ) dx",
     "The Fourier transform of f at xi is the integral over the real line of f of x times e to the minus two pi i x xi.",
     "f_hat = np.fft.fft(f) * dx"),
    (r"\nabla \cdot \mathbf{E} = \frac{\rho}{\varepsilon_0}", "∇ · E = ρ / ε₀",
     "The divergence of the electric field equals the charge density divided by the permittivity of free space.",
     "div_e = np.gradient(ex, dx, axis=0) + np.gradient(ey, dy, axis=1)"),
]

LATEX_PROSE = r"""\documentclass{article}
\usepackage{graphicx}
\title{Field notes from the hill station}
\author{A. Walker}
\begin{document}
\maketitle
\section{Introduction}
We spent three weeks walking between villages. \textbf{Every} morning began with tea and a map.
\begin{itemize}
  \item Pack light, and \emph{always} carry water.
  \item Ask before taking photographs.
\end{itemize}
\subsection{The route}
The path climbed through tea gardens, then pine forest. See Figure~\ref{fig:map} for the route.
\begin{figure}[h]
  \centering
  \includegraphics[width=0.8\linewidth]{map.png}
  \caption{The route we walked.}
  \label{fig:map}
\end{figure}
\end{document}
"""

HINDI_ROMAN = ("Chandrama Prithvi ka ekmatra prakritik upgrah hai. Yah ausatan 3,84,400 kilometre ki doori par "
               "parikrama karta hai aur hamesha hamein apna ek hi chehra dikhata hai, kyonki iska ghoornan iski kaksha "
               "se bandha hua hai. Iska gurutvakarshan samudra mein jwar-bhata lata hai, aur iski kalaon ne hazaron "
               "varshon se panchangon, tyoharon aur kheti ko aakar diya hai.")

CODE = {
    "python": '''def moving_average(xs, k):
    out = []
    total = 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= k:
            total -= xs[i - k]
        if i >= k - 1:
            out.append(total / k)
    return out


def word_counts(text):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])
''',
    "javascript": '''function movingAverage(xs, k) {
  const out = [];
  let total = 0;
  for (let i = 0; i < xs.length; i++) {
    total += xs[i];
    if (i >= k) total -= xs[i - k];
    if (i >= k - 1) out.push(total / k);
  }
  return out;
}

function wordCounts(text) {
  const counts = new Map();
  for (const word of text.toLowerCase().split(/\\s+/)) {
    counts.set(word, (counts.get(word) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1]);
}
''',
    "go": '''func MovingAverage(xs []float64, k int) []float64 {
	out := []float64{}
	total := 0.0
	for i, x := range xs {
		total += x
		if i >= k {
			total -= xs[i-k]
		}
		if i >= k-1 {
			out = append(out, total/float64(k))
		}
	}
	return out
}

func WordCounts(text string) map[string]int {
	counts := map[string]int{}
	for _, word := range strings.Fields(strings.ToLower(text)) {
		counts[word]++
	}
	return counts
}
''',
    "rust": '''fn moving_average(xs: &[f64], k: usize) -> Vec<f64> {
    let mut out = Vec::new();
    let mut total = 0.0;
    for (i, x) in xs.iter().enumerate() {
        total += x;
        if i >= k {
            total -= xs[i - k];
        }
        if i + 1 >= k {
            out.push(total / k as f64);
        }
    }
    out
}

fn word_counts(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in text.to_lowercase().split_whitespace() {
        *counts.entry(word.to_string()).or_insert(0) += 1;
    }
    counts
}
''',
}

CONFIG_JSON = json.dumps({
    "name": "field-notes", "version": "1.4.2", "private": True,
    "scripts": {"build": "vite build", "dev": "vite", "test": "vitest run", "lint": "eslint ."},
    "dependencies": {"svelte": "^5.1.0", "marked": "^14.0.0"},
    "devDependencies": {"vite": "^6.0.1", "vitest": "^2.1.4", "eslint": "^9.14.0", "typescript": "^5.6.3"},
    "engines": {"node": ">=20"},
    "compilerOptions": {"target": "ES2022", "module": "ESNext", "strict": True, "noEmit": True,
                        "paths": {"$lib/*": ["src/lib/*"]}},
    "browserslist": ["defaults", "not ie 11"],
}, indent=2)


def probes() -> dict[str, tuple[str, str]]:
    """name -> (group, text)."""
    out = {
        "maths: LaTeX": ("maths", "\n".join(i[0] for i in IDENTITIES)),
        "maths: Unicode": ("maths", "\n".join(i[1] for i in IDENTITIES)),
        "maths: plain English": ("maths", "\n".join(i[2] for i in IDENTITIES)),
        "maths: Python": ("maths", "\n".join(i[3] for i in IDENTITIES)),
        "LaTeX without maths": ("maths", LATEX_PROSE),
        "Hindi, Devanagari": ("hindi", PARALLEL["hindi"]),
        "Hindi, Latin letters": ("hindi", HINDI_ROMAN),
        "English (same paragraph)": ("hindi", PARALLEL["english"]),
        "Marathi, Devanagari": ("hindi", wiki_text("mr", "चंद्र")),
        "Nepali, Devanagari": ("hindi", wiki_text("ne", "चन्द्रमा")),
        "JSON tool calls": ("json", tool_calls(12, seed=1)),
        "JSON config": ("json", CONFIG_JSON),
    }
    for lang, src in CODE.items():
        out[f"code: {lang}"] = ("code", src)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    ergo_rocm._common_args(p)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", type=Path, default=Path("results/routing/probe.json"))
    args = p.parse_args(argv)
    if args.layers is None:
        args.layers = 16

    texts = probes()
    engine, tok = ergo_rocm._load(args)
    layer_of = {}
    for name, mod in engine.model.named_modules():
        if isinstance(mod, ergo_rocm.ErgoRocmExperts):
            layer_of[id(mod)] = int(re.search(r"layers\.(\d+)\.", name).group(1))
    record: dict[int, torch.Tensor] = {}
    orig = ergo_rocm.ErgoRocmExperts.forward

    def hooked(self, hidden_states, top_k_index, top_k_weights):
        record[layer_of[id(self)]] = top_k_index.detach().to("cpu")
        return orig(self, hidden_states, top_k_index, top_k_weights)

    ergo_rocm.ErgoRocmExperts.forward = hooked
    result = {"layers": args.layers, "experts": {f"L{l}/E{e}": d for (l, e), d in EXPERTS.items()}, "probes": {}}
    for name, (group, text) in texts.items():
        ids = tok(text, add_special_tokens=False).input_ids[: args.max_tokens]
        record.clear()
        with torch.inference_mode():
            engine.model(input_ids=torch.tensor([ids], device=engine.device), use_cache=False, logits_to_keep=1)
        fired = {f"L{l}/E{e}": (record[l] == e).any(1).tolist() for (l, e) in EXPERTS}
        result["probes"][name] = {
            "group": group, "tokens": len(ids), "pieces": tok.convert_ids_to_tokens(ids),
            "rate": {k: sum(v) / len(v) for k, v in fired.items()}, "fired": fired,
        }
        rates = "  ".join(f"{k}={sum(v) / len(v):.2f}" for k, v in fired.items())
        print(f"{name:26s} {len(ids):4d} tok  {rates}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
