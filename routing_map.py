"""Record which of Ergo's 256 routed experts each token picks, per layer and per domain.

    python3 routing_map.py --layers 16 --tokens 2048 --out results/routing/routing.json

Routing in layer i depends only on layers 0..i, so the choices recorded with the first N layers loaded are the
choices the full 64-layer model makes for the same prompt tokens. Domains: the Wikipedia "Moon" article in English,
Hindi, Japanese and Chinese, this repository's Python runtime, LaTeX from the Wikipedia "Fourier transform" article,
and synthetic JSON tool calls. Wikipedia text is fetched at run time and not committed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import httpx
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ergo_rocm  # noqa: E402

WIKI = {"english": ("en", "Moon"), "hindi": ("hi", "चन्द्रमा"), "japanese": ("ja", "月"), "chinese": ("zh", "月球")}
UA = {"User-Agent": "ergo-routing-study/0.1 (https://github.com/Siddhant-K-code)"}

# One paragraph, translated by hand, to compare tokenizer cost for the same meaning.
PARALLEL = {
    "english": "The Moon is Earth's only natural satellite. It orbits at an average distance of 384,400 kilometres and always shows the same face to us, because its rotation is locked to its orbit. Its gravity drives the ocean tides, and its phases have shaped calendars, festivals and farming for thousands of years.",
    "hindi": "चंद्रमा पृथ्वी का एकमात्र प्राकृतिक उपग्रह है। यह औसतन 3,84,400 किलोमीटर की दूरी पर परिक्रमा करता है और हमेशा हमें अपना एक ही चेहरा दिखाता है, क्योंकि इसका घूर्णन इसकी कक्षा से बंधा हुआ है। इसका गुरुत्वाकर्षण समुद्र में ज्वार-भाटा लाता है, और इसकी कलाओं ने हज़ारों वर्षों से पंचांगों, त्योहारों और खेती को आकार दिया है।",
    "japanese": "月は地球の唯一の自然衛星である。平均384,400キロメートルの距離を公転し、自転が公転と同期しているため、常に同じ面を地球に向けている。月の重力は海の潮汐を引き起こし、その満ち欠けは何千年にもわたって暦や祭り、農業を形づくってきた。",
    "chinese": "月球是地球唯一的天然卫星。它在平均384,400公里的距离上绕地球运行，由于自转与公转同步，它总是以同一面朝向我们。月球的引力引起海洋潮汐，它的盈亏几千年来塑造了历法、节日和农业。",
}


def wiki_text(lang: str, title: str, *, wikitext: bool = False) -> str:
    params = {"action": "query", "format": "json", "redirects": 1, "titles": title}
    if wikitext:
        params.update(prop="revisions", rvprop="content", rvslots="main")
    else:
        params.update(prop="extracts", explaintext=1)
    r = httpx.get(f"https://{lang}.wikipedia.org/w/api.php", params=params, headers=UA, timeout=60)
    page = next(iter(r.json()["query"]["pages"].values()))
    return page["revisions"][0]["slots"]["main"]["*"] if wikitext else page["extract"]


def tool_calls(n: int = 200, seed: int = 0) -> str:
    rng = random.Random(seed)
    tools = {
        "read_file": lambda: {"path": rng.choice(["src/app.py", "README.md", "tests/test_api.py", "pkg/server/main.go"])},
        "run_shell": lambda: {"command": rng.choice(["pytest -q", "git status", "npm test", "ls -la src"]), "timeout_s": rng.choice([30, 120])},
        "search_code": lambda: {"query": rng.choice(["def parse_duration", "class LRUCache", "TODO", "retry"]), "max_results": rng.randint(5, 50)},
        "edit_file": lambda: {"path": "src/cache.py", "old": "self.cap = cap", "new": "self.capacity = capacity"},
        "get_weather": lambda: {"city": rng.choice(["Pune", "Tokyo", "Seattle"]), "units": rng.choice(["metric", "imperial"])},
    }
    calls = []
    for i in range(n):
        name = rng.choice(list(tools))
        calls.append({"id": f"call_{i:04d}", "type": "function", "function": {"name": name, "arguments": json.dumps(tools[name]())}})
    return json.dumps({"tool_calls": calls}, indent=2)


def domains() -> dict[str, str]:
    out = {name: wiki_text(lang, title) for name, (lang, title) in WIKI.items()}
    out["python"] = Path(ergo_rocm.__file__).read_text()
    fourier = wiki_text("en", "Fourier transform", wikitext=True)
    out["maths"] = "\n".join(m.strip() for m in re.findall(r"<math[^>]*>(.*?)</math>", fourier, flags=re.S))
    out["json"] = tool_calls()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    ergo_rocm._common_args(p)
    p.add_argument("--tokens", type=int, default=2048, help="prompt tokens per domain")
    p.add_argument("--out", type=Path, default=Path("results/routing/routing.json"))
    args = p.parse_args(argv)
    if args.layers is None:
        args.layers = 16

    texts = domains()
    engine, tok = ergo_rocm._load(args)
    model = engine.model
    layer_of = {}
    for name, mod in model.named_modules():
        if isinstance(mod, ergo_rocm.ErgoRocmExperts):
            layer_of[id(mod)] = int(re.search(r"layers\.(\d+)\.", name).group(1))
    num_experts = model.config.num_experts if hasattr(model.config, "num_experts") else 256

    record: dict[int, torch.Tensor] = {}
    orig = ergo_rocm.ErgoRocmExperts.forward

    def hooked(self, hidden_states, top_k_index, top_k_weights):
        record[layer_of[id(self)]] = top_k_index.detach().to("cpu", torch.int16)
        return orig(self, hidden_states, top_k_index, top_k_weights)

    ergo_rocm.ErgoRocmExperts.forward = hooked

    result = {"layers": args.layers, "num_experts": num_experts, "top_k": None, "domains": {}, "tokenizer": {}}
    for name, text in PARALLEL.items():
        result["tokenizer"][name] = {"chars": len(text), "tokens": len(tok(text, add_special_tokens=False).input_ids)}
    for name, text in texts.items():
        ids = tok(text, add_special_tokens=False).input_ids
        result["tokenizer"][f"{name}_corpus"] = {"chars": len(text), "tokens": len(ids)}
        ids = ids[: args.tokens]
        record.clear()
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=engine.device), use_cache=False, logits_to_keep=1)
        counts = []
        for layer in sorted(record):
            idx = record[layer]
            result["top_k"] = idx.shape[1]
            counts.append(torch.bincount(idx.reshape(-1).long(), minlength=num_experts).tolist())
        result["domains"][name] = {"tokens": len(ids), "counts": counts}
        # Keep per-token routes for a short window so examples can be shown token by token.
        result["domains"][name]["sample"] = {
            "tokens": tok.convert_ids_to_tokens(ids[:96]),
            "routes": {str(layer): record[layer][:96].tolist() for layer in sorted(record)},
        }
        print(f"{name:9s} {len(ids):5d} tokens, {len(counts)} layers recorded", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
