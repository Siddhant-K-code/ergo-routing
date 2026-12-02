"""Streaming latency and throughput for Ergo on Amazon Bedrock's OpenAI-compatible endpoint.

Bedrock sends no stream chunks until reasoning ends, so ttft_s is effectively reasoning time and gen_tok_s counts
reasoning plus answer tokens over the whole request. 429 responses are retried with backoff and counted.

Usage: AWS_BEARER_TOKEN_BEDROCK=... python3 bench_bedrock.py [--runs 5] [--concurrency 1,4]
Writes one JSON line per request to results/bedrock_bench.jsonl and prints a summary.
"""

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import statistics
import time
import urllib.error
import urllib.request

PROMPT = (
    "Write a 400-word technical explanation of how a mixture-of-experts transformer routes "
    "tokens to experts, covering the router, top-k selection, load balancing and shared experts."
)


def one_request(base: str, model: str, effort: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['AWS_BEARER_TOKEN_BEDROCK']}",
            "Content-Type": "application/json",
        },
    )
    throttled = 0
    while True:
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=600)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or throttled >= 8:
                raise SystemExit(f"HTTP {e.code}: {e.read().decode()[:500]}") from None
            throttled += 1
            time.sleep(min(60, 5 * 2**throttled))
    first = first_answer = None
    usage = {}
    with resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.perf_counter()
                if first_answer is None and delta.get("content"):
                    first_answer = time.perf_counter()
    end = time.perf_counter()
    out = usage.get("completion_tokens", 0)
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {
        "effort": effort,
        "ttft_s": round((first or end) - t0, 3),
        "time_to_answer_s": round((first_answer or end) - t0, 3),
        "total_s": round(end - t0, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": out,
        "reasoning_tokens": reasoning,
        "throttled_retries": throttled,
        # Bedrock does not stream reasoning tokens, so this counts hidden reasoning plus answer over the whole request.
        "gen_tok_s": round(out / (end - t0), 1) if out else None,
        "hit_max_tokens": out >= max_tokens,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="ap-south-1")
    ap.add_argument("--model", default="global.amazon.ergo-1.0")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--concurrency", default="1,4")
    args = ap.parse_args()
    base = f"https://bedrock-runtime.{args.region}.amazonaws.com/openai/v1"
    out = pathlib.Path(__file__).parent / "results" / "bedrock_bench.jsonl"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for conc in (int(c) for c in args.concurrency.split(",")):
        rows = []
        n = args.runs * conc if conc > 1 else args.runs
        with cf.ThreadPoolExecutor(conc) as pool, out.open("a") as f:
            t0 = time.perf_counter()
            for r in pool.map(lambda _: one_request(base, args.model, args.effort, args.max_tokens), range(n)):
                rows.append(r)
                f.write(json.dumps({**r, "concurrency": conc, "region": args.region, "model": args.model, "time": stamp}) + "\n")
                f.flush()
            wall = time.perf_counter() - t0
        med = lambda k: statistics.median(r[k] for r in rows if r[k] is not None)
        total_out = sum(r["completion_tokens"] for r in rows)
        print(
            f"concurrency={conc} n={len(rows)} ttft_med={med('ttft_s')}s answer_med={med('time_to_answer_s')}s "
            f"total_med={med('total_s')}s out_med={med('completion_tokens')} reasoning_med={med('reasoning_tokens')} "
            f"gen_med={med('gen_tok_s')} tok/s aggregate={total_out / wall:.1f} tok/s "
            f"hit_max_tokens={sum(r['hit_max_tokens'] for r in rows)} "
            f"throttled_retries={sum(r['throttled_retries'] for r in rows)}"
        )


if __name__ == "__main__":
    main()
