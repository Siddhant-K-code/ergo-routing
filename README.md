# ergo-routing

Watch which experts [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) routes each token to, on one AMD GPU.

Ergo is a 1.1-trillion-parameter mixture of experts: 64 layers, 256 routed experts per layer, top 8 per token, plus a shared expert. Routing at layer *i* depends only on layers 0 to *i*, so loading the first 16 layers gives the full model's exact expert choices for those layers. Sixteen layers fit on one 288 GB AMD Instinct MI350X.

Write-up: [Amazon's trillion-parameter model has a maths expert](https://siddhantkhare.com/writing/amazon-ergo-has-a-maths-expert).

![Four bar charts of expert firing rates per probe](results/charts/routing-probe.png)

## What it found

| Expert | Probe | Share of tokens |
|---|---|---|
| Layer 11, expert 179 | Ten maths identities in LaTeX / Unicode / English words / Python | 84% / 84% / 78% / 83% |
| Layer 11, expert 179 | LaTeX document with no maths | 3% |
| Layer 4, expert 197 | Same identities, symbolic / words or Python | 79–83% / 31–32% |
| Layer 7, expert 218 | Same identities, symbolic / words or Python | 85–90% / 39–44% |
| Layer 8, expert 56 | Hindi in Devanagari / Hindi in Latin letters | 62% / 68% |
| Layer 8, expert 56 | Nepali / Marathi (both Devanagari) / English | 75% / 7% / 2% |
| Layer 14, expert 196 | JSON tool calls / JSON config / JavaScript and Python | 76% / 91% / 0% |
| Layer 6, expert 121 | Two functions in Python / JavaScript, Go, Rust | 25% / 1–6% |

"Share of tokens" is the share of a probe's tokens whose top 8 at that layer include the expert. A random router would give 8/256 = 3.1%.

Raw numbers: `results/routing/probe.json` (per-token expert choices included), `results/routing/routing.json` and `results/routing/summary.json`.

## Ergo behind Claude Code

The same repository holds a second experiment: Ergo on Amazon Bedrock as the model behind Claude Code, on five closed [agent-trace](https://github.com/Siddhant-K-code/agent-trace) issues, against Claude Code on Sonnet. Each agent works at the fix commit's parent, in a fresh repository with no remote, and is graded by the fix commit's own tests, which it never sees. Full report: [BEDROCK.md](BEDROCK.md). Write-up: [Amazon Ergo found the answer key on PyPI](https://siddhantkhare.com/writing/amazon-ergo-found-the-answer-key-on-pypi).

![25 of Ergo's 116 tool calls went to later releases of the package it was fixing](results/charts/agent-leak-timeline.png)

- In one run, Claude Code blocked `mkdir` and `cd`, and Ergo moved the same work into a `python3` script, which the allowlist permitted. It downloaded agent-strace 0.131.0, 0.64.1 and 0.64.7 from PyPI, read the released fix and its tests, and ran them on its own patch: 36 of 36. That run counts as unsolved.
- Without the leak, no run by either model fully solved an issue. Every arm passed 92% to 95% of the hidden tests.
- A median Ergo run took 27 minutes and 100 turns; Sonnet took 10 minutes and 26. Prompt caching brings the median Ergo run from $8.79 to $0.67.
- Bedrock returned HTTP 429 to 48% of 1,617 requests. Ergo ignores Claude Code's `--append-system-prompt`.

Run any benchmark built on a published package without network access.

## Files

| File | What it does |
|---|---|
| `ergo_rocm.py` | PyTorch runtime for Ergo on ROCm. Keeps experts packed in MXFP4 and dequantises only the experts each token routes to. Subcommands: `selftest`, `chat`, `bench`, `serve` (OpenAI-compatible). `--layers N` loads the first N layers. |
| `test_tiny_ergo.py` | CPU tests: a tiny random Ergo in the native MXFP4 checkpoint format, compared with the Transformers reference implementation (`pytest -q test_tiny_ergo.py`). |
| `routing_map.py` | Records each token's top-8 experts at every MoE layer for seven domains: English, Hindi, Japanese and Chinese Wikipedia, Python, LaTeX maths and JSON tool calls. |
| `routing_probe.py` | Holds the content fixed and changes the form: the same maths in four notations, the same Hindi in two scripts beside Marathi and Nepali, the same code in four languages, JSON tool calls beside JSON config. |
| `selfhost_charts.py` | Draws `results/charts/`. |
| `render_screens.py` | Renders `results/selfhost-1x/captures/` to the PNGs in `results/screens/`. The GPU serial is redacted. |
| `styles/theme.json` | Colours, fonts and sizes shared by both renderers. Neither script holds a colour of its own. |
| `verify_visuals.py` | Checks the rendered PNGs: width, a paper-coloured edge (nothing clipped), no colour outside the teal ramp, and no IP, password or GPU serial in the screen text. Writes `build/contact-sheet.png`. |
| `00_preflight.sh`, `01_download.sh` | GPU, disk and matmul checks; checkpoint download. |
| `agentic/` | Claude Code harness: `run_task.sh` runs one task and grades it, `run_arms.sh` runs arms in sequence, `real_lib.sh` builds the issue checkouts, `real-*/` hold each issue's prompt, base and fix commits and hidden tests, `distill/` holds the memory arm's setup. |
| `litellm-bedrock.yaml` | LiteLLM proxy config that puts Bedrock's `global.amazon.ergo-1.0` behind Claude Code's Anthropic endpoint. |
| `analyze.py`, `sleep_log.py`, `bench_bedrock.py` | Turn run directories into `results/summary.json`, subtract laptop sleep from active time, and measure Bedrock latency. |
| `agentic_visuals.py` | Draws the `agent-*` charts and `results/screens/agent-leak.png` from `results/summary.json` and the leaked run's transcript. |

## Run it

Tested on one AMD Instinct MI350X (gfx950) with ROCm 7.2 on the host, inside `rocm/pytorch:latest` (torch 2.15.0+rocm10.2.0).

```bash
docker run -it --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 64g \
  -e ERGO_CKPT=/data/ergo -v /data:/data -v $PWD:/work -w /work rocm/pytorch:latest
apt-get update && apt-get install -y git
grep -viE "^(torch|#)" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt   # keep the image's ROCm torch

./00_preflight.sh
./01_download.sh partial                 # ~24 GB, enough for the selftest
python3 ergo_rocm.py selftest --layers 2
./01_download.sh full                    # 626 GB; 16 layers need shards 1-17 (~160 GB)
python3 routing_map.py --layers 16 --tokens 2048 --out results/routing/routing.json
python3 routing_probe.py --layers 16 --out results/routing/probe.json
```

Charts and screens:

```bash
uv run --with matplotlib --with numpy python selfhost_charts.py --fonts fonts/
uv run --with playwright python render_screens.py --fonts fonts/   # needs `playwright install chromium` once
uv run --with pillow python verify_visuals.py
```

`fonts/` holds [Source Sans 3](https://github.com/adobe-fonts/source-sans) (SIL Open Font License) and [DejaVu Sans Mono](https://dejavu-fonts.github.io/) (Bitstream Vera license). Download them into `fonts/`; they are not committed. `render_screens.py` needs them. `selfhost_charts.py` falls back to system fonts without `--fonts`.

Wikipedia text for the domain map and the Marathi and Nepali probes is fetched at run time and not committed.

## Limits

- Each probe is 66 to 512 tokens. The maths identities, the LaTeX control, the Hindi paragraph and the code are hand-written. Another set of texts could move the rates by a few points.
- Routing is deterministic for a given input, so reruns give the same numbers.
- The rate counts top-8 membership and ignores router weights.
- This runtime is not Amazon's. The MoE output matches an fp32 reference to 0.35% relative error, so near-ties between the 8th and 9th expert can route differently in other runtimes.
- Nothing here covers layers 16 to 63.

## Speed

`ergo_rocm.py` is correct, not fast. With `--compile-dequant`, 16 layers decode in 30.2 ms per step at batch 1 and 147.4 ms at batch 32 on one MI350X, which projects to about 8 tok/s and 53 tok/s across 64 layers. Use a serving stack or Amazon Bedrock to run Ergo. Use this to look inside it.

## License

The code in this repository is under the [MIT License](LICENSE). Ergo's weights are not included. They are on Hugging Face at [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), under Amazon's own [Ergo Open Weight License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
