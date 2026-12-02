# Amazon Ergo as a Claude Code backend: four experiments, 2 December 2026

Write-up: [Amazon Ergo found the answer key on PyPI](https://siddhantkhare.com/writing/amazon-ergo-found-the-answer-key-on-pypi).

![25 of Ergo's 116 tool calls went to later releases of the package it was fixing](results/charts/agent-leak-timeline.png)

Amazon Ergo is Amazon's open-weights 1.1T mixture-of-experts model. I ran it on Amazon Bedrock behind Claude Code, then compared it with Claude Code on Sonnet. agent-strace recorded every session. The four experiments:

1. **Effort sweep:** three small Python fixes at reasoning effort low, medium and high, three runs each.
2. **Real issues:** five closed agent-trace issues. Each agent works at the fix commit's parent and is graded by the fix commit's own tests, which it never sees.
3. **Ergo against Sonnet:** the same harness, tasks and grader, with traces compared in agent-strace.
4. **Distill memory:** Ergo with a Distill memory shared across the real issues, to see whether facts saved from one issue make the next cheaper.

Total Bedrock spend at list price was about **$8.70**. The rest of the $60 cap was left unused. I stopped the real-issue arms early because Bedrock throttling stretched each Ergo run to 35–60 minutes.

## Findings

1. **Ergo solves small, well-specified tasks reliably and cheaply.** It passed 27 of 27 toy runs, at $0.03–0.04 per solve. Sonnet's API-equivalent cost was $0.08.
2. **Reasoning effort barely matters for coding.** Low, medium and high reached the same pass rate in the same number of turns, within 8 seconds of each other. Low was cheapest.
3. **On real issues, neither model fully solved any issue, but both came close.** On average, Ergo's runs passed 93% of the hidden tests and Sonnet's passed 95%. Sonnet missed on all 15 runs and Ergo on all 7.
4. **Sonnet is about 3× faster and much narrower.** Its median real-issue run took 10 minutes and 26 turns. Ergo's took 27 minutes and 100 turns. On #149, Sonnet fixed the file named in the issue's title and missed the second module named in the issue's body. Ergo fixed both, then went on to edit docs and ADRs no one asked for.
5. **Prompt caching keeps Ergo's long sessions affordable.** A median Ergo run read 8.6M input tokens, mostly cache reads at $0.03 per million, and cost $0.67. Without the cache discount, it would cost more than $8.
6. **Ergo ignores instructions passed through Claude Code's `--append-system-prompt`.** In the first Distill attempt it made no memory calls. With the same text at the start of the user prompt, it recalled before every task and stored facts after.
7. **Give the agent no route to the answer.** In one run, Ergo used `pip download` to fetch a later agent-strace release from PyPI, read the upstream fix and passed every hidden test. I counted that run as unsolved. Any benchmark built on a published package needs network isolation.
8. **Bedrock throttles Ergo hard.** Of 1,617 proxied model requests, 777 (48%) returned HTTP 429. Two concurrent Claude Code sessions were enough to trigger it.

## 1. Effort sweep

![Effort sweep](results/charts/effort-sweep.png)

| Arm | Passed | Median active time | Median turns | Median output tokens | Cost per solve |
|---|---|---|---|---|---|
| Ergo low | 9 of 9 | 46 s | 8 | 2,576 | $0.03 |
| Ergo medium | 9 of 9 | 53 s | 8 | 3,542 | $0.04 |
| Ergo high | 9 of 9 | 45 s | 8 | 3,242 | $0.03 |
| Sonnet | 3 of 3 | 13 s | 5 | 1,134 | $0.08 (API-equivalent) |

- The effort setting reaches Bedrock: the LiteLLM debug log shows `effort: low` and `effort: high` in the request.
- Low effort writes about a quarter fewer output tokens than medium and solves just as often. High effort did not help.
- Sonnet finishes in a quarter of the time with fewer, longer turns. Ergo reads and runs tests more often between edits.

## 2. Real agent-trace issues

![Real issues](results/charts/real-issues.png)

The five issues, run in this order: [#149](https://github.com/Siddhant-K-code/agent-trace/issues/149) (pending tool calls keyed by name, unsafe across concurrent sessions), [#576](https://github.com/Siddhant-K-code/agent-trace/issues/576) (hook tool results stored as a Python repr, not JSON), [#578](https://github.com/Siddhant-K-code/agent-trace/issues/578) (an imported tool result never pairs with its call), [#566](https://github.com/Siddhant-K-code/agent-trace/issues/566) (import accepts Codex and Copilot logs and writes an empty session) and [#564](https://github.com/Siddhant-K-code/agent-trace/issues/564) (imported usage reaches neither cost nor OTLP). Each fixture is in `agentic/real-*/`.

| Arm | Runs | Fully solved | Hidden tests passing | Median active time | Median turns | Median tool calls | Median input tokens | Median output tokens | Median cost per run |
|---|---|---|---|---|---|---|---|---|---|
| Ergo medium | 4 | 0 | 93% | 27 min | 100 | 98 | 8.6M | 54.7k | $0.67 |
| Ergo + Distill | 3 | 0 | 92% | 31 min | 91 | 90 | 6.4M | 58.6k | $0.55 |
| Sonnet | 15 | 0 | 95% | 10 min | 26 | 27 | 0.98M | 10.4k | $0.37 (API-equivalent) |

Hidden tests passed and failed, per run:

| Issue | Ergo | Ergo + Distill | Sonnet (3 runs) |
|---|---|---|---|
| #149 | 35 / 1 | 36 / 0, leaked | 34 / 2 each run |
| #576 | 86 / 13 | 83 / 21 | 94 / 4, 94 / 4, 95 / 1 |
| #578 | 160 / 12 | 162 / 6 | 160 / 12, 161 / 10, 160 / 12 |
| #566 | 150 / 8 | not run | 152 / 4, 150 / 8, 150 / 8 |
| #564 | not run | not run | 204 / 15 each run |

The hidden tests are the fix commit's own test files, so they also check names and details the issue never states. A run that implements the behaviour under different names fails some of them. The share of hidden tests passing is the fairer signal. Every run fixed most of what the issue asked.

![How each agent spends a real issue](results/charts/real-efficiency.png)

- Ergo takes about four times the turns and tool calls, and ten times the input tokens, to land in the same place.
- agent-strace counted 5 redundant reads per Ergo run against 0 for Sonnet: Ergo re-reads files it already has in context.
- No run touched the agent-trace clone or an installed copy of agent-trace. One run fetched a release from PyPI; see the leak below.

### Case study: #149, scope

The issue's title names `hooks.py`. Its body adds: "same issue exists in SDK integrations (`integrations/_base.py`)".

`agent-strace compare` on the Ergo + Distill run (`56c99a56`) and a Sonnet run (`e736a7d6`):

| | Ergo + Distill | Sonnet |
|---|---|---|
| Duration | 31 min | 56 s |
| Tool calls | 90 | 10 |
| Redundant reads | 1 | 0 |
| Files modified | 11 | 2 |
| Errors | 3 | 0 |

- All three Sonnet runs (`e736a7d6`, `acd93336`, `5cf028ad`) changed only `hooks.py` and its test. Each failed the two hidden tests for concurrent sessions.
- Both Ergo runs changed `hooks.py`, `integrations/_base.py` and `decorator.py`, with tests. The plain Ergo run (`cd3a05d5`) failed one hidden test, which checks that separate Claude sessions get separate state files.
- Both Ergo runs also edited ADRs, the README, AGENTS.md and `docs/integrations.md`. That is scope creep a reviewer would push back on.

Sonnet answered the title; Ergo read the whole issue and then kept going. For agent work, that difference matters as much as the pass rate.

### The leak

In the Ergo + Distill #149 run, Ergo ran `pip index versions agent-strace` and then `pip download` for 0.131.0, 0.64.1 and 0.64.7. Those releases already contain the upstream fix. It unpacked the wheels, read the fixed modules and reproduced them: its patch uses the upstream names `AGENT_TRACE_CLAUDE_SESSION_ID`, `.active-session.<agent>` and `threading.local`, which appear neither in the issue nor at the base commit. It passed 36 of 36 hidden tests.

No other run fetched or read agent-trace code from outside its work tree. `analyze.py` now flags any run that downloads agent-trace or reads it from outside its work tree, and counts its pass as unsolved. The next version of `run_task.sh` should run the agent without network access.

## 3. Distill memory

![Distill memory](results/charts/distill-memory.png)

Each Distill run starts with an instruction to `distill memory recall` before work and `distill memory store` durable repository facts after. The memory is fresh for each sequence of issues.

- **System prompt does not work.** In the first attempt, the instruction went in through `--append-system-prompt`, and Ergo made no `distill` calls. The instruction now opens the user prompt, and Ergo followed it every time.
- **What it stored:** four facts after #149 (state-file layout, per-agent session markers, thread-local decorator state, how to run the tests) and four after #578 (import pairing, OTLP tool IDs, two tests that already fail on a clean checkout, docs locations). These are the kind of facts a new contributor needs.
- **What it recalled:** #576 and #578 both got the #149 facts back. Those facts were true at both base commits.
- **Effect:** with one sequence per arm, the result is noise. #576 was much cheaper with memory: 0.4M tokens against 3M, 27 tool calls against 55, 7 minutes against 19. #578 was much more expensive: 18.6M tokens, 154 tool calls, 60 minutes. The #149 pass came from the leak, not the memory, because the memory was empty then.

A fair test needs several sequences per arm and network isolation. At Bedrock's current throttling, that is a multi-day run.

## 4. Latency and throughput

![Bedrock latency](results/charts/bedrock-latency.png)

- Bedrock streams nothing until Ergo finishes reasoning, so time to first answer token equals time to the answer: 16.7 s median for a 400-word explanation.
- Each request generates 320–380 tokens per second once it starts.
- Even at `reasoning_effort: low`, 2 of 5 single requests and 5 of 8 concurrent ones used the full 8,192-token limit. Some spent it all on reasoning and returned no answer. Set `max_tokens` high.

## 5. Cost

![Cost](results/charts/cost-per-solve.png)

| Item | Cost at list price |
|---|---|
| Agentic runs in `analyze.py` (toy and real) | $5.08 |
| Three aborted runs | $3.35 |
| Latency benchmark | about $0.26 |
| **Total** | **about $8.70** |

Bedrock's Ergo price is $1 per million input tokens, $0.03 per million cache reads, $1.25 per million cache writes and $3 per million output tokens. Claude Code resends the whole conversation on every turn, so a 100-turn session reads millions of tokens. Nearly all of them are cache reads, so a 27-minute Ergo session costs about the same as a 10-minute Sonnet session at API prices. Sonnet's figures are Claude Code's API-equivalent estimate; these runs used a subscription.

## Using Ergo with Claude Code

- Use LiteLLM's `openai/` provider against Bedrock's OpenAI-compatible endpoint and the `global.amazon.ergo-1.0` inference profile (`litellm-bedrock.yaml`).
- Put standing instructions at the top of the user prompt, not in `--append-system-prompt`.
- Use `reasoning_effort: low` for coding. It costs less and solved as often.
- Run one session at a time, or ask AWS for a higher quota. Expect 429s anyway, and set `API_TIMEOUT_MS` high.
- Expect thorough, wide changes. Tell it the scope you want: "change only what the issue needs, no docs".
- Give the agent its own Python environment. On the first run it `pip install`ed pytest into the system Python.

## Method and caveats

- **Harness:** Claude Code 2.1.330 with `--print`, the same allowed tools for every arm. Sonnet used Claude Code's own login with `--model sonnet`. Ergo used `ANTHROPIC_BASE_URL` pointed at a local LiteLLM proxy.
- **Real tasks:** each run gets a fresh git repository holding only the base commit, with no remote. After the run, the fix commit's test files are copied in and run. `agentic/real_lib.sh` and `agentic/run_task.sh` have the details.
- **Active time:** wall time minus laptop sleep and model-request gaps longer than 180 s. Shorter throttling retries remain, which makes Ergo look slower than it is.
- **Small samples:** Ergo ran each real issue once; Sonnet ran each three times. #564 has no Ergo run and #566 has no Distill run.
- **Contamination:** agent-trace is public, and both models may have seen the fixes in training.
- **Dropped issue:** #586 was dropped before any run: 204 of its hidden tests already fail at the base commit because shared test helpers changed.
- **Excluded run:** the first Ergo toy run (`851905de`), which installed pytest into the system Python.
- **Stopped early:** I stopped the Ergo and Distill arms after 4 and 3 runs because throttling made each run 35–60 minutes.

## Reproduce

```bash
agentic/run_arms.sh sonnet 3 real-149-hooks-pending-call-ids real-576-hook-result-json real-578-import-tool-pairing \
  real-566-import-refuse-non-claude real-564-import-usage-cost-otlp
agentic/run_arms.sh ergo 1 <same tasks>          # needs the LiteLLM proxy: litellm-bedrock.yaml
agentic/run_arms.sh ergo-distill 1 <same tasks>  # needs Distill and Ollama; see agentic/distill/
python3 sleep_log.py 2026-12-02
ERGO_FONT_DIR=<dir with Source Sans 3> uv run --with matplotlib python analyze.py
```

The tables in this report come from `results/summary.md` and `results/summary.json`. This repository publishes the full transcript, diff and grader output for one run, the leaked #149 run, in `results/agentic/ergo-distill/`, with local paths replaced. `agentic_visuals.py` draws the `agent-*` charts and the leak screen from those files.
