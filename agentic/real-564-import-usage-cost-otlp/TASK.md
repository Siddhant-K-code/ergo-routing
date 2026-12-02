You are in a checkout of agent-trace, the `agent-strace` Python CLI. Fix the issue described below. Add or update tests if useful. Run the existing tests with `python3 -m pytest`.

# Imported Claude Code sessions: recorded model and token usage reach neither cost nor OTLP

## Problem

`agent-strace import` reads a Claude Code transcript and stores each assistant message as an `assistant_response` event with the recorded `model` and `usage` (input, output, cache read and cache creation tokens). Two consumers then ignore that data:

| Consumer | What it reports for the session below |
|---|---|
| `import` summary | `1 LLM requests, 31 tokens` (recorded: 25 in, 6 out) |
| `cost` | estimate from payload sizes: 17 input, 59 output |
| `export --format otlp` / `otlp-genai` | no chat span; no `gen_ai.request.model`, no `gen_ai.usage.*` on any span |

`cost.TokenCounter` switches to recorded usage only for an unpaired `llm_response` (the Codex `PostModelRequest` case). `otlp.py` turns `assistant_response` into a root span event (`gen_ai.assistant.message` / `assistant_response`) and nothing else, so model and token usage never reach a backend.

Hook capture alone records no model usage for Claude Code (hooks see no model calls), so for Claude Code the transcript import is the only source of exact token usage, and it is the path that is dropped.

Found while running OpenTelemetry's GenAI conformance runner on a Claude Code run against the runner's mock Anthropic server (#563): Claude Code's own trace carries the tokens, and the agent-strace export of the same run carries none.

## Reproduce (synthetic transcript, no real data)

```jsonl
{"type":"user","uuid":"u1","parentUuid":null,"sessionId":"s1","timestamp":"2026-11-20T10:00:00.000Z","cwd":"/work","message":{"role":"user","content":"Say hello."}}
{"type":"assistant","uuid":"a1","parentUuid":"u1","sessionId":"s1","timestamp":"2026-11-20T10:00:02.000Z","cwd":"/work","requestId":"req_1","message":{"id":"msg_1","role":"assistant","model":"claude-sonnet-4-5","stop_reason":"end_turn","usage":{"input_tokens":25,"output_tokens":6,"cache_read_input_tokens":0,"cache_creation_input_tokens":0},"content":[{"type":"text","text":"Hello."}]}}
```

```sh
AGENT_TRACE_DIR=$(mktemp -d) agent-strace import t.jsonl     # 31 tokens
AGENT_TRACE_DIR=... agent-strace cost s1                     # 17 in / 59 out (estimated)
AGENT_TRACE_DIR=... agent-strace export s1 --format otlp-genai -o o.json   # only `invoke_agent claude-code`, no tokens
```

Observed on main 45eb496 and on 0.121.1.

## Expected

1. **OTLP.** Each imported model response becomes a model-call span in both formats, as an `llm_request`/`llm_response` pair does today (`chat {model}`, CLIENT, in otlp-genai), with `gen_ai.request.model` / `gen_ai.response.model` from the recorded model, `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` (plus the cache token attributes the exporter already uses), and `gen_ai.response.finish_reasons` from a recorded stop reason. The root span event stays for compatibility.
2. **cost.** Recorded `assistant_response` usage is used instead of the size estimate, with the same rules the Codex path follows (no double count of other events).
3. **One message, one count.** A transcript can split one API message over several lines that share `message.id`; count each message once, as the import summary already does.

## Constraints

- Never invent values. A transcript line has one timestamp, so the span's start time is not recorded. Use a documented rule (for example: start at the preceding event in the same context stream, or a zero-length span at the response time) and mark it, rather than claiming a measured duration.
- Hook-only sessions (no usage recorded) keep today's behaviour.
- `gen_ai.response.id` from the transcript `message.id`, if import stores it, belongs here too; coordinate with #563, which adds response id / model / server address where recorded.
- Docs: commands.md / production.md describe where imported usage appears. Compatibility note: `cost` output changes for imported Claude Code sessions, and OTLP gains spans.

