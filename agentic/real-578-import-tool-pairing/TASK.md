You are in a checkout of agent-trace, the `agent-strace` Python CLI. Fix the issue described below. Add or update tests if useful. Run the existing tests with `python3 -m pytest`.

# import: a Claude tool result never pairs with its tool call, so OTLP gets two spans per call

## Problem

`import` never links a tool result to its tool call. In `jsonl_import.py`:

- a `tool_call` stores the Claude `tool_use` ID as `request_id` (around line 623);
- a `tool_result` stores it as `tool_use_id` and has no `tool_name` and no `parent_id` (around line 546).

Tool results pair only through `parent_id` (`pairing.TOOL_FALLBACK` is `NO_FALLBACK`, by design: the recorders link them). So every tool call in an imported Claude Code transcript is exported as two unrelated spans.

Repro on main 65b5694, using a Claude Code transcript with one Glob call (prompt, `tool_use` Glob, `tool_result`, final text):

```sh
agent-strace import <transcript>.jsonl
agent-strace export <id> --format otlp-genai --output out.json
```

`out.json` has 5 spans. The two `chat` spans are correct (#564). The tool spans are not:

| Span | What it carries |
|---|---|
| `execute_tool Glob` | the arguments, but no result, and the 1 ms fallback duration |
| `execute_tool tool` | `gen_ai.tool.name` = `tool`, `gen_ai.tool.call.id` = the event ID, no result text, 1 ms |

The same session recorded by hooks gives one `execute_tool Glob` span with its result.

## Why it matters

- With #564 (v0.122.0), import is the path that gives a Claude Code session its model calls and tokens. Its tool spans are now the weak part of the same trace.
- The result text is stored as `content_preview`, which the exporters don't read as a result, so it never reaches `gen_ai.tool.call.result`.
- `gen_ai.tool.call.id` is an agent-strace event ID, not the `toolu_…` ID that the model and the transcript use.
- Readers that pair tool calls (latency, failures, retries, the behavior counts on the root from #567) see one unpaired call and one orphan result per tool call.

## Expected

At import time, link each `tool_result` to the `tool_call` with the same `tool_use` ID: set `parent_id` and a duration, and copy `tool_name`. The way to do it is `pairing.link_response`, as the recorders do. An imported tool call should then export as one `execute_tool {name}` span with its result and the real call ID, like a hook-recorded one. A `tool_result` whose ID matches no call stays unpaired. Sessions imported before the fix need a re-import; that goes in the docs.

## Questions for the fix

- Store the call ID under `tool_use_id` on the `tool_call` as well, keeping `request_id` for readers that use it?
- Which key does the export read the result from (`result` or `content_preview`)? Match what the hooks store, or teach the exporter to read `content_preview`.
- `is_error: true` results: export them as failed tool spans with `error.type`, like hook errors.

