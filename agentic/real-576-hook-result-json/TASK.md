You are in a checkout of agent-trace, the `agent-strace` Python CLI. Fix the issue described below. Add or update tests if useful. Run the existing tests with `python3 -m pytest`.

# hooks: tool results sent as objects are stored as a Python repr, not JSON

## Problem

`hooks.py` `_cut_tool_output` stores `str(tool_output)`. When a hook sends `tool_response` as an object, the stored `result` (or `error`) is a Python repr, not JSON. Claude Code sends an object for most tools. For example, Bash sends `stdout`, `stderr`, `interrupted` and `isImage`.

Repro on main 65b5694:

```sh
export AGENT_TRACE_DIR=$(mktemp -d)
echo '{"session_id":"s1","hook_event_name":"SessionStart"}' | agent-strace hook session-start
echo '{"session_id":"s1","hook_event_name":"PostToolUse","tool_name":"Bash","tool_use_id":"t1","tool_input":{"command":"echo hi"},"tool_response":{"stdout":"hi","stderr":"","interrupted":false,"isImage":false}}' \
  | agent-strace hook post-tool
tail -1 "$AGENT_TRACE_DIR"/*/events.ndjson
```

Stored:

```json
"result": "{'stdout': 'hi', 'stderr': '', 'interrupted': False, 'isImage': False}"
```

## Why it matters

- Since #570, `--format otlp-genai` sends `gen_ai.tool.call.result` as JSON. This value does not parse, so it goes out as a JSON string that holds a Python repr. Backends such as Langfuse and Phoenix show the repr.
- A result over 1000 characters is cut, and the cut repr is no longer a complete literal. `runner_summary._unwrap_mapping` and `event_data.parse_mapping` fall back to `ast.literal_eval`, which then fails, so the streams are lost.
- `import` already extracts `stdout`/`stderr` from Claude Code transcripts (`jsonl_import.py` around line 560). The same tool call recorded by hooks and by import stores different text.
- The redaction pass runs on the object before the cut, so this issue is about format, not leaks.

## Affected

- Claude Code `PostToolUse` and `PostToolUseFailure` with an object `tool_response`.
- Codex, Gemini and Cursor when their output is an object.
- Copilot is not affected: it already unwraps `textResultForLlm`.

## Expected

The stored result is readable text. JSON is the default for objects. Bash-shaped output (`stdout`/`stderr`) may store the streams, as `import` does. Truncation keeps the 500- and 1000-character limits. Existing sessions read as before, and the readers that parse a repr keep working on old data.

## Open questions

- Store compact JSON for every object, or extract `stdout`/`stderr` (and `file.content` for Read) first?
- Should a cut JSON value keep its structure (as in #570's export cut) or be cut as text?

