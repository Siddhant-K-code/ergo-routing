You are in a checkout of agent-trace, the `agent-strace` Python CLI. Fix the issue described below. Add or update tests if useful. Run the existing tests with `python3 -m pytest`.

# import accepts Codex rollouts and Copilot events.jsonl and writes an empty claude-code session

## Problem

`agent-strace import <file>` reads Claude Code transcripts only, but it accepts any JSONL file. Given a Codex rollout or a Copilot CLI `events.jsonl`, it reports success and writes an empty session labelled as Claude Code:

| Input | Output |
|---|---|
| Codex CLI 0.143 `sessions/**/rollout-*.jsonl` (one turn, one `exec_command` call, recorded usage) | `Imported session rollout-…` — `0 tool calls, 0 LLM requests, 0 tokens`, 2 events, agent `claude-code` |
| Copilot CLI 1.0.112 `session-state/<id>/events.jsonl` (two model calls, one tool call) | `Imported session events` — `0 tool calls, 0 LLM requests, 0 tokens`, 2 events, agent `claude-code` |

Consequences:

- The session looks real in `list`, `replay`, `cost`, `explain` and OTLP export (`invoke_agent claude-code`), but records nothing that happened.
- The Copilot session ID is the file stem, `events`. A second Copilot import is then refused as `Session events is already imported; nothing written.` with exit 0, so it silently drops data.

Observed on main 45eb496 and on 0.121.1. Found while comparing native coding-agent OpenTelemetry against agent-strace exports (#563, #564).

## Expected

1. **Refuse what it can't read.** Before writing anything, recognise the two known non-Claude formats from the first record. That's `session_meta` for a Codex rollout and `session.start` with `producer: copilot-agent` for Copilot. Exit 1 with one line that names the format and says what to do instead, e.g. `… is a Codex rollout; import reads Claude Code transcripts. Capture Codex with hooks: agent-strace setup --cli codex`
2. **Refuse a file with no Claude records.** If no line is a Claude transcript record (`type` in user/assistant/system/summary… with a `sessionId`), exit 1 instead of writing an empty session. Today's behaviour for a real transcript with some unknown lines stays the same.
3. **No file-stem session IDs for unrecognised input.** Falling back to the file name must never produce a generic ID like `events`.

## Not in scope

Full Codex and Copilot transcript import (prompts, model calls, usage and tools). `transcript_import.py` already reads both formats for `skills`, but it keeps only what that report needs and stores no prompts or model output. If a full importer is wanted, it's a separate issue.

## Notes

- `docs/commands.md#import` should say it reads Claude Code transcripts only, and list the error.
- Add a compatibility note: files that used to "import" as empty sessions now fail with exit 1.

