You are in a checkout of agent-trace, the `agent-strace` Python CLI. Fix the issue described below. Add or update tests if useful. Run the existing tests with `python3 -m pytest`.

# hooks: key pending calls by unique ID, not tool name

## Problem

The hooks path (`hooks.py`) stores pending tool calls in `.agent-traces/.pending-calls.json` keyed by **tool name** (e.g. `"Bash"`). This causes two collision scenarios:

1. **Concurrent agents** sharing the same `AGENT_TRACE_DIR` overwrite each other's pending-call state.
2. **Same tool called twice** before the first result returns — the second call overwrites the first, breaking `parent_id` linkage on the first result.

The same issue exists in the SDK integrations (`integrations/_base.py`) which share a single `.active-session` file and module-level globals, making them unsafe for concurrent multi-agent use.

## Expected behavior

Each pending call should be keyed by a unique call ID (e.g. the `event_id` UUID already generated per event), so concurrent calls to the same tool don't collide.

## Workaround

Give each concurrent agent its own trace directory:

```bash
AGENT_TRACE_DIR=.agent-traces/agent-1 agent-1 &
AGENT_TRACE_DIR=.agent-traces/agent-2 agent-2 &
```

## Context

Raised via a LinkedIn comment from a user who spent six days chasing missing traces caused by `tool_call_id` collision in concurrent agents: https://www.linkedin.com/feed/update/urn:li:activity:7438924835667222528/?dashCommentUrn=urn%3Ali%3Afsd_comment%3A%287466659103914741760%2Curn%3Ali%3Aactivity%3A7438924835667222528%29

## Affected paths

- `src/agent_trace/hooks.py` — `.pending-calls.json` keyed by tool name
- `src/agent_trace/integrations/_base.py` — shared `.active-session` file and module-level globals
- `src/agent_trace/decorator.py` — module-level `_active_store`, `_active_session`, `_active_redact` globals

