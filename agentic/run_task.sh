#!/usr/bin/env bash
# Run Claude Code headless on one task and grade it. Runs on the laptop.
#
#   agentic/run_task.sh 01-lru-bug ergo [extra claude args]
#
# The model is whatever the ANTHROPIC_* environment points at, so the same script gives a baseline run against a
# hosted model (label it, for example, sonnet). Results go to results/agentic.jsonl, with the diff, test output, the
# Claude Code JSON result and the transcript in results/agentic/<label>/<task>-<time>/.
#
# A task directory with a repo.env is a real task (agentic/real-<issue>-<slug>/, see real_lib.sh): the agent works in
# a checkout of agent-trace at the fix commit's parent, and the run is graded by the fix commit's own tests, which the
# agent never sees. Set AGENT_TRACE_REPO to use another local clone of agent-trace.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
task=${1:?usage: run_task.sh <task-dir> [label]}
label=${2:-ergo}
shift $(($# < 2 ? $# : 2))
results=$here/../results
out=$results/agentic/$label/$task-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out" "$results/traces"

# Give the agent and the grader the same Python with pytest, so no run has to install it into the system Python.
venv=${AGENTIC_VENV:-$HOME/.cache/ergo-agentic-venv}
[ -x "$venv/bin/pytest" ] || { python3 -m venv "$venv" && "$venv/bin/pip" install -q pytest; }
export PATH=$venv/bin:$PATH

tools=(Read Edit Write Glob Grep "Bash(python3:*)" "Bash(python:*)" "Bash(pytest:*)" "Bash(ls:*)" "Bash(cat:*)")
if [ -f "$here/$task/repo.env" ]; then
  kind=real
  # shellcheck source=real_lib.sh
  . "$here/real_lib.sh"
  tmp=$(mktemp -d)
  real_setup "$here/$task" "$tmp"
  unset AGENT_TRACE_REPO
  prompt=$(cat "$here/$task/TASK.md")
  export PATH=$run_venv/bin:$PATH
  tools+=("Bash(git diff:*)" "Bash(git status:*)" "Bash(git log:*)" "Bash(grep:*)" "Bash(find:*)" "Bash(head:*)")
  cd "$work"
else
  kind=toy
  work=$(mktemp -d)
  tmp=$work
  cp -R "$here/$task/." "$work/"
  cd "$work"
  git init -q && printf '__pycache__/\n.pytest_cache/\n.agent-traces/\n' >.git/info/exclude && git add -A && git -c user.email=t@t -c user.name=t commit -qm base
  tests_before=$(cat tests/*.py | shasum)
  prompt=$(cat TASK.md)
fi

# PROMPT_PREFIX goes before the task text in the user prompt (the Distill arm's memory instructions).
[ -n "${PROMPT_PREFIX:-}" ] && prompt="$PROMPT_PREFIX

$prompt"

export AGENT_TRACE_DIR=$results/traces
traces_before=$(ls "$AGENT_TRACE_DIR" | wc -l)
start=$(date +%s)
claude -p "$prompt" \
  --output-format json \
  --allowedTools "${tools[@]}" \
  "$@" >"$out/claude.json" 2>"$out/claude.stderr" || true
seconds=$(($(date +%s) - start))

tampered=false
tests_passed=null tests_failed=null
if [ "$kind" = real ]; then
  # The agent's own diff, before the hidden tests go in. Editing a test is recorded, not failed: the hidden tests
  # replace the files they cover.
  git add -A && git diff --cached "$BASE" >"$out/diff.patch"
  [ -z "$(git diff --cached --name-only "$BASE" -- tests)" ] || tampered=true
  if real_grade "$here/$task" "$out/pytest.txt"; then pass=true; else pass=false; fi
else
  [ "$(cat tests/*.py | shasum)" = "$tests_before" ] || tampered=true
  if python3 -m pytest -q -p no:cacheprovider tests >"$out/pytest.txt" 2>&1 && [ "$tampered" = false ]; then pass=true; else pass=false; fi
  git add -A && git diff --cached >"$out/diff.patch"
fi

session=$(jq -r '.session_id // empty' "$out/claude.json" 2>/dev/null || true)
transcript=""
if [ -n "$session" ]; then
  transcript=$(find "${CLAUDE_CONFIG_DIR:-$HOME/.claude}/projects" -name "$session.jsonl" 2>/dev/null | head -1)
fi
[ -n "$transcript" ] && cp "$transcript" "$out/transcript.jsonl"
# The agent-strace hooks record the session when installed; import the transcript only if they did not.
if [ "$(ls "$AGENT_TRACE_DIR" | wc -l)" -eq "$traces_before" ] && [ -n "$transcript" ] && command -v agent-strace >/dev/null; then
  agent-strace --trace-dir "$AGENT_TRACE_DIR" import "$transcript" >"$out/agent-strace-import.txt" 2>&1 || true
fi

jq -nc \
  --arg task "$task" --arg label "$label" --arg session "$session" --arg kind "$kind" \
  --argjson pass "$pass" --argjson tampered "$tampered" --argjson seconds "$seconds" \
  --argjson tests_passed "$tests_passed" --argjson tests_failed "$tests_failed" \
  --slurpfile r <(cat "$out/claude.json" 2>/dev/null || echo '{}') \
  '{task: $task, label: $label, kind: $kind, pass: $pass, tests_edited: $tampered, wall_s: $seconds,
    session_id: $session, turns: ($r[0].num_turns // null), is_error: $r[0].is_error,
    cost_usd: ($r[0].total_cost_usd // null), time: (now | todate)}
   + (if $kind == "real" then {tests_passed: $tests_passed, tests_failed: $tests_failed} else {} end)' \
  | tee -a "$results/agentic.jsonl"
rm -rf "$tmp"
