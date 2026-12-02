#!/usr/bin/env bash
# Runs one experiment arm over a set of tasks, repeated.
#   agentic/run_arms.sh <arm> <repeats> <task>...
# Arms:
#   sonnet            Claude Code on its own login, --model sonnet (no Bedrock cost)
#   ergo | ergo-low | ergo-high
#                     Claude Code through the LiteLLM proxy (litellm-bedrock.yaml) at that reasoning effort
#   ergo-distill      ergo, plus a Distill memory shared across the tasks of one repeat: each repeat runs the tasks
#                     in the given order against a fresh memory db, and the task prompt opens with an instruction to
#                     recall at the start and store durable repository facts at the end (distill/memory-prompt.md).
#                     Ergo ignored the same instruction given via --append-system-prompt, so it is in the user prompt.
# The proxy must be running; its key is read from LITELLM_MASTER_KEY or /tmp/ergo_master_key.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
arm=$1 repeats=$2; shift 2
runner=${RUNNER:-$here/run_task.sh}

ergo_env() {
  local m=$1
  export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
  ANTHROPIC_AUTH_TOKEN=${LITELLM_MASTER_KEY:-$(cat /tmp/ergo_master_key)}
  export ANTHROPIC_AUTH_TOKEN
  for v in ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL \
    ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL; do export "$v=$m"; done
  export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 API_TIMEOUT_MS=1800000
  unset CLAUDE_CODE_USE_BEDROCK ANTHROPIC_API_KEY
}

for r in $(seq "$repeats"); do
  case $arm in
    ergo-distill)
      export ERGO_DISTILL_DB=${DISTILL_DB_DIR:-$HOME/.cache/ergo-distill}/memory-r$r-$(date +%s).db
      export PATH=$HOME/.cache/ergo-distill/bin:$PATH
      ;;
  esac
  for task in "$@"; do
    case $arm in
      sonnet)
        (unset ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL \
          ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL ANTHROPIC_SMALL_FAST_MODEL \
          CLAUDE_CODE_SUBAGENT_MODEL CLAUDE_CODE_USE_BEDROCK ANTHROPIC_API_KEY
          "$runner" "$task" claude-sonnet --model sonnet) || true ;;
      ergo | ergo-low | ergo-medium | ergo-high)
        (ergo_env "$arm"; "$runner" "$task" "$arm") || true ;;
      ergo-distill)
        (ergo_env ergo; PROMPT_PREFIX=$(cat "$here/distill/memory-prompt.md") \
          "$runner" "$task" ergo-distill --settings "$here/distill/settings.json") || true ;;
      *) echo "unknown arm $arm" >&2; exit 2 ;;
    esac
  done
done
