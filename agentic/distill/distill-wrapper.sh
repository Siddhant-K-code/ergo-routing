#!/usr/bin/env bash
# Puts `distill` on the agent's PATH with a fixed per-sequence memory db,
# local Ollama embeddings (nomic-embed-text) and the experiment config.
set -euo pipefail
: "${ERGO_DISTILL_DB:?set ERGO_DISTILL_DB}"
real="${ERGO_DISTILL_BIN:-$HOME/.cache/ergo-distill/distill.bin}"
cfg="${ERGO_DISTILL_CONFIG:-$HOME/.cache/ergo-distill/distill.yaml}"
exec "$real" "$@" --config "$cfg" --db "$ERGO_DISTILL_DB" --embedding-provider ollama
