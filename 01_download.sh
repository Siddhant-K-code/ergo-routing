#!/usr/bin/env bash
# Download Amazon-FMR/Ergo into $ERGO_CKPT.
#   ./01_download.sh partial   # config, tokenizer, index and shards 1-3 (~24 GB): enough for `ergo_rocm.py selftest`
#   ./01_download.sh full      # everything (~626 GB); resumes where it stopped
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?usage: 01_download.sh partial|full}
ckpt=${ERGO_CKPT:-/data/ergo}
mkdir -p "$ckpt" results
export HF_XET_HIGH_PERFORMANCE=1
args=(Amazon-FMR/Ergo --local-dir "$ckpt")
if [ "$mode" = partial ]; then
  for pat in "*.json" "*.model" "*.jinja" "model-00001-of-*" "model-00002-of-*" "model-00003-of-*"; do
    args+=(--include "$pat")
  done
fi
before=$(du -sb "$ckpt" | cut -f1)
start=$(date +%s)
hf download "${args[@]}"
secs=$(( $(date +%s) - start + 1 ))
after=$(du -sb "$ckpt" | cut -f1)
gbps=$(python3 -c "print(round(($after - $before) / 1e9 / $secs, 3))")
echo "{\"mode\": \"$mode\", \"bytes\": $((after - before)), \"seconds\": $secs, \"gb_per_s\": $gbps}" | tee -a results/download.jsonl
if [ "$mode" = partial ]; then
  python3 -c "print(f'full download at this rate: ~{626 / max($gbps, 1e-3) / 60:.0f} min')"
fi
