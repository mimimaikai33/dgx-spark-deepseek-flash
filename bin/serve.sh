#!/bin/bash
# serve — start the DeepSeek-V4.1-Flash OpenAI server (long-running).
#
# The recipe, measured on a stock DGX Spark (GB10, 121 GiB unified):
#   -cs 200704  200k context window. DSA pools are tiny (0.49 GiB at 200k); short
#               conversations pay nothing for the large window — the sparse-indexer
#               scan only grows with actually filled context.
#   -ccs 0      No pinned CPU page-cache tier: after the 110-GiB model loads only
#               ~1.3 GiB remain, pinned pages are unreclaimable on GB10, and the
#               overcommit failure mode is a hard lockup. Measured and rejected.
#   -rcs 0.5    Recurrent-state checkpoints (unpinned host RAM) — this is what
#               makes follow-up turns fast: prefix adopt instead of full replay
#               (3.0 s vs 84 s on a 24k conversation). 0.5 GiB keeps the prefill
#               floor at a measured 0.62–0.93 GiB even during a 190k prefill.
#   -embd       Stream the embedding table from NVMe (~1.24 GiB saved), alongside
#               the streamed n-gram tables (~189 GB) that make the model fit at all.
#   -mtp        DFlash speculative drafting; EXL3_DSPARK_CONF=0.4 measured best.
#
# Environment:
#   EXL3_HC_FOLD=1            kernel-launch folding for DeepSeek-V4 mHC sites
#   EXL3_HOST_MEM_RESERVE_MB  pin-guard reserve (only relevant if you enable -ccs)
#
# One request at a time (enforced in the server); RAM admission gate at
# MemFree < 0.9 GiB (503 memory_pressure). See docs/memory.md.
set -euo pipefail
cd "$HOME"

MODEL_DIR="${MODEL_DIR:-$HOME/models/ds41f-tekos-160}"
PORT="${PORT:-8080}"

if pgrep -f "ds41f_server\.py" > /dev/null; then echo "[start] already running"; exit 0; fi
setsid nohup env -u HF_TOKEN \
  EXL3_DSPARK_CONF=0.4 \
  EXL3_HC_FOLD=1 \
  PYTORCH_ALLOC_CONF=expandable_segments:True \
  "${PYTHON:-$HOME/venvs/exl3/bin/python}" -u "$HOME/ds41f_server.py" \
  -m "$MODEL_DIR" -mtp \
  -cs 200704 -ccs 0 -rcs 0.5 -embd \
  --host 0.0.0.0 --port "$PORT" --model-name deepseek-v4.1-flash \
  >> "$HOME/ds41f-server.log" 2>&1 < /dev/null &
echo "[start] launched"
