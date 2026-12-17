#!/bin/bash
# serve — start the DeepSeek-V4.1-Flash OpenAI-compatible server (long-running).
#
# Recipe, measured on one stock DGX Spark (GB10, 121 GiB unified):
#   -cs 262144  256K context window (exactly half of the 512K ceiling). With the
#               FP8 MLA KV cache (-cq 8,8, ~1.79 KiB/token) the KV footprint at 256K
#               is ~0.48 GiB plus the small DSA pools. Optional: CONTEXT=524288
#               gives the full 512K window — it loads and serves on the same box
#               (verified with a 355k-token prefill) at ~0.5 GiB extra KV and a
#               lower free-memory floor.
#   -cq 8,8     FP8 KV cache quantization — makes the large window fit.
#   -ccs 0      No pinned CPU page-cache tier: pinned pages are unreclaimable on
#               GB10 and the overcommit failure mode is a hard lockup, not an OOM.
#   -rcs 0.5    Recurrent-state checkpoints (unpinned host RAM): follow-up turns
#               adopt the cached prefix instead of replaying the conversation.
#   -embd       Stream the token-embedding table from NVMe (~1.24 GiB saved).
#   -mtp        Speculative drafting (DSpark); EXL3_DSPARK_CONF=0.4 measured best.
#   --prefill-chunk 4096   larger prefill chunks.
#   --slots 4              up to 4 concurrent requests (continuous batching).
#   --no-vision            vision tower lazy-loads on the first image request.
#
# Environment:
#   EXL3_DSPARK_CONF=0.4       draft confidence
#   EXL3_HC_FOLD=1             kernel-launch folding for the mHC sites
#   PYTORCH_ALLOC_CONF=expandable_segments:True
#   TRITON_PTXAS_PATH          ptxas used by Triton (CUDA 13.0 here)
#
# Admission gate: MemFree < 0.9 GiB -> 503 memory_pressure (see docs/memory.md).
# Clock-latch prevention: bin/ec-latch-fix.sh + docs/ec-latch.md.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_DIR="${MODEL_DIR:-$HOME/models/ds41f-tekos-160}"
CONTEXT="${CONTEXT:-262144}"                  # 256K default; CONTEXT=524288 -> 512K
PORT="${PORT:-8080}"
SERVER="${SERVER:-$SCRIPT_DIR/../server/ds41f_server.py}"
LOG="${LOG:-$HOME/ds41f-server.log}"

if pgrep -f "ds41f[_]server[.]py" > /dev/null; then echo "[start] already running"; exit 0; fi
setsid nohup env -u HF_TOKEN \
  EXL3_DSPARK_CONF=0.4 \
  EXL3_HC_FOLD=1 \
  PYTORCH_ALLOC_CONF=expandable_segments:True \
  TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda-13.0/bin/ptxas}" \
  "${PYTHON:-$HOME/venvs/exl3/bin/python}" -u "$SERVER" \
  -m "$MODEL_DIR" -mtp \
  -cs "$CONTEXT" -ccs 0 -rcs 0.5 -embd -cq 8,8 \
  --host 0.0.0.0 --port "$PORT" --model-name deepseek-v4.1-flash \
  --no-vision --prefill-chunk 4096 --slots 4 \
  >> "$LOG" 2>&1 < /dev/null &
echo "[start] launched (ctx=$CONTEXT, cq 8,8, slots 4, chunk 4096, no-vision)"
