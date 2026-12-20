# Serving backends compared

Three serving paths exist for DeepSeek-V4.1-Flash on one DGX Spark. All numbers below
are measured on GB10 hardware; see [benchmarks.md](benchmarks.md) for this repo's
exllamav3 path methodology and the linked upstream repositories for the other two.

## 1. MiaAI TensorFold recipe (recommended for raw speed)

`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` — TensorFold engine (Zig/CUDA,
102 upstream patches), EXL3 1.7.1 mul1 at **1.55 bpw**, DSpark speculative decoding,
native CUDA vision (no Python sidecar), `spark-attic` display carveout.

Verified on live headless GB10 (upstream changelog, 2026-12-17):

| Measurement | Value |
|---|---|
| Decode, 4 concurrent thinking streams | 80.8 agg tok/s |
| Cold 852,986-token needle prefill | 1,178 tok/s |
| 4× ~256k live KV (97.7 % of 1M pool) | 1,657 agg tok/s, 4/4 exact hits |
| MemAvailable floor across all stress phases | 3.817 GiB global lowest |
| Accuracy vs 2×-Spark benchmark | 98.8 % (619 problems + 53/53 hard suite) |
| Context | full 1M (1,048,576), 5-bit MLA KV pool |

License: Apache 2.0. Single container via `./start.sh`; host setup steps are mandatory
(headless mode, spark-attic, sysctl tuning) — skipping them causes boot OOM.

## 2. This repo's EXL3 + FastAPI path (controllable, measurement-first)

`server/ds41f_server.py` on ExLlamaV3, tekos EXL3 checkpoint, with the flags evolved
in [recipe.md](recipe.md) (256K default / 512K optional window, FP8 KV option, 4 slots,
thinking mode, lazy vision, prefill chunk 4096).

Measured on the same hardware class (see [benchmarks.md](benchmarks.md)):

| Measurement | Value |
|---|---|
| Decode, short prompts | 65.7 tok/s (greedy + MTP, 33 accepted / 2 rejected) |
| Prefill | ~750 tok/s (52k-token prompt in 69.9 s) |
| Follow-up adopt | 1.9 s vs 28.4 s full replay (15×) |
| Concurrency | 4 slots, 4 concurrent 37.6k-token prefills in 199.8 s |
| Context | 256K default verified, 512K optional, 355k-token prefill verified |

Advantages over the TensorFold path: full source visibility (Python), the RAM admission
gate, the measurement harness (`bin/night-window.sh`), and explicit tier/checkpoint
wiring. Use it when you want to inspect or modify every layer of the serving path;
use the TensorFold recipe when raw throughput and a full 1M window matter most.

## 3. antirez ds4 (GGUF engine family)

`antirez/ds4` — hand-tuned kernels plus selective quantization (IQ2_XXS, Q2_K, MXFP4)
for DeepSeek V4 on Metal/CUDA/ROCm, with DSpark speculative decoding. Community
reports: 39.35 tok/s at 2k context and 27.64 tok/s at 65k on an M5 Max; up to 102+
stable tok/s claimed on GB10-class setups. It is a **different engine paradigm**
(GGUF/llama.cpp family), not an add-on to either path above — evaluate it as an
alternative serving backend, not as an upgrade to TensorFold or ExLlamaV3.

## Which to choose

- **Maximum speed, 1M context, least tuning effort** → MiaAI TensorFold recipe.
- **Full control, inspectability, measurement harness** → this repo's EXL3 path.
- **GGUF ecosystem, Apple Silicon primarily** → antirez ds4.
