# DeepSeek-V4.1-Flash on one DGX Spark — a 256K/512K-context serving recipe

Production recipe and tooling for serving **DeepSeek-V4.1-Flash-1214** (tekosML EXL3, 1.60 bpw)
on a single **NVIDIA DGX Spark** (GB10, 128 GB unified memory), with an OpenAI-compatible API:
streaming, tool calling, thinking mode, vision, and up to four concurrent requests.

What you get, measured on one stock box (no kernel swaps, no sudo required for the serving path):

| Capability | Measured |
|---|---|
| Context window | **256K default** (`-cs 262144`); **512K optional** (`CONTEXT=524288`), verified with a 355k-token prefill |
| Decode, short prompt | 65.7 tok/s (greedy + MTP drafting, 33 accepted / 2 rejected) |
| Prefill | ~750 tok/s (52,427-token prompt in 69.9 s) |
| Follow-up turns | Adopt the cached prefix: 1.9 s instead of a 28.4 s replay on a 24k conversation (15×) |
| Concurrency | 4 slots (continuous batching); 4 concurrent 37.6k-token prefills all served in 199.8 s |
| Thinking | `reasoning_content` via `reasoning_effort` / `thinking_mode` / `enable_thinking` |
| Vision | Image input via the model's own tower, lazy-loaded on the first image request |
| Memory after load (256K) | MemFree 2.17 GiB, MemAvailable 1.06 GiB (see [docs/memory.md](docs/memory.md)) |
| Memory after heavy traffic | MemFree 1.88 GiB, MemAvailable 0.26 GiB, server RSS 3.3 GiB (stable) |

## Current production status (2026-12-18)

The reference box also runs the **MiaAI TensorFold recipe**
(`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`) as an alternative serving path:
59–60 tok/s measured locally, full 1M context, 3.8 GiB memory floor across stress
phases. See [docs/serving-backends.md](docs/serving-backends.md) for the three-way
backend comparison (TensorFold vs this repo's EXL3 path vs antirez ds4).

The design goal throughout was: **no quality loss, no speed loss, no silent crash modes.**
Every flag in the recipe is there because a measurement justified it, and the measurement
harness that produced those numbers ships in this repository.

## Quickstart

```bash
# 1. Model: tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw (EXL3, ~110 GiB)
# 2. Python 3.12 venv with: exllamav3 >= 1.7.4, fastapi, uvicorn, jinja2, pillow
python3 -m venv ~/venvs/exl3
~/venvs/exl3/bin/pip install exllamav3 fastapi uvicorn jinja2 pillow

# 3. Serve (edit MODEL_DIR in bin/serve.sh first; CONTEXT=524288 for the 512K window)
bash bin/serve.sh

# 4. Verify everything (chat, tools, thinking, vision, resume latency, RAM ledger)
~/venvs/exl3/bin/python probes/verify_server.py
```

The server exposes `/v1/chat/completions` (streaming and non-streaming), `/v1/completions`,
`/v1/models` (reports `context_length` and `supports_vision`), and `/health`.

## Architecture

```
bin/serve.sh ──▶ server/ds41f_server.py ──▶ ExLlamaV3 (EXL3 1.60 bpw)
   │                 │  up to 4 slots (continuous batching), RAM admission gate
   │                 │  (503 under pressure), tool calling (DSML ↔ OpenAI), thinking
   │                 │  mode (reasoning_content), vision via data:/http URLs
   │                 └─▶ Generator: 256K window (512K optional), FP8 KV cache,
   │                     recurrent checkpoints, streaming embed table, MTP drafting
bin/watchdog.sh (cron */2) ──▶ health check, restart if dead, EC-latch detector
bin/night-window.sh ──▶ A/B measurement harness: stop server, run probe matrix,
                        patch winners into serve.sh, restart, emit report
bin/golden-night.sh ─▶ optional teacher-forced quality panel (separate signal)
bin/harden.sh ──────▶ optional sudo bundle: OOM protection, daemon diet, journald cap
bin/ec-latch-fix.sh ─▶ GB10 clock-latch prevention (chrony without rtcsync)
bin/verify-health.sh ▶ quick power-state probe (clocks under load, fans, rtc)
bin/safe-reboot.sh ──▶ idle 120 s before reboot (second latch trigger)
probes/ ────────────▶ the measurement instruments (probe_wiring.py, verify_server.py)
docs/ ──────────────▶ recipe rationale, GB10 memory physics, benchmarks, EC latch
clients/ ────────────▶ ready-to-copy configs for Continue and Hermes
```

## The recipe, in one line

```bash
-mtp -cs 262144 -ccs 0 -rcs 0.5 -embd -cq 8,8 --prefill-chunk 4096 --slots 4 --no-vision
# + EXL3_DSPARK_CONF=0.4 EXL3_HC_FOLD=1 PYTORCH_ALLOC_CONF=expandable_segments:True
```

Why these values — the short version (long version in [docs/recipe.md](docs/recipe.md)):

- `-cs 262144` — 256K context window, exactly half of the 512K ceiling. With the FP8 KV
  cache (`-cq 8,8`, ~1.79 KiB/token) the KV footprint is ~0.48 GiB at 256K; a 512K
  window (`CONTEXT=524288`) costs ~0.5 GiB more and also works on the same box. 256K is
  the default because it buys ~0.34 GiB MemFree and ~0.58 GiB MemAvailable headroom.
- `-cq 8,8` — FP8 KV cache quantization: what makes the large window fit. The DSA pools
  stay small; short conversations pay nothing for the large window.
- `-ccs 0` — a pinned CPU page-cache tier needs RAM the box does not have after the model
  loads. Pinned pages are unreclaimable on GB10, which turns any overcommit into a hard
  lockup instead of an OOM error. Measured and rejected.
- `-rcs 0.5` — recurrent-state checkpoints in *unpinned* host RAM are what make follow-up
  turns fast (prefix adopt: 1.9 s vs 28.4 s on 24k). 0.5 GiB keeps the prefill floor
  safe even during a large prefill.
- `-embd` — stream the token-embedding table from NVMe per forward (saves ~1.24 GiB).
  Together with the streamed n-gram/Engram tables (~189 GB) this is why the model fits.
- `-mtp` + `EXL3_DSPARK_CONF=0.4` — speculative decoding; confidence 0.4 measured best.
- `--prefill-chunk 4096` — larger prefill chunks, measured in the night-window harness.
- `--slots 4` — up to four concurrent requests via continuous batching.
- `--no-vision` — the vision tower lazy-loads on the first image request (~7 s once).
- Greedy default sampling (`temperature` 0.0) maximizes MTP/DSpark draft acceptance;
  clients can override `temperature`/`top_p`/`top_k` per request.

Two wiring facts that are easy to miss and cost us real latency until found:
`model_init.add_args` parses `-ccs/-dcd/-dcs/-rcs` and the draft flags, but **only the
`Generator(...)` constructor activates them.** If you construct the generator yourself and
pass zeros (as most examples do), you silently run without tiers, without checkpoints, and
with default drafting — every request replays the whole prompt. The server here wires all
of them explicitly. See [docs/recipe.md](docs/recipe.md#wiring).

## Thinking mode

Send any of `reasoning_effort` (`"low"`…`"max"`, or 1–100; `"none"` disables thinking),
`thinking_mode: "thinking" | "chat"`, `thinking: true | false`, `enable_thinking: true | false`
or `chat_template_kwargs`. In thinking mode the prompt is rendered with the model's
`<think>` prefix; the stream returns the reasoning as `reasoning_content` deltas (same
field name OpenAI-compatible clients read), followed by the answer after `</think>`.
Tool calls work in both modes. The effort level maps to the template's reasoning budget
(`low` 50, `medium`/`high` 75, `max` 100).

## Memory model on GB10

Unified memory means CPU RAM, GPU RAM and CUDA allocations share one 121 GiB LPDDR5x pool,
and the failure mode is a **hard lockup without an OOM kill**, not a clean error. The
measured ledger and the protections built around it are documented in
[docs/memory.md](docs/memory.md). In short:

- The server admits requests only above a `MemFree` floor (503 `memory_pressure` below it).
- Maintenance jobs run under a kill-guard that samples `MemAvailable` every 2 s.
- An OOM-protection cron (in `bin/harden.sh`) pins `oom_score_adj=-1000` on the server.
- The kernel's `MemAvailable` estimate runs 1.2–1.5 GiB below `MemFree` on this hardware;
  gate on `MemFree`, not `MemAvailable`.

## The GB10 clock latch

A DGX Spark can come up **latched**: the GPU is capped at ~611 MHz / ~14 W under load while
every request still succeeds — benchmarks silently collapse. It is triggered by the kernel
writing the hardware clock after NTP sync (NVIDIA forum topic 391208) and only cleared by
an AC power cycle. `bin/ec-latch-fix.sh` prevents it (chrony without `rtcsync`),
`bin/verify-health.sh` detects a healthy box, and the watchdog alerts on a frozen `rtc0`.
Full field notes: [docs/ec-latch.md](docs/ec-latch.md).

## Tuning harness

`bin/night-window.sh` is the measurement harness used to tune the recipe. It stops the
server, runs an A/B probe matrix (dynamic drafting, hybrid copy-drafting, n-gram RAM cache,
prefill chunk size) against a recorded baseline, combines the winners, re-proves the RAM
profile at a long fill if a knob changes memory behavior, patches `bin/serve.sh`, restarts
the server, and writes `night_report.json`. Nothing ships unmeasured.

## Verification

`probes/verify_server.py` runs the acceptance checks against the live server: health, model
metadata, German chat, English code generation, a full tool-call round trip
(`get_weather` → tool args → tool result → answer), thinking mode (`reasoning_content`
present with `reasoning_effort`), vision with a generated image, concurrent slots, and
prefix-adopt latency (same conversation twice; the second response must be substantially
faster). It is the acceptance gate after any change.

## Limitations, stated honestly

- Up to 4 concurrent requests share one GPU via continuous batching; aggregate prefill
  throughput stays ~750 tok/s, so a long prompt queue drains at that rate.
- 1.60 bpw is a deep quantization; the manufacturer's teacher-forced eval reports 93.25 %
  top-1 agreement, and our own sanity panel measured 93.75 % — but this is not the full
  16-bit model.
- Decode slows with a filled context (measured 65.7 tok/s on a short prompt vs 17–30 tok/s
  while four long prompts are in flight).
- The disk page-cache tier is intentionally disabled: it requires a pinned CPU tier
  (see above), which this hardware cannot afford.
- The 512K window is verified to load and serve, but the 256K default leaves noticeably
  more free memory; prefer it unless you really need the last 256K.

## References

- [tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) — model card
- [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) — engine (>= 1.7.4)
- [gb10-field-notes](https://github.com/aliaholes/gb10-field-notes) — GB10 memory behavior,
  the MemFree/MemAvailable gap, and documented lockup modes
- [dgx-spark-debloater](https://github.com/sambouli/dgx-spark-debloater) — OS-level daemon diet
- [spark-attic](https://github.com/bertholomus/spark-attic) — optional: lend the 2 GiB display
  carveout back as device memory
- [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) — TensorFold single-Spark recipe (Apache 2.0)
- [antirez/ds4](https://github.com/antirez/ds4) — GGUF-family DeepSeek V4 inference engine

## License

MIT — see [LICENSE](LICENSE).
