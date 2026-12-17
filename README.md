# DeepSeek-V4.1-Flash on DGX Spark — a 200K-context serving recipe

Production recipe and tooling for serving **DeepSeek-V4.1-Flash-1214** (tekosML EXL3, 1.60 bpw)
on a single **NVIDIA DGX Spark** (GB10, 128 GB unified memory), with an OpenAI-compatible API.

What you get, measured on one stock box (no kernel swaps, no sudo required for the serving path):

| Capability | Measured |
|---|---|
| Context window | 200,640 tokens, loadable and verified end to end |
| Decode, short prompts | 27.8 tok/s (MTP speculative, acceptance ~96 %) |
| Decode at a 190k-token fill | 25.7 tok/s — the sparse-attention path stays flat |
| Prefill | ~290 tok/s, linear to 190k (chunked, streams to disk-tolerant memory) |
| Follow-up turns | Adopt the cached prefix: 3.0 s instead of an 84 s full replay |
| Vision | Image input via the model's vision tower, loaded in 7 s at startup |
| Steady memory after load | ~1.0–1.35 GiB MemAvailable (see [docs/memory.md](docs/memory.md)) |

The design goal throughout was: **no quality loss, no speed loss, no silent crash modes.**
Every flag in the recipe is there because a measurement justified it, and the measurement
harness that produced those numbers ships in this repository.

## Quickstart

```bash
# 1. Model: tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw (EXL3, ~110 GiB)
# 2. Python 3.12 venv with: exllamav3 >= 1.7.4, fastapi, uvicorn, jinja2, pillow
python3 -m venv ~/venvs/exl3
~/venvs/exl3/bin/pip install exllamav3 fastapi uvicorn jinja2 pillow

# 3. Serve (edit MODEL_DIR and KV paths in bin/serve.sh first)
bash bin/serve.sh

# 4. Verify everything (chat, tool round-trip, vision, resume latency, RAM ledger)
~/venvs/exl3/bin/python probes/verify_server.py
```

The server exposes `/v1/chat/completions` (streaming and non-streaming), `/v1/completions`,
`/v1/models` (reports `context_length` and `supports_vision`), and `/health`.

## Architecture

```
bin/serve.sh ──▶ server/ds41f_server.py ──▶ ExLlamaV3 (EXL3 1.60 bpw)
   │                 │  one-request lock, RAM admission gate (503 under pressure),
   │                 │  tool calling (DSML ↔ OpenAI), vision via data:/http URLs
   │                 └─▶ Generator: 200k window, 0.5 GiB recurrent checkpoints,
   │                     streaming embed table, MTP drafting
bin/watchdog.sh (cron */2) ──▶ health check, restart if dead
bin/night-window.sh ──▶ A/B measurement harness: stop server, run probe matrix,
                        patch winners into serve.sh, restart, emit report
bin/golden-night.sh ─▶ optional teacher-forced quality panel (separate signal)
bin/harden.sh ──────▶ optional sudo bundle: OOM protection, daemon diet, journald cap
probes/ ────────────▶ the measurement instruments (probe_wiring.py, verify_server.py)
docs/ ──────────────▶ recipe rationale, GB10 memory physics, benchmark methodology
clients/ ────────────▶ ready-to-copy configs for Continue, Hermes, and Vibe
```

## The recipe, in one line

```bash
-mtp -cs 200704 -ccs 0 -rcs 0.5 -embd   # + EXL3_HC_FOLD=1, EXL3_DSPARK_CONF=0.4
```

Why these values — the short version (long version in [docs/recipe.md](docs/recipe.md)):

- `-cs 200704` — the DSA pools are tiny (0.49 GiB at 200k). Short conversations pay nothing
  for the large window; the indexer scan only grows with *actually filled* context.
- `-ccs 0` — a pinned CPU page-cache tier needs RAM the box does not have after the model
  loads (~1.3 GiB remain). Pinned pages are unreclaimable on GB10, which turns any
  overcommit into a hard lockup instead of an OOM error. Measured and rejected.
- `-rcs 0.5` — recurrent-state checkpoints in *unpinned* host RAM are what make follow-up
  turns fast (prefix adopt). 0.5 GiB covers ~40k tokens of rolling history and leaves the
  prefill floor at a measured 0.62–0.93 GiB MemAvailable, even while a 190k prefill runs.
  1.0 GiB killed a 190k prefill at 93k tokens; 0.5 passed the same test.
- `-embd` — stream the token-embedding table from NVMe per forward (saves ~1.24 GiB).
  Together with the streamed n-gram/Engram tables (~189 GB) this is why the model fits at all.
- `-mtp` + `EXL3_DSPARK_CONF=0.4` — speculative decoding; confidence 0.4 measured best
  (and equals the 1.7.3+ default for sequential drafters).

Two wiring facts that are easy to miss and cost us real latency until found:
`model_init.add_args` parses `-ccs/-dcd/-dcs/-rcs` and the draft flags, but **only the
`Generator(...)` constructor activates them.** If you construct the generator yourself and
pass zeros (as most examples do), you silently run without tiers, without checkpoints, and
with default drafting — every request replays the whole prompt. The server here wires all
of them explicitly. See [docs/recipe.md](docs/recipe.md#wiring).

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

## Tuning harness

`bin/night-window.sh` is the measurement harness used to tune the recipe. It stops the
server, runs an A/B probe matrix (dynamic drafting, hybrid copy-drafting, n-gram RAM cache,
prefill chunk size) against a recorded baseline, combines the winners, re-proves the RAM
profile at a 190k fill if a knob changes memory behavior, patches `bin/serve.sh`, restarts
the server, and writes `night_report.json`. Nothing ships unmeasured.

## Verification

`probes/verify_server.py` runs nine checks against the live server: health, model
metadata, German chat, English code generation, a full tool-call round trip
(`get_weather` → tool args → tool result → answer), vision with a generated image, and
prefix-adopt latency (same conversation twice; the second response must be substantially
faster). It is the acceptance gate after any change.

## Limitations, stated honestly

- One request at a time (a lock serializes generation; throughput-oriented serving is out
  of scope).
- 1.60 bpw is a deep quantization; the manufacturer's teacher-forced eval reports 93.25 %
  top-1 agreement, and our own sanity panel measured 93.75 % — but this is not the full
  16-bit model.
- Decode beyond ~130k filled context costs a few tok/s (sparse-indexer scan grows with
  context; measured 27.8 → 25.7 tok/s from 24k to 190k).
- The disk page-cache tier is intentionally disabled: it requires a pinned CPU tier
  (see above), which this hardware cannot afford.

## References

- [tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) — model card
- [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) — engine (>= 1.7.4)
- [gb10-field-notes](https://github.com/aliaholes/gb10-field-notes) — GB10 memory behavior,
  the MemFree/MemAvailable gap, and documented lockup modes
- [dgx-spark-debloater](https://github.com/sambouli/dgx-spark-debloater) — OS-level daemon diet
- [spark-attic](https://github.com/bertholomus/spark-attic) — optional: lend the 2 GiB display
  carveout back as device memory

## License

MIT — see [LICENSE](LICENSE).
