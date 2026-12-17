# Benchmarks and methodology

All numbers were produced by the tools in this repository, on one stock DGX Spark,
driver 580.196.07, ExLlamaV3 1.7.4, unless noted otherwise. Where a claim depends on a
run, the JSON artifact path is given so the run can be re-executed and compared.

**Always check the box is healthy first** (`bin/verify-health.sh`): a latched GB10 runs
at ~611 MHz / ~14 W and every number below collapses while every request still succeeds.
See [ec-latch.md](ec-latch.md).

## Instruments

- `probes/probe_wiring.py` — loads the model with a given flag set, runs a warmup, a
  24k-token prompt (prefill + 32/64-token decode), an idle trim window, an adopt probe
  (same prompt + suffix — measures checkpoint resume), and an optional long-fill probe
  (190k). Records per-phase `MemFree`/`MemAvailable`, torch reserved, prefill and decode
  throughput, and MTP acceptance/rejection counts.
- Every long job runs under the kill-guard (2 s `MemAvailable` sampling, 0.4 GiB floor,
  240 s grace covering the load phase).
- `probes/verify_server.py` — end-to-end checks against the live server, including the
  timed resume-latency pair (a conversation sent twice; the second response must
  finish under 70 % of the first's total time).

## Current recipe (256K default, `-cq 8,8`, 4 slots, healthy box)

Measured 2026-12-17 after an AC power cycle + `bin/verify-health.sh` (1969 MHz / 54.7 W
under load, fans ~2400 RPM, `STA_UNSYNC=True`). Server load time: 87 s.

| Measurement | Value |
|---|---|
| Single short decode (greedy + MTP) | 65.7 tok/s (`accepted_draft 33 / rejected_draft 2`) |
| Fresh 52,427-token prefill | 69.9 s → 749.7 tok/s |
| 44,410-token prefill | 59.0 s → 752.2 tok/s |
| Adopt, 24k conversation | 28.4 s first pass → 1.9 s follow-up (15×) |
| Repeated 44k prefix | 4.5 s (cached prefix adopt) |
| 4 concurrent short requests | wall 3.6 s, all four OK (per-job 8.8–27.8 tok/s) |
| 4 concurrent distinct 37.6k prefills | wall 199.8 s, all four OK (~750 tok/s aggregate) |
| Decode while 4 long prompts are in flight | 17–30 tok/s per stream |
| MemFree / MemAvailable after load | 2.17 GiB / 1.06 GiB (swap 33 MiB) |
| MemFree / MemAvailable after traffic | 1.88 GiB / 0.26 GiB, server RSS 3.37 GiB (stable) |

Notes:

- The 4-concurrent-prefill test used four in-textually-distinct prompts so no prefix was
  shared. An earlier run with identical prompts looked much faster because the shared
  prefix was adopted — that is a cache win, not prefill throughput.
- Concurrency bug found and fixed on the way: with 4 slots the Rust tokenizer raised
  "Already borrowed" on concurrent encodes (2 of 4 requests failed). The server now
  serializes tokenizer access with a lock; 4/4 requests pass.
- Server RSS grows from ~2.0 GiB after load to ~3.3 GiB once large/concurrent prefills
  have run (checkpoint budget + host buffers) and then stays bounded.

## 512K window (optional, `CONTEXT=524288`)

- Loads and serves on the same box: a 355,210-token prompt completed a prefill with
  `-cs 524288 -cq 8,8` (4 slots), and 177,610-token prefills completed.
- Costs ~0.34 GiB MemFree / ~0.58 GiB MemAvailable versus the 256K default (see the
  ledger in [memory.md](memory.md)).
- Note: the 512K runs above were taken while the box was latched (611 MHz), so their
  tok/s numbers are not comparable to the table above; only the capacity claims are.

## Earlier baseline (200K window, `-cs 200704`, previous build)

| Measurement | Value |
|---|---|
| Model load | 150 s |
| CUDA reserved after load (200k window) | 111.26 GiB |
| Prefill, 24k prompt | 285.5 tok/s |
| Decode, 24k prompt, MTP | 27.8 tok/s (acc 26/4) |
| Follow-up adopt (24k + suffix) | 3.04 s vs. 84.06 s first pass |
| Prefill, 190k growth (24k adopted + 166k cold) | 297.3 tok/s |
| Decode at 190k fill, MTP | 25.7 tok/s (acc 53/2) |
| MemAvailable floor during the 190k prefill | 0.62–0.93 GiB (plateau) |
| MemAvailable after the 190k conversation | 1.34 GiB |

Verification suite after that deploy: 9/9 PASS (chat DE, code EN, tool round-trip
with argument extraction and tool-result answer, vision on a generated image, resume
latency 73.6 s → 9.3 s).

## Negative results that shaped the recipe

These are recorded because they are the expensive ones:

| Experiment | Result | Consequence |
|---|---|---|
| `-ccs 2.5` (pinned CPU tier) | pin refused at 1.24 GiB available with a 3 GiB reserve | no pinned tiers, ever |
| `-rcs 1.0` + 190k prefill | guard kill at 93k tokens, `MemAvailable` 0.38 GiB | budget halved to 0.5 GiB |
| Disk tier (`-dcd`) without CPU tier | rejected by the generator (`cpu_cache_size > 0` required) | disk tier off |
| Generator built with zeroed tier/draft args | all tiers and drafting defaults silently inactive; every request full-replayed | the wiring section of the recipe |
| `EXL3_DSPARK_CONF` re-tuning | 0.4 already optimal (equals 1.7.3 default for sequential drafters) | kept |
| 1.0 GiB recurrent budget | killed a 190k prefill at 93k | 0.5 GiB |
| 4 slots without a tokenizer lock | concurrent encodes → "Already borrowed" (2/4 failed) | `State.tok_lock` |
| 512K window as default | works, but ~0.34 GiB MemFree / ~0.58 GiB MemAvailable less headroom than 256K | 256K default, 512K optional |

## A/B matrix (night window)

The tuning harness measures four knobs against the recorded baseline before any of them
ships. The bar for adoption is +5 % on the target metric, and any knob that changes the
memory profile (e.g. the n-gram RAM cache) must re-pass the long-fill proof under the
guard before it enters `bin/serve.sh`.

| Knob | Mechanism | Target metric |
|---|---|---|
| `-dds -ndt 6` | dynamic draft sizing (draft length adapts to acceptance) | decode tok/s |
| `-hdt 32` | hybrid drafting: draft continuations when the suffix matches earlier context (copy/code traffic) | decode tok/s |
| `EXL3_NGRAM_CACHE_MB=512` | bounded TinyLFU RAM cache for the streamed n-gram table | decode tok/s + 190k RAM floor |
| `--prefill-chunk 4096` | larger prefill chunks (v1.7.1 lowered their VRAM cost) | prefill tok/s |

## Quality panel

The teacher-forced golden panel (435 cases, token-level agreement against reference
logits) runs as a separate, explicitly triggered job (`bin/golden-night.sh`) because it
takes ~50 minutes of exclusive model time. The shipped configuration is
quality-neutral by construction — speculative drafting is exact-match verified, the
n-gram cache is a pure I/O cache, and chunk size is mechanical — but the panel is the
final acceptance gate for the assembled recipe.
