# Benchmarks and methodology

All numbers were produced by the tools in this repository, on one stock DGX Spark,
driver 580.196.07, ExLlamaV3 1.7.4, unless noted otherwise. Where a claim depends on a
run, the JSON artifact path is given so the run can be re-executed and compared.

## Instruments

- `probes/probe_wiring.py` — loads the model with a given flag set, runs a warmup, a
  24k-token prompt (prefill + 32/64-token decode), an idle trim window, an adopt probe
  (same prompt + suffix — measures checkpoint resume), and an optional long-fill probe
  (190k). Records per-phase `MemFree`/`MemAvailable`, torch reserved, prefill and decode
  throughput, and MTP acceptance/rejection counts.
- Every long job runs under the kill-guard (2 s `MemAvailable` sampling, 0.4 GiB floor,
  240 s grace covering the load phase).
- `probes/verify_server.py` — nine end-to-end checks against the live server, including
  the timed resume-latency pair (a conversation sent twice; the second response must
  finish under 70 % of the first's total time).

## Baseline (recipe as shipped)

| Measurement | Value | Artifact |
|---|---|---|
| Model load | 150 s | `probe3.json` |
| CUDA reserved after load (200k window) | 111.26 GiB | `probe3.json` |
| Prefill, 24k prompt | 285.5 tok/s | `probe3.json: job1_24k` |
| Decode, 24k prompt, MTP | 27.8 tok/s (acc 26/4) | `probe3.json: job1_24k` |
| Follow-up adopt (24k + suffix) | 3.04 s vs. 84.06 s first pass | `probe3.json: job2_adopt` |
| Prefill, 190k growth (24k adopted + 166k cold) | 297.3 tok/s | `probe3.json: job3_fill190k` |
| Decode at 190k fill, MTP | 25.7 tok/s (acc 53/2) | `probe3.json: job3_fill190k` |
| MemAvailable floor during the 190k prefill | 0.62–0.93 GiB (plateau) | night log trace |
| MemAvailable after the 190k conversation | 1.34 GiB | `probe3.json: mem_final` |

Verification suite after the server deploy: 9/9 PASS (chat DE, code EN, tool round-trip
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

## A/B matrix (night window)

The tuning harness measures four knobs against the recorded baseline before any of them
ships. The bar for adoption is +5 % on the target metric, and any knob that changes the
memory profile (e.g. the n-gram RAM cache) must re-pass the 190k fill proof under the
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
