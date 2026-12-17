# The recipe, with evidence

Every flag below earned its place through a measurement on this exact hardware
(DGX Spark, GB10, 128 GB unified, DeepSeek-V4.1-Flash-1214 EXL3 1.60 bpw, ExLlamaV3 1.7.4).
Where a number is cited, it comes from `probes/probe_wiring.py` runs logged in
[benchmarks.md](benchmarks.md).

## Model

`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` — 110.2 GiB of EXL3 weights, sized by its
author to fit a single DGX Spark. The `-1214` variant uses DeepSeek's CSA/DSA hybrid
attention (compressed sparse attention with a lightning indexer, sliding windows, and
recurrent state), which is why context is nearly free in memory:

| Context window | DSA pool size (VRAM) |
|---|---|
| 131,072 | 320 MiB |
| 200,704 | 490 MiB |

A classical KV cache of this size would need hundreds of GiB. **The window flag is almost
free; what actually costs RAM is the checkpoint machinery and the transient prefill
buffers.**

## Server flags

```
-mtp -cs 200704 -ccs 0 -rcs 0.5 -embd
```

### `-cs 200704`

Sizes the DSA pools and the acceptance ceiling. Measured: loading with a 200k window
consumes 111.26 GiB of CUDA-reserved memory (vs. 111.03 at 131k — the 0.23 GiB delta is
the pool growth). Short conversations decode at identical speed under either window;
only conversations that actually grow past 131k see the indexer scan widen.
Decode at a full 190k fill measured 25.7 tok/s (vs. 27.8 at 24k) — an 8 % cost paid only
by conversations that actually get that long.

### `-ccs 0` — no pinned CPU page-cache tier

The CPU tier pins its arena with `cudaHostRegister(PORTABLE)`. On GB10, pinned pages are
physically unreclaimable, and the failure mode of overcommit is a hard lockup without an
OOM kill (documented across the GB10 field reports). After the model loads, only ~1.3 GiB
MemAvailable remains; a 2.5 GiB pin is refused by the `EXL3_HOST_MEM_RESERVE_MB` guard, and
even a 1 GiB pin leaves no honest floor. **Decision: no pinned tier.** Pages live in the
VRAM pools; conversations up to the full window fit there by design.

### `-rcs 0.5` — recurrent checkpoints, the prefix-resume budget

This is the flag that decides whether a follow-up turn is fast. The generator stashes
recurrent state at 4,096-token intervals (~48 MiB each, unpinned host RAM). On resume,
`allocate_pages()` caps the adoptable prefix at the last checkpoint; without checkpoints
the cap is zero and **every request replays the entire conversation.**

Measured (24k-token conversation, follow-up turn):

| Config | Follow-up prefill |
|---|---|
| no checkpoints (the accidental default — see [wiring](#wiring) below) | 83.75 s full replay |
| `-rcs 0.5` | 3.04 s (adopt ratio 0.036) |

Budget sizing: 0.5 GiB holds ~10 checkpoints ≈ 40k tokens of rolling coverage, enough for
typical agent sessions. The reason it is not 1.0 GiB: during a long prefill the checkpoint
stash fills concurrently, and at 1.0 GiB the budget consumed the remaining headroom — a
190k prefill was killed by the guard at 93k tokens with MemAvailable at 0.38 GiB. At 0.5 GiB
the same 190k prefill completed with the floor at 0.62–0.93 GiB. The budget is a RAM/safety
trade, not a capability limit: older checkpoints roll off and resume from further back.

### `-embd` — stream the embedding table

Per-forward streaming of the token-embedding table from NVMe (~1.24 GiB saved), paired
with the default `EXL3_NGRAM_STREAM=1` streaming of the n-gram/Engram tables (~189 GB on
NVMe). These two streaming paths are why a 110 GiB model fits a 121 GiB machine at all.
The trade is read latency on the critical path; `EXL3_PLE_FAST=1` (default) prefetches
n-gram rows ahead of each decode step, and an optional bounded RAM cache
(`EXL3_NGRAM_CACHE_MB`) can absorb the rest — measured in the night window harness, not
shipped blindly because it consumes the same RAM the checkpoint budget needs.

### `-mtp` + `EXL3_DSPARK_CONF=0.4`

MTP speculative drafting with the DSpark/DSV4 draft path. Acceptance measured 53/55 at a
190k fill and ~26/30 at 24k. Confidence 0.4 measured best on this model and matches the
1.7.3+ default for sequential drafters. Drafting only pays above ~20 % acceptance
(community-measured); at 8.8 % headroom over plain decode it clearly pays here.

### `EXL3_HC_FOLD=1`

Kernel-launch folding for the mHC hyper-connection sites (DeepSeek-V4-specific): defers
the residual update into the next site's mix kernel and the following RMSNorm into the
finalize kernel, saving two launches per site. Added in 1.7.3 for NVIDIA. Enabled after
the engine inventory confirmed it is the one release-noted decode lever for this
architecture.

## What is deliberately absent

- **Disk page-cache tier** (`-dcd`): requires a pinned CPU tier to write through
  (`generator.py` raises without `cpu_cache_size > 0`). Rejected with the tier.
- **`-cq` (KV quantization)**: the DSA KV path is one of the last full-precision paths in
  a 1.6-bpw model, quantizing it saves 0.1 GiB of pools we do not need to save, and it
  would invalidate the disk-cache fingerprint. Not worth the risk.
- **`EXL3_SPARSE_KV_SYSMEM` / QSA offload**: built for discrete GPUs where host RAM is a
  separate pool behind PCIe. On GB10 both "sides" are the same LPDDR5X; offloading moves
  pages, not physics (measured −51 % decode on PCIe hardware, expected ~0 gain here).
- **CPU MoE offload**: same unified-memory argument, plus the model already fits.

## Wiring

`model_init.add_args()` *parses* `-ccs`, `-dcd`, `-dcs`, `-rcs`, `-ndt`, `-dds`, `-dc`,
`-hdt` — but `model_init.init()` does not construct a generator, and the tier/draft
parameters are **Generator constructor arguments**. Any consumer that builds its own
generator must forward them:

```python
gen = Generator(
    model=model, cache=cache, tokenizer=tokenizer,
    draft_model=draft_model, draft_cache=draft_cache,
    # tiers (parsed by model_init, activated only here):
    recurrent_cache_size=int(args.recurrent_cache_size * 1024**3),
    cpu_cache_size=int(args.cpu_cache_size * 1024**3),
    disk_cache_dir=args.disk_cache_dir,
    disk_cache_size=int(args.disk_cache_size * 1024**3),
    # drafting:
    num_draft_tokens=args.num_draft_tokens,
    dynamic_draft_tokens=bool(getattr(args, "dynamic_draft", False)),
    draft_confidence=args.draft_confidence,
    hybrid_draft_tokens=args.hybrid_draft_tokens,
    # prefill chunk size (default 2048):
    max_chunk_size=int(getattr(args, "prefill_chunk", 2048)),
)
```

The stock examples pass zeros for the tier sizes. A server built that way serves
correct-looking responses while silently full-replaying every prompt and running with
drafting defaults. This was the single most expensive bug in this recipe's history:
measured cost, 84 s instead of 3 s on every follow-up, invisible in any smoke test that
does not time the second request.
