# The recipe, with evidence

Every flag below earned its place through a measurement on this exact hardware
(DGX Spark, GB10, 128 GB unified, DeepSeek-V4.1-Flash-1214 EXL3 1.60 bpw, ExLlamaV3 1.7.4).
Where a number is cited, it comes from the probes and runs logged in
[benchmarks.md](benchmarks.md).

## Model

`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` — 110.2 GiB of EXL3 weights, sized by its
author to fit a single DGX Spark. The `-1214` variant uses DeepSeek's CSA/DSA hybrid
attention (compressed sparse attention with a lightning indexer, sliding windows, and
recurrent state), which is why context is nearly free in memory.

## Server flags

```
-mtp -cs 262144 -ccs 0 -rcs 0.5 -embd -cq 8,8 --prefill-chunk 4096 --slots 4 --no-vision
```

### `-cs 262144` — 256K context (default), 512K optional

`-cs` sizes the cache: DSA pools plus the MLA KV cache. Without KV quantization the KV
cache would grow to tenths of a GiB per 100k tokens; with `-cq 8,8` (FP8 MLA KV,
~1.79 KiB/token) it is ~0.48 GiB at 256K and ~0.94 GiB at 512K, on top of the DSA pools
(0.49 GiB at ~200k). Measured on the box:

| Window | `-cs` | MemFree after load | MemAvailable after load |
|---|---|---|---|
| 512K | 524288 | 1.83 GiB | 0.51 GiB |
| 256K (default) | 262144 | 2.17 GiB | 1.06 GiB |

Halving the window returned ~0.34 GiB MemFree and ~0.58 GiB MemAvailable (swap usage
dropped from 761 MiB to 33 MiB after the restart). The 512K window is proven to load and
serve on the same box — a 355,210-token prefill completed — so it stays available as
`CONTEXT=524288` in `bin/serve.sh`; the 256K default is what a conversational or coding
workload actually needs and what leaves the comfortable memory floor.

### `-cq 8,8` — FP8 KV cache

Quantizes the MLA KV cache to FP8. This is what makes the large window affordable: the
KV footprint drops to ~1.79 KiB/token. Short conversations pay nothing for the large
window — the sparse-indexer scan only grows with actually filled context. Quality impact
of FP8 KV is not separately panel-measured; treat it as the standard capacity/speed
trade of this recipe.

### `-ccs 0` — no pinned CPU page-cache tier

The CPU tier pins its arena with `cudaHostRegister(PORTABLE)`. On GB10, pinned pages are
physically unreclaimable, and the failure mode of overcommit is a hard lockup without an
OOM kill (documented across the GB10 field reports). After the model loads only ~1–2 GiB
MemFree remains; a 2.5 GiB pin is refused by the `EXL3_HOST_MEM_RESERVE_MB` guard, and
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

Re-measured with the current recipe on a 24k conversation (healthy box): 28.4 s first
pass → 1.9 s follow-up. Budget sizing: 0.5 GiB holds ~10 checkpoints ≈ 40k tokens of
rolling coverage, enough for typical agent sessions. The reason it is not 1.0 GiB: during
a long prefill the checkpoint stash fills concurrently, and at 1.0 GiB the budget consumed
the remaining headroom — a 190k prefill was killed by the guard at 93k tokens with
MemAvailable at 0.38 GiB. At 0.5 GiB the same 190k prefill completed with the floor at
0.62–0.93 GiB. The budget is a RAM/safety trade, not a capability limit: older checkpoints
roll off and resume from further back.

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
1.7.3+ default for sequential drafters. Drafting only pays above ~20 % acceptance; at
8.8 % headroom over plain decode it clearly pays here. The server defaults to greedy
sampling (`temperature` 0.0) because stochastic sampling does not match greedy drafts;
a per-request `temperature`/`top_p`/`top_k` still works.

### `EXL3_HC_FOLD=1`

Kernel-launch folding for the mHC hyper-connection sites (DeepSeek-V4-specific): defers
the residual update into the next site's mix kernel and the following RMSNorm into the
finalize kernel, saving two launches per site. Added in 1.7.3 for NVIDIA. Enabled after
the engine inventory confirmed it is the one release-noted decode lever for this
architecture.

### `--prefill-chunk 4096`

The generator's `max_chunk_size` (default 2048). Larger prefill chunks were measured in
the night-window harness; 4096 is the shipped value.

### `--slots 4` — continuous batching

Up to four requests run concurrently through one dispatcher thread that owns the
`Generator` and routes per-job results; each `Run` holds one slot semaphore and releases
it when the job ends, so a disconnecting client can never wedge the server. The Rust
tokenizer is guarded by a lock — concurrent encodes otherwise fail with "Already
borrowed". Measured: 4 concurrent short requests finish in 3.6 s wall; 4 concurrent
distinct 37.6k-token prefills all complete (199.8 s wall, aggregate ~750 tok/s). New
requests beyond the slots get `503 server_busy`.

### `--no-vision` — lazy vision tower

The server announces `supports_vision: true` from the model config and loads the vision
tower on the first image request (once, guarded by a lock) instead of at startup, so the
idle serving footprint stays smaller. Images arrive as OpenAI content blocks with
`data:` or `http(s)` URLs.

### Thinking mode

`reasoning_effort` (a string level or an integer 1–100; `"none"`/`"off"`/`"disabled"`
disable), `thinking_mode: "thinking" | "chat"`, `thinking`, `enable_thinking`, or
`chat_template_kwargs` select the template path. In thinking mode the model's own
`chat_template.jinja` renders the prompt with the `<think>` prefix and a
`Reasoning Effort: <n>` line (`low` 50, `medium`/`high` 75, `max` 100); the server splits
the output on `</think>` and returns the reasoning part as `reasoning_content` in the
message / streaming deltas. Tool calls are parsed after the split and work in both modes.

## What is deliberately absent

- **Disk page-cache tier** (`-dcd`): requires a pinned CPU tier to write through
  (`generator.py` raises without `cpu_cache_size > 0`). Rejected with the tier.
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
    max_batch_size=args.slots,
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
