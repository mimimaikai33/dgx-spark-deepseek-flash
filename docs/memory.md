# GB10 memory physics, as measured

The DGX Spark's GB10 is a unified-memory SoC: one 121 GiB LPDDR5X pool serves the CPU,
the GPU, and all CUDA allocations. There is no PCIe boundary and no reclaim path for
pinned pages. This document is the ledger behind every protection in this repo.

## Where 121 GiB goes while serving (256K default recipe)

`free -m` right after load (256K window, `-cq 8,8`, vision lazy, 0 requests):
**MemFree 2.17 GiB, MemAvailable 1.06 GiB, swap used 33 MiB.**
After heavy traffic — including four concurrent 37.6k-token prefills — the host-side
ledger settles at:

| Consumer | Size |
|---|---|
| Server host RSS (Python/FastAPI, recurrent checkpoints, host buffers) | 3.37 GiB (2.0 GiB right after load) |
| NVIDIA UVM/kernel metadata (Slab, unreclaimable) | 2.28 GiB |
| Page tables for the 110-GiB mapping | 0.41 GiB |
| Shmem (`/dev/zero` mapping 226 MiB) | 0.23 GiB |
| Free | ~1.9 GiB MemFree / ~0.26 GiB MemAvailable |
| Swap used | ~0.1 GiB of a 100 GiB NVMe swapfile |

The rest (~119 GiB) is CUDA-reserved: weights, workspace, the FP8 KV cache, DSA pools
and the draft model. The server RSS growth from ~2.0 to ~3.3 GiB happens on the first
large prefills (checkpoints fill their 0.5 GiB budget, host buffers grow) and then stays
stable across further traffic.

### What the context window costs

Measured on the same box, same flags otherwise:

| Window | `-cs` | MemFree after load | MemAvailable after load |
|---|---|---|---|
| 512K | 524288 | 1.83 GiB | 0.51 GiB (swap 761 MiB) |
| 256K (default) | 262144 | 2.17 GiB | 1.06 GiB (swap 33 MiB) |

The FP8 KV cache (`-cq 8,8`) is ~1.79 KiB/token: ~0.48 GiB at 256K, ~0.94 GiB at 512K,
plus the DSA pools. The 512K window works (verified with a 355k-token prefill) but the
256K default returns ~0.34 GiB MemFree and ~0.58 GiB MemAvailable — real headroom for
the checkpoint budget and transient prefill buffers.

Two accounting facts that shape every gate in this repo:

1. **`MemAvailable` runs 1.2–1.6 GiB below `MemFree` on this kernel.** The estimate
   subtracts the unreclaimable UVM slab and the min-free reserve. A gate or watchdog
   that keys on `MemAvailable` will refuse work that the box can actually do —
   gate on `MemFree`.
2. **Pinned pages are unreclaimable.** `cudaHostRegister`'d arenas do not swap and do
   not reclaim. An overcommitted pin does not fail; the box stalls. This is why the
   recipe pins nothing.

## The failure mode this design avoids

GB10's documented death is not an OOM kill. Under repeated memory pressure the kernel
lives in reclaim, `MemAvailable` walks to zero, and the machine hard-locks with no log,
no panic, and no SSH — recovery is a power cycle. Field reports reproduce it with
~10 consecutive cold 130k prefills on a box with no headroom. Every protection below
exists to keep the box out of that regime.

## Protections, in order of enforcement

1. **Admission gate (server).** Every request passes a `MemFree` check before prefill.
   Below 0.9 GiB the server answers `503 {"type": "memory_pressure"}` instead of
   starting a prefill that could lock the machine. The slot semaphore serializes beyond
   4 concurrent requests; the gate catches cumulative pressure (a huge previous request,
   an apt spike, a burst).
2. **Kill-guard (maintenance jobs).** `bin/night-window.sh` runs every measurement under
   a guard that samples `MemAvailable` every 2 s and SIGKILLs the job below 0.4 GiB,
   after a grace window that covers the load phase (loading 110 GiB transiently
   depresses `MemAvailable` by design; the guard must not fire on it). This guard has
   killed a runaway 190k prefill at 0.38 GiB and saved a power cycle — the recipe's
   checkpoint budget (0.5 GiB instead of 1.0 GiB) is the direct result of that kill.
3. **OOM-score protection (sudo, optional).** With 111 GiB resident, the model server
   is the kernel's highest-scored OOM victim. `bin/harden.sh` installs a cron that
   pins `oom_score_adj=-1000` on the server process, so a transient spike kills
   something else instead of the model.
4. **Boot hygiene.** The serving stack owns the box at boot: nothing else auto-starts.
   (This repo's hardest-won lesson: a leftover container-with-LLM autostart unit fought
   the model for 100 GiB on every reboot. Audit your `systemctl --user` units and
   container restart policies before blaming the model.)

## What does NOT work here

- **Pinned CPU cache tiers** (`-ccs > 0`): the pin guard refuses 2.5 GiB with only ~1.3 GiB
  available post-load, and anything smaller leaves no honest floor. Unpinned checkpoints
  (`-rcs`) deliver the resume capability at a fraction of the risk.
- **Sysmem KV offload** (`EXL3_SPARSE_KV_SYSMEM`): there is no second pool. The same
  physical LPDDR5X serves both "sides"; on PCIe hardware this feature costs −51 % decode
  to buy capacity we already have.
- **Swapping the model**: the 100 GiB NVMe swapfile holds a few hundred MiB of cold
  server pages, which is healthy. Actively swapping hot GPU buffers is fatal on this
  hardware; keep swap as the last resort it is.
- **Freeing "trapped" page cache**: on a 110-GiB model the kernel has already evicted
  almost everything; the remaining buff/cache is under a GiB. The dramatic page-cache
  eviction numbers from bigger-RAM boxes do not apply.

## Optional: the 2 GiB display carveout

The box reserves ~2 GiB of LPDDR5X for a display pipeline that a headless server never
uses. [spark-attic](https://github.com/bertholomus/spark-attic) lends that carveout back
as device memory (measured +2,044 MiB, output-identical). On this recipe that roughly
doubles the free headroom — from ~2 GiB to ~4 GiB MemFree. Requires sudo and a headless
setup; read its driver-compatibility notes first.
