# GB10 memory physics, as measured

The DGX Spark's GB10 is a unified-memory SoC: one 121 GiB LPDDR5X pool serves the CPU,
the GPU, and all CUDA allocations. There is no PCIe boundary and no reclaim path for
pinned pages. This document is the ledger behind every protection in this repo.

## Where 121 GiB goes while serving

Measured with the 110.2 GiB model loaded, vision tower included, FastAPI serving:

| Consumer | Size |
|---|---|
| CUDA-reserved (weights, workspace, DSA pools at 200k, draft, vision) | ~112.2 GiB |
| Server host RSS (Python, FastAPI, host buffers) | ~2.3–2.8 GiB |
| NVIDIA UVM/kernel metadata (Slab, unreclaimable) | ~2.25 GiB |
| Page tables for the 111-GiB mapping (PageTables + SecPageTables) | ~0.64 GiB |
| Kernel reserve (`vm.min_free_kbytes`, deliberately set to 1 GiB) | 1.0 GiB |
| Free after all of the above | ~2 GiB MemFree |

Two accounting facts that shape every gate in this repo:

1. **`MemAvailable` runs 1.2–1.5 GiB below `MemFree` on this kernel.** The estimate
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
   starting a prefill that could lock the machine. One-request-at-a-time already
   serializes demand; the gate catches cumulative pressure (a huge previous request,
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
