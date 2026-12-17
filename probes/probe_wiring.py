#!/usr/bin/env python3
"""probe_wiring v4: A/B-faehig - Draft-/Chunk-/NGRAM-Knobs korrekt an den Generator verdrahtet.
- job1 24k: Decode-Baseline (A/B-Masszahl)
- job2 adopt: Resume-Geschwindigkeit
- job3 fill (via --fill-tokens, default klein): optionale Langkontext-Messung
Neu in v4: -ndt/-dds/-dc/-hdt aus model_init + --chunk (Generator max_chunk_size) werden
wirklich an den Generator gereicht (model_init parst sie nur!).
"""
import argparse
import json
import os
import time

import torch
from exllamav3 import model_init, Generator, Job
from exllamav3.generator.sampler.presets import ComboSampler

PARAGRAPH = (
    "System architecture note: the distributed inference layer schedules expert "
    "kernels across the unified memory fabric, prefetching quantized weight pages "
    "asynchronously while attention heads consume the recurrent state. "
    "Routing decisions depend on the token distribution observed during prefill, "
    "and the cache manager promotes hot pages into pinned host memory. "
)
SUFFIX = "Question: summarize the routing behavior in two sentences. Answer: "


def meminfo():
    keys = ("MemFree", "MemAvailable")
    out = {}
    with open("/proc/meminfo") as f:
        for l in f:
            k = l.split(":")[0]
            if k in keys:
                out[k] = round(int(l.split()[1]) / 1048576, 2)
    return out


def run_job(gen, ids, max_new, sampler, res, tag):
    job = Job(input_ids=ids.clone(), max_new_tokens=max_new, sampler=sampler, seed=1234)
    gen.enqueue(job)
    final = None
    t0 = time.perf_counter()
    while final is None:
        for r in gen.iterate():
            if r.get("stage") == "streaming" and r.get("eos"):
                final = r
        if time.perf_counter() - t0 > 2400:
            break
        time.sleep(0.005)
    if final is None:
        res[tag] = {"error": "timeout"}
        return
    nt = final.get("new_tokens") or 0
    tp = final.get("time_prefill") or 0.0
    tg = final.get("time_generate") or 0.0
    res[tag] = {
        "new_tokens": nt,
        "prompt_toks": int(ids.shape[-1]),
        "prefill_s": round(tp, 2),
        "prefill_tok_s": round(int(ids.shape[-1]) / tp, 1) if tp > 0 else 0,
        "decode_tok_s": round(nt / tg, 2) if tg > 0 else 0,
        "mtp_acc": final.get("accepted_draft_tokens") or 0,
        "mtp_rej": final.get("rejected_draft_tokens") or 0,
        "mem": meminfo(),
    }


def main():
    ap = argparse.ArgumentParser()
    model_init.add_args(ap, add_draft_model_args=True)
    ap.add_argument("--prompt-tokens", type=int, default=24000)
    ap.add_argument("--fill-tokens", type=int, default=512)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", type=str, default="probe_ab.json")
    a = ap.parse_args()

    res = {"flags": {
        "ccs": a.cpu_cache_size, "rcs": a.recurrent_cache_size,
        "ndt": a.num_draft_tokens, "dds": bool(getattr(a, "dynamic_draft", False)),
        "dc": a.draft_confidence, "hdt": a.hybrid_draft_tokens, "chunk": a.chunk,
        "ngram_cache_mb": os.environ.get("EXL3_NGRAM_CACHE_MB"),
        "hc_fold": os.environ.get("EXL3_HC_FOLD"),
    }}
    res["mem_start"] = meminfo()

    t0 = time.perf_counter()
    model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(a)
    res["load_s"] = round(time.perf_counter() - t0, 1)
    res["torch_reserved_gib"] = round(torch.cuda.memory_reserved(0) / 1024**3, 2)
    res["mem_after_load"] = meminfo()

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, draft_model=draft_model,
                    draft_cache=draft_cache,
                    recurrent_cache_size=int(a.recurrent_cache_size * 1024**3),
                    cpu_cache_size=int(a.cpu_cache_size * 1024**3),
                    disk_cache_dir=a.disk_cache_dir,
                    disk_cache_size=int(a.disk_cache_size * 1024**3),
                    num_draft_tokens=a.num_draft_tokens,
                    dynamic_draft_tokens=bool(getattr(a, "dynamic_draft", False)),
                    draft_confidence=a.draft_confidence,
                    hybrid_draft_tokens=a.hybrid_draft_tokens,
                    max_chunk_size=a.chunk)

    ids = tokenizer.encode(PARAGRAPH * (a.prompt_tokens // 12 + 10))[:, :a.prompt_tokens].to(dtype=torch.long)
    ids_full = tokenizer.encode(PARAGRAPH * (a.fill_tokens // 12 + 10))[:, :a.fill_tokens].to(dtype=torch.long)
    suffix_ids = tokenizer.encode(SUFFIX)[:, :32].to(dtype=torch.long)
    sampler = ComboSampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0)

    run_job(gen, ids[:, :512], 8, sampler, res, "warmup")
    run_job(gen, ids, a.new, sampler, res, "job1_24k")

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 8:
        gen.iterate(); time.sleep(0.2)
    res["mem_after_idle"] = meminfo()

    run_job(gen, torch.cat([ids, suffix_ids], dim=-1), 32, sampler, res, "job2_adopt")

    p1 = res.get("job1_24k", {}).get("prefill_s") or 0
    p2 = res.get("job2_adopt", {}).get("prefill_s") or 0
    res["adopt_ratio"] = round(p2 / p1, 3) if p1 > 0 else None

    if a.fill_tokens >= 4096:
        run_job(gen, ids_full, a.new, sampler, res, "job3_fill")
    res["mem_final"] = meminfo()

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("[pw] " + json.dumps(res))


if __name__ == "__main__":
    main()
