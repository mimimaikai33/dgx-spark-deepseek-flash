#!/usr/bin/env python3
"""ds41f_server: OpenAI-compatible server for DeepSeek-V4.1-Flash-1214 (tekos EXL3 1.60bpw)
on ExLlamaV3 with MTP speculative decoding.

Endpoints: /health, /v1/models, /v1/chat/completions (stream + non-stream, tools), /v1/completions.
Chat rendering uses the model's own chat_template.jinja (jinja2, no transformers dep).
Generation stops on EOS (config.eos_token_id) and on loops; one request at a time.
A dedicated worker thread owns the generation lock and always releases it when the job
ends, so a disconnecting client can never wedge the server.

Tool calling: OpenAI `tools` are rendered through the model's DSML tool format (per its
chat template), the model's `<｜DSML｜ calls>` output is parsed back into OpenAI tool_calls,
and assistant tool_calls / role-"tool" results in the history round-trip correctly.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import queue
import re
import threading
import time
import urllib.request
import uuid

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Union

from exllamav3 import Config, Model, model_init, Generator, Job
from exllamav3.generator.sampler.presets import ComboSampler

SPECIAL_RE = re.compile(r"<[｜|][^>]*[｜|]>|<dsml\|[^>]*>|<\|[^>]*\|>")

# DSML tool-call format (from the model's encoding.py / chat template)
DSML = "｜DSML｜"
CALLS_TAG = "\n\n<" + DSML + " calls>"
CALLS_OPEN = "<" + DSML + " calls>"
CALLS_CLOSE = "</" + DSML + " calls>"
INVOKE_RE = re.compile(r"<" + DSML + r' invoke name="(.*?)"', re.DOTALL)
INVOKE_CLOSE = "</" + DSML + " invoke>"
PARAM_RE = re.compile(r"<" + DSML + r' parameter name="(.*?)" string="(true|false)">(.*?)</' + DSML + r" parameter>", re.DOTALL)


class ChatRequest(BaseModel):
    model: str = "deepseek-v4.1-flash"
    messages: Optional[List[dict]] = None
    prompt: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    tools: Optional[List[dict]] = None
    tool_choice: Optional[Union[str, dict]] = None
    parallel_tool_calls: Optional[bool] = None
    thinking_mode: Optional[str] = None
    thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None


class State:
    gen: Generator = None
    tokenizer = None
    config = None
    vision_model = None
    lock = threading.Lock()
    model_name = "deepseek-v4.1-flash"
    started_at = time.time()
    requests = 0
    max_context = 8192 - 64


app = FastAPI(title="ds41f-server")


def render_chat(model_dir: str, messages: list, **kwargs) -> str:
    """Render the model chat template directly with jinja2 (no transformers dependency)."""
    import jinja2
    src = open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read()
    env = jinja2.Environment(keep_trailing_newline=True)

    def _raise(msg):
        raise Exception(msg)

    env.globals["raise_exception"] = _raise
    return env.from_string(src).render(messages=messages, **kwargs)


def build_sampler(req: ChatRequest):
    temp = req.temperature if req.temperature is not None else 0.0
    top_p = req.top_p if req.top_p is not None else 1.0
    top_k = req.top_k if req.top_k is not None else 0
    min_p = req.min_p if req.min_p is not None else 0.0
    return ComboSampler(temperature=temp, top_p=top_p, top_k=top_k, min_p=min_p)


def normalize_messages(messages):
    """OpenAI history -> template expectations: tool_call arguments must be dicts."""
    out = []
    for msg in messages:
        m = dict(msg)
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except Exception:
                        fn["arguments"] = {"_raw": fn["arguments"]}
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def tools_active(req: ChatRequest) -> bool:
    if not req.tools:
        return False
    if req.tool_choice == "none":
        return False
    return True


def load_image(url: str):
    """Fetch a data: or http(s) image URL into a PIL image."""
    from PIL import Image
    if url.startswith("data:"):
        _, _, data = url.partition(",")
        raw = base64.b64decode(data)
    elif url.startswith("http://") or url.startswith("https://"):
        with urllib.request.urlopen(url, timeout=30) as r:
            raw = r.read()
    else:
        raise ValueError("unsupported image URL (need data: or http(s))")
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def extract_image_urls(messages) -> list:
    """Collect image URLs from OpenAI-style content blocks, in order."""
    urls = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") in ("image", "image_url"):
                u = b.get("image_url")
                if isinstance(u, dict):
                    u = u.get("url")
                if isinstance(b.get("url"), str) and not u:
                    u = b["url"]
                if u:
                    urls.append(u)
    return urls


def prepare(req: ChatRequest):
    """Turn a request into token ids. Chat requests go through the real chat template.
    Returns (ids, embeddings)."""
    if req.messages is not None:
        kw = {"thinking_mode": "chat"}
        if req.thinking_mode:
            kw["thinking_mode"] = req.thinking_mode
        elif req.thinking is not None:
            kw["thinking_mode"] = "thinking" if req.thinking else "chat"
        if req.reasoning_effort:
            kw["reasoning_effort"] = req.reasoning_effort
        if tools_active(req):
            kw["tools"] = req.tools
        rendered = render_chat(ARGS.model_dir, normalize_messages(req.messages),
                               add_generation_prompt=True, **kw)

        embeddings = None
        image_urls = extract_image_urls(req.messages)
        if image_urls:
            if State.vision_model is None or State.config.image_token_id is None:
                raise ValueError("images are not supported by this server (vision component not loaded)")
            placeholder = State.tokenizer.id_to_piece[State.config.image_token_id]
            n_ph = rendered.count(placeholder)
            if n_ph != len(image_urls):
                raise ValueError(
                    f"chat template rendered {n_ph} image placeholders but the request has "
                    f"{len(image_urls)} image(s)")
            embeddings = [State.vision_model.get_image_embeddings(
                tokenizer=State.tokenizer, image=load_image(u)) for u in image_urls]
            for emb in embeddings:
                rendered = rendered.replace(placeholder, emb.text_alias, 1)

        ids = State.tokenizer.encode(rendered, encode_special_tokens=True, embeddings=embeddings)
        return ids.view(1, -1).to(dtype=torch.long), embeddings
    if isinstance(req.prompt, list):
        req.prompt = req.prompt[0]
    ids = State.tokenizer.encode(req.prompt or "")
    return ids.view(1, -1).to(dtype=torch.long), None


def clean(text: str) -> str:
    return SPECIAL_RE.sub("", text)


def apply_stop(text: str, stop: Optional[Union[str, List[str]]]) -> str:
    stops = [stop] if isinstance(stop, str) else (stop or [])
    for s in stops:
        idx = text.find(s)
        if idx != -1:
            text = text[:idx]
    return text


def parse_tool_calls(text: str):
    """Parse the model's DSML calls block. Returns (content, openai_tool_calls) or None."""
    idx = text.find(CALLS_OPEN)
    if idx == -1:
        return None
    content = text[:idx]
    if content.endswith("\n\n"):
        content = content[:-2]
    block = text[idx:]
    end = block.find(CALLS_CLOSE)
    if end != -1:
        block = block[:end + len(CALLS_CLOSE)]
    calls = []
    for m in INVOKE_RE.finditer(block):
        name = m.group(1).strip()
        body_start = m.end()
        inv_end = block.find(INVOKE_CLOSE, body_start)
        body = block[body_start:inv_end if inv_end != -1 else len(block)]
        args = {}
        for pm in PARAM_RE.finditer(body):
            k, is_str, v = pm.group(1), pm.group(2) == "true", pm.group(3)
            if is_str:
                args[k] = v
            else:
                try:
                    args[k] = json.loads(v)
                except Exception:
                    args[k] = v
        calls.append({
            "id": "call-" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return content, calls


class Run:
    """One generation, owned by a worker thread. Chunks go to a queue; the lock is
    released by the worker when the job ends, no matter what the client does. Final
    stats land in self.meta once the job is done."""

    def __init__(self, req: ChatRequest, ids: torch.Tensor, max_new: int, embeddings=None):
        self.req, self.ids, self.max_new, self.embeddings = req, ids, max_new, embeddings
        self.out = queue.Queue(maxsize=4096)
        self.stop_requested = threading.Event()
        self.meta = None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        gen = State.gen
        job = None
        try:
            eos_ids = [t for t in (State.config.eos_token_id,) if t is not None]
            if State.config.eos_token_id_list:
                eos_ids += [t for t in State.config.eos_token_id_list if t is not None]
            job = Job(input_ids=self.ids.clone(), max_new_tokens=self.max_new,
                      sampler=build_sampler(self.req), stop_conditions=eos_ids,
                      stop_on_loop=True, embeddings=self.embeddings)
            gen.enqueue(job)
            while True:
                progressed = False
                for r in gen.iterate():
                    progressed = True
                    if r.get("stage") != "streaming":
                        continue
                    if r.get("eos"):
                        self.meta = {k: r.get(k) for k in ("new_tokens", "time_prefill",
                                                    "time_generate", "accepted_draft_tokens",
                                                    "rejected_draft_tokens", "eos_reason")}
                        self._put(("done", None))
                        return
                    if r.get("text"):
                        self._put(("chunk", r["text"]))
                if self.stop_requested.is_set() and job is not None:
                    try:
                        gen.cancel(job)
                    except Exception:
                        pass
                    self._put(("done", None))
                    return
                if not progressed:
                    time.sleep(0.005)
        except Exception as e:
            self._put(("error", str(e)))
        finally:
            State.lock.release()

    def _put(self, item):
        try:
            self.out.put(item, timeout=2.0)
        except queue.Full:
            pass  # client is gone; drop chunks, worker still finishes and releases the lock

    def chunks(self):
        """Blocking iterator over text chunks. Raises RuntimeError on generation error."""
        while True:
            item = self.out.get()
            if item[0] == "done":
                return
            if item[0] == "error":
                raise RuntimeError(item[1])
            yield item[1]

    def collect(self):
        parts = []
        for chunk in self.chunks():
            parts.append(chunk)
        return "".join(parts)


class MemPressure(Exception):
    pass


def mem_available_gib() -> float:
    """Gate on MemFree, not MemAvailable: on GB10 the kernel estimate
    (MemAvailable) runs systematically ~1.2-1.5 GiB below MemFree, and with
    the vision tower loaded it approaches zero while more than 1 GiB is
    genuinely free. MemFree is the honest signal for the admission gate."""
    try:
        with open("/proc/meminfo") as f:
            for l in f:
                if l.startswith("MemFree:"):
                    return int(l.split()[1]) / 1048576
    except OSError:
        pass
    return 99.0


def start_run_sync(req: ChatRequest, max_new: int) -> Run:
    if not State.lock.acquire(timeout=2.0):
        return None
    try:
        # GB10 has no OOM net: below ~0.9 GiB MemFree, larger prefills risk a
        # hard lockup instead of a CUDA OOM. Requests below this floor are
        # refused (503) until headroom returns.
        free_gib = mem_available_gib()
        if free_gib < 0.9:
            raise MemPressure(
                f"system memory pressure: {free_gib:.2f} GiB available; request refused "
                f"to protect the machine")
        ids, embeddings = prepare(req)
        n = int(ids.shape[-1])
        if n > State.max_context:
            raise ValueError(
                f"prompt has {n} tokens, context capacity is {State.max_context} tokens "
                f"(cache size); shorten the history or reduce tool output")
        State.requests += 1
        return Run(req, ids, max_new, embeddings=embeddings)
    except Exception:
        State.lock.release()
        raise


@app.get("/health")
def health():
    return {"status": "ok", "uptime_s": round(time.time() - State.started_at, 1),
            "requests": State.requests, "busy": State.lock.locked()}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": State.model_name, "object": "model",
            "created": int(State.started_at), "owned_by": "local",
            "context_length": State.max_context,
            "supports_vision": State.vision_model is not None}]}


def sse_payload(rid, created, delta, finish=None, usage=None):
    payload = {"id": rid, "object": "chat.completion.chunk", "created": created,
               "model": State.model_name,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, req: ChatRequest):
    if req.messages is None:
        return JSONResponse({"error": {"message": "messages required", "type": "invalid_request_error"}}, 400)
    try:
        run = await asyncio.get_event_loop().run_in_executor(
            None, start_run_sync, req, min(req.max_tokens or 512, 4096))
    except ValueError as e:
        return JSONResponse({"error": {"message": str(e), "type": "context_length_exceeded"}}, 400)
    except MemPressure as e:
        return JSONResponse({"error": {"message": str(e), "type": "memory_pressure"}}, 503)
    except Exception as e:
        return JSONResponse({"error": {"message": str(e), "type": "internal_error"}}, 500)
    if run is None:
        return JSONResponse({"error": {"message": "server busy, one generation at a time",
                                       "type": "server_busy"}}, 503)
    rid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    prompt_tokens = int(run.ids.shape[-1])
    with_tools = tools_active(req)

    if not req.stream:
        try:
            raw = await asyncio.get_event_loop().run_in_executor(None, run.collect)
        except RuntimeError as e:
            return JSONResponse({"error": {"message": str(e), "type": "internal_error"}}, 500)
        meta = run.meta or {}
        tg = meta.get("time_generate") or 0.0
        nt = meta.get("new_tokens") or 0
        parsed = parse_tool_calls(raw) if with_tools else None
        if parsed:
            content, tool_calls = parsed
            content = clean(apply_stop(content, req.stop))
            message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
            finish = "tool_calls"
        else:
            text = clean(apply_stop(raw, req.stop))
            message = {"role": "assistant", "content": text}
            finish = "stop"
        print(f"[srv] {rid} prompt={prompt_tokens} new={nt} tok_s="
              f"{round((nt - 1) / tg, 2) if tg else '?'} eos={meta.get('eos_reason')} "
              f"tools={len(parsed[1]) if parsed else 0}", flush=True)
        return {
            "id": rid, "object": "chat.completion", "created": created,
            "model": State.model_name,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": nt,
                      "total_tokens": prompt_tokens + nt},
            "extra": {"tok_s": round((nt - 1) / tg, 2) if tg else None,
                      "accepted_draft": meta.get("accepted_draft_tokens"),
                      "rejected_draft": meta.get("rejected_draft_tokens"),
                      "eos_reason": meta.get("eos_reason")},
        }

    async def sse():
        try:
            buf = ""
            sent = 0
            tool_mode = False
            while True:
                if await request.is_disconnected():
                    run.stop_requested.set()
                    return
                try:
                    item = run.out.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.01)
                    continue
                if item[0] == "done":
                    break
                if item[0] == "error":
                    raise RuntimeError(item[1])
                buf += item[1]
                if not tool_mode and with_tools:
                    pos = buf.find(CALLS_OPEN)
                    if pos != -1:
                        tool_mode = True
                        if pos > sent:
                            yield sse_payload(rid, created, {"content": clean(buf[sent:pos])})
                            sent = pos
                    else:
                        safe = max(0, len(buf) - len(CALLS_TAG))
                        if safe > sent:
                            yield sse_payload(rid, created, {"content": clean(buf[sent:safe])})
                            sent = safe
                elif not tool_mode:
                    # no tools requested: stream through unchanged (strip special tokens)
                    text = clean(buf[sent:])
                    sent = len(buf)
                    if text:
                        yield sse_payload(rid, created, {"content": text})

            meta = run.meta or {}
            total = meta.get("new_tokens") or 0
            tg = meta.get("time_generate") or 0.0
            parsed = parse_tool_calls(buf) if with_tools else None
            if parsed:
                content, tool_calls = parsed
                if len(content) > sent:
                    yield sse_payload(rid, created, {"content": clean(content[sent:])})
                for i, tc in enumerate(tool_calls):
                    yield sse_payload(rid, created, {"tool_calls": [{
                        "index": i, "id": tc["id"], "type": "function",
                        "function": tc["function"]}]})
                yield sse_payload(rid, created, {}, finish="tool_calls",
                                  usage={"prompt_tokens": prompt_tokens, "completion_tokens": total})
            else:
                if len(buf) > sent:
                    yield sse_payload(rid, created, {"content": clean(buf[sent:])})
                yield sse_payload(rid, created, {}, finish="stop",
                                  usage={"prompt_tokens": prompt_tokens, "completion_tokens": total})
            print(f"[srv] {rid} (stream) prompt={prompt_tokens} new={total} tok_s="
                  f"{round((total - 1) / tg, 2) if tg else '?'} eos={meta.get('eos_reason')} "
                  f"tool_mode={tool_mode}", flush=True)
            yield "data: [DONE]\n\n"
        finally:
            run.stop_requested.set()

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/v1/completions")
def completions(req: ChatRequest):
    if req.prompt is None:
        return JSONResponse({"error": {"message": "prompt required", "type": "invalid_request_error"}}, 400)
    try:
        run = start_run_sync(req, min(req.max_tokens or 256, 4096))
    except ValueError as e:
        return JSONResponse({"error": {"message": str(e), "type": "context_length_exceeded"}}, 400)
    except MemPressure as e:
        return JSONResponse({"error": {"message": str(e), "type": "memory_pressure"}}, 503)
    except Exception as e:
        return JSONResponse({"error": {"message": str(e), "type": "internal_error"}}, 500)
    if run is None:
        return JSONResponse({"error": {"message": "server busy", "type": "server_busy"}}, 503)
    rid = "cmpl-" + uuid.uuid4().hex[:24]
    prompt_tokens = int(run.ids.shape[-1])
    try:
        text = clean(apply_stop(run.collect(), req.stop))
    except RuntimeError as e:
        return JSONResponse({"error": {"message": str(e), "type": "internal_error"}}, 500)
    meta = run.meta or {}
    nt = meta.get("new_tokens") or 0
    return {"id": rid, "object": "text_completion",
            "created": int(time.time()), "model": State.model_name,
            "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": nt,
                      "total_tokens": prompt_tokens + nt}}


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    model_init.add_args(ap, add_draft_model_args=True)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-name", type=str, default="deepseek-v4.1-flash")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ARGS = ap.parse_args()

    print("[srv] loading model...", flush=True)
    t0 = time.perf_counter()
    model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(ARGS)
    print(f"[srv] loaded in {time.perf_counter() - t0:.1f}s, draft={'yes' if draft_model is not None else 'no'}", flush=True)

    State.config = config
    State.tokenizer = tokenizer
    try:
        _cs = int(ARGS.cache_size)
    except (TypeError, ValueError):
        _cs = 8192
    State.max_context = max(1024, _cs - 64)
    # Wire tiers and drafting explicitly: model_init parses -ccs/-dcd/-dcs/-rcs
    # and the draft flags, but ONLY the Generator constructor activates them. Passing
    # zeros here silently disables the CPU tier, the disk tier, checkpoint-based
    # prefix resume, and all draft tuning (the defaults would be used regardless
    # of the command line).
    State.gen = Generator(model=model, cache=cache, tokenizer=tokenizer, draft_model=draft_model,
                          draft_cache=draft_cache,
                          recurrent_cache_size=int(ARGS.recurrent_cache_size * 1024**3),
                          cpu_cache_size=int(ARGS.cpu_cache_size * 1024**3),
                          disk_cache_dir=ARGS.disk_cache_dir,
                          disk_cache_size=int(ARGS.disk_cache_size * 1024**3),
                          num_draft_tokens=ARGS.num_draft_tokens,
                          dynamic_draft_tokens=bool(getattr(ARGS, "dynamic_draft", False)),
                          draft_confidence=ARGS.draft_confidence,
                          hybrid_draft_tokens=ARGS.hybrid_draft_tokens,
                          max_chunk_size=int(getattr(ARGS, "prefill_chunk", 2048)))
    State.model_name = ARGS.model_name

    if config.image_token_id is not None and not getattr(ARGS, "no_vision", False):
        try:
            t1 = time.perf_counter()
            vision_model = Model.from_config(config, component="vision")
            vision_model.load()
            State.vision_model = vision_model
            print(f"[srv] vision component loaded in {time.perf_counter() - t1:.1f}s", flush=True)
        except Exception as e:
            print(f"[srv] vision component NOT loaded: {e}", flush=True)

    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
