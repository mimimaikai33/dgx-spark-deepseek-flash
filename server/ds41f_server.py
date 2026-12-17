#!/usr/bin/env python3
"""ds41f_server: OpenAI-compatible server for DeepSeek-V4.1-Flash-1214 (tekos EXL3 1.60bpw)
on ExLlamaV3 with MTP speculative decoding.

Endpoints: /health, /v1/models, /v1/chat/completions (stream + non-stream, tools), /v1/completions.
Chat rendering uses the model's own chat_template.jinja (jinja2, no transformers dep).
Generation stops on EOS (config.eos_token_id) and on loops. Up to --slots requests run
concurrently via continuous batching: one dispatcher thread owns the Generator and
routes per-job results, each Run holds one slot semaphore and releases it when the job
ends, so a disconnecting client can never wedge the server.

Tool calling: OpenAI `tools` are rendered through the model's DSML tool format (per its
chat template), the model's `<｜DSML｜ calls>` output is parsed back into OpenAI tool_calls,
and assistant tool_calls / role-"tool" results in the history round-trip correctly.

Thinking: thinking_mode/thinking/enable_thinking or reasoning_effort (anything but "none")
renders the prompt in thinking mode (template ends with '<think>'); the reasoning part of
the output is returned as `reasoning_content` (message field and streaming deltas), the
answer follows after the closing </think> tag.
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
import traceback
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
    reasoning_effort: Optional[Union[str, int]] = None
    enable_thinking: Optional[bool] = None
    chat_template_kwargs: Optional[dict] = None


class State:
    gen: Generator = None
    tokenizer = None
    config = None
    vision_model = None
    vision_lock = threading.Lock()   # lazy-load guard: vision tower loads once on first image request
    tok_lock = threading.Lock()      # rust tokenizer is not thread-safe under concurrent encode
    lock = threading.Lock()          # guards State.runs registry only
    gen_lock = threading.Lock()       # held by the single dispatcher thread around iterate/enqueue/cancel
    slots: threading.Semaphore = None  # set in main() from --slots
    runs = {}                         # Job -> Run, for result routing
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
    # Greedy default (temp 0.0): maximizes MTP/DSpark draft acceptance — stochastic
    # sampling does not match greedy drafts. Clients can override temperature/top_p/
    # top_k per request.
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


THINK_CLOSE = "</think>"


def _thinking_enabled(req: ChatRequest) -> bool:
    """True when the prompt is rendered in thinking mode (template ends with '<think>',
    the model then emits reasoning + '</think>' + answer). Explicit switches win over
    reasoning_effort; reasoning_effort alone ('low'..'max', or 1..100) enables thinking,
    'none' keeps chat mode."""
    if req.thinking_mode in ("thinking", "chat"):
        return req.thinking_mode == "thinking"
    if req.thinking is not None:
        return bool(req.thinking)
    if req.enable_thinking is not None:
        return bool(req.enable_thinking)
    kw = req.chat_template_kwargs if isinstance(req.chat_template_kwargs, dict) else {}
    if kw.get("thinking_mode") in ("thinking", "chat"):
        return kw["thinking_mode"] == "thinking"
    for key in ("thinking", "enable_thinking"):
        if kw.get(key) is not None:
            return bool(kw[key])
    if req.reasoning_effort is not None and str(req.reasoning_effort).strip() != "":
        return str(req.reasoning_effort).strip().lower() not in ("none", "off", "disabled")
    return False


def split_thinking(text: str):
    """Split raw thinking-mode output into (reasoning, content). The prompt already
    ends with '<think>', so the output is reasoning + '</think>' + answer."""
    idx = text.find(THINK_CLOSE)
    if idx == -1:
        return "", text
    return text[:idx], text[idx + len(THINK_CLOSE):]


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
        with State.tok_lock:  # rust tokenizer is not thread-safe under concurrent encode
            return _prepare_chat(req)
    if isinstance(req.prompt, list):
        req.prompt = req.prompt[0]
    with State.tok_lock:
        ids = State.tokenizer.encode(req.prompt or "")
    return ids.view(1, -1).to(dtype=torch.long), None


def _prepare_chat(req: ChatRequest):
    kw = {"thinking_mode": "thinking" if _thinking_enabled(req) else "chat"}
    if req.reasoning_effort is not None and str(req.reasoning_effort).strip() != "":
        kw["reasoning_effort"] = req.reasoning_effort
    if tools_active(req):
        kw["tools"] = req.tools
    rendered = render_chat(ARGS.model_dir, normalize_messages(req.messages),
                           add_generation_prompt=True, **kw)

    embeddings = None
    image_urls = extract_image_urls(req.messages)
    if image_urls:
        if State.config.image_token_id is None:
            raise ValueError("model has no image token; vision not supported")
        if State.vision_model is None:
            # lazy-load: started with --no-vision, first image request loads the tower once
            with State.vision_lock:
                if State.vision_model is None:
                    t1 = time.perf_counter()
                    vm = Model.from_config(State.config, component="vision")
                    vm.load()
                    State.vision_model = vm
                    print(f"[srv] vision component lazy-loaded in {time.perf_counter() - t1:.1f}s", flush=True)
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
    """One generation occupying one slot. Chunks go to a queue; the slot semaphore is
    released when the job ends, no matter what the client does. Final stats land in
    self.meta once the dispatcher sees eos for this job."""

    def __init__(self, req: ChatRequest, ids: torch.Tensor, max_new: int, embeddings=None):
        self.req, self.ids, self.max_new, self.embeddings = req, ids, max_new, embeddings
        self.out = queue.Queue(maxsize=4096)
        self.stop_requested = threading.Event()
        self.meta = None
        self.job = None

    def enqueue(self):
        eos_ids = [t for t in (State.config.eos_token_id,) if t is not None]
        if State.config.eos_token_id_list:
            eos_ids += [t for t in State.config.eos_token_id_list if t is not None]
        self.job = Job(input_ids=self.ids.clone(), max_new_tokens=self.max_new,
                       sampler=build_sampler(self.req), stop_conditions=eos_ids,
                       stop_on_loop=True, embeddings=self.embeddings)
        with State.gen_lock:
            State.gen.enqueue(self.job)
            State.runs[self.job] = self

    def cancel(self):
        with State.gen_lock:
            try:
                State.gen.cancel(self.job)
            except Exception:
                pass
            State.runs.pop(self.job, None)
        self._put(("done", None))
        State.slots.release()

    def _route(self, r):
        if r.get("stage") != "streaming":
            return
        if r.get("eos"):
            self.meta = {k: r.get(k) for k in ("new_tokens", "time_prefill",
                                            "time_generate", "accepted_draft_tokens",
                                            "rejected_draft_tokens", "eos_reason")}
            self._put(("done", None))
            return True
        if r.get("text"):
            self._put(("chunk", r["text"]))
        return False

    def _put(self, item):
        try:
            self.out.put(item, timeout=2.0)
        except queue.Full:
            pass  # client is gone; drop chunks, the dispatcher still finishes and releases the slot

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


def dispatcher_loop():
    """Single owner of the Generator: drains iterate() and routes per-job results.
    Holds gen_lock only around generator calls so enqueue/cancel never race iterate."""
    gen = State.gen
    while True:
        progressed = False
        with State.gen_lock:
            try:
                for r in gen.iterate():
                    progressed = True
                    run = State.runs.get(r.get("job"))
                    if run is not None and run._route(r):
                        State.runs.pop(run.job, None)
                        State.slots.release()
            except Exception:
                traceback.print_exc()
                for run in list(State.runs.values()):
                    run._put(("error", "dispatcher error, see server log"))
                raise
        if not progressed:
            with State.lock:
                stops = [run for run in list(State.runs.values()) if run.stop_requested.is_set()]
            for run in stops:
                run.cancel()
            if not stops:
                time.sleep(0.005)


def start_run_sync(req: ChatRequest, max_new: int) -> Run:
    if not State.slots.acquire(timeout=2.0):
        return None
    try:
        # GB10 has no OOM safety net: below ~0.9 GiB MemFree a larger prefill
        # can hard-lock the box instead of raising a CUDA OOM. Requests under
        # that floor are refused (503) until headroom returns.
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
        run = Run(req, ids, max_new, embeddings=embeddings)
        run.enqueue()
        return run
    except Exception:
        State.slots.release()
        raise


@app.get("/health")
def health():
    with State.lock:
        active = len(State.runs)
    return {"status": "ok", "uptime_s": round(time.time() - State.started_at, 1),
            "requests": State.requests, "busy": active > 0, "active_slots": active,
            "max_slots": State.slots._value + active if State.slots else 1}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": State.model_name, "object": "model",
            "created": int(State.started_at), "owned_by": "local",
            "context_length": State.max_context,
            "supports_vision": State.config.image_token_id is not None}]}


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
        traceback.print_exc()
        return JSONResponse({"error": {"message": str(e), "type": "internal_error"}}, 500)
    if run is None:
        return JSONResponse({"error": {"message": "server busy, all slots in use",
                                       "type": "server_busy"}}, 503)
    rid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    prompt_tokens = int(run.ids.shape[-1])
    with_tools = tools_active(req)
    thinking_on = _thinking_enabled(req)

    if not req.stream:
        try:
            raw = await asyncio.get_event_loop().run_in_executor(None, run.collect)
        except RuntimeError as e:
            traceback.print_exc()
            return JSONResponse({"error": {"message": str(e), "type": "internal_error"}}, 500)
        meta = run.meta or {}
        tg = meta.get("time_generate") or 0.0
        nt = meta.get("new_tokens") or 0
        reasoning, body = split_thinking(raw) if thinking_on else ("", raw)
        parsed = parse_tool_calls(body) if with_tools else None
        if parsed:
            content, tool_calls = parsed
            content = clean(apply_stop(content, req.stop))
            message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
            finish = "tool_calls"
        else:
            text = clean(apply_stop(body, req.stop))
            message = {"role": "assistant", "content": text}
            finish = "stop"
        if reasoning:
            message["reasoning_content"] = clean(reasoning).strip()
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
            think_end = None  # index in buf right after the closing think tag (thinking mode)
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
                if thinking_on and think_end is None:
                    pos = buf.find(THINK_CLOSE)
                    if pos != -1:
                        think_end = pos + len(THINK_CLOSE)
                        if pos > sent:
                            seg = clean(buf[sent:pos])
                            if seg:
                                yield sse_payload(rid, created, {"reasoning_content": seg})
                        sent = think_end
                    else:
                        safe = max(0, len(buf) - (len(THINK_CLOSE) - 1))
                        if safe > sent:
                            seg = clean(buf[sent:safe])
                            if seg:
                                yield sse_payload(rid, created, {"reasoning_content": seg})
                            sent = safe
                        continue
                if not tool_mode and with_tools:
                    pos = buf.find(CALLS_OPEN, sent)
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
            if thinking_on and think_end is None:
                # stream ended inside the think block: everything was reasoning
                if len(buf) > sent:
                    seg = clean(buf[sent:])
                    if seg:
                        yield sse_payload(rid, created, {"reasoning_content": seg})
                sent = len(buf)
            content_base = think_end if think_end is not None else 0
            parse_src = buf[content_base:]
            rel_sent = sent - content_base
            parsed = parse_tool_calls(parse_src) if with_tools else None
            if parsed:
                content, tool_calls = parsed
                if len(content) > rel_sent:
                    yield sse_payload(rid, created, {"content": clean(content[rel_sent:])})
                for i, tc in enumerate(tool_calls):
                    yield sse_payload(rid, created, {"tool_calls": [{
                        "index": i, "id": tc["id"], "type": "function",
                        "function": tc["function"]}]})
                yield sse_payload(rid, created, {}, finish="tool_calls",
                                  usage={"prompt_tokens": prompt_tokens, "completion_tokens": total,
                                         "total_tokens": prompt_tokens + total})
            else:
                if len(parse_src) > rel_sent:
                    yield sse_payload(rid, created, {"content": clean(parse_src[rel_sent:])})
                yield sse_payload(rid, created, {}, finish="stop",
                                  usage={"prompt_tokens": prompt_tokens, "completion_tokens": total,
                                         "total_tokens": prompt_tokens + total})
            print(f"[srv] {rid} (stream) prompt={prompt_tokens} new={total} tok_s="
                  f"{round((total - 1) / tg, 2) if tg else '?'} eos={meta.get('eos_reason')} "
                  f"tool_mode={tool_mode} think={thinking_on}", flush=True)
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
        traceback.print_exc()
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
    ap.add_argument("--slots", type=int, default=4,
                    help="concurrent generation slots (continuous batching)")
    ARGS = ap.parse_args()
    State.slots = threading.Semaphore(ARGS.slots)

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
    # Wire the tiers: model_init parses -ccs/-dcd/-dcs/-rcs, but ONLY the Generator
    # constructor activates them; zeros silently disable the CPU tier, the disk tier
    # and the recurrent checkpoints (prefix adopt/resume).
    # Wire the draft/chunk knobs the same way: model_init parses -ndt/-dds/-dc/-hdt,
    # but only the Generator activates them; otherwise the defaults silently run.
    State.gen = Generator(model=model, cache=cache, tokenizer=tokenizer, draft_model=draft_model,
                          draft_cache=draft_cache,
                          max_batch_size=ARGS.slots,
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
    threading.Thread(target=dispatcher_loop, daemon=True).start()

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
