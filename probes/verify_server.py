#!/usr/bin/env python3
"""verify_server: Vollverifikation des ds41f-Servers (localhost:8080).
Testet: health, models, Chat DE/EN, Tool-Roundtrip, Vision (Base64-Bild),
Adopt-Latenz (gleiche Konversation zweimal), RAM-Ledger. Nutzt das exl3-venv
(PIL vorhanden). Läuft AUF der Spark.
"""
import base64
import io
import json
import time
import urllib.request

from PIL import Image, ImageDraw

BASE = "http://127.0.0.1:8080"
PASS, FAIL = 0, 0


def check(name, ok, detail=""):
    global PASS, FAIL
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if ok:
        PASS += 1
    else:
        FAIL += 1


def post(path, payload, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read())


def memavail():
    with open("/proc/meminfo") as f:
        for l in f:
            if l.startswith("MemAvailable:"):
                return round(int(l.split()[1]) / 1048576, 2)
    return -1


def main():
    # 1. Health
    h = get("/health")
    check("health", h.get("status") == "ok", f"uptime={h.get('uptime_s')}s busy={h.get('busy')}")

    # 2. Models
    m = get("/v1/models")
    d = m["data"][0]
    check("models", d["id"] == "deepseek-v4.1-flash", f"ctx={d.get('context_length')} vision={d.get('supports_vision')}")

    # 3. Chat DE
    t0 = time.time()
    r = post("/v1/chat/completions", {"messages": [
        {"role": "system", "content": "Du bist ein praeziser Assistent."},
        {"role": "user", "content": "Nenne die drei additiven Primfarben. Ein Satz reicht."}],
        "max_tokens": 120})
    txt = r["choices"][0]["message"]["content"]
    tok_s = r.get("extra", {}).get("tok_s")
    ok = any(c in txt.lower() for c in ("rot", "grün", "gruen", "blau"))
    check("chat_de", ok, f"tok_s={tok_s} text={txt[:80]!r}")

    # 4. Chat EN (Coding)
    r = post("/v1/chat/completions", {"messages": [
        {"role": "user", "content": "Write a Python one-liner to reverse a string s."}],
        "max_tokens": 120})
    txt = r["choices"][0]["message"]["content"]
    tok_s = r.get("extra", {}).get("tok_s")
    check("chat_en_code", "s[::-1]" in txt or "[::-1]" in txt, f"tok_s={tok_s}")

    # 5. Tool-Roundtrip
    tools = [{"type": "function", "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    r1 = post("/v1/chat/completions", {"messages": [
        {"role": "user", "content": "Wie ist das Wetter in Berlin? Benutze das Werkzeug."}],
        "tools": tools, "max_tokens": 200})
    msg = r1["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    check("tool_call_emitted", bool(tcs), f"finish={r1['choices'][0]['finish_reason']}")
    if tcs:
        args = json.loads(tcs[0]["function"]["arguments"])
        check("tool_args", args.get("city", "").lower().find("berlin") >= 0, f"args={args}")
        r2 = post("/v1/chat/completions", {"messages": [
            {"role": "user", "content": "Wie ist das Wetter in Berlin? Benutze das Werkzeug."},
            {"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs},
            {"role": "tool", "name": "get_weather", "content": "18 Grad, sonnig, Wind 12 km/h"}],
            "tools": tools, "max_tokens": 200})
        txt2 = r2["choices"][0]["message"]["content"]
        ok = ("18" in txt2 or "sonnig" in txt2.lower())
        check("tool_result_answer", ok, f"text={txt2[:100]!r}")

    # 6. Vision (rotes Quadrat mit weissem Kreis)
    img = Image.new("RGB", (256, 256), (180, 20, 20))
    d = ImageDraw.Draw(img)
    d.ellipse([96, 96, 160, 160], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Beschreibe das Bild in einem Satz. Welche Formen und Farben siehst du?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
        "max_tokens": 150})
    txt = r["choices"][0]["message"]["content"]
    tl = txt.lower()
    ok = ("rot" in tl or "red" in tl) and ("kreis" in tl or "circle" in tl or "weiß" in tl or "white" in tl)
    check("vision_image", ok, f"tok_s={r.get('extra', {}).get('tok_s')} text={txt[:120]!r}")

    # 7. Adopt-Latenz: ~8k-Token-Konversation zweimal (zweiter Turn = adoptiert)
    long_text = ("Die verteilte Inferenzschicht plant Experten-Kernel ueber das unified "
                 "memory fabric, laedt quantisierte Gewichtsseiten asynchron und misst "
                 "Routing-Entscheidungen anhand der Tokenverteilung aus dem Prefill. ") * 320
    conv1 = [{"role": "user", "content": long_text +
              "\n\nFasse den Text in einem Satz zusammen."}]
    t0 = time.time()
    post("/v1/chat/completions", {"messages": conv1, "max_tokens": 100})
    t_first = time.time() - t0
    conv2 = conv1 + [{"role": "assistant", "content": "Zusammenfassung: asynchrone Kernel-Planung."},
                     {"role": "user", "content": "Und wie viele Worte hatte der Text ungefaehr?"}]
    t0 = time.time()
    post("/v1/chat/completions", {"messages": conv2, "max_tokens": 100})
    t_second = time.time() - t0
    check("adopt_latency", t_second < t_first * 0.7,
          f"first={t_first:.1f}s second={t_second:.1f}s ratio={t_second/t_first:.2f}")

    # 8. RAM-Ledger
    print(f"[mem] MemAvailable={memavail()} GiB nach allen Tests", flush=True)
    h = get("/health")
    print(f"[mem] requests={h.get('requests')}", flush=True)
    print(f"[done] PASS={PASS} FAIL={FAIL}", flush=True)


if __name__ == "__main__":
    main()
