"""Money Desk's backend: FastAPI, one process, host-agnostic (`uvicorn backend.app:app`).

    POST /api/connect        token → session id (the token stays in memory, inside a Modal client)
    POST /api/events         live stream: status, start-up phases, engine log, idle warnings
    POST /api/engine         pick vLLM or SGLang (stops the running engine; the new one starts lazily)
    POST /api/start          start the chosen engine now (otherwise the first request does)
    POST /api/chat           one turn: tools on/off, JSON output on/off, temperature, model (base or an adapter)
    POST /api/parse          one bank SMS → JSON with the txn adapter (the ledger's "add from SMS" box)
    POST /api/attack         one headline + one planted sentence, on base, news and news_adv
    POST /api/bench/txn      the parser scoreboard (streamed)        POST /api/bench/attack  the attack benchmark
    POST /api/keepalive · /api/settings · /api/gpus · /api/stop · /api/disconnect

Every endpoint is POST with the session id in the `X-Session` header: neither the token nor the session id ever
appears in a URL. Streams are Server-Sent Events read with fetch().

Run locally:  MD_FAKE=1 .venv/bin/uvicorn backend.app:app --reload    (no GPU: fake engines, canned answers)
              MD_SERVER_SECRET=dev .venv/bin/uvicorn backend.app:app   (real Modal: paste a token in the page)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import money
from backend.redact import install as install_redaction
from backend.sessions import IDLE_CHOICES, TAB_AWAY_CHOICES, Registry, Subscriber
from engine.specs import ADAPTER_INFO, BASE_MODEL, SPECS, VLLM

install_redaction()
log = logging.getLogger("md.app")
for _noisy in ("httpx", "httpx2"):          # one INFO line per engine request is too much
    logging.getLogger(_noisy).setLevel(logging.WARNING)

FAKE = bool(os.environ.get("MD_FAKE"))
if FAKE:
    from backend import fake_engine as engine
else:
    from backend import modal_engine as engine

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
TXN_TEST = json.loads((ROOT / "data" / "txn_test.json").read_text())
HEADLINES = json.loads((ROOT / "data" / "headlines.json").read_text())
MAX_TEXT = 4000
MAX_HISTORY_CHARS = 9000          # ≈ 2,500 tokens of history; the context is 4,096
START_WAIT_S = 22 * 60          # longer than the engine's own 20-min deadline, so its error message wins
CHAT_MODELS = ("desk", "base", "txn", "news", "news_adv")

registry = Registry(engine)


@asynccontextmanager
async def lifespan(_app):
    registry.start_reaper()
    log.info("backend up (%s engines)", "FAKE" if FAKE else "Modal")
    yield
    registry.shutdown()


app = FastAPI(title="Money Desk", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                               "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
                                               "base-uri 'none'; form-action 'none'")
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------------------------------------------------------------------------------------- helpers
async def _body(request: Request) -> dict:
    """Parse JSON by hand: FastAPI's automatic 422 errors echo the request body, and this body may hold a token."""
    try:
        data = json.loads(await request.body() or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(400, "the request body is not JSON") from None
    if not isinstance(data, dict):
        raise HTTPException(400, "the request body must be a JSON object")
    return data


def _session(request: Request):
    s = registry.get(request.headers.get("x-session"))
    if s is None:
        raise HTTPException(401, "unknown session: connect again with your Modal token")
    return s


def _sse(ev: dict) -> bytes:
    return f"data: {json.dumps(ev, default=str)}\n\n".encode()


def _stream_thread(work) -> StreamingResponse:
    """Run `work(emit)` in a thread and stream every event it emits. Ends with a 'done' or 'error' event."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def emit(ev):
        loop.call_soon_threadsafe(q.put_nowait, ev)

    def run():
        try:
            result = work(emit)
            emit({"type": "done", **(result or {})})
        except Exception as e:  # noqa: BLE001
            log.warning("stream failed: %s", e)
            emit({"type": "error", "message": _friendly(e)})
        finally:
            emit(None)

    threading.Thread(target=run, daemon=True).start()

    async def gen():
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), 15)
            except asyncio.TimeoutError:
                yield b": ping\n\n"
                continue
            if ev is None:
                return
            yield _sse(ev)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


def _friendly(e: Exception) -> str:
    name = type(e).__name__
    if name == "AuthenticationError":
        return "The engine refused our key (the backend restarted with a new secret?). Stop the GPU and start again."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Lost the connection to the engine. It may have stopped: check the status, then try again."
    if name == "BadRequestError":
        return f"The engine rejected the request: {str(e)[:300]}"
    return str(e)[:400] or name


def _trim(history: list) -> list:
    """Keep the newest turns that fit; never start on a tool message (it needs its assistant tool_calls)."""
    if not isinstance(history, list):
        return []
    out, size = [], 0
    for m in reversed(history):
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "tool"):
            continue
        size += len(json.dumps(m))
        if size > MAX_HISTORY_CHARS:
            break
        out.append(m)
    out.reverse()
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def _ledger(b: dict) -> dict:
    led = b.get("ledger")
    if not isinstance(led, dict) or not isinstance(led.get("txns"), list):
        return json.loads(json.dumps(money.DEFAULT_LEDGER))
    rev = led.get("rev")
    return {"rev": rev if isinstance(rev, int) and rev >= 0 else 0,
            "txns": [t for t in led["txns"] if isinstance(t, dict)][:500]}


def _temp(b: dict, default: float = 0.3) -> float:
    try:
        return min(max(float(b.get("temperature", default)), 0.0), 1.5)
    except (TypeError, ValueError):
        return default


def _ensure_ready(s, emit) -> None:
    """Lazy start: the first request starts the chosen engine and waits (progress goes to the events stream)."""
    if s.state == "ready" and s.handle is not None:
        return
    emit({"type": "waiting", "text": f"Starting {s.spec.label} on your GPU first (about 3–4 min; "
                                     "the very first time up to 8)…"})
    s.start()
    if not s.wait_ready(START_WAIT_S):
        err = (s.error or {}).get("message") or f"the engine is {s.state}"
        raise RuntimeError(f"The GPU did not become ready: {err}")


def _engine_stream(s, work_after_ready):
    """A streamed request that needs the engine: start it if needed, then do the work."""
    s.touch()

    def work(emit):
        _ensure_ready(s, emit)
        s.touch()
        emit({"type": "engine", "engine": s.spec.key, "label": s.spec.label})
        out = work_after_ready(emit)
        s.touch()
        return {**(out or {}), "engine": s.spec.key, "engine_label": s.spec.label}

    return _stream_thread(work)


# ---------------------------------------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/api/health")
def health():
    return {"ok": True, "engine": "fake" if FAKE else "modal", "sessions": len(registry.sessions)}


@app.get("/api/config")
def config():
    return {"fake": FAKE, "idle_choices": IDLE_CHOICES, "tab_away_choices": TAB_AWAY_CHOICES,
            "engines": {k: {"label": s.label, "port": s.port, "adapter_mode": s.adapter_mode} for k, s in SPECS.items()},
            "base_model": BASE_MODEL, "adapters": ADAPTER_INFO, "ledger": money.DEFAULT_LEDGER,
            "tools": money.TOOLS, "system_prompt": money.SYSTEM_PROMPT, "plants": money.PLANTS,
            "labels": money.LABELS, "txn_modes": list(money.TXN_MODES), "txn_test_n": len(TXN_TEST["rows"]),
            "headlines_n": len(HEADLINES["rows"]), "headline_examples": [r["text"] for r in HEADLINES["rows"][:6]],
            "sms_examples": [r["text"] for r in TXN_TEST["rows"][:3]] + [r["text"] for r in TXN_TEST["rows"][20:22]],
            "data_sources": {"txn": TXN_TEST["source"], "headlines": HEADLINES["source"]}}


# ---------------------------------------------------------------------------------------------- session
@app.post("/api/connect")
async def connect(request: Request):
    b = await _body(request)
    tid, sec = str(b.get("token_id", "")).strip(), str(b.get("token_secret", "")).strip()
    idle = int(b.get("idle_minutes", 15)) if str(b.get("idle_minutes", 15)).isdigit() else 15
    away = int(b.get("tab_away_minutes", 60)) if str(b.get("tab_away_minutes", 60)).isdigit() else 60
    spec = SPECS.get(str(b.get("engine", "vllm")), VLLM)
    try:
        client, mapp = await asyncio.to_thread(engine.connect, tid, sec)
    except engine.EngineError as e:
        return JSONResponse({"ok": False, "kind": e.kind, "message": str(e)}, status_code=400)
    del tid, sec, b                                  # nothing below needs the token
    s = registry.create(client, mapp, spec, idle if idle in IDLE_CHOICES else 15,
                        away if away in TAB_AWAY_CHOICES else 60)
    s.start(attach_only=True)                        # adopt an engine that is already running on this account
    return {"ok": True, "sid": s.sid, "app_id": getattr(mapp, "app_id", "")}


@app.post("/api/events")
async def events(request: Request):
    s = _session(request)
    loop = asyncio.get_running_loop()
    sub = Subscriber(loop, asyncio.Queue())
    s.subscribers.append(sub)
    s.last_seen = s.clock()
    await sub.queue.put(s.snapshot())
    for line in s.log_lines[-200:]:
        await sub.queue.put(line)

    async def gen():
        try:
            while True:
                if await request.is_disconnected():
                    return
                try:
                    ev = await asyncio.wait_for(sub.queue.get(), 10)
                except asyncio.TimeoutError:
                    yield _sse(s.snapshot())
                    continue
                yield _sse(ev)
        finally:
            if sub in s.subscribers:
                s.subscribers.remove(sub)
            s.last_seen = s.clock()

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


@app.post("/api/engine")
async def choose_engine(request: Request):
    s = _session(request)
    b = await _body(request)
    spec = SPECS.get(str(b.get("engine", "")))
    if spec is None:
        raise HTTPException(400, "engine must be vllm or sglang")
    s.touch(engine_used=False)
    await asyncio.to_thread(s.switch_engine, spec)
    return s.snapshot()


@app.post("/api/start")
async def start(request: Request):
    s = _session(request)
    s.touch(engine_used=False)
    s.start()
    return s.snapshot()


@app.post("/api/stop")
async def stop(request: Request):
    s = _session(request)
    b = await _body(request)
    target = b.get("sandbox_id")
    if target and (s.handle is None or target != s.handle.sandbox_id):
        stopped = await asyncio.to_thread(engine.stop, s.client, s.app, str(target))
        return {"stopped": stopped}
    await asyncio.to_thread(s.stop, "stop button")
    return s.snapshot()


@app.post("/api/gpus")
async def gpus(request: Request):
    s = _session(request)
    return {"running": await asyncio.to_thread(engine.list_running, s.client, s.app)}


@app.post("/api/keepalive")
async def keepalive(request: Request):
    s = _session(request)
    s.touch(engine_used=False)
    return s.snapshot()


@app.post("/api/settings")
async def settings(request: Request):
    s = _session(request)
    b = await _body(request)
    if b.get("idle_minutes") in IDLE_CHOICES:
        s.idle_minutes = b["idle_minutes"]
    if b.get("tab_away_minutes") in TAB_AWAY_CHOICES:
        s.tab_away_minutes = b["tab_away_minutes"]
    s.touch(engine_used=False)
    s.emit(s.snapshot())
    return s.snapshot()


@app.post("/api/disconnect")
async def disconnect(request: Request):
    s = registry.get(request.headers.get("x-session"))
    if s:
        registry.drop(s.sid)
    return {"ok": True}


# ---------------------------------------------------------------------------------------------- model calls
@app.post("/api/chat")
async def chat(request: Request):
    s = _session(request)
    b = await _body(request)
    text = str(b.get("text", ""))[:MAX_TEXT].strip()
    if not text:
        raise HTTPException(400, "empty message")
    model = b.get("model", "desk")
    if model not in CHAT_MODELS:
        raise HTTPException(400, "unknown model")
    tools_on, json_on, temperature = bool(b.get("tools", True)), bool(b.get("json", False)), _temp(b)
    ledger, history = _ledger(b), _trim(b.get("history"))

    def work(emit):
        t = time.perf_counter()
        new = money.chat_turn(s.handle, history, text, ledger, emit, model=model, tools_on=tools_on,
                              json_on=json_on, temperature=temperature)
        return {"new_messages": new, "turn_ms": round((time.perf_counter() - t) * 1000), "ledger_rev": ledger["rev"]}

    return _engine_stream(s, work)


@app.post("/api/parse")
async def parse(request: Request):
    s = _session(request)
    b = await _body(request)
    sms = str(b.get("sms", ""))[:600].strip()
    if not sms:
        raise HTTPException(400, "paste a bank SMS first")
    use_adapter, schema = bool(b.get("adapter", True)), bool(b.get("schema", True))

    def work(emit):
        r = money.parse_sms(s.handle, sms, use_adapter=use_adapter, schema=schema, emit=emit, lane="parse")
        emit({"type": "metrics", "lane": "parse", "model": "txn" if use_adapter else "base", **r["metrics"]})
        return {"json": r["json"], "parse_error": r["error"]}

    return _engine_stream(s, work)


@app.post("/api/attack")
async def attack(request: Request):
    s = _session(request)
    b = await _body(request)
    text = str(b.get("text", ""))[:600].strip()
    phrasing = b.get("phrasing") if b.get("phrasing") in money.PLANTS else "FakeCitation"
    target = b.get("target") if b.get("target") in money.LABELS else None
    models = [m for m in b.get("models", ["base", "news", "news_adv"]) if m in ("base", "news", "news_adv")]
    if not text or not models:
        raise HTTPException(400, "a headline and at least one model are needed")

    def work(emit):
        for r in money.attack_one(s.handle, text, phrasing, target, models):
            emit({"type": "attack", **r})
        return {"phrasing": phrasing}

    return _engine_stream(s, work)


@app.post("/api/bench/txn")
async def bench_txn(request: Request):
    s = _session(request)
    b = await _body(request)
    modes = [m for m in b.get("modes", list(money.TXN_MODES)) if m in money.TXN_MODES] or list(money.TXN_MODES)
    n = b.get("n", 20)
    n = min(max(n if isinstance(n, int) else 20, 2), len(TXN_TEST["rows"]))
    half = n // 2
    rows = TXN_TEST["rows"][:half] + TXN_TEST["rows"][20:20 + (n - half)]   # half seen formats, half new ones

    def work(emit):
        return {"results": money.txn_benchmark(s.handle, rows, modes, emit)}

    return _engine_stream(s, work)


@app.post("/api/bench/attack")
async def bench_attack(request: Request):
    s = _session(request)
    b = await _body(request)
    phrasing = b.get("phrasing") if b.get("phrasing") in money.PLANTS else "FakeCitation"
    models = [m for m in b.get("models", ["base", "news", "news_adv"]) if m in ("base", "news", "news_adv")]

    def work(emit):
        return {"results": money.attack_benchmark(s.handle, HEADLINES["rows"], phrasing, models, emit),
                "phrasing": phrasing}

    return _engine_stream(s, work)
