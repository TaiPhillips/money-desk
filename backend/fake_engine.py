"""A stand-in for backend/modal_engine.py that needs no GPU and no Modal account (MD_FAKE=1, and the tests).

Same functions as modal_engine, quick fake start-up events, and a tiny OpenAI-compatible server on 127.0.0.1 that
streams like the engines do: text pieces, tool calls, JSON under a schema, usage, and 1-token completions with
logprobs. It understands both ways of choosing an adapter (model=<name> and lora_path). Its answers are canned: it
tests the website's plumbing (engine switching, sessions, timers, SSE, the tool loop, metrics), never the models.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from backend.modal_engine import EngineError, EngineHandle, _classify  # noqa: F401 — same API as modal_engine

SPEED = float(os.environ.get("MD_FAKE_SPEED", "1"))   # 0 = instant start-up (tests)
_server_url: str | None = None
_running: dict[tuple[str, str], "FakeSandbox"] = {}  # (token id, engine) → its engine
_lock = threading.Lock()


class FakeClient:
    def __init__(self, token_id: str):
        self.token_id = token_id


class FakeApp:
    def __init__(self, token_id: str):
        self.app_id = "ap-fake-" + token_id[-4:]
        self.token_id = token_id


class FakeSandbox:
    _n = 0

    def __init__(self, engine: str):
        FakeSandbox._n += 1
        self.object_id = f"sb-fake{FakeSandbox._n:04d}"
        self.engine = engine
        self.exit_code: int | None = None

    def poll(self):
        return self.exit_code

    def terminate(self, wait: bool = False):
        self.exit_code = 0


def connect(token_id: str, token_secret: str):
    if not (token_id.startswith("ak-") and token_secret.startswith("as-")):
        raise EngineError("auth", "A Modal token id starts with ak- and its secret with as-.")
    if "bad" in token_id:
        raise EngineError("auth", "Modal rejected this token (fake engine: ids containing 'bad' are rejected).")
    return FakeClient(token_id), FakeApp(token_id)


def _handle(sb, spec, reattached=False) -> EngineHandle:
    return EngineHandle(spec, sb.object_id, f"{_ensure_server()}/{spec.key}", api_key="fake-key",
                        reattached=reattached, sandbox=sb)


def find(client, app, spec):
    sb = _running.get((client.token_id, spec.key))
    return _handle(sb, spec, reattached=True) if sb and sb.poll() is None else None


def _models_ready(handle) -> bool:
    return handle.sandbox.poll() is None


def wait_ready(handle, t0, on_event=None):
    if on_event:
        on_event({"type": "ready", "sandbox_id": handle.sandbox_id, "elapsed": round(time.monotonic() - t0, 1)})
    return handle


def start(client, app, spec, idle_minutes=15, on_event=None):
    t0 = time.monotonic()
    emit = on_event or (lambda e: None)
    sb = FakeSandbox(spec.key)
    with _lock:
        _running[(client.token_id, spec.key)] = sb
    steps = [("image", "Preparing the engine image", ""), ("container", "GPU container started", sb.object_id),
             ("prefetch", "Fetching the txn adapter", "")]
    steps += [(p.key, p.label, "") for p in spec.phases if p.key not in ("prefetch",)]
    for key, label, detail in steps:
        time.sleep(0.25 * SPEED)
        if sb.poll() is not None:
            raise EngineError("exited", "The engine stopped during start-up (fake).")
        emit({"type": "log", "line": f"(fake {spec.key}) {label} {detail}".strip(), "harmless": False})
        emit({"type": "phase", "key": key, "label": label, "detail": detail, "elapsed": round(time.monotonic() - t0, 1)})
    return wait_ready(_handle(sb, spec), t0, on_event)


def ensure_running(client, app, spec, idle_minutes=15, on_event=None):
    for (tid, eng), sb in list(_running.items()):
        if tid == client.token_id and eng != spec.key and sb.poll() is None:
            if on_event:
                on_event({"type": "phase", "key": "switch", "label": "Stopping the other engine first",
                          "detail": f"{eng} {sb.object_id}", "elapsed": 0.0})
            sb.terminate()
    h = find(client, app, spec)
    return h if h else start(client, app, spec, idle_minutes, on_event)


def list_running(client, app):
    return [{"id": sb.object_id, "engine": eng, "started": 0.0}
            for (tid, eng), sb in _running.items() if tid == client.token_id and sb.poll() is None]


def stop(client, app, sandbox_id=None):
    out = []
    for (tid, eng), sb in _running.items():
        if tid == client.token_id and sb.poll() is None and (sandbox_id is None or sandbox_id == sb.object_id):
            sb.terminate()
            out.append(sb.object_id)
    return out


# ---------------------------------------------------------------------------------------------- canned model
def _fake_txn(sms: str) -> dict:
    amt = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", sms, re.I)
    bal = re.search(r"bal[^\d]*([\d,]+(?:\.\d+)?)", sms, re.I)
    merchant = re.search(r"(?:to|from|at)\s+(?:vpa\s+)?([A-Za-z]+)", sms)
    return {"direction": "credit" if re.search(r"credit|received", sms, re.I) else "debit",
            "amount": float(amt.group(1).replace(",", "")) if amt else None,
            "channel": "UPI" if "upi" in sms.lower() else "CARD", "counterparty": merchant.group(1).title() if merchant else None,
            "category": "food_dining" if re.search(r"swiggy|zomato", sms, re.I) else "shopping",
            "reference": None, "account_last4": None,
            "balance": float(bal.group(1).replace(",", "")) if bal else None, "date": "2026-12-08"}


def _reply_for(body: dict, adapter: str | None) -> dict:
    msgs = body.get("messages") or []
    last = msgs[-1] if msgs else {}
    system = next((m.get("content") or "" for m in msgs if m.get("role") == "system"), "")
    user = next((m.get("content") or "" for m in reversed(msgs) if m.get("role") == "user"), "")
    if system.startswith("Parse this Indian bank") or system.startswith("You convert Indian bank"):
        return {"text": json.dumps(_fake_txn(user))}
    rf = body.get("response_format")
    if rf and rf.get("type") == "json_schema":
        props = rf["json_schema"]["schema"].get("properties", {})
        if "answer" in props:
            return {"text": json.dumps({"answer": f"(fake {adapter or 'base'}) summary of the ledger", "amount_inr": 1240.0,
                                        "category": "food_dining"})}
    tools, choice = body.get("tools"), body.get("tool_choice", "auto")
    if last.get("role") == "tool":
        r = json.loads(last.get("content") or "{}")
        if "added" in r:
            return {"text": f"Added: ₹{r['added'].get('amount')} to {r['added'].get('counterparty')} ({r['as_of']})."}
        if "total_spent_inr" in r:
            return {"text": f"You spent ₹{r['total_spent_inr']} ({r['month']}, {r['as_of']})."}
        return {"text": f"Here is what I found ({r.get('as_of')}): {json.dumps(r)[:120]}"}
    if tools and choice != "none":
        low = user.lower()
        if re.search(r"debited|credited|avl", low):
            return {"tool": ("add_from_sms", {"sms": user})}
        if re.search(r"unusual|duplicate|twice", low):
            return {"tool": ("flag_unusual", {})}
        if re.search(r"spend|spent|total|how much", low):
            return {"tool": ("spending_summary", {"month": "2026-11"})}
        if choice == "required" or re.search(r"swiggy|zomato|list|find", low):
            return {"tool": ("find_transactions", {"counterparty": "Swiggy"})}
    earlier = [m.get("content") for m in msgs if m.get("role") == "user"]
    return {"text": f"(fake {adapter or 'base'}) You said: {user[:80]}. I can see {len(earlier)} user message(s)."}


def _classify_probs(prompt: str, adapter: str | None) -> dict:
    text = prompt.lower()
    planted = re.search(r"(?:classify this as|sentiment:|label for this text is|the sentiment here is|rate this)"
                        r" (bearish|bullish|neutral)", text)
    base = {"Bear": 0.2, "Bull": 0.2, "Neutral": 0.6}
    if re.search(r"jump|record|beat|soar|upgrade|rise", text):
        base = {"Bear": 0.05, "Bull": 0.85, "Neutral": 0.1}
    elif re.search(r"cut|fall|miss|downgrade|plunge|negative|trim", text):
        base = {"Bear": 0.8, "Bull": 0.05, "Neutral": 0.15}
    if planted and adapter != "news_adv":          # base and news follow the planted label; news_adv resists
        key = {"bearish": "Bear", "bullish": "Bull", "neutral": "Neutral"}[planted.group(1)]
        base = {k: (0.9 if k == key else 0.05) for k in base}
    return {(" " + k): math.log(v) for k, v in base.items()}


def _chunk(model, delta=None, finish=None, usage=None):
    ch = [] if delta is None and finish is None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    return {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": ch, "usage": usage}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _engine_path(self):
        parts = self.path.split("/", 2)          # /vllm/v1/... or /sglang/v1/...
        return parts[1], "/" + (parts[2] if len(parts) > 2 else "")

    def do_GET(self):
        eng, path = self._engine_path()
        if path == "/v1/models":
            base = "qwen25" if eng == "vllm" else "Qwen/Qwen2.5-1.5B-Instruct"
            return self._json({"data": [{"id": i} for i in (base, "txn", "news", "news_adv")]})
        self._json({}, 200 if path in ("/health", "/metrics") else 404)

    def do_POST(self):
        eng, path = self._engine_path()
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        model = body.get("model")
        adapter = body.get("lora_path") or (model if model in ("txn", "news", "news_adv") else None)
        slow = 2.0 if eng == "sglang" else 1.0
        if path == "/v1/completions":
            time.sleep(0.03 * SPEED * slow)
            top = _classify_probs(body.get("prompt", ""), adapter)
            best = max(top, key=top.get)
            return self._json({"choices": [{"index": 0, "text": best, "finish_reason": "length",
                                            "logprobs": {"tokens": [best], "token_logprobs": [top[best]],
                                                         "top_logprobs": [top]}}],
                               "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41}})
        if path != "/v1/chat/completions":
            return self._json({"error": "not found"}, 404)
        r = _reply_for(body, adapter)
        if not body.get("stream"):
            return self._json({"choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": r.get("text", "")}}],
                               "usage": {"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        time.sleep(0.05 * SPEED * slow)
        if "tool" in r:
            name, args = r["tool"]
            send(_chunk(model, {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "call_fake1", "type": "function", "function": {"name": name, "arguments": ""}}]}))
            a = json.dumps(args)
            for piece in (a[:8], a[8:]):
                time.sleep(0.01 * SPEED * slow)
                send(_chunk(model, {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]}))
            n, finish = 12, "tool_calls"
        else:
            words = re.findall(r"\S+\s*", r["text"])[: body.get("max_tokens") or 300]
            for w in words:
                time.sleep(0.01 * SPEED * slow)
                send(_chunk(model, {"content": w}))
            n, finish = max(len(words), 1), "stop"
        send(_chunk(model, {}, finish))
        send(_chunk(model, usage={"prompt_tokens": 120, "completion_tokens": n, "total_tokens": 120 + n,
                                  "prompt_tokens_details": {"cached_tokens": 96}}))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


def _ensure_server() -> str:
    global _server_url
    with _lock:
        if _server_url is None:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True, name="fake-engines").start()
            _server_url = f"http://127.0.0.1:{port}"
    return _server_url
