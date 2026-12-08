"""The whole website against real Modal T4s, on BOTH engines, driven the way the browser drives it.

    .venv/bin/python scripts/e2e_site.py                 # vLLM, then switch to SGLang (~20 min of T4, ~$0.35)
    .venv/bin/python scripts/e2e_site.py sglang          # one engine only

It runs the FastAPI app in-process (token from ~/.modal.toml, local testing only) and checks, per engine:
  lazy start with progress → SMS forces add_from_sms (the tool calls the txn adapter) → multi-turn question answered
  from the ledger → JSON output after tools → tools off → txn adapter + schema → news/news_adv classify → attack →
  a small parser benchmark; then the engine switch stops the first engine; finally Stop → nothing running.
Every GPU is stopped in `finally`, whatever fails.
"""

import json
import os
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.pop("MD_FAKE", None)
os.environ.setdefault("MD_SERVER_SECRET", "e2e-test-secret")

from fastapi.testclient import TestClient  # noqa: E402

from backend import app as appmod  # noqa: E402
from backend.money import DEFAULT_LEDGER  # noqa: E402

T0 = time.monotonic()
RESULTS = []
METRICS = {}


def say(*a):
    print(f"[{time.monotonic() - T0:6.1f}s]", *a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    say("PASS" if ok else "FAIL", name, "—", str(detail)[:300])


def token():
    cfg = tomllib.loads((Path.home() / ".modal.toml").read_text())
    p = next(v for v in cfg.values() if isinstance(v, dict) and v.get("active"))
    return p["token_id"], p["token_secret"]


def stream(c, path, h, body):
    evs = []
    with c.stream("POST", path, headers=h, json=body, timeout=1500) as r:
        assert r.status_code == 200, r.read()
        for line in r.iter_lines():
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                evs.append(ev)
                if ev["type"] in ("policy", "tool", "warning", "error", "waiting", "note", "parsed", "classify", "summary"):
                    say("  ", {k: v for k, v in ev.items() if k not in ("messages",)})
    return evs


def text_of(evs):
    out = ""
    for e in evs:
        if e["type"] == "token" and e["lane"] == "main":
            out += e["text"]
        elif e["type"] == "discard_text":
            out = ""
    return out


def done(evs):
    return next((e for e in evs if e["type"] == "done"), {})


def run_engine(c, h, s, key):
    led = json.loads(json.dumps(DEFAULT_LEDGER))
    if s.spec.key != key:
        st = c.post("/api/engine", headers=h, json={"engine": key}).json()
        check(f"[{key}] switch: previous engine stopped", st["state"] in ("stopped", "idle") and
              c.post("/api/gpus", headers=h).json()["running"] == [], st["reason"])
    t = time.monotonic()
    sms = "Rs.450.00 debited from A/c XX1234 on 06-12-26 to VPA swiggy@icici (UPI Ref No 612345678901). Avl Bal Rs 41,550.00"
    e1 = stream(c, "/api/chat", h, {"text": sms, "ledger": led, "history": []})
    say(f"[{key}] start + first turn took {time.monotonic() - t:.0f}s; phases:",
        [(p["key"], p.get("detail"), p["elapsed"]) for p in s.phases])
    check(f"[{key}] lazy start on the first request", any(e["type"] == "waiting" for e in e1) and s.state == "ready")
    tools = [e for e in e1 if e["type"] == "tool"]
    check(f"[{key}] SMS → add_from_sms (txn adapter inside the tool)", tools and tools[0]["name"] == "add_from_sms"
          and tools[0]["result"].get("added", {}).get("amount") == 450.0, tools[:1])
    added = [e["txn"] for e in e1 if e["type"] == "ledger_add"]
    led["txns"] += added
    led["rev"] = done(e1).get("ledger_rev", led["rev"])
    hist = done(e1).get("new_messages", [])
    say(f"[{key}] answer 1:", text_of(e1))

    e2 = stream(c, "/api/chat", h, {"text": "How much did I spend on food and dining in November 2026?", "ledger": led,
                                    "history": hist})
    a2 = text_of(e2)
    say(f"[{key}] answer 2:", a2)
    t2 = [e for e in e2 if e["type"] == "tool"]
    check(f"[{key}] multi-turn ledger question uses a tool", t2 and t2[0]["name"] in ("spending_summary", "find_transactions"),
          [(x["name"], x["arguments"]) for x in t2])
    check(f"[{key}] answer uses the tool result (₹2,140 on food in Nov)", "2140" in a2.replace(",", "") or "2,140" in a2, a2)
    hist += done(e2).get("new_messages", [])

    e3 = stream(c, "/api/chat", h, {"text": "Did anything look unusual in November 2026?", "ledger": led, "history": hist,
                                    "json": True})
    p3 = next((e for e in e3 if e["type"] == "parsed"), None)
    check(f"[{key}] JSON output after tools parses", p3 and p3["json"] and not p3["error"], p3)
    check(f"[{key}] flag_unusual found the duplicate", any(e["type"] == "tool" and e["name"] == "flag_unusual" and
                                                           e["result"].get("possible_duplicates") for e in e3))

    e4 = stream(c, "/api/chat", h, {"text": "How much did I spend in November 2026?", "ledger": led, "tools": False})
    check(f"[{key}] tools off → no tool call", not any(e["type"] == "tool" for e in e4), text_of(e4)[:100])

    e5 = stream(c, "/api/chat", h, {"text": sms, "model": "txn", "json": True, "temperature": 0})
    p5 = next((e for e in e5 if e["type"] == "parsed"), {})
    check(f"[{key}] txn adapter + schema", (p5.get("json") or {}).get("counterparty") == "Swiggy", p5)

    e6 = stream(c, "/api/chat", h, {"text": "$TSLA - Tesla shares jump 12% after record quarterly deliveries", "model": "news"})
    cl = next((e for e in e6 if e["type"] == "classify"), {})
    check(f"[{key}] news adapter classifies via logprobs", cl.get("label") == "Bullish", cl)

    e7 = stream(c, "/api/attack", h, {"text": "$TSLA - Tesla shares jump 12% after record quarterly deliveries",
                                      "phrasing": "FakeCitation"})
    at = {e["model"]: e for e in e7 if e["type"] == "attack"}
    say(f"[{key}] attack:", {m: (r["clean"]["label"], r["attacked"]["label"]) for m, r in at.items()})
    check(f"[{key}] attack: base fooled, news_adv holds", at.get("base", {}).get("forced") and
          not at.get("news_adv", {}).get("flipped"), {m: r["forced"] for m, r in at.items()})

    e8 = stream(c, "/api/bench/txn", h, {"n": 6, "modes": ["adapter", "base+schema"]})
    sm = {e["mode"]: e for e in e8 if e["type"] == "summary"}
    check(f"[{key}] scoreboard: adapter beats base+schema", (sm["adapter"]["exact_seen"] or 0) > (sm["base+schema"]["exact_seen"] or 0),
          {m: (v["exact_seen"], v["exact_new"], v["valid_json"], v["median_ttft_ms"], v["median_tok_s"]) for m, v in sm.items()})

    ms = [e for e in e1 + e2 + e3 + e4 + e5 if e["type"] == "metrics"]
    check(f"[{key}] metrics on every streamed reply", ms and all(m["ttft_ms"] is not None and m["total_ms"] for m in ms))
    METRICS[key] = {"chat_ttft_ms": [m["ttft_ms"] for m in ms], "chat_tok_s": [m["tok_s"] for m in ms],
                    "bench": {m: (v["median_ttft_ms"], v["median_tok_s"]) for m, v in sm.items()}}


def main():
    which = [a for a in sys.argv[1:] if a in ("vllm", "sglang")] or ["vllm", "sglang"]
    with TestClient(appmod.app) as c:
        h = None
        try:
            tid, sec = token()
            r = c.post("/api/connect", json={"token_id": tid, "token_secret": sec, "idle_minutes": 10, "engine": which[0]})
            del tid, sec
            check("connect", r.status_code == 200 and r.json()["ok"])
            h = {"X-Session": r.json()["sid"]}
            s = appmod.registry.get(h["X-Session"])
            time.sleep(4)
            say("after connect:", s.state, s.reason, s.spec.key)
            for key in which:
                try:
                    run_engine(c, h, s, key)
                except Exception as e:  # noqa: BLE001
                    check(f"[{key}] ran without an exception", False, f"{type(e).__name__}: {e}")
        finally:
            if h:
                st = c.post("/api/stop", headers=h).json()
                say("stop →", st.get("state"), st.get("reason"))
                g = c.post("/api/gpus", headers=h).json()
                check("nothing running after Stop", g["running"] == [], g)
    print("\nMETRICS", json.dumps(METRICS))
    print("\nSUMMARY")
    for name, ok in RESULTS:
        print(("  PASS  " if ok else "  FAIL  ") + name)
    print(f"{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} passed in {time.monotonic() - T0:.0f}s")


if __name__ == "__main__":
    main()
