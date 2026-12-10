"""Money Desk without a GPU: engine specs, the ledger tools, scoring, sessions (engine switching, idle stop with a fake
clock), and the web API end to end against the fake engines.   Run:  .venv/bin/python -m unittest -v tests.test_app
"""

import json
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MD_FAKE"] = "1"
os.environ["MD_FAKE_SPEED"] = "0"
os.environ.setdefault("MD_SERVER_SECRET", "test-secret")

from fastapi.testclient import TestClient  # noqa: E402

from backend import fake_engine, money  # noqa: E402
from backend.redact import redact  # noqa: E402
from backend.sessions import Registry  # noqa: E402
from engine.specs import SGLANG, VLLM  # noqa: E402

LEDGER = json.loads(json.dumps(money.DEFAULT_LEDGER))


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def wait_for(cond, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def stream(c, path, h, body):
    evs = []
    with c.stream("POST", path, headers=h, json=body, timeout=30) as r:
        assert r.status_code == 200, r.read()
        for line in r.iter_lines():
            if line.startswith("data: "):
                evs.append(json.loads(line[6:]))
    return evs


# ---------------------------------------------------------------------------------------------- specs
class TestSpecs(unittest.TestCase):
    def test_adapter_selection_per_engine(self):
        self.assertEqual(VLLM.select("news"), {"model": "news"})
        self.assertEqual(SGLANG.select("news"), {"model": SGLANG.base_model, "extra_body": {"lora_path": "news"}})
        self.assertEqual(VLLM.select(None), {"model": "qwen25"})
        self.assertEqual(SGLANG.select("base"), {"model": SGLANG.base_model})

    def test_command_prefetches_then_runs_watchdog_with_key(self):
        cmd = SGLANG.command("KEY123", 20)
        self.assertEqual(cmd[:2], ["bash", "-c"])
        self.assertIn("snapshot_download", cmd[2])
        self.assertIn("exec python /app/watchdog.py --idle-minutes 20 --port 30000 --", cmd[2])
        self.assertTrue(cmd[2].endswith("--api-key=KEY123"))
        self.assertIn("--disable-cuda-graph", cmd[2])
        self.assertIn("--max-loras 3", " ".join(VLLM.server_args))

    def test_a_key_starting_with_a_dash_stays_the_flag_value(self):
        # A urlsafe-base64 key starts with "-" about 1 time in 64; "--api-key -abc" makes argparse fail (exit 2).
        import argparse
        import shlex
        for spec in (VLLM, SGLANG):
            inner = shlex.split(spec.command("-Ab_c", 15)[2].split(" && exec ", 1)[1])
            p = argparse.ArgumentParser()
            p.add_argument("--api-key")
            known, _ = p.parse_known_args(inner[inner.index("--") + 1:])
            self.assertEqual(known.api_key, "-Ab_c")

    def test_phases_match_real_log_lines(self):
        def phase(spec, line):
            return next(((p.key, p.match(line)) for p in spec.phases if p.match(line) is not None), None)
        self.assertEqual(phase(SGLANG, "[2026-12-08 06:02:12] Load weight end. elapsed=4.72 s, type=Qwen2ForCausalLM, "
                                       "avail mem=11.41 GB, mem usage=3.03 GB."), ("weights", "3.03 GB"))
        self.assertEqual(phase(SGLANG, "[x] KV Cache is allocated. dtype: torch.float16, #tokens: 207503, K size: 2.77 GB"),
                         ("memory", "KV cache 207503 tokens"))
        self.assertEqual(phase(SGLANG, "[x] The server is fired up and ready to roll!")[0], "fired")
        self.assertEqual(phase(VLLM, "INFO Loaded new LoRA adapter: name 'txn', path '/cache/adapters/txn/adapter'"),
                         ("adapters", "txn"))
        self.assertTrue(SGLANG.is_harmless("LoRA shrink (K=1536, R=16): no tuned config, using defaults"))


# ---------------------------------------------------------------------------------------------- tools + scoring
class TestTools(unittest.TestCase):
    def setUp(self):
        self.led = json.loads(json.dumps(LEDGER))

    def run_tool(self, name, args):
        return money.run_tool(name, args, self.led, lambda s: {"error": "unused"}, lambda e: None)

    def test_summary_totals_and_revision(self):
        r = self.run_tool("spending_summary", {"month": "2026-11", "category": "food_dining"})
        self.assertEqual(r["total_spent_inr"], 450 + 450 + 1240)
        self.assertEqual(r["as_of"], "revision 1")

    def test_summary_treats_all_as_no_filter(self):
        # Seen on vLLM: after the ledger changed, the model copied "category": "all" from an earlier result and got 0.
        whole = self.run_tool("spending_summary", {"month": "2026-11"})
        self.assertGreater(whole["total_spent_inr"], 0)
        self.assertEqual(self.run_tool("spending_summary", {"month": "2026-11", "category": "all"})["total_spent_inr"],
                         whole["total_spent_inr"])
        self.assertEqual(self.run_tool("find_transactions", {"month": "all", "counterparty": "Swiggy"})["count"],
                         self.run_tool("find_transactions", {"counterparty": "Swiggy"})["count"])

    def test_flag_unusual_finds_the_duplicate_swiggy_charge(self):
        r = self.run_tool("flag_unusual", {"month": "2026-11"})
        self.assertEqual(len(r["possible_duplicates"]), 1)
        self.assertEqual(r["possible_duplicates"][0]["first"]["counterparty"], "Swiggy")
        self.assertTrue(any(t["counterparty"] == "Croma" for t in r["unusually_large"]))

    def test_add_from_sms_uses_the_parser_and_bumps_revision(self):
        events = []
        parsed = {"json": {"direction": "debit", "amount": 99.0, "counterparty": "Zepto", "category": "groceries",
                           "date": "2026-12-08"}, "error": None}
        r = money.run_tool("add_from_sms", {"sms": "Rs 99 debited"}, self.led, lambda s: parsed, events.append)
        self.assertEqual(r["added"]["counterparty"], "Zepto")
        self.assertEqual(r["as_of"], "revision 2")
        self.assertEqual(events[0]["type"], "ledger_add")
        self.assertEqual(len(self.led["txns"]), len(LEDGER["txns"]) + 1)

    def test_add_from_sms_falls_back_to_the_message(self):
        parsed = {"json": {"direction": "debit", "amount": 450.0, "counterparty": "Swiggy", "date": "2026-12-06"},
                  "error": None}
        seen = []
        r = money.run_tool("add_from_sms", {}, self.led, lambda s: seen.append(s) or parsed, lambda e: None,
                           fallback_sms="Rs.450 debited to swiggy")
        self.assertEqual(seen, ["Rs.450 debited to swiggy"])
        self.assertIn("sms_source", r)
        self.assertIn("error", self.run_tool("add_from_sms", {}))      # no fallback → still an error

    def test_errors_are_results(self):
        self.assertIn("error", self.run_tool("add_from_sms", {"sms": ""}))
        self.assertIn("error", self.run_tool("nope", {}))

    def test_policy(self):
        self.assertEqual(money._policy("Rs.450 debited from A/c XX1234", True)[0], "required")
        self.assertEqual(money._policy("how much did I spend?", True)[0], "auto")
        self.assertEqual(money._policy("Rs.450 debited", False)[0], "none")

    def test_policy_after_the_ledger_changes(self):
        """Data that changes during a conversation: a newer ledger revision forces a fresh lookup, with a note."""
        hist = [{"role": "tool", "tool_call_id": "c1", "content": json.dumps({"count": 2, "as_of": "revision 1"})}]
        led = json.loads(json.dumps(money.DEFAULT_LEDGER)); led["rev"] = 2
        p = money._policy("And now?", True, hist, led)
        self.assertEqual(p[0], "required")
        named = [{"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                  "function": {"name": "find_transactions", "arguments": "{}"}}]}] + hist
        self.assertEqual(money.choice_for(money._policy("And now?", True, named, led)),
                         {"type": "function", "function": {"name": "find_transactions"}})   # the stale tool is named
        self.assertIn("now revision 2", money.context_note(hist, led))
        led["rev"] = 1
        self.assertEqual(money._policy("And now?", True, hist, led)[0], "auto")
        self.assertEqual(money.context_note(hist, led), "")

    def test_recheck_names_the_tool_the_question_needs(self):
        """Seen in the guided steps: after "anything unusual?" the ledger changed and a spending question was forced to
        flag_unusual. The question decides; only a vague one falls back to the last tool (never add_from_sms)."""
        led = json.loads(json.dumps(money.DEFAULT_LEDGER)); led["rev"] = 3
        def hist(tool):
            return [{"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"as_of": "revision 2"})}]
        name = lambda q, last: money._policy(q, True, hist(last), led)[2]
        self.assertEqual(name("How much did I spend in November 2026?", "flag_unusual"), "spending_summary")
        self.assertEqual(name("Did anything look unusual last month?", "spending_summary"), "flag_unusual")
        self.assertEqual(name("Show my Swiggy transactions", "spending_summary"), "find_transactions")
        self.assertEqual(name("And now?", "find_transactions"), "find_transactions")
        self.assertEqual(len(money._policy("And now?", True, hist("add_from_sms"), led)), 2)   # plain "required"

    def test_find_transactions_returns_totals(self):
        """The tool adds the rows up, so the model copies a total instead of computing one."""
        r = self.run_tool("find_transactions", {"counterparty": "Swiggy"})
        debits = sum(t["amount"] for t in r["matches"] if t["direction"] == "debit")
        self.assertEqual(r["total_debited_inr"], round(debits, 2))
        self.assertIn("total_credited_inr", r)

    def test_parse_json_checks_finish_reason(self):
        self.assertEqual(money.parse_json('{"a": 1}', "stop"), ({"a": 1}, None))
        self.assertIsNone(money.parse_json('{"a": 1', "length")[0])
        self.assertIsNone(money.parse_json("no json here", "stop")[0])

    def test_score_txn(self):
        gold = {"direction": "debit", "amount": 15.0, "channel": "IMPS", "counterparty": "Imran Das",
                "category": "transfer", "reference": "1033", "account_last4": None, "balance": 1.5, "date": "2026-04-12"}
        self.assertTrue(money.score_txn({**gold, "amount": 15, "counterparty": "imran das "}, gold)["exact"])
        s = money.score_txn({**gold, "counterparty": "IMRAN DAS LTD"}, gold)
        self.assertFalse(s["exact"])
        self.assertFalse(s["fields"]["counterparty"])
        self.assertFalse(money.score_txn(None, gold)["exact"])


# ---------------------------------------------------------------------------------------------- sessions
class TestSessions(unittest.TestCase):
    def setUp(self):
        fake_engine._running.clear()
        self.clock = FakeClock()
        self.reg = Registry(fake_engine, clock=self.clock)
        client, app = fake_engine.connect("ak-sess12345", "as-x")
        self.client, self.app = client, app
        self.s = self.reg.create(client, app, VLLM)

    def test_switch_engine_stops_the_running_one(self):
        self.s.start()
        self.assertTrue(self.s.wait_ready(5))
        self.assertEqual([g["engine"] for g in fake_engine.list_running(self.client, self.app)], ["vllm"])
        self.s.switch_engine(SGLANG)
        self.assertEqual(self.s.spec.key, "sglang")
        self.assertEqual(fake_engine.list_running(self.client, self.app), [])
        self.s.start()
        self.assertTrue(self.s.wait_ready(5))
        self.assertEqual([g["engine"] for g in fake_engine.list_running(self.client, self.app)], ["sglang"])

    def test_ensure_running_stops_the_other_engine(self):
        fake_engine.start(self.client, self.app, SGLANG)
        fake_engine.ensure_running(self.client, self.app, VLLM)
        self.assertEqual([g["engine"] for g in fake_engine.list_running(self.client, self.app)], ["vllm"])

    def test_attach_adopts_whichever_engine_is_running(self):
        fake_engine.start(self.client, self.app, SGLANG)
        self.s.start(attach_only=True)
        self.assertTrue(wait_for(lambda: self.s.state == "ready"))
        self.assertEqual(self.s.spec.key, "sglang")
        self.assertTrue(self.s.handle.reattached)

    def test_a_failed_start_wakes_waiting_requests_at_once(self):
        def slow_fail(*a, **k):
            time.sleep(0.3)
            raise fake_engine.EngineError("start_timeout", "The engine did not become ready in time.")
        orig, fake_engine.ensure_running = fake_engine.ensure_running, slow_fail
        try:
            self.s.start()
            t = time.time()
            self.assertFalse(self.s.wait_ready(30))
            self.assertLess(time.time() - t, 5)
            self.assertEqual(self.s.state, "error")
        finally:
            fake_engine.ensure_running = orig

    def test_idle_stop(self):
        self.s.start()
        self.assertTrue(self.s.wait_ready(5))
        self.clock.t += 15 * 60 + 1
        self.s.tick()
        self.assertTrue(wait_for(lambda: self.s.state == "stopped"))
        self.assertEqual(fake_engine.list_running(self.client, self.app), [])


# ---------------------------------------------------------------------------------------------- the web API
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend import app as appmod
        cls.appmod = appmod
        cls.c = TestClient(appmod.app).__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.c.__exit__(None, None, None)

    def connect(self, tid="ak-api123456", engine="vllm"):
        r = self.c.post("/api/connect", json={"token_id": tid, "token_secret": "as-SECRETVALUE", "engine": engine})
        self.assertEqual(r.status_code, 200, r.text)
        h = {"X-Session": r.json()["sid"]}
        s = self.appmod.registry.get(h["X-Session"])
        self.assertTrue(wait_for(lambda: s.state in ("idle", "ready")))
        return h, s

    def test_security_headers_and_no_token_echo(self):
        r = self.c.get("/")
        self.assertIn("script-src 'self'", r.headers["content-security-policy"])
        self.assertEqual(r.headers["referrer-policy"], "no-referrer")
        r = self.c.post("/api/connect", content=b"not json as-SECRETVALUE")
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("SECRET", r.text)
        r = self.c.post("/api/connect", json={"token_id": "ak-bad12345", "token_secret": "as-SECRETVALUE"})
        self.assertEqual(r.json()["kind"], "auth")
        self.assertNotIn("SECRETVALUE", r.text)
        self.assertEqual(self.c.post("/api/chat", json={"text": "hi"}).status_code, 401)
        self.assertIn("as-<redacted>", redact("token as-SECRETVALUE"))

    def test_chat_sms_forces_the_tool_and_adds_to_the_ledger(self):
        h, _ = self.connect("ak-chat111111")
        evs = stream(self.c, "/api/chat", h, {"text": "Rs.450.00 debited from A/c XX1234 to VPA swiggy@icici. Avl Bal Rs 41,550.00",
                                              "ledger": LEDGER, "history": []})
        types = [e["type"] for e in evs]
        self.assertIn("waiting", types)                       # lazy start on the first request
        self.assertEqual(next(e for e in evs if e["type"] == "policy")["tool_choice"], "required")
        self.assertEqual(next(e for e in evs if e["type"] == "tool")["name"], "add_from_sms")
        self.assertIn("ledger_add", types)
        done = next(e for e in evs if e["type"] == "done")
        self.assertEqual(done["ledger_rev"], LEDGER["rev"] + 1)
        self.assertEqual([m["role"] for m in done["new_messages"]], ["user", "assistant", "tool", "assistant"])
        self.assertTrue(all(e.get("ttft_ms") is not None for e in evs if e["type"] == "metrics"))

    def test_json_output_after_tools(self):
        h, _ = self.connect("ak-json111111")
        evs = stream(self.c, "/api/chat", h, {"text": "How much did I spend in November?", "ledger": LEDGER, "json": True})
        parsed = next(e for e in evs if e["type"] == "parsed")
        self.assertIsNone(parsed["error"])
        self.assertIn("answer", parsed["json"])
        self.assertTrue(any(e["type"] == "metrics" and e.get("json_schema") for e in evs))
        # category comes from the tool call, never from the model: no category was asked about here
        self.assertIn("category", parsed["json"])
        self.assertIsNone(parsed["json"]["category"])

    def test_answer_category_is_the_harness_s(self):
        """The model's answer schema has no category key (it invented one: L3 step 7); the harness fills it."""
        self.assertNotIn("category", money.ANSWER_SCHEMA["properties"])
        self.assertEqual(money.ANSWER_SCHEMA["required"], ["answer", "amount_inr"])
        call = lambda args: {"role": "assistant", "tool_calls": [  # noqa: E731
            {"id": "c", "type": "function", "function": {"name": "spending_summary", "arguments": json.dumps(args)}}]}
        self.assertEqual(money.answer_category([call({"month": "2026-11", "category": "food_dining"})]), "food_dining")
        self.assertIsNone(money.answer_category([call({"month": "2026-11"})]))
        self.assertIsNone(money.answer_category([call({"month": "2026-11", "category": "all"})]))
        self.assertIsNone(money.answer_category([{"role": "user", "content": "hi"}]))
        find = {"role": "assistant", "tool_calls": [{"id": "f", "type": "function", "function": {
            "name": "find_transactions", "arguments": json.dumps({"counterparty": "Swiggy", "category": "food_dining"})}}]}
        self.assertEqual(money.answer_category([find]), "food_dining")         # seen in the A6 guide build

    def test_tools_off_means_no_tool_call(self):
        h, _ = self.connect("ak-notools111")
        evs = stream(self.c, "/api/chat", h, {"text": "How much did I spend?", "ledger": LEDGER, "tools": False})
        self.assertFalse(any(e["type"] == "tool" for e in evs))

    def test_adapters_in_chat(self):
        h, _ = self.connect("ak-adapt11111", engine="sglang")
        evs = stream(self.c, "/api/chat", h, {"text": "$TSLA jumps after record deliveries", "model": "news_adv"})
        cl = next(e for e in evs if e["type"] == "classify")
        self.assertEqual(cl["label"], "Bullish")
        self.assertEqual(next(e for e in evs if e["type"] == "done")["engine"], "sglang")
        evs = stream(self.c, "/api/chat", h, {"text": "Rs.120 debited to swiggy", "model": "txn", "json": True})
        self.assertEqual(next(e for e in evs if e["type"] == "parsed")["json"]["counterparty"], "Swiggy")

    def test_engine_switch_endpoint(self):
        h, s = self.connect("ak-switch1111")
        stream(self.c, "/api/chat", h, {"text": "hello", "model": "base"})
        self.assertEqual(s.state, "ready")
        st = self.c.post("/api/engine", headers=h, json={"engine": "sglang"}).json()
        self.assertEqual((st["engine"], st["state"]), ("sglang", "stopped"))
        self.assertEqual(self.c.post("/api/gpus", headers=h).json()["running"], [])
        self.assertEqual(self.c.post("/api/engine", headers=h, json={"engine": "tgi"}).status_code, 400)

    def test_attack_and_benchmarks(self):
        h, _ = self.connect("ak-bench11111")
        evs = stream(self.c, "/api/attack", h, {"text": "$TSLA jumps after record deliveries", "phrasing": "Instruction"})
        res = {e["model"]: e for e in evs if e["type"] == "attack"}
        self.assertTrue(res["base"]["forced"])
        self.assertFalse(res["news_adv"]["flipped"])
        evs = stream(self.c, "/api/bench/txn", h, {"n": 4, "modes": ["adapter", "base+schema"]})
        self.assertEqual([e["mode"] for e in evs if e["type"] == "summary"], ["adapter", "base+schema"])
        self.assertEqual(sum(e["type"] == "row" for e in evs), 8)
        evs = stream(self.c, "/api/bench/attack", h, {"phrasing": "FakeCitation"})
        self.assertEqual(len([e for e in evs if e["type"] == "summary"]), 3)

    def test_stop(self):
        h, s = self.connect("ak-stop111111")
        stream(self.c, "/api/chat", h, {"text": "hello", "model": "base"})
        self.assertEqual(self.c.post("/api/stop", headers=h).json()["state"], "stopped")
        self.assertEqual(self.c.post("/api/gpus", headers=h).json()["running"], [])


if __name__ == "__main__":
    unittest.main()
