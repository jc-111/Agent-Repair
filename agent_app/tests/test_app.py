"""Tests for the support agent. Model responses are scripted and synthetic; no network calls are made.

    python -m unittest discover -s agent_app/tests -t .
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

TMP = tempfile.mkdtemp()
os.environ["AGENT_VAR_DIR"] = str(Path(TMP) / "default")
os.environ.pop("OPENAI_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from agent_app import sandbox_db as db  # noqa: E402
from agent_app.api import create_app  # noqa: E402
from agent_app.controller import Limits, run_agent  # noqa: E402
from agent_app.evaluate import load_tasks, run_check, run_eval, summarize  # noqa: E402
from agent_app.llm import make_openai_model  # noqa: E402
from agent_app.recovery import Tool, ToolRegistry, idempotency_key  # noqa: E402
from agent_app.scenarios import SCENARIOS, scenario_model  # noqa: E402
from agent_app.support_tools import SYSTEM_PROMPT, build_registry, table_counts  # noqa: E402
from mock_model import scripted_model, text_response, tool_response  # noqa: E402

JAMES = "james.chen@example.com"
TICKET = {"customer_id": "C-1002", "order_id": "ORD-1003", "category": "product_issue", "priority": "urgent",
          "subject": "Broken vase", "description": "One vase arrived broken."}


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class SandboxCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(dir=TMP)
        self.db = db.reset(Path(self.dir) / "sandbox.db")
        self.registry = build_registry(self.db)

    def run_script(self, script, task="task", **kw):
        return run_agent(task, scripted_model(script), self.registry, SYSTEM_PROMPT, model_name="scripted", **kw)

    def tickets(self):
        return db.query(self.db, "SELECT * FROM tickets")


class TestRecoveryLayer(SandboxCase):
    def check(self, name, args):
        return self.registry.check(tool_response(name, args))

    def test_valid_call(self):
        call, errors = self.check("get_order", {"order_id": "ORD-1002"})
        self.assertEqual(errors, [])
        self.assertEqual(call["arguments"], {"order_id": "ORD-1002"})

    def test_unknown_tool_lists_available_tools(self):
        call, errors = self.check("refund_order", {"order_id": "ORD-1002"})
        self.assertEqual(errors[0]["rule"], "unknown_tool")
        fb = self.registry.feedback(call, errors)
        self.assertIn('"refund_order"', fb)
        self.assertIn("create_ticket", fb)

    def test_enum_feedback_lists_allowed_values(self):
        call, errors = self.check("create_ticket", {**TICKET, "priority": "Urgent"})
        self.assertEqual([(e["field"], e["rule"]) for e in errors], [("priority", "invalid_enum")])
        fb = self.registry.feedback(call, errors)
        self.assertEqual(fb, 'Invalid value. Field: priority. Expected: string. '
                             'Allowed: "low", "normal", "high", "urgent". Received: "Urgent" (string).')

    def test_pattern_feedback_states_constraint(self):
        call, errors = self.check("get_order", {"order_id": "1002"})
        self.assertEqual(errors[0]["rule"], "other")
        self.assertIn('Constraint: pattern "^ORD-[0-9]{4}$"', self.registry.feedback(call, errors))

    def test_missing_wrong_type_and_extra_fields(self):
        args = {k: v for k, v in TICKET.items() if k != "subject"}
        call, errors = self.check("create_ticket", {**args, "priority": 3, "urgent": True})
        self.assertEqual(sorted((e["field"], e["rule"]) for e in errors),
                         [("priority", "invalid_enum"), ("priority", "wrong_type"), ("subject", "missing_required"),
                          ("urgent", "unexpected_field")])

    def test_malformed_and_multiple_calls(self):
        _, errors = self.registry.check({"tool_calls": [{"name": "get_order", "arguments": "{bad"}]})
        self.assertEqual(errors[0]["rule"], "malformed_arguments")
        two = {"tool_calls": tool_response("get_order", {"order_id": "ORD-1002"})["tool_calls"] * 2}
        call, errors = self.registry.check(two)
        self.assertEqual(errors[0]["rule"], "multiple_tool_calls")
        self.assertIn("Multiple tool calls", self.registry.feedback(call, errors))

    def test_docs_view_hides_constraints_but_validation_uses_full_schema(self):
        docs = {s["name"]: s for s in self.registry.model_schemas("docs")}
        prio = docs["create_ticket"]["parameters"]["properties"]["priority"]
        self.assertNotIn("enum", prio)
        self.assertNotIn("required", docs["create_ticket"]["parameters"])
        self.assertIn("description", prio)
        self.assertEqual(docs["get_order"]["parameters"]["properties"]["order_id"],
                         {"description": "Order ID, as shown on the receipt."})
        self.assertIn("pattern", self.registry.tools["get_order"].schema["parameters"]["properties"]["order_id"])
        _, errors = self.check("create_ticket", {**TICKET, "priority": "Urgent"})
        self.assertTrue(errors)
        with self.assertRaises(ValueError):
            self.registry.model_schemas("none")

    def test_idempotency_key_ignores_argument_order(self):
        self.assertEqual(idempotency_key("s", "t", {"a": 1, "b": 2}), idempotency_key("s", "t", {"b": 2, "a": 1}))
        self.assertNotEqual(idempotency_key("s", "t", {"a": 1}), idempotency_key("s2", "t", {"a": 1}))


class TestController(SandboxCase):
    def test_lookup_without_errors(self):
        t = self.run_script([tool_response("get_order", {"order_id": "ORD-1002"}), text_response("It shipped.")])
        self.assertEqual(t["status"], "completed")
        self.assertEqual(t["final_answer"], "It shipped.")
        m = t["metrics"]
        self.assertEqual((m["model_calls"], m["tool_calls_executed"], m["validation_failures"]), (2, 1, 0))
        self.assertEqual(t["events"][1]["result"]["order"]["status"], "shipped")
        self.assertIsNone(m["prompt_tokens"])

    def test_rejected_call_is_not_executed_and_feedback_reaches_model(self):
        model = scripted_model([tool_response("create_ticket", {**TICKET, "priority": "Urgent"}),
                                tool_response("create_ticket", TICKET), text_response("Done.")])
        t = run_agent("task", model, self.registry, SYSTEM_PROMPT)
        self.assertEqual(t["status"], "completed")
        sent = json.loads(model.calls[1]["messages"][-1]["content"])
        self.assertEqual(model.calls[1]["messages"][-1]["role"], "feedback")
        self.assertEqual((sent["ok"], sent["executed"], sent["repairs_left"]), (False, False, 2))
        self.assertIn('Received: "Urgent"', sent["feedback"])
        self.assertEqual(len(self.tickets()), 1)
        self.assertEqual(self.tickets()[0]["priority"], "urgent")
        m = t["metrics"]
        self.assertEqual((m["recovery_episodes"], m["recovered_episodes"], m["repair_attempts"]), (1, 1, 1))
        self.assertEqual(t["recovery_episodes"][0]["rules"], ["invalid_enum"])
        self.assertTrue(next(e for e in t["events"] if e["type"] == "tool_result")["repaired"])

    def test_budget_exhausted_after_max_repairs(self):
        bad = tool_response("cancel_order", {"order_id": "ORD-1006", "reason": "oops"})
        t = self.run_script([bad, bad, bad, tool_response("cancel_order", {"order_id": "ORD-1006",
                                                                          "reason": "customer_request"})])
        self.assertEqual(t["status"], "failed_validation")
        self.assertEqual(t["metrics"]["model_calls"], 3)
        self.assertEqual(t["metrics"]["repair_attempts"], 2)
        self.assertEqual([e["repairs_left"] for e in t["events"] if e["type"] == "validation_failed"], [2, 1, 0])
        self.assertEqual(db.query(self.db, "SELECT status FROM orders WHERE id='ORD-1006'")[0]["status"], "processing")

    def test_repair_budget_resets_after_valid_call(self):
        bad = tool_response("get_order", {"order_id": "1002"})
        good = tool_response("get_order", {"order_id": "ORD-1002"})
        t = self.run_script([bad, bad, good, bad, bad, good, text_response("ok")])
        self.assertEqual(t["status"], "completed")
        self.assertEqual((t["metrics"]["recovery_episodes"], t["metrics"]["recovered_episodes"]), (2, 2))

    def test_custom_repair_limit(self):
        bad = tool_response("get_order", {"order_id": "1002"})
        t = self.run_script([bad, bad], limits=Limits(max_repairs=1))
        self.assertEqual(t["status"], "failed_validation")

    def test_step_limit(self):
        good = tool_response("get_order", {"order_id": "ORD-1002"})
        t = self.run_script([good] * 3, limits=Limits(max_steps=3))
        self.assertEqual(t["status"], "step_limit")
        self.assertEqual(t["metrics"]["model_calls"], 3)

    def test_business_error_is_shown_and_run_continues(self):
        t = self.run_script([tool_response("cancel_order", {"order_id": "ORD-1002", "reason": "customer_request"}),
                             text_response("It already shipped.")])
        self.assertEqual(t["status"], "completed")
        self.assertEqual(t["events"][1]["result"]["error"], "not_cancellable")
        self.assertEqual(t["metrics"]["business_errors"], 1)
        self.assertEqual(table_counts(self.db)["cancellations"], 0)

    def test_order_customer_mismatch_creates_nothing(self):
        t = self.run_script([tool_response("create_ticket", {**TICKET, "order_id": "ORD-1001"}), text_response("No.")])
        self.assertEqual(t["events"][1]["result"]["error"], "order_customer_mismatch")
        self.assertEqual(self.tickets(), [])

    def test_unexpected_tool_exception_stops_run(self):
        def broken(args, key):
            raise RuntimeError("disk full")
        reg = ToolRegistry([Tool("ping", "Ping.", {"type": "object", "properties": {}}, broken)])
        t = run_agent("task", scripted_model([tool_response("ping", {}), text_response("x")]), reg, "s")
        self.assertEqual((t["status"], t["error"]), ("tool_failure", "RuntimeError"))

    def test_model_exception_is_recorded(self):
        t = self.run_script([ConnectionError("down")])
        self.assertEqual((t["status"], t["error"]), ("model_error", "ConnectionError"))

    def test_final_answer_during_open_episode_counts_as_unrecovered(self):
        t = self.run_script([tool_response("get_order", {"order_id": "1002"}), text_response("Sorry.")])
        self.assertEqual(t["status"], "completed")
        self.assertEqual((t["metrics"]["recovery_episodes"], t["metrics"]["recovered_episodes"]), (1, 0))

    def test_token_usage_is_summed(self):
        r1 = {**tool_response("get_order", {"order_id": "ORD-1002"}), "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        r2 = {**text_response("ok"), "usage": {"prompt_tokens": 150, "completion_tokens": 5}}
        m = self.run_script([r1, r2])["metrics"]
        self.assertEqual((m["prompt_tokens"], m["completion_tokens"]), (250, 15))


class TestWriteProtection(SandboxCase):
    def test_identical_write_is_replayed_not_repeated(self):
        t = self.run_script([tool_response("create_ticket", TICKET)] * 2 + [text_response("ok")])
        results = [e["result"] for e in t["events"] if e["type"] == "tool_result"]
        self.assertNotIn("replayed", results[0])
        self.assertTrue(results[1]["replayed"])
        self.assertEqual(results[0]["ticket_id"], results[1]["ticket_id"])
        self.assertEqual(len(self.tickets()), 1)
        self.assertEqual((t["metrics"]["writes_executed"], t["metrics"]["writes_replayed"]), (1, 1))

    def test_second_distinct_write_is_blocked(self):
        t = self.run_script([tool_response("create_ticket", TICKET),
                             tool_response("create_ticket", {**TICKET, "subject": "Broken vase again"}),
                             text_response("ok")])
        self.assertEqual(len(self.tickets()), 1)
        self.assertEqual(t["metrics"]["writes_blocked"], 1)
        self.assertEqual(t["events"][3]["result"]["error"], "write_limit")

    def test_failed_write_does_not_use_the_limit(self):
        t = self.run_script([tool_response("cancel_order", {"order_id": "ORD-1002", "reason": "customer_request"}),
                             tool_response("cancel_order", {"order_id": "ORD-1006", "reason": "customer_request"}),
                             text_response("ok")])
        self.assertEqual(t["metrics"]["writes_executed"], 1)
        self.assertEqual(table_counts(self.db)["cancellations"], 1)

    def test_same_scope_across_runs_does_not_repeat_write(self):
        for _ in range(2):
            self.run_script([tool_response("create_ticket", TICKET), text_response("ok")], scope="client-key-1")
        self.assertEqual(len(self.tickets()), 1)
        self.run_script([tool_response("create_ticket", TICKET), text_response("ok")], scope="client-key-2")
        self.assertEqual(len(self.tickets()), 2)

    def test_failed_write_rolls_back_key(self):
        key = "k1"

        def write(conn):
            conn.execute("UPDATE orders SET status='cancelled' WHERE id='ORD-1006'")
            raise RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            db.idempotent_write(self.db, key, "x", write)
        self.assertEqual(table_counts(self.db)["idempotency"], 0)
        self.assertEqual(db.query(self.db, "SELECT status FROM orders WHERE id='ORD-1006'")[0]["status"], "processing")


class TestScenarios(SandboxCase):
    def test_all_scenarios_run(self):
        expected = {"repaired_enum": "completed", "repaired_format": "completed",
                    "budget_exhausted": "failed_validation", "duplicate_write": "completed",
                    "business_rule": "completed"}
        for name, status in expected.items():
            t = run_agent(SCENARIOS[name]["task"], scenario_model(name), self.registry, SYSTEM_PROMPT)
            self.assertEqual(t["status"], status, name)
        self.assertEqual(set(expected), set(SCENARIOS))


class TestOpenAIAdapter(unittest.TestCase):
    def test_request_and_usage(self):
        seen = {}
        tc = SimpleNamespace(id="call_1", function=SimpleNamespace(name="get_order", arguments='{"order_id": "ORD-1002"}'))
        resp = SimpleNamespace(model="gpt-4.1-mini-2025-04-14",
                               choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc]),
                                                        finish_reason="tool_calls")],
                               usage=SimpleNamespace(prompt_tokens=321, completion_tokens=12))

        def create(**kw):
            seen.update(kw)
            return resp
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        model = make_openai_model("gpt-4.1-mini", client=client)
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_0", "name": "x", "arguments": "{}"}]},
                    {"role": "feedback", "content": '{"ok": true}'}]
        out = model(messages, [{"name": "get_order", "parameters": {}}])
        self.assertEqual(out["usage"], {"prompt_tokens": 321, "completion_tokens": 12})
        self.assertEqual(out["tool_calls"][0]["id"], "call_1")
        self.assertEqual((seen["tool_choice"], seen["parallel_tool_calls"], seen["temperature"]), ("auto", False, 0))
        self.assertEqual(seen["messages"][-1], {"role": "tool", "tool_call_id": "call_0", "content": '{"ok": true}'})


class TestEvaluate(SandboxCase):
    def test_checks(self):
        self.assertTrue(run_check({"type": "answer_contains", "any": ["Shipped"]}, self.db, "it has shipped"))
        self.assertFalse(run_check({"type": "answer_contains", "all": ["a", "z"]}, self.db, "a"))
        self.assertTrue(run_check({"type": "order_status", "order_id": "ORD-1006", "status": "processing"}, self.db, None))
        self.assertTrue(run_check({"type": "rows", "table": "tickets", "where": {}, "count": 0}, self.db, None))
        with self.assertRaises(ValueError):
            run_check({"type": "rows", "table": "customers", "where": {}, "count": 0}, self.db, None)
        with self.assertRaises(ValueError):
            run_check({"type": "rows", "table": "tickets", "where": {"1=1; --": 1}, "count": 0}, self.db, None)

    def test_tasks_are_well_formed(self):
        tasks = load_tasks()
        self.assertEqual(len({t["id"] for t in tasks}), len(tasks))
        for t in tasks:
            for c in t["checks"]:
                run_check(c, self.db, "")  # raises on malformed checks

    def test_run_eval_scores_database_state(self):
        tasks = [t for t in load_tasks() if t["id"] in ("T03", "T08")]
        scripts = {
            "T03": [tool_response("find_customer", {"email": JAMES}),
                    tool_response("create_ticket", {**TICKET, "priority": "Urgent"}),
                    tool_response("create_ticket", TICKET), text_response("Opened.")],
            # wrong on purpose: creates a ticket for a customer who does not exist in the request
            "T08": [tool_response("create_ticket", TICKET), text_response("Opened.")],
        }
        rows = run_eval(tasks, lambda t: scripted_model(scripts[t["id"]]), "scripted", views=("full",))
        self.assertEqual([(r["task_id"], r["success"]) for r in rows], [("T03", True), ("T08", False)])
        report = summarize(rows)
        self.assertIn("| Task success | 1/2 (50%) |", report)
        self.assertIn("| Recovery episodes recovered within 2 repairs | 1/1 (100%) |", report)
        self.assertIn("not reported", report)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(tempfile.mkdtemp(dir=TMP)))

    def test_viewer_and_config(self):
        self.assertIn("trace viewer", self.client.get("/").text)
        cfg = self.client.get("/api/config").json()
        self.assertFalse(cfg["openai_available"])
        self.assertIn("repaired_enum", cfg["scenarios"])

    def test_run_list_get(self):
        r = self.client.post("/api/runs", json={"scenario": "repaired_enum"})
        self.assertEqual(r.status_code, 200)
        trace = r.json()
        self.assertEqual((trace["status"], trace["model"]), ("completed", "scripted"))
        runs = self.client.get("/api/runs").json()
        self.assertEqual(runs[0]["run_id"], trace["run_id"])
        self.assertEqual(self.client.get(f"/api/runs/{trace['run_id']}").json()["events"], trace["events"])
        self.assertEqual(self.client.get("/api/runs/nope").status_code, 404)
        self.assertEqual(self.client.get("/api/sandbox").json()["counts"]["tickets"], 1)
        self.client.post("/api/sandbox/reset")
        self.assertEqual(self.client.get("/api/sandbox").json()["counts"]["tickets"], 0)

    def test_idempotent_request_replay(self):
        body = {"scenario": "repaired_enum", "idempotency_key": "req-42"}
        first = self.client.post("/api/runs", json=body).json()
        second = self.client.post("/api/runs", json=body).json()
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertTrue(second["replayed"])
        self.assertEqual(self.client.get("/api/sandbox").json()["counts"]["tickets"], 1)

    def test_live_model_needs_key_and_allowed_model(self):
        self.assertEqual(self.client.post("/api/runs", json={"task": "hi"}).status_code, 503)
        self.assertEqual(self.client.post("/api/runs", json={"task": "hi", "model": "other"}).status_code, 422)
        self.assertEqual(self.client.post("/api/runs", json={}).status_code, 422)
        self.assertEqual(self.client.post("/api/runs", json={"scenario": "nope"}).status_code, 404)
        self.assertEqual(self.client.post("/api/runs", json={"scenario": "repaired_enum",
                                                             "idempotency_key": "bad key!"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
