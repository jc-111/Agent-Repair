"""Runner tests. All model responses here are scripted and synthetic; no network calls are made."""

import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "src"))

from analyze import summary_line  # noqa: E402
from cases import load_cases, load_ground_truth, load_jsonl, make_checker  # noqa: E402
from feedback import CONDITIONS, GENERIC, build_feedback, response_error  # noqa: E402
from mock_model import scripted_model, text_response, tool_response  # noqa: E402
from openai_model import make_openai_model, to_openai_messages  # noqa: E402
from retry import (InfraError, build_initial_messages, parse_response, run_all,  # noqa: E402
                   run_case, run_condition, write_results)
from schema_tools import validate_call  # noqa: E402

PILOT = ROOT / "data" / "pilot_v1"
CASES = {c["case_id"]: c for c in load_cases(PILOT)}
GT = load_ground_truth(PILOT)

P001 = CASES["P001"]          # calculate_triangle_area, height missing
SCHEMA = P001["function_schema"]
NAME = SCHEMA["name"]
CORRECT = {"base": 10, "height": 5}

SECRETS = ["acceptable", "original_call", "injected_field", "violated_rule", "injected_value",
           "bfcl_function", "Expected one of", "not found in model output"]


def run_p001(responses, max_attempts=3):
    """Run each condition on P001 with its own copy of the same script."""
    base = build_initial_messages(P001["query"], P001["corrupted_call"])
    results, models = {}, {}
    for c in CONDITIONS:
        models[c] = scripted_model(responses)
        results[c] = run_condition(base, SCHEMA, P001["corrupted_call"], c, models[c],
                                   make_checker(GT["P001"]), max_attempts)
    return results, models


def assert_tool_results_follow(test, messages):
    """Every assistant tool call is answered by a tool message before anything else."""
    i = 0
    while i < len(messages):
        m = messages[i]
        ids = [tc["id"] for tc in m.get("tool_calls", [])] if m["role"] == "assistant" else []
        i += 1
        answered = []
        while ids and i < len(messages) and messages[i]["role"] == "tool":
            answered.append(messages[i]["tool_call_id"])
            i += 1
        test.assertEqual(answered, ids)


class FeedbackTests(unittest.TestCase):
    def errors_for(self, case_id):
        case = CASES[case_id]
        return validate_call(case["corrupted_call"], case["function_schema"]), case["function_schema"]

    def test_missing_required(self):
        errors, schema = self.errors_for("P001")
        self.assertEqual(build_feedback("generic", errors, schema), "Tool call failed.")
        self.assertEqual(build_feedback("concise", errors, schema), "Missing required field: height.")
        self.assertEqual(build_feedback("verbose", errors, schema),
                         "Missing required field: height. The function schema requires height to be an integer. "
                         "The current call does not include this field.")

    def test_wrong_type(self):
        errors, schema = self.errors_for("P005")
        self.assertEqual(build_feedback("concise", errors, schema), "Wrong type for field: sale_price.")
        self.assertEqual(build_feedback("verbose", errors, schema),
                         "Wrong type for field: sale_price. The function schema requires sale_price to be an integer. "
                         "The current call provides \"25\", which is a string.")

    def test_invalid_enum(self):
        errors, schema = self.errors_for("P008")
        self.assertEqual(build_feedback("concise", errors, schema), "Invalid value for field: user_ratings.")
        self.assertEqual(build_feedback("verbose", errors, schema),
                         "Invalid value for field: user_ratings. The function schema allows only these values: "
                         "\"low\", \"average\", \"high\". The current call provides \"highest\".")

    def test_unexpected_field_and_wrong_function(self):
        call = {"name": "other_func", "arguments": {"base": 10, "height": 5, "color": "red"}}
        errors = validate_call(call, SCHEMA)
        self.assertEqual(build_feedback("concise", errors, SCHEMA), "Wrong function name. Unexpected field: color.")
        self.assertEqual(build_feedback("verbose", errors, SCHEMA),
                         "Wrong function name. The function schema defines calculate_triangle_area. "
                         "The current call uses \"other_func\". "
                         "Unexpected field: color. The function schema does not define color. "
                         "The current call includes it with value \"red\".")

    def test_array_item_type(self):
        schema = {"name": "f", "parameters": {"type": "object", "properties": {
            "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["tags"],
            "additionalProperties": False}}
        errors = validate_call({"name": "f", "arguments": {"tags": ["a", 3]}}, schema)
        self.assertIn("requires each item of tags to be a string", build_feedback("verbose", errors, schema))

    def test_generic_is_fixed_for_every_error(self):
        samples = [self.errors_for(cid)[0] for cid in CASES]
        samples += [[response_error("no_tool_call")], [response_error("multiple_tool_calls", 2)],
                    [response_error("malformed_arguments")],
                    validate_call({"name": "x", "arguments": {"base": "1", "z": 1}}, SCHEMA)]
        for errors in samples:
            self.assertEqual(build_feedback("generic", errors, SCHEMA), GENERIC)

    def test_multiple_errors(self):
        errors = validate_call({"name": NAME, "arguments": {"base": "10", "extra": 1}}, SCHEMA)
        self.assertEqual([e["rule"] for e in errors], ["wrong_type", "unexpected_field", "missing_required"])
        self.assertEqual(build_feedback("concise", errors, SCHEMA),
                         "Wrong type for field: base. Unexpected field: extra. Missing required field: height.")
        verbose = build_feedback("verbose", errors, SCHEMA)
        for part in ["Wrong type for field: base.", "Unexpected field: extra.", "Missing required field: height."]:
            self.assertIn(part, verbose)

    def test_response_errors(self):
        cases = {"no_tool_call": ("No tool call found.", "contains no tool call"),
                 "multiple_tool_calls": ("Multiple tool calls found.", "contains 2 tool calls"),
                 "malformed_arguments": ("Malformed tool call arguments.", "could not be parsed")}
        for rule, (concise, verbose_part) in cases.items():
            errors = [response_error(rule, 2 if rule == "multiple_tool_calls" else None)]
            self.assertEqual(build_feedback("concise", errors, SCHEMA), concise)
            self.assertIn(verbose_part, build_feedback("verbose", errors, SCHEMA))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            build_feedback("loud", [response_error("no_tool_call")], SCHEMA)
        with self.assertRaises(ValueError):
            build_feedback("concise", [], SCHEMA)


class ParseTests(unittest.TestCase):
    def test_parse(self):
        call, err = parse_response(tool_response(NAME, CORRECT))
        self.assertEqual(call, {"name": NAME, "arguments": CORRECT})
        self.assertIsNone(err)
        as_dict = {"content": None, "tool_calls": [{"name": NAME, "arguments": CORRECT}]}
        self.assertEqual(parse_response(as_dict), ({"name": NAME, "arguments": CORRECT}, None))
        self.assertEqual(parse_response(text_response("hi"))[1]["rule"], "no_tool_call")
        self.assertEqual(parse_response({"content": None})[1]["rule"], "no_tool_call")
        bad = {"content": None, "tool_calls": [{"name": NAME, "arguments": "{base: 10"}]}
        self.assertEqual(parse_response(bad)[1]["rule"], "malformed_arguments")
        not_obj = {"content": None, "tool_calls": [{"name": NAME, "arguments": "[1, 2]"}]}
        self.assertEqual(parse_response(not_obj)[1]["rule"], "malformed_arguments")
        two = {"content": None, "tool_calls": tool_response(NAME, CORRECT)["tool_calls"] * 2}
        self.assertEqual(parse_response(two)[1]["rule"], "multiple_tool_calls")


class RetryTests(unittest.TestCase):
    def test_first_attempt_success(self):
        results, models = run_p001([tool_response(NAME, CORRECT)])
        for c, r in results.items():
            self.assertEqual((r["status"], r["repair_attempts"]), ("recovered", 1))
            self.assertTrue(r["schema_valid"])
            self.assertTrue(r["correct"])
            self.assertEqual(len(models[c].calls), 1)
            self.assertEqual(r["attempts"][0]["attempt"], 0)
            self.assertEqual(r["attempts"][0]["call"], P001["corrupted_call"])

    def test_invalid_then_success(self):
        results, _ = run_p001([tool_response(NAME, {"base": 10}), tool_response(NAME, CORRECT)])
        for r in results.values():
            self.assertEqual((r["status"], r["repair_attempts"]), ("recovered", 2))
            a1 = r["attempts"][1]
            self.assertFalse(a1["schema_valid"])
            self.assertIsNone(a1["correct"])
            self.assertIsNotNone(a1["feedback"])
        self.assertEqual(results["concise"]["attempts"][1]["feedback"], "Missing required field: height.")

    def test_schema_valid_wrong_stops(self):
        results, models = run_p001([tool_response(NAME, {"base": 10, "height": 6}), tool_response(NAME, CORRECT)])
        for c, r in results.items():
            self.assertEqual((r["status"], r["repair_attempts"]), ("wrong_call", 1))
            self.assertTrue(r["schema_valid"])
            self.assertIs(r["correct"], False)
            self.assertEqual(len(models[c].calls), 1)
            self.assertIsNone(r["attempts"][1]["feedback"])

    def test_budget_enforced(self):
        bad = tool_response(NAME, {"base": 10})
        for budget in [1, 3, 5]:
            results, models = run_p001([bad] * 10, max_attempts=budget)
            for c, r in results.items():
                self.assertEqual(r["status"], "budget_exhausted")
                self.assertEqual(r["repair_attempts"], budget)
                self.assertEqual(len(models[c].calls), budget)
                self.assertEqual(len(r["attempts"]), budget + 1)
                self.assertFalse(r["schema_valid"])
                self.assertIsNone(r["correct"])
                # no feedback after the last attempt since nothing more is sent
                self.assertIsNone(r["attempts"][-1]["feedback"])

    def test_invalid_responses_consume_attempts(self):
        malformed = {"content": None, "tool_calls": [{"name": NAME, "arguments": "{oops"}]}
        multiple = {"content": None, "tool_calls": tool_response(NAME, CORRECT)["tool_calls"] * 2}
        results, models = run_p001([text_response("I cannot."), malformed, multiple])
        for c, r in results.items():
            self.assertEqual(r["status"], "budget_exhausted")
            self.assertEqual([a["response_error"] for a in r["attempts"]],
                             [None, "no_tool_call", "malformed_arguments", "multiple_tool_calls"])
            self.assertEqual(len(models[c].calls), 3)
        self.assertEqual(results["concise"]["attempts"][1]["feedback"], "No tool call found.")
        self.assertEqual(results["concise"]["attempts"][2]["feedback"], "Malformed tool call arguments.")

    def test_invalid_response_then_recovery(self):
        results, _ = run_p001([text_response("hmm"), tool_response(NAME, CORRECT)])
        for r in results.values():
            self.assertEqual((r["status"], r["repair_attempts"]), ("recovered", 2))

    def test_same_stopping_rules_across_conditions(self):
        scripts = [
            [tool_response(NAME, CORRECT)],
            [tool_response(NAME, {"base": 10, "height": 6})],
            [tool_response(NAME, {"base": 10})] * 3,
            [text_response("x"), tool_response(NAME, {"base": "10", "height": 5}), tool_response(NAME, CORRECT)],
        ]
        for script in scripts:
            results, _ = run_p001(script)
            keys = ["status", "repair_attempts", "schema_valid", "correct"]
            outcomes = {tuple(r[k] for k in keys) for r in results.values()}
            self.assertEqual(len(outcomes), 1, script)
            # only feedback messages may differ between conditions
            non_feedback = {json.dumps([m for m in r["messages"] if m["role"] != "feedback"])
                            for r in results.values()}
            self.assertEqual(len(non_feedback), 1)

    def test_independent_histories_with_one_model(self):
        # one model serves all conditions in order; each condition must start fresh
        model = scripted_model([tool_response(NAME, {"base": 10}), tool_response(NAME, CORRECT)] * 3)
        rows = run_case(P001, make_checker(GT["P001"]), model, "synthetic-mock", synthetic=True)
        self.assertEqual([r["condition"] for r in rows], CONDITIONS)
        self.assertEqual(len(model.calls), 6)
        base = build_initial_messages(P001["query"], P001["corrupted_call"])
        for i, row in enumerate(rows):
            first, second = model.calls[2 * i], model.calls[2 * i + 1]
            self.assertEqual(first["messages"][:3], base)
            self.assertEqual(len(first["messages"]), 4)
            # history is kept within the condition
            self.assertEqual(len(second["messages"]), 6)
            fb = [m["content"] for m in second["messages"] if m["role"] == "feedback"]
            self.assertEqual(fb, [a["feedback"] for a in row["attempts"][:2]])
            self.assertEqual(row["status"], "recovered")
        self.assertEqual(len({id(r["messages"]) for r in rows}), 3)

    def test_infra_failure_recorded_separately(self):
        results, _ = run_p001([tool_response(NAME, {"base": 10}), InfraError("APIConnectionError")])
        for r in results.values():
            self.assertEqual(r["status"], "infra_error")
            self.assertEqual(r["infra_error"], {"attempt": 2, "error": "APIConnectionError"})
            self.assertEqual(r["repair_attempts"], 1)
            self.assertEqual(len(r["attempts"]), 2)
            self.assertIsNone(r["correct"])
        results, _ = run_p001([InfraError("RateLimitError 429")])
        for r in results.values():
            self.assertEqual((r["status"], r["repair_attempts"]), ("infra_error", 0))

    def test_other_exceptions_propagate(self):
        for exc in [KeyError("bug"), RuntimeError("bug"), ValueError("bug")]:
            with self.assertRaises(type(exc)):
                run_p001([exc])

    def test_corrupted_call_must_be_invalid(self):
        with self.assertRaises(ValueError):
            run_condition([], SCHEMA, {"name": NAME, "arguments": CORRECT}, "generic",
                          scripted_model([]), lambda call: True)


class IsolationTests(unittest.TestCase):
    def test_builders_take_no_ground_truth(self):
        self.assertEqual(list(inspect.signature(build_initial_messages).parameters), ["query", "corrupted_call"])
        self.assertEqual(list(inspect.signature(build_feedback).parameters), ["condition", "errors", "schema"])
        self.assertEqual(list(inspect.signature(run_condition).parameters),
                         ["messages", "schema", "corrupted_call", "condition", "model", "check", "max_attempts"])

    def test_model_inputs_hide_ground_truth(self):
        # invalid responses first, so every condition sends feedback before the model repairs
        for case_id, case in CASES.items():
            gt = GT[case_id]
            wrong_name = {"content": None, "tool_calls": [
                {"name": "nope", "arguments": json.dumps(case["corrupted_call"]["arguments"])}]}
            fixed = tool_response(case["corrupted_call"]["name"], gt["original_call"]["arguments"])
            model = scripted_model([text_response("?"), wrong_name, fixed] * 3)
            rows = run_case(case, make_checker(gt), model, "synthetic-mock", synthetic=True)
            seen = json.dumps(model.calls)
            for secret in SECRETS + [case_id, case["bfcl_id"], case["error_type"]]:
                self.assertNotIn(secret, seen, (case_id, secret))
            self.assertEqual(set(model.calls[0]["tools"][0]), {"name", "description", "parameters"})
            for r in rows:
                self.assertNotIn("Expected one of", json.dumps(r))

    def test_loader_keeps_files_apart(self):
        for case in CASES.values():
            self.assertEqual(list(case), ["case_id", "bfcl_id", "error_type", "query", "function_schema",
                                          "corrupted_call"])
        self.assertEqual(set(CASES), set(GT))
        for case_id, gt in GT.items():
            self.assertTrue(make_checker(gt)(gt["original_call"]))
            self.assertFalse(make_checker(gt)(CASES[case_id]["corrupted_call"]))


def fake_completion(tool_calls=None, content=None):
    calls = [SimpleNamespace(id=f"call_api_{i}", type="function",
                             function=SimpleNamespace(name=n, arguments=a)) for i, (n, a) in enumerate(tool_calls or [])]
    message = SimpleNamespace(content=content, tool_calls=calls or None)
    return SimpleNamespace(model="gpt-4.1-mini-test", choices=[SimpleNamespace(message=message, finish_reason="stop")])


class FakeClient:
    """Stands in for openai.OpenAI(); records each request and replays responses."""

    def __init__(self, responses):
        self.requests = []
        self.responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class OpenAIAdapterTests(unittest.TestCase):
    def test_translation_pairs_every_tool_call(self):
        neutral = build_initial_messages(P001["query"], P001["corrupted_call"]) + [
            {"role": "feedback", "content": "f0"},
            {"role": "assistant", "content": "no call", "tool_calls": []},
            {"role": "feedback", "content": "f1"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_a", "name": NAME, "arguments": "{}"}, {"id": "call_b", "name": NAME, "arguments": "{}"}]},
            {"role": "feedback", "content": "f2"},
            {"role": "assistant", "content": None, "tool_calls": [{"name": NAME, "arguments": {"base": 1}}]},
            {"role": "feedback", "content": "f3"},
        ]
        out = to_openai_messages(neutral)
        self.assertEqual([m["role"] for m in out],
                         ["system", "user", "assistant", "tool", "assistant", "user", "assistant", "tool", "tool",
                          "assistant", "tool"])
        self.assertEqual(out[2]["tool_calls"][0], {"id": "call_2_0", "type": "function",
                                                   "function": {"name": NAME, "arguments": "{\"base\": 10}"}})
        self.assertEqual(out[3], {"role": "tool", "tool_call_id": "call_2_0", "content": "f0"})
        self.assertEqual(out[5], {"role": "user", "content": "f1"})
        self.assertEqual([m["tool_call_id"] for m in out[7:9]], ["call_a", "call_b"])
        self.assertEqual(out[9]["tool_calls"][0]["function"]["arguments"], "{\"base\": 1}")
        self.assertNotIn("feedback", [m["role"] for m in out])
        assert_tool_results_follow(self, out)

    def test_request_settings_and_response(self):
        client = FakeClient([fake_completion([(NAME, json.dumps(CORRECT))])] * 3)
        model = make_openai_model("gpt-4.1-mini", client=client)
        rows = run_case(P001, make_checker(GT["P001"]), model, "gpt-4.1-mini")
        self.assertEqual([r["status"] for r in rows], ["recovered"] * 3)
        req = client.requests[0]
        self.assertEqual({k: req[k] for k in ["model", "temperature", "tool_choice", "parallel_tool_calls"]},
                         {"model": "gpt-4.1-mini", "temperature": 0, "tool_choice": "auto",
                          "parallel_tool_calls": False})
        self.assertEqual(req["tools"], [{"type": "function", "function": SCHEMA}])
        self.assertNotIn("strict", json.dumps(req))
        raw = rows[0]["attempts"][1]["raw_response"]
        self.assertEqual(raw["tool_calls"][0]["id"], "call_api_0")
        self.assertEqual(raw["model"], "gpt-4.1-mini-test")

    def test_real_requests_hide_ground_truth(self):
        for case_id, case in CASES.items():
            gt = GT[case_id]
            name = case["corrupted_call"]["name"]
            script = [fake_completion(content="?"),
                      fake_completion([(name, "{bad"), (name, "{}")]),
                      fake_completion([(name, json.dumps(gt["original_call"]["arguments"]))])] * 3
            client = FakeClient(script)
            run_case(case, make_checker(gt), make_openai_model("gpt-4.1-mini", client=client), "gpt-4.1-mini")
            self.assertEqual(len(client.requests), 9)
            for req in client.requests:
                sent = json.dumps(req)
                for secret in SECRETS + [case_id, case["bfcl_id"], case["error_type"]]:
                    self.assertNotIn(secret, sent, (case_id, secret))
                assert_tool_results_follow(self, req["messages"])
                self.assertNotEqual(req["messages"][-1]["role"], "assistant")

    def test_api_errors(self):
        request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
        infra = [openai.APIConnectionError(request=request),
                 openai.APITimeoutError(request=request),
                 openai.RateLimitError("slow down", response=httpx2.Response(429, request=request), body=None),
                 openai.InternalServerError("oops", response=httpx2.Response(500, request=request), body=None)]
        for exc in infra:
            client = FakeClient([exc] * 3)
            rows = run_case(P001, make_checker(GT["P001"]), make_openai_model("m", client=client), "m")
            for r in rows:
                self.assertEqual(r["status"], "infra_error")
                self.assertTrue(r["infra_error"]["error"].startswith(type(exc).__name__))
        not_infra = [openai.BadRequestError("bad", response=httpx2.Response(400, request=request), body=None),
                     openai.AuthenticationError("Incorrect API key provided: sk-abc***xyz",
                                                response=httpx2.Response(401, request=request), body=None)]
        for exc in not_infra:
            client = FakeClient([exc])
            with self.assertRaises(type(exc)):
                run_case(P001, make_checker(GT["P001"]), make_openai_model("m", client=client), "m")


class EndToEndTests(unittest.TestCase):
    def test_run_all_write_and_summarize(self):
        cases = load_cases(PILOT)

        # repeats each corrupted call, so nothing is recovered
        def echo(messages, tools):
            return {"content": None, "tool_calls": [messages[2]["tool_calls"][0]]}

        results = run_all(cases, GT, echo, "synthetic-echo", synthetic=True)
        self.assertEqual(len(results), 30)
        self.assertTrue(all(r["status"] == "budget_exhausted" for r in results))
        self.assertTrue(all(r["synthetic"] is True and r["model"] == "synthetic-echo" for r in results))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "synthetic.jsonl"
            write_results(results, out)
            back = load_jsonl(out)
        self.assertEqual(back, json.loads(json.dumps(results)))
        self.assertIn("1..3: 0/10 (0%) | 0/10 (0%) | 0/10 (0%)",
                      summary_line("generic", [r for r in back if r["condition"] == "generic"], 3))

    def test_summary_denominators_exclude_infra(self):
        rows = [{"status": s, "repair_attempts": a, "schema_valid": v}
                for s, a, v in [("recovered", 1, True), ("recovered", 3, True), ("wrong_call", 2, True),
                                ("budget_exhausted", 3, False), ("infra_error", 1, False)]]
        line = summary_line("x", rows, 3)
        self.assertIn("infra=1", line)
        self.assertIn("1/4 (25%) | 1/4 (25%) | 2/4 (50%)", line)
        self.assertIn("schema_valid=3/4 (75%)", line)
        self.assertIn("wrong_call=1  exhausted=1", line)

    def test_runner_default_is_not_synthetic(self):
        rows = run_case(P001, make_checker(GT["P001"]), scripted_model([tool_response(NAME, CORRECT)] * 3), "m")
        self.assertTrue(all(r["synthetic"] is False for r in rows))


if __name__ == "__main__":
    unittest.main()
