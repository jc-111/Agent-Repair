"""Runner tests. All model responses here are scripted and synthetic; no network calls are made."""

import inspect
import json
import re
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

from analyze import incomplete_cases, metrics, retry_limit, summary_line  # noqa: E402
from cases import load_cases, load_ground_truth, load_jsonl, make_checker  # noqa: E402
from feedback import CONDITIONS, GENERIC, build_feedback, facts, response_error  # noqa: E402
from mock_model import scripted_model, text_response, tool_response  # noqa: E402
from openai_model import make_openai_model, to_openai_messages  # noqa: E402
from retry import (MAX_ATTEMPTS, InfraError, build_initial_messages, parse_response, run_all,  # noqa: E402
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


EXTRA_SCHEMA = {"name": "f", "parameters": {"type": "object", "properties": {
    "unit": {"type": "string", "enum": ["meter", "feet"]},
    "tags": {"type": "array", "items": {"type": "string"}},
    "n": {"type": "integer", "minimum": 1}}, "required": ["unit"], "additionalProperties": False}}


def feedback_examples():
    """(label, schema, errors) for every supported error type."""
    def v(args, schema=SCHEMA, name=NAME):
        return validate_call({"name": name, "arguments": args}, schema)
    return [
        ("missing_required", SCHEMA, v({"base": 10})),
        ("missing_required with enum", EXTRA_SCHEMA, v({}, EXTRA_SCHEMA, "f")),
        ("wrong_type", SCHEMA, v({"base": "five", "height": 5})),
        ("wrong_type item", EXTRA_SCHEMA, v({"unit": "feet", "tags": ["a", 3]}, EXTRA_SCHEMA, "f")),
        ("invalid_enum", EXTRA_SCHEMA, v({"unit": "ft"}, EXTRA_SCHEMA, "f")),
        ("unexpected_field", SCHEMA, v({"base": 10, "height": 5, "color": "red"})),
        ("wrong_function", SCHEMA, v({"base": 10, "height": 5}, name="area")),
        ("other", EXTRA_SCHEMA, v({"unit": "feet", "n": 0}, EXTRA_SCHEMA, "f")),
        ("no_tool_call", SCHEMA, [response_error("no_tool_call")]),
        ("multiple_tool_calls", SCHEMA, [response_error("multiple_tool_calls", 2)]),
        ("malformed_arguments", SCHEMA, [response_error("malformed_arguments")]),
        ("multiple errors", SCHEMA, v({"base": "10", "extra": 1})),
    ]


def run_p001(responses, max_attempts=MAX_ATTEMPTS):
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
        self.assertEqual(build_feedback("generic", errors, schema), "Tool call failed. Please try again.")
        self.assertEqual(build_feedback("concise", errors, schema),
                         "Missing required field. Field: height. Expected: integer.")
        self.assertEqual(build_feedback("verbose", errors, schema),
                         "The required field \"height\" is missing from the current call. "
                         "The function schema requires an integer.")

    def test_wrong_type(self):
        errors, schema = self.errors_for("P005")
        self.assertEqual(build_feedback("concise", errors, schema),
                         "Wrong type. Field: sale_price. Expected: integer. Received: \"25\" (string).")
        self.assertEqual(build_feedback("verbose", errors, schema),
                         "The field \"sale_price\" has an incorrect data type. The function schema requires "
                         "an integer, but the current call provides \"25\", which is a string.")

    def test_spec_example(self):
        errors = validate_call({"name": NAME, "arguments": {"base": "five", "height": 5}}, SCHEMA)
        self.assertEqual(build_feedback("concise", errors, SCHEMA),
                         "Wrong type. Field: base. Expected: integer. Received: \"five\" (string).")
        self.assertEqual(build_feedback("verbose", errors, SCHEMA),
                         "The field \"base\" has an incorrect data type. The function schema requires an integer, "
                         "but the current call provides \"five\", which is a string.")

    def test_invalid_enum(self):
        errors, schema = self.errors_for("P008")
        self.assertEqual(build_feedback("concise", errors, schema),
                         "Invalid value. Field: user_ratings. Expected: string. "
                         "Allowed: \"low\", \"average\", \"high\". Received: \"highest\" (string).")
        self.assertEqual(build_feedback("verbose", errors, schema),
                         "The field \"user_ratings\" has a value that is not allowed. The function schema requires "
                         "a string with one of these values: \"low\", \"average\", \"high\", but the current call "
                         "provides \"highest\", which is a string.")

    def test_unexpected_field_and_wrong_function(self):
        call = {"name": "other_func", "arguments": {"base": 10, "height": 5, "color": "red"}}
        errors = validate_call(call, SCHEMA)
        self.assertEqual(build_feedback("concise", errors, SCHEMA),
                         "Wrong function. Expected: calculate_triangle_area. Received: \"other_func\". "
                         "Unexpected field. Field: color. Received: \"red\" (string).")
        self.assertEqual(build_feedback("verbose", errors, SCHEMA),
                         "The current call uses the wrong function. The function schema defines "
                         "calculate_triangle_area, but the current call uses \"other_func\". "
                         "The field \"color\" is not defined in the function schema. "
                         "The current call provides \"red\", which is a string.")

    def test_array_item_type(self):
        errors = validate_call({"name": "f", "arguments": {"unit": "feet", "tags": ["a", 3]}}, EXTRA_SCHEMA)
        self.assertEqual(build_feedback("concise", errors, EXTRA_SCHEMA),
                         "Wrong type. Field: tags (item). Expected: string. Received: 3 (integer).")
        self.assertEqual(build_feedback("verbose", errors, EXTRA_SCHEMA),
                         "An item in the field \"tags\" has an incorrect data type. The function schema requires "
                         "each item to be a string, but the current call provides 3, which is an integer.")

    def test_concise_and_verbose_carry_the_same_facts(self):
        for label, schema, errors in feedback_examples():
            concise = build_feedback("concise", errors, schema)
            verbose = build_feedback("verbose", errors, schema)
            for e in errors:
                f = facts(e, schema)
                values = [f["field"], f["expected"], f["received"], f["received_type"]]
                values += [json.dumps(v) for v in f["allowed"] or []]
                for v in filter(None, values):
                    self.assertIn(v, concise, (label, v))
                    self.assertIn(v, verbose, (label, v))
            # no quoted value appears in one condition only (field names are quoted in verbose only)
            fields = {f'"{e["field"]}"' for e in errors}
            self.assertEqual(set(re.findall(r'"[^"]*"', concise)), set(re.findall(r'"[^"]*"', verbose)) - fields,
                             label)
            self.assertEqual(set(re.findall(r"\d+", concise)), set(re.findall(r"\d+", verbose)), label)

    def test_generic_is_fixed_for_every_error(self):
        samples = [self.errors_for(cid)[0] for cid in CASES]
        samples += [[response_error("no_tool_call")], [response_error("multiple_tool_calls", 2)],
                    [response_error("malformed_arguments")],
                    validate_call({"name": "x", "arguments": {"base": "1", "z": 1}}, SCHEMA)]
        samples += [errors for _, _, errors in feedback_examples()]
        for errors in samples:
            self.assertEqual(build_feedback("generic", errors, SCHEMA), "Tool call failed. Please try again.")
        self.assertEqual(GENERIC, "Tool call failed. Please try again.")

    def test_multiple_errors(self):
        errors = validate_call({"name": NAME, "arguments": {"base": "10", "extra": 1}}, SCHEMA)
        self.assertEqual([e["rule"] for e in errors], ["wrong_type", "unexpected_field", "missing_required"])
        self.assertEqual(build_feedback("concise", errors, SCHEMA),
                         "Wrong type. Field: base. Expected: integer. Received: \"10\" (string). "
                         "Unexpected field. Field: extra. Received: 1 (integer). "
                         "Missing required field. Field: height. Expected: integer.")
        self.assertEqual(build_feedback("verbose", errors, SCHEMA),
                         "The field \"base\" has an incorrect data type. The function schema requires an integer, "
                         "but the current call provides \"10\", which is a string. "
                         "The field \"extra\" is not defined in the function schema. "
                         "The current call provides 1, which is an integer. "
                         "The required field \"height\" is missing from the current call. "
                         "The function schema requires an integer.")

    def test_response_errors(self):
        cases = {"no_tool_call": ("No tool call.", "The response does not contain a tool call."),
                 "multiple_tool_calls": ("Multiple tool calls. Expected: 1. Received: 2.",
                                         "The response contains the wrong number of tool calls. Exactly 1 tool "
                                         "call is expected, but the response contains 2."),
                 "malformed_arguments": ("Malformed arguments. Expected: JSON object.",
                                         "The tool call arguments could not be parsed. "
                                         "The arguments must be a JSON object.")}
        for rule, (concise, verbose) in cases.items():
            errors = [response_error(rule, 2 if rule == "multiple_tool_calls" else None)]
            self.assertEqual(build_feedback("concise", errors, SCHEMA), concise)
            self.assertEqual(build_feedback("verbose", errors, SCHEMA), verbose)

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
        self.assertEqual(results["concise"]["attempts"][1]["feedback"],
                         "Missing required field. Field: height. Expected: integer.")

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
        results, models = run_p001([text_response("I cannot."), malformed, multiple], max_attempts=3)
        for c, r in results.items():
            self.assertEqual(r["status"], "budget_exhausted")
            self.assertEqual([a["response_error"] for a in r["attempts"]],
                             [None, "no_tool_call", "malformed_arguments", "multiple_tool_calls"])
            self.assertEqual(len(models[c].calls), 3)
        self.assertEqual(results["concise"]["attempts"][1]["feedback"], "No tool call.")
        self.assertEqual(results["concise"]["attempts"][2]["feedback"], "Malformed arguments. Expected: JSON object.")

    def test_standard_budget_is_two_repairs(self):
        self.assertEqual(MAX_ATTEMPTS, 2)
        self.assertIn("default=MAX_ATTEMPTS", (ROOT / "runner" / "run_experiment.py").read_text(encoding="utf-8"))
        # one model, default settings, never repairs: exactly two calls per condition
        model = scripted_model([tool_response(NAME, {"base": 10})] * 10)
        rows = run_case(P001, make_checker(GT["P001"]), model, "synthetic-mock", synthetic=True)
        self.assertEqual(len(model.calls), 6)
        for r in rows:
            self.assertEqual((r["status"], r["repair_attempts"], r["max_attempts"]), ("budget_exhausted", 2, 2))
            self.assertEqual([a["attempt"] for a in r["attempts"]], [0, 1, 2])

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
                         ["messages", "schema", "corrupted_call", "condition", "model", "check", "max_attempts",
                          "model_schema"])

    def test_model_inputs_hide_ground_truth(self):
        # invalid responses first, so every condition sends feedback before the model repairs
        for case_id, case in CASES.items():
            gt = GT[case_id]
            wrong_name = {"content": None, "tool_calls": [
                {"name": "nope", "arguments": json.dumps(case["corrupted_call"]["arguments"])}]}
            fixed = tool_response(case["corrupted_call"]["name"], gt["original_call"]["arguments"])
            model = scripted_model([text_response("?"), wrong_name, fixed] * 3)
            rows = run_case(case, make_checker(gt), model, "synthetic-mock", synthetic=True, max_attempts=3)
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
                         {"model": "gpt-4.1-mini", "temperature": 0, "tool_choice": "required",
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
            run_case(case, make_checker(gt), make_openai_model("gpt-4.1-mini", client=client), "gpt-4.1-mini",
                     max_attempts=3)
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
        self.assertTrue(all(r["max_attempts"] == 2 and r["repair_attempts"] == 2 for r in back))
        line = summary_line("generic", metrics([r for r in back if r["condition"] == "generic"], MAX_ATTEMPTS))
        self.assertIn("CA=0/20 (0%)  RSR=0/10 (0%)  R@1=0/10 (0%) R@2=0/10 (0%)", line)
        self.assertEqual(incomplete_cases(back), [])


class MetricTests(unittest.TestCase):
    def episodes(self):
        """Synthetic P001 episodes under the standard limit of 2 repairs."""
        bad, good, wrong = (tool_response(NAME, {"base": 10}), tool_response(NAME, CORRECT),
                            tool_response(NAME, {"base": 10, "height": 6}))
        scripts = {"A": [bad, good], "B": [good], "C": [bad, bad], "D": [wrong], "E": [bad, InfraError("timeout")]}
        base = build_initial_messages(P001["query"], P001["corrupted_call"])
        return {name: run_condition(base, SCHEMA, P001["corrupted_call"], "concise", scripted_model(script),
                                    make_checker(GT["P001"]))
                for name, script in scripts.items()}

    def test_ca_and_rsr_differ(self):
        ep = self.episodes()
        self.assertEqual([ep[x]["status"] for x in "ABCDE"],
                         ["recovered", "recovered", "budget_exhausted", "wrong_call", "infra_error"])
        m = metrics(list(ep.values()), MAX_ATTEMPTS)
        self.assertEqual((m["episodes"], m["infra_errors"], m["eligible"]), (5, 1, 4))
        # 2 correct outputs over 6 completed repairs (A 2, B 1, C 2, D 1); E's repair is excluded
        self.assertEqual(m["ca"], (2, 6))
        self.assertEqual(m["rsr"], (2, 4))
        self.assertEqual(m["recovery_at"], [(1, 4), (2, 4)])
        self.assertEqual(m["rsr"], m["recovery_at"][-1])
        self.assertEqual(m["schema_valid"], (3, 4))
        self.assertEqual((m["wrong_call"], m["budget_exhausted"]), (1, 1))
        self.assertEqual(m["repair_attempts_total"], 6)
        self.assertEqual(m["repair_attempts_distribution"], {1: 2, 2: 2})
        self.assertEqual(m["mean_repair_attempts"], 1.5)
        # A 2, B 1, C and D unrecovered count as K + 1 = 3
        self.assertEqual(m["censored_mean_attempts"], 2.25)
        self.assertIn("CA=2/6 (33%)  RSR=2/4 (50%)  R@1=1/4 (25%) R@2=2/4 (50%)", summary_line("x", m))

    def test_attempt_zero_not_counted(self):
        m = metrics([self.episodes()["B"]], MAX_ATTEMPTS)
        self.assertEqual((m["ca"], m["repair_attempts_total"]), ((1, 1), 1))

    def test_incomplete_matched_cases(self):
        rows = [{"case_id": c, "condition": cond, "status": "infra_error" if (c, cond) == ("P002", "verbose")
                 else "recovered"} for c in ["P001", "P002"] for cond in CONDITIONS]
        self.assertEqual(incomplete_cases(rows), ["P002"])

    def test_mixed_retry_limits_refused(self):
        self.assertEqual(retry_limit([{"max_attempts": 2}] * 3), 2)
        with self.assertRaises(ValueError):
            retry_limit([{"max_attempts": 2}, {"max_attempts": 3}])

    def test_runner_default_is_not_synthetic(self):
        rows = run_case(P001, make_checker(GT["P001"]), scripted_model([tool_response(NAME, CORRECT)] * 3), "m")
        self.assertTrue(all(r["synthetic"] is False for r in rows))


if __name__ == "__main__":
    unittest.main()
