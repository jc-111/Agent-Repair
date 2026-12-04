"""Tests for the no-feedback baseline. Scripted model only; no network calls."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "src"))

from baseline_no_feedback import CONDITION, build_messages, run_all, run_case, summarize  # noqa: E402
from cases import load_cases, load_ground_truth, make_checker  # noqa: E402
from mock_model import scripted_model, text_response, tool_response  # noqa: E402
from retry import InfraError  # noqa: E402

PILOT = ROOT / "data" / "pilot_v1"
CASES = {c["case_id"]: c for c in load_cases(PILOT)}
GT = load_ground_truth(PILOT)
P001 = CASES["P001"]
NAME = P001["function_schema"]["name"]
SECRETS = ["acceptable", "original_call", "injected_field", "violated_rule", "injected_value", "bfcl_function"]


def run_p001(response):
    model = scripted_model([response])
    row = run_case(P001, make_checker(GT["P001"]), model, "mock", synthetic=True)
    return row, model


class TestBaseline(unittest.TestCase):
    def test_correct_from_scratch(self):
        row, _ = run_p001(tool_response(NAME, {"base": 10, "height": 5}))
        self.assertEqual(row["status"], "correct")
        self.assertTrue(row["schema_valid"])
        self.assertTrue(row["correct"])
        self.assertEqual(row["condition"], CONDITION)

    def test_schema_valid_but_wrong(self):
        row, _ = run_p001(tool_response(NAME, {"base": 10, "height": 4}))
        self.assertEqual(row["status"], "wrong_call")
        self.assertFalse(row["correct"])

    def test_schema_invalid_is_not_checked(self):
        calls = []
        model = scripted_model([tool_response(NAME, {"base": 10})])
        row = run_case(P001, lambda c: calls.append(c) or True, model, "mock", synthetic=True)
        self.assertEqual(row["status"], "schema_invalid")
        self.assertEqual(calls, [], "answer checker must not run on schema-invalid calls")

    def test_no_tool_call(self):
        row, _ = run_p001(text_response("The area is 25."))
        self.assertEqual(row["status"], "schema_invalid")
        self.assertEqual(row["response_error"], "no_tool_call")

    def test_infra_error_recorded(self):
        row, _ = run_p001(InfraError("RateLimitError 429"))
        self.assertEqual(row["status"], "infra_error")
        self.assertIsNone(row["correct"])

    def test_model_sees_only_question_and_schema(self):
        _, model = run_p001(tool_response(NAME, {"base": 10, "height": 5}))
        sent = model.calls[0]
        self.assertEqual(sent["messages"], build_messages(P001["query"]))
        self.assertEqual(sent["tools"], [P001["function_schema"]])
        text = json.dumps(sent)
        self.assertNotIn("feedback", text)
        self.assertNotIn("tool_calls", text, "the corrupted call must not be shown")
        for s in SECRETS:
            self.assertNotIn(s, text)

    def test_run_all_and_summary(self):
        cases = list(CASES.values())
        responses = [tool_response(c["function_schema"]["name"], GT[c["case_id"]]["original_call"]["arguments"])
                     for c in cases]
        rows = run_all(cases, GT, scripted_model(responses), "mock", synthetic=True)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["status"] == "correct" for r in rows))
        text = summarize(rows)
        self.assertIn("10/10 (100%)", text)


if __name__ == "__main__":
    unittest.main()
