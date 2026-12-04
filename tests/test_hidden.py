"""Tests for hidden-constraint datasets. Scripted model only; no network calls."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "src"))

import baseline_no_feedback  # noqa: E402
from cases import load_cases, load_ground_truth, make_checker  # noqa: E402
from feedback import GENERIC  # noqa: E402
from hide_constraints import HIDDEN_KEYS, make_visible_schema  # noqa: E402
from mock_model import scripted_model, tool_response  # noqa: E402
from retry import run_case  # noqa: E402

HIDDEN = ROOT / "data" / "pilot_v1_hidden"
VISIBLE = ROOT / "data" / "pilot_v1"
H_CASES = {c["case_id"]: c for c in load_cases(HIDDEN)}
V_CASES = {c["case_id"]: c for c in load_cases(VISIBLE)}
GT = load_ground_truth(HIDDEN)


def sent_text(model) -> str:
    return json.dumps([c["tools"] for c in model.calls])


class TestHiddenDataset(unittest.TestCase):
    def test_same_cases_and_answers(self):
        self.assertEqual(set(H_CASES), set(V_CASES))
        self.assertEqual(GT, load_ground_truth(VISIBLE))
        for cid, h in H_CASES.items():
            self.assertEqual(h["validator_schema"], V_CASES[cid]["function_schema"])
            self.assertEqual(h["corrupted_call"], V_CASES[cid]["corrupted_call"])

    def test_visible_schema_has_no_rules(self):
        for h in H_CASES.values():
            params = h["function_schema"]["parameters"]
            self.assertNotIn("required", params)
            for spec in params["properties"].values():
                self.assertFalse(HIDDEN_KEYS & set(spec), spec)
            self.assertEqual(h["function_schema"], make_visible_schema(h["validator_schema"]))


class TestRunnerWithHiddenSchema(unittest.TestCase):
    def run_case_with(self, cid, responses, data_cases=H_CASES):
        case = data_cases[cid]
        model = scripted_model(responses)
        rows = run_case(case, make_checker(GT[cid]), model, "mock", synthetic=True)
        return {r["condition"]: r for r in rows}, model

    def test_model_sees_visible_schema_only(self):
        c = H_CASES["P010"]
        fix = tool_response(c["function_schema"]["name"], {"building_name": "Empire State Building", "unit": "feet"})
        rows, model = self.run_case_with("P010", [fix, fix, fix])
        for call in model.calls:
            self.assertEqual(call["tools"], [c["function_schema"]])
        self.assertNotIn('"enum"', sent_text(model))
        self.assertTrue(all(r["status"] == "recovered" for r in rows.values()))

    def test_feedback_comes_from_validator_schema(self):
        rows, model = self.run_case_with("P010", [
            tool_response(H_CASES["P010"]["function_schema"]["name"], {"building_name": "Empire State Building", "unit": "feet"})
        ] * 3)
        self.assertEqual(rows["generic"]["attempts"][0]["feedback"], GENERIC)
        self.assertIn('"feet"', rows["concise"]["attempts"][0]["feedback"])
        self.assertIn('"feet"', rows["verbose"]["attempts"][0]["feedback"])

    def test_retry_validated_against_hidden_rules(self):
        # the model repeats a hidden-rule violation: must be schema-invalid, not checked as correct
        name = H_CASES["P006"]["function_schema"]["name"]
        bad = tool_response(name, {"diet": ["Gluten Free"], "time_limit": "30", "dish": "cookie"})
        rows, _ = self.run_case_with("P006", [bad] * 6)
        for r in rows.values():
            self.assertEqual(r["status"], "budget_exhausted")
            self.assertEqual(r["attempts"][1]["schema_errors"][0]["rule"], "wrong_type")

    def test_visible_dataset_unchanged(self):
        c = V_CASES["P001"]
        fix = tool_response(c["function_schema"]["name"], {"base": 10, "height": 5})
        rows, model = self.run_case_with("P001", [fix] * 3, data_cases=V_CASES)
        for call in model.calls:
            self.assertEqual(call["tools"], [c["function_schema"]])
        self.assertTrue(all(r["status"] == "recovered" for r in rows.values()))


class TestBaselineWithHiddenSchema(unittest.TestCase):
    def test_baseline_validates_against_hidden_rules(self):
        c = H_CASES["P006"]
        model = scripted_model([tool_response(c["function_schema"]["name"],
                                              {"diet": ["Gluten Free"], "time_limit": "30", "dish": "cookie"})])
        row = baseline_no_feedback.run_case(c, make_checker(GT["P006"]), model, "mock", synthetic=True)
        self.assertEqual(row["status"], "schema_invalid")
        self.assertEqual(model.calls[0]["tools"], [c["function_schema"]])


if __name__ == "__main__":
    unittest.main()
