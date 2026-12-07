"""Build corrupted test cases from BFCL simple_python and run every data check.

Usage:
    python src/build_cases.py --spec data/sample/spec.json --bfcl-dir <path to bfcl_eval/data> --out data/sample

The spec lists exactly which cases to build, so every case is traceable:
    [{"case_id": "P001", "bfcl_id": "simple_python_0", "error_type": "missing_required",
      "field": "height", "selection": "manual: agreed sample case"}]

  * "field" is optional. If omitted, a field is picked at random with --seed from the
    fields that qualify for that error type.
  * For "invalid_enum", give "bad_value" (a hand-picked near-miss). It must still fail
    after BFCL's case/punctuation normalisation, or the case is rejected.

Outputs (in --out):
    test_cases.jsonl    what the model sees
    ground_truth.jsonl  everything hidden from the model
    check_report.json   result of every check for every case; failing cases are excluded and listed
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bfcl_match import check_call, standardize_string  # noqa: E402
from schema_tools import OPENAI_NAME_RE, bfcl_to_openai_schema, sanitize_name, validate_call  # noqa: E402

MODEL_VISIBLE_FIELDS = ["case_id", "bfcl_id", "error_type", "query", "function_schema", "corrupted_call"]
ERROR_TYPES = ["missing_required", "wrong_type", "invalid_enum"]


# ---------- loading ----------

def load_bfcl(bfcl_dir: Path):
    questions = {}
    for line in open(bfcl_dir / "BFCL_v4_simple_python.json"):
        row = json.loads(line)
        questions[row["id"]] = row
    answers = {}
    for line in open(bfcl_dir / "possible_answer" / "BFCL_v4_simple_python.json"):
        row = json.loads(line)
        answers[row["id"]] = row["ground_truth"][0]
    return questions, answers


# ---------- building the original (correct) call ----------

def build_original_call(bfcl_function: dict, acceptable: dict) -> dict:
    """First acceptable value for each field; optional fields left out when "" is allowed."""
    possible = list(acceptable.values())[0]
    args = {}
    for field, values in possible.items():
        if "" in values:
            continue
        args[field] = copy.deepcopy(values[0])
    return {"name": sanitize_name(bfcl_function["name"]), "arguments": args}


# ---------- error injection ----------

def _number_in_text(text: str, number_str: str) -> bool:
    # whole-number match: "5" matches "5 units" but not "15" or "5.5"
    return re.search(rf"(?<![\d.]){re.escape(number_str)}(?![\d]|\.\d)", text) is not None


def appears_in_question(value, question: str) -> bool:
    q = question.lower().replace(",", "")
    if isinstance(value, list):
        return all(appears_in_question(v, question) for v in value)
    if isinstance(value, bool):
        return False  # booleans are rarely stated literally; don't use them for missing_required
    if isinstance(value, (int, float)):
        forms = {str(value)}
        if isinstance(value, float) and value.is_integer():
            forms.add(str(int(value)))
        return any(_number_in_text(q, f) for f in forms)
    return str(value).lower() in q


def swap_type(value, bfcl_type: str):
    """Fixed swap list. Never swaps integer <-> float (validators disagree on 5.0)."""
    if bfcl_type == "integer" and isinstance(value, int) and not isinstance(value, bool):
        return str(value)                       # 5 -> "5"
    if bfcl_type == "float" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)                       # 2.5 -> "2.5"
    if bfcl_type == "boolean" and isinstance(value, bool):
        return str(value).lower()               # True -> "true"
    if bfcl_type == "string" and isinstance(value, str):
        return [value]                          # "Paris" -> ["Paris"]
    if bfcl_type in ("array", "tuple") and isinstance(value, list) and len(value) == 1:
        return value[0]                         # ["x"] -> "x" (only single-item lists, so nothing is lost)
    return None


def candidate_fields(error_type, original, bfcl_function, question):
    props = bfcl_function["parameters"]["properties"]
    required = bfcl_function["parameters"]["required"]
    args = original["arguments"]
    if error_type == "missing_required":
        return [f for f in required if f in args and appears_in_question(args[f], question)]
    if error_type == "wrong_type":
        return [f for f in args if swap_type(args[f], props[f]["type"]) is not None]
    if error_type == "invalid_enum":
        return [f for f in args if "enum" in props[f]]
    raise ValueError(error_type)


def inject(error_type, original, bfcl_function, field, bad_value=None):
    corrupted = copy.deepcopy(original)
    props = bfcl_function["parameters"]["properties"]
    if error_type == "missing_required":
        injected_value = None
        del corrupted["arguments"][field]
    elif error_type == "wrong_type":
        injected_value = swap_type(original["arguments"][field], props[field]["type"])
        corrupted["arguments"][field] = injected_value
    elif error_type == "invalid_enum":
        if bad_value is None:
            raise ValueError("invalid_enum needs a hand-picked bad_value in the spec")
        injected_value = bad_value
        corrupted["arguments"][field] = bad_value
    else:
        raise ValueError(error_type)
    return corrupted, injected_value


# ---------- checks ----------

def whole_decimals_as_integers(value):
    """5.0 -> 5, also inside lists. JSON makes no difference between them, so a model may write either."""
    if isinstance(value, list):
        return [whole_decimals_as_integers(v) for v in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def run_checks(case, gt, bfcl_function, question):
    checks = {}
    schema = case["function_schema"]
    original, corrupted = gt["original_call"], case["corrupted_call"]
    field, rule = gt["injected_field"], gt["violated_rule"]

    checks["name_is_openai_safe"] = bool(OPENAI_NAME_RE.match(schema["name"]))

    orig_errors = validate_call(original, schema)
    checks["original_passes_schema"] = orig_errors == []
    checks["original_matches_ground_truth"] = check_call(original, bfcl_function, gt["acceptable"])["valid"]

    as_integers = {"name": original["name"],
                   "arguments": {k: whole_decimals_as_integers(v) for k, v in original["arguments"].items()}}
    checks["whole_decimals_accepted_as_integers"] = check_call(as_integers, bfcl_function, gt["acceptable"])["valid"]

    corr_errors = validate_call(corrupted, schema)
    checks["corrupted_fails_schema"] = len(corr_errors) > 0
    checks["corrupted_fails_only_intended_rule"] = (
        len(corr_errors) == 1 and corr_errors[0]["field"] == field and corr_errors[0]["rule"] == rule)
    checks["corrupted_fails_ground_truth"] = not check_call(corrupted, bfcl_function, gt["acceptable"])["valid"]

    changed = {k for k in set(original["arguments"]) | set(corrupted["arguments"])
               if original["arguments"].get(k, "<absent>") != corrupted["arguments"].get(k, "<absent>")}
    checks["exactly_one_field_changed"] = changed == {field}

    if rule == "missing_required":
        checks["repairable_value_in_question"] = appears_in_question(original["arguments"][field], question)
    elif rule == "invalid_enum":
        allowed = bfcl_function["parameters"]["properties"][field]["enum"]
        checks["bad_value_differs_after_bfcl_normalisation"] = (
            isinstance(gt["injected_value"], str) and
            standardize_string(gt["injected_value"]) not in [standardize_string(a) for a in allowed])

    checks["model_visible_fields_only"] = list(case.keys()) == MODEL_VISIBLE_FIELDS
    if rule != "missing_required":
        checks["no_correct_value_in_corrupted_field"] = (
            corrupted["arguments"][field] != original["arguments"][field])
    return checks, corr_errors


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--bfcl-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=6180)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    questions, answers = load_bfcl(Path(args.bfcl_dir))
    spec = json.load(open(args.spec))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases, gts, report = [], [], {"seed": args.seed, "cases": {}, "excluded": []}
    for item in spec:
        row, acceptable = questions[item["bfcl_id"]], answers[item["bfcl_id"]]
        bfcl_function = row["function"][0]
        question = row["question"][0][-1]["content"]
        original = build_original_call(bfcl_function, acceptable)

        field = item.get("field")
        selection = item.get("selection", "manual")
        if field is None:
            options = candidate_fields(item["error_type"], original, bfcl_function, question)
            if not options:
                report["excluded"].append({**item, "reason": "no field qualifies for this error type"})
                continue
            field = rng.choice(sorted(options))
            selection = f"seeded random from {sorted(options)}"

        corrupted, injected_value = inject(item["error_type"], original, bfcl_function, field, item.get("bad_value"))

        case = {
            "case_id": item["case_id"],
            "bfcl_id": item["bfcl_id"],
            "error_type": item["error_type"],
            "query": question,
            "function_schema": bfcl_to_openai_schema(bfcl_function),
            "corrupted_call": corrupted,
        }
        gt = {
            "case_id": item["case_id"],
            "bfcl_id": item["bfcl_id"],
            "acceptable": acceptable,
            "original_call": original,
            "injected_field": field,
            "violated_rule": item["error_type"],
            "injected_value": injected_value,
            "original_name": bfcl_function["name"],
            "bfcl_function": bfcl_function,
            "selection": selection,
        }
        checks, corr_errors = run_checks(case, gt, bfcl_function, question)
        passed = all(checks.values())
        report["cases"][item["case_id"]] = {"passed": passed, "checks": checks,
                                            "validator_errors_on_corrupted": corr_errors}
        if passed:
            cases.append(case)
            gts.append(gt)
        else:
            failed = [k for k, v in checks.items() if not v]
            report["excluded"].append({**item, "reason": f"failed checks: {failed}"})

    with open(out / "test_cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    with open(out / "ground_truth.jsonl", "w") as f:
        for g in gts:
            f.write(json.dumps(g) + "\n")
    json.dump(report, open(out / "check_report.json", "w"), indent=2)

    print(f"built {len(cases)} case(s), excluded {len(report['excluded'])}")
    for cid, r in report["cases"].items():
        print(f"  {cid}: {'PASS' if r['passed'] else 'FAIL'}")
        for k, v in r["checks"].items():
            print(f"      {'ok ' if v else 'XX '} {k}")
    for e in report["excluded"]:
        print("  excluded:", e)


if __name__ == "__main__":
    main()
