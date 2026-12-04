"""Build a hidden-constraint copy of a dataset.

The model sees a "documentation-only" schema: parameter names and descriptions,
but no types, no allowed-value lists and no required list. The full schema is kept
as `validator_schema`, which the runner uses to validate calls and build feedback.
This simulates an API whose server is stricter than its documentation, so that
structured feedback can carry information the model cannot read from the schema.

Usage:
    python src/hide_constraints.py --src data/pilot_v1 --out data/pilot_v1_hidden

Outputs in --out:
    test_cases.jsonl    function_schema = visible (loose) schema, plus validator_schema (full).
                        validator_schema is for the runner only and is never sent to the model.
    ground_truth.jsonl  unchanged copy
    check_report.json   checks per case, plus description hints worth knowing about
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schema_tools import validate_call  # noqa: E402

HIDDEN_KEYS = {"type", "enum", "required", "items", "additionalProperties"}


def make_visible_schema(full: dict) -> dict:
    """Keep the function name, function description and parameter descriptions only."""
    props = {}
    for name, spec in full["parameters"].get("properties", {}).items():
        props[name] = {k: copy.deepcopy(v) for k, v in spec.items() if k not in HIDDEN_KEYS}
    return {
        "name": full["name"],
        "description": full.get("description", ""),
        "parameters": {"type": "object", "properties": props},
    }


def description_hints(full: dict) -> list[str]:
    """Descriptions that mention an allowed value or a type word (they stay visible)."""
    hints = []
    for name, spec in full["parameters"].get("properties", {}).items():
        desc = spec.get("description", "")
        for v in spec.get("enum", []) or []:
            if isinstance(v, str) and re.search(rf"\b{re.escape(v)}\b", desc, re.IGNORECASE):
                hints.append(f"{name}: description mentions allowed value {v!r}")
    return hints


def run_checks(case: dict, gt: dict) -> dict:
    visible, full = case["function_schema"], case["validator_schema"]
    errors = validate_call(case["corrupted_call"], full)
    leaked = [k for spec in visible["parameters"]["properties"].values() for k in spec if k in HIDDEN_KEYS]
    return {
        "visible_schema_has_no_hidden_rules": not leaked and "required" not in visible["parameters"],
        "visible_and_full_have_same_fields": set(visible["parameters"]["properties"]) == set(full["parameters"]["properties"]),
        "original_passes_validator_schema": validate_call(gt["original_call"], full) == [],
        "corrupted_fails_validator_schema_on_intended_rule": (
            len(errors) == 1 and errors[0]["field"] == gt["injected_field"] and errors[0]["rule"] == gt["violated_rule"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = [json.loads(l) for l in open(src / "test_cases.jsonl")]
    gts = {g["case_id"]: g for g in map(json.loads, open(src / "ground_truth.jsonl"))}

    new_cases, report = [], {"source": str(src), "cases": {}}
    for c in cases:
        full = c["function_schema"]
        nc = dict(c)
        nc["function_schema"] = make_visible_schema(full)
        nc["validator_schema"] = full
        checks = run_checks(nc, gts[c["case_id"]])
        report["cases"][c["case_id"]] = {"passed": all(checks.values()), "checks": checks,
                                         "description_hints": description_hints(full)}
        new_cases.append(nc)

    with open(out / "test_cases.jsonl", "w") as f:
        for c in new_cases:
            f.write(json.dumps(c) + "\n")
    shutil.copy(src / "ground_truth.jsonl", out / "ground_truth.jsonl")
    json.dump(report, open(out / "check_report.json", "w"), indent=2)

    print(f"built {len(new_cases)} hidden-constraint cases from {src}")
    for cid, r in report["cases"].items():
        print(f"  {cid}: {'PASS' if r['passed'] else 'FAIL'}" + (f"  hints: {r['description_hints']}" if r["description_hints"] else ""))
        for k, v in r["checks"].items():
            if not v:
                print(f"      XX {k}")


if __name__ == "__main__":
    main()
