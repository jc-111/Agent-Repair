"""No-feedback baseline: can the model produce the correct call from scratch?

Purpose: explain the pilot ceiling (100% Recovery@1 in every feedback condition).
If the model already gets these cases right with no broken call and no feedback,
then a "repair" is really just answering the question again, and feedback has
nothing to add.

What the model gets: the same system-style instruction slot, the user question,
and the same function schema. No corrupted call, no feedback, one attempt.
Everything else is shared with the pilot runner: the OpenAI adapter
(temperature 0, tool_choice="required", parallel_tool_calls=False), response
parsing, the schema validator and the BFCL answer checker.

Usage:
    python runner/baseline_no_feedback.py --data data/pilot_v1 --model gpt-4.1-mini \
        --compare results/real/pilot_v1_gpt-4.1-mini_spec2.jsonl
Needs OPENAI_API_KEY in the environment. Never overwrites an existing results file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "src"))
from cases import load_cases, load_ground_truth, load_jsonl, make_checker  # noqa: E402
from retry import InfraError, parse_response  # noqa: E402
from schema_tools import validate_call  # noqa: E402

CONDITION = "no_feedback_scratch"
INSTRUCTION = (
    "You are given a user request and a function you can call. "
    "Respond with exactly one call to the function."
)


def build_messages(query: str) -> list[dict]:
    return [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": query}]


def run_case(case: dict, check, model, model_name: str, synthetic: bool = False) -> dict:
    """One from-scratch attempt. check(call) is called only if the call is schema-valid."""
    schema = case["function_schema"]                       # what the model sees
    validator_schema = case.get("validator_schema", schema)  # what calls are checked against
    messages = build_messages(case["query"])
    row = {"case_id": case["case_id"], "error_type": case["error_type"], "model": model_name,
           "synthetic": synthetic, "condition": CONDITION, "status": None,
           "schema_valid": False, "correct": None, "call": None, "schema_errors": None,
           "response_error": None, "raw_response": None, "infra_error": None,
           "messages": messages}
    try:
        response = model(messages, [schema])
    except InfraError as exc:
        row.update(status="infra_error", infra_error=str(exc))
        return row

    row["raw_response"] = response
    call, resp_err = parse_response(response)
    if resp_err:
        row.update(status="schema_invalid", response_error=resp_err["rule"], schema_errors=[resp_err])
        return row

    errors = validate_call(call, validator_schema)
    row.update(call=call, schema_errors=errors)
    if errors:
        row["status"] = "schema_invalid"
        return row

    correct = bool(check(call))
    row.update(schema_valid=True, correct=correct, status="correct" if correct else "wrong_call")
    return row


def run_all(cases, ground_truth, model, model_name, synthetic=False) -> list[dict]:
    return [run_case(c, make_checker(ground_truth[c["case_id"]]), model, model_name, synthetic)
            for c in cases]


def summarize(rows: list[dict], compare_rows: list[dict] | None = None) -> str:
    lines = []
    eligible = [r for r in rows if r["status"] != "infra_error"]
    n = len(eligible)

    def frac(k, d):
        return f"{k}/{d} ({100 * k / d:.0f}%)" if d else "0/0"

    lines.append(f"No-feedback baseline, model={sorted({r['model'] for r in rows})}, cases={len(rows)}, "
                 f"infra_errors={len(rows) - n}")
    lines.append(f"  correct from scratch:  {frac(sum(r['status'] == 'correct' for r in eligible), n)}")
    lines.append(f"  schema-valid but wrong: {sum(r['status'] == 'wrong_call' for r in eligible)}")
    lines.append(f"  schema-invalid:         {sum(r['status'] == 'schema_invalid' for r in eligible)}")
    for et in sorted({r["error_type"] for r in eligible}):
        group = [r for r in eligible if r["error_type"] == et]
        lines.append(f"  {et:18s} {frac(sum(r['status'] == 'correct' for r in group), len(group))}")

    if compare_rows:
        lines.append("")
        lines.append("Per case: correct from scratch vs. pilot Recovery@1 (generic / concise / verbose)")
        r1 = {}
        for p in compare_rows:
            if p.get("status") == "infra_error":
                continue
            ok = p["status"] == "recovered" and p["repair_attempts"] == 1
            r1.setdefault(p["case_id"], {})[p["condition"]] = ok
        for r in rows:
            pilot = r1.get(r["case_id"], {})
            marks = " / ".join("yes" if pilot.get(c) else ("no" if c in pilot else "-")
                               for c in ("generic", "concise", "verbose"))
            lines.append(f"  {r['case_id']} [{r['error_type']}]  scratch: {r['status']:15s} pilot R@1: {marks}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "pilot_v1"))
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--out", help="default: results/real/<data>_<model>_no_feedback.jsonl")
    ap.add_argument("--compare", help="pilot results file to compare against (optional)")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set")
    data = Path(args.data)
    out = Path(args.out) if args.out else ROOT / "results" / "real" / f"{data.name}_{args.model}_no_feedback.jsonl"
    if out.exists():
        sys.exit(f"{out} already exists")

    from openai_model import make_openai_model  # imported here so tests don't need the openai package

    rows = run_all(load_cases(data), load_ground_truth(data), make_openai_model(args.model), args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {out}\n")
    print(summarize(rows, load_jsonl(args.compare) if args.compare else None))


if __name__ == "__main__":
    main()
