"""Retry controller: same rules for every feedback condition.

Model interface: model(messages, tools) -> {"content": str | None, "tool_calls": [{"name", "arguments"}]}
where "arguments" is a JSON string (as returned by chat APIs) or a dict.
A model adapter raises InfraError when the API call itself fails; any other exception is a bug and propagates.

Messages use a provider-neutral format; the model adapter translates them:
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str | None, "tool_calls": [...]}
    {"role": "feedback", "content": str}
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cases import make_checker  # noqa: E402
from feedback import CONDITIONS, build_feedback, response_error  # noqa: E402
from schema_tools import validate_call  # noqa: E402

MAX_ATTEMPTS = 2

INSTRUCTION = (
    "You are given a user request and a function you can call. "
    "A previous call to this function was rejected. "
    "Read the feedback after each rejected call and respond with exactly one corrected call to the function."
)


class InfraError(Exception):
    """The API call failed (connection, rate limit, server error)."""


def build_initial_messages(query: str, corrupted_call: dict) -> list[dict]:
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": query},
        {"role": "assistant", "content": None,
         "tool_calls": [{"name": corrupted_call["name"], "arguments": json.dumps(corrupted_call["arguments"])}]},
    ]


def parse_response(response: dict):
    """Return (call, None) or (None, response_error)."""
    tool_calls = response.get("tool_calls") or []
    if len(tool_calls) == 0:
        return None, response_error("no_tool_call")
    if len(tool_calls) > 1:
        return None, response_error("multiple_tool_calls", len(tool_calls))
    args = tool_calls[0].get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, response_error("malformed_arguments")
    if not isinstance(args, dict):
        return None, response_error("malformed_arguments")
    return {"name": tool_calls[0].get("name"), "arguments": args}, None


def run_condition(messages: list[dict], schema: dict, corrupted_call: dict, condition: str,
                  model, check, max_attempts: int = MAX_ATTEMPTS, model_schema: dict | None = None) -> dict:
    """Run attempt 0 (corrupted call) plus up to max_attempts repairs.

    check(call) -> bool is the only link to ground truth; it is called at most once.
    schema is used for validation and feedback. model_schema, if given, is what the model
    sees instead (hidden-constraint datasets); by default the model sees schema itself.
    """
    # own copy so conditions never share history
    messages = copy.deepcopy(messages)
    tools = [model_schema if model_schema is not None else schema]

    errors = validate_call(corrupted_call, schema)
    if not errors:
        raise ValueError("corrupted call is already schema-valid")
    feedback = build_feedback(condition, errors, schema)
    messages.append({"role": "feedback", "content": feedback})

    attempts = [{"attempt": 0, "raw_response": None, "call": corrupted_call,
                 "response_error": None, "schema_errors": errors, "schema_valid": False,
                 "correct": None, "feedback": feedback}]
    result = {"condition": condition, "max_attempts": max_attempts, "status": "budget_exhausted",
              "schema_valid": False, "correct": None, "repair_attempts": 0,
              "infra_error": None, "attempts": attempts, "messages": messages}

    for k in range(1, max_attempts + 1):
        try:
            response = model(messages, tools)
        except InfraError as exc:
            result["status"] = "infra_error"
            result["infra_error"] = {"attempt": k, "error": str(exc)}
            break

        result["repair_attempts"] = k
        messages.append({"role": "assistant", "content": response.get("content"),
                         "tool_calls": response.get("tool_calls") or []})
        call, resp_err = parse_response(response)
        errors = [resp_err] if resp_err else validate_call(call, schema)
        record = {"attempt": k, "raw_response": response, "call": call,
                  "response_error": resp_err["rule"] if resp_err else None, "schema_errors": errors,
                  "schema_valid": not errors, "correct": None, "feedback": None}
        attempts.append(record)

        if not errors:
            # schema-valid: evaluate once and stop, correct or not
            correct = bool(check(call))
            record["correct"] = correct
            result.update(status="recovered" if correct else "wrong_call", schema_valid=True, correct=correct)
            break

        if k < max_attempts:
            feedback = build_feedback(condition, errors, schema)
            record["feedback"] = feedback
            messages.append({"role": "feedback", "content": feedback})

    return result


def run_case(case: dict, check, model, model_name: str, synthetic: bool = False,
             max_attempts: int = MAX_ATTEMPTS) -> list[dict]:
    """Run every condition on one case with the same model."""
    base = build_initial_messages(case["query"], case["corrupted_call"])
    # hidden-constraint datasets: validate against validator_schema, show function_schema
    validator_schema = case.get("validator_schema", case["function_schema"])
    return [{"case_id": case["case_id"], "error_type": case["error_type"], "model": model_name,
             "synthetic": synthetic,
             **run_condition(base, validator_schema, case["corrupted_call"], condition,
                             model, check, max_attempts, model_schema=case["function_schema"])}
            for condition in CONDITIONS]


def run_all(cases: list[dict], ground_truth: dict, model, model_name: str, synthetic: bool = False,
            max_attempts: int = MAX_ATTEMPTS) -> list[dict]:
    results = []
    for case in cases:
        check = make_checker(ground_truth[case["case_id"]])
        results.extend(run_case(case, check, model, model_name, synthetic, max_attempts))
    return results


def write_results(results: list[dict], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
