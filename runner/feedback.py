"""Feedback text for the three conditions.

Built only from validate_call errors and the server-side validator schema
(the full schema; in hidden datasets this is stricter than what the model sees).
Never pass ground truth or answer checker output in here.

Concise and verbose render the same facts (from facts()); only the wording differs.
"""

from __future__ import annotations

import json

CONDITIONS = ["generic", "concise", "verbose"]
GENERIC = "Tool call failed. Please try again."

LABELS = {
    "missing_required": "Missing required field",
    "wrong_type": "Wrong type",
    "invalid_enum": "Invalid value",
    "unexpected_field": "Unexpected field",
    "wrong_function": "Wrong function",
    "no_tool_call": "No tool call",
    "multiple_tool_calls": "Multiple tool calls",
    "malformed_arguments": "Malformed arguments",
    "other": "Schema violation",
}


def response_error(rule: str, received_value=None) -> dict:
    """Error for a response that could not be validated (same keys as validate_call errors)."""
    return {"field": "", "rule": rule, "expected_type": None, "allowed_values": None,
            "received_type": None, "received_value": received_value, "message": rule}


def facts(e: dict, schema: dict) -> dict:
    """The applicable facts for one error. Missing ones stay None."""
    rule = e["rule"]
    f = {"rule": rule, "field": e["field"] or None, "item": False, "expected": None,
         "allowed": None, "received": None, "received_type": None}
    if rule in ("missing_required", "wrong_type", "invalid_enum"):
        f["expected"] = e["expected_type"]
        f["allowed"] = e["allowed_values"]
    if rule in ("wrong_type", "invalid_enum", "unexpected_field") or (rule == "other" and f["field"]):
        f["received"] = json.dumps(e["received_value"])
        f["received_type"] = e["received_type"]
    if rule == "wrong_type":
        # validator reports item errors on the top-level field with the item type
        field_type = schema["parameters"].get("properties", {}).get(e["field"], {}).get("type")
        f["item"] = field_type == "array" and e["expected_type"] != "array"
    if rule == "wrong_function":
        f["expected"] = schema["name"]
        f["received"] = json.dumps(e["received_value"])
    if rule == "multiple_tool_calls":
        f["expected"] = "1"
        f["received"] = json.dumps(e["received_value"])
    if rule == "malformed_arguments":
        f["expected"] = "JSON object"
    return f


def _values(allowed) -> str:
    return ", ".join(json.dumps(v) for v in allowed)


def _a(t) -> str:
    return f"{'an' if str(t)[:1] in 'aeiou' else 'a'} {t}"


def concise_line(f: dict) -> str:
    parts = [f"{LABELS[f['rule']]}."]
    if f["field"]:
        parts.append(f"Field: {f['field']}{' (item)' if f['item'] else ''}.")
    if f["expected"]:
        parts.append(f"Expected: {f['expected']}.")
    if f["allowed"]:
        parts.append(f"Allowed: {_values(f['allowed'])}.")
    if f["received"]:
        parts.append(f"Received: {f['received']}" + (f" ({f['received_type']})." if f["received_type"] else "."))
    return " ".join(parts)


def _requirement(f: dict) -> str:
    if f["expected"] and f["allowed"]:
        return f"{_a(f['expected'])} with one of these values: {_values(f['allowed'])}"
    if f["allowed"]:
        return f"one of these values: {_values(f['allowed'])}"
    return _a(f["expected"])


def _provides(f: dict) -> str:
    return f"the current call provides {f['received']}, which is {_a(f['received_type'])}"


def verbose_line(f: dict) -> str:
    rule, field = f["rule"], f["field"]

    if rule == "missing_required":
        text = f'The required field "{field}" is missing from the current call.'
        if f["expected"] or f["allowed"]:
            text += f" The function schema requires {_requirement(f)}."
        return text

    if rule == "wrong_type":
        if f["item"]:
            return (f'An item in the field "{field}" has an incorrect data type. The function schema requires '
                    f"each item to be {_a(f['expected'])}, but {_provides(f)}.")
        return (f'The field "{field}" has an incorrect data type. The function schema requires '
                f"{_a(f['expected'])}, but {_provides(f)}.")

    if rule == "invalid_enum":
        return (f'The field "{field}" has a value that is not allowed. The function schema requires '
                f"{_requirement(f)}, but {_provides(f)}.")

    if rule == "unexpected_field":
        return f'The field "{field}" is not defined in the function schema. T{_provides(f)[1:]}.'

    if rule == "wrong_function":
        return (f"The current call uses the wrong function. The function schema defines {f['expected']}, "
                f"but the current call uses {f['received']}.")

    if rule == "no_tool_call":
        return "The response does not contain a tool call."

    if rule == "multiple_tool_calls":
        return (f"The response contains the wrong number of tool calls. Exactly {f['expected']} tool call is "
                f"expected, but the response contains {f['received']}.")

    if rule == "malformed_arguments":
        return f"The tool call arguments could not be parsed. The arguments must be a {f['expected']}."

    if field:
        return f'The field "{field}" does not satisfy the function schema. T{_provides(f)[1:]}.'
    return "The tool call does not satisfy the function schema."


def build_feedback(condition: str, errors: list[dict], schema: dict) -> str:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if not errors:
        raise ValueError("feedback needs at least one error")
    if condition == "generic":
        return GENERIC
    render = concise_line if condition == "concise" else verbose_line
    return " ".join(render(facts(e, schema)) for e in errors)
