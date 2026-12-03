"""Feedback text for the three conditions.

Built only from validate_call errors and the model-visible function schema.
Never pass ground truth or answer checker output in here.
"""

from __future__ import annotations

import json

CONDITIONS = ["generic", "concise", "verbose"]
GENERIC = "Tool call failed."

CONCISE = {
    "missing_required": "Missing required field: {field}.",
    "wrong_type": "Wrong type for field: {field}.",
    "invalid_enum": "Invalid value for field: {field}.",
    "unexpected_field": "Unexpected field: {field}.",
    "wrong_function": "Wrong function name.",
    "no_tool_call": "No tool call found.",
    "multiple_tool_calls": "Multiple tool calls found.",
    "malformed_arguments": "Malformed tool call arguments.",
}


def response_error(rule: str, received_value=None) -> dict:
    """Error for a response that could not be validated (same keys as validate_call errors)."""
    return {"field": "", "rule": rule, "expected_type": None, "allowed_values": None,
            "received_type": None, "received_value": received_value, "message": rule}


def _value(v) -> str:
    return json.dumps(v)


def _type_phrase(t) -> str:
    article = "an" if str(t)[:1] in "aeiou" else "a"
    return f"{article} {t}"


def concise_line(e: dict) -> str:
    if e["rule"] == "other":
        return f"Schema violation for field: {e['field']}." if e["field"] else "Invalid tool call."
    return CONCISE[e["rule"]].format(field=e["field"])


def verbose_line(e: dict, schema: dict) -> str:
    rule, field = e["rule"], e["field"]
    props = schema["parameters"].get("properties", {})
    head = concise_line(e)

    if rule == "missing_required":
        if e["allowed_values"]:
            need = f"The function schema requires {field} to be one of: {', '.join(map(_value, e['allowed_values']))}."
        elif e["expected_type"]:
            need = f"The function schema requires {field} to be {_type_phrase(e['expected_type'])}."
        else:
            need = f"The function schema requires {field}."
        return f"{head} {need} The current call does not include this field."

    if rule == "wrong_type":
        got = f"{_value(e['received_value'])}, which is {_type_phrase(e['received_type'])}"
        # validator reports item errors on the top-level field with the item type
        if props.get(field, {}).get("type") == "array" and e["expected_type"] != "array":
            return (f"{head} The function schema requires each item of {field} to be "
                    f"{_type_phrase(e['expected_type'])}. The current call provides an item {got}.")
        return (f"{head} The function schema requires {field} to be {_type_phrase(e['expected_type'])}. "
                f"The current call provides {got}.")

    if rule == "invalid_enum":
        return (f"{head} The function schema allows only these values: "
                f"{', '.join(map(_value, e['allowed_values']))}. "
                f"The current call provides {_value(e['received_value'])}.")

    if rule == "unexpected_field":
        return (f"{head} The function schema does not define {field}. "
                f"The current call includes it with value {_value(e['received_value'])}.")

    if rule == "wrong_function":
        return (f"{head} The function schema defines {schema['name']}. "
                f"The current call uses {_value(e['received_value'])}.")

    if rule == "no_tool_call":
        return (f"{head} The response must contain exactly one call to {schema['name']}. "
                "The current response contains no tool call.")

    if rule == "multiple_tool_calls":
        return (f"{head} The response must contain exactly one call to {schema['name']}. "
                f"The current response contains {e['received_value']} tool calls.")

    if rule == "malformed_arguments":
        return (f"{head} The arguments must be a JSON object. "
                "The current arguments could not be parsed as a JSON object.")

    if field:
        return (f"{head} The value does not satisfy the function schema for {field}. "
                f"The current call provides {_value(e['received_value'])}.")
    return f"{head} The arguments do not satisfy the function schema."


def build_feedback(condition: str, errors: list[dict], schema: dict) -> str:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if not errors:
        raise ValueError("feedback needs at least one error")
    if condition == "generic":
        return GENERIC
    if condition == "concise":
        return " ".join(concise_line(e) for e in errors)
    return " ".join(verbose_line(e, schema) for e in errors)
