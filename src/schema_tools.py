"""Shared schema tools for the CS6180 tool-call recovery project.

Used by BOTH halves of the project:
  * Person 1 (dataset): confirm each corrupted call fails, and the original passes.
  * Person 2 (runner):  validate each retry and turn the errors into feedback.

Main entry points
-----------------
sanitize_name(name)            -> OpenAI-safe function name ("math.factorial" -> "math_factorial")
bfcl_to_openai_schema(func)    -> JSON Schema function definition the model sees
validate_call(call, schema)    -> list of structured errors ([] means schema-valid)

Each error from validate_call is a dict:
    {
      "field":          "height",            # top-level argument name ("" if not field-specific)
      "rule":           "missing_required",  # missing_required | wrong_type | invalid_enum |
                                             # unexpected_field | wrong_function | other
      "expected_type":  "integer",           # from the schema, or None
      "allowed_values": None,                # enum list from the schema, or None
      "received_type":  None,                # JSON type of what the model sent, or None if missing
      "received_value": None,                # the value the model sent, or None if missing
      "message":        "...",               # plain-English description (no correct value!)
    }
Feedback templates should only use these fields. None of them use ground truth:
expected_type and allowed_values come from the schema passed in (the full server-side
schema, which in hidden datasets the model does not see), and received_type /
received_value come from the model's own call.
"""

from __future__ import annotations

import copy
import re
from importlib.metadata import version as _pkg_version

import jsonschema

if int(_pkg_version("jsonschema").split(".")[0]) < 4:
    raise ImportError(
        f"jsonschema {_pkg_version('jsonschema')} is too old; this project needs 4.x. "
        "Run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    )

from jsonschema import Draft202012Validator  # noqa: E402

OPENAI_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# BFCL type name -> JSON Schema type name
BFCL_TYPE_MAP = {
    "string": "string",
    "integer": "integer",
    "float": "number",   # BFCL also accepts ints for float params, and "number" matches that
    "boolean": "boolean",
    "array": "array",
    "tuple": "array",
    "dict": "object",
    "any": None,         # no type constraint
}


def sanitize_name(name: str) -> str:
    """Same rule BFCL uses for OpenAI models: replace '.' with '_'."""
    return re.sub(r"\.", "_", name)


def _convert_node(node: dict) -> dict:
    """Recursively convert one BFCL schema node to JSON Schema."""
    out = {}
    for key, value in node.items():
        if key == "type":
            mapped = BFCL_TYPE_MAP.get(value, value)
            if mapped is not None:
                out["type"] = mapped
        elif key == "properties":
            out["properties"] = {k: _convert_node(v) for k, v in value.items()}
        elif key == "items":
            out["items"] = _convert_node(value)
        else:
            # description, enum, default, required, etc. pass through unchanged
            out[key] = copy.deepcopy(value)
    return out


def bfcl_to_openai_schema(bfcl_function: dict) -> dict:
    """Convert a BFCL function definition into the JSON Schema the model sees.

    Top-level additionalProperties is set to False so the validator flags extra
    arguments. This matches our success rule (extra arguments = failure).
    """
    params = _convert_node(bfcl_function["parameters"])
    params["type"] = "object"
    params.setdefault("required", [])
    params["additionalProperties"] = False
    return {
        "name": sanitize_name(bfcl_function["name"]),
        "description": bfcl_function.get("description", ""),
        "parameters": params,
    }


# Strict integers, matching BFCL's Python checker: 5.0 is NOT an integer, True is NOT an integer.
def _is_strict_integer(checker, instance):
    return isinstance(instance, int) and not isinstance(instance, bool)


_TYPE_CHECKER = Draft202012Validator.TYPE_CHECKER.redefine("integer", _is_strict_integer)
StrictValidator = jsonschema.validators.extend(Draft202012Validator, type_checker=_TYPE_CHECKER)


def json_type(value):
    """JSON type name of a value the model sent (None if nothing was sent)."""
    if value is _MISSING:
        return None
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


_MISSING = object()


def _err(field, rule, expected_type, allowed_values, message, received=_MISSING):
    return {
        "field": field,
        "rule": rule,
        "expected_type": expected_type,
        "allowed_values": allowed_values,
        "received_type": json_type(received),
        "received_value": None if received is _MISSING else received,
        "message": message,
    }


def _top_field(error) -> str:
    return str(error.absolute_path[0]) if error.absolute_path else ""


def validate_call(call: dict, schema: dict) -> list[dict]:
    """Validate a call {"name": ..., "arguments": {...}} against a converted schema.

    Returns a list of structured errors, sorted by field name so output is stable.
    """
    errors: list[dict] = []
    props = schema["parameters"].get("properties", {})

    if call.get("name") != schema["name"]:
        errors.append(_err("", "wrong_function", None, None,
                           f"Unknown function {call.get('name')!r}; expected {schema['name']!r}.",
                           received=call.get("name")))

    args = call.get("arguments")
    if not isinstance(args, dict):
        errors.append(_err("", "other", "object", None, "Arguments must be a JSON object.",
                           received=args))
        return errors

    validator = StrictValidator(schema["parameters"])
    for err in validator.iter_errors(args):
        if err.validator == "required" and not err.absolute_path:
            for field in [f for f in err.validator_value if f not in args]:
                errors.append(_err(field, "missing_required",
                                   props.get(field, {}).get("type"), props.get(field, {}).get("enum"),
                                   f"Required field {field!r} is missing."))
        elif err.validator == "additionalProperties" and not err.absolute_path:
            for field in [f for f in args if f not in props]:
                errors.append(_err(field, "unexpected_field", None, None,
                                   f"Field {field!r} is not defined for this function.",
                                   received=args[field]))
        elif err.validator == "type":
            field = _top_field(err)
            errors.append(_err(field, "wrong_type", err.validator_value, None,
                               f"Field {field!r} has the wrong type; expected {err.validator_value}, "
                               f"received {json_type(err.instance)}.",
                               received=err.instance))
        elif err.validator == "enum":
            field = _top_field(err)
            errors.append(_err(field, "invalid_enum", props.get(field, {}).get("type"),
                               list(err.validator_value),
                               f"Field {field!r} is not one of the allowed values.",
                               received=err.instance))
        else:
            field = _top_field(err)
            errors.append(_err(field, "other", None, None,
                               f"Field {field!r} failed the {err.validator!r} rule.",
                               received=err.instance))

    errors.sort(key=lambda e: (e["field"], e["rule"]))
    return errors
