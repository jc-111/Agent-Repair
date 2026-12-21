"""Reusable tool-call validation and recovery layer.

Validation and feedback reuse the research code unchanged:
  * src/schema_tools.validate_call produces the structured errors.
  * runner/feedback.concise_line renders them (the "concise" condition of the study).
  * src/hide_constraints.make_visible_schema builds the docs-only schema view.

Nothing here knows about SQLite, HTTP or a particular model provider.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "runner"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from feedback import concise_line, facts  # noqa: E402
from hide_constraints import make_visible_schema  # noqa: E402
from retry import parse_response  # noqa: E402
from schema_tools import validate_call  # noqa: E402

SCHEMA_VIEWS = ("full", "docs")

# constraints that validate_call reports as rule "other" without saying what the rule is
CONSTRAINT_KEYS = ("pattern", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems")


class ToolError(Exception):
    """Expected business-rule failure (not found, not allowed). The model sees it; the run continues."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    # handler(args, idempotency_key) -> dict; idempotency_key is None for read-only tools
    handler: Callable[[dict, str | None], dict]
    writes: bool = False
    # distinct writes of this tool allowed in one run (None = no limit)
    max_per_run: int | None = None

    @property
    def schema(self) -> dict:
        params = dict(self.parameters)
        params.setdefault("required", [])
        params["additionalProperties"] = False
        return {"name": self.name, "description": self.description, "parameters": params}


def _error(rule: str, received_value=None, message: str = "") -> dict:
    # same keys as validate_call errors
    return {"field": "", "rule": rule, "expected_type": None, "allowed_values": None,
            "received_type": None, "received_value": received_value, "message": message or rule}


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def model_schemas(self, view: str = "full") -> list[dict]:
        """What the model is shown. "docs" hides types, enums, patterns and the required list."""
        if view not in SCHEMA_VIEWS:
            raise ValueError(f"unknown schema view {view!r}")
        schemas = [t.schema for t in self.tools.values()]
        if view == "full":
            return schemas
        docs = [make_visible_schema(s) for s in schemas]
        for d in docs:
            # make_visible_schema keeps keys it does not know about; drop value constraints too
            for spec in d["parameters"]["properties"].values():
                for k in CONSTRAINT_KEYS:
                    spec.pop(k, None)
        return docs

    def check(self, response: dict) -> tuple[dict | None, list[dict]]:
        """Parse one model response into a call and validate it against the full schema."""
        call, resp_err = parse_response(response)
        if resp_err:
            return None, [resp_err]
        tool = self.tools.get(call["name"])
        if tool is None:
            return call, [_error("unknown_tool", call["name"])]
        return call, validate_call(call, tool.schema)

    def feedback(self, call: dict | None, errors: list[dict]) -> str:
        """Concise structured feedback, one line per error."""
        tool = self.tools.get(call["name"]) if call else None
        lines = []
        for e in errors:
            if e["rule"] == "unknown_tool":
                lines.append(f"Unknown tool. Received: {json.dumps(e['received_value'])}. "
                             f"Available: {', '.join(self.tools)}.")
                continue
            schema = tool.schema if tool else {"name": "", "parameters": {}}
            line = concise_line(facts(e, schema))
            if e["rule"] == "other" and tool:
                spec = tool.parameters.get("properties", {}).get(e["field"], {})
                rules = [f"{k} {json.dumps(spec[k])}" for k in CONSTRAINT_KEYS if k in spec]
                if rules:
                    line += f" Constraint: {', '.join(rules)}."
            lines.append(line)
        return " ".join(lines)


def idempotency_key(scope: str, tool: str, args: dict) -> str:
    """Same scope + tool + arguments -> same key, so a repeated write is not executed twice."""
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{scope}\n{tool}\n{canonical}".encode()).hexdigest()[:32]


class WriteGuard:
    """Per-run write policy: a per-tool limit, plus idempotency keys for the tool to enforce.

    The handler must record the key in the same transaction as the write and return the stored
    result with "replayed": True when it sees the key again (see agent_app/sandbox_db.py).
    """

    def __init__(self, scope: str):
        self.scope = scope
        self.done: dict[str, set[str]] = {}

    def prepare(self, tool: Tool, args: dict) -> tuple[str | None, dict | None]:
        """Return (key, None) to proceed, or (None, blocked_result) when the write is refused."""
        if not tool.writes:
            return None, None
        key = idempotency_key(self.scope, tool.name, args)
        seen = self.done.setdefault(tool.name, set())
        if key not in seen and tool.max_per_run is not None and len(seen) >= tool.max_per_run:
            return None, {"ok": False, "error": "write_limit", "executed": False,
                          "message": f"{tool.name} already ran {len(seen)} time(s) in this run; "
                                     f"the limit is {tool.max_per_run}. The call was not executed."}
        return key, None

    def record(self, tool: Tool, key: str) -> None:
        self.done.setdefault(tool.name, set()).add(key)
