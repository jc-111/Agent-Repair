"""Deterministic scripted model for tests. Its results are synthetic."""

from __future__ import annotations

import copy
import json


def tool_response(name: str, arguments: dict) -> dict:
    return {"content": None, "tool_calls": [{"name": name, "arguments": json.dumps(arguments)}]}


def text_response(text: str) -> dict:
    return {"content": text, "tool_calls": []}


def scripted_model(responses: list):
    """Return responses in order; an Exception in the list is raised instead."""
    queue = list(responses)
    calls = []

    def model(messages, tools):
        calls.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        if not queue:
            raise RuntimeError("mock script exhausted")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return copy.deepcopy(item)

    model.calls = calls
    return model
