"""Scripted demo scenarios: fixed model responses run through the real controller and sandbox.

The model side is scripted and synthetic. Validation, feedback, tool execution and write
protection are real. Use these to see the recovery paths without an API key; they say nothing
about how often a real model makes or repairs these errors.
"""

from __future__ import annotations

from . import recovery  # noqa: F401 - puts runner/ on sys.path
from mock_model import scripted_model, text_response, tool_response  # noqa: E402

JAMES = "james.chen@example.com"
TICKET = {"customer_id": "C-1002", "order_id": "ORD-1003", "category": "product_issue",
          "subject": "Vase arrived broken", "description": "One of the two vases arrived broken."}

SCENARIOS = {
    "repaired_enum": {
        "title": "Two invalid enum values, repaired after feedback",
        "task": f"Hi, I'm {JAMES}. My order ORD-1003 arrived with a broken vase. Please open a ticket, it's urgent.",
        "script": [
            tool_response("find_customer", {"email": JAMES}),
            tool_response("create_ticket", {**TICKET, "priority": "Urgent", "category": "damaged"}),
            tool_response("create_ticket", {**TICKET, "priority": "urgent"}),
            text_response("I've opened an urgent ticket for the broken vase in ORD-1003."),
        ],
    },
    "repaired_format": {
        "title": "Wrong ID format and wrong type, repaired after feedback",
        "task": "What's the status of order 1002?",
        "script": [
            tool_response("get_order", {"order_id": "1002"}),
            tool_response("get_order", {"order_id": 1002}),
            tool_response("get_order", {"order_id": "ORD-1002"}),
            text_response("Order ORD-1002 (office chair) has shipped."),
        ],
    },
    "budget_exhausted": {
        "title": "Call still invalid after 2 repairs: run stops, nothing is executed",
        "task": f"I'm {JAMES}. Cancel order ORD-1004 please.",
        "script": [
            tool_response("cancel_order", {"order_id": "ORD-1004", "reason": "changed my mind"}),
            tool_response("cancel_order", {"order_id": "ORD-1004", "reason": "Changed mind"}),
            tool_response("cancel_order", {"order_id": "ORD-1004"}),
        ],
    },
    "duplicate_write": {
        "title": "Model repeats a write: replay returns the stored ticket, a second ticket is blocked",
        "task": f"I'm {JAMES}. Open an urgent ticket about my broken vase from ORD-1003.",
        "script": [
            tool_response("create_ticket", {**TICKET, "priority": "urgent"}),
            tool_response("create_ticket", {**TICKET, "priority": "urgent"}),
            tool_response("create_ticket", {**TICKET, "priority": "high", "subject": "Broken vase (again)"}),
            text_response("Your ticket about the broken vase is open."),
        ],
    },
    "business_rule": {
        "title": "Valid call refused by a business rule: the model is told why and answers",
        "task": "Please cancel my order ORD-1002, I don't need the chair anymore. maria.lopez@example.com",
        "script": [
            tool_response("find_customer", {"email": "maria.lopez@example.com"}),
            tool_response("cancel_order", {"order_id": "ORD-1002", "reason": "customer_request"}),
            text_response("ORD-1002 has already shipped, so it can't be cancelled. You can return it once it arrives."),
        ],
    },
}


def scenario_model(name: str):
    return scripted_model(SCENARIOS[name]["script"])
