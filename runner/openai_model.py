"""OpenAI Chat Completions adapter for the runner's model interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import openai

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retry import InfraError  # noqa: E402

# transient api failures; anything else (bad request, auth, bugs) should stop the run
INFRA_ERRORS = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)


def to_openai_messages(messages: list[dict]) -> list[dict]:
    out = []
    pending_ids = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            msg = {"role": "assistant", "content": m["content"]}
            pending_ids = [tc.get("id") or f"call_{i}_{j}" for j, tc in enumerate(m["tool_calls"])]
            if m["tool_calls"]:
                msg["tool_calls"] = [
                    {"id": call_id, "type": "function",
                     "function": {"name": tc["name"],
                                  "arguments": tc["arguments"] if isinstance(tc["arguments"], str)
                                  else json.dumps(tc["arguments"])}}
                    for call_id, tc in zip(pending_ids, m["tool_calls"])]
            elif msg["content"] is None:
                msg["content"] = ""
            out.append(msg)
        elif m["role"] == "feedback":
            if pending_ids:
                # every tool call needs its own result; all get the same feedback
                out.extend({"role": "tool", "tool_call_id": call_id, "content": m["content"]}
                           for call_id in pending_ids)
            else:
                out.append({"role": "user", "content": m["content"]})
            pending_ids = []
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def make_openai_model(model_id: str, client=None):
    # no sdk retries: every api failure is recorded as it happens
    client = client or openai.OpenAI(max_retries=0)

    def model(messages, tools):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=to_openai_messages(messages),
                tools=[{"type": "function", "function": t} for t in tools],
                tool_choice="required",
                parallel_tool_calls=False,
                temperature=0,
            )
        except INFRA_ERRORS as exc:
            # only type and status, so no key fragment ends up in the logs
            raise InfraError(f"{type(exc).__name__} {getattr(exc, 'status_code', '')}".strip()) from exc
        choice = resp.choices[0]
        return {"content": choice.message.content,
                "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                               for tc in choice.message.tool_calls or []],
                "finish_reason": choice.finish_reason,
                "model": resp.model}

    return model
