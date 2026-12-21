"""OpenAI Chat Completions adapter for the agent loop.

Message translation is reused from runner/openai_model.py. Unlike the experiment adapter,
tool_choice is "auto" (the agent must be able to finish with a text answer) and token usage
is returned.
"""

from __future__ import annotations

import os

from . import recovery  # noqa: F401 - puts src/ and runner/ on sys.path
from openai_model import to_openai_messages  # noqa: E402

DEFAULT_MODELS = ("gpt-4.1-mini", "gpt-4.1")


def allowed_models() -> list[str]:
    raw = os.environ.get("AGENT_ALLOWED_MODELS", "")
    return [m.strip() for m in raw.split(",") if m.strip()] or list(DEFAULT_MODELS)


def make_openai_model(model_id: str, client=None, timeout: float = 30.0):
    if client is None:
        import openai
        client = openai.OpenAI(max_retries=0, timeout=timeout)

    def model(messages, tools):
        resp = client.chat.completions.create(
            model=model_id,
            messages=to_openai_messages(messages),
            tools=[{"type": "function", "function": t} for t in tools],
            tool_choice="auto",
            parallel_tool_calls=False,
            temperature=0,
        )
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return {"content": choice.message.content,
                "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                               for tc in choice.message.tool_calls or []],
                "usage": {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                          "completion_tokens": getattr(usage, "completion_tokens", None)} if usage else None,
                "model": resp.model}

    return model
