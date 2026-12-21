"""Bounded agent loop with validation, repair feedback and write protection.

Model interface (same shape as runner/retry.py):
    model(messages, tools) -> {"content": str | None,
                               "tool_calls": [{"id"?, "name", "arguments"}],
                               "usage": {"prompt_tokens", "completion_tokens"} | None}
Messages use the runner's neutral format; tool results use the "feedback" role so that
runner/openai_model.to_openai_messages can translate them.

Run status (execution only; whether the task was done right is decided by the evaluator):
    completed          the model gave a final answer
    failed_validation  a call was still invalid after max_repairs repair attempts
    step_limit         max_steps model calls without a final answer
    tool_failure       a tool raised an unexpected exception
    model_error        the model call itself failed
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .recovery import ToolError, ToolRegistry, WriteGuard


@dataclass
class Limits:
    max_repairs: int = 2   # repair attempts after a rejected call (K in the study)
    max_steps: int = 10    # model calls per run


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _result_message(result: dict) -> dict:
    return {"role": "feedback", "content": json.dumps(result)}


def run_agent(task: str, model, registry: ToolRegistry, system_prompt: str, *,
              limits: Limits | None = None, model_name: str = "unknown", schema_view: str = "full",
              run_id: str | None = None, scope: str | None = None) -> dict:
    """Run one task and return its trace. scope defaults to run_id; pass a client idempotency
    key so that a replayed request cannot repeat a write."""
    limits = limits or Limits()
    run_id = run_id or uuid.uuid4().hex[:12]
    guard = WriteGuard(scope or run_id)
    tools = registry.model_schemas(schema_view)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": task}]

    events: list[dict] = []
    episodes: list[dict] = []   # one per rejected call and its repairs
    episode = None
    rejected = 0                # consecutive rejected calls
    m = {"model_calls": 0, "tool_calls_executed": 0, "validation_failures": 0,
         "business_errors": 0, "writes_executed": 0, "writes_replayed": 0, "writes_blocked": 0,
         "prompt_tokens": None, "completion_tokens": None,
         "model_latency_ms": 0.0, "tool_latency_ms": 0.0}
    status, final_answer, error = "step_limit", None, None
    started = time.perf_counter()

    def close_episode(recovered: bool):
        nonlocal episode
        if episode is not None:
            episode["recovered"] = recovered
            episodes.append(episode)
            episode = None

    for step in range(1, limits.max_steps + 1):
        t0 = time.perf_counter()
        try:
            response = model(messages, tools)
        except Exception as exc:  # noqa: BLE001 - recorded as an explicit failure, not retried
            status, error = "model_error", type(exc).__name__
            events.append({"step": step, "type": "model_error", "error": error, "latency_ms": _ms(t0)})
            break
        latency = _ms(t0)
        m["model_calls"] += 1
        m["model_latency_ms"] += latency
        usage = response.get("usage") or {}
        for k in ("prompt_tokens", "completion_tokens"):
            if usage.get(k) is not None:
                m[k] = (m[k] or 0) + usage[k]
        tool_calls = response.get("tool_calls") or []
        events.append({"step": step, "type": "model_response", "latency_ms": latency,
                       "model": response.get("model"), "usage": usage or None, "content": response.get("content"),
                       "tool_calls": tool_calls})
        messages.append({"role": "assistant", "content": response.get("content"), "tool_calls": tool_calls})

        if not tool_calls:
            close_episode(False)
            status, final_answer = "completed", response.get("content") or ""
            break

        call, errors = registry.check(response)
        if errors:
            rejected += 1
            m["validation_failures"] += 1
            if episode is None:
                episode = {"step": step, "tool": call["name"] if call else None,
                           "rules": sorted({e["rule"] for e in errors}), "repairs": 0}
            else:
                episode["repairs"] += 1
            repairs_left = limits.max_repairs - (rejected - 1)
            fb = registry.feedback(call, errors)
            events.append({"step": step, "type": "validation_failed", "call": call, "errors": errors,
                           "feedback": fb, "repairs_left": repairs_left})
            if repairs_left <= 0:
                close_episode(False)
                status, error = "failed_validation", "repair budget exhausted"
                break
            messages.append(_result_message({"ok": False, "error": "validation_failed", "executed": False,
                                             "feedback": fb, "repairs_left": repairs_left}))
            continue

        repaired = episode is not None
        repairs_used = episode["repairs"] + 1 if repaired else 0
        close_episode(True)
        rejected = 0
        tool = registry.tools[call["name"]]
        key, blocked = guard.prepare(tool, call["arguments"])
        if blocked:
            m["writes_blocked"] += 1
            events.append({"step": step, "type": "write_blocked", "call": call, "result": blocked,
                           "repaired": repaired})
            messages.append(_result_message(blocked))
            continue

        t0 = time.perf_counter()
        try:
            result = {"ok": True, **tool.handler(call["arguments"], key)}
        except ToolError as exc:
            result = {"ok": False, "error": exc.code, "message": exc.message, "executed": False}
            m["business_errors"] += 1
        except Exception as exc:  # noqa: BLE001 - stop instead of letting the model loop on a broken tool
            status, error = "tool_failure", type(exc).__name__
            events.append({"step": step, "type": "tool_failure", "call": call, "error": error,
                           "latency_ms": _ms(t0)})
            break
        tool_ms = _ms(t0)
        m["tool_latency_ms"] += tool_ms
        m["tool_calls_executed"] += 1
        if tool.writes and result["ok"]:
            guard.record(tool, key)
            m["writes_replayed" if result.get("replayed") else "writes_executed"] += 1
        events.append({"step": step, "type": "tool_result", "call": call, "result": result,
                       "latency_ms": tool_ms, "repaired": repaired, "repairs_used": repairs_used,
                       "writes": tool.writes})
        messages.append(_result_message(result))

    close_episode(False)
    m["model_latency_ms"] = round(m["model_latency_ms"], 2)
    m["tool_latency_ms"] = round(m["tool_latency_ms"], 2)
    m["latency_ms"] = _ms(started)
    m["recovery_episodes"] = len(episodes)
    m["recovered_episodes"] = sum(e["recovered"] for e in episodes)
    m["repair_attempts"] = sum(e["repairs"] + (1 if e["recovered"] else 0) for e in episodes)
    return {"run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": task, "model": model_name, "schema_view": schema_view, "limits": asdict(limits),
            "status": status, "error": error, "final_answer": final_answer, "metrics": m,
            "recovery_episodes": episodes, "events": events}
