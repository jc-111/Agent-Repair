"""FastAPI service for the support agent.

Run:  uvicorn agent_app.api:app --port 8000
Env:  AGENT_VAR_DIR (sandbox db + traces, default agent_app/var), OPENAI_API_KEY (optional),
      AGENT_ALLOWED_MODELS (comma-separated, default gpt-4.1-mini,gpt-4.1)
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import sandbox_db as db
from .controller import Limits, run_agent
from .llm import allowed_models, make_openai_model
from .scenarios import SCENARIOS, scenario_model
from .support_tools import SYSTEM_PROMPT, build_registry, table_counts
from .trace_store import TraceStore

HERE = Path(__file__).resolve().parent
log = logging.getLogger("agent_app")


class RunRequest(BaseModel):
    task: str | None = Field(None, min_length=1, max_length=2000)
    scenario: str | None = None
    model: str = "gpt-4.1-mini"
    schema_view: Literal["full", "docs"] = "full"
    idempotency_key: str | None = Field(None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")


def create_app(var_dir=None) -> FastAPI:
    var_dir = Path(var_dir or os.environ.get("AGENT_VAR_DIR") or HERE / "var")
    db_path = db.ensure(var_dir / "sandbox.db")
    store = TraceStore(var_dir / "traces.jsonl")
    registry = build_registry(db_path)
    in_progress: set[str] = set()
    lock = threading.Lock()

    app = FastAPI(title="Agent-Repair support agent")

    @app.get("/", include_in_schema=False)
    def viewer():
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/api/config")
    def config():
        return {"openai_available": bool(os.environ.get("OPENAI_API_KEY")), "models": allowed_models(),
                "scenarios": {k: {"title": v["title"], "task": v["task"]} for k, v in SCENARIOS.items()}}

    @app.post("/api/runs")
    def create_run(req: RunRequest):
        key = req.idempotency_key
        if key:
            previous = store.find_key(key)
            if previous:
                return {**previous, "replayed": True}
            with lock:
                if key in in_progress:
                    raise HTTPException(409, "A run with this idempotency key is in progress.")
                in_progress.add(key)
        try:
            if req.scenario:
                if req.scenario not in SCENARIOS:
                    raise HTTPException(404, f"Unknown scenario {req.scenario!r}.")
                task, model, model_name = SCENARIOS[req.scenario]["task"], scenario_model(req.scenario), "scripted"
            else:
                if not req.task:
                    raise HTTPException(422, "Give a task or a scenario.")
                if req.model not in allowed_models():
                    raise HTTPException(422, f"Model must be one of {allowed_models()}.")
                if not os.environ.get("OPENAI_API_KEY"):
                    raise HTTPException(503, "OPENAI_API_KEY is not set; run a scripted scenario instead.")
                task, model, model_name = req.task, make_openai_model(req.model), req.model
            trace = run_agent(task, model, registry, SYSTEM_PROMPT, limits=Limits(), model_name=model_name,
                              schema_view=req.schema_view, scope=key)
            trace["idempotency_key"] = key
            trace["scenario"] = req.scenario
            store.append(trace)
            log.info(json.dumps({"run_id": trace["run_id"], "status": trace["status"], **trace["metrics"]}))
            return trace
        finally:
            if key:
                with lock:
                    in_progress.discard(key)

    @app.get("/api/runs")
    def list_runs(limit: int = 50):
        return store.summaries(max(1, min(limit, 200)))

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        trace = store.get(run_id)
        if not trace:
            raise HTTPException(404, "Run not found.")
        return trace

    @app.get("/api/sandbox")
    def sandbox():
        return {"counts": table_counts(db_path),
                "tickets": db.query(db_path, "SELECT * FROM tickets ORDER BY id DESC LIMIT 20"),
                "orders": db.query(db_path, "SELECT id, customer_id, status FROM orders ORDER BY id")}

    @app.post("/api/sandbox/reset")
    def sandbox_reset():
        db.reset(db_path)
        return {"counts": table_counts(db_path)}

    return app


logging.basicConfig(level=logging.INFO, format="%(message)s")
app = create_app()
