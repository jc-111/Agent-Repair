"""Execution logs: one JSON trace per line in a local JSONL file."""

from __future__ import annotations

import json
import threading
from pathlib import Path

SUMMARY_KEYS = ("run_id", "created_at", "task", "model", "schema_view", "status", "idempotency_key")


class TraceStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, trace: dict) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(trace) + "\n")

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self._lock, open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def get(self, run_id: str) -> dict | None:
        return next((t for t in self.all() if t["run_id"] == run_id), None)

    def find_key(self, idempotency_key: str) -> dict | None:
        return next((t for t in self.all() if t.get("idempotency_key") == idempotency_key), None)

    def summaries(self, limit: int = 50) -> list[dict]:
        out = []
        for t in reversed(self.all()[-limit:]):
            s = {k: t.get(k) for k in SUMMARY_KEYS}
            m = t["metrics"]
            s.update(validation_failures=m["validation_failures"], recovered_episodes=m["recovered_episodes"],
                     recovery_episodes=m["recovery_episodes"], latency_ms=m["latency_ms"])
            out.append(s)
        return out
