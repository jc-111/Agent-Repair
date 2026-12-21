"""End-to-end evaluation of the support agent on agent_app/eval_tasks.json.

Each task runs on a freshly seeded sandbox. Success means the run completed and every check
on the final database state and answer passed.

    python -m agent_app.evaluate --model gpt-4.1-mini --views full docs

Needs OPENAI_API_KEY and costs money. Writes a JSONL file (one row per run, with the full trace)
and a Markdown summary to agent_app/eval_results/. Existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
from datetime import datetime
from pathlib import Path

from . import sandbox_db as db
from .controller import Limits, run_agent
from .support_tools import SYSTEM_PROMPT, build_registry

HERE = Path(__file__).resolve().parent
TASKS = HERE / "eval_tasks.json"
OUT = HERE / "eval_results"
WHERE_COLUMNS = {"customer_id", "order_id", "category", "priority", "reason"}
TABLES = {"tickets", "cancellations"}


def load_tasks(path=TASKS) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_check(check: dict, db_path, answer: str | None) -> bool:
    if check["type"] == "answer_contains":
        text = (answer or "").lower()
        if "all" in check:
            return all(s.lower() in text for s in check["all"])
        return any(s.lower() in text for s in check["any"])
    if check["type"] == "order_status":
        rows = db.query(db_path, "SELECT status FROM orders WHERE id = ?", (check["order_id"],))
        return bool(rows) and rows[0]["status"] == check["status"]
    if check["type"] == "rows":
        if check["table"] not in TABLES or not set(check["where"]) <= WHERE_COLUMNS:
            raise ValueError(f"bad check {check}")
        sql, params = f"SELECT COUNT(*) AS n FROM {check['table']} WHERE 1=1", []
        for col, val in check["where"].items():
            vals = val if isinstance(val, list) else [val]
            sql += f" AND {col} IN ({', '.join('?' * len(vals))})"
            params += vals
        return db.query(db_path, sql, params)[0]["n"] == check["count"]
    raise ValueError(f"unknown check type {check['type']!r}")


def run_task(task: dict, model, model_name: str, schema_view: str, limits: Limits | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = db.reset(Path(tmp) / "sandbox.db")
        trace = run_agent(task["task"], model, build_registry(db_path), SYSTEM_PROMPT, limits=limits,
                          model_name=model_name, schema_view=schema_view)
        checks = [run_check(c, db_path, trace["final_answer"]) for c in task["checks"]]
    return {"task_id": task["id"], "kind": task["kind"], "model": model_name, "schema_view": schema_view,
            "status": trace["status"], "checks": checks,
            "success": trace["status"] == "completed" and all(checks),
            **trace["metrics"], "trace": trace}


def run_eval(tasks: list[dict], make_model, model_name: str, views=("full",)) -> list[dict]:
    """make_model(task) returns a fresh model for one run."""
    return [run_task(t, make_model(t), model_name, v) for v in views for t in tasks]


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0 (n/a)"


def summarize(rows: list[dict]) -> str:
    lines = []
    for view in dict.fromkeys(r["schema_view"] for r in rows):
        rs = [r for r in rows if r["schema_view"] == view]
        eps = sum(r["recovery_episodes"] for r in rs)
        rec = sum(r["recovered_episodes"] for r in rs)
        lat = [r["latency_ms"] for r in rs]
        tok_rows = [r for r in rs if r["prompt_tokens"] is not None]
        statuses = {}
        for r in rs:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        lines += [
            f"### {rs[0]['model']}, schema view: {view} ({len(rs)} tasks)",
            "",
            "| Metric | Value |", "|---|---|",
            f"| Task success | {_pct(sum(r['success'] for r in rs), len(rs))} |",
            f"| Run status | {', '.join(f'{k} {v}' for k, v in sorted(statuses.items()))} |",
            f"| Runs with at least one rejected call | {_pct(sum(r['validation_failures'] > 0 for r in rs), len(rs))} |",
            f"| Rejected calls | {sum(r['validation_failures'] for r in rs)} |",
            f"| Recovery episodes recovered within 2 repairs | {_pct(rec, eps)} |",
            f"| Repair attempts | {sum(r['repair_attempts'] for r in rs)} |",
            f"| Task success in runs that had a rejected call | "
            f"{_pct(sum(r['success'] for r in rs if r['validation_failures']), sum(r['validation_failures'] > 0 for r in rs))} |",
            f"| Business-rule refusals | {sum(r['business_errors'] for r in rs)} |",
            f"| Writes executed / replayed / blocked | {sum(r['writes_executed'] for r in rs)} / "
            f"{sum(r['writes_replayed'] for r in rs)} / {sum(r['writes_blocked'] for r in rs)} |",
            f"| Model calls per task (mean) | {statistics.mean(r['model_calls'] for r in rs):.1f} |",
            f"| Latency per task, median / max (ms) | {statistics.median(lat):.0f} / {max(lat):.0f} |",
            f"| Tokens per task, mean prompt / completion | "
            + (f"{statistics.mean(r['prompt_tokens'] for r in tok_rows):.0f} / "
               f"{statistics.mean(r['completion_tokens'] for r in tok_rows):.0f} |" if tok_rows else "not reported |"),
            "",
            "| Task | Kind | Status | Success | Rejected calls | Recovered | Model calls | Latency (ms) |",
            "|---|---|---|---|---:|---|---:|---:|",
        ]
        for r in rs:
            lines.append(f"| {r['task_id']} | {r['kind']} | {r['status']} | {'yes' if r['success'] else 'no'} | "
                         f"{r['validation_failures']} | {r['recovered_episodes']}/{r['recovery_episodes']} | "
                         f"{r['model_calls']} | {r['latency_ms']:.0f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--views", nargs="+", default=["full", "docs"], choices=["full", "docs"])
    ap.add_argument("--tasks", default=str(TASKS))
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set; the evaluation needs a real model.")
    from .llm import make_openai_model
    model = make_openai_model(args.model)
    tasks = load_tasks(args.tasks)
    rows = run_eval(tasks, lambda _t: model, args.model, args.views)

    OUT.mkdir(exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}_{args.model}"
    jsonl, md = OUT / f"{stem}.jsonl", OUT / f"{stem}.md"
    if jsonl.exists() or md.exists():
        raise SystemExit(f"{stem} already exists")
    with open(jsonl, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = (f"# Support agent evaluation: {args.model}\n\n"
              f"Generated by `python -m agent_app.evaluate` on {datetime.now():%Y-%m-%d %H:%M}. "
              f"Raw rows: `{jsonl.name}`.\n\n" + summarize(rows))
    md.write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
