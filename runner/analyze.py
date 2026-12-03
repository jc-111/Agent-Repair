"""Recovery rates from a results file.

Usage: python runner/analyze.py results/real/pilot_v1_gpt-4.1-mini.jsonl

Runs with an infra error are left out of every denominator and counted separately.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import load_jsonl  # noqa: E402
from feedback import CONDITIONS  # noqa: E402


def fmt(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else f"{k}/0"


def summary_line(label: str, rows: list[dict], max_attempts: int) -> str:
    valid = [r for r in rows if r["status"] != "infra_error"]
    n = len(valid)
    cumulative = [fmt(sum(r["status"] == "recovered" and r["repair_attempts"] <= k for r in valid), n)
                  for k in range(1, max_attempts + 1)]
    schema_valid = fmt(sum(r["schema_valid"] for r in valid), n)
    wrong = sum(r["status"] == "wrong_call" for r in valid)
    exhausted = sum(r["status"] == "budget_exhausted" for r in valid)
    return (f"{label:36} infra={len(rows) - n}  recovered by attempt 1..{max_attempts}: {' | '.join(cumulative)}"
            f"  schema_valid={schema_valid}  wrong_call={wrong}  exhausted={exhausted}")


def print_summary(rows: list[dict]) -> None:
    max_attempts = max(r["max_attempts"] for r in rows)
    kind = "SYNTHETIC" if any(r["synthetic"] for r in rows) else "REAL"
    print(f"{kind} results, model={sorted({r['model'] for r in rows})}, runs={len(rows)}")
    print("final recovery = recovered by the last attempt")
    for c in CONDITIONS:
        print(summary_line(c, [r for r in rows if r["condition"] == c], max_attempts))
    for error_type in sorted({r["error_type"] for r in rows}):
        for c in CONDITIONS:
            group = [r for r in rows if r["condition"] == c and r["error_type"] == error_type]
            print(summary_line(f"{error_type} / {c}", group, max_attempts))


if __name__ == "__main__":
    print_summary(load_jsonl(sys.argv[1]))
