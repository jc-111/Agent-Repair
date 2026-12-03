"""Metrics from a results file.

Usage: python runner/analyze.py results/real/pilot_v1_gpt-4.1-mini_spec2.jsonl

Eligible episodes are those without an infra error; infra episodes and their attempts are left out
of every metric and counted separately. Attempt 0 (the corrupted call) is never counted.
    CA      checker-correct repair outputs / completed repair attempts
    RSR     episodes recovered within the retry limit K / eligible episodes (equals Recovery@K)
    R@k     episodes that pass the checker by repair k / eligible episodes
    schema  episodes whose final call is schema-valid / eligible episodes
    repair attempts: total, distribution and mean over eligible episodes
    censored mean attempts-to-recovery: unrecovered episodes count as K + 1
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import load_jsonl  # noqa: E402
from feedback import CONDITIONS  # noqa: E402


def retry_limit(rows: list[dict]) -> int:
    limits = {r["max_attempts"] for r in rows}
    if len(limits) != 1:
        raise ValueError(f"rows mix retry limits {sorted(limits)}; do not pool them")
    return limits.pop()


def metrics(rows: list[dict], k: int) -> dict:
    eligible = [r for r in rows if r["status"] != "infra_error"]
    recovered = [r for r in eligible if r["status"] == "recovered"]
    repairs = [a for r in eligible for a in r["attempts"][1:]]
    counts = [r["repair_attempts"] for r in eligible]
    n = len(eligible)
    return {
        "episodes": len(rows),
        "infra_errors": len(rows) - n,
        "eligible": n,
        "ca": (sum(a["correct"] is True for a in repairs), len(repairs)),
        "rsr": (len(recovered), n),
        "recovery_at": [(sum(r["repair_attempts"] <= i for r in recovered), n) for i in range(1, k + 1)],
        "schema_valid": (sum(r["schema_valid"] for r in eligible), n),
        "wrong_call": sum(r["status"] == "wrong_call" for r in eligible),
        "budget_exhausted": sum(r["status"] == "budget_exhausted" for r in eligible),
        "repair_attempts_total": sum(counts),
        "repair_attempts_distribution": dict(sorted(Counter(counts).items())),
        "mean_repair_attempts": sum(counts) / n if n else None,
        "censored_mean_attempts": (sum(r["repair_attempts"] if r["status"] == "recovered" else k + 1
                                       for r in eligible) / n if n else None),
    }


def incomplete_cases(rows: list[dict]) -> list[str]:
    """Cases without an eligible episode in every condition."""
    done = {(r["case_id"], r["condition"]) for r in rows if r["status"] != "infra_error"}
    return sorted(c for c in {r["case_id"] for r in rows}
                  if not all((c, cond) in done for cond in CONDITIONS))


def fmt(pair) -> str:
    k, n = pair
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else f"{k}/0"


def mean(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def summary_line(label: str, m: dict) -> str:
    recovery = " ".join(f"R@{i}={fmt(p)}" for i, p in enumerate(m["recovery_at"], 1))
    return (f"{label:30} eligible={m['eligible']} infra={m['infra_errors']}  CA={fmt(m['ca'])}  "
            f"RSR={fmt(m['rsr'])}  {recovery}  schema_valid={fmt(m['schema_valid'])}  "
            f"wrong_call={m['wrong_call']} exhausted={m['budget_exhausted']}  "
            f"repairs={m['repair_attempts_total']} dist={m['repair_attempts_distribution']} "
            f"mean={mean(m['mean_repair_attempts'])} censored_mean={mean(m['censored_mean_attempts'])}")


def print_summary(rows: list[dict]) -> None:
    k = retry_limit(rows)
    kind = "SYNTHETIC" if any(r["synthetic"] for r in rows) else "REAL"
    print(f"{kind} results, model={sorted({r['model'] for r in rows})}, episodes={len(rows)}, K={k}")
    missing = incomplete_cases(rows)
    if missing:
        print(f"WARNING: incomplete matched cases (infra error in some condition): {missing}")
    for c in CONDITIONS:
        print(summary_line(c, metrics([r for r in rows if r["condition"] == c], k)))
    for error_type in sorted({r["error_type"] for r in rows}):
        for c in CONDITIONS:
            group = [r for r in rows if r["condition"] == c and r["error_type"] == error_type]
            print(summary_line(f"{error_type} / {c}", metrics(group, k)))


if __name__ == "__main__":
    print_summary(load_jsonl(sys.argv[1]))
