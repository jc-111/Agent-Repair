"""Collateral changes: repair runs where the model touched a field other than the broken one.

Usage: python runner/collateral_changes.py            (the four final runs)
       python runner/collateral_changes.py --cases    (also list every run that is counted)
Offline only. Reads the final result files and ground_truth.jsonl (for the name of the broken field).

Every repair call in a run is compared with the broken call the run started from, ignoring the
broken field. All other fields in that call were correct. A run counts once, in "total", if any
repair call differs. "total" is split into:
    altered     a correct field got a different value or was dropped (in any repair call)
    added only  nothing was altered, but a field that wasn't in the call was added
Values are compared exactly, so "Lebron" -> "LeBron" counts as altered. Descriptive only, no tests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
from cases import load_ground_truth, load_jsonl  # noqa: E402
from feedback import CONDITIONS  # noqa: E402

SETTINGS = [(data, model) for data in ("final_v1", "final_v1_hidden") for model in ("gpt-4.1-mini", "gpt-4.1")]


def field_changes(start: dict, repaired: dict, broken_field: str) -> tuple[list[str], list[str]]:
    """(altered or dropped fields, added fields), ignoring the broken field."""
    altered = [f for f in start if f != broken_field and (f not in repaired or repaired[f] != start[f])]
    added = [f for f in repaired if f != broken_field and f not in start]
    return sorted(altered), sorted(added)


def classify(row: dict, broken_field: str) -> tuple[str | None, list[str]]:
    """("altered" | "added" | None, readable list of changes) for one repair run."""
    start = row["attempts"][0]["call"]["arguments"]
    kind, notes = None, []
    for number, attempt in enumerate(row["attempts"][1:], 1):
        if not attempt["call"]:  # no usable tool call in this attempt
            continue
        args = attempt["call"]["arguments"]
        altered, added = field_changes(start, args, broken_field)
        notes += [f"try {number}: {f} {start[f]!r} -> {args.get(f, '(dropped)')!r}" for f in altered]
        notes += [f"try {number}: added {f}={args[f]!r}" for f in added]
        if altered:
            kind = "altered"
        elif added and kind is None:
            kind = "added"
    return kind, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", action="store_true", help="list every counted run")
    args = ap.parse_args()
    for data, model in SETTINGS:
        rows = load_jsonl(ROOT / "results" / "real" / f"{data}_{model}.jsonl")
        truth = load_ground_truth(ROOT / "data" / data)
        print(f"\n{data} / {model}")
        for condition in CONDITIONS:
            group = [r for r in rows if r["condition"] == condition]
            found = [(r, *classify(r, truth[r["case_id"]]["injected_field"])) for r in group]
            found = [(r, kind, notes) for r, kind, notes in found if kind]
            altered = [r for r, kind, _ in found if kind == "altered"]
            failed = sum(r["status"] != "recovered" for r in altered)
            print(f"  {condition:8} total {len(found):2}/{len(group)}   altered {len(altered):2} "
                  f"({failed} of them failed)   added only {len(found) - len(altered):2}")
            if args.cases:
                for r, kind, notes in found:
                    print(f"      {r['case_id']} {kind:7} {r['status']:16} {'; '.join(notes)}")


if __name__ == "__main__":
    main()
