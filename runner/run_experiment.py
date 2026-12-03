"""Run one OpenAI model on a dataset under all three feedback conditions.

Usage: python runner/run_experiment.py --data data/pilot_v1 --model gpt-4.1-mini
Needs OPENAI_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
from analyze import print_summary  # noqa: E402
from cases import load_cases, load_ground_truth  # noqa: E402
from openai_model import make_openai_model  # noqa: E402
from retry import MAX_ATTEMPTS, run_all, write_results  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "pilot_v1"))
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    ap.add_argument("--out", help="default: results/real/<data>_<model>.jsonl")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set")
    data = Path(args.data)
    out = Path(args.out) if args.out else ROOT / "results" / "real" / f"{data.name}_{args.model}.jsonl"
    # never overwrite a real run
    if out.exists():
        sys.exit(f"{out} already exists")

    results = run_all(load_cases(data), load_ground_truth(data), make_openai_model(args.model),
                      args.model, max_attempts=args.max_attempts)
    write_results(results, out)
    print(f"wrote {len(results)} rows to {out}")
    print_summary(results)


if __name__ == "__main__":
    main()
