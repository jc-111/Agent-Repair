"""Pick which BFCL entries become test cases, with a fixed seed, and write a draft spec.

Usage:
    python src/sample_cases.py --bfcl-dir <path to bfcl_eval/data> --out data/pilot_v1/spec_draft.json \
        --counts missing_required=3 wrong_type=3 invalid_enum=3 --reserves 3 \
        --exclude simple_python_0 --start-id 2

How entries are chosen:
  1. Eligible = single-function simple_python entries whose fields are all plain types
     (string, integer, float, boolean, or a list of those), whose original call passes
     both the schema and the ground-truth check, and that have at least one field that
     qualifies for the error type (see build_cases.candidate_fields).
     invalid_enum also needs allowed values that stay distinct after BFCL's
     case/punctuation normalisation (otherwise a near-miss can't be made).
  2. For each error type, the eligible list is shuffled with the seed and the first N
     unused entries are taken. The next --reserves entries are listed as reserves, used
     in that order only if a chosen case fails a check. Every use of a reserve is logged.
  3. The broken field is chosen with the same seed from that entry's qualifying fields.

invalid_enum entries get "bad_value": null in the draft; a hand-picked near-miss must be
filled in before running build_cases.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bfcl_match import check_call, standardize_string  # noqa: E402
from build_cases import build_original_call, candidate_fields, load_bfcl  # noqa: E402
from schema_tools import bfcl_to_openai_schema, validate_call  # noqa: E402

PLAIN = {"string", "integer", "float", "boolean"}


def plain_fields_only(bfcl_function):
    for spec in bfcl_function["parameters"]["properties"].values():
        t = spec.get("type")
        if t in PLAIN:
            continue
        if t in ("array", "tuple") and spec.get("items", {}).get("type") in PLAIN:
            continue
        return False
    return True


def eligible(error_type, row, acceptable):
    f = row["function"][0]
    if len(row["function"]) != 1 or not plain_fields_only(f):
        return []
    original = build_original_call(f, acceptable)
    if validate_call(original, bfcl_to_openai_schema(f)) or not check_call(original, f, acceptable)["valid"]:
        return []
    question = row["question"][0][-1]["content"]
    fields = candidate_fields(error_type, original, f, question)
    if error_type == "invalid_enum":
        props = f["parameters"]["properties"]
        fields = [x for x in fields
                  if len({standardize_string(v) for v in props[x]["enum"]}) == len(props[x]["enum"])]
    return fields


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfcl-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", nargs="+", required=True, help="error_type=N ...")
    ap.add_argument("--reserves", type=int, default=3)
    ap.add_argument("--exclude", nargs="*", default=[], help="BFCL ids already used")
    ap.add_argument("--start-id", type=int, default=1, help="first case number (P###)")
    ap.add_argument("--seed", type=int, default=6180)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    questions, answers = load_bfcl(Path(args.bfcl_dir))
    used = set(args.exclude)
    next_id = args.start_id
    chosen, reserves, pools = [], {}, {}

    for item in args.counts:
        error_type, n = item.split("=")
        n = int(n)
        pool = {bid: eligible(error_type, questions[bid], answers[bid]) for bid in sorted(questions)}
        pool = {bid: fields for bid, fields in pool.items() if fields}
        pools[error_type] = len(pool)
        order = sorted(pool)
        rng.shuffle(order)
        order = [bid for bid in order if bid not in used]

        def make(bid, case_id):
            field = rng.choice(sorted(pool[bid]))
            entry = {"case_id": case_id, "bfcl_id": bid, "error_type": error_type, "field": field,
                     "selection": f"seed {args.seed}: entry from {len(pool)} eligible, field from {sorted(pool[bid])}"}
            if error_type == "invalid_enum":
                entry["bad_value"] = None
            return entry

        for bid in order[:n]:
            chosen.append(make(bid, f"P{next_id:03d}"))
            next_id += 1
            used.add(bid)
        reserves[error_type] = [make(bid, None) for bid in order[n:n + args.reserves]]
        used.update(order[n:n + args.reserves])

    out = {"seed": args.seed, "eligible_pool_sizes": pools, "cases": chosen, "reserves": reserves}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(pools))
    for c in chosen:
        print(c["case_id"], c["bfcl_id"], c["error_type"], c["field"])


if __name__ == "__main__":
    main()
