"""Final statistical and sensitivity analysis of the frozen final runs.

Usage: python runner/final_analysis.py
Offline only. Reads the eight final result files and the final datasets, checks them,
and writes results/final_analysis/summary.md.

Primary analysis: strict Recovery@2, two-sided exact McNemar test per pair of repair
conditions, paired by case ID, in each model/schema setting; Holm correction across
the 12 comparisons. The case-insensitive rescoring and the 35-case subset are separate
Holm families.
"""

from __future__ import annotations

import argparse
import copy
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "src"))
from analyze import metrics  # noqa: E402
from cases import load_cases, load_ground_truth, load_jsonl, make_checker  # noqa: E402
from feedback import CONDITIONS  # noqa: E402
from schema_tools import validate_call  # noqa: E402

K = 2
ALPHA = 0.05
SCRATCH = "no_feedback_scratch"
MODELS = ["gpt-4.1-mini", "gpt-4.1"]
SCHEMAS = {"visible": "final_v1", "hidden": "final_v1_hidden"}
SETTINGS = [(m, s) for m in MODELS for s in SCHEMAS]
PAIRS = [("generic", "concise"), ("generic", "verbose"), ("concise", "verbose")]
ERROR_TYPES = ["missing_required", "wrong_type", "invalid_enum"]
EXPECTED_IDS = [f"P{i:03d}" for i in range(11, 77) if i != 49]
OUT = ROOT / "results" / "final_analysis" / "summary.md"


def new_case_ids(ids) -> list[str]:
    """the 35 cases no model had seen before the final runs (P041 and up)."""
    return sorted(i for i in ids if int(i[1:]) >= 41)


# statistics

def mcnemar_exact(b: int, c: int) -> float:
    """two-sided exact mcnemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(pvalues: list[float]) -> list[float]:
    """holm-adjusted p-values, returned in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """paired comparison of two conditions; a and b map case id -> success."""
    if set(a) != set(b):
        raise ValueError(f"unmatched cases: {sorted(set(a) ^ set(b))}")
    ids = sorted(a)
    only_a = sum(a[i] and not b[i] for i in ids)
    only_b = sum(b[i] and not a[i] for i in ids)
    n = len(ids)
    return {"n": n, "both": sum(a[i] and b[i] for i in ids), "neither": sum(not a[i] and not b[i] for i in ids),
            "only_a": only_a, "only_b": only_b, "diff_pp": 100 * (only_b - only_a) / n if n else 0.0,
            "p": mcnemar_exact(only_a, only_b)}


def family(tests: list[dict]) -> list[dict]:
    """add holm-adjusted p-values and decisions to one family of tests."""
    for t, adj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = adj
        t["significant"] = adj < ALPHA
    return tests


# case-insensitive rescoring

def normalize_call(call: dict, schema: dict) -> dict:
    """copy of call with string enum values set to their unique case-insensitive match."""
    props = schema["parameters"].get("properties", {})
    out = copy.deepcopy(call)
    args = out.get("arguments")
    if not isinstance(args, dict):
        return out

    def fix(value, enum):
        if not isinstance(value, str) or value in enum:
            return value
        matches = [e for e in enum if isinstance(e, str) and e.lower() == value.lower()]
        return matches[0] if len(matches) == 1 else value

    for field, value in args.items():
        spec = props.get(field, {})
        if spec.get("enum"):
            args[field] = fix(value, spec["enum"])
        elif isinstance(value, list) and (spec.get("items") or {}).get("enum"):
            args[field] = [fix(v, spec["items"]["enum"]) for v in value]
    return out


def relaxed_episode(row: dict, schema: dict, check) -> tuple[str, int | None]:
    """walk recorded repairs in order; stop at the first relaxed schema-valid call.

    returns (status, repair attempt that ended the episode or None).
    attempt 0 is never scored; unparseable responses stay failed attempts.
    """
    for a in row["attempts"][1:]:
        if a["call"] is None:
            continue
        call = normalize_call(a["call"], schema)
        if not validate_call(call, schema):
            return ("recovered" if check(call) else "wrong_call"), a["attempt"]
    return "budget_exhausted", None


def relaxed_scratch(row: dict, schema: dict, check) -> bool:
    if row["call"] is None:
        return False
    call = normalize_call(row["call"], schema)
    return not validate_call(call, schema) and bool(check(call))


# loading and checks

def check_rows(rows: list[dict], ids: list[str], conditions: list[str], model: str, repair: bool) -> None:
    """fail unless every (case, condition) appears exactly once with the frozen settings."""
    seen = {}
    for r in rows:
        key = (r["case_id"], r["condition"])
        if key in seen:
            raise ValueError(f"duplicate episode {key}")
        seen[key] = r
        if r["case_id"] not in ids or r["condition"] not in conditions:
            raise ValueError(f"unexpected episode {key}")
        if r["model"] != model:
            raise ValueError(f"{key}: model {r['model']!r}, expected {model!r}")
        if r.get("synthetic"):
            raise ValueError(f"{key}: synthetic row")
        if r["status"] == "infra_error" or r.get("infra_error"):
            raise ValueError(f"{key}: infrastructure error")
        if repair and r["max_attempts"] != K:
            raise ValueError(f"{key}: retry limit {r['max_attempts']}, expected {K}")
    missing = [(i, c) for i in ids for c in conditions if (i, c) not in seen]
    if missing:
        raise ValueError(f"missing episodes {missing}")


def snapshots(rows: list[dict]) -> set[str]:
    out = set()
    for r in rows:
        responses = [a["raw_response"] for a in r["attempts"][1:]] if "attempts" in r else [r["raw_response"]]
        out.update(x["model"] for x in responses if x)
    return out


def load_final(root: Path = ROOT) -> dict:
    data, gts = {}, {}
    for schema, ds in SCHEMAS.items():
        cases = {c["case_id"]: c for c in load_cases(root / "data" / ds)}
        if sorted(cases) != EXPECTED_IDS:
            raise ValueError(f"{ds}: unexpected case ids")
        data[schema] = cases
        gts[schema] = load_ground_truth(root / "data" / ds)
    if gts["visible"] != gts["hidden"]:
        raise ValueError("visible and hidden ground truth differ")

    runs = {}
    for model, schema in SETTINGS:
        ds = SCHEMAS[schema]
        repair = load_jsonl(root / "results" / "real" / f"{ds}_{model}.jsonl")
        scratch = load_jsonl(root / "results" / "real" / f"{ds}_{model}_no_feedback.jsonl")
        check_rows(repair, EXPECTED_IDS, CONDITIONS, model, repair=True)
        check_rows(scratch, EXPECTED_IDS, [SCRATCH], model, repair=False)
        for r in repair + scratch:
            if r["error_type"] != data[schema][r["case_id"]]["error_type"]:
                raise ValueError(f"{model} {schema} {r['case_id']}: error type mismatch")
        snaps = snapshots(repair + scratch)
        if len(snaps) != 1 or not next(iter(snaps)).startswith(model + "-20"):
            raise ValueError(f"{model} {schema}: unexpected model snapshots {sorted(snaps)}")
        runs[(model, schema)] = {"repair": repair, "scratch": scratch, "snapshot": snaps.pop()}
    return {"cases": data, "ground_truth": gts["visible"], "runs": runs}


def outcomes(final: dict) -> dict:
    """per setting: condition -> case id -> strict and relaxed outcomes."""
    gt = final["ground_truth"]
    result = {}
    for (model, schema), run in final["runs"].items():
        cases = final["cases"][schema]
        table = {c: {} for c in CONDITIONS + [SCRATCH]}
        for r in run["repair"]:
            case = cases[r["case_id"]]
            full = case.get("validator_schema", case["function_schema"])
            status, at = relaxed_episode(r, full, make_checker(gt[r["case_id"]]))
            unchanged = all(a["call"] is None or normalize_call(a["call"], full) == a["call"]
                            for a in r["attempts"][1:])
            if unchanged and (status, at or r["repair_attempts"]) != (r["status"], r["repair_attempts"]):
                raise ValueError(f"{model} {schema} {r['case_id']} {r['condition']}: rescoring disagrees with log")
            strict = r["status"] == "recovered"
            table[r["condition"]][r["case_id"]] = {
                "error_type": r["error_type"], "strict": strict, "strict_r1": strict and r["repair_attempts"] == 1,
                "relaxed": status == "recovered", "relaxed_r1": status == "recovered" and at == 1,
                "status": r["status"], "relaxed_status": status}
        for r in run["scratch"]:
            case = cases[r["case_id"]]
            full = case.get("validator_schema", case["function_schema"])
            relaxed = relaxed_scratch(r, full, make_checker(gt[r["case_id"]]))
            strict = r["status"] == "correct"
            table[SCRATCH][r["case_id"]] = {
                "error_type": r["error_type"], "strict": strict, "strict_r1": strict,
                "relaxed": relaxed, "relaxed_r1": relaxed, "status": r["status"],
                "relaxed_status": "correct" if relaxed else r["status"]}
        result[(model, schema)] = table
    return result


def pairwise(table_by_setting: dict, key: str, ids: list[str]) -> list[dict]:
    tests = []
    for setting in SETTINGS:
        t = table_by_setting[setting]
        for a, b in PAIRS:
            res = compare({i: t[a][i][key] for i in ids}, {i: t[b][i][key] for i in ids})
            tests.append({"setting": setting, "a": a, "b": b, **res})
    return family(tests)


# report

def label(setting) -> str:
    model, schema = setting
    return f"{'GPT-4.1 mini' if model == 'gpt-4.1-mini' else 'GPT-4.1'} / {schema}"


def frac(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "0/0"


def pval(p: float) -> str:
    return f"{p:.6f}"


def count(t: dict, cond: str, key: str, ids: list[str]) -> int:
    return sum(t[cond][i][key] for i in ids)


def test_table(tests: list[dict]) -> list[str]:
    lines = ["| Setting | A vs. B | n | Both | Neither | Only A | Only B | B − A (pp) | p | Holm p | Significant |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for t in tests:
        lines.append(f"| {label(t['setting'])} | {t['a']} vs. {t['b']} | {t['n']} | {t['both']} | {t['neither']} | "
                     f"{t['only_a']} | {t['only_b']} | {t['diff_pp']:+.1f} | {pval(t['p'])} | {pval(t['p_holm'])} | "
                     f"{'yes' if t['significant'] else 'no'} |")
    return lines


def recovery_table(table_by_setting: dict, ids: list[str], scratch_key: str = "strict") -> list[str]:
    n = len(ids)
    lines = ["| Setting | Scratch (1 attempt) | Generic R@2 | Concise R@2 | Verbose R@2 | Generic R@1 | Concise R@1 | Verbose R@1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SETTINGS:
        t = table_by_setting[s]
        r2 = [frac(count(t, c, "strict", ids), n) for c in CONDITIONS]
        r1 = [frac(count(t, c, "strict_r1", ids), n) for c in CONDITIONS]
        lines.append(f"| {label(s)} | {frac(count(t, SCRATCH, scratch_key, ids), n)} | " + " | ".join(r2 + r1) + " |")
    return lines


def descriptive_section(final: dict) -> list[str]:
    lines = ["## 1. Descriptive metrics (strict scoring, all 65 cases)", "",
             "From `runner/analyze.py` `metrics()`, unchanged definitions. CA = checker-correct repair calls / repair "
             "attempts made; RSR = Recovery@2; FRR = Recovery@1; CMA counts unrecovered episodes as K + 1 = 3; "
             "schema validity is of the final call. Attempt 0 is never counted.", "",
             "| Setting | Condition | CA | RSR (R@2) | FRR (R@1) | CMA | Schema valid | Mean repair attempts |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in SETTINGS:
        rows = final["runs"][s]["repair"]
        for c in CONDITIONS:
            m = metrics([r for r in rows if r["condition"] == c], K)
            lines.append(f"| {label(s)} | {c} | {frac(*m['ca'])} | {frac(*m['rsr'])} | {frac(*m['recovery_at'][0])} | "
                         f"{m['censored_mean_attempts']:.3f} | {frac(*m['schema_valid'])} | "
                         f"{m['mean_repair_attempts']:.3f} ({m['repair_attempts_total']}) |")
    return lines + [""]


def error_type_section(final: dict, table: dict) -> list[str]:
    lines = ["## 5. By injected error type (descriptive only, no tests)", "",
             "Grouped by the error injected in attempt 0. Strict scoring. Scratch is the one-attempt baseline.", "",
             "| Setting | Injected error | n | Scratch | Generic R@2 | Concise R@2 | Verbose R@2 | Generic R@1 | Concise R@1 | Verbose R@1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SETTINGS:
        t = table[s]
        for et in ERROR_TYPES:
            ids = [i for i in EXPECTED_IDS if t["generic"][i]["error_type"] == et]
            n = len(ids)
            cells = [frac(count(t, SCRATCH, "strict", ids), n)]
            cells += [frac(count(t, c, "strict", ids), n) for c in CONDITIONS]
            cells += [frac(count(t, c, "strict_r1", ids), n) for c in CONDITIONS]
            lines.append(f"| {label(s)} | {et} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "Unrecovered repair episodes (strict): injected error vs. how the episode ended. "
              "\"Final call errors\" are the validator rules broken by the last recorded repair call.", "",
              "| Setting | Case | Injected error | Condition | Ended as | Final call errors |", "|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for r in sorted(final["runs"][s]["repair"], key=lambda r: (r["case_id"], CONDITIONS.index(r["condition"]))):
            if r["status"] == "recovered":
                continue
            last = r["attempts"][-1]
            errs = ", ".join(sorted({f"{e['rule']} ({e['field']})" if e["field"] else e["rule"]
                                     for e in last["schema_errors"]})) or "none (schema-valid, wrong answer)"
            lines.append(f"| {label(s)} | {r['case_id']} | {r['error_type']} | {r['condition']} | {r['status']} | {errs} |")
    return lines + [""]


def baseline_section(table: dict) -> list[str]:
    n = len(EXPECTED_IDS)
    lines = ["## 6. From-scratch baseline vs. repair Recovery@1", "",
             "Same scoring rule on both sides. The baseline gets no corrupted call and no feedback, so these "
             "differences describe task difficulty and unaided ability, not the causal effect of feedback. "
             "Differences are condition minus scratch, in percentage points.", "",
             "| Setting | Scoring | Scratch | Generic R@1 | Concise R@1 | Verbose R@1 | Generic − scratch | Concise − scratch | Verbose − scratch |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SETTINGS:
        t = table[s]
        for scoring, key in (("strict", "strict_r1"), ("case-insensitive", "relaxed_r1")):
            base = count(t, SCRATCH, key, EXPECTED_IDS)
            reps = [count(t, c, key, EXPECTED_IDS) for c in CONDITIONS]
            lines.append(f"| {label(s)} | {scoring} | {frac(base, n)} | " + " | ".join(frac(k, n) for k in reps) + " | "
                         + " | ".join(f"{100 * (k - base) / n:+.1f}" for k in reps) + " |")
    return lines + [""]


def sensitivity_section(table: dict, relaxed_tests: list[dict]) -> list[str]:
    n = len(EXPECTED_IDS)
    lines = ["## 3. Secondary robustness analysis: case-insensitive rescoring", "",
             "Retrospective rescoring of the recorded calls, not a new experiment. For each recorded repair, in order, "
             "a string enum value (or enum string inside a list) is replaced by its allowed value when exactly one "
             "allowed value matches it case-insensitively; nothing else is changed. The copy is validated against the "
             "full server-side schema; the first schema-valid call is checked against the ground truth and ends the "
             "episode, correct or not. Attempt 0 is not scored, and unparseable responses stay failed attempts. The "
             "baseline's single call is rescored the same way. This cannot show how the models would have behaved "
             "under a relaxed validator, since the feedback and retries would have differed.", "",
             "| Setting | Condition | Strict R@2 | Relaxed R@2 | Change | Strict R@1 | Relaxed R@1 | Change |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in SETTINGS:
        t = table[s]
        for c in [SCRATCH] + CONDITIONS:
            r2 = count(t, c, "strict", EXPECTED_IDS), count(t, c, "relaxed", EXPECTED_IDS)
            r1 = count(t, c, "strict_r1", EXPECTED_IDS), count(t, c, "relaxed_r1", EXPECTED_IDS)
            name = "scratch (1 attempt)" if c == SCRATCH else c
            lines.append(f"| {label(s)} | {name} | {frac(r2[0], n)} | {frac(r2[1], n)} | {r2[1] - r2[0]:+d} | "
                         f"{frac(r1[0], n)} | {frac(r1[1], n)} | {r1[1] - r1[0]:+d} |")
    lines += ["", "Episodes whose recovery or first-retry recovery changes:", "",
              "| Setting | Case | Condition | Strict | Relaxed | Strict R@1 | Relaxed R@1 |", "|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for c in [SCRATCH] + CONDITIONS:
            for i in EXPECTED_IDS:
                o = table[s][c][i]
                if o["strict"] != o["relaxed"] or o["strict_r1"] != o["relaxed_r1"]:
                    name = "scratch" if c == SCRATCH else c
                    lines.append(f"| {label(s)} | {i} | {name} | {o['status']} | {o['relaxed_status']} | "
                                 f"{'yes' if o['strict_r1'] else 'no'} | {'yes' if o['relaxed_r1'] else 'no'} |")
    lines += ["", "Pairwise exact McNemar tests on case-insensitive Recovery@2, own Holm family of 12 (secondary):", ""]
    return lines + test_table(relaxed_tests) + [""]


def new_cases_section(table: dict, new_tests: list[dict]) -> list[str]:
    ids = new_case_ids(EXPECTED_IDS)
    lines = ["## 4. The 35 previously unevaluated cases (P041–P076, without P049)", "",
             "No model had been run on these cases before the final runs. They are part of the same runs as the other "
             "30, so this is a subset of the same experiment, not an independent replication. Strict scoring.", ""]
    lines += recovery_table(table, ids)
    lines += ["", "Effect sizes (Recovery@2, percentage points):", "",
              "| Setting | Concise − generic | Verbose − generic | Verbose − concise | Concise and verbose ≥ generic |",
              "|---|---:|---:|---:|---|"]
    n = len(ids)
    for s in SETTINGS:
        k = {c: count(table[s], c, "strict", ids) for c in CONDITIONS}
        diffs = [100 * (k[b] - k[a]) / n for a, b in PAIRS]
        same = k["concise"] >= k["generic"] and k["verbose"] >= k["generic"]
        lines.append(f"| {label(s)} | {diffs[0]:+.1f} | {diffs[1]:+.1f} | {diffs[2]:+.1f} | {'yes' if same else 'no'} |")
    lines += ["", "Pairwise exact McNemar tests on strict Recovery@2 for these 35 cases, own exploratory Holm family of 12:", ""]
    return lines + test_table(new_tests) + [""]


def report(final: dict) -> str:
    table = outcomes(final)
    primary = pairwise(table, "strict", EXPECTED_IDS)
    relaxed = pairwise(table, "relaxed", EXPECTED_IDS)
    new = pairwise(table, "strict", new_case_ids(EXPECTED_IDS))
    snaps = ", ".join(f"`{final['runs'][(m, 'visible')]['snapshot']}`" for m in MODELS)
    types = ", ".join(f"{sum(c['error_type'] == et for c in final['cases']['visible'].values())} {et}"
                      for et in ERROR_TYPES)

    lines = ["# Final analysis", "",
             "Generated by `python runner/final_analysis.py` from the eight final result files in `results/real/` "
             "and the datasets `data/final_v1` and `data/final_v1_hidden`. Do not edit by hand.", "",
             "## Method", "",
             f"- Data: {len(EXPECTED_IDS)} cases ({types}), "
             f"2 models ({snaps}), 2 schema settings, 3 repair conditions plus a one-attempt from-scratch baseline. "
             f"{sum(len(r['repair']) for r in final['runs'].values())} repair and "
             f"{sum(len(r['scratch']) for r in final['runs'].values())} baseline episodes; checked before analysis for "
             "missing or duplicate episodes, synthetic rows, infrastructure errors, model identity and the retry limit (K = 2).",
             "- Primary outcome: strict (case-sensitive) Recovery@2.",
             "- Primary test: two-sided exact McNemar test (exact binomial on the discordant pairs), paired by case ID; "
             "p = 1 when there are no discordant pairs. Three comparisons (generic vs. concise, generic vs. verbose, "
             "concise vs. verbose) in each of the four model/schema settings. Settings are never pooled, because they "
             "reuse the same cases.",
             f"- Multiple comparisons: Holm correction across all 12 primary comparisons as one family; significant "
             f"if the Holm-adjusted p < {ALPHA}. The case-insensitive rescoring and the 35-case subset each form a "
             "separate family of 12.",
             "- This plan was fixed after a preliminary look at the results; it was not preregistered.",
             "- A non-significant difference is not evidence that two conditions are equivalent. Error-type and "
             "baseline comparisons are descriptive only.", ""]
    lines += descriptive_section(final)
    lines += ["## 2. Primary analysis: strict Recovery@2", ""]
    lines += recovery_table(table, EXPECTED_IDS)
    lines += ["", "Pairwise exact McNemar tests, Holm family of 12. B − A is the Recovery@2 difference in percentage points.", ""]
    lines += test_table(primary) + [""]
    lines += sensitivity_section(table, relaxed)
    lines += new_cases_section(table, new)
    lines += error_type_section(final, table)
    lines += baseline_section(table)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    text = report(load_final())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
