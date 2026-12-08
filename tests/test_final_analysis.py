"""Tests for the final statistical and sensitivity analysis. Offline; small hand-made inputs."""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "src"))

from final_analysis import (EXPECTED_IDS, check_rows, compare, holm, mcnemar_exact, new_case_ids,  # noqa: E402
                            normalize_call, relaxed_episode, relaxed_scratch)

SCHEMA = {
    "name": "find_events",
    "parameters": {
        "type": "object",
        "properties": {
            "genre": {"type": "string", "enum": ["Pop", "Rock"]},
            "mode": {"type": "string", "enum": ["fast", "Fast"]},  # ambiguous case-insensitively
            "city": {"type": "string"},
            "count": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string", "enum": ["War", "Economy"]}},
        },
        "required": ["genre", "city"],
        "additionalProperties": False,
    },
}


def call(**args):
    return {"name": "find_events", "arguments": args}


def episode(*calls):
    """repair row with attempt 0 plus the given repair calls (None = unparseable response)."""
    attempts = [{"attempt": 0, "call": call(genre="pop music", city="NYC")}]
    attempts += [{"attempt": k, "call": c} for k, c in enumerate(calls, 1)]
    return {"attempts": attempts}


def checker(expected):
    return lambda c: c["arguments"] == expected


def row(case_id, condition, **extra):
    r = {"case_id": case_id, "condition": condition, "model": "m", "synthetic": False,
         "status": "recovered", "infra_error": None, "max_attempts": 2}
    r.update(extra)
    return r


class TestMcNemar(unittest.TestCase):
    def test_zero_discordant(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)

    def test_one_sided_outcomes(self):
        self.assertEqual(mcnemar_exact(0, 9), 2 / 2 ** 9)
        self.assertEqual(mcnemar_exact(11, 0), 2 / 2 ** 11)
        self.assertEqual(mcnemar_exact(0, 1), 1.0)

    def test_asymmetric_and_symmetric(self):
        # b=1, c=5: 2 * (1 + 6) / 64
        self.assertAlmostEqual(mcnemar_exact(1, 5), 14 / 64)
        self.assertEqual(mcnemar_exact(1, 5), mcnemar_exact(5, 1))
        self.assertEqual(mcnemar_exact(3, 3), 1.0)


class TestHolm(unittest.TestCase):
    def test_order_and_values(self):
        for got, want in zip(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06]):
            self.assertAlmostEqual(got, want)

    def test_ties(self):
        adj = holm([0.01, 0.01, 0.5])
        self.assertEqual(adj[0], adj[1])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertEqual(adj[2], 0.5)

    def test_monotone_and_capped(self):
        p = [0.2, 0.001, 0.04, 0.9, 0.04, 1.0]
        adj = holm(p)
        ranked = [adj[i] for i in sorted(range(len(p)), key=lambda i: p[i])]
        self.assertEqual(ranked, sorted(ranked))
        self.assertTrue(all(a <= 1.0 for a in adj))
        self.assertTrue(all(a >= q for a, q in zip(adj, p)))
        self.assertEqual(holm([0.6, 0.7]), [1.0, 1.0])

    def test_single_and_empty(self):
        self.assertEqual(holm([0.03]), [0.03])
        self.assertEqual(holm([]), [])


class TestCompare(unittest.TestCase):
    def test_pairs_by_case_id_not_order(self):
        a = {"P1": True, "P2": False, "P3": True, "P4": False}
        b = {"P4": True, "P3": True, "P2": False, "P1": False}
        r = compare(a, b)
        self.assertEqual((r["n"], r["both"], r["neither"], r["only_a"], r["only_b"]), (4, 1, 1, 1, 1))
        self.assertEqual(r["diff_pp"], 0.0)
        self.assertEqual(compare(dict(reversed(list(a.items()))), b), r)

    def test_difference_is_b_minus_a(self):
        r = compare({"P1": False, "P2": False}, {"P1": True, "P2": False})
        self.assertEqual(r["diff_pp"], 50.0)

    def test_unmatched_cases_fail(self):
        with self.assertRaises(ValueError):
            compare({"P1": True}, {"P1": True, "P2": True})


class TestCheckRows(unittest.TestCase):
    IDS = ["P1", "P2"]
    CONDS = ["generic", "concise"]

    def full(self):
        return [row(i, c) for i in self.IDS for c in self.CONDS]

    def test_complete_rows_pass(self):
        check_rows(list(reversed(self.full())), self.IDS, self.CONDS, "m", repair=True)

    def test_missing_pair_fails(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            check_rows(self.full()[:-1], self.IDS, self.CONDS, "m", repair=True)

    def test_duplicate_pair_fails(self):
        rows = self.full() + [row("P1", "generic")]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_rows(rows, self.IDS, self.CONDS, "m", repair=True)

    def test_bad_rows_fail(self):
        for change in ({"synthetic": True}, {"status": "infra_error"}, {"model": "other"},
                       {"max_attempts": 3}, {"case_id": "P9"}):
            rows = self.full()
            rows[0] = {**rows[0], **change}
            with self.assertRaises(ValueError, msg=str(change)):
                check_rows(rows, self.IDS, self.CONDS, "m", repair=True)


class TestNormalize(unittest.TestCase):
    def test_capitalization_fixed(self):
        out = normalize_call(call(genre="pop", city="NYC"), SCHEMA)
        self.assertEqual(out["arguments"]["genre"], "Pop")

    def test_ambiguous_match_left_alone(self):
        out = normalize_call(call(genre="Pop", city="NYC", mode="FAST"), SCHEMA)
        self.assertEqual(out["arguments"]["mode"], "FAST")

    def test_non_matching_enum_left_alone(self):
        out = normalize_call(call(genre="pop music", city="NYC"), SCHEMA)
        self.assertEqual(out["arguments"]["genre"], "pop music")

    def test_non_enum_values_and_names_unchanged(self):
        original = {"name": "FIND_EVENTS", "arguments": {"genre": "Pop", "city": "nyc", "count": 3, "GENRE": "pop"}}
        out = normalize_call(original, SCHEMA)
        self.assertEqual(out, original)

    def test_enum_items_in_list(self):
        out = normalize_call(call(genre="Pop", city="NYC", tags=["war", "Economy", "peace"]), SCHEMA)
        self.assertEqual(out["arguments"]["tags"], ["War", "Economy", "peace"])

    def test_original_call_not_modified(self):
        original = call(genre="pop", city="NYC", tags=["war"])
        before = copy.deepcopy(original)
        normalize_call(original, SCHEMA)
        self.assertEqual(original, before)


class TestRelaxedEpisode(unittest.TestCase):
    GOOD = {"genre": "Pop", "city": "NYC"}

    def test_stops_at_first_relaxed_valid_call(self):
        # attempt 1 is right apart from case; attempt 2 adds an unrelated error and is never scored
        ep = episode(call(genre="pop", city="NYC"), call(genre="pop", city="NYC", count="x"))
        self.assertEqual(relaxed_episode(ep, SCHEMA, checker(self.GOOD)), ("recovered", 1))

    def test_continues_past_invalid_calls_in_order(self):
        ep = episode(call(genre="pop music", city="NYC"), call(genre="POP", city="NYC"))
        self.assertEqual(relaxed_episode(ep, SCHEMA, checker(self.GOOD)), ("recovered", 2))

    def test_schema_valid_but_wrong_ends_episode(self):
        ep = episode(call(genre="rock", city="NYC"), call(genre="Pop", city="NYC"))
        self.assertEqual(relaxed_episode(ep, SCHEMA, checker(self.GOOD)), ("wrong_call", 1))

    def test_attempt_zero_not_scored_and_parse_failures_kept(self):
        ep = episode(None, None)
        ep["attempts"][0]["call"] = call(genre="Pop", city="NYC")  # valid attempt 0 must be ignored
        self.assertEqual(relaxed_episode(ep, SCHEMA, checker(self.GOOD)), ("budget_exhausted", None))

    def test_logged_calls_not_modified(self):
        ep = episode(call(genre="pop", city="NYC"))
        before = copy.deepcopy(ep)
        relaxed_episode(ep, SCHEMA, checker(self.GOOD))
        self.assertEqual(ep, before)


class TestRelaxedScratch(unittest.TestCase):
    GOOD = {"genre": "Pop", "city": "NYC"}

    def test_capitalization_only_becomes_correct(self):
        self.assertTrue(relaxed_scratch({"call": call(genre="pop", city="NYC")}, SCHEMA, checker(self.GOOD)))

    def test_other_errors_stay_wrong(self):
        self.assertFalse(relaxed_scratch({"call": call(genre="pop")}, SCHEMA, checker(self.GOOD)))
        self.assertFalse(relaxed_scratch({"call": call(genre="rock", city="NYC")}, SCHEMA, checker(self.GOOD)))
        self.assertFalse(relaxed_scratch({"call": None}, SCHEMA, checker(self.GOOD)))


class TestCaseSelection(unittest.TestCase):
    def test_expected_ids(self):
        self.assertEqual(len(EXPECTED_IDS), 65)
        self.assertEqual((EXPECTED_IDS[0], EXPECTED_IDS[-1]), ("P011", "P076"))
        self.assertNotIn("P049", EXPECTED_IDS)

    def test_new_cases(self):
        new = new_case_ids(EXPECTED_IDS)
        self.assertEqual(len(new), 35)
        self.assertEqual((new[0], new[-1]), ("P041", "P076"))
        self.assertNotIn("P049", new)
        self.assertNotIn("P040", new)


if __name__ == "__main__":
    unittest.main()
