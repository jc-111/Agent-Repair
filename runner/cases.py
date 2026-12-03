"""Load test cases and ground truth separately, and build the hidden correctness check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bfcl_match import check_call  # noqa: E402


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cases(data_dir) -> list[dict]:
    return load_jsonl(Path(data_dir) / "test_cases.jsonl")


def load_ground_truth(data_dir) -> dict[str, dict]:
    return {g["case_id"]: g for g in load_jsonl(Path(data_dir) / "ground_truth.jsonl")}


def make_checker(gt: dict):
    # only a bool leaves here: check_call messages contain the correct values
    def check(call: dict) -> bool:
        return bool(check_call(call, gt["bfcl_function"], gt["acceptable"])["valid"])
    return check
