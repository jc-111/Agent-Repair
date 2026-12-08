# CS6180 Tool-Call Recovery: Dataset

Corrupted function-call test cases built from BFCL, plus the shared tools both halves of the project use.

**Start here: the final results use only final_v1 and final_v1_hidden. The sample and pilot_\* folders are earlier versions, kept for the tests and to show how the design developed.**

## What's here

| Path | What it is |
|---|---|
| `data/sample/test_cases.jsonl` | **What the model sees.** One case per line. |
| `data/sample/ground_truth.jsonl` | **Hidden from the model.** Correct answers and injection notes. Join on `case_id`. |
| `data/sample/check_report.json` | Result of every data check for every case, plus any excluded cases and why. |
| `data/sample/spec.json` | Exactly which cases were built and how the broken field was chosen. |
| `src/schema_tools.py` | **Shared validator.** Converts BFCL schemas to JSON Schema and returns structured errors for feedback. |
| `src/bfcl_match.py` | **Answer checker.** A trimmed port of BFCL's Python checker, used as the success test. |
| `src/build_cases.py` | Builds cases from a spec and runs every check. |
| `src/sample_cases.py` | Picks which BFCL entries become cases, with a fixed seed, and lists reserves. |
| `data/pilot_v1/` | **Pilot set: 10 cases** (same files as `data/sample/`, plus `reserves.json`). |

Current contents:
- **sample**: 1 case (P001), used for the end-to-end test
- **pilot_v1**: 10 cases, frozen on 2026-11-30
- **pilot_v2**: 30 cases (P011–P040), see "Fresh batch" below
- **final_v1**: 65 cases (P011–P076 without P049), see "Final test set" below

`pilot_v1`, `pilot_v2` and `final_v1` each have a `_hidden` copy.

| Error type | Pilot cases |
|---|---|
| missing_required | P001–P004 (4) |
| wrong_type | P005–P007 (3) |
| invalid_enum | P008–P010 (3) |

P001 in the pilot is identical to the sample case.

## Source data

- BFCL v4, category `simple_python` (400 single-function Python questions)
- gorilla repo commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`
- Files: `bfcl_eval/data/BFCL_v4_simple_python.json` and `bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json`

## Record format

**test_cases.jsonl** (model-visible, exactly these fields)

- `case_id`: e.g. `P001`
- `bfcl_id`: e.g. `simple_python_0`
- `error_type`: `missing_required` | `wrong_type` | `invalid_enum`
- `query`: the user's question
- `function_schema`: OpenAI-ready function definition (`name`, `description`, `parameters` as JSON Schema)
- `corrupted_call`: `{"name": ..., "arguments": {...}}`. `arguments` is a dict; the runner should `json.dumps` it for the OpenAI API.

**ground_truth.jsonl** (hidden)

- `acceptable`: BFCL ground truth, a list of acceptable values per field. `""` in a list means the field may be left out.
- `original_call`: the correct call the corruption was made from
- `injected_field`, `violated_rule`, `injected_value`: what was broken and how
- `original_name`: BFCL function name before dots became underscores
- `bfcl_function`: the original BFCL definition (BFCL type names), needed by the answer checker
- `selection`: how the broken field was chosen (manual, or seeded random with the list of options)

## How cases are built

1. **Original call:** the first acceptable value for each field. Optional fields are left out when `""` is acceptable.
2. **One broken field per case:**
   - `missing_required`: remove one required field whose value is stated in the question.
   - `wrong_type`: fixed swap list. Number → text (`5` → `"5"`), true/false → text, text → one-item list, one-item list → its item. Never integer ↔ decimal.
   - `invalid_enum`: a hand-picked near-miss that is still wrong after BFCL's case and punctuation normalisation.
3. **Field choice:** manual when the spec names it, otherwise seeded random (`--seed`, default 6180).

## Hidden-constraint variant (`data/pilot_v1_hidden/`)

Same 10 cases and answers as `pilot_v1`, built with `src/hide_constraints.py`.

- `function_schema` (what the model sees): function name, function description, parameter descriptions and any `default` values. No types, allowed-value lists or required list.
- `validator_schema` (runner only, never sent to the model): the full `pilot_v1` schema. The runner validates calls and builds feedback from it.

Purpose: in `pilot_v1` the model can read every rule from the schema, so all three feedback styles hit 100%. Here the server is stricter than the documentation, so structured feedback can carry information the model doesn't have.

Description hints that stay visible: P008 `user_ratings` ("Default is 'low'") and P010 `unit` ("Default is meter").

## Fresh batch (`data/pilot_v2/` and `data/pilot_v2_hidden/`)

30 new cases (P011–P040), built to check whether the hidden-constraint result holds on questions that weren't used to design it.

- **Selection:** the same seed (6180), excluding the 10 BFCL entries in `pilot_v1`. 10 cases per error type. None of the 30 questions were hand-picked. Reserves are in `pilot_v2/reserves.json` (none used).
- **Wrong type** now includes text → list swaps (e.g. `"Zelda"` → `["Zelda"]`) as well as numbers written as text.
- **Invalid value:** near-miss values follow one rule, a natural variant of the correct value (synonym, plural or singular form, short form, or extra word), and must still be wrong after BFCL normalisation. Each one's reason is in `spec.json` (`bad_value_note`).
- **`allowed_value_in_question`** (in `spec.json`, invalid-value cases only): whether a correct value appears word-for-word in the question. Recorded as a factor for analysis, not used to filter. 8 of 10 are true.
- `pilot_v2_hidden/` is built from `pilot_v2` with `src/hide_constraints.py`. Several descriptions mention allowed values (listed in its `check_report.json`); they stay visible, as in real API docs.

## Final test set (`data/final_v1/` and `data/final_v1_hidden/`)

65 cases: the 30 from `pilot_v2`, copied unchanged, plus 35 new ones. The design pilot (`pilot_v1`, P001–P010) is not included.

| Error type | From pilot_v2 | New | Total |
|---|---|---|---|
| missing_required | P011–P020 (10) | P053–P064 (12) | 22 |
| wrong_type | P021–P030 (10) | P065–P076 (12) | 22 |
| invalid_enum | P031–P040 (10) | P041–P052 without P049 (11) | 21 |

- **Size:** set by the invalid-value type. After the 40 entries already used, only 12 of the 26 eligible entries were left (13 used as invalid-value cases, and `simple_python_236` used as missing-field case P018). All 12 were taken, and the other two types were matched to that number.
- **Selection:** same script, rules and seed (6180), excluding the 40 used entries. Invalid value is drawn first so the other types can't use up its entries.
- **Near-miss values:** same rule as `pilot_v2`, chosen before any model was run on the new cases. Reasons are in `spec.json`. `allowed_value_in_question` is false for P036, P040, P043 and P050.
- **Excluded: P049** (`simple_python_87`, sort `[5, 3, 4, 1, 2]`). BFCL's answer check accepts only `[5.0, 3.0, ...]`, so a correct repair written as `[5, 3, ...]` would be marked wrong under every feedback style. It fails the check `whole_decimals_accepted_as_integers`, added while building this set and before any model was run on the new cases. All of P001–P040 pass it. There was no invalid-value reserve left to replace it. It is logged in `check_report.json`.
- **Results already seen:** GPT-4.1 mini was run on P011–P040 before this set was built. The new cases (P041 and up) had not been run on any model.
- **Defaults stay visible in the hidden copy:** where BFCL gives a field a `default` value, the model still sees it (8 fields in 7 cases). Only one is on a broken field (P045 `sort_by`, default `chronological`), and it is not the correct answer.

Commands (`<data>` = `<gorilla>/berkeley-function-call-leaderboard/bfcl_eval/data`):
```bash
python src/sample_cases.py --bfcl-dir <data> --out spec_draft.json \
    --counts invalid_enum=12 missing_required=12 wrong_type=12 --reserves 3 --start-id 41 \
    --exclude $(python -c "import json; print(*[c['bfcl_id'] for d in ('pilot_v1','pilot_v2') for c in json.load(open(f'data/{d}/spec.json'))])")
# fill in the near-miss values, put the pilot_v2 spec in front, save as data/final_v1/spec.json
python src/build_cases.py --spec data/final_v1/spec.json --bfcl-dir <data> --out data/final_v1
python src/hide_constraints.py --src data/final_v1 --out data/final_v1_hidden
```

## How BFCL entries are chosen (`sample_cases.py`)

1. **Eligible entries:** single-function `simple_python` entries whose fields are all plain types (text, whole number, decimal, true/false, or a list of those). The original call must pass both the schema and the answer check, and at least one field must qualify for the error type. For `invalid_enum`, the allowed values must stay distinct after BFCL's normalisation.
2. **Seeded pick:** for each error type, the eligible entries are shuffled with seed 6180 and the first N unused ones are taken. The broken field is picked with the same seed.
3. **Reserves:** the next 3 entries per type are written to `reserves.json` in advance. They're used in that order only if a chosen case fails a check, and each use is logged. (Pilot v1 used none.)
4. **Near-miss values** for `invalid_enum` are hand-picked and recorded with a short reason in `spec.json` (`bad_value_note`).

Pilot v1 eligible pool sizes: missing_required 375, wrong_type 380, invalid_enum 26. Invalid-value cases are limited by BFCL itself.

Pilot v1 command:
```bash
python src/sample_cases.py --bfcl-dir <data> --out data/pilot_v1/spec_draft.json \
    --counts missing_required=3 wrong_type=3 invalid_enum=3 --reserves 3 \
    --exclude simple_python_0 --start-id 2
```
P001 (simple_python_0) was added by hand as the agreed sample case. Near-miss values were then filled in, and the result was saved as `spec.json`.

## Checks every case must pass (otherwise excluded and logged)

- Function name is valid for OpenAI
- Original call passes the schema and matches the ground truth
- Original call still matches when whole decimals are written as integers (`5.0` → `5`), since JSON treats them as the same number (added with `final_v1`)
- Corrupted call fails the schema with exactly one error, on the intended field and rule
- Corrupted call fails the ground-truth check
- Exactly one field differs between the original and corrupted calls
- Missing field: the correct value appears in the question
- Invalid enum: the bad value is still wrong after BFCL normalisation
- `test_cases.jsonl` has only the model-visible fields

## Using the shared tools (runner side)

```python
import sys; sys.path.insert(0, "src")
from schema_tools import validate_call
from bfcl_match import check_call

# hidden datasets: validate against case["validator_schema"], not the visible schema
errors = validate_call(model_call, case.get("validator_schema", case["function_schema"]))   # [] = schema-valid
# each error: {"field", "rule", "expected_type", "allowed_values",
#              "received_type", "received_value", "message"}
# received_* describe what the model sent (both None for a missing field)
# rule: missing_required | wrong_type | invalid_enum | unexpected_field | wrong_function | other

correct = check_call(model_call, gt["bfcl_function"], gt["acceptable"])["valid"]
```

Notes on the validator:
- Extra arguments are flagged (`unexpected_field`), matching the rule that extra arguments = failure.
- Integers are strict: `5.0` and `"5"` are not integers. This matches BFCL's checker.
- Errors never use ground truth. `expected_type` and `allowed_values` come from the schema passed to `validate_call`, which is the full server-side schema (`validator_schema` in hidden datasets). In the hidden setting they can therefore state rules the model was not shown. For an invalid or missing enum field, `allowed_values` lists every allowed value, so the correct one is among them. `received_type` and `received_value` come from the model's own call.
- `received_type` uses JSON type names: `string`, `integer`, `number`, `boolean`, `array`, `object`, `null`.

## Setup

Needs Python 3.10+ and **jsonschema 4.x**. Some systems ship jsonschema 3.x, which won't work. Use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Rebuilding

```bash
python src/build_cases.py --spec data/sample/spec.json \
    --bfcl-dir <gorilla>/berkeley-function-call-leaderboard/bfcl_eval/data --out data/sample
```

## Rules

- A frozen data folder is never edited after results are seen. Fixes go in a new version (`pilot_v2`) with a note on what changed.
- Excluded cases stay listed in `check_report.json`. They are never silently replaced.

## Attribution

`src/bfcl_match.py` is adapted from BFCL's `ast_checker.py` (gorilla, Apache License 2.0). The logic is unchanged apart from removing the Java/JS branches and adapting the input format. On 2,000 random test calls it gave the same verdict as the original every time.
