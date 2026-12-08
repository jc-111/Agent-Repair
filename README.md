# Agent-Repair

CS6180 final project: a small controlled study of whether structured error feedback helps LLMs repair broken tool calls.

Research questions:
1. **When** does structured feedback improve recovery from a failed tool call?
2. **How much** feedback is needed: is concise structured feedback enough, or does verbose feedback add anything?
3. **Why** does it help: by fixing arguments, by revealing API constraints the model can't see, or mostly by fixing formatting such as capitalization?

This is a measurement study, not a repair system.

## Layout
- `data/`: test cases and how they were built (see `data/README.md`)
- `src/`: shared tools: schema validator, BFCL answer checker, case builder, hidden-schema builder
- `runner/`: retry loop, feedback templates, OpenAI adapter, no-feedback baseline, metrics
- `tests/`: unit tests (offline, no API calls)
- `results/real/`: raw run logs; `results/failure_analysis.md`: qualitative failure analysis

## Experimental design

**Dataset** (`data/final_v1`, `data/final_v1_hidden`): 65 single-function cases from BFCL v4 `simple_python`: 22 missing required field, 22 wrong type, 21 invalid enum value. Each case is a correct BFCL call with exactly one field corrupted. Cases were chosen by a seeded script, and invalid near-miss values were written before any model was run on them. P011–P040 had been run before (`pilot_v2`), and P041–P076 had not. P049 was excluded before any run, because the BFCL checker rejects integers written without a decimal point. The design pilot (P001–P010) is not included. Details: `data/README.md`.

**Schema visibility.** Both settings use the same questions, corrupted calls, ground truth and server-side validator.
- *Visible:* the model sees the full function schema.
- *Hidden:* the model sees function and parameter descriptions and any defaults, but no types, enum lists or required list. Some constraints can still be inferred from descriptions and defaults, so this is not a "no schema" setting. Calls are still validated against the full schema.

**Conditions.** Every case runs under all conditions with the same model and retry budget:
- *Generic:* always `Tool call failed. Please try again.`
- *Concise:* field-level facts, e.g. `Wrong type. Field: base. Expected: integer. Received: "five" (string).`
- *Verbose:* the same facts in full sentences, e.g. `The field "base" has an incorrect data type. The function schema requires an integer, but the current call provides "five", which is a string.`
- *No-feedback baseline:* one call from scratch, with no corrupted call and no feedback. It measures task difficulty and what the model can do unaided. It is not a control for the effect of feedback; the controlled comparison is generic vs. concise vs. verbose.

Concise and verbose feedback are built from the same validation errors and differ only in wording. Feedback comes from validating the call against the full server-side schema, never from ground truth or the answer checker. In the hidden setting this means structured feedback can state types and allowed values that the model wasn't shown, and that is intended.

**Retry and stopping rules.**
- Attempt 0 is the injected corrupted call, and it is not counted as a model attempt. At most K = 2 repair attempts follow (`MAX_ATTEMPTS` in `runner/retry.py`).
- The first schema-valid call is checked against the ground truth and ends the episode, whether it is correct or not. A schema-valid but wrong call is a failure.
- A response with no tool call, several tool calls or malformed arguments uses up an attempt.
- Infrastructure (API) errors are recorded separately. There were none in the final runs.
- Validation is strict and case-sensitive. This is the primary scoring rule.

**Model call settings:** OpenAI Chat Completions, `temperature=0`, `tool_choice="required"`, `parallel_tool_calls=False`, no strict schema mode, no SDK retries. Conversation history is kept across retries, and feedback is returned as the tool result.

**Models** (snapshots recorded in every logged response): `gpt-4.1-mini-2025-04-14`, `gpt-4.1-2025-04-14`.

## Metrics (`runner/analyze.py`)

Computed over eligible episodes (no infrastructure error). Attempt 0 is never counted.
- **Correction Accuracy (CA):** checker-correct repair calls / repair attempts made.
- **Recovery Rate (RSR) = Recovery@2:** episodes that pass the answer checker within K repairs.
- **Recovery@1 (FRR):** episodes that pass on the first repair. Comparisons with the one-attempt baseline use Recovery@1.
- **Censored Mean Attempts (CMA):** repair attempts until recovery, with unrecovered episodes counted as K + 1 = 3.
- Supplementary: schema validity of the final call, and the actual number of repair attempts.

## Reproducing

Setup (Python 3.10+, tested with 3.11; PowerShell shown):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Offline tests:

    python tests/test_runner.py
    python tests/test_hidden.py
    python tests/test_baseline.py

Recompute metrics from a results file (offline):

    python runner/analyze.py results/real/final_v1_hidden_gpt-4.1.jsonl

Rerun an experiment. This needs `OPENAI_API_KEY`, costs money, and refuses to overwrite an existing results file:

    python runner/run_experiment.py --data data/final_v1_hidden --model gpt-4.1
    python runner/baseline_no_feedback.py --data data/final_v1_hidden --model gpt-4.1

Reruns at temperature 0 are not guaranteed to produce the same outputs.

## Results

Final runs, 1,040 episodes, in `results/real/`:

| Setting | Repair (generic, concise, verbose) | No-feedback baseline |
|---|---|---|
| GPT-4.1 mini, visible | `final_v1_gpt-4.1-mini.jsonl` | `final_v1_gpt-4.1-mini_no_feedback.jsonl` |
| GPT-4.1 mini, hidden | `final_v1_hidden_gpt-4.1-mini.jsonl` | `final_v1_hidden_gpt-4.1-mini_no_feedback.jsonl` |
| GPT-4.1, visible | `final_v1_gpt-4.1.jsonl` | `final_v1_gpt-4.1_no_feedback.jsonl` |
| GPT-4.1, hidden | `final_v1_hidden_gpt-4.1.jsonl` | `final_v1_hidden_gpt-4.1_no_feedback.jsonl` |

All other files in `results/real/` are pilot records: `pilot_*` and `sample_*`, some with older settings (3 repair attempts, `Tool call failed.`, `tool_choice="auto"`). They are not part of the final analysis.

Recovered cases out of 65, strict scoring. Repair conditions show Recovery@2 and Recovery@1; the baseline has one attempt.

| Model / schema | From scratch | Generic R@2 (R@1) | Concise R@2 (R@1) | Verbose R@2 (R@1) |
|---|---:|---:|---:|---:|
| GPT-4.1 mini / visible | 62 | 64 (64) | 65 (65) | 65 (65) |
| GPT-4.1 mini / hidden | 52 | 56 (54) | 65 (65) | 65 (65) |
| GPT-4.1 / visible | 61 | 64 (64) | 65 (65) | 65 (65) |
| GPT-4.1 / hidden | 49 | 54 (52) | 65 (64) | 65 (64) |

Observed findings (descriptive; see the statistical analysis section):
- The visible schema shows a ceiling effect: every feedback condition recovers 64 or 65 cases.
- With the hidden schema, generic feedback leaves 9 (mini) and 11 (GPT-4.1) cases unrecovered, and concise and verbose recover all 65. Most of the gap is in invalid-enum cases: generic recovers 13 of 21 for both models.
- Concise and verbose reach the same final recovery in all four settings. Verbose feedback gave no observed additional benefit. Because both are at the ceiling, this is not evidence that the two formats are equivalent.
- The same pattern appears in the 35 cases (P041–P076) that no model had been run on before.
- The logged failures explain why: capitalization-only enum mismatches, vocabulary that can't be inferred from the visible schema, changes to arguments that were already correct, and dropped arguments. See `results/failure_analysis.md`.

## Statistical analysis (pending)

The formal analysis script is still to be added:
- exact McNemar tests for generic vs. concise, generic vs. verbose and concise vs. verbose, with Holm correction;
- a case-insensitive sensitivity analysis;
- all 65 cases and the 35 new cases reported separately, overall and by error type;
- comparisons with the baseline on Recovery@1.

The proposed primary outcome is strict Recovery@2. The Holm comparison family is still to be agreed. Cases are paired across conditions, and the four model/schema settings reuse the same cases, so they are not independent samples. Until that script is added, no significance claims are made here.

## Limitations

- **Controlled injection:** each corrupted call differs from a correct call in exactly one field. Results describe recovery from single-field errors, not from arbitrary agent failures.
- **Ceiling and sample size:** the visible setting and both structured conditions are near or at 100%, and n = 65. Small differences can't be resolved.
- **Strict scoring:** case-sensitive validation measures API contract compliance and also counts some semantically right repairs as failures (e.g. `"basketball"` vs. `"Basketball"`). A case-insensitive rescoring of the recorded attempts is pending (see Statistical analysis). Because it is applied afterwards, it can't show how the model would have behaved under a relaxed validator.
- **Benchmark answers:** some BFCL accepted answers miss reasonable alternatives (P035: `"Los Angeles Lakers"` rejected) or accept several values the question doesn't decide between (P036: any region). Ground truth was not changed after the results were seen.
- **Baseline:** the from-scratch baseline shows task difficulty. It doesn't isolate the causal effect of feedback.
- **Cost:** token usage was not recorded. Concise feedback is shorter than verbose, but no measured token or cost saving is claimed.
- **Scope:** two OpenAI models, one temperature, single-function calls.
