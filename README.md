# Agent-Repair

Agent-Repair studies how LLM agents recover from failed tool calls. It has two parts:

1. **[Research study](#part-1-research-study)** (CS6180 final project). This is a controlled experiment on whether structured error feedback helps LLMs repair broken tool calls. It uses 65 BFCL cases, two OpenAI models and a visible and a hidden schema setting, with 1,040 episodes in total.
2. **[Agent reliability application](#part-2-agent-reliability-application)** (`agent_app/`). This is a small customer-support agent that reuses the study's validator and feedback code. Every tool call is checked before it runs, rejected calls get structured feedback and a bounded number of repairs, and duplicate writes are blocked. Each run is logged as a trace, and a viewer displays the traces. Full documentation is in [`agent_app/README.md`](agent_app/README.md).

The application is built on the research code but does not change it. `src/`, `runner/`, `data/` and `results/` are as they were at the end of the study, and the analysis still reproduces from them.

**At a glance** (details and caveats in each part):

| | What was measured | Result |
|---|---|---|
| Research | Recovery of injected single-call errors, hidden schema, strict scoring | Concise and verbose feedback recovered 65/65 cases for both models, against 56/65 (GPT-4.1 mini) and 54/65 (GPT-4.1) for a generic error message. Holm-adjusted p = 0.039 and 0.012. |
| Research | Same, visible schema | No significant difference: every feedback condition recovered 64 or 65 of 65. |
| Application | 12 end-to-end support tasks, `gpt-4.1-mini`, one run per task | Task success 11/12 with the full schema and 12/12 with descriptions only. There were no rejected calls with the full schema. With descriptions only, 6 calls were rejected and all 6 became valid on the first repair. |

## Architecture

```mermaid
flowchart LR
  subgraph study["Research study (unchanged)"]
    D["data/<br/>BFCL cases"] --> R["runner/<br/>retry loop, conditions"]
    R --> RES["results/<br/>logs and analysis"]
  end
  subgraph shared["Shared components"]
    V["src/schema_tools<br/>validate_call"]
    F["runner/feedback<br/>structured feedback"]
  end
  subgraph app["agent_app/ (application)"]
    API["FastAPI<br/>/api/runs"] --> C["controller<br/>bounded agent loop"]
    C <--> M["model<br/>OpenAI or scripted"]
    C --> G["recovery layer<br/>validate, feedback,<br/>repair budget, write guard"]
    G -->|valid calls only| T["support tools"]
    T --> DB[("SQLite sandbox")]
    C --> TR[("JSONL traces")] --> UI["trace viewer"]
  end
  V --> R
  F --> R
  V --> G
  F --> G
```

## Layout
- `data/`: test cases and how they were built (see `data/README.md`)
- `src/`: shared tools: schema validator, BFCL answer checker, case builder, hidden-schema builder
- `runner/`: retry loop, feedback templates, OpenAI adapter, no-feedback baseline, metrics, final statistical analysis (`final_analysis.py`)
- `tests/`: unit tests for the study (offline, no API calls)
- `results/real/`: raw run logs
- `results/final_analysis/summary.md`: generated statistical and sensitivity report
- `results/failure_analysis.md`: qualitative failure analysis
- `results/final_analysis/results.md`: short version with the four tables used in the report
- `results/figures/`: report figures (`runner/make_figures.py`)
- `runner/collateral_changes.py`: counts runs where a retry touched a field that wasn't broken
- `agent_app/`: the application: recovery layer, support tools, API, trace viewer, evaluation, tests ([README](agent_app/README.md))
- `requirements.txt` (study) and `requirements-app.txt` (application): separate dependency sets
- `Dockerfile`: container for the application (not yet verified; see below)
- `assets/`: images used in this README

# Part 1: Research study

A small controlled study of whether structured error feedback helps LLMs repair broken tool calls.

Research questions:
1. **When** does structured feedback improve recovery from a failed tool call?
2. **How much** feedback is needed: is concise structured feedback enough, or does verbose feedback add anything?
3. **Why** does it help: by fixing arguments, by revealing API constraints the model can't see, or mostly by fixing formatting such as capitalization?

The study is a measurement, not a repair system. Part 2 applies its components in an agent.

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
    python tests/test_final_analysis.py

Reproduce the full statistical and sensitivity analysis (offline; checks the eight final files, then rewrites `results/final_analysis/summary.md`):

    python runner/final_analysis.py

Metrics for a single results file (offline):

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
- The same direction appears in the 35 cases (P041–P076) that no model had been run on before.
- The logged failures explain why: capitalization-only enum mismatches, vocabulary that can't be inferred from the visible schema, changes to arguments that were already correct, and dropped arguments. See `results/failure_analysis.md`.

## Statistical analysis

All tables, including those not repeated here, are in `results/final_analysis/summary.md`, generated by `python runner/final_analysis.py`.

**Method**
- Primary outcome: strict (case-sensitive) Recovery@2.
- Test: two-sided exact McNemar test, paired by case ID, for generic vs. concise, generic vs. verbose and concise vs. verbose in each of the four model/schema settings. Settings are never pooled, because they reuse the same cases.
- Multiple comparisons: Holm correction across all 12 primary comparisons as one family, alpha = 0.05.
- The plan was finalized after a preliminary look at the results. It was not preregistered.
- The case-insensitive rescoring and the 35-case subset are each tested as a separate Holm family of 12. Error-type and baseline comparisons are descriptive only.

**Findings**
- **Hidden schema, strict scoring:** concise and verbose each significantly outperform generic feedback for both models.
  - GPT-4.1 mini: +13.8 percentage points (56 → 65 of 65), Holm-adjusted p = 0.0390625.
  - GPT-4.1: +16.9 points (54 → 65), adjusted p = 0.01171875.

  In both models every case that differs favours the structured condition.
- **Visible schema:** generic vs. concise and generic vs. verbose differ by one case (+1.5 points), not significant (adjusted p = 1). The improvement is larger in the hidden setting descriptively, but no formal interaction test was performed.
- **Concise vs. verbose:** identical final recovery outcomes in all four settings (no differing cases). This does not establish equivalence.
- **Case-insensitive rescoring (secondary):** the improvement over generic stays positive in the hidden setting, but neither model is significant after Holm correction.
  - GPT-4.1 mini: +9.2 points, adjusted p = 0.3125.
  - GPT-4.1: +12.3 points, adjusted p = 0.09375.

  Generic recovery rises from 56 to 59 (mini) and from 54 to 57 (GPT-4.1), through P018, P032, P042 and P046. Concise and verbose are unchanged. Part of the strict difference therefore depends on enum capitalization.
- **35 previously unevaluated cases (exploratory):**
  - Hidden-schema generic recovers 31/35 (mini) and 29/35 (GPT-4.1); concise and verbose recover 35/35. That is +11.4 and +17.1 points, the same direction as in all 65 cases.
  - In this subset's own Holm family nothing is significant (adjusted p = 1.0 and 0.375).
  - These cases come from the same runs, so they do not provide statistically significant independent confirmation.
- **By injected error type (all 65 cases, descriptive):** the hidden-schema gap comes mostly from invalid-enum cases.
  - Invalid enum: generic recovers 13/21 for both models, concise and verbose 21/21.
  - Missing required field: generic recovers 21/22 (mini) and 20/22 (GPT-4.1).
  - Wrong type: generic recovers 22/22 (mini) and 21/22 (GPT-4.1).
  - The report also lists, for each unrecovered episode, the injected error alongside the errors left in the final repair call.
- **From-scratch baseline (descriptive, Recovery@1, same scoring on both sides):**
  - Hidden-schema from-scratch recovery is 52/65 (mini) and 49/65 (GPT-4.1) strict, and 56/65 and 53/65 case-insensitive.
  - This shows how hard the tasks are without a corrupted call or feedback. It is not used to estimate the causal effect of feedback.

## Limitations

- **Controlled injection:** each corrupted call differs from a correct call in exactly one field. Results describe recovery from single-field errors, not from arbitrary agent failures.
- **Ceiling and sample size:** the visible setting and both structured conditions are near or at 100%, and n = 65. Small differences can't be resolved.
- **Strict scoring:** case-sensitive validation measures API contract compliance and also counts some semantically right repairs as failures (e.g. `"basketball"` vs. `"Basketball"`). The case-insensitive rescoring (see Statistical analysis) is applied to the recorded attempts afterwards. It can't show how the model would have behaved under a relaxed validator, with different feedback and retries.
- **Benchmark answers:** some BFCL accepted answers miss reasonable alternatives (P035: `"Los Angeles Lakers"` rejected) or accept several values the question doesn't decide between (P036: any region). Ground truth was not changed after the results were seen.
- **Baseline:** the from-scratch baseline shows task difficulty. It doesn't isolate the causal effect of feedback.
- **Cost:** token usage was not recorded. Concise feedback is shorter than verbose, but no measured token or cost saving is claimed.
- **Scope:** two OpenAI models, one temperature, single-function calls.

# Part 2: Agent reliability application

`agent_app/` turns the study's validation and feedback code into a reliability layer for a working agent. A customer-support agent looks up customers and orders, opens tickets and cancels orders in a local SQLite sandbox with made-up data. No external system is written to.

![Trace viewer: a ticket call with two invalid enum values is rejected before execution, the structured feedback is shown, and the repaired call is executed](assets/trace-viewer.png)

*The trace viewer running the scripted `repaired_enum` scenario. The model responses in this scenario are scripted. Validation, feedback, the database write and the trace are real.*

**What the application does:**
- **Validation before execution.** Every tool call is checked with `src/schema_tools.validate_call`. Rejected calls are not executed, and the model receives the study's concise feedback (`runner/feedback.py`).
- **Bounded recovery.** The model gets at most 2 repair attempts after a rejected call, the same budget as the study, and at most 10 model calls per run. Every run ends with a named status: `completed`, `failed_validation`, `step_limit`, `tool_failure` or `model_error`.
- **Business rules, kept separate.** A valid call that the domain refuses (another customer's order, a shipped order) is returned to the model and counted on its own, not as a validation failure.
- **Duplicate-write protection.** Writes use idempotency keys stored in the same transaction as the write. Each write tool has a per-run limit, and a replayed API request returns the stored run.
- **Observability.** Each run is one JSON trace: rejected calls with their errors and feedback, repairs, tool results, latency and token usage. A small viewer displays them.

**Evaluation** (`python -m agent_app.evaluate`). The agent ran 12 end-to-end tasks with `gpt-4.1-mini`, one run per task and schema view, on 2026-12-20. Success means a completed run with the expected final database state and answer.

| | Full schema | Descriptions only |
|---|---:|---:|
| Task success | 11/12 | 12/12 |
| Runs with a rejected call | 0/12 | 5/12 |
| Rejected calls / made valid on the first repair | 0 / n/a | 6 / 6 |
| Business-rule refusals | 2 | 2 |
| Duplicate writes replayed or blocked | 0 | 0 |
| Latency per task, median / max | 3.9 s / 5.6 s | 3.5 s / 7.0 s |

How to read these numbers:
- **Three different outcomes.** Tool-call recovery (an invalid call became valid), business-rule enforcement and task success are measured separately. Recovery does not imply success.
- **The one failure was a semantic error.** In T12 the model sent a valid call that cancelled the right order with the wrong reason. Schema validation cannot detect this, and the call was executed.
- **Duplicate-write protection was not exercised.** The model never repeated a write. That protection is demonstrated by the automated tests and the scripted `duplicate_write` scenario, not by this evaluation.
- **Small and not comparative.** This is a single model with 24 runs, on tasks written by the author, with no generic-feedback baseline. It shows the layer working on these tasks. It does not show that the study's findings carry over to multi-step agents.

Raw traces and the full table are in `agent_app/eval_results/`.

**Quick start** (Windows, PowerShell, separate environment from the study):

    python -m venv .venv-app
    .venv-app\Scripts\Activate.ps1
    pip install -r requirements-app.txt
    uvicorn agent_app.api:app --port 8000

Open http://localhost:8000. Scripted demo scenarios run without an API key. Live runs and the evaluation need `OPENAI_API_KEY`.

Tests (offline):

    python -m unittest discover -s agent_app/tests -t .

**Docker:** a `Dockerfile` is included, but the image has **not** been built or run. Docker was not available in the environment used for this work, so treat the container setup as unverified.

See [`agent_app/README.md`](agent_app/README.md) for the design, rules, trace format, API, full evaluation details and known limitations.
