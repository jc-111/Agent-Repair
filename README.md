# Agent-Repair

CS6180 final project: does structured error feedback help LLMs repair broken tool calls?

## Layout
- data/: test cases (see data/README.md)
- src/: shared tools (schema validator, BFCL answer checker, case builder)
- runner/: model runner and feedback templates
- results/: experiment outputs

## Experimental specification

1. **Retry limit:** attempt 0 is the injected corrupted call, followed by at most 2 repair attempts (`MAX_ATTEMPTS = 2` in `runner/retry.py`, also the default of `runner/run_experiment.py`). All conditions share this limit and the same stopping rules.
2. **Generic feedback:** always exactly `Tool call failed. Please try again.`, whatever the error.
3. **Concise and verbose feedback:** both give the same applicable facts for every error (error type, field, expected type, allowed values, received type, received value); only the wording differs. Example for a wrong type:
   - concise: `Wrong type. Field: base. Expected: integer. Received: "five" (string).`
   - verbose: `The field "base" has an incorrect data type. The function schema requires an integer, but the current call provides "five", which is a string.`

   Feedback uses only schema validation errors and the model-visible schema, never ground truth or answer-checker output.
4. **Forced tool calling:** OpenAI Chat Completions with `tool_choice="required"`, `parallel_tool_calls=False`, `temperature=0`, and no strict schema enforcement.

Unchanged rules: identical cases, model, system instruction and retry budget across conditions; feedback goes back as a tool result message when there is a tool call to answer; history is kept across retries; every validation error is reported in both structured conditions; a schema-valid but incorrect call ends the episode as a failure; infrastructure errors are recorded apart from repair failures.

### Metrics (`runner/analyze.py`)

Eligible episodes are those without an infrastructure error. Infrastructure-error episodes and their repair attempts are excluded from every metric; their counts and the effective denominators are reported per condition, and cases without an eligible episode in all three conditions are flagged before comparing conditions. Attempt 0 (the injected corrupted call) is never counted. K = 2.

- **Correction Accuracy (CA):** checker-correct repair outputs / completed model repair attempts.
- **Recovery Success Rate (RSR):** episodes recovered (checker-correct) within K repairs / eligible episodes. Equals Recovery@2; never defined by schema validity.
- **Recovery@1 / Recovery@2:** episodes that pass the answer checker on the first repair / by the second repair, over eligible episodes.
- **Schema Validity Rate:** episodes whose final call passes schema validation / eligible episodes, reported separately from correctness.
- **Repair attempts:** total, distribution and mean over eligible episodes.
- **Censored mean attempts-to-recovery:** recovered episodes count their repair attempts, unrecovered ones count K + 1 = 3. Reported separately from the actual mean.

A schema-valid but checker-incorrect call is a failed repair and ends the episode. Results with different retry limits are never pooled.

Results in `results/real/` from before this specification (3 repair attempts, `Tool call failed.`, `tool_choice="auto"`) are kept as pilot records only.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
