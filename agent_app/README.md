# Support agent with tool-call recovery (`agent_app/`)

An applied extension of the Agent-Repair study. It is a small customer-support agent that calls tools against a local SQLite sandbox. Every tool call is validated before it runs. A rejected call gets structured feedback and a bounded number of repair attempts. Write actions are protected against duplicates, and every run leaves a structured trace that a small viewer can display.

This is a working demonstration, not a production service. There is no authentication, the trace store is a local JSONL file, and the sandbox holds made-up data. Nothing here sends anything to an external system except model calls to OpenAI, and only when you configure a key.

The research code (`src/`, `runner/`, `data/`, `results/`) is unchanged. This package imports from it and does not modify it.

## Layout

| File | Role |
|---|---|
| `recovery.py` | **Reusable layer.** Tool registry, validation, feedback, idempotency keys, write limits. No SQLite, HTTP or provider code. |
| `controller.py` | **Reusable layer.** Bounded agent loop: model call → validate → execute or send feedback, with explicit stop reasons and a trace. |
| `support_tools.py` | The application: five support tools and the system prompt. |
| `sandbox_db.py` | SQLite sandbox: schema, seed data, reset, and the transactional idempotent write. |
| `llm.py` | OpenAI Chat Completions adapter (`tool_choice="auto"`, token usage). |
| `scenarios.py` | Scripted demo scenarios (synthetic model responses) for running without an API key. |
| `api.py` | FastAPI service and trace store wiring. |
| `trace_store.py` | Append-only JSONL execution log. |
| `static/index.html` | Trace viewer (plain HTML and JavaScript, no build step). |
| `evaluate.py`, `eval_tasks.json` | End-to-end evaluation on 12 tasks, scored on the final database state. |
| `tests/test_app.py` | Offline tests. |

### What is reused from the research code

| Research component | Used here for |
|---|---|
| `src/schema_tools.validate_call` | All argument validation: strict types, enums, required fields, unexpected fields, patterns and lengths. |
| `runner/feedback.concise_line`, `facts` | Feedback wording, which is the study's "concise" condition. The study found concise and verbose reached the same recovery, and concise is shorter. |
| `runner/retry.parse_response` | Rejects responses with malformed arguments or several tool calls. |
| `runner/retry.py` (`MAX_ATTEMPTS = 2`) | The default repair budget, K = 2. |
| `runner/openai_model.to_openai_messages` | Translating the neutral message format to Chat Completions messages. |
| `src/hide_constraints.make_visible_schema` | The `docs` schema view: descriptions only, no types, enums, patterns or required list. |
| `runner/mock_model` | Scripted models for the demo scenarios and the tests. |

Two small additions sit on top:
- feedback for an unknown tool name, listing the available tools;
- the constraint text for `pattern` and length rules. `validate_call` reports these as rule `other` without saying what the rule is.

## How a call is handled

```
model response
  ├─ no tool call ............................ final answer → status completed
  ├─ malformed / several calls / unknown tool ┐
  ├─ fails schema validation ─────────────────┴→ NOT executed; feedback returned as the tool result
  │                                              (repairs left > 0) or run stops: failed_validation
  └─ valid
       ├─ write tool over its per-run limit ..... NOT executed; write_limit returned to the model
       ├─ handler raises ToolError .............. business refusal returned (not_cancellable, ...), run continues
       ├─ handler raises anything else .......... run stops: tool_failure
       └─ executed (writes are idempotent) ...... result returned to the model
```

Rules (`controller.Limits`):
- **Repair budget.** After a rejected call the model gets at most `max_repairs = 2` repair attempts. The counter covers consecutive rejected calls and resets after any valid call. If the call is still invalid after the last repair, the run stops with `failed_validation` and nothing from that call is executed.
- **Step budget.** At most `max_steps = 10` model calls per run, then `step_limit`.
- **Explicit failure.** Model API errors (`model_error`) and unexpected tool exceptions (`tool_failure`) stop the run and are recorded by exception type. They are never retried inside the loop, and the message text is not logged.
- **Business refusals are not validation errors.** A valid call that the domain refuses, such as cancelling a shipped order or an order that belongs to someone else, is returned to the model as a normal result so that it can explain this to the customer.
- **No silent coercion.** The layer never rewrites `"1002"` into `"ORD-1002"` or `"Urgent"` into `"urgent"` itself. Silent fixes hide model mistakes from the logs and can pick the wrong value. The model is told the exact rule and makes the change.

### Three separate outcomes

These are measured separately and should not be read as one another.

| Outcome | Question it answers | Decided by | Recorded as |
|---|---|---|---|
| **Tool-call recovery** | Did a rejected call become a call that passes schema validation within the repair budget? | the validator (`recovery.py`) | `recovery_episodes`, `recovered_episodes`, `repair_attempts` |
| **Business-rule enforcement** | Did the tool refuse a valid call that the domain does not allow? | the tool handlers (`support_tools.py`) | `business_errors`, `tool_result` events with `ok: false` |
| **Task success** | Is the final database state and answer what the customer asked for? | the evaluator (`evaluate.py`), after the run | `success` in evaluation rows only |

The run `status` describes execution only. `completed` means the model gave a final answer, not that the task was done correctly.

Neither of the first two implies task success:
- A recovered call can still be refused by a business rule (T07 below), or be valid but wrong (T12).
- A run can succeed with no recovery at all.

### What schema validation cannot catch

Validation checks the form of a call: types, required fields, allowed values and ID formats. It cannot check whether a valid value is the right one for the request. Examples:
- the right order cancelled with the wrong reason;
- a real but unrelated order;
- a ticket priority the customer did not ask for.

Such calls are executed. Some are stopped by business rules, such as order ownership or the order status; the rest are only visible to an evaluator that knows the intended outcome. T12 in the evaluation is an example.

### Duplicate-write protection

Three layers, from the narrowest to the widest:
1. **Idempotent writes.** Each write gets a key, `sha256(scope, tool, canonical arguments)`. The sandbox stores the key in the same SQLite transaction as the write. If the key is seen again, the stored result comes back with `"replayed": true` and nothing is written. If the write fails, the transaction rolls back together with the key.
2. **Per-run write limit.** `create_ticket` and `cancel_order` may each perform one distinct write per run (`max_per_run=1`). A second ticket with different wording is blocked with `write_limit`, which catches the case that identical-argument keys cannot.
3. **Request replay.** A client can send `idempotency_key` with a run request. If a run with that key has already been stored, the API returns its trace with `"replayed": true` and does not run the agent again. The key is also the scope for layer 1. If a run crashed before it was stored, its identical writes still dedupe on replay. A model that regenerates a write with different arguments is not protected across requests; this is a known limit.

Evidence for these layers comes from `tests/test_app.py` (`TestWriteProtection`, `TestAPI.test_idempotent_request_replay`) and the scripted `duplicate_write` scenario. The live evaluation did not exercise them, because the model never repeated a write.

## Trace and metrics

Each run is one JSON object appended to `var/traces.jsonl`, and a one-line summary is logged to stdout.
- **Events:** `model_response` (content, tool calls, latency, token usage, model snapshot reported by the API), `validation_failed` (call, structured errors, feedback, repairs left), `tool_result` (result, latency, whether it was repaired), `write_blocked`, `model_error`, `tool_failure`.
- **Recovery episodes:** one episode per first rejected call. An episode is recovered when the next valid call follows within the repair budget. The valid call may be a different tool. If the model answers instead, the episode is not recovered.
- **Metrics:**
  - model calls, executed tool calls, rejected calls and business refusals;
  - writes executed, replayed and blocked;
  - recovery episodes and how many recovered;
  - repair attempts;
  - model, tool and total latency in ms;
  - prompt and completion tokens. These are `null` when the model does not report them, as with scripted models.

## Running it (Windows, PowerShell)

Use a separate virtual environment from the research one:

    python -m venv .venv-app
    .venv-app\Scripts\Activate.ps1
    pip install -r requirements-app.txt
    uvicorn agent_app.api:app --port 8000

Open http://localhost:8000 for the viewer. Without `OPENAI_API_KEY` only the scripted scenarios are available. To use a live model, set the key before starting the server:

    $env:OPENAI_API_KEY = "..."

The sandbox database and traces are stored in `agent_app/var/` (ignored by git). Set `AGENT_VAR_DIR` to change this, and use the viewer's reset button to reseed the database.

API:

| Method | Path | |
|---|---|---|
| POST | `/api/runs` | `{"task": "...", "model": "gpt-4.1-mini", "schema_view": "full" \| "docs", "idempotency_key": "..."}` or `{"scenario": "repaired_enum"}` |
| GET | `/api/runs`, `/api/runs/{run_id}` | run summaries, full trace |
| GET | `/api/sandbox` | row counts, recent tickets, order statuses |
| POST | `/api/sandbox/reset` | reseed the sandbox |
| GET | `/api/config`, `/health` | |

Example:

    Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/runs -ContentType "application/json" -Body '{"scenario": "duplicate_write"}'

Allowed live models default to `gpt-4.1-mini` and `gpt-4.1`; override this with `AGENT_ALLOWED_MODELS`.

### Docker

    docker build -t agent-repair-app .
    docker run -p 8000:8000 -e OPENAI_API_KEY agent-repair-app

The sandbox and traces are written to the `/data` volume. The Dockerfile has not been built or run as part of this project's checks (Docker was not available where it was written).

### Demo scenarios

The scenarios run the real controller, validator, sandbox and write protection, with fixed model responses. They show each path of the loop. They do not measure how often a real model makes or repairs these mistakes.

| Scenario | Shows |
|---|---|
| `repaired_enum` | `"Urgent"` and an invented category rejected, feedback lists the allowed values, repaired call executed |
| `repaired_format` | `"1002"` fails the ID pattern, then `1002` fails the type check, then `"ORD-1002"` is executed |
| `budget_exhausted` | three invalid `cancel_order` calls; the run stops and the order is untouched |
| `duplicate_write` | identical ticket replayed from the idempotency record; a reworded second ticket blocked |
| `business_rule` | cancelling a shipped order is refused and the model explains this |

## Tests

    python -m unittest discover -s agent_app/tests -t .

34 offline tests cover:
- validation and feedback text;
- the docs-only view;
- the repair budget and its reset;
- step limits, business refusals, tool and model failures;
- token accounting;
- idempotent replay, write limits and rollback;
- the OpenAI adapter, using a fake client;
- evaluator checks;
- the API, including request replay.

The research suites in `tests/` are unaffected.

## Evaluation

    python -m agent_app.evaluate --model gpt-4.1-mini --views full docs

This needs `OPENAI_API_KEY` and makes real API calls (12 tasks × 2 schema views). It writes `eval_results/<timestamp>_<model>.jsonl`, one row per run with the full trace, and a Markdown summary next to it.

**Tasks** (`eval_tasks.json`): each runs on a freshly seeded sandbox.
- 3 lookups;
- 4 ticket creations;
- 2 cancellations;
- 3 requests the agent should refuse or cannot complete: a shipped order, another customer's order, an unknown email.

Several prompts carry the kind of input that tends to break calls, such as `order 1004` without the prefix, `HIGH priority`, or an order described rather than named.

**Scoring:** a task succeeds when the run status is `completed` and every check on the final database state passes, along with the answer checks where a task has them. The checks cover the tickets and cancellations written, order statuses, and key facts in the answer.

**Schema views:**
- `full`: the model sees types, enums and patterns.
- `docs`: the model sees descriptions only. This mirrors the study's hidden setting: an API that is stricter than its documentation.

Validation always uses the full schema.

**Results:** one run per task and view, model `gpt-4.1-mini`, temperature 0, run on 2026-12-20. The trace format at the time did not record the model snapshot the API returned, so the exact snapshot of this run is unknown. Traces now record it. Full tables are in `eval_results/20261220-195700_gpt-4.1-mini.md` and raw traces in the matching `.jsonl` file.

| | Full schema | Docs-only schema |
|---|---:|---:|
| Task success | 11/12 | 12/12 |
| Runs with a rejected call | 0/12 | 5/12 |
| Rejected calls | 0 | 6 |
| Rejected calls repaired on the first repair attempt | n/a | 6/6 |
| Runs stopped by the repair budget | 0 | 0 |
| Business-rule refusals | 2 | 2 |
| Writes executed / replayed / blocked | 6 / 0 / 0 | 6 / 0 / 0 |
| Model calls per task, mean | 3.3 | 3.9 |
| Latency per task, median / max | 3.9 s / 5.6 s | 3.5 s / 7.0 s |
| Tokens per task, mean prompt / completion | 2046 / 104 | 2015 / 120 |

What the traces show:
- **Full schema: no rejected calls at all.** The recovery layer was never exercised. When the constraints are visible, this model produced valid calls on these tasks.
- **T12, full schema: a semantic error.** The customer asked to cancel an order that was "ordered twice". The model found the right order (`ORD-1007`) and sent a valid `cancel_order` call, but with reason `customer_request` instead of `duplicate_order`. The call passed validation, no business rule applies, and the cancellation was written. The task fails only because the evaluator checks the recorded reason. No layer of this system detects this at run time; see "What schema validation cannot catch".
- **Docs-only schema:** six rejected calls, with seven errors between them. All were values the model could not know from the descriptions:
  - six invalid enum values: `"Damaged item"`, `"product issue"` together with priority `"medium"` in the same call, `"Ordered by mistake"`, `"pending"`, `"Duplicate order of running shoes"`;
  - one ID without its prefix, `"1004"`.

  Each rejected call was followed by a valid call on the first repair attempt, after the feedback listed the allowed values or the pattern.
- **T12 docs.** The model sent a free-text cancellation reason. After the feedback listed the allowed values, it chose `duplicate_order`, so this view passed a task the full-schema run failed. With one run per task this is one observation, not a finding.
- **T07 docs.** The repaired ticket call was valid but was then refused because the order belongs to another customer. No ticket was written. It counts as a recovered episode under the definition above, because recovery means the call passed validation.
- **Business-rule refusals:** 2 tool results in each view, counted separately from validation failures.
  - T07: the ticket for another customer's order was refused with `order_customer_mismatch`, and no ticket was written.
  - T08: the lookup of an unknown email returned `customer_not_found`, and the model opened no ticket.
  - T06 needed no refusal: the model read the order status (`shipped`) and declined to cancel without calling `cancel_order`. The `not_cancellable` rule was therefore not exercised live; it is covered by the tests and the `business_rule` scenario.
- **Duplicate-write protection** never triggered: the model did not repeat a write. These numbers say nothing about it. Its behaviour is shown by the tests and the `duplicate_write` scenario only.

How far this goes:
- **Sample size.** It is 24 runs of one model, with one run per task. Repeat runs at temperature 0 are not guaranteed to match.
- **Task design.** The tasks were written by the project author. Rejection rates depend heavily on how tools are documented and how tasks are phrased.
- **No baseline.** There is no run without feedback. The numbers show that the loop works on these tasks, not that feedback beats a generic error message here. That comparison is the research study's question, answered there for single-call repair.

## Known limitations

- **Schema validation is not correctness checking.** A call that passes validation can still do the wrong thing (T12). Recovery rates measure only how often invalid calls became valid.
- **One process.** The in-progress idempotency lock and the JSONL trace store assume a single server process. Several workers would need a shared store, for example a database table with a unique key.
- **Full-file reads.** Listing runs reads the whole trace file, which is fine for a demo but not for a large history.
- **Cross-request write dedupe** depends on identical arguments (see layer 3 above).
- **Small task set.** Twelve tasks give coarse estimates; treat them as a smoke-level evaluation, not a benchmark.
- **No access control.** There is no authentication and no rate limiting.
