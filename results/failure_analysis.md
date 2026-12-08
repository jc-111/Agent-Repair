# Failure analysis

A short qualitative look at the final runs (`results/real/final_v1*`), written to explain the recovery numbers rather than to classify every failure. Every example below is copied from the logged calls. "Observed" means what the log shows. "Likely reason" is our interpretation and is not a claim about how the model reasons internally.

All repair settings: K = 2, temperature 0, strict case-sensitive schema validation against the full server-side schema, then the BFCL answer check on the first schema-valid call.

## Where the failures are

Concise and verbose recovered all 65 cases in all four model/schema settings. Every failed repair episode is a generic-feedback episode:

| Setting | Generic failures | Cases |
|---|---|---|
| GPT-4.1 mini, visible | 1 | P055 |
| GPT-4.1, visible | 1 | P067 |
| GPT-4.1 mini, hidden | 9 | P032, P033, P035, P036, P040, P042, P046, P050 (invalid value); P055 |
| GPT-4.1, hidden | 11 | P032, P033, P036, P040, P042, P045, P046, P050 (invalid value); P018, P055; P067 |

16 of the 20 hidden-schema failures are invalid-value cases. Below, the injected error type (what was broken in attempt 0) is kept separate from the error the model made while repairing.

## 1. Capitalization and API contract compliance

Observed: in several hidden-schema generic episodes, the model's repair has the right meaning but the wrong case, so the strict validator rejects it.

| Case | Model | Injected value | Repair calls (attempts 1, 2) | Allowed value |
|---|---|---|---|---|
| P042 | mini | `"pro basketball"` | `"basketball"`, `"basketball"` | `"Basketball"` |
| P046 | GPT-4.1 | `"pop music"` | `"pop"`, `"pop"` | `"Pop"` |
| P032 | mini | `"short"` | field dropped, then `"shortest"` | `"Shortest"` |
| P018 | GPT-4.1 | `event_name` missing | `specific_info: "start date"`, then `specific_info` dropped | `"Start Date"` |

P046 (mini) shows why recorded attempts have to be read in order: attempt 1 is `{"location": "New York", "date": "next month", "genre": "pop"}`, wrong only in case. Attempt 2, written after a second generic message, changes the date to `"2024-07"`, which the ground truth doesn't accept.

The same lowercase wording also appears in the from-scratch baseline (P042 `"basketball"`, P046 `"pop"`, both models).

With concise or verbose feedback the allowed list is shown, and the model copies the exact spelling (P032 `"Shortest"`, first repair, both models).

Interpretation: strict validation measures API contract compliance, which is what a real server enforces. It also counts semantically right repairs as failures, so a case-insensitive sensitivity analysis is planned as part of the formal analysis and is still pending. It will rescore the recorded attempts afterwards, so it can't tell us how the model would have behaved if a relaxed validator had accepted the call.

## 2. Missing knowledge of hidden constraints

Observed: when the accepted vocabulary can't be read from the visible schema, generic retries keep producing reasonable values that aren't allowed.

- P050 (`time_frame`, allowed `"six_months"`, `"year"`, `"five_years"`): GPT-4.1 sends `"last 6 months"`, then `"past 6 months"`. Mini sends `"last 6 months"`, then `{"last_n_months": 6}`. From scratch, both send `"last six months"`.
- P033 (`compounding_freq`, allowed `"monthly"`, `"quarterly"`, `"annually"`): both models send `12`. The visible description is "The number of times that interest is compounded per unit period", so `12` follows the documentation. The enum disagrees with its own description, and only the server-side schema shows that. Both models also send `12` from scratch.

With concise feedback both models send `"six_months"` and `"monthly"` on the first repair.

Likely reason: generic feedback says that the call failed but not where or why, so the model has nothing that points it to the hidden vocabulary. Structured feedback supplies the missing constraint directly. This matches the larger gap between generic and structured feedback in the hidden setting than in the visible one.

## 3. Changes to previously correct arguments

Observed: some generic repairs fix the injected field but change a field that was already correct. The call is then schema-valid but wrong, and under the stopping rule the episode ends.

| Case | Settings | Injected error | Logged repair | What changed |
|---|---|---|---|---|
| P055 | mini visible, mini hidden, GPT-4.1 hidden | `final_temperature` missing | `{"substance": "water", ..., "final_temperature": 100, "pressure": 1}` | `"ice"` → `"water"` |
| P067 | GPT-4.1 visible, GPT-4.1 hidden | `years: "1"` | `{"deposit": 1000, "annual_interest_rate": 3, "years": 1}` | `0.03` → `3` |
| P035 | mini hidden | `type: "regular season"` | `{"team_name": "Los Angeles Lakers", ..., "type": "regular"}` | `"LA Lakers"` → `"Los Angeles Lakers"` |

P045 (GPT-4.1, hidden) is a related but different failure. The repairs change the correct `century` from `16` to `"16th"`, then `"16th century"`, and leave the bad `sort_by: "significance"` unchanged. Both repairs are schema-invalid, so the episode uses up its attempts (budget exhausted) instead of ending on a schema-valid but wrong call.

P055 fails in three of the four settings. GPT-4.1 with the visible schema repairs it correctly under generic feedback. These are the only generic failures in the visible setting.

In every one of these cases, the concise and verbose repairs leave the correct fields as they were.

Likely reason: generic feedback doesn't say which field is wrong, so the model may revise any field. Field-level feedback narrows the change to the named field. The logs show the outcome, not the reasoning behind it.

## 4. Dropping arguments

Observed: a common generic-feedback response is to delete the field that might be causing the error.

- Optional field, schema-valid but wrong: P040 (both models, hidden). The injected call has `source: "historical record"`, and the repair is `{"name": "Jesus Christ"}`. `source` is optional, so the call passes validation. No real backend was called, but by its description the API would fall back to the documented default `'scriptures'`, while the question asks for historical records. The episode ends as a wrong call. With concise feedback both models send `"historical records"`.
- Required field, still invalid: GPT-4.1 drops `route_preference` in both P032 repairs and `region` in P036, and drops the field in the second repair of P018 and P042. Each of these uses up the remaining attempt without fixing anything.

Likely reason: when the model can't tell what is wrong, removing a field is the simplest change that might pass. It works only when the field is optional, and then it can change the meaning of the call without any error.

## 5. BFCL evaluation limitations

These cases depend on the benchmark's accepted answers, not only on the model.

- P035: `"Los Angeles Lakers"` is rejected because BFCL accepts only `"LA Lakers"`. The repair changed a correct field (section 3), but the rejected value means the same team.
- P036: the question ("European history") names no region, yet BFCL accepts all four allowed values (`"Northern"`, `"Southern"`, `"Eastern"`, `"Western"`). With concise feedback, GPT-4.1 first drops `region`, gets a "Missing required field … Allowed: …" message, and then picks `"Western"`, which counts as recovered. Recovery here only shows that an allowed value was picked; it doesn't show understanding of the question.
- P033: the visible description and the enum disagree (section 2).

The ground truth was not changed after the results were seen. These cases are reported as limitations.

## What this explains

- Visible schema: the model can already read the constraints, so recovery is near the ceiling in every condition. The only generic failures are changes to fields that were already correct.
- Hidden schema: generic feedback carries no information about the hidden constraint, so failures concentrate in invalid-value cases. Some are capitalization only, some come from vocabulary that can't be inferred, and some from dropped or changed fields. Concise and verbose both state the field and the allowed values, which covers all of these.
- Concise vs. verbose: both convey the same facts, and the logged repairs are the same in every example above, so there was no case where the extra wording could make a difference. This is an observation at the ceiling, not evidence that the two formats are equivalent.
