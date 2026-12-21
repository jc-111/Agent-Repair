# Results for the report

## Method

- Data: 65 cases (22 missing_required, 22 wrong_type, 21 invalid_enum), 2 models (`gpt-4.1-mini-2025-04-14`, `gpt-4.1-2025-04-14`), 2 schema settings, 3 repair conditions plus a one-attempt from-scratch baseline. 780 repair and 260 baseline episodes; checked before analysis for missing or duplicate episodes, synthetic rows, infrastructure errors, model identity and the retry limit (K = 2).
- Primary outcome: strict (case-sensitive) Recovery@2.
- Primary test: two-sided exact McNemar test (exact binomial on the discordant pairs), paired by case ID; p = 1 when there are no discordant pairs. Three comparisons (generic vs. concise, generic vs. verbose, concise vs. verbose) in each of the four model/schema settings. Settings are never pooled, because they reuse the same cases.
- Multiple comparisons: Holm correction across all 12 primary comparisons as one family; significant if the Holm-adjusted p < 0.05. The case-insensitive rescoring and the 35-case subset each form a separate family of 12.
- This plan was fixed after a preliminary look at the results; it was not preregistered.
- A non-significant difference is not evidence that two conditions are equivalent. Error-type and baseline comparisons are descriptive only.

## Table 1. Main result: cases recovered within 2 tries (Recovery@2)

First-try results (Recovery@1) are in brackets. "From scratch" is the one-try baseline with no broken call and no feedback, so compare it with the brackets.

| Schema | Model | From scratch | Generic | Concise | Verbose | Structured − generic | Adjusted p |
|---|---|---:|---:|---:|---:|---:|---:|
| Visible | GPT-4.1 mini | 62/65 | 64/65 (64) | 65/65 (65) | 65/65 (65) | +1.5 points | 1.000 |
| Visible | GPT-4.1 | 61/65 | 64/65 (64) | 65/65 (65) | 65/65 (65) | +1.5 points | 1.000 |
| **Hidden** | **GPT-4.1 mini** | 52/65 | **56/65** (54) | **65/65** (65) | **65/65** (65) | **+13.8 points** | **0.039** |
| **Hidden** | **GPT-4.1** | 49/65 | **54/65** (52) | **65/65** (64) | **65/65** (64) | **+16.9 points** | **0.012** |

- The last two columns hold for generic vs. concise and for generic vs. verbose: both comparisons give the same numbers.
- Concise vs. verbose: no case differs in any setting (adjusted p = 1.000).
- Test: two-sided exact McNemar, paired by case, Holm correction over all 12 comparisons.

(summary.md, section 2)

## Table 2. Where the gap comes from: hidden schema, by error type (Recovery@2)

| Error type | Generic, GPT-4.1 mini | Generic, GPT-4.1 | Concise and verbose, both models |
|---|---:|---:|---:|
| Missing field | 21/22 | 20/22 | 22/22 |
| Wrong type | 22/22 | 21/22 | 22/22 |
| **Invalid value** | **13/21** | **13/21** | **21/21** |

Descriptive only, no tests. (summary.md, section 5)

## Table 3. Does it hold up? Hidden schema, generic vs. structured (Recovery@2)

| Analysis | Model | Generic | Concise and verbose | Difference | Adjusted p |
|---|---|---:|---:|---:|---:|
| Main result (Table 1) | GPT-4.1 mini | 56/65 | 65/65 | +13.8 points | 0.039 |
| | GPT-4.1 | 54/65 | 65/65 | +16.9 points | 0.012 |
| Ignoring capital letters | GPT-4.1 mini | 59/65 | 65/65 | +9.2 points | 0.313 |
| | GPT-4.1 | 57/65 | 65/65 | +12.3 points | 0.094 |
| Only the 35 new cases | GPT-4.1 mini | 31/35 | 35/35 | +11.4 points | 1.000 |
| | GPT-4.1 | 29/35 | 35/35 | +17.1 points | 0.375 |

Each side analysis has its own Holm correction over 12 comparisons. The direction is the same every time, but neither side analysis is significant. (summary.md, sections 3 and 4)

## Table 4. Collateral changes: runs where a retry touched a field that wasn't broken

Total runs out of 65. In brackets: runs where a correct field was **altered** (given a different value or dropped). The rest only added a field that wasn't in the call, such as `unit: cm`.

| Schema | Model | Generic | Concise | Verbose |
|---|---|---:|---:|---:|
| Visible | GPT-4.1 mini | 13 (5) | 8 (2) | 8 (2) |
| Visible | GPT-4.1 | 13 (5) | 8 (2) | 9 (2) |
| **Hidden** | **GPT-4.1 mini** | **20 (10)** | 10 (2) | 10 (2) |
| **Hidden** | **GPT-4.1** | **20 (11)** | 7 (2) | 7 (2) |

- Values are compared exactly, so harmless rewrites count as altered (e.g. `Denver, Colorado` → `Denver, CO`).
- In the hidden setting, 4 of the 10 (mini) and 8 of the 11 (GPT-4.1) generic runs with an altered field failed. The altered field is not always the cause: P042 failed because of `basketball` vs. `Basketball`.
- Every run that only added a field was recovered.
- Runs with a second try have more chances to change something, and most of those are generic runs.

Descriptive only, no tests. (`python runner/collateral_changes.py`, add `--cases` to list every run)

## What the report can say

1. With the schema hidden, structured feedback recovered significantly more cases than generic feedback, for both models.
2. With the schema visible, the difference was one case and not significant.
3. The gap comes mostly from invalid values.
4. Concise and verbose gave the same final result. Both are at 100%, so this does not show they are equivalent.
5. Part of the gap is about capital letters. Ignoring them, structured feedback is still ahead, but no longer significantly.
6. In the hidden setting, generic feedback led to more runs with altered correct fields than structured feedback (10 vs. 2 for GPT-4.1 mini, 11 vs. 2 for GPT-4.1).
