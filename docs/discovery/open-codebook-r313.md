# MV-41 · Open codebook: the merge did not hold, nothing is sealed

Steps A to E, the run (R313/A311, 2026-12-14; Claude lane, D-008), by "The repair before the first request" (D-099) in row MV-41 of `docs/todo-09-corpus.md`, started through `experiments/card_rule.py` (D-103). The record is `experiments/preregistration/open_codebook.json`. **Unaudited: the D-023 audit comes before the reading is relied on.** Everything here is LLM-built and counted by code; no person judged anything. No phrase, reply or name of a category was opened; this page holds counts and hashes only.

## The reading

**Reading (1), word for word:** "the phrases cannot be sorted by this model". Its qualifier: "made by a local language model from the phrases of a local language model and a cloud language model on 33 documents; no expert or operator judgment; a candidate is not a finding". The row leads from here to "the planner decides".

The rule gives (1) when the first MERGE for a stays unreadable after three tries. That happened. SORT itself was readable. So the reading is about one step of one model, `c0.granite-4.1-30b`: it did not put 36 groups of a-phrases into at most 20 kinds by the row's rules. It does not say that the open labels hold no roles, or that another model or a person could not merge them.

**Nothing is sealed.** There is no `codebook.json` and no `seal.json`, so no codebook hash exists. `place`, the merge for b and the two merge passes beside were not asked. MV-42 gets no codebook from this run.

## Why the merge was unreadable

Counted by code from the three stored replies. All three were whole JSON, not cut, with no name twice and every test beginning as asked.

| Try | Order of groups | Categories kept (bar: at most 20) | Groups missing | Groups given twice | Missing or twice (bar: at most 0.10) | Entries emptied | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | by number | 36 | 0 | 0 | 0.000 | 0 | 58.9 |
| 2 | seed 41003 | 3 | 0 | 31 | 0.861 | 18 | 40.9 |
| 3 | seed 41004 | 13 | 1 | 9 | 0.278 | 5 | 35.6 |

- Try 1 made as many categories as there are groups and used each group once, so it merged nothing.
- Tries 2 and 3 named many groups in more than one category. The rule keeps a group with the first that names it, which left later entries empty.
- Length does not explain it: the prompt had 3,548 tokens of the 16,384 served, and every group showed 12 phrases.

## Step A, groups (no request)

| Figure | a | b |
| --- | ---: | ---: |
| Answers | 5,920 | 5,169 |
| Distinct phrases | 5,850 | 4,537 |
| k taken (seed) | 30 (9) | 45 (3) |
| Its stability, median `ari` over 45 seed pairs | 0.441 | 0.619 |
| Stability of the other k | 45: 0.408, 60: 0.414 | 20: 0.521, 30: 0.590 |
| Smallest and largest group, answers | 96, 352 | 33, 262 |
| `nmi` with annotator / document / area | 0.004 / 0.108 / 0.050 | 0.026 / 0.096 / 0.033 |

b-lines missing, over the sentences given an a: L 30 of 2,977 (0.010), D 64 of 2,943 (0.022); neither is over 0.10.

## Smoke G1 and step B, sort

- **Maker:** G1, `c0.granite-4.1-30b`, context read from the server 16,384 tokens, so it was allowed. It was *in*: all six prompts passed and the prompt of MERGE for a was taken whole. G2 was not asked, since G1 was in.
- **The smoke already wavered on merging:** on invented phrases MERGE for a was readable at its second try (the first lacked 10 of 60 groups) and MERGE for b at its third. MERGE for a showed 9 phrases a group there, for b 12.
- **SORT, readable:** 75 groups in 5 requests over three tries. Six groups with 593 answers went from b to a; none from a to b; none to neither. Three groups stayed without a counting entry and so in their own half. All 21 entries that did not count, over all tries, were "wrong beginning".
- **After SORT:** a holds 36 groups with 6,513 answers, b 39 with 4,576.

## Not reached

Categories and repairs of a standing merge, `ari` of the passes beside, the shares of fits none, unplaced and moved, roles and marks sealed, roles at the bar, entries of one annotator only, entries with too few documents: none of these exist.

## What was sent

| Stage | Requests | Longest prompt, tokens | Seconds of replies |
| --- | ---: | ---: | ---: |
| smoke G1 | 13 | 7,609 | 271.4 |
| sort | 5 | 2,398 | 77.7 |
| merge | 3 | 3,548 | 135.4 |

- **21 requests of a cap of 1,600.** From the journal's event names: 21 sent, 21 answered, 0 lost, 0 refused, schema dropped 0 times. No reply was cut, and every reply reported its tokens. No prompt passed 12,288 tokens (16,384 less 4,096).
- **Exit codes:** `groups` 0, `smoke G1` 0, `sort` 0, `merge` 0 (complete, a not readable), `place` 1 and `seal` 1 (both refused: reading (1) holds), `read` 0, run once.
- **Leases:** f506518dbe (`groups`, cpu:8, math threads 8), bfd82cb757 (smoke, `sort`, `merge`, `place`, on `llm=c0.granite-4.1-30b`), ab76c70f57 (`seal`), d83c9efdf3 (`read`).
- **A wait before the first request:** under an earlier lease, cef892c13d, the smoke said `waiting:` twice and sent nothing. Another lane's unload was queued behind that lease and named the model still on the card, so each waited for the other. This lane gave its lease back, the unload ran, and the smoke started under the next lease.
- **Unload:** lease da90cee185, OK; no model was loaded afterwards.

## Hashes

- Freeze: `8334a648be6f2c93f0af1f0eeea77ec96caebf2f323b77c218d8958efab5126d`. Nothing in module, prompts, freeze or record was changed.
- List 2, `docs/research/prior-schemes-r313.json`, not opened by this lane: `86846146f50ee7b6cd7e4279891a20670c272b14a86025a31ac8965eac093a96`.
- Private results, `output/moves/mv41-r313/results.json`: `9bd7b29b7e2067eeb12f040ec58a326b52c8807b233d60654f91e8285b98f159`.
- Private groups, `groups.json`: `864349ce752fd9ff772c557ba6a653d1380878e21ce9da94d4d3498a97311e3a`.
- MV-40's results, the input: `11732f95f9db635a7f72b374e9da7bc61dae775a511595ba78087c2fb16d449b`.

## Limits

- One model, one prompt and three orders of the groups. Nothing here tells a fault of the model from one of the prompt or of the groups.
- The grouping of a is unsteady (0.441), and it is what the merge was given. Whether that made the merge harder was not tested.
- Nobody read the replies, so whether try 3's categories were sensible is not known.
- MV-40's missing answers are few but not random, and L's b-answers repeat themselves (its audit); both are in the input.
