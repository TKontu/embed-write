# MV-41, second attempt · Open codebook: the merge was readable for roles, not for marks; 18 roles are sealed

Steps C to E, the run (R313/A315, 2026-12-14; Claude lane, D-008), by "The second attempt at MERGE" (D-104) in row MV-41 of `docs/todo-09-corpus.md`. The record is `experiments/preregistration/open_codebook_keyed.json`. **Unaudited: the D-023 audit comes before anything here is relied on.** Everything here is LLM-built and counted by code; no person judged anything. No phrase, reply or name of a category was opened; this page holds counts and hashes only.

## Where it stands

**This is the second attempt at MERGE, and the form of its reply was changed after counts of the first attempt were seen.** The first attempt's reading (1), "the phrases cannot be sorted by this model", stays on record as the first attempt (`docs/discovery/open-codebook-r313.md`).

**The run took the path of reading (3) and ends at the seal.** Neither reading (1) nor (2) holds: the merge for a is readable, 0.005 of the a-answers stay unplaced (bar 0.10), 0.128 of the others fit no kind (bar 0.30), and 12 roles have a mean share of at least 0.03 (bar: four).

**Reading (3) itself is not given yet.** Its words, "a candidate codebook: <n> roles and <m> marks found by discovery go on", need the judges of step F, which come after MV-42's freeze. So `read` was not run: it would refuse now. `results.json` does not exist.

**No mark is sealed.** The merge for b stayed unreadable after three tries. By the row, reading (3) will then carry "marks from the lists only".

**Maker of each step:** SORT (taken from the first attempt), MERGE and PLACE are all G1's, `c0.granite-4.1-30b`. G2 (`c0.gemma-26b`) and G3 (DeepSeek) were not due and not asked. **DeepSeek spend: 0 USD.**

**The qualifier sealed with it:** "made by a local language model from the phrases of a local language model and a cloud language model on 33 documents; no expert or operator judgment; a candidate is not a finding; the second attempt at MERGE, whose reply was given another form after counts of the first attempt were seen".

## The main doubt: the roles depend on the order of the groups

The merge for a was asked twice more with the same groups in another order. These passes decide nothing by the rule. Their agreement with the standing one over the 36 groups is **`ari` 0.139 and 0.070**, where 1 is the same grouping and 0 is what chance gives. All three replies were readable; both passes beside kept 20 kinds against the standing 18. By the review's shuffling (20,000 draws, standard deviation 0.039) 0.139 is above chance and 0.070 cannot be told from it. So which groups make one role is, to a large degree, an outcome of the order in which the model saw them. The audit and whoever reads MV-42 should know this.

## MERGE, by try

| Request | Groups asked | Phrases a group | Kinds listed | Groups given 0 | Not given, doubled, no such kind, no JSON | Readable | Tokens in / out |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| smoke a | 60 | 9 | 15 | 0 | 0 | yes | 7,641 / 1,461 |
| smoke b | 45 | 12 | 16 | 0 | 0 | yes | 7,611 / 1,241 |
| a, try 1 | 36 | 12 | 20 | 0 | 0 | yes | 3,580 / 1,413 |
| b, try 1 | 39 | 12 | 20 | 14 | 0 | no | 3,580 / 1,421 |
| b, try 2 (seed 41003) | 39 | 12 | 20 | 18 | 0 | no | 3,580 / 1,562 |
| b, try 3 (seed 41004) | 39 | 12 | 20 | 17 | 0 | no | 3,580 / 1,500 |
| a beside (41001) | 36 | 12 | 20 | 0 | 0 | yes | 3,580 / 1,477 |
| a beside (41002) | 36 | 12 | 20 | 0 | 0 | yes | 3,580 / 1,422 |

- Every request asked for all groups; none asked for groups left over. No reply was cut, no kind was unsound and no group was invented.
- **G1's smoke:** `is_in` true, `context` 16,384 (read from the server), `merge_a_taken_whole` true, `without_schema` false. It passed for a and for b at the first try.
- **The merge for a** listed 20 kinds, the most allowed; 2 held no group and were dropped, which leaves **18 categories**. No group is missing or without a kind.
- **No catch-all kind among the groups:** the largest category holds 7 of the 36 groups (0.194), the next ones 5, 3 and 3; 10 of the 18 hold one group each.
- **The merge for b failed on two rules in every try.** First, 0.359, 0.462 and 0.436 of the groups were given 0, "fits no feature", where 0.10 is allowed. Second, 1, 1 and 4 of the 20 kinds (tries 1, 2 and 3; all of them hold a group) have a test that does not start as the rule asks, which alone makes a reply unreadable; in the three replies for a it is 0, 0 and 0. The module's events do not count the second rule; the review of PR #1390 found it in the journal. So the marks were not lost only because 0 counts toward the bar: without that count no try would have been readable either. The outcome is the same, and nothing is changed for it.
- **The first attempt's failure did not return:** no group was doubled. Whether the new form alone did that is not shown, since nothing else was compared.

## PLACE and the seal

| Figure | a | b |
| --- | ---: | ---: |
| Answers | 5,920 | 5,169 |
| Unplaced answers (share) | 28 (0.005) | 5,169 (1.000), not asked: no features to place them in |
| Unplaced phrases | 27 | 4,537 |
| Fits none (share of the rest) | 756 (0.128) | none |
| Moved to the other half | 0 | 0 |

- An "X" on an a-phrase counts as "fits none", since there is no b half to ask.
- **Sealed: 18 roles, 0 marks.** 12 roles are at the bar of a 0.03 mean share. None is given by one annotator only, and none has too few documents; each has 5 examples.
- **Mean shares of the 18 roles,** over the sentences each annotator gave an a, largest first: 0.129, 0.099, 0.081, 0.076, 0.073, 0.044, 0.041, 0.039, 0.038, 0.036, 0.035, 0.033, 0.026, 0.026, 0.026, 0.025, 0.024, 0.017.

## Taken from the first attempt

`groups.json` and SORT's outcome stand as they were; no request was repeated. Steps A and B, with their stability (a 0.441, b 0.619), are in the first page. After SORT a holds 36 groups with 6,513 answers and b 39 with 4,576. PLACE starts again from the single phrases, so its a half has 5,920 answers.

## What was sent

| Stage | Requests with a reply | Longest prompt, tokens | Seconds of replies |
| --- | ---: | ---: | ---: |
| smoke G1 | 2 | 7,641 | 121.4 |
| merge G1 (a, b and two beside) | 6 | 3,580 | 348.4 |
| place | 307 | 665 | 4,845.3 |

- **The new journal:** 316 sent, 315 answered, 1 lost (HTTP 503) and sent again, all 316 with the schema. 316 of the cap of 1,600 are used. The first attempt's 21 requests, 5 of them SORT's, are in its own journal.
- **PLACE by try:** 293, then 11, then 3 requests for the phrases still unplaced. 291 entries did not count over all tries, every one for a "wrong beginning". 28 pairs of one request begin with the same three words and cannot be told apart.
- **Tokens in:** 15,252 for the smoke, 21,480 for the merge, 199,209 for PLACE. Out: 2,702 and 8,795; the journal does not keep PLACE's. No prompt passed 12,288 tokens.
- **Exit codes:** `smoke G1` 0, `merge G1` 0, `place` 1, 1, then 0, `seal` 0. The first two ends of `place` were `waiting: gq status is unreadable`: the broker could not be reached, from about 14:48 to 14:52 UTC. The same command went on from the journal under the same lease.
- **Leases:** ce6409ad14 (`llm=c0.granite-4.1-30b`; smoke, merge, place; 14:06 to 15:43 UTC), da1717bb01 (`cpu:4`, math threads 4; `seal`).
- **Unload:** lease 66aa8e0e2a, OK; no model was loaded afterwards.
- The module was run itself, not through `card_rule`.

## Hashes

- **Sealed codebook, `output/moves/mv41b-r313/codebook.json`:** `b266c8c62d54e3569f3638c19d7573bfc236e5eef1bbf30a569e17a850843c17`.
- **List 2, `docs/research/prior-schemes-r313.json`,** hashed by the module and not opened by this lane: `86846146f50ee7b6cd7e4279891a20670c272b14a86025a31ac8965eac093a96`.
- Groups, `groups.json`: `864349ce752fd9ff772c557ba6a653d1380878e21ce9da94d4d3498a97311e3a`.
- `seal.json`: `31ee689dfc3442810e72b97f919360dc7256d3e4a00c8b0357d5df718778c6d2`.
- The journal, `requests-codebook.jsonl`: `a105ab6759341bc4b3db308353a88c1432bdbda96030dec1e01dc49747ec67a4`.
- Freeze `3f15127f90a05b5ba355f6db02bb8a955980a7d02948911f7bbd79f6815be392`, module `fdae5b3683f76832a18df16b635c05eb4c4edb8f5c6aa66c1426962a398e3a47`, both as the record names them. The six files of the first attempt still have the hashes the freeze pins.

## Limits

- One model made every step, and its merge for a moves with the order of the groups (above).
- Nobody read the replies, the names or the examples, so whether the 18 roles make sense is not known.
- The grouping of a is unsteady (0.441), and the merge was given that grouping.
- MV-40's missing answers are few but not random, and L's b-answers repeat themselves (its audit); both are in the input.
