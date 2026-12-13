# MV-26 · Segments cut where neighbouring sentences differ, against random cuts

Step 1 (R313/A264): the module, its tests, the private freeze and the record. **No request was sent to any model or provider, and no reading exists.** The rule is row MV-26 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_segments.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). The threshold of the cuts rests on labels of two language models (MV-20, MV-24); no expert or operator judged anything here.

## What is frozen

| Count | The row | The freeze |
| --- | ---: | ---: |
| Sections left in the population | 776 | 776 |
| Their documents | 37 | 37 |
| Sections drawn | 89 | 89 |
| Threshold T, six places | 0.799251 | 0.799251 |
| Asked sentences | 986 | 986 |
| Segments per cut | 608 | 608 |
| Asked paragraphs | 186 | 186 |
| Their sections | 75 | 75 |
| Their documents | 35 | 35 |
| First requests | 855 | 855 |

A freeze with any other count stops. Of the 608 window segments, 243 hold two or more sentences; the longest holds eight.

| First requests | MiniMax-M3, 5 items a request | deepseek-v4-flash, 10 a request | Total |
| --- | ---: | ---: | ---: |
| The three arms | 529 | 326 | 855 |
| Smoke, beside these | 1 | 1 | 2 |

The cap is 1,200 attempts, smoke included, so 343 are left for retries.

## Choices the row left open, fixed before any request

- Each reader has one queue that holds the three arms, section by section in the drawn order of arms. MiniMax's queue is sent before DeepSeek's.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap only, and three losses in a row stop the pass, which can be resumed (as MV-20).
- A reply with a numbered line outside the items asked for is no answer and uses an attempt. An item may hold several sentences; a reader that labels each sentence would number on past the last item, and its first labels would stand on the wrong items unseen.
- "A job without an outcome" is one whose three attempts gave no full answer; all its items are unanswered. While any job has not been tried to its end, after a stop or at the cap, `read` refuses.
- The smoke asks for the items the pass would ask for: segments of paragraphs whose segments differ in length.
- Beside, deciding nothing: the figures with single sentences and the agreement per move rest on the sentences answered in all three arms. The differences from single sentences have intervals by the main figure's method; the kappas per move have none. An item is set against its sentences' labels from the same reader. A tie counts as the same label whatever the item got, and ties where the item got none of the tied labels are counted.

## For the reviewer

- The full prompt stands in the record under `prompt`, without corpus text. It is MV-20's with the row's one line more; a test compares the two.
- The drawn order puts the window arm first in 15 of the 75 sections, second in 30 and third in 30. This is the row's seed, left as it fell.
- Every stage but `freeze` refuses until the record stands byte for byte on `origin/main`, as last fetched, so step 2 fetches first. The module does not check that MV-23's requests have ended; the row asks for that before step 2.
- A change to the module or to one of the 14 pinned modules needs a new freeze and a new record.
- `smoke`, `cloud` and `read` have run on fakes only.

Frozen twice, both before any request: the strong-model review (PR #1292, M1) found that a reply numbered on past the items was taken as an answer, and the planner repaired it. The second freeze (after the repair commit cabd10c) differs from the first only in the module hash; the first is kept as `mv26-r313-superseded-09bce02`. Each ran under a `cpu:2` lease (the first a51f7c10b2), with OpenBLAS, OpenMP and MKL capped at 2 threads (D-081). Vectors are memory-mapped and read one document at a time.

```
freeze_sha256=31eefb172e713087787a2ed12fb9d066bb228a9b7dedb611d73e0e0649b63355
module_sha256=b58480a2a5a56324818b4ade4afb5757d9f1fc54fe004ebd8cbbe7a790f0b799
```

## The run (step 2)

R313/A266, 2026-12-13. **Unaudited: the D-023 audit comes before the reading is reported.** The sections above were written before any request and are unchanged.

**Reading (3), verbatim:** "these cuts do not help the readers by 0.10 or more; a smaller gain is not excluded". Its qualifier: "on labels of two language models, 75 sections of 35 documents, no expert or operator judgment".

**Basis:** two LLM readers (M is MiniMax-M3, D is deepseek-v4-flash), 986 sentences in 75 sections of 35 documents. No person judged a boundary. Every kappa is between M and D.

**Leads to** (the row's words for this reading): "these cuts are not used; the next boundary row lets the readers mark the boundaries themselves".

### Kappa of the cuts

W is the window cuts, R the random cuts, S single sentences. Intervals are from 2,000 document resamples. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Figure | Sentences used | Sentences | Documents | Kappa, first | Kappa, second | Difference | 95 % interval | Resamples left out |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main: W minus R | both readers answered in W and R | 979 | 35 | 0.647 | 0.629 | 0.018 | -0.056 to 0.093 | 0 |

Reading (2) needs a difference of at least 0.05 and a lower end above 0; neither holds. Reading (3) needs an upper end under 0.10, and the upper end is 0.093. The 986 asked sentences less the 7 of the one failed job (below) give the 979.

Unanswered share of the items (the bar is 0.10, for W and R):

| Arm | M | D |
| --- | ---: | ---: |
| S | 0.000 | 0.000 |
| W | 0.003 | 0.000 |
| R | 0.000 | 0.000 |

### Beside, deciding nothing

Kappa(S) on the sentences answered in all three arms is 0.654.

| Figure | Sentences used | Sentences | Documents | Kappa, first | Kappa, second | Difference | 95 % interval | Resamples left out |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W minus S | answered in all three arms | 979 | 35 | 0.647 | 0.654 | -0.007 | -0.054 to 0.037 | 0 |
| R minus S | answered in all three arms | 979 | 35 | 0.629 | 0.654 | -0.025 | -0.093 to 0.039 | 0 |
| W minus R, wide | in a segment of two or more sentences in W or in R | 845 | 35 | 0.638 | 0.621 | 0.018 | -0.063 to 0.099 | 0 |

Items of two or more sentences given another label than most of their sentences got in S, from the same reader. A tie counts as the same label, whatever the item got; "ties, none of them" counts the ties where the item got none of the tied labels.

| Cut | Reader | Items | Another label | Share | Ties | Ties, none of them | Item unanswered | No sentence answered in S |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W | M | 242 | 30 | 0.124 | 95 | 15 | 1 | 0 |
| W | D | 243 | 20 | 0.082 | 87 | 15 | 0 | 0 |
| R | M | 243 | 37 | 0.152 | 128 | 25 | 0 | 0 |
| R | D | 243 | 20 | 0.082 | 129 | 15 | 0 | 0 |

Agreement per move, one against the rest, on the 979 sentences answered in all three arms: kappa (sentences M gave it / D gave it / both). These have no interval.

| Move | S | W | R |
| --- | ---: | ---: | ---: |
| apparatus | 0.611 (15 / 27 / 13) | 0.691 (23 / 20 / 15) | 0.853 (25 / 31 / 24) |
| orient | 0.748 (69 / 77 / 56) | 0.736 (77 / 84 / 61) | 0.671 (75 / 80 / 54) |
| describe | 0.661 (290 / 339 / 242) | 0.605 (288 / 353 / 235) | 0.627 (268 / 332 / 222) |
| explain | 0.688 (151 / 125 / 101) | 0.675 (171 / 148 / 116) | 0.649 (192 / 144 / 119) |
| report | 0.622 (245 / 155 / 139) | 0.621 (186 / 147 / 114) | 0.622 (222 / 174 / 138) |
| support | 0.489 (39 / 66 / 27) | 0.542 (74 / 75 / 43) | 0.584 (44 / 52 / 29) |
| qualify | 0.610 (53 / 70 / 39) | 0.687 (58 / 50 / 38) | 0.609 (60 / 60 / 38) |
| conclude | 0.730 (105 / 116 / 84) | 0.730 (95 / 98 / 73) | 0.554 (89 / 105 / 58) |
| other | 0.371 (12 / 4 / 3) | 0.543 (7 / 4 / 3) | 0.399 (4 / 1 / 1) |

### Limits, verbatim from the record

"LLM-on-LLM, no person judged a boundary; agreement is not correctness, and a better boundary that does not raise agreement is missed here; one random draw of cuts; three of four segments in MV-20's sections are one sentence long, so W and R share much; the interval covers documents, not the draw of cuts; T and the vectors come from one model and one set of sections; documents with many sections are held to three; a true gain under about 0.07 is likely to be missed; the stand-in has no noise between requests, so the real standard error is likely larger."

### Requests and provenance

| Stage | Reader | Requests | Attempts | Failed jobs | Length cuts |
| --- | --- | ---: | ---: | ---: | ---: |
| `smoke` | M | 1 | 1 | 0 | 0 |
| `smoke` | D | 1 | 1 | 0 | 0 |
| `cloud` | M | 533 | 533 | 1 | 0 |
| `cloud` | D | 326 | 326 | 0 | 0 |
| All | | 861 | 861 | 1 | 0 |

The pass planned 855 first requests; 4 more were second and third attempts on two jobs of M, and no request was lost in transport. One of the two was answered in full at its third attempt; the other, in W, had no full answer after three, so its 2 items count as unanswered. The journal keeps labels and not replies, so why those five replies were no full answer cannot be told from it. The cap is 1,200 attempts. Each stage was run once and completed, with no waiting stop.

- Commit: f847d921da1ea6fa62ef67d8d5fb003a6a13f10c, worktree clean.
- Times (UTC): `smoke` 06:24:22 to 06:24:30, `cloud` 06:24:35 to 06:38:33, `read` from 06:38:43. The request stages take no lease.
- `read`: lease 5010123c14 (`cpu:2`), threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5, 9.6 s.
- Private output in `output/moves/mv26-r313/`, sha256:

```
freeze.json    31eefb172e713087787a2ed12fb9d066bb228a9b7dedb611d73e0e0649b63355
requests.jsonl 0aae85c1b6e43344aad5648c7d38f6e033377c969864ed8cbb017568f419ecef
results.json   43d335ac5cd00908e475656384b6b9227d29a86fc5c82bd529de9d6cfceeb75b
```
