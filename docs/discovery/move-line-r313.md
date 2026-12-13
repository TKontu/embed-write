# MV-27 · The line between report, describe and conclude, redrawn

Step 1 (R313/A267): the module, its tests, the private freeze and the record. **No request was sent to any model or provider, and no reading exists.** The rule is row MV-27 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_line.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). The row's choice of these three moves rests on labels of language models (MV-20, MV-23); no expert or operator judged anything here.

## What is frozen

| Count | The row | The freeze |
| --- | ---: | ---: |
| Sections left in the population | 687 | 687 |
| Their documents | 22 | 22 |
| Sections drawn | 76 | 76 |
| Their sentences | 1,531 | 1,531 |
| First requests | 1,052 | 1,052 |

A freeze with any other count stops.

| First requests | MiniMax-M3, 5 sentences a request | deepseek-v4-flash, 10 a request | Total |
| --- | ---: | ---: | ---: |
| The two arms | 674 | 378 | 1,052 |
| Smoke, beside these | 1 | 1 | 2 |

The cap is 1,400 attempts, smoke included, so 346 are left for retries.

Arm O is the inventory as it is. Arm N is built in the module from the row's exact strings: three definitions with their "Not:" clauses (report, describe, conclude) and steps 5, 7 and 8 of the decision procedure. The inventory file is unchanged, and a test shows that nothing else differs. Display and prompt are MV-20's.

## Choices the row left open, fixed before any request

- The three attempts of a job are its replies. A request lost in transport counts toward the cap only, and three losses in a row stop the pass, which can be resumed (as MV-20 and MV-26).
- "A job without an outcome" is one whose three attempts gave no full answer; all its sentences are unanswered. While any job has not been tried to its end, after a stop or at the cap, `read` refuses.
- The smoke's ceiling of four requests is for both readers together. Reaching it stops the smoke for the planner.
- The share floor of reading (2) is taken over the sentences that reader answered in that arm, whatever the other reader or arm did. A move the reader never used in O cannot fall below half of that.
- Beside, deciding nothing: the splits, the kappas and the agreement per move rest on the main figure's sentences, the shares on those of the share floor, and a reader's changed sentences on those it answered in both arms. The figure without one document is a point figure.

## For the reviewer

- Both rendered inventories stand in full in the record under `prompt.inventories`, with the prompt template and no corpus text.
- The drawn order sends O first in 43 of the 76 sections and N first in 33. This is the row's seed, left as it fell.
- The sender, the checks before it and the reading of the journal are MV-26's, run from a private instance of `move_segments`. A test shows that MV-26's and MV-20's own settings stay as they were.
- Every stage but `freeze` refuses until the record stands byte for byte on `origin/main`, as last fetched, so step 2 fetches first. The module does not check that MV-26's requests have ended; the row asks for that before step 2.
- A change to the module or to one of the 15 pinned modules needs a new freeze and a new record.
- `smoke`, `cloud` and `read` have run on fakes only.

Frozen once, under lease ac4a62ec50 (`cpu:2`), with OpenBLAS, OpenMP and MKL capped at 2 threads (D-081). Section texts are read one document at a time.

```
freeze_sha256=c5a6d8b7c23d1c84166d63ef3b3f6167d498dec1448ab7d3ec2bdeffbc2c1510
module_sha256=41b91c0ad36d2fde69d64b617f112e489ed7b385ddeb10cd085dd15d809ac9f3
```

## The run (step 2)

R313/A268, 2026-12-13. **Unaudited: the D-023 audit comes before the reading is reported.** The sections above were written before any request and are unchanged.

**Reading (4), verbatim:** "cannot tell at this size". Its qualifier: "on labels of two language models, 76 sections of 22 documents, no expert or operator judgment".

**Basis:** two LLM readers (M is MiniMax-M3, D is deepseek-v4-flash), 1,531 sentences in 76 sections of 22 documents. No person judged a label. Every kappa is between M and D. O is the inventory as it is, N the one with the redrawn line.

**Leads to** (the row's words for this reading): "the planner decides".

### The main figure

The interval is from 2,000 document resamples. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Sentences | Documents | Kappa N | Kappa O | N minus O | 95 % interval | Resamples left out |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,531 | 22 | 0.675 | 0.671 | 0.004 | -0.047 to 0.061 | 0 |

Reading (1) needs an unanswered share above 0.10; there is none. Reading (2) needs a difference of at least 0.03 and a lower end above 0; neither holds. Reading (3) needs an upper end under 0.05, and the upper end is 0.061. So reading (4) is what is left.

Unanswered share of the sentences:

| Arm | M | D |
| --- | ---: | ---: |
| O | 0.000 | 0.000 |
| N | 0.000 | 0.000 |

The share floor of reading (2): each reader's share of the sentences it answered in that arm. The floor holds when N keeps at least half of O's share.

| Reader | Move | Share in O | Share in N | Floor holds |
| --- | --- | ---: | ---: | --- |
| M | report | 0.304 | 0.347 | yes |
| M | describe | 0.291 | 0.293 | yes |
| M | conclude | 0.093 | 0.103 | yes |
| D | report | 0.223 | 0.250 | yes |
| D | describe | 0.332 | 0.350 | yes |
| D | conclude | 0.099 | 0.106 | yes |

### Beside, deciding nothing

Sentences on which M and D split over each of the two pairs:

| Pair | O, sentences | O, share | N, sentences | N, share |
| --- | ---: | ---: | ---: | ---: |
| describe against report | 84 | 0.055 | 112 | 0.073 |
| conclude against report | 25 | 0.016 | 22 | 0.014 |

Kappa of O with report and describe as one move is 0.671, beside 0.671 for O and 0.675 for N.

Agreement per move, one against the rest: kappa (sentences M gave it / D gave it / both). These have no interval.

| Move | O | N |
| --- | ---: | ---: |
| apparatus | 0.844 (66 / 75 / 60) | 0.836 (66 / 81 / 62) |
| orient | 0.684 (85 / 100 / 65) | 0.653 (67 / 97 / 55) |
| describe | 0.693 (445 / 509 / 376) | 0.684 (448 / 536 / 386) |
| explain | 0.652 (183 / 148 / 114) | 0.672 (140 / 123 / 92) |
| report | 0.659 (465 / 341 / 301) | 0.671 (531 / 382 / 350) |
| support | 0.544 (71 / 125 / 56) | 0.596 (73 / 89 / 50) |
| qualify | 0.551 (60 / 80 / 40) | 0.488 (44 / 59 / 26) |
| conclude | 0.741 (143 / 152 / 113) | 0.717 (157 / 162 / 119) |
| other | 0.142 (13 / 1 / 1) | 0.284 (5 / 2 / 1) |

Share of each move, per reader and arm:

| Move | M in O | M in N | D in O | D in N |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 0.043 | 0.043 | 0.049 | 0.053 |
| orient | 0.056 | 0.044 | 0.065 | 0.063 |
| describe | 0.291 | 0.293 | 0.332 | 0.350 |
| explain | 0.120 | 0.091 | 0.097 | 0.080 |
| report | 0.304 | 0.347 | 0.223 | 0.250 |
| support | 0.046 | 0.048 | 0.082 | 0.058 |
| qualify | 0.039 | 0.029 | 0.052 | 0.039 |
| conclude | 0.093 | 0.103 | 0.099 | 0.106 |
| other | 0.008 | 0.003 | 0.001 | 0.001 |

Sentences a reader labelled differently in N than in O: M 348 of 1,531, D 260 of 1,531. The arms were read in separate requests, and no reader was read twice with the same wording, so how many of these changes come from the wording is not known. Which move they leave and enter:

| Move | M, leave | M, enter | D, leave | D, enter |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 4 | 4 | 6 | 12 |
| orient | 30 | 12 | 9 | 6 |
| describe | 99 | 102 | 73 | 100 |
| explain | 58 | 15 | 37 | 12 |
| report | 81 | 147 | 57 | 98 |
| support | 22 | 24 | 43 | 7 |
| qualify | 24 | 8 | 23 | 2 |
| conclude | 19 | 33 | 12 | 22 |
| other | 11 | 3 | 0 | 1 |

The main figure with each document left out in turn (a point figure; documents are numbered in the figure's order):

| Document left out | Sentences kept | N minus O |
| ---: | ---: | ---: |
| 1 | 1,501 | -0.004 |
| 2 | 1,499 | 0.004 |
| 3 | 1,441 | 0.002 |
| 4 | 1,502 | 0.001 |
| 5 | 1,465 | 0.008 |
| 6 | 1,512 | 0.006 |
| 7 | 1,520 | 0.004 |
| 8 | 1,465 | 0.004 |
| 9 | 1,425 | -0.013 |
| 10 | 1,389 | -0.001 |
| 11 | 1,444 | 0.018 |
| 12 | 1,468 | 0.007 |
| 13 | 1,415 | 0.002 |
| 14 | 1,434 | 0.011 |
| 15 | 1,478 | 0.005 |
| 16 | 1,516 | 0.006 |
| 17 | 1,416 | 0.010 |
| 18 | 1,414 | 0.005 |
| 19 | 1,384 | 0.015 |
| 20 | 1,509 | 0.004 |
| 21 | 1,435 | -0.002 |
| 22 | 1,519 | 0.004 |

### Limits, verbatim from the record

"LLM-on-LLM, no person judged a label; agreement is not correctness, and a sharper rule can make two readers agree on the wrong move; the wording came from sentences of MV-20's sections, and 15 of this draw's 22 documents are among MV-20's documents, though no section is shared; 22 documents, nine with one or two sections, so few documents carry the figure; the interval covers documents, not a second run of the readers; three definitions and three steps change together, so a gain is not traced to one of them; the unchanged "Not:" clauses of the other moves keep the old sense of report and conclude; at a standard error of 0.013 to 0.02 a true gain of 0.05 reads (2) in about 71 to 94 % of runs, one of 0.03 in a third to a half; reading (3) also comes out when the line makes agreement worse, so the figure is always given with it; the operator's page rests on L and D, this row on M and D."

### Requests and provenance

| Stage | Reader | Requests | Attempts | Failed jobs | Length cuts |
| --- | --- | ---: | ---: | ---: | ---: |
| `smoke` | M | 1 | 1 | 0 | 0 |
| `smoke` | D | 1 | 1 | 0 | 0 |
| `cloud` | M | 677 | 677 | 0 | 0 |
| `cloud` | D | 378 | 378 | 0 | 0 |
| All | | 1,057 | 1,057 | 0 | 0 |

The pass planned 1,052 first requests; 3 more were second attempts on three jobs of M, each answered in full then. No request was lost in transport. The journal keeps labels and not replies, so why those three first replies were no full answer cannot be told from it. The cap is 1,400 attempts. Each stage was run once and completed, with no waiting stop.

- Commit: 956855234b81285d14a978361aad789cbb416d83, worktree clean.
- Times (UTC): `smoke` 07:01:15 to 07:01:21, `cloud` 07:01:28 to 07:19:11, `read` from 07:19:20. The request stages take no lease.
- `read`: lease 51e869bcbf (`cpu:2`), threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5, 4.4 s.
- Private output in `output/moves/mv27-r313/`, sha256:

```
freeze.json    c5a6d8b7c23d1c84166d63ef3b3f6167d498dec1448ab7d3ec2bdeffbc2c1510
requests.jsonl 4346f369a2210f4faf0be01b09ebdb216a3e1ccdfa09e9b2453a22b2082c35df
results.json   487295ad40cad20de5d8f6b2dba52c50585df154a512540dfee03652399b791a
```
