# MV-28 · The readers mark the groups of sentences themselves

Step 1 (R313/A269): the module, its tests, the private freeze and the record. **No request was sent to any model or provider, and no reading exists.** The rule is row MV-28 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_groups.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). No expert or operator judged anything here.

## What is frozen

| Count | The row | The freeze |
| --- | ---: | ---: |
| Paragraphs with two or more frame sentences | 431 | 431 |
| Their sentences | 1,696 | 1,696 |
| Gaps between neighbouring sentences | 1,265 | 1,265 |
| Their sections | 88 | 88 |
| Their documents | 37 | 37 |
| Sentences in the longest paragraph | 14 | 14 |
| First requests | 1,724 | 1,724 |

A freeze with any other count stops. Each reader gets 862 first requests, 431 per arm, and one smoke request beside these. The cap is 2,200 attempts, smoke included, so 474 are left for retries if the smoke takes two.

Arm S is MV-20's prompt unchanged. Arm G replaces two of its paragraphs with the row's exact strings. Both templates stand in full in the record under `prompt.templates`, without corpus text.

## Choices the row left open, fixed before any request

- In G a line of a right shape whose name is not known, such as an echoed step of the procedure, is a group without a known name. The reply is then no answer, as S refuses it (the planner's, from the review of PR #1298, n1).
- In G a line of another shape is passed over. The exception is a line that S would read as numbered, with a number outside 1 to n (`9 - report`): such a reply is no answer in either arm. A range, its mark and its name stand on one line, and square brackets come in pairs.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap only, and three losses in a row stop the pass, which can be resumed (as MV-20 and MV-26).
- "A job without an outcome" is one whose three attempts gave no full answer; its whole paragraph is unanswered. While any job has not been tried to its end, after a stop or at the cap, `read` refuses.
- The smoke's ceiling of four requests is for both readers together. Reaching it stops the smoke for the planner.
- A reader that cuts no gap in S cannot fall below half of that in G.
- Beside, deciding nothing: the cut shares, the raw agreement, the moves of the sentences and the one-sentence runs rest on the paragraphs of the main figure. A one-sentence run counts as in MV-24, inside a paragraph and among the eight moves. The figures by paragraph length and by the ends of groups have the main figure's interval. The figure without one document and a reader's S against its S in MV-26 are point figures; the latter needs no answer of the other reader or of G.

## For the reviewer

- The sending order puts S first in 46 of the 88 sections and G first in 42. This is the row's seed, left as it fell.
- The sender, the checks before it and the reading of the journal are MV-26's, run from a private instance of `move_segments`. The shared sender gives the parser a reply without its arm, so this module marks the replies to G's prompt. The journal keeps `[move, number of its group]` per sentence in G, which the figure by the ends of groups needs.
- `freeze` reads MV-26's stored single-sentence labels, pinned by hash, to check that they are 986 sentences and 800 gaps of these paragraphs. They enter only the noise guide beside the main figure; no figure was computed from them.
- Every stage but `freeze` refuses until the record stands byte for byte on `origin/main`, as last fetched, so step 2 fetches first. The module does not check that MV-27's requests have ended; the row asks for that before step 2.
- The counts of requests and failed jobs in the result are per reader, the unanswered shares per reader and arm.
- A change to the module or to one of the 15 pinned modules needs a new freeze and a new record.
- `smoke`, `cloud` and `read` have run on fakes only.

Frozen once, under lease 590cbb2dc4 (`cpu:2`), with OpenBLAS, OpenMP and MKL capped at 2 threads (D-081). Section texts are read one document at a time.

```
freeze_sha256=d9ebf5a4556f1865217048b30916b7afc914288640ad058c25cbb00755e8d50a
module_sha256=b20c03199c2dd41aee94e360ecd62e17271018676f58bb66e73e6f7d95d40a2d
```

## The run (step 2)

R313/A270, 2026-12-13. **Unaudited: the D-023 audit comes before the reading is reported.** The sections above were written before any request and are unchanged.

**Reading (3), verbatim:** "marking the groups does not help by 0.10 or more; a smaller gain is not excluded". Its qualifier: "on labels of two language models, 431 paragraphs in 88 sections of 37 documents, no expert or operator judgment".

**The figure that always goes with it:** marking the groups made agreement on where a move ends lower, not higher: kappa 0.417 in G against 0.619 in S, difference -0.202 (95 % -0.260 to -0.140). The whole interval is below 0. The record's limits say that this reading also comes out when marking the groups makes agreement worse; that is the case here.

**Basis:** two LLM readers (M is MiniMax-M3, D is deepseek-v4-flash); the main figure uses 1,265 gaps in 431 paragraphs, out of 431 paragraphs and 1,265 gaps in 88 sections of 37 documents. No person judged a label. Every kappa is between M and D unless said otherwise. S is single sentences, G the groups the reader marks.

**Leads to** (the row's words for this reading): "the highlights stay built from sentence labels, no further way to cut is tried on these readers, and where the readers differ on a boundary the page is to show it as unsettled".

### The main figure

Kappa is on cut or not at a gap between two neighbouring sentences. Intervals are from 2,000 document resamples. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Figure | Gaps | Documents | Kappa G | Kappa S | G minus S | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main: G minus S | 1,265 | 37 | 0.417 | 0.619 | -0.202 | -0.260 to -0.140 | 0 |

Reading (1) needs an unanswered share above 0.10; there is none. Reading (2) needs a difference of at least 0.05 and a lower end above 0; neither holds. Reading (3) needs an upper end under 0.10, and the upper end is -0.140.

Unanswered share of the sentences:

| Arm | M | D |
| --- | ---: | ---: |
| S | 0.000 | 0.000 |
| G | 0.000 | 0.000 |

The half-share floor of reading (2): each reader's share of cut gaps. It holds when G keeps at least half of S's share.

| Reader | Share in S | Share in G | Floor holds |
| --- | ---: | ---: | --- |
| M | 0.603 | 0.557 | yes |
| D | 0.591 | 0.387 | yes |

### Beside, deciding nothing

The moves of the sentences, and the main figure with the end of a group as the cut in G, also between two groups of one move (S as in the main figure):

| Figure | Sentences | Documents | Kappa G | Kappa S | G minus S | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Moves of the sentences | 1,696 | 37 | 0.552 | 0.686 | -0.133 | -0.169 to -0.098 | 0 |

| Figure | Gaps | Documents | Kappa G | Kappa S | G minus S | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ends of groups as cuts in G | 1,265 | 37 | 0.173 | 0.619 | -0.446 | -0.510 to -0.372 | 0 |

Share of cut gaps per reader, raw agreement of M and D on cut or not, and one-sentence runs standing between two runs of one other move (MV-24's sign of ragged boundaries):

| Arm | Gaps | Cut by M | Cut by D | Raw agreement | One-sentence runs, M | One-sentence runs, D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 1,265 | 0.603 | 0.591 | 0.817 | 105 | 101 |
| G | 1,265 | 0.557 | 0.387 | 0.701 | 81 | 27 |

Each reader's S here against its own S in MV-26, kappa on cut or not between the reader's two runs, as a guide to noise (the requests were cut otherwise there; point figures):

| Reader | Gaps in both | Documents | Kappa |
| --- | ---: | ---: | ---: |
| M | 800 | 35 | 0.648 |
| D | 800 | 35 | 0.796 |

The main figure by paragraph length:

| Sentences in the paragraph | Gaps | Documents | Kappa G | Kappa S | G minus S | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 to 3 | 344 | 34 | 0.345 | 0.603 | -0.258 | -0.374 to -0.148 | 0 |
| 4 to 6 | 555 | 34 | 0.423 | 0.603 | -0.181 | -0.282 to -0.064 | 0 |
| 7 or more | 366 | 27 | 0.489 | 0.655 | -0.165 | -0.265 to -0.055 | 0 |

Unanswered share of the sentences by paragraph length:

| Sentences in the paragraph | S, M | S, D | G, M | G, D |
| --- | ---: | ---: | ---: | ---: |
| 2 to 3 | 0.000 | 0.000 | 0.000 | 0.000 |
| 4 to 6 | 0.000 | 0.000 | 0.000 | 0.000 |
| 7 or more | 0.000 | 0.000 | 0.000 | 0.000 |

The main figure with each document left out in turn (a point figure; documents are numbered in the figure's order):

| Document left out | Gaps kept | G minus S |
| ---: | ---: | ---: |
| 1 | 1,244 | -0.205 |
| 2 | 1,241 | -0.199 |
| 3 | 1,241 | -0.203 |
| 4 | 1,203 | -0.199 |
| 5 | 1,244 | -0.198 |
| 6 | 1,218 | -0.192 |
| 7 | 1,213 | -0.197 |
| 8 | 1,226 | -0.194 |
| 9 | 1,229 | -0.196 |
| 10 | 1,222 | -0.196 |
| 11 | 1,233 | -0.211 |
| 12 | 1,226 | -0.191 |
| 13 | 1,228 | -0.198 |
| 14 | 1,234 | -0.203 |
| 15 | 1,221 | -0.199 |
| 16 | 1,223 | -0.204 |
| 17 | 1,260 | -0.205 |
| 18 | 1,230 | -0.210 |
| 19 | 1,240 | -0.208 |
| 20 | 1,215 | -0.203 |
| 21 | 1,247 | -0.198 |
| 22 | 1,219 | -0.204 |
| 23 | 1,221 | -0.203 |
| 24 | 1,219 | -0.211 |
| 25 | 1,226 | -0.211 |
| 26 | 1,189 | -0.208 |
| 27 | 1,251 | -0.207 |
| 28 | 1,251 | -0.205 |
| 29 | 1,256 | -0.201 |
| 30 | 1,247 | -0.201 |
| 31 | 1,235 | -0.204 |
| 32 | 1,221 | -0.202 |
| 33 | 1,248 | -0.204 |
| 34 | 1,230 | -0.192 |
| 35 | 1,237 | -0.204 |
| 36 | 1,198 | -0.197 |
| 37 | 1,254 | -0.202 |

### Limits, verbatim from the record

"LLM-on-LLM, no person judged a boundary; agreement is not correctness, and two readers can agree on coarser groups that miss a true change; the form of the answer and the advice to cut only where the move changes come together, so a gain is not traced to one of them; kappa depends on how often a gap is cut, which the arms may change; the sections are not fresh; paragraphs of more than five sentences are longer than MiniMax was asked before and may go unanswered more often, or be labelled less steadily in S, which would count for G (506 of the 1,265 gaps; the figure by paragraph length shows it); at 79 of the 1,265 gaps text that is no frame sentence stands between the two sentences, though G's prompt says they follow one another; reading (3) also comes out when marking the groups makes agreement worse, or when the gain meets its bars and a reader cuts less than half as often, so the figure and the cut shares are always given with it; boundaries at paragraph breaks are taken as given; the interval covers documents, not a second run of the readers; the standard error of the difference is guessed at 0.02 to 0.03, so a true gain of 0.08 reads (2) in about 70 to 95 % of runs and one of 0.05 in a third to a half; the operator's page rests on L and D, this row on M and D."

### Requests and provenance

| Stage | Reader | Requests | Attempts | Failed jobs | Length cuts |
| --- | --- | ---: | ---: | ---: | ---: |
| `smoke` | M | 1 | 1 | 0 | 0 |
| `smoke` | D | 1 | 1 | 0 | 0 |
| `cloud` | M | 868 | 868 | 0 | 0 |
| `cloud` | D | 862 | 862 | 0 | 0 |
| All | | 1,732 | 1,732 | 0 | 0 |

The pass planned 1,724 first requests; 6 more were second and third attempts on five jobs of M, each answered in full in the end. No request was lost in transport. The journal keeps labels and not replies, so why those six replies were no full answer cannot be told from it. The cap is 2,200 attempts. Each stage was run once and completed, with no waiting stop.

- Commit: c44e517a7758cba0a96c81575fc699f5a4d297c9, worktree clean.
- Times (UTC): `smoke` 08:02:42 to 08:02:46, `cloud` 08:02:50 to 08:29:16, `read` from 08:29:28. The request stages take no lease.
- `read`: lease e80c9a1b5c (`cpu:2`), threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5, 6.7 s.
- Private output in `output/moves/mv28-r313/`, sha256:

```
freeze.json    d9ebf5a4556f1865217048b30916b7afc914288640ad058c25cbb00755e8d50a
requests.jsonl 9d7fc7ce48897eaff7cf6da9f81414d967840cff365b8ddfad03fce600aa349d
results.json   1bbcadbe30911e75b9e4d21758bb2181940643e6bc48a95ebf322217c8a46ec9
```
