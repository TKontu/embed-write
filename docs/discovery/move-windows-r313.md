# MV-24 step 1 · Windows of sentence groups against single sentences

**Status: the one `read` has been run (R313/A263) and the D-023 audit passes (PR #1289, issuecomment-7666843867).** Its figures are in "The read" below; the sections before it were written before the run and are unchanged. The rule is frozen in row MV-24 of `docs/todo-09-corpus.md`. By its order the module is reviewed and merged first, then read once in a lane of its own, and the D-023 audit comes before the reading is reported. The reference is the labels of two language models; no expert or operator judged anything.

## The command

From a clean checkout of main that holds the merged module. The private root `/work/embed-write/output` is fixed in the modules.

```
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-24 read" -- env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.move_windows read
```

It writes `/work/embed-write/output/moves/mv24-r313/results.json` once and prints only the path and its sha256, not the reading. No model, key, GPU or network is used. Expected peak memory is about 250 MB: a separate premise check that rebuilt the plan and loaded the 926 vectors, and did no more, peaked at 249 MB. The whole `read` has not been timed or measured on real data.

## How the module follows the row

| The row | In `experiments/move_windows.py` |
| --- | --- |
| MV-20's sentences, labels of L and D | `stored`: three MV-20 files by sha256, the plan rebuilt and compared with its freeze, a missing outcome refuses |
| A gap, change, no change, the rest left out and counted | `places`, `counts`: paragraphs as MV-20's prompts split them; one cause per left-out gap |
| The counts the row states | `check_counts`: any difference stops the read before a vector is opened |
| Vector minus its document's mean, unit length | `vectors_of` (`moves_zones.centred_vectors`), `unit` |
| Window inside the paragraph, cut off where it ends | `score`, `scores` |
| AUC, ties half; 2,000 resamples of documents, seed 24001, sorted by raw id | `aucs`, `figures`; a one-class resample is left out and counted |
| Rival w = 1 and the paired difference | `figures`, on the same resamples |
| The six readings, in order, on unrounded figures | `reading`; a figure that is not a number meets no bar and is stored as null |
| Beside: w = 2 and 5, paragraph shape, breaks against inside, one-sentence runs | `figures`, `break_shares`, `beside_runs` |

`results.json` also holds the row's limits, the sha256 of the module, of the modules it reuses and of every input, the commit, the settings, the thread caps, the lease and the peak memory.

## Settled here before the run

The row leaves these points open. All but the first concern figures that decide nothing.

- Percentiles interpolate linearly. The difference is AUC(3) minus AUC(1) within one resample. A sentence vector with no direction stops the read.
- A left-out gap gets the first cause that holds: an unanswered sentence, a sentence the readers label differently, an agreed "other".
- The other windows and the shape score get the same interval as the main figure, and each window is set against w = 1.
- A paragraph break is used by the same rule as a gap. The two shares of changes and their difference have intervals over the documents with a used place of either kind, from a fresh generator of the same seed.
- A one-sentence run counts when the sentences directly before and after it carry one and the same other move. Nothing is joined across a sentence that is unanswered, labelled "other" or, for the agreed labels, not agreed on. It is counted in the whole section and, separately, with all three sentences in one paragraph.

The row also says that 38 of the used gaps have three sentences on both sides and 31 have one on each. The read stores its own count of both (`sides`) and does not refuse on a difference. These two were not checked in this lane, whose packet limits the real-data check to the counts below.

## What was checked on real data

Only presence and counts; no score, AUC or distance was computed.

- Every job of arms L and D has an outcome, and each of the 926 sentences has a source paragraph and a usable vector (lease 9f8041c774).
- The row's counts are reproduced: 926 sentences, 317 used gaps, 164 change and 153 no change, 39 documents with a used gap, 35 with a change and 35 with a no-change gap (lease 7f45414550).

The command line is the module's only caller, by design: the row's step 2 is to use it.

## The read

**Audited (D-023), 0 material findings.** Run once, on the first start, with the command above at commit `a1cbeaca7cbde2af9b0a3483df66ecf6a23099e2`. All figures are from `results.json`, rounded to three places; the module took the reading from the unrounded ones.

**Reading (3), verbatim:** "windows see where moves change, no better than neighbouring sentences".

**Basis:** the labels of two LLM readers (MV-20's `L` and `D`) on 926 sentences of 40 sections from 40 documents. No person judged a boundary. The main figure rests on the 317 gaps both readers settle, from 39 documents: 164 change and 153 no change.

| AUC, change against no change | AUC | 95 % interval | Resamples left out |
| --- | --- | --- | --- |
| w = 3 | 0.676 | 0.610 to 0.740 | 0 of 2,000 |
| w = 1, neighbouring sentences | 0.751 | 0.694 to 0.806 | 0 of 2,000 |
| w = 3 minus w = 1 | -0.075 | -0.125 to -0.028 | 0 of 2,000 |

AUC(3) meets its two bars (at least 0.60, lower end above 0.50). The lower end of the difference is not above 0, so the last part of (2) fails and (3) holds. The whole interval of the difference is below 0: on these gaps the window of three ranks changes worse than two neighbouring sentences do. The frozen readings have no separate name for that.

**What the row names for this reading**, quoted from its "Leads to": "(2), (3) or (4): step 2, a row of its own, frozen before any request and on fresh sections: readers label whole segments cut by the window (w = 3 after (2), w = 1 after (3) or (4)) beside single sentences and beside random cuts with the same segment lengths inside the same paragraphs, since larger units agree more whatever the cut."

### The counts against the row's

| Count | The row | The read |
| --- | --- | --- |
| Sentences | 926 | 926 |
| Used gaps | 317 | 317 |
| Change / no change | 164 / 153 | 164 / 153 |
| Documents with a used gap | 39 | 39 |
| Documents with a change / a no-change gap | 35 / 35 | 35 / 35 |
| Used gaps with three sentences on both sides | 38 | 38 |
| Used gaps with one sentence on each side | 31 | 31 |

The paragraphs hold 604 gaps in all. 287 were left out: 286 where the readers differ on a sentence, 1 with an unanswered sentence, 0 for an agreed "other".

### Beside, deciding nothing

| AUC | AUC | 95 % interval | Minus AUC(1) | 95 % interval |
| --- | --- | --- | --- | --- |
| w = 2 | 0.718 | 0.656 to 0.776 | -0.033 | -0.076 to 0.007 |
| w = 5 | 0.671 | 0.603 to 0.737 | -0.080 | -0.130 to -0.030 |
| The paragraph's shape alone | 0.530 | 0.472 to 0.585 | not computed | not computed |

| Share of changes | Changes of used places | Share | 95 % interval |
| --- | --- | --- | --- |
| At paragraph breaks | 84 of 150 | 0.560 | 0.456 to 0.678 |
| Inside paragraphs | 164 of 317 | 0.517 | 0.433 to 0.601 |
| Difference | | 0.043 | -0.065 to 0.164 |

The shares are over the 40 documents with a used place of either kind. No resample was left out of any figure in these two tables.

| One-sentence runs between two runs of one other move | In the section | Inside one paragraph |
| --- | --- | --- |
| `L` | 90 | 42 |
| `D` | 94 | 40 |
| Agreed labels | 32 | 13 |

### Limits, verbatim from `results.json`

- "the reference is two LLM readers' sentence labels, so a boundary that single-sentence labelling places wrongly counts as true here"
- "only gaps both readers settle are used, which are the clearer ones"
- "the vectors are one model's (BGE-M3)"
- "the paragraphs are short, so w = 3 is mostly a cut-off window (by the row, 38 of the 317 gaps have three sentences on both sides, 31 have one on each, where w = 3 and w = 1 are the same)"
- "at this size a true AUC between about 0.53 and 0.62 mostly reads (6)"
- "step 1 cannot show that a person finds the windowed segments better"

### The run

- Lease 7b6c0c1eb3 (`cpu:2`), threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5.
- 8.9 s and a peak of 238,456 KiB, both by the module's own measure; `/usr/bin/time` is not installed on this machine.
- `experiments/move_windows.py` sha256 `54470a61b345456adda7192494cb061db5c5d7f60e90fa8459a8090457c33550`.
- `/work/embed-write/output/moves/mv24-r313/results.json` sha256 `c74c8c228d4218906c081daa1ae463bcc94a6bb8d14abcf3d9ca598f7e062d08`.

### Two cautions from the audit

- Part of w = 3's deficit goes with windows cut off on one side. Post hoc and deciding nothing: with equal numbers of sentences on both sides AUC(3) is 0.722 and the difference to w = 1 is -0.029 (-0.058 to 0.0004). The planner adds: the shape figure above shows only that a paragraph's shape does not predict a change.
- The reference was labelled sentence by sentence, which favours w = 1 by construction.
