# MV-24 step 1 · Windows of sentence groups against single sentences

**Status: built and tested on invented data. The `read` has not been run, so this note holds no result.** The rule is frozen in row MV-24 of `docs/todo-09-corpus.md`. By its order the module is reviewed and merged first, then read once in a lane of its own, and the D-023 audit comes before the reading is reported. The reference is the labels of two language models; no expert or operator judged anything.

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
