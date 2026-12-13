# MV-36 · Does an encoder that reads the whole section give the moves two language models agree on?

The rule is row MV-36 of `docs/todo-09-corpus.md` (D-088). The run and its reading, audited (D-023), are under "The run (step 2)". The sections before it are step 1's (R313/A282, 2026-12-13), written before anything was trained on the stored labels. The record is `experiments/preregistration/move_tagger.json`; it counts from its strong-model review and merge (D-034). Every label is a language model's.

## What exists

- `experiments/move_tagger.py` with `freeze`, `smoke`, `fit` and `read`. The last three refuse until the record stands on main.
- A training environment outside every checkout, `/work/embed-write-train/venv`: Python 3.12.3, torch 2.15.0 (CUDA 13.2), transformers 5.27.1, tokenizers 0.23.3, numpy 2.5.5, and `pysbd` 0.3.4, which the project's loaders import. All 60 packages and their versions are in the record.
- The weights and tokenizer of `answerdotai/ModernBERT-base`, fetched once from the publisher at revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`; the sha256 of the five files are in the record.
- One freeze, `output/moves/mv36-r313/freeze.json` (private), sha256 `e3d5c46573140ddce271a14b75e46b528dfc595a1cfbd008ff311cd9d030a0b1`.

## What the freeze counted

| What | Count |
| --- | ---: |
| Sentences with both readers' labels | 4,153 |
| of these, a move from both | 4,105 |
| of these, the same move (agreed) | 3,063 |
| Documents | 48 |
| Sections | 204 |
| Frame sentences read as input, also those without a label | 4,358 |
| Agreed sentences on MV-20's sections | 681 |
| of these, answered by the local reader L (the basis of Q) | 680 |

| Fold | Documents | Agreed sentences |
| ---: | ---: | ---: |
| 0 | 9 | 609 |
| 1 | 9 | 606 |
| 2 | 10 | 615 |
| 3 | 10 | 616 |
| 4 | 10 | 617 |

The folds are MV-31's. Tokens per section, separators and start token counted: minimum 212, quartiles 408.75, 602 and 769.75, maximum 1,855. The limit is 8,000, so **no section is cut** and the row's limit on lost context does not arise.

## For step 2

- The order is `smoke`, `fit`, `read`. The first two run with the training environment's Python under a lease for a card and `cpu:8`, `read` with the gate's Python.
- A trial update with the published weights on two invented sections of 1,861 tokens peaked at 2.9 GB allocated, in bfloat16 autocast on an RTX A2000. It was made outside the module's `smoke`, which is still to be run.
- `fit` can be started again: what is stored is not trained again. It keeps 20 models of about 0.6 GB each.
- This release of `transformers` downloads compiled kernels from the publisher's hub for a model that goes to a card, unless told not to. The module switches that off and refuses if it is on.
- L left one of MV-20's 681 agreed sentences unanswered. The kappa of 0.749 on record counts it as a miss; Q, by the row's words, leaves it out.
- What the lane chose where the row is silent is listed in the module's docstring and in the record under `chosen_by_the_lane`.

## The run (step 2)

R313/A284, 2026-12-13. **D-023 audit (a strong model, LLM-built, one auditor, its own script; PR #1340, issuecomment-7678178802): passes with notes, 1 material, taken in under "Each seed alone".** 791 values recomputed against the stored results and 662 table cells checked, 0 differ; no figure and not the reading changed.

**Reading (4), verbatim:** "the section tagger is clearly better than the probe; it is not shown to come as near the local reader as the bar asks". Its qualifier: "against labels of two language models, which also trained it; documents held out; no expert or operator judgment". The row gives it with Q's interval, -0.107 to -0.017, and with whether its upper end is under 0: **it is**.

**Leads to** (the row's words): "one row decides between more labels (4,153 are stored; the research asks for 10,000 to 30,000) and the tagger as a provisional layer under the reader".

**Basis:** labels of two language models, M (MiniMax-M3) and D (deepseek-v4-flash), which also trained the tagger T; L is the local reader. 48 documents, whole documents held out. No expert or operator judged a label, so a kappa here is agreement with two models, not correctness.

### The main figures

Intervals are 95 %, from 2,000 resamples of whole documents. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Figure | Value | 95 % interval | Sentences | Documents | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: |
| (a) kappa(T, agreed) | 0.696 | 0.665 to 0.723 | 3,063 | 48 | 0 |
| P, (a) minus arm C's kappa | 0.272 | 0.240 to 0.303 | 3,063 | 48 | 0 |
| Q, kappa(T, agreed) minus kappa(L, agreed), MV-20's sections | -0.062 | -0.107 to -0.017 | 680 | 40 | 0 |

How the reading falls out, in the row's order:

- (1) does not hold: every final model's loss is a number, and the lowest training agreement is 0.901, over the floor of 0.60.
- (2) does not hold: the lower end of (a), 0.665, meets its bar of 0.55, but the lower end of Q, -0.107, is not above -0.10. It misses by 0.007. Seed 36001 decides the side: see "Each seed alone".
- (3) does not hold: the upper end of P, 0.303, is not under 0.10.
- (4) holds: the lower end of P, 0.240, is above 0.10.

Arm C, refitted in `read`, gave 0.4242 as it must.

### The chosen pair per fold

| Test fold | Set-aside fold | Rate | Epochs | Its set-aside kappa |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1e-4 | 12 | 0.711 |
| 1 | 2 | 1e-4 | 11 | 0.682 |
| 2 | 3 | 1e-4 | 10 | 0.713 |
| 3 | 4 | 1e-4 | 12 | 0.677 |
| 4 | 0 | 1e-4 | 12 | 0.668 |

The highest rate offered was chosen in all five folds, at 10 to 12 of the 12 epochs. The search offered nothing beyond either.

### The final models

Three per test fold, and under them the five of the arm on agreed sentences only, which decides nothing. "Agreement" is the share of the agreed sentences of its own training folds on which a model gives the agreed move.

| Test fold | Seed | Loss a number | Last epoch loss | Updates | Agreed in training | Agreement | Seconds | Lease |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 36001 | yes | 0.439 | 948 | 2,454 | 0.974 | 485.2 | c84a9459e5 |
| 0 | 36002 | yes | 0.185 | 948 | 2,454 | 1.000 | 362.5 | 6e966188b2 |
| 0 | 36003 | yes | 0.188 | 948 | 2,454 | 1.000 | 323.3 | 6e966188b2 |
| 1 | 36001 | yes | 0.228 | 924 | 2,457 | 1.000 | 526.6 | 6e966188b2 |
| 1 | 36002 | yes | 0.212 | 924 | 2,457 | 1.000 | 361.8 | 6e966188b2 |
| 1 | 36003 | yes | 0.215 | 924 | 2,457 | 1.000 | 335.5 | 6e966188b2 |
| 2 | 36001 | yes | 0.708 | 820 | 2,448 | 0.901 | 188.7 | 6e966188b2 |
| 2 | 36002 | yes | 0.225 | 820 | 2,448 | 1.000 | 197.8 | 6e966188b2 |
| 2 | 36003 | yes | 0.223 | 820 | 2,448 | 1.000 | 188.4 | 6e966188b2 |
| 3 | 36001 | yes | 0.236 | 984 | 2,447 | 1.000 | 248.1 | 6e966188b2 |
| 3 | 36002 | yes | 0.198 | 984 | 2,447 | 1.000 | 378.9 | 6e966188b2 |
| 3 | 36003 | yes | 0.198 | 984 | 2,447 | 1.000 | 353.9 | 6e966188b2 |
| 4 | 36001 | yes | 0.204 | 996 | 2,446 | 1.000 | 231.6 | 6e966188b2 |
| 4 | 36002 | yes | 0.203 | 996 | 2,446 | 1.000 | 227.4 | 6e966188b2 |
| 4 | 36003 | yes | 0.202 | 996 | 2,446 | 1.000 | 273.5 | 6e966188b2 |
| 0 | agreed only, 36001 | yes | 0.000 | 948 | 2,454 | 1.000 | 276.9 | 6e966188b2 |
| 1 | agreed only, 36001 | yes | 0.000 | 924 | 2,457 | 1.000 | 303.1 | 6e966188b2 |
| 2 | agreed only, 36001 | yes | 0.001 | 820 | 2,448 | 1.000 | 186.3 | 6e966188b2 |
| 3 | agreed only, 36001 | yes | 0.000 | 984 | 2,447 | 1.000 | 251.0 | 6e966188b2 |
| 4 | agreed only, 36001 | yes | 0.000 | 996 | 2,446 | 1.000 | 391.8 | 6e966188b2 |

All ran in bfloat16 autocast on an NVIDIA RTX A2000 12GB (card 4).

### Beside, deciding nothing

**Each seed alone**, kappa against the agreed move: 36001 0.537, 36002 0.702, 36003 0.696; the three together 0.696. Seed 36001 is far lower, and the side of Q's bar on which the reading falls rests on it (the audit's figures, exploratory, deciding nothing). Its five models give 0.428, 0.734, 0.243, 0.595 and 0.694 on their own test folds; the ten of the other seeds 0.663 to 0.732. All five start late: their training loss in the second epoch, 1.84 to 1.90, is that of giving every sentence the class shares of the training set, where nine of the other ten are at 1.19 to 1.41; those of folds 0 and 2 leave it so late that the schedule ends first. Every stored model is finite and none is far from the published weights, so this is a stalled start at the highest rate offered, tied to the seed; its cause is not known and nothing was trained again. The floor of reading (1) does not catch it: the model that fits 0.901 of its training sentences gives 0.243 held out. Without seed 36001 the mean of the other two gives (a) 0.711 [0.679, 0.736], P 0.286 [0.254, 0.318] and Q -0.046 [-0.090, -0.004], which would meet the bars of reading (2). The frozen rule takes the mean of the three, so reading (4) stands. What holds either way: Q's upper end is under 0, so the tagger is under the local reader on these sentences, by about 0.05 to 0.06; whether by less than 0.10 is not settled at this size.

**The arm trained on agreed sentences only** (hard labels, seed 36001, the chosen pair): 0.623. One seed, the one that starts late, against the mean of three: this does not show that soft targets are better.

**Kappa with each reader**, `other` a class of its own:

| Sentences | T with M | T with D | L with M | L with D | M with D |
| --- | ---: | ---: | ---: | ---: | ---: |
| all both readers labelled (4,153) | 0.574 | 0.577 | | | 0.679 |
| MV-20's sections (925) | 0.561 | 0.569 | 0.583 | 0.653 | 0.679 |

**Report and describe as one move:** T with the agreed move 0.685; M with D 0.688 (the first on the 3,063 agreed sentences, the second on all 4,153; not the same sentences).

**Per move**, on the 3,063 agreed sentences; macro-F1 over the eight moves 0.706:

| Move | Agreed sentences | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 133 | 0.722 | 0.932 | 0.814 |
| orient | 225 | 0.684 | 0.802 | 0.739 |
| describe | 995 | 0.877 | 0.773 | 0.822 |
| explain | 332 | 0.681 | 0.661 | 0.671 |
| report | 738 | 0.840 | 0.780 | 0.809 |
| support | 162 | 0.438 | 0.710 | 0.542 |
| qualify | 139 | 0.468 | 0.631 | 0.537 |
| conclude | 339 | 0.670 | 0.764 | 0.714 |

**What T said where M and D agree.** Rows are the move of M and D, columns T's:

| M and D | apparatus | orient | describe | explain | report | support | qualify | conclude | other | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | 96 | 5 | 23 | 0 | 4 | 4 | 0 | 1 | 0 | 133 |
| orient | 2 | 154 | 35 | 5 | 7 | 3 | 5 | 13 | 1 | 225 |
| describe | 0 | 13 | 873 | 23 | 62 | 6 | 4 | 14 | 0 | 995 |
| explain | 0 | 6 | 43 | 226 | 21 | 4 | 14 | 18 | 0 | 332 |
| report | 2 | 1 | 78 | 15 | 620 | 8 | 7 | 7 | 0 | 738 |
| support | 3 | 5 | 21 | 13 | 45 | 71 | 1 | 3 | 0 | 162 |
| qualify | 0 | 3 | 13 | 26 | 17 | 1 | 65 | 14 | 0 | 139 |
| conclude | 0 | 5 | 44 | 34 | 19 | 3 | 7 | 227 | 0 | 339 |

**By the tagger's highest probability**, eight bands, no rescaling, on the 4,105 sentences with a move from both readers:

| Band | Sentences | Lowest | Highest | Mean probability | Same as M | Same as D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 514 | 0.232 | 0.483 | 0.402 | 0.350 | 0.344 |
| 2 | 513 | 0.483 | 0.579 | 0.530 | 0.481 | 0.483 |
| 3 | 513 | 0.579 | 0.669 | 0.625 | 0.581 | 0.591 |
| 4 | 513 | 0.669 | 0.760 | 0.715 | 0.639 | 0.641 |
| 5 | 513 | 0.761 | 0.862 | 0.813 | 0.719 | 0.710 |
| 6 | 513 | 0.862 | 0.949 | 0.909 | 0.758 | 0.745 |
| 7 | 513 | 0.949 | 0.989 | 0.972 | 0.871 | 0.885 |
| 8 | 513 | 0.989 | 1.000 | 0.996 | 0.949 | 0.940 |

**(a) by source row:**

| Source row | Agreed sentences | kappa |
| --- | ---: | ---: |
| MV-20 | 681 | 0.689 |
| MV-27 | 1,125 | 0.721 |
| MV-28 | 1,257 | 0.677 |

**The set-aside curves**, kappa after each epoch (seed 36000):

| Test fold | Rate | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2e-5 | 0.100 | 0.315 | 0.532 | 0.531 | 0.551 | 0.585 | 0.571 | 0.586 | 0.573 | 0.583 | 0.587 | 0.598 |
| 0 | 5e-5 | 0.237 | 0.550 | 0.620 | 0.648 | 0.653 | 0.632 | 0.681 | 0.686 | 0.683 | 0.676 | 0.682 | 0.674 |
| 0 | 1e-4 | 0.270 | 0.546 | 0.631 | 0.677 | 0.658 | 0.676 | 0.655 | 0.689 | 0.699 | 0.684 | 0.702 | 0.711 |
| 1 | 2e-5 | 0.062 | 0.267 | 0.442 | 0.503 | 0.470 | 0.504 | 0.521 | 0.537 | 0.499 | 0.508 | 0.510 | 0.508 |
| 1 | 5e-5 | 0.213 | 0.358 | 0.517 | 0.584 | 0.582 | 0.596 | 0.618 | 0.610 | 0.604 | 0.582 | 0.603 | 0.601 |
| 1 | 1e-4 | 0.178 | 0.587 | 0.529 | 0.629 | 0.614 | 0.659 | 0.668 | 0.630 | 0.666 | 0.658 | 0.682 | 0.677 |
| 2 | 2e-5 | 0.137 | 0.213 | 0.471 | 0.527 | 0.576 | 0.611 | 0.601 | 0.604 | 0.604 | 0.603 | 0.610 | 0.607 |
| 2 | 5e-5 | 0.172 | 0.427 | 0.592 | 0.608 | 0.608 | 0.621 | 0.678 | 0.664 | 0.656 | 0.679 | 0.654 | 0.656 |
| 2 | 1e-4 | 0.204 | 0.503 | 0.635 | 0.665 | 0.634 | 0.708 | 0.689 | 0.694 | 0.680 | 0.713 | 0.699 | 0.701 |
| 3 | 2e-5 | 0.061 | 0.380 | 0.442 | 0.577 | 0.591 | 0.607 | 0.581 | 0.613 | 0.625 | 0.601 | 0.616 | 0.615 |
| 3 | 5e-5 | 0.086 | 0.485 | 0.525 | 0.625 | 0.620 | 0.646 | 0.646 | 0.632 | 0.658 | 0.662 | 0.666 | 0.662 |
| 3 | 1e-4 | 0.337 | 0.567 | 0.602 | 0.624 | 0.646 | 0.651 | 0.656 | 0.647 | 0.669 | 0.672 | 0.656 | 0.677 |
| 4 | 2e-5 | 0.127 | 0.298 | 0.457 | 0.493 | 0.520 | 0.531 | 0.520 | 0.541 | 0.547 | 0.548 | 0.545 | 0.546 |
| 4 | 5e-5 | 0.156 | 0.432 | 0.567 | 0.572 | 0.598 | 0.606 | 0.628 | 0.631 | 0.637 | 0.656 | 0.659 | 0.648 |
| 4 | 1e-4 | 0.211 | 0.538 | 0.583 | 0.570 | 0.646 | 0.625 | 0.627 | 0.613 | 0.633 | 0.638 | 0.662 | 0.668 |

**Time** over all 204 sections, one section at a time, with fold 0's final models:

| Where | Models | Seconds a section, median | 95th percentile | Per 1,000 words, median | 95th percentile |
| --- | --- | ---: | ---: | ---: | ---: |
| NVIDIA RTX A2000 12GB | one model | 0.049 | 0.097 | 0.110 | 0.162 |
| NVIDIA RTX A2000 12GB | three together | 0.149 | 0.279 | 0.324 | 0.466 |
| CPU, 8 threads | one model | 0.442 | 0.974 | 0.979 | 1.184 |
| CPU, 8 threads | three together | 1.316 | 2.912 | 2.933 | 3.487 |

The card was shared with other jobs' leases and the machine was busy, so these times are for this box as it then was.

MV-32's labels of L were not compared with the tagger: the frozen module does not read them.

### As a baseline (the audit's wording)

As a baseline on the old scheme: the figures to lay beside a new scheme's are kappa of T with each reader on all 4,153 sentences, 0.574 and 0.577, beside 0.679 between the two readers; the tagger is about 0.10 under what the readers reach with each other, from about 3,300 training sentences of 38 or 39 documents. (a), 0.696, is on the sentences where the readers agree, the easier ones, and is not to be laid beside a kappa between two readers or beside D-093's bar of 0.6 between readers. None of these is a share of right labels. None carries over to other categories, other readers, yes/no marks, stretches of long sections or other subject areas. The mean of three holds weak models of one seed, so 0.696 is under what three sound models would give (two give 0.711), the three single-seed figures are not a spread between sound models, and the bands of highest probability are those of this mean, not a calibration. The times are for this box under load.

### Limits, verbatim from the record

"the tagger learns M's and D's habits, so its agreement with them flatters it against L, which learnt from neither; agreed sentences are the easier ones; two language models can agree on a wrong move, and a student copies that; documents are held out, kinds of document are not; MV-28's labels came from requests of one paragraph; the targets are two hard labels averaged, not a reader's own probabilities; 4,153 sentences are under what the research recommends, so a reading under the bars may be the size and not the method; the pair is chosen on one set-aside fold; one model family, base size only; no heading and no paragraph mark in the input; a section that is cut loses the context across the cut (the research advises an overlap; the freeze says how many are cut); times are for this box."

No section was cut, so the limit on lost context across a cut does not arise.

### Starts and provenance

Every start, in UTC, all on card 4 (NVIDIA RTX A2000 12GB) but `read`, which uses no card:

| Stage | Start | End | Lease | Outcome |
| --- | --- | --- | --- | --- |
| `smoke` | 14:00:11 | 14:00:34 | ea72d1c240 | passed: one update on two invented sections of 1,861 tokens, loss a number, peak 2.9 GiB allocated |
| `fit` 1 | about 14:04 | about 16:24 | c84a9459e5 | ended unfinished with the session that ran it; 15 search models and the first final model stored |
| `fit` 2 | 16:52:58 | by 18:35:27 | 6e966188b2 | complete: the other 19 models, the predictions and the times |
| `read` | 18:35:32 | 18:35:52 | 3bae9aeb88 | complete, run once |

- **Why `fit` started twice:** the Codex session that ran the lane reached its usage limit and ended, and its fit ended with it. Its log shows no error from the module. A Claude lane went on (D-008) with the same command under a new lease on the same card claim. Before it did, no fit process was running and no partial file stood in the output folder. Nothing stored was changed or trained again.
- `smoke` and `fit` claimed `gpu.a2000#4:6GB` and `cpu:8`, `read` `cpu:4`. The process held about 4.1 GB of the card at each of the first three searches. No start ran out of memory.
- Commit 227bb5585368f33532f7dc9797f5fa7dcd7dfcca for every stage, worktree clean; module sha256 as in the record.
- Threads (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`): 8 for `smoke` and `fit`, 4 for `read`; numpy 2.5.5. `PYTHONDONTWRITEBYTECODE=1` was also set.
- No request was sent to any language model.
- Private output in `output/moves/mv36-r313/`, sha256:

```
freeze.json     e3d5c46573140ddce271a14b75e46b528dfc595a1cfbd008ff311cd9d030a0b1
predictions.npz 4661a84afea71158619d975f81043f0379728f348d0caae1ca48044cd21b00a6
results.json    a8026de1801e8797ce235f7ba11747e00907651dc62ccb4e036ba67a5e2c4aef
```
