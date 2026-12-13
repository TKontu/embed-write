# MV-31 · Does a probe on the stored sentence vectors give the moves two language models agree on?

R313/A274, 2026-12-13. **Unaudited, the D-023 audit comes before the reading is reported.** The rule is row MV-31 of `docs/todo-09-corpus.md`, frozen before any build; the points it left open were settled in the docstring of `experiments/move_probe.py`, committed before the read. No request was sent to any model.

**Reading (4), verbatim:** "the vectors carry part of these moves, not enough to stand in for a reader". Its qualifier: "against labels two language models agree on, documents held out, no expert or operator judgment".

**Leads to** (the row's words for this reading): "move notes offline need a language model as reader; this linear probe on these vectors is not tried again for sentence moves, and the planner proposes a local reader (MV-20's L) for the product in a decision".

**Basis:** 4,153 sentences in 204 sections of 48 documents, each labelled by two LLM readers (M is MiniMax-M3, D is deepseek-v4-flash) under the inventory as it is. No person judged a label. A sentence counts when both readers gave the same one of the eight moves: 3,063 sentences in 48 documents. The probe is a linear softmax on stored BGE-M3 vectors (frame version 3), five folds, no document in both training and test.

## The main figure

Kappa is between the predicted and the agreed move, pooled over the folds. Intervals are from 2,000 document resamples with the predictions fixed. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Arm | Kappa | 95 % interval | Resamples left out |
| --- | ---: | --- | ---: |
| A, place and length | 0.055 | 0.040 to 0.073 | 0 |
| B, vector less its document's mean | 0.406 | 0.378 to 0.431 | 0 |
| C, A then B | 0.424 | 0.391 to 0.451 | 0 |
| C minus A | 0.369 | 0.328 to 0.403 | 0 |

- Reading (1) needs a fit that did not converge; all 15 converged.
- Reading (2) needs kappa(B) of at least 0.50; it is 0.406, and its upper end is 0.431. The gain of C over A clears its bar of 0.10.
- Reading (3) needs the upper ends of B and C both under 0.40; neither is.
- Reading (4) needs the lower end of C minus A above 0; it is 0.328.

## Population and labels

| Source | Sections | Sentences read by both | Labelled sentences |
| --- | ---: | ---: | ---: |
| MV-20 | 40 | 926 | 681 |
| MV-27 | 76 | 1,531 | 1,125 |
| MV-28 | 88 | 1,696 | 1,257 |

No section is in two of the draws, and every sentence has a stored vector. Without an agreed move: 1,085 sentences where the readers differ, 5 where both gave *other*, 0 unanswered. All eight moves pass the class floor (60 sentences in 10 documents), so none was dropped and 0 sentences fell out by it.

| Move | Labelled sentences | Documents | Kept |
| --- | ---: | ---: | --- |
| apparatus | 133 | 24 | yes |
| orient | 225 | 42 | yes |
| describe | 995 | 46 | yes |
| explain | 332 | 44 | yes |
| report | 738 | 45 | yes |
| support | 162 | 38 | yes |
| qualify | 139 | 39 | yes |
| conclude | 339 | 44 | yes |

| Fold | Documents | Labelled sentences |
| ---: | ---: | ---: |
| 0 | 9 | 609 |
| 1 | 9 | 606 |
| 2 | 10 | 615 |
| 3 | 10 | 616 |
| 4 | 10 | 617 |

## The fits

`public_roles_fit.minimise` unchanged: L2 0.01, gradient tolerance 1e-5, at most 20,000 iterations.

| Arm | Fold | Trained on | Tested on | Converged | Iterations | Largest gradient |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 0 | 2,454 | 609 | yes | 25 | 8.76e-06 |
| A | 1 | 2,457 | 606 | yes | 26 | 4.45e-06 |
| A | 2 | 2,448 | 615 | yes | 27 | 6.52e-06 |
| A | 3 | 2,447 | 616 | yes | 26 | 6.92e-06 |
| A | 4 | 2,446 | 617 | yes | 25 | 7.67e-06 |
| B | 0 | 2,454 | 609 | yes | 159 | 9.66e-06 |
| B | 1 | 2,457 | 606 | yes | 163 | 9.68e-06 |
| B | 2 | 2,448 | 615 | yes | 166 | 9.99e-06 |
| B | 3 | 2,447 | 616 | yes | 159 | 9.55e-06 |
| B | 4 | 2,446 | 617 | yes | 160 | 9.87e-06 |
| C | 0 | 2,454 | 609 | yes | 161 | 9.82e-06 |
| C | 1 | 2,457 | 606 | yes | 158 | 9.96e-06 |
| C | 2 | 2,448 | 615 | yes | 180 | 9.48e-06 |
| C | 3 | 2,447 | 616 | yes | 157 | 9.66e-06 |
| C | 4 | 2,446 | 617 | yes | 160 | 9.14e-06 |

## Beside, deciding nothing

All of these are point figures without an interval.

### Per move, arms B and C

| Move | Recall B | Precision B | Recall C | Precision C |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 0.526 | 0.680 | 0.549 | 0.745 |
| orient | 0.453 | 0.462 | 0.444 | 0.490 |
| describe | 0.630 | 0.614 | 0.652 | 0.622 |
| explain | 0.479 | 0.443 | 0.485 | 0.457 |
| report | 0.596 | 0.568 | 0.600 | 0.570 |
| support | 0.198 | 0.269 | 0.204 | 0.284 |
| qualify | 0.259 | 0.346 | 0.273 | 0.355 |
| conclude | 0.448 | 0.422 | 0.496 | 0.460 |

Confusion, arm B (rows the agreed move, columns the predicted one):

| | apparatus | orient | describe | explain | report | support | qualify | conclude |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | 70 | 12 | 21 | 1 | 19 | 4 | 2 | 4 |
| orient | 5 | 102 | 56 | 6 | 26 | 7 | 4 | 19 |
| describe | 10 | 47 | 627 | 62 | 148 | 28 | 14 | 59 |
| explain | 0 | 11 | 61 | 159 | 32 | 12 | 13 | 44 |
| report | 10 | 21 | 150 | 40 | 440 | 25 | 13 | 39 |
| support | 5 | 7 | 30 | 18 | 51 | 32 | 4 | 15 |
| qualify | 0 | 5 | 18 | 18 | 29 | 5 | 36 | 28 |
| conclude | 3 | 16 | 59 | 55 | 30 | 6 | 18 | 152 |

Confusion, arm C (rows the agreed move, columns the predicted one):

| | apparatus | orient | describe | explain | report | support | qualify | conclude |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | 73 | 10 | 20 | 2 | 15 | 4 | 2 | 7 |
| orient | 4 | 100 | 55 | 6 | 27 | 8 | 6 | 19 |
| describe | 8 | 43 | 649 | 66 | 148 | 21 | 14 | 46 |
| explain | 0 | 7 | 64 | 161 | 30 | 14 | 14 | 42 |
| report | 6 | 20 | 150 | 42 | 443 | 25 | 10 | 42 |
| support | 4 | 6 | 34 | 17 | 49 | 33 | 5 | 14 |
| qualify | 0 | 4 | 18 | 16 | 31 | 5 | 38 | 27 |
| conclude | 3 | 14 | 54 | 42 | 34 | 6 | 18 | 168 |

### Trained and read on one reader's labels

All sentences that reader gave a kept move, with the main folds.

| Reader | Sentences | Kappa A | Kappa B | Kappa C |
| --- | ---: | ---: | ---: | ---: |
| M | 4,115 | 0.068 | 0.322 | 0.338 |
| D | 4,138 | 0.039 | 0.342 | 0.356 |

Fits on M's labels:

| Arm | Fold | Trained on | Tested on | Converged | Iterations | Largest gradient |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 0 | 3,245 | 870 | yes | 25 | 7.52e-06 |
| A | 1 | 3,328 | 787 | yes | 25 | 7.87e-06 |
| A | 2 | 3,270 | 845 | yes | 25 | 8.29e-06 |
| A | 3 | 3,301 | 814 | yes | 26 | 4.99e-06 |
| A | 4 | 3,316 | 799 | yes | 26 | 3.95e-06 |
| B | 0 | 3,245 | 870 | yes | 155 | 9.09e-06 |
| B | 1 | 3,328 | 787 | yes | 173 | 9.58e-06 |
| B | 2 | 3,270 | 845 | yes | 166 | 9.95e-06 |
| B | 3 | 3,301 | 814 | yes | 175 | 9.87e-06 |
| B | 4 | 3,316 | 799 | yes | 170 | 8.99e-06 |
| C | 0 | 3,245 | 870 | yes | 182 | 9.94e-06 |
| C | 1 | 3,328 | 787 | yes | 197 | 7.88e-06 |
| C | 2 | 3,270 | 845 | yes | 193 | 9.85e-06 |
| C | 3 | 3,301 | 814 | yes | 179 | 9.21e-06 |
| C | 4 | 3,316 | 799 | yes | 184 | 9.65e-06 |

Fits on D's labels:

| Arm | Fold | Trained on | Tested on | Converged | Iterations | Largest gradient |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 0 | 3,266 | 872 | yes | 23 | 7.27e-06 |
| A | 1 | 3,346 | 792 | yes | 25 | 6.39e-06 |
| A | 2 | 3,287 | 851 | yes | 26 | 6.12e-06 |
| A | 3 | 3,322 | 816 | yes | 24 | 9.58e-06 |
| A | 4 | 3,331 | 807 | yes | 24 | 9.01e-06 |
| B | 0 | 3,266 | 872 | yes | 148 | 9.71e-06 |
| B | 1 | 3,346 | 792 | yes | 173 | 9.67e-06 |
| B | 2 | 3,287 | 851 | yes | 146 | 9.82e-06 |
| B | 3 | 3,322 | 816 | yes | 174 | 9.44e-06 |
| B | 4 | 3,331 | 807 | yes | 142 | 9.29e-06 |
| C | 0 | 3,266 | 872 | yes | 165 | 9.41e-06 |
| C | 1 | 3,346 | 792 | yes | 171 | 9.70e-06 |
| C | 2 | 3,287 | 851 | yes | 151 | 9.32e-06 |
| C | 3 | 3,322 | 816 | yes | 149 | 8.29e-06 |
| C | 4 | 3,331 | 807 | yes | 138 | 9.31e-06 |

### Where the readers differ as well

The 4,105 sentences with a kept move from both readers, also where they differ. Arm C is trained on the agreed labels.

| Pair | Kappa |
| --- | ---: |
| Arm C with M | 0.343 |
| Arm C with D | 0.362 |
| M with D | 0.687 |

### By source row

| Source | Labelled sentences | Kappa B | Kappa C |
| --- | ---: | ---: | ---: |
| MV-20 | 681 | 0.401 | 0.428 |
| MV-27 | 1,125 | 0.430 | 0.438 |
| MV-28 | 1,257 | 0.386 | 0.409 |

The most frequent move, *describe*, is 0.325 of the labelled sentences.

## Limits, from the row

- Agreed sentences are the easier ones, so kappa against them flatters the probe. Both readers are language models and can agree on a wrong move.
- Documents are held out, kinds of document are not.
- The epistemic scores (EP-52) are not tried as a rival, so a move that is an epistemic class renamed would not show.
- MV-28's labels came from requests of one paragraph, the others from longer lists.
- Heading and document, the rivals the probe did not beat in MV-10 and MV-16, are not arms here, and B removes the document's mean vector only.
- One encoder, one linear probe. The bars 0.50 and 0.10 are BM-04's and BM-05's, kept; 0.40 is borrowed from D-043's bar for readers of zones.

## Provenance

The tests were committed first, on invented data, and failed before the module existed. Before the module's commit only the population was counted: sentences, documents, sections and vectors, and that the stored journals replay onto the sentences; no label was counted, fitted or shown. `read` was run once and completed.

- `read`: lease 15807f109d (`cpu:4`), threads capped at 4 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5, 29.2 s, peak memory 314,900 KiB.
- The freeze, journal and results file of MV-20, MV-27 and MV-28 matched the sha256 in their discovery records.
- Private output: `output/moves/mv31-r313/results.json`.

```
read_commit=e0685bb79e79fb86bc82e5b16ac4d07581971c10
module_sha256=94c548623bf468671c5fa533b1a3e877ae30dec4f78b8efd22c6899f06f0b58a
results_sha256=0fbba755d5ea6e19a1b303ebf7cd8d3e154db89a6f5fdddaef50da6b316b24cd
```
