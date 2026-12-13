# MV-36 · Does an encoder that reads the whole section give the moves two language models agree on?

**Step 1 only (R313/A282, 2026-12-13): nothing has been trained on the stored labels and there is no reading.** The rule is row MV-36 of `docs/todo-09-corpus.md` (D-088). This note says what step 1 made. The record is `experiments/preregistration/move_tagger.json`; it counts from its strong-model review and merge (D-034). Every label is a language model's.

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
