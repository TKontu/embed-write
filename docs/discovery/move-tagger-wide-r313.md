# MV-47 · Does MV-36's encoder get better on the old moves with a wider search?

The rule is row MV-47 of `docs/todo-09-corpus.md` (D-101), with the planner's ruling of PR #1368 (issuecomment-7691607413). The run and its reading, unaudited, are under "The run (step 2)". The sections before it are step 1's (R313/A307, 2026-12-14), written before anything was trained on the stored labels for this row. The record is `experiments/preregistration/move_tagger_wide.json`; it counts from its strong-model review and merge (D-034). Every label is a language model's.

## What exists

- `experiments/move_tagger_wide.py` with `freeze`, `smoke`, `fit` and `read`. The last three refuse until the record stands on main. It runs MV-36's own code in a private instance with other settings; `experiments/move_tagger.py` is unchanged.
- One freeze, `output/moves/mv47-r313/freeze.json` (private), sha256 `a00dccbc187995558ea30da0433d4c12ac9ec37f03df98c04c7ec984ca391c5e`, made at commit bdee4b8 under lease fe478c3fd6. The plan rebuilt equal to it in the gate's Python and in the training environment.
- No model was trained on the stored labels, no weights were loaded and no test-fold figure was computed but T0's published one.

## What the freeze counted

The plan equals MV-36's freeze whole, so its counts are MV-36's: 4,153 sentences with both readers' labels in 204 sections of 48 documents, 3,063 of them agreed; the same five folds, token ids, weights and training environment. T0, the mean of MV-36's seeds 36002 and 36003, gives kappa 0.711 on the agreed sentences, as its audit did.

**The stalled rule on MV-36's 15 final models**, from their stored training losses. The share is the epoch's training loss over the loss of giving every sentence the class shares of that model's own training targets; from 0.95 on a model is stalled.

| Epoch of MV-36's 12 | Stalled | by seed 36001, 36002, 36003 | Lowest share of a stalled model | Highest share of another |
| ---: | ---: | --- | ---: | ---: |
| 2 | 6 | 5, 0, 1 | 0.953 | 0.755 |
| 3 | 3 | 3, 0, 0 | 0.957 | 0.875 |

The row expected the five of seed 36001. At epoch 2 the rule finds those and one of seed 36003. The audit had seen that one too: it names only nine of the other ten as under way by then. That model is under the bar one epoch later, and it is part of T0, so T0 is not made only of models that started at once. At epoch 3 two of the five of seed 36001 are no longer called stalled.

What this does not settle: the warm-up takes 2.4 epochs here and took 1.2 there, so by the end of epoch 3 of 24 a model has had 1.8 epochs' worth of its peak rate, against 1.4 at the end of epoch 2 of 12 and 2.3 at the end of epoch 3 of 12; the rates offered also go up to three times higher. Whether the rule will catch late starters under this schedule as it does at epoch 2 above, or miss some as at epoch 3, is not known before the fits. The rule stands as frozen.

**The class-share loss** per test fold:

| Test fold | Search models (three folds) | Final models (four folds) |
| ---: | ---: | ---: |
| 0 | 1.827 | 1.834 |
| 1 | 1.837 | 1.852 |
| 2 | 1.853 | 1.844 |
| 3 | 1.888 | 1.863 |
| 4 | 1.850 | 1.870 |

## For step 2

Only after the record is merged, from a clean checkout of a main that holds it, with `origin/main` fetched. The module compares the record with `origin/main` byte for byte.

```sh
GQ=/work/gpuqueue/bin/gq
TRAIN=/work/embed-write-train/venv/bin/python
CAPS8="OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1"
CAPS4="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1"
git fetch origin
# one lease holds the smoke and every fit
$GQ run -c gpu.3090#0 -c cpu:8 -e 2h30m -n "embed-write MV-47 smoke and fit" -- env $CAPS8 bash -c "$TRAIN -m experiments.move_tagger_wide smoke && $TRAIN -m experiments.move_tagger_wide fit"
# once, after the fit is complete
$GQ run -c cpu:4 -e 10m -n "embed-write MV-47 read" -- env $CAPS4 /work/embed-write/.venv/bin/python -m experiments.move_tagger_wide read
```

- After every model it trains, `fit` prints a line with its seconds, its pace and a ready `gq revise <lease> --remaining <minutes>m`. Run that after the first one. The figure leaves out refits of stalled models, so add to it when they come.
- `fit` can be started again with the same command without `smoke` (which refuses a second time): what is stored is not trained again.
- It trains 15 search models (45 at most) and 15 final ones (25 at most). Search models are stored as losses and curves; final models at about 0.6 GB each, so 9 GB, at most 15 GB. 2.8 TB were free on 2026-12-14.
- No language model is loaded, so there is nothing to unload.
- If a fold ends with fewer than three models that did not stall, or with no rate in its search, `fit` ends without predictions and `read` gives reading (1) with the reason and no figures.
- What the lane chose where the row is silent is listed in the module's docstring and in the record under `chosen_by_the_lane`.
- Tests of the training loop, of the rule on real training losses and of the whole `fit` with a small random encoder on invented sections: `tests/test_move_tagger_wide_training.py`, run in the training environment on a card (4 run, OK, lease 51eeba5a91), apart from the gate, which skips them.

Limits are the row's; they are repeated in the record.

## The run (step 2)

R313/A309, 2026-12-14. **Unaudited, the D-023 audit comes before the reading is reported.**

**Reading (3), verbatim:** "a wider search gives no gain worth having". Its qualifier: "against labels of two language models, which also trained it; documents held out; no expert or operator judgment".

**Leads to** (the module's words): "for MV-46's freeze 1e-4 stays in the middle of its grid and 12 epochs do". No product use, and no further widening in this row.

**Basis:** labels of two language models, M (MiniMax-M3) and D (deepseek-v4-flash), which also trained the tagger; L is the local reader. The agreed sentences are those to which M and D gave the same move. Whole documents held out. A kappa here is agreement with two models, not correctness.

### The main figures

T2 is the mean of the three models that count in each fold, T2' that of the first two of them by seed number, T0 the mean of MV-36's seeds 36002 and 36003. Intervals are 95 %, from 2,000 resamples of whole documents. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Figure | Value | 95 % interval | Sentences | Documents | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: |
| **R**, kappa(T2', agreed) minus kappa(T0, agreed); decides | -0.026 | -0.038 to -0.013 | 3,063 | 48 | 0 |
| (a) kappa(T2, agreed) | 0.697 | 0.666 to 0.722 | 3,063 | 48 | 0 |
| R3, (a) minus kappa(T0, agreed) | -0.014 | -0.025 to -0.002 | 3,063 | 48 | 0 |
| R0, (a) minus the kappa of MV-36's three models | 0.001 | -0.013 to 0.015 | 3,063 | 48 | 0 |
| Q, kappa(T2, agreed) minus kappa(L, agreed), MV-20's sections | -0.046 | -0.088 to -0.007 | 680 | 40 | 0 |

How the reading falls out, in the row's order:

- (1) does not hold: every fold has three models that did not stall, every loss is a number, and the lowest training agreement of a model that counts is 0.999, over the floor of 0.60.
- (2) does not hold: the lower end of R, -0.038, is not above 0, and R is not at least 0.02.
- (3) holds: the upper end of R, -0.013, is under 0.02.

The whole interval of R is under 0: these two models a fold agree less with the agreed move than T0's two. The row has no reading for that, and the run does not say why. The final models were trained at MV-36's own rate, 1e-4, in every fold, so beside T0 they differ in the length of the schedule, the epochs taken, the seeds and the card, which are not parted here. T0's two seeds were picked after their figures were seen, and the row calls T0 the harder comparison. Against all three of MV-36's models, the stalled seed among them, the difference R0 is about nil.

### The stalled rule

| Models | Trained | Stalled | Which |
| --- | ---: | ---: | --- |
| Search | 18 | 3 | fold 1 at 2e-4 and at 3e-4, fold 3 at 1e-4, all seed 47000; each first refit, seed 47100, was not stalled |
| Final | 16 | 1 | fold 4, seed 47001; replaced by 47004 |

No rate fell out of a fold's search and no fold was short. Stalls came at the lowest rate offered as well as at the higher ones. Several models passed close under the bar of 0.95: two search models at 0.947, and four final models that count at 0.914 to 0.930 (seed 47001 in folds 0, 2 and 3, seed 47002 in fold 1), all four part of T2'. On their own test folds these four are within 0.013 of the other models of their fold.

### The chosen pair per fold

| Test fold | Set-aside fold | Rate | Epochs | Its set-aside kappa | Seed | Lowest rate | Highest rate | Last epoch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1e-4 | 21 | 0.728 | 47000 | yes | no | no |
| 1 | 2 | 1e-4 | 21 | 0.687 | 47000 | yes | no | no |
| 2 | 3 | 1e-4 | 18 | 0.694 | 47000 | yes | no | no |
| 3 | 4 | 1e-4 | 17 | 0.682 | 47100 | yes | no | no |
| 4 | 0 | 1e-4 | 10 | 0.657 | 47000 | yes | no | no |

**An edge was chosen again, the other one:** the lowest rate offered, 1e-4, in all five folds. It was the highest of MV-36's grid. The last epoch was chosen in none. In every fold the best set-aside kappa falls from 1e-4 to 2e-4 to 3e-4. Nothing under 1e-4 was offered with 24 epochs.

### The models

"Share" is the training loss of epoch 3 over the class-share loss; from 0.95 on a model is stalled. All ran in bfloat16 autocast on an NVIDIA GeForce RTX 3090 under lease 3cfa7ec101.

Search models, seconds with the set-aside reading after every epoch:

| Test fold | Rate | Seed | Share at epoch 3 | Stalled | Loss a number | Last epoch loss | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1e-4 | 47000 | 0.786 | no | yes | 0.173 | 208.5 |
| 0 | 2e-4 | 47000 | 0.631 | no | yes | 0.171 | 232.7 |
| 0 | 3e-4 | 47000 | 0.539 | no | yes | 0.171 | 201.3 |
| 1 | 1e-4 | 47000 | 0.601 | no | yes | 0.183 | 213.0 |
| 1 | 2e-4 | 47000 | 1.043 | yes | yes | 0.188 | 254.1 |
| 1 | 2e-4 | 47100 | 0.947 | no | yes | 0.180 | 220.0 |
| 1 | 3e-4 | 47000 | 1.014 | yes | yes | 0.194 | 224.6 |
| 1 | 3e-4 | 47100 | 0.599 | no | yes | 0.179 | 223.8 |
| 2 | 1e-4 | 47000 | 0.947 | no | yes | 0.182 | 229.5 |
| 2 | 2e-4 | 47000 | 0.567 | no | yes | 0.179 | 355.1 |
| 2 | 3e-4 | 47000 | 0.594 | no | yes | 0.179 | 337.9 |
| 3 | 1e-4 | 47000 | 0.982 | yes | yes | 0.195 | 227.1 |
| 3 | 1e-4 | 47100 | 0.653 | no | yes | 0.193 | 540.6 |
| 3 | 2e-4 | 47000 | 0.794 | no | yes | 0.191 | 281.2 |
| 3 | 3e-4 | 47000 | 0.740 | no | yes | 0.189 | 289.0 |
| 4 | 1e-4 | 47000 | 0.772 | no | yes | 0.175 | 285.9 |
| 4 | 2e-4 | 47000 | 0.544 | no | yes | 0.173 | 294.0 |
| 4 | 3e-4 | 47000 | 0.656 | no | yes | 0.172 | 314.9 |

Final models. "Agreement" is the share of the agreed sentences of its own training folds on which a model gives the agreed move. Seed 47001 of fold 4 does not count and was not read on its test fold.

| Test fold | Seed | Rate | Epochs | Share at epoch 3 | Stalled | Loss a number | Last epoch loss | Updates | Agreed in training | Agreement | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 47001 | 1e-4 | 21 | 0.928 | no | yes | 0.180 | 1,659 | 2,454 | 1.000 | 235.8 |
| 0 | 47002 | 1e-4 | 21 | 0.497 | no | yes | 0.177 | 1,659 | 2,454 | 1.000 | 224.4 |
| 0 | 47003 | 1e-4 | 21 | 0.523 | no | yes | 0.176 | 1,659 | 2,454 | 1.000 | 275.2 |
| 1 | 47001 | 1e-4 | 21 | 0.821 | no | yes | 0.195 | 1,764 | 2,457 | 1.000 | 274.8 |
| 1 | 47002 | 1e-4 | 21 | 0.930 | no | yes | 0.194 | 1,764 | 2,457 | 1.000 | 335.2 |
| 1 | 47003 | 1e-4 | 21 | 0.471 | no | yes | 0.193 | 1,764 | 2,457 | 1.000 | 242.9 |
| 2 | 47001 | 1e-4 | 18 | 0.914 | no | yes | 0.203 | 1,476 | 2,448 | 1.000 | 213.6 |
| 2 | 47002 | 1e-4 | 18 | 0.487 | no | yes | 0.194 | 1,476 | 2,448 | 1.000 | 210.3 |
| 2 | 47003 | 1e-4 | 18 | 0.468 | no | yes | 0.189 | 1,476 | 2,448 | 1.000 | 218.1 |
| 3 | 47001 | 1e-4 | 17 | 0.921 | no | yes | 0.212 | 1,394 | 2,447 | 1.000 | 244.2 |
| 3 | 47002 | 1e-4 | 17 | 0.525 | no | yes | 0.205 | 1,394 | 2,447 | 1.000 | 206.7 |
| 3 | 47003 | 1e-4 | 17 | 0.509 | no | yes | 0.205 | 1,394 | 2,447 | 1.000 | 197.5 |
| 4 | 47001 | 1e-4 | 10 | 0.977 | yes | yes | 0.324 | 830 | 2,446 | 0.999 | 128.9 |
| 4 | 47002 | 1e-4 | 10 | 0.709 | no | yes | 0.287 | 830 | 2,446 | 1.000 | 166.7 |
| 4 | 47003 | 1e-4 | 10 | 0.502 | no | yes | 0.284 | 830 | 2,446 | 0.999 | 139.8 |
| 4 | 47004 | 1e-4 | 10 | 0.842 | no | yes | 0.282 | 830 | 2,446 | 1.000 | 124.5 |

The 18 search models took 201 to 541 seconds each, 4,933 together; the 16 final ones 125 to 335, 3,439 together. The machine was shared, so the times are for this box as it then was.

### Beside, deciding nothing

**Each seed alone**, kappa against the agreed move on the 3,063 agreed sentences, by place among the three that count (in fold 4 the places hold 47002, 47003 and 47004):

| Place | Seed, folds 0 to 3 | Seed, fold 4 | kappa |
| ---: | ---: | ---: | ---: |
| 1 | 47001 | 47002 | 0.670 |
| 2 | 47002 | 47003 | 0.678 |
| 3 | 47003 | 47004 | 0.683 |

**Each model alone** on the agreed sentences of its own test fold:

| Test fold | Seed | kappa |
| ---: | ---: | ---: |
| 0 | 47001 | 0.634 |
| 0 | 47002 | 0.634 |
| 0 | 47003 | 0.647 |
| 1 | 47001 | 0.709 |
| 1 | 47002 | 0.707 |
| 1 | 47003 | 0.701 |
| 2 | 47001 | 0.661 |
| 2 | 47002 | 0.668 |
| 2 | 47003 | 0.668 |
| 3 | 47001 | 0.688 |
| 3 | 47002 | 0.678 |
| 3 | 47003 | 0.688 |
| 4 | 47002 | 0.653 |
| 4 | 47003 | 0.699 |
| 4 | 47004 | 0.703 |

**Per move**, T2 on the 3,063 agreed sentences; macro-F1 over the eight moves 0.705:

| Move | Agreed sentences | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 133 | 0.759 | 0.927 | 0.835 |
| orient | 225 | 0.627 | 0.779 | 0.695 |
| describe | 995 | 0.863 | 0.790 | 0.825 |
| explain | 332 | 0.660 | 0.666 | 0.663 |
| report | 738 | 0.851 | 0.771 | 0.809 |
| support | 162 | 0.426 | 0.704 | 0.531 |
| qualify | 139 | 0.511 | 0.602 | 0.553 |
| conclude | 339 | 0.717 | 0.748 | 0.732 |

**The set-aside curves**, kappa with the agreed move of the set-aside fold after each epoch, for the model that gives each rate's curve:

| Test fold | Rate | Seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1e-4 | 47000 | 0.053 | 0.253 | 0.508 | 0.662 | 0.656 | 0.689 | 0.695 | 0.715 | 0.691 | 0.691 | 0.699 | 0.682 | 0.718 | 0.704 | 0.711 | 0.703 | 0.704 | 0.716 | 0.725 | 0.718 | 0.728 | 0.716 | 0.717 | 0.713 |
| 0 | 2e-4 | 47000 | 0.065 | 0.460 | 0.525 | 0.627 | 0.636 | 0.575 | 0.649 | 0.656 | 0.627 | 0.615 | 0.679 | 0.647 | 0.664 | 0.699 | 0.678 | 0.664 | 0.680 | 0.676 | 0.686 | 0.684 | 0.688 | 0.677 | 0.676 | 0.682 |
| 0 | 3e-4 | 47000 | 0.169 | 0.502 | 0.509 | 0.558 | 0.577 | 0.575 | 0.567 | 0.642 | 0.620 | 0.628 | 0.608 | 0.649 | 0.645 | 0.667 | 0.638 | 0.673 | 0.639 | 0.670 | 0.649 | 0.672 | 0.662 | 0.670 | 0.674 | 0.671 |
| 1 | 1e-4 | 47000 | 0.017 | 0.463 | 0.567 | 0.625 | 0.610 | 0.620 | 0.629 | 0.609 | 0.637 | 0.641 | 0.640 | 0.680 | 0.657 | 0.668 | 0.659 | 0.668 | 0.683 | 0.664 | 0.679 | 0.676 | 0.687 | 0.682 | 0.680 | 0.681 |
| 1 | 2e-4 | 47100 | 0.045 | 0.000 | 0.356 | 0.419 | 0.484 | 0.538 | 0.555 | 0.518 | 0.523 | 0.550 | 0.564 | 0.588 | 0.544 | 0.556 | 0.579 | 0.546 | 0.578 | 0.585 | 0.575 | 0.588 | 0.583 | 0.603 | 0.594 | 0.594 |
| 1 | 3e-4 | 47100 | 0.053 | 0.382 | 0.499 | 0.496 | 0.503 | 0.545 | 0.476 | 0.590 | 0.570 | 0.554 | 0.519 | 0.559 | 0.532 | 0.562 | 0.572 | 0.576 | 0.570 | 0.601 | 0.584 | 0.589 | 0.594 | 0.583 | 0.586 | 0.578 |
| 2 | 1e-4 | 47000 | 0.125 | 0.000 | 0.267 | 0.608 | 0.576 | 0.629 | 0.648 | 0.621 | 0.613 | 0.679 | 0.642 | 0.647 | 0.681 | 0.658 | 0.674 | 0.672 | 0.672 | 0.694 | 0.683 | 0.685 | 0.673 | 0.685 | 0.688 | 0.690 |
| 2 | 2e-4 | 47000 | 0.210 | 0.474 | 0.607 | 0.616 | 0.569 | 0.634 | 0.609 | 0.639 | 0.598 | 0.632 | 0.663 | 0.655 | 0.672 | 0.660 | 0.670 | 0.644 | 0.672 | 0.674 | 0.675 | 0.668 | 0.676 | 0.684 | 0.680 | 0.682 |
| 2 | 3e-4 | 47000 | 0.028 | 0.468 | 0.527 | 0.520 | 0.565 | 0.649 | 0.574 | 0.533 | 0.573 | 0.644 | 0.589 | 0.613 | 0.609 | 0.607 | 0.618 | 0.629 | 0.632 | 0.638 | 0.643 | 0.645 | 0.629 | 0.643 | 0.631 | 0.631 |
| 3 | 1e-4 | 47100 | 0.035 | 0.434 | 0.542 | 0.591 | 0.585 | 0.623 | 0.682 | 0.597 | 0.636 | 0.642 | 0.650 | 0.644 | 0.625 | 0.654 | 0.643 | 0.635 | 0.682 | 0.658 | 0.644 | 0.659 | 0.653 | 0.652 | 0.655 | 0.655 |
| 3 | 2e-4 | 47000 | 0.110 | 0.213 | 0.362 | 0.549 | 0.608 | 0.587 | 0.610 | 0.625 | 0.600 | 0.648 | 0.613 | 0.626 | 0.628 | 0.626 | 0.643 | 0.608 | 0.634 | 0.644 | 0.623 | 0.649 | 0.638 | 0.643 | 0.625 | 0.632 |
| 3 | 3e-4 | 47000 | 0.019 | 0.431 | 0.453 | 0.554 | 0.562 | 0.572 | 0.540 | 0.586 | 0.589 | 0.626 | 0.596 | 0.584 | 0.586 | 0.606 | 0.628 | 0.627 | 0.616 | 0.628 | 0.621 | 0.614 | 0.621 | 0.619 | 0.618 | 0.613 |
| 4 | 1e-4 | 47000 | 0.118 | 0.184 | 0.520 | 0.606 | 0.602 | 0.615 | 0.590 | 0.654 | 0.583 | 0.657 | 0.607 | 0.604 | 0.627 | 0.615 | 0.621 | 0.607 | 0.649 | 0.614 | 0.625 | 0.632 | 0.628 | 0.622 | 0.628 | 0.626 |
| 4 | 2e-4 | 47000 | 0.147 | 0.458 | 0.527 | 0.522 | 0.564 | 0.582 | 0.600 | 0.620 | 0.580 | 0.580 | 0.561 | 0.573 | 0.628 | 0.580 | 0.589 | 0.597 | 0.595 | 0.614 | 0.598 | 0.607 | 0.603 | 0.602 | 0.614 | 0.620 |
| 4 | 3e-4 | 47000 | 0.096 | 0.404 | 0.482 | 0.527 | 0.518 | 0.537 | 0.491 | 0.585 | 0.557 | 0.571 | 0.570 | 0.571 | 0.594 | 0.570 | 0.582 | 0.613 | 0.581 | 0.582 | 0.591 | 0.586 | 0.592 | 0.584 | 0.590 | 0.586 |

### Limits

MV-36's, all of them, as in [its record](move-tagger-r313.md), and the row's: "the search's set-aside folds and the test folds are the ones MV-36 was read on, so this is a second look at the same documents; another card than MV-36's (T0 was made on an A2000); two changes are made at once and are not parted but for the curve of 1e-4."

### Starts and provenance

Every start, in UTC:

| Stage | Start | End | Lease | Outcome |
| --- | --- | --- | --- | --- |
| `smoke` | 09:14:34 | 09:14:53 | 3cfa7ec101 | exit 0: one update on two invented sections of 1,861 tokens, loss a number, peak 2.9 GiB allocated |
| `fit` | 09:14:53 | 11:35:20 | 3cfa7ec101 | exit 0, started once: 18 search models, 16 final ones, the predictions of 4,358 frame sentences, no short fold |
| `read` | 11:36:15 | 11:36:38 | e167b5a1bf | exit 0, run once |

- `smoke` and `fit` claimed `gpu.3090#0` and `cpu:8`, `read` `cpu:4`. Threads (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`): 8 for `smoke` and `fit`, 4 for `read`; numpy 2.5.5. `PYTHONDONTWRITEBYTECODE=1` was also set.
- Commit 4be92701c97a7697687fe8224996944a40583a91 for every stage, worktree clean; module sha256 as in the record.
- No request was sent to any language model and none was loaded.
- Private output in `output/moves/mv47-r313/`, 8.9 GB, sha256:

```
freeze.json     a00dccbc187995558ea30da0433d4c12ac9ec37f03df98c04c7ec984ca391c5e
predictions.npz 5d7edb572add7814eb4cb242b1a20fd65c526b50daa690f4a0eb867e9096af17
results.json    e6897f2b8f99d805b540a8231b808b86c25fa5b1d0e3cb0bca46ae82d50f7771
```
