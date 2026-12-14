# MV-47 · Does MV-36's encoder get better on the old moves with a wider search?

The rule is row MV-47 of `docs/todo-09-corpus.md` (D-101), with the planner's ruling of PR #1368 (issuecomment-7691607413). This is step 1's part (R313/A307, 2026-12-14), written before anything was trained on the stored labels for this row. The record is `experiments/preregistration/move_tagger_wide.json`; it counts from its strong-model review and merge (D-034). Every label is a language model's.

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
