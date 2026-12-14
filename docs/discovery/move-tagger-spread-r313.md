# MV-49 and MV-50 · How far does a seed move MV-36's encoder, and how many labelled documents does it need?

The rules are rows MV-49 and MV-50 of `docs/todo-09-corpus.md` (D-102). This is step 1's part (R313/A317, 2026-12-14), written before any of these models was read on a test fold. The records are `experiments/preregistration/move_tagger_spread.json` (MV-49) and `experiments/preregistration/move_tagger_sizes.json` (MV-50); they count from their strong-model review and merge (D-034). Every label is a language model's.

## What exists

- `experiments/move_tagger_spread.py`, one module for both rows. Every stage after `freeze` refuses until the row's record stands on main. It runs MV-36's own code in a private instance and takes MV-47's stalled rule from its module; neither file is changed.
- Two freezes (private): `output/moves/mv49-r313/freeze.json`, sha256 `a82c12a0bb07702336eb179fd5b3099ee6990c3262020ec4e508278ccc776b62`, and `output/moves/mv50-r313/freeze.json`, sha256 `a03c74d227e0426275c070b0100f587d5e4e5c06fd3478271f6e7db13353c498`, made at commit acc365c under lease a737c3fb66.
- MV-49's 75 models are trained by R313/A316, not by this lane, with the script that is now the module's stage `extra` (sha256 `7e6e856cb0e361f2229b3352688c4089b7c27461a8ee8f3512964600e9f19bde`). This lane trained nothing on the stored labels and computed no test-fold figure.

## What MV-50's freeze counted

Labelled documents and sentences a model is trained on, over the 25 pairs of draw and test fold:

| Share of the training documents | Documents | Labelled sentences, mean (lowest to highest) | Epochs of the schedule, mean |
| ---: | ---: | ---: | ---: |
| a quarter | 10 | 844 (521 to 1,169) | 49.4 |
| half | 19 or 20 | 1,660 (1,319 to 2,133) | 24.4 |
| three quarters | 29 | 2,574 (2,141 to 2,884) | 15.6 |
| whole | 38 or 39 | 3,322 (3,274 to 3,361) | 12 |

The optimiser updates are as nearly equal as whole epochs allow: 793 to 1,024 on the smaller shares.

## For step 2

Only after the records are merged, from a clean checkout of a main that holds them, with `origin/main` fetched. Every job may use either 3090, and all but the two `read` ones need one.

```sh
GQ=/work/gpuqueue/bin/gq
CAPS="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1"
TRAIN="env $CAPS /work/embed-write-train/venv/bin/python -m experiments.move_tagger_spread"
GATE="env $CAPS /work/embed-write/.venv/bin/python -m experiments.move_tagger_spread"
git fetch origin
# MV-50's five jobs: they wait for nothing but the merge; queue them at once, each as a background job of its own
for d in 0 1 2 3 4; do $GQ run -c gpu.3090:1 -c cpu:4 -e 45m -n "embed-write MV-50 fit draw $d" -- $TRAIN MV-50 fit $d & done
# MV-49, once all 75 extra models stand (75 final-*.json files in output/moves/mv36-extra-seeds-r313/)
$GQ run -c gpu.3090:1 -c cpu:4 -e 15m -n "embed-write MV-49 predict" -- $TRAIN MV-49 predict
$GQ run -c cpu:4 -e 5m -n "embed-write MV-49 read" -- $GATE MV-49 read
# MV-50, once its five jobs and MV-49's predict have ended
$GQ run -c gpu.3090:1 -c cpu:4 -e 15m -n "embed-write MV-50 predict" -- $TRAIN MV-50 predict
$GQ run -c cpu:4 -e 5m -n "embed-write MV-50 read" -- $GATE MV-50 read
```

- After every model it trains, `fit` prints its seconds and a ready `gq revise <lease> --remaining <minutes>m`. It leaves out refits of stalled models.
- A stopped `fit` is started again with the same command: what is stored is not trained again. Extra seeds past 36018, which other lanes train, are not MV-49's: the module neither reads nor needs them. If one of its fifteen is missing, `$TRAIN MV-49 extra <seed>` trains its absent folds.
- `predict` and `read` refuse while a model is absent, so a start too early costs nothing but the lease. Each `read` runs once.
- Disk: MV-50 stores 75 models of 0.6 GB, 45 GB, more with each stalled one; A316's take 45 GB. 2.8 TB were free.
- No smoke: the code, the environment, the weights and the card type are those MV-47's smoke passed on, and the module checks their digests.
- No language model is loaded, so there is nothing to unload.
- Tests of the scaled schedule and of one whole `fit` job with a small random encoder: `tests/test_move_tagger_spread_training.py`, run in the training environment on a card, apart from the gate, which skips them.

What the lane chose where the rows are silent is in the module's docstring and in the records under `chosen_by_the_lane`. Limits are the rows'.
