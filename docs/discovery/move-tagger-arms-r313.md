# MV-52 and MV-53 · Does a larger encoder help MV-36's tagger, and do the heading and paragraph marks?

The rules are rows MV-52 and MV-53 of `docs/todo-09-corpus.md` (D-102, D-105). This is step 1's part (R313/A323, 2026-12-14), written before anything was trained for either row. The records are `experiments/preregistration/move_tagger_large.json` (MV-52) and `experiments/preregistration/move_tagger_marks.json` (MV-53); they count from their strong-model review and merge (D-034). Every label is a language model's.

## What exists

- `experiments/move_tagger_arms.py`, one module for both rows. Every stage after `freeze` refuses until the row's record stands on main. It runs MV-36's code, MV-47's search and stalled rule and MV-49's plan in private instances; none of those files is changed.
- Two freezes (private), made at commit 3bfb255 under lease 601d893d77: `output/moves/mv52-r313/freeze.json`, sha256 `91fdb3efb6e505bed385da45bc65539a87047c616ef46d31fe643398981fccc8`, and `output/moves/mv53-r313/freeze.json`, sha256 `405abd9072efe527662153e623e374226fd499563c042360e734d798abd51903`.
- The weights of `answerdotai/ModernBERT-large`, fetched once from the publisher at revision `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, licence Apache-2.0, in `/work/embed-write-train/ModernBERT-large/`. The sha256 of the five files are in the record; the three tokenizer files are the base size's, byte for byte.
- No result, prediction or training loss of MV-49 or MV-50 was looked at; none of MV-49's predictions existed when the freezes were made, which `freeze` checks.

## MV-53's input, as frozen

Start token, the section's heading, a separator; then before each paragraph an empty line (one token, 535), and each sentence with its separator as in MV-36. All 204 sections have a stored heading (1 to 41 tokens, median 8). 1,499 paragraph marks are written.

| Tokens per section | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| MV-36's input | 212 | 602 | 1,855 |
| with heading and marks | 231 | 617 | 1,878 |
| added | 7 | 16 | 47 |

## The trial update

One update of the larger encoder on two invented sections of 1,957 tokens peaked at 7.4 GiB allocated (8.8 GiB reserved), in bfloat16 autocast, its loss a number. It ran on an RTX A2000 of 12 GB (lease f6a566812f), because no 3090 was free within 30 minutes; what fits there fits in 24 GB. On invented sections of median length the larger encoder read 1.8 sections a second in training and the base size 4.0, so it takes 2.2 times as long. No figure comes from it, and the module has no `smoke`.

## For step 2

Only after the records are merged, from a clean checkout of a main that holds them, with `origin/main` fetched. Either 3090 will do. The `fit` jobs wait for nothing but the merge and can all be queued at once.

```sh
GQ=/work/gpuqueue/bin/gq
CAPS="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1"
TRAIN="env $CAPS /work/embed-write-train/venv/bin/python -m experiments.move_tagger_arms"
GATE="env $CAPS /work/embed-write/.venv/bin/python -m experiments.move_tagger_arms"
git fetch origin
# MV-53: two jobs; MV-52: five jobs, one test fold each
$GQ run -c gpu.3090:1 -c cpu:4 -e 25m -n "embed-write MV-53 fit folds 0-2" -- $TRAIN MV-53 fit 0 1 2 &
$GQ run -c gpu.3090:1 -c cpu:4 -e 17m -n "embed-write MV-53 fit folds 3-4" -- $TRAIN MV-53 fit 3 4 &
for k in 0 1 2 3 4; do $GQ run -c gpu.3090:1 -c cpu:4 -e 35m -n "embed-write MV-52 fit fold $k" -- $TRAIN MV-52 fit $k & done
wait
# each row once all its fit jobs have ended
$GQ run -c gpu.3090:1 -c cpu:4 -e 5m -n "embed-write MV-53 predict" -- $TRAIN MV-53 predict
$GQ run -c gpu.3090:1 -c cpu:4 -e 10m -n "embed-write MV-52 predict" -- $TRAIN MV-52 predict
# after MV-49's read and its D-023 audit
$GQ run -c cpu:4 -e 5m -n "embed-write MV-53 read" -- $GATE MV-53 read
$GQ run -c cpu:4 -e 5m -n "embed-write MV-52 read" -- $GATE MV-52 read
```

- The times are scaled from 140 seconds a final fit of the base size on a 3090; revise the lease after the first model. Refits of stalled models come on top.
- A stopped `fit` is started again with the same command: what is stored is not trained again. Each test fold has a lock, so two jobs cannot train the same one.
- `predict` refuses while a model is absent, and `read` while MV-49 is unread. Each `read` runs once.
- Disk: 24 GB for MV-52 and 9 GB for MV-53, at the most 40 and 15. 2.7 TB were free.
- No language model is loaded, so there is nothing to unload.
- Tests of one whole job of each row with a small random encoder: `tests/test_move_tagger_arms_training.py`, run in the training environment, apart from the gate, which skips them.

What the lane chose where the packet is silent is in the module's docstring and in the records under `chosen_by_the_lane`. Limits are the rows'.
