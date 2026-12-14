# MV-54 · Do two tasks on one shared encoder disturb each other?

The rule is row MV-54 of `docs/todo-09-corpus.md` (D-102, D-105). This is step 1's part (R313/A324, 2026-12-14), written before any fit. The record is `experiments/preregistration/move_tagger_pair.json`; it counts from its strong-model review and merge (D-034). Every label is a language model's; no person made or checked one.

## What exists

- `experiments/move_tagger_pair.py` with `freeze`, `fit`, `predict` and `read`. Every stage after `freeze` refuses until the record stands on main. Training is MV-36's own loop, the stalled rule MV-47's own function; no file an earlier freeze pins is changed.
- The freeze that counts (private): `output/moves/mv54-r313/freeze.json`, sha256 `70e3b3bf72177df97866e3b113b09df078dba819acd417426b97145cd340b77b`, made at commit 7000eaa under lease 73fabeed9e.
- It is the second. The review of PR #1385 found that readings (2) and (3) could stand on seed noise: D compares means of three models, and its interval resamples documents only. Both readings now also need D with each of the three places left out on both sides, the reading's text gives the stalled starts by arm and head, and reading (3) only says that this row gives no reason for a weighting arm. Only the module's digest and the setting that names the deciding values differ between the freezes. The first, sha256 `c91cfd3df444dc2d57e0c84ab2f384ba6f5bd7d61e798bd4e26d07fb3919c100` (commit 969907c, lease e9b35943bd), is kept in `output/moves/mv54-r313-superseded-969907c/`.
- Nothing was trained on stored labels and no test-fold figure exists.

## The second task, chosen by counts

Stored label sets that share sentences with MV-36's 4,153, joined by sentence id (a zone through the paragraph that holds the sentence):

| Label set | Made by | Sentences labelled | Documents | Classes, agreed labels |
| --- | --- | ---: | ---: | --- |
| **Zones, ZP-01 and ZP-14** | MiniMax and DeepSeek | **2,184** | 45 | six, 1,454 agreed sentences |
| Zones, ZP-01 alone | MiniMax and DeepSeek | 1,922 | not counted | six, 1,248 agreed sentences |
| Zones, ZP-13 | one local reader | 1,809 | 44 | six, one reader only |
| Attributed or own (EP-45, EP-48, EP-52) | MiniMax and DeepSeek | at most 500 | 34 to 44 a run | 79 yes, 374 no |
| Hedged or asserted (same runs) | MiniMax and DeepSeek | at most 452 | 33 to 45 a run | 66 yes, 315 no |
| Prescriptive or descriptive (same runs) | MiniMax and DeepSeek | at most 430 | 33 to 45 a run | 69 yes, 324 no |
| General or particular (same runs) | MiniMax and DeepSeek | at most 291 | 31 to 40 a run | 140 yes, 105 no |
| Grounds stated, the critic's two samples | language models | at most 115 | 23 and 28 | not counted |

"At most": the runs' samples are added without looking for a sentence drawn twice. Left out as no candidates: sets that ask for the same moves, and labels another row keeps closed.

ZP-14 read other paragraphs of the same reports with ZP-01's prompt, readers and parser, so the two are one set. No paragraph stands in both.

| Zone | Agreed sentences | Documents |
| --- | ---: | ---: |
| findings | 360 | 21 |
| frame | 343 | 29 |
| reasoning | 342 | 29 |
| grounding | 221 | 25 |
| method | 122 | 11 |
| verdict | 66 | 13 |

Agreed sentences by test fold: 260, 251, 344, 298, 301. 155 of the 204 sections hold a zone label, 122 to 128 of the 158 to 167 a model is trained on.

## For step 2

Only after the record is merged, from a clean checkout of a main that holds it, with `origin/main` fetched. Either 3090 will do.

```sh
GQ=/work/gpuqueue/bin/gq
CAPS="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1"
TRAIN="env $CAPS /work/embed-write-train/venv/bin/python -m experiments.move_tagger_pair"
GATE="env $CAPS /work/embed-write/.venv/bin/python -m experiments.move_tagger_pair"
git fetch origin
# five jobs, one for each test fold: they wait for nothing but the merge, so queue them at once
for k in 0 1 2 3 4; do $GQ run -c gpu.3090:1 -c cpu:4 -e 35m -n "embed-write MV-54 fit fold $k" -- $TRAIN fit $k & done
wait
# once all five have ended
$GQ run -c gpu.3090:1 -c cpu:4 -e 20m -n "embed-write MV-54 predict" -- $TRAIN predict
$GQ run -c cpu:4 -e 5m -n "embed-write MV-54 read" -- $GATE read
```

- A fold is nine fits of about 165 s, 25 minutes, and up to six more if starts stall. After every model `fit` prints a ready `gq revise`.
- A stopped `fit` is started again with the same command: what is stored is not trained again. `fit 0 1` trains two folds in one job.
- `predict` and `read` refuse while a model is absent. `read` runs once. If a head is left with fewer than three models in a fold, `predict` reads no test fold and `read` gives reading (1) without figures.
- Disk: 45 models of 0.6 GB, 27 GB, more with each stalled one; 2.7 TB were free.
- No language model is loaded, so there is nothing to unload.
- The training tests (`tests/test_move_tagger_pair_training.py`) run in the training environment, apart from the gate, which skips them. There a planted second task that wants the same room in a very narrow encoder takes the moves' kappa from 1.00 to 0.21; random labels leave it at 1.00. In a wider small encoder the same second task disturbed nothing, which is why the planted case is narrow.

What the lane chose where the row is silent is in the module's docstring and in the record under `chosen_by_the_lane`. Limits are the row's.
