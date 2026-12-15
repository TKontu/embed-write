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

## Step 2 run and reading (audited)

Run by lane R313/A327 (2026-12-14) from clean commit `8d0cba35b289ff09a49e60b4267018f52ddfca35` (merge of PR #1385, with `origin/main` fetched), using the second freeze `output/moves/mv54-r313/freeze.json` (sha256 `70e3b3bf72177df97866e3b113b09df078dba819acd417426b97145cd340b77b`; `output/moves/mv54-r313-superseded-969907c/` was neither used nor edited). `read` was run once.

**D-023 audit passed (2026-12-14, part 278, PR #1401 `issuecomment-7714979369`, LLM-built, no person confirmed it):** 17 audited items independently recomputed from all 58 raw fold JSONs, `freeze.json`, `results.json` and execution logs; 0 differ. **Planner decision on reading (1) (D-031, D-107):** MV-54 is closed without a rerun — it is an old-scheme row (D-107 forbids further old-scheme reruns/filler), and the zones-alone stall rate (22 of 25 starts at the moves-tuned learning rate vs 1 of 16 on each head of the shared arm) is carried forward to MV-46's freeze so each single-task arm gets its own rate/stall check. No product use.

- **Reading (1):** `"not decided: a model did not train; stalled starts: moves arm, head moves 2 of 17, zones arm, head zones 22 of 25, shared arm, head moves 1 of 16, shared arm, head zones 1 of 16"`.
- **Reference:** against LLM-built labels of two language models (MiniMax and DeepSeek in MV-20/MV-27/MV-28 for moves and ZP-01/ZP-14 for zones), which also trained the models; documents held out; no expert or operator judgment.
- **Leads to:** the planner decides. No product use.
- **Why (short folds):** the `zones` arm finished with fewer than three non-stalled models in all five test folds (fold 0: 1, fold 1: 1, fold 2: 1, fold 3: 0, fold 4: 0). As preregistered, `predict` read no test fold and wrote no predictions, and `read` produced no test-fold `D`, leave-out, or `each_place_alone` figures (`figures: null`, `beside_deciding_nothing.each_place_alone: null`).
- **MV-49:** MV-49's figure for means of three is not cited here (not checked on `main`, per packet non-goal; reading (1) produced no test-fold `D` figures).

### Stalled starts by arm and head

Stalled rule: epoch-3 training loss at or above `0.95` of the fold's class-share loss, judged per head. Every model (58 total) had finite losses (`finite: true`).

| Arm | Head | Models trained | Stalled | Non-stalled | Non-stalled by fold (0–4) |
| --- | --- | ---: | ---: | ---: | --- |
| `moves` | `moves` | 17 | 2 | 15 | 3, 3, 3, 3, 3 |
| `zones` | `zones` | 25 | 22 | 3 | 1, 1, 1, 0, 0 |
| `shared` | `moves` | 16 | 1 | 15 | 3, 3, 3, 3, 3 |
| `shared` | `zones` | 16 | 1 | 15 | 3, 3, 3, 3, 3 |

The `shared` arm had fewer stalled starts (1 of 16 on each head, the same model `fold-0/shared-54002`) than either single-task arm (`moves`: 2 of 17, `fold-1/moves-54001` and `fold-4/moves-54001`; `zones`: 22 of 25).

### Beside, deciding nothing

- **Kappa of each side and each place alone:** none (`figures: null`, `each_place_alone: null`; `predict` read no test fold).
- **Agreement on own training sentences (counted non-stalled models):**
  - `moves` arm, `moves` head: 15 of 15 models = `1.000` (all met MV-36's `0.60` floor).
  - `zones` arm, `zones` head: 3 of 3 models = `1.000` (all met MV-36's `0.60` floor).
  - `shared` arm, `moves` head: 15 of 15 models = `1.000`.
  - `shared` arm, `zones` head: 15 of 15 models = `1.000`.

### Execution log

All stages ran with thread caps `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` (D-081) and `PYTHONDONTWRITEBYTECODE=1`. No language model was loaded; unload N/A. Private result file: `output/moves/mv54-r313/results.json`, sha256 `e5f57c5a3f83d18fe2b09f2b362abf8a08b51cb83093d01df976eddb99e26bc3`.

| Stage | Lease | Claim | Start–end (UTC) | Exit | Log |
| --- | --- | --- | --- | ---: | --- |
| `fit 0` | `2091bbb5d8` | `gpu.3090:1`, `cpu:4` | `19:49:50Z–20:15:11Z` | 0 | `/tmp/a327/fit0.log` |
| `fit 1` | `cd4ab1849a` | `gpu.3090:1`, `cpu:4` | `19:52:46Z–20:17:14Z` | 0 | `/tmp/a327/fit1.log` |
| `fit 2` | `621c0ff0b7` | `gpu.3090:1`, `cpu:4` | `20:15:12Z–20:35:26Z` | 0 | `/tmp/a327/fit2.log` |
| `fit 3` | `2edcb54113` | `gpu.3090:1`, `cpu:4` | `20:17:14Z–20:41:23Z` | 0 | `/tmp/a327/fit3.log` |
| `fit 4` | `2e77576071` | `gpu.3090:1`, `cpu:4` | `20:35:26Z–21:07:44Z` | 0 | `/tmp/a327/fit4.log` |
| `predict` | `fe330b0e1e` | `gpu.3090:1`, `cpu:4` | `21:07:49Z–21:08:27Z` | 0 | `/tmp/a327/predict.log` |
| `read` | `08ada5e353` | `cpu:4` | `21:17:27Z–21:17:36Z` | 0 | `/tmp/a327/read.log` |
