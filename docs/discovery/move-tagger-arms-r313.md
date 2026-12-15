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

## The run (step 2, audited)

R313/A326 (`fit` and `predict`, 2026-12-14) and R313/A341 (`read`, 2026-12-14, `agy`, D-108). **D-023 audit passed (2026-12-15, part 280, PR #1407 `issuecomment-7718149592`, LLM-built, no person confirmed it):** 603 checks/values independently verified across all 19 MV-52 search JSONs, 21 MV-52 final JSONs, 15 MV-53 final JSONs, 75 MV-49 extra-seed JSONs, `predictions.{json,npz}`, freezes, `results.json`, and logs; 0 mismatches.

**Basis (both rows):** LLM-built labels of two language models, M (MiniMax-M3) and D (deepseek-v4-flash), which also trained the tagger; 3,063 agreed sentences of 48 documents, whole documents held out; no expert or operator judgment. A kappa here is agreement with two language models, not correctness. Both records (`experiments/preregistration/move_tagger_large.json`, `experiments/preregistration/move_tagger_marks.json`), both private freezes (`91fdb3ef…981fccc8`, `405abd90…abd51903`), and the frozen module (`experiments/move_tagger_arms.py`, sha256 `86deecc087f72b76591ad10d394f56bc9850bbc2b3a9fe33b7076b5c93f9d404`) stood unchanged on `origin/main` byte for byte. Each `read` ran once after MV-49's audited merge on `origin/main` (PR #1404, merge `9aed6223`, D-023 audit `issuecomment-7717516511`; `output/moves/mv49-r313/results.json` sha256 `f739d65b88a4b4b6a8bc2916e7cba7d8f1a309d5f4b6f8168795f6574057f7a3`).

**MV-49's Z for means of three and the planner's ruling (`issuecomment-7701255391`):** MV-49's stored Z for means of three under the stalled rule is `0.0202` (`0.020186`, unrounded `0.02018596094985244 >= 0.02`), which raises the bar for reading (2) on both rows from `0.02` to `0.020186`. By the planner's pre-fit ruling on PR #1383 (`issuecomment-7701255391`), any reading (3) made while Z for means of three is `0.02` or more is reported with Z beside it and taken as open, as (4) is. Neither row read (3) here (MV-52 read (1); MV-53 read (4)).

### MV-52 · Larger encoder (`answerdotai/ModernBERT-large`)

- **Reading (1), verbatim (audited, PR #1407 `issuecomment-7718149592`):** "not decided: a model did not train" (why: `fold 3: 2 models that did not stall`).
- **Qualifier:** "against labels of two language models, which also trained it; documents held out; no expert or operator judgment".
- **Leads to:** "the planner decides". No product use on any reading.
- **Private result:** `output/moves/mv52-r313/results.json`, sha256 `9dd4706c89d76272d1490b4c3f074bcae75de2f232df1c9611c11491e2794cc9`. Because fold 3 was left with 2 non-stalled final models (fewer than 3), `predict` wrote no `predictions.npz` (`predictions_sha256: null`) and `read` computed no test-fold kappa, R, baseline three kappas, each-place-alone kappas, or per-move figures.
- **Bar and reading order:** bar = `0.0202` (`0.020186`, raised from `0.02` by MV-49's Z for means of three `0.020186 >= 0.02`; MV-49 filled 3 disjoint threes per fold). Reading (1) holds on the short-fold condition: in fold 3, three of the five final seeds (`52002`, `52003`, `52004`) stalled at epoch 3 under MV-47's stalled rule, exhausting both replacement seeds (`52004`, `52005`) and leaving only 2 non-stalled models (`52001`, `52005`). All 14 non-stalled final models across folds 0 to 4 had finite losses and cleared MV-36's training-agreement floor of `0.60` (lowest `0.9996`).

**Beside, deciding nothing:**

Chosen pair per fold and grid edges (rates `{2e-5, 5e-5, 1e-4}`, up to `12` epochs):

| Test fold | Set-aside fold | Chosen rate | Chosen epochs | Grid edge | Final seeds non-stalled / fitted |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 1 | `5e-5` | 12 | `last_epoch` | 3 / 3 |
| 1 | 2 | `5e-5` | 9 | none | 3 / 5 (`52003`, `52004` stalled) |
| 2 | 3 | `5e-5` | 9 | none | 3 / 5 (`52003`, `52004` stalled) |
| 3 | 4 | `1e-4` | 10 | `highest_rate` | 2 / 5 (`52002`, `52003`, `52004` stalled) |
| 4 | 0 | `5e-5` | 10 | none | 3 / 3 |

Search validation-kappa curves (19 search models across 5 folds; 4 stalled and refitted):

| Model | Fold | Rate | Seed | Stalled | Best ep | Best κ | Set-aside κ curve (epochs 1 to 12) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `search-0-0-52000` | 0 | `2e-5` | 52000 | no | 12 | 0.7461 | 0.158, 0.460, 0.613, 0.606, 0.706, 0.677, 0.690, 0.709, 0.727, 0.717, 0.732, 0.746 |
| `search-0-1-52000` | 0 | `5e-5` | 52000 | no | 12 | 0.7561 | 0.234, 0.634, 0.644, 0.692, 0.693, 0.664, 0.731, 0.731, 0.729, 0.744, 0.737, 0.756 |
| `search-0-2-52000` | 0 | `1e-4` | 52000 | yes | 10 | 0.1560 | 0.000, 0.042, 0.000, 0.000, 0.095, 0.063, 0.109, 0.086, 0.109, 0.156, 0.107, 0.114 |
| `search-0-2-52100` | 0 | `1e-4` | 52100 | no | 11 | 0.7401 | 0.298, 0.396, 0.655, 0.667, 0.688, 0.691, 0.673, 0.716, 0.728, 0.734, 0.740, 0.737 |
| `search-1-0-52000` | 1 | `2e-5` | 52000 | no | 9 | 0.6801 | 0.028, 0.356, 0.534, 0.627, 0.632, 0.646, 0.666, 0.636, 0.680, 0.658, 0.677, 0.673 |
| `search-1-1-52000` | 1 | `5e-5` | 52000 | no | 9 | 0.7151 | -0.006, 0.441, 0.581, 0.601, 0.632, 0.678, 0.666, 0.673, 0.715, 0.706, 0.712, 0.710 |
| `search-1-2-52000` | 1 | `1e-4` | 52000 | no | 12 | 0.7008 | 0.281, 0.607, 0.541, 0.596, 0.647, 0.651, 0.630, 0.682, 0.693, 0.676, 0.694, 0.701 |
| `search-2-0-52000` | 2 | `2e-5` | 52000 | no | 8 | 0.7011 | 0.100, 0.407, 0.632, 0.652, 0.666, 0.685, 0.678, 0.701, 0.680, 0.675, 0.700, 0.700 |
| `search-2-1-52000` | 2 | `5e-5` | 52000 | no | 9 | 0.7246 | 0.093, 0.613, 0.650, 0.643, 0.663, 0.686, 0.661, 0.685, 0.725, 0.707, 0.697, 0.691 |
| `search-2-2-52000` | 2 | `1e-4` | 52000 | no | 7 | 0.6944 | 0.327, 0.508, 0.570, 0.614, 0.658, 0.644, 0.694, 0.621, 0.659, 0.678, 0.674, 0.691 |
| `search-3-0-52000` | 3 | `2e-5` | 52000 | no | 10 | 0.7058 | 0.108, 0.458, 0.626, 0.595, 0.656, 0.610, 0.653, 0.646, 0.687, 0.706, 0.694, 0.702 |
| `search-3-1-52000` | 3 | `5e-5` | 52000 | no | 9 | 0.7085 | 0.023, 0.490, 0.602, 0.619, 0.648, 0.664, 0.672, 0.650, 0.708, 0.672, 0.680, 0.692 |
| `search-3-2-52000` | 3 | `1e-4` | 52000 | yes | 12 | 0.2070 | 0.000, 0.000, 0.000, 0.000, 0.123, 0.000, 0.117, 0.108, 0.136, 0.164, 0.205, 0.207 |
| `search-3-2-52100` | 3 | `1e-4` | 52100 | no | 10 | 0.7099 | 0.036, 0.560, 0.610, 0.683, 0.645, 0.658, 0.689, 0.697, 0.694, 0.710, 0.693, 0.702 |
| `search-4-0-52000` | 4 | `2e-5` | 52000 | no | 9 | 0.6714 | 0.161, 0.457, 0.548, 0.617, 0.630, 0.612, 0.641, 0.652, 0.671, 0.637, 0.670, 0.668 |
| `search-4-1-52000` | 4 | `5e-5` | 52000 | yes | 12 | 0.1682 | 0.027, 0.065, 0.126, 0.003, 0.140, 0.136, 0.148, 0.121, 0.130, 0.125, 0.160, 0.168 |
| `search-4-1-52100` | 4 | `5e-5` | 52100 | yes | 12 | 0.2218 | 0.000, 0.000, 0.110, 0.114, 0.050, 0.086, 0.102, 0.115, 0.188, 0.165, 0.217, 0.222 |
| `search-4-1-52101` | 4 | `5e-5` | 52101 | no | 10 | 0.7113 | 0.307, 0.623, 0.648, 0.664, 0.661, 0.667, 0.665, 0.690, 0.690, 0.711, 0.688, 0.692 |
| `search-4-2-52000` | 4 | `1e-4` | 52000 | no | 10 | 0.6795 | 0.268, 0.512, 0.636, 0.646, 0.641, 0.649, 0.626, 0.665, 0.662, 0.679, 0.674, 0.669 |

- **Stalled starts:** search `4 of 19` (`search-0-2-52000`, `search-3-2-52000`, `search-4-1-52000`, `search-4-1-52100`); final `7 of 21` (`final-1-52003`, `final-1-52004`, `final-2-52003`, `final-2-52004`, `final-3-52002`, `final-3-52003`, `final-3-52004`).
- **Seconds per fit (3090):** search (19 models): min `148.6 s`, median `163.1 s`, mean `171.3 s`, max `243.5 s`, total `3,255.3 s`; final (21 models): min `174.3 s`, median `195.9 s`, mean `201.2 s`, max `266.0 s`, total `4,225.0 s`.

### MV-53 · Heading and paragraph marks in the input

- **Reading (4), verbatim (audited, PR #1407 `issuecomment-7718149592`):** "cannot tell at this size".
- **Qualifier:** "against labels of two language models, which also trained it; documents held out; no expert or operator judgment".
- **Leads to:** "MV-46's freeze keeps MV-36's input, the plainer one, and says that the question is open". No product use on any reading.
- **Note beside the reading (MV-49 Z and planner's ruling `issuecomment-7701255391`):** MV-49's Z for means of three under the stalled rule is `0.0202` (`0.020186 >= 0.02`), raising the bar for reading (2) to `0.020186`. Under the planner's ruling, a reading (3) while Z >= 0.02 would be reported with Z beside it and taken as open; MV-53 reads (4) directly, which is already open.
- **Private result:** `output/moves/mv53-r313/results.json`, sha256 `a7ce62bebffb4e8deb5993df36ed6a05208fb07d4a5d2128d55a016dcb453811`; `output/moves/mv53-r313/predictions.npz`, sha256 `b10ae62f0c62da7f7a0d98d34a0183c6c043c3ffb3f5226ac3e0cf39a93b83d0`.

**Main figures (rounded to 4 places; 3,063 agreed sentences of 48 documents, 2,000 whole-document resamples, 0 left out; the reading used unrounded values):**

- **(a) (mean of 3 models per fold):** `0.7240` (`0.724023`), 95 % interval `0.6973 to 0.7461` (`0.697298 to 0.746069`).
- **Baseline B (mean over 3 disjoint threes of MV-49):** `0.7052` (`0.705201`).
- **R = (a) − B (decides):** `+0.0188` (`0.018822`), 95 % interval `+0.0062 to +0.0310` (`0.006227 to 0.031033`).
- **Bar:** `0.0202` (`0.020186`, raised from `0.02` by MV-49's Z for means of three under the stalled rule).
- **Reading order:** (1) does not hold — all 15 final models have finite losses, `0 of 15` stalled, all 15 clear MV-36's training-agreement floor of `0.60` (all `1.0000`), and MV-49 gives a finite Z and fills 3 disjoint threes per fold; (2) does not hold — although the lower end of R (`0.006227`) is above `0`, R (`0.018822`) is below the bar (`0.020186`, and also below `0.02`); (3) does not hold — the upper end of R (`0.031033`) is not under `0.02`; (4) holds.

**Beside, deciding nothing:**

- **Kappa of each three of B (3 disjoint threes of MV-49):** `0.7001` (`0.700064`), `0.7030` (`0.702953`), `0.7126` (`0.712586`); mean `0.7052` (`0.705201`).
- **Each of the three places alone (seeds 53001, 53002, 53003):** `0.7063` (`0.706260`), `0.7110` (`0.710980`), `0.7116` (`0.711611`).
- **Stalled starts:** `0 of 15` final models (no search).
- **Seconds per fit (3090, 15 final models):** min `122.0 s`, median `163.3 s`, mean `166.0 s`, max `280.2 s`, total `2,489.9 s`.

Per-move recall and precision, beside those of B's first three (3,063 agreed sentences; macro-F1 `0.7334` vs `0.7041`):

| Move | MV-53 recall | MV-53 precision | B's first three recall | B's first three precision |
| --- | ---: | ---: | ---: | ---: |
| `apparatus` | 0.7519 | 0.9259 | 0.6992 | 0.9208 |
| `orient` | 0.7111 | 0.8122 | 0.6756 | 0.7638 |
| `describe` | 0.8894 | 0.7881 | 0.8774 | 0.7872 |
| `explain` | 0.6898 | 0.7224 | 0.6717 | 0.6883 |
| `report` | 0.8509 | 0.7959 | 0.8523 | 0.7833 |
| `support` | 0.4691 | 0.7308 | 0.4198 | 0.6869 |
| `qualify` | 0.5252 | 0.6577 | 0.5180 | 0.6154 |
| `conclude` | 0.7286 | 0.7942 | 0.6785 | 0.7468 |

### Run log (R313/A326 and R313/A341)

Every stage ran under a `gq` lease with math threads capped at 4 (`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, D-069, D-081). Script lane R313/A326 ran all 7 `fit` jobs and both `predict` jobs from commit `45437d4` (`A326-run.log`, started `2026-12-14T13:55:38Z`, completed `2026-12-14T20:42:34Z`); executor lane R313/A341 ran both `read` jobs once each after MV-49's audited merge (`9aed6223`). No language model was loaded; model unload is N/A.

| Lane | Stage | Exit | Lease | Claim | Card | Time (UTC, 2026-12-14) | Outcome | Log |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| A326 | MV-53 fit folds 0–2 | 0 | `b339a4d0e0` | `gpu.3090:1`, `cpu:4` | `cuda=0` | ended 15:14:07 | 9 final models, 0 stalled | `.agent-runs/R313/A326-MV-53-fit-0.log` |
| A326 | MV-53 fit folds 3–4 | 0 | `71b585b678` | `gpu.3090:1`, `cpu:4` | `cuda=0` | ended 15:32:26 | 6 final models, 0 stalled | `.agent-runs/R313/A326-MV-53-fit-3.log` |
| A326 | MV-53 predict | 0 | `34a246dfd2` | `gpu.3090:1`, `cpu:4` | `cuda=1` | ended 15:53:40 | `complete: true`, `short_folds: []` | `.agent-runs/R313/A326-MV-53-predict.log` |
| A326 | MV-52 fit fold 0 | 0 | `87fc65099b` | `gpu.3090:1`, `cpu:4` | `cuda=0` | ended 15:57:08 | 4 search, 3 final models | `.agent-runs/R313/A326-MV-52-fit-0.log` |
| A326 | MV-52 fit fold 1 | 0 | `48e9e888d4` | `gpu.3090:1`, `cpu:4` | `cuda=0` | ended 17:43:08 | 3 search, 5 final models | `.agent-runs/R313/A326-MV-52-fit-1.log` |
| A326 | MV-52 fit fold 2 | 0 | `48a89acd48` | `gpu.3090:1`, `cpu:4` | `cuda=1` | ended 17:43:20 | 3 search, 5 final models | `.agent-runs/R313/A326-MV-52-fit-2.log` |
| A326 | MV-52 fit fold 3 | 0 | `972da42ed4` | `gpu.3090:1`, `cpu:4` | `cuda=0` | ended 19:52:45 | 4 search, 5 final models | `.agent-runs/R313/A326-MV-52-fit-3.log` |
| A326 | MV-52 fit fold 4 | 0 | `6f0b8580c4` | `gpu.3090:1`, `cpu:4` | `cuda=1` | ended 19:49:50 | 5 search, 3 final models | `.agent-runs/R313/A326-MV-52-fit-4.log` |
| A326 | MV-52 predict | 0 | `c7e2072917` | `gpu.3090:1`, `cpu:4` | `cuda=0` | ended 20:42:34 | `complete: true`, fold 3 short (2 non-stalled) | `.agent-runs/R313/A326-MV-52-predict.log` |
| A341 | MV-53 read | 0 | `2277334450` | `cpu:4` | — | 23:37:33–23:39:24 | reading (4) unaudited | `/tmp/a341/read53.log` |
| A341 | MV-52 read | 0 | `f003ac3f46` | `cpu:4` | — | 23:39:28–23:45:01 | reading (1) unaudited (lease revised +10m) | `/tmp/a341/read52.log` |
