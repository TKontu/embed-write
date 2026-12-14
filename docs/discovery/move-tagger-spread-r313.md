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

## The run (step 2, audited)

R313/A321, 2026-12-14. **D-023 audit passed with notes (2026-12-14, part 279, PR #1404 `issuecomment-7717516511`, LLM-built, no person confirmed it):** 1,117 checks/values independently recomputed from all 75 A316 model JSONs, 79 MV-50 model JSONs, both `predictions.{json,npz}` files, freezes, `results.json` and logs; 0 mismatches. **Note for MV-52 and MV-53 (planner ruling, part 272 / `issuecomment-7701255391`):** MV-49's Z for means of three under the stalled rule is `0.020186` (`0.0202 ≥ 0.02`), so MV-52 and MV-53's bar for reading (2) is raised to `0.020186` and any reading (3) is reported with Z beside it and taken as open.

**Basis (both rows):** LLM-built labels of two language models, M (MiniMax-M3) and D (deepseek-v4-flash), which also trained the tagger; 3,063 agreed sentences of 48 documents, whole documents held out; no expert or operator judgment. A kappa here is agreement with two language models, not correctness. Both freezes and records stood unchanged on `origin/main`, and the frozen module (`03afc0a07282d469e52887bbd90153da6d645393748f220836646ecf2fe1ca6c`) was not changed. Each `read` ran once.

### MV-49 · Seed spread and stalled starts

- **Reading (3), verbatim:** "other seeds alone move a mean of two models by 0.02 or more".
- **Qualifier:** "against labels of two language models, which also trained it; documents held out; no expert or operator judgment".
- **Leads to:** "MV-47's reading keeps its words and is reported with Z beside it; MV-46's freeze takes a bar of at least Z, or means of more models". On every reading the share of stalled starts goes to MV-46 for the number of seeds and replacements it plans. MV-47's frozen rule and reading are not changed by this row.
- **Leave-one-seed-out rule (planner's note #1 on PR #1376, frozen code unchanged):** Z is also taken 15 times, each over the splits in which no model of one given seed enters either side's mean.
- **Private result:** `output/moves/mv49-r313/results.json`, sha256 `f739d65b88a4b4b6a8bc2916e7cba7d8f1a309d5f4b6f8168795f6574057f7a3`.

**Main figures (rounded to 4 places; the reading used unrounded values):**

- **Z (means of 2, stalled rule applied; decides):** `0.0325` (`0.032516`); 15 leave-one-seed-out values range `0.0248 to 0.0365` (`0.024794 to 0.036511`) — all 16 values are at least 0.02; SD of one mean `0.0118`; share of distances ≥ 0.02 is `22.7%` (`0.2275`); splits left out `13` of 2,000 (`0.65%`).
- **Share of stalled starts:** `20 of 75` (`26.7%`, `0.2667`), 95 % whole-seed resample interval `13.3% to 40.0%` (`0.1333 to 0.4000`, 0 resamples left out). By fold (0 to 4): `2, 4, 2, 6, 6`. By seed (36004 to 36018): `1, 3, 4, 0, 0, 1, 0, 1, 2, 1, 3, 0, 1, 0, 3`.
- **Reading order:** (1) does not hold — all 75 models have finite losses, all 55 non-stalled models clear MV-36's training-agreement floor of 0.60 (lowest `0.9771`), and only `13` of 2,000 splits (under a tenth) were left out for means of two; (2) does not hold (Z and all 15 leave-one-seed-out values are ≥ 0.02); (3) holds.

**Beside, deciding nothing:**

| Rule | Models per side | Z (95th pct) | Leave-one-seed-out range | SD of one mean | Share ≥ 0.02 | Splits left out (of 2,000) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stalled rule applied | 1 | 0.0699 | 0.0453 to 0.0728 | 0.0235 | 44.0 % | 0 |
| **Stalled rule applied (decides)** | **2** | **0.0325** | **0.0248 to 0.0365** | **0.0118** | **22.7 %** | **13** |
| Stalled rule applied | 3 | 0.0202 | 0.0168 to 0.0216 | 0.0072 | 5.3 % | 272 |
| As trained (stalled included) | 1 | 0.1945 | 0.1589 to 0.2005 | 0.0679 | 79.0 % | 0 |
| As trained (stalled included) | 2 | 0.0944 | 0.0720 to 0.1015 | 0.0321 | 61.1 % | 0 |
| As trained (stalled included) | 3 | 0.0604 | 0.0489 to 0.0627 | 0.0213 | 48.4 % | 0 |

Each seed's pooled kappa as trained (36004 to 36018, stalled folds included):

| Seed | 36004 | 36005 | 36006 | 36007 | 36008 | 36009 | 36010 | 36011 | 36012 | 36013 | 36014 | 36015 | 36016 | 36017 | 36018 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stalled folds | 1 | 3 | 4 | 0 | 0 | 1 | 0 | 1 | 2 | 1 | 3 | 0 | 1 | 0 | 3 |
| Kappa | 0.656 | 0.604 | 0.530 | 0.682 | 0.695 | 0.672 | 0.688 | 0.668 | 0.643 | 0.642 | 0.535 | 0.694 | 0.634 | 0.707 | 0.487 |

Per-model test-fold kappa summary across the 75 models (full 75-row table in private `results.json`): 55 non-stalled models `0.3533 to 0.7304` (median `0.6846`); 20 stalled models `0.2519 to 0.6885` (median `0.5588`). By fold (non-stalled count and range / stalled count and range): fold 0: `13` (`0.6090–0.6738`) / `2` (`0.4055–0.6289`); fold 1: `11` (`0.6436–0.7304`) / `4` (`0.3969–0.6885`); fold 2: `13` (`0.3533–0.6959`) / `2` (`0.3562–0.6666`); fold 3: `9` (`0.4960–0.7231`) / `6` (`0.3313–0.6826`); fold 4: `9` (`0.6975–0.7299`) / `6` (`0.2519–0.6601`).

**A316 model provenance:** all 75 MV-49 models (seeds `36004..36018` × 5 folds: 75 `final-*.json` + 75 `final-*.safetensors`, 0 prediction files) in `output/moves/mv36-extra-seeds-r313/` were trained by lane R313/A316 using `/work/embed-write/.agent-runs/R313/extra_seeds.py` (sha256 `7e6e856cb0e361f2229b3352688c4089b7c27461a8ee8f3512964600e9f19bde`) under three `gq` leases, all exit 0: `ff6eb304db` (seeds 36004–36008, log `/work/embed-write/.agent-runs/R313/A316-36004.log`), `373abae533` (seeds 36009–36013, log `/work/embed-write/.agent-runs/R313/A316-36009.log`), and `8b26952dcb` (seeds 36014–36018, log `/work/embed-write/.agent-runs/R313/A316-36014.log`). `MV-49 extra` was never run.

### MV-50 · Labelled documents needed

- **Reading (2), verbatim:** "the last doubling of documents still gives a gain worth having".
- **Qualifier:** "against labels of two language models, which also trained it; documents held out; no expert or operator judgment".
- **Leads to:** "MV-44 plans for at least as many documents as here, and its freeze weighs more against their cost". No product use on any reading.
- **Note beside the reading (per row's Bars):** MV-49 finds seeds alone move a mean of two models by Z = `0.0325` (≥ 0.02); here five models a share are averaged and their spread over draws is included in D's resample interval.
- **Private result:** `output/moves/mv50-r313/results.json`, sha256 `36c99a32205995c944f9a3a02c8868a02c8cbcf08834478aea6ee752b5af1def`.

**Main figures (rounded to 4 places; 2,000 resamples of whole documents and draws, 0 left out; the reading used unrounded values):**

- **D = K(whole) − K(half) (decides):** `0.0717` (`0.071694`), 95 % interval `0.0278 to 0.1223` (`0.027752 to 0.122295`).
- **Reading order:** (1) does not hold — all 100 counting models (75 MV-50 + 25 MV-49 whole-share) have finite losses and clear MV-36's training-agreement floor of 0.60 (MV-50 lowest `0.9985`, MV-49 whole-share lowest `0.9996`; across all 55 non-stalled MV-49 models lowest `0.9771`), no cell stalled five times (at most 2 stalls in one cell), and every fold had at least 9 non-stalled MV-49 models (≥ 5 required); (2) holds — the lower end of D (`0.0278`) is above 0 and D (`0.0717`) is at least 0.02.

**K(s) by share and beside figures:**

| Share | Docs (mean) | Sections (mean) | Labelled sentences (mean) | K(s) | 95 % interval | SD over 5 draws | Each draw (0 to 4) | Stalled / fitted |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0.25 | 10.0 | 41.2 | 844.4 | 0.4515 | 0.3685 to 0.5190 | 0.0902 | 0.415, 0.547, 0.481, 0.314, 0.500 | 0 / 25 |
| 0.50 | 19.4 | 81.8 | 1,659.9 | 0.6020 | 0.5475 to 0.6475 | 0.0508 | 0.651, 0.620, 0.634, 0.524, 0.580 | 0 / 25 |
| 0.75 | 29.0 | 126.5 | 2,574.4 | 0.6624 | 0.6278 to 0.6929 | 0.0270 | 0.685, 0.658, 0.680, 0.618, 0.671 | 4 / 29 |
| 1.00 | 38.4 | — | 3,322.4 | 0.6737 | 0.6425 to 0.7006 | 0.0180 | 0.661, 0.697, 0.673, 0.686, 0.652 | from MV-49 |

Gains of whole over each smaller share (0 resamples left out):

| Comparison | Gain | 95 % interval |
| --- | ---: | ---: |
| K(whole) − K(quarter) | 0.2222 | 0.1511 to 0.3049 |
| **D = K(whole) − K(half) (decides)** | **0.0717** | **0.0278 to 0.1223** |
| K(whole) − K(three quarters) | 0.0113 | -0.0162 to 0.0411 |

Four MV-50 fits stalled (all at share 0.75) and were refitted with the same documents: `draw-1/share-75-3-50110`, `draw-3/share-75-2-50130`, `draw-3/share-75-4-50130`, and `draw-3/share-75-4-50131` (79 models fitted in total for 75 counting models).

### Run log (R313/A321)

Every stage ran under a `gq` lease with math threads capped at 4 (`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, D-081). MV-50 `fit` leases were submitted at `-e 55m` and revised from the pace line (planner's note #2; `/tmp/a321/revise.log`). No language model was loaded; model unload is N/A.

| Stage | Exit | Lease | Claim | Card | Start (UTC) | End (UTC) | Models | Logs |
| --- | ---: | --- | --- | --- | --- | --- | ---: | --- |
| MV-50 fit draw 0 | 0 | `92848e4ff3` | `gpu.3090:1`, `cpu:4` | `cuda=0` | 14:00:20 | 14:48:12 | 15 | `/tmp/a321/fit0.{out,err,exit}` |
| MV-50 fit draw 1 | 0 | `cdef867031` | `gpu.3090:1`, `cpu:4` | `cuda=0` | 12:07:09 | 13:11:12 | 16 | `/tmp/a321/fit1.{out,err,exit}` |
| MV-50 fit draw 2 | 0 | `9a7ce2e14d` | `gpu.3090:1`, `cpu:4` | `cuda=1` | 12:07:28 | 13:08:45 | 15 | `/tmp/a321/fit2.{out,err,exit}` |
| MV-50 fit draw 3 | 0 | `29c0f257c4` | `gpu.3090:1`, `cpu:4` | `cuda=1` | 13:08:45 | 14:06:28 | 18 | `/tmp/a321/fit3.{out,err,exit}` |
| MV-50 fit draw 4 | 0 | `fcd3384b16` | `gpu.3090:1`, `cpu:4` | `cuda=0` | 13:11:12 | 14:00:20 | 15 | `/tmp/a321/fit4.{out,err,exit}` |
| MV-49 predict | 0 | `55b67a9830` | `gpu.3090:1`, `cpu:4` | `cuda=0` | 22:33:52 | 22:42:17 | 75 | `/tmp/a321/predict49.{out,err,exit}` |
| MV-49 read | 0 | `e9a9368d84` | `cpu:4` | — | 22:42:17 | 22:45:48 | 75 | `/tmp/a321/read49.{out,err,exit}` |
| MV-50 predict | 0 | `92a44827e1` | `gpu.3090:1`, `cpu:4` | `cuda=0` | 22:52:26 | 23:02:05 | 75 | `/tmp/a321/predict50.{out,err,exit}` |
| MV-50 read | 0 | `e0c2f749ed` | `cpu:4` | — | 23:02:06 | 23:02:59 | 75 | `/tmp/a321/read50.{out,err,exit}` |

Chain log: `/tmp/a321/chain.log` (ended cleanly `2026-12-14T23:02:59Z`). Five missing gate tests from PR #1376's review were added to `tests/test_move_tagger_spread.py` (tests only; module, records and freezes unchanged).
