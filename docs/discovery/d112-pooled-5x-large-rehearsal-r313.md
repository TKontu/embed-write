# MV-84 · D-112 `5×` pooled `ModernBERT-large` (`395M`) multi-head encoder rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** pooling all four D-023-audited zero-overlap D-112 batches: **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` sections; `26` retired v2 `refute_or_reject` roles masked while preserving all `9` shared marks), **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` sections), and **MV-78** (`2,404` sentences across `9` non-MV-33 discovery documents, `180` unique sections; cross-checked against audited **MV-82** `sections_compat.jsonl` and `table_compat.jsonl`). All labels come from two local language models (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero LLM requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-84 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A457` (2026-12-16).
- **Module & tests:** `experiments/d112_pooled_5x_large_rehearsal.py` (`verify_inputs`, `build_pooled_5x_compat`, `build_config`, `freeze`, `compare`, `evaluate_verdicts`, `verify_shared_train_floor`, `_load_archived_plan`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_5x_large_rehearsal.py` (`6` tests, `0` skips; tests-first red commit `f8b97c3c35f5805fa3d9192f926b9fb8db139b02` under `gq` lease `00c39ca8e7`, green commit `1a6a695d6b21f1c0fd3fe8eb87d1fb332847c126` under `gq` lease `8094f358f5`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py`, `experiments/d112_pooled_3x_large_role2x_rehearsal.py`, `experiments/d112_pooled_3x_large_rehearsal.py`, `experiments/d112_pooled_3x_rehearsal.py`, `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/d112_mv78_external_eval.py`, `experiments/d112_mark_threshold_calibration.py`, `experiments/d112_v2_multihead_rehearsal.py`, and unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_5x_large_rehearsal.json` (aggregate counts, fold/head/source comparisons, `mark_pos_weights`, `class_share_loss`, `ModernBERT-large` snapshot hashes, pre-registered 6 comparison blocks, shared-arm `train_floor` check, exhaustive verdict rule, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv84-r313/` (strictly `7` Step 1 files: `sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze & archived-plan smoke evidence:** final freeze executed under `gq` lease `0c9c6937b6` (`cpu:2`, thread cap `2`, exit `0`, `0` fits, `0` LLM requests, `$0.00` USD; prior freeze lease `b3e0355d24` before docstring/status count alignment); real-data read-only `_load_archived_plan` smoke check executed under `gq` lease `79eccf0b42` confirming clean fail-closed loading of archived `mv69`, `mv74`, `mv75`, `mv76`, and `mv81` plans + `predictions.json` metadata plus `mv82` `freeze.json`/`score_meta.json`/`mv76_predictions.npz`.

## Evidence-Settled `5×` Recipe (Incorporating All Four Audited `3×` Ablations)

Directly unlocked by D-023-audited **MV-78** (`PR #1527`), **MV-82** (`PR #1529`), **MV-80** (`PR #1532`), and **MV-81** (`PR #1533`):

1. **Backbone:** local cached `answerdotai/ModernBERT-large` (`395M`, rev `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, Apache-2.0, `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot SHA-256s pinned).
2. **Input markers:** `include_heading_and_para_marks = false` (settled by audited MV-77 `PR #1520`).
3. **Multi-task loss weighting:** `loss_weights = {'role': 1.0, each of 9 marks: 1/9}` (sum `2.0`, `1:1` role:marks; settled by audited MV-80 `PR #1532` verdict `reject_role2x_keep_mv76_1to1`).
4. **Rare-mark positive-class weighting:** **`mark_pos_weights = {'boosted': 10.0}` ONLY** (settled by audited MV-81 `PR #1533`: `boosted` surged `0.0000 -> 0.3611` / `+0.2972` PR-AUC with `non_rare_safe=true` and `role_safe=true`, while `scope_or_limitation` at `5.0` had `-0.0018` PR-AUC and `-0.0300` OOF κ; `scope_or_limitation` and all `7` passing marks stay at default `1.0`). Observed `class_share_loss` across folds `0..4`: `boosted` `0.266112..0.300454` (weighted `pos_weight = 10.0`), `scope_or_limitation` `0.212838..0.224908` (unweighted `1.0`).
5. **Arm:** `arms = ['shared']` ONLY (`15` base fits across `5` folds, at most `30` with replacements; multi-task interference `D` already settled `costs_more_than_margin = false` across audited MV-74, MV-75, MV-76, and MV-82).
6. **Schedule & fresh disjoint seeds:** `lr = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), `BASE_SEEDS = [84001, 84002, 84003]`, `REPLACEMENT_SEEDS = [84004, 84005, 84006]`.

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-84 Step 2 is submitted by the planner **only after**:

1. **MV-84 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen `5×` Population, Integrity Invariants, and Folds

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 [including `13` MV-73] + `10` MV-64-only; `9` MV-78 docs are a strict subset of the `24` docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`).
- **Sections & units:** `327` unique `(doc, sec)` sections (`160` unique sections in `MV-75` `3×` + `180` unique sections in `MV-78` minus `13` canonically identical shared sections whose sentence stretches are disjoint), `353` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `7,241` total section context sentences, **`6,037` zero-overlap `main` counting eval sentences** (`1,220` MV-64 + `1,212` MV-67 + `1,201` MV-73 + `2,404` MV-78; `1,204` non-eval context sentences; `0` top-up sentences; `top_up_in_train = false`).
- **Integrity invariants verified fail-closed:**
  - `0` pairwise sentence-key `(doc, section, int(sentence))` overlap across all `6` batch pairs (`64∩67 = 0`, `64∩73 = 0`, `64∩78 = 0`, `67∩73 = 0`, `67∩78 = 0`, `73∩78 = 0`).
  - `0` MV-33 document overlap across `7` checked MV-33 docs; `0` test-half document overlap.
  - `24/24` verbatim document fold parity with `MV-74`/`MV-75`/`MV-76` (`mv67_folds_seed = 67004`, `extra_folds_seed = 74000`) AND `9/9` verbatim fold parity with `mv78-r313/freeze.json['mv75_folds']` and `mv82-r313/table_compat.jsonl` (`0` document fold leakage).
  - `26` MV-64 retired v2 `refute_or_reject` roles masked while preserving all `9` shared marks; `0` None roles in MV-73 rolled-up.
  - Rare-mark agreed positives grow from `3× -> 5×`: `boosted` `35 -> 53` (`+51.4%`), `scope_or_limitation` `152 -> 191` (`+25.7%`).

| Fold | Docs (`MV-78` docs) | Sections | `MV-75` `3×` sents | `MV-78` sents | Total `5×` eval sents |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 (2) | 69 | 669 | 583 | 1,252 |
| 1 | 5 (2) | 76 | 957 | 639 | 1,596 |
| 2 | 5 (2) | 33 | 831 | 86 | 917 |
| 3 | 4 (1) | 69 | 606 | 646 | 1,252 |
| 4 | 5 (2) | 80 | 570 | 450 | 1,020 |
| **Total** | **24 (9)** | **327** | **3,633** | **2,404** | **6,037** |

## Pre-registered Step 2 Comparisons & Exhaustive Verdict (`compare` subcommand)

- **Fail-closed loaders & `shared_train_floor`:** Loads `MV-84` via `mtm._planned`, archived `mv69`/`mv74`/`mv75`/`mv76`/`mv81` via local fail-closed `_load_archived_plan` (verifying `files_sha256`, `code_sha256` format, and exact snapshot equality on every non-`code_sha256` key), and `mv82` via `freeze.json`/`score_meta.json`/`table_compat.jsonl`/`mv76_predictions.npz`. Enforces `shared_train_floor >= 0.60` across all `150` head slots (`15` selected shared models × `10` heads).
- **`2,000`-draw whole-document cluster bootstrap (fixed operating points ONLY, zero per-draw `max()` bias):**
  1. `mv75_3x_subset_vs_mv76` (`24` docs / `3,633` sents, seed `84100`): all `10` `shared__*` heads at `0.50` + rare-mark calibrated `t_oof`, fixed-mode `delta_best`, `PR-AUC`/`ROC-AUC` vs `MV-76`.
  2. `mv75_3x_subset_vs_mv81` (`24` docs / `3,633` sents, seed `84100`): all `10` `shared__*` heads at `0.50` + rare-mark `PR-AUC`/`ROC-AUC` vs `MV-81` (pure `3× -> 5×` data scaling).
  3. `mv75_3x_subset_vs_mv75` (`24` docs / `3,633` sents, seed `84100`): all `10` `shared__*` heads vs `MV-75` (`ModernBERT-base`).
  4. `mv67_subset_scaling_curve` (`14` docs / `1,212` sents, seed `84200`): paired `MV-84` minus `MV-69` (`1×`), `MV-74` (`2×`), `MV-75` (`3×` base), and `MV-76` (`3×` large).
  5. `mv78_subset_vs_mv82_mv76` (`9` docs / `2,404` sents, seed `84300`): paired `MV-84` CV minus audited `MV-82` zero-shot `MV-76` across all `10` `shared__*` heads.
  6. `pooled_5x_full_calibration` (`24` docs / `6,037` sents, role seed `84100`, marks seed `84400`): full `5×` `shared__role` + strict nested-CV per-mark threshold calibration (`T = {0.050, 0.075, ..., 0.900}`) on all `9` marks with `PR-AUC`, `ROC-AUC`, `Brier`, `ECE`, and paired `delta_oof_vs_050`.
- **Exhaustive pre-registered verdict (`evaluate_verdicts`):**
  - `non_regression_safe`: on `mv75_3x_subset_vs_mv76`, `shared__role` `delta_ci_hi >= -0.02` AND zero of the `7` `PASSING_MARKS` drop below `0.60` or have `delta_ci_hi < -0.02`.
  - **`scales_beyond_3x`:** `shared_train_floor.ok` AND `non_regression_safe` AND (`mv75_3x_vs_mv76_role_ci_lo > 0.0` OR `>= 3` of `9` marks have `mv75_3x_vs_mv76_050_ci_lo > 0.0` OR (`mv78_vs_mv82_role_ci_lo > 0.0` AND `mv75_3x_vs_mv76_role_delta >= 0.0`)).
  - **`matches_3x_with_rare_or_calibrated_gain`:** not above, AND `shared_train_floor.ok` AND `non_regression_safe` AND (`boosted_pr_auc_vs_mv76_ci_lo > 0.0` OR `scope_pr_auc_vs_mv76_ci_lo > 0.0` OR `>= 1` passing mark has `oof_vs_050_ci_lo > 0.0` on full `5×`).
  - **`no_gain_over_3x_or_regressed`:** otherwise.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `00c39ca8e7` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation (`f8b97c3c35f5805fa3d9192f926b9fb8db139b02`) |
| Targeted unit tests (green) | `8094f358f5` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`1.077 s`; `1a6a695d6b21f1c0fd3fe8eb87d1fb332847c126`) |
| Step 1 `freeze` (final) | `0c9c6937b6` | `cpu:2` | 2 | 0 | `0` fits, `0` LLM requests, `$0.00` USD, strictly `7` private files + preregistration JSON |
| Real-data `_load_archived_plan` smoke | `79eccf0b42` | `cpu:2` | 2 | 0 | `mv69`/`mv74`/`mv75`/`mv76`/`mv81` plans + `mv82` artifacts verified read-only |

## Pinned Hashes (sha256)

- **`ModernBERT-large` snapshot (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`):**
  - `config.json`: `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca`
  - `model.safetensors`: `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`
  - `special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Private `output/moves/mv84-r313/sections_compat.jsonl`:** `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
- **Private `output/moves/mv84-r313/report_compat.json`:** `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
- **Private `output/moves/mv84-r313/table_compat.jsonl`:** `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
- **Private `output/moves/mv84-r313/slice_map.json`:** `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
- **Private `output/moves/mv84-r313/config.json`:** `27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527`
- **Private `output/moves/mv84-r313/plan.json`:** `b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a`
- **Private `output/moves/mv84-r313/freeze.json`:** `28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c`
- **Plan `token_ids_sha256`:** `599a7ef4144ba61bd07e6a58281393b55b28a1d07d09baacc9fdfecf44496c78`
- **Plan `targets_sha256`:** `6bb3c423dc4bffff4fb2a747709c4d956a46c8d2368e1e93387f2f747090c0af`
- **Tracked `experiments/preregistration/d112_pooled_5x_large_rehearsal.json`:** `8b087bd7a37fa17dea28357a01be9406585023034ec87df25f9bd234eb8baa13`
- **Module `experiments/d112_pooled_5x_large_rehearsal.py`:** `989867dacf96729dcfcce3da768d653d69af0d58c74c6c54e0cb71b3042bd9f9`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1a. Parallel RTX 3090 fits: folds 0, 1, 2 (9 base shared fits; up to 18 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 180m -n "embed-write MV-84 fit folds 0 1 2" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv84-r313 --folds 0 1 2

# 1b. Parallel RTX 3090 fits: folds 3, 4 (6 base shared fits; up to 12 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 150m -n "embed-write MV-84 fit folds 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv84-r313 --folds 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 20m -n "embed-write MV-84 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv84-r313

# 3. Read pooled 5x held-out kappas and CIs
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-84 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv84-r313

# 4. Shared train-floor check + all 6 paired comparisons + nested-CV full-5x calibration + verdict
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-84 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_5x_large_rehearsal compare \
  --out /work/embed-write/output/moves/mv84-r313 \
  --write /work/embed-write/output/moves/mv84-r313/compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-84 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv84-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv84-r313/bundle-fold0

# 6. Live scoring & bit-exact parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m -n "embed-write MV-84 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv84-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv84-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv84-r313/serve-preds-fold0.jsonl --device cuda
```

## Residuals

- **Step 1 only (zero fits):** No GPU training, held-out predictions, paired comparisons, or fold-0 serving bundle parity have been executed yet; all are deferred to MV-84 Step 2 after independent D-034 review and merge.
- **Unwired in product code by design:** `experiments/d112_pooled_5x_large_rehearsal.py` is CLI-only and unwired from product code until MV-46 / G-01 / G-04 pass.
- **Provisional LLM-built labels:** All labels come from two local LLMs (D-112); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
