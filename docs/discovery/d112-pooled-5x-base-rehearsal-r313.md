# MV-88 · D-112 `5×` pooled `ModernBERT-base` (`149M`) multi-head encoder rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** training `ModernBERT-base` (`149M`) on the exact byte-for-byte identical `5×` pooled dataset frozen by **MV-84**, pooling all four D-023-audited zero-overlap D-112 batches: **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` sections; `26` retired v2 `refute_or_reject` roles masked while preserving all `9` shared marks), **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` sections), and **MV-78** (`2,404` sentences across `9` non-MV-33 discovery documents, `180` unique sections; cross-checked against audited **MV-82** `sections_compat.jsonl` and `table_compat.jsonl`). All labels come from two local language models (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** a `G-04` pass or MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero LLM requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-88 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A468` (2026-12-16). Completes the `2×2` Scaling (`3×` vs `5×`) × Backbone (`ModernBERT-base` `149M` vs `ModernBERT-large` `395M`) matrix and tests the `G-04` fast-layer frontier.
- **Module & tests:** `experiments/d112_pooled_5x_base_rehearsal.py` (`verify_inputs`, `build_config`, `freeze`, `compare`, `evaluate_verdicts`, `verify_shared_train_floor`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_5x_base_rehearsal.py` (`5` tests, `0` skips; tests-first red commit `f64c9162d6c79a43ae90b5afa814bb3029e6d930` under `gq` lease `895e69c837`, green commit `4356784a01498d31b4ba26a513096c196958e019` under `gq` lease `15a2d72fa1`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_pooled_5x_large_rehearsal.py`, `experiments/d112_pooled_3x_rehearsal.py`, `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/d112_mv78_external_eval.py`, `experiments/d112_mark_threshold_calibration.py`, `experiments/d112_v2_multihead_rehearsal.py`, and unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_5x_base_rehearsal.json` (aggregate counts, fold/head/source comparisons, `mv84_dataset_parity`, `mark_pos_weights`, `class_share_loss`, `ModernBERT-base` snapshot hashes, pre-registered 5 required + 1 optional comparison blocks, shared-arm `train_floor` check, exhaustive `scaling_verdict` + `fast_vs_3x_large_verdict` rules, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv88-r313/` (strictly `7` Step 1 files: `sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze & archived-plan smoke evidence:** freeze executed under `gq` lease `239af13be0` (`cpu:2`, thread cap `2`, exit `0`, `0` fits, `0` LLM requests, `$0.00` USD); real-data read-only archived-plan & `mv82` smoke check executed under `gq` lease `f4ab5cbbc6` confirming clean fail-closed loading of archived `mv69`, `mv74`, `mv75`, `mv76` plans + `predictions.json` metadata plus `mv82` `freeze.json`/`score_meta.json`/`mv75_predictions.npz`/`mv76_predictions.npz`.

## Evidence-Settled `5×` `ModernBERT-base` (`149M`) Recipe

1. **Backbone:** local cached `answerdotai/ModernBERT-base` (`149M`, rev `8949b909ec900327062f0ebf497f51aef5e6f0c8`, Apache-2.0, `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot SHA-256s pinned identically to audited `MV-75`).
2. **Input markers:** `include_heading_and_para_marks = false` (settled by audited MV-77 `PR #1520`).
3. **Multi-task loss weighting:** `loss_weights = {'role': 1.0, each of 9 marks: 1/9}` (sum `2.0`, `1:1` role:marks; settled by audited MV-80 `PR #1532`).
4. **Rare-mark positive-class weighting:** **`mark_pos_weights = {'boosted': 10.0}` ONLY** (settled by audited MV-81 `PR #1533`; `scope_or_limitation` and all `7` passing marks stay at default `1.0`).
5. **Arm:** `arms = ['shared']` ONLY (`15` base fits across `5` folds, at most `30` with replacements).
6. **Schedule & fresh disjoint seeds:** `lr = 1e-4` (matching audited `MV-69`/`MV-74`/`MV-75` `ModernBERT-base`), `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), `BASE_SEEDS = [88001, 88002, 88003]`, `REPLACEMENT_SEEDS = [88004, 88005, 88006]`.

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-88 Step 2 is submitted by the planner **only after**:

1. **MV-88 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen `5×` Population, MV-84 Byte-Identity, and Folds

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 [including `13` MV-73] + `10` MV-64-only; `9` MV-78 docs are a strict subset of the `24` docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`).
- **Sections & units:** `327` unique `(doc, sec)` sections (`160` unique sections in `MV-75` `3×` + `180` unique sections in `MV-78` minus `13` canonically identical shared sections with disjoint sentence stretches), `353` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `7,241` total section context sentences, **`6,037` zero-overlap `main` counting eval sentences** (`1,220` MV-64 + `1,212` MV-67 + `1,201` MV-73 + `2,404` MV-78; `1,204` non-eval context sentences; `0` top-up sentences; `top_up_in_train = false`).
- **Byte-for-byte parity with MV-84 Step 1 (`/work/embed-write/output/moves/mv84-r313/`):** mechanically verified fail-closed during `freeze` across all 4 compat files (`sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`) plus identical `token_ids_sha256` (`599a7ef4144ba61bd07e6a58281393b55b28a1d07d09baacc9fdfecf44496c78`) and `targets_sha256` (`6bb3c423dc4bffff4fb2a747709c4d956a46c8d2368e1e93387f2f747090c0af`).
- **Integrity invariants verified fail-closed:**
  - `0` pairwise sentence-key `(doc, section, int(sentence))` overlap across all `6` batch pairs (`64∩67 = 0`, `64∩73 = 0`, `64∩78 = 0`, `67∩73 = 0`, `67∩78 = 0`, `73∩78 = 0`).
  - `0` MV-33 document overlap across `7` checked MV-33 docs; `0` test-half document overlap.
  - `24/24` verbatim document fold parity with `MV-74`/`MV-75`/`MV-76`/`MV-84` (`mv67_folds_seed = 67004`, `extra_folds_seed = 74000`) AND `9/9` verbatim fold parity with `mv78-r313/freeze.json['mv75_folds']` and `mv82-r313/table_compat.jsonl` (`0` document fold leakage).
  - `26` MV-64 retired v2 `refute_or_reject` roles masked while preserving all `9` shared marks; `0` None roles in MV-73 rolled-up.

| Fold | Docs (`MV-78` docs) | Sections | `MV-75` `3×` sents | `MV-78` sents | Total `5×` eval sents |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 (2) | 69 | 669 | 583 | 1,252 |
| 1 | 5 (2) | 76 | 957 | 639 | 1,596 |
| 2 | 5 (2) | 33 | 831 | 86 | 917 |
| 3 | 4 (1) | 69 | 606 | 646 | 1,252 |
| 4 | 5 (2) | 80 | 570 | 450 | 1,020 |
| **Total** | **24 (9)** | **327** | **3,633** | **2,404** | **6,037** |

## Pre-registered Step 2 Comparisons & Exhaustive Verdicts (`compare` subcommand)

- **Fail-closed loaders & `shared_train_floor`:** Loads `MV-88` via `mtm._planned`, archived `mv69`/`mv74`/`mv75`/`mv76` via fail-closed `_load_archived_plan`, and `mv82` via `freeze.json`/`score_meta.json`/`table_compat.jsonl`/`mv75_predictions.npz`/`mv76_predictions.npz`. ZERO runtime dependency on running `MV-84` Step 2. Enforces `shared_train_floor >= 0.60` across all `150` head slots (`15` selected shared models × `10` heads).
- **`2,000`-draw whole-document cluster bootstrap (fixed operating points ONLY, zero per-draw `max()` bias):**
  1. `mv75_3x_subset_vs_mv75` (`24` docs / `3,633` sents, seed `88100`): pure `3× -> 5×` `ModernBERT-base` data scaling across all `10` `shared__*` heads at `0.50` + rare-mark calibrated `t_oof`, fixed-mode `delta_best`, `PR-AUC`/`ROC-AUC` vs audited `MV-75`.
  2. `mv75_3x_subset_vs_mv76` (`24` docs / `3,633` sents, seed `88100`): paired `MV-88` (`5×` fast `ModernBERT-base` `149M`) minus audited `MV-76` (`3×` slow `ModernBERT-large` `395M`) across all `10` `shared__*` heads at `0.50` + rare-mark `PR-AUC`/`ROC-AUC` (`G-04` fast-vs-slow backbone-gap test).
  3. `mv67_subset_scaling_curve` (`14` docs / `1,212` sents, seed `88200`): paired `MV-88` minus `MV-69` (`1×`), `MV-74` (`2×`), `MV-75` (`3×` base), and `MV-76` (`3×` large).
  4. `mv78_subset_vs_mv82` (`9` docs / `2,404` sents, seed `88300`): paired `MV-88` CV minus audited `MV-82` zero-shot `MV-75` (`vs_mv82_mv75`) AND minus `MV-82` zero-shot `MV-76` (`vs_mv82_mv76`) across all `10` `shared__*` heads.
  5. `pooled_5x_full_calibration` (`24` docs / `6,037` sents, role seed `88100`, marks seed `88400`): full `5×` `shared__role` + strict nested-CV per-mark threshold calibration (`T = {0.050, 0.075, ..., 0.900}`) on all `9` marks with `PR-AUC`, `ROC-AUC`, `Brier`, `ECE`, and paired `delta_oof_vs_050`.
  6. Optional `mv84_5x_large_parity` diagnostic (ONLY computed if `--mv84-dir` is passed and contains valid `predictions.json` at Step 2 time; NEVER enters `evaluate_verdicts`): paired `MV-88` (`5×` base `149M`) minus `MV-84` (`5×` large `395M`) on full `6,037` sents (`24` docs, seed `88100`) across all `10` `shared__*` heads.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, pinned strictly to audited `MV-75`, `MV-76`, `MV-82`):**
  - `non_regression_safe`: on `mv75_3x_subset_vs_mv75`, `shared__role` `delta_ci_hi >= -0.02` AND zero of the `7` `PASSING_MARKS` drop below `0.60` or have `delta_ci_hi < -0.02`.
  - **`scaling_verdict`:**
    - `base_scales_beyond_3x`: `shared_train_floor.ok` AND `non_regression_safe` AND (`mv75_3x_vs_mv75_role_ci_lo > 0.0` OR `>= 3` of `9` marks have `mv75_3x_vs_mv75_050_ci_lo > 0.0` OR (`mv78_vs_mv82_mv75_role_ci_lo > 0.0` AND `mv75_3x_vs_mv75_role_delta >= 0.0`)).
    - `base_matches_3x_with_rare_or_calibrated_gain`: not above, AND `shared_train_floor.ok` AND `non_regression_safe` AND (`boosted_pr_auc_vs_mv75_ci_lo > 0.0` OR `scope_pr_auc_vs_mv75_ci_lo > 0.0` OR `>= 1` passing mark has `oof_vs_050_ci_lo > 0.0` on full `5×`).
    - `base_no_gain_over_3x_or_regressed`: otherwise.
  - **`fast_vs_3x_large_verdict` (`G-04` fast-layer backbone gap):**
    - `base_5x_matches_or_beats_large_3x`: `shared_train_floor.ok` AND `mv75_3x_vs_mv76_role_ci_lo >= -0.02` AND `mv75_3x_vs_mv76_role_delta >= -0.02` AND zero of the `7` `PASSING_MARKS` have `mv75_3x_vs_mv76_050_ci_hi < -0.02`.
    - `base_5x_narrows_but_trails_large_3x`: not above, AND `shared_train_floor.ok` AND `mv75_3x_vs_mv75_role_delta > 0.0` AND `mv75_3x_vs_mv76_role_delta < 0.0`.
    - `large_3x_still_beats_base_5x`: otherwise.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `895e69c837` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation (`f64c9162d6c79a43ae90b5afa814bb3029e6d930`) |
| Targeted unit tests (green) | `15a2d72fa1` | `cpu:2` | 2 | 0 | `5` tests OK, `0` skips (`3.147 s`; `4356784a01498d31b4ba26a513096c196958e019`) |
| Step 1 `freeze` | `239af13be0` | `cpu:2` | 2 | 0 | `0` fits, `0` LLM requests, `$0.00` USD, strictly `7` private files, byte-identical to `mv84-r313/` |
| Real-data archived-plan & `mv82` smoke | `f4ab5cbbc6` | `cpu:2` | 2 | 0 | `mv69`/`mv74`/`mv75`/`mv76` plans + `mv82` (`mv75`/`mv76` `.npz`) verified read-only |

## Pinned Hashes (sha256)

- **`ModernBERT-base` snapshot (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`):**
  - `config.json`: `1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f`
  - `model.safetensors`: `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9`
  - `special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Private `output/moves/mv88-r313/sections_compat.jsonl` (byte-identical to `mv84-r313/`):** `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
- **Private `output/moves/mv88-r313/report_compat.json` (byte-identical to `mv84-r313/`):** `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
- **Private `output/moves/mv88-r313/table_compat.jsonl` (byte-identical to `mv84-r313/`):** `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
- **Private `output/moves/mv88-r313/slice_map.json` (byte-identical to `mv84-r313/`):** `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
- **Private `output/moves/mv88-r313/config.json`:** `369cd224693ea1b3c1e75c10c76c568cc5370cee0a105117029970688597e6f9`
- **Private `output/moves/mv88-r313/plan.json`:** `d2b6adf6cb8f38a64d553cefbd2e89017d8227faec24f83de5017c609e91baa6`
- **Private `output/moves/mv88-r313/freeze.json`:** `7e8f6e5ca7fd9c3a80da69d453c8762acd35e7b1dd417d3f24017c2ff4949a2e`
- **Plan `token_ids_sha256` (identical to `mv84-r313/`):** `599a7ef4144ba61bd07e6a58281393b55b28a1d07d09baacc9fdfecf44496c78`
- **Plan `targets_sha256` (identical to `mv84-r313/`):** `6bb3c423dc4bffff4fb2a747709c4d956a46c8d2368e1e93387f2f747090c0af`
- **Tracked `experiments/preregistration/d112_pooled_5x_base_rehearsal.json`:** `d46ca3cc4dadd27c8631831a59ac123917a1a988cb7f0fc2f2b3afdcf87c0428`
- **Module `experiments/d112_pooled_5x_base_rehearsal.py`:** `eb75e7d7e6e54c64de9be2f410eee81414790c082635a36b55d816d33e6fde89`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1a. Parallel RTX 3090 fits: folds 0, 1, 2 (9 base shared fits; up to 18 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 90m -n "embed-write MV-88 fit folds 0 1 2" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv88-r313 --folds 0 1 2

# 1b. Parallel RTX 3090 fits: folds 3, 4 (6 base shared fits; up to 12 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 75m -n "embed-write MV-88 fit folds 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv88-r313 --folds 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m -n "embed-write MV-88 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv88-r313

# 3. Read pooled 5x held-out kappas and CIs
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-88 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv88-r313

# 4. Shared train-floor check + 5 required comparisons (+ optional --mv84-dir) + verdicts
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-88 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_5x_base_rehearsal compare \
  --out /work/embed-write/output/moves/mv88-r313 \
  --write /work/embed-write/output/moves/mv88-r313/compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-88 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv88-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv88-r313/bundle-fold0

# 6. Live scoring & bit-exact parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m -n "embed-write MV-88 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv88-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv88-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv88-r313/serve-preds-fold0.jsonl --device cuda
```

## Residuals

- **Step 1 only (zero fits):** No GPU training, held-out predictions, paired comparisons, or fold-0 serving bundle parity have been executed yet; all are deferred to MV-88 Step 2 after independent D-034 review and merge.
- **Unwired in product code by design:** `experiments/d112_pooled_5x_base_rehearsal.py` is CLI-only and unwired from product code until MV-46 / G-01 / G-04 pass.
- **Provisional LLM-built labels:** All labels come from two local LLMs (D-112); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
