# MV-79 · D-112 `3x` pooled nested-CV binary-mark threshold calibration on audited MV-75 & MV-76: Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional** analysis over D-023-audited **MV-75** (`ModernBERT-base`, PR #1514) and **MV-76** (`ModernBERT-large`, PR #1517) stored predictions (`24` non-MV-33 discovery documents, `3,633` zero-overlap sentences, `5` verbatim document folds; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 performed **zero real-data calibration scores or probability reads** (`predictions.npz` hashed as raw bytes only, never opened via `np.load`), **zero GPU fits**, **zero model requests**, and **`$0.00` USD** cloud spend (D-034 review-gated freeze).

- **Row & lane:** MV-79 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A442` (2026-12-16).
- **Module & tests:** `experiments/d112_mark_threshold_calibration.py` (`binary_kappa`, `select_threshold`, `nested_cv_calibrate`, `paired_bootstrap_kappa`, `classification_metrics`, `roc_auc_score`, `average_precision_score`, `brier_score`, `expected_calibration_error`, `classify_rare_mark`, `classify_passing_marks`, `verify_inputs`, `freeze`, `verify_freeze`, `run`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_mark_threshold_calibration.py` (`10` tests, `0` skips; initial TDD red commit `78ef6037b09fa6d44aac1caab2372c72450eaee3` under `gq` lease `18154f38dd`, repair TDD red under `gq` lease `5636d04fe9`, repair green under `gq` lease `cabc074fbd`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_3x*_rehearsal.py`, and all `mv75-r313/` & `mv76-r313/` artifacts unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mark_threshold_calibration.json` (aggregate counts, frozen method, 35-point threshold grid, tie-breaking rule, paired bootstrap seeds, decision rules, Step 2 commands, and SHA-256 hashes only; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv79-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `0` calibration outputs).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `8c1c8f7cd1` (`cpu:2`, thread cap `2`), exit `0`, `predictions_npz_loaded = false`, `calibration_scores_computed = 0`, `fits_run = 0`, `requests_sent = 0`, `$0.00` USD; `verify-freeze` under `gq` lease `145a6b0997` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Motivation

Audited **MV-75** (`ModernBERT-base`, PR #1514) and **MV-76** (`ModernBERT-large`, PR #1517) cleared the `0.60` Cohen's kappa bar on `8/10` active heads (`role` plus `7/9` binary marks), leaving only two rare binary marks below bar at the hard-coded `0.50` probability threshold:

- `scope_or_limitation` (`152` agreed positives / `3,385` agreed sentences, `4.49%` prevalence): `0.1639` on MV-75, `0.1850` on MV-76.
- `boosted` (`35` agreed positives / `3,567` agreed sentences, `0.98%` prevalence): `0.0000` on both MV-75 and MV-76.

MV-79 tests — with zero retraining, zero data leakage, `$0.00` USD, and pure CPU — whether strict nested out-of-fold per-mark threshold calibration on the stored audited `predictions.npz` recovers `scope_or_limitation` and `boosted` without regressing any of the `7` already-passing marks, informing before `5x` pooled training whether per-head serving thresholds in `move_tagger_serve` suffice or whether `pos_weight` retraining is needed.

## Step 2 Precondition (Mandatory Before Any Real-Data Calibration Run)

MV-79 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen Method (D-034)

- **Upstream audited inputs (`2` runs, identical `24` docs / `5` document folds / `3,633` eval sentences / `9` binary marks):**
  - `mv75` (`ModernBERT-base`, `/work/embed-write/output/moves/mv75-r313`)
  - `mv76` (`ModernBERT-large`, `/work/embed-write/output/moves/mv76-r313`)
  - Verified identical `table_compat.jsonl` SHA-256, `slice_map.json` SHA-256 (`mv67`: `1,212`, `mv64`: `1,220`, `mv73`: `1,201`), `plan.json` `targets_sha256`, `folds = 5`, `documents = 24`, `eval_sentences = 3,633`, `marks` order, and `predictions.json` `complete == true` with empty `short` / `nonfinite`.
- **Nested-CV out-of-fold threshold selection:**
  - For each run (`mv75`, `mv76`), each of the `9` binary marks `h` in canonical order (`hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`), and each held-out test fold `k in {0, 1, 2, 3, 4}`:
    - Select threshold `t_{h,k}` on the **4 training folds (`fold != k`) ONLY** by maximizing Cohen's kappa on agreed non-null eval rows over the fixed deterministic `35`-point grid `T = [round(0.05 + 0.025 * i, 4) for i in range(35)]` (`0.050, 0.075, 0.100, ..., 0.900`).
    - **Deterministic tie-breaking:** among all `t in T` achieving finite Cohen's kappa within `1e-12` of the training-fold maximum, choose smallest `abs(t - 0.50)`, then largest `t`. If all thresholds yield `NaN` kappa on the training folds, fall back to `0.50`.
    - Apply `t_{h,k}` strictly out-of-fold to held-out fold `k`: `pred_oof = (p_yes >= t_{h,k})`, assembling the full out-of-fold binary predictions without any fold-`k` probability or target ever influencing `t_{h,k}`.
- **Baseline & audited parity sanity check:**
  - `pred_050` uses `move_tagger_multi._predicted_classes(mean_probs, ('no', 'yes'))`, matching audited `results.json`.
  - In `run`, `kappa_050` MUST reproduce audited `results.json['heads'][mark]['arms']['shared']['figure']` within `1e-12` for all `9` marks on both `mv75` and `mv76`, failing closed otherwise.
- **Paired document-cluster bootstrap (`2,000` draws):**
  - Resamples the `24` documents with replacement using `move_tagger_multi._bootstrap_ci` (`np.random.default_rng(seed)`, `method='linear'` 2.5/97.5 percentiles) on identical draws for `t_oof` and `0.50`.
  - Pooled seeds: `seed = 79100 + h_idx` for `mv75`, `seed = 79200 + h_idx` for `mv76` (`h_idx in 0..8`).
  - Per-slice (`mv67`, `mv64`, `mv73`) paired diagnostics use the already-computed out-of-fold predictions (no per-slice refitting) with disjoint seeds `base_seed + offset + h_idx` (`mv67: +10`, `mv64: +20`, `mv73: +30`).
- **Reported metrics:** `kappa_050` (+ 95% CI), `kappa_oof` (+ 95% CI), `delta = kappa_oof - kappa_050` (+ 95% CI), `precision` / `recall` / `f1` (`zero_division = 0.0`) and confusion counts at `0.50` vs `t_oof`, threshold-free `roc_auc` (exact average-rank Mann-Whitney U), `pr_auc` (exact step-function average precision with tie grouping), `brier`, `10`-bin equal-width `ece` on `[0.0, 1.0]`, per-fold threshold stability (`values`, `mean`, `std_ddof0`, `min`, `max`), and per-slice paired diagnostics.
- **Pre-registered decision rules (provisional, informs `MV-46` / `move_tagger_serve`):**
  - Per rare mark (`scope_or_limitation`, `boosted`):
    - `"threshold calibration recovers mark"` if `kappa_oof >= 0.60` AND `delta_ci_lo > 0.0`
    - `"partial gain, still below bar"` if `delta_ci_lo > 0.0` AND `kappa_oof < 0.60`
    - `"threshold calibration does not recover mark"` otherwise.
  - Across the `7` already-passing marks (`hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`):
    - `"safe across passing marks"` if zero passing marks drop below `0.60` (`kappa_oof >= 0.60` for all `7`) AND zero passing marks have `delta_ci_hi < -0.02`; otherwise `"regression detected on passing marks"`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`78ef6037b09f`) | `18154f38dd` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Repair TDD red (`A442-2`) | `5636d04fe9` | `cpu:2` | 2 | 1 | Intended 2 failures + 1 error on non-eval context sentences, float64 tie-break, and `slice_map.json` key alignment |
| Targeted unit tests (green) | `cabc074fbd` | `cpu:2` | 2 | 0 | `10` tests OK, `0` skipped (`0.938 s`) |
| Step 1 `freeze` | `8c1c8f7cd1` | `cpu:2` | 2 | 0 | `0` real-data reads (`predictions_npz_loaded = false`), `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` | `145a6b0997` | `cpu:2` | 2 | 0 | `ok = true`, all 12 upstream hashes + 1-to-1 `slice_map.json` eval key alignment + freeze + prereg + code hashes verified |

## Pinned Hashes (sha256)

- **Upstream `mv75-r313` (`ModernBERT-base`, audited PR #1514):**
  - `plan.json`: `f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e`
  - `predictions.npz`: `f04f4ce56100b52eea72f876616c4663075f654040006c1d3c04a2b658b8d034`
  - `predictions.json`: `5fd381c77aa179e8ba0f422d1b13e47bcf3b8f9058412521ab5b41dfd25d346f`
  - `table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
  - `slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
  - `results.json`: `9afefbeb4f1dee22d9eea4805d7b2553a56a9877aad5afd3a8966bf0e93a6edc`
- **Upstream `mv76-r313` (`ModernBERT-large`, audited PR #1517):**
  - `plan.json`: `7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137`
  - `predictions.npz`: `953889f4c55d26aa885d51e3705255dc43614243cffb85fb08ee630d82478414`
  - `predictions.json`: `1af56881d298503a837d00c1db35e3e8c69a7d441687a4e0657797d66ec45b46`
  - `table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
  - `slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
  - `results.json`: `e9c11ef3a8d2e51ca051ba12cb900711e2a6e2dc4e65a650229671feeafaa767`
- **MV-79 Step 1 freeze & code artifacts:**
  - Private `/work/embed-write/output/moves/mv79-r313/freeze.json`: `dd33115a95be16fc0c5b22cc1a396db7a74ed16216c400fdefa9af035576798d`
  - Tracked `experiments/preregistration/d112_mark_threshold_calibration.json`: `dfec9ddab0916917a546d2e216f1f3e0f127e2e99cff5737228e3d50d9cfa0a4`
  - Module `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - Dependency `experiments/move_tagger_multi.py`: `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
  - Dependency `experiments/moves_inventory.py`: `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-79 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mark_threshold_calibration verify-freeze \
  --out /work/embed-write/output/moves/mv79-r313 \
  --record experiments/preregistration/d112_mark_threshold_calibration.json

# 2. Run strict nested-CV binary-mark threshold calibration on audited MV-75 & MV-76
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-79 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mark_threshold_calibration run \
  --out /work/embed-write/output/moves/mv79-r313 \
  --record experiments/preregistration/d112_mark_threshold_calibration.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mark_threshold_calibration.py` is CLI-only and unwired in product code until MV-46 / G-01 / G-04 pass.
- **Step 1 only:** Zero real-data calibration scores computed in this PR (`predictions.npz` never opened via `np.load`); Step 2 (`run`, `docs/discovery/d112-mark-threshold-calibration-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Provisional / LLM-built:** Carries zero expert/operator judgment and decides nothing for MV-33, MV-43, MV-44, or MV-46.
