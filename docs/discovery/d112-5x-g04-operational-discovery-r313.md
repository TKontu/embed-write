# MV-90 · D-112 5× MV-84 Full 10-Head G-04.2 / G-04.4 / LY-03 / LY-07 Operational Discovery: Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-115, D-034, D-039):** This is a strictly **LLM-built / provisional** D-112 `5×` `MV-84` full `10`-head `G-04.2` / `G-04.4` / `LY-03` / `LY-07` operational disagreement, calibration, selective-triage, and `K=1` vs `K=3` live-latency discovery on D-023-audited **MV-84** (`5×` `ModernBERT-large` `395M`, `6,037` zero-overlap sentences across `24` non-MV-33 discovery documents, `327` sections, `5` verbatim folds; PR #1549) and paired **MV-76** (`3×` `ModernBERT-large` `395M`, `3,633` sentences across `24` documents, `160` sections; PR #1517). It is **NOT** a `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label or prediction reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-90 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A475` (2026-12-16).
- **Module & tests:** `experiments/d112_5x_g04_operational_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `visibility_band`, `per_role_visibility_metrics`, `evaluate_binary_mark_visibility`, `fit_binary_scalar_temperature`, `fit_binary_temperature_oof`, `apply_binary_temperature`, `apply_binary_fold_temperatures`, `binary_calibration_metrics`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-04` passes), `tests/test_d112_5x_g04_operational_discovery.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `a26ee70a04d97fbd297f0ee3bc1e88d105dfb303` under `gq` lease `bd873f070c`, green run under `gq` lease `cd9bebc86f`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_5x_g04_operational_discovery.json` (aggregate structural counts, 9-class role vocabulary, 9-mark vocabulary, calibration/triage/visibility/bootstrap parameters, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests only; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label or prediction summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv90-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `5a77e28518` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-115)

MV-90 extends audited `MV-89` (`3×` role-only) to audited **`5×` `MV-84`** across **all `10` active heads (`role` + all `9` binary `marks`)** and pairs directly against audited `3×` `MV-76` on the exact aligned `3,633`-sentence `mv75_3x_subset`, advancing `G-04.2`, `G-04.4`, `LY-01`, `LY-03`, and `LY-07`:
1. **Block 1 (`G-04.2` / `LY-07` Visibility Audit on Full `5×` `MV-84`):** overall `role` error rate (`1 - acc`), per-role fast-vs-slow disagreement (`1 - recall_r` and `1 - precision_r` with supports `n_true` / `n_pred` for all `8` substantive roles + `other`/outside), and all `9` binary marks at default `0.50` AND nested-CV OOF `t_oof` (`35`-point grid `0.050..0.900` step `0.025`, maximizing binary κ strictly on `fold != k`), mapped explicitly to `G-04` / `LY-07` visibility bands (`<= 0.10` `show_provisional`, `(0.10, 0.30]` `cautious`, `> 0.30` `hide_provisional`).
2. **Block 2 (`G-04.4` / `LY-03` Full `10`-Head OOF Calibration & Selective Triage + Paired `5×` vs `3×`):** safeguarded 1D convex Newton-bisection scalar OOF temperature scaling (`u = log(T) ∈ [-3.0, 3.0]`, `|g| <= 1e-12`, fit strictly on `fold != k`) for multiclass `role` AND each binary `mark` (`logit(clip(p, 1e-12, 1-1e-12)) / T_k`), raw vs scaled `10`-bin `ECE`, `NLL`, `Brier`, `error_auroc`, `error_pr_auc`, tie-aware `AURC` / `AURC_oracle` / `E-AURC`, risk-coverage (`cov ∈ {0.50, 0.60, 0.70, 0.80, 0.90, 1.00}`), and OOF `g04_10pct_policy` (`<= 0.10` training accepted error), PLUS paired `MV-84 (5×) - MV-76 (3×)` on aligned `3,633`-sentence `mv75_3x_subset` (`24` docs; each system uses its own strictly leakage-free `fold != k` OOF `T_k` and `tau_k`).
3. **Block 3 (`K=1` Single-Seed vs `K=3` Ensemble Live-Editor Trade-Off on Full `5×` `MV-84`, `LY-01`):** from `MV-84`'s stored `(3, N, C)` per-seed probabilities, paired `seed_0 - K=3` and equal-weight 3-seed mean `k1_mean - K=3` (each single seed with its own leakage-free `fold != k` OOF `T_k` and `tau_k`) across `role κ`, `role error_auroc`, `role nll_scaled`, `role ece_scaled`, `role aurc`, `role g04_10pct_coverage`, `role kappa@0.70`, and all `9` marks `kappa_050` + `nll_scaled`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `15` pinned upstream files across `mv84-r313`, `mv76-r313`, and `mv75-r313` as raw bytes only, verify structural `(doc, section, sentence, fold)` alignment and `slice_map.json` `3×` parity without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field, and never call `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`).

## Verified Structural Counts (Exact `3×` Alignment, Zero Fold Leakage)

| Split | Docs | Sections | Eval Sentences | Fold Sentence Counts (`0 / 1 / 2 / 3 / 4`) |
| --- | ---: | ---: | ---: | --- |
| `MV-84` (`5×` full) | 24 | 327 | 6,037 | `1,252 / 1,596 / 917 / 1,252 / 1,020` (`5 / 5 / 5 / 4 / 5` docs) |
| `MV-76` (`mv75_3x_subset`) | 24 | 160 | 3,633 | `669 / 957 / 831 / 606 / 570` (`5 / 5 / 5 / 4 / 5` docs) |
| **Alignment** | **24** (aligned) | — | **3,633** (exact join) | `0` document fold leakage; `slice_map.json` `mv75_3x` parity verified |

- **Zero MV-33 overlap:** `0` document overlap with `MV-33` (`7` MV-33 docs checked on disk).
- **Exact table parity:** `mv76-r313/table_compat.jsonl` and `mv75-r313/table_compat.jsonl` have identical SHA-256 (`3ea64166...`).
- **Pinned 9-class role vocabulary:** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, `other`.
- **Pinned 9 binary marks:** `hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse` (`7` passing marks = all marks except `boosted` and `scope_or_limitation`).

## Frozen Mathematical Protocol & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws, `24` docs, linear quantiles `[0.025, 0.975]`, `n_valid_draws` recorded):**
  - `FULL_BOOT_SEED = 90100` (full `5×` `MV-84` Blocks 1 & 2)
  - `PAIRED_3X_BOOT_SEED = 90200` (paired `MV-84 - MV-76` on aligned `3,633`-sent `mv75_3x_subset`)
  - `K1_VS_K3_BOOT_SEED = 90300` (paired `K=1` vs `K=3` on full `5×` `MV-84`)
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`):**
  1. `scaling_triage_verdict` (paired `MV-84 - MV-76` on `mv75_3x_subset` `role` `max_prob`):
     - `"5x_improves_triage_over_3x"`: `delta_g04_10pct_coverage_ci_lo > 0.0` AND `delta_aurc_ci_hi < 0.0`.
     - `"5x_hurts_triage_vs_3x"`: `delta_g04_10pct_coverage_ci_hi < 0.0` OR `delta_aurc_ci_lo > 0.0`.
     - `"5x_triage_comparable_or_mixed"`: otherwise.
  2. `visibility_band_verdict` (full `5×` `MV-84` `role` + `7` passing marks overall `1 - acc` at `0.50`):
     - `"all_passing_heads_within_g04_bounds"`: `role_err <= 0.30` AND `all(m_err <= 0.10 for m in 7 passing marks)`.
     - `"some_passing_heads_need_triage"`: `role_err <= 0.30` AND `all(m_err <= 0.30 for m in 7 passing marks)`.
     - `"head_exceeds_g04_hide_bar"`: otherwise.
  3. `mark_calibration_verdict` (full `5×` `MV-84`, `7` passing marks OOF `delta_nll = scaled - raw`):
     - `"temp_scaling_improves_passing_marks"`: `>= 5` of `7` passing marks have `delta_nll_ci_hi < 0.0` AND `0` have `delta_nll_ci_lo > 0.0`.
     - `"temp_scaling_hurts_passing_marks"`: any of `7` passing marks has `delta_nll_ci_lo > 0.0`.
     - `"temp_scaling_neutral_or_mixed_on_marks"`: otherwise.
  4. `single_seed_viability_verdict` (full `5×` `MV-84`, `k1_mean - k3` paired):
     - `"single_seed_viable_for_live_budget"`: `delta_role_kappa_ci_lo >= -0.02` AND `delta_g04_10pct_coverage_ci_lo >= -0.05` AND `all(m_delta_kappa_ci_lo >= -0.02 for m in 7 passing marks)`.
     - `"ensemble_required_for_quality"`: `delta_role_kappa_ci_hi < -0.02` OR `delta_g04_10pct_coverage_ci_hi < -0.05`.
     - `"single_seed_tradeoff_uncertain"`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label or `.npz` Read)

MV-90 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`a26ee70a04d9`) | `bd873f070c` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `cd9bebc86f` | `cpu:2` | 2 | 0 | `7` tests OK, `0` skipped (`2.180 s`) |
| Step 1 `freeze` + `verify-freeze` | `5a77e28518` | `cpu:2` | 2 | 0 | `0` label/pred reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`), `ok = true` |

## Pinned Hashes (sha256)

- **MV-90 Step 1 private file (`/work/embed-write/output/moves/mv90-r313/`):**
  - `freeze.json`: `3f4a607dd5969b95b54ee18fc768481ccb83db243115ffc629c9360dfb051183`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_5x_g04_operational_discovery.json`: `08ede54fe075c944ec9e17bdf10f4c55f232b0576b504e412e9126486261eb67`
  - `experiments/d112_5x_g04_operational_discovery.py`: `9fdada8be60b27cc3c5ccff2a6a33b90e51a44f222d8d92e84f236b83fef6e96`
  - `experiments/d112_confidence_triage_discovery.py`: `be46e04fbe48ed598bd40e128d92c72f1f9e39c3056f5d1df4337ebb82f6ef95`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv76`, `mv75`):** all `15` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_5x_g04_operational_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-90 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_g04_operational_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv90-r313 \
  --record experiments/preregistration/d112_5x_g04_operational_discovery.json

# 2. Execute Step 2 full 10-head operational discovery (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-90 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_g04_operational_discovery run \
  --out /work/embed-write/output/moves/mv90-r313 \
  --record experiments/preregistration/d112_5x_g04_operational_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_5x_g04_operational_discovery.py` is CLI-only and unwired in product code until `G-04` passes.
- **Step 1 only:** Zero real-data label reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-5x-g04-operational-discovery-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Provisional / LLM-built:** NOT a `G-04` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
