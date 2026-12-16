# MV-89 · D-112 v3 G-04.4 / LY-03 Fast-Layer Role Confidence Calibration & Selective-Triage Discovery: Step 1 D-034 freeze

> **Disclaimer (D-110, D-111, D-112, D-034, D-039):** This is a strictly **LLM-built / provisional** D-112 v3 `G-04.4` / `LY-03` fast-layer role confidence calibration & selective-triage discovery on D-023-audited **MV-75** (`ModernBERT-base` `149M`, `3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, `3,633` sentences; PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation; PR #1529). It is **NOT** a `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label or prediction reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-89 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A471` (2026-12-16).
- **Module & tests:** `experiments/d112_confidence_triage_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `compute_confidence_scores`, `fit_scalar_temperature`, `fit_temperature_oof`, `apply_temperature`, `apply_fold_temperatures`, `calibration_metrics`, `error_detection_metrics`, `aurc_and_eaurc`, `evaluate_selective_triage`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-04` passes), `tests/test_d112_confidence_triage_discovery.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `4c58ede289a8837af1f78fb8ce9cdb1a50aad491` under `gq` lease `14a010e1a2`, green run under `gq` lease `b6884524c5`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_confidence_triage_discovery.json` (aggregate structural counts, 9-class role vocabulary, scorer/coverage/Newton/bootstrap parameters, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests only; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label or prediction summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv89-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `afb593835b` (`cpu:2`, thread cap `2`), exit `0`; `verify-freeze` under `gq` lease `19e1b97b05` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039)

MV-89 directly advances `G-04.4` ("Confidence calibration of the fast layer: is low confidence where the disagreements are?") and `LY-03` ("only sentences below a confidence cutoff go to the slow layer") by testing:
1. **Error-detection discrimination (`G-04.4`):** whether low fast-layer `shared__role` confidence (`max_prob`, `margin`, `neg_entropy`, `neg_seed_js`) reliably flags fast-vs-slow disagreements (`error_auroc`, `error_pr_auc`), plus paired `delta_auroc_vs_max_prob` for the three alternative scorers.
2. **Leakage-free OOF temperature scaling:** whether a single scalar temperature `T_k > 0` fit strictly on `MV-75`/`MV-76` training folds `!= k` improves `10`-bin `ECE`, multiclass `NLL`, and multiclass `Brier` out-of-fold in `3×` CV and zero-shot externally on unseen `MV-82`/`MV-78`.
3. **Leakage-free OOF selective triage (`LY-03` & `G-04` `<= 10%` policy):** whether deferring lowest-confidence sentences using cutoffs `tau_k(cov)` learned strictly on training folds `!= k` (`cov ∈ {0.50, 0.60, 0.70, 0.80, 0.90, 1.00}` plus `g04_10pct_policy` targeting `<= 10%` disagreement) lifts accepted-set accuracy and Cohen's kappa (`AURC`, `AURC_oracle`, `E-AURC`, `delta_kappa_selective`) both in CV and externally.
4. **Backbone & secondary diagnostics:** paired `MV-76` minus `MV-75` calibration/triage comparisons (`error_auroc`, `ece_scaled`, `nll_scaled`, `aurc`, `err_accepted@0.70`, `kappa_accepted@0.70`, `err_accepted@0.80`, `kappa_accepted@0.80`), and secondary `llm_disagreement_auroc` (whether fast-layer low confidence also predicts when the two slow-layer LLM readers themselves disagreed).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `20` pinned upstream files across `mv75-r313`, `mv76-r313`, `mv78-r313`, and `mv82-r313` (all `17` files from `d112_placement_discovery.py` plus `mv75/predictions.json`, `mv75/predictions.npz`, and `mv82/mv75_predictions.npz` so every `.npz` loaded in Step 2 is hash-pinned fail-closed) as raw bytes only, verify structural index/fold/overlap alignment without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field, and never call `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`, which both poisons `numpy.load` and strips all label fields from `table_compat.jsonl`).

## Verified Structural Counts (Zero Overlap, 9/9 Fold Alignment)

| Split | Docs | Sections | Eval Sentences | Context Sentences | Fold Sentence Counts (`0 / 1 / 2 / 3 / 4`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `MV-75` (`3x` CV bank) | 24 | 160 | 3,633 | 4,724 | `669 / 957 / 831 / 606 / 570` (`5 / 5 / 5 / 4 / 5` docs) |
| `MV-82` (`MV-78` external) | 9 | 180 | 2,404 | 3,601 | `583 / 639 / 86 / 646 / 450` (`2 / 2 / 2 / 1 / 2` docs) |
| **Combined** | **24** (unique) | **340** | **6,037** | **8,325** | Zero overlap; `9/9` verbatim `mv75_fold` alignment |

- **Zero overlap:** `0` sentence-key `(doc, section, sentence)` overlap between `mv75-r313/table_compat.jsonl` and `mv82-r313/table_compat.jsonl`; `0` document overlap with `MV-33` (`7` MV-33 docs checked on disk + `mv78-r313/freeze.json` `slice.exclusions` verified `0`).
- **9/9 verbatim fold alignment:** Every `MV-82` (`MV-78`) document belongs to its exact `MV-75` fold `k ∈ {0..4}` (`0` document fold leakage).
- **Pinned 9-class role vocabulary (`mv75`/`mv76` `plan.json`):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, `other`.

## Frozen Mathematical Protocol & Verdicts (D-034)

- **Input validation (`Step 2`):** Load `shared__role` `(K = 3, N, 9)` float64 arrays from `mv75-r313/predictions.npz`, `mv76-r313/predictions.npz` (with `use_slice=True` eval-index slicing matching `d112_placement_discovery.py`), `mv82-r313/mv75_predictions.npz`, and `mv82-r313/mv76_predictions.npz`. Assert exact shape `(3, N, 9)`, all finite, values in `[0, 1]`, and row sums within `1e-5` of `1.0`. Compute ensemble mean `p_bar = mean_k p_k` and `y_hat = argmax_c p_bar[c]`. Primary population: agreed-role sentences (`y_true ∈ {0..8}`), `correct = (y_hat == y_true)`, `error = 1 - correct`.
- **Four zero-extra-training confidence scorers (all in `[0, 1]`, `0 * log 0 = 0`):**
  1. `max_prob = max_c p_bar[c]`
  2. `margin = p_bar_(1) - p_bar_(2)`
  3. `neg_entropy = 1 - H(p_bar) / log(9)`
  4. `neg_seed_js = 1 - max(0, H(p_bar) - mean_k H(p_k)) / log(9)`
- **Leakage-free OOF temperature scaling (pure `numpy` safeguarded 1D Newton-bisection):**
  - `logits = log(clip(p_bar, 1e-12, 1.0))`.
  - For each fold `k ∈ {0..4}`, on agreed-role CV sentences with `fold != k`, minimize mean multiclass NLL over `u = log(T) ∈ [-3.0, 3.0]` via safeguarded 1D Newton-bisection on `g(u) = dL/du = mean_i [z_{i, y_i} - E_{q_i}[z_i]]` with `h(u) = mean_i Var_{q_i}(z_i) - g(u)` (`z = logits * exp(-u)`, `q = softmax(z)`), converging to `|g(u^*)| <= 1e-12` on interior optima or exact boundary clamping at `u ∈ {-3.0, +3.0}`.
  - Apply `T_k = exp(u_k^*)` strictly out-of-fold to CV fold `k` and unseen `MV-82` docs in `mv75_fold = k`.
  - Evaluate `raw` vs `oof_temp_scaled` `10`-bin `ECE`, multiclass `NLL` (nats), and multiclass `Brier` (`sum_c (p_c - 1_{c=y})^2`), plus paired `delta = scaled - raw`.
- **Error detection (`G-04.4`) & secondary LLM-disagreement diagnostic:**
  - Exact tie-aware weighted Mann-Whitney `error_auroc` and exact tie-aware step-function `error_pr_auc` using `-score` to predict `error = 1`, plus paired `delta_auroc_vs_max_prob` for `margin`, `neg_entropy`, and `neg_seed_js`.
  - Secondary `llm_disagreement_triage` on ALL eval sentences (`3,633` CV / `2,404` external): `llm_disagreement_auroc` & `llm_disagreement_pr_auc` of `-score` predicting `y_true is None`.
- **Leakage-free OOF selective triage (`LY-03` & `G-04` `<= 10%` policy):**
  - For each scorer and target `cov ∈ {0.50, 0.60, 0.70, 0.80, 0.90, 1.00}`, fit `tau_k(cov) = -inf` (if `cov == 1.00`) else `quantile(train_scores, 1 - cov, method='linear')` strictly on agreed-role CV sentences with `fold != k`; accept held-out sentences with `score >= tau_k(cov)`.
  - For `g04_10pct_policy`, on `fold != k` select the smallest `tau` among unique training scores whose accepted set `{score >= tau}` has training `err_accepted <= 0.10` (`+inf` if none), and evaluate strictly OOF on CV fold `k` and unseen `MV-82` fold `k`.
  - Report `realized_coverage`, `escalation_rate`, `acc_accepted`, `err_accepted`, `kappa_accepted`, `delta_kappa_selective = kappa_accepted - kappa_all`, plus exact discrete-`N` tie-aware `AURC`, `AURC_oracle`, and `E-AURC = AURC - AURC_oracle` (exact expectation over uniform random tie-breaking within tied-score blocks).
- **Whole-document cluster bootstrap (`2,000` draws, linear quantiles `[0.025, 0.975]`, degenerate draws omitted with `n_valid_draws` recorded):** `MV75_BOOT_SEED = 89100` (`24` docs), `MV82_BOOT_SEED = 89200` (`9` docs), shared across `MV-75` and `MV-76` for exact paired `MV-76 - MV-75` CIs.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, primary on `MV-76` `shared__role` `max_prob`):**
  1. `error_detection_verdict`:
     - `"confidence_flags_disagreements_strongly"`: `mv76_cv_error_auroc_ci_lo >= 0.75` AND `mv76_ext_error_auroc >= 0.75`.
     - `"confidence_flags_disagreements_moderately"`: not above AND `mv76_cv_error_auroc_ci_lo > 0.60` AND `mv76_ext_error_auroc > 0.60`.
     - `"confidence_weak_or_uninformative"`: otherwise.
  2. `temp_scaling_verdict`:
     - `"temp_scaling_improves_calibration"`: `mv76_cv_delta_nll_ci_hi < 0.0` AND `mv76_ext_delta_nll < 0.0`.
     - `"temp_scaling_hurts_calibration"`: not above AND `mv76_cv_delta_nll_ci_lo > 0.0`.
     - `"temp_scaling_neutral_or_mixed"`: otherwise.
  3. `selective_triage_verdict` (`cov = 0.70` OOF cutoff):
     - `"triage_lifts_accepted_quality_externally"`: `mv76_cv_delta_kappa_70_ci_lo > 0.0` AND `mv76_ext_delta_kappa_70 > 0.0` AND `mv76_ext_err_70 < mv76_ext_err_all`.
     - `"triage_hurts_or_fails_externally"`: not above AND (`mv76_cv_delta_kappa_70_ci_hi < 0.0` OR `mv76_ext_err_70 >= mv76_ext_err_all`).
     - `"triage_marginal_or_mixed"`: otherwise.
  4. `scorer_comparison_verdict`:
     - `"alternative_beats_max_prob"`: any alternative (`margin`, `neg_entropy`, `neg_seed_js`) has `mv76_cv_delta_auroc_ci_lo > 0.0` AND `mv76_ext_delta_auroc > 0.0`.
     - `"max_prob_matches_or_beats_alternatives"`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label or `.npz` Read)

MV-89 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`4c58ede289a8`) | `14a010e1a2` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `b6884524c5` | `cpu:2` | 2 | 0 | `7` tests OK, `0` skipped (`0.962 s`) |
| Step 1 `freeze` | `afb593835b` | `cpu:2` | 2 | 0 | `0` label/pred reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` | `19e1b97b05` | `cpu:2` | 2 | 0 | `ok = true`, `20` upstream file hashes + `freeze.json` + prereg + code hashes verified |

## Pinned Hashes (sha256)

- **MV-89 Step 1 private file (`/work/embed-write/output/moves/mv89-r313/`):**
  - `freeze.json`: `69197fff22aff920880d84b4759deb00c88e9f0b4b2dc06002dfd5e7cca65502`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_confidence_triage_discovery.json`: `65f8a8646b2d4086a04af90b4e00cf9bb6af55aba1739b118f214d5d0bc653ce`
  - `experiments/d112_confidence_triage_discovery.py`: `be46e04fbe48ed598bd40e128d92c72f1f9e39c3056f5d1df4337ebb82f6ef95`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
- **Upstream audited inputs (`mv75`, `mv76`, `mv78`, `mv82`):** all `20` upstream file SHA-256s (the `17` files from `d112_placement_discovery.py` plus `mv75/predictions.json`, `mv75/predictions.npz`, and `mv82/mv75_predictions.npz`) are pinned verbatim in `experiments/preregistration/d112_confidence_triage_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-89 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_confidence_triage_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv89-r313 \
  --record experiments/preregistration/d112_confidence_triage_discovery.json

# 2. Execute Step 2 confidence calibration & selective-triage discovery (~5 s pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-89 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_confidence_triage_discovery run \
  --out /work/embed-write/output/moves/mv89-r313 \
  --record experiments/preregistration/d112_confidence_triage_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_confidence_triage_discovery.py` is CLI-only and unwired in product code until `G-04` passes.
- **Step 1 only:** Zero real-data label reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-confidence-triage-discovery-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **9-document external cluster granularity:** Whole-document bootstrap on `MV-78`/`MV-82` resamples `9` documents (coarser CI granularity than `24`-doc `MV-75` bank).
- **Provisional / LLM-built:** NOT a `G-04` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
