# MV-91 · D-112 `5×` `MV-84` & BGE-M3 `G-05` Operational Precision/Recall, Unperturbed False-Flag Rate & D-091 Derived Writer-Signal Base-Rate Discovery: Step 1 D-034 Freeze

> **Disclaimer (D-110, D-112, D-115, D-034, D-039, D-040, D-091):** This is a strictly **LLM-built / provisional** operational `G-05` flagging discovery (Strategic Round 167, D-115) directly testing `docs/architecture.md` §6's operational `G-05` gate bars (`Precision >= 0.70 @ Recall >= 0.50` AND `<= 1.0` false flag per unperturbed document) on D-023-audited **`5×` `MV-84`** (`6,037` zero-overlap eval sentences / `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds; PR #1549) plus stored document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label, prediction, or vector-value reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-91 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A476` (2026-12-16).
- **Module & tests:** `experiments/d112_5x_g05_operational_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `evaluate_oof_operational_metrics`, `evaluate_part_a_placement`, `evaluate_part_b_missing_move`, `evaluate_part_c_derived_signals`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_5x_g05_operational_discovery.py` (`10` tests, `0` failed, `0` skipped; TDD red commit `9606f46405d1fa4f9df56e808588a343970062e2` under `gq` lease `8107a1a7f8`, green repair-pass #2 run under `gq` lease `81a42131a3`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_5x_g05_operational_discovery.json` (aggregate structural & bijection counts, 8 substantive roles + `other` vocabulary, 9-mark vocabulary + 7 passing marks, exact operational threshold & solver spec, nested-OOF hybrid grid & bootstrap seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests for all `10` pinned upstream files; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label, prediction, or vector-value summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv91-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` and `verify-freeze` under `gq` lease `d0a1c07f3a` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-040, D-091, D-115)

MV-91 directly measures whether fast-layer `5×` `MV-84` and BGE-M3 signals meet `docs/architecture.md` §6's actual operational `G-05` bars (`Precision >= 0.70 @ Recall >= 0.50` AND `<= 1.0` unperturbed false flag per document) across three modules:
1. **Part A — Operational Cross-Paragraph Placement Flagging (`G-05` Misplaced Move):** compares `bge_centred_loo`, `mv84_role_loo`, and strictly nested-OOF `hybrid_oof` on planted cross-paragraph misplacements vs. all unperturbed sentences of the same multi-paragraph sections (`>= 2` paragraphs with `>= 2` eval sentences each), reporting both **Task A1 (1:1 Perturbed-Doc Evaluation, primary; deterministic `seed = 91001`, 1 planted sentence per eligible section)** and **Task A2 (Full-Enumeration Stress Test, secondary; all `(s, p_dest)` pairs)**.
2. **Part B — Operational Section Missing-Move Flagging (`G-05` Missing Move):** compares strictly OOF L2-logistic `length_base_rate`, `mv84_move_cooc`, `mv84_move_plus_marks` (+ 7 passing marks section mean probs), `bge_topic` (Woodbury-accelerated `1,025`-dim unit doc-centred BGE-M3 centroid), and nested-OOF `hybrid_oof` (plus secondary `teacher_reference`) on deterministic single-role deletions across multi-role sections (`2 <= |M(sec)| <= 7`) vs. all genuinely absent roles in unperturbed sections, evaluated on both `raw_prob` (primary) and `log_odds_lift` (`logit(P) - logit(base_rate_r_train_k)`).
3. **Part C — D-091 Derived Writer-Signal Operational Base Rates (`unsupported` & `overreach`):** deterministic, zero-tuning D-091 item 4 rules evaluated across all `6,037` eval sentences (`24` docs) comparing agreed teacher labels against `MV-84` OOF `5×` predictions (at `0.50` and nested-CV OOF `t_oof` for `boosted`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `10` pinned upstream files (`mv84` 7, `v3_units` 1, `v3_vectors` 2) as raw bytes only, verify structural metadata, fold integrity, and exact 1-to-1 sentence-to-unit bijection without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field and without ever calling `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`).

## Verified Structural & Bijection Counts

| Metric | Value |
| --- | ---: |
| Documents (`5` verbatim folds: `5, 5, 5, 4, 5`) | 24 |
| Unique sections | 327 |
| Eval sentences (`use == 'main'` & `counts == true`) | 6,037 |
| Total context sentences (`sections_compat.jsonl`) | 7,241 |
| Multi-paragraph sections (`>= 2` paras with `>= 2` eval sents) | 246 |
| Eligible paragraphs / eligible eval sentences (Part A) | 1,241 / 4,962 |
| `units-sentence.jsonl` rows == `vectors-sentence.json` `done` | 40,791 |
| `mv84` context sentences matched 1-to-1 (misses / dups) | 7,241 (0 / 0) |

- Per-fold eval sentence counts: fold 0 = `1,252` (`5` docs), fold 1 = `1,596` (`5` docs), fold 2 = `917` (`5` docs), fold 3 = `1,252` (`4` docs), fold 4 = `1,020` (`5` docs).

## Frozen Evaluation Protocol, Thresholds, Solver & Verdicts (D-034)

- **Strict OOF threshold selection (Parts A & B, per outer fold `k in 0..4`):**
  - `tau_r50_k`: highest threshold achieving training `recall >= 0.50` on training positives (`fold != k`).
  - `tau_1ff_k`: lowest threshold achieving training `unperturbed_false_flags_per_doc <= 1.0` on training negatives (`fold != k`).
  - Evaluated strictly OOF on fold `k` for: `precision_at_r50`, `recall_at_r50`, `unperturbed_ff_per_doc_at_r50`, `recall_at_1ff` (`max_recall_at_1ff_per_doc`), `precision_at_1ff`, `realized_ff_per_doc_at_1ff`, `pr_auc` (exact tie-group AP), and `roc_auc` (exact mid-rank Mann-Whitney).
- **Part B L2-logistic solver & `hybrid_oof` lift standardization (`fit_logistic_l2`, strictly on training folds `!= k`):**
  - Damped Newton-IRLS with Armijo backtracking (`c1 = 1e-4`, `beta = 0.5`), unpenalized intercept, `gtol = 1e-12`, `max_iter = 100`, primal solve for `D <= 64` and algebraically identical Schur+Woodbury solve for `D > 64` (`lambda_len = 1.0`, `lambda_move = 1.0`, `lambda_topic = 10.0`). Fails closed if any fit does not converge.
  - For `hybrid_oof`, the `raw_prob` view standardizes and selects `w_star` strictly on inner-LOFO raw logits; the `log_odds_lift` view computes inner-LOFO lifts (`logit - logit(base_r)`) and fits lift-specific `(mu_lift, sigma_lift)` and `w_star_lift` strictly inside each outer training fold.
- **Part C D-091 -> D-112 v3 vocabulary mapping, true-index window & agreed-teacher agreement mask:**
  - D-112 v3's 8 substantive roles do not include D-090's `interpret_or_conclude`; explanatory/concluding claims map to `explain_mechanism_or_cause` and `propose_or_recommend`.
  - Teacher agreed labels are derived from `mv84-r313/table_compat.jsonl`'s `{'A', 'B', 'soft'}` schema (`A == B`, failing closed if zero agreed roles or marks exist).
  - `unsupported_candidate`: `role in {'report_finding_or_observation', 'explain_mechanism_or_cause', 'interpret_or_conclude'}` AND `cites_source == 0` AND `hedged == 0` AND no sentence within true paragraph-index distance `abs(in_para_idx_j - in_para_idx_i) <= 2` in the same paragraph has `cites_source == 1` or `quantified == 1`.
  - `overreach_candidate`: `role in {'explain_mechanism_or_cause', 'propose_or_recommend', 'interpret_or_conclude'}` AND `boosted == 1` (evaluated at `0.50` and nested-CV OOF `t_oof`) AND same section contains `>= 1` `hedged` `report_finding_or_observation`.
  - Primary `mv84_050_vs_teacher` / `mv84_oof_vs_teacher` agreement (`kappa`, `precision`, `recall`) is evaluated strictly on sentences where the required teacher labels are agreed (`teacher_role is not None and cites_source is not None and hedged is not None` for `unsupported`; `teacher_role is not None and boosted is not None` for `overreach`), while full-`6,037` `flags_per_doc` volume reporting is preserved and `all_eval_vs_teacher` is emitted as a secondary diagnostic.
- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `PART_A_PERTURB_SEED = 91001`, `PART_A_SEED = 91100`, `PART_B_SEED = 91200`, `PART_C_SEED = 91300`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `placement_g05_operational_verdict` (Part A1 best arm among `bge_centred_loo` and `hybrid_oof`):
     - `placement_meets_g05_operational_bar`: `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`
     - `placement_meets_precision_but_exceeds_ff_budget`: `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 > 1.0`
     - `placement_below_g05_operational_bar`: otherwise.
  2. `missing_move_g05_operational_verdict` (Part B `raw_prob` best arm among `mv84_move_cooc`, `mv84_move_plus_marks`, `hybrid_oof` beating `length_base_rate` on `pr_auc` with `ci_lo > 0.0`):
     - `missing_move_meets_g05_operational_bar`: beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`) AND `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`
     - `missing_move_signal_real_but_below_g05_bar`: beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`) but misses the `0.70 / 0.50 / <= 1.0 FF` bar
     - `missing_move_fails_g05_route_to_slow_layer`: otherwise.
  3. `derived_signals_feasibility_verdict` (Part C `MV-84` `0.50` vs agreed teacher on `unsupported`):
     - `derived_signals_actionable_and_faithful`: `unsupported` `flags_per_doc <= 10.0` AND `unsupported_kappa >= 0.60`
     - `derived_signals_faithful_but_high_volume`: `unsupported_kappa >= 0.60` AND `unsupported` `flags_per_doc > 10.0`
     - `derived_signals_noisy_needs_refinement`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label, `.npz`, or `.npy` Read)

MV-91 Step 2 (`run`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`9606f46405d1`) | `8107a1a7f8` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (repair pass #2) | `81a42131a3` | `cpu:2` | 2 | 0 | `10` tests OK, `0` failed, `0` skipped (`2.050 s`) |
| Step 1 `freeze` & `verify-freeze` (repair pass #2) | `d0a1c07f3a` | `cpu:2` | 2 | 0 | `ok = true`, `0` label/pred/vector reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |

## Pinned Hashes (sha256)

- **MV-91 Step 1 private file (`/work/embed-write/output/moves/mv91-r313/`):**
  - `freeze.json`: `a912d6ebd5e110198508f3add9f13813e0fd16d049aa01ba5c2fad4b5ebe342e`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_5x_g05_operational_discovery.json`: `703956cd85bac3a6556cadcc1f0f12801c6648ec00e555491e47288dda851320`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_missing_move_discovery.py`: `8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`
- **Upstream audited inputs (`mv84`, `v3_units`, `v3_vectors`):** all `10` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_5x_g05_operational_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label/vector reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-91 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv91-r313 \
  --record experiments/preregistration/d112_5x_g05_operational_discovery.json

# 2. Execute Step 2 G-05 operational discovery (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-91 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_discovery run \
  --out /work/embed-write/output/moves/mv91-r313 \
  --record experiments/preregistration/d112_5x_g05_operational_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_5x_g05_operational_discovery.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero real-data label/prediction/vector-value reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-5x-g05-operational-discovery-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **D-091 -> D-112 v3 role-name alignment:** Because D-112 v3 does not have a role named `interpret_or_conclude`, Part C maps explanatory/concluding claims to `explain_mechanism_or_cause` (`unsupported` & `overreach`) and `propose_or_recommend` (`overreach`) while retaining `interpret_or_conclude` in the role sets for scheme compatibility; surfaced explicitly for Step 1 D-034 review.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
