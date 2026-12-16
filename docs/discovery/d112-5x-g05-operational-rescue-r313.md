# MV-93 · D-112 `5×` `MV-84` & BGE-M3 `G-05` Operational Rescue & Contextual Grounding Discovery: Step 1 D-034 Freeze

> **Disclaimer (D-012, D-034, D-039, D-040, D-091, D-110, D-112, D-115):** This is a strictly **LLM-built / provisional** operational `G-05` rescue discovery (Diagnosing Round 176, D-012, D-115) directly following audited `MV-90` (`PR #1555`) and `MV-91` (`PR #1557`) on D-023-audited **`5×` `MV-84`** (`6,037` zero-overlap eval sentences / `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds; PR #1549) plus stored document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label, prediction, vector-value, or `mv90`/`mv91` `results.json` value reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-93 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A484` (2026-12-16).
- **Module & tests:** `experiments/d112_5x_g05_operational_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `evaluate_part_a_placement_rescue`, `evaluate_part_b_missing_move_rescue`, `load_mv90_role_cutoffs`, `evaluate_part_c_contextual_grounding`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_5x_g05_operational_rescue.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `894068f5053fa0a0e9eee2a8733617d074489b6d` under `gq` lease `37861b6982`, green run under `gq` lease `1ce42f11d1`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_5x_g05_operational_rescue.json` (aggregate structural & bijection counts, 8 substantive roles + `other` vocabulary, 9-mark vocabulary, exact operational rescue & contextual grounding spec, solver & bootstrap seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests for all `12` pinned upstream files; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label, prediction, vector-value, or `mv90`/`mv91` `results.json` summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv93-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `mv90_results_parsed = false`, `mv91_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` and `verify-freeze` under `gq` lease `848bbc27de` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-012, D-034, D-039, D-040, D-091, D-115)

MV-93 tests whether fast-layer operational rescue mechanisms across Parts A, B, and C lift `5×` `MV-84` and stored BGE-M3 signals to `docs/architecture.md` §6's operational `G-05` bars (`Precision >= 0.70 @ Recall >= 0.50` AND `<= 1.0` unperturbed false flag per document) and actionable D-091 unsupported-claim volume (`<= 10.0` flags/doc with primary `kappa >= 0.60`, `ci_lo >= 0.50`):
1. **Part A — `G-05` Misplaced-Move Operational Rescue:** on verbatim `MV-91` Task A1 (`PART_A_PERTURB_SEED = 91001`, `n_pos = 246`, `n_neg = 4,962` primary) and Task A2 (full enumeration secondary), compares position-invariant rescue arms `bge_para_zscore` (LOO paragraph-dispersion normalization with `std_p = max(std(c_u, ddof=0), 0.05)` independent of `s` on perturbed destination), `bge_top2_margin` (top-2 nearest-neighbor cosine margin), and strictly OOF 4-feature L2-logistic `placement_rescue_oof` (`[bge_centred_loo, bge_para_zscore, bge_top2_margin, mv84_role_loo]`, exact Newton-IRLS `gtol = 1e-12`, `lambda = 1.0`, standardized strictly on `fold != k`), plus secondary `bge_local_adj` (`PART_A_INSERT_SEED = 93001`), against verbatim `bge_centred_loo` (asserted `<= 1e-12` parity vs `mv91-r313/results.json` at Step 2 `run` time).
2. **Part B — `G-05` Missing-Move Per-Role Feasibility, Length Gating & Top-1-Per-Section Cap:** recomputes verbatim `MV-91` `length_base_rate`, `mv84_move_cooc`, `bge_topic`, and `hybrid_oof` (`raw_prob` primary; asserted `<= 1e-12` parity vs `mv91-r313/results.json` at Step 2 `run` time) and evaluates `per_role_breakdown` across all `8` substantive roles plus `5` rescue policies on `hybrid_oof` (primary) and `mv84_move_cooc` (secondary) alongside `length_base_rate`: `per_role_calibrated_oof` (per-role `tau_r50_{k,r}` & equalized `<= 1.0 / 8 = 0.125` FF/doc `tau_1ff_{k,r}` on `fold != k`), `top1_per_section` (strictly keeping only the top-1 absent role per unperturbed section and requiring `r` to rank `#1` among all absent roles on perturbed `S_{-r}` with deterministic lowest-role-index tie-break), `len_gated_ge5` (`|S_orig| >= 5`), `len_gated_ge8` (`|S_orig| >= 8`), and `len_gated_ge5_top1` (`|S_orig| >= 5` + `top1_per_section`).
3. **Part C — D-091 `unsupported_candidate` Contextual & Confidence-Gated Volume-Reduction Ladder:** loads strictly OOF per-fold `g04_10pct_policy` role cutoffs `tau_k` (`k in 0..4`) from pinned `mv90-r313/results.json` at Step 2 `run` time (fail-closed if missing/non-finite/wrong length) and evaluates `7` deterministic rules across all `6,037` eval sentences (`24` docs): `C0` (`mv91_baseline`, asserted `<= 1e-12` parity vs `mv91-r313/results.json`), `C1` (`full_para_grounded`: zero `cites_source == 1`, `quantified == 1`, or `describe_method_or_procedure` anywhere in paragraph), `C2` (`strict_finding_only`), `C3` (`high_conf_para_grounded`: `C1` + `p_role_max >= tau_k` + `p_cites < 0.20` + `p_hedged < 0.20`), `C4` (`strict_finding_high_conf`), `C5` (`paragraph_level_ungrounded`, symmetric primary agreement on `fully_agreed_paras` + `all_paras` diagnostic), and `C5_high_conf` (`C5` with high-conf triggering sentence vs un-gated `C5` teacher).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `12` pinned upstream files (`mv84` 7, `mv90` 1, `mv91` 1, `v3_units` 1, `v3_vectors` 2) as raw bytes only, verify structural metadata, fold integrity, and exact 1-to-1 sentence-to-unit bijection without reading any label, prediction, vector value, or `mv90`/`mv91` `results.json` content and without ever calling `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_or_results_inspection`).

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

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `PART_A_SEED = 93100`, `PART_B_SEED = 93200`, `PART_C_SEED = 93300`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `placement_rescue_verdict` (Task A1 position-invariant rescue arms `{bge_para_zscore, bge_top2_margin, placement_rescue_oof}`):
     - `placement_rescued_to_g05_bar`: at least one rescue arm achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `placement_improved_but_still_below_g05_bar`: no rescue arm clears the `G-05` bar, AND at least one rescue arm beats `bge_centred_loo` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`).
     - `placement_unrescued_confirm_slow_layer`: otherwise.
  2. `missing_move_rescue_verdict` (`hybrid_oof` policies `{per_role_calibrated_oof, top1_per_section, len_gated_ge5, len_gated_ge8, len_gated_ge5_top1}`):
     - `missing_move_rescued_to_g05_bar`: at least one policy beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`; base `hybrid_oof` vs `length_base_rate` for `per_role_calibrated_oof`) AND achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `missing_move_high_precision_subset_viable`: no policy clears the `G-05` bar, AND at least one policy beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`) AND achieves `precision_at_1ff >= 0.85` AND `recall_at_1ff >= 0.30` AND `realized_ff_per_doc_at_1ff <= 1.2`.
     - `missing_move_below_bar_confirm_slow_layer`: otherwise.
  3. `unsupported_rescue_verdict` (`{C1, C2, C3, C4, C5, C5_high_conf}`):
     - `unsupported_rescued_actionable_and_faithful`: at least one rule achieves `MV-84` `flags_per_doc <= 10.0` AND primary `kappa >= 0.60` AND `kappa_ci_lo >= 0.50`.
     - `unsupported_volume_reduced_below_kappa_bar`: at least one rule achieves `MV-84` `flags_per_doc <= 10.0` (but fails `kappa >= 0.60` or `kappa_ci_lo >= 0.50`).
     - `unsupported_still_high_volume_needs_slow_layer`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label, `.npz`, `.npy`, or `results.json` Read)

MV-93 Step 2 (`run`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`894068f5053f`) | `37861b6982` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `1ce42f11d1` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`2.542 s`) |
| Step 1 `freeze` & `verify-freeze` | `848bbc27de` | `cpu:2` | 2 | 0 | `ok = true`, `0` label/pred/vector/results reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |

## Pinned Hashes (sha256)

- **MV-93 Step 1 private file (`/work/embed-write/output/moves/mv93-r313/`):**
  - `freeze.json`: `f12954de08f748257624b031a3e142601d3bc32d5bccd6d3f4eb78b7ce1b533c`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_5x_g05_operational_rescue.json`: `63a40086b4d68da6beb2f17f9074ff38e28dc702e7fc122e1dfc9143f2b19c3c`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_missing_move_discovery.py`: `8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`
- **Upstream audited inputs (`mv84`, `mv90`, `mv91`, `v3_units`, `v3_vectors`):** all `12` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_5x_g05_operational_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label/vector/results reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-93 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv93-r313 \
  --record experiments/preregistration/d112_5x_g05_operational_rescue.json

# 2. Execute Step 2 G-05 operational rescue discovery (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-93 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_rescue run \
  --out /work/embed-write/output/moves/mv93-r313 \
  --record experiments/preregistration/d112_5x_g05_operational_rescue.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_5x_g05_operational_rescue.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero real-data label/prediction/vector-value/`results.json` reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `mv90_results_parsed = false`, `mv91_results_parsed = false`); Step 2 (`run`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
