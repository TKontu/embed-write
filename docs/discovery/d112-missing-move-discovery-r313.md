# MV-87 · D-112 v3 Stage-1 Missing-Move & Section Move-Composition Discovery (G-05 missing-move test per D-039 & D-040 item 4): Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-034, D-039, D-040):** This is a strictly **LLM-built / provisional** Stage-1 missing-move & section move-composition discovery (`G-05` missing-move test per D-039 and D-040 item 4: "against a rival that uses topical similarity alone") on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation, PR #1529), compared against a length-conditioned base-rate rival (`length_base_rate`) and PL-01's winning document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label, prediction, or vector-value reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-87 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A465` (2026-12-16).
- **Module & tests:** `experiments/d112_missing_move_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `fit_logistic_l2`, `predict_logistic_l2`, `extract_section_records`, `fit_fold_models`, `fit_nested_hybrid_fold`, `evaluate_missing_move_split`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_missing_move_discovery.py` (`7` tests, `0` failed, `0` skipped; initial TDD red commit `5bb09fb6ba16607c9371443026eaab49b986911b` under `gq` lease `4e2a8550fe`, repair TDD red commit `58a5b9eff84c3bdbf4b3021553481b45f461c7ce` under `gq` lease `7707acc001`, green run under `gq` lease `f668812657`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_missing_move_discovery.json` (aggregate structural & bijection counts, 8 substantive roles + `other` vocabulary, 9-mark vocabulary, exact solver & standardization spec, nested-OOF hybrid grid & bootstrap seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests for all `20` pinned upstream files; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label, prediction, or vector-value summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv87-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `3524001bf6` (`cpu:2`, thread cap `2`), exit `0`; `verify-freeze` under `gq` lease `2db317b9c6` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-040)

MV-87 completes the Stage-1 `G-05` discovery triangle (alongside audited `MV-83` sequence and `MV-85`/`MV-86` placement) across `6,037` zero-overlap sentences (`MV-75` `24` docs + unseen `MV-78`/`MV-82` `9` docs) for teacher roles and zero-shot `MV-76` (`ModernBERT-large`) soft/hard student roles (`10` arms total):
1. **Move co-occurrence vs. length-conditioned base rate (`move_cooc` vs. `length_base_rate`):** Does knowing the other substantive move roles present in a section predict which role is missing under planted single-role deletions (Task A) and predict leave-role-out section presence without set-size bias (Task B) better than section length alone?
2. **Topical rival vs. move co-occurrence (`bge_topic` vs. `move_cooc`):** Does a document-mean-centred BGE-M3 topical section-centroid rival (`bge_topic`, zero move labels) beat `move_cooc` (zero topical vectors), or does `move_cooc` beat `bge_topic`?
3. **Incremental value of move composition beyond topic (`hybrid_oof` vs. `bge_topic`):** Does an unbiased nested-OOF 1-parameter standardized logit blend (`hybrid_oof`, plus zero-tuning `hybrid_fixed_050` at `w = 0.50`) improve missing-move identification beyond `bge_topic` alone?
4. **Zero-shot `MV-76` student transfer on unseen `MV-78`:** Does `move_cooc` using zero-shot `MV-76` (`ModernBERT-large`) soft role probabilities (`all_student_eligible` primary; `mv76_hard` and `teacher_eligible` `{mv76_soft, mv76_hard}` diagnostics) beat `length_base_rate` externally?

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `20` pinned upstream files (`mv75` 4, `mv76` 4, `mv78` 3, `mv82` 6, `v3_units` 1, `v3_vectors` 2) as raw bytes only, verify structural metadata, zero overlap, `9/9` fold alignment, and exact 1-to-1 sentence-to-unit bijection without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field and without ever calling `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`).

## Verified Structural & Bijection Counts (Zero Overlap, 9/9 Fold Alignment)

| Split | Docs | Sections | Sentences | Context Sents | Matched to `units-sentence.jsonl` | Misses / Dups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` (`3x` CV bank) | 24 | 160 | 3,633 | 4,724 | 4,724 | 0 / 0 |
| `MV-82` (`MV-78` external) | 9 | 180 | 2,404 | 3,601 | 3,601 | 0 / 0 |
| **Combined** | **24** (unique) | **340** | **6,037** | **8,325** | **8,325** | **0 / 0** |

- **Exact 1-to-1 vector bijection:** `units-sentence.jsonl` row count = `40,791` == `vectors-sentence.json` `done = 40,791`; `units_sha256` and `vectors_sha256` match on-disk SHA-256s; every context sentence in `mv75` (`4,724/4,724`) and `mv82` (`3,601/3,601`) maps uniquely via `(doc_id, membership.norm(text))` (`0` misses, `0` duplicates).
- **Zero overlap & 9/9 fold alignment:** `0` sentence-key overlap between `mv75` and `mv82`; `0` document overlap with `MV-33` (`7` MV-33 docs checked); `9/9` verbatim `mv75_fold` alignment (`0` document fold leakage).

## Frozen Evaluation Protocol, Solver Spec & Verdicts (D-034)

- **Substantive roles (`R = 8`, excluding index `8` = `other`):**
  `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`.
  - `teacher` arms: eligible sentences are target sentences with agreed role in `{0..7}`.
  - `all_student_eligible` arms (`mv76_hard`, `mv76_soft`): eligible sentences are target sentences whose `MV-76` `shared` argmax role is in `{0..7}` (`use_slice=True` on `MV-75`, identical to `MV-85`/`MV-86`); deletion set `M(sec)` and `S_{-r}` are defined by `MV-76` argmax identically across `mv76_hard` and `mv76_soft`.
  - `teacher_eligible` student arms (`mv76_hard`, `mv76_soft`): eligible sentences are the exact teacher-eligible sentences; deletion set `M(sec)` and `S_{-r}` are defined by teacher agreed role identically across `teacher`, `mv76_hard`, and `mv76_soft`, while `move_cooc` reads `MV-76` `shared` argmax one-hot (`mv76_hard`) or raw 9-way softmax `p_s[0..7]` (`mv76_soft`).
- **Tasks:**
  - **Task A (Planted Missing-Role Identification):** deterministic enumeration over all sections with `2 <= |M(sec)| <= 7` and every `r ∈ M(sec)`. Strip all sentences of role `r` -> `S_{-r}` (`|S_{-r}| >= 1`), score all candidates `c ∈ C(sec, r) = {r} ∪ A(sec)` (`A(sec) = {0..7} \ M(sec)`), and compute `missing_pair_acc` (`tie = 0.5`, `tie_atol = 1e-12`), `missing_top1_acc` (exact tie-split), and `chance_top1 = mean(1 / |C(sec, r)|)`.
  - **Task B (Leave-Role-Out Section Presence Prediction, size-bias-free):** for each role `r ∈ {0..7}`, positives (`y = 1`) are sections with `r ∈ M(sec)` and `|M(sec)| >= 2` represented by `S_{-r}`; negatives (`y = 0`) are sections with `r ∉ M(sec)` and `|M(sec)| >= 1` represented by `S_orig`. Compute exact Mann-Whitney AUC (mid-ranks for ties, `tie_atol = 1e-12`) per role and `presence_macro_auc = mean(auc_0..auc_7)`.
- **Pure-NumPy convex L2 logistic regression (`fit_logistic_l2`, strictly on `MV-75` training folds `!= k`):**
  - Objective: `L(b, w) = sum_i [logaddexp(0, eta_i) - y_i * eta_i] + 0.5 * sum_d lambda_d * w_d^2` with unpenalized intercept `b`, initialized at `(0, 0)`, damped Newton-IRLS (`np.linalg.solve` primal for `D <= 64`, algebraically identical Schur+Woodbury `N × N` solve for `D > 64`) with Armijo backtracking (`c1 = 1e-4`, `beta = 0.5`, ULP-safe relative tolerance `+ 1e-13 * max(1.0, abs(cur_loss))`), stopping at `max(abs(grad)) <= 1e-12` (max `100` iters; `fit_fold_models` fails closed with `SystemExit` if any model returns `converged=False`; `fit_nested_hybrid_fold` fails closed if `train_secs` contains `outer_fold`). Constant labels -> deterministic `b = ±20.0, w = 0`.
  - Feature sets (train-fold mean/std `ddof = 0`, fallback `1.0` if `std <= 1e-12`):
    1. `length_base_rate`: `[z(log(1 + |S|))]`, `λ = 1.0`.
    2. `move_cooc`: `[z(log(1 + |S|)), z(present_j)_{j != r}, z(share_j)_{j != r}]` (`15` dims, `present_j = 1 - prod_{s in S}(1 - p_s[j])`, `share_j = mean_{s in S} p_s[j]`), `λ = 1.0`.
    3. `bge_topic`: `[z(log(1 + |S|)), u(mean_{s in S} x_s^{centred})]` (`1,025` dims, raw unit-sphere centroid without per-dim z-scoring, `0` if norm `<= 1e-12`), `λ_len = 1.0`, `λ_topic = 10.0`.
- **Unbiased nested inner 4-fold LOFO `hybrid_oof` & `hybrid_fixed_050`:**
  - Inside each outer training fold set `F_train = {0..4} \ {k}`, run inner 4-fold LOFO for `move_cooc` and `bge_topic`, pool inner-OOF Task A pair margins `(Δ_topic, Δ_move)`, compute population stds `(σ_topic_k, σ_move_k)` (`ddof = 0`, fallback `1.0` if `<= 1e-12`), and pick `w_k^* ∈ {0.00, 0.05, ..., 1.00}` (`21` grid points, smallest-`w` tie-break) maximizing inner-OOF Task A `missing_pair_acc` of `(1 - w) * (Δ_topic / σ_topic_k) + w * (Δ_move / σ_move_k)`. Apply `(σ_topic_k, σ_move_k, w_k^*)` strictly out-of-fold to outer `MV-75` fold `k` and unseen `MV-78` fold `k` on both Task A and Task B (`hybrid_fixed_050` fixes `w = 0.50`).
- **Whole-document cluster bootstrap (`2,000` draws, linear quantiles `[0.025, 0.975]`):** `MV75_BOOT_SEED = 87100` (`24` docs), `MV78_BOOT_SEED = 87200` (`9` docs). Six paired diffs on both Task A (`missing_pair_acc`) and Task B (`presence_macro_auc`): `move_minus_base`, `topic_minus_base`, `topic_minus_move`, `hybrid_minus_topic`, `hybrid_fixed_minus_topic`, `hybrid_minus_move`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes):**
  1. `move_vs_base_verdict` (teacher `move_cooc - length_base_rate` Task A `missing_pair_acc`):
     - `"move_cooc_beats_base_rate"`: `mv75_move_minus_base_ci_lo > 0.0` AND `mv78_move_minus_base_delta > 0.0`.
     - `"move_cooc_hurts_vs_base_rate"`: `mv75_move_minus_base_ci_hi < 0.0`.
     - `"move_cooc_marginal_or_mixed"`: otherwise.
  2. `topic_vs_move_verdict` (teacher `bge_topic - move_cooc` Task A `missing_pair_acc`):
     - `"topic_beats_move"`: `mv75_topic_minus_move_ci_lo > 0.0` AND `mv78_topic_minus_move_delta > 0.0`.
     - `"move_beats_topic"`: `mv75_topic_minus_move_ci_hi < 0.0` AND `mv78_topic_minus_move_delta < 0.0`.
     - `"comparable_or_mixed"`: otherwise.
  3. `hybrid_vs_topic_verdict` (teacher `hybrid_oof - bge_topic` Task A `missing_pair_acc`):
     - `"moves_add_beyond_topic"`: `mv75_hybrid_minus_topic_ci_lo > 0.0` AND `mv78_hybrid_minus_topic_delta > 0.0`.
     - `"moves_hurt_topic"`: `mv75_hybrid_minus_topic_ci_hi < 0.0`.
     - `"moves_redundant_or_marginal_vs_topic"`: otherwise.
  4. `student_missing_transfer_verdict` (`MV-76` zero-shot on unseen `MV-78`, `all_student_eligible` primary, `mv76_soft`, `move_cooc - length_base_rate` Task A `missing_pair_acc`; diagnostics also recorded for `mv76_hard` and `teacher_eligible`):
     - `"student_transfers_missing_moves"`: `mv78_student_move_minus_base_ci_lo > 0.0`.
     - `"student_hurts_vs_base"`: `mv78_student_move_minus_base_ci_hi < 0.0`.
     - `"student_weak_or_mixed_externally"`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label, `.npz`, or `.npy` Read)

MV-87 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`5bb09fb6ba16`) | `4e2a8550fe` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Repair TDD red (`58a5b9eff84c`) | `7707acc001` | `cpu:2` | 2 | 1 | Intended Armijo ULP stall failure on `N=128, D=1025` regression test |
| Targeted unit tests | `f668812657` | `cpu:2` | 2 | 0 | `7` tests OK, `0` skipped (`7.421 s`) |
| Step 1 `freeze` | `3524001bf6` | `cpu:2` | 2 | 0 | `0` label/pred/vector reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` | `2db317b9c6` | `cpu:2` | 2 | 0 | `ok = true`, all `20` upstream file hashes + `freeze.json` + prereg + code hashes + bijection verified |

## Pinned Hashes (sha256)

- **MV-87 Step 1 private file (`/work/embed-write/output/moves/mv87-r313/`):**
  - `freeze.json`: `29ad8d73d290352ef4c0dcd88c2df8f975563582d46e25c74b6dddb7241eb3db`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_missing_move_discovery.json`: `3d7d17066364dac8ebf454241ca74dc95442125faf1f917ffb10cffc0bcaec65`
  - `experiments/d112_missing_move_discovery.py`: `8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`
- **Upstream audited inputs (`mv75`, `mv76`, `mv78`, `mv82`, `v3_units`, `v3_vectors`):** all `20` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_missing_move_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label/vector reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-87 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_missing_move_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv87-r313 \
  --record experiments/preregistration/d112_missing_move_discovery.json

# 2. Execute Step 2 missing-move & section move-composition discovery (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-87 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_missing_move_discovery run \
  --out /work/embed-write/output/moves/mv87-r313 \
  --record experiments/preregistration/d112_missing_move_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_missing_move_discovery.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero real-data label/prediction/vector-value reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-missing-move-discovery-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **9-document external cluster granularity:** Whole-document bootstrap on `MV-78`/`MV-82` resamples `9` documents (coarser CI granularity than `24`-doc `MV-75` bank).
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
