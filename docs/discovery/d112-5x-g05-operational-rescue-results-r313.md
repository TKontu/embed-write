# MV-93 · D-112 `5×` `MV-84` & BGE-M3 `G-05` Operational Rescue & Contextual Grounding Discovery: Step 2 Results

> **Disclaimer (D-110, D-112, D-115, D-012, D-034, D-039, D-040, D-091):** This is a strictly **LLM-built / provisional** operational `G-05` rescue discovery (Diagnosing Round 176, D-012, D-115) directly following audited `MV-90` (`PR #1555`) and `MV-91` (`PR #1557`) on D-023-audited **`5×` `MV-84`** (`6,037` zero-overlap eval sentences / `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds; PR #1549) plus stored document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Pure CPU execution: **`$0.00` USD** cloud spend, **`0`** GPU fits, **`0`** LLM requests.

- **Row & lane:** MV-93 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A485` (2026-12-16), executing D-034-approved MV-93 Step 1 (`PR #1559`, merge `4b1db9d54d92438a9393f27e20a4d3642e2c54d8`, strong-model D-034 review on `gemini-4-neon-high` `ready-with-nits`, `0` blocking, `0` material).
- **Frozen code & preregistration (unmodified):** `experiments/d112_5x_g05_operational_rescue.py` (`9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`), `experiments/preregistration/d112_5x_g05_operational_rescue.json` (`63a40086b4d68da6beb2f17f9074ff38e28dc702e7fc122e1dfc9143f2b19c3c`).
- **Private output directory:** `/work/embed-write/output/moves/mv93-r313/` (`freeze.json` byte-identical before and after `run`; `results.json` written by Step 2 `run`).
- **Bootstrap basis:** `2,000`-draw whole-document cluster bootstrap across `24` non-MV-33 discovery documents (linear quantiles `[0.025, 0.975]`; seeds `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `PART_A_SEED = 93100`, `PART_B_SEED = 93200`, `PART_C_SEED = 93300`).
- **Runtime & compute:** `verify-freeze` exited `0` (`ok = true`) under `gq` lease `4bf09dfdb0` (`cpu:2`, thread cap `2`); Step 2 `run` exited `0` in `48s` under `gq` lease `98f363264e` (`cpu:2`, thread cap `2`, used `1.1` threads, peak `1.7`).

## Exhaustive Pre-Registered Verdicts

| Axis | Pre-Registered Verdict | Qualifying Arm / Policy | Rule Thresholds | Observed Values (Strict OOF) |
| --- | --- | --- | --- | --- |
| Part A (`G-05` Misplaced Move Rescue, Task A1 primary) | **`placement_unrescued_confirm_slow_layer`** | `[]` (none) | `placement_rescued_to_g05_bar`: any rescue arm `{bge_para_zscore, bge_top2_margin, placement_rescue_oof}` achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`; else `placement_improved_but_still_below_g05_bar`: beats `bge_centred_loo` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`); else `placement_unrescued_confirm_slow_layer` | Best `precision_at_r50 = 0.1524` (`bge_para_zscore`, `28.50 FF/doc`); best `delta_pr_auc = +0.0063` (`bge_top2_margin`, 95% CI `[-0.0132, +0.0321]`, `ci_lo <= 0`); all rescue arms have negative `delta_recall_at_1ff` (`-0.0285` to `-0.0122`, all `ci_lo <= 0`) |
| Part B (`G-05` Missing-Move Rescue, `hybrid_oof` primary) | **`missing_move_high_precision_subset_viable`** | `['len_gated_ge8']` | `missing_move_rescued_to_g05_bar`: beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`) AND `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`; else `missing_move_high_precision_subset_viable`: beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`) AND `precision_at_1ff >= 0.85` AND `recall_at_1ff >= 0.30` AND `realized_ff_per_doc_at_1ff <= 1.2`; else `missing_move_below_bar_confirm_slow_layer` | No policy achieves `unperturbed_ff_per_doc_at_r50 <= 1.0` (lowest `3.12` on `len_gated_ge8`). `len_gated_ge8` clears every subset bar: `delta_pr_auc_vs_base = +0.0428` (95% CI `[+0.0118, +0.0715]`, `ci_lo > 0`), `precision_at_1ff = 0.9266` (`>= 0.85`), `recall_at_1ff = 0.3862` (`>= 0.30`), `realized_ff_per_doc_at_1ff = 1.12` (`<= 1.2`) |
| Part C (D-091 `unsupported_candidate` Ladder, `C1`–`C5_high_conf`) | **`unsupported_still_high_volume_needs_slow_layer`** | `[]` (none) | `unsupported_rescued_actionable_and_faithful`: any rule achieves `MV-84` `flags_per_doc <= 10.0` AND primary `kappa >= 0.60` AND `kappa_ci_lo >= 0.50`; else `unsupported_volume_reduced_below_kappa_bar`: any rule achieves `MV-84` `flags_per_doc <= 10.0`; else `unsupported_still_high_volume_needs_slow_layer` | Lowest `MV-84` `flags_per_doc` mean is `C5_high_conf` = `15.58` (`> 10.0`; median `4.5`, max `76.0`; primary `kappa = 0.6857` [`0.5865`, `0.7454`]), followed by `C4` = `16.71` (`> 10.0`) |

**Key operational takeaways (provisional, LLM-built, `24` discovery docs):**
1. **Part A (`G-05` Misplaced-Move Rescue):** None of the three position-invariant rescue arms (`bge_para_zscore`, `bge_top2_margin`, `placement_rescue_oof`) nor secondary `bge_local_adj` lifts fast-layer cross-paragraph placement detection toward the `G-05` bar on realistic 1:1 perturbed documents (Task A1). All arms remain at `precision_at_r50 = 0.1411–0.1524` with `28.50–31.71` unperturbed false flags/doc, and every rescue arm reduces `recall_at_1ff` relative to `bge_centred_loo` (`0.0447–0.0610` vs `0.0732`). Even on Task A2 (full enumeration), `placement_rescue_oof` gains only `+0.0008` PR-AUC while losing `-0.0119` `recall_at_1ff`. This confirms that `G-05` misplaced-move flagging requires the slow layer.
2. **Part B (`G-05` Missing-Move Rescue):** No policy reaches the full `G-05` `<= 1.0 FF/doc` bar at `50%` recall (unperturbed FF/doc at `tau_r50` stays at `3.12–10.04`). However, gating to substantive sections of length `|S_orig| >= 8` (`len_gated_ge8`, `206` of `293` eligible sections) on `hybrid_oof` meets every pre-registered high-precision subset bar: `precision_at_1ff = 0.9266`, `recall_at_1ff = 0.3862`, `realized_ff_per_doc_at_1ff = 1.12`, and `delta_pr_auc_vs_base = +0.0428` (95% CI `[+0.0118, +0.0715]`). Per-role breakdown explains why uncapped pooled flagging struggles: high-prevalence roles (`report_finding_or_observation`, `provide_background_or_context`, `explain_mechanism_or_cause`) achieve `pr_auc = 0.7937–0.9493` and `0.25–0.92 FF/doc` individually at `50%` recall, whereas low-prevalence roles (`define_or_classify`, `propose_or_recommend`, `compare_or_contrast`, `describe_method_or_procedure`) sit at `pr_auc = 0.3943–0.5574`. Both `per_role_calibrated_oof` (`10.04 FF/doc` at `tau_r50`, `recall_at_1ff = 0.1686`) and `top1_per_section` (`pr_auc = 0.7436`, `recall_at_1ff = 0.2596`) underperform `len_gated_ge8`.
3. **Part C (D-091 `unsupported_candidate` Contextual Grounding Ladder):** Full-paragraph grounding (`C1`, `C2`), strict-finding filtering (`C2`, `C4`), `mv90` OOF high-confidence gating (`C3`, `C4`), and paragraph-level deduplication (`C5`, `C5_high_conf`) cut `MV-84` volume by up to `72.0%` — from `55.67` flags/doc (`C0`, `1,336` flags) down to `15.58` flags/doc (`C5_high_conf`, `374` paragraph flags, median `4.5`, max `76.0`) while preserving high primary agreement (`kappa = 0.6857` `[0.5865, 0.7454]`, `precision = 0.8710`, `recall = 0.6667`). Un-gated paragraph-level `C5` reaches the highest primary agreement (`kappa = 0.7566` `[0.7276, 0.7855]`) at `23.58` flags/doc. Yet **no rule** crosses `<= 10.0` mean flags/doc (even the agreed teacher emits `15.75` paragraph flags/doc on `C5`/`C5_high_conf` and `18.67` sentence flags/doc on `C2`/`C4`), confirming that actionable `<= 10.0/doc` unsupported-claim surfacing requires slow-layer filtering.

## `MV-91` `<= 1e-12` Parity Verification Summary

- **Status:** `mv91_parity_verified = true`, `mv91_parity_max_abs_diff = 0.0` (tolerance `<= 1e-12`, exact `0.0` across all checked scalars and confusion counts).
- **Verified axes against pinned `/work/embed-write/output/moves/mv91-r313/results.json`:**
  - **Part A:** `bge_centred_loo` on both Task A1 (1:1 perturbed-doc) and Task A2 (full enumeration) — all operational figures, `pr_auc`, `roc_auc`, counts, and fold thresholds matched with `0.0` max abs diff.
  - **Part B:** `base_raw_prob` for `length_base_rate`, `mv84_move_cooc`, `bge_topic`, and `hybrid_oof` — all operational figures, `pr_auc`, `roc_auc`, counts, and fold thresholds matched with `0.0` max abs diff.
  - **Part C (`C0`):** `C0` (`mv91_baseline`) teacher/MV-84 flag totals, `flags_per_doc` mean/median/max, primary `kappa`/`precision`/`recall`, and confusion matrix (`646 / 185 / 164 / 2,521`) matched `MV-91` `unsupported` with `0.0` max abs diff.

---

## Part A — `G-05` Misplaced-Move Operational Rescue

- **Scope:** `246` eligible multi-paragraph sections (`>= 2` paragraphs with `>= 2` eval sentences each), `24` docs, `4,962` unperturbed negative sentences, `perturb_seed = 91001`, `insert_seed = 93001`. All `2,000` bootstrap draws valid (`valid_draws = 2000`) for every metric below.

### Task A1 — 1:1 Perturbed-Doc Evaluation (Primary; `n_positives = 246`, `n_negatives = 4,962`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge_centred_loo` | `0.1415` [`0.0866`, `0.1819`] | `0.4837` [`0.3594`, `0.6098`] | `30.08` [`19.00`, `43.21`] | `0.0732` [`0.0415`, `0.1188`] | `0.4186` [`0.2631`, `0.5556`] | `1.04` [`0.54`, `1.62`] | `0.1691` [`0.1163`, `0.2214`] | `0.7792` [`0.7306`, `0.8252`] |
| `bge_para_zscore` | `0.1524` [`0.1023`, `0.1894`] | `0.5000` [`0.4113`, `0.6173`] | `28.50` [`17.83`, `41.33`] | `0.0447` [`0.0227`, `0.0750`] | `0.2391` [`0.1269`, `0.4091`] | `1.46` [`0.58`, `2.54`] | `0.1665` [`0.1205`, `0.2148`] | `0.7793` [`0.7378`, `0.8273`] |
| `bge_top2_margin` | `0.1468` [`0.0940`, `0.1870`] | `0.4959` [`0.4010`, `0.6051`] | `29.54` [`18.50`, `42.04`] | `0.0569` [`0.0332`, `0.0926`] | `0.3684` [`0.2424`, `0.5652`] | `1.00` [`0.38`, `1.88`] | `0.1754` [`0.1310`, `0.2222`] | `0.7749` [`0.7280`, `0.8164`] |
| `placement_rescue_oof` | `0.1442` [`0.0896`, `0.1916`] | `0.5000` [`0.3903`, `0.6451`] | `30.42` [`18.71`, `44.01`] | `0.0610` [`0.0359`, `0.1024`] | `0.3409` [`0.2059`, `0.5128`] | `1.21` [`0.58`, `2.00`] | `0.1684` [`0.1183`, `0.2198`] | `0.7741` [`0.7255`, `0.8230`] |
| `bge_local_adj` *(secondary)* | `0.1411` [`0.0888`, `0.1894`] | `0.5081` [`0.3973`, `0.6475`] | `31.71` [`19.46`, `45.38`] | `0.0569` [`0.0309`, `0.0971`] | `0.3590` [`0.2353`, `0.4839`] | `1.04` [`0.50`, `1.71`] | `0.1706` [`0.1173`, `0.2220`] | `0.7609` [`0.7050`, `0.8175`] |

- **task_a1_1to1 counts (`tp / fp`):**
  - `bge_centred_loo`: `@r50` `119 TP / 722 FP`; `@1ff` `18 TP / 25 FP`.
  - `bge_para_zscore`: `@r50` `123 TP / 684 FP`; `@1ff` `11 TP / 35 FP`.
  - `bge_top2_margin`: `@r50` `122 TP / 709 FP`; `@1ff` `14 TP / 24 FP`.
  - `placement_rescue_oof`: `@r50` `123 TP / 730 FP`; `@1ff` `15 TP / 29 FP`.
  - `bge_local_adj`: `@r50` `125 TP / 761 FP`; `@1ff` `14 TP / 25 FP`.

- **task_a1_1to1 paired deltas vs `bge_centred_loo`:**

| Comparison | `delta_pr_auc` [95% CI] | `pr_ci_lo > 0`? | `delta_recall_at_1ff` [95% CI] | `r1ff_ci_lo > 0`? |
| --- | --- | --- | --- | --- |
| `bge_para_zscore_minus_bge_centred_loo` | `-0.0027` [`-0.0308`, `+0.0280`] | No | `-0.0285` [`-0.0595`, `-0.0042`] | No |
| `bge_top2_margin_minus_bge_centred_loo` | `+0.0063` [`-0.0132`, `+0.0321`] | No | `-0.0163` [`-0.0400`, `+0.0000`] | No |
| `placement_rescue_oof_minus_bge_centred_loo` | `-0.0008` [`-0.0127`, `+0.0178`] | No | `-0.0122` [`-0.0303`, `+0.0000`] | No |
| `bge_local_adj_minus_bge_centred_loo` | `+0.0014` [`-0.0182`, `+0.0210`] | No | `-0.0163` [`-0.0467`, `+0.0135`] | No |

- **task_a1_1to1 per-fold OOF thresholds & `placement_rescue_oof` Newton-IRLS fits:**

| Arm / Field | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_centred_loo` `tau_r50` / `tau_1ff` | `0.2023` / `0.4937` | `0.1598` / `0.4633` | `0.1835` / `0.4955` | `0.1762` / `0.4942` | `0.2018` / `0.4894` |
| `bge_para_zscore` `tau_r50` / `tau_1ff` | `2.3598` / `9.1082` | `2.0258` / `8.0568` | `2.2587` / `9.1642` | `2.3955` / `8.9976` | `2.3287` / `8.9704` |
| `bge_top2_margin` `tau_r50` / `tau_1ff` | `0.1699` / `0.4439` | `0.1469` / `0.4196` | `0.1598` / `0.4381` | `0.1652` / `0.4381` | `0.1689` / `0.4351` |
| `placement_rescue_oof` `tau_r50` / `tau_1ff` | `0.0858` / `0.3497` | `0.0690` / `0.3085` | `0.0761` / `0.3548` | `0.0804` / `0.3496` | `0.0811` / `0.3348` |
| `bge_local_adj` `tau_r50` / `tau_1ff` | `0.2254` / `0.4930` | `0.1980` / `0.4813` | `0.2037` / `0.4883` | `0.2104` / `0.4896` | `0.2152` / `0.4930` |
| `placement_rescue_oof` `converged` (`grad_norm`) | `True` (`2.30e-14`) | `True` (`1.42e-14`) | `True` (`4.97e-14`) | `True` (`5.71e-14`) | `True` (`3.16e-14`) |
| `placement_rescue_oof` `intercept` | `-3.5215` | `-3.4372` | `-3.3908` | `-3.4833` | `-3.5841` |
| `placement_rescue_oof` `weights` `[loo, z, top2, role]` | `[+0.663, +0.049, +0.382, +0.058]` | `[+0.447, +0.234, +0.335, -0.004]` | `[+0.606, +0.006, +0.401, +0.089]` | `[+0.400, +0.232, +0.406, -0.062]` | `[+0.634, +0.084, +0.380, +0.058]` |

### Task A2 — Full-Enumeration Stress Test (Secondary; `n_positives = 41,646`, `n_negatives = 4,962`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge_centred_loo` | `0.9841` [`0.9775`, `0.9883`] | `0.5006` [`0.4333`, `0.5518`] | `14.00` [`9.00`, `19.67`] | `0.1162` [`0.0891`, `0.1427`] | `0.9949` [`0.9902`, `0.9973`] | `1.04` [`0.54`, `1.62`] | `0.9789` [`0.9673`, `0.9856`] | `0.8703` [`0.8548`, `0.8809`] |
| `bge_para_zscore` | `0.9795` [`0.9704`, `0.9857`] | `0.5022` [`0.4552`, `0.5419`] | `18.21` [`11.08`, `26.25`] | `0.0638` [`0.0460`, `0.0801`] | `0.9863` [`0.9765`, `0.9934`] | `1.54` [`0.62`, `2.71`] | `0.9746` [`0.9619`, `0.9825`] | `0.8553` [`0.8404`, `0.8658`] |
| `bge_top2_margin` | `0.9809` [`0.9724`, `0.9860`] | `0.5016` [`0.4464`, `0.5432`] | `16.92` [`10.54`, `24.21`] | `0.0723` [`0.0492`, `0.0943`] | `0.9921` [`0.9843`, `0.9970`] | `1.00` [`0.38`, `1.88`] | `0.9756` [`0.9630`, `0.9832`] | `0.8576` [`0.8421`, `0.8698`] |
| `placement_rescue_oof` | `0.9845` [`0.9785`, `0.9885`] | `0.5009` [`0.4324`, `0.5532`] | `13.67` [`8.46`, `19.71`] | `0.1042` [`0.0771`, `0.1287`] | `0.9945` [`0.9895`, `0.9971`] | `1.00` [`0.62`, `1.46`] | `0.9797` [`0.9687`, `0.9860`] | `0.8763` [`0.8615`, `0.8878`] |
| `bge_local_adj` *(secondary)* | `0.9810` [`0.9738`, `0.9855`] | `0.4997` [`0.4260`, `0.5563`] | `16.79` [`10.54`, `23.92`] | `0.0839` [`0.0576`, `0.1066`] | `0.9929` [`0.9866`, `0.9964`] | `1.04` [`0.50`, `1.71`] | `0.9764` [`0.9646`, `0.9834`] | `0.8597` [`0.8450`, `0.8701`] |

- **task_a2_full_enum counts (`tp / fp`):**
  - `bge_centred_loo`: `@r50` `20,846 TP / 336 FP`; `@1ff` `4,838 TP / 25 FP`.
  - `bge_para_zscore`: `@r50` `20,915 TP / 437 FP`; `@1ff` `2,656 TP / 37 FP`.
  - `bge_top2_margin`: `@r50` `20,889 TP / 406 FP`; `@1ff` `3,013 TP / 24 FP`.
  - `placement_rescue_oof`: `@r50` `20,860 TP / 328 FP`; `@1ff` `4,341 TP / 24 FP`.
  - `bge_local_adj`: `@r50` `20,811 TP / 403 FP`; `@1ff` `3,494 TP / 25 FP`.

- **task_a2_full_enum paired deltas vs `bge_centred_loo`:**

| Comparison | `delta_pr_auc` [95% CI] | `pr_ci_lo > 0`? | `delta_recall_at_1ff` [95% CI] | `r1ff_ci_lo > 0`? |
| --- | --- | --- | --- | --- |
| `bge_para_zscore_minus_bge_centred_loo` | `-0.0043` [`-0.0062`, `-0.0026`] | No | `-0.0524` [`-0.0737`, `-0.0286`] | No |
| `bge_top2_margin_minus_bge_centred_loo` | `-0.0033` [`-0.0048`, `-0.0022`] | No | `-0.0438` [`-0.0578`, `-0.0313`] | No |
| `placement_rescue_oof_minus_bge_centred_loo` | `+0.0008` [`+0.0001`, `+0.0016`] | Yes | `-0.0119` [`-0.0178`, `-0.0068`] | No |
| `bge_local_adj_minus_bge_centred_loo` | `-0.0025` [`-0.0034`, `-0.0015`] | No | `-0.0323` [`-0.0481`, `-0.0157`] | No |

- **task_a2_full_enum per-fold OOF thresholds & `placement_rescue_oof` Newton-IRLS fits:**

| Arm / Field | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_centred_loo` `tau_r50` / `tau_1ff` | `0.2659` / `0.4935` | `0.2769` / `0.4622` | `0.2589` / `0.4942` | `0.2774` / `0.4937` | `0.2659` / `0.4860` |
| `bge_para_zscore` `tau_r50` / `tau_1ff` | `3.1492` / `9.0720` | `2.9781` / `8.0097` | `3.0471` / `9.0720` | `3.1543` / `8.9484` | `3.0443` / `8.9484` |
| `bge_top2_margin` `tau_r50` / `tau_1ff` | `0.2165` / `0.4432` | `0.2215` / `0.4196` | `0.2113` / `0.4352` | `0.2238` / `0.4352` | `0.2167` / `0.4335` |
| `placement_rescue_oof` `tau_r50` / `tau_1ff` | `0.9677` / `0.9958` | `0.9706` / `0.9953` | `0.9658` / `0.9963` | `0.9706` / `0.9958` | `0.9677` / `0.9958` |
| `bge_local_adj` `tau_r50` / `tau_1ff` | `0.2749` / `0.4897` | `0.2924` / `0.4803` | `0.2737` / `0.4883` | `0.2879` / `0.4892` | `0.2795` / `0.4897` |
| `placement_rescue_oof` `converged` (`grad_norm`) | `True` (`3.88e-13`) | `True` (`2.98e-13`) | `True` (`8.20e-13`) | `True` (`2.83e-13`) | `True` (`4.64e-13`) |
| `placement_rescue_oof` `intercept` | `+3.1528` | `+3.2687` | `+3.0118` | `+3.3260` | `+3.1001` |
| `placement_rescue_oof` `weights` `[loo, z, top2, role]` | `[+1.417, -0.219, +0.466, +0.338]` | `[+1.495, -0.323, +0.576, +0.341]` | `[+1.442, -0.365, +0.564, +0.372]` | `[+1.401, -0.295, +0.576, +0.347]` | `[+1.447, -0.256, +0.535, +0.348]` |

---

## Part B — `G-05` Missing-Move Per-Role Breakdown & Rescue Policies

- **Scope:** `293` eligible `MV-84` sections (`2 <= |M(sec)| <= 7`, `n_positives = 1,121`, `n_negatives = 1,223`), `291` sections with `|S_orig| >= 5` (`n_positives = 1,117`, `n_negatives = 1,211`), `206` sections with `|S_orig| >= 8` (`n_positives = 883`, `n_negatives = 765`), across `24` docs. All `2,000` bootstrap draws valid (`valid_draws = 2000`) for every metric below.

### Base `raw_prob` Summary (`MV-91` Parity Targets)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `length_base_rate` | `0.8270` [`0.8100`, `0.8492`] | `0.5031` [`0.4571`, `0.5605`] | `4.92` [`2.29`, `8.08`] | `0.1249` [`0.0572`, `0.1965`] | `0.8589` [`0.7692`, `0.9200`] | `0.96` [`0.33`, `1.75`] | `0.7586` [`0.7209`, `0.8051`] | `0.7789` [`0.7530`, `0.8065`] |
| `mv84_move_cooc` | `0.8287` [`0.8073`, `0.8465`] | `0.5004` [`0.4620`, `0.5786`] | `4.83` [`2.71`, `7.58`] | `0.2596` [`0.2272`, `0.3226`] | `0.9238` [`0.8829`, `0.9502`] | `1.00` [`0.58`, `1.50`] | `0.8068` [`0.7811`, `0.8378`] | `0.8129` [`0.7875`, `0.8346`] |
| `bge_topic` | `0.8328` [`0.8120`, `0.8562`] | `0.5022` [`0.4541`, `0.5563`] | `4.71` [`2.25`, `7.75`] | `0.1534` [`0.0923`, `0.2124`] | `0.8912` [`0.8226`, `0.9483`] | `0.88` [`0.29`, `1.67`] | `0.7754` [`0.7418`, `0.8165`] | `0.7877` [`0.7617`, `0.8138`] |
| `hybrid_oof` | `0.8356` [`0.8099`, `0.8533`] | `0.4942` [`0.4600`, `0.5607`] | `4.54` [`2.58`, `7.04`] | `0.2703` [`0.2382`, `0.3237`] | `0.9294` [`0.8960`, `0.9500`] | `0.96` [`0.54`, `1.46`] | `0.8127` [`0.7858`, `0.8421`] | `0.8152` [`0.7896`, `0.8346`] |

- **Base `raw_prob` paired `delta_pr_auc` vs `length_base_rate`:**
  - `mv84_move_cooc_minus_base`: `+0.0481` [`+0.0171`, `+0.0755`] (`ci_lo > 0.0`: Yes).
  - `bge_topic_minus_base`: `+0.0168` [`+0.0074`, `+0.0285`] (`ci_lo > 0.0`: Yes).
  - `hybrid_oof_minus_base`: `+0.0540` [`+0.0284`, `+0.0747`] (`ci_lo > 0.0`: Yes).
- **`hybrid_oof` fold `w_star` (`inner_oof_pr_auc`):** fold 0 = `0.70` (`0.8069`), fold 1 = `0.70` (`0.8074`), fold 2 = `0.70` (`0.8031`), fold 3 = `0.55` (`0.7961`), fold 4 = `0.65` (`0.8233`).

### Per-Role Breakdown Across All 8 Substantive Roles

#### `hybrid_oof` (Primary)

| Role (`pos / neg`) | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` (`91 / 202`) | `0.5111` [`0.4021`, `0.6591`] | `0.5055` [`0.2796`, `0.7609`] | `1.83` [`0.71`, `3.33`] | `0.3187` [`0.1407`, `0.5966`] | `0.4915` [`0.3871`, `0.6487`] | `1.25` [`0.38`, `2.46`] | `0.4679` [`0.4008`, `0.5931`] | `0.6660` [`0.5888`, `0.7618`] |
| `state_limitation_or_caveat` (`137 / 156`) | `0.6364` [`0.5227`, `0.7714`] | `0.5109` [`0.2727`, `0.7686`] | `1.67` [`0.46`, `3.29`] | `0.4307` [`0.2275`, `0.6552`] | `0.6556` [`0.5384`, `0.8530`] | `1.29` [`0.21`, `2.83`] | `0.6530` [`0.5466`, `0.7612`] | `0.6801` [`0.6058`, `0.7741`] |
| `compare_or_contrast` (`58 / 235`) | `0.5600` [`0.4117`, `0.7576`] | `0.4828` [`0.3134`, `0.7242`] | `0.92` [`0.29`, `1.79`] | `0.5517` [`0.3703`, `0.7619`] | `0.5333` [`0.3580`, `0.7576`] | `1.17` [`0.29`, `2.38`] | `0.5025` [`0.3198`, `0.7285`] | `0.7853` [`0.6676`, `0.8725`] |
| `define_or_classify` (`64 / 229`) | `0.4198` [`0.2456`, `0.6747`] | `0.5312` [`0.2692`, `0.7931`] | `1.96` [`0.58`, `3.83`] | `0.3125` [`0.1625`, `0.5123`] | `0.4082` [`0.2308`, `0.6875`] | `1.21` [`0.33`, `2.33`] | `0.3943` [`0.2579`, `0.6199`] | `0.7114` [`0.5994`, `0.8048`] |
| `describe_method_or_procedure` (`107 / 186`) | `0.5455` [`0.3773`, `0.7419`] | `0.5047` [`0.3733`, `0.7167`] | `1.88` [`0.67`, `3.58`] | `0.3738` [`0.2750`, `0.5593`] | `0.6250` [`0.4528`, `0.8393`] | `1.00` [`0.25`, `2.00`] | `0.5574` [`0.4137`, `0.7362`] | `0.6529` [`0.5685`, `0.7836`] |
| `report_finding_or_observation` (`260 / 33`) | `0.9559` [`0.8846`, `0.9887`] | `0.5000` [`0.3815`, `0.6321`] | `0.25` [`0.08`, `0.46`] | `0.9731` [`0.9600`, `0.9915`] | `0.9101` [`0.8312`, `0.9487`] | `1.04` [`0.54`, `1.62`] | `0.9493` [`0.8928`, `0.9772`] | `0.7400` [`0.6322`, `0.8333`] |
| `explain_mechanism_or_cause` (`172 / 121`) | `0.7982` [`0.7121`, `0.9062`] | `0.5058` [`0.3471`, `0.6786`] | `0.92` [`0.25`, `1.88`] | `0.5233` [`0.3628`, `0.6882`] | `0.7692` [`0.6833`, `0.8925`] | `1.12` [`0.29`, `2.38`] | `0.7937` [`0.6878`, `0.8966`] | `0.6795` [`0.5854`, `0.7591`] |
| `provide_background_or_context` (`232 / 61`) | `0.8872` [`0.8370`, `0.9700`] | `0.5086` [`0.3512`, `0.7363`] | `0.62` [`0.08`, `1.33`] | `0.6293` [`0.4844`, `0.8398`] | `0.8538` [`0.8009`, `0.9429`] | `1.04` [`0.25`, `2.21`] | `0.8826` [`0.8372`, `0.9592`] | `0.6577` [`0.5980`, `0.7744`] |

#### `mv84_move_cooc` (Secondary)

| Role (`pos / neg`) | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` (`91 / 202`) | `0.4831` [`0.3600`, `0.6081`] | `0.4725` [`0.3689`, `0.6889`] | `1.92` [`0.96`, `3.12`] | `0.2747` [`0.1549`, `0.5000`] | `0.5102` [`0.3947`, `0.6400`] | `1.00` [`0.42`, `1.75`] | `0.4757` [`0.3965`, `0.5819`] | `0.6930` [`0.6334`, `0.7586`] |
| `state_limitation_or_caveat` (`137 / 156`) | `0.6733` [`0.5731`, `0.7722`] | `0.4964` [`0.3309`, `0.6724`] | `1.38` [`0.54`, `2.54`] | `0.4307` [`0.2595`, `0.6148`] | `0.6941` [`0.6087`, `0.8254`] | `1.08` [`0.29`, `2.25`] | `0.6594` [`0.5639`, `0.7444`] | `0.6911` [`0.6208`, `0.7683`] |
| `compare_or_contrast` (`58 / 235`) | `0.5536` [`0.4167`, `0.7500`] | `0.5345` [`0.3509`, `0.7447`] | `1.04` [`0.29`, `2.04`] | `0.5517` [`0.3590`, `0.7500`] | `0.5424` [`0.3929`, `0.7500`] | `1.12` [`0.29`, `2.29`] | `0.5095` [`0.3240`, `0.7327`] | `0.7769` [`0.6518`, `0.8746`] |
| `define_or_classify` (`64 / 229`) | `0.4146` [`0.2745`, `0.6216`] | `0.5312` [`0.2926`, `0.7692`] | `2.00` [`0.71`, `3.92`] | `0.3906` [`0.2093`, `0.6275`] | `0.4808` [`0.3137`, `0.6923`] | `1.12` [`0.42`, `2.08`] | `0.3997` [`0.2613`, `0.6148`] | `0.7175` [`0.6176`, `0.8020`] |
| `describe_method_or_procedure` (`107 / 186`) | `0.4860` [`0.3165`, `0.6813`] | `0.4860` [`0.4037`, `0.6286`] | `2.29` [`0.83`, `4.25`] | `0.3271` [`0.2297`, `0.5128`] | `0.5833` [`0.3823`, `0.8095`] | `1.04` [`0.29`, `2.17`] | `0.5343` [`0.3966`, `0.7179`] | `0.6285` [`0.5603`, `0.7498`] |
| `report_finding_or_observation` (`260 / 33`) | `0.9552` [`0.8824`, `0.9884`] | `0.4923` [`0.3913`, `0.5948`] | `0.25` [`0.08`, `0.46`] | `0.9538` [`0.9262`, `0.9751`] | `0.9051` [`0.8294`, `0.9454`] | `1.08` [`0.50`, `1.75`] | `0.9500` [`0.8900`, `0.9782`] | `0.7422` [`0.6304`, `0.8335`] |
| `explain_mechanism_or_cause` (`172 / 121`) | `0.7748` [`0.6832`, `0.8981`] | `0.5000` [`0.4011`, `0.6471`] | `1.04` [`0.29`, `2.08`] | `0.4709` [`0.3882`, `0.6172`] | `0.7714` [`0.6688`, `0.9111`] | `1.00` [`0.25`, `2.00`] | `0.7821` [`0.6695`, `0.8990`] | `0.6807` [`0.6127`, `0.7666`] |
| `provide_background_or_context` (`232 / 61`) | `0.9070` [`0.8462`, `0.9667`] | `0.5043` [`0.3896`, `0.6847`] | `0.50` [`0.12`, `1.04`] | `0.6422` [`0.5402`, `0.8001`] | `0.8418` [`0.7975`, `0.9160`] | `1.17` [`0.38`, `2.17`] | `0.8830` [`0.8349`, `0.9592`] | `0.6663` [`0.5874`, `0.7891`] |

#### `length_base_rate` (Baseline)

| Role (`pos / neg`) | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` (`91 / 202`) | `0.3712` [`0.2783`, `0.5079`] | `0.5385` [`0.2571`, `0.7813`] | `3.46` [`1.17`, `6.54`] | `0.1978` [`0.0714`, `0.4333`] | `0.3600` [`0.2133`, `0.7000`] | `1.33` [`0.21`, `2.96`] | `0.3688` [`0.2905`, `0.5096`] | `0.5468` [`0.4353`, `0.6893`] |
| `state_limitation_or_caveat` (`137 / 156`) | `0.6140` [`0.5234`, `0.7675`] | `0.5109` [`0.2885`, `0.7627`] | `1.83` [`0.50`, `3.62`] | `0.3650` [`0.1469`, `0.6591`] | `0.6024` [`0.4772`, `0.7875`] | `1.38` [`0.33`, `2.88`] | `0.6178` [`0.4932`, `0.7512`] | `0.6181` [`0.5343`, `0.7202`] |
| `compare_or_contrast` (`58 / 235`) | `0.4167` [`0.2323`, `0.6667`] | `0.4310` [`0.2833`, `0.6731`] | `1.46` [`0.46`, `3.08`] | `0.4310` [`0.2833`, `0.6731`] | `0.4717` [`0.2500`, `0.7660`] | `1.17` [`0.25`, `2.75`] | `0.4599` [`0.2805`, `0.7054`] | `0.7425` [`0.6399`, `0.8457`] |
| `define_or_classify` (`64 / 229`) | `0.3178` [`0.1868`, `0.5218`] | `0.5312` [`0.3455`, `0.7297`] | `3.04` [`1.00`, `5.58`] | `0.2344` [`0.0921`, `0.5085`] | `0.3261` [`0.1410`, `0.7242`] | `1.29` [`0.25`, `2.92`] | `0.3303` [`0.2086`, `0.6058`] | `0.6167` [`0.4969`, `0.7447`] |
| `describe_method_or_procedure` (`107 / 186`) | `0.4015` [`0.2434`, `0.6364`] | `0.4953` [`0.3725`, `0.7037`] | `3.29` [`1.04`, `6.12`] | `0.2150` [`0.1226`, `0.4288`] | `0.5000` [`0.3077`, `0.7500`] | `0.96` [`0.29`, `1.83`] | `0.4404` [`0.2987`, `0.6690`] | `0.5409` [`0.4590`, `0.7144`] |
| `report_finding_or_observation` (`260 / 33`) | `0.8535` [`0.7571`, `0.9151`] | `0.5154` [`0.2132`, `0.8530`] | `0.96` [`0.33`, `1.75`] | `0.5192` [`0.2192`, `0.8530`] | `0.8544` [`0.7592`, `0.9160`] | `0.96` [`0.33`, `1.75`] | `0.8446` [`0.7699`, `0.9220`] | `0.3629` [`0.2445`, `0.5539`] |
| `explain_mechanism_or_cause` (`172 / 121`) | `0.7759` [`0.6642`, `0.9500`] | `0.5233` [`0.3831`, `0.6667`] | `1.08` [`0.12`, `2.42`] | `0.5058` [`0.3769`, `0.6372`] | `0.7909` [`0.6687`, `0.9759`] | `0.96` [`0.04`, `2.25`] | `0.7490` [`0.6431`, `0.8762`] | `0.6312` [`0.5238`, `0.7333`] |
| `provide_background_or_context` (`232 / 61`) | `0.7727` [`0.7261`, `0.9677`] | `0.4397` [`0.1787`, `0.7064`] | `1.25` [`0.04`, `3.00`] | `0.3491` [`0.0649`, `0.6561`] | `0.7570` [`0.7172`, `1.0000`] | `1.08` [`0.00`, `2.75`] | `0.7687` [`0.7319`, `0.8826`] | `0.3946` [`0.2992`, `0.5033`] |

### Rescue Policies (`per_role_calibrated_oof`, `top1_per_section`, `len_gated_ge5`, `len_gated_ge8`, `len_gated_ge5_top1`)

#### `per_role_calibrated_oof` (`293` secs; `1,121 pos / 1,223 neg`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_oof` | `0.7017` [`0.6599`, `0.7683`] | `0.5058` [`0.3839`, `0.6656`] | `10.04` [`4.08`, `18.08`] | `0.1686` [`0.1237`, `0.2431`] | `0.8438` [`0.7870`, `0.8885`] | `1.46` [`0.79`, `2.25`] | `0.8127` [`0.7858`, `0.8421`] | `0.8152` [`0.7896`, `0.8346`] |
| `mv84_move_cooc` | `0.6910` [`0.6434`, `0.7485`] | `0.4987` [`0.4178`, `0.6249`] | `10.42` [`4.88`, `17.75`] | `0.1552` [`0.1218`, `0.2156`] | `0.8529` [`0.7890`, `0.9021`] | `1.25` [`0.71`, `1.88`] | `0.8068` [`0.7811`, `0.8378`] | `0.8129` [`0.7875`, `0.8346`] |
| `length_base_rate` | `0.5863` [`0.5215`, `0.6738`] | `0.4969` [`0.3989`, `0.6216`] | `16.38` [`6.21`, `29.46`] | `0.1124` [`0.0544`, `0.1988`] | `0.7590` [`0.6403`, `0.8239`] | `1.67` [`0.75`, `2.75`] | `0.7586` [`0.7209`, `0.8051`] | `0.7789` [`0.7530`, `0.8065`] |

- **`per_role_calibrated_oof` counts (`tp / fp`) & paired `delta_pr_auc` vs `length_base_rate`:**
  - `hybrid_oof`: `@r50` `567 TP / 241 FP`; `@1ff` `189 TP / 35 FP`; `delta_pr_auc_vs_base` = `+0.0540` [`+0.0284`, `+0.0747`] (`ci_lo > 0.0`: Yes).
  - `mv84_move_cooc`: `@r50` `559 TP / 250 FP`; `@1ff` `174 TP / 30 FP`; `delta_pr_auc_vs_base` = `+0.0481` [`+0.0171`, `+0.0755`] (`ci_lo > 0.0`: Yes).
  - `length_base_rate`: `@r50` `557 TP / 393 FP`; `@1ff` `126 TP / 40 FP`; `delta_pr_auc_vs_base` = `+0.0000` [`+0.0000`, `+0.0000`] (`ci_lo > 0.0`: No).

#### `top1_per_section` (`293` secs; `1,121 pos / 1,223 neg`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_oof` | `0.8254` [`0.7984`, `0.8435`] | `0.4978` [`0.4750`, `0.5393`] | `4.92` [`2.62`, `7.79`] | `0.2596` [`0.2243`, `0.3127`] | `0.9268` [`0.8912`, `0.9483`] | `0.96` [`0.54`, `1.46`] | `0.7436` [`0.7098`, `0.7791`] | `0.7465` [`0.7181`, `0.7666`] |
| `mv84_move_cooc` | `0.8162` [`0.7884`, `0.8366`] | `0.4951` [`0.4492`, `0.5495`] | `5.21` [`2.79`, `8.38`] | `0.2632` [`0.2278`, `0.3180`] | `0.9190` [`0.8750`, `0.9443`] | `1.08` [`0.62`, `1.62`] | `0.7356` [`0.7010`, `0.7770`] | `0.7389` [`0.7166`, `0.7571`] |
| `length_base_rate` | `0.8212` [`0.7985`, `0.8388`] | `0.4915` [`0.4464`, `0.5448`] | `5.00` [`2.50`, `7.96`] | `0.1249` [`0.0572`, `0.1965`] | `0.8589` [`0.7692`, `0.9200`] | `0.96` [`0.33`, `1.75`] | `0.7014` [`0.6507`, `0.7566`] | `0.7301` [`0.6992`, `0.7532`] |

- **`top1_per_section` counts (`tp / fp`) & paired `delta_pr_auc` vs `length_base_rate`:**
  - `hybrid_oof`: `@r50` `558 TP / 118 FP`; `@1ff` `291 TP / 23 FP`; `delta_pr_auc_vs_base` = `+0.0423` [`+0.0147`, `+0.0656`] (`ci_lo > 0.0`: Yes); `delta_pr_auc_vs_uncapped_base` = `-0.0150` [`-0.0385`, `+0.0028`].
  - `mv84_move_cooc`: `@r50` `555 TP / 125 FP`; `@1ff` `295 TP / 26 FP`; `delta_pr_auc_vs_base` = `+0.0342` [`+0.0001`, `+0.0652`] (`ci_lo > 0.0`: Yes); `delta_pr_auc_vs_uncapped_base` = `-0.0231` [`-0.0513`, `+0.0020`].
  - `length_base_rate`: `@r50` `551 TP / 120 FP`; `@1ff` `140 TP / 23 FP`; `delta_pr_auc_vs_base` = `+0.0000` [`+0.0000`, `+0.0000`] (`ci_lo > 0.0`: No); `delta_pr_auc_vs_uncapped_base` = `-0.0572` [`-0.0803`, `-0.0403`].

#### `len_gated_ge5` (`|S_orig| >= 5`, `291` secs; `1,117 pos / 1,211 neg`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_oof` | `0.8333` [`0.8043`, `0.8521`] | `0.4969` [`0.4635`, `0.5609`] | `4.62` [`2.67`, `7.13`] | `0.2802` [`0.2486`, `0.3347`] | `0.9206` [`0.8807`, `0.9452`] | `1.12` [`0.67`, `1.67`] | `0.8132` [`0.7866`, `0.8422`] | `0.8145` [`0.7895`, `0.8341`] |
| `mv84_move_cooc` | `0.8291` [`0.8067`, `0.8484`] | `0.4996` [`0.4613`, `0.5778`] | `4.79` [`2.67`, `7.54`] | `0.2632` [`0.2328`, `0.3255`] | `0.9245` [`0.8821`, `0.9536`] | `1.00` [`0.54`, `1.54`] | `0.8072` [`0.7810`, `0.8389`] | `0.8122` [`0.7875`, `0.8343`] |
| `length_base_rate` | `0.8274` [`0.8103`, `0.8493`] | `0.5022` [`0.4567`, `0.5603`] | `4.88` [`2.29`, `8.00`] | `0.1316` [`0.0668`, `0.2041`] | `0.8647` [`0.7842`, `0.9189`] | `0.96` [`0.38`, `1.67`] | `0.7600` [`0.7229`, `0.8051`] | `0.7781` [`0.7528`, `0.8063`] |

- **`len_gated_ge5` counts (`tp / fp`) & paired `delta_pr_auc` vs `length_base_rate`:**
  - `hybrid_oof`: `@r50` `555 TP / 111 FP`; `@1ff` `313 TP / 27 FP`; `delta_pr_auc_vs_base` = `+0.0532` [`+0.0285`, `+0.0739`] (`ci_lo > 0.0`: Yes).
  - `mv84_move_cooc`: `@r50` `558 TP / 115 FP`; `@1ff` `294 TP / 24 FP`; `delta_pr_auc_vs_base` = `+0.0472` [`+0.0172`, `+0.0752`] (`ci_lo > 0.0`: Yes).
  - `length_base_rate`: `@r50` `561 TP / 117 FP`; `@1ff` `147 TP / 23 FP`; `delta_pr_auc_vs_base` = `+0.0000` [`+0.0000`, `+0.0000`] (`ci_lo > 0.0`: No).

#### `len_gated_ge8` (`|S_orig| >= 8`, `206` secs; `883 pos / 765 neg`) — **Qualifying Subset Policy**

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_oof` | `0.8535` [`0.8310`, `0.8692`] | `0.4949` [`0.4508`, `0.5732`] | `3.12` [`1.58`, `5.00`] | `0.3862` [`0.3401`, `0.4419`] | `0.9266` [`0.9040`, `0.9472`] | `1.12` [`0.50`, `1.96`] | `0.8386` [`0.8155`, `0.8710`] | `0.8056` [`0.7837`, `0.8263`] |
| `mv84_move_cooc` | `0.8438` [`0.8240`, `0.8625`] | `0.5017` [`0.4577`, `0.5928`] | `3.42` [`1.75`, `5.38`] | `0.3284` [`0.2933`, `0.3985`] | `0.9091` [`0.8609`, `0.9482`] | `1.21` [`0.54`, `2.21`] | `0.8322` [`0.8061`, `0.8679`] | `0.8048` [`0.7815`, `0.8278`] |
| `length_base_rate` | `0.8346` [`0.8075`, `0.8711`] | `0.5028` [`0.4576`, `0.5783`] | `3.67` [`1.50`, `6.33`] | `0.3058` [`0.2622`, `0.3683`] | `0.9060` [`0.8566`, `0.9507`] | `1.17` [`0.46`, `2.21`] | `0.7958` [`0.7545`, `0.8499`] | `0.7647` [`0.7401`, `0.8011`] |

- **`len_gated_ge8` counts (`tp / fp`) & paired `delta_pr_auc` vs `length_base_rate`:**
  - `hybrid_oof`: `@r50` `437 TP / 75 FP`; `@1ff` `341 TP / 27 FP`; `delta_pr_auc_vs_base` = `+0.0428` [`+0.0118`, `+0.0715`] (`ci_lo > 0.0`: Yes).
  - `mv84_move_cooc`: `@r50` `443 TP / 82 FP`; `@1ff` `290 TP / 29 FP`; `delta_pr_auc_vs_base` = `+0.0364` [`-0.0009`, `+0.0726`] (`ci_lo > 0.0`: No).
  - `length_base_rate`: `@r50` `444 TP / 88 FP`; `@1ff` `270 TP / 28 FP`; `delta_pr_auc_vs_base` = `+0.0000` [`+0.0000`, `+0.0000`] (`ci_lo > 0.0`: No).

#### `len_gated_ge5_top1` (`|S_orig| >= 5` + `top1`, `291` secs; `1,117 pos / 1,211 neg`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid_oof` | `0.8271` [`0.7993`, `0.8448`] | `0.4969` [`0.4751`, `0.5386`] | `4.83` [`2.62`, `7.63`] | `0.2686` [`0.2343`, `0.3227`] | `0.9174` [`0.8744`, `0.9434`] | `1.12` [`0.67`, `1.67`] | `0.7449` [`0.7108`, `0.7794`] | `0.7467` [`0.7180`, `0.7678`] |
| `mv84_move_cooc` | `0.8156` [`0.7888`, `0.8352`] | `0.4951` [`0.4493`, `0.5498`] | `5.21` [`2.79`, `8.29`] | `0.2677` [`0.2330`, `0.3222`] | `0.9228` [`0.8768`, `0.9513`] | `1.04` [`0.58`, `1.62`] | `0.7368` [`0.7030`, `0.7773`] | `0.7390` [`0.7163`, `0.7585`] |
| `length_base_rate` | `0.8219` [`0.7988`, `0.8390`] | `0.4915` [`0.4464`, `0.5448`] | `4.96` [`2.50`, `7.96`] | `0.1316` [`0.0668`, `0.2041`] | `0.8647` [`0.7842`, `0.9189`] | `0.96` [`0.38`, `1.67`] | `0.7034` [`0.6533`, `0.7567`] | `0.7303` [`0.6982`, `0.7542`] |

- **`len_gated_ge5_top1` counts (`tp / fp`) & paired `delta_pr_auc` vs `length_base_rate`:**
  - `hybrid_oof`: `@r50` `555 TP / 116 FP`; `@1ff` `300 TP / 27 FP`; `delta_pr_auc_vs_base` = `+0.0415` [`+0.0147`, `+0.0655`] (`ci_lo > 0.0`: Yes); `delta_pr_auc_vs_uncapped_base` = `-0.0151` [`-0.0383`, `+0.0036`].
  - `mv84_move_cooc`: `@r50` `553 TP / 125 FP`; `@1ff` `299 TP / 25 FP`; `delta_pr_auc_vs_base` = `+0.0334` [`-0.0000`, `+0.0646`] (`ci_lo > 0.0`: No); `delta_pr_auc_vs_uncapped_base` = `-0.0232` [`-0.0509`, `+0.0022`].
  - `length_base_rate`: `@r50` `549 TP / 119 FP`; `@1ff` `147 TP / 23 FP`; `delta_pr_auc_vs_base` = `+0.0000` [`+0.0000`, `+0.0000`] (`ci_lo > 0.0`: No); `delta_pr_auc_vs_uncapped_base` = `-0.0566` [`-0.0796`, `-0.0402`].

---

## Part C — D-091 `unsupported_candidate` Contextual & Confidence-Gated Ladder

- **Scope:** `6,037` eval sentences (`24` docs), `2,029` paragraphs (`635` fully agreed paragraphs for `C5` / `C5_high_conf`).
- **Loaded `mv90-r313` OOF per-fold `g04_10pct_policy` role cutoffs (`tau_k`, `k = 0..4`):** fold 0 = `0.7909`, fold 1 = `0.8122`, fold 2 = `0.8257`, fold 3 = `0.8197`, fold 4 = `0.8069`.

### Operational Flag Volume (`C0`–`C5_high_conf`, `24` Docs)

| Rule | Unit Scope (`n_units`) | Source | Total Flags | Per-Unit Rate | `flags_per_doc` Mean | `flags_per_doc` Median | `flags_per_doc` Max |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C0` | sentences (`6,037`) | `teacher` | `810` | `0.1342` | `33.75` | `19.5` | `168.0` |
| `C0` | sentences (`6,037`) | `mv84` | `1,336` | `0.2213` | `55.67` | `27.0` | `258.0` |
| `C1` | sentences (`6,037`) | `teacher` | `660` | `0.1093` | `27.50` | `16.0` | `144.0` |
| `C1` | sentences (`6,037`) | `mv84` | `1,038` | `0.1719` | `43.25` | `16.0` | `199.0` |
| `C2` | sentences (`6,037`) | `teacher` | `448` | `0.0742` | `18.67` | `4.5` | `103.0` |
| `C2` | sentences (`6,037`) | `mv84` | `712` | `0.1179` | `29.67` | `8.5` | `147.0` |
| `C3` | sentences (`6,037`) | `teacher` | `660` | `0.1093` | `27.50` | `16.0` | `144.0` |
| `C3` | sentences (`6,037`) | `mv84` | `572` | `0.0947` | `23.83` | `8.5` | `132.0` |
| `C4` | sentences (`6,037`) | `teacher` | `448` | `0.0742` | `18.67` | `4.5` | `103.0` |
| `C4` | sentences (`6,037`) | `mv84` | `401` | `0.0664` | `16.71` | `2.0` | `104.0` |
| `C5` | paragraphs (`2,029`) | `teacher` | `378` | `0.1863` | `15.75` | `6.5` | `78.0` |
| `C5` | paragraphs (`2,029`) | `mv84` | `566` | `0.2790` | `23.58` | `7.5` | `113.0` |
| `C5_high_conf` | paragraphs (`2,029`) | `teacher` | `378` | `0.1863` | `15.75` | `6.5` | `78.0` |
| `C5_high_conf` | paragraphs (`2,029`) | `mv84` | `374` | `0.1843` | `15.58` | `4.5` | `76.0` |

### Primary Agreement & Secondary Diagnostics (`accepted_subset`, `all_eval_vs_teacher`, `all_paras`)

| Rule | Evaluation Slice | Units (`n`) | `kappa` [95% CI] | `precision` [95% CI] | `recall` [95% CI] | Confusion (`tp / fp / fn / tn`) |
| --- | --- | ---: | --- | --- | --- | --- |
| `C0` | Primary (agreed) | `3,516` | `0.7226` [`0.6781`, `0.7531`] | `0.7774` [`0.7424`, `0.8090`] | `0.7975` [`0.7345`, `0.8471`] | `646 / 185 / 164 / 2,521` |
| `C0` | Secondary (`all_eval_vs_teacher`) | `6,037` | `0.5222` [`0.4644`, `0.5680`] | `0.4835` [`0.4258`, `0.5355`] | `0.7975` [`0.7345`, `0.8471`] | `646 / 690 / 164 / 4,537` |
| `C1` | Primary (agreed) | `3,516` | `0.6950` [`0.6249`, `0.7377`] | `0.7609` [`0.7095`, `0.7930`] | `0.7424` [`0.6466`, `0.8102`] | `490 / 154 / 170 / 2,702` |
| `C1` | Secondary (`all_eval_vs_teacher`) | `6,037` | `0.5119` [`0.4437`, `0.5659`] | `0.4721` [`0.4073`, `0.5384`] | `0.7424` [`0.6466`, `0.8102`] | `490 / 548 / 170 / 4,829` |
| `C2` | Primary (agreed) | `3,516` | `0.6719` [`0.5844`, `0.7151`] | `0.7152` [`0.6442`, `0.7569`] | `0.7121` [`0.5844`, `0.7918`] | `319 / 127 / 129 / 2,941` |
| `C2` | Secondary (`all_eval_vs_teacher`) | `6,037` | `0.5049` [`0.4183`, `0.5593`] | `0.4480` [`0.3569`, `0.5215`] | `0.7121` [`0.5844`, `0.7918`] | `319 / 393 / 129 / 5,196` |
| `C3` | Primary (agreed) | `3,516` | `0.5870` [`0.4630`, `0.6593`] | `0.8589` [`0.7906`, `0.8984`] | `0.5167` [`0.3822`, `0.6099`] | `341 / 56 / 319 / 2,800` |
| `C3` | Secondary (`accepted_subset`) | `2,263` | `0.7704` [`0.6887`, `0.8102`] | `0.8589` [`0.7906`, `0.8984`] | `0.7715` [`0.6651`, `0.8360`] | `341 / 56 / 101 / 1,765` |
| `C3` | Secondary (`all_eval_vs_teacher`) | `6,037` | `0.5031` [`0.3981`, `0.5675`] | `0.5962` [`0.4982`, `0.6806`] | `0.5167` [`0.3822`, `0.6099`] | `341 / 231 / 319 / 5,146` |
| `C4` | Primary (agreed) | `3,516` | `0.6098` [`0.4464`, `0.6911`] | `0.8322` [`0.7400`, `0.8786`] | `0.5312` [`0.3534`, `0.6462`] | `238 / 48 / 210 / 3,020` |
| `C4` | Secondary (`accepted_subset`) | `2,263` | `0.7524` [`0.6530`, `0.7922`] | `0.8322` [`0.7400`, `0.8786`] | `0.7438` [`0.6149`, `0.8190`] | `238 / 48 / 82 / 1,895` |
| `C4` | Secondary (`all_eval_vs_teacher`) | `6,037` | `0.5275` [`0.3903`, `0.6003`] | `0.5935` [`0.4585`, `0.6945`] | `0.5312` [`0.3534`, `0.6462`] | `238 / 163 / 210 / 5,426` |
| `C5` | Primary (agreed) | `635` | `0.7566` [`0.7276`, `0.7855`] | `0.7790` [`0.7268`, `0.8445`] | `0.8704` [`0.8209`, `0.9139`] | `141 / 40 / 21 / 433` |
| `C5` | Secondary (`all_paras`) | `2,029` | `0.4980` [`0.4214`, `0.5890`] | `0.5088` [`0.4184`, `0.6233`] | `0.7619` [`0.7020`, `0.8100`] | `288 / 278 / 90 / 1,373` |
| `C5_high_conf` | Primary (agreed) | `635` | `0.6857` [`0.5865`, `0.7454`] | `0.8710` [`0.7732`, `0.9445`] | `0.6667` [`0.5490`, `0.7520`] | `108 / 16 / 54 / 457` |
| `C5_high_conf` | Secondary (`all_paras`) | `2,029` | `0.5332` [`0.4644`, `0.6066`] | `0.6230` [`0.5263`, `0.7476`] | `0.6164` [`0.5223`, `0.6853`] | `233 / 141 / 145 / 1,510` |

---

## Compute Leases, Runtime & Privacy / Integrity Manifest (D-069, D-081)

### Compute Leases

| Step | Lease ID | Claim | Thread Cap | Runtime / Exit | Outcome |
| --- | --- | --- | ---: | --- | --- |
| Step 2 `verify-freeze` | `4bf09dfdb0` | `cpu:2` | 2 | `< 5s`, exit `0` | `ok = true`, strictly `1` file (`freeze.json`) before `run`, all Step 1 SHA-256 digests verified |
| Step 2 `run` | `98f363264e` | `cpu:2` | 2 | `48s`, exit `0` | `$0.00` USD, `0` GPU fits, `0` LLM requests, used `1.1` threads (peak `1.7`), `mv91_parity_max_abs_diff = 0.0`, wrote `results.json`, `freeze.json` unchanged |

### SHA-256 Manifest (`/work/embed-write/output/moves/mv93-r313/` & Frozen Step 1 Inputs)

- **Private output directory (`/work/embed-write/output/moves/mv93-r313/`, gitignored, strictly 2 files):**
  - `freeze.json`: `f12954de08f748257624b031a3e142601d3bc32d5bccd6d3f4eb78b7ce1b533c` *(byte-identical to Step 1)*
  - `results.json`: `4c98a76306ab91c23fb77436b49e5f51f67762ece55aac75c43fe48c1979c5ff`
- **Frozen Step 1 tracked files (unmodified):**
  - `experiments/preregistration/d112_5x_g05_operational_rescue.json`: `63a40086b4d68da6beb2f17f9074ff38e28dc702e7fc122e1dfc9143f2b19c3c`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`

### Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_5x_g05_operational_rescue.py` remains CLI-only and unwired in product code until `G-05` passes.
- **D-023 clean-room audit pending:** This Step 2 PR requires an independent D-023 clean-room audit before reconciliation into `docs/todo.md` / `docs/todo-09-corpus.md`.
- **Provisional / LLM-built (D-110):** NOT a `G-05` pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
- **Privacy hygiene:** Zero corpus text, zero document IDs, zero section IDs, and zero headings appear in this report.
