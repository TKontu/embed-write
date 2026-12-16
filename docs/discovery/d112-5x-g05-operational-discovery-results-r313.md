# MV-91 · D-112 `5×` `MV-84` & BGE-M3 `G-05` Operational Precision/Recall, Unperturbed False-Flag Rate & D-091 Derived Writer-Signal Base-Rate Discovery: Step 2 Results

> **Disclaimer (D-110, D-112, D-115, D-034, D-039, D-040, D-091):** This is a strictly **LLM-built / provisional** operational `G-05` flagging discovery (Strategic Round 167, D-115) directly testing `docs/architecture.md` §6's operational `G-05` gate bars (`Precision >= 0.70 @ Recall >= 0.50` AND `<= 1.0` unperturbed false flag per document) on D-023-audited **`5×` `MV-84`** (`6,037` zero-overlap eval sentences / `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds; PR #1549) plus stored document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Pure CPU execution: **`$0.00` USD** cloud spend, **`0`** GPU fits, **`0`** LLM requests.

- **Row & lane:** MV-91 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A480` (2026-12-16), executing D-034-approved MV-91 Step 1 (`PR #1553`, merge `a2a8fbf4117359ae1b65e0b22139384eb6543487`, strong-model D-034 review on `gemini-4-neon-high` `ready`).
- **Frozen code & preregistration (unmodified):** `experiments/d112_5x_g05_operational_discovery.py` (`0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`), `experiments/preregistration/d112_5x_g05_operational_discovery.json` (`703956cd85bac3a6556cadcc1f0f12801c6648ec00e555491e47288dda851320`).
- **Private output directory:** `/work/embed-write/output/moves/mv91-r313/` (`freeze.json` byte-identical before and after `run`; `results.json` written by Step 2 `run`).
- **Bootstrap basis:** `2,000`-draw whole-document cluster bootstrap across `24` non-MV-33 discovery documents (linear quantiles `[0.025, 0.975]`; seeds `PART_A_PERTURB_SEED = 91001`, `PART_A_SEED = 91100`, `PART_B_SEED = 91200`, `PART_C_SEED = 91300`).
- **Runtime & compute:** `verify-freeze` exited `0` (`ok = true`) under `gq` lease `d70a640e86` (`cpu:2`, thread cap `2`); Step 2 `run` exited `0` in `2m 40s` under `gq` lease `963d6e973b` (`cpu:2`, thread cap `2`, used `0.5` threads, peak `0.6`).

## Exhaustive Pre-Registered Verdicts

| Axis | Pre-Registered Verdict | Selected Arm | Rule Thresholds | Observed Values (Strict OOF) |
| --- | --- | --- | --- | --- |
| Part A (`G-05` Misplaced Move, Task A1 primary) | **`placement_below_g05_operational_bar`** | `bge_centred_loo` | `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0` (else `>= 0.70 / >= 0.50 / > 1.0` -> `placement_meets_precision_but_exceeds_ff_budget`; else `placement_below_g05_operational_bar`) | `precision_at_r50 = 0.1415`, `recall_at_r50 = 0.4837`, `unperturbed_ff_per_doc_at_r50 = 30.08` (`recall_at_1ff = 0.0732`) |
| Part B (`G-05` Missing Move, `raw_prob` primary) | **`missing_move_signal_real_but_below_g05_bar`** | `hybrid_oof` | Beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`) AND `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0` (if beats base but misses bar -> `missing_move_signal_real_but_below_g05_bar`; else `missing_move_fails_g05_route_to_slow_layer`) | `delta_pr_auc vs base = +0.0540` (95% CI `[+0.0282, +0.0748]`, `ci_lo > 0`), `precision_at_r50 = 0.8356`, `recall_at_r50 = 0.4942`, `unperturbed_ff_per_doc_at_r50 = 4.54` (`recall_at_1ff = 0.2703`) |
| Part C (D-091 Derived Signals, `mv84_050` vs agreed teacher) | **`derived_signals_faithful_but_high_volume`** | `mv84_050` (`unsupported`) | `unsupported` `flags_per_doc <= 10.0` AND `unsupported_kappa >= 0.60` -> `derived_signals_actionable_and_faithful`; `unsupported_kappa >= 0.60` AND `flags_per_doc > 10.0` -> `derived_signals_faithful_but_high_volume`; else `derived_signals_noisy_needs_refinement` | `unsupported_kappa = 0.7226` (95% CI `[0.6783, 0.7537]`, `>= 0.60`), full-6,037 `flags_per_doc` mean = `55.67` (`> 10.0`; median `27.0`, max `258.0`) |

**Key operational takeaways (provisional, LLM-built, `24` discovery docs):**
1. **Part A (`G-05` Misplaced Move):** On the realistic 1:1 perturbed-doc setting (Task A1, `246` planted misplacements vs `4,962` unperturbed sentences), `bge_centred_loo` dominates `mv84_role_loo` (`delta_pr_auc = +0.1028`, 95% CI `[+0.0660, +0.1438]`), and `hybrid_oof` adds no gain (`-0.0027`, 95% CI `[-0.0128, +0.0024]`). Even the best arm (`bge_centred_loo`) sits far below the `G-05` operational bar: at `~50%` recall (`0.4837`), precision is only `0.1415` with `30.08` unperturbed false flags per document; enforcing the `<= 1.0` false-flag budget (`realized_ff_per_doc = 1.04`) collapses recall to `0.0732` (`precision = 0.4186`). Task A2 (full enumeration of all `41,646` `(s, p_dest)` pairs) inflates precision (`0.9841`) purely through the `8.4:1` positive-to-negative ratio, while still emitting `14.00` unperturbed false flags per document at `50%` recall and reaching only `0.1162` recall at `1 FF/doc`.
2. **Part B (`G-05` Missing Move):** `hybrid_oof` (`mv84_move_cooc` + `bge_topic`), `mv84_move_cooc`, `mv84_move_plus_marks`, and `bge_topic` all beat `length_base_rate` on `raw_prob` PR-AUC with strictly positive 95% CIs (`hybrid_oof` `+0.0540`, `mv84_move_cooc` `+0.0481`), and `raw_prob` precision at `~50%` recall exceeds `0.82` across arms (`0.8356` for `hybrid_oof`). However, unperturbed false flags remain `4.54/doc` at `tau_r50` (`recall = 0.4942`, vs the `<= 1.0/doc` bar), and enforcing `<= 1.0 FF/doc` (`realized = 0.96/doc`) yields `0.2703` recall at `0.9294` precision. Under `log_odds_lift` (removing per-role base-rate dominance), `mv84_move_plus_marks` (`+0.1283`), `hybrid_oof` (`+0.1264`), and `mv84_move_cooc` (`+0.1263`) show much larger PR-AUC lift over `length_base_rate`, confirming genuine co-occurrence signal, though at `~8.75–9.58 FF/doc` at `50%` recall (`0.115–0.123` recall at `1 FF/doc`).
3. **Part C (D-091 Derived Signals):** `MV-84` (`0.50` threshold) reproduces the agreed teacher's `unsupported_candidate` rule faithfully (`kappa = 0.7226`, `precision = 0.7774`, `recall = 0.7975` on `3,516` agreed sentences), but the rule itself fires heavily (`55.67` flags/doc for `MV-84`, `33.75` flags/doc for agreed teacher across `6,037` sentences), exceeding the `<= 10.0` flags/doc actionability threshold. `overreach_candidate` is very rare (`0.42` flags/doc for `MV-84` at both `0.50` and OOF `t_oof`, `0.25` flags/doc for teacher, only `6` teacher flags and `10` `MV-84` flags across `6,037` sentences), giving noisy agreement (`kappa = 0.3323`, 95% CI `[-0.0012, 0.6663]`, `tp = 2, fp = 4, fn = 4` on `4,020` agreed sentences).

---

## Part A — Operational Cross-Paragraph Placement Flagging (`G-05` Misplaced Move)

- **Scope:** `246` eligible multi-paragraph sections (`>= 2` paragraphs with `>= 2` eval sentences each), `24` docs, `4,962` unperturbed negative sentences, deterministic perturbation seed `91001`. All `2,000` bootstrap draws valid (`valid_draws = 2000`) for every metric below.

### Task A1 — 1:1 Perturbed-Doc Evaluation (Primary; `n_positives = 246`, `n_negatives = 4,962`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge_centred_loo` | `0.1415` [`0.0855`, `0.1813`] | `0.4837` [`0.3584`, `0.6049`] | `30.08` [`18.17`, `43.13`] | `0.0732` [`0.0422`, `0.1209`] | `0.4186` [`0.2692`, `0.5556`] | `1.04` [`0.54`, `1.63`] | `0.1691` [`0.1154`, `0.2230`] | `0.7792` [`0.7292`, `0.8251`] |
| `mv84_role_loo` | `0.0605` [`0.0349`, `0.0829`] | `0.5000` [`0.4096`, `0.5870`] | `79.63` [`50.00`, `110.88`] | `0.0203` [`0.0000`, `0.0446`] | `0.1316` [`0.0000`, `0.2500`] | `1.38` [`0.38`, `2.67`] | `0.0664` [`0.0368`, `0.0936`] | `0.5864` [`0.5121`, `0.6410`] |
| `hybrid_oof` | `0.1390` [`0.0825`, `0.1801`] | `0.4797` [`0.3600`, `0.5920`] | `30.46` [`18.12`, `43.92`] | `0.0650` [`0.0357`, `0.1044`] | `0.3636` [`0.2059`, `0.5172`] | `1.17` [`0.50`, `1.92`] | `0.1665` [`0.1101`, `0.2229`] | `0.7768` [`0.7245`, `0.8232`] |

- **Task A1 counts (`tp / fp`):**
  - `bge_centred_loo`: `@r50` `119 TP / 722 FP`; `@1ff` `18 TP / 25 FP`.
  - `mv84_role_loo`: `@r50` `123 TP / 1,911 FP`; `@1ff` `5 TP / 33 FP`.
  - `hybrid_oof`: `@r50` `118 TP / 731 FP`; `@1ff` `16 TP / 28 FP`.
- **Task A1 paired PR-AUC differences:**
  - `hybrid_minus_bge`: `-0.0027` (95% CI `[-0.0128, +0.0024]`).
  - `bge_minus_role`: `+0.1028` (95% CI `[+0.0660, +0.1438]`).
- **Task A1 per-fold OOF thresholds & `hybrid_oof` weights:**

| Arm / Field | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_centred_loo` `tau_r50` | `0.2023` | `0.1598` | `0.1835` | `0.1762` | `0.2018` |
| `bge_centred_loo` `tau_1ff` | `0.4937` | `0.4633` | `0.4955` | `0.4942` | `0.4894` |
| `mv84_role_loo` `tau_r50` | `0.2354` | `0.1599` | `0.1856` | `0.1603` | `0.1867` |
| `mv84_role_loo` `tau_1ff` | `0.9749` | `0.9501` | `0.9806` | `0.9833` | `0.9873` |
| `hybrid_oof` `tau_r50` | `1.0202` | `0.8259` | `0.9583` | `0.9435` | `1.0287` |
| `hybrid_oof` `tau_1ff` | `2.5727` | `2.3528` | `2.6266` | `2.5727` | `2.4878` |
| `hybrid_oof` `w_star` (`inner_oof_pr_auc`) | `0.00` (`0.1725`) | `0.00` (`0.1655`) | `0.15` (`0.1673`) | `0.00` (`0.1658`) | `0.10` (`0.1786`) |

### Task A2 — Full-Enumeration Stress Test (Secondary; `n_positives = 41,646`, `n_negatives = 4,962`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge_centred_loo` | `0.9841` [`0.9773`, `0.9881`] | `0.5006` [`0.4294`, `0.5555`] | `14.00` [`8.75`, `19.46`] | `0.1162` [`0.0874`, `0.1433`] | `0.9949` [`0.9900`, `0.9975`] | `1.04` [`0.54`, `1.63`] | `0.9789` [`0.9669`, `0.9858`] | `0.8703` [`0.8535`, `0.8815`] |
| `mv84_role_loo` | `0.9463` [`0.9268`, `0.9588`] | `0.5013` [`0.4282`, `0.5636`] | `49.38` [`31.29`, `68.50`] | `0.0188` [`0.0090`, `0.0309`] | `0.9596` [`0.9317`, `0.9823`] | `1.38` [`0.38`, `2.67`] | `0.9432` [`0.9199`, `0.9578`] | `0.7008` [`0.6818`, `0.7128`] |
| `hybrid_oof` | `0.9850` [`0.9792`, `0.9885`] | `0.5009` [`0.4111`, `0.5735`] | `13.21` [`7.92`, `18.96`] | `0.1077` [`0.0754`, `0.1356`] | `0.9945` [`0.9886`, `0.9973`] | `1.04` [`0.54`, `1.58`] | `0.9799` [`0.9684`, `0.9863`] | `0.8760` [`0.8593`, `0.8868`] |

- **Task A2 counts (`tp / fp`):**
  - `bge_centred_loo`: `@r50` `20,846 TP / 336 FP`; `@1ff` `4,838 TP / 25 FP`.
  - `mv84_role_loo`: `@r50` `20,879 TP / 1,185 FP`; `@1ff` `784 TP / 33 FP`.
  - `hybrid_oof`: `@r50` `20,860 TP / 317 FP`; `@1ff` `4,486 TP / 25 FP`.
- **Task A2 paired PR-AUC differences:**
  - `hybrid_minus_bge`: `+0.0010` (95% CI `[+0.0004, +0.0016]`).
  - `bge_minus_role`: `+0.0357` (95% CI `[+0.0269, +0.0477]`).
- **Task A2 per-fold OOF thresholds & `hybrid_oof` weights:**

| Arm / Field | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_centred_loo` `tau_r50` | `0.2659` | `0.2769` | `0.2589` | `0.2774` | `0.2659` |
| `bge_centred_loo` `tau_1ff` | `0.4935` | `0.4622` | `0.4942` | `0.4937` | `0.4860` |
| `mv84_role_loo` `tau_r50` | `0.3668` | `0.3753` | `0.3445` | `0.3733` | `0.3498` |
| `mv84_role_loo` `tau_1ff` | `0.9738` | `0.9501` | `0.9761` | `0.9822` | `0.9848` |
| `hybrid_oof` `tau_r50` | `0.1219` | `0.1820` | `0.0672` | `0.1772` | `0.1124` |
| `hybrid_oof` `tau_1ff` | `1.1256` | `1.0489` | `1.2144` | `1.1938` | `1.1255` |
| `hybrid_oof` `w_star` (`inner_oof_pr_auc`) | `0.15` (`0.9792`) | `0.15` (`0.9823`) | `0.20` (`0.9769`) | `0.15` (`0.9823`) | `0.15` (`0.9790`) |

---

## Part B — Operational Section Missing-Move Flagging (`G-05` Missing Move)

- **Scope:** `293` eligible `MV-84` sections (`2 <= |M(sec)| <= 7`), `24` docs, `n_positives = 1,121`, `n_negatives = 1,223`; secondary `teacher_reference` (`254` eligible sections, `n_positives = 936`, `n_negatives = 1,096`). All `2,000` bootstrap draws valid (`valid_draws = 2000`) for every metric below.

### Primary View: `raw_prob`

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `length_base_rate` | `0.8270` [`0.8110`, `0.8489`] | `0.5031` [`0.4581`, `0.5599`] | `4.92` [`2.25`, `8.08`] | `0.1249` [`0.0580`, `0.2003`] | `0.8589` [`0.7717`, `0.9236`] | `0.96` [`0.33`, `1.75`] | `0.7586` [`0.7213`, `0.8058`] | `0.7789` [`0.7524`, `0.8062`] |
| `mv84_move_cooc` | `0.8287` [`0.8058`, `0.8474`] | `0.5004` [`0.4622`, `0.5820`] | `4.83` [`2.63`, `7.42`] | `0.2596` [`0.2265`, `0.3214`] | `0.9238` [`0.8854`, `0.9512`] | `1.00` [`0.58`, `1.50`] | `0.8068` [`0.7814`, `0.8375`] | `0.8129` [`0.7873`, `0.8349`] |
| `mv84_move_plus_marks` | `0.8221` [`0.7701`, `0.8651`] | `0.4906` [`0.4466`, `0.5722`] | `4.96` [`2.42`, `8.46`] | `0.2569` [`0.2119`, `0.3251`] | `0.9143` [`0.8706`, `0.9563`] | `1.13` [`0.42`, `2.17`] | `0.8021` [`0.7733`, `0.8415`] | `0.8110` [`0.7882`, `0.8379`] |
| `bge_topic` | `0.8328` [`0.8132`, `0.8571`] | `0.5022` [`0.4559`, `0.5556`] | `4.71` [`2.17`, `7.79`] | `0.1534` [`0.0919`, `0.2137`] | `0.8912` [`0.8246`, `0.9500`] | `0.88` [`0.25`, `1.67`] | `0.7754` [`0.7431`, `0.8165`] | `0.7877` [`0.7616`, `0.8144`] |
| `hybrid_oof` | `0.8356` [`0.8097`, `0.8538`] | `0.4942` [`0.4614`, `0.5670`] | `4.54` [`2.50`, `6.96`] | `0.2703` [`0.2390`, `0.3244`] | `0.9294` [`0.8978`, `0.9487`] | `0.96` [`0.54`, `1.42`] | `0.8127` [`0.7882`, `0.8431`] | `0.8152` [`0.7898`, `0.8344`] |
| `teacher_reference` *(secondary, 254 secs)* | `0.6508` [`0.6040`, `0.7076`] | `0.4979` [`0.4456`, `0.5895`] | `10.42` [`5.00`, `16.96`] | `0.1474` [`0.1263`, `0.1862`] | `0.8364` [`0.7912`, `0.8707`] | `1.13` [`0.58`, `1.75`] | `0.6670` [`0.6151`, `0.7261`] | `0.6884` [`0.6637`, `0.7074`] |

- **Part B `raw_prob` paired PR-AUC deltas vs `length_base_rate`:**

| Comparison | `delta_pr_auc` | 95% CI | `ci_lo > 0.0`? |
| --- | ---: | --- | --- |
| `mv84_move_cooc - length_base_rate` | `+0.0481` | `[+0.0169, +0.0759]` | Yes |
| `mv84_move_plus_marks - length_base_rate` | `+0.0434` | `[+0.0087, +0.0788]` | Yes |
| `bge_topic - length_base_rate` | `+0.0168` | `[+0.0071, +0.0285]` | Yes |
| `hybrid_oof - length_base_rate` | `+0.0540` | `[+0.0282, +0.0748]` | Yes |

- **Part B `raw_prob` counts (`tp / fp`):**
  - `length_base_rate`: `@r50` `564 TP / 118 FP`; `@1ff` `140 TP / 23 FP`.
  - `mv84_move_cooc`: `@r50` `561 TP / 116 FP`; `@1ff` `291 TP / 24 FP`.
  - `mv84_move_plus_marks`: `@r50` `550 TP / 119 FP`; `@1ff` `288 TP / 27 FP`.
  - `bge_topic`: `@r50` `563 TP / 113 FP`; `@1ff` `172 TP / 21 FP`.
  - `hybrid_oof`: `@r50` `554 TP / 109 FP`; `@1ff` `303 TP / 23 FP`.
  - `teacher_reference`: `@r50` `466 TP / 250 FP`; `@1ff` `138 TP / 27 FP`.

### Secondary View: `log_odds_lift` (`logit(P) - logit(base_rate_r_train_k)`)

| Arm | `precision_at_r50` [95% CI] | `recall_at_r50` [95% CI] | `unperturbed_ff_per_doc_at_r50` [95% CI] | `recall_at_1ff` [95% CI] | `precision_at_1ff` [95% CI] | `realized_ff_per_doc_at_1ff` [95% CI] | `pr_auc` [95% CI] | `roc_auc` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `length_base_rate` | `0.5983` [`0.5527`, `0.6858`] | `0.5156` [`0.3666`, `0.6526`] | `16.17` [`5.63`, `30.42`] | `0.0482` [`0.0189`, `0.1140`] | `0.6835` [`0.5053`, `0.8171`] | `1.04` [`0.38`, `1.96`] | `0.5865` [`0.5290`, `0.6803`] | `0.6566` [`0.5911`, `0.7144`] |
| `mv84_move_cooc` | `0.7308` [`0.6932`, `0.7903`] | `0.5085` [`0.4206`, `0.6355`] | `8.75` [`4.00`, `15.42`] | `0.1151` [`0.0847`, `0.1731`] | `0.8323` [`0.7786`, `0.8883`] | `1.08` [`0.50`, `1.75`] | `0.7128` [`0.6735`, `0.7628`] | `0.7302` [`0.6984`, `0.7597`] |
| `mv84_move_plus_marks` | `0.7078` [`0.6530`, `0.7752`] | `0.4969` [`0.3993`, `0.6380`] | `9.58` [`4.04`, `17.08`] | `0.1204` [`0.0868`, `0.1749`] | `0.8333` [`0.7979`, `0.8817`] | `1.13` [`0.46`, `1.96`] | `0.7148` [`0.6768`, `0.7706`] | `0.7357` [`0.7079`, `0.7715`] |
| `bge_topic` | `0.6205` [`0.5669`, `0.7109`] | `0.5120` [`0.3817`, `0.6507`] | `14.63` [`5.00`, `27.46`] | `0.0526` [`0.0234`, `0.1142`] | `0.7108` [`0.5728`, `0.8313`] | `1.00` [`0.33`, `1.88`] | `0.6012` [`0.5418`, `0.6923`] | `0.6718` [`0.6048`, `0.7274`] |
| `hybrid_oof` | `0.7232` [`0.6860`, `0.7882`] | `0.5058` [`0.4072`, `0.6402`] | `9.04` [`3.87`, `16.50`] | `0.1231` [`0.0862`, `0.1904`] | `0.8364` [`0.7895`, `0.8824`] | `1.13` [`0.54`, `1.79`] | `0.7129` [`0.6733`, `0.7627`] | `0.7312` [`0.6983`, `0.7604`] |
| `teacher_reference` *(secondary, 254 secs)* | `0.5779` [`0.5329`, `0.6484`] | `0.5032` [`0.3939`, `0.6415`] | `14.33` [`6.46`, `24.92`] | `0.0502` [`0.0288`, `0.0863`] | `0.6438` [`0.5312`, `0.7917`] | `1.08` [`0.38`, `2.04`] | `0.5674` [`0.5106`, `0.6455`] | `0.6037` [`0.5747`, `0.6341`] |

- **Part B `log_odds_lift` paired PR-AUC deltas vs `length_base_rate`:**

| Comparison | `delta_pr_auc` | 95% CI | `ci_lo > 0.0`? |
| --- | ---: | --- | --- |
| `mv84_move_cooc - length_base_rate` | `+0.1263` | `[+0.0635, +0.1615]` | Yes |
| `mv84_move_plus_marks - length_base_rate` | `+0.1283` | `[+0.0676, +0.1722]` | Yes |
| `bge_topic - length_base_rate` | `+0.0147` | `[+0.0058, +0.0229]` | Yes |
| `hybrid_oof - length_base_rate` | `+0.1264` | `[+0.0650, +0.1614]` | Yes |

- **Part B `log_odds_lift` counts (`tp / fp`):**
  - `length_base_rate`: `@r50` `578 TP / 388 FP`; `@1ff` `54 TP / 25 FP`.
  - `mv84_move_cooc`: `@r50` `570 TP / 210 FP`; `@1ff` `129 TP / 26 FP`.
  - `mv84_move_plus_marks`: `@r50` `557 TP / 230 FP`; `@1ff` `135 TP / 27 FP`.
  - `bge_topic`: `@r50` `574 TP / 351 FP`; `@1ff` `59 TP / 24 FP`.
  - `hybrid_oof`: `@r50` `567 TP / 217 FP`; `@1ff` `138 TP / 27 FP`.
  - `teacher_reference`: `@r50` `471 TP / 344 FP`; `@1ff` `47 TP / 26 FP`.

### Part B Per-Fold OOF Thresholds & `hybrid_oof` Weights

| Arm / Field | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hybrid_oof` `w_star` (`raw_prob` / `inner_pr_auc`) | `0.70` (`0.8069`) | `0.70` (`0.8074`) | `0.70` (`0.8031`) | `0.55` (`0.7961`) | `0.65` (`0.8233`) |
| `hybrid_oof` `w_star_lift` (`lift` / `inner_pr_auc`) | `1.00` (`0.7107`) | `0.95` (`0.7192`) | `1.00` (`0.7008`) | `0.95` (`0.6753`) | `0.90` (`0.7379`) |
| `raw_prob` `length_base_rate` `tau_r50` / `tau_1ff` | `0.7080` / `0.8718` | `0.7224` / `0.8756` | `0.6861` / `0.8698` | `0.7492` / `0.8683` | `0.7056` / `0.8580` |
| `raw_prob` `mv84_move_cooc` `tau_r50` / `tau_1ff` | `0.6873` / `0.8925` | `0.7137` / `0.8979` | `0.6802` / `0.9093` | `0.7029` / `0.9093` | `0.7030` / `0.8981` |
| `raw_prob` `mv84_move_plus_marks` `tau_r50` / `tau_1ff` | `0.7127` / `0.9061` | `0.7425` / `0.9190` | `0.7127` / `0.9197` | `0.7329` / `0.9197` | `0.7425` / `0.9170` |
| `raw_prob` `bge_topic` `tau_r50` / `tau_1ff` | `0.7074` / `0.8683` | `0.7198` / `0.8684` | `0.6948` / `0.8649` | `0.7423` / `0.8617` | `0.7045` / `0.8479` |
| `raw_prob` `hybrid_oof` `tau_r50` / `tau_1ff` | `0.6288` / `0.7468` | `0.6349` / `0.7471` | `0.6202` / `0.7470` | `0.6301` / `0.7468` | `0.6356` / `0.7453` |
| `raw_prob` `teacher_reference` `tau_r50` / `tau_1ff` | `0.5074` / `0.8388` | `0.5093` / `0.8430` | `0.5007` / `0.8559` | `0.5191` / `0.8429` | `0.5258` / `0.8445` |
| `lift` `length_base_rate` `tau_r50` / `tau_1ff` | `-0.0035` / `1.2935` | `-0.0211` / `1.2682` | `-0.0073` / `1.3140` | `-0.0224` / `1.2950` | `0.0230` / `1.4155` |
| `lift` `mv84_move_cooc` `tau_r50` / `tau_1ff` | `0.3711` / `2.2476` | `0.4394` / `2.2120` | `0.3543` / `2.4266` | `0.2734` / `2.2902` | `0.5482` / `2.4266` |
| `lift` `mv84_move_plus_marks` `tau_r50` / `tau_1ff` | `0.4267` / `2.3042` | `0.6176` / `2.3946` | `0.4935` / `2.7362` | `0.4408` / `2.5116` | `0.6809` / `2.7362` |
| `lift` `bge_topic` `tau_r50` / `tau_1ff` | `0.0213` / `1.3595` | `0.0074` / `1.2344` | `0.0117` / `1.3741` | `-0.0122` / `1.2778` | `0.0605` / `1.4214` |
| `lift` `hybrid_oof` `tau_r50` / `tau_1ff` | `0.3036` / `1.4406` | `0.3380` / `1.4328` | `0.2861` / `1.5117` | `0.1922` / `1.4524` | `0.4053` / `1.5443` |
| `lift` `teacher_reference` `tau_r50` / `tau_1ff` | `0.2962` / `1.9915` | `0.1816` / `2.0035` | `0.2207` / `2.0747` | `0.2163` / `1.8936` | `0.3932` / `2.1118` |

---

## Part C — D-091 Derived Writer-Signal Operational Base Rates (`unsupported` & `overreach`)

- **Scope:** Full `6,037` eval sentences (`24` docs) for volume reporting; agreed-teacher subset for primary agreement (`n_agreed_eval = 3,516` for `unsupported`; `n_agreed_eval = 4,020` for `overreach`); full `6,037` `all_eval_vs_teacher` reported as secondary diagnostic.
- **Nested-CV OOF `boosted` thresholds (`boosted_oof_thresholds`):** fold 0 = `0.625`, fold 1 = `0.425`, fold 2 = `0.450`, fold 3 = `0.425`, fold 4 = `0.625`.

### Full-Corpus Operational Flag Volume (`n_sentences = 6,037`, `24` docs)

| Signal | Source | Total Flags | Per-Sentence Rate | `flags_per_doc` Mean | `flags_per_doc` Median | `flags_per_doc` Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `unsupported_candidate` | `teacher` (agreed) | `810` | `0.1342` | `33.75` | `19.5` | `168.0` |
| `unsupported_candidate` | `mv84_050` | `1,336` | `0.2213` | `55.67` | `27.0` | `258.0` |
| `overreach_candidate` | `teacher` (agreed) | `6` | `0.0010` | `0.25` | `0.0` | `2.0` |
| `overreach_candidate` | `mv84_050` | `10` | `0.0017` | `0.42` | `0.0` | `2.0` |
| `overreach_candidate` | `mv84_oof` | `10` | `0.0017` | `0.42` | `0.0` | `2.0` |

### Primary Agreement (Agreed-Teacher Subset) & Secondary Full-Eval Diagnostic

| Signal | Comparison | Scope (`n_sentences`) | `kappa` [95% CI] | `precision` [95% CI] | `recall` [95% CI] | Confusion (`tp / fp / fn / tn`) | `valid_draws` (`k / p / r`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `unsupported_candidate` | `mv84_050_vs_teacher` *(primary)* | Agreed (`3,516`) | `0.7226` [`0.6783`, `0.7537`] | `0.7774` [`0.7418`, `0.8085`] | `0.7975` [`0.7342`, `0.8464`] | `646 / 185 / 164 / 2,521` | `2000 / 2000 / 2000` |
| `unsupported_candidate` | `all_eval_vs_teacher` *(secondary)* | All eval (`6,037`) | `0.5222` [`0.4621`, `0.5683`] | `0.4835` [`0.4234`, `0.5363`] | `0.7975` [`0.7342`, `0.8464`] | `646 / 690 / 164 / 4,537` | `2000 / 2000 / 2000` |
| `overreach_candidate` | `mv84_050_vs_teacher` *(primary)* | Agreed (`4,020`) | `0.3323` [`-0.0012`, `0.6663`] | `0.3333` [`0.0000`, `0.8333`] | `0.3333` [`0.0000`, `1.0000`] | `2 / 4 / 4 / 4,010` | `2000 / 1979 / 1976` |
| `overreach_candidate` | `mv84_oof_vs_teacher` *(primary)* | Agreed (`4,020`) | `0.3323` [`-0.0011`, `0.6664`] | `0.3333` [`0.0000`, `1.0000`] | `0.3333` [`0.0000`, `1.0000`] | `2 / 4 / 4 / 4,010` | `2000 / 1974 / 1978` |
| `overreach_candidate` | `all_eval_vs_teacher` (`mv84_050`, *secondary*) | All eval (`6,037`) | `0.2491` [`-0.0010`, `0.4993`] | `0.2000` [`0.0000`, `0.4167`] | `0.3333` [`0.0000`, `1.0000`] | `2 / 8 / 4 / 6,023` | `2000 / 1997 / 1976` |
| `overreach_candidate` | `all_eval_vs_teacher` (`mv84_oof`, *secondary*) | All eval (`6,037`) | `0.2491` [`-0.0009`, `0.4993`] | `0.2000` [`0.0000`, `0.4286`] | `0.3333` [`0.0000`, `1.0000`] | `2 / 8 / 4 / 6,023` | `2000 / 1998 / 1978` |

---

## Compute Leases, Runtime & Privacy / Integrity Manifest (D-069, D-081)

### Compute Leases

| Step | Lease ID | Claim | Thread Cap | Runtime / Exit | Outcome |
| --- | --- | --- | ---: | --- | --- |
| Step 2 `verify-freeze` | `d70a640e86` | `cpu:2` | 2 | `< 5s`, exit `0` | `ok = true`, strictly `1` file (`freeze.json`) before `run`, all Step 1 SHA-256 digests verified |
| Step 2 `run` | `963d6e973b` | `cpu:2` | 2 | `2m 40s`, exit `0` | `$0.00` USD, `0` GPU fits, `0` LLM requests, used `0.5` threads (peak `0.6`), wrote `results.json`, `freeze.json` unchanged |

### SHA-256 Manifest (`/work/embed-write/output/moves/mv91-r313/` & Frozen Step 1 Inputs)

- **Private output directory (`/work/embed-write/output/moves/mv91-r313/`, gitignored, strictly 2 files):**
  - `freeze.json`: `a912d6ebd5e110198508f3add9f13813e0fd16d049aa01ba5c2fad4b5ebe342e` *(byte-identical to Step 1)*
  - `results.json`: `cd19afd4859fbd49650d76fbd0f33dfb45f7b05b1bbda1b6e98cfc48cd6a3b02`
- **Frozen Step 1 tracked files (unmodified):**
  - `experiments/preregistration/d112_5x_g05_operational_discovery.json`: `703956cd85bac3a6556cadcc1f0f12801c6648ec00e555491e47288dda851320`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`

### Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_5x_g05_operational_discovery.py` remains CLI-only and unwired in product code until `G-05` passes.
- **D-023 clean-room audit pending:** This Step 2 PR requires an independent D-023 clean-room audit before reconciliation into `docs/todo.md` / `docs/todo-09-corpus.md`.
- **Provisional / LLM-built (D-110):** NOT a `G-05` pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
- **Privacy hygiene:** Zero corpus text, zero document IDs, zero section IDs, and zero headings appear in this report.
