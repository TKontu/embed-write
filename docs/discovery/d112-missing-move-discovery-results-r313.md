# MV-87 · D-112 v3 Stage-1 Missing-Move & Section Move-Composition Discovery (G-05 missing-move test per D-039 & D-040 item 4): Step 2 Results

> **Disclaimer (D-110, D-112, D-034, D-039, D-040):** This is a strictly **LLM-built / provisional** Stage-1 missing-move & section move-composition discovery (`G-05` missing-move test per D-039 and D-040 item 4: "against a rival that uses topical similarity alone") on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation, PR #1529), compared against a length-conditioned base-rate rival (`length_base_rate`) and PL-01's winning document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 2 ran strictly pure CPU (`$0.00` USD cloud spend, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded) against the D-034-approved Step 1 freeze (`PR #1543`, merge `1fd2aa7d0734ca465d4120697c7b7830591028a9`).

- **Row & lane:** MV-87 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A467` (2026-12-16).
- **Predecessor freeze:** `docs/discovery/d112-missing-move-discovery-r313.md` (`PR #1543`, merge `1fd2aa7d0734ca465d4120697c7b7830591028a9`, strong-model D-034 review on `gemini-4-neon-high` `ready` `issuecomment-7770396042`, `0` blocking, `0` material). Zero Step 1 code, test, preregistration, doc, or freeze files were modified; `/work/embed-write/output/moves/mv87-r313/freeze.json` remained byte-identical before and after Step 2.
- **Settings (pinned in Step 1):** `R = 8` substantive roles (excluding `other`), pure-NumPy L2 logistic regression (`λ = 1.0` for `length_base_rate` and `move_cooc`; `λ_len = 1.0, λ_topic = 10.0` for `bge_topic`, unpenalized intercept, damped Newton-IRLS primal / Schur+Woodbury dual, Armijo backtracking, `max(abs(grad)) <= 1e-12`, all models converged cleanly with zero fail-closed triggers), nested inner 4-fold LOFO hybrid grid `w ∈ {0.00, 0.05, ..., 1.00}` (`21` grid points, smallest-`w` tie-break), `hybrid_fixed_w = 0.50`, `tie_atol = 1e-12`, `bootstrap_draws = 2,000` (whole-document cluster bootstrap, linear quantiles `[0.025, 0.975]`, seeds `mv75_boot = 87100`, `mv78_boot = 87200`).
- **Private outputs (`/work/embed-write/output/moves/mv87-r313/`):** `freeze.json` (unchanged: `29ad8d73d290352ef4c0dcd88c2df8f975563582d46e25c74b6dddb7241eb3db`) and `results.json` (`7bdd5ff71b3c4ebab32c60065c04e0d20540b91f4c529bbc28cb18f1ed492bb4`).

## Pre-Registered Exhaustive Verdicts (`evaluate_verdicts`)

| Verdict Axis | Outcome | Pre-Registered Rule & Exact Threshold Checks |
| --- | --- | --- |
| `move_vs_base_verdict` | **`move_cooc_marginal_or_mixed`** | **`move_cooc_beats_base_rate` NOT met (teacher Task A `missing_pair_acc` `move_cooc - length_base_rate`):** `mv75_move_minus_base_ci_lo = -0.075669 <= 0.0` (fail; point `-0.033750`, CI `[-0.075669, +0.009488]`) and `mv78_move_minus_base_delta = -0.015587 <= 0.0` (fail; CI `[-0.037765, +0.007697]`). **`move_cooc_hurts_vs_base_rate` NOT met:** `mv75_move_minus_base_ci_hi = +0.009488 >= 0.0` (fail). **`move_cooc_marginal_or_mixed` MET** (exhaustive fallback). |
| `topic_vs_move_verdict` | **`comparable_or_mixed`** | **`topic_beats_move` NOT met (teacher Task A `missing_pair_acc` `bge_topic - move_cooc`):** `mv75_topic_minus_move_ci_lo = -0.006197 <= 0.0` (fail; point `+0.035000`, CI `[-0.006197, +0.075302]`), while `mv78_topic_minus_move_delta = +0.018509 > 0.0` (pass; CI `[-0.004814, +0.037269]`). **`move_beats_topic` NOT met:** `mv75_topic_minus_move_ci_hi = +0.075302 >= 0.0` (fail). **`comparable_or_mixed` MET** (exhaustive fallback). |
| `hybrid_vs_topic_verdict` | **`moves_redundant_or_marginal_vs_topic`** | **`moves_add_beyond_topic` NOT met (teacher Task A `missing_pair_acc` `hybrid_oof - bge_topic`):** `mv75_hybrid_minus_topic_ci_lo = -0.009574 <= 0.0` (fail; point `+0.003750`, CI `[-0.009574, +0.017442]`), although `mv78_hybrid_minus_topic_delta = +0.006819 > 0.0` (pass; external CI `[+0.000942, +0.015332]` is strictly positive). **`moves_hurt_topic` NOT met:** `mv75_hybrid_minus_topic_ci_hi = +0.017442 >= 0.0` (fail). **`moves_redundant_or_marginal_vs_topic` MET** (exhaustive fallback). |
| `student_missing_transfer_verdict` | **`student_weak_or_mixed_externally`** | **Primary (`MV-78` `all_student_eligible` `mv76_soft`, Task A `move_cooc - length_base_rate`):** `student_transfers_missing_moves` NOT met (`ci_lo = -0.024964 <= 0.0`), `student_hurts_vs_base` NOT met (`ci_hi = +0.007110 >= 0.0`); point `-0.002516`, CI `[-0.024964, +0.007110]`. |
| Diagnostic · `all_student_eligible_mv76_hard` | **`student_weak_or_mixed_externally`** | `MV-78` `all_student_eligible` `mv76_hard` Task A `move_minus_base`: point `-0.012579`, CI `[-0.033075, +0.002184]` (straddles zero). |
| Diagnostic · `teacher_eligible_mv76_soft` | **`student_weak_or_mixed_externally`** | `MV-78` `teacher_eligible` `mv76_soft` Task A `move_minus_base`: point `-0.041890`, CI `[-0.087047, +0.002326]` (straddles zero). |
| Diagnostic · `teacher_eligible_mv76_hard` | **`student_weak_or_mixed_externally`** | `MV-78` `teacher_eligible` `mv76_hard` Task A `move_minus_base`: point `-0.037506`, CI `[-0.068528, +0.000647]` (straddles zero). |

**Headline scientific takeaway (provisional, LLM-built):**
1. **On Task A (`missing_pair_acc`, planted single-role deletion), `length_base_rate` is already a strong baseline and neither standalone `move_cooc` nor standalone `bge_topic` meaningfully beats it:** `length_base_rate` reaches `0.7056` on `MV-75` teacher, `0.7258` on `MV-78` teacher, and `0.8214` on `MV-78` `all_student_eligible` because role prevalence varies sharply across the 8 substantive roles and scales with section length. Standalone `move_cooc` (`15` features fit on `~120` training sections per fold) incurs finite-sample variance when ranking *across* different role classifiers (`move_minus_base = -0.0338` `[-0.0757, +0.0095]` on `MV-75` teacher; `-0.0156` `[-0.0378, +0.0077]` on `MV-78` teacher; `-0.0025` `[-0.0250, +0.0071]` on `MV-78` `all_student_eligible` `mv76_soft`). Standalone `bge_topic` (`1,025` dims, `λ_topic = 10.0`) stays nearly identical to `length_base_rate` (`topic_minus_base = +0.0013` on `MV-75` teacher, `+0.0029` on `MV-78` teacher, `+0.0025` on `MV-78` `all_student_eligible`).
2. **Combining `bge_topic` and `move_cooc` (`hybrid_oof`) produces small, consistent Task A gains that clear zero externally on `MV-78` teacher but remain marginal on `MV-75`:** teacher `hybrid_minus_topic` is `+0.0038` (`[-0.0096, +0.0174]`) on `MV-75` and `+0.0068` (`[+0.0009, +0.0153]`) on unseen `MV-78`, while `hybrid_minus_move` is strictly positive on both splits (`+0.0388` `[+0.0062, +0.0705]` on `MV-75`; `+0.0253` `[+0.0034, +0.0398]` on `MV-78`). Because `MV-75` `hybrid_minus_topic` straddles zero, the pre-registered verdict is `moves_redundant_or_marginal_vs_topic`.
3. **On size-bias-free Task B (`presence_macro_auc`, within-role leave-role-out presence prediction — where cross-role prevalence cannot help), move co-occurrence separates strongly from both `length_base_rate` and `bge_topic` externally and on the full student surface:**
   - On unseen `MV-78` `all_student_eligible` (`179` sections), `move_cooc` achieves `0.6693` (`mv76_soft`) and `0.6468` (`mv76_hard`) vs. `0.5669` (`length_base_rate`) and `0.5865` (`bge_topic`): `move_minus_base = +0.1025` (`[+0.0646, +0.1556]`) and `topic_minus_move = -0.0828` (`[-0.1300, -0.0331]`) for `mv76_soft` (and `+0.0799` `[+0.0347, +0.1440]` / `-0.0603` `[-0.1163, -0.0079]` for `mv76_hard`), while `hybrid_oof` and `hybrid_fixed_050` lift `bge_topic` by `+0.0449` (`[+0.0186, +0.0908]`) and `+0.0657` (`[+0.0423, +0.1051]`) on `mv76_soft`.
   - On unseen `MV-78` teacher (`174` sections), `move_cooc` reaches `0.6052` vs. `0.5591` (`length_base_rate`) and `0.5640` (`bge_topic`), and both `hybrid_oof` (`+0.0184` `[+0.0057, +0.0289]`) and `hybrid_fixed_050` (`+0.0369` `[+0.0071, +0.0658]`) significantly beat `bge_topic`.
   - On `MV-75` OOF `all_student_eligible` (`24` docs, `159` sections), `move_cooc` also leads (`0.7270` `mv76_soft`, `0.7164` `mv76_hard` vs. `0.6688` `length_base_rate` and `0.6871` `bge_topic`), with `hybrid_fixed_050` reaching `0.7351` (`hybrid_fixed_minus_topic = +0.0480` `[+0.0001, +0.0810]`).
   - On `MV-75` teacher (`24` docs, `151` sections), `length_base_rate` (`0.6794`), `bge_topic` (`0.6810`), `move_cooc` (`0.6603`), `hybrid_oof` (`0.6867`), and `hybrid_fixed_050` (`0.6878`) are statistically indistinguishable (all 6 paired diffs straddle zero).

## Size-Bias-Free Task B Reading Alongside Task A

Task A (`missing_pair_acc`) ranks *across* roles within a section (`r` vs. absent roles `c ∈ A(sec)`), so cross-role base-rate differences (`report_finding_or_observation` and `provide_background_or_context` appear in most sections, whereas `compare_or_contrast` and `define_or_classify` are rarer) allow `length_base_rate` alone to score `0.706–0.821`. Task B (`presence_macro_auc`) computes Mann-Whitney AUC *within* each role `r` separately (positives `S_{-r}` vs. negatives `S_orig`), completely removing cross-role prevalence and isolating genuine within-role predictability beyond section length:
- **Within-role `bge_topic` adds only a tiny lift over `length_base_rate`** (`+0.0017` on `MV-75` teacher, `+0.0048` on `MV-78` teacher, `+0.0183` on `MV-75` `all_student_eligible`, `+0.0197` on `MV-78` `all_student_eligible`), showing that a section's topical centroid barely predicts which specific rhetorical move is missing once section length is controlled.
- **Within-role `move_cooc` and `hybrid_*` carry real section-composition signal on `MV-78` and on the full `MV-76` student surface** (`+0.0461` to `+0.1025` macro AUC over `length_base_rate` on `MV-78` teacher and `all_student_eligible`, and `+0.0116` to `+0.0657` `hybrid_* - bge_topic` across all 5 `MV-78` arms with strictly positive 95% CIs), though `MV-75` teacher Task B remains flat (`-0.0191` `move_minus_base`, `+0.0057` `hybrid_minus_topic`).
- **Bootstrap valid-draw counts:** Every Task A metric, every Task B `presence_macro_auc`, and every paired diff has `2,000 / 2,000` valid draws across all 10 arms. A few individual `per_role_auc` entries have `1,952–1,999 / 2,000` valid draws where a whole-document bootstrap resample contained zero positives or zero negatives for a high-prevalence or rare role (reported explicitly in every per-role table below).

## Per-Fold Nested Inner-LOFO Hybrid Parameters (`oof_fold_params`, Folds `0..4`)

For each outer fold `k ∈ {0..4}`, an inner 4-fold LOFO over `MV-75` folds `!= k` computes inner-OOF Task A pair margins `(Δ_topic, Δ_move)`, population stds `(σ_topic_k, σ_move_k)` (`ddof = 0`), and `w_k^* ∈ {0.00, 0.05, ..., 1.00}` maximizing inner-OOF Task A `missing_pair_acc` (smallest-`w` tie-break), applied strictly out-of-fold to `MV-75` fold `k` and unseen `MV-78` documents in `mv75_fold = k`.


### Teacher (`MV-75` `teacher_eligible`, applied to `MV-75` OOF & `MV-78` teacher)

| Fold `k` | `n_inner_oof_pairs` | `σ_topic_k` | `σ_move_k` | `w_k^*` | Inner-OOF `missing_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,367 | `1.164280` | `2.422977` | `0.35` | `0.716167` |
| 1 | 1,229 | `1.253379` | `2.806504` | `0.20` | `0.698129` |
| 2 | 1,327 | `1.422199` | `2.699424` | `0.25` | `0.729465` |
| 3 | 1,212 | `1.203653` | `2.585838` | `0.20` | `0.702145` |
| 4 | 1,265 | `1.295489` | `2.555145` | `0.25` | `0.709881` |

### Student `all_student_eligible` · `mv76_soft` (applied to `MV-75` OOF & `MV-78` primary)

| Fold `k` | `n_inner_oof_pairs` | `σ_topic_k` | `σ_move_k` | `w_k^*` | Inner-OOF `missing_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,591 | `1.867256` | `3.408268` | `0.20` | `0.813953` |
| 1 | 1,455 | `1.999491` | `3.861514` | `0.15` | `0.806873` |
| 2 | 1,491 | `1.938222` | `3.561601` | `0.70` | `0.814889` |
| 3 | 1,441 | `2.059221` | `3.613509` | `0.20` | `0.838307` |
| 4 | 1,470 | `2.006776` | `3.699653` | `0.55` | `0.842177` |

### Student `all_student_eligible` · `mv76_hard` (applied to `MV-75` OOF & `MV-78`)

| Fold `k` | `n_inner_oof_pairs` | `σ_topic_k` | `σ_move_k` | `w_k^*` | Inner-OOF `missing_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,591 | `1.867256` | `3.510911` | `0.30` | `0.811439` |
| 1 | 1,455 | `1.999491` | `3.703065` | `0.20` | `0.805498` |
| 2 | 1,491 | `1.938222` | `3.831907` | `0.50` | `0.812877` |
| 3 | 1,441 | `2.059221` | `3.676013` | `0.05` | `0.836919` |
| 4 | 1,470 | `2.006776` | `3.751812` | `0.55` | `0.842177` |

### Student `teacher_eligible` · `mv76_soft` (applied to `MV-75` OOF & `MV-78`)

| Fold `k` | `n_inner_oof_pairs` | `σ_topic_k` | `σ_move_k` | `w_k^*` | Inner-OOF `missing_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,367 | `1.164280` | `2.425690` | `0.40` | `0.712509` |
| 1 | 1,229 | `1.253379` | `2.570332` | `0.20` | `0.699756` |
| 2 | 1,327 | `1.422199` | `2.710472` | `0.30` | `0.731726` |
| 3 | 1,212 | `1.203653` | `2.401232` | `0.15` | `0.701320` |
| 4 | 1,265 | `1.295489` | `2.424109` | `0.35` | `0.716996` |

### Student `teacher_eligible` · `mv76_hard` (applied to `MV-75` OOF & `MV-78`)

| Fold `k` | `n_inner_oof_pairs` | `σ_topic_k` | `σ_move_k` | `w_k^*` | Inner-OOF `missing_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,367 | `1.164280` | `2.370252` | `0.30` | `0.713241` |
| 1 | 1,229 | `1.253379` | `2.522954` | `0.20` | `0.701383` |
| 2 | 1,327 | `1.422199` | `2.834868` | `0.15` | `0.729465` |
| 3 | 1,212 | `1.203653` | `2.353455` | `0.25` | `0.698845` |
| 4 | 1,265 | `1.295489` | `2.471428` | `0.20` | `0.712253` |

## Teacher Arms (`MV-75` 24 Docs vs. `MV-78` / `MV-82` 9 Docs)

### Eligible Counts (Teacher Agreed Substantive Roles)

| Split | Docs | Sections (`>=1` role) | Task A Eligible Sections (`2<=|M|<=7`) | Task A Deletions (`n`) | Task A Pairs (`n`) | Substantive Sentences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` teacher | 24 | 151 | 120 | 482 | 1,600 | 2,332 |
| `MV-78` teacher | 9 | 174 | 147 | 509 | 2,053 | 1,662 |

### Task A: Planted Missing-Role Identification (Teacher)

| Scorer / Paired Diff | `MV-75` Teacher (`24` docs) | `MV-75` Teacher (`24` docs) 95% CI | `n` | `MV-78` Teacher (`9` docs) | `MV-78` Teacher (`9` docs) 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `missing_pair_acc` | `0.7056` | `[0.6527, 0.7424]` | 1,600 | `0.7258` | `[0.6698, 0.7593]` | 2,053 |
| `length_base_rate` · `missing_top1_acc` | `0.4938` | `[0.4368, 0.5529]` | 482 | `0.5029` | `[0.4143, 0.5521]` | 509 |
| `move_cooc` · `missing_pair_acc` | `0.6719` | `[0.6173, 0.7200]` | 1,600 | `0.7102` | `[0.6530, 0.7525]` | 2,053 |
| `move_cooc` · `missing_top1_acc` | `0.4564` | `[0.3982, 0.5297]` | 482 | `0.4676` | `[0.3790, 0.5259]` | 509 |
| `bge_topic` · `missing_pair_acc` | `0.7069` | `[0.6567, 0.7416]` | 1,600 | `0.7287` | `[0.6772, 0.7624]` | 2,053 |
| `bge_topic` · `missing_top1_acc` | `0.5000` | `[0.4437, 0.5550]` | 482 | `0.4971` | `[0.4132, 0.5503]` | 509 |
| `hybrid_oof` · `missing_pair_acc` | `0.7106` | `[0.6586, 0.7506]` | 1,600 | `0.7355` | `[0.6885, 0.7694]` | 2,053 |
| `hybrid_oof` · `missing_top1_acc` | `0.4979` | `[0.4441, 0.5573]` | 482 | `0.5029` | `[0.4201, 0.5519]` | 509 |
| `hybrid_fixed_050` · `missing_pair_acc` | `0.7031` | `[0.6502, 0.7431]` | 1,600 | `0.7355` | `[0.6858, 0.7690]` | 2,053 |
| `hybrid_fixed_050` · `missing_top1_acc` | `0.4938` | `[0.4388, 0.5535]` | 482 | `0.4892` | `[0.4096, 0.5338]` | 509 |
| `chance_top1` | `0.2741` | — | 482 | `0.2174` | — | 509 |
| Paired `move_minus_base` (`missing_pair_acc`) | `-0.0337` | `[-0.0757, +0.0095]` | 1,600 | `-0.0156` | `[-0.0378, +0.0077]` | 2,053 |
| Paired `topic_minus_base` (`missing_pair_acc`) | `+0.0013` | `[-0.0037, +0.0068]` | 1,600 | `+0.0029` | `[-0.0038, +0.0098]` | 2,053 |
| Paired `topic_minus_move` (`missing_pair_acc`) | `+0.0350` | `[-0.0062, +0.0753]` | 1,600 | `+0.0185` | `[-0.0048, +0.0373]` | 2,053 |
| Paired `hybrid_minus_topic` (`missing_pair_acc`) | `+0.0037` | `[-0.0096, +0.0174]` | 1,600 | `+0.0068` | `[+0.0009, +0.0153]` | 2,053 |
| Paired `hybrid_fixed_minus_topic` (`missing_pair_acc`) | `-0.0038` | `[-0.0231, +0.0171]` | 1,600 | `+0.0068` | `[-0.0086, +0.0229]` | 2,053 |
| Paired `hybrid_minus_move` (`missing_pair_acc`) | `+0.0387` | `[+0.0062, +0.0705]` | 1,600 | `+0.0253` | `[+0.0034, +0.0398]` | 2,053 |

### Task B: Leave-Role-Out Section Presence Prediction (Teacher, Size-Bias-Free)

| Scorer / Paired Diff | `MV-75` Teacher (`24` docs) | `MV-75` Teacher (`24` docs) 95% CI | `n_secs` | `MV-78` Teacher (`9` docs) | `MV-78` Teacher (`9` docs) 95% CI | `n_secs` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `presence_macro_auc` | `0.6794` | `[0.5958, 0.7562]` | 151 | `0.5591` | `[0.5078, 0.6125]` | 174 |
| `move_cooc` · `presence_macro_auc` | `0.6603` | `[0.5980, 0.7281]` | 151 | `0.6052` | `[0.5471, 0.6411]` | 174 |
| `bge_topic` · `presence_macro_auc` | `0.6810` | `[0.5978, 0.7578]` | 151 | `0.5640` | `[0.5149, 0.6153]` | 174 |
| `hybrid_oof` · `presence_macro_auc` | `0.6867` | `[0.6059, 0.7647]` | 151 | `0.5823` | `[0.5332, 0.6254]` | 174 |
| `hybrid_fixed_050` · `presence_macro_auc` | `0.6878` | `[0.6104, 0.7625]` | 151 | `0.6009` | `[0.5473, 0.6349]` | 174 |
| Paired `move_minus_base` (`presence_macro_auc`) | `-0.0191` | `[-0.0720, +0.0321]` | 151 | `+0.0461` | `[-0.0177, +0.0933]` | 174 |
| Paired `topic_minus_base` (`presence_macro_auc`) | `+0.0017` | `[-0.0013, +0.0046]` | 151 | `+0.0048` | `[+0.0005, +0.0092]` | 174 |
| Paired `topic_minus_move` (`presence_macro_auc`) | `+0.0207` | `[-0.0285, +0.0725]` | 151 | `-0.0413` | `[-0.0862, +0.0209]` | 174 |
| Paired `hybrid_minus_topic` (`presence_macro_auc`) | `+0.0057` | `[-0.0041, +0.0157]` | 151 | `+0.0184` | `[+0.0057, +0.0289]` | 174 |
| Paired `hybrid_fixed_minus_topic` (`presence_macro_auc`) | `+0.0068` | `[-0.0159, +0.0281]` | 151 | `+0.0369` | `[+0.0071, +0.0658]` | 174 |
| Paired `hybrid_minus_move` (`presence_macro_auc`) | `+0.0264` | `[-0.0173, +0.0704]` | 151 | `-0.0229` | `[-0.0576, +0.0248]` | 174 |

#### Per-Role Task B AUCs · `MV-75` Teacher (`24` docs, `151` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 44 / 103 | 2,000 | `0.6474` `[0.5187, 0.7741]` | `0.6586` `[0.5628, 0.7602]` | `0.6589` `[0.5297, 0.7873]` | `0.6796` `[0.5638, 0.7979]` | `0.6876` `[0.5813, 0.8062]` |
| `state_limitation_or_caveat` | 53 / 98 | 2,000 | `0.6318` `[0.5357, 0.7332]` | `0.6171` `[0.5603, 0.6887]` | `0.6352` `[0.5400, 0.7343]` | `0.6365` `[0.5469, 0.7306]` | `0.6392` `[0.5624, 0.7273]` |
| `compare_or_contrast` | 45 / 106 | 2,000 | `0.7802` `[0.6623, 0.8756]` | `0.7818` `[0.6980, 0.8594]` | `0.7811` `[0.6632, 0.8781]` | `0.7904` `[0.6785, 0.8796]` | `0.8010` `[0.6972, 0.8857]` |
| `define_or_classify` | 52 / 99 | 2,000 | `0.6815` `[0.5266, 0.8228]` | `0.6701` `[0.5650, 0.7760]` | `0.6882` `[0.5380, 0.8273]` | `0.6820` `[0.5323, 0.8249]` | `0.6935` `[0.5545, 0.8222]` |
| `describe_method_or_procedure` | 55 / 96 | 2,000 | `0.6652` `[0.5290, 0.7998]` | `0.5883` `[0.4923, 0.6935]` | `0.6661` `[0.5269, 0.8007]` | `0.6572` `[0.5255, 0.7885]` | `0.6496` `[0.5244, 0.7745]` |
| `report_finding_or_observation` | 104 / 40 | 2,000 | `0.6433` `[0.5221, 0.7745]` | `0.6959` `[0.5738, 0.8178]` | `0.6409` `[0.5200, 0.7760]` | `0.6779` `[0.5580, 0.8065]` | `0.6858` `[0.5739, 0.8118]` |
| `explain_mechanism_or_cause` | 89 / 59 | 2,000 | `0.7037` `[0.5701, 0.8381]` | `0.6997` `[0.6010, 0.8107]` | `0.7033` `[0.5755, 0.8338]` | `0.7081` `[0.5793, 0.8382]` | `0.7079` `[0.5847, 0.8318]` |
| `provide_background_or_context` | 88 / 52 | 2,000 | `0.6820` `[0.5520, 0.8318]` | `0.5710` `[0.4432, 0.7318]` | `0.6746` `[0.5400, 0.8246]` | `0.6622` `[0.5341, 0.8127]` | `0.6381` `[0.5037, 0.8013]` |

#### Per-Role Task B AUCs · `MV-78` Teacher (`9` docs, `174` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 40 / 132 | 2,000 | `0.5614` `[0.4056, 0.7229]` | `0.5910` `[0.4325, 0.7623]` | `0.5805` `[0.4363, 0.7324]` | `0.6061` `[0.4315, 0.7749]` | `0.6093` `[0.4385, 0.7935]` |
| `state_limitation_or_caveat` | 69 / 103 | 2,000 | `0.5721` `[0.5040, 0.6525]` | `0.6222` `[0.5033, 0.7250]` | `0.5810` `[0.5240, 0.6553]` | `0.6010` `[0.5278, 0.6863]` | `0.6152` `[0.5232, 0.6987]` |
| `compare_or_contrast` | 40 / 134 | 1,998 | `0.6182` `[0.5168, 0.6743]` | `0.5938` `[0.4865, 0.6192]` | `0.6153` `[0.5202, 0.6691]` | `0.6123` `[0.5125, 0.6484]` | `0.6140` `[0.5142, 0.6334]` |
| `define_or_classify` | 27 / 147 | 2,000 | `0.6052` `[0.5085, 0.7661]` | `0.6080` `[0.5548, 0.6954]` | `0.6190` `[0.5184, 0.7811]` | `0.6334` `[0.5414, 0.7981]` | `0.6294` `[0.5478, 0.7805]` |
| `describe_method_or_procedure` | 43 / 130 | 2,000 | `0.5384` `[0.3864, 0.7034]` | `0.6192` `[0.4540, 0.7809]` | `0.5442` `[0.3941, 0.7104]` | `0.5660` `[0.4052, 0.7329]` | `0.6136` `[0.4285, 0.7536]` |
| `report_finding_or_observation` | 130 / 32 | 1,996 | `0.4894` `[0.3115, 0.6707]` | `0.6656` `[0.5451, 0.8499]` | `0.4834` `[0.2952, 0.6700]` | `0.5416` `[0.3811, 0.6994]` | `0.6108` `[0.4688, 0.8024]` |
| `explain_mechanism_or_cause` | 75 / 98 | 2,000 | `0.5739` `[0.3666, 0.7381]` | `0.6309` `[0.4757, 0.6860]` | `0.5762` `[0.3617, 0.7411]` | `0.5902` `[0.3793, 0.7470]` | `0.6083` `[0.4067, 0.7378]` |
| `provide_background_or_context` | 85 / 80 | 2,000 | `0.5146` `[0.3803, 0.6105]` | `0.5112` `[0.4355, 0.5409]` | `0.5122` `[0.3836, 0.6077]` | `0.5082` `[0.3946, 0.5861]` | `0.5068` `[0.3977, 0.5899]` |

## Zero-Shot `MV-76` Student Transfer on Unseen `MV-78` (`9` Docs)

### Eligible Counts (`MV-78` `MV-76` Student)

| Surface | Docs | Sections (`>=1` role) | Task A Eligible Sections (`2<=|M|<=7`) | Task A Deletions (`n`) | Task A Pairs (`n`) | Substantive Sentences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-78` `all_student_eligible` (`mv76_soft` & `mv76_hard`) | 9 | 179 | 169 | 625 | 2,385 | 2,350 |
| `MV-78` `teacher_eligible` (`mv76_soft` & `mv76_hard`) | 9 | 174 | 147 | 509 | 2,053 | 1,662 |

### Primary Inference Surface: `MV-78` `all_student_eligible` (`mv76_soft` Primary vs. `mv76_hard` Diagnostic)

#### Task A: Planted Missing-Role Identification (`MV-78` `all_student_eligible`)

| Scorer / Paired Diff | `mv76_soft` (Primary) | `mv76_soft` (Primary) 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `missing_pair_acc` | `0.8214` | `[0.7990, 0.8433]` | 2,385 | `0.8214` | `[0.7990, 0.8433]` | 2,385 |
| `length_base_rate` · `missing_top1_acc` | `0.6016` | `[0.5549, 0.6685]` | 625 | `0.6016` | `[0.5549, 0.6685]` | 625 |
| `move_cooc` · `missing_pair_acc` | `0.8189` | `[0.7782, 0.8433]` | 2,385 | `0.8088` | `[0.7674, 0.8415]` | 2,385 |
| `move_cooc` · `missing_top1_acc` | `0.6224` | `[0.5500, 0.6703]` | 625 | `0.6048` | `[0.5131, 0.6829]` | 625 |
| `bge_topic` · `missing_pair_acc` | `0.8239` | `[0.7987, 0.8474]` | 2,385 | `0.8239` | `[0.7987, 0.8474]` | 2,385 |
| `bge_topic` · `missing_top1_acc` | `0.6048` | `[0.5575, 0.6695]` | 625 | `0.6048` | `[0.5575, 0.6695]` | 625 |
| `hybrid_oof` · `missing_pair_acc` | `0.8247` | `[0.7985, 0.8461]` | 2,385 | `0.8260` | `[0.8042, 0.8471]` | 2,385 |
| `hybrid_oof` · `missing_top1_acc` | `0.6160` | `[0.5586, 0.6721]` | 625 | `0.6176` | `[0.5655, 0.6820]` | 625 |
| `hybrid_fixed_050` · `missing_pair_acc` | `0.8335` | `[0.7999, 0.8650]` | 2,385 | `0.8331` | `[0.8064, 0.8598]` | 2,385 |
| `hybrid_fixed_050` · `missing_top1_acc` | `0.6352` | `[0.5633, 0.7122]` | 625 | `0.6368` | `[0.5773, 0.7015]` | 625 |
| `chance_top1` | `0.2303` | — | 625 | `0.2303` | — | 625 |
| Paired `move_minus_base` (`missing_pair_acc`) | `-0.0025` | `[-0.0250, +0.0071]` | 2,385 | `-0.0126` | `[-0.0331, +0.0022]` | 2,385 |
| Paired `topic_minus_base` (`missing_pair_acc`) | `+0.0025` | `[+0.0000, +0.0040]` | 2,385 | `+0.0025` | `[+0.0000, +0.0040]` | 2,385 |
| Paired `topic_minus_move` (`missing_pair_acc`) | `+0.0050` | `[-0.0043, +0.0261]` | 2,385 | `+0.0151` | `[+0.0007, +0.0343]` | 2,385 |
| Paired `hybrid_minus_topic` (`missing_pair_acc`) | `+0.0008` | `[-0.0083, +0.0042]` | 2,385 | `+0.0021` | `[-0.0017, +0.0058]` | 2,385 |
| Paired `hybrid_fixed_minus_topic` (`missing_pair_acc`) | `+0.0096` | `[-0.0050, +0.0239]` | 2,385 | `+0.0092` | `[+0.0005, +0.0176]` | 2,385 |
| Paired `hybrid_minus_move` (`missing_pair_acc`) | `+0.0059` | `[-0.0027, +0.0213]` | 2,385 | `+0.0172` | `[+0.0028, +0.0378]` | 2,385 |

#### Task B: Leave-Role-Out Section Presence Prediction (`MV-78` `all_student_eligible`, Size-Bias-Free)

| Scorer / Paired Diff | `mv76_soft` (Primary) | `mv76_soft` (Primary) 95% CI | `n_secs` | `mv76_hard` | `mv76_hard` 95% CI | `n_secs` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `presence_macro_auc` | `0.5669` | `[0.5161, 0.6275]` | 179 | `0.5669` | `[0.5161, 0.6275]` | 179 |
| `move_cooc` · `presence_macro_auc` | `0.6693` | `[0.6150, 0.7146]` | 179 | `0.6468` | `[0.6003, 0.6961]` | 179 |
| `bge_topic` · `presence_macro_auc` | `0.5865` | `[0.5412, 0.6537]` | 179 | `0.5865` | `[0.5412, 0.6537]` | 179 |
| `hybrid_oof` · `presence_macro_auc` | `0.6314` | `[0.5817, 0.6941]` | 179 | `0.6225` | `[0.5788, 0.6938]` | 179 |
| `hybrid_fixed_050` · `presence_macro_auc` | `0.6523` | `[0.6070, 0.7157]` | 179 | `0.6357` | `[0.5912, 0.6948]` | 179 |
| Paired `move_minus_base` (`presence_macro_auc`) | `+0.1025` | `[+0.0646, +0.1556]` | 179 | `+0.0799` | `[+0.0347, +0.1440]` | 179 |
| Paired `topic_minus_base` (`presence_macro_auc`) | `+0.0197` | `[+0.0170, +0.0404]` | 179 | `+0.0197` | `[+0.0170, +0.0404]` | 179 |
| Paired `topic_minus_move` (`presence_macro_auc`) | `-0.0828` | `[-0.1300, -0.0331]` | 179 | `-0.0603` | `[-0.1163, -0.0079]` | 179 |
| Paired `hybrid_minus_topic` (`presence_macro_auc`) | `+0.0449` | `[+0.0186, +0.0908]` | 179 | `+0.0360` | `[+0.0145, +0.0865]` | 179 |
| Paired `hybrid_fixed_minus_topic` (`presence_macro_auc`) | `+0.0657` | `[+0.0423, +0.1051]` | 179 | `+0.0492` | `[+0.0213, +0.0953]` | 179 |
| Paired `hybrid_minus_move` (`presence_macro_auc`) | `-0.0379` | `[-0.0660, +0.0171]` | 179 | `-0.0243` | `[-0.0443, +0.0225]` | 179 |

##### Per-Role Task B AUCs · `MV-78` `all_student_eligible` · `mv76_soft` (`9` docs, `179` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 49 / 128 | 2,000 | `0.5627` `[0.4505, 0.7262]` | `0.6612` `[0.5542, 0.7811]` | `0.6035` `[0.4905, 0.7574]` | `0.6460` `[0.5604, 0.7913]` | `0.6633` `[0.5610, 0.7945]` |
| `state_limitation_or_caveat` | 72 / 107 | 2,000 | `0.6156` `[0.5713, 0.6918]` | `0.6637` `[0.5856, 0.7853]` | `0.6181` `[0.5751, 0.6997]` | `0.6215` `[0.5758, 0.6989]` | `0.6364` `[0.5872, 0.7377]` |
| `compare_or_contrast` | 30 / 149 | 2,000 | `0.6973` `[0.5784, 0.8067]` | `0.7273` `[0.5999, 0.8491]` | `0.6973` `[0.5806, 0.8037]` | `0.6924` `[0.5489, 0.7953]` | `0.7119` `[0.5729, 0.8228]` |
| `define_or_classify` | 24 / 155 | 2,000 | `0.5866` `[0.4249, 0.8289]` | `0.6390` `[0.5518, 0.7458]` | `0.5847` `[0.4133, 0.8281]` | `0.5785` `[0.4497, 0.7781]` | `0.6296` `[0.5339, 0.7927]` |
| `describe_method_or_procedure` | 61 / 118 | 2,000 | `0.5458` `[0.4438, 0.6531]` | `0.5817` `[0.4860, 0.6536]` | `0.5540` `[0.4560, 0.6615]` | `0.5568` `[0.4552, 0.6567]` | `0.5789` `[0.4745, 0.6828]` |
| `report_finding_or_observation` | 158 / 15 | 1,952 | `0.4540` `[0.2118, 0.6270]` | `0.7515` `[0.5854, 0.8558]` | `0.4624` `[0.1974, 0.7083]` | `0.7118` `[0.4634, 0.8635]` | `0.6958` `[0.5298, 0.8569]` |
| `explain_mechanism_or_cause` | 103 / 76 | 2,000 | `0.6012` `[0.5053, 0.7300]` | `0.7164` `[0.6224, 0.8001]` | `0.6155` `[0.5195, 0.7367]` | `0.6519` `[0.5694, 0.7678]` | `0.6932` `[0.5881, 0.7972]` |
| `provide_background_or_context` | 136 / 42 | 1,986 | `0.4716` `[0.3116, 0.5400]` | `0.6140` `[0.5351, 0.7206]` | `0.5565` `[0.5033, 0.6324]` | `0.5926` `[0.5407, 0.7036]` | `0.6091` `[0.5408, 0.7126]` |

##### Per-Role Task B AUCs · `MV-78` `all_student_eligible` · `mv76_hard` (`9` docs, `179` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 49 / 128 | 2,000 | `0.5627` `[0.4505, 0.7262]` | `0.6206` `[0.5238, 0.7418]` | `0.6035` `[0.4905, 0.7574]` | `0.6298` `[0.5427, 0.7658]` | `0.6354` `[0.5438, 0.7717]` |
| `state_limitation_or_caveat` | 72 / 107 | 2,000 | `0.6156` `[0.5713, 0.6918]` | `0.6466` `[0.5927, 0.7377]` | `0.6181` `[0.5751, 0.6997]` | `0.6206` `[0.5810, 0.6996]` | `0.6295` `[0.5878, 0.7148]` |
| `compare_or_contrast` | 30 / 149 | 2,000 | `0.6973` `[0.5784, 0.8067]` | `0.7284` `[0.5796, 0.8696]` | `0.6973` `[0.5806, 0.8037]` | `0.6904` `[0.5442, 0.8078]` | `0.7174` `[0.5695, 0.8286]` |
| `define_or_classify` | 24 / 155 | 2,000 | `0.5866` `[0.4249, 0.8289]` | `0.6364` `[0.5555, 0.7352]` | `0.5847` `[0.4133, 0.8281]` | `0.5960` `[0.4738, 0.7884]` | `0.6215` `[0.5212, 0.7887]` |
| `describe_method_or_procedure` | 61 / 118 | 2,000 | `0.5458` `[0.4438, 0.6531]` | `0.5367` `[0.4596, 0.6112]` | `0.5540` `[0.4560, 0.6615]` | `0.5470` `[0.4524, 0.6363]` | `0.5603` `[0.4705, 0.6533]` |
| `report_finding_or_observation` | 158 / 15 | 1,952 | `0.4540` `[0.2118, 0.6270]` | `0.7072` `[0.4528, 0.8638]` | `0.4624` `[0.1974, 0.7083]` | `0.6629` `[0.4323, 0.8397]` | `0.6388` `[0.4146, 0.8035]` |
| `explain_mechanism_or_cause` | 103 / 76 | 2,000 | `0.6012` `[0.5053, 0.7300]` | `0.6978` `[0.6338, 0.7741]` | `0.6155` `[0.5195, 0.7367]` | `0.6573` `[0.5682, 0.7863]` | `0.6891` `[0.5790, 0.7931]` |
| `provide_background_or_context` | 136 / 42 | 1,986 | `0.4716` `[0.3116, 0.5400]` | `0.6006` `[0.4876, 0.7287]` | `0.5565` `[0.5033, 0.6324]` | `0.5765` `[0.5181, 0.7205]` | `0.5933` `[0.5005, 0.7096]` |

### Paired Diagnostic Surface: `MV-78` `teacher_eligible` (`mv76_soft` vs. `mv76_hard`)

#### Task A: Planted Missing-Role Identification (`MV-78` `teacher_eligible`)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `missing_pair_acc` | `0.7258` | `[0.6698, 0.7593]` | 2,053 | `0.7258` | `[0.6698, 0.7593]` | 2,053 |
| `length_base_rate` · `missing_top1_acc` | `0.5029` | `[0.4143, 0.5521]` | 509 | `0.5029` | `[0.4143, 0.5521]` | 509 |
| `move_cooc` · `missing_pair_acc` | `0.6839` | `[0.6109, 0.7370]` | 2,053 | `0.6883` | `[0.6192, 0.7454]` | 2,053 |
| `move_cooc` · `missing_top1_acc` | `0.4401` | `[0.3472, 0.5051]` | 509 | `0.4381` | `[0.3171, 0.5193]` | 509 |
| `bge_topic` · `missing_pair_acc` | `0.7287` | `[0.6772, 0.7624]` | 2,053 | `0.7287` | `[0.6772, 0.7624]` | 2,053 |
| `bge_topic` · `missing_top1_acc` | `0.4971` | `[0.4132, 0.5503]` | 509 | `0.4971` | `[0.4132, 0.5503]` | 509 |
| `hybrid_oof` · `missing_pair_acc` | `0.7306` | `[0.6753, 0.7686]` | 2,053 | `0.7350` | `[0.6881, 0.7672]` | 2,053 |
| `hybrid_oof` · `missing_top1_acc` | `0.4990` | `[0.3824, 0.5676]` | 509 | `0.4951` | `[0.3922, 0.5538]` | 509 |
| `hybrid_fixed_050` · `missing_pair_acc` | `0.7277` | `[0.6735, 0.7652]` | 2,053 | `0.7233` | `[0.6673, 0.7599]` | 2,053 |
| `hybrid_fixed_050` · `missing_top1_acc` | `0.4872` | `[0.3719, 0.5570]` | 509 | `0.4813` | `[0.3755, 0.5397]` | 509 |
| `chance_top1` | `0.2174` | — | 509 | `0.2174` | — | 509 |
| Paired `move_minus_base` (`missing_pair_acc`) | `-0.0419` | `[-0.0870, +0.0023]` | 2,053 | `-0.0375` | `[-0.0685, +0.0006]` | 2,053 |
| Paired `topic_minus_base` (`missing_pair_acc`) | `+0.0029` | `[-0.0038, +0.0098]` | 2,053 | `+0.0029` | `[-0.0038, +0.0098]` | 2,053 |
| Paired `topic_minus_move` (`missing_pair_acc`) | `+0.0448` | `[+0.0020, +0.0854]` | 2,053 | `+0.0404` | `[+0.0013, +0.0670]` | 2,053 |
| Paired `hybrid_minus_topic` (`missing_pair_acc`) | `+0.0019` | `[-0.0076, +0.0096]` | 2,053 | `+0.0063` | `[-0.0006, +0.0143]` | 2,053 |
| Paired `hybrid_fixed_minus_topic` (`missing_pair_acc`) | `-0.0010` | `[-0.0181, +0.0174]` | 2,053 | `-0.0054` | `[-0.0187, +0.0112]` | 2,053 |
| Paired `hybrid_minus_move` (`missing_pair_acc`) | `+0.0468` | `[+0.0104, +0.0801]` | 2,053 | `+0.0468` | `[+0.0138, +0.0739]` | 2,053 |

#### Task B: Leave-Role-Out Section Presence Prediction (`MV-78` `teacher_eligible`, Size-Bias-Free)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n_secs` | `mv76_hard` | `mv76_hard` 95% CI | `n_secs` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `presence_macro_auc` | `0.5591` | `[0.5078, 0.6125]` | 174 | `0.5591` | `[0.5078, 0.6125]` | 174 |
| `move_cooc` · `presence_macro_auc` | `0.6000` | `[0.5431, 0.6224]` | 174 | `0.5747` | `[0.5312, 0.5978]` | 174 |
| `bge_topic` · `presence_macro_auc` | `0.5640` | `[0.5149, 0.6153]` | 174 | `0.5640` | `[0.5149, 0.6153]` | 174 |
| `hybrid_oof` · `presence_macro_auc` | `0.5824` | `[0.5240, 0.6359]` | 174 | `0.5756` | `[0.5221, 0.6274]` | 174 |
| `hybrid_fixed_050` · `presence_macro_auc` | `0.5985` | `[0.5368, 0.6436]` | 174 | `0.5841` | `[0.5381, 0.6266]` | 174 |
| Paired `move_minus_base` (`presence_macro_auc`) | `+0.0408` | `[-0.0038, +0.0616]` | 174 | `+0.0156` | `[-0.0283, +0.0417]` | 174 |
| Paired `topic_minus_base` (`presence_macro_auc`) | `+0.0048` | `[+0.0005, +0.0092]` | 174 | `+0.0048` | `[+0.0005, +0.0092]` | 174 |
| Paired `topic_minus_move` (`presence_macro_auc`) | `-0.0360` | `[-0.0544, +0.0073]` | 174 | `-0.0107` | `[-0.0343, +0.0330]` | 174 |
| Paired `hybrid_minus_topic` (`presence_macro_auc`) | `+0.0184` | `[+0.0040, +0.0305]` | 174 | `+0.0116` | `[+0.0045, +0.0185]` | 174 |
| Paired `hybrid_fixed_minus_topic` (`presence_macro_auc`) | `+0.0346` | `[+0.0087, +0.0437]` | 174 | `+0.0201` | `[+0.0043, +0.0291]` | 174 |
| Paired `hybrid_minus_move` (`presence_macro_auc`) | `-0.0176` | `[-0.0382, +0.0212]` | 174 | `+0.0009` | `[-0.0254, +0.0440]` | 174 |

##### Per-Role Task B AUCs · `MV-78` `teacher_eligible` · `mv76_soft` (`9` docs, `174` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 40 / 132 | 2,000 | `0.5614` `[0.4056, 0.7229]` | `0.6009` `[0.4084, 0.7819]` | `0.5805` `[0.4363, 0.7324]` | `0.6142` `[0.4110, 0.7978]` | `0.6284` `[0.4264, 0.8255]` |
| `state_limitation_or_caveat` | 69 / 103 | 2,000 | `0.5721` `[0.5040, 0.6525]` | `0.5675` `[0.4667, 0.6364]` | `0.5810` `[0.5240, 0.6553]` | `0.5784` `[0.5256, 0.6437]` | `0.5825` `[0.5184, 0.6301]` |
| `compare_or_contrast` | 40 / 134 | 1,998 | `0.6182` `[0.5168, 0.6743]` | `0.6509` `[0.5645, 0.7187]` | `0.6153` `[0.5202, 0.6691]` | `0.6340` `[0.5519, 0.7025]` | `0.6500` `[0.5593, 0.7123]` |
| `define_or_classify` | 27 / 147 | 2,000 | `0.6052` `[0.5085, 0.7661]` | `0.6611` `[0.5219, 0.8501]` | `0.6190` `[0.5184, 0.7811]` | `0.6636` `[0.5643, 0.8273]` | `0.6664` `[0.5445, 0.8379]` |
| `describe_method_or_procedure` | 43 / 130 | 2,000 | `0.5384` `[0.3864, 0.7034]` | `0.5952` `[0.4080, 0.6868]` | `0.5442` `[0.3941, 0.7104]` | `0.5403` `[0.3885, 0.7391]` | `0.5989` `[0.4219, 0.7520]` |
| `report_finding_or_observation` | 130 / 32 | 1,996 | `0.4894` `[0.3115, 0.6707]` | `0.6125` `[0.4976, 0.7106]` | `0.4834` `[0.2952, 0.6700]` | `0.5312` `[0.3591, 0.6769]` | `0.5637` `[0.3937, 0.7060]` |
| `explain_mechanism_or_cause` | 75 / 98 | 2,000 | `0.5739` `[0.3666, 0.7381]` | `0.5660` `[0.4382, 0.6509]` | `0.5762` `[0.3617, 0.7411]` | `0.5784` `[0.3794, 0.7257]` | `0.5800` `[0.3934, 0.7158]` |
| `provide_background_or_context` | 85 / 80 | 2,000 | `0.5146` `[0.3803, 0.6105]` | `0.5456` `[0.4425, 0.6383]` | `0.5122` `[0.3836, 0.6077]` | `0.5188` `[0.3958, 0.6014]` | `0.5182` `[0.3994, 0.6172]` |

##### Per-Role Task B AUCs · `MV-78` `teacher_eligible` · `mv76_hard` (`9` docs, `174` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 40 / 132 | 2,000 | `0.5614` `[0.4056, 0.7229]` | `0.5641` `[0.4143, 0.7267]` | `0.5805` `[0.4363, 0.7324]` | `0.5987` `[0.4301, 0.7725]` | `0.6085` `[0.4189, 0.8010]` |
| `state_limitation_or_caveat` | 69 / 103 | 2,000 | `0.5721` `[0.5040, 0.6525]` | `0.5884` `[0.5000, 0.6636]` | `0.5810` `[0.5240, 0.6553]` | `0.5879` `[0.5240, 0.6477]` | `0.5952` `[0.5261, 0.6392]` |
| `compare_or_contrast` | 40 / 134 | 1,998 | `0.6182` `[0.5168, 0.6743]` | `0.6847` `[0.5714, 0.7306]` | `0.6153` `[0.5202, 0.6691]` | `0.6366` `[0.5340, 0.6881]` | `0.6576` `[0.5549, 0.7025]` |
| `define_or_classify` | 27 / 147 | 2,000 | `0.6052` `[0.5085, 0.7661]` | `0.5869` `[0.4503, 0.7791]` | `0.6190` `[0.5184, 0.7811]` | `0.6296` `[0.5250, 0.7990]` | `0.6226` `[0.5056, 0.8196]` |
| `describe_method_or_procedure` | 43 / 130 | 2,000 | `0.5384` `[0.3864, 0.7034]` | `0.5962` `[0.4334, 0.7428]` | `0.5442` `[0.3941, 0.7104]` | `0.5691` `[0.4062, 0.7480]` | `0.6061` `[0.4263, 0.7933]` |
| `report_finding_or_observation` | 130 / 32 | 1,996 | `0.4894` `[0.3115, 0.6707]` | `0.5267` `[0.4135, 0.6550]` | `0.4834` `[0.2952, 0.6700]` | `0.4971` `[0.3071, 0.6681]` | `0.5072` `[0.3499, 0.6610]` |
| `explain_mechanism_or_cause` | 75 / 98 | 2,000 | `0.5739` `[0.3666, 0.7381]` | `0.5469` `[0.3857, 0.6485]` | `0.5762` `[0.3617, 0.7411]` | `0.5754` `[0.3736, 0.7298]` | `0.5659` `[0.3757, 0.6969]` |
| `provide_background_or_context` | 85 / 80 | 2,000 | `0.5146` `[0.3803, 0.6105]` | `0.5040` `[0.4098, 0.5691]` | `0.5122` `[0.3836, 0.6077]` | `0.5103` `[0.4001, 0.5939]` | `0.5097` `[0.3944, 0.5914]` |

## Secondary Diagnostic: `MV-75` OOF `MV-76` Student Transfer (`24` Docs)

### Eligible Counts (`MV-75` OOF `MV-76` Student)

| Surface | Docs | Sections (`>=1` role) | Task A Eligible Sections (`2<=|M|<=7`) | Task A Deletions (`n`) | Task A Pairs (`n`) | Substantive Sentences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` OOF `all_student_eligible` (`mv76_soft` & `mv76_hard`) | 24 | 159 | 142 | 574 | 1,862 | 3,560 |
| `MV-75` OOF `teacher_eligible` (`mv76_soft` & `mv76_hard`) | 24 | 151 | 120 | 482 | 1,600 | 2,332 |

### `MV-75` OOF `all_student_eligible` (`mv76_soft` vs. `mv76_hard`)

#### Task A: Planted Missing-Role Identification (`MV-75` OOF `all_student_eligible`)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `missing_pair_acc` | `0.8104` | `[0.7722, 0.8503]` | 1,862 | `0.8104` | `[0.7722, 0.8503]` | 1,862 |
| `length_base_rate` · `missing_top1_acc` | `0.6533` | `[0.5942, 0.7166]` | 574 | `0.6533` | `[0.5942, 0.7166]` | 574 |
| `move_cooc` · `missing_pair_acc` | `0.8061` | `[0.7664, 0.8419]` | 1,862 | `0.8008` | `[0.7526, 0.8416]` | 1,862 |
| `move_cooc` · `missing_top1_acc` | `0.6446` | `[0.6000, 0.6923]` | 574 | `0.6220` | `[0.5714, 0.6740]` | 574 |
| `bge_topic` · `missing_pair_acc` | `0.8142` | `[0.7764, 0.8524]` | 1,862 | `0.8142` | `[0.7764, 0.8524]` | 1,862 |
| `bge_topic` · `missing_top1_acc` | `0.6568` | `[0.5957, 0.7219]` | 574 | `0.6568` | `[0.5957, 0.7219]` | 574 |
| `hybrid_oof` · `missing_pair_acc` | `0.8158` | `[0.7792, 0.8504]` | 1,862 | `0.8142` | `[0.7741, 0.8509]` | 1,862 |
| `hybrid_oof` · `missing_top1_acc` | `0.6551` | `[0.6032, 0.7136]` | 574 | `0.6481` | `[0.5951, 0.7054]` | 574 |
| `hybrid_fixed_050` · `missing_pair_acc` | `0.8201` | `[0.7813, 0.8551]` | 1,862 | `0.8228` | `[0.7852, 0.8566]` | 1,862 |
| `hybrid_fixed_050` · `missing_top1_acc` | `0.6498` | `[0.6045, 0.6974]` | 574 | `0.6533` | `[0.6056, 0.7084]` | 574 |
| `chance_top1` | `0.2778` | — | 574 | `0.2778` | — | 574 |
| Paired `move_minus_base` (`missing_pair_acc`) | `-0.0043` | `[-0.0333, +0.0217]` | 1,862 | `-0.0097` | `[-0.0424, +0.0213]` | 1,862 |
| Paired `topic_minus_base` (`missing_pair_acc`) | `+0.0038` | `[+0.0005, +0.0071]` | 1,862 | `+0.0038` | `[+0.0005, +0.0071]` | 1,862 |
| Paired `topic_minus_move` (`missing_pair_acc`) | `+0.0081` | `[-0.0165, +0.0363]` | 1,862 | `+0.0134` | `[-0.0168, +0.0451]` | 1,862 |
| Paired `hybrid_minus_topic` (`missing_pair_acc`) | `+0.0016` | `[-0.0083, +0.0106]` | 1,862 | `+0.0000` | `[-0.0087, +0.0087]` | 1,862 |
| Paired `hybrid_fixed_minus_topic` (`missing_pair_acc`) | `+0.0059` | `[-0.0064, +0.0162]` | 1,862 | `+0.0086` | `[-0.0042, +0.0206]` | 1,862 |
| Paired `hybrid_minus_move` (`missing_pair_acc`) | `+0.0097` | `[-0.0104, +0.0312]` | 1,862 | `+0.0134` | `[-0.0106, +0.0387]` | 1,862 |

#### Task B: Leave-Role-Out Section Presence Prediction (`MV-75` OOF `all_student_eligible`, Size-Bias-Free)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n_secs` | `mv76_hard` | `mv76_hard` 95% CI | `n_secs` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `presence_macro_auc` | `0.6688` | `[0.6016, 0.7319]` | 159 | `0.6688` | `[0.6016, 0.7319]` | 159 |
| `move_cooc` · `presence_macro_auc` | `0.7270` | `[0.6566, 0.7842]` | 159 | `0.7164` | `[0.6403, 0.7810]` | 159 |
| `bge_topic` · `presence_macro_auc` | `0.6871` | `[0.6244, 0.7481]` | 159 | `0.6871` | `[0.6244, 0.7481]` | 159 |
| `hybrid_oof` · `presence_macro_auc` | `0.7190` | `[0.6487, 0.7800]` | 159 | `0.7042` | `[0.6355, 0.7747]` | 159 |
| `hybrid_fixed_050` · `presence_macro_auc` | `0.7351` | `[0.6643, 0.7949]` | 159 | `0.7266` | `[0.6538, 0.7878]` | 159 |
| Paired `move_minus_base` (`presence_macro_auc`) | `+0.0582` | `[-0.0016, +0.1025]` | 159 | `+0.0477` | `[-0.0159, +0.0984]` | 159 |
| Paired `topic_minus_base` (`presence_macro_auc`) | `+0.0183` | `[+0.0094, +0.0309]` | 159 | `+0.0183` | `[+0.0094, +0.0309]` | 159 |
| Paired `topic_minus_move` (`presence_macro_auc`) | `-0.0399` | `[-0.0787, +0.0149]` | 159 | `-0.0293` | `[-0.0749, +0.0297]` | 159 |
| Paired `hybrid_minus_topic` (`presence_macro_auc`) | `+0.0319` | `[-0.0119, +0.0648]` | 159 | `+0.0171` | `[-0.0189, +0.0485]` | 159 |
| Paired `hybrid_fixed_minus_topic` (`presence_macro_auc`) | `+0.0480` | `[+0.0001, +0.0810]` | 159 | `+0.0395` | `[-0.0091, +0.0740]` | 159 |
| Paired `hybrid_minus_move` (`presence_macro_auc`) | `-0.0080` | `[-0.0243, +0.0130]` | 159 | `-0.0122` | `[-0.0331, +0.0155]` | 159 |

##### Per-Role Task B AUCs · `MV-75` OOF `all_student_eligible` · `mv76_soft` (`24` docs, `159` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 52 / 107 | 2,000 | `0.6365` `[0.5234, 0.7531]` | `0.6636` `[0.5456, 0.7684]` | `0.6619` `[0.5532, 0.7714]` | `0.6569` `[0.5568, 0.7596]` | `0.6900` `[0.5840, 0.7892]` |
| `state_limitation_or_caveat` | 65 / 94 | 2,000 | `0.7438` `[0.6538, 0.8226]` | `0.7082` `[0.6081, 0.7952]` | `0.7450` `[0.6532, 0.8255]` | `0.7372` `[0.6359, 0.8198]` | `0.7337` `[0.6326, 0.8193]` |
| `compare_or_contrast` | 43 / 116 | 2,000 | `0.8486` `[0.7485, 0.9302]` | `0.8452` `[0.7534, 0.9243]` | `0.8462` `[0.7419, 0.9303]` | `0.8563` `[0.7583, 0.9335]` | `0.8557` `[0.7558, 0.9340]` |
| `define_or_classify` | 45 / 114 | 2,000 | `0.7239` `[0.6091, 0.8310]` | `0.8160` `[0.7177, 0.9032]` | `0.7236` `[0.6068, 0.8309]` | `0.7604` `[0.6472, 0.8666]` | `0.8045` `[0.6915, 0.8978]` |
| `describe_method_or_procedure` | 76 / 83 | 2,000 | `0.7748` `[0.6637, 0.8804]` | `0.7628` `[0.6716, 0.8542]` | `0.7798` `[0.6736, 0.8828]` | `0.7746` `[0.6746, 0.8713]` | `0.7871` `[0.6892, 0.8788]` |
| `report_finding_or_observation` | 126 / 29 | 2,000 | `0.5056` `[0.3502, 0.6902]` | `0.6368` `[0.5373, 0.7763]` | `0.5205` `[0.3708, 0.7054]` | `0.6158` `[0.5256, 0.7471]` | `0.6182` `[0.4982, 0.7711]` |
| `explain_mechanism_or_cause` | 107 / 52 | 2,000 | `0.7070` `[0.5709, 0.8202]` | `0.7263` `[0.6276, 0.8254]` | `0.7184` `[0.5849, 0.8325]` | `0.7532` `[0.6422, 0.8616]` | `0.7518` `[0.6412, 0.8574]` |
| `provide_background_or_context` | 132 / 23 | 1,999 | `0.4097` `[0.2486, 0.5810]` | `0.6568` `[0.3859, 0.8207]` | `0.5013` `[0.3493, 0.6563]` | `0.5975` `[0.3685, 0.7848]` | `0.6397` `[0.3745, 0.8147]` |

##### Per-Role Task B AUCs · `MV-75` OOF `all_student_eligible` · `mv76_hard` (`24` docs, `159` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 52 / 107 | 2,000 | `0.6365` `[0.5234, 0.7531]` | `0.6367` `[0.5230, 0.7388]` | `0.6619` `[0.5532, 0.7714]` | `0.6486` `[0.5462, 0.7533]` | `0.6704` `[0.5623, 0.7712]` |
| `state_limitation_or_caveat` | 65 / 94 | 2,000 | `0.7438` `[0.6538, 0.8226]` | `0.6939` `[0.5942, 0.7801]` | `0.7450` `[0.6532, 0.8255]` | `0.7354` `[0.6365, 0.8172]` | `0.7236` `[0.6227, 0.8091]` |
| `compare_or_contrast` | 43 / 116 | 2,000 | `0.8486` `[0.7485, 0.9302]` | `0.8339` `[0.7324, 0.9171]` | `0.8462` `[0.7419, 0.9303]` | `0.8486` `[0.7414, 0.9325]` | `0.8518` `[0.7472, 0.9322]` |
| `define_or_classify` | 45 / 114 | 2,000 | `0.7239` `[0.6091, 0.8310]` | `0.8203` `[0.7050, 0.9121]` | `0.7236` `[0.6068, 0.8309]` | `0.7454` `[0.6243, 0.8629]` | `0.8019` `[0.6785, 0.8948]` |
| `describe_method_or_procedure` | 76 / 83 | 2,000 | `0.7748` `[0.6637, 0.8804]` | `0.7514` `[0.6686, 0.8405]` | `0.7798` `[0.6736, 0.8828]` | `0.7693` `[0.6652, 0.8665]` | `0.7796` `[0.6806, 0.8702]` |
| `report_finding_or_observation` | 126 / 29 | 2,000 | `0.5056` `[0.3502, 0.6902]` | `0.6637` `[0.5707, 0.8022]` | `0.5205` `[0.3708, 0.7054]` | `0.6158` `[0.5159, 0.7627]` | `0.6379` `[0.5255, 0.7836]` |
| `explain_mechanism_or_cause` | 107 / 52 | 2,000 | `0.7070` `[0.5709, 0.8202]` | `0.7120` `[0.5888, 0.8327]` | `0.7184` `[0.5849, 0.8325]` | `0.7401` `[0.6197, 0.8537]` | `0.7354` `[0.6106, 0.8528]` |
| `provide_background_or_context` | 132 / 23 | 1,999 | `0.4097` `[0.2486, 0.5810]` | `0.6197` `[0.3360, 0.8012]` | `0.5013` `[0.3493, 0.6563]` | `0.5303` `[0.3273, 0.7335]` | `0.6123` `[0.3333, 0.7981]` |

### `MV-75` OOF `teacher_eligible` (`mv76_soft` vs. `mv76_hard`)

#### Task A: Planted Missing-Role Identification (`MV-75` OOF `teacher_eligible`)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `missing_pair_acc` | `0.7056` | `[0.6527, 0.7424]` | 1,600 | `0.7056` | `[0.6527, 0.7424]` | 1,600 |
| `length_base_rate` · `missing_top1_acc` | `0.4938` | `[0.4368, 0.5529]` | 482 | `0.4938` | `[0.4368, 0.5529]` | 482 |
| `move_cooc` · `missing_pair_acc` | `0.6800` | `[0.6254, 0.7208]` | 1,600 | `0.6750` | `[0.6284, 0.7078]` | 1,600 |
| `move_cooc` · `missing_top1_acc` | `0.4689` | `[0.4240, 0.5209]` | 482 | `0.4585` | `[0.4132, 0.5074]` | 482 |
| `bge_topic` · `missing_pair_acc` | `0.7069` | `[0.6567, 0.7416]` | 1,600 | `0.7069` | `[0.6567, 0.7416]` | 1,600 |
| `bge_topic` · `missing_top1_acc` | `0.5000` | `[0.4437, 0.5550]` | 482 | `0.5000` | `[0.4437, 0.5550]` | 482 |
| `hybrid_oof` · `missing_pair_acc` | `0.7150` | `[0.6660, 0.7511]` | 1,600 | `0.7144` | `[0.6627, 0.7509]` | 1,600 |
| `hybrid_oof` · `missing_top1_acc` | `0.5021` | `[0.4518, 0.5585]` | 482 | `0.4959` | `[0.4462, 0.5476]` | 482 |
| `hybrid_fixed_050` · `missing_pair_acc` | `0.7156` | `[0.6707, 0.7496]` | 1,600 | `0.7087` | `[0.6603, 0.7427]` | 1,600 |
| `hybrid_fixed_050` · `missing_top1_acc` | `0.5041` | `[0.4586, 0.5563]` | 482 | `0.4917` | `[0.4430, 0.5447]` | 482 |
| `chance_top1` | `0.2741` | — | 482 | `0.2741` | — | 482 |
| Paired `move_minus_base` (`missing_pair_acc`) | `-0.0256` | `[-0.0623, +0.0107]` | 1,600 | `-0.0306` | `[-0.0619, +0.0031]` | 1,600 |
| Paired `topic_minus_base` (`missing_pair_acc`) | `+0.0013` | `[-0.0037, +0.0068]` | 1,600 | `+0.0013` | `[-0.0037, +0.0068]` | 1,600 |
| Paired `topic_minus_move` (`missing_pair_acc`) | `+0.0269` | `[-0.0062, +0.0602]` | 1,600 | `+0.0319` | `[+0.0019, +0.0612]` | 1,600 |
| Paired `hybrid_minus_topic` (`missing_pair_acc`) | `+0.0081` | `[-0.0028, +0.0199]` | 1,600 | `+0.0075` | `[-0.0013, +0.0157]` | 1,600 |
| Paired `hybrid_fixed_minus_topic` (`missing_pair_acc`) | `+0.0087` | `[-0.0075, +0.0278]` | 1,600 | `+0.0019` | `[-0.0168, +0.0209]` | 1,600 |
| Paired `hybrid_minus_move` (`missing_pair_acc`) | `+0.0350` | `[+0.0080, +0.0616]` | 1,600 | `+0.0394` | `[+0.0119, +0.0647]` | 1,600 |

#### Task B: Leave-Role-Out Section Presence Prediction (`MV-75` OOF `teacher_eligible`, Size-Bias-Free)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n_secs` | `mv76_hard` | `mv76_hard` 95% CI | `n_secs` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `length_base_rate` · `presence_macro_auc` | `0.6794` | `[0.5958, 0.7562]` | 151 | `0.6794` | `[0.5958, 0.7562]` | 151 |
| `move_cooc` · `presence_macro_auc` | `0.6731` | `[0.6085, 0.7362]` | 151 | `0.6599` | `[0.5969, 0.7236]` | 151 |
| `bge_topic` · `presence_macro_auc` | `0.6810` | `[0.5978, 0.7578]` | 151 | `0.6810` | `[0.5978, 0.7578]` | 151 |
| `hybrid_oof` · `presence_macro_auc` | `0.6854` | `[0.6045, 0.7605]` | 151 | `0.6874` | `[0.6087, 0.7601]` | 151 |
| `hybrid_fixed_050` · `presence_macro_auc` | `0.6918` | `[0.6166, 0.7623]` | 151 | `0.6869` | `[0.6130, 0.7567]` | 151 |
| Paired `move_minus_base` (`presence_macro_auc`) | `-0.0063` | `[-0.0538, +0.0421]` | 151 | `-0.0194` | `[-0.0715, +0.0313]` | 151 |
| Paired `topic_minus_base` (`presence_macro_auc`) | `+0.0017` | `[-0.0013, +0.0046]` | 151 | `+0.0017` | `[-0.0013, +0.0046]` | 151 |
| Paired `topic_minus_move` (`presence_macro_auc`) | `+0.0079` | `[-0.0383, +0.0548]` | 151 | `+0.0211` | `[-0.0283, +0.0734]` | 151 |
| Paired `hybrid_minus_topic` (`presence_macro_auc`) | `+0.0044` | `[-0.0098, +0.0190]` | 151 | `+0.0064` | `[-0.0023, +0.0167]` | 151 |
| Paired `hybrid_fixed_minus_topic` (`presence_macro_auc`) | `+0.0107` | `[-0.0128, +0.0374]` | 151 | `+0.0058` | `[-0.0175, +0.0312]` | 151 |
| Paired `hybrid_minus_move` (`presence_macro_auc`) | `+0.0123` | `[-0.0234, +0.0497]` | 151 | `+0.0275` | `[-0.0134, +0.0745]` | 151 |

##### Per-Role Task B AUCs · `MV-75` OOF `teacher_eligible` · `mv76_soft` (`24` docs, `151` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 44 / 103 | 2,000 | `0.6474` `[0.5187, 0.7741]` | `0.6225` `[0.4967, 0.7632]` | `0.6589` `[0.5297, 0.7873]` | `0.6655` `[0.5545, 0.7888]` | `0.6637` `[0.5528, 0.7989]` |
| `state_limitation_or_caveat` | 53 / 98 | 2,000 | `0.6318` `[0.5357, 0.7332]` | `0.5863` `[0.4941, 0.6686]` | `0.6352` `[0.5400, 0.7343]` | `0.6223` `[0.5385, 0.7128]` | `0.6192` `[0.5392, 0.7068]` |
| `compare_or_contrast` | 45 / 106 | 2,000 | `0.7802` `[0.6623, 0.8756]` | `0.7776` `[0.6704, 0.8653]` | `0.7811` `[0.6632, 0.8781]` | `0.7910` `[0.6772, 0.8818]` | `0.7977` `[0.6837, 0.8865]` |
| `define_or_classify` | 52 / 99 | 2,000 | `0.6815` `[0.5266, 0.8228]` | `0.7290` `[0.6048, 0.8270]` | `0.6882` `[0.5380, 0.8273]` | `0.6911` `[0.5463, 0.8273]` | `0.7226` `[0.5902, 0.8318]` |
| `describe_method_or_procedure` | 55 / 96 | 2,000 | `0.6652` `[0.5290, 0.7998]` | `0.6576` `[0.5505, 0.7652]` | `0.6661` `[0.5269, 0.8007]` | `0.6617` `[0.5298, 0.7885]` | `0.6790` `[0.5667, 0.7907]` |
| `report_finding_or_observation` | 104 / 40 | 2,000 | `0.6433` `[0.5221, 0.7745]` | `0.7334` `[0.6390, 0.8341]` | `0.6409` `[0.5200, 0.7760]` | `0.6913` `[0.5668, 0.8144]` | `0.7084` `[0.5938, 0.8247]` |
| `explain_mechanism_or_cause` | 89 / 59 | 2,000 | `0.7037` `[0.5701, 0.8381]` | `0.6684` `[0.5650, 0.7798]` | `0.7033` `[0.5755, 0.8338]` | `0.7029` `[0.5767, 0.8356]` | `0.7022` `[0.5755, 0.8298]` |
| `provide_background_or_context` | 88 / 52 | 2,000 | `0.6820` `[0.5520, 0.8318]` | `0.6099` `[0.4737, 0.7636]` | `0.6746` `[0.5400, 0.8246]` | `0.6573` `[0.5211, 0.8101]` | `0.6414` `[0.4965, 0.8097]` |

##### Per-Role Task B AUCs · `MV-75` OOF `teacher_eligible` · `mv76_hard` (`24` docs, `151` sections)

| Substantive Role | `n_pos` / `n_neg` | `valid_draws` | `length_base_rate` (95% CI) | `move_cooc` (95% CI) | `bge_topic` (95% CI) | `hybrid_oof` (95% CI) | `hybrid_fixed_050` (95% CI) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 44 / 103 | 2,000 | `0.6474` `[0.5187, 0.7741]` | `0.5949` `[0.4774, 0.7366]` | `0.6589` `[0.5297, 0.7873]` | `0.6620` `[0.5470, 0.7911]` | `0.6432` `[0.5353, 0.7794]` |
| `state_limitation_or_caveat` | 53 / 98 | 2,000 | `0.6318` `[0.5357, 0.7332]` | `0.5736` `[0.4794, 0.6679]` | `0.6352` `[0.5400, 0.7343]` | `0.6303` `[0.5401, 0.7232]` | `0.6149` `[0.5295, 0.7016]` |
| `compare_or_contrast` | 45 / 106 | 2,000 | `0.7802` `[0.6623, 0.8756]` | `0.7887` `[0.6957, 0.8765]` | `0.7811` `[0.6632, 0.8781]` | `0.7897` `[0.6774, 0.8817]` | `0.8042` `[0.6953, 0.8900]` |
| `define_or_classify` | 52 / 99 | 2,000 | `0.6815` `[0.5266, 0.8228]` | `0.7402` `[0.6348, 0.8302]` | `0.6882` `[0.5380, 0.8273]` | `0.7084` `[0.5634, 0.8384]` | `0.7321` `[0.6075, 0.8408]` |
| `describe_method_or_procedure` | 55 / 96 | 2,000 | `0.6652` `[0.5290, 0.7998]` | `0.6020` `[0.5013, 0.7193]` | `0.6661` `[0.5269, 0.8007]` | `0.6598` `[0.5330, 0.7892]` | `0.6460` `[0.5374, 0.7629]` |
| `report_finding_or_observation` | 104 / 40 | 2,000 | `0.6433` `[0.5221, 0.7745]` | `0.7019` `[0.5717, 0.8340]` | `0.6409` `[0.5200, 0.7760]` | `0.6704` `[0.5422, 0.8043]` | `0.7038` `[0.5790, 0.8318]` |
| `explain_mechanism_or_cause` | 89 / 59 | 2,000 | `0.7037` `[0.5701, 0.8381]` | `0.6564` `[0.5579, 0.7636]` | `0.7033` `[0.5755, 0.8338]` | `0.7006` `[0.5745, 0.8305]` | `0.6882` `[0.5642, 0.8163]` |
| `provide_background_or_context` | 88 / 52 | 2,000 | `0.6820` `[0.5520, 0.8318]` | `0.6219` `[0.4717, 0.7833]` | `0.6746` `[0.5400, 0.8246]` | `0.6779` `[0.5400, 0.8319]` | `0.6624` `[0.5185, 0.8257]` |

## Synthesis of the Stage-1 `G-05` Discovery Triangle (`MV-83` + `MV-85`/`MV-86` + `MV-87`)

Together, audited **MV-83** (sequence & position), **MV-85** / **MV-86** (paragraph placement & topical rival), and **MV-87** (missing-move & section move composition) form a coherent, strictly LLM-built/provisional picture of what the D-112 v3 move layer can and cannot do relative to PL-01's topical BGE-M3 vectors on `6,037` zero-overlap sentences (`MV-75` `24` docs + unseen `MV-78`/`MV-82` `9` docs):

| Stage-1 Axis | Row(s) | Pre-Registered Outcome(s) | Key Provisional Finding (LLM-Built) |
| --- | --- | --- | --- |
| **Sequence & Position** | `MV-83` (`PR #1534`) | `stickiness_or_position_only`; `student_preserves_structure` | Local run-length stickiness dominates (`Δ_bigram = +0.3786` nats CV, `+0.4534` external; `55.2%–57.7%` self-transition vs. `19.4%–23.1%` unigram), while non-self transition structure (`Δ_nonself`) is modest within paragraphs (`+0.0315` CV, `+0.0783` external) and `MV-76` strongly preserves empirical transition (`r = 0.9711`) and positional (`r = 0.9898`) matrices. |
| **Paragraph Placement vs. Topical Rival** | `MV-85` (`PR #1538`), `MV-86` (`PR #1541`) | `paragraph_move_cohesion_holds`, `marks_hurt_placement`, `student_transfers_placement`; `topic_beats_role`, `roles_redundant_or_marginal_vs_topic`, `student_hybrid_neutral_or_mixed_externally` | Move roles have real paragraph cohesion (`home_pair_acc = 0.6971` CV, `0.5835` external), **but** document-mean-centred BGE-M3 topical similarity (`bge_centred_loo`) decisively beats `role_loo` by `+0.1348` to `+0.2051` on Task A and `+0.1871` to `+0.2273` on size-matched Task B, and OOF hybridization adds zero statistically distinguishable gain (`+0.0028` CV, `-0.0013` external). |
| **Missing-Move & Section Composition** | `MV-87` (this run) | `move_cooc_marginal_or_mixed`, `comparable_or_mixed`, `moves_redundant_or_marginal_vs_topic`, `student_weak_or_mixed_externally` | On **Task A** (`missing_pair_acc`), `length_base_rate` (`0.706–0.821`) absorbs cross-role prevalence so neither standalone `move_cooc` nor standalone `bge_topic` beats it, and `hybrid_oof` adds only a small lift (`+0.0038` CV straddling zero, `+0.0068` `[+0.0009, +0.0153]` external teacher). On **size-bias-free Task B** (`presence_macro_auc`), where cross-role prevalence is removed, **`bge_topic` is nearly flat vs. length** (`+0.0017` to `+0.0197`), whereas **`move_cooc` and `hybrid_*` show genuine external lift** (`+0.1025` `[+0.0646, +0.1556]` `move_minus_base` and `-0.0828` `[-0.1300, -0.0331]` `topic_minus_move` on `MV-78` `all_student_eligible` `mv76_soft`; `+0.0116` to `+0.0657` `hybrid_* - bge_topic` across all 5 `MV-78` arms), reversing the `MV-86` placement ordering. |

**Architectural implication (strictly provisional, pending expert/operator judgment and formal `G-05`):**
- **Placement (`MV-86`) is topic-dominated:** deciding *which paragraph* a sentence belongs in is solved far better by document-mean-centred BGE-M3 topical vectors than by move-role histograms, and adding moves does not improve topical placement.
- **Section move-composition / missing-move presence (`MV-87` Task B) is where moves separate from topic:** topical centroids barely predict within-role presence beyond section length, whereas rhetorical move co-occurrence (`move_cooc`) and `hybrid` models do show positive external signal on unseen `MV-78`—though on `MV-75` teacher and across-role Task A ranking, finite-sample variance (`~120` sections per fold) and strong length-conditioned base rates keep all 4 pre-registered Task A verdicts in the `marginal_or_mixed` / `comparable_or_mixed` / `weak_or_mixed` band.

## Compute Leases & Runtime (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Wall Time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 `verify-freeze` | `839b985858` | `cpu:2` | 2 | `< 3 s` | 0 | `ok = true`, strictly `1` file (`freeze.json`), all `20` upstream + code + prereg hashes + `4,724/4,724` & `3,601/3,601` exact `1-to-1` bijection verified |
| Step 2 `run` | `51a5964607` | `cpu:2` | 2 | `23.328 s` | 0 | `results.json` written, `freeze.json` byte-identical, all L2 logistic models converged, all 4 verdicts (`move_cooc_marginal_or_mixed`, `comparable_or_mixed`, `moves_redundant_or_marginal_vs_topic`, `student_weak_or_mixed_externally`) + 3 student diagnostics recorded |

- **Thread caps enforced (D-081):** `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1` (observed `gq` utilization: `1.7` avg / `1.8` peak threads of `2` claimed).
- **Cloud / GPU / LLM spend:** `$0.00` USD, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded.

## SHA-256 Manifest

- **Private output directory (`/work/embed-write/output/moves/mv87-r313/`):**
  - `freeze.json` (Step 1, verified byte-identical before & after Step 2): `29ad8d73d290352ef4c0dcd88c2df8f975563582d46e25c74b6dddb7241eb3db`
  - `results.json` (Step 2): `7bdd5ff71b3c4ebab32c60065c04e0d20540b91f4c529bbc28cb18f1ed492bb4`
- **Tracked Step 1 preregistration & code (verified unmodified):**
  - `experiments/preregistration/d112_missing_move_discovery.json`: `3d7d17066364dac8ebf454241ca74dc95442125faf1f917ffb10cffc0bcaec65`
  - `experiments/d112_missing_move_discovery.py`: `8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`

## Caveats, Granularity & Residuals

- **9-document external bootstrap granularity:** Whole-document cluster bootstrap on `MV-78`/`MV-82` resamples only `9` documents (coarser CI granularity than the `24`-document `MV-75` bank; a few individual `per_role_auc` entries have `1,952–1,998 / 2,000` valid draws where a resample omitted all positives or negatives for one role). External CIs should be interpreted accordingly.
- **Task A prevalence dominance vs. Task B size-bias-free AUC:** Task A (`missing_pair_acc`) ranks across roles, allowing `length_base_rate` to achieve `0.706–0.821` from role-prevalence differences alone; Task B (`presence_macro_auc`) removes cross-role prevalence and is reported alongside Task A for every arm and every role.
- **Provisional / LLM-built (D-110):** All role labels are LLM-built (`MV-75` / `MV-78` 3-run consensus) or zero-shot distilled (`MV-76`). This result is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.
- **Unwired by design:** `experiments/d112_missing_move_discovery.py` remains CLI-only and unwired in product code until `G-05` passes.
- **Pending D-023 audit:** Step 2 results require independent clean-room D-023 review before reconciling MV-87 in `docs/todo-09-corpus.md`.

