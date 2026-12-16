# MV-86 · D-112 v3 Stage-1 Topical-Rival & Hybrid Placement Discovery (G-05 placement rival test per D-040 item 4): Step 2 Results

> **Disclaimer (D-110, D-112, D-034, D-039, D-040):** This is a strictly **LLM-built / provisional** Stage-1 topical-rival & hybrid placement discovery (`G-05` placement rival test per D-040 item 4: "against a rival that uses topical similarity alone") on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), **MV-82** (zero-shot external validation, PR #1529), and **MV-85** (paragraph move cohesion discovery, PR #1538), compared against PL-01's winning document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 2 ran strictly pure CPU (`$0.00` USD cloud spend, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded) against the D-034-approved Step 1 freeze (`PR #1540`, merge `cc735b6e943768f3d417d0e58dbad7fc7690a6a2`).

- **Row & lane:** MV-86 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A464` (2026-12-16).
- **Predecessor freeze:** `docs/discovery/d112-placement-rival-r313.md` (`PR #1540`, merge `cc735b6e943768f3d417d0e58dbad7fc7690a6a2`, strong-model D-034 review on `gemini-4-neon-high` `ready-with-nits` `issuecomment-7768077986`, `0` blocking, `0` material). Zero Step 1 code, test, preregistration, doc, or freeze files were modified; `/work/embed-write/output/moves/mv86-r313/freeze.json` remained byte-identical before and after Step 2.
- **Settings (pinned in Step 1):** `laplace_alpha = 1.0`, `K = 9` roles (marks dropped per MV-85 `marks_hurt_placement`), `tie_atol = 1e-12`, `norm_atol = 1e-12`, `std_atol = 1e-12`, `hybrid_w_grid = {0.00, 0.05, ..., 1.00}` (`21` grid points, smallest-`w` tie-break), `hybrid_fixed_w = 0.20`, `bootstrap_draws = 2,000` (whole-document cluster bootstrap, linear quantiles `[0.025, 0.975]`, `2,000 / 2,000` valid draws on every metric), seeds `mv75_boot = 86100`, `mv78_boot = 86200`, `intruder_teacher = 85300`, `taskb_teacher_boot = 86301`, `intruder_student = 85302`, `taskb_student_boot = 86303`.
- **MV-85 `role_loo` parity check (`mv85_role_loo_parity`):** **`40 / 40`** (`10` arms × `4` metrics: `home_pair_acc`, `home_top1_acc`, `intruder_auc`, `intruder_top1` across `mv75_teacher`, `mv78_teacher`, `mv78_student.{all_student_eligible,teacher_eligible}.{mv76_soft,mv76_hard}`, and `mv75_student_oof_diagnostic.{all_student_eligible,teacher_eligible}.{mv76_soft,mv76_hard}`) passed with `max_abs_diff = 0.0 <= 1e-12` (addressing Step 1 D-034 review nit #1).
- **Private outputs (`/work/embed-write/output/moves/mv86-r313/`):** `freeze.json` (unchanged: `084b002e614860bcb0c244ed39c28c859f9adebe166ae6f25f9a1ea135e2fa62`) and `results.json` (`92e420b1130e01ddd15d8b07c36cee91d37bfbb9cbcf0ec0fecd779e2d4f0aa4`).

## Pre-Registered Exhaustive Verdicts (`evaluate_verdicts`)

| Verdict Axis | Outcome | Pre-Registered Rule & Exact Threshold Checks |
| --- | --- | --- |
| `topic_vs_role_verdict` | **`topic_beats_role`** | **`topic_beats_role` MET (teacher Task A `home_pair_acc` `bge_centred_loo - role_loo`):** `mv75_topic_minus_role_ci_lo = +0.088727 > 0.0` (pass; point `+0.134758`, CI `[+0.088727, +0.178288]`) AND `mv78_topic_minus_role_delta = +0.205067 > 0.0` (pass; CI `[+0.179983, +0.237447]`). |
| `hybrid_vs_topic_verdict` | **`roles_redundant_or_marginal_vs_topic`** | **`roles_add_beyond_topic` NOT met:** `mv75_hybrid_minus_topic_ci_lo = -0.004718 <= 0.0` (fail; point `+0.002783`, CI `[-0.004718, +0.011156]`) and `mv78_hybrid_minus_topic_delta = -0.001333 <= 0.0` (fail; CI `[-0.017168, +0.005330]`). **`roles_hurt_topic` NOT met:** `mv75_hybrid_minus_topic_ci_hi = +0.011156 >= 0.0` (fail). **`roles_redundant_or_marginal_vs_topic` MET** (exhaustive fallback). |
| `student_hybrid_transfer_verdict` | **`student_hybrid_neutral_or_mixed_externally`** | **Primary (`MV-78` `all_student_eligible` `mv76_soft`, Task A `hybrid_oof - bge_centred_loo`):** `beats` NOT met (`ci_lo = -0.002743 <= 0.0`), `hurts` NOT met (`ci_hi = +0.003196 >= 0.0`); point `+0.000299`, CI `[-0.002743, +0.003196]`. |
| Diagnostic · `all_student_eligible_mv76_hard` | **`student_hybrid_neutral_or_mixed_externally`** | `MV-78` `all_student_eligible` `mv76_hard` Task A `hybrid_minus_topic`: point `-0.000598`, CI `[-0.006364, +0.003219]` (straddles zero). |
| Diagnostic · `teacher_eligible_mv76_soft` | **`student_hybrid_neutral_or_mixed_externally`** | `MV-78` `teacher_eligible` `mv76_soft` Task A `hybrid_minus_topic`: point `-0.003200`, CI `[-0.006418, +0.000000]` (`ci_hi = +0.000000`, not strictly `< 0.0`). |
| Diagnostic · `teacher_eligible_mv76_hard` | **`student_hybrid_hurts_topic_externally`** | `MV-78` `teacher_eligible` `mv76_hard` Task A `hybrid_minus_topic`: point `-0.004267`, CI `[-0.009901, -0.000908]` (`ci_hi = -0.000908 < 0.0` triggers `hurts`). |

**Headline scientific takeaway (provisional, LLM-built):**
1. **Topical similarity (`bge_centred_loo`) decisively beats move-role cohesion (`role_loo`) on both splits and both tasks:** on Task A `home_pair_acc`, `bge_centred_loo` outperforms `role_loo` by `+0.1348` (`[+0.0887, +0.1783]`) on `MV-75` teacher (`0.8318` vs. `0.6971`) and `+0.2051` (`[+0.1800, +0.2374]`) on unseen `MV-78` teacher (`0.7885` vs. `0.5835`). On size-matched Task B `intruder_auc`, the gap is even larger: `+0.1871` (`[+0.1197, +0.2545]`) on `MV-75` teacher (`0.7895` vs. `0.6024`) and `+0.2273` (`[+0.1602, +0.2538]`) on `MV-78` teacher (`0.7996` vs. `0.5723`). Document-mean centring (`bge_centred_loo - bge_raw_loo`) itself yields a strictly positive Task A lift in every arm (`+0.0597` `[+0.0507, +0.0693]` on `MV-75` teacher; `+0.0483` `[+0.0311, +0.0835]` on `MV-78` teacher; `+0.0344` `[+0.0222, +0.0477]` on `MV-78` `all_student_eligible`).
2. **Adding move roles to topical similarity via OOF linear hybridization does not beat topical similarity alone:** teacher `hybrid_oof` (`w_k^* ∈ {0.15, 0.25, 0.30}`) shifts Task A `home_pair_acc` by `+0.0028` (`[-0.0047, +0.0112]`) on `MV-75` and `-0.0013` (`[-0.0172, +0.0053]`) on `MV-78`, and shifts size-matched Task B `intruder_auc` by `-0.0001` (`[-0.0195, +0.0157]`) on `MV-75` and `+0.0002` (`[-0.0303, +0.0133]`) on `MV-78`. Fixed `w = 0.20` (`hybrid_fixed_020`) is similarly neutral on teacher (`+0.0069` `[-0.0002, +0.0145]` on `MV-75`; `-0.0024` `[-0.0157, +0.0031]` on `MV-78`).
3. **Zero-shot `MV-76` student hybrid transfer is neutral on the primary surface (`all_student_eligible` `mv76_soft`) and slightly negative on `teacher_eligible`:** on unseen `MV-78` `all_student_eligible` (`mv76_soft`, `w_k^* ∈ {0.10, 0.15}`), `hybrid_minus_topic` is `+0.0003` (`[-0.0027, +0.0032]`) on Task A and `+0.0038` (`[-0.0025, +0.0114]`) on Task B, while `hybrid_fixed_020` degrades Task A (`-0.0076` `[-0.0146, -0.0003]`). On `MV-78` `teacher_eligible` `mv76_hard`, `hybrid_oof` degrades Task A (`-0.0043` `[-0.0099, -0.0009]`).
4. **Why hybridization stalls despite only moderate margin correlation (`r ≈ 0.20–0.31`):** `role_loo` and `bge_centred_loo` are not collinear (`r = +0.3072` on `MV-75` teacher, `+0.2654` on `MV-78` teacher, `+0.2676` on `MV-78` `all_student_eligible` `mv76_soft`), yet on pairs where `bge_centred_loo` errs (`role_on_topic_errors`), `role_loo` performs near or below chance (`0.5539` `[0.4969, 0.6091]` on `MV-75` teacher; `0.4357` `[0.3503, 0.4934]` on `MV-78` teacher; `0.4498` `[0.4296, 0.4912]` on `MV-78` `all_student_eligible` `mv76_soft`), whereas `bge_centred_loo` rescues `69.8%–79.3%` of `role_loo` errors across all arms.

## Size-Matched Task B Reading Alongside Task A

Task A (`home_pair_acc`) compares a sentence's leave-one-out home paragraph `p_home \ {s}` (size `n_home - 1`) against foreign paragraphs `p_other` (size `n_other`). Size-matched Task B (`intruder_auc`, planted cross-paragraph intruder detection) eliminates paragraph-size asymmetry because every sentence `u ∈ P'` is scored against `P' \ {u}` of identical size `|P'| - 1`. Both tasks yield the exact same scientific ordering in every single arm:
- **`bge_centred_loo` dominates `role_loo` on size-matched Task B in all 10 arms** (`topic_minus_role` `95%` CIs are strictly positive in all 10 arms: `+0.1871` `[+0.1197, +0.2545]` `MV-75` teacher; `+0.2273` `[+0.1602, +0.2538]` `MV-78` teacher; `+0.1327` `[+0.0306, +0.2015]` `MV-78` `all_student_eligible` `mv76_soft`; `+0.1970` `[+0.1174, +0.2598]` `MV-78` `all_student_eligible` `mv76_hard`; `+0.1504` `[+0.0904, +0.2161]` `MV-75` OOF `all_student_eligible` `mv76_soft`).
- **`hybrid_oof` adds zero statistically distinguishable gain over `bge_centred_loo` on size-matched Task B in all 10 arms** (`hybrid_minus_topic` `95%` CIs straddle zero in every arm, spanning `-0.0095` to `+0.0043` point shifts).
- **`centred_minus_raw` on Task B** is smaller than on Task A (`+0.0071` `[-0.0187, +0.0311]` on `MV-75` teacher; `+0.0341` `[+0.0060, +0.0518]` on `MV-78` teacher; `+0.0310` `[+0.0138, +0.0507]` on `MV-75` OOF `all_student_eligible`), because Task B operates within a single paragraph where document-mean removal has less differential impact than cross-paragraph ranking.

## Per-Fold Standardized Hybrid Parameters (`oof_fold_params`, Folds `0..4`)

For each fold `k ∈ {0..4}`, `(σ_topic_k, σ_role_k)` (population stds of training-fold Task A margins, `ddof = 0`) and `w_k^* ∈ {0.00, 0.05, ..., 1.00}` (maximizing training-fold Task A `home_pair_acc`, smallest-`w` tie-break) are fit strictly on `MV-75` folds `!= k` and applied out-of-fold to `MV-75` fold `k` and unseen `MV-78` documents in `mv75_fold = k`.

### Teacher (`MV-75` `teacher_eligible`, applied to `MV-75` OOF & `MV-78` teacher)

| Fold `k` | `n_train_pairs` | `σ_topic_k` | `σ_role_k` | `w_k^*` | Train `home_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,881 | `0.213052` | `0.705120` | `0.25` | `0.831633` |
| 1 | 10,624 | `0.215682` | `0.720956` | `0.15` | `0.852504` |
| 2 | 9,556 | `0.208383` | `0.721184` | `0.30` | `0.838531` |
| 3 | 13,081 | `0.214561` | `0.718407` | `0.15` | `0.840761` |
| 4 | 11,914 | `0.214714` | `0.703375` | `0.15` | `0.833809` |

### Student `all_student_eligible` · `mv76_soft` (applied to `MV-75` OOF & `MV-78` primary)

| Fold `k` | `n_train_pairs` | `σ_topic_k` | `σ_role_k` | `w_k^*` | Train `home_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24,692 | `0.205318` | `0.437720` | `0.10` | `0.828608` |
| 1 | 22,277 | `0.206419` | `0.445495` | `0.10` | `0.852987` |
| 2 | 22,124 | `0.201461` | `0.432172` | `0.15` | `0.830682` |
| 3 | 28,134 | `0.206807` | `0.440544` | `0.10` | `0.839305` |
| 4 | 24,309 | `0.208262` | `0.443411` | `0.15` | `0.838990` |

### Student `all_student_eligible` · `mv76_hard` (applied to `MV-75` OOF & `MV-78`)

| Fold `k` | `n_train_pairs` | `σ_topic_k` | `σ_role_k` | `w_k^*` | Train `home_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24,692 | `0.205318` | `0.661625` | `0.15` | `0.828608` |
| 1 | 22,277 | `0.206419` | `0.683051` | `0.05` | `0.852045` |
| 2 | 22,124 | `0.201461` | `0.675737` | `0.15` | `0.829958` |
| 3 | 28,134 | `0.206807` | `0.673009` | `0.15` | `0.839198` |
| 4 | 24,309 | `0.208262` | `0.665355` | `0.10` | `0.838167` |

### Student `teacher_eligible` · `mv76_soft` (applied to `MV-75` OOF & `MV-78`)

| Fold `k` | `n_train_pairs` | `σ_topic_k` | `σ_role_k` | `w_k^*` | Train `home_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,881 | `0.213052` | `0.457039` | `0.05` | `0.826119` |
| 1 | 10,624 | `0.215682` | `0.472097` | `0.05` | `0.847233` |
| 2 | 9,556 | `0.208383` | `0.440552` | `0.10` | `0.826915` |
| 3 | 13,081 | `0.214561` | `0.461109` | `0.10` | `0.834187` |
| 4 | 11,914 | `0.214714` | `0.467322` | `0.05` | `0.830200` |

### Student `teacher_eligible` · `mv76_hard` (applied to `MV-75` OOF & `MV-78`)

| Fold `k` | `n_train_pairs` | `σ_topic_k` | `σ_role_k` | `w_k^*` | Train `home_pair_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,881 | `0.213052` | `0.639363` | `0.05` | `0.824740` |
| 1 | 10,624 | `0.215682` | `0.662162` | `0.05` | `0.846668` |
| 2 | 9,556 | `0.208383` | `0.643664` | `0.05` | `0.826078` |
| 3 | 13,081 | `0.214561` | `0.651338` | `0.05` | `0.833346` |
| 4 | 11,914 | `0.214714` | `0.648039` | `0.05` | `0.829948` |

## Teacher Arms (`MV-75` 24 Docs vs. `MV-78` / `MV-82` 9 Docs)

### Eligible Counts (Teacher Agreed Roles)

| Split | Docs | Eligible Sections | Eligible Paragraphs | Eligible Sentences | Task A Pairs (`n`) | Task B Sections (`n`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` teacher | 24 | 105 | 538 | 1,896 | 14,014 | 105 |
| `MV-78` teacher | 9 | 105 | 358 | 1,187 | 3,750 | 105 |

### Task A: Home-Paragraph Ranking (Teacher)

| Scorer / Paired Diff | `MV-75` Teacher (`24` docs) | `MV-75` Teacher (`24` docs) 95% CI | `n` | `MV-78` Teacher (`9` docs) | `MV-78` Teacher (`9` docs) 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `home_pair_acc` | `0.6971` | `[0.6542, 0.7366]` | 14,014 | `0.5835` | `[0.5387, 0.6100]` | 3,750 |
| `role_loo` · `home_top1_acc` | `0.3085` | `[0.2591, 0.3604]` | 1,896 | `0.4038` | `[0.3414, 0.4416]` | 1,187 |
| `bge_centred_loo` · `home_pair_acc` | `0.8318` | `[0.8059, 0.8518]` | 14,014 | `0.7885` | `[0.7682, 0.8073]` | 3,750 |
| `bge_centred_loo` · `home_top1_acc` | `0.5596` | `[0.5159, 0.6070]` | 1,896 | `0.6040` | `[0.5706, 0.6614]` | 1,187 |
| `bge_raw_loo` · `home_pair_acc` | `0.7721` | `[0.7387, 0.7985]` | 14,014 | `0.7403` | `[0.6893, 0.7741]` | 3,750 |
| `bge_raw_loo` · `home_top1_acc` | `0.5142` | `[0.4647, 0.5654]` | 1,896 | `0.5468` | `[0.4973, 0.5971]` | 1,187 |
| `hybrid_oof` · `home_pair_acc` | `0.8346` | `[0.8092, 0.8554]` | 14,014 | `0.7872` | `[0.7566, 0.8066]` | 3,750 |
| `hybrid_oof` · `home_top1_acc` | `0.5712` | `[0.5251, 0.6206]` | 1,896 | `0.6057` | `[0.5757, 0.6488]` | 1,187 |
| `hybrid_fixed_020` · `home_pair_acc` | `0.8387` | `[0.8127, 0.8595]` | 14,014 | `0.7861` | `[0.7572, 0.8059]` | 3,750 |
| `hybrid_fixed_020` · `home_top1_acc` | `0.5707` | `[0.5278, 0.6185]` | 1,896 | `0.6074` | `[0.5793, 0.6494]` | 1,187 |
| `chance_top1` | `0.1938` | — | 1,896 | `0.2981` | — | 1,187 |
| Paired `topic_minus_role` (`home_pair_acc`) | `+0.1348` | `[+0.0887, +0.1783]` | 14,014 | `+0.2051` | `[+0.1800, +0.2374]` | 3,750 |
| Paired `hybrid_minus_topic` (`home_pair_acc`) | `+0.0028` | `[-0.0047, +0.0112]` | 14,014 | `-0.0013` | `[-0.0172, +0.0053]` | 3,750 |
| Paired `hybrid_fixed_minus_topic` (`home_pair_acc`) | `+0.0069` | `[-0.0002, +0.0145]` | 14,014 | `-0.0024` | `[-0.0157, +0.0031]` | 3,750 |
| Paired `hybrid_minus_role` (`home_pair_acc`) | `+0.1375` | `[+0.0969, +0.1747]` | 14,014 | `+0.2037` | `[+0.1800, +0.2245]` | 3,750 |
| Paired `centred_minus_raw` (`home_pair_acc`) | `+0.0597` | `[+0.0507, +0.0693]` | 14,014 | `+0.0483` | `[+0.0311, +0.0835]` | 3,750 |

### Task B: Planted Cross-Paragraph Intruder Detection (Teacher, Size-Matched LOO)

| Scorer / Paired Diff | `MV-75` Teacher (`24` docs) | `MV-75` Teacher (`24` docs) 95% CI | `n` | `MV-78` Teacher (`9` docs) | `MV-78` Teacher (`9` docs) 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `intruder_auc` | `0.6024` | `[0.5483, 0.6457]` | 105 | `0.5723` | `[0.5362, 0.6397]` | 105 |
| `role_loo` · `intruder_top1` | `0.3792` | `[0.3132, 0.4249]` | 105 | `0.3196` | `[0.2788, 0.3922]` | 105 |
| `bge_centred_loo` · `intruder_auc` | `0.7895` | `[0.7184, 0.8476]` | 105 | `0.7996` | `[0.7455, 0.8421]` | 105 |
| `bge_centred_loo` · `intruder_top1` | `0.6286` | `[0.5190, 0.7081]` | 105 | `0.5905` | `[0.5000, 0.6596]` | 105 |
| `bge_raw_loo` · `intruder_auc` | `0.7824` | `[0.7213, 0.8318]` | 105 | `0.7655` | `[0.7197, 0.8051]` | 105 |
| `bge_raw_loo` · `intruder_top1` | `0.5714` | `[0.4719, 0.6491]` | 105 | `0.5524` | `[0.4791, 0.6203]` | 105 |
| `hybrid_oof` · `intruder_auc` | `0.7894` | `[0.7169, 0.8491]` | 105 | `0.7998` | `[0.7300, 0.8460]` | 105 |
| `hybrid_oof` · `intruder_top1` | `0.6381` | `[0.5472, 0.7053]` | 105 | `0.6095` | `[0.5454, 0.6667]` | 105 |
| `hybrid_fixed_020` · `intruder_auc` | `0.7941` | `[0.7245, 0.8518]` | 105 | `0.7982` | `[0.7300, 0.8448]` | 105 |
| `hybrid_fixed_020` · `intruder_top1` | `0.6381` | `[0.5472, 0.7053]` | 105 | `0.6286` | `[0.5467, 0.6923]` | 105 |
| `chance_top1` | `0.2455` | — | 105 | `0.2448` | — | 105 |
| Paired `topic_minus_role` (`intruder_auc`) | `+0.1871` | `[+0.1197, +0.2545]` | 105 | `+0.2273` | `[+0.1602, +0.2538]` | 105 |
| Paired `hybrid_minus_topic` (`intruder_auc`) | `-0.0001` | `[-0.0195, +0.0157]` | 105 | `+0.0002` | `[-0.0303, +0.0133]` | 105 |
| Paired `hybrid_fixed_minus_topic` (`intruder_auc`) | `+0.0046` | `[-0.0106, +0.0196]` | 105 | `-0.0015` | `[-0.0306, +0.0103]` | 105 |
| Paired `hybrid_minus_role` (`intruder_auc`) | `+0.1870` | `[+0.1244, +0.2484]` | 105 | `+0.2275` | `[+0.1338, +0.2563]` | 105 |
| Paired `centred_minus_raw` (`intruder_auc`) | `+0.0071` | `[-0.0187, +0.0311]` | 105 | `+0.0341` | `[+0.0060, +0.0518]` | 105 |

## Zero-Shot `MV-76` Student Transfer on Unseen `MV-78` (`9` Docs)

### Primary Inference Surface: `MV-78` `all_student_eligible` (`9` docs, `134` secs, `493` paras, `1,841` sents)

#### Task A: Home-Paragraph Ranking (`MV-78` `all_student_eligible`)

| Scorer / Paired Diff | `mv76_soft` (primary) | `mv76_soft` (primary) 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `home_pair_acc` | `0.6002` | `[0.5737, 0.6305]` | 6,689 | `0.5974` | `[0.5750, 0.6213]` | 6,689 |
| `role_loo` · `home_top1_acc` | `0.3677` | `[0.3522, 0.3969]` | 1,841 | `0.3526` | `[0.3282, 0.3899]` | 1,841 |
| `bge_centred_loo` · `home_pair_acc` | `0.7959` | `[0.7698, 0.8169]` | 6,689 | `0.7959` | `[0.7698, 0.8169]` | 6,689 |
| `bge_centred_loo` · `home_top1_acc` | `0.5986` | `[0.5788, 0.6162]` | 1,841 | `0.5986` | `[0.5788, 0.6162]` | 1,841 |
| `bge_raw_loo` · `home_pair_acc` | `0.7615` | `[0.7244, 0.7933]` | 6,689 | `0.7615` | `[0.7244, 0.7933]` | 6,689 |
| `bge_raw_loo` · `home_top1_acc` | `0.5611` | `[0.5211, 0.5987]` | 1,841 | `0.5611` | `[0.5211, 0.5987]` | 1,841 |
| `hybrid_oof` · `home_pair_acc` | `0.7962` | `[0.7683, 0.8188]` | 6,689 | `0.7953` | `[0.7662, 0.8174]` | 6,689 |
| `hybrid_oof` · `home_top1_acc` | `0.6024` | `[0.5804, 0.6256]` | 1,841 | `0.5986` | `[0.5740, 0.6200]` | 1,841 |
| `hybrid_fixed_020` · `home_pair_acc` | `0.7883` | `[0.7617, 0.8105]` | 6,689 | `0.7932` | `[0.7671, 0.8141]` | 6,689 |
| `hybrid_fixed_020` · `home_top1_acc` | `0.5959` | `[0.5698, 0.6180]` | 1,841 | `0.5986` | `[0.5762, 0.6141]` | 1,841 |
| `chance_top1` | `0.2715` | — | 1,841 | `0.2715` | — | 1,841 |
| Paired `topic_minus_role` (`home_pair_acc`) | `+0.1957` | `[+0.1692, +0.2152]` | 6,689 | `+0.1985` | `[+0.1777, +0.2131]` | 6,689 |
| Paired `hybrid_minus_topic` (`home_pair_acc`) | `+0.0003` | `[-0.0027, +0.0032]` | 6,689 | `-0.0006` | `[-0.0064, +0.0032]` | 6,689 |
| Paired `hybrid_fixed_minus_topic` (`home_pair_acc`) | `-0.0076` | `[-0.0146, -0.0003]` | 6,689 | `-0.0027` | `[-0.0069, +0.0019]` | 6,689 |
| Paired `hybrid_minus_role` (`home_pair_acc`) | `+0.1960` | `[+0.1702, +0.2146]` | 6,689 | `+0.1979` | `[+0.1718, +0.2127]` | 6,689 |
| Paired `centred_minus_raw` (`home_pair_acc`) | `+0.0344` | `[+0.0222, +0.0477]` | 6,689 | `+0.0344` | `[+0.0222, +0.0477]` | 6,689 |

#### Task B: Planted Cross-Paragraph Intruder Detection (`MV-78` `all_student_eligible`, Size-Matched LOO)

| Scorer / Paired Diff | `mv76_soft` (primary) | `mv76_soft` (primary) 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `intruder_auc` | `0.6220` | `[0.5514, 0.6683]` | 134 | `0.5577` | `[0.5146, 0.5892]` | 134 |
| `role_loo` · `intruder_top1` | `0.3731` | `[0.3311, 0.4088]` | 134 | `0.3143` | `[0.2800, 0.3376]` | 134 |
| `bge_centred_loo` · `intruder_auc` | `0.7547` | `[0.6595, 0.8305]` | 134 | `0.7547` | `[0.6595, 0.8305]` | 134 |
| `bge_centred_loo` · `intruder_top1` | `0.5224` | `[0.4082, 0.6327]` | 134 | `0.5224` | `[0.4082, 0.6327]` | 134 |
| `bge_raw_loo` · `intruder_auc` | `0.7505` | `[0.6599, 0.8207]` | 134 | `0.7505` | `[0.6599, 0.8207]` | 134 |
| `bge_raw_loo` · `intruder_top1` | `0.5224` | `[0.4148, 0.6204]` | 134 | `0.5224` | `[0.4148, 0.6204]` | 134 |
| `hybrid_oof` · `intruder_auc` | `0.7585` | `[0.6581, 0.8351]` | 134 | `0.7590` | `[0.6620, 0.8317]` | 134 |
| `hybrid_oof` · `intruder_top1` | `0.5299` | `[0.4091, 0.6354]` | 134 | `0.5299` | `[0.4091, 0.6354]` | 134 |
| `hybrid_fixed_020` · `intruder_auc` | `0.7562` | `[0.6551, 0.8326]` | 134 | `0.7595` | `[0.6631, 0.8346]` | 134 |
| `hybrid_fixed_020` · `intruder_top1` | `0.5299` | `[0.3979, 0.6324]` | 134 | `0.5373` | `[0.4227, 0.6482]` | 134 |
| `chance_top1` | `0.2359` | — | 134 | `0.2359` | — | 134 |
| Paired `topic_minus_role` (`intruder_auc`) | `+0.1327` | `[+0.0306, +0.2015]` | 134 | `+0.1970` | `[+0.1174, +0.2598]` | 134 |
| Paired `hybrid_minus_topic` (`intruder_auc`) | `+0.0038` | `[-0.0025, +0.0114]` | 134 | `+0.0043` | `[-0.0029, +0.0106]` | 134 |
| Paired `hybrid_fixed_minus_topic` (`intruder_auc`) | `+0.0015` | `[-0.0081, +0.0164]` | 134 | `+0.0047` | `[-0.0035, +0.0151]` | 134 |
| Paired `hybrid_minus_role` (`intruder_auc`) | `+0.1365` | `[+0.0287, +0.2078]` | 134 | `+0.2013` | `[+0.1229, +0.2586]` | 134 |
| Paired `centred_minus_raw` (`intruder_auc`) | `+0.0042` | `[-0.0162, +0.0271]` | 134 | `+0.0042` | `[-0.0162, +0.0271]` | 134 |

### Paired Diagnostic Subset: `MV-78` `teacher_eligible` (`9` docs, `105` secs, `358` paras, `1,187` sents)

#### Task A: Home-Paragraph Ranking (`MV-78` `teacher_eligible`)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `home_pair_acc` | `0.5467` | `[0.5227, 0.5860]` | 3,750 | `0.5637` | `[0.5438, 0.5967]` | 3,750 |
| `role_loo` · `home_top1_acc` | `0.3766` | `[0.3507, 0.4192]` | 1,187 | `0.3867` | `[0.3699, 0.4117]` | 1,187 |
| `bge_centred_loo` · `home_pair_acc` | `0.7885` | `[0.7682, 0.8073]` | 3,750 | `0.7885` | `[0.7682, 0.8073]` | 3,750 |
| `bge_centred_loo` · `home_top1_acc` | `0.6040` | `[0.5706, 0.6614]` | 1,187 | `0.6040` | `[0.5706, 0.6614]` | 1,187 |
| `bge_raw_loo` · `home_pair_acc` | `0.7403` | `[0.6893, 0.7741]` | 3,750 | `0.7403` | `[0.6893, 0.7741]` | 3,750 |
| `bge_raw_loo` · `home_top1_acc` | `0.5468` | `[0.4973, 0.5971]` | 1,187 | `0.5468` | `[0.4973, 0.5971]` | 1,187 |
| `hybrid_oof` · `home_pair_acc` | `0.7853` | `[0.7640, 0.8039]` | 3,750 | `0.7843` | `[0.7617, 0.8036]` | 3,750 |
| `hybrid_oof` · `home_top1_acc` | `0.5998` | `[0.5640, 0.6553]` | 1,187 | `0.5965` | `[0.5599, 0.6509]` | 1,187 |
| `hybrid_fixed_020` · `home_pair_acc` | `0.7699` | `[0.7422, 0.7923]` | 3,750 | `0.7760` | `[0.7460, 0.8009]` | 3,750 |
| `hybrid_fixed_020` · `home_top1_acc` | `0.5864` | `[0.5543, 0.6347]` | 1,187 | `0.5939` | `[0.5626, 0.6412]` | 1,187 |
| `chance_top1` | `0.2981` | — | 1,187 | `0.2981` | — | 1,187 |
| Paired `topic_minus_role` (`home_pair_acc`) | `+0.2419` | `[+0.2066, +0.2549]` | 3,750 | `+0.2248` | `[+0.1835, +0.2460]` | 3,750 |
| Paired `hybrid_minus_topic` (`home_pair_acc`) | `-0.0032` | `[-0.0064, +0.0000]` | 3,750 | `-0.0043` | `[-0.0099, -0.0009]` | 3,750 |
| Paired `hybrid_fixed_minus_topic` (`home_pair_acc`) | `-0.0187` | `[-0.0284, -0.0139]` | 3,750 | `-0.0125` | `[-0.0254, -0.0050]` | 3,750 |
| Paired `hybrid_minus_role` (`home_pair_acc`) | `+0.2387` | `[+0.2017, +0.2518]` | 3,750 | `+0.2205` | `[+0.1744, +0.2427]` | 3,750 |
| Paired `centred_minus_raw` (`home_pair_acc`) | `+0.0483` | `[+0.0311, +0.0835]` | 3,750 | `+0.0483` | `[+0.0311, +0.0835]` | 3,750 |

#### Task B: Planted Cross-Paragraph Intruder Detection (`MV-78` `teacher_eligible`, Size-Matched LOO)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `intruder_auc` | `0.5619` | `[0.5083, 0.6203]` | 105 | `0.5259` | `[0.4905, 0.5674]` | 105 |
| `role_loo` · `intruder_top1` | `0.3048` | `[0.2391, 0.3708]` | 105 | `0.2808` | `[0.1952, 0.3648]` | 105 |
| `bge_centred_loo` · `intruder_auc` | `0.7771` | `[0.7145, 0.8232]` | 105 | `0.7771` | `[0.7145, 0.8232]` | 105 |
| `bge_centred_loo` · `intruder_top1` | `0.6095` | `[0.5466, 0.6552]` | 105 | `0.6095` | `[0.5466, 0.6552]` | 105 |
| `bge_raw_loo` · `intruder_auc` | `0.7509` | `[0.6998, 0.7909]` | 105 | `0.7509` | `[0.6998, 0.7909]` | 105 |
| `bge_raw_loo` · `intruder_top1` | `0.4952` | `[0.4362, 0.5455]` | 105 | `0.4952` | `[0.4362, 0.5455]` | 105 |
| `hybrid_oof` · `intruder_auc` | `0.7768` | `[0.7175, 0.8278]` | 105 | `0.7768` | `[0.7125, 0.8278]` | 105 |
| `hybrid_oof` · `intruder_top1` | `0.5905` | `[0.5263, 0.6466]` | 105 | `0.6000` | `[0.5410, 0.6495]` | 105 |
| `hybrid_fixed_020` · `intruder_auc` | `0.7774` | `[0.7149, 0.8247]` | 105 | `0.7658` | `[0.7023, 0.8290]` | 105 |
| `hybrid_fixed_020` · `intruder_top1` | `0.5810` | `[0.5217, 0.6308]` | 105 | `0.5619` | `[0.4713, 0.6375]` | 105 |
| `chance_top1` | `0.2504` | — | 105 | `0.2504` | — | 105 |
| Paired `topic_minus_role` (`intruder_auc`) | `+0.2153` | `[+0.1122, +0.2967]` | 105 | `+0.2513` | `[+0.1506, +0.3068]` | 105 |
| Paired `hybrid_minus_topic` (`intruder_auc`) | `-0.0003` | `[-0.0137, +0.0089]` | 105 | `-0.0003` | `[-0.0075, +0.0060]` | 105 |
| Paired `hybrid_fixed_minus_topic` (`intruder_auc`) | `+0.0003` | `[-0.0208, +0.0088]` | 105 | `-0.0114` | `[-0.0369, +0.0101]` | 105 |
| Paired `hybrid_minus_role` (`intruder_auc`) | `+0.2149` | `[+0.1190, +0.3011]` | 105 | `+0.2509` | `[+0.1499, +0.3071]` | 105 |
| Paired `centred_minus_raw` (`intruder_auc`) | `+0.0263` | `[-0.0004, +0.0543]` | 105 | `+0.0263` | `[-0.0004, +0.0543]` | 105 |

## Secondary Diagnostic: `MV-76` OOF Student on `MV-75` (`24` Docs)

### `MV-75` OOF `all_student_eligible` (`24` docs, `125` secs, `755` paras, `3,115` sents)

#### Task A: Home-Paragraph Ranking (`MV-75` OOF `all_student_eligible`)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `home_pair_acc` | `0.6416` | `[0.6231, 0.6581]` | 30,384 | `0.6099` | `[0.5961, 0.6232]` | 30,384 |
| `role_loo` · `home_top1_acc` | `0.2385` | `[0.1852, 0.2989]` | 3,115 | `0.2307` | `[0.1756, 0.2947]` | 3,115 |
| `bge_centred_loo` · `home_pair_acc` | `0.8356` | `[0.8113, 0.8542]` | 30,384 | `0.8356` | `[0.8113, 0.8542]` | 30,384 |
| `bge_centred_loo` · `home_top1_acc` | `0.5194` | `[0.4723, 0.5666]` | 3,115 | `0.5194` | `[0.4723, 0.5666]` | 3,115 |
| `bge_raw_loo` · `home_pair_acc` | `0.7918` | `[0.7574, 0.8195]` | 30,384 | `0.7918` | `[0.7574, 0.8195]` | 30,384 |
| `bge_raw_loo` · `home_top1_acc` | `0.4915` | `[0.4386, 0.5477]` | 3,115 | `0.4915` | `[0.4386, 0.5477]` | 3,115 |
| `hybrid_oof` · `home_pair_acc` | `0.8366` | `[0.8129, 0.8559]` | 30,384 | `0.8355` | `[0.8115, 0.8539]` | 30,384 |
| `hybrid_oof` · `home_top1_acc` | `0.5242` | `[0.4783, 0.5706]` | 3,115 | `0.5210` | `[0.4702, 0.5703]` | 3,115 |
| `hybrid_fixed_020` · `home_pair_acc` | `0.8362` | `[0.8145, 0.8543]` | 30,384 | `0.8352` | `[0.8131, 0.8526]` | 30,384 |
| `hybrid_fixed_020` · `home_top1_acc` | `0.5204` | `[0.4749, 0.5675]` | 3,115 | `0.5152` | `[0.4692, 0.5619]` | 3,115 |
| `chance_top1` | `0.1627` | — | 3,115 | `0.1627` | — | 3,115 |
| Paired `topic_minus_role` (`home_pair_acc`) | `+0.1940` | `[+0.1734, +0.2138]` | 30,384 | `+0.2257` | `[+0.2001, +0.2474]` | 30,384 |
| Paired `hybrid_minus_topic` (`home_pair_acc`) | `+0.0011` | `[-0.0004, +0.0028]` | 30,384 | `-0.0001` | `[-0.0017, +0.0018]` | 30,384 |
| Paired `hybrid_fixed_minus_topic` (`home_pair_acc`) | `+0.0006` | `[-0.0021, +0.0046]` | 30,384 | `-0.0004` | `[-0.0035, +0.0037]` | 30,384 |
| Paired `hybrid_minus_role` (`home_pair_acc`) | `+0.1950` | `[+0.1743, +0.2158]` | 30,384 | `+0.2256` | `[+0.2000, +0.2474]` | 30,384 |
| Paired `centred_minus_raw` (`home_pair_acc`) | `+0.0438` | `[+0.0333, +0.0556]` | 30,384 | `+0.0438` | `[+0.0333, +0.0556]` | 30,384 |

#### Task B: Planted Cross-Paragraph Intruder Detection (`MV-75` OOF `all_student_eligible`, Size-Matched LOO)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `intruder_auc` | `0.6214` | `[0.5558, 0.6850]` | 125 | `0.5884` | `[0.5472, 0.6292]` | 125 |
| `role_loo` · `intruder_top1` | `0.3360` | `[0.2416, 0.4386]` | 125 | `0.3087` | `[0.2724, 0.3404]` | 125 |
| `bge_centred_loo` · `intruder_auc` | `0.7718` | `[0.7249, 0.8172]` | 125 | `0.7718` | `[0.7249, 0.8172]` | 125 |
| `bge_centred_loo` · `intruder_top1` | `0.5600` | `[0.4659, 0.6491]` | 125 | `0.5600` | `[0.4659, 0.6491]` | 125 |
| `bge_raw_loo` · `intruder_auc` | `0.7408` | `[0.6924, 0.7899]` | 125 | `0.7408` | `[0.6924, 0.7899]` | 125 |
| `bge_raw_loo` · `intruder_top1` | `0.4960` | `[0.3980, 0.5825]` | 125 | `0.4960` | `[0.3980, 0.5825]` | 125 |
| `hybrid_oof` · `intruder_auc` | `0.7736` | `[0.7206, 0.8242]` | 125 | `0.7752` | `[0.7286, 0.8204]` | 125 |
| `hybrid_oof` · `intruder_top1` | `0.5600` | `[0.4407, 0.6667]` | 125 | `0.5680` | `[0.4574, 0.6629]` | 125 |
| `hybrid_fixed_020` · `intruder_auc` | `0.7864` | `[0.7386, 0.8314]` | 125 | `0.7734` | `[0.7227, 0.8226]` | 125 |
| `hybrid_fixed_020` · `intruder_top1` | `0.5760` | `[0.4444, 0.6911]` | 125 | `0.5600` | `[0.4456, 0.6591]` | 125 |
| `chance_top1` | `0.2254` | — | 125 | `0.2254` | — | 125 |
| Paired `topic_minus_role` (`intruder_auc`) | `+0.1504` | `[+0.0904, +0.2161]` | 125 | `+0.1834` | `[+0.1386, +0.2281]` | 125 |
| Paired `hybrid_minus_topic` (`intruder_auc`) | `+0.0018` | `[-0.0183, +0.0199]` | 125 | `+0.0034` | `[-0.0114, +0.0155]` | 125 |
| Paired `hybrid_fixed_minus_topic` (`intruder_auc`) | `+0.0146` | `[-0.0095, +0.0354]` | 125 | `+0.0016` | `[-0.0196, +0.0210]` | 125 |
| Paired `hybrid_minus_role` (`intruder_auc`) | `+0.1522` | `[+0.0927, +0.2101]` | 125 | `+0.1868` | `[+0.1426, +0.2268]` | 125 |
| Paired `centred_minus_raw` (`intruder_auc`) | `+0.0310` | `[+0.0138, +0.0507]` | 125 | `+0.0310` | `[+0.0138, +0.0507]` | 125 |

### `MV-75` OOF `teacher_eligible` (`24` docs, `105` secs, `538` paras, `1,896` sents)

#### Task A: Home-Paragraph Ranking (`MV-75` OOF `teacher_eligible`)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `home_pair_acc` | `0.6394` | `[0.6084, 0.6719]` | 14,014 | `0.6228` | `[0.6033, 0.6424]` | 14,014 |
| `role_loo` · `home_top1_acc` | `0.2700` | `[0.2210, 0.3277]` | 1,896 | `0.2698` | `[0.2114, 0.3414]` | 1,896 |
| `bge_centred_loo` · `home_pair_acc` | `0.8318` | `[0.8059, 0.8518]` | 14,014 | `0.8318` | `[0.8059, 0.8518]` | 14,014 |
| `bge_centred_loo` · `home_top1_acc` | `0.5596` | `[0.5159, 0.6070]` | 1,896 | `0.5596` | `[0.5159, 0.6070]` | 1,896 |
| `bge_raw_loo` · `home_pair_acc` | `0.7721` | `[0.7387, 0.7985]` | 14,014 | `0.7721` | `[0.7387, 0.7985]` | 14,014 |
| `bge_raw_loo` · `home_top1_acc` | `0.5142` | `[0.4647, 0.5654]` | 1,896 | `0.5142` | `[0.4647, 0.5654]` | 1,896 |
| `hybrid_oof` · `home_pair_acc` | `0.8318` | `[0.8064, 0.8513]` | 14,014 | `0.8322` | `[0.8070, 0.8519]` | 14,014 |
| `hybrid_oof` · `home_top1_acc` | `0.5654` | `[0.5201, 0.6151]` | 1,896 | `0.5654` | `[0.5216, 0.6132]` | 1,896 |
| `hybrid_fixed_020` · `home_pair_acc` | `0.8282` | `[0.8049, 0.8472]` | 14,014 | `0.8272` | `[0.8036, 0.8466]` | 14,014 |
| `hybrid_fixed_020` · `home_top1_acc` | `0.5601` | `[0.5147, 0.6111]` | 1,896 | `0.5585` | `[0.5100, 0.6130]` | 1,896 |
| `chance_top1` | `0.1938` | — | 1,896 | `0.1938` | — | 1,896 |
| Paired `topic_minus_role` (`home_pair_acc`) | `+0.1925` | `[+0.1638, +0.2201]` | 14,014 | `+0.2090` | `[+0.1853, +0.2271]` | 14,014 |
| Paired `hybrid_minus_topic` (`home_pair_acc`) | `+0.0000` | `[-0.0015, +0.0023]` | 14,014 | `+0.0004` | `[-0.0011, +0.0024]` | 14,014 |
| Paired `hybrid_fixed_minus_topic` (`home_pair_acc`) | `-0.0036` | `[-0.0067, +0.0016]` | 14,014 | `-0.0046` | `[-0.0081, +0.0008]` | 14,014 |
| Paired `hybrid_minus_role` (`home_pair_acc`) | `+0.1925` | `[+0.1640, +0.2200]` | 14,014 | `+0.2093` | `[+0.1858, +0.2281]` | 14,014 |
| Paired `centred_minus_raw` (`home_pair_acc`) | `+0.0597` | `[+0.0507, +0.0693]` | 14,014 | `+0.0597` | `[+0.0507, +0.0693]` | 14,014 |

#### Task B: Planted Cross-Paragraph Intruder Detection (`MV-75` OOF `teacher_eligible`, Size-Matched LOO)

| Scorer / Paired Diff | `mv76_soft` | `mv76_soft` 95% CI | `n` | `mv76_hard` | `mv76_hard` 95% CI | `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `intruder_auc` | `0.5923` | `[0.5258, 0.6574]` | 105 | `0.5692` | `[0.5239, 0.6190]` | 105 |
| `role_loo` · `intruder_top1` | `0.3619` | `[0.2679, 0.4455]` | 105 | `0.3240` | `[0.2566, 0.3934]` | 105 |
| `bge_centred_loo` · `intruder_auc` | `0.7902` | `[0.7310, 0.8428]` | 105 | `0.7902` | `[0.7310, 0.8428]` | 105 |
| `bge_centred_loo` · `intruder_top1` | `0.6381` | `[0.5579, 0.7176]` | 105 | `0.6381` | `[0.5579, 0.7176]` | 105 |
| `bge_raw_loo` · `intruder_auc` | `0.7919` | `[0.7428, 0.8336]` | 105 | `0.7919` | `[0.7428, 0.8336]` | 105 |
| `bge_raw_loo` · `intruder_top1` | `0.6190` | `[0.5421, 0.6875]` | 105 | `0.6190` | `[0.5421, 0.6875]` | 105 |
| `hybrid_oof` · `intruder_auc` | `0.7807` | `[0.7135, 0.8399]` | 105 | `0.7855` | `[0.7194, 0.8448]` | 105 |
| `hybrid_oof` · `intruder_top1` | `0.6381` | `[0.5490, 0.7236]` | 105 | `0.6381` | `[0.5490, 0.7236]` | 105 |
| `hybrid_fixed_020` · `intruder_auc` | `0.7802` | `[0.7269, 0.8346]` | 105 | `0.7797` | `[0.7191, 0.8417]` | 105 |
| `hybrid_fixed_020` · `intruder_top1` | `0.6190` | `[0.5263, 0.7222]` | 105 | `0.6095` | `[0.5098, 0.7183]` | 105 |
| `chance_top1` | `0.2560` | — | 105 | `0.2560` | — | 105 |
| Paired `topic_minus_role` (`intruder_auc`) | `+0.1979` | `[+0.1005, +0.2825]` | 105 | `+0.2211` | `[+0.1354, +0.2878]` | 105 |
| Paired `hybrid_minus_topic` (`intruder_auc`) | `-0.0095` | `[-0.0312, +0.0080]` | 105 | `-0.0048` | `[-0.0238, +0.0112]` | 105 |
| Paired `hybrid_fixed_minus_topic` (`intruder_auc`) | `-0.0100` | `[-0.0329, +0.0161]` | 105 | `-0.0106` | `[-0.0331, +0.0128]` | 105 |
| Paired `hybrid_minus_role` (`intruder_auc`) | `+0.1884` | `[+0.0792, +0.2788]` | 105 | `+0.2163` | `[+0.1232, +0.2864]` | 105 |
| Paired `centred_minus_raw` (`intruder_auc`) | `-0.0017` | `[-0.0264, +0.0299]` | 105 | `-0.0017` | `[-0.0264, +0.0299]` | 105 |

## Complementarity & Error-Independence Diagnostics (All 10 Arms)

Margin correlations `(Δ_topic, Δ_role)` use Task A home-vs-foreign pair margins (`bge_centred_loo` vs. `role_loo`) with `2,000`-draw whole-document cluster bootstrap 95% CIs. `topic_tie = 0` in all 10 arms, so `either_tie == role_tie` (`0` for continuous `mv76_soft` arms, non-zero only for discrete `teacher` and `mv76_hard` arms).

| Arm | Pearson `r` (95% CI) | Spearman `ρ` (95% CI) | `role_on_topic_errors` (95% CI) | `topic_on_role_errors` (95% CI) | `both_right` | `only_topic_right` | `only_role_right` | `both_wrong` | `either_tie` | `total_pairs` |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` teacher | `+0.3072` `[+0.2654, +0.3437]` | `+0.2962` `[+0.2502, +0.3374]` | `0.5539` `[0.4969, 0.6091]` (`n=2,357`) | `0.7486` `[0.7069, 0.7826]` (`n=3,847`) | 8,149 | 2,880 | 1,221 | 967 | 797 | 14,014 |
| `MV-78` teacher | `+0.2654` `[+0.2210, +0.3751]` | `+0.2537` `[+0.2167, +0.3431]` | `0.4357` `[0.3503, 0.4934]` (`n=793`) | `0.6977` `[0.6603, 0.7205]` (`n=1,386`) | 1,695 | 967 | 317 | 419 | 352 | 3,750 |
| `MV-78` `all_student_eligible` · `mv76_soft` | `+0.2676` `[+0.2442, +0.2896]` | `+0.2666` `[+0.2494, +0.2799]` | `0.4498` `[0.4296, 0.4912]` (`n=1,365`) | `0.7191` `[0.6994, 0.7416]` (`n=2,674`) | 3,401 | 1,923 | 614 | 751 | 0 | 6,689 |
| `MV-78` `all_student_eligible` · `mv76_hard` | `+0.2222` `[+0.2031, +0.2426]` | `+0.2174` `[+0.1987, +0.2350]` | `0.4846` `[0.4623, 0.5385]` (`n=1,365`) | `0.7324` `[0.7116, 0.7625]` (`n=2,459`) | 3,146 | 1,801 | 616 | 658 | 468 | 6,689 |
| `MV-78` `teacher_eligible` · `mv76_soft` | `+0.2744` `[+0.2540, +0.3377]` | `+0.2681` `[+0.2470, +0.3334]` | `0.3934` `[0.3745, 0.4425]` (`n=793`) | `0.7171` `[0.6963, 0.7395]` (`n=1,700`) | 1,738 | 1,219 | 312 | 481 | 0 | 3,750 |
| `MV-78` `teacher_eligible` · `mv76_hard` | `+0.2202` `[+0.1877, +0.2846]` | `+0.2085` `[+0.1735, +0.2548]` | `0.4628` `[0.4456, 0.5149]` (`n=793`) | `0.7285` `[0.7035, 0.7585]` (`n=1,451`) | 1,594 | 1,057 | 335 | 394 | 370 | 3,750 |
| `MV-75` OOF `all_student_eligible` · `mv76_soft` | `+0.2523` `[+0.2060, +0.2855]` | `+0.2399` `[+0.1924, +0.2747]` | `0.4990` `[0.4683, 0.5279]` (`n=4,996`) | `0.7702` `[0.7397, 0.7985]` (`n=10,890`) | 17,001 | 8,387 | 2,493 | 2,503 | 0 | 30,384 |
| `MV-75` OOF `all_student_eligible` · `mv76_hard` | `+0.1968` `[+0.1595, +0.2285]` | `+0.1878` `[+0.1438, +0.2236]` | `0.5096` `[0.4806, 0.5410]` (`n=4,996`) | `0.7926` `[0.7678, 0.8139]` (`n=11,087`) | 15,369 | 8,788 | 2,395 | 2,299 | 1,533 | 30,384 |
| `MV-75` OOF `teacher_eligible` · `mv76_soft` | `+0.3110` `[+0.2597, +0.3423]` | `+0.2931` `[+0.2412, +0.3307]` | `0.4714` `[0.4509, 0.4908]` (`n=2,357`) | `0.7535` `[0.7190, 0.7825]` (`n=5,054`) | 7,849 | 3,808 | 1,111 | 1,246 | 0 | 14,014 |
| `MV-75` OOF `teacher_eligible` · `mv76_hard` | `+0.2674` `[+0.2192, +0.3037]` | `+0.2517` `[+0.2023, +0.2891]` | `0.4932` `[0.4677, 0.5188]` (`n=2,357`) | `0.7717` `[0.7399, 0.7989]` (`n=4,857`) | 7,223 | 3,748 | 1,077 | 1,109 | 857 | 14,014 |

## Compute Leases & Runtime (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Wall Time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 `verify-freeze` | `8f49214643` | `cpu:2` | 2 | `< 3 s` | 0 | `ok = true`, strictly `1` file (`freeze.json`), all `22` upstream + code + prereg hashes + `1-to-1` bijection verified |
| Step 2 `run` | `775f424f09` | `cpu:2` | 2 | `19.66 s` | 0 | `results.json` written, `freeze.json` byte-identical, `mv85_role_loo_parity` `40/40` (`max_abs_diff = 0.0 <= 1e-12`), verdicts recorded (`topic_beats_role`, `roles_redundant_or_marginal_vs_topic`, `student_hybrid_neutral_or_mixed_externally`) |

- **Thread caps enforced (D-081):** `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Cloud / GPU / LLM spend:** `$0.00` USD, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded.

## SHA-256 Manifest

- **Private output directory (`/work/embed-write/output/moves/mv86-r313/`):**
  - `freeze.json` (Step 1, verified byte-identical before & after Step 2): `084b002e614860bcb0c244ed39c28c859f9adebe166ae6f25f9a1ea135e2fa62`
  - `results.json` (Step 2): `92e420b1130e01ddd15d8b07c36cee91d37bfbb9cbcf0ec0fecd779e2d4f0aa4`
- **Tracked Step 1 preregistration & code (verified unmodified):**
  - `experiments/preregistration/d112_placement_rival.json`: `ed4ceafaaf14c3ea5e4f8d7aafe64113c3c317690cbbb0ec5886c3acd51e2c7f`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`

## Caveats, Granularity & Residuals

- **9-document external bootstrap granularity:** Whole-document cluster bootstrap on `MV-78`/`MV-82` resamples only `9` documents (coarser CI granularity than the `24`-document `MV-75` bank); external CIs should be interpreted accordingly.
- **Finite-sample LOO size asymmetry:** Task A `home_pair_acc` compares `p_home \ {s}` (size `n_home - 1`) against foreign paragraphs (size `n_other`); size-matched Task B `intruder_auc` (identical LOO size `|P'| - 1` for every sentence in `P'`) is reported alongside it and confirms the exact same directional findings.
- **Provisional / LLM-built (D-110):** All role labels are LLM-built (`MV-75` / `MV-78` 3-run consensus) or zero-shot distilled (`MV-76`). This result is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.
- **Unwired by design:** `experiments/d112_placement_rival.py` remains CLI-only and unwired in product code until `G-05` passes.
- **Pending D-023 audit:** Step 2 results require independent clean-room D-023 review before reconciling MV-86 in `docs/todo-09-corpus.md`.
