# MV-85 · D-112 v3 Stage-1 Paragraph Move Cohesion & Planted Cross-Paragraph Misplacement Discovery (G-05 placement precursor): Step 2 Results

> **Disclaimer (D-110, D-112, D-034, D-039):** This is a strictly **LLM-built / provisional** Stage-1 paragraph move cohesion & planted cross-paragraph misplacement discovery (`G-05` placement precursor) on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation, PR #1529), directly advancing Stage 1's D-039 Step 3 ("sentences that would fit better in another paragraph") after D-023-audited **MV-83** (PR #1534). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 2 ran strictly pure CPU (`$0.00` USD cloud spend, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded) against the D-034-approved Step 1 freeze (`PR #1537`, merge `4dc445c65dd91d13ee474a96b10f8bd8cce895e3`).

- **Row & lane:** MV-85 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A461` (2026-12-16).
- **Predecessor freeze:** `docs/discovery/d112-placement-discovery-r313.md` (`PR #1537`, merge `4dc445c65dd91d13ee474a96b10f8bd8cce895e3`, strong-model D-034 review `ready-with-nits` `issuecomment-7766275995`, `0` blocking, `0` material). Zero Step 1 code, test, preregistration, doc, or freeze files were modified; `/work/embed-write/output/moves/mv85-r313/freeze.json` remained byte-identical before and after Step 2.
- **Settings (pinned in Step 1):** `laplace_alpha = 1.0`, `mark_beta_alpha = 1.0`, natural log in nats, `K = 9` roles, `M = 9` marks, `tie_atol = 1e-12`, zero fitted test parameters, `bootstrap_draws = 2,000` (whole-document cluster bootstrap, linear quantiles `[0.025, 0.975]`), seeds `mv75_boot = 85100`, `mv78_boot = 85200`, `intruder_teacher = 85300`, `intruder_teacher_boot = 85301`, `intruder_student = 85302`, `intruder_student_boot = 85303`.
- **Private outputs (`/work/embed-write/output/moves/mv85-r313/`):** `freeze.json` (unchanged) and `results.json` (`ac78a7b66ea190b879c8555a1cb85bb288cfbdd1cae586d63835c3d2ce29726e`).

## Pre-Registered Exhaustive Verdicts (`evaluate_verdicts`)

| Verdict Axis | Outcome | Pre-Registered Rule & Exact Threshold Checks |
| --- | --- | --- |
| `placement_signal_verdict` | **`paragraph_move_cohesion_holds`** | **All 5 thresholds MET (teacher `role_loo` primary):** `mv75_home_pair_ci_lo = 0.654824 > 0.55` (pass; point `0.697053`), `mv78_home_pair_acc = 0.583467 > 0.55` (pass), `mv78_home_pair_ci_lo = 0.536264 > 0.50` (pass), `mv75_delta_same_para_ci_lo = +0.151801 > 0.05` (pass; point `+0.218273`), `mv78_delta_same_para_ci_lo = +0.036849 > 0.0` (pass; point `+0.099657`). |
| `marks_placement_value_verdict` | **`marks_hurt_placement`** | **`marks_improve_placement` NOT met:** `mv75_marks_minus_role_ci_lo = -0.017998 <= 0.0` (fail; point `-0.007778`), `mv78_marks_minus_role_delta = -0.006400 <= 0.0` (fail). **`marks_neutral_or_mixed` NOT met:** `mv75_marks_minus_role_ci_hi = -0.000578 < 0.0` (fail; `mv78_marks_minus_role_ci_hi = +0.000330 >= 0.0`, pass). **`marks_hurt_placement` MET** (exhaustive fallback: `MV-75` paired 95% CI is strictly below zero `[-0.017998, -0.000578]`). |
| `student_placement_transfer_verdict` | **`student_transfers_placement`** | **Primary (`MV-78` `all_student_eligible`, `role_plus_marks_loo`): `student_soft_transfers_and_beats_hard` NOT met:** `mv78_student_soft_home_pair_ci_lo = 0.559077 > 0.55` (pass; point `0.592017`), `mv78_soft_minus_hard_ci_lo = -0.022675 <= 0.0` (fail; point `-0.005008`, CI `[-0.022675, +0.010138]`). **`student_transfers_placement` MET:** both `mv78_student_soft_home_pair_ci_lo = 0.559077 > 0.55` (pass) and `mv78_student_hard_home_pair_ci_lo = 0.577587 > 0.55` (pass; point `0.597025`). |
| `student_placement_transfer_verdict_teacher_eligible_diagnostic` | **`student_weak_or_fails_placement`** | **Paired diagnostic (`MV-78` `teacher_eligible`, `role_plus_marks_loo`):** neither soft (`ci_lo = 0.502336 <= 0.55`, point `0.536533`) nor hard (`ci_lo = 0.522684 <= 0.55`, point `0.541733`) clears the `0.55` lower-bound bar on the smaller teacher-agreed subset (`1,187` sents / `3,750` pairs vs. `1,841` sents / `6,689` pairs); `soft_minus_hard = -0.005200` (`[-0.053539, +0.019535]`). |

**Headline scientific takeaway (provisional, LLM-built):**
1. **Paragraph-level move cohesion holds on both `MV-75` and unseen `MV-78`:** under teacher `role_loo`, same-paragraph role agreement exceeds cross-paragraph agreement by `+21.83` pp on `MV-75` (`[+15.18, +29.68]` pp) and `+9.97` pp on unseen `MV-78` (`[+3.68, +13.82]` pp); Task A home-paragraph pairwise ranking reaches `0.6971` (`[0.6548, 0.7387]`) on `MV-75` and `0.5835` (`[0.5363, 0.6088]`) on `MV-78`, and size-matched Task B planted-intruder detection clears `0.50` on both splits (`0.6024` `[0.5468, 0.6454]` on `MV-75`; `0.5723` `[0.5363, 0.6427]` on `MV-78`).
2. **Adding equal-weight `(1/9)` binary marks hurts Task A home-paragraph ranking:** paired `marks_minus_role` is `-0.0078` (`[-0.0180, -0.0006]`) on `MV-75` teacher and `-0.0064` (`[-0.0184, +0.0003]`) on `MV-78` teacher, triggering `marks_hurt_placement`. On Task B `intruder_auc`, adding marks is flat/mixed (`+0.0142` point shift on `MV-75` teacher, `-0.0002` on `MV-78` teacher, with wide overlapping CIs).
3. **Zero-shot `MV-76` (`ModernBERT-large`) transfers paragraph placement on the full inference surface (`all_student_eligible`), with mixed soft-vs-hard behavior across splits and tasks:** on unseen `MV-78` (`all_student_eligible`, `1,841` sents), both `mv76_hard` (`0.5970` `[0.5776, 0.6285]`) and `mv76_soft` (`0.5920` `[0.5591, 0.6287]`) clear `ci_lo > 0.55` under `role_plus_marks_loo`, while `soft_minus_hard` straddles zero on Task A (`-0.0050` `[-0.0227, +0.0101]` `role_plus_marks_loo`; `+0.0028` `[-0.0191, +0.0217]` `role_loo`). On size-matched Task B (`intruder_auc`), `mv76_soft` consistently posts higher point estimates than `mv76_hard` (`0.6220` vs. `0.5577` `role_loo` on `MV-78` `all_student_eligible`; `0.5619` vs. `0.5259` on `MV-78` `teacher_eligible`), and on `24`-doc `MV-75` OOF `all_student_eligible` Task A `soft_minus_hard` is strictly positive (`+0.0317` `[+0.0212, +0.0394]` `role_loo`; `+0.0243` `[+0.0121, +0.0336]` `role_plus_marks_loo`).

## Size-Matched Complement Reading (Step 1 D-034 Review Note)

Per the Step 1 D-034 review note on finite-sample LOO size asymmetry in Task A (`p_home \ {s}` has size `n_home - 1` vs. `n_other` for foreign paragraphs under Laplace `alpha = 1.0`), Task A `home_pair_acc` must be read alongside the three size-matched or non-asymmetric metrics:
- **`Δ_same_para` (pairwise agreement lift, no Laplace shrinkage):** strictly positive in every arm (`+0.2183` `[+0.1518, +0.2968]` `MV-75` teacher; `+0.0997` `[+0.0368, +0.1382]` `MV-78` teacher; `+0.0656` `[+0.0323, +0.1230]` `MV-78` student `all_student_eligible`; `+0.0484` `[+0.0038, +0.1232]` `MV-78` student `teacher_eligible`; `+0.1163` `[+0.0889, +0.1494]` `MV-75` OOF `all_student_eligible`; `+0.1374` `[+0.1012, +0.1820]` `MV-75` OOF `teacher_eligible`).
- **`Δ_para_ll` (LOO paragraph vs. section Dirichlet-Multinomial log-likelihood gain in nats):** negative in every arm (`-0.0801` `[-0.1561, +0.0144]` `MV-75` teacher; `-0.1991` `[-0.2848, -0.1185]` `MV-78` teacher; `-0.2102` `[-0.2406, -0.1312]` `MV-78` student `all_student_eligible`; `-0.1586` `[-0.2003, -0.1177]` `MV-75` OOF `all_student_eligible`). This reflects finite-sample Laplace smoothing (`alpha = 1.0`, `K = 9` pseudocounts) penalizing small paragraphs (`n_P - 1` counts) relative to the larger section-level pool (`n_sec - 1` counts), even when within-paragraph role agreement is substantially higher than cross-paragraph agreement.
- **Task B `intruder_auc` (exact LOO size-matched: every sentence `u ∈ P'` is scored against `P' \ {u}` of identical size `|P'| - 1`):** confirms genuine paragraph cohesion without any paragraph-size confound. Both teacher arms (`0.6024` `[0.5468, 0.6454]` on `MV-75`; `0.5723` `[0.5363, 0.6427]` on `MV-78`, `role_loo`) and `MV-76` student soft (`0.6220` `[0.5516, 0.6695]` on `MV-78` `all_student_eligible`, `0.6214` `[0.5566, 0.6879]` on `MV-75` OOF `all_student_eligible`, `role_loo`) have 95% CIs strictly above `0.50`, and `intruder_top1` exceeds `chance_top1` in every arm.

## Teacher Arms (`MV-75` 24 Docs vs. `MV-78` / `MV-82` 9 Docs)

All bootstrap CIs use `2,000` whole-document cluster draws (`2,000 / 2,000` valid draws on every metric).

### Eligible Counts (Teacher Agreed Roles)

| Split | Docs | Eligible Sections | Eligible Paragraphs | Eligible Sentences | Home-Ranking Pairs (`n`) | Same-Para Pairs (`n`) | Cross-Para Pairs (`n`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` teacher | 24 | 105 | 538 | 1,896 | 14,014 | 3,298 | 25,306 |
| `MV-78` teacher | 9 | 105 | 358 | 1,187 | 3,750 | 1,778 | 6,166 |

### Paragraph Homogeneity (Teacher)

| Metric | `MV-75` Teacher (`24` docs) | `MV-75` 95% CI | `MV-75` `n` | `MV-78` Teacher (`9` docs) | `MV-78` 95% CI | `MV-78` `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `rate_same` | `0.4818` | `[0.4192, 0.5531]` | 3,298 | `0.5090` | `[0.4280, 0.5764]` | 1,778 |
| `rate_cross` | `0.2635` | `[0.2156, 0.3190]` | 25,306 | `0.4093` | `[0.3074, 0.5020]` | 6,166 |
| `Δ_same_para` | `+0.2183` | `[+0.1518, +0.2968]` | 3,298 | `+0.0997` | `[+0.0368, +0.1382]` | 1,778 |
| `Δ_para_ll` (nats) | `-0.0801` | `[-0.1561, +0.0144]` | 1,896 | `-0.1991` | `[-0.2848, -0.1185]` | 1,187 |

### Task A: Home-Paragraph Ranking (Teacher)

| Scorer / Metric | `MV-75` Teacher (`24` docs) | `MV-75` 95% CI | `MV-75` `n` | `MV-78` Teacher (`9` docs) | `MV-78` 95% CI | `MV-78` `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `home_pair_acc` | `0.6971` | `[0.6548, 0.7387]` | 14,014 | `0.5835` | `[0.5363, 0.6088]` | 3,750 |
| `role_loo` · `home_top1_acc` | `0.3085` | `[0.2584, 0.3658]` | 1,896 | `0.4038` | `[0.3412, 0.4415]` | 1,187 |
| `role_plus_marks_loo` · `home_pair_acc` | `0.6893` | `[0.6478, 0.7294]` | 14,014 | `0.5771` | `[0.5181, 0.6057]` | 3,750 |
| `role_plus_marks_loo` · `home_top1_acc` | `0.3125` | `[0.2578, 0.3733]` | 1,896 | `0.4019` | `[0.3354, 0.4423]` | 1,187 |
| `chance_top1` | `0.1938` | — | 1,896 | `0.2981` | — | 1,187 |
| Paired `marks_minus_role` (`home_pair_acc`) | `-0.0078` | `[-0.0180, -0.0006]` | 14,014 | `-0.0064` | `[-0.0184, +0.0003]` | 3,750 |

### Task B: Planted Cross-Paragraph Intruder Detection (Teacher, Size-Matched LOO)

| Scorer / Metric | `MV-75` Teacher (`24` docs) | `MV-75` 95% CI | `MV-75` `n` | `MV-78` Teacher (`9` docs) | `MV-78` 95% CI | `MV-78` `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `role_loo` · `intruder_auc` | `0.6024` | `[0.5468, 0.6454]` | 105 | `0.5723` | `[0.5363, 0.6427]` | 105 |
| `role_loo` · `intruder_top1` | `0.3792` | `[0.3173, 0.4273]` | 105 | `0.3196` | `[0.2832, 0.3964]` | 105 |
| `role_plus_marks_loo` · `intruder_auc` | `0.6165` | `[0.5298, 0.6955]` | 105 | `0.5721` | `[0.5103, 0.6414]` | 105 |
| `role_plus_marks_loo` · `intruder_top1` | `0.3905` | `[0.2787, 0.4845]` | 105 | `0.3190` | `[0.2402, 0.3944]` | 105 |
| `chance_top1` | `0.2455` | — | 105 | `0.2448` | — | 105 |

*(Note: paired bootstrap `marks_minus_role` is pre-registered on Task A `home_pair_acc`; Task B lists both `role_loo` and `role_plus_marks_loo` with their `2,000`-draw CIs.)*

## Zero-Shot `MV-76` Student Transfer on Unseen `MV-78` (`9` Docs)

### Primary Inference Surface: `MV-78` `all_student_eligible` (`9` docs, `134` secs, `493` paras, `1,841` sents)

| Block / Metric | `mv76_hard` | `mv76_hard` 95% CI | `mv76_soft` | `mv76_soft` 95% CI | `n` |
| --- | ---: | --- | ---: | --- | ---: |
| Homogeneity · `rate_same` | `0.4357` | `[0.3692, 0.5141]` | `0.4357` | `[0.3692, 0.5141]` | 3,443 |
| Homogeneity · `rate_cross` | `0.3701` | `[0.2763, 0.4324]` | `0.3701` | `[0.2763, 0.4324]` | 12,860 |
| Homogeneity · `Δ_same_para` | `+0.0656` | `[+0.0323, +0.1230]` | `+0.0656` | `[+0.0323, +0.1230]` | 3,443 |
| Homogeneity · `Δ_para_ll` (nats) | `-0.2102` | `[-0.2406, -0.1312]` | `-0.2102` | `[-0.2406, -0.1312]` | 1,841 |
| Task A `role_loo` · `home_pair_acc` | `0.5974` | `[0.5740, 0.6233]` | `0.6002` | `[0.5717, 0.6293]` | 6,689 |
| Task A `role_loo` · `home_top1_acc` | `0.3526` | `[0.3296, 0.3942]` | `0.3677` | `[0.3521, 0.4035]` | 1,841 |
| Task A `role_plus_marks_loo` · `home_pair_acc` | `0.5970` | `[0.5776, 0.6285]` | `0.5920` | `[0.5591, 0.6287]` | 6,689 |
| Task A `role_plus_marks_loo` · `home_top1_acc` | `0.3591` | `[0.3407, 0.3987]` | `0.3596` | `[0.3393, 0.3938]` | 1,841 |
| Task A · `chance_top1` | `0.2715` | — | `0.2715` | — | 1,841 |
| Task A · Paired `marks_minus_role` (`home_pair_acc`) | `-0.0004` | `[-0.0121, +0.0194]` | `-0.0082` | `[-0.0188, +0.0033]` | 6,689 |
| Task B `role_loo` · `intruder_auc` | `0.5577` | `[0.5159, 0.5912]` | `0.6220` | `[0.5516, 0.6695]` | 134 |
| Task B `role_loo` · `intruder_top1` | `0.3143` | `[0.2793, 0.3367]` | `0.3731` | `[0.3333, 0.4100]` | 134 |
| Task B `role_plus_marks_loo` · `intruder_auc` | `0.5662` | `[0.5275, 0.6049]` | `0.6025` | `[0.5617, 0.6512]` | 134 |
| Task B `role_plus_marks_loo` · `intruder_top1` | `0.3184` | `[0.2886, 0.3560]` | `0.3657` | `[0.3241, 0.4118]` | 134 |
| Task B · `chance_top1` | `0.2359` | — | `0.2359` | — | 134 |

- **Paired `soft_minus_hard` (`MV-78` `all_student_eligible`, `home_pair_acc`, `n = 6,689`, `9` docs):**
  - `role_loo`: `+0.0028` (`[-0.0191, +0.0217]`)
  - `role_plus_marks_loo` (primary verdict axis): `-0.0050` (`[-0.0227, +0.0101]`)

### Paired Diagnostic Subset: `MV-78` `teacher_eligible` (`9` docs, `105` secs, `358` paras, `1,187` sents)

| Block / Metric | `mv76_hard` | `mv76_hard` 95% CI | `mv76_soft` | `mv76_soft` 95% CI | `n` |
| --- | ---: | --- | ---: | --- | ---: |
| Homogeneity · `rate_same` | `0.4933` | `[0.3707, 0.6047]` | `0.4933` | `[0.3707, 0.6047]` | 1,778 |
| Homogeneity · `rate_cross` | `0.4449` | `[0.3124, 0.5220]` | `0.4449` | `[0.3124, 0.5220]` | 6,166 |
| Homogeneity · `Δ_same_para` | `+0.0484` | `[+0.0038, +0.1232]` | `+0.0484` | `[+0.0038, +0.1232]` | 1,778 |
| Homogeneity · `Δ_para_ll` (nats) | `-0.2533` | `[-0.2880, -0.1702]` | `-0.2533` | `[-0.2880, -0.1702]` | 1,187 |
| Task A `role_loo` · `home_pair_acc` | `0.5637` | `[0.5440, 0.6008]` | `0.5467` | `[0.5230, 0.5896]` | 3,750 |
| Task A `role_loo` · `home_top1_acc` | `0.3867` | `[0.3692, 0.4142]` | `0.3766` | `[0.3500, 0.4274]` | 1,187 |
| Task A `role_plus_marks_loo` · `home_pair_acc` | `0.5417` | `[0.5227, 0.5852]` | `0.5365` | `[0.5023, 0.5688]` | 3,750 |
| Task A `role_plus_marks_loo` · `home_top1_acc` | `0.3672` | `[0.3513, 0.4053]` | `0.3614` | `[0.3136, 0.4084]` | 1,187 |
| Task A · `chance_top1` | `0.2981` | — | `0.2981` | — | 1,187 |
| Task A · Paired `marks_minus_role` (`home_pair_acc`) | `-0.0220` | `[-0.0369, +0.0033]` | `-0.0101` | `[-0.0459, +0.0098]` | 3,750 |
| Task B `role_loo` · `intruder_auc` | `0.5259` | `[0.4902, 0.5664]` | `0.5619` | `[0.5080, 0.6179]` | 105 |
| Task B `role_loo` · `intruder_top1` | `0.2808` | `[0.1944, 0.3630]` | `0.3048` | `[0.2375, 0.3704]` | 105 |
| Task B `role_plus_marks_loo` · `intruder_auc` | `0.5370` | `[0.5047, 0.5820]` | `0.5883` | `[0.5661, 0.6390]` | 105 |
| Task B `role_plus_marks_loo` · `intruder_top1` | `0.3130` | `[0.2409, 0.3893]` | `0.3048` | `[0.2464, 0.3733]` | 105 |
| Task B · `chance_top1` | `0.2504` | — | `0.2504` | — | 105 |

- **Paired `soft_minus_hard` (`MV-78` `teacher_eligible`, `home_pair_acc`, `n = 3,750`, `9` docs):**
  - `role_loo`: `-0.0171` (`[-0.0395, +0.0100]`)
  - `role_plus_marks_loo`: `-0.0052` (`[-0.0535, +0.0195]`)

*(Note: homogeneity metrics use discrete argmax roles on both `mv76_hard` and `mv76_soft`, so homogeneity rows are identical across hard/soft as designed.)*

## Secondary Diagnostic: `MV-76` OOF Student on `MV-75` (`24` Docs)

### `MV-75` OOF `all_student_eligible` (`24` docs, `125` secs, `755` paras, `3,115` sents)

| Block / Metric | `mv76_hard` | `mv76_hard` 95% CI | `mv76_soft` | `mv76_soft` 95% CI | `n` |
| --- | ---: | --- | ---: | --- | ---: |
| Homogeneity · `rate_same` | `0.3722` | `[0.3363, 0.4169]` | `0.3722` | `[0.3363, 0.4169]` | 6,940 |
| Homogeneity · `rate_cross` | `0.2559` | `[0.2237, 0.3015]` | `0.2559` | `[0.2237, 0.3015]` | 67,216 |
| Homogeneity · `Δ_same_para` | `+0.1163` | `[+0.0889, +0.1494]` | `+0.1163` | `[+0.0889, +0.1494]` | 6,940 |
| Homogeneity · `Δ_para_ll` (nats) | `-0.1586` | `[-0.2003, -0.1177]` | `-0.1586` | `[-0.2003, -0.1177]` | 3,115 |
| Task A `role_loo` · `home_pair_acc` | `0.6099` | `[0.5963, 0.6237]` | `0.6416` | `[0.6236, 0.6582]` | 30,384 |
| Task A `role_loo` · `home_top1_acc` | `0.2307` | `[0.1742, 0.2974]` | `0.2385` | `[0.1856, 0.2985]` | 3,115 |
| Task A `role_plus_marks_loo` · `home_pair_acc` | `0.6109` | `[0.5957, 0.6243]` | `0.6352` | `[0.6154, 0.6520]` | 30,384 |
| Task A `role_plus_marks_loo` · `home_top1_acc` | `0.2325` | `[0.1770, 0.2965]` | `0.2517` | `[0.1998, 0.3083]` | 3,115 |
| Task A · `chance_top1` | `0.1627` | — | `0.1627` | — | 3,115 |
| Task A · Paired `marks_minus_role` (`home_pair_acc`) | `+0.0011` | `[-0.0067, +0.0085]` | `-0.0064` | `[-0.0137, +0.0026]` | 30,384 |
| Task B `role_loo` · `intruder_auc` | `0.5884` | `[0.5483, 0.6286]` | `0.6214` | `[0.5566, 0.6879]` | 125 |
| Task B `role_loo` · `intruder_top1` | `0.3087` | `[0.2735, 0.3401]` | `0.3360` | `[0.2427, 0.4412]` | 125 |
| Task B `role_plus_marks_loo` · `intruder_auc` | `0.5818` | `[0.5252, 0.6377]` | `0.6168` | `[0.5467, 0.6814]` | 125 |
| Task B `role_plus_marks_loo` · `intruder_top1` | `0.2709` | `[0.2054, 0.3335]` | `0.3120` | `[0.2212, 0.3985]` | 125 |
| Task B · `chance_top1` | `0.2254` | — | `0.2254` | — | 125 |

- **Paired `soft_minus_hard` (`MV-75` OOF `all_student_eligible`, `home_pair_acc`, `n = 30,384`, `24` docs):**
  - `role_loo`: `+0.0317` (`[+0.0212, +0.0394]`)
  - `role_plus_marks_loo`: `+0.0243` (`[+0.0121, +0.0336]`)

### `MV-75` OOF `teacher_eligible` (`24` docs, `105` secs, `538` paras, `1,896` sents)

| Block / Metric | `mv76_hard` | `mv76_hard` 95% CI | `mv76_soft` | `mv76_soft` 95% CI | `n` |
| --- | ---: | --- | ---: | --- | ---: |
| Homogeneity · `rate_same` | `0.4209` | `[0.3709, 0.4802]` | `0.4209` | `[0.3709, 0.4802]` | 3,298 |
| Homogeneity · `rate_cross` | `0.2835` | `[0.2407, 0.3370]` | `0.2835` | `[0.2407, 0.3370]` | 25,306 |
| Homogeneity · `Δ_same_para` | `+0.1374` | `[+0.1012, +0.1820]` | `+0.1374` | `[+0.1012, +0.1820]` | 3,298 |
| Homogeneity · `Δ_para_ll` (nats) | `-0.1795` | `[-0.2241, -0.1250]` | `-0.1795` | `[-0.2241, -0.1250]` | 1,896 |
| Task A `role_loo` · `home_pair_acc` | `0.6228` | `[0.6045, 0.6424]` | `0.6394` | `[0.6067, 0.6718]` | 14,014 |
| Task A `role_loo` · `home_top1_acc` | `0.2698` | `[0.2112, 0.3416]` | `0.2700` | `[0.2225, 0.3268]` | 1,896 |
| Task A `role_plus_marks_loo` · `home_pair_acc` | `0.6185` | `[0.5969, 0.6406]` | `0.6290` | `[0.5964, 0.6625]` | 14,014 |
| Task A `role_plus_marks_loo` · `home_top1_acc` | `0.2671` | `[0.2071, 0.3380]` | `0.2690` | `[0.2194, 0.3249]` | 1,896 |
| Task A · `chance_top1` | `0.1938` | — | `0.1938` | — | 1,896 |
| Task A · Paired `marks_minus_role` (`home_pair_acc`) | `-0.0043` | `[-0.0137, +0.0028]` | `-0.0103` | `[-0.0173, -0.0036]` | 14,014 |
| Task B `role_loo` · `intruder_auc` | `0.5692` | `[0.5236, 0.6235]` | `0.5923` | `[0.5308, 0.6632]` | 105 |
| Task B `role_loo` · `intruder_top1` | `0.3240` | `[0.2602, 0.3964]` | `0.3619` | `[0.2696, 0.4539]` | 105 |
| Task B `role_plus_marks_loo` · `intruder_auc` | `0.5842` | `[0.5163, 0.6443]` | `0.5904` | `[0.5122, 0.6693]` | 105 |
| Task B `role_plus_marks_loo` · `intruder_top1` | `0.3143` | `[0.2102, 0.4122]` | `0.3333` | `[0.2451, 0.4299]` | 105 |
| Task B · `chance_top1` | `0.2560` | — | `0.2560` | — | 105 |

- **Paired `soft_minus_hard` (`MV-75` OOF `teacher_eligible`, `home_pair_acc`, `n = 14,014`, `24` docs):**
  - `role_loo`: `+0.0165` (`[-0.0017, +0.0344]`)
  - `role_plus_marks_loo`: `+0.0105` (`[-0.0033, +0.0247]`)

## Compute Leases & Runtime (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Wall Time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 `verify-freeze` | `48a7491e97` | `cpu:2` | 2 | `< 3 s` | 0 | `ok = true`, strictly `1` file (`freeze.json`), all `17` upstream + code + prereg hashes verified |
| Step 2 `run` | `e474a8e825` | `cpu:2` | 2 | `6.967 s` | 0 | `results.json` written, `freeze.json` byte-identical, verdicts recorded (`paragraph_move_cohesion_holds`, `marks_hurt_placement`, `student_transfers_placement`) |

- **Thread caps enforced (D-081):** `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Cloud / GPU / LLM spend:** `$0.00` USD, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded.

## SHA-256 Manifest

- **Private output directory (`/work/embed-write/output/moves/mv85-r313/`):**
  - `freeze.json` (Step 1, verified byte-identical before & after Step 2): `d0bd3e5ab8c4f0e18b6432b008fc947e039e9575698d1d304bde9d5cfb945ef3`
  - `results.json` (Step 2): `ac78a7b66ea190b879c8555a1cb85bb288cfbdd1cae586d63835c3d2ce29726e`
- **Tracked Step 1 preregistration & code (verified unmodified):**
  - `experiments/preregistration/d112_placement_discovery.json`: `b2ff4c12af69df5881075ad96f0c067be2f24f3fd43fe75ac36e8aa9707261c5`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`

## Caveats, Granularity & Residuals

- **9-document external bootstrap granularity:** Whole-document cluster bootstrap on `MV-78`/`MV-82` resamples only `9` documents (coarser CI granularity than the `24`-document `MV-75` bank); external CIs should be interpreted accordingly.
- **Finite-sample LOO size asymmetry:** Task A `home_pair_acc` compares `p_home \ {s}` (size `n_home - 1`) against foreign paragraphs (size `n_other`) under Laplace `alpha = 1.0`; size-matched `Δ_same_para`, `Δ_para_ll`, and Task B `intruder_auc` (identical LOO size `|P'| - 1` for every sentence in `P'`) are reported alongside it above.
- **Provisional / LLM-built (D-110):** All role and mark labels are LLM-built (`MV-75` / `MV-78` 3-run consensus) or zero-shot distilled (`MV-76`). This result is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.
- **Unwired by design:** `experiments/d112_placement_discovery.py` remains CLI-only and unwired in product code until `G-05` passes.
- **Pending D-023 audit:** Step 2 results require independent clean-room D-023 review before reconciling MV-85 in `docs/todo-09-corpus.md`.
