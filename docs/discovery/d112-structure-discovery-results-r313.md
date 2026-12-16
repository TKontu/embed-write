# MV-83 · D-112 v3 Stage-1 Move Structure & Sequence Discovery (G-05 precursor): Step 2 Results

> **Disclaimer (D-110, D-112, D-034, D-039):** This is a strictly **LLM-built / provisional** Stage-1 move structure & sequence discovery (`G-05` precursor) on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation, `0.7191`-κ external role generalization; PR #1529). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 2 ran strictly pure CPU (`$0.00` USD cloud spend, `0` GPU fits, `0` LLM requests) against the D-034-approved Step 1 freeze (`PR #1531`, merge `2f51215f649a60ba2ef0992266230cdeefe8f331`).

- **Row & lane:** MV-83 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A456` (2026-12-16).
- **Predecessor freeze:** `docs/discovery/d112-structure-discovery-r313.md` (`PR #1531`, merge `2f51215f649a60ba2ef0992266230cdeefe8f331`, strong-model D-034 review `ready-with-nits`, `0` blocking, `0` material). Zero Step 1 code, test, preregistration, or freeze files were modified; `/work/embed-write/output/moves/mv83-r313/freeze.json` remained byte-identical before and after Step 2.
- **Settings (pinned in Step 1):** `laplace_alpha = 1.0`, natural log in nats, `K = 9` roles, `bootstrap_draws = 2,000` (whole-document cluster bootstrap, linear quantiles `[0.025, 0.975]`), seeds `cv_bootstrap = 83100`, `ext_bootstrap = 83200`, `swap = 83300`, `swap_teacher_boot = 83301`, `swap_student = 83302`, `swap_student_boot = 83303`.
- **Private outputs (`/work/embed-write/output/moves/mv83-r313/`):** `freeze.json` (unchanged) and `results.json` (`ecb4b5ca1b0e60ba149e5e1c8a4151eef654ee6ce71b3379f3c195dfed8f60bb`).

## Pre-Registered Exhaustive Verdicts (`evaluate_verdicts`)

| Verdict Axis | Outcome | Pre-Registered Rule & Exact Threshold Checks |
| --- | --- | --- |
| `structure_verdict` | **`stickiness_or_position_only`** | **`order_beyond_stickiness_holds` NOT met:** `cv_delta_nonself_ci_lo = -0.049342` (`<= 0.01`, fail), `cv_delta_pos_ci_lo = -0.007188` (`<= 0.01`, fail), `ext_delta_nonself = +0.052382` (`> 0.0`, pass), `ext_delta_pos = -0.011102` (`<= 0.0`, fail), `ext_delta_nonself_ci_lo = +0.025794 > 0.0` (pass; `ext_delta_pos_ci_lo = -0.050743 <= 0.0`). **`stickiness_or_position_only` MET:** `cv_delta_bigram_ci_lo = +0.303055 > 0.01` (pass; `cv_delta_pos_ci_lo = -0.007188 <= 0.01`). |
| `student_structure_transfer` | **`student_preserves_structure`** | **All 3 thresholds MET:** `transition_pearson_r = 0.971057 >= 0.70` (pass; Spearman `ρ = 0.930769`, `25` qualifying cells at `min_teacher_cell_count = 10`), `position_pearson_r = 0.989776 >= 0.80` (pass; Spearman `ρ = 0.943511`, `27` cells), `student_ext_delta_bigram_ci_lo = +0.097274 > 0.0` (pass; point `+0.173032`, CI `[+0.097274, +0.259712]`). |

**Headline scientific takeaway (provisional, LLM-built):**
1. **Local run-length stickiness dominates held-out sequence predictability:** adjacent agreed-role sentences repeat the same role `55.22%` of the time on `MV-75` CV (vs. `19.40%` unigram expected; `2.85x`) and `57.73%` on `MV-78` external (vs. `23.11%` unigram expected; `2.50x`), producing large positive `Δ_bigram` (`+0.3786` nats CV, `+0.4534` nats external).
2. **Non-self transition structure (`Δ_nonself`) is split across paragraph boundaries and datasets:** on `MV-75` CV (`24` docs), overall `Δ_nonself = -0.0070` (`[-0.0493, +0.0375]`), with positive point estimate `within_paragraph` (`+0.0315`, `[-0.0162, +0.0832]`) offset by negative `cross_paragraph` (`-0.0770`, `[-0.1312, -0.0186]`). On `MV-78` external (`9` docs), overall `Δ_nonself = +0.0524` (`[+0.0258, +0.0831]`), driven by `within_paragraph` (`+0.0783`, `[+0.0504, +0.1123]`) while `cross_paragraph` is near zero (`+0.0051`, `[-0.0425, +0.0766]`).
3. **Held-out positional gain (`Δ_pos`) is weak/mixed in nats, despite consistent qualitative gradients:** `MV-75` CV `Δ_pos = +0.0146` (`[-0.0072, +0.0363]`; secondary `Δ_pos_para = +0.0238`, `[+0.0055, +0.0435]`), whereas `MV-78` external `Δ_pos = -0.0111` (`[-0.0507, +0.0156]`).
4. **Zero-shot `MV-76` (`ModernBERT-large`) strongly preserves empirical role transition and positional structure on unseen `MV-78` sections:** transition log-lift `r = 0.9711` (`ρ = 0.9308`), `9×3` positional `r = 0.9898` (`ρ = 0.9435`), and held-out `Δ_bigram = +0.1730` nats (`[+0.0973, +0.2597]`).

## Teacher Sequence & Positional Discovery (`MV-75` 5-Fold CV vs. `MV-78` External Zero-Shot)

All models are fitted strictly on `MV-75` teacher folds `!= k` (`laplace_alpha = 1.0`, `0` document fold leakage). Bootstrap CIs use `2,000` whole-document cluster draws (`2,000 / 2,000` valid draws on every metric).

### Valid Agreed-Role Counts

| Split | Docs | Valid Sents | Valid Pos Sents | Valid Adj Pairs | Self Pairs | Non-Self Pairs | Non-Self Within-Para | Non-Self Cross-Para |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` CV (`5` folds) | 24 | 2,408 | 2,408 | 1,677 | 926 | 751 | 485 | 266 |
| `MV-78` external (`fold != k`) | 9 | 1,694 | 1,694 | 1,216 | 702 | 514 | 332 | 182 |

### Held-Out Log-Likelihood Gains (nats) & Self-Transition Rates

| Metric | `MV-75` CV (`24` docs) | `MV-75` 95% CI | `MV-75` `n` | `MV-78` External (`9` docs) | `MV-78` 95% CI | `MV-78` `n` |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| `Δ_bigram` (overall) | `+0.3786` | `[+0.3031, +0.4670]` | 1,677 | `+0.4534` | `[+0.3481, +0.6624]` | 1,216 |
| `Δ_bigram` (`within_paragraph`) | `+0.4843` | `[+0.4124, +0.5758]` | 1,243 | `+0.4709` | `[+0.4111, +0.6171]` | 844 |
| `Δ_bigram` (`cross_paragraph`) | `+0.0756` | `[-0.0864, +0.2172]` | 434 | `+0.4136` | `[+0.1273, +0.7313]` | 372 |
| `Δ_nonself` (overall) | `-0.0070` | `[-0.0493, +0.0375]` | 751 | `+0.0524` | `[+0.0258, +0.0831]` | 514 |
| `Δ_nonself` (`within_paragraph`) | `+0.0315` | `[-0.0162, +0.0832]` | 485 | `+0.0783` | `[+0.0504, +0.1123]` | 332 |
| `Δ_nonself` (`cross_paragraph`) | `-0.0770` | `[-0.1312, -0.0186]` | 266 | `+0.0051` | `[-0.0425, +0.0766]` | 182 |
| `Δ_pos` (within-section third) | `+0.0146` | `[-0.0072, +0.0363]` | 2,408 | `-0.0111` | `[-0.0507, +0.0156]` | 1,694 |
| `Δ_pos_para` (`(third, is_para_start)`) | `+0.0238` | `[+0.0055, +0.0435]` | 2,408 | `-0.0095` | `[-0.0504, +0.0159]` | 1,694 |
| Self-transition rate | `0.5522` | `[0.4940, 0.6033]` | 1,677 | `0.5773` | `[0.5333, 0.6122]` | 1,216 |
| Unigram expected self-transition | `0.1940` | — | 1,677 | `0.2311` | — | 1,216 |

## Empirical Non-Self Role Transitions & `9×3` Positional Profiles

Aggregate role-level Laplace-smoothed (`α = 1.0`) statistics computed via `experiments.d112_structure_discovery._empirical_structure_matrices` (role names, counts, log-lifts, and probabilities only).

### Top Positive & Negative Non-Self Role Transitions (`count >= 5`, `log(P_bi(b|a) / P_uni(b))`)

| Split | Top Positive Non-Self Transitions (`log_lift`, `n`) | Top Negative Non-Self Transitions (`log_lift`, `n`) |
| --- | --- | --- |
| `MV-75` teacher | `state_limitation_or_caveat -> propose_or_recommend` (`+0.7720`, `10`); `compare_or_contrast -> explain_mechanism_or_cause` (`+0.4507`, `14`); `propose_or_recommend -> state_limitation_or_caveat` (`+0.3005`, `5`); `explain_mechanism_or_cause -> propose_or_recommend` (`+0.2326`, `15`); `describe_method_or_procedure -> compare_or_contrast` (`+0.1315`, `7`); `explain_mechanism_or_cause -> define_or_classify` (`+0.1263`, `12`) | `report_finding_or_observation -> provide_background_or_context` (`-1.0563`, `43`); `report_finding_or_observation -> define_or_classify` (`-0.9390`, `11`); `describe_method_or_procedure -> explain_mechanism_or_cause` (`-0.9184`, `9`); `provide_background_or_context -> state_limitation_or_caveat` (`-0.9150`, `6`); `report_finding_or_observation -> propose_or_recommend` (`-0.8861`, `13`); `provide_background_or_context -> report_finding_or_observation` (`-0.8691`, `49`) |
| `MV-78` teacher | `compare_or_contrast -> explain_mechanism_or_cause` (`+0.6632`, `6`); `explain_mechanism_or_cause -> compare_or_contrast` (`+0.5551`, `5`); `explain_mechanism_or_cause -> state_limitation_or_caveat` (`+0.4347`, `16`); `provide_background_or_context -> define_or_classify` (`+0.3472`, `6`); `define_or_classify -> provide_background_or_context` (`+0.2156`, `7`); `report_finding_or_observation -> explain_mechanism_or_cause` (`+0.0295`, `50`) | `propose_or_recommend -> report_finding_or_observation` (`-1.4975`, `12`); `report_finding_or_observation -> propose_or_recommend` (`-1.4412`, `11`); `report_finding_or_observation -> provide_background_or_context` (`-1.4122`, `20`); `provide_background_or_context -> explain_mechanism_or_cause` (`-0.9677`, `7`); `propose_or_recommend -> explain_mechanism_or_cause` (`-0.8359`, `5`); `report_finding_or_observation -> describe_method_or_procedure` (`-0.7793`, `12`) |
| `MV-78` `MV-76` student | `explain_mechanism_or_cause -> compare_or_contrast` (`+0.9336`, `9`); `provide_background_or_context -> define_or_classify` (`+0.7539`, `12`); `state_limitation_or_caveat -> propose_or_recommend` (`+0.4432`, `17`); `explain_mechanism_or_cause -> state_limitation_or_caveat` (`+0.3982`, `25`); `propose_or_recommend -> other` (`+0.3690`, `5`); `compare_or_contrast -> explain_mechanism_or_cause` (`+0.3519`, `6`) | `propose_or_recommend -> report_finding_or_observation` (`-1.0697`, `27`); `report_finding_or_observation -> define_or_classify` (`-0.9277`, `5`); `report_finding_or_observation -> propose_or_recommend` (`-0.9125`, `32`); `state_limitation_or_caveat -> provide_background_or_context` (`-0.8471`, `10`); `define_or_classify -> report_finding_or_observation` (`-0.7849`, `8`); `report_finding_or_observation -> provide_background_or_context` (`-0.6849`, `91`) |

### `9×3` Within-Section Positional Profiles `P(role | third)`

| Role | `MV-75` Open | `MV-75` Mid | `MV-75` Close | `MV-78` T Open | `MV-78` T Mid | `MV-78` T Close | `MV-78` S Open | `MV-78` S Mid | `MV-78` S Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 0.0259 | 0.0404 | 0.1029 | 0.0670 | 0.1033 | 0.1326 | 0.0510 | 0.0901 | 0.1054 |
| `state_limitation_or_caveat` | 0.0333 | 0.0441 | 0.0706 | 0.0905 | 0.0929 | 0.1050 | 0.0534 | 0.0593 | 0.0777 |
| `compare_or_contrast` | 0.0222 | 0.0613 | 0.0397 | 0.0352 | 0.0241 | 0.0331 | 0.0139 | 0.0222 | 0.0079 |
| `define_or_classify` | 0.0567 | 0.0539 | 0.0421 | 0.0218 | 0.0310 | 0.0184 | 0.0128 | 0.0259 | 0.0079 |
| `describe_method_or_procedure` | 0.0924 | 0.1091 | 0.0582 | 0.0771 | 0.0499 | 0.0405 | 0.0673 | 0.0383 | 0.0567 |
| `report_finding_or_observation` | 0.2869 | 0.3480 | 0.3594 | 0.3903 | 0.4441 | 0.3831 | 0.4443 | 0.4852 | 0.4058 |
| `explain_mechanism_or_cause` | 0.1367 | 0.1642 | 0.1326 | 0.0821 | 0.0981 | 0.1142 | 0.0986 | 0.1123 | 0.1621 |
| `provide_background_or_context` | 0.3091 | 0.1556 | 0.1574 | 0.2178 | 0.1377 | 0.1492 | 0.2390 | 0.1444 | 0.1476 |
| `other` | 0.0369 | 0.0233 | 0.0372 | 0.0184 | 0.0189 | 0.0239 | 0.0197 | 0.0222 | 0.0290 |

*(Columns: `T` = `MV-78` teacher agreed roles, `S` = `MV-78` `MV-76` zero-shot predicted roles.)*

## Planted-Swap Anomaly Check (`G-05` Precursor) on `MV-78`

Each eligible section (`>= 4` valid sentences, `>= 2` distinct roles) receives one random different-role sentence swap; accuracy is the fraction of sections where the unswapped sequence scores higher than the swapped sequence (`0.5` on ties) under strict fold-`!= k` `MV-75` teacher models (`2,000`-draw whole-document cluster bootstrap across `9` documents).

| Evaluation Arm | Eligible Sections | Combined Accuracy (95% CI) | Bigram-Only Accuracy (95% CI) | Position-Only Accuracy (95% CI) |
| --- | ---: | --- | --- | --- |
| Teacher agreed roles | 137 | `0.6971` (`[0.6639, 0.7320]`) | `0.7226` (`[0.6596, 0.7847]`) | `0.5255` (`[0.4798, 0.5688]`) |
| `MV-76` student (teacher-defined pairs) | 137 | `0.6131` (`[0.5507, 0.6628]`) | `0.6350` (`[0.5682, 0.6894]`) | `0.5292` (`[0.4734, 0.5922]`) |
| `MV-76` student (student-defined pairs) | 171 | `0.6520` (`[0.5684, 0.7199]`) | `0.6520` (`[0.5511, 0.7264]`) | `0.5497` (`[0.5000, 0.5745]`) |

Bigram local coherence provides essentially all planted-swap detection power (`0.7226` teacher, `0.6350`–`0.6520` student); position-only accuracy is near chance (`0.5255`–`0.5497`), consistent with near-zero/negative held-out `Δ_pos` on `MV-78`.

## Zero-Shot Student Structure Transfer (`MV-76` on `MV-78`, `2,404` Sentences)

### Empirical Structure Matrix Correlations (Teacher vs. `MV-76` Student on `MV-78`)

| Structure Matrix | Pearson `r` | Spearman `ρ` | Qualifying Cells / Threshold |
| --- | ---: | ---: | --- |
| Transition log-lift (`9×9`) | `0.9711` | `0.9308` | `25` cells (`min_teacher_cell_count = 10`, primary threshold met; fallback `>= 5` not needed) |
| Within-section positional (`9×3`) | `0.9898` | `0.9435` | `27` cells (all `9 × 3` cells) |

### Held-Out Student Sequence & Positional Metrics (`MV-78`, `9` Docs, `2,404` Sents, `2,220` Pairs)

| Metric | Scored by `MV-75` Teacher (`fold != k`, Primary) | Primary 95% CI | Scored by `MV-76` OOF Student (`fold != k`, Secondary Diagnostic) | Secondary 95% CI | `n` |
| --- | ---: | --- | ---: | --- | ---: |
| `Δ_bigram` (overall) | `+0.1730` | `[+0.0973, +0.2597]` | `+0.2103` | `[+0.1411, +0.3038]` | 2,220 |
| `Δ_bigram` (`within_paragraph`) | `+0.1993` | `[+0.1225, +0.2728]` | `+0.2136` | `[+0.1627, +0.2704]` | 1,490 |
| `Δ_bigram` (`cross_paragraph`) | `+0.1194` | `[-0.0173, +0.2699]` | `+0.2036` | `[+0.0533, +0.3550]` | 730 |
| `Δ_nonself` (overall) | `-0.0203` | `[-0.0406, -0.0031]` | `+0.0111` | `[+0.0015, +0.0255]` | 1,162 |
| `Δ_nonself` (`within_paragraph`) | `+0.0086` | `[-0.0128, +0.0297]` | `+0.0210` | `[+0.0115, +0.0339]` | 739 |
| `Δ_nonself` (`cross_paragraph`) | `-0.0709` | `[-0.0895, -0.0534]` | `-0.0061` | `[-0.0388, +0.0279]` | 423 |
| `Δ_pos` (within-section third) | `-0.0057` | `[-0.0312, +0.0084]` | `-0.0016` | `[-0.0198, +0.0111]` | 2,404 |
| `Δ_pos_para` (`(third, is_para_start)`) | `-0.0058` | `[-0.0320, +0.0119]` | `+0.0067` | `[-0.0115, +0.0188]` | 2,404 |
| Self-transition rate | `0.4766` | `[0.4273, 0.5130]` | `0.4766` | `[0.4273, 0.5130]` | 2,220 |
| Unigram expected self-transition | `0.2638` | — | `0.2638` | — | 2,220 |

*(Counts identical across both scoring models: `docs = 9`, `valid_sentences = 2,404`, `valid_pos_sentences = 2,404`, `valid_pairs = 2,220`, `valid_self_pairs = 1,058`, `valid_nonself_pairs = 1,162`, `valid_nonself_within_para = 739`, `valid_nonself_cross_para = 423`.)*

## Compute Leases & Runtime (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Wall Time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 `verify-freeze` | `914fce0732` | `cpu:2` | 2 | `1.527 s` | 0 | `ok = true`, strictly `1` file (`freeze.json`), all `17` upstream + code + prereg hashes verified |
| Step 2 `run` | `fb4967bdcb` | `cpu:2` | 2 | `2.365 s` | 0 | `results.json` written, `freeze.json` byte-identical, `structure_verdict = stickiness_or_position_only`, `student_structure_transfer = student_preserves_structure` |

- **Thread caps enforced (D-081):** `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Cloud / GPU / LLM spend:** `$0.00` USD, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded.

## SHA-256 Manifest

- **Private output directory (`/work/embed-write/output/moves/mv83-r313/`):**
  - `freeze.json` (Step 1, verified byte-identical before & after Step 2): `f0caa165e1091a4b3e6eda872d8055e9c183eb5a155a6872e858ae4f0a23da4a`
  - `results.json` (Step 2): `ecb4b5ca1b0e60ba149e5e1c8a4151eef654ee6ce71b3379f3c195dfed8f60bb`
- **Tracked Step 1 preregistration & code (verified unmodified):**
  - `experiments/preregistration/d112_structure_discovery.json`: `b220876fcf6952ed114fd965e0bff69782491a6b411a6f3627966c7810315de5`
  - `experiments/d112_structure_discovery.py`: `7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`

## Caveats, Granularity & Residuals

- **9-document external bootstrap granularity:** Whole-document cluster bootstrap on `MV-78`/`MV-82` resamples only `9` documents (coarser CI granularity than `24`-document `MV-75` CV); external CIs should be interpreted accordingly.
- **Provisional / LLM-built (D-110):** All role labels are LLM-built (`MV-75` / `MV-78` 3-run consensus) or zero-shot distilled (`MV-76`). This result is **NOT** a `G-05` pass, is **NOT** MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired by design:** `experiments/d112_structure_discovery.py` remains CLI-only and unwired in product code until `G-05` passes.
- **Pending D-023 audit:** Step 2 results require independent clean-room D-023 review before reconciling MV-83 in `docs/todo-09-corpus.md`.
