# MV-90 · D-112 5× MV-84 Full 10-Head G-04.2 / G-04.4 / LY-03 / LY-07 Operational Discovery: Step 2 Results

> **Disclaimer (D-110, D-111, D-112, D-115, D-034, D-039):** This is a strictly **LLM-built / provisional** D-112 `5×` `MV-84` full `10`-head `G-04.2` / `G-04.4` / `LY-03` / `LY-07` operational disagreement, calibration, selective-triage, and `K=1` vs `K=3` live-latency discovery on D-023-audited **MV-84** (`5×` `ModernBERT-large` `395M`, `6,037` zero-overlap sentences across `24` non-MV-33 discovery documents, `327` sections, `5` verbatim folds; PR #1549) and paired **MV-76** (`3×` `ModernBERT-large` `395M`, `3,633` sentences across `24` documents, `160` sections; PR #1517). It is **NOT** a `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 2 ran strictly pure CPU (`5m 2s` / `302 s` wall, `$0.00` USD cloud spend, `0` GPU fits, `0` LLM requests, `0` models loaded/unloaded) against the D-034-approved Step 1 freeze (`PR #1552`, merge `e36960ee0683fb06eee782877de23fcb0ba2c4bb`).

- **Row & lane:** MV-90 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A478` (2026-12-16).
- **Predecessor freeze:** `docs/discovery/d112-5x-g04-operational-discovery-r313.md` (`PR #1552`, merge `e36960ee0683fb06eee782877de23fcb0ba2c4bb`, strong-model D-034 review on `gemini-4-neon-high` `ready-with-nits` `issuecomment-7776213755`, `0` blocking, `0` material, `4` non-blocking nits). Zero Step 1 code, test, preregistration, doc, or freeze files were modified; `/work/embed-write/output/moves/mv90-r313/freeze.json` remained byte-identical before and after Step 2.
- **Pinned settings (Step 1):** `K = 9` role classes (`8` substantive + `other`), `9` binary marks (`7` passing marks = all marks except `boosted` and `scope_or_limitation`), `10`-bin `ECE`, natural log in nats, safeguarded 1D convex Newton-bisection OOF scalar temperature scaling on `u = log(T) ∈ [-3.0, 3.0]` (`|g(u^*)| <= 1e-12`, fit strictly on `fold != k`), nested-CV OOF mark threshold grid `0.050..0.900` step `0.025` (`35` points maximizing binary κ strictly on `fold != k`), OOF selective-triage cutoffs `tau_k(cov)` for `cov ∈ {0.50, 0.60, 0.70, 0.80, 0.90, 1.00}` + `g04_10pct_policy` (`<= 10%` training accepted error), `bootstrap_draws = 2,000` (whole-document cluster bootstrap over `24` docs, linear quantiles `[0.025, 0.975]`, seeds `full_boot = 90100`, `paired_3x_boot = 90200`, `k1_vs_k3_boot = 90300`; **`2,000 / 2,000` valid draws on every metric**).
- **Private outputs (`/work/embed-write/output/moves/mv90-r313/`):** `freeze.json` (`3f4a607dd5969b95b54ee18fc768481ccb83db243115ffc629c9360dfb051183`, byte-identical to Step 1) and `results.json` (`78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03`).
- **Runtime & compute leases (D-069, D-081):** `verify-freeze` under `gq` lease `499fc69383` (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, exit `0`, `ok = true`); Step 2 `run` under `gq` lease `24337a8cf7` (`cpu:2`, thread cap `2`, wall `5m 2s`, used `1.0` threads peak `1.0`, exit `0`, `$0.00` USD, `0` GPU fits, `0` LLM requests).

## Pre-Registered Exhaustive Verdicts (`evaluate_verdicts`)

| Verdict Axis | Outcome | Pre-Registered Rule & Exact Observed Threshold Checks |
| --- | --- | --- |
| `scaling_triage_verdict` | **`5x_improves_triage_over_3x`** | **Both thresholds MET (`MV-84 (5×) - MV-76 (3×)` on aligned `3,633`-sent `mv75_3x_subset` `role` `max_prob`):** `delta_g04_10pct_coverage_ci_lo = +0.027597 > 0.0` (pass; point `+0.059385`, CI `[+0.027597, +0.090245]`) AND `delta_aurc_ci_hi = -0.008525 < 0.0` (pass; point `-0.015374`, CI `[-0.022257, -0.008525]`). |
| `visibility_band_verdict` | **`all_passing_heads_within_g04_bounds`** | **Both thresholds MET (full `5×` `MV-84` `role` + `7` passing marks overall `1 - acc` at `0.50`):** `role_err = 0.214529 <= 0.30` (pass; `cautious` band, CI `[0.189334, 0.249374]`) AND all `7` passing marks `<= 0.10` (`show_provisional`; worst passing mark `evaluative` = `0.060012`). |
| `mark_calibration_verdict` | **`temp_scaling_hurts_passing_marks`** | **`temp_scaling_hurts_passing_marks` triggered (full `5×` `MV-84`, `7` passing marks OOF `delta_nll = scaled - raw`):** `0 / 7` passing marks have `delta_nll_ci_hi < 0.0` (need `>= 5` for improvement), while `1 / 7` passing mark (`comparative_or_contrastive`) has `delta_nll_ci_lo = +0.000033 > 0.0` (point `+0.000479`, CI `[+0.000033, +0.001077]`). |
| `single_seed_viability_verdict` | **`single_seed_tradeoff_uncertain`** | **Neither extreme met (`k1_mean - k3` on full `5×` `MV-84`):** `role` passes both viability lower bounds (`delta_role_kappa_ci_lo = -0.017339 >= -0.02`, point `-0.011520`; `delta_g04_10pct_coverage_ci_lo = -0.031915 >= -0.05`, point `-0.025110`), and neither `ensemble_required_for_quality` upper bound triggers (`ci_hi = -0.006358 >= -0.02`, `ci_hi = -0.019710 >= -0.05`); however `3 / 7` passing marks fall below `-0.02` on `delta_kappa_050_ci_lo`: `hedged` (`ci_lo = -0.026926`), `cites_source` (`ci_lo = -0.023641`), `comparative_or_contrastive` (`ci_lo = -0.027143`). |

**Headline scientific takeaway (provisional, LLM-built):**
1. **Scaling from `3×` (`MV-76`) to `5×` (`MV-84`) decisively improves operational `role` triage (`5x_improves_triage_over_3x`):** on the exact aligned `3,633`-sentence `mv75_3x_subset` (`2,408` agreed-role sents across `24` docs), `MV-84` increases `g04_10pct_policy` accepted coverage by **`+5.94` pp** (`0.5648 -> 0.6242`, paired `Δ = +0.0594` `[+0.0276, +0.0902]`), lowers `AURC` by `-0.0154` (`[-0.0223, -0.0085]`), lowers scaled `NLL` by `-0.0611` (`[-0.0811, -0.0406]`), and lifts `kappa@0.70` by `+0.0295` (`[+0.0116, +0.0469]`).
2. **All passing heads stay inside `G-04` / `LY-07` bounds (`all_passing_heads_within_g04_bounds`), while per-role and positive-class F1 errors pinpoint where triage is needed:** full `5×` `MV-84` `role` overall error is `0.2145` (`cautious`, `acc = 0.7855`, `κ = 0.7257`), and all `7` passing marks have `overall_err <= 0.0600` (`show_provisional`). At the per-role level, `5` roles (`propose_or_recommend`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`) stay `<= 0.30` on both recall and precision error, while `4` roles (`state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `other`) cross `0.30` (`hide_provisional`) on recall and/or precision error without selective triage. For marks, `pos_f1_err` and `balanced_err` clearly separate the `7` passing marks (`pos_f1_err = 0.0562–0.2173` at `0.50`) from non-passing `boosted` (`pos_f1_err = 0.5368`, `κ = 0.4589`) and `scope_or_limitation` (`pos_f1_err = 0.7831`, `κ = 0.2044`).
3. **OOF temperature scaling strongly calibrates multiclass `role` (`NLL` `0.6292 -> 0.5932`, `ECE` `0.0559 -> 0.0089`) but should NOT be applied blindly to the `7` passing binary marks (`temp_scaling_hurts_passing_marks`):** the `7` passing marks are already well-calibrated raw (`ECE <= 0.0149`, `T_k ∈ [1.0117, 1.2857]`), so OOF scalar temperature scaling produces near-zero NLL shifts on `6 / 7` passing marks (`|ΔNLL| <= 0.0022`) and a small but statistically significant NLL worsening on `comparative_or_contrastive` (`ΔNLL = +0.0005` `[+0.0000, +0.0011]`). Only the `2` non-passing marks (`boosted`, `scope_or_limitation`) gain significant NLL reduction from temperature scaling.
4. **Single-seed (`K=1`) vs 3-seed ensemble (`K=3`) trades modest quality for `3×` live latency (`single_seed_tradeoff_uncertain`):** `k1_mean` loses `-0.0115` `role κ` (`[-0.0173, -0.0064]`), `-0.0251` `g04_10pct_coverage` (`[-0.0319, -0.0197]`), and `+0.0280` scaled `NLL` (`[+0.0244, +0.0333]`), with `3` passing marks falling slightly below `-0.02` on `delta_kappa_050_ci_lo` despite point deltas within `[-0.0143, +0.0017]`.

## Block 1 (`G-04.2` / `LY-07`): Visibility Audit on Full `5×` `MV-84` (`24` Docs, `6,037` Eval Sents)

### Overall `role` Fast-vs-Slow Visibility Summary

| Head | `n_agreed` / `n_eval` | Overall Accuracy | Overall Error `1 - acc` (95% CI) | Overall Cohen's `κ` (95% CI) | Visibility Band | `n_valid_draws` |
| --- | ---: | ---: | --- | --- | --- | ---: |
| `role` (`9`-class) | `4,102 / 6,037` | `0.7855` | `0.2145` (`[0.1893, 0.2494]`) | `0.7257` (`[0.6896, 0.7526]`) | `cautious` | 2,000 |

### Per-Role Fast-vs-Slow Disagreement & Visibility Bands (`9` Classes, `4,102` Agreed-Role Sents)

*(Bands: `<= 0.10` = `show_provisional`, `(0.10, 0.30]` = `cautious`, `> 0.30` = `hide_provisional`. Every CI has `n_valid_draws = 2,000 / 2,000`.)*

| Role Class | `n_true` | `n_pred` | `tp` | `recall` | `1 - recall` (95% CI) | Recall Band | `precision` | `1 - precision` (95% CI) | Precision Band | `F1` |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | --- | ---: |
| `propose_or_recommend` | 303 | 280 | 244 | `0.8053` | `0.1947` (`[0.1116, 0.3750]`) | `cautious` | `0.8714` | `0.1286` (`[0.0654, 0.2385]`) | `cautious` | `0.8370` |
| `state_limitation_or_caveat` | 279 | 257 | 187 | `0.6703` | `0.3297` (`[0.2535, 0.3905]`) | `hide_provisional` | `0.7276` | `0.2724` (`[0.2055, 0.3777]`) | `cautious` | `0.6978` |
| `compare_or_contrast` | 147 | 91 | 75 | `0.5102` | `0.4898` (`[0.3768, 0.5904]`) | `hide_provisional` | `0.8242` | `0.1758` (`[0.1009, 0.2644]`) | `cautious` | `0.6303` |
| `define_or_classify` | 159 | 132 | 106 | `0.6667` | `0.3333` (`[0.2551, 0.4112]`) | `hide_provisional` | `0.8030` | `0.1970` (`[0.0932, 0.3392]`) | `cautious` | `0.7285` |
| `describe_method_or_procedure` | 302 | 283 | 218 | `0.7219` | `0.2781` (`[0.1905, 0.3537]`) | `cautious` | `0.7703` | `0.2297` (`[0.1579, 0.3048]`) | `cautious` | `0.7453` |
| `report_finding_or_observation` | 1,500 | 1,654 | 1,325 | `0.8833` | `0.1167` (`[0.0742, 0.1972]`) | `cautious` | `0.8011` | `0.1989` (`[0.1683, 0.2519]`) | `cautious` | `0.8402` |
| `explain_mechanism_or_cause` | 514 | 513 | 393 | `0.7646` | `0.2354` (`[0.1930, 0.2754]`) | `cautious` | `0.7661` | `0.2339` (`[0.1853, 0.2884]`) | `cautious` | `0.7653` |
| `provide_background_or_context` | 790 | 806 | 605 | `0.7658` | `0.2342` (`[0.1770, 0.2774]`) | `cautious` | `0.7506` | `0.2494` (`[0.1917, 0.3137]`) | `cautious` | `0.7581` |
| `other` | 108 | 86 | 69 | `0.6389` | `0.3611` (`[0.2373, 0.5226]`) | `hide_provisional` | `0.8023` | `0.1977` (`[0.0476, 0.3117]`) | `cautious` | `0.7113` |

### All `9` Binary Marks Visibility Audit at Default `0.50` and Nested-CV `t_oof` (`24` Docs, `2,000` Draws)

#### Default Threshold `0.50`

| Mark (`*` = non-passing) | `n_agreed` | `n_pos_true` | `n_pos_pred` | `1 - acc` (95% CI) | `1 - F1` (95% CI) | `balanced_err` (95% CI) | `κ` (95% CI) | `TPR` / `TNR` | `F1` | Band |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | --- |
| `hedged` | 5,749 | 439 | 389 | `0.0170` (`[0.0121, 0.0211]`) | `0.1184` (`[0.0825, 0.1479]`) | `0.0865` (`[0.0600, 0.1087]`) | `0.8725` (`[0.8416, 0.9106]`) | `0.8314` / `0.9955` | `0.8816` | `show_provisional` |
| `boosted`* | 5,925 | 53 | 42 | `0.0086` (`[0.0065, 0.0119]`) | `0.5368` (`[0.4433, 0.6863]`) | `0.2942` (`[0.2333, 0.3698]`) | `0.4589` (`[0.3095, 0.5521]`) | `0.4151` / `0.9966` | `0.4632` | `show_provisional` |
| `cites_source` | 5,465 | 495 | 361 | `0.0340` (`[0.0175, 0.0558]`) | `0.2173` (`[0.1319, 0.3116]`) | `0.1642` (`[0.0958, 0.2313]`) | `0.7647` (`[0.6630, 0.8564]`) | `0.6768` / `0.9948` | `0.7827` | `show_provisional` |
| `quantified` | 5,734 | 948 | 919 | `0.0183` (`[0.0133, 0.0263]`) | `0.0562` (`[0.0398, 0.0889]`) | `0.0393` (`[0.0267, 0.0625]`) | `0.9328` (`[0.8968, 0.9516]`) | `0.9293` / `0.9921` | `0.9438` | `show_provisional` |
| `evaluative` | 5,199 | 999 | 891 | `0.0600` (`[0.0492, 0.0717]`) | `0.1651` (`[0.1332, 0.1962]`) | `0.1172` (`[0.0932, 0.1354]`) | `0.7984` (`[0.7661, 0.8332]`) | `0.7898` / `0.9757` | `0.8349` | `show_provisional` |
| `comparative_or_contrastive` | 5,699 | 263 | 196 | `0.0163` (`[0.0126, 0.0212]`) | `0.2026` (`[0.1484, 0.2639]`) | `0.1533` (`[0.1086, 0.1956]`) | `0.7891` (`[0.7267, 0.8449]`) | `0.6958` / `0.9976` | `0.7974` | `show_provisional` |
| `scope_or_limitation`* | 5,692 | 191 | 58 | `0.0343` (`[0.0249, 0.0452]`) | `0.7831` (`[0.7041, 0.8560]`) | `0.4321` (`[0.4024, 0.4581]`) | `0.2044` (`[0.1295, 0.2860]`) | `0.1414` / `0.9944` | `0.2169` | `show_provisional` |
| `causal_or_explanatory` | 5,383 | 1,046 | 956 | `0.0502` (`[0.0434, 0.0594]`) | `0.1349` (`[0.1099, 0.1744]`) | `0.0964` (`[0.0787, 0.1221]`) | `0.8344` (`[0.7915, 0.8622]`) | `0.8279` / `0.9792` | `0.8651` | `show_provisional` |
| `signposting_or_metadiscourse` | 5,814 | 309 | 241 | `0.0200` (`[0.0130, 0.0308]`) | `0.2109` (`[0.1528, 0.2902]`) | `0.1510` (`[0.1146, 0.1999]`) | `0.7788` (`[0.6952, 0.8395]`) | `0.7023` / `0.9956` | `0.7891` | `show_provisional` |

#### Nested-CV OOF Threshold `t_oof` (`fold != k`, Grid `0.050..0.900` Step `0.025`)

| Mark (`*` = non-passing) | `n_pos_pred` | `1 - acc` (95% CI) | `1 - F1` (95% CI) | `balanced_err` (95% CI) | `κ` (95% CI) | `TPR` / `TNR` | `F1` | Band | Per-Fold `t_oof` (`0..4`) |
| --- | ---: | --- | --- | --- | --- | --- | ---: | --- | --- |
| `hedged` | 433 | `0.0164` (`[0.0135, 0.0189]`) | `0.1078` (`[0.0857, 0.1340]`) | `0.0611` (`[0.0440, 0.0809]`) | `0.8834` (`[0.8568, 0.9063]`) | `0.8861` / `0.9917` | `0.8922` | `show_provisional` | `[0.275, 0.300, 0.300, 0.300, 0.300]` |
| `boosted`* | 39 | `0.0084` (`[0.0063, 0.0117]`) | `0.5435` (`[0.4336, 0.7102]`) | `0.3034` (`[0.2375, 0.3848]`) | `0.4524` (`[0.2856, 0.5625]`) | `0.3962` / `0.9969` | `0.4565` | `show_provisional` | `[0.625, 0.425, 0.450, 0.425, 0.625]` |
| `cites_source` | 464 | `0.0335` (`[0.0203, 0.0507]`) | `0.1908` (`[0.1250, 0.2620]`) | `0.1157` (`[0.0556, 0.1747]`) | `0.7908` (`[0.7151, 0.8610]`) | `0.7838` / `0.9847` | `0.8092` | `show_provisional` | `[0.200, 0.275, 0.275, 0.275, 0.275]` |
| `quantified` | 959 | `0.0162` (`[0.0125, 0.0231]`) | `0.0488` (`[0.0346, 0.0777]`) | `0.0271` (`[0.0182, 0.0468]`) | `0.9415` (`[0.9097, 0.9572]`) | `0.9568` / `0.9891` | `0.9512` | `show_provisional` | `[0.350, 0.350, 0.350, 0.350, 0.350]` |
| `evaluative` | 1,011 | `0.0554` (`[0.0456, 0.0685]`) | `0.1433` (`[0.1159, 0.1782]`) | `0.0869` (`[0.0703, 0.1039]`) | `0.8224` (`[0.7846, 0.8527]`) | `0.8619` / `0.9643` | `0.8567` | `show_provisional` | `[0.350, 0.350, 0.350, 0.350, 0.350]` |
| `comparative_or_contrastive` | 245 | `0.0154` (`[0.0123, 0.0199]`) | `0.1732` (`[0.1324, 0.2276]`) | `0.1040` (`[0.0662, 0.1444]`) | `0.8187` (`[0.7633, 0.8605]`) | `0.7985` / `0.9936` | `0.8268` | `show_provisional` | `[0.275, 0.300, 0.275, 0.250, 0.300]` |
| `scope_or_limitation`* | 233 | `0.0520` (`[0.0373, 0.0704]`) | `0.6981` (`[0.6316, 0.7670]`) | `0.3478` (`[0.2957, 0.3976]`) | `0.2752` (`[0.2016, 0.3480]`) | `0.3351` / `0.9693` | `0.3019` | `show_provisional` | `[0.125, 0.125, 0.275, 0.125, 0.150]` |
| `causal_or_explanatory` | 1,023 | `0.0500` (`[0.0428, 0.0592]`) | `0.1300` (`[0.1051, 0.1695]`) | `0.0840` (`[0.0674, 0.1084]`) | `0.8391` (`[0.7959, 0.8671]`) | `0.8604` / `0.9716` | `0.8700` | `show_provisional` | `[0.375, 0.375, 0.350, 0.375, 0.400]` |
| `signposting_or_metadiscourse` | 282 | `0.0184` (`[0.0131, 0.0260]`) | `0.1810` (`[0.1428, 0.2243]`) | `0.1120` (`[0.0886, 0.1383]`) | `0.8093` (`[0.7640, 0.8498]`) | `0.7832` / `0.9927` | `0.8190` | `show_provisional` | `[0.325, 0.250, 0.250, 0.325, 0.350]` |

## Block 2 (`G-04.4` / `LY-03`): Full `10`-Head OOF Calibration, Selective Triage & Paired `5×` vs `3×`

### Full `5×` `MV-84` Multiclass `role` OOF Temperature Scaling (`4,102` Agreed Sents, `24` Docs)

| Fold | `0` | `1` | `2` | `3` | `4` |
| --- | --- | --- | --- | --- | --- |
| `T_k` | `1.357542` | `1.384984` | `1.404682` | `1.391955` | `1.387672` |
| `|g(u_k^*)|` | `2.18e-18` | `6.25e-14` | `2.04e-18` | `8.20e-17` | `2.24e-17` |

| Metric | `raw` (95% CI) | `oof_temp_scaled` (95% CI) | Paired `delta = scaled - raw` (95% CI) | `n_valid_draws` |
| --- | --- | --- | --- | ---: |
| `ECE` (10-bin) | `0.0559` (`[0.0444, 0.0737]`) | `0.0089` (`[0.0069, 0.0297]`) | `-0.0471` (`[-0.0587, -0.0200]`) | 2,000 |
| `NLL` (nats) | `0.6292` (`[0.5512, 0.7369]`) | `0.5932` (`[0.5237, 0.6877]`) | `-0.0360` (`[-0.0511, -0.0216]`) | 2,000 |
| `Brier` (multiclass) | `0.3121` (`[0.2780, 0.3605]`) | `0.3067` (`[0.2742, 0.3520]`) | `-0.0054` (`[-0.0092, -0.0015]`) | 2,000 |

### Full `5×` `MV-84` Multiclass `role` Error Detection & Risk-Coverage Summary (`max_prob`, `4,102` Agreed Sents)

| `error_auroc` (95% CI) | `error_pr_auc` (95% CI) | `AURC` (95% CI) | `AURC_oracle` (95% CI) | `E-AURC` (95% CI) | `n_valid_draws` |
| --- | --- | --- | --- | --- | ---: |
| `0.7998` (`[0.7686, 0.8220]`) | `0.4904` (`[0.4536, 0.5315]`) | `0.0786` (`[0.0611, 0.1076]`) | `0.0249` (`[0.0192, 0.0341]`) | `0.0538` (`[0.0415, 0.0742]`) | 2,000 |

#### Full `5×` `MV-84` `role` Selective-Triage Risk-Coverage Curve & `g04_10pct_policy` (`max_prob`)

| Target | `n_acc / n_tot` | `realized_coverage` (95% CI) | `escalation_rate` (95% CI) | `acc_accepted` (95% CI) | `err_accepted` (95% CI) | `kappa_accepted` (95% CI) | `delta_kappa_selective` (95% CI) | Per-Fold `tau_k` (`0..4`) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `cov = 0.50` | `2,063 / 4,102` | `0.5029` (`[0.4316, 0.5665]`) | `0.4971` (`[0.4335, 0.5684]`) | `0.9365` (`[0.9155, 0.9503]`) | `0.0635` (`[0.0497, 0.0845]`) | `0.9122` (`[0.8883, 0.9321]`) | `+0.1865` (`[+0.1607, +0.2182]`) | `[0.922051, 0.897188, 0.912281, 0.908999, 0.921198]` |
| `cov = 0.60` | `2,461 / 4,102` | `0.6000` (`[0.5302, 0.6564]`) | `0.4000` (`[0.3436, 0.4698]`) | `0.9147` (`[0.8919, 0.9296]`) | `0.0853` (`[0.0704, 0.1081]`) | `0.8847` (`[0.8594, 0.9060]`) | `+0.1591` (`[+0.1361, +0.1875]`) | `[0.860261, 0.830505, 0.851109, 0.839052, 0.861688]` |
| `cov = 0.70` | `2,864 / 4,102` | `0.6982` (`[0.6483, 0.7353]`) | `0.3018` (`[0.2647, 0.3517]`) | `0.8851` (`[0.8574, 0.9035]`) | `0.1149` (`[0.0965, 0.1426]`) | `0.8479` (`[0.8184, 0.8700]`) | `+0.1222` (`[+0.1097, +0.1372]`) | `[0.768129, 0.758326, 0.765247, 0.761415, 0.773129]` |
| `cov = 0.80` | `3,293 / 4,102` | `0.8028` (`[0.7694, 0.8271]`) | `0.1972` (`[0.1729, 0.2306]`) | `0.8573` (`[0.8284, 0.8780]`) | `0.1427` (`[0.1220, 0.1716]`) | `0.8133` (`[0.7811, 0.8401]`) | `+0.0877` (`[+0.0758, +0.1031]`) | `[0.673245, 0.662236, 0.672498, 0.667494, 0.683742]` |
| `cov = 0.90` | `3,692 / 4,102` | `0.9000` (`[0.8758, 0.9199]`) | `0.1000` (`[0.0801, 0.1242]`) | `0.8234` (`[0.7917, 0.8441]`) | `0.1766` (`[0.1559, 0.2083]`) | `0.7717` (`[0.7378, 0.7949]`) | `+0.0460` (`[+0.0374, +0.0547]`) | `[0.561292, 0.550288, 0.559561, 0.555498, 0.567643]` |
| `cov = 1.00` | `4,102 / 4,102` | `1.0000` (`[1.0000, 1.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.7855` (`[0.7506, 0.8107]`) | `0.2145` (`[0.1893, 0.2494]`) | `0.7257` (`[0.6896, 0.7526]`) | `+0.0000` (`[+0.0000, +0.0000]`) | `-inf` |
| `g04_10pct_policy` | `2,648 / 4,102` | `0.6455` (`[0.5891, 0.6880]`) | `0.3545` (`[0.3120, 0.4109]`) | `0.8999` (`[0.8730, 0.9176]`) | `0.1001` (`[0.0824, 0.1270]`) | `0.8657` (`[0.8351, 0.8885]`) | `+0.1400` (`[+0.1227, +0.1611]`) | `[0.790887, 0.812218, 0.825736, 0.819668, 0.806865]` |

### Full `5×` `MV-84` All `9` Binary Marks OOF Temperature Scaling (`24` Docs, `2,000` Draws)

#### Per-Fold Binary Temperatures `T_k` and Max Gradient Norm `max_k |g(u_k^*)|`

| Mark (`*` = non-passing) | `n_agreed` | Fold `0` `T_0` | Fold `1` `T_1` | Fold `2` `T_2` | Fold `3` `T_3` | Fold `4` `T_4` | `max |g|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hedged` | 5,749 | `1.112326` | `1.150530` | `1.153447` | `1.164278` | `1.047425` | `2.93e-13` |
| `boosted`* | 5,925 | `1.174128` | `1.198346` | `1.213451` | `1.219531` | `1.202630` | `8.27e-14` |
| `cites_source` | 5,465 | `1.236060` | `1.055515` | `1.211869` | `1.265809` | `1.180895` | `7.34e-14` |
| `quantified` | 5,734 | `1.061760` | `1.027188` | `1.064572` | `1.098269` | `1.038799` | `3.28e-14` |
| `evaluative` | 5,199 | `1.106604` | `1.108522` | `1.116315` | `1.118664` | `1.072181` | `6.18e-15` |
| `comparative_or_contrastive` | 5,699 | `1.031483` | `1.107150` | `1.116837` | `1.108001` | `1.011733` | `1.18e-14` |
| `scope_or_limitation`* | 5,692 | `1.534380` | `1.551226` | `1.403349` | `1.422180` | `1.477121` | `6.76e-16` |
| `causal_or_explanatory` | 5,383 | `1.086121` | `1.083442` | `1.096816` | `1.061058` | `1.020958` | `1.30e-14` |
| `signposting_or_metadiscourse` | 5,814 | `1.285657` | `1.175032` | `1.278735` | `1.261297` | `1.241419` | `4.51e-14` |

#### Binary Marks Raw vs Scaled `10`-Bin `ECE`, `NLL` (nats), and `Brier` + Paired Deltas (`scaled - raw`)

| Mark (`*` = non-passing) | `ECE` raw | `ECE` scaled | `ΔECE` (95% CI) | `NLL` raw | `NLL` scaled | `ΔNLL` (95% CI) | `Brier` raw | `Brier` scaled | `ΔBrier` (95% CI) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| `hedged` | `0.0065` | `0.0045` | `-0.0020` (`[-0.0027, +0.0020]`) | `0.0544` | `0.0543` | `-0.0000` (`[-0.0011, +0.0012]`) | `0.0135` | `0.0135` | `+0.0000` (`[-0.0001, +0.0002]`) |
| `boosted`* | `0.0049` | `0.0030` | `-0.0019` (`[-0.0029, +0.0004]`) | `0.0241` | `0.0232` | `-0.0009` (`[-0.0017, -0.0001]`) | `0.0062` | `0.0061` | `-0.0001` (`[-0.0002, -0.0000]`) |
| `cites_source` | `0.0149` | `0.0104` | `-0.0045` (`[-0.0053, +0.0082]`) | `0.0971` | `0.0973` | `+0.0001` (`[-0.0041, +0.0036]`) | `0.0261` | `0.0261` | `+0.0001` (`[-0.0003, +0.0004]`) |
| `quantified` | `0.0050` | `0.0045` | `-0.0006` (`[-0.0014, +0.0012]`) | `0.0532` | `0.0533` | `+0.0001` (`[-0.0004, +0.0008]`) | `0.0138` | `0.0139` | `+0.0000` (`[-0.0000, +0.0002]`) |
| `evaluative` | `0.0134` | `0.0088` | `-0.0046` (`[-0.0061, +0.0018]`) | `0.1444` | `0.1437` | `-0.0007` (`[-0.0017, +0.0005]`) | `0.0428` | `0.0427` | `-0.0001` (`[-0.0003, +0.0002]`) |
| `comparative_or_contrastive` | `0.0068` | `0.0055` | `-0.0012` (`[-0.0020, +0.0009]`) | `0.0460` | `0.0464` | `+0.0005` (`[+0.0000, +0.0011]`) | `0.0127` | `0.0127` | `-0.0000` (`[-0.0001, +0.0001]`) |
| `scope_or_limitation`* | `0.0188` | `0.0080` | `-0.0108` (`[-0.0167, +0.0040]`) | `0.1282` | `0.1146` | `-0.0136` (`[-0.0288, -0.0014]`) | `0.0288` | `0.0287` | `-0.0001` (`[-0.0011, +0.0007]`) |
| `causal_or_explanatory` | `0.0104` | `0.0083` | `-0.0021` (`[-0.0041, +0.0037]`) | `0.1238` | `0.1239` | `+0.0001` (`[-0.0007, +0.0012]`) | `0.0369` | `0.0368` | `-0.0001` (`[-0.0002, +0.0001]`) |
| `signposting_or_metadiscourse` | `0.0091` | `0.0047` | `-0.0043` (`[-0.0064, +0.0003]`) | `0.0580` | `0.0559` | `-0.0022` (`[-0.0046, +0.0005]`) | `0.0149` | `0.0147` | `-0.0002` (`[-0.0005, +0.0000]`) |

#### Binary Marks Error Detection (`error_auroc`, `error_pr_auc`), Risk-Coverage (`AURC`, `AURC_oracle`, `E-AURC`), and `g04_10pct_policy`

| Mark (`*` = non-passing) | `error_auroc` (95% CI) | `error_pr_auc` (95% CI) | `AURC` (95% CI) | `AURC_oracle` | `E-AURC` | `g04_10pct` `n_acc / n_tot` | `g04_10pct` Coverage (95% CI) | `g04_10pct` Error (95% CI) | `g04_10pct` `κ` (95% CI) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `hedged` | `0.9295` (`[0.8752, 0.9581]`) | `0.2873` (`[0.1624, 0.3884]`) | `0.0019` (`[0.0009, 0.0038]`) | `0.0001` | `0.0018` | `5,745 / 5,749` | `0.9993` (`[0.9982, 1.0000]`) | `0.0169` (`[0.0121, 0.0207]`) | `0.8728` (`[0.8417, 0.9110]`) |
| `boosted`* | `0.9768` (`[0.9651, 0.9873]`) | `0.5157` (`[0.4213, 0.6411]`) | `0.0003` (`[0.0002, 0.0004]`) | `0.0000` | `0.0002` | `5,924 / 5,925` | `0.9998` (`[0.9995, 1.0000]`) | `0.0084` (`[0.0064, 0.0117]`) | `0.4639` (`[0.3169, 0.5546]`) |
| `cites_source` | `0.9269` (`[0.9085, 0.9516]`) | `0.3535` (`[0.2752, 0.4226]`) | `0.0034` (`[0.0012, 0.0074]`) | `0.0006` | `0.0028` | `5,462 / 5,465` | `0.9995` (`[0.9984, 1.0000]`) | `0.0337` (`[0.0175, 0.0548]`) | `0.7662` (`[0.6658, 0.8564]`) |
| `quantified` | `0.9446` (`[0.9236, 0.9613]`) | `0.3672` (`[0.2646, 0.4652]`) | `0.0014` (`[0.0009, 0.0020]`) | `0.0002` | `0.0012` | `5,733 / 5,734` | `0.9998` (`[0.9995, 1.0000]`) | `0.0181` (`[0.0132, 0.0262]`) | `0.9334` (`[0.8968, 0.9525]`) |
| `evaluative` | `0.9210` (`[0.9056, 0.9347]`) | `0.4269` (`[0.3661, 0.4760]`) | `0.0071` (`[0.0050, 0.0098]`) | `0.0018` | `0.0052` | `5,198 / 5,199` | `0.9998` (`[0.9993, 1.0000]`) | `0.0600` (`[0.0492, 0.0717]`) | `0.7982` (`[0.7657, 0.8330]`) |
| `comparative_or_contrastive` | `0.9689` (`[0.9533, 0.9794]`) | `0.3261` (`[0.2415, 0.4543]`) | `0.0007` (`[0.0004, 0.0012]`) | `0.0001` | `0.0005` | `5,698 / 5,699` | `0.9998` (`[0.9993, 1.0000]`) | `0.0163` (`[0.0126, 0.0212]`) | `0.7891` (`[0.7267, 0.8449]`) |
| `scope_or_limitation`* | `0.8677` (`[0.8406, 0.9050]`) | `0.2859` (`[0.2314, 0.3751]`) | `0.0062` (`[0.0034, 0.0097]`) | `0.0006` | `0.0056` | `5,691 / 5,692` | `0.9998` (`[0.9995, 1.0000]`) | `0.0341` (`[0.0245, 0.0452]`) | `0.2053` (`[0.1295, 0.2886]`) |
| `causal_or_explanatory` | `0.9293` (`[0.9169, 0.9411]`) | `0.3638` (`[0.3230, 0.4127]`) | `0.0052` (`[0.0038, 0.0071]`) | `0.0013` | `0.0039` | `5,382 / 5,383` | `0.9998` (`[0.9995, 1.0000]`) | `0.0500` (`[0.0433, 0.0592]`) | `0.8349` (`[0.7919, 0.8624]`) |
| `signposting_or_metadiscourse` | `0.9522` (`[0.9375, 0.9679]`) | `0.4030` (`[0.3100, 0.4983]`) | `0.0013` (`[0.0007, 0.0023]`) | `0.0002` | `0.0011` | `5,813 / 5,814` | `0.9998` (`[0.9995, 1.0000]`) | `0.0198` (`[0.0128, 0.0307]`) | `0.7803` (`[0.6952, 0.8428]`) |

### Paired `MV-84 (5×) - MV-76 (3×)` on Aligned `3,633`-Sent `mv75_3x_subset` (`24` Docs, `2,000` Draws)

#### Multiclass `role` (`2,408` Agreed-Role Sents)

| Metric | `MV-84 (5×)` (95% CI) | `MV-76 (3×)` (95% CI) | Paired `Δ = 5× - 3×` (95% CI) | `n_valid_draws` |
| --- | --- | --- | --- | ---: |
| Overall `1 - acc` | `0.2280` (`[0.1998, 0.2622]`) | `0.2446` (`[0.2219, 0.2736]`) | `-0.0166` (`[-0.0279, -0.0037]`) | 2,000 |
| Overall Cohen's `κ` | `0.7137` (`[0.6738, 0.7463]`) | `0.6911` (`[0.6588, 0.7168]`) | `+0.0225` (`[+0.0062, +0.0378]`) | 2,000 |
| `ECE` (OOF scaled) | `0.0167` (`[0.0135, 0.0412]`) | `0.0170` (`[0.0145, 0.0429]`) | `-0.0003` (`[-0.0171, +0.0136]`) | 2,000 |
| `NLL` (OOF scaled) | `0.6419` (`[0.5730, 0.7241]`) | `0.7031` (`[0.6389, 0.7810]`) | `-0.0611` (`[-0.0811, -0.0406]`) | 2,000 |
| `error_auroc` | `0.7918` (`[0.7569, 0.8183]`) | `0.7769` (`[0.7367, 0.8111]`) | `+0.0149` (`[-0.0132, +0.0410]`) | 2,000 |
| `AURC` | `0.0884` (`[0.0687, 0.1162]`) | `0.1037` (`[0.0839, 0.1320]`) | `-0.0154` (`[-0.0223, -0.0085]`) | 2,000 |
| `g04_10pct_policy` Coverage | `0.6242` (`[0.5748, 0.6654]`) | `0.5648` (`[0.5224, 0.6059]`) | `+0.0594` (`[+0.0276, +0.0902]`) | 2,000 |
| `g04_10pct_policy` Error | `0.1071` (`[0.0840, 0.1332]`) | `0.1022` (`[0.0727, 0.1399]`) | `+0.0049` (`[-0.0147, +0.0229]`) | 2,000 |
| `kappa@0.70` | `0.8408` (`[0.8083, 0.8706]`) | `0.8113` (`[0.7701, 0.8447]`) | `+0.0295` (`[+0.0116, +0.0469]`) | 2,000 |
| `err@0.70` | `0.1235` (`[0.0996, 0.1509]`) | `0.1453` (`[0.1185, 0.1796]`) | `-0.0218` (`[-0.0357, -0.0072]`) | 2,000 |

#### All `9` Binary Marks Paired `MV-84 (5×) - MV-76 (3×)` on `mv75_3x_subset` (`24` Docs)

| Mark (`*` = non-passing) | `n_agreed` | `MV-84` `ECE_s` | `MV-76` `ECE_s` | `ΔECE_s` (95% CI) | `MV-84` `NLL_s` | `MV-76` `NLL_s` | `ΔNLL_s` (95% CI) | `Δerr_050` (95% CI) | `Δκ_050` (95% CI) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| `hedged` | 3,435 | `0.0052` | `0.0089` | `-0.0037` (`[-0.0069, -0.0005]`) | `0.0527` | `0.0793` | `-0.0266` (`[-0.0332, -0.0186]`) | `-0.0096` (`[-0.0124, -0.0060]`) | `+0.0805` (`[+0.0519, +0.1081]`) |
| `boosted`* | 3,567 | `0.0044` | `0.0019` | `+0.0025` (`[-0.0021, +0.0056]`) | `0.0262` | `0.0422` | `-0.0160` (`[-0.0307, -0.0039]`) | `+0.0006` (`[-0.0027, +0.0035]`) | `+0.4585` (`[+0.2807, +0.5679]`) |
| `cites_source` | 3,366 | `0.0078` | `0.0121` | `-0.0043` (`[-0.0107, -0.0002]`) | `0.0826` | `0.1103` | `-0.0277` (`[-0.0436, -0.0152]`) | `-0.0107` (`[-0.0157, -0.0062]`) | `+0.0967` (`[+0.0606, +0.1323]`) |
| `quantified` | 3,431 | `0.0050` | `0.0123` | `-0.0073` (`[-0.0107, +0.0009]`) | `0.0610` | `0.0799` | `-0.0189` (`[-0.0252, -0.0129]`) | `-0.0082` (`[-0.0131, -0.0034]`) | `+0.0354` (`[+0.0151, +0.0608]`) |
| `evaluative` | 3,137 | `0.0080` | `0.0114` | `-0.0033` (`[-0.0115, +0.0027]`) | `0.1317` | `0.1658` | `-0.0341` (`[-0.0473, -0.0230]`) | `-0.0166` (`[-0.0244, -0.0093]`) | `+0.0665` (`[+0.0377, +0.0957]`) |
| `comparative_or_contrastive` | 3,420 | `0.0047` | `0.0075` | `-0.0028` (`[-0.0049, +0.0017]`) | `0.0484` | `0.0598` | `-0.0113` (`[-0.0166, -0.0061]`) | `-0.0026` (`[-0.0055, +0.0000]`) | `+0.0429` (`[+0.0110, +0.0751]`) |
| `scope_or_limitation`* | 3,385 | `0.0131` | `0.0069` | `+0.0062` (`[-0.0131, +0.0143]`) | `0.1448` | `0.1410` | `+0.0038` (`[-0.0106, +0.0195]`) | `-0.0027` (`[-0.0063, +0.0011]`) | `-0.0035` (`[-0.0613, +0.0778]`) |
| `causal_or_explanatory` | 3,244 | `0.0108` | `0.0140` | `-0.0033` (`[-0.0106, +0.0021]`) | `0.1282` | `0.1503` | `-0.0221` (`[-0.0350, -0.0107]`) | `-0.0077` (`[-0.0124, -0.0029]`) | `+0.0325` (`[+0.0140, +0.0504]`) |
| `signposting_or_metadiscourse` | 3,472 | `0.0057` | `0.0085` | `-0.0028` (`[-0.0086, +0.0019]`) | `0.0630` | `0.0857` | `-0.0226` (`[-0.0412, -0.0106]`) | `-0.0049` (`[-0.0084, -0.0015]`) | `+0.0689` (`[+0.0255, +0.1241]`) |

## Block 3 (`LY-01`): `K=1` Single-Seed vs `K=3` Ensemble Live-Editor Trade-Off on Full `5×` `MV-84`

*(Each single seed `s ∈ {0, 1, 2}` uses its own strictly leakage-free `fold != k` OOF `T_k` and `tau_k`. `k1_mean` is the equal-weight 3-seed mean; paired bootstrap CIs use `2,000` whole-document cluster draws with seed `90300`, `2,000 / 2,000` valid draws on every metric.)*

### Multiclass `role`: Per-Seed (`s = 0, 1, 2`), `k1_mean`, and `K=3` Ensemble (`4,102` Agreed Sents)

| Metric | `seed_0` | `seed_1` | `seed_2` | `k1_mean` | `K=3` Ensemble | Paired `k1_mean - K=3` (95% CI) | Paired `seed_0 - K=3` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Overall `κ` | `0.7127` | `0.7173` | `0.7126` | `0.7142` | `0.7257` | `-0.0115` (`[-0.0173, -0.0064]`) | `-0.0130` (`[-0.0221, -0.0063]`) |
| `error_auroc` | `0.8047` | `0.7907` | `0.7962` | `0.7972` | `0.7998` | `-0.0026` (`[-0.0104, +0.0054]`) | `+0.0049` (`[-0.0091, +0.0183]`) |
| `NLL` (scaled) | `0.6211` | `0.6149` | `0.6275` | `0.6212` | `0.5932` | `+0.0280` (`[+0.0244, +0.0333]`) | `+0.0279` (`[+0.0169, +0.0396]`) |
| `ECE` (scaled) | `0.0157` | `0.0111` | `0.0166` | `0.0145` | `0.0089` | `+0.0056` (`[-0.0037, +0.0107]`) | `+0.0069` (`[-0.0055, +0.0126]`) |
| `AURC` | `0.0832` | `0.0848` | `0.0854` | `0.0845` | `0.0786` | `+0.0058` (`[+0.0049, +0.0074]`) | `+0.0045` (`[+0.0015, +0.0084]`) |
| `g04_10pct` Coverage | `0.6355` | `0.6226` | `0.6031` | `0.6204` | `0.6455` | `-0.0251` (`[-0.0319, -0.0197]`) | `-0.0100` (`[-0.0218, +0.0018]`) |
| `kappa@0.70` | `0.8400` | `0.8373` | `0.8351` | `0.8375` | `0.8479` | `-0.0104` (`[-0.0146, -0.0043]`) | `-0.0079` (`[-0.0178, +0.0043]`) |

### All `9` Binary Marks: `K=1` (`seed_0`, `seed_1`, `seed_2`, `k1_mean`) vs `K=3` Ensemble (`kappa_050` & `nll_scaled`)

#### Binary Marks `kappa_050` (Paired `k1_mean - K=3` and `seed_0 - K=3`)

| Mark (`*` = non-passing) | `K=3` `κ_050` | `k1_mean` `κ_050` | `seed_0` `κ_050` | Paired `k1_mean - K=3` (95% CI) | Paired `seed_0 - K=3` (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| `hedged` | `0.8725` | `0.8582` | `0.8647` | `-0.0143` (`[-0.0269, -0.0029]`) | `-0.0078` (`[-0.0273, +0.0104]`) |
| `boosted`* | `0.4589` | `0.4638` | `0.4602` | `+0.0050` (`[-0.0243, +0.0512]`) | `+0.0013` (`[-0.0818, +0.1087]`) |
| `cites_source` | `0.7647` | `0.7588` | `0.7680` | `-0.0059` (`[-0.0236, +0.0063]`) | `+0.0033` (`[-0.0308, +0.0231]`) |
| `quantified` | `0.9328` | `0.9271` | `0.9263` | `-0.0058` (`[-0.0133, -0.0022]`) | `-0.0065` (`[-0.0213, +0.0037]`) |
| `evaluative` | `0.7984` | `0.7893` | `0.7779` | `-0.0091` (`[-0.0189, -0.0009]`) | `-0.0205` (`[-0.0363, -0.0089]`) |
| `comparative_or_contrastive` | `0.7891` | `0.7808` | `0.7702` | `-0.0082` (`[-0.0271, +0.0119]`) | `-0.0189` (`[-0.0498, +0.0064]`) |
| `scope_or_limitation`* | `0.2044` | `0.2111` | `0.2249` | `+0.0067` (`[-0.0174, +0.0422]`) | `+0.0205` (`[-0.0135, +0.0698]`) |
| `causal_or_explanatory` | `0.8344` | `0.8263` | `0.8233` | `-0.0081` (`[-0.0171, -0.0002]`) | `-0.0111` (`[-0.0212, -0.0016]`) |
| `signposting_or_metadiscourse` | `0.7788` | `0.7805` | `0.7924` | `+0.0017` (`[-0.0124, +0.0195]`) | `+0.0136` (`[-0.0186, +0.0570]`) |

#### Binary Marks `nll_scaled` (Per-Seed `s = 0, 1, 2`, `k1_mean`, `K=3`, and Paired Deltas)

| Mark (`*` = non-passing) | `seed_0` | `seed_1` | `seed_2` | `k1_mean` | `K=3` | Paired `k1_mean - K=3` (95% CI) | Paired `seed_0 - K=3` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `hedged` | `0.0594` | `0.0559` | `0.0622` | `0.0592` | `0.0543` | `+0.0048` (`[+0.0034, +0.0063]`) | `+0.0050` (`[+0.0025, +0.0081]`) |
| `boosted`* | `0.0266` | `0.0252` | `0.0244` | `0.0254` | `0.0232` | `+0.0022` (`[+0.0014, +0.0033]`) | `+0.0034` (`[+0.0014, +0.0061]`) |
| `cites_source` | `0.1028` | `0.1054` | `0.0994` | `0.1025` | `0.0973` | `+0.0052` (`[+0.0041, +0.0067]`) | `+0.0055` (`[-0.0006, +0.0112]`) |
| `quantified` | `0.0591` | `0.0572` | `0.0605` | `0.0589` | `0.0533` | `+0.0056` (`[+0.0041, +0.0073]`) | `+0.0058` (`[+0.0021, +0.0101]`) |
| `evaluative` | `0.1543` | `0.1546` | `0.1514` | `0.1534` | `0.1437` | `+0.0098` (`[+0.0079, +0.0117]`) | `+0.0106` (`[+0.0059, +0.0168]`) |
| `comparative_or_contrastive` | `0.0515` | `0.0541` | `0.0485` | `0.0514` | `0.0464` | `+0.0050` (`[+0.0042, +0.0061]`) | `+0.0051` (`[+0.0033, +0.0070]`) |
| `scope_or_limitation`* | `0.1175` | `0.1236` | `0.1154` | `0.1188` | `0.1146` | `+0.0042` (`[+0.0031, +0.0055]`) | `+0.0029` (`[-0.0004, +0.0071]`) |
| `causal_or_explanatory` | `0.1367` | `0.1358` | `0.1380` | `0.1368` | `0.1239` | `+0.0129` (`[+0.0112, +0.0154]`) | `+0.0128` (`[+0.0088, +0.0178]`) |
| `signposting_or_metadiscourse` | `0.0615` | `0.0606` | `0.0597` | `0.0606` | `0.0559` | `+0.0047` (`[+0.0029, +0.0077]`) | `+0.0057` (`[+0.0024, +0.0092]`) |

## Compute Leases, Private SHA-256 Manifest & Integrity Checks (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Wall Time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `verify-freeze` | `499fc69383` | `cpu:2` | 2 | `< 2 s` | 0 | `ok = true`; `freeze_sha256` and `record_sha256` matched Step 1 verbatim; strictly `1` file before `run` |
| Step 2 `run` | `24337a8cf7` | `cpu:2` | 2 | `5m 2s` | 0 | `$0.00` USD, `0` GPU fits, `0` LLM requests, used `1.0` threads peak `1.0`; `results.json` written, `freeze.json` byte-identical |

### SHA-256 Manifest (`/work/embed-write/output/moves/mv90-r313/` & Tracked Step 1 Inputs)

- `/work/embed-write/output/moves/mv90-r313/freeze.json`: `3f4a607dd5969b95b54ee18fc768481ccb83db243115ffc629c9360dfb051183` (byte-identical to Step 1)
- `/work/embed-write/output/moves/mv90-r313/results.json`: `78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03`
- `experiments/preregistration/d112_5x_g04_operational_discovery.json`: `08ede54fe075c944ec9e17bdf10f4c55f232b0576b504e412e9126486261eb67` (unmodified)
- `experiments/d112_5x_g04_operational_discovery.py`: `9fdada8be60b27cc3c5ccff2a6a33b90e51a44f222d8d92e84f236b83fef6e96` (unmodified)

## Residuals & Scope Boundaries

- **Provisional / LLM-built (D-110, D-112, D-115):** All ground-truth labels in MV-84 and MV-76 are dual-LLM provisional labels, NOT expert or operator annotations. This note is **NOT** a `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.
- **Unwired by design:** `experiments/d112_5x_g04_operational_discovery.py` remains CLI-only and unwired in product code until `G-04` passes.
- **Zero Step 1 modifications & strict privacy:** Zero Step 1 code, test, preregistration, doc, or freeze files were modified; zero corpus text, zero document IDs, zero section IDs, and zero headings appear in this file.
- **Clean-room audit pending (D-023):** Executor does not self-merge; D-023 clean-room audit on this Step 2 PR is required before reconciliation.
