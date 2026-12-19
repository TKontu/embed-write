# MV-121 · D-112 `G-05` placement rescue with cross-paragraph discourse-NLI and FactCG relocation margins: Step 2 results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-089, D-102, D-110, D-112, D-115, D-118, D-120, I9):** this is an **LLM-built, provisional** D-112 discovery result. It was run fully offline and locally at **`$0.00` USD** cloud spend, with no fine-tuning and no new LLM call. It carries **no expert or operator judgment**. It is **not a `G-05` pass** and not MV-46's final operator-edited scheme. The module stays **unwired by design** in product code until `G-05` passes. The locked private `test_half` was **not touched**. It **decides nothing for MV-33, MV-43, MV-44 or MV-46**. The positives are planted (synthetic) misplacements, not expert-marked ones. All frozen Step 1 files (module, tests, preregistration record, runbook, `freeze.json`), every earlier `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md` and every earlier output directory are unchanged.

- **Row and lane:** `MV-121` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A569` (2026-12-18, Claude Code per D-120). It runs the Step 1 freeze merged by PR `#1631` (merge `6d9e3b80643b67996d4df02298c291a905091f2f`) after its strong-model D-034 re-audit (`ready-with-nits`, `issuecomment-7855486929`), at pinned base `6d9e3b80643b67996d4df02298c291a905091f2f`.
- **Result in one line:** all three accuracy axes read negative. Adding the zero-shot DeBERTa-NLI and FactCG relocation features did not close the `G-05` placement gap, did not improve on `MV-108` or `MV-111`, did not improve the LLM-free stage 1, and located the home paragraph for 37.7 % of the funnel positives against a bar of 80 %. The latency axis reads `under_250ms_per_candidate` by its pre-registered minimum rule; see the latency section for what that does and does not show.
- **Basis and population:** the exact `MV-91`..`MV-111` placement denominator of `5,208` items (`246` planted cross-paragraph positives and `4,962` unperturbed negatives, `24` non-MV-33 discovery documents, `5` verbatim `MV-84` document folds), and `MV-108`'s frozen `989`-candidate funnel inside it (`207` positives, `782` negatives, funnel recall target `0.85`). Labels are the planted perturbations of earlier rows (LLM-built pipeline, no expert label). Reference for every comparison: the pinned, D-023-audited outputs of `MV-102`, `MV-108` and `MV-111`.
- **Scoring:** `57,348` bidirectional sentence pairs for the `989` funnel candidates, each scored zero-shot by `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` and `yaxili96/FactCG-DeBERTa-v3-Large` (`local_files_only`, `max_length = 512`, batch `32`), aggregated to `23` saved features of which `17` enter the models.
- **Intervals:** 95 % intervals from a `2,000`-draw whole-document cluster bootstrap over the `24` documents (`BOOT_SEED = 121100`). `valid_draws = 2,000` on every metric and every paired difference, with one exception: `precision_at_1ff` of `nli_relocation_funnel_oof` has `1,998` valid draws.
- **Parity lock:** `ok = true`, `48` fields checked against the pinned `MV-102`, `MV-108` and `MV-111` results, `max_abs_diff = 0.0` (`atol = 1e-12`).
- **Private artifacts (gitignored):** `/work/embed-write/output/moves/mv121-r313/` holds `5` files: `freeze.json` and `4` Step 2 artifacts.

## Pre-registered verdicts (all 4 axes, verbatim from the frozen `evaluate` output)

| Verdict axis | Verdict (verbatim) | Governing observed values | Rule that fired |
| --- | --- | --- | --- |
| `mv121_placement_g05_rescue_verdict` | **`no_gain_over_mv108_and_mv111`** | No primary arm meets all three bar conditions: `two_layer_mv108_qwen2m_nli_oof` has `precision_at_r50 = 0.7834`, `recall_at_r50 = 0.5000`, `unperturbed_ff_per_doc_at_r50 = 1.4167` (`> 1.0`); `two_layer_mv111_combined_nli_oof` has `0.7821`, `0.4959` (`< 0.50`), `1.4167`. No primary arm has `ci_lo > 0.0` on `delta_pr_auc` or on `delta_recall_at_1ff` against both `MV-108` and `MV-111`; the largest `ci_lo` values are `-0.0114` (`delta_pr_auc`, arm 4 against `MV-111`) and `-0.0373` (`delta_recall_at_1ff`, arm 4 against `MV-108`) | Neither `clears_g05_placement_bar` nor `beats_mv108_and_mv111_below_bar` holds, so "otherwise" |
| `mv121_fast_nli_vs_stage1_verdict` | **`fast_nli_neutral_or_worse`** | `two_layer_mv102_nli_fast_oof` minus `hybrid_mv102_mv97_bge_oof`: `delta_pr_auc = -0.0209` `[-0.0420, +0.0074]`, `delta_recall_at_1ff = -0.0325` `[-0.0803, +0.0000]`; neither `ci_lo` is `> 0.0` | "otherwise" |
| `mv121_target_para_hit_verdict` | **`nli_target_para_hit_below_80pct`** | `nli_best_alt_para_argmax_hit` is `78 / 207 = 0.3768` on all funnel positives and between `0.3613` and `0.4240` on the positives each primary arm detects at `@R50`; all below `0.80` | "otherwise" |
| `nli_relocation_latency_viability_verdict` | **`under_250ms_per_candidate`** | `deberta_nli.median_ms = 190.29`, `factcg.median_ms = 263.36`, both finite and `> 0.0`; `min = 190.29 <= 250.0`. The sum of the two medians is `453.64 ms`; see the latency section (audit finding M1) | Both medians finite and positive, and the minimum of the two is `<= 250.0` |

## All 7 arms on the `5,208`-item denominator (`24` documents, `2,000` bootstrap draws)

The first three arms are the parity-locked baselines; the last four are the pre-registered primary arms. Each cell gives the figure and its 95 % interval. Thresholds are chosen out of fold: `@R50` is the highest threshold that reaches recall `0.50` on the training folds, `@1FF` the lowest threshold that keeps the training folds at one false flag per document or fewer; both are then applied to the held-out fold.

### Operating point `@R50`

| Arm | Role | `precision_at_r50` | `recall_at_r50` | `unperturbed_ff_per_doc_at_r50` | `tp_at_r50` / `fp_at_r50` |
| --- | --- | ---: | ---: | ---: | ---: |
| `hybrid_mv102_mv97_bge_oof` | Baseline, stage 1 (`MV-102`), no LLM | 0.4979 `[0.4057, 0.6081]` | 0.4919 `[0.4208, 0.5695]` | 5.0833 `[1.7500, 9.4583]` | 121 / 122 |
| `two_layer_mv102_qwen2m_oof` | Baseline, `MV-108` two-layer (LLM-built scores) | 0.7898 `[0.7345, 0.8788]` | 0.5041 `[0.4503, 0.5714]` | 1.3750 `[0.3750, 2.5833]` | 124 / 33 |
| `two_layer_combined_generic_plus_contrastive_oof` | Baseline, `MV-111` combined (LLM-built scores) | 0.8200 `[0.7567, 0.8923]` | 0.5000 `[0.4202, 0.5907]` | 1.1250 `[0.3333, 2.0833]` | 123 / 27 |
| `nli_relocation_funnel_oof` | Primary 1: NLI + FactCG features alone inside the funnel | 0.2660 `[0.2117, 0.3022]` | 0.5081 `[0.3595, 0.5953]` | 14.3750 `[5.7490, 24.4177]` | 125 / 345 |
| `two_layer_mv102_nli_fast_oof` | Primary 2: stage 1 + NLI + FactCG (no LLM) | 0.5152 `[0.4069, 0.6706]` | 0.4837 `[0.3821, 0.5579]` | 4.6667 `[1.1667, 9.2115]` | 119 / 112 |
| `two_layer_mv108_qwen2m_nli_oof` | Primary 3: stage 1 + `MV-108` scores + NLI + FactCG | 0.7834 `[0.7240, 0.8878]` | 0.5000 `[0.4525, 0.5878]` | 1.4167 `[0.3750, 2.6667]` | 123 / 34 |
| `two_layer_mv111_combined_nli_oof` | Primary 4: stage 1 + `MV-108` + `MV-111` scores + NLI + FactCG | 0.7821 `[0.7202, 0.8684]` | 0.4959 `[0.4272, 0.5818]` | 1.4167 `[0.4167, 2.5833]` | 122 / 34 |

### Operating point `@1FF`

| Arm | `recall_at_1ff` | `precision_at_1ff` | `realized_ff_per_doc_at_1ff` | `max_recall_at_1ff_per_doc` | `tp_at_1ff` / `fp_at_1ff` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hybrid_mv102_mv97_bge_oof` | 0.2602 `[0.1977, 0.3080]` | 0.7033 `[0.6068, 0.8485]` | 1.1250 `[0.2500, 2.3333]` | 0.2602 `[0.1977, 0.3080]` | 64 / 27 |
| `two_layer_mv102_qwen2m_oof` | 0.4756 `[0.4164, 0.5435]` | 0.8182 `[0.7488, 0.9209]` | 1.0833 `[0.2500, 2.1667]` | 0.4756 `[0.4164, 0.5435]` | 117 / 26 |
| `two_layer_combined_generic_plus_contrastive_oof` | 0.4959 `[0.4158, 0.5817]` | 0.8188 `[0.7447, 0.9054]` | 1.1250 `[0.2917, 2.1667]` | 0.4959 `[0.4158, 0.5817]` | 122 / 27 |
| `nli_relocation_funnel_oof` | 0.0569 `[0.0148, 0.0918]` | 0.3043 `[0.2500, 0.5000]` | 1.3333 `[0.1667, 3.2500]` | 0.0569 `[0.0148, 0.0918]` | 14 / 32 |
| `two_layer_mv102_nli_fast_oof` | 0.2276 `[0.1549, 0.2743]` | 0.6667 `[0.5185, 0.8780]` | 1.1667 `[0.1250, 2.9583]` | 0.2276 `[0.1549, 0.2743]` | 56 / 28 |
| `two_layer_mv108_qwen2m_nli_oof` | 0.4675 `[0.4122, 0.5400]` | 0.8156 `[0.7500, 0.9138]` | 1.0833 `[0.2083, 2.1250]` | 0.4675 `[0.4122, 0.5400]` | 115 / 26 |
| `two_layer_mv111_combined_nli_oof` | 0.4634 `[0.4000, 0.5414]` | 0.8143 `[0.7479, 0.9070]` | 1.0833 `[0.2917, 2.0833]` | 0.4634 `[0.4000, 0.5414]` | 114 / 26 |

### Ranking metrics

| Arm | `pr_auc` | `roc_auc` |
| --- | ---: | ---: |
| `hybrid_mv102_mv97_bge_oof` | 0.5240 `[0.4595, 0.5935]` | 0.9232 `[0.8976, 0.9461]` |
| `two_layer_mv102_qwen2m_oof` | 0.6576 `[0.5917, 0.7340]` | 0.9321 `[0.9076, 0.9542]` |
| `two_layer_combined_generic_plus_contrastive_oof` | 0.6640 `[0.5898, 0.7485]` | 0.9042 `[0.8774, 0.9384]` |
| `nli_relocation_funnel_oof` | 0.2563 `[0.2108, 0.2903]` | 0.8972 `[0.8744, 0.9192]` |
| `two_layer_mv102_nli_fast_oof` | 0.5031 `[0.4374, 0.5845]` | 0.9001 `[0.8759, 0.9283]` |
| `two_layer_mv108_qwen2m_nli_oof` | 0.6505 `[0.5920, 0.7212]` | 0.8998 `[0.8800, 0.9304]` |
| `two_layer_mv111_combined_nli_oof` | 0.6757 `[0.6095, 0.7453]` | 0.8959 `[0.8685, 0.9262]` |

Read against the `G-05` placement bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`): the two arms that add the NLI and FactCG features to the LLM-built scores keep precision near `0.78`, but their false flags per document at `@R50` are `1.4167` (`34` false flags), against `1.3750` (`33`) for `MV-108` and `1.1250` (`27`) for `MV-111`. The frozen record names no paired difference for this metric, so these three point values carry no claim about a difference between them.

## Paired differences (the differences the record names)

The frozen evaluation computes exactly two paired differences per comparison, `delta_pr_auc` and `delta_recall_at_1ff`, for each primary arm against each of the three baselines (same bootstrap draws for both arms of a pair).

### Paired differences vs `MV-108` (`two_layer_mv102_qwen2m_oof`)

| Paired difference (primary arm minus baseline) | `delta_pr_auc` (95 % interval) | `delta_recall_at_1ff` (95 % interval) |
| --- | ---: | ---: |
| `nli_relocation_funnel_oof_minus_two_layer_mv102_qwen2m_oof` | -0.4013 `[-0.5073, -0.3192]` | -0.4187 `[-0.5067, -0.3597]` |
| `two_layer_mv102_nli_fast_oof_minus_two_layer_mv102_qwen2m_oof` | -0.1546 `[-0.2105, -0.1101]` | -0.2480 `[-0.3588, -0.1593]` |
| `two_layer_mv108_qwen2m_nli_oof_minus_two_layer_mv102_qwen2m_oof` | -0.0071 `[-0.0222, +0.0102]` | -0.0081 `[-0.0400, +0.0289]` |
| `two_layer_mv111_combined_nli_oof_minus_two_layer_mv102_qwen2m_oof` | +0.0181 `[-0.0137, +0.0370]` | -0.0122 `[-0.0373, +0.0131]` |

### Paired differences vs `MV-111` (`two_layer_combined_generic_plus_contrastive_oof`)

| Paired difference (primary arm minus baseline) | `delta_pr_auc` (95 % interval) | `delta_recall_at_1ff` (95 % interval) |
| --- | ---: | ---: |
| `nli_relocation_funnel_oof_minus_two_layer_combined_generic_plus_contrastive_oof` | -0.4076 `[-0.5159, -0.3187]` | -0.4390 `[-0.5366, -0.3669]` |
| `two_layer_mv102_nli_fast_oof_minus_two_layer_combined_generic_plus_contrastive_oof` | -0.1609 `[-0.2073, -0.1233]` | -0.2683 `[-0.3961, -0.1667]` |
| `two_layer_mv108_qwen2m_nli_oof_minus_two_layer_combined_generic_plus_contrastive_oof` | -0.0134 `[-0.0422, +0.0121]` | -0.0285 `[-0.0811, +0.0362]` |
| `two_layer_mv111_combined_nli_oof_minus_two_layer_combined_generic_plus_contrastive_oof` | +0.0118 `[-0.0114, +0.0259]` | -0.0325 `[-0.0651, +0.0110]` |

### Paired differences vs `MV-102` stage 1 (`hybrid_mv102_mv97_bge_oof`)

| Paired difference (primary arm minus baseline) | `delta_pr_auc` (95 % interval) | `delta_recall_at_1ff` (95 % interval) |
| --- | ---: | ---: |
| `nli_relocation_funnel_oof_minus_hybrid_mv102_mv97_bge_oof` | -0.2676 `[-0.3560, -0.1926]` | -0.2033 `[-0.2651, -0.1388]` |
| `two_layer_mv102_nli_fast_oof_minus_hybrid_mv102_mv97_bge_oof` | -0.0209 `[-0.0420, +0.0074]` | -0.0325 `[-0.0803, +0.0000]` |
| `two_layer_mv108_qwen2m_nli_oof_minus_hybrid_mv102_mv97_bge_oof` | +0.1266 `[+0.0933, +0.1791]` | +0.2073 `[+0.1369, +0.3000]` |
| `two_layer_mv111_combined_nli_oof_minus_hybrid_mv102_mv97_bge_oof` | +0.1518 `[+0.1154, +0.1932]` | +0.2033 `[+0.1307, +0.2941]` |

Arms 3 and 4 beat the LLM-free stage 1 with intervals above zero, but they contain the LLM-built scores of `MV-108` and `MV-111`, so that says nothing about the new features. Against `MV-108` and `MV-111` themselves no primary arm has an interval above zero; arms 1 and 2 are below both with intervals that exclude zero.

## Target-paragraph localisation

`nli_best_alt_para_argmax_hit` asks whether the alternative paragraph with the highest mean bidirectional NLI score is the planted sentence's home paragraph. It is computed without any label; the home paragraph is read only here, to score the hit.

| Set | Hits / total | Rate |
| --- | ---: | ---: |
| `nli_best_alt_para_argmax_hit`, all funnel positives | 78 / 207 | 0.3768 |
| `nli_best_alt_para_argmax_hit`, positives detected at `@R50` by `nli_relocation_funnel_oof` | 53 / 125 | 0.4240 |
| `nli_best_alt_para_argmax_hit`, positives detected at `@R50` by `two_layer_mv102_nli_fast_oof` | 43 / 119 | 0.3613 |
| `nli_best_alt_para_argmax_hit`, positives detected at `@R50` by `two_layer_mv108_qwen2m_nli_oof` | 50 / 123 | 0.4065 |
| `nli_best_alt_para_argmax_hit`, positives detected at `@R50` by `two_layer_mv111_combined_nli_oof` | 46 / 122 | 0.3770 |
| `mv111_contrastive_qwen4_35b` (reference from `MV-111`, LLM-built), `all_funnel_positives` | 147 / 207 | 0.7101 |
| `mv111_contrastive_qwen4_35b` (reference from `MV-111`, LLM-built), `detected_positives` | 120 / 153 | 0.7843 |
| `mv111_contrastive_qwen38_27b` (reference from `MV-111`, LLM-built), `all_funnel_positives` | 139 / 207 | 0.6715 |
| `mv111_contrastive_qwen38_27b` (reference from `MV-111`, LLM-built), `detected_positives` | 132 / 178 | 0.7416 |

The NLI argmax finds the home paragraph for about `38 %` of the funnel positives; `MV-111`'s two contrastive LLM verifiers (LLM-built, from the pinned `MV-111` journals) reach `67 %` and `71 %` on the same `207` positives, and `74 %` and `78 %` on the positives they detect. The chance rate of the argmax was not pre-registered and is not computed here.

## What the arms can and cannot separate (audit finding m3)

There is no arm without the NLI and FactCG features that is otherwise identical to arm 2, and the two models always enter together. This record therefore attributes nothing to NLI alone:

- **Arm 2 against stage 1** (`two_layer_mv102_nli_fast_oof` minus `hybrid_mv102_mv97_bge_oof`) differs in three things at once: a refit of an out-of-fold logistic on the stage 1 score, the funnel indicator, and the `17` NLI and FactCG features. A positive difference could not have been credited to NLI alone, and the observed negative point difference (`delta_pr_auc = -0.0209`, interval includes zero) cannot be blamed on NLI alone either.
- **Arm 3 against `MV-108`** is not nested: `MV-108`'s baseline is fit on three stage 1 components and the mean of the two generic LLM scores, arm 3 on the stage 1 hybrid, the funnel indicator, the two LLM scores separately and the `17` features. The difference mixes the parametrisation with the features.
- **Arm 4 against `MV-111`** is the only nested comparison: arm 4 is `MV-111`'s `12` columns plus the `17` features. It isolates the joint contribution of the `17` features over `MV-111`: `delta_pr_auc = +0.0118` `[-0.0114, +0.0259]`, `delta_recall_at_1ff = -0.0325` `[-0.0651, +0.0110]`. Neither interval excludes zero.
- **NLI against FactCG** cannot be separated by any arm. The per-fold weights below show how each fit used the columns; they are weights on standardised, correlated columns under an L2 penalty and are not effect sizes.
- **Arm 1** uses the `17` features alone inside the funnel and ranks every non-funnel item below the funnel by the stage 1 score. On the full denominator it scores well below stage 1 (`pr_auc = 0.2563` against `0.5240`, paired `delta_pr_auc = -0.2676` `[-0.3560, -0.1926]`); its order outside the funnel is inherited from stage 1.

Two observations on the columns themselves. No funnel candidate sits in a one-sentence paragraph (`n_single_sent_curr_para = 0`), so the `0.0` fallback for that case never fired, `curr_para_has_other` is constant inside the funnel (weight `0.0000` in arm 1), and in arms 2 to 4 it is identical to `funnel_ind` (the two carry the same weight in every fold). The sign of several feature weights is the same in all five folds of all four arms (for example `alt_minus_curr_factcg_max` negative with `alt_minus_curr_factcg_mean` positive, `curr_nli_max` negative in arms 1 to 3), which says the fits are stable, not that the features help.

Weights are those of the out-of-fold L2-logistic (`lambda = 1.0`, `gtol = 1e-12`); fold `k` is the fit that leaves fold `k` out; columns are standardised on the training folds only.

### Per-fold weights: `nli_relocation_funnel_oof`

| Column (standardised inside the training folds) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| intercept | -1.4054 | -1.4242 | -1.4175 | -1.3870 | -1.3875 |
| `alt_minus_curr_nli_max` | +0.0802 | +0.0928 | +0.0575 | +0.1605 | +0.1639 |
| `alt_minus_curr_nli_mean` | +0.0071 | +0.0858 | +0.0849 | -0.0198 | -0.0205 |
| `alt_minus_curr_nli_prob_max` | -0.2021 | -0.1238 | -0.2527 | -0.2638 | -0.1921 |
| `alt_minus_curr_factcg_max` | -0.3348 | -0.4050 | -0.3683 | -0.3862 | -0.2878 |
| `alt_minus_curr_factcg_mean` | +0.2752 | +0.4636 | +0.4133 | +0.4448 | +0.3235 |
| `curr_adj_nli_mean` | -0.1301 | -0.2083 | +0.0277 | +0.0357 | -0.0065 |
| `curr_adj_contra_max` | -0.1247 | -0.2771 | -0.0520 | -0.0521 | +0.0007 |
| `curr_nli_max` | -0.3805 | -0.2601 | -0.3065 | -0.3335 | -0.3671 |
| `curr_nli_mean` | +0.2792 | +0.1693 | +0.1720 | +0.1895 | +0.2569 |
| `alt_nli_max` | -0.2916 | -0.1482 | -0.2415 | -0.1528 | -0.1754 |
| `alt_nli_mean` | +0.2896 | +0.2444 | +0.2629 | +0.1661 | +0.2281 |
| `curr_factcg_max` | +0.2141 | +0.2418 | +0.2466 | +0.2202 | +0.1865 |
| `alt_factcg_max` | -0.0944 | -0.1199 | -0.1002 | -0.1449 | -0.1051 |
| `has_prev` | -0.0793 | +0.0507 | +0.0718 | +0.0163 | -0.0066 |
| `has_next` | +0.0595 | +0.1947 | +0.1442 | +0.1322 | +0.1016 |
| `curr_para_has_other` | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| `log1p_curr_para_len` | +0.1493 | -0.0045 | +0.1104 | +0.1006 | +0.1376 |
| `grad_norm` | 1.804e-14 | 1.787e-14 | 1.421e-14 | 1.892e-14 | 6.786e-13 |

### Per-fold weights: `two_layer_mv102_nli_fast_oof`

| Column (standardised inside the training folds) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| intercept | -4.0571 | -4.0788 | -3.9924 | -4.2153 | -4.1864 |
| `hybrid_mv102_mv97_bge_oof (stage 1)` | +0.7887 | +0.6955 | +0.6880 | +0.6304 | +0.6891 |
| `funnel_ind` | +0.1991 | +0.2648 | +0.1124 | +0.2107 | +0.1832 |
| `alt_minus_curr_nli_max` | -0.0611 | -0.0227 | -0.0462 | +0.0146 | -0.0011 |
| `alt_minus_curr_nli_mean` | +0.0740 | +0.0899 | +0.1025 | +0.0472 | +0.0519 |
| `alt_minus_curr_nli_prob_max` | -0.1368 | -0.0470 | -0.1349 | -0.1591 | -0.1009 |
| `alt_minus_curr_factcg_max` | -0.2149 | -0.2661 | -0.2191 | -0.2166 | -0.1511 |
| `alt_minus_curr_factcg_mean` | +0.1565 | +0.2336 | +0.1995 | +0.2095 | +0.1436 |
| `curr_adj_nli_mean` | +0.0569 | +0.0384 | +0.1139 | +0.1073 | +0.0945 |
| `curr_adj_contra_max` | +0.0234 | -0.0394 | +0.0391 | +0.0288 | +0.0554 |
| `curr_nli_max` | -0.1781 | -0.0754 | -0.1119 | -0.0940 | -0.1093 |
| `curr_nli_mean` | +0.0571 | -0.0051 | -0.0040 | -0.0074 | +0.0138 |
| `alt_nli_max` | -0.1953 | -0.0799 | -0.1334 | -0.0601 | -0.0844 |
| `alt_nli_mean` | +0.1513 | +0.0968 | +0.1206 | +0.0506 | +0.0769 |
| `curr_factcg_max` | +0.3045 | +0.2117 | +0.2979 | +0.2262 | +0.2416 |
| `alt_factcg_max` | +0.2340 | +0.1501 | +0.2285 | +0.1618 | +0.1931 |
| `has_prev` | -0.2935 | -0.1443 | -0.1331 | -0.1603 | -0.2078 |
| `has_next` | -0.1902 | -0.0264 | -0.0704 | -0.0590 | -0.0919 |
| `curr_para_has_other` | +0.1991 | +0.2648 | +0.1124 | +0.2107 | +0.1832 |
| `log1p_curr_para_len` | +0.2905 | +0.0091 | +0.2705 | +0.2900 | +0.2880 |
| `grad_norm` | 9.098e-14 | 5.296e-14 | 8.926e-14 | 5.448e-14 | 5.151e-13 |

### Per-fold weights: `two_layer_mv108_qwen2m_nli_oof`

| Column (standardised inside the training folds) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| intercept | -4.1120 | -4.1429 | -4.0436 | -4.2713 | -4.2357 |
| `hybrid_mv102_mv97_bge_oof (stage 1)` | +0.5639 | +0.4375 | +0.4353 | +0.3600 | +0.4467 |
| `funnel_ind` | +0.0612 | +0.2653 | +0.0723 | +0.0757 | +0.1413 |
| `mv108_generic_qwen4_35b` | +0.3925 | +0.4329 | +0.3859 | +0.3564 | +0.3541 |
| `mv108_generic_qwen38_27b` | +0.3048 | +0.3383 | +0.3105 | +0.3777 | +0.3458 |
| `alt_minus_curr_nli_max` | -0.1201 | -0.0293 | -0.0957 | -0.0147 | -0.0070 |
| `alt_minus_curr_nli_mean` | +0.1040 | +0.1148 | +0.1288 | +0.0332 | +0.0382 |
| `alt_minus_curr_nli_prob_max` | -0.1468 | -0.0871 | -0.1551 | -0.2260 | -0.1569 |
| `alt_minus_curr_factcg_max` | -0.2441 | -0.4701 | -0.2999 | -0.3015 | -0.2299 |
| `alt_minus_curr_factcg_mean` | +0.1414 | +0.3071 | +0.2018 | +0.2252 | +0.1784 |
| `curr_adj_nli_mean` | +0.0665 | +0.0760 | +0.1486 | +0.0928 | +0.1053 |
| `curr_adj_contra_max` | -0.0194 | -0.0765 | +0.0177 | -0.0058 | +0.0234 |
| `curr_nli_max` | -0.1879 | -0.0677 | -0.1508 | -0.1458 | -0.1586 |
| `curr_nli_mean` | +0.0698 | -0.0176 | +0.0222 | +0.0561 | +0.0716 |
| `alt_nli_max` | -0.2582 | -0.0801 | -0.2118 | -0.1306 | -0.1276 |
| `alt_nli_mean` | +0.2017 | +0.1127 | +0.1808 | +0.1028 | +0.1196 |
| `curr_factcg_max` | +0.2492 | +0.1100 | +0.2256 | +0.2721 | +0.1339 |
| `alt_factcg_max` | +0.1784 | +0.0212 | +0.1473 | +0.1867 | +0.0805 |
| `has_prev` | -0.1845 | -0.0206 | -0.0586 | -0.0908 | -0.1801 |
| `has_next` | +0.1037 | +0.2320 | +0.1726 | +0.1830 | +0.1698 |
| `curr_para_has_other` | +0.0612 | +0.2653 | +0.0723 | +0.0757 | +0.1413 |
| `log1p_curr_para_len` | +0.1829 | -0.2866 | +0.1492 | +0.1532 | +0.2353 |
| `grad_norm` | 8.496e-14 | 9.004e-14 | 7.080e-14 | 3.855e-14 | 5.667e-13 |

### Per-fold weights: `two_layer_mv111_combined_nli_oof`

| Column (standardised inside the training folds) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| intercept | -4.1993 | -4.1910 | -4.1117 | -4.3430 | -4.3043 |
| `hybrid_mv102_mv97_bge_oof (stage 1)` | +0.4819 | +0.3647 | +0.3505 | +0.2540 | +0.3642 |
| `funnel_ind` | -0.2856 | -0.2949 | -0.3156 | -0.4939 | -0.3624 |
| `mv108_generic_qwen4_35b` | +0.2002 | +0.2952 | +0.2119 | +0.1978 | +0.1825 |
| `mv108_generic_qwen38_27b` | +0.1003 | +0.1454 | +0.1115 | +0.1959 | +0.1679 |
| `mv111_contrastive_qwen4_35b.fit_margin` | +0.1370 | -0.0592 | +0.0476 | -0.0235 | +0.0242 |
| `mv111_contrastive_qwen4_35b.removal` | +0.2265 | +0.2999 | +0.3146 | +0.3566 | +0.3509 |
| `mv111_contrastive_qwen4_35b.current_fit` | +0.1215 | +0.3216 | +0.2191 | +0.3650 | +0.2525 |
| `mv111_contrastive_qwen4_35b.best_alt_fit` | +0.3220 | +0.3441 | +0.3320 | +0.4356 | +0.3420 |
| `mv111_contrastive_qwen38_27b.fit_margin` | -0.0006 | -0.0815 | +0.0029 | -0.0240 | +0.0343 |
| `mv111_contrastive_qwen38_27b.removal` | +0.2760 | +0.4283 | +0.2455 | +0.3144 | +0.1275 |
| `mv111_contrastive_qwen38_27b.current_fit` | +0.1008 | +0.2143 | +0.0740 | +0.1123 | +0.0902 |
| `mv111_contrastive_qwen38_27b.best_alt_fit` | +0.1262 | +0.1622 | +0.0971 | +0.1088 | +0.1633 |
| `alt_minus_curr_nli_max` | -0.1710 | -0.0889 | -0.1339 | -0.0303 | -0.0645 |
| `alt_minus_curr_nli_mean` | +0.1156 | +0.1270 | +0.1212 | -0.0008 | +0.0429 |
| `alt_minus_curr_nli_prob_max` | -0.1467 | -0.0763 | -0.1552 | -0.2217 | -0.1402 |
| `alt_minus_curr_factcg_max` | -0.2726 | -0.4697 | -0.3100 | -0.3050 | -0.2347 |
| `alt_minus_curr_factcg_mean` | +0.1373 | +0.3289 | +0.1945 | +0.2172 | +0.1546 |
| `curr_adj_nli_mean` | +0.0587 | +0.0319 | +0.1148 | +0.0532 | +0.0862 |
| `curr_adj_contra_max` | +0.0010 | -0.0976 | +0.0246 | +0.0173 | +0.0258 |
| `curr_nli_max` | -0.1026 | +0.0367 | -0.0734 | -0.1010 | -0.1083 |
| `curr_nli_mean` | +0.0326 | -0.0539 | +0.0052 | +0.0725 | +0.0562 |
| `alt_nli_max` | -0.2396 | -0.0543 | -0.1867 | -0.1104 | -0.1441 |
| `alt_nli_mean` | +0.1771 | +0.0906 | +0.1533 | +0.0785 | +0.1095 |
| `curr_factcg_max` | +0.1318 | +0.0356 | +0.1501 | +0.1986 | +0.1114 |
| `alt_factcg_max` | +0.0667 | -0.0476 | +0.0767 | +0.1194 | +0.0591 |
| `has_prev` | -0.1552 | +0.0411 | +0.0094 | -0.0064 | -0.1305 |
| `has_next` | +0.1343 | +0.2333 | +0.1979 | +0.2090 | +0.1879 |
| `curr_para_has_other` | -0.2856 | -0.2949 | -0.3156 | -0.4939 | -0.3624 |
| `log1p_curr_para_len` | +0.3207 | -0.3537 | +0.1713 | +0.1771 | +0.3849 |
| `grad_norm` | 5.415e-14 | 8.610e-14 | 4.544e-14 | 5.623e-14 | 6.164e-13 |

## Scores file evaluated (audit finding m2)

`evaluate` does not bind the scores file to `score_summary.json`, so the binding is recorded here. `score` ran **once**; it was never re-run. Between `score` and `evaluate` the following was read from disk and from `score_summary.json`:

- `nli_relocation_scores.npz` SHA-256 on disk: `df2ca07bc360f2c400568a10350af93fad0b5c42269fdf97b0638ce80096519c`, equal to `scores_npz_sha256` in `score_summary.json`; the same digest was read again after `evaluate`.
- `device = "cuda"`, `precision = "bfloat16_autocast"`, `lease_id = "0f2b1a7b34"` in `score_summary.json`; `latency_benchmark.json` records the same device and precision.
- The lease granted card `1`, an `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=1`); `gq` measured `4.4` of `24` GB of GPU memory and `62 %` card load for the job. The device was the RTX 3090, not a CPU fallback.
- `n_funnel_candidates = 989`, `total_bidirectional_pairs = 57,348`, `n_single_sent_curr_para = 0`, `zero_oracle_peeking = true`, `requests_sent = 0`, `cloud_spend_usd = 0.0`, `elapsed_s = 447.39`.

## Polarity checks and their order (audit finding m1)

Both synthetic polarity checks passed, so nothing was refused and no lease time was lost:

- `deberta_nli` (`entail = 0`, `neutral = 1`, `contra = 2`): `ok = true`, `entailed_minus_contra = +8.46875`, `contradicted_minus_contra = -8.796875`.
- `factcg` (`grounded = 1`, `ungrounded = 0`): `ok = true`, `entailed_grounded_logit = +0.783203125`, `contradicted_grounded_logit = -0.392578125`.

The order was as the audit described, not as the freeze words it: the DeBERTa-NLI check ran before any real data was read, but the FactCG check ran after the funnel manifest had been read and all pairs had been scored with DeBERTa-NLI. The freeze's `verified_before_real_data_reads = true` holds for the first model only.

## Latency (audit finding M1)

Benchmark as frozen: RTX 3090, `bfloat16_autocast`, `max_length = 512`, batch `32`, `5` warm-up and `50` timed candidates, timing scope `gpu_single_candidate_bidirectional_section_batch_forward_pass_with_h2d_copy_after_pretokenization` (tokenisation is outside the timed span).

| Model | `median_ms` | `p95_ms` | `mean_ms` | `pct_under_250ms` | `peak_vram_mb` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deberta_nli` | 190.29 (`190.2868`) | 406.52 (`406.5225`) | 202.16 (`202.1625`) | 66.0 % | 1877.23 |
| `factcg` | 263.36 (`263.3572`) | 522.41 (`522.4150`) | 264.77 (`264.7687`) | 44.0 % | 3276.40 |
| Minimum of the two medians (the pre-registered rule) | **190.29** | | | | |
| Sum of the two medians (both models, one after the other on one card) | **453.64** (`453.6440`) | | 466.93 (sum of means) | | |

**Pre-registered verdict, verbatim: `under_250ms_per_candidate`.** It follows from the rule as frozen, which takes the minimum of the two medians (`190.29 ms <= 250.0 ms`). Beside it, as the D-034 re-audit requires:

- **The timed candidates are not typical.** The benchmark times the first `50` funnel candidates in manifest order. They come from `12` sections and have a median of `83` bidirectional pairs (the two middle values are `78` and `88`; the audit quoted `88`), a mean of `64.96`, a maximum of `124`, `3,248` pairs in total. Over all `989` candidates (`241` sections) the median is `32` pairs, the mean `57.99`, the 90th percentile about `134`, the 95th about `210`, the maximum `366`. So the timed median candidate is about `2.6` times as large as the median candidate, which makes `median_ms` too high for a typical candidate; at the same time the timed set has none of the long sections, and its mean pair count is only `1.12` times the overall mean.
- **Both medians and their sum.** `deberta_nli` `190.29 ms`, `factcg` `263.36 ms`, sum `453.64 ms`. Every primary arm needs both models, so the sum is the figure for the method on one card; on the timed candidates it is above `250 ms`, and `factcg` alone is above it. The pre-registered rule reads "under" only because it takes the minimum.
- **Normalised per pair** (LLM-built, computed after the run from the stored aggregates; per-candidate timings were not stored). Total timed time over total timed pairs (`mean_ms / 64.96`): `3.11 ms` per pair for `deberta_nli`, `4.08 ms` for `factcg`, `7.19 ms` for both. Median time over median pairs (`median_ms / 83`): `2.29 ms`, `3.17 ms`, `5.47 ms`. As a cross-check, the whole `score` stage (model loads, tokenisation, all `57,348` pairs through both models, and the benchmark) took `447.39 s`, an upper bound of `3.90 ms` per pair and model.
- **Projected to a typical candidate** (linear in the number of pairs; not measured): the median candidate (`32` pairs, one batch) would cost about `73` to `100 ms` with `deberta_nli`, `102` to `130 ms` with `factcg`, and `175` to `230 ms` with both, under the budget. The mean candidate (`58` pairs) would cost about `417 ms` with both. Both models together reach `250 ms` at roughly `35` to `46` pairs; `52.1 %` of the candidates have `32` pairs or fewer. The projection ignores fixed cost per batch and differences in sentence length.
- **What this supports:** per candidate, one model alone is within the budget at the timed median, both models together are not; for about half of the candidates (the smaller sections) both models together would probably fit, for the larger sections they would not. A direct answer needs a benchmark over all `989` candidates, which would be a new freeze. Since the three accuracy axes are negative, the latency axis decides nothing here.
- `factcg` was slower than `deberta_nli` on the same candidates although both are DeBERTa-v3-large cross-encoders; the cause was not investigated.

## Parity, convergence and execution checks

| Check | Observed | Status |
| --- | --- | --- |
| Worktree at pinned base | `HEAD = 6d9e3b80643b67996d4df02298c291a905091f2f`, clean | Pass |
| Frozen files unchanged (SHA-256 against the Step 1 runbook) | module `9417120d…a0c14e2b`, preregistration record `e2633170…8146fccf`, `freeze.json` `988bf2d1…aafe829e`: 3 of 3 equal | Pass |
| `bash -n` on the runbook's Step 2 block and on the three `step2_commands` of the record | exit `0` on all | Pass |
| `verify-freeze` before any other stage | `ok = true`, `files = ["freeze.json"]`, `23` upstream raw-byte hashes | Pass |
| Polarity checks (`score_summary.json`) | both `ok = true` | Pass |
| Scores file cross-check inside `evaluate` | item ids, fold ids, shapes, finiteness and paragraph-index range accepted (fail-closed checks, no refusal) | Pass |
| Parity against `MV-102`, `MV-108`, `MV-111` (`atol = 1e-12`) | `ok = true`, `checked_fields = 48`, `max_abs_diff = 0.0` | Pass |
| Out-of-fold logistic convergence (`gtol = 1e-12`), 4 primary arms | `converged = true` on `5 / 5` folds of each; largest `grad_norm` `6.786e-13`, `5.151e-13`, `5.667e-13`, `6.164e-13` | Pass |
| Bootstrap validity | `valid_draws = 2,000` everywhere except `1,998` on `precision_at_1ff` of `nli_relocation_funnel_oof` | Pass, with the exception stated |
| Cloud spend and LLM calls | `$0.00` USD, `requests_sent = 0`, no llama-swap model loaded | Pass |

## Deviations from the runbook as written

- **Lease claim spelling.** The runbook gives the `score` lease as `gq run -c "gpu.3090:1 cpu:4"`. `gq` takes one claim per `-c` and rejected that string before queueing (`gq: bad claim syntax: 'gpu.3090:1 cpu:4'`, exit `1`): no lease was granted, no process started, nothing was written. The stage was then submitted with `-c gpu.3090:1 -c cpu:4` and everything after `--` byte-identical to the runbook (interpreter, environment, thread caps, arguments). The granted claim is the one the runbook and the packet name (one RTX 3090, any card, and `4` CPU threads). This is the spelling the audited `MV-118` Step 2 used for the same runbook wording (lease `a36e9ee78f`). No frozen file was changed.
- Nothing else deviates. `verify-freeze` and `evaluate` ran exactly as written.

## Compute leases (D-069, D-081) and D-089 unload outcomes

| Step | Lease | Claim | Thread cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Stage 1 `verify-freeze` | `e0ce861fd6` | `cpu:2` | 2 | 3 s | 0 | `ok = true`, `files = ["freeze.json"]` |
| Stage 2 `score`, first submission | none | rejected: `"gpu.3090:1 cpu:4"` as one claim | 4 | 0 s | 1 | `gq: bad claim syntax`; no lease, no process, no output |
| Stage 2 `score` | `0f2b1a7b34` | `gpu.3090:1`, `cpu:4` | 4 | 7 min 36 s (`447.39 s` inside `score`), card `1` | 0 | `989` candidates, `57,348` pairs, both polarity checks `ok`, `4.4 / 24` GB GPU memory, `62 %` card load, `$0.00` USD |
| Stage 3 `evaluate` | `2307f7f9f5` | `cpu:4` | 4 | 16 s | 0 | parity `48 / 48` at `0.0`, `4` verdicts |
| Pair counts for the latency note (counts only, no text) | `28f6eedbc6`, `3f1db7a340` | `cpu:2` | 2 | 1 s each | 0 | pair-count statistics quoted in the latency section |
| Table formatting for this record | `1e83db35de` | `cpu:2` | 2 | never granted | n/a | withdrawn while queued; the sub-second read of the four output JSON files then ran without a lease |

The leases of the head-bound verification (targeted tests, signal gates, privacy scan, post-run `verify-freeze`, full gate) cannot be written into the file they verify; they are in the PR description and in the lane result `A569-1.json`.

**D-089 unload: not applicable.** No llama-swap model was loaded or requested by this lane; `gq status` read `llama-swap models: none loaded` before the first stage and after the last. The two cross-encoders ran in-process under lease `0f2b1a7b34` and ended with it.

## Step 2 artifact hashes (SHA-256)

- **Private output folder `/work/embed-write/output/moves/mv121-r313/`:**
  - `freeze.json` (Step 1, unchanged): `988bf2d14e426bdd0a64fb0d9f6da3f2d265c21a54a287ad48546107aafe829e`
  - `nli_relocation_scores.npz`: `df2ca07bc360f2c400568a10350af93fad0b5c42269fdf97b0638ce80096519c`
  - `score_summary.json`: `cf2c0d9b734b75005c848bb08a6290bf3356b08a5cd7a42f1227dd7978261fa7`
  - `latency_benchmark.json`: `13c0f37ce31501163fb4117f7171c17cd37c13344515507259770ec3fc2a0ab0`
  - `results.json`: `187f721728b31632883e786a850360fabf681ae9b32122ce468c06141ed90818`
- **Frozen Step 1 code and record (unchanged):**
  - `experiments/d112_g05_nli_relocation_placement_rescue.py`: `9417120dc496bbca7763e5b7692104e86377c79f191f32150c3d9432a0c14e2b`
  - `experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json`: `e26331709c906f300a01e76a0cd7f837bca59c76ca599bf5f1be07588146fccf`
  - `tests/test_d112_g05_nli_relocation_placement_rescue.py`: `8c26b6bb24d44596d64f9fd3c51f9d12e82500bc93bf48b317b633531bc65341`
  - `docs/discovery/d112-g05-nli-relocation-placement-rescue-r313.md`: `6568b8f64fea9575fee3268d6455936fa4cd480b5c35c0167f09c043557adf40`

## Residuals

- The latency of the method on a typical candidate is projected, not measured (M1); a measured figure needs a new freeze with a benchmark over all candidates.
- No arm isolates NLI from FactCG or the features from the refit and the funnel indicator in arm 2 (m3).
- `added_tokens.json` and `special_tokens_map.json` of the two model snapshots are not pinned (audit m4, inherited).
- All figures rest on planted positives in discovery documents; nothing here was judged by the expert, and the planner's D-023 audit of this record is still to come.
