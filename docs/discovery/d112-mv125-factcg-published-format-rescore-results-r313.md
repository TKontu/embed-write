# MV-125 · FactCG in its published input format, re-score of MV-115 and MV-121: Step 2 results

> **Disclaimer (D-023, D-034, D-069, D-081, D-102, D-112, D-118, D-120, D-123, D-124, D-125, I9):** LLM-built and provisional. `$0.00` USD cloud spend, `0` LLM calls, offline and local. No expert judgment. Not a gate pass: not a `G-05` pass, not a `G-07` pass, and `0` of `12` gates read passed. The locked private `test_half` is untouched. This decides nothing for MV-33, MV-43, MV-44 or MV-46. The planner's D-023 audit of this record is still to come.

## The plain reading

Do the negative verdicts hold when FactCG is called as its authors call it?

- **MV-115 (support retrieval, `G-07.2`): yes.** All three accuracy verdicts are the audited ones.
- **MV-121 (placement, `G-05`): yes.** All three accuracy verdicts are the audited ones.

The call mattered for the score itself, not for the verdicts. On the synthetic control the plain-pair call ranks unrelated pairs above entailed ones, and the published format separates them by 4.56 log-odds. On real data FactCG alone rises from 0.0687 to 0.1210 `Recall@5` in MV-115 (paired difference +0.0523 `[-0.0179, +0.1026]`, which includes zero), far below the bar of `0.80`. In MV-121 the two arms without LLM scores get slightly worse: PR-AUC -0.0298 `[-0.0449, -0.0032]` and -0.0177 `[-0.0240, -0.0022]`.

| Pre-registered summary axis | Verdict, verbatim |
| --- | --- |
| `mv125_control_verdict` | **`control_passed_primary_call`** |
| `mv125_template_agreement_verdict` | **`templates_agree_on_every_axis`** |
| `mv125_factcg_negatives_summary_verdict` | **`factcg_negatives_hold_in_published_format`** |

Axes that differ between the templates: `[]`. Negative axes that changed: `[]`.

## Basis and population

- **Row and lane:** MV-125 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A575` (2026-12-19, Claude Code, D-120). It runs the Step 1 freeze `v2` merged by PR `#1648` at pinned base `14e58aa97a8033d5813aaa2e648fd94b68971a29`, after the D-034 audit (`ready-with-nits`, `issuecomment-7859010925`).
- **MV-115:** `250` grounded claim paragraphs (`all_eligible`; `74` in `mv94_b2_74_slice`) from `24` discovery documents, `9,926` query and candidate pairs in the stored top-40 pools. Metric: `Recall@5` and companions against LLM-built support labels.
- **MV-121:** `5,208` placement items (`246` planted positives, `4,962` unperturbed negatives, `24` documents), of which the `989` funnel candidates (`207` positives) are scored; `57,348` directed passes. The positives are planted by code, not marked by an expert.
- **What changed:** only the FactCG features. Rows, folds, arms, bars, verdict rules and the DeBERTa-NLI features are those of the two audited rows. "Audited" below means the stored, D-023-audited outputs of PR `#1623` (MV-115) and PR `#1641` (MV-121).
- **Format (D-124 item 1):** "published format" is the call of the authors' own scorer: one sequence, the inference template, `only_first`. The training template, which differs in one character, is the sensitivity arm. **Length bound (D-125 item 2):** the authors' own `2048` tokens; prompts over `512` are counted, not refused.
- **Intervals:** 95 %, whole-document cluster bootstrap with `2,000` draws.

## Every re-read axis beside its audited value

| Row | Axis | Audited | Inference template (primary) | Training template | Counts for the summary |
| --- | --- | --- | --- | --- | --- |
| MV-115 | `g07_2_nli_rescue_bar_verdict` | `no_gain_over_mv110` | **`no_gain_over_mv110`** | `no_gain_over_mv110` | yes |
| MV-115 | `g07_2_fast_nli_vs_slow_llm_verdict` | `slow_llm_beats_fast_nli_significantly` | **`slow_llm_beats_fast_nli_significantly`** | `slow_llm_beats_fast_nli_significantly` | yes |
| MV-115 | `g07_2_b2_slice_nli_verdict` | `b2_slice_below_g07_2_bar` | **`b2_slice_below_g07_2_bar`** | `b2_slice_below_g07_2_bar` | yes |
| MV-115 | `nli_latency_viability_verdict` | `under_250ms_per_query` | **`under_250ms_per_query`** | `under_250ms_per_query` | no (latency) |
| MV-121 | `mv121_placement_g05_rescue_verdict` | `no_gain_over_mv108_and_mv111` | **`no_gain_over_mv108_and_mv111`** | `no_gain_over_mv108_and_mv111` | yes |
| MV-121 | `mv121_fast_nli_vs_stage1_verdict` | `fast_nli_neutral_or_worse` | **`fast_nli_neutral_or_worse`** | `fast_nli_neutral_or_worse` | yes |
| MV-121 | `mv121_target_para_hit_verdict` | `nli_target_para_hit_below_80pct` | **`nli_target_para_hit_below_80pct`** | `nli_target_para_hit_below_80pct` | yes |
| MV-121 | `nli_relocation_latency_viability_verdict` | `under_250ms_per_candidate` | **`under_250ms_per_candidate`** | `under_250ms_per_candidate` | no (latency) |

The values that govern each axis:

| Axis | Audited | Inference template |
| --- | --- | --- |
| `g07_2_nli_rescue_bar_verdict` | best `Recall@5`: `two_layer_evprior_nli_qwen38_oof` 0.6877 `[0.6330, 0.7567]`, bar `0.80`; highest lower bound against MV-110: `two_layer_evprior_nli_qwen38_oof` +0.0013 `[-0.0219, +0.0188]` | best `Recall@5`: `two_layer_evprior_nli_qwen38_oof` 0.6883 `[0.6342, 0.7517]`, bar `0.80`; highest lower bound against MV-110: `two_layer_evprior_nli_qwen38_oof` +0.0020 `[-0.0243, +0.0190]` |
| `g07_2_fast_nli_vs_slow_llm_verdict` | `two_layer_evprior_nli_fast_oof` minus MV-110: -0.1337 `[-0.2268, -0.0649]`, allowed lower bound `-0.02` | `two_layer_evprior_nli_fast_oof` minus MV-110: -0.1193 `[-0.2093, -0.0518]`, allowed lower bound `-0.02` |
| `g07_2_b2_slice_nli_verdict` | best `Recall@5` on `74` queries: `two_layer_evprior_nli_qwen38_oof` 0.7387 `[0.6285, 0.8309]`, bar `0.80` | best `Recall@5` on `74` queries: `two_layer_evprior_nli_qwen38_oof` 0.7320 `[0.6172, 0.8254]`, bar `0.80` |
| `nli_latency_viability_verdict` | medians: FactCG 162.92 ms, DeBERTa-NLI 190.50 ms (audited); smaller one 162.92, bar `250` | medians: FactCG 180.21 ms, DeBERTa-NLI 190.50 ms (audited); smaller one 180.21, bar `250` |
| `mv121_placement_g05_rescue_verdict` | `two_layer_mv111_combined_nli_oof`: precision 0.7821, recall 0.4959, false flags per document 1.4167 (bar `0.70`, `0.50`, `1.0`); PR-AUC against MV-111 +0.0118 `[-0.0114, +0.0259]` | `two_layer_mv111_combined_nli_oof`: precision 0.7974, recall 0.4959, false flags per document 1.2917 (bar `0.70`, `0.50`, `1.0`); PR-AUC against MV-111 +0.0001 `[-0.0199, +0.0111]` |
| `mv121_fast_nli_vs_stage1_verdict` | PR-AUC -0.0209 `[-0.0420, +0.0074]`; recall at one false flag -0.0325 `[-0.0803, +0.0000]` | PR-AUC -0.0386 `[-0.0536, -0.0109]`; recall at one false flag -0.0528 `[-0.0967, -0.0100]` |
| `mv121_target_para_hit_verdict` | 78 of 207 (`0.3768`); on detected positives 0.3613 to 0.4240; bar `0.80` | 78 of 207 (`0.3768`); on detected positives 0.3667 to 0.3934; bar `0.80` |
| `nli_relocation_latency_viability_verdict` | medians: FactCG 263.36 ms, DeBERTa-NLI 190.29 ms (audited); smaller one 190.29, bar `250` | medians: FactCG 94.33 ms, DeBERTa-NLI 190.29 ms (audited); smaller one 94.33, bar `250` |

- For `mv121_placement_g05_rescue_verdict` the table shows the arm with the highest PR-AUC. No arm meets the bar or beats both MV-108 and MV-111 under any of the three inputs.
- Adding the features to MV-108's scores now reads worse than MV-108 alone: PR-AUC -0.0161 `[-0.0298, -0.0052]` for `two_layer_mv108_qwen2m_nli_oof`, where the audited interval included zero (-0.0071 `[-0.0222, +0.0102]`).
- `mv121_target_para_hit_verdict` could hardly change: the paragraph is picked by DeBERTa-NLI alone, so `78` of `207` is fixed. Only the sets of detected positives move with FactCG. Its agreement says little about FactCG.
- **Template agreement (m5):** the two templates differ on no axis, neither on an accuracy axis nor on a latency axis.

### Headline figures

MV-115, `Recall@5`:

| Slice | Arm | Audited | Inference template | Training template |
| --- | --- | ---: | ---: | ---: |
| `all_eligible` | `factcg_zeroshot_top40` | 0.0687 `[0.0489, 0.0891]` | 0.1210 `[0.0727, 0.1625]` | 0.1217 `[0.0721, 0.1661]` |
| `all_eligible` | `deberta_nli_zeroshot_top40` | 0.2153 `[0.1807, 0.2908]` | 0.2153 `[0.1807, 0.2908]` | 0.2153 `[0.1807, 0.2908]` |
| `all_eligible` | `two_layer_evprior_nli_fast_oof` | 0.5527 `[0.4525, 0.6397]` | 0.5670 `[0.4662, 0.6466]` | 0.5670 `[0.4662, 0.6466]` |
| `all_eligible` | `two_layer_evprior_nli_qwen38_oof` | 0.6877 `[0.6330, 0.7567]` | 0.6883 `[0.6342, 0.7517]` | 0.6883 `[0.6342, 0.7517]` |
| `all_eligible` | `two_layer_evprior_nli_qwen2m_oof` | 0.6797 `[0.6183, 0.7471]` | 0.6860 `[0.6229, 0.7488]` | 0.6860 `[0.6229, 0.7488]` |
| `mv94_b2_74_slice` | `factcg_zeroshot_top40` | 0.0552 `[0.0189, 0.0951]` | 0.1092 `[0.0493, 0.1786]` | 0.1092 `[0.0493, 0.1786]` |
| `mv94_b2_74_slice` | `deberta_nli_zeroshot_top40` | 0.2511 `[0.1691, 0.3415]` | 0.2511 `[0.1691, 0.3415]` | 0.2511 `[0.1691, 0.3415]` |
| `mv94_b2_74_slice` | `two_layer_evprior_nli_fast_oof` | 0.5901 `[0.5047, 0.6789]` | 0.6227 `[0.5532, 0.6997]` | 0.6227 `[0.5532, 0.6997]` |
| `mv94_b2_74_slice` | `two_layer_evprior_nli_qwen38_oof` | 0.7387 `[0.6285, 0.8309]` | 0.7320 `[0.6172, 0.8254]` | 0.7320 `[0.6172, 0.8254]` |
| `mv94_b2_74_slice` | `two_layer_evprior_nli_qwen2m_oof` | 0.7320 `[0.6180, 0.8277]` | 0.7320 `[0.6180, 0.8277]` | 0.7320 `[0.6180, 0.8277]` |

MV-121, `5,208` items:

| Arm | Metric | Audited | Inference template | Training template |
| --- | --- | ---: | ---: | ---: |
| `nli_relocation_funnel_oof` | `pr_auc` | 0.2563 `[0.2108, 0.2903]` | 0.2265 `[0.1907, 0.2622]` | 0.2266 `[0.1906, 0.2623]` |
| `nli_relocation_funnel_oof` | `recall_at_1ff` | 0.0569 `[0.0148, 0.0918]` | 0.0447 `[0.0276, 0.0686]` | 0.0447 `[0.0276, 0.0686]` |
| `nli_relocation_funnel_oof` | `precision_at_r50` | 0.2660 `[0.2117, 0.3022]` | 0.2407 `[0.2017, 0.2670]` | 0.2421 `[0.2023, 0.2689]` |
| `nli_relocation_funnel_oof` | `recall_at_r50` | 0.5081 `[0.3595, 0.5953]` | 0.5000 `[0.4015, 0.5765]` | 0.5000 `[0.4015, 0.5765]` |
| `nli_relocation_funnel_oof` | `unperturbed_ff_per_doc_at_r50` | 14.3750 `[5.7490, 24.4177]` | 16.1667 `[7.0823, 26.8365]` | 16.0417 `[7.0000, 26.7917]` |
| `two_layer_mv102_nli_fast_oof` | `pr_auc` | 0.5031 `[0.4374, 0.5845]` | 0.4854 `[0.4237, 0.5724]` | 0.4857 `[0.4239, 0.5733]` |
| `two_layer_mv102_nli_fast_oof` | `recall_at_1ff` | 0.2276 `[0.1549, 0.2743]` | 0.2073 `[0.1393, 0.2679]` | 0.2073 `[0.1393, 0.2679]` |
| `two_layer_mv102_nli_fast_oof` | `precision_at_r50` | 0.5152 `[0.4069, 0.6706]` | 0.4743 `[0.3819, 0.6030]` | 0.4743 `[0.3819, 0.6030]` |
| `two_layer_mv102_nli_fast_oof` | `recall_at_r50` | 0.4837 `[0.3821, 0.5579]` | 0.4878 `[0.3939, 0.5707]` | 0.4878 `[0.3939, 0.5707]` |
| `two_layer_mv102_nli_fast_oof` | `unperturbed_ff_per_doc_at_r50` | 4.6667 `[1.1667, 9.2115]` | 5.5417 `[1.7083, 10.5010]` | 5.5417 `[1.7083, 10.5010]` |
| `two_layer_mv108_qwen2m_nli_oof` | `pr_auc` | 0.6505 `[0.5920, 0.7212]` | 0.6416 `[0.5781, 0.7183]` | 0.6416 `[0.5781, 0.7179]` |
| `two_layer_mv108_qwen2m_nli_oof` | `recall_at_1ff` | 0.4675 `[0.4122, 0.5400]` | 0.4431 `[0.3734, 0.5189]` | 0.4431 `[0.3734, 0.5189]` |
| `two_layer_mv108_qwen2m_nli_oof` | `precision_at_r50` | 0.7834 `[0.7240, 0.8878]` | 0.7987 `[0.7292, 0.8832]` | 0.7987 `[0.7292, 0.8832]` |
| `two_layer_mv108_qwen2m_nli_oof` | `recall_at_r50` | 0.5000 `[0.4525, 0.5878]` | 0.5000 `[0.4346, 0.5829]` | 0.5000 `[0.4346, 0.5829]` |
| `two_layer_mv108_qwen2m_nli_oof` | `unperturbed_ff_per_doc_at_r50` | 1.4167 `[0.3750, 2.6667]` | 1.2917 `[0.4583, 2.3333]` | 1.2917 `[0.4583, 2.3333]` |
| `two_layer_mv111_combined_nli_oof` | `pr_auc` | 0.6757 `[0.6095, 0.7453]` | 0.6641 `[0.5920, 0.7412]` | 0.6645 `[0.5930, 0.7412]` |
| `two_layer_mv111_combined_nli_oof` | `recall_at_1ff` | 0.4634 `[0.4000, 0.5414]` | 0.4309 `[0.3680, 0.5039]` | 0.4268 `[0.3614, 0.5027]` |
| `two_layer_mv111_combined_nli_oof` | `precision_at_r50` | 0.7821 `[0.7202, 0.8684]` | 0.7974 `[0.7344, 0.8730]` | 0.7974 `[0.7344, 0.8730]` |
| `two_layer_mv111_combined_nli_oof` | `recall_at_r50` | 0.4959 `[0.4272, 0.5818]` | 0.4959 `[0.4320, 0.5656]` | 0.4959 `[0.4320, 0.5656]` |
| `two_layer_mv111_combined_nli_oof` | `unperturbed_ff_per_doc_at_r50` | 1.4167 `[0.4167, 2.5833]` | 1.2917 `[0.4167, 2.3333]` | 1.2917 `[0.4167, 2.3333]` |

## Paired differences on the same rows

First input minus second, with the 95 % interval. **above** and **below** mark an interval that excludes zero (`ci_above_zero`, `ci_below_zero`); every unmarked cell is `ci_includes_zero`. No correction for the number of comparisons was pre-registered.

### MV-115, `inference_template_minus_audited_inputs`

| Slice | Arm | `recall_at_5` | `hit_at_5` | `mrr` | `ndcg_at_5` |
| --- | --- | ---: | ---: | ---: | ---: |
| `all_eligible` (`250`) | `factcg_zeroshot_top40` | +0.0523 `[-0.0179, +0.1026]` | +0.0720 `[-0.0054, +0.1214]` | +0.0447 `[-0.0104, +0.0733]` | +0.0455 `[-0.0081, +0.0810]` |
| `all_eligible` (`250`) | `deberta_nli_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_fast_oof` | +0.0143 `[-0.0089, +0.0476]` | +0.0120 `[-0.0223, +0.0451]` | +0.0116 `[-0.0038, +0.0415]` | +0.0113 `[-0.0034, +0.0357]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_qwen38_oof` | +0.0007 `[-0.0092, +0.0092]` | +0.0000 `[-0.0174, +0.0090]` | +0.0023 `[-0.0007, +0.0056]` | +0.0016 `[-0.0046, +0.0079]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_qwen2m_oof` | +0.0063 `[+0.0000, +0.0133]` | +0.0040 `[+0.0000, +0.0111]` | +0.0001 `[-0.0023, +0.0028]` | +0.0030 `[+0.0005, +0.0059]` **above** |
| `mv94_b2_74_slice` (`74`) | `factcg_zeroshot_top40` | +0.0541 `[-0.0265, +0.1466]` | +0.0811 `[-0.0244, +0.1899]` | +0.0411 `[-0.0237, +0.1067]` | +0.0439 `[-0.0131, +0.1022]` |
| `mv94_b2_74_slice` (`74`) | `deberta_nli_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_fast_oof` | +0.0327 `[-0.0176, +0.0833]` | +0.0135 `[-0.0492, +0.0741]` | +0.0344 `[-0.0207, +0.0859]` | +0.0325 `[-0.0109, +0.0756]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_qwen38_oof` | -0.0068 `[-0.0259, +0.0000]` | -0.0135 `[-0.0492, +0.0000]` | -0.0003 `[-0.0038, +0.0024]` | -0.0033 `[-0.0129, +0.0013]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_qwen2m_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0020 `[-0.0015, +0.0074]` | +0.0012 `[+0.0000, +0.0032]` |

### MV-115, `training_template_minus_audited_inputs`

| Slice | Arm | `recall_at_5` | `hit_at_5` | `mrr` | `ndcg_at_5` |
| --- | --- | ---: | ---: | ---: | ---: |
| `all_eligible` (`250`) | `factcg_zeroshot_top40` | +0.0530 `[-0.0117, +0.1074]` | +0.0720 `[+0.0000, +0.1295]` | +0.0448 `[-0.0110, +0.0735]` | +0.0457 `[-0.0087, +0.0821]` |
| `all_eligible` (`250`) | `deberta_nli_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_fast_oof` | +0.0143 `[-0.0092, +0.0489]` | +0.0120 `[-0.0223, +0.0461]` | +0.0117 `[-0.0039, +0.0407]` | +0.0113 `[-0.0028, +0.0348]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_qwen38_oof` | +0.0007 `[-0.0097, +0.0093]` | +0.0000 `[-0.0165, +0.0099]` | +0.0022 `[-0.0006, +0.0056]` | +0.0016 `[-0.0045, +0.0078]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_qwen2m_oof` | +0.0063 `[+0.0000, +0.0127]` | +0.0040 `[+0.0000, +0.0111]` | +0.0002 `[-0.0021, +0.0031]` | +0.0030 `[+0.0005, +0.0060]` **above** |
| `mv94_b2_74_slice` (`74`) | `factcg_zeroshot_top40` | +0.0541 `[-0.0270, +0.1379]` | +0.0811 `[-0.0244, +0.1940]` | +0.0414 `[-0.0216, +0.1039]` | +0.0439 `[-0.0133, +0.1002]` |
| `mv94_b2_74_slice` (`74`) | `deberta_nli_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_fast_oof` | +0.0327 `[-0.0169, +0.0863]` | +0.0135 `[-0.0411, +0.0729]` | +0.0343 `[-0.0161, +0.0900]` | +0.0325 `[-0.0079, +0.0752]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_qwen38_oof` | -0.0068 `[-0.0250, +0.0000]` | -0.0135 `[-0.0513, +0.0000]` | -0.0003 `[-0.0038, +0.0024]` | -0.0033 `[-0.0123, +0.0013]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_qwen2m_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0020 `[-0.0014, +0.0070]` | +0.0012 `[+0.0000, +0.0030]` |

### MV-115, `inference_template_minus_training_template`

| Slice | Arm | `recall_at_5` | `hit_at_5` | `mrr` | `ndcg_at_5` |
| --- | --- | ---: | ---: | ---: | ---: |
| `all_eligible` (`250`) | `factcg_zeroshot_top40` | -0.0007 `[-0.0073, +0.0031]` | +0.0000 `[-0.0147, +0.0091]` | -0.0001 `[-0.0014, +0.0006]` | -0.0002 `[-0.0040, +0.0017]` |
| `all_eligible` (`250`) | `deberta_nli_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_fast_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | -0.0000 `[-0.0002, +0.0001]` | +0.0000 `[+0.0000, +0.0000]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_qwen38_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0001 `[+0.0000, +0.0002]` | +0.0000 `[+0.0000, +0.0000]` |
| `all_eligible` (`250`) | `two_layer_evprior_nli_qwen2m_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | -0.0000 `[-0.0001, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `factcg_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | -0.0003 `[-0.0011, +0.0003]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `deberta_nli_zeroshot_top40` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_fast_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0001]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_qwen38_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |
| `mv94_b2_74_slice` (`74`) | `two_layer_evprior_nli_qwen2m_oof` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` | +0.0000 `[+0.0000, +0.0000]` |

`deberta_nli_zeroshot_top40` holds no FactCG feature and is zero everywhere, as the integrity check requires.

### MV-121, all three comparisons

| Comparison | Arm | `delta_pr_auc` | `delta_recall_at_1ff` |
| --- | --- | ---: | ---: |
| `inference_template_minus_audited_inputs` | `nli_relocation_funnel_oof` | -0.0298 `[-0.0449, -0.0032]` **below** | -0.0122 `[-0.0505, +0.0335]` |
| `inference_template_minus_audited_inputs` | `two_layer_mv102_nli_fast_oof` | -0.0177 `[-0.0240, -0.0022]` **below** | -0.0203 `[-0.0442, +0.0109]` |
| `inference_template_minus_audited_inputs` | `two_layer_mv108_qwen2m_nli_oof` | -0.0090 `[-0.0217, +0.0040]` | -0.0244 `[-0.0736, +0.0175]` |
| `inference_template_minus_audited_inputs` | `two_layer_mv111_combined_nli_oof` | -0.0116 `[-0.0211, +0.0006]` | -0.0325 `[-0.0867, +0.0043]` |
| `training_template_minus_audited_inputs` | `nli_relocation_funnel_oof` | -0.0297 `[-0.0448, -0.0029]` **below** | -0.0122 `[-0.0500, +0.0371]` |
| `training_template_minus_audited_inputs` | `two_layer_mv102_nli_fast_oof` | -0.0173 `[-0.0241, -0.0024]` **below** | -0.0203 `[-0.0456, +0.0089]` |
| `training_template_minus_audited_inputs` | `two_layer_mv108_qwen2m_nli_oof` | -0.0090 `[-0.0223, +0.0037]` | -0.0244 `[-0.0753, +0.0174]` |
| `training_template_minus_audited_inputs` | `two_layer_mv111_combined_nli_oof` | -0.0113 `[-0.0207, +0.0005]` | -0.0366 `[-0.0942, +0.0065]` |
| `inference_template_minus_training_template` | `nli_relocation_funnel_oof` | -0.0001 `[-0.0028, +0.0015]` | +0.0000 `[+0.0000, +0.0000]` |
| `inference_template_minus_training_template` | `two_layer_mv102_nli_fast_oof` | -0.0003 `[-0.0010, +0.0002]` | +0.0000 `[+0.0000, +0.0000]` |
| `inference_template_minus_training_template` | `two_layer_mv108_qwen2m_nli_oof` | +0.0000 `[-0.0002, +0.0004]` | +0.0000 `[+0.0000, +0.0000]` |
| `inference_template_minus_training_template` | `two_layer_mv111_combined_nli_oof` | -0.0003 `[-0.0015, +0.0003]` | +0.0041 `[+0.0000, +0.0129]` |

Against the audited inputs, one of the `40` MV-115 differences excludes zero for each template (`ndcg_at_5` of `two_layer_evprior_nli_qwen2m_oof`, a gain of about `0.003`), and the PR-AUC of the two MV-121 arms without LLM scores falls. Between the two templates no interval excludes zero.

## Control check, three calls

`8` entailed, `8` unrelated and `8` identical synthetic pairs, scored before any real data was opened. Scores are log-odds of the grounded class. Only the primary call can stop the run.

| Call | Median entailed | Median unrelated | Median identical | Entailed minus unrelated | Order fraction | Reading | Identical pairs |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `plain_pair` | +0.8857 | +1.5488 | +0.7900 | -0.6631 | 0.0469 | `does_not_separate` | `identical_reads_not_grounded` |
| `inference_template` | +0.7754 | -3.7812 | -0.1990 | +4.5566 | 1.0000 | `separates_entailed_from_unrelated` | `identical_reads_not_grounded` |
| `training_template` | +0.7783 | -3.7852 | -0.1991 | +4.5635 | 1.0000 | `separates_entailed_from_unrelated` | `identical_reads_not_grounded` |

- **What it shows:** label direction. Under both templates every entailed pair scores above every unrelated one. Under the plain-pair call the order is reversed for most pairs, which fits the audit finding (MV-121, M1) that those scores carry little.
- **What it does not show:** that this call is the authors' call (that rests on the source pins of Step 1), or that FactCG separates pairs in this corpus. The set is `24` pairs written for the check.
- Identical pairs read slightly below zero under both templates, so they do not read as grounded by the frozen rule. The stop rule does not use this.

## Prompts over 512 tokens, beside the verdicts

| Row | Call | Prompts | Longest | Over `512` (share) | Units touched (share) | Truncated in this call |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MV-115 (query) | `plain_pair` | 9,926 | 753 | 33 (0.33 %) | 1 of 250 (0.40 %) | 33 |
| MV-115 (query) | `inference_template` | 9,926 | 779 | 33 (0.33 %) | 1 of 250 (0.40 %) | 0 |
| MV-115 (query) | `training_template` | 9,926 | 779 | 33 (0.33 %) | 1 of 250 (0.40 %) | 0 |
| MV-121 (candidate) | `plain_pair` | 57,348 | 245 | 0 (0.00 %) | 0 of 989 (0.00 %) | 0 |
| MV-121 (candidate) | `inference_template` | 57,348 | 271 | 0 (0.00 %) | 0 of 989 (0.00 %) | 0 |
| MV-121 (candidate) | `training_template` | 57,348 | 271 | 0 (0.00 %) | 0 of 989 (0.00 %) | 0 |

- **MV-121:** the plain-pair count is `0`, so the length residual is void there.
- **MV-115:** the plain-pair count is `33`, all in one query. For those pairs the audited score saw truncated input where the new score sees the whole text. By the reading rule fixed before the run, a `change` verdict would not be attributed to the template alone. No verdict changed, but the same limit holds for MV-115's paired differences. No split is added here. An attribution claim needs a new frozen row (the plain pair at `2048` tokens); it is named as a follow-up.
- No prompt exceeds `2048` tokens, so nothing is truncated in the two template calls. `max_premise_whitespace_tokens` is `156` (MV-115) and `156` (MV-121), against `550` allowed.

## Latency and peak GPU memory

One RTX 3090, `bfloat16_autocast`. Every unit is timed after `5` warm-up units; the span is the forward passes of one unit with the copy to the card, after tokenisation. Population: all `250` queries (MV-115), all `989` candidates (MV-121).

| Row | Call | Units | Median ms | p95 ms | Mean ms | Under 250 ms | ms per pair | Peak VRAM MB | Batches closed by the token bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MV-115 | `plain_pair` | 250 | 161.79 | 342.20 | 182.21 | 83.6 % | 4.59 | 5579 | 0 of 250 |
| MV-115 | `inference_template` | 250 | 180.21 | 386.24 | 212.74 | 72.4 % | 5.36 | 5491 | 1 of 251 |
| MV-115 | `training_template` | 250 | 180.75 | 386.93 | 212.90 | 72.0 % | 5.36 | 5491 | 1 of 251 |
| MV-121 | `plain_pair` | 989 | 85.03 | 448.80 | 148.80 | 85.6 % | 2.57 | 3459 | 0 of 2266 |
| MV-121 | `inference_template` | 989 | 94.33 | 550.73 | 176.04 | 78.2 % | 3.04 | 3606 | 0 of 2266 |
| MV-121 | `training_template` | 989 | 142.72 | 715.67 | 217.23 | 73.0 % | 3.75 | 3606 | 0 of 2266 |

- The two rows' latency verdicts take the smaller of two medians. An arm that needs both models costs more: the medians add up to 370.71 ms for MV-115 and 284.61 ms for MV-121. These sums mix populations, since the DeBERTa-NLI medians are the audited ones over `50` units.
- In MV-121 the training template is timed slower than the inference template, although both have the same number of batches and the same largest batch. That is timing, not a property of the template; its cause was not investigated.
- The audited FactCG median of MV-121 (263.36 ms) was taken on the first `50` candidates, which are larger than typical ones. It is not comparable with the medians here.

## Checks of the run

| Check | Observed |
| --- | --- |
| `verify-freeze` before any other stage | `ok = true`, `files = ["freeze.json"]` |
| The three commands against the runbook | byte for byte the runbook's; `bash -n` passes |
| m4, read before `evaluate` | `device = cuda`, `NVIDIA GeForce RTX 3090`, `precision = bfloat16_autocast`, `stopped_by_control = false` |
| Parity lock, MV-115 | passed: 2,008 numeric and 41 other leaves, largest difference `1.58e-13` (allowed `1e-12`) |
| Parity lock, MV-121 | passed: 1,940 numeric and 41 other leaves, largest difference `0` (allowed `1e-12`) |
| Replay guard, MV-115 | median difference `0`, Pearson `0.99991` (allowed `0.1`, `0.99`) |
| Replay guard, MV-121, six features | largest median difference `0.00391`, lowest Pearson `0.99977` |
| Spend and model loads | `$0.00` USD, `0` requests, DeBERTa-NLI not loaded |

## How the lane ran: two sessions

- **First session.** It ran `verify-freeze` and submitted `score`. It ended at `2026-12-19T04:28:35Z` on a model usage limit while `score` was running. Its launch line named no model. Its limit message names Fable, and the model stamps in its Claude Code transcript read `claude-fable-5-2`.
- **`score` finished after that session had ended,** at `04:32:41Z`. Its exit code (`0`) and its log were kept, and the lease broker records `exit 0`. It ran once and was not run again.
- **Second session.** Claude Opus 5.5 (`claude-opus-5-5`, named on the launch line). It read `score_summary.json` for m4, ran `evaluate` once and wrote this record.
- No frozen file was changed, and nothing in the private folder was removed or moved.

Launch commands, first and second session:

```sh
claude -p --permission-mode auto -- "$(cat /work/embed-write/.agent-runs/R313/lanes/A575/task.md)" 2>&1 | tee -a /work/embed-write/.agent-runs/R313/lanes/A575/claude_run.log
claude -p --permission-mode auto --model claude-opus-5-5 -- "$(cat /work/embed-write/.agent-runs/R313/lanes/A575/task2.md)" 2>&1 | tee -a /work/embed-write/.agent-runs/R313/lanes/A575/claude_run2.log
```

## Compute leases (D-069, D-081)

| Step | Lease | Claims | Thread cap | Granted to ended (UTC) | Exit |
| --- | --- | --- | ---: | --- | ---: |
| `verify-freeze` | `4a23b78cc7` | `cpu:2` | 2 | 02:14:57 to 02:15:02 | 0 |
| `score` | `c5e44b03bb` | `gpu.3090:1`, `cpu:4` | 4 | 04:19:14 to 04:32:41 (queued from 02:15:07) | 0 |
| `evaluate` | `d95bddb53e` | `cpu:4` | 4 | 06:08:48 to 06:11:27 | 0 |

The leases of the checks at the final head are in the PR and in the lane's result file. **Model unload (D-089): not applicable.** No llama-swap model was loaded; the scorer ran in-process under its lease and ended with it.

## SHA-256 of every private artifact

Folder `/work/embed-write/output/moves/mv125-r313/`. `freeze.json` at the top is from Step 1 and unchanged. Files under `replay/` are the work folders of the six replays; their `freeze.json` files, and the unreplaced inputs of `audited_inputs`, are byte copies of the two rows' own.

| File | SHA-256 |
| --- | --- |
| `control_check.json` | `1eb5d388819123d25feed63af3f7f7ee6f25aa0e47ec61dbcfe3f8fcea781fca` |
| `factcg_rescore.npz` | `916374ae1f865f73cf624ca796ffaa1f878d8af6d2fde3bfb7091034d94bb576` |
| `freeze.json` | `09518b8445004386adfbe3fb02b5eaeb0e174897f9b2aba7b0f75758e503995f` |
| `latency_benchmark.json` | `a1fccc706a4c7983e4a93d24c18fc1bd0aeb5a5d8980463dadb6afec7d038579` |
| `replay/mv115/audited_inputs/freeze.json` | `efc6bc2b999ce50a432a4adad91d82926efe94036af3f095f6f44624869aad39` |
| `replay/mv115/audited_inputs/latency_benchmark.json` | `b362126cc3177931b9904a7d316a54567258fb7c0f4d146ba4044a5f5aa51c71` |
| `replay/mv115/audited_inputs/results.json` | `14bb94ca23c2089bf859b28174c52db981671bf2c586568bdd129c5e3effe77e` |
| `replay/mv115/audited_inputs/score_summary.json` | `b3abe3e07f80d26767615dda56ada2f794017c573e70dba9a7bbf98dbae4178f` |
| `replay/mv115/audited_inputs/zeroshot_scores.npz` | `82ec18131d142e42de16bbba7e2ce574566bd46ed64628b7711ee3cf3e038c91` |
| `replay/mv115/inference_template/freeze.json` | `efc6bc2b999ce50a432a4adad91d82926efe94036af3f095f6f44624869aad39` |
| `replay/mv115/inference_template/latency_benchmark.json` | `902b8a71fc6ac2122274f8b58701e0bc91069802d35c2f9b3086107e3553bd81` |
| `replay/mv115/inference_template/results.json` | `6117e40fe2409bc263509ceae31e1e8fa1e16b36168a3f7b1a5f4ec568e44936` |
| `replay/mv115/inference_template/score_summary.json` | `6db53a42f254d335be605376f48e2006343320cfdcdadb51b5ffe17267fdf9e0` |
| `replay/mv115/inference_template/zeroshot_scores.npz` | `5c8dc41bcb12b25df37c7347c58dce274840903118c94358be40a4a3733020aa` |
| `replay/mv115/training_template/freeze.json` | `efc6bc2b999ce50a432a4adad91d82926efe94036af3f095f6f44624869aad39` |
| `replay/mv115/training_template/latency_benchmark.json` | `34195e12876f801cea17ff1db44b3e792de28e4801f418a7b26f268fec918139` |
| `replay/mv115/training_template/results.json` | `41bfa2f8283aca1d98e1f1643967f4df0ebca69cdcdf82a75340f4cf34c6793d` |
| `replay/mv115/training_template/score_summary.json` | `4e65691eb9147343710de6f25dadfe74001a99ce6561ade096e390d0a73c1c64` |
| `replay/mv115/training_template/zeroshot_scores.npz` | `181d47b26c58de7c53fdaf909c401bef23811272c4c10f629de91ada104f906c` |
| `replay/mv121/audited_inputs/freeze.json` | `988bf2d14e426bdd0a64fb0d9f6da3f2d265c21a54a287ad48546107aafe829e` |
| `replay/mv121/audited_inputs/latency_benchmark.json` | `13c0f37ce31501163fb4117f7171c17cd37c13344515507259770ec3fc2a0ab0` |
| `replay/mv121/audited_inputs/nli_relocation_scores.npz` | `df2ca07bc360f2c400568a10350af93fad0b5c42269fdf97b0638ce80096519c` |
| `replay/mv121/audited_inputs/results.json` | `187f721728b31632883e786a850360fabf681ae9b32122ce468c06141ed90818` |
| `replay/mv121/audited_inputs/score_summary.json` | `cf2c0d9b734b75005c848bb08a6290bf3356b08a5cd7a42f1227dd7978261fa7` |
| `replay/mv121/inference_template/freeze.json` | `988bf2d14e426bdd0a64fb0d9f6da3f2d265c21a54a287ad48546107aafe829e` |
| `replay/mv121/inference_template/latency_benchmark.json` | `41a56f226930810a2d925f2d93b327935e628ca52663757acd18a911ce4b2655` |
| `replay/mv121/inference_template/nli_relocation_scores.npz` | `265c4df4604f76a568ea96322e9ff1eebb7de305173c00e5d5ab7289e74db375` |
| `replay/mv121/inference_template/results.json` | `1f4dab2063418af265d809389b454dcccd33de98daac18d17bd40f57a3b377c7` |
| `replay/mv121/training_template/freeze.json` | `988bf2d14e426bdd0a64fb0d9f6da3f2d265c21a54a287ad48546107aafe829e` |
| `replay/mv121/training_template/latency_benchmark.json` | `f304934352041d44bbde51dd468558ac41066f18cd4809ebced4f696e71507fe` |
| `replay/mv121/training_template/nli_relocation_scores.npz` | `33f36e87f88e66d8d7b072405db38ecc23d809ec7717836a12522346c49989bd` |
| `replay/mv121/training_template/results.json` | `8b369a580a961871655c1ec767d248c11467c33677b365d821b248af2c54ed99` |
| `results.json` | `abd0e3fb718b11bbdb888f789e4989fe3144e2c0e3822f6ff8cb96ba4eba189d` |
| `score_summary.json` | `4ca17fb3f95b123a4da6cf8e0b43a5d8dde34a95ffebbe007f5740f96505ec2b` |

`34` files. The MV-121 `audited_inputs` replay gives the audited `results.json` byte for byte. The MV-115 one differs from it only within the parity tolerance.

## Residuals

1. **Length in MV-115.** `33` audited scores of one query were made on truncated input. Follow-up for any attribution claim: a frozen row with the plain pair at `2048` tokens.
2. **Precision (m2).** This run uses `bfloat16` autocast; the authors' scorer uses `float32`. The effect on the scores was not measured.
3. **Chunk rule (m2).** The `550`-word rule counts whitespace tokens; the authors' chunking counts `nltk` tokens. The longest premise here has `156` whitespace tokens.
4. **Sentence re-joining.** The authors' top-level scorer splits a document into sentences and joins them with newlines before the prompt is built. That is not reproduced (D-124 item 1).
5. **No arm isolates FactCG in a two-layer model.** FactCG and DeBERTa-NLI enter those arms together, so "the negatives hold" is said of the arms as frozen.
6. **Labels.** MV-115's support labels are LLM-built and MV-121's positives are planted by code. Neither row says how FactCG would do against the expert's judgment.
7. **MV-116** calls FactCG in the same plain-pair form and is not re-scored here; its FactCG figures keep that caveat.
8. **Latency.** The sums over both models mix populations; a measured figure for both models over all units needs a new freeze.

## Audit note (planner, 2026-12-19, after the D-023 audit of PR #1658)

The record above is the audited text, unchanged. The independent audit (`claude-opus-5-5`, `ready-with-nits`, `issuecomment-7862348729`) recomputed `1,254` cells with its own code without a mismatch and asks for three additions. The figures of item 1 are the auditor's and post hoc; no rule was frozen for them.

1. **Chance level (M1).** Five random picks from the same pools give `Recall@5` `0.1133`. FactCG alone in the published format is `+0.0077` `[-0.0451, +0.0501]` against that, and the audited plain-pair call was below it (`-0.0446` `[-0.0695, -0.0236]`). The rise from `0.0687` to `0.1210` is therefore a rise from below chance to chance.
2. **Losses (m1).** With the inference template these intervals lie below zero as well, and did not before: the fast arm against Stage 1 (PR-AUC `-0.0386`, recall at one false flag `-0.0528`); MV-111 plus the features against MV-111, recall at one false flag `-0.0650` `[-0.1265, -0.0168]`; MV-108 plus the features against MV-111, PR-AUC `-0.0224` `[-0.0431, -0.0026]`.
3. **Two caveats of MV-121's audit (m2).** The paragraph hit of `0.3768` equals chance (`0.3742`), and `23` of the `24` documents carry items.
