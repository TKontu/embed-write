# MV-119 · D-112 `G-07.2` Option A Symmetric Top-40 + Section-Heading Listwise Local-LLM Support Retrieval Rescue: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 243, D-115; Option A symmetric amendment) executed 100% offline/locally at **`$0.00` USD** cloud spend. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, is **unwired in product code by design**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, `/work/embed-write/output/moves/mv119-r313/freeze.json`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-119` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A556` (2026-12-17), executing the D-034-approved Option A symmetric Step-1 freeze (`PR #1629`, merge `2e4b4d067a750a691aef9ade04962c36f805c8f4`).
- **Basis & population:** `6,037` eval sentences across `24` non-MV-33 discovery documents (`5` verbatim `MV-84` folds) aligned 1:1 with D-023-audited `mv84` and `MV-104`/`MV-110`/`MV-112`, with `250` `all_eligible` grounded claim+evidence paragraphs (`74` in the exact `MV-94` `B2` slice) and `9,926` top-40 candidates (`<= 40` candidates/query, `Recall@40 = 0.8900` on `all_eligible`, `0.9392` on `mv94_b2_74_slice`; deterministic per-query shuffled presentation `random.Random(119001 + query_idx)`; `0` position/distance/paragraph-index/section-id features used by any retriever, prompt, reranker, or two-layer fusion).
- **Option A format-symmetry & prompt-budget audit (`context_symmetry_audit`):**
  - `n_candidates_total = 9,926` (`344` in `query_para_key`, `9,582` in other paragraphs).
  - `n_candidates_with_neighbor_context = 0`, `has_neighbor_context_all_false = true`, `format_template_identical_across_query_and_other_paras = true`, `zero_position_or_id_leaks = true`.
  - Sanitized section-heading `'General'` fallback: `65 / 9,926` (`0.6548%`; `0 / 344` in `query_para_key`, `65 / 9,582` in other paragraphs).
  - Prompt character length across all `250` queries: `min = 4,073`, `median = 9,576`, `mean = 9,560.2`, `p95 = 11,455`, `max = 16,462` vs `PROMPT_MAX_CHARS = 32,000` (`0` queries over cap; `15,538` chars of headroom).
- **Parity locks (`<= 1e-12`):** Verified at `max_abs_diff = 0.0` across all `3` upstream references (`MV-104`: `2/2` checks; `MV-110`: `12/12` checks; `MV-112`: `4/4` checks).
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED = 119100` on `all_eligible`, `BOOT_SEED + 1000 = 120100` on `mv94_b2_74_slice`, linear quantiles `[0.025, 0.975]`; `valid_draws = 2,000` on every `all_eligible` metric/delta and `>= 1,995 / 2,000` on `mv94_b2_74_slice` including `ranks_21_to_40_recovery_rate` where `8` queries carry rank 21–40 positives).
- **Local LLM execution & cost:** `qwen4_35b` (`qwen4-35b-a3b-iq4`, `max_tokens = 16384`, `smoke_ok = true`, `252` requests, `250/250` OK, `0` failed/HTTP/schema/parse/truncation errors) and `qwen38_27b` (`qwen3.8-27b-hq`, `max_tokens = 8192`, `smoke_ok = true`, `252` requests, `250/250` OK, `0` failed/HTTP/schema/parse/truncation errors) at `temperature = 0.0` via `$GQ_MODEL`, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv119-r313/` (`7` files: `freeze.json` + `6` Step-2 artifacts).

## Pre-Registered Verdicts (All 3 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_2_ctx40_rescue_bar_verdict` | **`no_gain_over_mv110_and_mv112`** | Max primary `Recall@5 = 0.6773` `[0.6167, 0.7476]` (`two_layer_ctx40_qwen38_oof`, `< 0.80`) on `all_eligible`; no primary arm achieves `delta_recall_at_5.ci_lo > 0.0` vs either `mv110_two_layer_evprior_qwen38_oof` (`0.6863`; best primary delta `-0.0090` `[-0.0388, +0.0179]`) or `mv112_two_layer_evprior_xenc_qwen2m_oof` (`0.6930`; best primary delta `-0.0157` `[-0.0348, +0.0218]`) | Neither `rescues_g07_2_bar` (`Recall@5 >= 0.80` AND `ci_lo >= 0.75`) nor `beats_mv110_and_mv112_below_bar` (`delta_recall_at_5.ci_lo > 0.0` vs BOTH `MV-110` and `MV-112`) holds for any of the `6` primary arms on `all_eligible` |
| `g07_2_ctx40_vs_bare_top20_verdict` | **`ctx40_neutral_or_worse_than_bare_top20`** | `ctx40_rerank_2m_qwen - mv110_evprior_rerank_2m_qwen`: `Δ Recall@5 = +0.0073` `[-0.0217, +0.0449]` (`ci_lo = -0.0217 <= 0.0`), `Δ Hit@5 = -0.0040`, `Δ MRR = -0.0125`, `Δ NDCG@5 = -0.0028` on `all_eligible` | Pre-registered comparison `ctx40_rerank_2m_qwen - mv110_evprior_rerank_2m_qwen` does not have `delta_recall_at_5.ci_lo > 0.0` on `all_eligible` |
| `g07_2_ctx40_b2_slice_verdict` | **`b2_slice_below_g07_2_bar`** | Max primary `Recall@5 = 0.7568` `[0.6379, 0.8667]` (`ctx40_rerank_2m_qwen`, `< 0.80`) on `mv94_b2_74_slice` (diagnostic `two_layer_ctx40_plus_mv110_2m_oof = 0.7601` `[0.6639, 0.8472]`, also `< 0.80`) | No primary arm clears `Recall@5 >= 0.80` on `mv94_b2_74_slice` |

## Slice 1: `all_eligible` (`n_queries = 250`, `24` docs, `2,000` bootstrap draws)

### All 12 Arms (`5` Baselines + `6` Primary `ctx40` Arms + `1` Diagnostic Arm)

| Arm | Group / Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@40` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) | `ranks_21_to_40_recovery_rate` (RO diag., `29` pos / `26` q) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Baseline (Stage-1 OOF L2-logistic) | 0.6140 `[0.5171, 0.6968]` | 0.7160 `[0.6168, 0.8177]` | 0.2797 `[0.2340, 0.3540]` | 0.8900 `[0.8636, 0.9301]` | 0.5115 `[0.4484, 0.6015]` | 0.4891 `[0.4146, 0.5679]` | 0.4368 `[0.3437, 0.5617]` | 0.0000 `[0.0000, 0.0000]` (`0/29`) |
| `mv110_evprior_rerank_2m_qwen` | Baseline (`MV-110` top-20 2m Borda) | 0.6680 `[0.6229, 0.7285]` | 0.7680 `[0.7046, 0.8456]` | 0.3173 `[0.2581, 0.3874]` | 0.8900 `[0.8627, 0.9325]` | 0.5606 `[0.5068, 0.6384]` | 0.5437 `[0.4913, 0.6105]` | 0.5616 `[0.4744, 0.6957]` | 0.0000 `[0.0000, 0.0000]` (`0/29`) |
| `mv110_two_layer_evprior_qwen38_oof` | Baseline (`MV-110` top-20 two-layer `qwen38`) | 0.6863 `[0.6420, 0.7451]` | 0.7880 `[0.7171, 0.8578]` | 0.3380 `[0.2861, 0.3988]` | 0.8900 `[0.8632, 0.9308]` | 0.5758 `[0.5148, 0.6484]` | 0.5616 `[0.5082, 0.6263]` | 0.5544 `[0.4774, 0.6678]` | 0.0000 `[0.0000, 0.0000]` (`0/29`) |
| `mv110_two_layer_evprior_2m_oof` | Baseline (`MV-110` top-20 two-layer 2m) | 0.6837 `[0.6334, 0.7500]` | 0.7800 `[0.7135, 0.8625]` | 0.3327 `[0.2860, 0.3887]` | 0.8900 `[0.8631, 0.9324]` | 0.5747 `[0.5223, 0.6421]` | 0.5605 `[0.5107, 0.6241]` | 0.5552 `[0.4692, 0.6714]` | 0.0000 `[0.0000, 0.0000]` (`0/29`) |
| `mv112_two_layer_evprior_xenc_qwen2m_oof` | Baseline (`MV-112` xenc + `MV-110` 2m OOF) | 0.6930 `[0.6336, 0.7492]` | 0.7920 `[0.7260, 0.8625]` | 0.3323 `[0.2882, 0.3922]` | 0.8900 `[0.8630, 0.9318]` | 0.5697 `[0.5125, 0.6401]` | 0.5612 `[0.5105, 0.6255]` | 0.5568 `[0.4713, 0.6835]` | 0.0000 `[0.0000, 0.0000]` (`0/29`) |
| `ctx40_rerank_qwen4_35b` | Primary (top-40 rerank, `qwen4_35b`) | 0.6593 `[0.6028, 0.7302]` | 0.7480 `[0.6697, 0.8313]` | 0.2817 `[0.2318, 0.3406]` | 0.8900 `[0.8623, 0.9275]` | 0.5385 `[0.4727, 0.6180]` | 0.5267 `[0.4683, 0.6002]` | 0.5928 `[0.4948, 0.7173]` | 0.5172 `[0.3750, 0.7333]` (`15/29`) |
| `ctx40_rerank_qwen38_27b` | Primary (top-40 rerank, `qwen38_27b`) | 0.6533 `[0.6042, 0.7237]` | 0.7440 `[0.6825, 0.8326]` | 0.2980 `[0.2548, 0.3682]` | 0.8900 `[0.8635, 0.9312]` | 0.5354 `[0.4800, 0.6175]` | 0.5244 `[0.4741, 0.6166]` | 0.6008 `[0.5134, 0.7360]` | 0.5172 `[0.3913, 0.7143]` (`15/29`) |
| `ctx40_rerank_2m_qwen` | Primary (top-40 2-model Borda) | 0.6753 `[0.6190, 0.7504]` | 0.7640 `[0.6947, 0.8421]` | 0.2980 `[0.2491, 0.3716]` | 0.8900 `[0.8629, 0.9310]` | 0.5481 `[0.4874, 0.6367]` | 0.5409 `[0.4902, 0.6235]` | 0.5960 `[0.5006, 0.7216]` | 0.4483 `[0.3158, 0.6429]` (`13/29`) |
| `two_layer_ctx40_qwen4_oof` | Primary (two-layer 5-fold OOF `qwen4`) | 0.6753 `[0.6171, 0.7505]` | 0.7600 `[0.6806, 0.8427]` | 0.3177 `[0.2526, 0.3858]` | 0.8900 `[0.8636, 0.9282]` | 0.5683 `[0.4955, 0.6603]` | 0.5540 `[0.4886, 0.6445]` | 0.5936 `[0.4991, 0.7246]` | 0.4828 `[0.3043, 0.7143]` (`14/29`) |
| `two_layer_ctx40_qwen38_oof` | Primary (two-layer 5-fold OOF `qwen38`) | 0.6773 `[0.6167, 0.7476]` | 0.7680 `[0.7007, 0.8472]` | 0.3290 `[0.2706, 0.3935]` | 0.8900 `[0.8603, 0.9339]` | 0.5660 `[0.4999, 0.6449]` | 0.5542 `[0.4932, 0.6271]` | 0.6024 `[0.5131, 0.7402]` | 0.5172 `[0.4000, 0.7059]` (`15/29`) |
| `two_layer_ctx40_2m_oof` | Primary (two-layer 5-fold OOF 2m) | 0.6763 `[0.6272, 0.7394]` | 0.7640 `[0.6974, 0.8348]` | 0.3253 `[0.2660, 0.3878]` | 0.8900 `[0.8633, 0.9327]` | 0.5691 `[0.5033, 0.6571]` | 0.5565 `[0.4938, 0.6364]` | 0.6072 `[0.5117, 0.7437]` | 0.5172 `[0.4000, 0.7059]` (`15/29`) |
| `two_layer_ctx40_plus_mv110_2m_oof` | Diagnostic (two-layer `ctx40` + `MV-110` 2m OOF) | 0.6913 `[0.6425, 0.7593]` | 0.7920 `[0.7366, 0.8663]` | 0.3173 `[0.2677, 0.3750]` | 0.8900 `[0.8626, 0.9297]` | 0.5722 `[0.5180, 0.6434]` | 0.5647 `[0.5142, 0.6355]` | 0.5912 `[0.4974, 0.7226]` | 0.0690 `[0.0000, 0.2402]` (`2/29`) |

### Paired Deltas on `all_eligible` (`n_queries = 250`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `ctx40_rerank_qwen4_35b_minus_mv104_evprior_oof` | +0.0453 `[-0.0159, +0.1113]` | +0.0320 `[-0.0328, +0.0996]` | +0.0270 `[-0.0364, +0.0800]` | +0.0376 `[-0.0293, +0.1014]` |
| `ctx40_rerank_qwen4_35b_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0270 `[-0.0669, +0.0153]` | -0.0400 `[-0.0800, -0.0087]` | -0.0373 `[-0.0654, -0.0083]` | -0.0349 `[-0.0624, +0.0003]` |
| `ctx40_rerank_qwen4_35b_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0337 `[-0.0619, +0.0120]` | -0.0440 `[-0.0712, -0.0135]` | -0.0313 `[-0.0578, -0.0086]` | -0.0345 `[-0.0537, -0.0053]` |
| `ctx40_rerank_qwen38_27b_minus_mv104_evprior_oof` | +0.0393 `[-0.0235, +0.1151]` | +0.0280 `[-0.0350, +0.1067]` | +0.0239 `[-0.0382, +0.0861]` | +0.0353 `[-0.0286, +0.1010]` |
| `ctx40_rerank_qwen38_27b_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0330 `[-0.0549, +0.0000]` | -0.0440 `[-0.0680, -0.0160]` | -0.0404 `[-0.0678, +0.0005]` | -0.0373 `[-0.0619, +0.0009]` |
| `ctx40_rerank_qwen38_27b_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0397 `[-0.0632, +0.0052]` | -0.0480 `[-0.0651, -0.0101]` | -0.0343 `[-0.0567, +0.0002]` | -0.0368 `[-0.0592, +0.0003]` |
| `ctx40_rerank_2m_qwen_minus_mv104_evprior_oof` | +0.0613 `[+0.0053, +0.1297]` | +0.0480 `[-0.0154, +0.1196]` | +0.0367 `[-0.0232, +0.0959]` | +0.0518 `[-0.0088, +0.1153]` |
| `ctx40_rerank_2m_qwen_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0110 `[-0.0413, +0.0256]` | -0.0240 `[-0.0542, +0.0000]` | -0.0277 `[-0.0560, +0.0144]` | -0.0207 `[-0.0479, +0.0200]` |
| `ctx40_rerank_2m_qwen_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0177 `[-0.0383, +0.0245]` | -0.0280 `[-0.0371, -0.0116]` | -0.0216 `[-0.0445, +0.0104]` | -0.0203 `[-0.0399, +0.0160]` |
| `two_layer_ctx40_qwen4_oof_minus_mv104_evprior_oof` | +0.0613 `[-0.0021, +0.1377]` | +0.0440 `[-0.0230, +0.1105]` | +0.0568 `[-0.0091, +0.1056]` | +0.0649 `[+0.0029, +0.1264]` |
| `two_layer_ctx40_qwen4_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0110 `[-0.0462, +0.0240]` | -0.0280 `[-0.0650, +0.0000]` | -0.0075 `[-0.0350, +0.0176]` | -0.0077 `[-0.0358, +0.0227]` |
| `two_layer_ctx40_qwen4_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0177 `[-0.0471, +0.0271]` | -0.0320 `[-0.0649, +0.0000]` | -0.0014 `[-0.0273, +0.0244]` | -0.0072 `[-0.0280, +0.0230]` |
| `two_layer_ctx40_qwen38_oof_minus_mv104_evprior_oof` | +0.0633 `[+0.0124, +0.1229]` | +0.0520 `[-0.0078, +0.1222]` | +0.0546 `[-0.0107, +0.1039]` | +0.0651 `[+0.0050, +0.1197]` |
| `two_layer_ctx40_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0090 `[-0.0388, +0.0179]` | -0.0200 `[-0.0478, +0.0000]` | -0.0098 `[-0.0337, +0.0186]` | -0.0074 `[-0.0364, +0.0207]` |
| `two_layer_ctx40_qwen38_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0157 `[-0.0348, +0.0218]` | -0.0240 `[-0.0435, +0.0000]` | -0.0037 `[-0.0295, +0.0180]` | -0.0070 `[-0.0296, +0.0230]` |
| `two_layer_ctx40_2m_oof_minus_mv104_evprior_oof` | +0.0623 `[-0.0024, +0.1343]` | +0.0480 `[-0.0185, +0.1256]` | +0.0576 `[-0.0117, +0.1127]` | +0.0675 `[-0.0026, +0.1244]` |
| `two_layer_ctx40_2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0100 `[-0.0433, +0.0227]` | -0.0240 `[-0.0561, +0.0000]` | -0.0067 `[-0.0336, +0.0240]` | -0.0051 `[-0.0334, +0.0239]` |
| `two_layer_ctx40_2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0167 `[-0.0393, +0.0177]` | -0.0280 `[-0.0441, -0.0116]` | -0.0006 `[-0.0268, +0.0243]` | -0.0046 `[-0.0235, +0.0206]` |
| `two_layer_ctx40_plus_mv110_2m_oof_minus_mv104_evprior_oof` | +0.0773 `[+0.0202, +0.1380]` | +0.0760 `[+0.0118, +0.1482]` | +0.0607 `[+0.0003, +0.1175]` | +0.0756 `[+0.0169, +0.1286]` |
| `two_layer_ctx40_plus_mv110_2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | +0.0050 `[-0.0238, +0.0455]` | +0.0040 `[-0.0236, +0.0431]` | -0.0036 `[-0.0222, +0.0149]` | +0.0030 `[-0.0164, +0.0284]` |
| `two_layer_ctx40_plus_mv110_2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0017 `[-0.0305, +0.0410]` | +0.0000 `[-0.0182, +0.0319]` | +0.0025 `[-0.0141, +0.0150]` | +0.0035 `[-0.0112, +0.0281]` |
| `ctx40_rerank_2m_qwen_minus_mv110_evprior_rerank_2m_qwen` | +0.0073 `[-0.0217, +0.0449]` | -0.0040 `[-0.0316, +0.0197]` | -0.0125 `[-0.0366, +0.0171]` | -0.0028 `[-0.0212, +0.0262]` |
| `two_layer_ctx40_2m_oof_minus_ctx40_rerank_2m_qwen` | +0.0010 `[-0.0256, +0.0151]` | +0.0000 `[-0.0244, +0.0138]` | +0.0210 `[+0.0016, +0.0358]` | +0.0157 `[-0.0047, +0.0274]` |

## Slice 2: `mv94_b2_74_slice` (`n_queries = 74`, `24` docs, `2,000` bootstrap draws)

### All 12 Arms

| Arm | Group / Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@40` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) | `ranks_21_to_40_recovery_rate` (RO diag., `10` pos / `8` q) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Baseline (Stage-1 OOF L2-logistic) | 0.6881 `[0.6085, 0.7727]` | 0.7973 `[0.7125, 0.8816]` | 0.4088 `[0.3086, 0.5022]` | 0.9392 `[0.8961, 0.9807]` | 0.6181 `[0.5154, 0.7195]` | 0.5909 `[0.4960, 0.6828]` | 0.5216 `[0.4310, 0.6344]` | 0.0000 `[0.0000, 0.0000]` (`0/10`) |
| `mv110_evprior_rerank_2m_qwen` | Baseline (`MV-110` top-20 2m Borda) | 0.7309 `[0.6373, 0.8120]` | 0.8514 `[0.7538, 0.9271]` | 0.3727 `[0.2660, 0.4772]` | 0.9392 `[0.8947, 0.9798]` | 0.6219 `[0.5155, 0.7164]` | 0.6044 `[0.5127, 0.6945]` | 0.6189 `[0.5133, 0.7344]` | 0.0000 `[0.0000, 0.0000]` (`0/10`) |
| `mv110_two_layer_evprior_qwen38_oof` | Baseline (`MV-110` top-20 two-layer `qwen38`) | 0.7410 `[0.6232, 0.8415]` | 0.8514 `[0.7262, 0.9460]` | 0.4178 `[0.3210, 0.5090]` | 0.9392 `[0.8965, 0.9810]` | 0.6597 `[0.5512, 0.7553]` | 0.6348 `[0.5264, 0.7304]` | 0.6135 `[0.5081, 0.7343]` | 0.0000 `[0.0000, 0.0000]` (`0/10`) |
| `mv110_two_layer_evprior_2m_oof` | Baseline (`MV-110` top-20 two-layer 2m) | 0.7320 `[0.6333, 0.8202]` | 0.8378 `[0.7375, 0.9254]` | 0.3874 `[0.2885, 0.4816]` | 0.9392 `[0.8971, 0.9808]` | 0.6407 `[0.5403, 0.7238]` | 0.6178 `[0.5185, 0.7058]` | 0.6027 `[0.4952, 0.7257]` | 0.0000 `[0.0000, 0.0000]` (`0/10`) |
| `mv112_two_layer_evprior_xenc_qwen2m_oof` | Baseline (`MV-112` xenc + `MV-110` 2m OOF) | 0.7173 `[0.6032, 0.8187]` | 0.8243 `[0.7000, 0.9211]` | 0.3739 `[0.2639, 0.4849]` | 0.9392 `[0.8953, 0.9808]` | 0.6308 `[0.5282, 0.7236]` | 0.6065 `[0.4937, 0.7010]` | 0.6081 `[0.5083, 0.7177]` | 0.0000 `[0.0000, 0.0000]` (`0/10`) |
| `ctx40_rerank_qwen4_35b` | Primary (top-40 rerank, `qwen4_35b`) | 0.7264 `[0.6032, 0.8307]` | 0.7973 `[0.6730, 0.9000]` | 0.2894 `[0.1761, 0.4043]` | 0.9392 `[0.8937, 0.9795]` | 0.5818 `[0.4635, 0.6900]` | 0.5781 `[0.4650, 0.6802]` | 0.6784 `[0.5750, 0.7927]` | 0.6000 `[0.2500, 1.0000]` (`6/10`) |
| `ctx40_rerank_qwen38_27b` | Primary (top-40 rerank, `qwen38_27b`) | 0.7185 `[0.5968, 0.8298]` | 0.8108 `[0.6849, 0.9059]` | 0.3468 `[0.2359, 0.4463]` | 0.9392 `[0.8944, 0.9797]` | 0.5971 `[0.4858, 0.6916]` | 0.5916 `[0.4674, 0.6936]` | 0.6757 `[0.5710, 0.7943]` | 0.5000 `[0.1429, 1.0000]` (`5/10`) |
| `ctx40_rerank_2m_qwen` | Primary (top-40 2-model Borda) | 0.7568 `[0.6379, 0.8667]` | 0.8243 `[0.7000, 0.9250]` | 0.3367 `[0.2253, 0.4425]` | 0.9392 `[0.8961, 0.9804]` | 0.6057 `[0.4931, 0.7019]` | 0.6094 `[0.4925, 0.7098]` | 0.6676 `[0.5671, 0.7769]` | 0.5000 `[0.1250, 1.0000]` (`5/10`) |
| `two_layer_ctx40_qwen4_oof` | Primary (two-layer 5-fold OOF `qwen4`) | 0.7399 `[0.6282, 0.8412]` | 0.8108 `[0.7000, 0.9077]` | 0.3705 `[0.2538, 0.4890]` | 0.9392 `[0.8946, 0.9786]` | 0.6388 `[0.5171, 0.7527]` | 0.6278 `[0.5114, 0.7310]` | 0.6757 `[0.5705, 0.7800]` | 0.6000 `[0.2500, 1.0000]` (`6/10`) |
| `two_layer_ctx40_qwen38_oof` | Primary (two-layer 5-fold OOF `qwen38`) | 0.7387 `[0.6174, 0.8378]` | 0.8243 `[0.7000, 0.9178]` | 0.3975 `[0.2870, 0.4935]` | 0.9392 `[0.8944, 0.9792]` | 0.6372 `[0.5205, 0.7294]` | 0.6279 `[0.5060, 0.7233]` | 0.6784 `[0.5753, 0.7897]` | 0.5000 `[0.1429, 1.0000]` (`5/10`) |
| `two_layer_ctx40_2m_oof` | Primary (two-layer 5-fold OOF 2m) | 0.7173 `[0.5948, 0.8169]` | 0.7838 `[0.6719, 0.8784]` | 0.3570 `[0.2472, 0.4637]` | 0.9392 `[0.8932, 0.9801]` | 0.6231 `[0.5124, 0.7199]` | 0.6081 `[0.4907, 0.7042]` | 0.6811 `[0.5726, 0.7940]` | 0.5000 `[0.1250, 1.0000]` (`5/10`) |
| `two_layer_ctx40_plus_mv110_2m_oof` | Diagnostic (two-layer `ctx40` + `MV-110` 2m OOF) | 0.7601 `[0.6639, 0.8472]` | 0.8649 `[0.7741, 0.9437]` | 0.3840 `[0.2708, 0.4758]` | 0.9392 `[0.8955, 0.9805]` | 0.6533 `[0.5465, 0.7392]` | 0.6411 `[0.5382, 0.7250]` | 0.6649 `[0.5620, 0.7758]` | 0.1000 `[0.0000, 0.4528]` (`1/10`) |

### Paired Deltas on `mv94_b2_74_slice` (`n_queries = 74`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `ctx40_rerank_qwen4_35b_minus_mv104_evprior_oof` | +0.0383 `[-0.0458, +0.1182]` | +0.0000 `[-0.0656, +0.0633]` | -0.0363 `[-0.1545, +0.0737]` | -0.0129 `[-0.1184, +0.0982]` |
| `ctx40_rerank_qwen4_35b_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0146 `[-0.0804, +0.0454]` | -0.0541 `[-0.1129, +0.0000]` | -0.0779 `[-0.1468, -0.0160]` | -0.0568 `[-0.1122, -0.0048]` |
| `ctx40_rerank_qwen4_35b_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0090 `[-0.0546, +0.0657]` | -0.0270 `[-0.0800, +0.0244]` | -0.0490 `[-0.1055, +0.0002]` | -0.0285 `[-0.0776, +0.0161]` |
| `ctx40_rerank_qwen38_27b_minus_mv104_evprior_oof` | +0.0304 `[-0.0688, +0.1157]` | +0.0135 `[-0.0635, +0.0778]` | -0.0210 `[-0.1567, +0.1047]` | +0.0006 `[-0.1258, +0.1161]` |
| `ctx40_rerank_qwen38_27b_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0225 `[-0.0763, +0.0249]` | -0.0405 `[-0.0875, +0.0000]` | -0.0626 `[-0.1362, +0.0005]` | -0.0433 `[-0.1106, +0.0177]` |
| `ctx40_rerank_qwen38_27b_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0011 `[-0.0474, +0.0407]` | -0.0135 `[-0.0476, +0.0000]` | -0.0337 `[-0.0958, +0.0174]` | -0.0149 `[-0.0761, +0.0398]` |
| `ctx40_rerank_2m_qwen_minus_mv104_evprior_oof` | +0.0687 `[-0.0158, +0.1484]` | +0.0270 `[-0.0405, +0.0870]` | -0.0124 `[-0.1315, +0.0976]` | +0.0184 `[-0.0956, +0.1234]` |
| `ctx40_rerank_2m_qwen_minus_mv110_two_layer_evprior_qwen38_oof` | +0.0158 `[-0.0278, +0.0556]` | -0.0270 `[-0.0645, +0.0000]` | -0.0540 `[-0.1156, +0.0007]` | -0.0255 `[-0.0800, +0.0210]` |
| `ctx40_rerank_2m_qwen_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0394 `[+0.0123, +0.0709]` | +0.0000 `[+0.0000, +0.0000]` | -0.0251 `[-0.0802, +0.0217]` | +0.0029 `[-0.0483, +0.0458]` |
| `two_layer_ctx40_qwen4_oof_minus_mv104_evprior_oof` | +0.0518 `[-0.0289, +0.1226]` | +0.0135 `[-0.0610, +0.0789]` | +0.0207 `[-0.0916, +0.1236]` | +0.0368 `[-0.0701, +0.1296]` |
| `two_layer_ctx40_qwen4_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0011 `[-0.0648, +0.0549]` | -0.0405 `[-0.0933, +0.0137]` | -0.0209 `[-0.0647, +0.0195]` | -0.0071 `[-0.0472, +0.0321]` |
| `two_layer_ctx40_qwen4_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0225 `[-0.0448, +0.0847]` | -0.0135 `[-0.0723, +0.0448]` | +0.0080 `[-0.0453, +0.0612]` | +0.0212 `[-0.0288, +0.0657]` |
| `two_layer_ctx40_qwen38_oof_minus_mv104_evprior_oof` | +0.0507 `[-0.0417, +0.1368]` | +0.0270 `[-0.0526, +0.0938]` | +0.0191 `[-0.0899, +0.1186]` | +0.0369 `[-0.0790, +0.1343]` |
| `two_layer_ctx40_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0023 `[-0.0472, +0.0349]` | -0.0270 `[-0.0725, +0.0000]` | -0.0225 `[-0.0784, +0.0179]` | -0.0070 `[-0.0615, +0.0342]` |
| `two_layer_ctx40_qwen38_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0214 `[-0.0275, +0.0657]` | +0.0000 `[-0.0417, +0.0366]` | +0.0064 `[-0.0616, +0.0624]` | +0.0213 `[-0.0417, +0.0690]` |
| `two_layer_ctx40_2m_oof_minus_mv104_evprior_oof` | +0.0293 `[-0.0647, +0.1157]` | -0.0135 `[-0.0857, +0.0544]` | +0.0050 `[-0.0989, +0.1028]` | +0.0171 `[-0.0925, +0.1118]` |
| `two_layer_ctx40_2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0236 `[-0.0788, +0.0278]` | -0.0676 `[-0.1205, -0.0172]` | -0.0366 `[-0.0924, +0.0064]` | -0.0268 `[-0.0801, +0.0167]` |
| `two_layer_ctx40_2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0000 `[-0.0551, +0.0444]` | -0.0405 `[-0.0909, +0.0000]` | -0.0076 `[-0.0724, +0.0477]` | +0.0016 `[-0.0507, +0.0467]` |
| `two_layer_ctx40_plus_mv110_2m_oof_minus_mv104_evprior_oof` | +0.0721 `[+0.0034, +0.1321]` | +0.0676 `[+0.0130, +0.1250]` | +0.0352 `[-0.0701, +0.1340]` | +0.0502 `[-0.0454, +0.1299]` |
| `two_layer_ctx40_plus_mv110_2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | +0.0191 `[-0.0068, +0.0549]` | +0.0135 `[-0.0303, +0.0588]` | -0.0064 `[-0.0548, +0.0229]` | +0.0063 `[-0.0264, +0.0318]` |
| `two_layer_ctx40_plus_mv110_2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0428 `[+0.0099, +0.0815]` | +0.0405 `[+0.0000, +0.0833]` | +0.0225 `[-0.0369, +0.0722]` | +0.0346 `[-0.0069, +0.0691]` |
| `ctx40_rerank_2m_qwen_minus_mv110_evprior_rerank_2m_qwen` | +0.0259 `[-0.0346, +0.0905]` | -0.0270 `[-0.0769, +0.0256]` | -0.0163 `[-0.0793, +0.0399]` | +0.0050 `[-0.0567, +0.0634]` |
| `two_layer_ctx40_2m_oof_minus_ctx40_rerank_2m_qwen` | -0.0394 `[-0.0822, -0.0077]` | -0.0405 `[-0.0896, +0.0000]` | +0.0175 `[-0.0276, +0.0642]` | -0.0013 `[-0.0390, +0.0382]` |

## Diagnostic Summary

- **Rank 21–40 recovery is real, but top-40 listwise dilution offsets it on `all_eligible`:** Widening the listwise reranking pool from `MV-110`'s top-20 (`Recall@20 = 0.8197`) to `MV-112`'s exact top-40 (`Recall@40 = 0.8900`) with symmetric sanitized section headings recovered `13–15 / 29` (`44.8%–51.7%`) of Stage-1 rank 21–40 positives into top-5 across the `6` primary arms on `all_eligible` (and `5–6 / 10` = `50.0%–60.0%` on `mv94_b2_74_slice`). However, scoring `40` candidates in a single listwise prompt also introduced slightly more competition against top-20 positives, leaving `all_eligible` `Recall@5` peaked at `0.6773` `[0.6167, 0.7476]` (`two_layer_ctx40_qwen38_oof`) — a reliable gain over Stage-1 `mv104_evprior_oof` (`+0.0633` `[+0.0124, +0.1229]`), but statistically indistinguishable from or slightly below `MV-110` (`0.6863`, delta `-0.0090` `[-0.0388, +0.0179]`) and `MV-112` (`0.6930`, delta `-0.0157` `[-0.0348, +0.0218]`).
- **Bare top-20 vs symmetric `ctx40` rerank-only:** `ctx40_rerank_2m_qwen` (`0.6753`) edges out `mv110_evprior_rerank_2m_qwen` (`0.6680`) by `+0.0073` `[-0.0217, +0.0449]` on `all_eligible` (95% CI crosses `0.0`), yielding `ctx40_neutral_or_worse_than_bare_top20`.
- **Diagnostic fusion (`two_layer_ctx40_plus_mv110_2m_oof`) & `mv94_b2_74_slice`:** Combining `ctx40` and `MV-110` features lifts `all_eligible` `Recall@5` to `0.6913` `[0.6425, 0.7593]` (`Hit@5 = 0.7920`, `NDCG@5 = 0.5647`) and `mv94_b2_74_slice` `Recall@5` to `0.7601` `[0.6639, 0.8472]` (`Hit@5 = 0.8649`, `+0.0428` `[+0.0099, +0.0815]` over `MV-112`), while primary `ctx40_rerank_2m_qwen` reaches `0.7568` `[0.6379, 0.8667]` on `mv94_b2_74_slice` (`+0.0394` `[+0.0123, +0.0709]` over `MV-112`). Both remain below the proposed `0.80` `Recall@5` bar on both slices.
- **Section-context shift (`same_section_hit_share`):** Adding sanitized section headings lifted `same_section_hit_share` from `0.5544–0.5616` (`MV-110`/`MV-112`) to `0.5928–0.6072` across the `6` primary `ctx40` arms on `all_eligible` (`0.6676–0.6811` on `mv94_b2_74_slice`), while `39.3%–40.7%` of top-5 hits on `all_eligible` still originate from other sections with zero numeric position or section-id features.

## Parity, Convergence & Reranker Telemetry Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| `verify-freeze` (pre-Step-2) | `ok = true`, `11` upstream raw-byte hashes via `realpath`, `files = ["freeze.json"]` | Pass |
| Option A `context_symmetry_audit` | `9,926` candidates (`344` same-para / `9,582` other-para), `0` neighbor context (`has_neighbor_context_all_false = true`), `format_template_identical_across_query_and_other_paras = true`, `'General'` fallback `65/9,926` (`0.6548%`), `zero_position_or_id_leaks = true`, prompt length `4,073–16,462` chars (`<= 32,000` cap, `0` over cap) | Pass |
| `MV-104` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` (`2/2` checks: `all_eligible` `0.6140`, `mv94_b2_74_slice` `0.6881`) | Pass |
| `MV-110` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` (`12/12` checks across both slices) | Pass |
| `MV-112` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` (`4/4` checks across both slices) | Pass |
| `two_layer_ctx40_qwen4_oof` 5-fold L2-logistic (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 4.086e-13` | Pass |
| `two_layer_ctx40_qwen38_oof` 5-fold L2-logistic (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 1.728e-13` | Pass |
| `two_layer_ctx40_2m_oof` 5-fold L2-logistic (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 2.212e-13` | Pass |
| `two_layer_ctx40_plus_mv110_2m_oof` 5-fold L2-logistic (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 2.065e-13` | Pass |
| Arm 1 `qwen4_35b` (`qwen4-35b-a3b-iq4`, `max_tokens = 16384`) | `smoke_ok = true`, `requests_sent = 252`, `items_ok = 250`, `items_failed = 0`, `http_errors = 0`, `schema_fallbacks = 0`, `parse_repairs = 0`, `truncated_max_tokens = 0`; latency `min 0.64 s`, `p50 1.75 s`, `p95 2.25 s`, `max 3.04 s`, `mean 1.75 s` (`437.5 s` total); mean returned `6.34` (`0–10`); reason codes: `direct_support_found = 89`, `partial_support_only = 144`, `no_direct_support_in_candidates = 17` | Pass |
| Arm 2 `qwen38_27b` (`qwen3.8-27b-hq`, `max_tokens = 8192`) | `smoke_ok = true`, `requests_sent = 252`, `items_ok = 250`, `items_failed = 0`, `http_errors = 0`, `schema_fallbacks = 0`, `parse_repairs = 0`, `truncated_max_tokens = 0`; latency `min 2.09 s`, `p50 7.86 s`, `p95 8.70 s`, `max 9.69 s`, `mean 7.24 s` (`1,810.3 s` total); mean returned `8.32` (`0–10`); reason codes: `direct_support_found = 204`, `partial_support_only = 42`, `no_direct_support_in_candidates = 4` | Pass |
| Bootstrap validity | `2,000 / 2,000` valid draws on every `all_eligible` metric & delta; `>= 1,995 / 2,000` valid draws on `mv94_b2_74_slice` | Pass |

## Compute Leases & D-089 Unload Outcomes (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Active Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Stage 1 `verify-freeze` | `8e6f20d435` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `files = ["freeze.json"]`, `11` upstream hashes verified |
| Stage 2 `build-context` | `46c7a22423` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `250` `all_eligible` (`74` B2 slice), `9,926` symmetric candidates, `0` neighbor context |
| Stage 3 Arm 1 `rerank qwen4_35b` | `b661162d08` | `llm=qwen4-35b-a3b-iq4` | 2 | `8m` (`28m 21s` wall incl. queue) | 0 | `smoke_ok = true`, routed `qwen4-35b-a3b-iq4`, `250/250` OK, `0` errors/truncations, `$0.00` USD |
| Stage 3 Arm 1 D-089 conditional unload | `8a1b7d359b` | `llm=qwen4-35b-a3b-iq4` | — | `< 5 s` | 0 | `OK` (unloaded from llama-swap; sole lease) |
| Stage 3 Arm 2 `rerank qwen38_27b` | `c870811c5a` | `llm=qwen3.8-27b-hq` | 2 | `35m` (`1h 34m 31s` wall incl. queue) | 0 | `smoke_ok = true`, routed `qwen3.8-27b-hq`, `250/250` OK, `0` errors/truncations, `$0.00` USD |
| Stage 3 Arm 2 D-089 conditional unload | `b1326b64c6` | `llm=qwen3.8-27b-hq` | — | `< 5 s` | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (shared with active/queued lease; D-089 conditional guard preserved) |
| Stage 4 `evaluate` | `bdc91a76dc` | `cpu:2` | 2 | `20 s` | 0 | `ok = true`, `0.0` parity diff vs `MV-104`/`MV-110`/`MV-112`, all `3` verdicts emitted |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv119-r313/`):**
  - `freeze.json`: `3e868bf628a5e521e63c6798f42ef9fd596e88733863e34e4e654c427c4029f1`
  - `context_manifest.json`: `1e3c07c48fe62e1a9c4b8bdb5c400ff3f41c4be798c9ed10f1a7a2631722fad9`
  - `ctx40_rerank_qwen4_35b.jsonl`: `2dfd872691baf9a2dfb8e98b4c4cd216d3b43bf4e6908f5db8b184f9858d37cf`
  - `rerank_summary_qwen4_35b.json`: `43c79d9d88a82a924ab5f18a27f20790e0af106c4561233aa30f2c1422bab95c`
  - `ctx40_rerank_qwen38_27b.jsonl`: `be0d9c29252f492a069c77bd9ee007edc814be2e987fcde0cc467d1afc9f1721`
  - `rerank_summary_qwen38_27b.json`: `cdf9548181c8fb478f37c1af1b91e8cfae4fb3793e1e0ec1bbebcdd4f2da0274`
  - `results.json`: `e1ee61912ff9c579b42fedf9d0dc9abba738021d77a20341033d987aa624f250`
- **Frozen Step-1 code & preregistration (strictly unmodified):**
  - `experiments/d112_g07_ctx40_support_rescue.py`: `24c98834d86f979df62919d9713f2e3ac47f45c2b6cacedc21712ce9c73cc9f4`
  - `experiments/preregistration/d112_g07_ctx40_support_rescue.json`: `479f1d164472cf349522873493f272e9635c131e8742843f94f65e2fc24c862c`

## Note of 2026-12-19: a test of this row was edited after the run and its audit (LP-20, R313/A573, PR #1646)

- **What changed:** `tests/test_d112_g07_ctx40_support_rescue.py`, test `test_d089_unload_command_escapes_dot_in_qwen38_model_name`. One expression: the `bash -c` script that the test executes ran `/work/embed-write/.venv/bin/python`; it now runs the interpreter that runs the tests, `shlex.quote(sys.executable)` (with `import shlex` and `import sys` added). The escaped `grep` matcher, the synthetic `gq status` lines and the expected count `3` are the same.
- **Why:** the nightly workflow failed at `main` `68632e2b` (run `50266821360`, 2026-12-18) with `/work/embed-write/.venv/bin/python: No such file or directory`: CI has no such path.
- **SHA-256 of the test file:** before `6a82d624bc27bed1a450a4434be7faab96f4a0843c77a88d791fe43942b3124d` (as at this row's run, at the audited head `fab6a433` and at merge `1cbae11a`), after `937ae5c21c18378182d16294df0fe4090790fda6bc08ca96b2a72ff3d10ca2ce` (commit `fa79b004`).
- **What did not change:** no module under `experiments/`, no preregistration record, no file of the private output folder and no figure of this record. The disclaimer's "tests ... remain strictly unmodified" holds for the run and its audit; this edit came after both.
- **`verify-freeze`:** the freeze's `code_sha256` lists `18` modules under `experiments/` and no test file (checked in the tracked record and in the private `freeze.json`, key lists only). The edit therefore does not change what `verify-freeze` reads: with `--allow-step2-outputs` it reads `ok = true`, `7` files, on the tree with this edit (commit `fa79b004`, lease `9d5cf7cbe3`, `cpu:2`, thread cap 2), as it did on combined `main` `1cbae11a`. Row LP-20 and its assignment expected "code has changed" after this edit; that was measured and is not the case.
