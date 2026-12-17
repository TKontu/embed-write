# MV-112 · D-112 `G-07.2` Fine-Tuned `MV-84`-Init `ModernBERT-large` Cross-Encoder Support Retrieval Rescue: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 224, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend with **zero LLM calls**. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-112` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A537` (2026-12-17), executing the D-034-approved Step-1 freeze (`PR #1610`, merge `c059974b00c5cf84e2f37d1822618afdfe8f0b13`, strong-model D-034 review `ready-with-nits` `issuecomment-7800166684`).
- **Basis & population:** `6,037` eval sentences across `24` non-MV-33 discovery documents (`5` verbatim `MV-84` folds, `327` sections) aligned 1:1 between D-023-audited `mv84` and `mv92/vectors.npz`, with `250` `all_eligible` grounded claim+evidence paragraphs (`19` documents with `>= 1` eligible query; `74` queries in the exact `MV-94` `B2` slice; `0` position/distance/paragraph-index/section-id features used by any retriever, cross-encoder, or two-layer fusion).
- **Stage-1 candidate pool & `MV-104`/`MV-110` parity lock:** `hybrid_bge_bm25_evprior_oof` top-`40` (`TOP_K_XENC = 40`), verified at `max_abs_diff = 0.0` (`<= 1e-12`) against `MV-104` (`4` checks) and `MV-110` (`22` checks) plus `mv110_top20_exact_match = true` (`100%` exact top-`20` candidate ID match against `mv110-r313/candidates_manifest.json`).
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED = 112100` on `all_eligible`, `BOOT_SEED + 1000 = 113100` on `mv94_b2_74_slice`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and delta).
- **Local training, latency & cost:** 5-fold doc-held-out `MV-84`-init `ModernBERT-large` (395M) binary cross-encoder (`bfloat16_autocast`, RTX 3090, `epochs = 3`, `batch_size = 32`, `lr = 2e-5`, `max_length = 256`, `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` encoder keys loaded per fold), single-query top-`40` median GPU latency **`127.08 ms`** (`p95 = 205.62 ms`, `100.0% <= 250 ms`, `peak_vram_mb = 2557.26 MB`), **zero LLM calls**, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv112-r313/` (`6` files: `freeze.json` + `5` Step-2 artifacts).

## Pre-Registered Verdicts (All 4 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_2_xenc_rescue_bar_verdict` | **`no_gain_over_mv110`** | Max primary `Recall@5 = 0.6930` `[0.6367, 0.7494]` (`two_layer_evprior_xenc_qwen2m_oof`, `< 0.80`); best paired `Δ Recall@5` vs `mv110_two_layer_evprior_qwen38_oof` is `+0.0067` `[-0.0333, +0.0296]` (`ci_lo = -0.0333 <= 0.0`) on `all_eligible` | No primary arm clears `Recall@5 >= 0.80` AND `ci_lo >= 0.75`, and no primary arm has `delta_recall_at_5.ci_lo > 0.0` vs `mv110_two_layer_evprior_qwen38_oof` on `all_eligible` |
| `g07_2_fast_xenc_vs_slow_llm_verdict` | **`slow_llm_beats_fast_xenc_significantly`** | `two_layer_evprior_xenc_oof` `Recall@5 = 0.5653` vs `mv110_two_layer_evprior_qwen38_oof` `0.6863`; paired `Δ Recall@5 = -0.1210` `[-0.1983, -0.0588]` (`ci_lo = -0.1983 < -0.02`) on `all_eligible` | `two_layer_evprior_xenc_oof` neither matches `mv110_two_layer_evprior_qwen38_oof` nor keeps paired `delta_recall_at_5.ci_lo >= -0.02` on `all_eligible` |
| `g07_2_b2_slice_xenc_verdict` | **`b2_slice_below_g07_2_bar`** | Max primary `Recall@5 = 0.7207` `[0.6004, 0.8254]` (`two_layer_evprior_xenc_qwen38_oof`, `< 0.80`) on `mv94_b2_74_slice` | No primary arm clears `Recall@5 >= 0.80` on `mv94_b2_74_slice` |
| `xenc_latency_viability_verdict` | **`under_250ms_per_query`** | Fold-0 RTX 3090 `bfloat16` top-`40` single-query `median_ms = 127.08 ms` (`p95 = 205.62 ms`, `mean = 135.65 ms`, `pct_under_250ms = 100.0%`, `peak_vram_mb = 2557.26 MB`) | `0.0 < latency_benchmark.median_ms <= 250.0` |

## Slice 1: `all_eligible` (`n_queries = 250`, `24` docs, `2,000` bootstrap draws)

### All 8 Arms (4 Parity-Locked Baselines + 4 Primary MV-112 Arms)

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@20` (95% CI) | `Recall@40` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Fast baseline (Stage-1 OOF L2-logistic) | 0.6140 `[0.5195, 0.7003]` | 0.7160 `[0.6122, 0.8203]` | 0.2797 `[0.2332, 0.3557]` | 0.8197 `[0.7673, 0.8776]` | 0.8900 `[0.8627, 0.9328]` | 0.5124 `[0.4491, 0.5962]` | 0.4891 `[0.4184, 0.5711]` | 0.4368 `[0.3393, 0.5553]` |
| `mv110_evprior_rerank_2m_qwen` | Slow LLM baseline (top-20 2-model Borda) | 0.6680 `[0.6221, 0.7297]` | 0.7680 `[0.7008, 0.8451]` | 0.3173 `[0.2572, 0.3938]` | 0.8197 `[0.7689, 0.8765]` | 0.8900 `[0.8631, 0.9329]` | 0.5616 `[0.5039, 0.6328]` | 0.5437 `[0.4963, 0.6118]` | 0.5616 `[0.4757, 0.6868]` |
| `mv110_two_layer_evprior_qwen38_oof` | Slow LLM baseline (two-layer `qwen38_27b`) | 0.6863 `[0.6416, 0.7527]` | 0.7880 `[0.7171, 0.8581]` | 0.3380 `[0.2898, 0.3958]` | 0.8197 `[0.7680, 0.8796]` | 0.8900 `[0.8630, 0.9329]` | 0.5768 `[0.5150, 0.6453]` | 0.5616 `[0.5125, 0.6206]` | 0.5544 `[0.4743, 0.6737]` |
| `mv110_two_layer_evprior_2m_oof` | Slow LLM baseline (two-layer 2-model) | 0.6837 `[0.6311, 0.7522]` | 0.7800 `[0.7100, 0.8641]` | 0.3327 `[0.2834, 0.3885]` | 0.8197 `[0.7698, 0.8784]` | 0.8900 `[0.8630, 0.9338]` | 0.5757 `[0.5248, 0.6479]` | 0.5605 `[0.5120, 0.6224]` | 0.5552 `[0.4679, 0.6750]` |
| `mv112_modernbert_xenc_oof` | Primary fast cross-encoder (top-40 standalone) | 0.4847 `[0.3974, 0.5776]` | 0.5840 `[0.4691, 0.6992]` | 0.1770 `[0.1393, 0.2099]` | 0.7840 `[0.7255, 0.8267]` | 0.8900 `[0.8631, 0.9313]` | 0.3935 `[0.3395, 0.4402]` | 0.3647 `[0.3057, 0.4224]` | 0.5008 `[0.4162, 0.6253]` |
| `two_layer_evprior_xenc_oof` | Primary fast two-layer OOF (`evprior` + `xenc`) | 0.5653 `[0.4799, 0.6551]` | 0.6760 `[0.5708, 0.7950]` | 0.2533 `[0.2193, 0.2855]` | 0.8100 `[0.7564, 0.8590]` | 0.8900 `[0.8613, 0.9331]` | 0.4884 `[0.4228, 0.5603]` | 0.4548 `[0.3862, 0.5268]` | 0.4960 `[0.4131, 0.6157]` |
| `two_layer_evprior_xenc_qwen38_oof` | Primary hybrid OOF (`evprior` + `xenc` + `qwen38`) | 0.6803 `[0.6134, 0.7411]` | 0.7840 `[0.7059, 0.8621]` | 0.3257 `[0.2776, 0.3930]` | 0.8197 `[0.7669, 0.8794]` | 0.8900 `[0.8638, 0.9325]` | 0.5667 `[0.5069, 0.6352]` | 0.5526 `[0.4956, 0.6149]` | 0.5504 `[0.4634, 0.6748]` |
| `two_layer_evprior_xenc_qwen2m_oof` | Primary hybrid OOF (`evprior` + `xenc` + 2-model LLM) | 0.6930 `[0.6367, 0.7494]` | 0.7920 `[0.7268, 0.8608]` | 0.3323 `[0.2876, 0.3877]` | 0.8197 `[0.7685, 0.8794]` | 0.8900 `[0.8629, 0.9361]` | 0.5707 `[0.5132, 0.6423]` | 0.5612 `[0.5073, 0.6253]` | 0.5568 `[0.4751, 0.6809]` |

### Paired Deltas on `all_eligible` (`n_queries = 250`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `mv112_modernbert_xenc_oof_minus_mv104_evprior_oof` | -0.1293 `[-0.2145, -0.0641]` | -0.1320 `[-0.2245, -0.0639]` | -0.1189 `[-0.2047, -0.0704]` | -0.1244 `[-0.2102, -0.0724]` |
| `mv112_modernbert_xenc_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.2017 `[-0.2840, -0.1377]` | -0.2040 `[-0.2857, -0.1374]` | -0.1832 `[-0.2426, -0.1491]` | -0.1970 `[-0.2570, -0.1627]` |
| `mv112_modernbert_xenc_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.1990 `[-0.2784, -0.1454]` | -0.1960 `[-0.2743, -0.1384]` | -0.1822 `[-0.2380, -0.1507]` | -0.1959 `[-0.2575, -0.1634]` |
| `two_layer_evprior_xenc_oof_minus_mv104_evprior_oof` | -0.0487 `[-0.1380, +0.0054]` | -0.0400 `[-0.1326, +0.0179]` | -0.0240 `[-0.0873, +0.0123]` | -0.0342 `[-0.1092, +0.0063]` |
| `two_layer_evprior_xenc_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.1210 `[-0.1983, -0.0588]` | -0.1120 `[-0.1905, -0.0396]` | -0.0883 `[-0.1368, -0.0528]` | -0.1068 `[-0.1649, -0.0642]` |
| `two_layer_evprior_xenc_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.1183 `[-0.1867, -0.0693]` | -0.1040 `[-0.1754, -0.0421]` | -0.0872 `[-0.1375, -0.0475]` | -0.1057 `[-0.1597, -0.0675]` |
| `two_layer_evprior_xenc_qwen38_oof_minus_mv104_evprior_oof` | +0.0663 `[+0.0068, +0.1221]` | +0.0680 `[+0.0000, +0.1259]` | +0.0543 `[-0.0066, +0.1073]` | +0.0635 `[+0.0002, +0.1148]` |
| `two_layer_evprior_xenc_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0060 `[-0.0500, +0.0220]` | -0.0040 `[-0.0526, +0.0301]` | -0.0100 `[-0.0215, +0.0004]` | -0.0090 `[-0.0257, +0.0076]` |
| `two_layer_evprior_xenc_qwen38_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.0033 `[-0.0382, +0.0202]` | +0.0040 `[-0.0354, +0.0299]` | -0.0089 `[-0.0184, -0.0030]` | -0.0079 `[-0.0250, +0.0043]` |
| `two_layer_evprior_xenc_qwen2m_oof_minus_mv104_evprior_oof` | +0.0790 `[+0.0183, +0.1358]` | +0.0760 `[+0.0106, +0.1462]` | +0.0582 `[-0.0059, +0.1128]` | +0.0721 `[+0.0118, +0.1250]` |
| `two_layer_evprior_xenc_qwen2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | +0.0067 `[-0.0333, +0.0296]` | +0.0040 `[-0.0340, +0.0316]` | -0.0061 `[-0.0156, +0.0061]` | -0.0004 `[-0.0177, +0.0117]` |
| `two_layer_evprior_xenc_qwen2m_oof_minus_mv110_two_layer_evprior_2m_oof` | +0.0093 `[-0.0187, +0.0261]` | +0.0120 `[-0.0146, +0.0321]` | -0.0050 `[-0.0124, +0.0041]` | +0.0007 `[-0.0101, +0.0078]` |

## Slice 2: `mv94_b2_74_slice` (`n_queries = 74`, `24` docs, `2,000` bootstrap draws)

### All 8 Arms (4 Parity-Locked Baselines + 4 Primary MV-112 Arms)

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@20` (95% CI) | `Recall@40` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Fast baseline (Stage-1 OOF L2-logistic) | 0.6881 `[0.6070, 0.7694]` | 0.7973 `[0.7105, 0.8814]` | 0.4088 `[0.3128, 0.5000]` | 0.8863 `[0.8153, 0.9481]` | 0.9392 `[0.8946, 0.9806]` | 0.6185 `[0.5175, 0.7253]` | 0.5909 `[0.5026, 0.6896]` | 0.5216 `[0.4292, 0.6333]` |
| `mv110_evprior_rerank_2m_qwen` | Slow LLM baseline (top-20 2-model Borda) | 0.7309 `[0.6389, 0.8120]` | 0.8514 `[0.7576, 0.9302]` | 0.3727 `[0.2693, 0.4802]` | 0.8863 `[0.8116, 0.9491]` | 0.9392 `[0.8963, 0.9801]` | 0.6223 `[0.5151, 0.7097]` | 0.6044 `[0.5022, 0.6948]` | 0.6189 `[0.5175, 0.7324]` |
| `mv110_two_layer_evprior_qwen38_oof` | Slow LLM baseline (two-layer `qwen38_27b`) | 0.7410 `[0.6288, 0.8353]` | 0.8514 `[0.7302, 0.9403]` | 0.4178 `[0.3140, 0.5104]` | 0.8863 `[0.8136, 0.9493]` | 0.9392 `[0.8969, 0.9805]` | 0.6601 `[0.5420, 0.7516]` | 0.6348 `[0.5209, 0.7288]` | 0.6135 `[0.5135, 0.7263]` |
| `mv110_two_layer_evprior_2m_oof` | Slow LLM baseline (two-layer 2-model) | 0.7320 `[0.6296, 0.8251]` | 0.8378 `[0.7342, 0.9214]` | 0.3874 `[0.2847, 0.4831]` | 0.8863 `[0.8125, 0.9483]` | 0.9392 `[0.8925, 0.9788]` | 0.6411 `[0.5420, 0.7252]` | 0.6178 `[0.5170, 0.6989]` | 0.6027 `[0.5065, 0.7138]` |
| `mv112_modernbert_xenc_oof` | Primary fast cross-encoder (top-40 standalone) | 0.4921 `[0.3579, 0.6321]` | 0.5946 `[0.4459, 0.7458]` | 0.2140 `[0.1245, 0.3073]` | 0.7939 `[0.6998, 0.8815]` | 0.9392 `[0.8935, 0.9766]` | 0.4313 `[0.3403, 0.5289]` | 0.3934 `[0.2887, 0.5020]` | 0.5541 `[0.4308, 0.6906]` |
| `two_layer_evprior_xenc_oof` | Primary fast two-layer OOF (`evprior` + `xenc`) | 0.5901 `[0.4815, 0.6928]` | 0.7162 `[0.5965, 0.8235]` | 0.3018 `[0.2035, 0.3895]` | 0.8604 `[0.7904, 0.9272]` | 0.9392 `[0.8974, 0.9781]` | 0.5241 `[0.4293, 0.6209]` | 0.4887 `[0.4018, 0.5770]` | 0.5595 `[0.4457, 0.6783]` |
| `two_layer_evprior_xenc_qwen38_oof` | Primary hybrid OOF (`evprior` + `xenc` + `qwen38`) | 0.7207 `[0.6004, 0.8254]` | 0.8243 `[0.7000, 0.9211]` | 0.3806 `[0.2728, 0.4780]` | 0.8863 `[0.8157, 0.9473]` | 0.9392 `[0.8932, 0.9786]` | 0.6267 `[0.5208, 0.7111]` | 0.6095 `[0.4919, 0.7025]` | 0.6081 `[0.5000, 0.7273]` |
| `two_layer_evprior_xenc_qwen2m_oof` | Primary hybrid OOF (`evprior` + `xenc` + 2-model LLM) | 0.7173 `[0.6000, 0.8191]` | 0.8243 `[0.7077, 0.9196]` | 0.3739 `[0.2658, 0.4836]` | 0.8863 `[0.8110, 0.9507]` | 0.9392 `[0.8937, 0.9792]` | 0.6312 `[0.5275, 0.7246]` | 0.6065 `[0.4989, 0.7030]` | 0.6081 `[0.5105, 0.7196]` |

### Paired Deltas on `mv94_b2_74_slice` (`n_queries = 74`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `mv112_modernbert_xenc_oof_minus_mv104_evprior_oof` | -0.1959 `[-0.3224, -0.0676]` | -0.2027 `[-0.3377, -0.0581]` | -0.1871 `[-0.3267, -0.0642]` | -0.1976 `[-0.3229, -0.0724]` |
| `mv112_modernbert_xenc_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.2489 `[-0.3764, -0.1176]` | -0.2568 `[-0.3896, -0.1127]` | -0.2287 `[-0.3318, -0.1447]` | -0.2415 `[-0.3562, -0.1461]` |
| `mv112_modernbert_xenc_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.2399 `[-0.3756, -0.1022]` | -0.2432 `[-0.3837, -0.1000]` | -0.2097 `[-0.3118, -0.1235]` | -0.2244 `[-0.3358, -0.1222]` |
| `two_layer_evprior_xenc_oof_minus_mv104_evprior_oof` | -0.0980 `[-0.2063, +0.0053]` | -0.0811 `[-0.1875, +0.0170]` | -0.0944 `[-0.1808, -0.0141]` | -0.1022 `[-0.1988, -0.0106]` |
| `two_layer_evprior_xenc_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.1509 `[-0.2655, -0.0523]` | -0.1351 `[-0.2394, -0.0448]` | -0.1360 `[-0.2108, -0.0632]` | -0.1461 `[-0.2303, -0.0698]` |
| `two_layer_evprior_xenc_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.1419 `[-0.2524, -0.0305]` | -0.1216 `[-0.2239, -0.0281]` | -0.1170 `[-0.1983, -0.0246]` | -0.1290 `[-0.2130, -0.0439]` |
| `two_layer_evprior_xenc_qwen38_oof_minus_mv104_evprior_oof` | +0.0327 `[-0.0457, +0.1000]` | +0.0270 `[-0.0357, +0.0870]` | +0.0082 `[-0.1067, +0.1130]` | +0.0186 `[-0.0782, +0.1050]` |
| `two_layer_evprior_xenc_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0203 `[-0.0536, +0.0055]` | -0.0270 `[-0.0625, +0.0000]` | -0.0334 `[-0.0810, -0.0037]` | -0.0253 `[-0.0486, -0.0058]` |
| `two_layer_evprior_xenc_qwen38_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.0113 `[-0.0494, +0.0208]` | -0.0135 `[-0.0435, +0.0000]` | -0.0144 `[-0.0345, +0.0030]` | -0.0082 `[-0.0294, +0.0075]` |
| `two_layer_evprior_xenc_qwen2m_oof_minus_mv104_evprior_oof` | +0.0293 `[-0.0443, +0.0955]` | +0.0270 `[-0.0380, +0.0909]` | +0.0127 `[-0.0907, +0.1165]` | +0.0156 `[-0.0775, +0.0974]` |
| `two_layer_evprior_xenc_qwen2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0236 `[-0.0549, +0.0011]` | -0.0270 `[-0.0667, +0.0000]` | -0.0289 `[-0.0755, +0.0019]` | -0.0283 `[-0.0590, -0.0029]` |
| `two_layer_evprior_xenc_qwen2m_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.0146 `[-0.0480, +0.0119]` | -0.0135 `[-0.0421, +0.0000]` | -0.0099 `[-0.0328, +0.0142]` | -0.0113 `[-0.0301, +0.0088]` |

## 5-Fold `fit` Telemetry & RTX 3090 Latency Benchmark (`fit_summary.json`, `latency_benchmark.json`)

- **Device & precision:** `NVIDIA GeForce RTX 3090` (`cuda`, `bfloat16_autocast`), total `fit` wall time `2068.72 s` (`34m 29s` inside `34m 40s` lease `343ed8a951`), `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170` encoder keys loaded / `20` head keys ignored per fold.

| Fold | Seed | Init Checkpoint | Train / Val Docs | Train Pairs (`pos` / `neg`, `pos_weight`) | Val Pairs | Epoch Losses (E1 / E2 / E3) | Mean / Max Grad Norm | Zero Doc Leakage | Wall Time (s) |
| ---: | ---: | --- | --- | --- | ---: | --- | --- | --- | ---: |
| 0 | `112000` | `fold-0/shared-s84001.safetensors` | `15 / 4` | `7,206` (`244` / `6,962`, `20.0`) | `2,720` | `1.1504 / 1.0918 / 0.7740` | `11.81 / 705.89` | `true` | `387.98` |
| 1 | `112001` | `fold-1/shared-s84001.safetensors` | `15 / 4` | `6,886` (`221` / `6,665`, `20.0`) | `3,040` | `1.1555 / 1.0420 / 0.8157` | `10.12 / 55.59` | `true` | `363.33` |
| 2 | `112002` | `fold-2/shared-s84001.safetensors` | `15 / 4` | `9,006` (`318` / `8,688`, `20.0`) | `920` | `1.1786 / 1.1107 / 0.8338` | `14.67 / 183.68` | `true` | `461.71` |
| 3 | `112003` | `fold-3/shared-s84001.safetensors` | `15 / 4` | `7,593` (`280` / `7,313`, `20.0`) | `2,333` | `1.2028 / 1.1523 / 0.7451` | `17.15 / 513.93` | `true` | `395.66` |
| 4 | `112004` | `fold-4/shared-s84001.safetensors` | `16 / 3` | `9,013` (`313` / `8,700`, `20.0`) | `913` | `1.2080 / 1.2910 / 0.7908` | `15.42 / 219.35` | `true` | `458.86` |

- **Latency benchmark (`latency_benchmark.json`):** `checkpoint_fold = 0`, `card = NVIDIA GeForce RTX 3090`, `precision = bfloat16_autocast`, `batch_size_candidates = 40`, `timing_scope = gpu_top40_batch_forward_pass_with_h2d_copy_after_pretokenization`, `n_warmup = 5`, `n_bench = 50`:
  - `median_ms = 127.08 ms` (`127.0759 ms`)
  - `p95_ms = 205.62 ms` (`205.6227 ms`)
  - `mean_ms = 135.65 ms` (`135.6454 ms`)
  - `pct_under_250ms = 100.0%`
  - `peak_vram_mb = 2557.26 MB` (`2557.2622 MB`)

## Diagnostic Summary

- **Stage-1 top-40 expansion raises the ceiling, but fine-tuning a 395M cross-encoder from `MV-84` on `15`–`16` docs per fold underperforms Stage-1 alone:** Expanding `hybrid_bge_bm25_evprior_oof` from top-`20` to top-`40` lifts the candidate ceiling from `Recall@20 = 0.8197` to `Recall@40 = 0.8900` on `all_eligible` (`0.8863` to `0.9392` on `mv94_b2_74_slice`). However, the 5-fold doc-held-out `ModernBERT-large` binary cross-encoder trained on only `221`–`318` positive pairs per fold (`pos_weight = 20.0`, `3` epochs) achieves `Recall@5 = 0.4847` standalone (`-0.1293` `[-0.2145, -0.0641]` vs `mv104_evprior_oof`) and `0.5653` when fused with Stage-1 (`two_layer_evprior_xenc_oof`, `-0.0487` `[-0.1380, +0.0054]` vs `mv104_evprior_oof`, `-0.1210` `[-0.1983, -0.0588]` vs `mv110_two_layer_evprior_qwen38_oof`), yielding `slow_llm_beats_fast_xenc_significantly`.
- **Adding `xenc_logit_oof` to `MV-110` slow-LLM fusion adds no reliable gain:** `two_layer_evprior_xenc_qwen2m_oof` reaches `Recall@5 = 0.6930` `[0.6367, 0.7494]` (`Hit@5 = 0.7920`) on `all_eligible`, which is `+0.0067` `[-0.0333, +0.0296]` vs `mv110_two_layer_evprior_qwen38_oof` and `+0.0093` `[-0.0187, +0.0261]` vs `mv110_two_layer_evprior_2m_oof` (both 95% CIs straddle `0.0`), while on `mv94_b2_74_slice` it scores `0.7173` (`-0.0236` `[-0.0549, +0.0011]` vs `mv110_two_layer_evprior_qwen38_oof`), yielding `no_gain_over_mv110` and `b2_slice_below_g07_2_bar`.
- **Latency is viable (`< 250 ms/query`), isolating accuracy/data-scale as the bottleneck:** Fold-0 `bfloat16` top-`40` forward latency is `127.08 ms` median (`205.62 ms` p95, `100.0%` under `250 ms`, `2.56 GB` peak VRAM), proving a 395M cross-encoder meets the interactive latency budget (`under_250ms_per_query`), even though training it directly on `~250` discovery queries with binary BCE does not beat zero-shot local-LLM listwise reranking or `MV-104` Stage-1 alone.
- **Position-blindness diagnostic (`same_section_hit_share`):** Across all 8 arms on `all_eligible`, `same_section_hit_share` ranges from `0.4368` (`mv104_evprior_oof`) to `0.5616` (`mv110_evprior_rerank_2m_qwen`), with primary `MV-112` arms spanning `0.4960`–`0.5568`, confirming `44.3%`–`50.4%` of top-5 hits in the `MV-112` arms originate from other sections with zero position or section-id features.

## Parity, Convergence & Execution Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise SHA-256 (`d112_g07_modernbert_xenc_rescue.py`, prereg JSON, `freeze.json`) | Exact 3/3 match against pinned Step-1 digests on `c059974b00c5cf84e2f37d1822618afdfe8f0b13` | Pass |
| `verify-freeze` (pre-Step-2) | `ok = true`, `37` upstream raw-byte hashes, `1` file (`freeze.json`) | Pass |
| `MV-104` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` across all `4` checks | Pass |
| `MV-110` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` across all `22` checks; `mv110_top20_exact_match = true` | Pass |
| Query & slice parity (`candidates_manifest.json`) | `n_all_eligible = 250`, `n_mv94_b2_slice = 74`, `top_k_xenc = 40` | Pass |
| Fold leakage & `MV-84` fold alignment (`fit_summary.json`) | `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` encoder keys on `5/5` folds | Pass |
| `two_layer_evprior_xenc_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 1.720e-13` | Pass |
| `two_layer_evprior_xenc_qwen38_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 1.289e-13` | Pass |
| `two_layer_evprior_xenc_qwen2m_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 2.148e-13` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every metric and delta across both slices | Pass |

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Premise `verify-freeze` | `067d507e73` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `freeze.json` + `37` upstream hashes verified |
| Stage 1 `build-candidates` | `89809c0b0e` | `cpu:2` | 2 | `28 s` | 0 | `ok = true`, `250` `all_eligible` (`74` B2 slice), `top_k_xenc = 40`, `mv104_parity_max_abs_diff = 0.0`, `mv110_parity_max_abs_diff = 0.0`, `mv110_top20_exact_match = true` |
| Stage 2 `fit` | `343ed8a951` | `gpu.3090:1`, `cpu:4` | 4 | `34m 40s` | 0 | `ok = true`, `n_queries = 250`, `zero_doc_leakage_verified = true`, `latency_median_ms = 127.08 ms`, peak GPU `16.2 / 24 GB`, `$0.00` USD |
| Stage 3 `evaluate` | `5a499f3826` | `cpu:2` | 2 | `37 s` | 0 | `ok = true`, all `4` pre-registered verdicts emitted |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv112-r313/`):**
  - `freeze.json`: `d747ade8b8c152ff82610cadd6064980e6a2b48e6737b131a4bba0093035acc0`
  - `candidates_manifest.json`: `0017ee039d00a8b7dca2e262964650b2ba642a840e7c99166ceee94ae2a2e76a`
  - `oof_xenc_scores.json`: `e2099392509d27284da4eee7a0fb2c94cea5494f3fda2b53789557e048277509`
  - `fit_summary.json`: `12f387421680d27075af651edca4043a59a3757192e004d945c268e3c6881aab`
  - `latency_benchmark.json`: `758c4497b10cdd693eb6a367eb31c610c5befb7e0e3cea2564269d172c7e9e24`
  - `results.json`: `5f74581ebe95b44122ab61d15e2a97f0b1a5b96d01b8597a12ae67b693c8bb8f`
- **Frozen Step-1 code & preregistration (unmodified):**
  - `experiments/d112_g07_modernbert_xenc_rescue.py`: `854e9f968ac26280457806ee42ee0d7a0c186123a728c98ed31768dcb247d83a`
  - `experiments/preregistration/d112_g07_modernbert_xenc_rescue.json`: `2b2c300ceb0f63d682ba18a65dc9fffa7f3628ae649ae663f1816654a38c43f8`
