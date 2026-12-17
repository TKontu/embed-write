# MV-104 · D-112 `G-07.2` Within-Document Supporting-Passage Retrieval & `G-07.2 -> G-07.3` Cross-Paragraph Support Verification: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 207, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-104` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A513` (2026-12-17), executing the D-034-approved Step-1 freeze (`PR #1588`, merge `73f5230273c6dc4f5e45301cb6e22914c0a7ef48`, strong-model D-034 review `ready` `issuecomment-7793508985`).
- **Basis & population:** `6,037` eval sentences across `24` non-MV-33 discovery documents (`5` verbatim folds, `327` sections) aligned 1:1 between D-023-audited `mv84` and `mv92/vectors.npz`.
  - **Part A (position-blind masked-evidence retrieval):** `250` `all_eligible` grounded claim+evidence paragraphs (`74` in the exact `MV-94` `B2` slice; `0` position/distance/section-id features used by any retriever or reranker).
  - **Part B (cross-paragraph support verification):** `448` blindly interleaved paragraphs (`374` `MV-94` `B1` `unperturbed_c5_high_conf` + `74` `MV-94` `B2` `ablated` hard negative controls, `PART_B_SHUFFLE_SEED = 104201`).
  - **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED_A = 104100`, `BOOT_SEED_B = 104200`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and delta).
- **Local LLM execution & cost:** `qwen4-35b-a3b-iq4` (`max_tokens = 16384`, `700` requests, `698/698` items OK, `0` failed, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs, `0` truncated) and `qwen3.8-27b-hq` (`max_tokens = 8192`, `700` requests, `698/698` items OK, `0` failed, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs, `0` truncated) at `temperature = 0.0`, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv104-r313/` (`9` files: `freeze.json` + `8` Step-2 artifacts).

## Pre-Registered Verdicts (All 3 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_2_retrieval_bar_verdict` | **`rerank_improves_below_g07_2_bar`** | Max fast `Recall@5 = 0.6140` (`hybrid_bge_bm25_evprior_oof`, `< 0.80`); max slow rerank `Recall@5 = 0.5083` (`rerank_qwen38_27b`, `< 0.80`), with all 3 rerankers improving over `hybrid_bge_bm25_rrf` (`ci_lo > 0.0`: `+0.0912`, `+0.1108`, `+0.0964`) | No fast or slow arm clears `Recall@5 >= 0.80`; `>= 1` slow LLM reranker has `delta_recall_at_5.ci_lo > 0.0` vs `hybrid_bge_bm25_rrf` |
| `g07_2_retriever_comparison_verdict` | **`bm25_or_mv84_competitive_or_mixed`** | `hybrid_bge_bm25_rrf - bge_m3_doc_centred = +0.0277` (`ci_lo = -0.0097`); `hybrid_bge_bm25_rrf - bm25_lexical = +0.0043` (`ci_lo = -0.0431`); `bge_m3_doc_centred - bm25_lexical = -0.0233` (`ci_lo = -0.0768`); `bge_m3_raw - bm25_lexical = -0.0573` (`ci_lo = -0.1460`) | Neither `hybrid_bge_bm25_rrf` beats both `bge_m3_doc_centred` and `bm25_lexical` (`ci_lo > 0.0`), nor does `bge_m3_doc_centred` / `bge_m3_raw` beat `bm25_lexical` (`ci_lo > 0.0`) |
| `cross_para_support_rescue_verdict` | **`cross_para_reduces_c5_below_10_ff`** | `cross_para_qwen38_27b`: `b1_unsupported_flags_per_doc = 4.6250` (`<= 5.0`), `b2_ablated_false_rescue_rate = 0.4595` (`> 0.35`, `<= 0.50`), `delta_supported_rate.ci_lo = -0.0789` (`<= 0.0`); `cross_para_qwen4_35b`: `6.2500` flags/doc, `0.4189` B2 false rescue; `cross_para_2m_qwen`: `5.9583` flags/doc, `0.3919` B2 false rescue | No single arm clears the strict specificity gate (`<= 5.0` flags/doc AND `<= 0.35` B2 false rescue AND `delta.ci_lo > 0.0`); all 3 arms clear `<= 10.0` flags/doc AND `<= 0.50` B2 false rescue |

## Part A — `G-07.2` Position-Blind Within-Document Masked-Evidence Retrieval

### Slice 1: `all_eligible` (`n_queries = 250`, `24` docs, `2,000` bootstrap draws)

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@15` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_lexical` | Fast (lexical) | 0.3640 `[0.2982, 0.4113]` | 0.4400 `[0.3664, 0.5016]` | 0.1240 `[0.0903, 0.1576]` | 0.5260 `[0.4794, 0.5909]` | 0.2978 `[0.2466, 0.3502]` | 0.2663 `[0.2224, 0.3009]` | 0.4488 `[0.3789, 0.5570]` |
| `bge_m3_raw` | Fast (dense raw) | 0.3067 `[0.2238, 0.3725]` | 0.3960 `[0.2732, 0.4955]` | 0.1317 `[0.0885, 0.1613]` | 0.4753 `[0.3929, 0.5610]` | 0.2705 `[0.2012, 0.3291]` | 0.2346 `[0.1686, 0.2853]` | 0.4320 `[0.3536, 0.5464]` |
| `bge_m3_doc_centred` | Fast (dense doc-centred) | 0.3407 `[0.2940, 0.3990]` | 0.4160 `[0.3462, 0.4886]` | 0.1323 `[0.0949, 0.1630]` | 0.5403 `[0.4529, 0.6397]` | 0.3054 `[0.2446, 0.3606]` | 0.2618 `[0.2205, 0.3079]` | 0.4616 `[0.3650, 0.5875]` |
| `mv84_oof_hidden` | Fast (MV-84 OOF hidden) | 0.0687 `[0.0470, 0.1130]` | 0.0800 `[0.0560, 0.1287]` | 0.0187 `[0.0039, 0.0476]` | 0.1433 `[0.0998, 0.2144]` | 0.0702 `[0.0485, 0.1177]` | 0.0489 `[0.0296, 0.0876]` | 0.2232 `[0.1607, 0.3552]` |
| `hybrid_bge_bm25_rrf` | Fast (BGE+BM25 RRF) | 0.3683 `[0.3149, 0.4312]` | 0.4600 `[0.3798, 0.5411]` | 0.1413 `[0.0958, 0.1719]` | 0.5963 `[0.5397, 0.6622]` | 0.3254 `[0.2595, 0.3821]` | 0.2836 `[0.2326, 0.3310]` | 0.4896 `[0.4040, 0.6090]` |
| `hybrid_bge_bm25_evprior_oof` | Fast (OOF L2-logistic + ev. prior) | 0.6140 `[0.5149, 0.6980]` | 0.7160 `[0.6187, 0.8158]` | 0.2797 `[0.2333, 0.3539]` | 0.7873 `[0.7079, 0.8616]` | 0.5124 `[0.4481, 0.5990]` | 0.4891 `[0.4116, 0.5693]` | 0.4368 `[0.3452, 0.5626]` |
| `rerank_qwen4_35b` | Slow LLM rerank (top-15) | 0.4937 `[0.4314, 0.5650]` | 0.5960 `[0.5124, 0.6897]` | 0.2273 `[0.1859, 0.3004]` | 0.5963 `[0.5392, 0.6646]` | 0.4290 `[0.3734, 0.5167]` | 0.3992 `[0.3490, 0.4714]` | 0.5472 `[0.4500, 0.6630]` |
| `rerank_qwen38_27b` | Slow LLM rerank (top-15) | 0.5083 `[0.4558, 0.5766]` | 0.6160 `[0.5376, 0.7086]` | 0.2443 `[0.2026, 0.3118]` | 0.5963 `[0.5374, 0.6656]` | 0.4387 `[0.3899, 0.5213]` | 0.4095 `[0.3654, 0.4866]` | 0.5520 `[0.4472, 0.6875]` |
| `rerank_2m_qwen` | Slow LLM rerank (2-model Borda) | 0.4967 `[0.4306, 0.5724]` | 0.6040 `[0.5171, 0.6971]` | 0.2503 `[0.2074, 0.3260]` | 0.5963 `[0.5385, 0.6647]` | 0.4488 `[0.3954, 0.5453]` | 0.4124 `[0.3621, 0.4891]` | 0.5544 `[0.4545, 0.6859]` |

#### Paired Deltas on `all_eligible` (`n_queries = 250`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `hybrid_bge_bm25_rrf_minus_bge_m3_doc_centred` | +0.0277 `[-0.0097, +0.0666]` | +0.0440 `[+0.0112, +0.0870]` | +0.0200 `[-0.0062, +0.0398]` | +0.0218 `[-0.0085, +0.0470]` |
| `hybrid_bge_bm25_rrf_minus_bm25_lexical` | +0.0043 `[-0.0431, +0.0590]` | +0.0200 `[-0.0393, +0.0742]` | +0.0276 `[-0.0083, +0.0615]` | +0.0173 `[-0.0133, +0.0517]` |
| `bge_m3_doc_centred_minus_bm25_lexical` | -0.0233 `[-0.0768, +0.0393]` | -0.0240 `[-0.0830, +0.0299]` | +0.0077 `[-0.0358, +0.0483]` | -0.0045 `[-0.0376, +0.0409]` |
| `bge_m3_doc_centred_minus_mv84_oof_hidden` | +0.2720 `[+0.2248, +0.3210]` | +0.3360 `[+0.2586, +0.4040]` | +0.2353 `[+0.1710, +0.2859]` | +0.2128 `[+0.1652, +0.2532]` |
| `bge_m3_raw_minus_bm25_lexical` | -0.0573 `[-0.1460, +0.0220]` | -0.0440 `[-0.1563, +0.0457]` | -0.0272 `[-0.0991, +0.0217]` | -0.0316 `[-0.0918, +0.0139]` |
| `bge_m3_raw_minus_mv84_oof_hidden` | +0.2380 `[+0.1619, +0.2915]` | +0.3160 `[+0.1905, +0.3989]` | +0.2004 `[+0.1177, +0.2517]` | +0.1857 `[+0.1155, +0.2308]` |
| `rerank_qwen4_35b_minus_hybrid_bge_bm25_rrf` | +0.1253 `[+0.0912, +0.1649]` | +0.1360 `[+0.1041, +0.1848]` | +0.1036 `[+0.0650, +0.1758]` | +0.1156 `[+0.0858, +0.1702]` |
| `rerank_qwen38_27b_minus_hybrid_bge_bm25_rrf` | +0.1400 `[+0.1108, +0.1865]` | +0.1560 `[+0.1189, +0.2088]` | +0.1133 `[+0.0691, +0.1936]` | +0.1260 `[+0.0929, +0.1899]` |
| `rerank_2m_qwen_minus_hybrid_bge_bm25_rrf` | +0.1283 `[+0.0964, +0.1735]` | +0.1440 `[+0.1076, +0.1923]` | +0.1234 `[+0.0799, +0.2069]` | +0.1288 `[+0.0977, +0.1923]` |

### Slice 2: `mv94_b2_74_slice` (`n_queries = 74`, `24` docs, `2,000` bootstrap draws)

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@15` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_lexical` | Fast (lexical) | 0.4032 `[0.3051, 0.5131]` | 0.4730 `[0.3667, 0.5790]` | 0.1633 `[0.0753, 0.2489]` | 0.5878 `[0.4744, 0.6905]` | 0.3417 `[0.2409, 0.4407]` | 0.3097 `[0.2242, 0.4021]` | 0.5378 `[0.4273, 0.6588]` |
| `bge_m3_raw` | Fast (dense raw) | 0.2950 `[0.1920, 0.4026]` | 0.3784 `[0.2439, 0.5238]` | 0.1205 `[0.0490, 0.2083]` | 0.5079 `[0.4077, 0.6116]` | 0.2619 `[0.1662, 0.3679]` | 0.2182 `[0.1310, 0.3113]` | 0.4838 `[0.3623, 0.6222]` |
| `bge_m3_doc_centred` | Fast (dense doc-centred) | 0.3863 `[0.2877, 0.5011]` | 0.4459 `[0.3286, 0.5735]` | 0.1284 `[0.0581, 0.2005]` | 0.5800 `[0.4812, 0.6838]` | 0.3228 `[0.2273, 0.4248]` | 0.2850 `[0.2029, 0.3805]` | 0.4946 `[0.3705, 0.6299]` |
| `mv84_oof_hidden` | Fast (MV-84 OOF hidden) | 0.0856 `[0.0259, 0.1562]` | 0.0946 `[0.0333, 0.1687]` | 0.0113 `[0.0000, 0.0303]` | 0.1858 `[0.1005, 0.2990]` | 0.0831 `[0.0429, 0.1380]` | 0.0565 `[0.0159, 0.1083]` | 0.3649 `[0.2527, 0.5207]` |
| `hybrid_bge_bm25_rrf` | Fast (BGE+BM25 RRF) | 0.4234 `[0.3403, 0.5031]` | 0.5000 `[0.3973, 0.6000]` | 0.1250 `[0.0438, 0.2138]` | 0.6396 `[0.5432, 0.7381]` | 0.3437 `[0.2511, 0.4430]` | 0.3161 `[0.2336, 0.3932]` | 0.5486 `[0.4479, 0.6623]` |
| `hybrid_bge_bm25_evprior_oof` | Fast (OOF L2-logistic + ev. prior) | 0.6881 `[0.6074, 0.7685]` | 0.7973 `[0.7011, 0.8750]` | 0.4088 `[0.3131, 0.5012]` | 0.8750 `[0.7982, 0.9418]` | 0.6185 `[0.5176, 0.7230]` | 0.5909 `[0.5015, 0.6861]` | 0.5216 `[0.4257, 0.6314]` |
| `rerank_qwen4_35b` | Slow LLM rerank (top-15) | 0.5383 `[0.4104, 0.6548]` | 0.6486 `[0.5060, 0.7922]` | 0.2883 `[0.1764, 0.4058]` | 0.6396 `[0.5405, 0.7406]` | 0.4990 `[0.3688, 0.6319]` | 0.4554 `[0.3389, 0.5737]` | 0.5973 `[0.4800, 0.7308]` |
| `rerank_qwen38_27b` | Slow LLM rerank (top-15) | 0.5608 `[0.4517, 0.6737]` | 0.6757 `[0.5303, 0.8101]` | 0.2973 `[0.1912, 0.4140]` | 0.6396 `[0.5427, 0.7435]` | 0.5181 `[0.3849, 0.6332]` | 0.4749 `[0.3641, 0.5854]` | 0.6027 `[0.4865, 0.7429]` |
| `rerank_2m_qwen` | Slow LLM rerank (2-model Borda) | 0.5619 `[0.4250, 0.6856]` | 0.6757 `[0.5180, 0.8148]` | 0.3153 `[0.2109, 0.4188]` | 0.6396 `[0.5466, 0.7363]` | 0.5288 `[0.3985, 0.6506]` | 0.4841 `[0.3598, 0.5994]` | 0.6027 `[0.4781, 0.7243]` |

#### Paired Deltas on `mv94_b2_74_slice` (`n_queries = 74`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `hybrid_bge_bm25_rrf_minus_bge_m3_doc_centred` | +0.0372 `[-0.0595, +0.1286]` | +0.0541 `[-0.0534, +0.1526]` | +0.0209 `[-0.0495, +0.0936]` | +0.0311 `[-0.0589, +0.1035]` |
| `hybrid_bge_bm25_rrf_minus_bm25_lexical` | +0.0203 `[-0.0625, +0.1067]` | +0.0270 `[-0.0714, +0.1250]` | +0.0020 `[-0.0648, +0.0702]` | +0.0064 `[-0.0521, +0.0698]` |
| `bge_m3_doc_centred_minus_bm25_lexical` | -0.0169 `[-0.1378, +0.1164]` | -0.0270 `[-0.1644, +0.1286]` | -0.0189 `[-0.1447, +0.1023]` | -0.0247 `[-0.1443, +0.0968]` |
| `bge_m3_doc_centred_minus_mv84_oof_hidden` | +0.3007 `[+0.1704, +0.4364]` | +0.3514 `[+0.2179, +0.5000]` | +0.2397 `[+0.1450, +0.3415]` | +0.2284 `[+0.1318, +0.3267]` |
| `bge_m3_raw_minus_bm25_lexical` | -0.1081 `[-0.2359, +0.0167]` | -0.0946 `[-0.2535, +0.0658]` | -0.0798 `[-0.2036, +0.0470]` | -0.0915 `[-0.2039, +0.0186]` |
| `bge_m3_raw_minus_mv84_oof_hidden` | +0.2095 `[+0.1076, +0.3125]` | +0.2838 `[+0.1600, +0.4070]` | +0.1788 `[+0.0913, +0.2784]` | +0.1617 `[+0.0768, +0.2505]` |
| `rerank_qwen4_35b_minus_hybrid_bge_bm25_rrf` | +0.1149 `[+0.0343, +0.1976]` | +0.1486 `[+0.0543, +0.2424]` | +0.1553 `[+0.0679, +0.2463]` | +0.1393 `[+0.0617, +0.2231]` |
| `rerank_qwen38_27b_minus_hybrid_bge_bm25_rrf` | +0.1374 `[+0.0760, +0.2102]` | +0.1757 `[+0.1067, +0.2533]` | +0.1744 `[+0.0813, +0.2619]` | +0.1588 `[+0.0827, +0.2371]` |
| `rerank_2m_qwen_minus_hybrid_bge_bm25_rrf` | +0.1385 `[+0.0579, +0.2278]` | +0.1757 `[+0.0853, +0.2623]` | +0.1851 `[+0.0970, +0.2811]` | +0.1680 `[+0.0868, +0.2510]` |

### Part A Diagnostic Summary

- **Evidence-prior signal dominates pure similarity:** Adding `MV-84` OOF evidence-prior features (`p_quantified`, `p_cites_source`) via strictly doc-held-out 5-fold L2-logistic (`hybrid_bge_bm25_evprior_oof`) lifts `all_eligible` `Recall@5` from `0.3683` (`hybrid_bge_bm25_rrf`) to `0.6140` and `Recall@15` from `0.5963` to `0.7873` (and on `mv94_b2_74_slice`, `Recall@5` reaches `0.6881` and `Recall@15` reaches `0.8750`). Still, even the best fast retriever sits below the proposed `0.80` `Recall@5` bar.
- **BM25 vs dense vs `MV-84` hidden:** `bm25_lexical` (`Recall@5 = 0.3640`) is statistically indistinguishable from `bge_m3_doc_centred` (`0.3407`) and `hybrid_bge_bm25_rrf` (`0.3683`), while both `bge_m3_doc_centred` (`+0.2720`) and `bge_m3_raw` (`+0.2380`) strongly outperform `mv84_oof_hidden` (`0.0687`), confirming that `MV-84` hidden states encode rhetorical role rather than topical/lexical retrieval similarity.
- **Local-LLM reranking works strongly within its Stage-1 ceiling:** All 3 slow listwise rerankers (`rerank_qwen4_35b`, `rerank_qwen38_27b`, `rerank_2m_qwen`) recover `+0.1253` to `+0.1400` `Recall@5` on `all_eligible` (every 95% CI strictly positive), capturing `82.8%`–`85.2%` of the Stage-1 `hybrid_bge_bm25_rrf` `Recall@15` ceiling (`0.5963`). Because Stage-1 candidates for reranking were frozen to `hybrid_bge_bm25_rrf` (ceiling `0.5963 < 0.80`), no slow reranker could clear `0.80`; feeding `hybrid_bge_bm25_evprior_oof` top-15 (`Recall@15 = 0.7873` on `all_eligible`, `0.8750` on `mv94_b2_74_slice`) into a reranker is a natural follow-up hypothesis (not run here).
- **Position-blindness diagnostic (`same_section_hit_share`):** Across all 9 arms on `all_eligible`, `same_section_hit_share` spans `0.2232` to `0.5544` (`44.6%`–`77.7%` of top-5 hits come from *other* sections without any position feature).

## Part B — `G-07.2 -> G-07.3` Cross-Paragraph Support Verification (`n_b1 = 374`, `n_b2_ablated = 74`, `24` docs)

### Primary Cross-Paragraph Support & Specificity Metrics

| Arm | Model / Rule | `b1_cross_para_supported_rate` | `b1_unsupported_flags_per_doc` | `b1_score_gated_unsupported_flags_per_doc` | `b2_ablated_false_rescue_rate` | `delta_supported_rate` (`B1 − B2`) | `ablation_control_roc_auc` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cross_para_qwen4_35b` | `qwen4-35b-a3b-iq4` (`max_tokens = 16384`) | 0.4706 `[0.3577, 0.5790]` | 6.2500 `[2.6656, 10.7094]` | 8.2917 `[3.7500, 14.2104]` | 0.4189 `[0.3165, 0.5250]` | +0.0517 `[-0.0922, +0.1924]` | 0.5347 `[0.4399, 0.6199]` |
| `cross_para_qwen38_27b` | `qwen3.8-27b-hq` (`max_tokens = 8192`) | 0.5615 `[0.4496, 0.6743]` | 4.6250 `[1.7917, 8.0417]` | 6.8333 `[2.9167, 11.6667]` | 0.4595 `[0.3448, 0.5775]` | +0.1020 `[-0.0789, +0.2691]` | 0.5544 `[0.4570, 0.6450]` |
| `cross_para_2m_qwen` | 2-model ensemble (both supported; avg score) | 0.4439 `[0.3259, 0.5628]` | 5.9583 `[2.3333, 10.2917]` | 8.0000 `[3.4990, 13.8333]` | 0.3919 `[0.2907, 0.4930]` | +0.0520 `[-0.1137, +0.2270]` | 0.5520 `[0.4459, 0.6443]` |

### Part B Decoupled Telemetry (`makes_substantive_claim`, `best_support_score`, `supporting_candidates`)

| Arm | `b1_makes_substantive_claim_rate` | `b2_makes_substantive_claim_rate` | `b1_mean_best_support_score` | `b2_mean_best_support_score` | `b1_mean_supporting_candidates` | `b2_mean_supporting_candidates` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cross_para_qwen4_35b` | 0.8717 | 0.8919 | 3.8075 | 3.4324 | 1.1337 | 1.0811 |
| `cross_para_qwen38_27b` | 0.8503 | 0.8784 | 4.7995 | 3.9730 | 1.1016 | 0.9189 |
| `cross_para_2m_qwen` | 0.8904 | 0.9054 | 4.3035 | 3.7027 | 1.1176 | 1.0000 |

### Part B Diagnostic Summary

- **Flag volume drops below `10` flags/doc across all 3 arms, but specificity against ablated controls is weak:** Cross-paragraph verification rescues `0.4439`–`0.5615` of `B1` (`C5_high_conf`) paragraphs, lowering `b1_unsupported_flags_per_doc` to `4.6250` (`cross_para_qwen38_27b`), `5.9583` (`cross_para_2m_qwen`), and `6.2500` (`cross_para_qwen4_35b`).
- **High false-rescue rate on `B2` ablated controls:** On `74` hard negative paragraphs whose local support sentences were explicitly deleted and excluded from the candidate pool, the verifiers still mark `0.3919`–`0.4595` as cross-paragraph supported (`delta_supported_rate` 95% CIs all cross `0.0`; `ablation_control_roc_auc` spans `0.5347`–`0.5544`). This indicates either genuine redundant support elsewhere in the same document for many `B2` paragraphs or overly permissive cross-paragraph entailment judgments by the local verifiers when given top-5 topically related sentences.

## Parity, Convergence & Verifier Execution Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise SHA-256 (`d112_g07_support_retrieval_and_cross_para.py`, prereg JSON, `freeze.json`) | Exact 3/3 match against pinned Step-1 digests | Pass |
| `verify-freeze` (pre-Step-2) | `ok = true`, `14` upstream raw-byte hashes, `1` file (`freeze.json`) | Pass |
| Corpus alignment (`mv84` ↔ `mv92/vectors.npz`) | `6,037` eval sentences, `24` docs, `5` folds | Pass |
| Part A eligibility & `MV-94` `B2` slice parity | `n_all_eligible = 250`, `n_mv94_b2_slice = 74` (exact match to `mv94/funnel_manifest.json`) | Pass |
| `hybrid_bge_bm25_evprior_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 9.603e-13` | Pass |
| Part B item parity (`mv94/funnel_manifest.json`) | `n_b1_items = 374`, `n_b2_ablated_items = 74`, `n_total_items = 448` | Pass |
| Arm 1 `qwen4_35b` (`qwen4-35b-a3b-iq4`, `max_tokens = 16384`) | `smoke_ok = true`, `requests_sent = 700`, `items_ok = 698`, `items_failed = 0`, `http_errors = 0`, `schema_fallbacks = 0`, `parse_repairs = 0`, `truncated_max_tokens = 0` | Pass |
| Arm 2 `qwen38_27b` (`qwen3.8-27b-hq`, `max_tokens = 8192`) | `smoke_ok = true`, `requests_sent = 700`, `items_ok = 698`, `items_failed = 0`, `http_errors = 0`, `schema_fallbacks = 0`, `parse_repairs = 0`, `truncated_max_tokens = 0` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every Part A & Part B metric and delta | Pass |

## Compute Leases & D-089 Unload Outcomes (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Premise `verify-freeze` | `33071b57fb` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `freeze.json` + `14` upstream hashes verified |
| `build-candidates` | `bab6557e53` | `cpu:2` | 2 | `29 s` | 0 | `ok = true`, `250` Part A (`74` B2 slice), `374` B1 + `74` B2 ablated |
| Arm 1 `verify --model-arm qwen4_35b` | `bdc03cbbb0` | `llm=qwen4-35b-a3b-iq4` | 2 | `10m 57s` | 0 | `698/698` OK, `0` failed, `0` HTTP/schema/parse/truncation errors, `$0.00` USD |
| Arm 1 D-089 conditional unload | `edd792b6df` | `llm=qwen4-35b-a3b-iq4` | — | `< 5 s` | 0 | `OK` (unloaded from llama-swap; sole lease) |
| Arm 2 `verify --model-arm qwen38_27b` | `add2356397` | `llm=qwen3.8-27b-hq` | 2 | `33m 01s` | 0 | `698/698` OK, `0` failed, `0` HTTP/schema/parse/truncation errors, `$0.00` USD |
| Arm 2 D-089 conditional unload | `1c9ac9e610` | `llm=qwen3.8-27b-hq` | — | `< 5 s` | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (shared with queued lease; D-089 conditional guard preserved) |
| `evaluate` | `a1eff16eef` | `cpu:2` | 2 | `51 s` | 0 | `ok = true`, all 3 pre-registered verdicts emitted |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv104-r313/`):**
  - `freeze.json`: `23e192e803ed63293a79d98322fdde9dbe5ef8149fe72bb0eb37646db345361c`
  - `candidates_manifest.json`: `0ba9c2e9cb55490e59bcc8944af489c4bcba4be7224ebed6bb4e38d93c792507`
  - `part_a_qwen4_35b.jsonl`: `18b7762c2baf4c90ba3a4769345a328facea875c2117d3c30e0e3d5a4a7dc235`
  - `part_b_qwen4_35b.jsonl`: `fb59fe175d47302fa82277251871830e41ec6fb104a830db6b3c95a36ab9d0aa`
  - `verify_summary_qwen4_35b.json`: `0f36597dad83457ea575bacd9cd33fa3c3f8d2150323b693b06b02bc661dd761`
  - `part_a_qwen38_27b.jsonl`: `430801dba19dd76cec0466f786e183ea937a3b8adc136bcc991f04d56ba08590`
  - `part_b_qwen38_27b.jsonl`: `81fda4950afe6655a94a50d3acbbde8c8f1a35926229743e9cc6d3fad77ec50e`
  - `verify_summary_qwen38_27b.json`: `a897e3fa220ee6869c76a445b540582727449ab055b26daf78891e5fc2d594d9`
  - `results.json`: `cb84c963ac9ac6aa1d0786a29cd2a367dda7ec8e2649c65a93486cd5da083253`
- **Frozen Step-1 code & preregistration (unmodified):**
  - `experiments/d112_g07_support_retrieval_and_cross_para.py`: `8504410f2e639e8f3984d2d3ce3ea9066c4f2cfad66fe73d9ff20e1c4839b51e`
  - `experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json`: `38a2f198421709fddc03b20a2e8a9df6ab507d756dd15cb3eba9c4aac03036af`
