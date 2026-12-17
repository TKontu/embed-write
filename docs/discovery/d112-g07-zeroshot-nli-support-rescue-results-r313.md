# MV-115 · D-112 `G-07.2` Zero-Shot Pretrained Factual-Grounding & NLI Cross-Encoder Support Retrieval Rescue: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 224, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend with **zero fine-tuning** and **zero new LLM calls**. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-115` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A546` (2026-12-17), executing the D-034-approved Step-1 freeze (`PR #1617`, merge `d24df60ed90420a3e268d348a74526a323cdd349`, strong-model `gemini-4-neon-high` D-034 review `ready-with-nits` `issuecomment-7803204956`) at pinned `main` base `229e64d7158cd5c35246ded8dc3040ab57f9cde9`.
- **Basis & population:** `6,037` eval sentences across `24` non-MV-33 discovery documents (`5` verbatim `MV-84` folds, `327` sections) aligned 1:1 between D-023-audited `mv84` and `mv92/vectors.npz`, with `250` `all_eligible` grounded claim+evidence paragraphs (`74` queries in the exact `MV-94` `B2` slice; `9,926` scored `(premise, hypothesis)` candidate pairs across `MV-112`'s frozen Stage-1 `hybrid_bge_bm25_evprior_oof` top-`40` pool; `0` position/distance/paragraph-index/section-id features used by any retriever, zero-shot scorer, or two-layer fusion).
- **Parity lock (`MV-104`, `MV-110`, `MV-112`):** Verified at `max_abs_diff = 0.0` (`<= 1e-12`) across `MV-104` (`4` checks), `MV-110` (`22` checks), and `MV-112` (`6` checks).
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED = 115100` on `all_eligible`, `B2_SLICE_BOOT_SEED = 116100` on `mv94_b2_74_slice`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and delta).
- **Zero-shot scoring, latency & cost:** 100% offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO`) RTX 3090 (`bfloat16_autocast`) inference for `yaxili96/FactCG-DeBERTa-v3-Large` (`median_ms = 162.92 ms`, `p95_ms = 360.05 ms`, `76.0% <= 250 ms`, `peak_vram_mb = 5578.69 MB`) and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`median_ms = 190.50 ms`, `p95_ms = 364.99 ms`, `72.0% <= 250 ms`, `peak_vram_mb = 4178.46 MB`). Pre-registered single-model `min(factcg.median_ms, deberta_nli.median_ms) = 162.92 ms <= 250.0 ms` (`under_250ms_per_query`); **combined sequential single-GPU latency for `two_layer_evprior_nli_fast_oof` (both models) is `factcg.median_ms + deberta_nli.median_ms = 353.43 ms` (`353.4259 ms`, exceeding `250.0 ms/query`; combined mean `418.79 ms`)**. Zero fine-tuning, zero new LLM calls, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv115-r313/` (`5` files: `freeze.json` + `4` Step-2 artifacts).

## Pre-Registered Verdicts (All 4 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_2_nli_rescue_bar_verdict` | **`no_gain_over_mv110`** | Max primary `Recall@5 = 0.6877` `[0.6330, 0.7567]` (`two_layer_evprior_nli_qwen38_oof`, `< 0.80`); best paired `Δ Recall@5` vs `mv110_two_layer_evprior_qwen38_oof` is `+0.0013` `[-0.0219, +0.0188]` (`ci_lo = -0.0219 <= 0.0`) on `all_eligible` | No primary arm clears `Recall@5 >= 0.80` AND `ci_lo >= 0.75`, and no primary arm has `delta_recall_at_5.ci_lo > 0.0` vs `mv110_two_layer_evprior_qwen38_oof` on `all_eligible` |
| `g07_2_fast_nli_vs_slow_llm_verdict` | **`slow_llm_beats_fast_nli_significantly`** | `two_layer_evprior_nli_fast_oof` `Recall@5 = 0.5527` vs `mv110_two_layer_evprior_qwen38_oof` `0.6863`; paired `Δ Recall@5 = -0.1337` `[-0.2268, -0.0649]` (`ci_lo = -0.2268 < -0.02`) on `all_eligible` | `two_layer_evprior_nli_fast_oof` neither matches `mv110_two_layer_evprior_qwen38_oof` nor keeps paired `delta_recall_at_5.ci_lo >= -0.02` on `all_eligible` |
| `g07_2_b2_slice_nli_verdict` | **`b2_slice_below_g07_2_bar`** | Max primary `Recall@5 = 0.7387` `[0.6285, 0.8309]` (`two_layer_evprior_nli_qwen38_oof`, `< 0.80`) on `mv94_b2_74_slice` | No primary arm clears `Recall@5 >= 0.80` on `mv94_b2_74_slice` |
| `nli_latency_viability_verdict` | **`under_250ms_per_query`** | RTX 3090 `bfloat16` top-`40` single-query `factcg.median_ms = 162.92 ms`, `deberta_nli.median_ms = 190.50 ms`, `min = 162.92 ms <= 250.0 ms` (note: sequential dual-model sum for `two_layer_evprior_nli_fast_oof` is `353.43 ms > 250.0 ms`) | Both medians strictly finite `> 0.0` and `min(factcg.median_ms, deberta_nli.median_ms) <= 250.0` |

## Slice 1: `all_eligible` (`n_queries = 250`, `24` docs, `2,000` bootstrap draws)

### All 10 Arms (5 Parity-Locked Baselines + 5 Primary MV-115 Arms)

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@20` (95% CI) | `Recall@40` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Fast baseline (Stage-1 OOF L2-logistic) | 0.6140 `[0.5141, 0.7006]` | 0.7160 `[0.6188, 0.8235]` | 0.2797 `[0.2351, 0.3534]` | 0.8197 `[0.7672, 0.8779]` | 0.8900 `[0.8616, 0.9335]` | 0.5124 `[0.4496, 0.6009]` | 0.4891 `[0.4179, 0.5718]` | 0.4368 `[0.3381, 0.5465]` |
| `mv110_evprior_rerank_2m_qwen` | Slow LLM baseline (top-20 2-model Borda) | 0.6680 `[0.6235, 0.7270]` | 0.7680 `[0.7036, 0.8449]` | 0.3173 `[0.2648, 0.3981]` | 0.8197 `[0.7664, 0.8773]` | 0.8900 `[0.8625, 0.9343]` | 0.5616 `[0.5067, 0.6327]` | 0.5437 `[0.4966, 0.6111]` | 0.5616 `[0.4757, 0.6805]` |
| `mv110_two_layer_evprior_qwen38_oof` | Slow LLM baseline (two-layer `qwen38_27b`) | 0.6863 `[0.6408, 0.7544]` | 0.7880 `[0.7165, 0.8636]` | 0.3380 `[0.2902, 0.3981]` | 0.8197 `[0.7698, 0.8785]` | 0.8900 `[0.8621, 0.9274]` | 0.5768 `[0.5146, 0.6450]` | 0.5616 `[0.5121, 0.6273]` | 0.5544 `[0.4708, 0.6752]` |
| `mv110_two_layer_evprior_2m_oof` | Slow LLM baseline (two-layer 2-model) | 0.6837 `[0.6330, 0.7514]` | 0.7800 `[0.7124, 0.8655]` | 0.3327 `[0.2862, 0.3889]` | 0.8197 `[0.7686, 0.8769]` | 0.8900 `[0.8633, 0.9343]` | 0.5757 `[0.5221, 0.6412]` | 0.5605 `[0.5113, 0.6248]` | 0.5552 `[0.4737, 0.6755]` |
| `mv112_two_layer_evprior_xenc_qwen2m_oof` | Hybrid baseline (`MV-112` `evprior` + `xenc` + 2-model LLM) | 0.6930 `[0.6380, 0.7511]` | 0.7920 `[0.7244, 0.8619]` | 0.3323 `[0.2896, 0.3858]` | 0.8197 `[0.7678, 0.8775]` | 0.8900 `[0.8627, 0.9288]` | 0.5707 `[0.5173, 0.6430]` | 0.5612 `[0.5091, 0.6221]` | 0.5568 `[0.4713, 0.6767]` |
| `factcg_zeroshot_top40` | Primary fast zero-shot (`FactCG-DeBERTa-v3-Large` top-40) | 0.0687 `[0.0489, 0.0891]` | 0.0920 `[0.0651, 0.1220]` | 0.0190 `[0.0056, 0.0340]` | 0.3870 `[0.3513, 0.4792]` | 0.8900 `[0.8620, 0.9325]` | 0.0952 `[0.0767, 0.1194]` | 0.0460 `[0.0302, 0.0641]` | 0.1744 `[0.1225, 0.3043]` |
| `deberta_nli_zeroshot_top40` | Primary fast zero-shot (`DeBERTa-NLI` top-40) | 0.2153 `[0.1807, 0.2908]` | 0.2880 `[0.2396, 0.3629]` | 0.0840 `[0.0591, 0.1270]` | 0.4610 `[0.4339, 0.5108]` | 0.8900 `[0.8627, 0.9298]` | 0.2046 `[0.1793, 0.2540]` | 0.1605 `[0.1369, 0.2093]` | 0.2568 `[0.2000, 0.4163]` |
| `two_layer_evprior_nli_fast_oof` | Primary fast two-layer OOF (`evprior` + `FactCG` + `DeBERTa-NLI`) | 0.5527 `[0.4525, 0.6397]` | 0.6680 `[0.5674, 0.7721]` | 0.2700 `[0.2297, 0.3214]` | 0.7387 `[0.6610, 0.8206]` | 0.8900 `[0.8621, 0.9327]` | 0.4874 `[0.4276, 0.5558]` | 0.4522 `[0.3812, 0.5191]` | 0.4352 `[0.3464, 0.5594]` |
| `two_layer_evprior_nli_qwen38_oof` | Primary hybrid OOF (`evprior` + `FactCG` + `DeBERTa-NLI` + `qwen38`) | 0.6877 `[0.6330, 0.7567]` | 0.7840 `[0.7218, 0.8601]` | 0.3257 `[0.2808, 0.3889]` | 0.8197 `[0.7697, 0.8785]` | 0.8900 `[0.8643, 0.9329]` | 0.5679 `[0.5185, 0.6372]` | 0.5586 `[0.5080, 0.6299]` | 0.5528 `[0.4669, 0.6688]` |
| `two_layer_evprior_nli_qwen2m_oof` | Primary hybrid OOF (`evprior` + `FactCG` + `DeBERTa-NLI` + 2-model LLM) | 0.6797 `[0.6183, 0.7471]` | 0.7760 `[0.7042, 0.8564]` | 0.3357 `[0.2883, 0.3876]` | 0.8197 `[0.7684, 0.8783]` | 0.8900 `[0.8636, 0.9319]` | 0.5726 `[0.5154, 0.6379]` | 0.5576 `[0.5012, 0.6192]` | 0.5520 `[0.4624, 0.6720]` |

### Paired Deltas on `all_eligible` (`n_queries = 250`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `factcg_zeroshot_top40_minus_mv104_evprior_oof` | -0.5453 `[-0.6342, -0.4487]` | -0.6240 `[-0.7303, -0.5112]` | -0.4172 `[-0.4971, -0.3552]` | -0.4431 `[-0.5262, -0.3655]` |
| `factcg_zeroshot_top40_minus_mv110_two_layer_evprior_qwen38_oof` | -0.6177 `[-0.6794, -0.5715]` | -0.6960 `[-0.7686, -0.6341]` | -0.4815 `[-0.5435, -0.4231]` | -0.5156 `[-0.5845, -0.4650]` |
| `factcg_zeroshot_top40_minus_mv110_two_layer_evprior_2m_oof` | -0.6150 `[-0.6789, -0.5643]` | -0.6880 `[-0.7722, -0.6242]` | -0.4805 `[-0.5417, -0.4281]` | -0.5145 `[-0.5756, -0.4663]` |
| `factcg_zeroshot_top40_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.6243 `[-0.6822, -0.5614]` | -0.7000 `[-0.7634, -0.6346]` | -0.4755 `[-0.5491, -0.4208]` | -0.5152 `[-0.5769, -0.4643]` |
| `deberta_nli_zeroshot_top40_minus_mv104_evprior_oof` | -0.3987 `[-0.4871, -0.2773]` | -0.4280 `[-0.5458, -0.2898]` | -0.3078 `[-0.3966, -0.2203]` | -0.3286 `[-0.4120, -0.2414]` |
| `deberta_nli_zeroshot_top40_minus_mv110_two_layer_evprior_qwen38_oof` | -0.4710 `[-0.5228, -0.3991]` | -0.5000 `[-0.5686, -0.4210]` | -0.3721 `[-0.4338, -0.2986]` | -0.4011 `[-0.4602, -0.3331]` |
| `deberta_nli_zeroshot_top40_minus_mv110_two_layer_evprior_2m_oof` | -0.4683 `[-0.5357, -0.3853]` | -0.4920 `[-0.5767, -0.3965]` | -0.3710 `[-0.4284, -0.3019]` | -0.4001 `[-0.4584, -0.3294]` |
| `deberta_nli_zeroshot_top40_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.4777 `[-0.5443, -0.3756]` | -0.5040 `[-0.5808, -0.4044]` | -0.3660 `[-0.4313, -0.3038]` | -0.4007 `[-0.4601, -0.3216]` |
| `two_layer_evprior_nli_fast_oof_minus_mv104_evprior_oof` | -0.0613 `[-0.1189, -0.0235]` | -0.0480 `[-0.1124, -0.0053]` | -0.0250 `[-0.0682, -0.0028]` | -0.0369 `[-0.0835, -0.0136]` |
| `two_layer_evprior_nli_fast_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.1337 `[-0.2268, -0.0649]` | -0.1200 `[-0.2085, -0.0497]` | -0.0893 `[-0.1435, -0.0413]` | -0.1094 `[-0.1781, -0.0584]` |
| `two_layer_evprior_nli_fast_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.1310 `[-0.2135, -0.0776]` | -0.1120 `[-0.1840, -0.0580]` | -0.0883 `[-0.1428, -0.0425]` | -0.1083 `[-0.1706, -0.0607]` |
| `two_layer_evprior_nli_fast_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.1403 `[-0.2097, -0.0839]` | -0.1240 `[-0.1939, -0.0617]` | -0.0833 `[-0.1430, -0.0348]` | -0.1090 `[-0.1677, -0.0604]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv104_evprior_oof` | +0.0737 `[+0.0213, +0.1313]` | +0.0680 `[+0.0066, +0.1404]` | +0.0555 `[-0.0050, +0.1044]` | +0.0696 `[+0.0113, +0.1210]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof` | +0.0013 `[-0.0219, +0.0188]` | -0.0040 `[-0.0266, +0.0174]` | -0.0088 `[-0.0205, +0.0034]` | -0.0030 `[-0.0146, +0.0070]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv110_two_layer_evprior_2m_oof` | +0.0040 `[-0.0192, +0.0278]` | +0.0040 `[-0.0209, +0.0330]` | -0.0078 `[-0.0148, -0.0017]` | -0.0019 `[-0.0124, +0.0077]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0053 `[-0.0250, +0.0297]` | -0.0080 `[-0.0287, +0.0263]` | -0.0028 `[-0.0148, +0.0076]` | -0.0025 `[-0.0104, +0.0117]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv104_evprior_oof` | +0.0657 `[+0.0159, +0.1190]` | +0.0600 `[+0.0053, +0.1223]` | +0.0602 `[-0.0042, +0.1097]` | +0.0685 `[+0.0112, +0.1206]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0067 `[-0.0393, +0.0157]` | -0.0120 `[-0.0435, +0.0106]` | -0.0041 `[-0.0215, +0.0115]` | -0.0040 `[-0.0241, +0.0100]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.0040 `[-0.0271, +0.0120]` | -0.0040 `[-0.0274, +0.0132]` | -0.0030 `[-0.0201, +0.0078]` | -0.0029 `[-0.0158, +0.0053]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.0133 `[-0.0307, +0.0107]` | -0.0160 `[-0.0347, +0.0083]` | +0.0020 `[-0.0104, +0.0107]` | -0.0036 `[-0.0094, +0.0011]` |

## Slice 2: `mv94_b2_74_slice` (`n_queries = 74`, `24` docs, `2,000` bootstrap draws)

### All 10 Arms (5 Parity-Locked Baselines + 5 Primary MV-115 Arms)

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@20` (95% CI) | `Recall@40` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Fast baseline (Stage-1 OOF L2-logistic) | 0.6881 `[0.6044, 0.7696]` | 0.7973 `[0.7105, 0.8841]` | 0.4088 `[0.3122, 0.5052]` | 0.8863 `[0.8101, 0.9509]` | 0.9392 `[0.8961, 0.9811]` | 0.6185 `[0.5222, 0.7198]` | 0.5909 `[0.4970, 0.6817]` | 0.5216 `[0.4341, 0.6328]` |
| `mv110_evprior_rerank_2m_qwen` | Slow LLM baseline (top-20 2-model Borda) | 0.7309 `[0.6408, 0.8138]` | 0.8514 `[0.7531, 0.9286]` | 0.3727 `[0.2657, 0.4811]` | 0.8863 `[0.8044, 0.9483]` | 0.9392 `[0.8930, 0.9798]` | 0.6223 `[0.5233, 0.7157]` | 0.6044 `[0.5097, 0.6962]` | 0.6189 `[0.5167, 0.7333]` |
| `mv110_two_layer_evprior_qwen38_oof` | Slow LLM baseline (two-layer `qwen38_27b`) | 0.7410 `[0.6199, 0.8389]` | 0.8514 `[0.7273, 0.9429]` | 0.4178 `[0.3122, 0.5123]` | 0.8863 `[0.8158, 0.9493]` | 0.9392 `[0.8939, 0.9786]` | 0.6601 `[0.5535, 0.7556]` | 0.6348 `[0.5232, 0.7305]` | 0.6135 `[0.5091, 0.7265]` |
| `mv110_two_layer_evprior_2m_oof` | Slow LLM baseline (two-layer 2-model) | 0.7320 `[0.6273, 0.8244]` | 0.8378 `[0.7391, 0.9211]` | 0.3874 `[0.2892, 0.4797]` | 0.8863 `[0.8128, 0.9481]` | 0.9392 `[0.8943, 0.9778]` | 0.6411 `[0.5392, 0.7263]` | 0.6178 `[0.5204, 0.7057]` | 0.6027 `[0.4971, 0.7151]` |
| `mv112_two_layer_evprior_xenc_qwen2m_oof` | Hybrid baseline (`MV-112` `evprior` + `xenc` + 2-model LLM) | 0.7173 `[0.5922, 0.8235]` | 0.8243 `[0.7058, 0.9231]` | 0.3739 `[0.2719, 0.4815]` | 0.8863 `[0.8105, 0.9498]` | 0.9392 `[0.8941, 0.9795]` | 0.6312 `[0.5232, 0.7233]` | 0.6065 `[0.5022, 0.7020]` | 0.6081 `[0.5105, 0.7246]` |
| `factcg_zeroshot_top40` | Primary fast zero-shot (`FactCG-DeBERTa-v3-Large` top-40) | 0.0552 `[0.0189, 0.0951]` | 0.0811 `[0.0294, 0.1343]` | 0.0034 `[0.0000, 0.0110]` | 0.5225 `[0.4444, 0.6107]` | 0.9392 `[0.8941, 0.9795]` | 0.0978 `[0.0747, 0.1317]` | 0.0338 `[0.0121, 0.0609]` | 0.3081 `[0.1905, 0.4618]` |
| `deberta_nli_zeroshot_top40` | Primary fast zero-shot (`DeBERTa-NLI` top-40) | 0.2511 `[0.1691, 0.3415]` | 0.3108 `[0.2253, 0.4118]` | 0.0788 `[0.0200, 0.1469]` | 0.5045 `[0.4214, 0.5994]` | 0.9392 `[0.8981, 0.9799]` | 0.2053 `[0.1443, 0.2788]` | 0.1698 `[0.1093, 0.2405]` | 0.3676 `[0.2578, 0.5082]` |
| `two_layer_evprior_nli_fast_oof` | Primary fast two-layer OOF (`evprior` + `FactCG` + `DeBERTa-NLI`) | 0.5901 `[0.5047, 0.6789]` | 0.7432 `[0.6456, 0.8462]` | 0.3243 `[0.2330, 0.4188]` | 0.7477 `[0.6556, 0.8333]` | 0.9392 `[0.8935, 0.9785]` | 0.5335 `[0.4377, 0.6397]` | 0.4939 `[0.4098, 0.5805]` | 0.5216 `[0.4258, 0.6329]` |
| `two_layer_evprior_nli_qwen38_oof` | Primary hybrid OOF (`evprior` + `FactCG` + `DeBERTa-NLI` + `qwen38`) | 0.7387 `[0.6285, 0.8309]` | 0.8514 `[0.7342, 0.9419]` | 0.3806 `[0.2701, 0.4822]` | 0.8863 `[0.8134, 0.9509]` | 0.9392 `[0.8961, 0.9808]` | 0.6309 `[0.5278, 0.7182]` | 0.6198 `[0.5130, 0.7091]` | 0.6108 `[0.5070, 0.7226]` |
| `two_layer_evprior_nli_qwen2m_oof` | Primary hybrid OOF (`evprior` + `FactCG` + `DeBERTa-NLI` + 2-model LLM) | 0.7320 `[0.6180, 0.8277]` | 0.8378 `[0.7143, 0.9273]` | 0.3739 `[0.2660, 0.4818]` | 0.8863 `[0.8133, 0.9470]` | 0.9392 `[0.8949, 0.9805]` | 0.6287 `[0.5256, 0.7278]` | 0.6116 `[0.4986, 0.7071]` | 0.6000 `[0.5012, 0.7143]` |

### Paired Deltas on `mv94_b2_74_slice` (`n_queries = 74`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `factcg_zeroshot_top40_minus_mv104_evprior_oof` | -0.6329 `[-0.7181, -0.5546]` | -0.7162 `[-0.8088, -0.6269]` | -0.5207 `[-0.6234, -0.4252]` | -0.5572 `[-0.6554, -0.4675]` |
| `factcg_zeroshot_top40_minus_mv110_two_layer_evprior_qwen38_oof` | -0.6858 `[-0.7650, -0.5845]` | -0.7703 `[-0.8493, -0.6579]` | -0.5623 `[-0.6570, -0.4533]` | -0.6011 `[-0.6829, -0.4992]` |
| `factcg_zeroshot_top40_minus_mv110_two_layer_evprior_2m_oof` | -0.6768 `[-0.7558, -0.5944]` | -0.7568 `[-0.8313, -0.6712]` | -0.5433 `[-0.6261, -0.4469]` | -0.5840 `[-0.6573, -0.4980]` |
| `factcg_zeroshot_top40_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.6622 `[-0.7481, -0.5660]` | -0.7432 `[-0.8333, -0.6323]` | -0.5334 `[-0.6200, -0.4248]` | -0.5727 `[-0.6612, -0.4712]` |
| `deberta_nli_zeroshot_top40_minus_mv104_evprior_oof` | -0.4369 `[-0.5585, -0.3083]` | -0.4865 `[-0.6234, -0.3333]` | -0.4132 `[-0.5430, -0.2712]` | -0.4211 `[-0.5353, -0.2887]` |
| `deberta_nli_zeroshot_top40_minus_mv110_two_layer_evprior_qwen38_oof` | -0.4899 `[-0.6206, -0.3293]` | -0.5405 `[-0.6791, -0.3788]` | -0.4548 `[-0.5959, -0.2858]` | -0.4650 `[-0.5986, -0.2983]` |
| `deberta_nli_zeroshot_top40_minus_mv110_two_layer_evprior_2m_oof` | -0.4809 `[-0.6115, -0.3386]` | -0.5270 `[-0.6575, -0.3648]` | -0.4358 `[-0.5602, -0.2823]` | -0.4479 `[-0.5709, -0.2887]` |
| `deberta_nli_zeroshot_top40_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.4662 `[-0.6049, -0.3079]` | -0.5135 `[-0.6559, -0.3437]` | -0.4259 `[-0.5565, -0.2650]` | -0.4367 `[-0.5723, -0.2788]` |
| `two_layer_evprior_nli_fast_oof_minus_mv104_evprior_oof` | -0.0980 `[-0.1822, -0.0214]` | -0.0541 `[-0.1525, +0.0423]` | -0.0850 `[-0.1665, -0.0121]` | -0.0970 `[-0.1715, -0.0317]` |
| `two_layer_evprior_nli_fast_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.1509 `[-0.2557, -0.0422]` | -0.1081 `[-0.2167, +0.0000]` | -0.1266 `[-0.2181, -0.0314]` | -0.1409 `[-0.2390, -0.0402]` |
| `two_layer_evprior_nli_fast_oof_minus_mv110_two_layer_evprior_2m_oof` | -0.1419 `[-0.2500, -0.0339]` | -0.0946 `[-0.2027, +0.0143]` | -0.1075 `[-0.2018, -0.0048]` | -0.1239 `[-0.2200, -0.0299]` |
| `two_layer_evprior_nli_fast_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | -0.1273 `[-0.2393, -0.0107]` | -0.0811 `[-0.1936, +0.0333]` | -0.0976 `[-0.1998, +0.0112]` | -0.1126 `[-0.2131, -0.0045]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv104_evprior_oof` | +0.0507 `[-0.0141, +0.1036]` | +0.0541 `[-0.0189, +0.1250]` | +0.0124 `[-0.0912, +0.1117]` | +0.0288 `[-0.0690, +0.1096]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0023 `[-0.0353, +0.0266]` | +0.0000 `[-0.0357, +0.0408]` | -0.0292 `[-0.0748, +0.0011]` | -0.0151 `[-0.0380, +0.0044]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv110_two_layer_evprior_2m_oof` | +0.0068 `[-0.0459, +0.0586]` | +0.0135 `[-0.0411, +0.0758]` | -0.0102 `[-0.0292, +0.0057]` | +0.0020 `[-0.0195, +0.0253]` |
| `two_layer_evprior_nli_qwen38_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0214 `[-0.0217, +0.0680]` | +0.0270 `[-0.0235, +0.0845]` | -0.0003 `[-0.0249, +0.0228]` | +0.0132 `[-0.0098, +0.0402]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv104_evprior_oof` | +0.0439 `[-0.0248, +0.0951]` | +0.0405 `[-0.0294, +0.1013]` | +0.0102 `[-0.1016, +0.1106]` | +0.0206 `[-0.0731, +0.1051]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv110_two_layer_evprior_qwen38_oof` | -0.0090 `[-0.0400, +0.0122]` | -0.0135 `[-0.0445, +0.0000]` | -0.0314 `[-0.0801, -0.0017]` | -0.0233 `[-0.0474, -0.0030]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv110_two_layer_evprior_2m_oof` | +0.0000 `[-0.0513, +0.0498]` | +0.0000 `[-0.0520, +0.0533]` | -0.0123 `[-0.0349, +0.0134]` | -0.0062 `[-0.0278, +0.0140]` |
| `two_layer_evprior_nli_qwen2m_oof_minus_mv112_two_layer_evprior_xenc_qwen2m_oof` | +0.0146 `[-0.0263, +0.0535]` | +0.0135 `[-0.0300, +0.0610]` | -0.0024 `[-0.0112, +0.0060]` | +0.0050 `[-0.0131, +0.0234]` |

## Zero-Shot Scoring Telemetry & RTX 3090 Latency Benchmark (`score_summary.json`, `latency_benchmark.json`)

- **Device & precision:** `NVIDIA GeForce RTX 3090` (`cuda`, `bfloat16_autocast`), `n_queries = 250`, `n_pairs = 9,926`, total `score` wall time `150.79 s` (`3m` inside `20m` lease `8dca9bf5c0`, peak GPU `6.0 / 24 GB`).
- **Pre-scoring synthetic polarity checks (both passed before real candidate scoring):**
  - `FactCG-DeBERTa-v3-Large` (`grounded_label_idx = 1`, `ungrounded_label_idx = 0`): `ok = true`, `entailed_grounded_logit = +0.783203125`, `contradicted_grounded_logit = -0.392578125`.
  - `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`entail = 0`, `neutral = 1`, `contra = 2`): `ok = true`, `entailed_minus_contra = +8.46875`, `contradicted_minus_contra = -8.796875`.
- **Single-query top-`40` RTX 3090 latency benchmark (`batch_size_candidates = 40`, `timing_scope = gpu_top40_batch_forward_pass_with_h2d_copy_after_pretokenization`, `n_warmup = 5`, `n_bench = 50`):**

| Model / Deployment Mode | `median_ms` | `p95_ms` | `mean_ms` | `pct_under_250ms` | `peak_vram_mb` | Verdict / Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `factcg` (`FactCG-DeBERTa-v3-Large`) | `162.92 ms` (`162.9224`) | `360.05 ms` (`360.0528`) | `201.20 ms` (`201.1959`) | `76.0%` | `5578.69 MB` | Single-model `<= 250 ms` |
| `deberta_nli` (`DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) | `190.50 ms` (`190.5036`) | `364.99 ms` (`364.9860`) | `217.59 ms` (`217.5915`) | `72.0%` | `4178.46 MB` | Single-model `<= 250 ms` |
| Pre-registered `min(factcg.median_ms, deberta_nli.median_ms)` | **`162.92 ms`** (`162.9224`) | — | — | — | — | Triggers `under_250ms_per_query` (`<= 250.0 ms`) |
| Combined sequential dual-model (`factcg.median_ms + deberta_nli.median_ms`) for `two_layer_evprior_nli_fast_oof` | **`353.43 ms`** (`353.4259`) | — | `418.79 ms` (`418.7875`) | — | — | Exceeds `250.0 ms/query` on a single GPU (reported per D-034 review minor #3) |

## Diagnostic Summary

- **Zero-shot sentence-level factual-grounding and NLI entailment do not transfer to academic claim-evidence support retrieval:** Both `FactCG-DeBERTa-v3-Large` and `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` pass their deterministic synthetic entailment-vs-contradiction polarity checks before scoring, yet rank real academic support candidates far below Stage-1 retrieval (`factcg_zeroshot_top40` `Recall@5 = 0.0687` `[0.0489, 0.0891]`, `-0.5453` vs `mv104_evprior_oof`; `deberta_nli_zeroshot_top40` `Recall@5 = 0.2153` `[0.1807, 0.2908]`, `-0.3987` vs `mv104_evprior_oof`). In the 5-fold OOF L2-logistic fusion (`two_layer_evprior_nli_fast_oof`), `factcg_grounded_logit` receives a small negative weight on all 5 folds (`-0.1349` to `-0.0430`), `nli_contra_logit` receives a negative weight (`-0.2564` to `-0.1883`), and `nli_entail_logit` hovers near zero (`-0.0142` to `+0.0861`), dragging fast two-layer `Recall@5` down to `0.5527` (`-0.0613` `[-0.1189, -0.0235]` vs `mv104_evprior_oof` and `-0.1337` `[-0.2268, -0.0649]` vs `mv110_two_layer_evprior_qwen38_oof`), yielding `slow_llm_beats_fast_nli_significantly`.
- **Adding zero-shot FactCG + DeBERTa-NLI logits to `MV-110` slow-LLM fusion adds no reliable gain:** `two_layer_evprior_nli_qwen38_oof` reaches `Recall@5 = 0.6877` `[0.6330, 0.7567]` on `all_eligible` (`+0.0013` `[-0.0219, +0.0188]` vs `mv110_two_layer_evprior_qwen38_oof`, `-0.0053` `[-0.0250, +0.0297]` vs `mv112_two_layer_evprior_xenc_qwen2m_oof`) and `0.7387` `[0.6285, 0.8309]` on `mv94_b2_74_slice` (`-0.0023` `[-0.0353, +0.0266]` vs `mv110_two_layer_evprior_qwen38_oof`), while `two_layer_evprior_nli_qwen2m_oof` scores `0.6797` (`all_eligible`) and `0.7320` (`mv94_b2_74_slice`), yielding `no_gain_over_mv110` and `b2_slice_below_g07_2_bar`.
- **Latency nuance (D-034 review minor #3):** Each individual DeBERTa-v3-Large cross-encoder meets the pre-registered `<= 250 ms/query` median bar (`162.92 ms` and `190.50 ms`, yielding `under_250ms_per_query`), though tail `p95_ms` reaches `360.05 ms` / `364.99 ms`, and running both models sequentially on a single RTX 3090 for `two_layer_evprior_nli_fast_oof` takes `353.43 ms` median (`418.79 ms` mean), above `250 ms/query`.
- **Position-blindness diagnostic (`same_section_hit_share`):** Across the 5 primary `MV-115` arms on `all_eligible`, `same_section_hit_share` spans `0.1744` (`factcg_zeroshot_top40`) to `0.5528` (`two_layer_evprior_nli_qwen38_oof`), confirming `44.7%`–`82.6%` of top-5 hits come from other sections with zero position or section-id features.

## Parity, Convergence & Execution Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise SHA-256 (`d112_g07_zeroshot_nli_support_rescue.py`, prereg JSON, `freeze.json`) | Exact 3/3 match against pinned Step-1 digests on `229e64d7158cd5c35246ded8dc3040ab57f9cde9` | Pass |
| `verify-freeze` (pre-Step-2) | `ok = true`, `36` upstream raw-byte hashes via `realpath`, `1` file (`freeze.json`) | Pass |
| Pre-scoring polarity checks (`score_summary.json`) | `factcg_polarity_check.ok = true` (`grounded_label_idx = 1`), `deberta_nli_polarity_check.ok = true` (`entail = 0`, `contra = 2`) | Pass |
| `MV-104` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` across all `4` checks | Pass |
| `MV-110` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` across all `22` checks | Pass |
| `MV-112` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` across all `6` checks | Pass |
| `two_layer_evprior_nli_fast_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 1.275e-13` | Pass |
| `two_layer_evprior_nli_qwen38_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 1.513e-13` | Pass |
| `two_layer_evprior_nli_qwen2m_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 2.210e-13` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every metric and delta across both slices | Pass |

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Premise `verify-freeze` | `f69fd0a5a3` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `freeze.json` + `36` upstream hashes verified |
| Step 2 `score` (zero-shot inference + RTX 3090 latency benchmark) | `8dca9bf5c0` | `gpu.3090:1`, `cpu:4` | 4 | `3m` (`150.79 s` GPU wall; queued `65m`) | 0 | `ok = true`, `n_queries = 250`, `n_pairs = 9,926`, `min_median_ms = 162.92 ms`, peak GPU `6.0 / 24 GB`, `$0.00` USD |
| Step 2 `evaluate` (5-fold OOF fusion + bootstrap + verdicts) | `1cdd2a4050` | `cpu:2` | 2 | `1m 3s` | 0 | `ok = true`, all `4` pre-registered verdicts emitted, `max_abs_diff = 0.0` on `MV-104`/`MV-110`/`MV-112` parity |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv115-r313/`):**
  - `freeze.json`: `efc6bc2b999ce50a432a4adad91d82926efe94036af3f095f6f44624869aad39`
  - `zeroshot_scores.npz`: `82ec18131d142e42de16bbba7e2ce574566bd46ed64628b7711ee3cf3e038c91`
  - `score_summary.json`: `b3abe3e07f80d26767615dda56ada2f794017c573e70dba9a7bbf98dbae4178f`
  - `latency_benchmark.json`: `b362126cc3177931b9904a7d316a54567258fb7c0f4d146ba4044a5f5aa51c71`
  - `results.json`: `f92455ed06ff6489947b09bdabe7efdaaa692d0be36b83c973e856b08197a1dd`
- **Frozen Step-1 code & preregistration (unmodified):**
  - `experiments/d112_g07_zeroshot_nli_support_rescue.py`: `2405cec2c23634e1392a58ac225e776393237bb427674a25e1b5cfd64e34c30d`
  - `experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json`: `791d7c4ff2d2afa4e1518b622107936df5dcd5ad0f6535683499c5717f16b499`
