# MV-106 · D-112 `G-06` Content-Controlled Register-Fit Discovery — Cross-Generator Local LLM Default-Style Rewrites (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`) & 5-Fold Doc-Held-Out Benchmark: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** first operational discovery for `G-06` register fit (`docs/todo-01-experiments.md` `G-06.1`–`G-06.3`, `RG-01`–`RG-05`; Round 212) on the `24`-doc `5×` `MV-84` discovery corpus (`6,037` zero-overlap eval sentences / `5` verbatim document folds). It is **NOT** a `G-06` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment** (`0` expert judgment), keeps locked private `test_half` completely untouched, incurred **`$0.00` USD** cloud spend (100% offline invariant I9), and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.

- **Row & lane:** MV-106 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A518` (2026-12-17), pinned at base SHA `b2bdc64c0afa8a5d7f484b277f1ab0918bf0241e` (Step 1 blind freeze merged at `f8cd5fbfcc7d8d3740789475c1db2038204344d8`, `PR #1592`, independent strong-model D-034 review `ready-with-nits` `issuecomment-7795033879`).
- **Frozen Step-1 code & preregistration unmodified:** `experiments/d112_g06_register_fit_discovery.py` (`8a4894db2c638be42792084d70a0d3216696d23e26cc9035053c7e30aa0fe242`), `experiments/preregistration/d112_g06_register_fit_discovery.json` (`765bcb70492616e14455ea9c177c8231fa22abe21ec277fd1d1981c4f121e4ea`), and `/work/embed-write/output/moves/mv106-r313/freeze.json` (`c894e4eccabebbc5eb637f209749fdf0e21ca20612d4a2a88dcf4599059384fb`).
- **Bootstrap & seeds:** `DRAW_SEED = 106001`, `QUERY_SHUFFLE_SEED = 106002`, `BOOT_SEED = 106100` (`2000` whole-document cluster bootstrap draws over `24` docs).

## 1. Pre-Registered Verdicts (3 Axes, Verbatim)

| Verdict Axis | Outcome | Basis (`results.json`) |
| --- | --- | --- |
| `g06_register_bar_verdict` | **`below_g06_bar`** | Best arm (`bge_doc_centred_logreg_oof`) reaches pooled same-gen `roc_auc = 0.6388` (`ci_lo = 0.6141`) and pooled cross-gen `roc_auc = 0.6149` (`ci_lo = 0.5894`), both below the `0.80` (`ci_lo >= 0.75`) bar |
| `g06_topic_confound_verdict` | **`topic_dominated_or_null`** | Pooled cross-gen `roc_auc` for `bge_doc_centred_logreg_oof` (`0.6149`, `ci_lo = 0.5894`) and `combined_all_oof` (`0.5937`, `ci_lo = 0.5692`) both fall below the `0.65` threshold |
| `g06_arm_comparison_verdict` | **`combined_beats_profile_and_surface`** | `combined_all_oof` beats both `bge_genre_profile_dist` (`delta_roc_auc = +0.0792`, `ci_lo = +0.0510`) and `rg04_surface_features_logreg_oof` (`delta_roc_auc = +0.1093`, `ci_lo = +0.0844`) on pooled cross-gen `roc_auc` |

## 2. Pair Sampling, Rewrite Content-Preservation Telemetry & BGE-M3 Parity

- **Sampling (`build-pairs`):** `4510` eligible sentences across `24` docs -> **`n_sampled = 468`** (`counts_by_fold`: `0: 100`, `1: 100`, `2: 100`, `3: 80`, `4: 88`). Paired intersection valid under both generators: **`n_both_valid = 459`** (`0.9808` of sampled).

| Generator Arm | Model (`$GQ_MODEL`) | `max_tokens` | `smoke_ok` | `requests_sent` | `n_total` | `n_ok` | `n_valid` | `valid_rate` | `n_failed` | `n_truncated` | `n_identical` | `n_length_out_of_range` | `n_number_mismatch` | `http_errors` | `schema_fallbacks` | `parse_repairs` |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4_35b` | `qwen4-35b-a3b-iq4` | 16384 | `true` | 470 | 468 | 468 | 461 | 0.9850 | 0 | 0 | 0 | 1 | 6 | 0 | 0 | 0 |
| `qwen38_27b` | `qwen3.8-27b-hq` | 8192 | `true` | 470 | 468 | 468 | 462 | 0.9872 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |

- **Offline `BAAI/bge-m3` parity check (`embed-rewrites`):** `dim = 1024`, `n_items = 468`, `n_qwen4_valid = 461`, `n_qwen38_valid = 462`, `n_both_valid = 459`, `parity_ok = true`, **`max_abs_diff = 4.788754e-06`**, **`min_cosine = 0.9999999990`** (threshold: `max_abs_diff <= 1e-3` or `min_cosine >= 0.9999`). Note: the first GPU `bf16` autocast attempt (`gpu.3090:1`, lease `689b104ae0`) tripped the frozen parity guard (`max_abs_diff = 0.00294761`, `min_cosine = 0.99957`) against the `fp32`-encoded pinned `mv92/vectors.npz`; re-running with the frozen CLI flag `--device cpu` (full `fp32`, zero code modifications, lease `346d9a45d6`) achieved exact `fp32` parity in 2m50s.

## 3. 7-Arm Benchmark Across All 6 Evaluation Regimes (5-Fold Doc-Held-Out OOF, `n_both_valid = 459`)

### 3.1 Same-Generator OOF: `qwen4_35b` (`qwen4-35b-a3b-iq4`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_genre_profile_dist` | 0.5114 [0.4996, 0.5230] | 0.5106 [0.5009, 0.5239] | 0.5490 [0.5000, 0.5946] | +0.0020 [-0.0000, +0.0040] | 0.5277 [0.4075, 0.6276] |
| `bge_doc_centred_profile_dist` | 0.4927 [0.4833, 0.5023] | 0.4992 [0.4915, 0.5121] | 0.4902 [0.4461, 0.5315] | -0.0015 [-0.0053, +0.0024] | 0.1019 [0.0072, 0.2067] |
| `bge_corpus_vs_llm_logreg_oof` | 0.6351 [0.6116, 0.6588] | 0.6187 [0.5982, 0.6457] | 0.8235 [0.7902, 0.8581] | +0.1832 [+0.1412, +0.2232] | 0.0021 [0.0018, 0.1408] |
| `bge_doc_centred_logreg_oof` | 0.6400 [0.6151, 0.6660] | 0.6248 [0.6056, 0.6521] | 0.8301 [0.7881, 0.8734] | +0.1930 [+0.1539, +0.2321] | 0.0572 [0.0031, 0.1613] |
| `rg04_surface_features_logreg_oof` | 0.5521 [0.5331, 0.5698] | 0.5398 [0.5272, 0.5585] | 0.6590 [0.6087, 0.7082] | +0.0079 [+0.0050, +0.0107] | 0.1166 [0.0304, 0.2062] |
| `combined_bge_profile_clf_oof` | 0.6283 [0.6034, 0.6540] | 0.5980 [0.5738, 0.6316] | 0.7429 [0.6970, 0.7891] | +0.0482 [+0.0379, +0.0587] | 0.1352 [0.0220, 0.2490] |
| `combined_all_oof` | 0.6313 [0.6098, 0.6539] | 0.6137 [0.5889, 0.6480] | 0.7647 [0.7199, 0.8072] | +0.0522 [+0.0422, +0.0624] | 0.1113 [0.0094, 0.2254] |

### 3.2 Same-Generator OOF: `qwen38_27b` (`qwen3.8-27b-hq`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_genre_profile_dist` | 0.5176 [0.5057, 0.5312] | 0.5138 [0.5055, 0.5270] | 0.5730 [0.5240, 0.6231] | +0.0034 [+0.0013, +0.0056] | 0.5277 [0.4075, 0.6276] |
| `bge_doc_centred_profile_dist` | 0.4979 [0.4869, 0.5084] | 0.5011 [0.4907, 0.5151] | 0.4662 [0.4205, 0.5108] | +0.0005 [-0.0043, +0.0054] | 0.1019 [0.0072, 0.2067] |
| `bge_corpus_vs_llm_logreg_oof` | 0.6290 [0.6033, 0.6585] | 0.6139 [0.5859, 0.6528] | 0.7669 [0.7154, 0.8196] | +0.1845 [+0.1427, +0.2278] | 0.1373 [0.0329, 0.2442] |
| `bge_doc_centred_logreg_oof` | 0.6376 [0.6097, 0.6703] | 0.6287 [0.5985, 0.6689] | 0.7887 [0.7429, 0.8355] | +0.1929 [+0.1445, +0.2469] | 0.0905 [0.0071, 0.1875] |
| `rg04_surface_features_logreg_oof` | 0.5166 [0.4973, 0.5355] | 0.5003 [0.4850, 0.5211] | 0.5730 [0.5194, 0.6242] | +0.0028 [+0.0005, +0.0049] | 0.1082 [0.0097, 0.2306] |
| `combined_bge_profile_clf_oof` | 0.6221 [0.5945, 0.6544] | 0.5847 [0.5641, 0.6159] | 0.7386 [0.6915, 0.7895] | +0.0449 [+0.0347, +0.0558] | 0.2136 [0.1121, 0.3077] |
| `combined_all_oof` | 0.6212 [0.5921, 0.6533] | 0.5792 [0.5553, 0.6111] | 0.7473 [0.7000, 0.7951] | +0.0451 [+0.0349, +0.0560] | 0.2231 [0.1249, 0.3143] |

### 3.3 Pooled Same-Generator OOF (`same_qwen4` + `same_qwen38`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_genre_profile_dist` | 0.5145 [0.5035, 0.5261] | 0.5122 [0.5041, 0.5254] | 0.5610 [0.5191, 0.6040] | +0.0027 [+0.0008, +0.0048] | 0.5277 [0.4075, 0.6276] |
| `bge_doc_centred_profile_dist` | 0.4953 [0.4856, 0.5050] | 0.5001 [0.4915, 0.5128] | 0.4782 [0.4366, 0.5161] | -0.0005 [-0.0045, +0.0036] | 0.1019 [0.0072, 0.2067] |
| `bge_corpus_vs_llm_logreg_oof` | 0.6320 [0.6092, 0.6552] | 0.6163 [0.5935, 0.6473] | 0.7952 [0.7598, 0.8346] | +0.1838 [+0.1466, +0.2197] | 0.0697 [0.0352, 0.1698] |
| `bge_doc_centred_logreg_oof` | 0.6388 [0.6141, 0.6665] | 0.6267 [0.6027, 0.6595] | 0.8094 [0.7718, 0.8502] | +0.1929 [+0.1539, +0.2326] | 0.0738 [0.0140, 0.1639] |
| `rg04_surface_features_logreg_oof` | 0.5343 [0.5195, 0.5484] | 0.5201 [0.5083, 0.5374] | 0.6160 [0.5826, 0.6502] | +0.0053 [+0.0033, +0.0073] | 0.1124 [0.0313, 0.2102] |
| `combined_bge_profile_clf_oof` | 0.6252 [0.6013, 0.6504] | 0.5913 [0.5714, 0.6212] | 0.7407 [0.7028, 0.7832] | +0.0465 [+0.0373, +0.0556] | 0.1744 [0.0812, 0.2658] |
| `combined_all_oof` | 0.6262 [0.6035, 0.6510] | 0.5965 [0.5759, 0.6245] | 0.7560 [0.7190, 0.7918] | +0.0486 [+0.0399, +0.0574] | 0.1672 [0.0806, 0.2545] |

### 3.4 Cross-Generator OOF: Train `qwen4_35b` -> Test `qwen38_27b`

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_genre_profile_dist` | 0.5176 [0.5057, 0.5312] | 0.5138 [0.5055, 0.5270] | 0.5730 [0.5240, 0.6231] | +0.0034 [+0.0013, +0.0056] | 0.5277 [0.4075, 0.6276] |
| `bge_doc_centred_profile_dist` | 0.4979 [0.4869, 0.5084] | 0.5011 [0.4907, 0.5151] | 0.4662 [0.4205, 0.5108] | +0.0005 [-0.0043, +0.0054] | 0.1019 [0.0072, 0.2067] |
| `bge_corpus_vs_llm_logreg_oof` | 0.6125 [0.5899, 0.6379] | 0.5996 [0.5784, 0.6266] | 0.7658 [0.7234, 0.8082] | +0.1570 [+0.1135, +0.2018] | 0.0021 [0.0018, 0.1408] |
| `bge_doc_centred_logreg_oof` | 0.6219 [0.5940, 0.6537] | 0.6090 [0.5859, 0.6416] | 0.7571 [0.7115, 0.8041] | +0.1783 [+0.1336, +0.2261] | 0.0572 [0.0031, 0.1613] |
| `rg04_surface_features_logreg_oof` | 0.4913 [0.4687, 0.5143] | 0.4889 [0.4740, 0.5094] | 0.4401 [0.3897, 0.4911] | -0.0024 [-0.0060, +0.0012] | 0.1166 [0.0304, 0.2062] |
| `combined_bge_profile_clf_oof` | 0.6162 [0.5847, 0.6486] | 0.5903 [0.5670, 0.6276] | 0.7124 [0.6704, 0.7511] | +0.0430 [+0.0317, +0.0552] | 0.1352 [0.0220, 0.2490] |
| `combined_all_oof` | 0.6037 [0.5729, 0.6377] | 0.5865 [0.5568, 0.6274] | 0.6710 [0.6121, 0.7271] | +0.0411 [+0.0292, +0.0545] | 0.1113 [0.0094, 0.2254] |

### 3.5 Cross-Generator OOF: Train `qwen38_27b` -> Test `qwen4_35b`

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_genre_profile_dist` | 0.5114 [0.4996, 0.5230] | 0.5106 [0.5009, 0.5239] | 0.5490 [0.5000, 0.5946] | +0.0020 [-0.0000, +0.0040] | 0.5277 [0.4075, 0.6276] |
| `bge_doc_centred_profile_dist` | 0.4927 [0.4833, 0.5023] | 0.4992 [0.4915, 0.5121] | 0.4902 [0.4461, 0.5315] | -0.0015 [-0.0053, +0.0024] | 0.1019 [0.0072, 0.2067] |
| `bge_corpus_vs_llm_logreg_oof` | 0.6018 [0.5760, 0.6306] | 0.5899 [0.5604, 0.6280] | 0.7462 [0.6917, 0.8052] | +0.1339 [+0.0914, +0.1790] | 0.1373 [0.0329, 0.2442] |
| `bge_doc_centred_logreg_oof` | 0.6078 [0.5805, 0.6380] | 0.5992 [0.5687, 0.6370] | 0.7342 [0.6758, 0.7932] | +0.1441 [+0.0970, +0.1947] | 0.0905 [0.0071, 0.1875] |
| `rg04_surface_features_logreg_oof` | 0.4775 [0.4596, 0.4954] | 0.4841 [0.4661, 0.5086] | 0.3976 [0.3501, 0.4424] | -0.0028 [-0.0050, -0.0006] | 0.1082 [0.0097, 0.2306] |
| `combined_bge_profile_clf_oof` | 0.5891 [0.5632, 0.6165] | 0.5659 [0.5438, 0.5947] | 0.6645 [0.6076, 0.7227] | +0.0320 [+0.0224, +0.0419] | 0.2136 [0.1121, 0.3077] |
| `combined_all_oof` | 0.5836 [0.5569, 0.6112] | 0.5572 [0.5326, 0.5875] | 0.6427 [0.5796, 0.7026] | +0.0313 [+0.0213, +0.0412] | 0.2231 [0.1249, 0.3143] |

### 3.6 Pooled Cross-Generator OOF (`cross_qwen4_to_qwen38` + `cross_qwen38_to_qwen4`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_genre_profile_dist` | 0.5145 [0.5035, 0.5261] | 0.5122 [0.5041, 0.5254] | 0.5610 [0.5191, 0.6040] | +0.0027 [+0.0008, +0.0048] | 0.5277 [0.4075, 0.6276] |
| `bge_doc_centred_profile_dist` | 0.4953 [0.4856, 0.5050] | 0.5001 [0.4915, 0.5128] | 0.4782 [0.4366, 0.5161] | -0.0005 [-0.0045, +0.0036] | 0.1019 [0.0072, 0.2067] |
| `bge_corpus_vs_llm_logreg_oof` | 0.6071 [0.5855, 0.6301] | 0.5947 [0.5724, 0.6245] | 0.7560 [0.7133, 0.8002] | +0.1454 [+0.1106, +0.1803] | 0.0697 [0.0352, 0.1698] |
| `bge_doc_centred_logreg_oof` | 0.6149 [0.5894, 0.6424] | 0.6041 [0.5795, 0.6370] | 0.7456 [0.6998, 0.7931] | +0.1612 [+0.1228, +0.2010] | 0.0738 [0.0140, 0.1639] |
| `rg04_surface_features_logreg_oof` | 0.4844 [0.4701, 0.4979] | 0.4865 [0.4735, 0.5041] | 0.4188 [0.3905, 0.4461] | -0.0026 [-0.0049, -0.0004] | 0.1124 [0.0313, 0.2102] |
| `combined_bge_profile_clf_oof` | 0.6027 [0.5770, 0.6288] | 0.5781 [0.5589, 0.6072] | 0.6885 [0.6453, 0.7314] | +0.0375 [+0.0288, +0.0468] | 0.1744 [0.0812, 0.2658] |
| `combined_all_oof` | 0.5937 [0.5692, 0.6198] | 0.5719 [0.5496, 0.6019] | 0.6569 [0.6068, 0.7074] | +0.0362 [+0.0270, +0.0460] | 0.1672 [0.0806, 0.2545] |

## 4. Paired Arm Deltas (Whole-Document Cluster Bootstrap, 95% CIs)

### Pooled Same-Generator (`pooled_same_generator`)

| Contrast | `delta_roc_auc` (95% CI) | `delta_pr_auc` (95% CI) | `delta_within_pair_accuracy` (95% CI) |
| --- | ---: | ---: | ---: |
| `combined_all_oof_minus_bge_genre_profile_dist` | +0.1117 [+0.0862, +0.1382] | +0.0843 [+0.0582, +0.1136] | +0.1950 [+0.1354, +0.2537] |
| `combined_all_oof_minus_rg04_surface_features_logreg_oof` | +0.0919 [+0.0660, +0.1194] | +0.0764 [+0.0514, +0.1049] | +0.1400 [+0.0968, +0.1853] |
| `combined_all_oof_minus_bge_doc_centred_logreg_oof` | -0.0126 [-0.0223, -0.0038] | -0.0303 [-0.0488, -0.0116] | -0.0534 [-0.0812, -0.0270] |
| `combined_bge_profile_clf_oof_minus_bge_genre_profile_dist` | +0.1107 [+0.0847, +0.1379] | +0.0791 [+0.0560, +0.1077] | +0.1797 [+0.1181, +0.2391] |
| `bge_doc_centred_logreg_oof_minus_rg04_surface_features_logreg_oof` | +0.1045 [+0.0748, +0.1368] | +0.1067 [+0.0759, +0.1405] | +0.1934 [+0.1410, +0.2468] |
| `bge_doc_centred_logreg_oof_minus_bge_genre_profile_dist` | +0.1243 [+0.0967, +0.1538] | +0.1145 [+0.0858, +0.1470] | +0.2484 [+0.1891, +0.3068] |
| `bge_corpus_vs_llm_logreg_oof_minus_bge_genre_profile_dist` | +0.1175 [+0.0901, +0.1446] | +0.1041 [+0.0755, +0.1352] | +0.2342 [+0.1734, +0.2947] |
| `bge_doc_centred_logreg_oof_minus_bge_corpus_vs_llm_logreg_oof` | +0.0068 [-0.0014, +0.0156] | +0.0104 [-0.0011, +0.0233] | +0.0142 [+0.0011, +0.0285] |
| `bge_doc_centred_profile_dist_minus_bge_genre_profile_dist` | -0.0192 [-0.0311, -0.0097] | -0.0121 [-0.0237, -0.0004] | -0.0828 [-0.1205, -0.0447] |

### Pooled Cross-Generator (`pooled_cross_generator`)

| Contrast | `delta_roc_auc` (95% CI) | `delta_pr_auc` (95% CI) | `delta_within_pair_accuracy` (95% CI) |
| --- | ---: | ---: | ---: |
| `combined_all_oof_minus_bge_genre_profile_dist` | +0.0792 [+0.0510, +0.1076] | +0.0597 [+0.0316, +0.0904] | +0.0959 [+0.0302, +0.1674] |
| `combined_all_oof_minus_rg04_surface_features_logreg_oof` | +0.1093 [+0.0844, +0.1352] | +0.0854 [+0.0614, +0.1121] | +0.2380 [+0.1988, +0.2781] |
| `combined_all_oof_minus_bge_doc_centred_logreg_oof` | -0.0212 [-0.0339, -0.0093] | -0.0322 [-0.0517, -0.0139] | -0.0888 [-0.1231, -0.0561] |
| `combined_bge_profile_clf_oof_minus_bge_genre_profile_dist` | +0.0881 [+0.0591, +0.1158] | +0.0659 [+0.0420, +0.0946] | +0.1275 [+0.0679, +0.1878] |
| `bge_doc_centred_logreg_oof_minus_rg04_surface_features_logreg_oof` | +0.1305 [+0.1033, +0.1600] | +0.1176 [+0.0890, +0.1496] | +0.3268 [+0.2816, +0.3733] |
| `bge_doc_centred_logreg_oof_minus_bge_genre_profile_dist` | +0.1004 [+0.0721, +0.1294] | +0.0919 [+0.0625, +0.1248] | +0.1846 [+0.1197, +0.2511] |
| `bge_corpus_vs_llm_logreg_oof_minus_bge_genre_profile_dist` | +0.0926 [+0.0666, +0.1183] | +0.0825 [+0.0537, +0.1120] | +0.1950 [+0.1286, +0.2620] |
| `bge_doc_centred_logreg_oof_minus_bge_corpus_vs_llm_logreg_oof` | +0.0077 [+0.0005, +0.0151] | +0.0093 [-0.0005, +0.0212] | -0.0103 [-0.0303, +0.0074] |
| `bge_doc_centred_profile_dist_minus_bge_genre_profile_dist` | -0.0192 [-0.0311, -0.0097] | -0.0121 [-0.0237, -0.0004] | -0.0828 [-0.1205, -0.0447] |

## 5. Per-Role Breakdown Across All 8 Substantive Roles (`n_both_valid = 459`)

### Pooled Same-Generator (`roc_auc` / `within_pair_accuracy`)

| Role | `n_pairs` | `bge_genre_profile_dist` | `bge_doc_centred_profile_dist` | `bge_corpus_vs_llm_logreg_oof` | `bge_doc_centred_logreg_oof` | `rg04_surface_features_logreg_oof` | `combined_bge_profile_clf_oof` | `combined_all_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 48 | 0.5100 / 0.5729 | 0.4852 / 0.4375 | 0.6309 / 0.8125 | 0.6363 / 0.8229 | 0.5518 / 0.6667 | 0.6287 / 0.7083 | 0.6345 / 0.7292 |
| `state_limitation_or_caveat` | 51 | 0.5627 / 0.6569 | 0.5358 / 0.5980 | 0.6263 / 0.7745 | 0.6330 / 0.7843 | 0.5563 / 0.5931 | 0.6165 / 0.7353 | 0.6223 / 0.7451 |
| `compare_or_contrast` | 43 | 0.5141 / 0.5349 | 0.4951 / 0.4535 | 0.6355 / 0.8140 | 0.6517 / 0.8256 | 0.5583 / 0.6279 | 0.6449 / 0.7791 | 0.6485 / 0.7791 |
| `define_or_classify` | 40 | 0.5106 / 0.4500 | 0.5391 / 0.5875 | 0.6416 / 0.8000 | 0.6459 / 0.8500 | 0.5277 / 0.6375 | 0.6128 / 0.6875 | 0.6106 / 0.7125 |
| `describe_method_or_procedure` | 42 | 0.4980 / 0.4643 | 0.4549 / 0.4048 | 0.6120 / 0.7857 | 0.6088 / 0.8095 | 0.5135 / 0.6131 | 0.6015 / 0.7619 | 0.5992 / 0.7738 |
| `report_finding_or_observation` | 84 | 0.5181 / 0.5893 | 0.5145 / 0.5298 | 0.6321 / 0.8304 | 0.6491 / 0.8363 | 0.5324 / 0.5833 | 0.6329 / 0.7500 | 0.6414 / 0.7679 |
| `explain_mechanism_or_cause` | 80 | 0.5126 / 0.5875 | 0.4587 / 0.3812 | 0.6573 / 0.7750 | 0.6729 / 0.7688 | 0.5587 / 0.6656 | 0.6535 / 0.7375 | 0.6577 / 0.7563 |
| `provide_background_or_context` | 71 | 0.5090 / 0.5563 | 0.4792 / 0.4648 | 0.6375 / 0.7711 | 0.6373 / 0.7993 | 0.5075 / 0.5634 | 0.6092 / 0.7535 | 0.5980 / 0.7676 |

### Pooled Cross-Generator (`roc_auc` / `within_pair_accuracy`)

| Role | `n_pairs` | `bge_genre_profile_dist` | `bge_doc_centred_profile_dist` | `bge_corpus_vs_llm_logreg_oof` | `bge_doc_centred_logreg_oof` | `rg04_surface_features_logreg_oof` | `combined_bge_profile_clf_oof` | `combined_all_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 48 | 0.5100 / 0.5729 | 0.4852 / 0.4375 | 0.6013 / 0.7188 | 0.6072 / 0.7292 | 0.4691 / 0.3958 | 0.6009 / 0.6458 | 0.5807 / 0.5938 |
| `state_limitation_or_caveat` | 51 | 0.5627 / 0.6569 | 0.5358 / 0.5980 | 0.6059 / 0.7647 | 0.6084 / 0.7255 | 0.5073 / 0.4755 | 0.5907 / 0.6765 | 0.5932 / 0.6373 |
| `compare_or_contrast` | 43 | 0.5141 / 0.5349 | 0.4951 / 0.4535 | 0.6168 / 0.7442 | 0.6325 / 0.7326 | 0.4761 / 0.4186 | 0.6165 / 0.7326 | 0.6060 / 0.6628 |
| `define_or_classify` | 40 | 0.5106 / 0.4500 | 0.5391 / 0.5875 | 0.6241 / 0.8375 | 0.6216 / 0.8000 | 0.4945 / 0.4375 | 0.5853 / 0.6250 | 0.5909 / 0.6500 |
| `describe_method_or_procedure` | 42 | 0.4980 / 0.4643 | 0.4549 / 0.4048 | 0.5835 / 0.7321 | 0.5874 / 0.7202 | 0.4877 / 0.3988 | 0.5813 / 0.7143 | 0.5734 / 0.6310 |
| `report_finding_or_observation` | 84 | 0.5181 / 0.5893 | 0.5145 / 0.5298 | 0.6113 / 0.7917 | 0.6208 / 0.7798 | 0.4906 / 0.4464 | 0.6085 / 0.7083 | 0.6049 / 0.6845 |
| `explain_mechanism_or_cause` | 80 | 0.5126 / 0.5875 | 0.4587 / 0.3812 | 0.6209 / 0.7188 | 0.6427 / 0.7375 | 0.4866 / 0.3906 | 0.6249 / 0.6937 | 0.6124 / 0.6562 |
| `provide_background_or_context` | 71 | 0.5090 / 0.5563 | 0.4792 / 0.4648 | 0.6100 / 0.7500 | 0.6105 / 0.7324 | 0.4535 / 0.3944 | 0.6001 / 0.6901 | 0.5838 / 0.6972 |

## 6. `RG-04` Surface-Feature Report (`analysis.register_features.compare`, `n = 459` Paired Sentences)

### Corpus Original vs `qwen4_35b` (`qwen4-35b-a3b-iq4`)

| Feature | Corpus Mean (Median) | Rewrite Mean (Median) | `mean_diff` (Rewrite - Corpus) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `words` | 25.5098 (23.0) | 27.0022 (25.0) | +1.4924 | +0.1460 |
| `hedges` | 0.1699 (0.0) | 0.2026 (0.0) | +0.0327 | +0.0766 |
| `passive` | 0.3529 (0.0) | 0.4379 (0.0) | +0.0850 | +0.1313 |
| `numbers` | 0.3028 (0.0) | 0.3050 (0.0) | +0.0022 | +0.0027 |
| `connectives` | 0.0828 (0.0) | 0.0893 (0.0) | +0.0065 | +0.0221 |

### Corpus Original vs `qwen38_27b` (`qwen3.8-27b-hq`)

| Feature | Corpus Mean (Median) | Rewrite Mean (Median) | `mean_diff` (Rewrite - Corpus) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `words` | 25.5098 (23.0) | 24.4314 (23.0) | -1.0784 | -0.1122 |
| `hedges` | 0.1699 (0.0) | 0.1765 (0.0) | +0.0065 | +0.0155 |
| `passive` | 0.3529 (0.0) | 0.3682 (0.0) | +0.0153 | +0.0246 |
| `numbers` | 0.3028 (0.0) | 0.3007 (0.0) | -0.0022 | -0.0028 |
| `connectives` | 0.0828 (0.0) | 0.0893 (0.0) | +0.0065 | +0.0224 |

## 7. Empirical Findings & Diagnostic Notes (Provisional / LLM-Built)

1. **Global unpaired `ROC-AUC` misses the `G-06` `0.80` bar (`below_g06_bar`), even though within-pair ranking is strong:** `bge_doc_centred_logreg_oof` achieves `0.6388` pooled same-generator (`0.6149` pooled cross-generator) `roc_auc`, yet ranks the LLM rewrite as more off-register than its content-matched corpus original **`80.94%`** of the time same-generator and **`74.56%`** cross-generator (`bge_corpus_vs_llm_logreg_oof`: `79.52%` same-gen, `75.60%` cross-gen). Between-sentence baseline score variance across topics/sentences dominates unpaired global ROC-AUC even when the direction of the register shift is consistent within each content-controlled pair.
2. **Unsupervised BGE-M3 genre-profile distance (`RG-01`/`RG-05`) is near chance and strongly topic-confounded:** `bge_genre_profile_dist` yields `roc_auc = 0.5145` with `abs_pearson_r_with_topic_cosine = 0.5277`. Subtracting the document mean (`bge_doc_centred_profile_dist`) drops topic correlation to `0.1019` and leaves `roc_auc = 0.4953` (`within_pair_accuracy = 0.4782`).
3. **Doc-centred linear classifier removes topic confound and generalizes across generators, beating stacked combinations:** `bge_doc_centred_logreg_oof` has low topic correlation (`|r| = 0.0738`), slightly outperforms raw `bge_corpus_vs_llm_logreg_oof` cross-generator (`delta_roc_auc = +0.0077 [+0.0005, +0.0151]`), and outperforms `combined_all_oof` (`combined_all_oof - bge_doc_centred_logreg_oof = -0.0212 [-0.0339, -0.0093]` cross-generator).
4. **Why `RG-04` surface features anti-generalize cross-generator (`roc_auc = 0.4844`, `within_pair_accuracy = 0.4188`):** `qwen4_35b` lengthens sentences (`25.51 -> 27.00` words, Cohen's `d = +0.1460`), whereas `qwen38_27b` shortens them (`25.51 -> 24.43` words, Cohen's `d = -0.1122`). A surface-feature classifier trained on one generator's length shift inverts on the other, dragging `combined_all_oof` below `bge_doc_centred_logreg_oof`.

## 8. Compute Leases, Thread Caps & D-089 Unload Outcomes (D-069, D-081, D-089)

| Stage | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Premise check `verify-freeze` | `337a40bd5b` | `cpu:2` | 2 | 0 | `ok = true`, `files = ["freeze.json"]`, exact Step-1 SHA-256 match |
| Stage 1 `build-pairs` | `8e17397fbf` | `cpu:2` | 2 | 0 | `ok = true`, `n_eligible = 4510`, `n_sampled = 468`, `n_docs_represented = 24` |
| Stage 2a `rewrite qwen4_35b` | `32f62f7173` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `smoke_ok = true`, `n_valid = 461/468` (`0.9850`), `n_failed = 0`, `$0.00` USD (9m) |
| Stage 2a D-089 unload (`qwen4_35b`) | `6418807acb` | `llm=qwen4-35b-a3b-iq4` | — | 0 | `left loaded: 2 leases name qwen4-35b-a3b-iq4` (shared with another active/queued lease) |
| Stage 2b `rewrite qwen38_27b` | `3b86cb5883` | `llm=qwen3.8-27b-hq` | 2 | 0 | `smoke_ok = true`, `n_valid = 462/468` (`0.9872`), `n_failed = 0`, `$0.00` USD (10m14s) |
| Stage 2b D-089 unload (`qwen38_27b`) | `014c9a487a` | `llm=qwen3.8-27b-hq` | — | 0 | `left loaded: 3 leases name qwen3.8-27b-hq` (shared with other active/queued leases) |
| Stage 3 `embed-rewrites` (attempt 1, `.venv`) | `d0330823fe` | `gpu.3090:1` | 2 | 1 | `ModuleNotFoundError: No module named torch` in `.venv` |
| Stage 3 `embed-rewrites` (attempt 2, GPU `bf16`) | `689b104ae0` | `gpu.3090:1` | 2 | 1 | Refused by frozen parity check (`max_abs_diff = 0.00294761`, `min_cosine = 0.99957`) due to `bf16` autocast vs `fp32` `mv92/vectors.npz` |
| Stage 3 `embed-rewrites` (attempt 3, `--device cpu` `fp32`) | `346d9a45d6` | `cpu:8` | 8 | 0 | `ok = true`, `n_both_valid = 459`, `max_abs_diff = 4.788754e-06`, `min_cosine = 0.9999999990` (2m50s, peak 8.0 threads) |
| Stage 4 `evaluate` | `120fa95d0b` | `cpu:4` | 4 | 0 | `ok = true`, `n_both_valid = 459`, 3 verdicts computed (1m11s, peak 2.0 threads) |

## 9. Pinned Private Step-2 Artifact Hashes (`/work/embed-write/output/moves/mv106-r313/`, gitignored)

- `embed_summary.json`: `189ecf6be386264cd90acc7f85ab021efe50a45e56c1fbdda0054765e4d650c1`
- `freeze.json`: `c894e4eccabebbc5eb637f209749fdf0e21ca20612d4a2a88dcf4599059384fb`
- `pairs_manifest.json`: `70d29f5a1373dedf4b479d0cfd31c1387fbd0d802fac403c8b159d7435d65b06`
- `results.json`: `cac43ca955ad8393265545bc123f6d5447fef1bd3294466b3447b16073e0af1f`
- `rewrite_embeddings.npz`: `524057632702c117d3df2c24a1354c6c5e087b1c6ceefab0d45aebde36d81d21`
- `rewrite_summary_qwen38_27b.json`: `0f55fd3b2ca99a96417b2fb1d529ab3ac048bd312e1796a719a92d7264eec661`
- `rewrite_summary_qwen4_35b.json`: `179066d11dc5facaa8a6f5a1047f1b6529404e5af3d56447600d67596cdeb1d0`
- `rewrites_qwen38_27b.jsonl`: `74db8c87415656671bb3c10b6d0ab8cedce522bdaa95b2129059e55a57da7381`
- `rewrites_qwen4_35b.jsonl`: `ff293221f2c3daaebdfdaf840bb238542c4f6f30fc65453971c0c679d26de376`
