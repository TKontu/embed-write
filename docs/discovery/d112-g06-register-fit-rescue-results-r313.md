# MV-109 · D-112 `G-06` Register-Fit Rescue — Fine-Tuned `MV-84`-Init `ModernBERT-large` Classifier & Cross-Model Local-LLM Register Judge (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`): Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** Step 2 evaluation for `MV-109` (`G-06` register-fit rescue on `MV-106`'s frozen `459`-pair content-controlled dual-generator benchmark across `24` non-MV-33 discovery documents / `5` verbatim `MV-84` document folds; Round 218). It is **NOT** a `G-06` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment** (`0` expert judgment), keeps locked private `test_half` completely untouched, incurred **`$0.00` USD** cloud spend (100% offline invariant I9), and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.
>
> **D-034 Nit 1 Note (Two-Layer Fusion Meta-Weight Calibration):** The two-layer fusion arms (`mv109_two_layer_modernbert_slow_oof` and `mv109_two_layer_all_oof`) calibrate their 2 or 3 scalar L2-logistic meta-weights (`λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold) out-of-fold by document fold on the target direction. Neither fusion arm outperforms the pure zero-target-calibration cross-generator fast encoder (`mv109_modernbert_large_oof`), so the primary rescue verdict rests directly on `mv109_modernbert_large_oof` with zero target-generator training or calibration.

- **Row & lane:** MV-109 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A529` (2026-12-17), pinned at base SHA `2cfd7f7842c5dbc08a121ded2a29ab549832d336` (Step 1 blind freeze merged at `2cfd7f7842c5dbc08a121ded2a29ab549832d336`, `PR #1603`, independent strong-model D-034 review `ready-with-nits` `issuecomment-7797777470`).
- **Frozen Step-1 code & preregistration unmodified:** `experiments/d112_g06_register_fit_rescue.py` (`fd8878132f4b5fe3189da14fd289c6b828ab8d4809b20bc9a68ba7c7de307f76`), `experiments/preregistration/d112_g06_register_fit_rescue.json` (`f0d9798dbef043b1510f0fae3b4fc132f8b9b13decc4842a98da1803e0da2cde`), and `/work/embed-write/output/moves/mv109-r313/freeze.json` (`b1153215a9be73fdc2e5786ab68a3cdb232263ca7c4c7b63cc83666a10d2ba45`).
- **Bootstrap & seeds:** `FIT_SEED = 109001`, `QUERY_SHUFFLE_SEED = 109002`, `BOOT_SEED = 109100`, `MV84_INIT_SEED = 84001` (`2000` whole-document cluster bootstrap draws over `24` docs; `459` `n_both_valid` pairs).
- **`MV-106` parity lock (`<= 1e-12`):** `ok = true`, `n_checked = 40`, `max_abs_diff = 0.0` (`atol = 1e-12`).

## 1. Pre-Registered Verdicts (4 Axes, Verbatim)

| Verdict Axis | Outcome | Basis (`results.json`) |
| --- | --- | --- |
| `g06_rescue_bar_verdict` | **`rescues_g06_bar_cross_model`** | `mv109_modernbert_large_oof` reaches pooled cross-gen `roc_auc = 0.8049` (`ci_lo = 0.7743 >= 0.75`), `abs_pearson_r_with_topic_cosine = 0.0825 <= 0.25`, beating `mv106_bge_doc_centred_logreg_oof` by `delta_roc_auc = +0.1900` (`[+0.1657, +0.2143]`). Both two-layer fusion arms also clear `>= 0.80` (`0.8030` and `0.8019`). |
| `g06_fast_vs_slow_verdict` | **`fast_modernbert_clears_or_matches_slow`** | `mv109_modernbert_large_oof` clears `>= 0.80` cross-gen (`0.8049`, `ci_lo = 0.7743`, `|r_topic| = 0.0825`) and significantly outperforms `mv109_llm_cross_model_judge` (`0.5853`, `delta(slow - fast) = -0.2195` `[-0.2504, -0.1895]`). |
| `g06_topic_confound_verdict` | **`content_controlled_register_signal`** | Best pooled cross-gen `mv109_*` arm (`mv109_modernbert_large_oof`) achieves `roc_auc = 0.8049 >= 0.65`, `ci_lo = 0.7743 >= 0.60`, and `abs_pearson_r_with_topic_cosine = 0.0825 <= 0.25`. |
| `trained_latency_viability_verdict` | **`under_100ms_per_sentence`** | Fold-0 RTX 3090 `bfloat16` pure-inference latency (`batch_size = 1`, `n_sentences = 294`, `n_warmup = 10`): `median_ms = 27.51 < 100.0`, `p95_ms = 39.72 < 100.0`, `mean_ms = 28.42`, `share_under_100ms = 1.0000`, `peak_vram_mb = 2177.19`. |

## 2. 6-Arm Benchmark Across Evaluation Regimes (5-Fold Doc-Held-Out OOF, `n_both_valid = 459`, `24` Docs)

### 2.1 Primary Regime: Pooled Cross-Generator (`pooled_cross_generator`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv106_bge_doc_centred_logreg_oof` | 0.6149 [0.5888, 0.6438] | 0.6041 [0.5788, 0.6363] | 0.7456 [0.6978, 0.7934] | +0.1612 [+0.1206, +0.2029] | 0.0738 [0.0162, 0.1614] |
| `mv106_combined_all_oof` | 0.5937 [0.5681, 0.6208] | 0.5719 [0.5486, 0.6040] | 0.6569 [0.6059, 0.7107] | +0.0362 [+0.0268, +0.0463] | 0.1672 [0.0810, 0.2507] |
| `mv109_modernbert_large_oof` | 0.8049 [0.7743, 0.8349] | 0.7934 [0.7614, 0.8266] | 0.8845 [0.8511, 0.9147] | +0.4369 [+0.3811, +0.4867] | 0.0825 [0.0152, 0.1673] |
| `mv109_llm_cross_model_judge` | 0.5853 [0.5569, 0.6147] | 0.5453 [0.5244, 0.5705] | 0.6302 [0.5886, 0.6694] | +0.0676 [+0.0432, +0.0924] | 0.0324 [0.0122, 0.1441] |
| `mv109_two_layer_modernbert_slow_oof` | 0.8030 [0.7714, 0.8328] | 0.7866 [0.7513, 0.8226] | 0.8867 [0.8499, 0.9206] | +0.2811 [+0.2428, +0.3163] | 0.0972 [0.0295, 0.1955] |
| `mv109_two_layer_all_oof` | 0.8019 [0.7708, 0.8313] | 0.7850 [0.7492, 0.8213] | 0.8878 [0.8500, 0.9225] | +0.2815 [+0.2431, +0.3167] | 0.0990 [0.0300, 0.1976] |

#### Paired Arm Deltas on `pooled_cross_generator` (2,000-Draw Whole-Document Cluster Bootstrap, 95% CIs)

| Contrast | `delta_roc_auc` (95% CI) | `delta_pr_auc` (95% CI) | `delta_within_pair_accuracy` (95% CI) |
| --- | ---: | ---: | ---: |
| `mv109_modernbert_large_oof_minus_mv106_bge_doc_centred_logreg_oof` | +0.1900 [+0.1657, +0.2143] | +0.1893 [+0.1625, +0.2131] | +0.1389 [+0.0995, +0.1778] |
| `mv109_llm_cross_model_judge_minus_mv106_bge_doc_centred_logreg_oof` | -0.0296 [-0.0678, +0.0044] | -0.0588 [-0.0989, -0.0226] | -0.1155 [-0.1805, -0.0586] |
| `mv109_two_layer_modernbert_slow_oof_minus_mv106_bge_doc_centred_logreg_oof` | +0.1882 [+0.1624, +0.2142] | +0.1826 [+0.1540, +0.2106] | +0.1411 [+0.0982, +0.1827] |
| `mv109_two_layer_all_oof_minus_mv106_bge_doc_centred_logreg_oof` | +0.1871 [+0.1622, +0.2121] | +0.1809 [+0.1521, +0.2084] | +0.1422 [+0.0994, +0.1825] |
| `mv109_llm_cross_model_judge_minus_mv109_modernbert_large_oof` | -0.2195 [-0.2504, -0.1895] | -0.2481 [-0.2790, -0.2171] | -0.2544 [-0.2960, -0.2151] |
| `mv109_two_layer_modernbert_slow_oof_minus_mv109_modernbert_large_oof` | -0.0018 [-0.0094, +0.0053] | -0.0067 [-0.0185, +0.0052] | +0.0022 [-0.0117, +0.0173] |
| `mv109_two_layer_modernbert_slow_oof_minus_mv109_llm_cross_model_judge` | +0.2177 [+0.1898, +0.2458] | +0.2414 [+0.2105, +0.2713] | +0.2565 [+0.2217, +0.2940] |
| `mv109_two_layer_all_oof_minus_mv109_modernbert_large_oof` | -0.0029 [-0.0102, +0.0037] | -0.0084 [-0.0200, +0.0036] | +0.0033 [-0.0106, +0.0180] |
| `mv109_two_layer_all_oof_minus_mv109_llm_cross_model_judge` | +0.2166 [+0.1887, +0.2449] | +0.2397 [+0.2077, +0.2694] | +0.2576 [+0.2237, +0.2947] |
| `mv109_two_layer_all_oof_minus_mv109_two_layer_modernbert_slow_oof` | -0.0011 [-0.0027, +0.0004] | -0.0016 [-0.0049, +0.0011] | +0.0011 [-0.0023, +0.0053] |

### 2.2 Cross-Generator Direction 1: Train/Judge `qwen4` -> Test `qwen38` (`cross_qwen4_to_qwen38`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv106_bge_doc_centred_logreg_oof` | 0.6219 [0.5923, 0.6557] | 0.6090 [0.5833, 0.6417] | 0.7571 [0.7096, 0.8049] | +0.1783 [+0.1308, +0.2281] | 0.0572 [0.0026, 0.1578] |
| `mv106_combined_all_oof` | 0.6037 [0.5722, 0.6393] | 0.5865 [0.5555, 0.6301] | 0.6710 [0.6104, 0.7366] | +0.0411 [+0.0291, +0.0552] | 0.1113 [0.0098, 0.2196] |
| `mv109_modernbert_large_oof` | 0.8129 [0.7749, 0.8491] | 0.8085 [0.7725, 0.8460] | 0.8758 [0.8410, 0.9073] | +0.4468 [+0.3783, +0.5081] | 0.0599 [0.0035, 0.1500] |
| `mv109_llm_cross_model_judge` | 0.6192 [0.5866, 0.6531] | 0.5739 [0.5457, 0.6086] | 0.7026 [0.6536, 0.7483] | +0.0998 [+0.0759, +0.1239] | 0.0423 [0.0021, 0.1781] |
| `mv109_two_layer_modernbert_slow_oof` | 0.8130 [0.7747, 0.8486] | 0.8035 [0.7602, 0.8458] | 0.8867 [0.8461, 0.9241] | +0.2995 [+0.2533, +0.3433] | 0.0558 [0.0025, 0.1671] |
| `mv109_two_layer_all_oof` | 0.8115 [0.7735, 0.8474] | 0.8018 [0.7591, 0.8426] | 0.8889 [0.8489, 0.9256] | +0.3002 [+0.2540, +0.3437] | 0.0587 [0.0032, 0.1703] |

### 2.3 Cross-Generator Direction 2: Train/Judge `qwen38` -> Test `qwen4` (`cross_qwen38_to_qwen4`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv106_bge_doc_centred_logreg_oof` | 0.6078 [0.5796, 0.6367] | 0.5992 [0.5683, 0.6360] | 0.7342 [0.6728, 0.7920] | +0.1441 [+0.0945, +0.1944] | 0.0905 [0.0091, 0.1884] |
| `mv106_combined_all_oof` | 0.5836 [0.5556, 0.6116] | 0.5572 [0.5313, 0.5869] | 0.6427 [0.5780, 0.7046] | +0.0313 [+0.0211, +0.0413] | 0.2231 [0.1265, 0.3089] |
| `mv109_modernbert_large_oof` | 0.7968 [0.7654, 0.8287] | 0.7782 [0.7400, 0.8194] | 0.8932 [0.8565, 0.9256] | +0.4269 [+0.3725, +0.4830] | 0.1050 [0.0100, 0.2029] |
| `mv109_llm_cross_model_judge` | 0.5514 [0.5208, 0.5832] | 0.5166 [0.5001, 0.5404] | 0.5577 [0.5200, 0.5987] | +0.0355 [+0.0063, +0.0676] | 0.0225 [0.0018, 0.1625] |
| `mv109_two_layer_modernbert_slow_oof` | 0.7930 [0.7610, 0.8243] | 0.7697 [0.7356, 0.8073] | 0.8867 [0.8499, 0.9216] | +0.2627 [+0.2275, +0.2968] | 0.1387 [0.0222, 0.2404] |
| `mv109_two_layer_all_oof` | 0.7924 [0.7603, 0.8241] | 0.7681 [0.7323, 0.8062] | 0.8867 [0.8489, 0.9219] | +0.2628 [+0.2278, +0.2971] | 0.1394 [0.0225, 0.2432] |

### 2.4 Pooled Same-Generator Reference (`pooled_same_generator`)

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv106_bge_doc_centred_logreg_oof` | 0.6388 [0.6131, 0.6675] | 0.6267 [0.6020, 0.6585] | 0.8094 [0.7697, 0.8512] | +0.1929 [+0.1529, +0.2368] | 0.0738 [0.0162, 0.1614] |
| `mv106_combined_all_oof` | 0.6262 [0.6027, 0.6516] | 0.5965 [0.5747, 0.6267] | 0.7560 [0.7170, 0.7936] | +0.0486 [+0.0395, +0.0577] | 0.1672 [0.0810, 0.2507] |
| `mv109_modernbert_large_oof` | 0.8388 [0.8131, 0.8649] | 0.8290 [0.7989, 0.8573] | 0.9150 [0.8886, 0.9393] | +0.5098 [+0.4587, +0.5582] | 0.0825 [0.0152, 0.1673] |

#### Paired Arm Deltas on `pooled_same_generator`

| Contrast | `delta_roc_auc` (95% CI) | `delta_pr_auc` (95% CI) | `delta_within_pair_accuracy` (95% CI) |
| --- | ---: | ---: | ---: |
| `mv109_modernbert_large_oof_minus_mv106_bge_doc_centred_logreg_oof` | +0.2000 [+0.1783, +0.2225] | +0.2023 [+0.1752, +0.2263] | +0.1057 [+0.0679, +0.1436] |
| `mv109_modernbert_large_oof_minus_mv106_combined_all_oof` | +0.2125 [+0.1951, +0.2325] | +0.2325 [+0.2098, +0.2495] | +0.1590 [+0.1263, +0.1943] |

### 2.5 Per-Generator Same-Generator Reference (`same_qwen4` and `same_qwen38`)

#### `same_qwen4`

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv106_bge_doc_centred_logreg_oof` | 0.6400 [0.6150, 0.6663] | 0.6248 [0.6055, 0.6523] | 0.8301 [0.7848, 0.8716] | +0.1930 [+0.1552, +0.2364] | 0.0572 [0.0026, 0.1578] |
| `mv106_combined_all_oof` | 0.6313 [0.6098, 0.6549] | 0.6137 [0.5875, 0.6504] | 0.7647 [0.7159, 0.8074] | +0.0522 [+0.0425, +0.0628] | 0.1113 [0.0098, 0.2196] |
| `mv109_modernbert_large_oof` | 0.8371 [0.8113, 0.8634] | 0.8322 [0.8036, 0.8604] | 0.9107 [0.8774, 0.9411] | +0.4957 [+0.4452, +0.5453] | 0.0599 [0.0035, 0.1500] |

#### `same_qwen38`

| Arm | `roc_auc` (95% CI) | `pr_auc` (95% CI) | `within_pair_accuracy` (95% CI) | `mean_score_gap` (95% CI) | `abs_pearson_r_with_topic_cosine` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv106_bge_doc_centred_logreg_oof` | 0.6376 [0.6080, 0.6711] | 0.6287 [0.5958, 0.6667] | 0.7887 [0.7447, 0.8392] | +0.1929 [+0.1402, +0.2492] | 0.0905 [0.0091, 0.1884] |
| `mv106_combined_all_oof` | 0.6212 [0.5905, 0.6522] | 0.5792 [0.5551, 0.6107] | 0.7473 [0.6981, 0.7983] | +0.0451 [+0.0338, +0.0561] | 0.2231 [0.1265, 0.3089] |
| `mv109_modernbert_large_oof` | 0.8404 [0.8089, 0.8720] | 0.8259 [0.7878, 0.8623] | 0.9194 [0.8898, 0.9467] | +0.5239 [+0.4600, +0.5888] | 0.1050 [0.0100, 0.2029] |

## 3. Fast Layer (`fit`) Telemetry & Single-Sentence GPU Latency

- **Lease & hardware:** `gq` lease `a6129fc0d6` (`gpu.3090:1`, `cpu:4`, thread cap `4`, offline HF env `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO`, `/work/embed-write-train/venv/bin/python`), `device = cuda`, `precision = bfloat16_autocast`, `epochs = 6`, `batch_size = 16`, `wall_seconds = 448.83` (`8m` actual vs `45m` estimated).
- **Leakage & fold alignment guards:** `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` exact encoder keys loaded per fold (`20` `heads.*` keys ignored).
- **Pure-inference latency (`latency.json`):** `card = NVIDIA GeForce RTX 3090`, `checkpoint_fold = 0`, `train_gen = qwen4`, `batch_size = 1`, `pure_inference_mode = true`, `timing_scope = gpu_forward_pass_with_h2d_copy_after_pretokenization_batch_size_1`, `n_warmup = 10`, `n_sentences = 294`, **`median_ms = 27.51`**, **`p95_ms = 39.72`**, `mean_ms = 28.42`, `share_under_100ms = 1.0000`, **`peak_vram_mb = 2177.19`**.

| Train Generator | Fold | Seed | MV-84 Init Checkpoint | Loaded / Ignored Keys | Train / Val Docs | Train / Val Pairs | Epoch Loss (1 -> 6) | Wall (s) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4` | 0 | 109001 | `fold-0/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 361 / 98 | 0.7081 -> 0.0132 | 91.83 |
| `qwen4` | 1 | 109002 | `fold-1/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 362 / 97 | 0.7027 -> 0.0064 | 43.90 |
| `qwen4` | 2 | 109003 | `fold-2/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 361 / 98 | 0.7035 -> 0.0167 | 40.13 |
| `qwen4` | 3 | 109004 | `fold-3/shared-s84001.safetensors` | 170 / 20 | 20 / 4 | 380 / 79 | 0.7090 -> 0.0391 | 40.42 |
| `qwen4` | 4 | 109005 | `fold-4/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 372 / 87 | 0.7160 -> 0.0086 | 38.82 |
| `qwen38` | 0 | 109011 | `fold-0/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 361 / 98 | 0.7095 -> 0.0069 | 37.48 |
| `qwen38` | 1 | 109012 | `fold-1/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 362 / 97 | 0.7058 -> 0.0050 | 37.76 |
| `qwen38` | 2 | 109013 | `fold-2/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 361 / 98 | 0.7075 -> 0.0182 | 37.69 |
| `qwen38` | 3 | 109014 | `fold-3/shared-s84001.safetensors` | 170 / 20 | 20 / 4 | 380 / 79 | 0.7182 -> 0.0087 | 39.14 |
| `qwen38` | 4 | 109015 | `fold-4/shared-s84001.safetensors` | 170 / 20 | 19 / 5 | 372 / 87 | 0.7061 -> 0.0058 | 38.83 |

## 4. Slow Layer Strictly Cross-Model Local-LLM Register Judge Telemetry (`judge`)

| Judge Arm | Model (`$GQ_MODEL`) | Target Gen | `max_tokens` | Lease ID | `smoke_ok` | `n_total` | `n_ok` | `n_failed` | `truncated_max_tokens` (`n_truncated`) | `requests_sent` | `http_errors` | `schema_fallbacks` | `parse_repairs` | `items_skipped_resume` | D-089 Unload Outcome |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen4_on_qwen38` | `qwen4-35b-a3b-iq4` | `qwen38` | 16384 | `df3c4c927e` | `true` | 918 | 918 | 0 | 0 | 920 | 0 | 0 | 0 | 0 | Lease `b4c6806717`, exit `0`: `left loaded: 2 leases name qwen4-35b-a3b-iq4` |
| `qwen38_on_qwen4` | `qwen3.8-27b-hq` | `qwen4` | 8192 | `6dc50613bb` | `true` | 918 | 918 | 0 | 0 | 920 | 0 | 0 | 0 | 0 | Lease `76ef00c42d`, exit `0`: `left loaded: 3 leases name qwen3.8-27b-hq` |

## 5. Key Takeaways (Provisional, Non-Decisive)

1. **Fine-tuning `MV-84`-init `ModernBERT-large` rescues the `G-06` cross-generator bar (`0.8049` vs `0.6149`):** On `MV-106`'s exact `459`-pair content-controlled benchmark (`parity_max_abs_diff = 0.0`), fine-tuning the `MV-84`-initialized `ModernBERT-large` encoder gains **`+0.1900` ROC-AUC** (`[+0.1657, +0.2143]`) pooled cross-generator (`0.8129` `qwen4 -> qwen38`, `0.7968` `qwen38 -> qwen4`) and **`+0.2000` ROC-AUC** (`[+0.1783, +0.2225]`) pooled same-generator (`0.8388`), lifting within-pair accuracy from `74.56%` to **`88.45%`** cross-generator (`91.50%` same-generator) while keeping topic-cosine correlation low (`|r_topic| = 0.0825`).
2. **Fast encoder dominates zero-shot single-sentence local-LLM judging:** Without pair context or fine-tuning, the strictly cross-model local-LLM register judge reaches `0.5853` pooled cross-gen `ROC-AUC` (`0.6192` for `qwen4-35b-a3b-iq4` judging `qwen38_27b`, `0.5514` for `qwen3.8-27b-hq` judging `qwen4_35b`), trailing `mv109_modernbert_large_oof` by **`-0.2195` (`[-0.2504, -0.1895]`)**. Adding the slow judge (and/or `MV-106` BGE-M3) via OOF two-layer logistic fusion does not improve over `mv109_modernbert_large_oof` alone (`delta_roc_auc = -0.0018` and `-0.0029`).
3. **Interactive latency budget cleared with >2.5× headroom:** Single-sentence RTX 3090 `bfloat16` forward pass runs at `27.51 ms` median and `39.72 ms` p95 (`2,177.19 MiB` peak VRAM, `100%` of `294` fold-0 sentences under `100 ms`).

## 6. Compute Leases (D-069, D-081, D-089, D-102)

| Stage | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Premise `verify-freeze` | `ac2c74e6c1` | `cpu:2` | 2 | 0 | `ok = true`, `files = ["freeze.json"]` |
| Step 2 `fit` (2× 5-fold `ModernBERT-large` + latency) | `a6129fc0d6` | `gpu.3090:1`, `cpu:4` | 4 | 0 | `ok = true`, `n_pairs = 459`, `n_docs = 24`, `median_ms = 27.51`, `p95_ms = 39.72` (`8m` actual) |
| Step 2 `judge qwen4_on_qwen38` | `df3c4c927e` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `ok = true`, `smoke_ok = true`, `n_ok = 918`, `n_failed = 0`, `n_truncated = 0` (`7m` actual) |
| Step 2 `qwen4_on_qwen38` D-089 unload | `b4c6806717` | `llm=qwen4-35b-a3b-iq4` | — | 0 | `left loaded: 2 leases name qwen4-35b-a3b-iq4` |
| Step 2 `judge qwen38_on_qwen4` | `6dc50613bb` | `llm=qwen3.8-27b-hq` | 2 | 0 | `ok = true`, `smoke_ok = true`, `n_ok = 918`, `n_failed = 0`, `n_truncated = 0` (`16m` actual) |
| Step 2 `qwen38_on_qwen4` D-089 unload | `76ef00c42d` | `llm=qwen3.8-27b-hq` | — | 0 | `left loaded: 3 leases name qwen3.8-27b-hq` |
| Step 2 `evaluate` | `1102197a15` | `cpu:4` | 4 | 0 | `ok = true`, `n_both_valid = 459`, `parity_max_abs_diff = 0.0`, all 4 verdicts recorded (`2m` actual) |

## 7. Pinned Step-2 Artifact Hashes (sha256)

- **Private MV-109 artifacts (`/work/embed-write/output/moves/mv109-r313/`, gitignored):**
  - `freeze.json`: `b1153215a9be73fdc2e5786ab68a3cdb232263ca7c4c7b63cc83666a10d2ba45`
  - `modernbert_oof_predictions.npz`: `943689982e3f4ae6c058f20fe508af1da84d4a90c4b7c8f13de0e068a1bc3df5`
  - `fit_summary.json`: `ed9ef248136ce3e026927302e2eaa66b08031b6b0043950aa69311f82659ad0f`
  - `latency.json`: `3d207accd8088d4b8f2d754c3d57cd022c95d80ad71ec1e42831f8d66b1eb0cd`
  - `judge_qwen4_on_qwen38.jsonl`: `0dd26353ba374a085f4558f6d3eb7a998147667baa37234cfdd7b61bd5459ae8`
  - `judge_summary_qwen4_on_qwen38.json`: `059f9b13453dbf772f76fb44fd4986eda03181df2e7530cd7011e989054d53bf`
  - `judge_qwen38_on_qwen4.jsonl`: `850a37f6d1218cd29008a63f87b0286e3f4cbd4e30c93f15210586eacd285cf8`
  - `judge_summary_qwen38_on_qwen4.json`: `b45ac99f48a6a9d5dd423d163f08f4fd927665683f2699d03124069a749d713c`
  - `results.json`: `3052a317d8bb24b3ce764d029129d55412f89f333b2c0234bc00ba77978e4684`
- **Unmodified frozen Step-1 files:**
  - `experiments/d112_g06_register_fit_rescue.py`: `fd8878132f4b5fe3189da14fd289c6b828ab8d4809b20bc9a68ba7c7de307f76`
  - `experiments/preregistration/d112_g06_register_fit_rescue.json`: `f0d9798dbef043b1510f0fae3b4fc132f8b9b13decc4842a98da1803e0da2cde`
  - `tests/test_d112_g06_register_fit_rescue.py`: `a14318e8c864bd6d042b66cb9dd6876b725b13aef8b84c3f72989c63fdb83b88`
  - `docs/discovery/d112-g06-register-fit-rescue-r313.md`: `a88867fc6773c4e682b8f3874f4404628a9d3a148f973e30644059ee5e98801a`
