# MV-114 · D-112 `G-07.3` Fast-Layer `MV-84`-Init `ModernBERT-large` Unsupported-Claim & Evidence-Ablation Detector + Two-Layer Decoupled-Grounding Fusion: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 228/313, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend with **zero new LLM calls**. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-114` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A541` (2026-12-17), executing the D-034-approved Step-1 freeze (`PR #1613`, merge `ac65b4dd5cd174ae972566fc5fc326926ea33d8f`, strong-model `gemini-4-neon-high` D-034 re-review `ready` `issuecomment-7801880769`).
- **Basis & population:** `24` non-MV-33 discovery documents across `5` verbatim `MV-84` document folds: `250` `all_eligible_250` grounded claim+evidence paragraphs (`500` paired `intact y=0` vs `ablated y=1` items from `MV-104`), including the exact `74`-pair (`148`-item) `mv94_b2_74_slice` parity slice (`MV-94`/`MV-103`), plus `374` unperturbed `B1` `C5_high_conf` paragraphs (`MV-94`/`MV-103`).
- **`MV-103` / `MV-104` parity lock:** `58/58` checks passed at `max_abs_diff = 0.0` (`<= 1e-12`) against `mv103-r313/results.json` and `mv104-r313/results.json`.
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED = 114100`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and paired delta).
- **Local training, latency & cost:** 5-fold doc-held-out `MV-84`-init `ModernBERT-large` (395M) mean-pooled binary classifier (`bfloat16_autocast`, RTX 3090, `epochs = 4`, `batch_size = 4`, `lr = 2e-5`, `max_length = 1024`, unweighted `BCEWithLogitsLoss`, `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` encoder keys loaded / `20` head keys ignored per fold), Fold-0 single-paragraph pure-inference median GPU latency **`23.15 ms`** (`p95 = 29.06 ms`, `mean = 24.52 ms`, `100.0% <= 100 ms`, `peak_vram_mb = 2185.71 MB`), **zero new LLM calls**, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv114-r313/` (`5` files: `freeze.json` + `4` Step-2 artifacts: `oof_predictions.npz`, `fit_summary.json`, `latency.json`, `results.json`).

## Pre-Registered Verdicts (All 4 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_3_fast_ablation_verdict` | **`fast_clears_ablation_bar`** | `mv114_modernbert_large_oof` `ablation_roc_auc = 0.9339` `[0.9163, 0.9587]` on `all_eligible_250` (`>= 0.65`, `ci_lo = 0.9163 > 0.55`) and `0.9273` `[0.8835, 0.9667]` on `mv94_b2_74_slice` (`>= 0.65`, `ci_lo = 0.8835 > 0.55`) | `mv114_modernbert_large_oof` achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` on BOTH `all_eligible_250` and `mv94_b2_74_slice` |
| `g07_3_fast_vs_slow_verdict` | **`fast_matches_or_beats_slow_mv103`** | On `mv94_b2_74_slice`, `mv114_modernbert_large_oof` `ablation_roc_auc = 0.9273` vs `mv103_decoupled_qwen38_27b` `0.7750`; paired `Δ ablation_roc_auc = +0.1523` `[+0.0873, +0.2162]` (`ci_lo = +0.0873 >= -0.05`) | On `mv94_b2_74_slice`, `mv114_modernbert_large_oof` achieves `ablation_roc_auc >= mv103_decoupled_qwen38_27b` (and paired `delta_ablation_roc_auc.ci_lo >= -0.05`) |
| `g07_3_b1_volume_verdict` | **`fast_b1_unrescued_or_insensitive`** | On `B1` (`374` unperturbed `C5_high_conf` paragraphs), `mv114_modernbert_large_oof` emits `b1_flags_per_doc = 14.4583` `[6.7083, 23.7937]` (`347/374`) at `p >= 0.50` and `b1_flags_per_doc_at_07 = 14.3750` `[6.9573, 23.9177]` (`345/374`) at `p >= 0.70` (both `> 10.0`) | Neither `b1_flags_per_doc <= 10.0` at `p >= 0.50` nor `b1_flags_per_doc_at_07 <= 10.0` at `p >= 0.70` is satisfied |
| `trained_latency_viability_verdict` | **`under_100ms_per_paragraph`** | Fold-0 RTX 3090 `bfloat16` single-paragraph (`batch_size = 1`, `n_warmup = 10`, `n_paragraphs = 136`) `median_ms_per_paragraph = 23.15 ms` (`p95 = 29.06 ms`, `mean = 24.52 ms`, `pct_under_100ms = 100.0%`, `peak_vram_mb = 2185.71 MB`) | Strictly finite non-bool `0.0 < median_ms_per_paragraph <= 100.0` |

## Slice 1: `all_eligible_250` (`n_pairs = 250`, `n_items = 500`, `24` docs, `2,000` bootstrap draws)

| Arm | Layer | `ablation_roc_auc` (95% CI) | `ablation_pr_auc` (95% CI) | `within_pair_acc` (95% CI) | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv114_modernbert_large_oof` | Primary fast (`MV-84`-init `ModernBERT-large` OOF) | 0.9339 `[0.9163, 0.9587]` | 0.9313 `[0.9144, 0.9621]` | 1.0000 `[1.0000, 1.0000]` | 0.1560 `[0.0786, 0.2541]` | 0.8880 `[0.8397, 0.9405]` | 0.7320 `[0.6611, 0.7841]` | 0.7320 `[0.6614, 0.7815]` | 0.0000 `[0.0000, 0.0000]` |
| `mv114_modernbert_large_cal_oof` | Primary fast (OOF Platt-calibrated) | 0.9272 `[0.9137, 0.9539]` | 0.9204 `[0.9092, 0.9552]` | 1.0000 `[1.0000, 1.0000]` | 0.1480 `[0.0694, 0.2449]` | 0.8560 `[0.7862, 0.9282]` | 0.7080 `[0.6568, 0.7447]` | 0.7080 `[0.6564, 0.7430]` | 0.0000 `[0.0000, 0.0000]` |

## Slice 2: `mv94_b2_74_slice` (`n_pairs = 74`, `n_items = 148`, `24` docs, `2,000` bootstrap draws)

### All 7 Arms (4 Primary `MV-114` Arms + 3 Parity-Locked `MV-103` Baselines)

| Arm | Layer | `ablation_roc_auc` (95% CI) | `ablation_pr_auc` (95% CI) | `within_pair_acc` (95% CI) | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv114_modernbert_large_oof` | Primary fast (`MV-84`-init `ModernBERT-large` OOF) | 0.9273 `[0.8835, 0.9667]` | 0.9397 `[0.9025, 0.9735]` | 1.0000 `[1.0000, 1.0000]` | 0.1622 `[0.0779, 0.2535]` | 0.8649 `[0.7922, 0.9306]` | 0.7027 `[0.6029, 0.8000]` | 0.7027 `[0.6056, 0.7971]` | 0.0000 `[0.0000, 0.0000]` |
| `mv114_modernbert_large_cal_oof` | Primary fast (OOF Platt-calibrated) | 0.9224 `[0.8797, 0.9625]` | 0.9321 `[0.8916, 0.9699]` | 1.0000 `[1.0000, 1.0000]` | 0.1622 `[0.0779, 0.2535]` | 0.8378 `[0.7500, 0.9136]` | 0.6757 `[0.5789, 0.7692]` | 0.6757 `[0.5802, 0.7671]` | 0.0000 `[0.0000, 0.0000]` |
| `two_layer_mv114_decoupled_qwen38_oof` | Primary two-layer OOF (`mv114` + `qwen38_27b`) | 0.9145 `[0.8717, 0.9548]` | 0.9209 `[0.8729, 0.9650]` | 1.0000 `[1.0000, 1.0000]` | 0.1622 `[0.0779, 0.2535]` | 0.8378 `[0.7500, 0.9136]` | 0.6757 `[0.5789, 0.7692]` | 0.6757 `[0.5802, 0.7671]` | 0.0000 `[0.0000, 0.0000]` |
| `two_layer_mv114_decoupled_qwen2m_oof` | Primary two-layer OOF (`mv114` + 2-model `MV-103`) | 0.9147 `[0.8732, 0.9559]` | 0.9212 `[0.8724, 0.9642]` | 1.0000 `[1.0000, 1.0000]` | 0.1622 `[0.0779, 0.2535]` | 0.8378 `[0.7500, 0.9136]` | 0.6757 `[0.5789, 0.7692]` | 0.6757 `[0.5802, 0.7671]` | 0.0000 `[0.0000, 0.0000]` |
| `mv103_decoupled_qwen38_27b` | Slow LLM baseline (`MV-103` parity-locked) | 0.7750 `[0.7199, 0.8338]` | 0.7473 `[0.6874, 0.8132]` | 0.8784 `[0.8161, 0.9367]` | 0.3919 `[0.2805, 0.5091]` | 0.7027 `[0.5761, 0.8310]` | 0.3108 `[0.1750, 0.4384]` | 0.3378 `[0.2237, 0.4546]` | 0.0270 `[0.0000, 0.0667]` |
| `mv103_decoupled_qwen4_35b` | Slow LLM baseline (`MV-103` parity-locked) | 0.7867 `[0.7451, 0.8456]` | 0.7746 `[0.7308, 0.8278]` | 0.9122 `[0.8687, 0.9512]` | 0.5135 `[0.3690, 0.6615]` | 0.8108 `[0.6875, 0.9254]` | 0.2973 `[0.2055, 0.3846]` | 0.3108 `[0.2167, 0.4028]` | 0.0135 `[0.0000, 0.0429]` |
| `mv103_decoupled_2m_qwen` | Slow LLM baseline (`MV-103` parity-locked) | 0.7853 `[0.7375, 0.8436]` | 0.7884 `[0.7397, 0.8417]` | 0.9257 `[0.8803, 0.9697]` | 0.4189 `[0.2794, 0.5658]` | 0.7568 `[0.6329, 0.8750]` | 0.3378 `[0.2338, 0.4384]` | 0.3378 `[0.2381, 0.4366]` | 0.0000 `[0.0000, 0.0000]` |

### Paired Deltas vs `MV-103` Baselines on `mv94_b2_74_slice` (`n_pairs = 74`)

| Paired Comparison | `Δ ablation_roc_auc` (95% CI) | `Δ ablation_pr_auc` (95% CI) | `Δ within_pair_acc` (95% CI) | `Δ delta_flag_rate` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `mv114_modernbert_large_oof_minus_mv103_decoupled_qwen38_27b` | +0.1523 `[+0.0873, +0.2162]` | +0.1924 `[+0.1303, +0.2616]` | +0.1216 `[+0.0649, +0.1849]` | +0.3919 `[+0.2400, +0.5406]` |
| `mv114_modernbert_large_oof_minus_mv103_decoupled_qwen4_35b` | +0.1406 `[+0.0911, +0.1876]` | +0.1651 `[+0.1229, +0.2067]` | +0.0878 `[+0.0476, +0.1316]` | +0.4054 `[+0.2941, +0.5255]` |
| `mv114_modernbert_large_cal_oof_minus_mv103_decoupled_qwen38_27b` | +0.1474 `[+0.0824, +0.2129]` | +0.1848 `[+0.1217, +0.2552]` | +0.1216 `[+0.0649, +0.1849]` | +0.3649 `[+0.2273, +0.5000]` |
| `mv114_modernbert_large_cal_oof_minus_mv103_decoupled_qwen4_35b` | +0.1357 `[+0.0859, +0.1837]` | +0.1575 `[+0.1157, +0.1994]` | +0.0878 `[+0.0476, +0.1316]` | +0.3784 `[+0.2692, +0.4932]` |
| `two_layer_mv114_decoupled_qwen38_oof_minus_mv103_decoupled_qwen38_27b` | +0.1395 `[+0.0753, +0.2010]` | +0.1736 `[+0.1072, +0.2470]` | +0.1216 `[+0.0649, +0.1849]` | +0.3649 `[+0.2273, +0.5000]` |
| `two_layer_mv114_decoupled_qwen38_oof_minus_mv103_decoupled_qwen4_35b` | +0.1278 `[+0.0803, +0.1742]` | +0.1462 `[+0.1032, +0.1938]` | +0.0878 `[+0.0476, +0.1316]` | +0.3784 `[+0.2692, +0.4932]` |
| `two_layer_mv114_decoupled_qwen2m_oof_minus_mv103_decoupled_qwen38_27b` | +0.1397 `[+0.0779, +0.2034]` | +0.1739 `[+0.1069, +0.2459]` | +0.1216 `[+0.0649, +0.1849]` | +0.3649 `[+0.2273, +0.5000]` |
| `two_layer_mv114_decoupled_qwen2m_oof_minus_mv103_decoupled_qwen4_35b` | +0.1280 `[+0.0803, +0.1724]` | +0.1466 `[+0.1018, +0.1949]` | +0.0878 `[+0.0476, +0.1316]` | +0.3784 `[+0.2692, +0.4932]` |

## Slice 3: `B1` Unperturbed `C5_high_conf` Volume (`n_paragraphs = 374`, `24` docs, `2,000` bootstrap draws)

| Arm | Layer | `p >= 0.50` Flags (`rate`) | `b1_flags_per_doc` at `p >= 0.50` (95% CI) | Med / Max (`p >= 0.50`) | `p >= 0.70` Flags (`rate`) | `b1_flags_per_doc_at_07` at `p >= 0.70` (95% CI) | Med / Max (`p >= 0.70`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv114_modernbert_large_oof` | Primary fast (`MV-84`-init `ModernBERT-large` OOF) | `347/374` (`0.9278`) | 14.4583 `[6.7083, 23.7937]` | `4.0 / 71.0` | `345/374` (`0.9225`) | 14.3750 `[6.9573, 23.9177]` | `4.0 / 71.0` |
| `mv114_modernbert_large_cal_oof` | Primary fast (OOF Platt-calibrated) | `343/374` (`0.9171`) | 14.2917 `[6.6250, 23.4177]` | `4.0 / 71.0` | `318/374` (`0.8503`) | 13.2500 `[6.4990, 21.8354]` | `4.0 / 68.0` |
| `two_layer_mv114_decoupled_qwen38_oof` | Primary two-layer OOF (`mv114` + `qwen38_27b`) | `339/374` (`0.9064`) | 14.1250 `[6.5417, 23.1250]` | `4.0 / 71.0` | `315/374` (`0.8422`) | 13.1250 `[6.5417, 21.7917]` | `4.0 / 68.0` |
| `two_layer_mv114_decoupled_qwen2m_oof` | Primary two-layer OOF (`mv114` + 2-model `MV-103`) | `340/374` (`0.9091`) | 14.1667 `[6.5417, 23.2500]` | `4.0 / 71.0` | `314/374` (`0.8396`) | 13.0833 `[6.4573, 21.5854]` | `4.0 / 69.0` |
| `mv103_decoupled_qwen38_27b` | Slow LLM baseline (`MV-103` parity-locked) | `234/374` (`0.6257`) | 9.7500 `[5.2906, 15.0427]` | `4.0 / 42.0` | `233/374` (`0.6230`) | 9.7083 `[5.2917, 15.5417]` | `4.0 / 51.0` |
| `mv103_decoupled_qwen4_35b` | Slow LLM baseline (`MV-103` parity-locked) | `327/374` (`0.8743`) | 13.6250 `[6.5406, 22.0437]` | `4.5 / 68.0` | `331/374` (`0.8850`) | 13.7917 `[7.0000, 22.5010]` | `4.5 / 69.0` |
| `mv103_decoupled_2m_qwen` | Slow LLM baseline (`MV-103` parity-locked) | `288/374` (`0.7701`) | 12.0000 `[5.8750, 19.4583]` | `4.5 / 64.0` | `279/374` (`0.7460`) | 11.6250 `[6.1250, 18.9583]` | `4.5 / 63.0` |

## 5-Fold `fit` Telemetry & `LY-01` Latency Benchmark (`fit_summary.json`, `latency.json`)

- **Device & precision:** `NVIDIA GeForce RTX 3090` (`cuda`, `bfloat16_autocast`, `CUDA_VISIBLE_DEVICES=1`), total `fit` wall time `673.64 s` (`11m 14s`, inside `12m` GPU lease `fcf4c5561c`), `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170` encoder keys loaded / `20` head keys ignored per fold.

| Fold | Seed | Init Checkpoint | Train / Val Docs | Train / Val Pairs | Val `B1` Paragraphs | Epoch Losses (E1 / E2 / E3 / E4) | Wall Time (s) |
| ---: | ---: | --- | --- | --- | ---: | --- | ---: |
| 0 | `114000` | `fold-0/shared-s84001.safetensors` | `15 / 5` | `182 / 68` | `49` | `0.6165 / 0.4629 / 0.2533 / 0.1018` | `84.88` |
| 1 | `114001` | `fold-1/shared-s84001.safetensors` | `15 / 5` | `174 / 76` | `96` | `0.6415 / 0.5064 / 0.2312 / 0.0955` | `72.01` |
| 2 | `114002` | `fold-2/shared-s84001.safetensors` | `15 / 5` | `227 / 23` | `48` | `0.5766 / 0.4000 / 0.1795 / 0.0756` | `133.58` |
| 3 | `114003` | `fold-3/shared-s84001.safetensors` | `15 / 4` | `190 / 60` | `86` | `0.5776 / 0.3489 / 0.1310 / 0.0589` | `183.92` |
| 4 | `114004` | `fold-4/shared-s84001.safetensors` | `16 / 4` | `227 / 23` | `95` | `0.5892 / 0.3979 / 0.1804 / 0.0749` | `197.70` |

- **`LY-01` latency benchmark (`latency.json`):** `checkpoint_fold = 0`, `card = NVIDIA GeForce RTX 3090`, `precision = bfloat16_autocast`, `batch_size = 1`, `pure_inference_mode = true`, `gradient_checkpointing_disabled_for_inference = true`, `timing_scope = gpu_forward_pass_with_h2d_copy_after_pretokenization_batch_size_1`, `n_warmup = 10`, `n_paragraphs = 136`:
  - `median_ms = 23.15 ms` (`23.1476 ms`; `median_ms_per_paragraph = 23.1476 ms`)
  - `p95_ms = 29.06 ms` (`29.0634 ms`)
  - `mean_ms = 24.52 ms` (`24.5160 ms`)
  - `pct_under_100ms = 100.0%` (`share_under_100ms = 1.0`)
  - `peak_vram_mb = 2185.71 MB` (`2185.7061 MB`)

## Diagnostic Summary

- **Fast-layer `MV-84`-init `ModernBERT-large` strongly clears the `G-07.3` ablation bar and beats slow `MV-103` LLMs at `23.15 ms/paragraph`:** Standalone `mv114_modernbert_large_oof` achieves `ablation_roc_auc = 0.9339` `[0.9163, 0.9587]` on `all_eligible_250` (`250` pairs) and `0.9273` `[0.8835, 0.9667]` on `mv94_b2_74_slice` (`74` pairs), with `within_pair_acc = 1.0000` (`250/250` and `74/74`), `reverse_flip_rate = 0.0000`, `intact_flag_rate = 0.1560` / `0.1622`, and `ablated_flag_rate = 0.8880` / `0.8649`. On `mv94_b2_74_slice`, it outperforms `mv103_decoupled_qwen38_27b` (`0.7750`) by `+0.1523` `[+0.0873, +0.2162]` (`Δ delta_flag_rate = +0.3919` `[+0.2400, +0.5406]`) and `mv103_decoupled_qwen4_35b` (`0.7867`) by `+0.1406` `[+0.0911, +0.1876]`, yielding **`fast_clears_ablation_bar`**, **`fast_matches_or_beats_slow_mv103`**, and **`under_100ms_per_paragraph`** (`23.15 ms` median, `29.06 ms` p95, `100.0% <= 100 ms`).
- **Two-layer fusion with `MV-103` slow LLMs adds no further ablation gain over standalone `mv114_modernbert_large_oof`:** Because the fast-layer logit dominates the 5-fold standardized L2-logistic fusion weights (`1.76–1.99` vs `0.22–0.48` for `qwen38_27b`), `two_layer_mv114_decoupled_qwen38_oof` (`0.9145` `[0.8717, 0.9548]`) and `two_layer_mv114_decoupled_qwen2m_oof` (`0.9147` `[0.8732, 0.9559]`) slightly trail standalone `mv114_modernbert_large_oof` (`0.9273`) while still significantly outperforming both `MV-103` slow-LLM baselines (`+0.1395` and `+0.1397` over `qwen38_27b`).
- **Critical limitation — unperturbed `B1` volume stays above the `<= 10.0` actionable bar (`fast_b1_unrescued_or_insensitive`):** On the `374` unperturbed `B1` `C5_high_conf` paragraphs, `mv114_modernbert_large_oof` flags `347/374` (`92.78%`, `14.4583` flags/doc `[6.7083, 23.7937]`) at `p >= 0.50` and `345/374` (`92.25%`, `14.3750` flags/doc `[6.9573, 23.9177]`) at `p >= 0.70`, while Platt calibration (`14.2917` / `13.2500`) and two-layer fusion (`14.1250` / `13.1250` for `qwen38`; `14.1667` / `13.0833` for `qwen2m`) also remain above `10.0` flags/doc (whereas `mv103_decoupled_qwen38_27b` sits at `9.7500` flags/doc at `p >= 0.50`). Because the fast detector is trained purely on balanced intact (`claim+evidence`) vs evidence-ablated (`claim-only`) pairs and `B1` `C5_high_conf` paragraphs are specifically claim-bearing paragraphs lacking local evidence, the detector consistently classifies them as lacking local evidence rather than filtering `B1` down to an actionable per-document volume; distinguishing *genuinely unsupported* claims from *cross-paragraph-supported* or *background-contextual* claims remains outside a local-paragraph ablation classifier alone.

## Parity, Convergence & Execution Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise SHA-256 (`d112_g07_fast_unsupported_ablation.py`, prereg JSON, `freeze.json`) | Exact 3/3 match against pinned Step-1 digests on `ac65b4dd5cd174ae972566fc5fc326926ea33d8f` | Pass |
| `verify-freeze` (pre-Step-2) | `ok = true`, `28` upstream raw-byte hashes, `1` file (`freeze.json`) | Pass |
| `MV-103` / `MV-104` parity lock (`atol = 1e-12`) | `ok = true`, `n_checked = 58`, `max_abs_diff = 0.0` | Pass |
| Fold leakage & `MV-84` fold alignment (`fit_summary.json`) | `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` encoder keys on `5/5` folds | Pass |
| `mv114_modernbert_large_cal_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 7.105e-15` | Pass |
| `two_layer_mv114_decoupled_qwen38_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 3.775e-15` | Pass |
| `two_layer_mv114_decoupled_qwen2m_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 2.387e-15` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every metric and paired delta across all 3 slices | Pass |

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Premise `verify-freeze` | `f83df7f0a3` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `freeze.json` + `28` upstream hashes verified |
| Stage 1 `fit` | `fcf4c5561c` | `gpu.3090:1`, `cpu:4` | 4 | `12m` GPU (`673.64 s` fit wall; `CUDA_VISIBLE_DEVICES=1`) | 0 | `ok = true`, `250` pairs / `74` B2 / `374` B1, `zero_doc_leakage_verified = true`, `median_ms = 23.15 ms`, peak GPU `8.4 / 24 GB`, `$0.00` USD |
| Stage 2 `evaluate` | `3743ef56c6` | `cpu:4` | 4 | `20 s` | 0 | `ok = true`, `parity_max_abs_diff = 0.0` (`58/58`), all `4` pre-registered verdicts emitted |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv114-r313/`):**
  - `freeze.json`: `baaa87ee67fe50b7f4525ba58ff29723633932f9d5d3ad6a8f2387d251d82220`
  - `oof_predictions.npz`: `8e457144c4f7e2ca986d087247cb1bdb93e56f5ce17725fc0754d74b36ecff46`
  - `fit_summary.json`: `e948b7c8af6142b0159f47f9908198f24528da457c5c2169dee05fba1ac564a2`
  - `latency.json`: `3fff9a38535a80713fd6ddc0d2ea930fb1cb47b3675aa7f9088ccd32f245f970`
  - `results.json`: `97f448ad228bc0f3fdc616ce576ec35b77b0b5b188b07e2a04e1beba52b8b749`
- **Frozen Step-1 code & preregistration (unmodified):**
  - `experiments/d112_g07_fast_unsupported_ablation.py`: `17da2f922f33f641b0b07c88572023eb51bd4e9e28640580f6435c783c8cd9d3`
  - `experiments/preregistration/d112_g07_fast_unsupported_ablation.json`: `00925d1673b57b993ccd014c12a338ff975e7c38883ec4a5af57264438e685a9`
