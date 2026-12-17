# MV-118 · D-112 `G-07.3` Section-Context & Length-Debiased Fine-Tuned `MV-84`-Init `ModernBERT-large` Unsupported-Claim & Evidence-Ablation Rescue: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 241/313, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend with **zero new LLM calls**. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, is **unwired by design** in product code until `G-07` passes, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-118` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A555` (2026-12-17), executing the D-034-approved Step-1 freeze (`PR #1626`, merge `ea3aa4ae08c0bd73c6ee89ab6d7e88865de77f90`).
- **Basis & population:** `24` non-MV-33 discovery documents across `5` verbatim `MV-84` document folds: `250` `all_eligible_250` grounded claim+evidence paragraphs (`500` paired `intact y=0` vs `ablated y=1` items from `MV-104`), `203` `len_ge2_both` length-controlled pairs (`406` items where both intact and ablated paragraphs have `>= 2` sentences), `74` `mv94_b2_74_slice` parity pairs (`148` items from `MV-94`/`MV-103`), plus `374` unperturbed `B1` `C5_high_conf` paragraphs (`MV-94`/`MV-103`) stratified into `101` `b1_len1` (`1`-sentence) and `273` `b1_len_ge2` (`>= 2`-sentence) paragraphs.
- **`MV-103` / `MV-104` / `MV-114` parity lock:** `64/64` checks passed (`58` `MV-103`/`MV-104` + `6` `MV-114`) at `max_abs_diff = 0.0` (`<= 1e-12`) against `mv103-r313/results.json`, `mv104-r313/results.json`, and `mv114-r313/results.json`.
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED = 118100`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and paired delta).
- **Local training, latency & cost:** Two parallel 5-fold doc-held-out `MV-84`-init `ModernBERT-large` (395M) mean-pooled full-section `[TARGET_PARA]` binary classifiers (`bfloat16_autocast`, RTX 3090, `epochs = 4`, `batch_size = 2`, `grad_accum_steps = 2` [effective batch size `4`], `lr = 2e-5`, `max_length = 4096`, unweighted `BCEWithLogitsLoss`, `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` encoder keys loaded / `20` head keys ignored per fold), Fold-0 single-section pure-inference median GPU latency **`25.01 ms`** (`p95 = 70.82 ms`, `mean = 33.72 ms`, `98.53% <= 100 ms`, `peak_vram_mb = 2337.10 MB`), **zero new LLM calls**, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv118-r313/` (`5` files: `freeze.json` + `4` Step-2 artifacts: `oof_predictions.npz`, `fit_summary.json`, `latency.json`, `results.json`).

## Pre-Registered Verdicts (All 4 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_3_sec_ablation_verdict` | **`fast_sec_clears_ablation_and_len_ctrl_bar`** | All 3 `FAST_SEC_ARMS` clear `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` across all 3 slices: `mv118_sec_only_oof` (`0.8708` `[0.7792, 0.9268]`, `0.8609` `[0.7679, 0.9218]`, `0.8787` `[0.8055, 0.9404]`), `mv118_sec_debiased_oof` (`0.8146` `[0.7092, 0.8908]`, `0.7965` `[0.6896, 0.8780]`, `0.8048` `[0.7212, 0.8849]`), and `mv118_sec_debiased_cal_oof` (`0.8102` `[0.7052, 0.8878]`, `0.7920` `[0.6857, 0.8756]`, `0.8008` `[0.7174, 0.8805]`) | Any arm in `FAST_SEC_ARMS` achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` across ALL THREE of `all_eligible_250`, `len_ge2_both`, and `mv94_b2_74_slice` |
| `g07_3_sec_b1_volume_verdict` | **`fast_sec_rescues_b1_to_actionable_bar`** | `mv118_sec_debiased_oof` clears all 3 ablation bars AND emits `b1_flags_per_doc = 8.8333` `[3.4156, 15.7500]` (`212/374`, `56.68%`) at `p >= 0.50` (`<= 10.0`) and `b1_flags_per_doc_at_07 = 6.9167` `[2.4167, 12.4604]` (`166/374`, `44.39%`) at `p >= 0.70` | Exists arm in `FAST_SEC_ARMS` clearing ALL THREE ablation bars AND finite `0.0 <= b1_flags_per_doc <= 10.0` at `p >= 0.50` |
| `g07_3_sec_vs_mv103_and_mv114_verdict` | **`beats_mv103_and_cuts_mv114_b1`** | All 3 `FAST_SEC_ARMS` clear all 3 ablation bars, cut `B1` volume below `MV-114` (`14.4583` flags/doc: `mv118_sec_debiased_oof = 8.8333`, `mv118_sec_debiased_cal_oof = 11.6250`, `mv118_sec_only_oof = 13.7083`), AND beat `mv103_decoupled_qwen38_27b` (`0.7750`) on `mv94_b2_74_slice` (`0.8787`, `0.8048`, `0.8008`) | Exists arm in `FAST_SEC_ARMS` clearing ALL THREE ablation bars AND finite `0.0 <= b1_flags_per_doc < mv114_b1_flags_per_doc` AND on `mv94_b2_74_slice` (`ablation_roc_auc >= mv103_decoupled_qwen38_27b` OR paired `delta_ablation_roc_auc.ci_lo >= -0.05`) |
| `trained_latency_viability_verdict` | **`under_100ms_per_section`** | Fold-0 `mv118_sec_debiased_oof` RTX 3090 `bfloat16` single-section (`batch_size = 1`, `max_length = 4096`, `n_warmup = 10`, `n_sections = 136`) `median_ms_per_section = 25.01 ms` (`p95 = 70.82 ms`, `mean = 33.72 ms`, `pct_under_100ms = 98.53%`, `peak_vram_mb = 2337.10 MB`) | Strictly finite non-bool `0.0 < median_ms_per_section <= 100.0` |

## Slice 1: `all_eligible_250` (`n_pairs = 250`, `n_items = 500`, `24` docs, `2,000` bootstrap draws)

| Arm | Layer | `ablation_roc_auc` (95% CI) | `ablation_pr_auc` (95% CI) | `within_pair_acc` (95% CI) | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv118_sec_only_oof` | Primary fast (full-section `[TARGET_PARA]` OOF) | 0.8708 `[0.7792, 0.9268]` | 0.8500 `[0.7584, 0.9118]` | 0.9740 `[0.9547, 0.9953]` | 0.2280 `[0.0899, 0.4231]` | 0.7720 `[0.6771, 0.9057]` | 0.5440 `[0.3550, 0.7074]` | 0.5440 `[0.3508, 0.7090]` | 0.0000 `[0.0000, 0.0000]` |
| `mv118_sec_debiased_oof` | Primary fast (full-section + length-debiased negs OOF) | 0.8146 `[0.7092, 0.8908]` | 0.8260 `[0.7183, 0.8904]` | 0.9660 `[0.9209, 1.0000]` | 0.0440 `[0.0182, 0.1024]` | 0.4560 `[0.2792, 0.6149]` | 0.4120 `[0.2481, 0.5510]` | 0.4120 `[0.2450, 0.5545]` | 0.0000 `[0.0000, 0.0000]` |
| `mv118_sec_debiased_cal_oof` | Primary fast (OOF Platt-calibrated `sec_debiased`) | 0.8102 `[0.7052, 0.8878]` | 0.8171 `[0.7087, 0.8860]` | 0.9660 `[0.9209, 1.0000]` | 0.3480 `[0.1160, 0.6667]` | 0.7560 `[0.6447, 0.8783]` | 0.4080 `[0.1968, 0.5891]` | 0.4080 `[0.1971, 0.5941]` | 0.0000 `[0.0000, 0.0000]` |
| `mv114_modernbert_large_oof` *(parity-locked baseline)* | Prior fast local-para (`MV-114`, `max_abs_diff = 0.0`) | 0.9339 | — | — | — | — | — | — | — |

- **Paired delta on `all_eligible_250` (`mv118_sec_debiased_oof_minus_mv118_sec_only_oof`):** `Δ ablation_roc_auc = -0.0563` `[-0.1013, -0.0061]`, `Δ ablation_pr_auc = -0.0239` `[-0.0696, +0.0211]`, `Δ within_pair_acc = -0.0080` `[-0.0415, +0.0258]`, `Δ delta_flag_rate = -0.1320` `[-0.2360, -0.0255]`.

## Slice 2: `len_ge2_both` (`n_pairs = 203`, `n_items = 406`, `24` docs, `2,000` bootstrap draws)

| Arm | Layer | `ablation_roc_auc` (95% CI) | `ablation_pr_auc` (95% CI) | `within_pair_acc` (95% CI) | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv118_sec_only_oof` | Primary fast (full-section `[TARGET_PARA]` OOF) | 0.8609 `[0.7679, 0.9218]` | 0.8400 `[0.7526, 0.9105]` | 0.9680 `[0.9417, 0.9949]` | 0.2512 `[0.0933, 0.4740]` | 0.7685 `[0.6615, 0.8860]` | 0.5172 `[0.3178, 0.6875]` | 0.5172 `[0.3153, 0.6882]` | 0.0000 `[0.0000, 0.0000]` |
| `mv118_sec_debiased_oof` | Primary fast (full-section + length-debiased negs OOF) | 0.7965 `[0.6896, 0.8780]` | 0.8037 `[0.7070, 0.8768]` | 0.9631 `[0.9147, 1.0000]` | 0.0542 `[0.0221, 0.1235]` | 0.4335 `[0.2798, 0.5882]` | 0.3793 `[0.2215, 0.5034]` | 0.3793 `[0.2263, 0.5067]` | 0.0000 `[0.0000, 0.0000]` |
| `mv118_sec_debiased_cal_oof` | Primary fast (OOF Platt-calibrated `sec_debiased`) | 0.7920 `[0.6857, 0.8756]` | 0.7941 `[0.7000, 0.8709]` | 0.9631 `[0.9147, 1.0000]` | 0.3498 `[0.1257, 0.6552]` | 0.7340 `[0.6296, 0.8705]` | 0.3842 `[0.1762, 0.5739]` | 0.3842 `[0.1829, 0.5779]` | 0.0000 `[0.0000, 0.0000]` |

- **Paired delta on `len_ge2_both` (`mv118_sec_debiased_oof_minus_mv118_sec_only_oof`):** `Δ ablation_roc_auc = -0.0645` `[-0.1068, -0.0107]`, `Δ ablation_pr_auc = -0.0364` `[-0.0793, +0.0103]`, `Δ within_pair_acc = -0.0049` `[-0.0412, +0.0294]`, `Δ delta_flag_rate = -0.1379` `[-0.2303, -0.0385]`.

## Slice 3: `mv94_b2_74_slice` (`n_pairs = 74`, `n_items = 148`, `24` docs, `2,000` bootstrap draws)

### All 8 Arms (5 Primary `MV-118` Arms + 3 Parity-Locked `MV-103` Baselines) + `MV-114` Parity Baseline

| Arm | Layer | `ablation_roc_auc` (95% CI) | `ablation_pr_auc` (95% CI) | `within_pair_acc` (95% CI) | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv118_sec_only_oof` | Primary fast (full-section `[TARGET_PARA]` OOF) | 0.8787 `[0.8055, 0.9404]` | 0.8597 `[0.7898, 0.9438]` | 0.9730 `[0.9367, 1.0000]` | 0.2432 `[0.1059, 0.4000]` | 0.8108 `[0.6790, 0.9153]` | 0.5676 `[0.4030, 0.7164]` | 0.5676 `[0.4058, 0.7213]` | 0.0000 `[0.0000, 0.0000]` |
| `mv118_sec_debiased_oof` | Primary fast (full-section + length-debiased negs OOF) | 0.8048 `[0.7212, 0.8849]` | 0.8180 `[0.7443, 0.8988]` | 0.9865 `[0.9555, 1.0000]` | 0.0946 `[0.0143, 0.1944]` | 0.4865 `[0.3182, 0.6364]` | 0.3919 `[0.2528, 0.5275]` | 0.3919 `[0.2466, 0.5393]` | 0.0000 `[0.0000, 0.0000]` |
| `mv118_sec_debiased_cal_oof` | Primary fast (OOF Platt-calibrated `sec_debiased`) | 0.8008 `[0.7174, 0.8805]` | 0.8115 `[0.7376, 0.8943]` | 0.9865 `[0.9555, 1.0000]` | 0.3108 `[0.1549, 0.4789]` | 0.6892 `[0.5405, 0.8256]` | 0.3784 `[0.2308, 0.5309]` | 0.3784 `[0.2307, 0.5412]` | 0.0000 `[0.0000, 0.0000]` |
| `two_layer_mv118_decoupled_qwen38_oof` | Primary two-layer OOF (`sec_debiased` + `qwen38_27b`) | 0.8722 `[0.8089, 0.9304]` | 0.8808 `[0.8241, 0.9392]` | 1.0000 `[1.0000, 1.0000]` | 0.2162 `[0.1163, 0.3333]` | 0.7838 `[0.6761, 0.8767]` | 0.5676 `[0.4286, 0.7052]` | 0.5676 `[0.4268, 0.7077]` | 0.0000 `[0.0000, 0.0000]` |
| `two_layer_mv118_decoupled_qwen2m_oof` | Primary two-layer OOF (`sec_debiased` + 2-model `MV-103`) | 0.8731 `[0.8147, 0.9307]` | 0.8789 `[0.8236, 0.9395]` | 1.0000 `[1.0000, 1.0000]` | 0.2162 `[0.0946, 0.3522]` | 0.7838 `[0.6719, 0.8788]` | 0.5676 `[0.4156, 0.7143]` | 0.5676 `[0.4118, 0.7250]` | 0.0000 `[0.0000, 0.0000]` |
| `mv103_decoupled_qwen38_27b` | Slow LLM baseline (`MV-103` parity-locked) | 0.7750 `[0.7220, 0.8313]` | 0.7473 `[0.6860, 0.8110]` | 0.8784 `[0.8161, 0.9357]` | 0.3919 `[0.2843, 0.5085]` | 0.7027 `[0.5614, 0.8205]` | 0.3108 `[0.1774, 0.4400]` | 0.3378 `[0.2174, 0.4535]` | 0.0270 `[0.0000, 0.0698]` |
| `mv103_decoupled_qwen4_35b` | Slow LLM baseline (`MV-103` parity-locked) | 0.7867 `[0.7462, 0.8437]` | 0.7746 `[0.7326, 0.8305]` | 0.9122 `[0.8654, 0.9521]` | 0.5135 `[0.3750, 0.6579]` | 0.8108 `[0.6794, 0.9189]` | 0.2973 `[0.2022, 0.3827]` | 0.3108 `[0.2162, 0.3976]` | 0.0135 `[0.0000, 0.0449]` |
| `mv103_decoupled_2m_qwen` | Slow LLM baseline (`MV-103` parity-locked) | 0.7853 `[0.7376, 0.8417]` | 0.7884 `[0.7440, 0.8409]` | 0.9257 `[0.8820, 0.9683]` | 0.4189 `[0.2840, 0.5645]` | 0.7568 `[0.6250, 0.8710]` | 0.3378 `[0.2338, 0.4429]` | 0.3378 `[0.2353, 0.4430]` | 0.0000 `[0.0000, 0.0000]` |
| `mv114_modernbert_large_oof` *(parity-locked baseline)* | Prior fast local-para (`MV-114`, `max_abs_diff = 0.0`) | 0.9273 | — | — | — | — | — | — | — |

### Paired Deltas vs `MV-103` Baselines on `mv94_b2_74_slice` (`n_pairs = 74`)

| Paired Comparison | `Δ ablation_roc_auc` (95% CI) | `Δ ablation_pr_auc` (95% CI) | `Δ within_pair_acc` (95% CI) | `Δ delta_flag_rate` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `mv118_sec_only_oof_minus_mv103_decoupled_qwen38_27b` | +0.1037 `[+0.0184, +0.1864]` | +0.1124 `[+0.0228, +0.2172]` | +0.0946 `[+0.0205, +0.1667]` | +0.2568 `[+0.0253, +0.4658]` |
| `mv118_sec_only_oof_minus_mv103_decoupled_qwen4_35b` | +0.0920 `[+0.0299, +0.1524]` | +0.0850 `[+0.0202, +0.1634]` | +0.0608 `[+0.0118, +0.1149]` | +0.2703 `[+0.1000, +0.4269]` |
| `mv118_sec_debiased_oof_minus_mv103_decoupled_qwen38_27b` | +0.0298 `[-0.0593, +0.1109]` | +0.0707 `[-0.0074, +0.1531]` | +0.1081 `[+0.0368, +0.1774]` | +0.0811 `[-0.1061, +0.2469]` |
| `mv118_sec_debiased_oof_minus_mv103_decoupled_qwen4_35b` | +0.0181 `[-0.0559, +0.0949]` | +0.0434 `[-0.0269, +0.1163]` | +0.0743 `[+0.0274, +0.1226]` | +0.0946 `[-0.0725, +0.2535]` |
| `mv118_sec_debiased_cal_oof_minus_mv103_decoupled_qwen38_27b` | +0.0257 `[-0.0623, +0.1081]` | +0.0642 `[-0.0151, +0.1490]` | +0.1081 `[+0.0368, +0.1774]` | +0.0676 `[-0.1191, +0.2568]` |
| `mv118_sec_debiased_cal_oof_minus_mv103_decoupled_qwen4_35b` | +0.0141 `[-0.0610, +0.0919]` | +0.0369 `[-0.0346, +0.1122]` | +0.0743 `[+0.0274, +0.1226]` | +0.0811 `[-0.0698, +0.2456]` |
| `two_layer_mv118_decoupled_qwen38_oof_minus_mv103_decoupled_qwen38_27b` | +0.0972 `[+0.0501, +0.1466]` | +0.1335 `[+0.0844, +0.1915]` | +0.1216 `[+0.0649, +0.1825]` | +0.2568 `[+0.1304, +0.3750]` |
| `two_layer_mv118_decoupled_qwen38_oof_minus_mv103_decoupled_qwen4_35b` | +0.0855 `[+0.0302, +0.1379]` | +0.1061 `[+0.0565, +0.1619]` | +0.0878 `[+0.0486, +0.1301]` | +0.2703 `[+0.1507, +0.3977]` |
| `two_layer_mv118_decoupled_qwen2m_oof_minus_mv103_decoupled_qwen38_27b` | +0.0981 `[+0.0453, +0.1538]` | +0.1316 `[+0.0752, +0.1975]` | +0.1216 `[+0.0649, +0.1825]` | +0.2568 `[+0.1233, +0.3818]` |
| `two_layer_mv118_decoupled_qwen2m_oof_minus_mv103_decoupled_qwen4_35b` | +0.0864 `[+0.0372, +0.1345]` | +0.1043 `[+0.0564, +0.1571]` | +0.0878 `[+0.0486, +0.1301]` | +0.2703 `[+0.1392, +0.4138]` |

## Slice 4: `B1` Unperturbed `C5_high_conf` Volume & Length Stratification (`n = 374`, `24` docs, `2,000` bootstrap draws)

### Overall `B1` (`n_paragraphs = 374`)

| Arm | Layer | `p >= 0.50` Flags (`rate`) | `b1_flags_per_doc` at `p >= 0.50` (95% CI) | Med / Max (`p >= 0.50`) | `p >= 0.70` Flags (`rate`) | `b1_flags_per_doc_at_07` at `p >= 0.70` (95% CI) | Med / Max (`p >= 0.70`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv118_sec_only_oof` | Primary fast (full-section `[TARGET_PARA]` OOF) | `329/374` (`0.8797`) | 13.7083 `[6.5823, 22.5437]` | `4.0 / 70.0` | `234/374` (`0.6257`) | 9.7500 `[3.4156, 17.9583]` | `1.5 / 69.0` |
| `mv118_sec_debiased_oof` | Primary fast (full-section + length-debiased negs OOF) | **`212/374` (`0.5668`)** | **8.8333 `[3.4156, 15.7500]`** | **`2.0 / 58.0`** | **`166/374` (`0.4439`)** | **6.9167 `[2.4167, 12.4604]`** | **`1.0 / 54.0`** |
| `mv118_sec_debiased_cal_oof` | Primary fast (OOF Platt-calibrated `sec_debiased`) | `279/374` (`0.7460`) | 11.6250 `[5.3333, 19.2104]` | `4.0 / 60.0` | `202/374` (`0.5401`) | 8.4167 `[3.2917, 14.7083]` | `1.5 / 58.0` |
| `two_layer_mv118_decoupled_qwen38_oof` | Primary two-layer OOF (`sec_debiased` + `qwen38_27b`) | `302/374` (`0.8075`) | 12.5833 `[6.2490, 20.4177]` | `4.0 / 65.0` | `246/374` (`0.6578`) | 10.2500 `[4.7490, 17.2083]` | `3.5 / 63.0` |
| `two_layer_mv118_decoupled_qwen2m_oof` | Primary two-layer OOF (`sec_debiased` + 2-model `MV-103`) | `301/374` (`0.8048`) | 12.5417 `[6.2083, 20.4583]` | `4.0 / 65.0` | `248/374` (`0.6631`) | 10.3333 `[4.8333, 17.0417]` | `4.0 / 64.0` |
| `mv103_decoupled_qwen38_27b` | Slow LLM baseline (`MV-103` parity-locked) | `234/374` (`0.6257`) | 9.7500 `[5.4583, 14.8771]` | `4.0 / 42.0` | `233/374` (`0.6230`) | 9.7083 `[5.1250, 15.1677]` | `4.0 / 51.0` |
| `mv103_decoupled_qwen4_35b` | Slow LLM baseline (`MV-103` parity-locked) | `327/374` (`0.8743`) | 13.6250 `[6.7500, 21.9187]` | `4.5 / 68.0` | `331/374` (`0.8850`) | 13.7917 `[6.7490, 22.0844]` | `4.5 / 69.0` |
| `mv103_decoupled_2m_qwen` | Slow LLM baseline (`MV-103` parity-locked) | `288/374` (`0.7701`) | 12.0000 `[6.2083, 19.2104]` | `4.5 / 64.0` | `279/374` (`0.7460`) | 11.6250 `[5.8750, 18.5010]` | `4.5 / 63.0` |
| `mv114_modernbert_large_oof` *(parity-locked baseline)* | Prior fast local-para (`MV-114`, `max_abs_diff = 0.0`) | `347/374` (`0.9278`) | 14.4583 | — | `345/374` (`0.9225`) | 14.3750 | — |

### `B1` Length Stratification: `b1_len1` (`n = 101`, `1`-sentence) vs `b1_len_ge2` (`n = 273`, `>= 2`-sentence)

| Arm | `b1_len1` `p >= 0.50` (`rate` / FF/doc [95% CI]) | `b1_len1` `p >= 0.70` (`rate` / FF/doc [95% CI]) | `b1_len_ge2` `p >= 0.50` (`rate` / FF/doc [95% CI]) | `b1_len_ge2` `p >= 0.70` (`rate` / FF/doc [95% CI]) |
| --- | ---: | ---: | ---: | ---: |
| `mv118_sec_only_oof` | `96/101` (`0.9505`) / `4.0000` `[1.1667, 7.9177]` | `74/101` (`0.7327`) / `3.0833` `[0.6240, 6.7104]` | `233/273` (`0.8535`) / `9.7083` `[4.7917, 15.2083]` | `160/273` (`0.5861`) / `6.6667` `[2.6667, 11.5417]` |
| **`mv118_sec_debiased_oof`** | **`60/101` (`0.5941`) / `2.5000` `[0.5000, 5.4594]`** | **`50/101` (`0.4950`) / `2.0833` `[0.2917, 4.8333]`** | **`152/273` (`0.5568`) / `6.3333` `[2.6667, 10.7500]`** | **`116/273` (`0.4249`) / `4.8333` `[1.9583, 8.2500]`** |
| `mv118_sec_debiased_cal_oof` | `76/101` (`0.7525`) / `3.1667` `[0.9167, 6.4583]` | `57/101` (`0.5644`) / `2.3750` `[0.4573, 5.2917]` | `203/273` (`0.7436`) / `8.4583` `[4.1250, 13.3771]` | `145/273` (`0.5311`) / `6.0417` `[2.7500, 9.9594]` |
| `two_layer_mv118_decoupled_qwen38_oof` | `93/101` (`0.9208`) / `3.8750` `[1.2073, 7.5844]` | `80/101` (`0.7921`) / `3.3333` `[0.9583, 6.6667]` | `209/273` (`0.7656`) / `8.7083` `[4.6250, 13.3750]` | `166/273` (`0.6081`) / `6.9167` `[3.7083, 10.7917]` |
| `two_layer_mv118_decoupled_qwen2m_oof` | `94/101` (`0.9307`) / `3.9167` `[1.2500, 7.6260]` | `79/101` (`0.7822`) / `3.2917` `[0.9573, 6.5844]` | `207/273` (`0.7582`) / `8.6250` `[4.4583, 13.3344]` | `169/273` (`0.6190`) / `7.0417` `[3.7906, 11.0010]` |
| `mv103_decoupled_qwen38_27b` | `69/101` (`0.6832`) / `2.8750` `[1.0833, 5.1250]` | `87/101` (`0.8614`) / `3.6250` `[1.1250, 6.9583]` | `165/273` (`0.6044`) / `6.8750` `[3.9990, 10.0833]` | `146/273` (`0.5348`) / `6.0833` `[3.8750, 8.5427]` |
| `mv103_decoupled_qwen4_35b` | `98/101` (`0.9703`) / `4.0833` `[1.2500, 8.0010]` | `99/101` (`0.9802`) / `4.1250` `[1.2500, 8.0010]` | `229/273` (`0.8388`) / `9.5417` `[5.0823, 14.6250]` | `232/273` (`0.8498`) / `9.6667` `[5.3750, 14.8344]` |
| `mv103_decoupled_2m_qwen` | `95/101` (`0.9406`) / `3.9583` `[1.2083, 7.7917]` | `95/101` (`0.9406`) / `3.9583` `[1.2083, 7.6260]` | `193/273` (`0.7070`) / `8.0417` `[4.5000, 12.0417]` | `184/273` (`0.6740`) / `7.6667` `[4.5833, 11.2510]` |

## 5-Fold `fit` Telemetry & Latency Benchmark (`fit_summary.json`, `latency.json`)

- **Device & precision:** `NVIDIA GeForce RTX 3090` (`cuda`, `bfloat16_autocast`, `CUDA_VISIBLE_DEVICES=0`), total `fit` wall time `5087.15 s` (`1h 24m 47s` inside `fit`, `1h 25m 01s` total `gq` lease `a36e9ee78f`, revised from `60m` to `+40m` at 50m elapsed), peak GPU memory `10.9 / 24 GB`, `92%` card load, `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170` encoder keys loaded / `20` head keys ignored per fold across all `10/10` fold-arm fits.
- **Length-debiased intact negatives:** Every fold (`0..4`) selected the exact full quota of `200` deterministic train-fold non-`B1` non-`all_eligible` intact negatives (`100` `1`-sentence + `100` `>= 2`-sentence) from sections with another paragraph carrying `MV-84` OOF evidence (`max(p_cites_source, p_quantified) >= 0.50`), with `0` val-doc, `0` `B1`, and `0` `all_eligible` overlap.

| Fold | Init Checkpoint | Train / Val Docs | Train / Val Pairs | Val `B1` | Debiased Negs (`1s` / `>=2s`) | `sec_only` Seed & Epoch Losses (E1 / E2 / E3 / E4) | `sec_only` Wall (s) | `sec_debiased` Seed & Epoch Losses (E1 / E2 / E3 / E4) | `sec_debiased` Wall (s) |
| ---: | --- | --- | --- | ---: | --- | --- | ---: | --- | ---: |
| 0 | `fold-0/shared-s84001.safetensors` | `19 / 5` | `182 / 68` | `49` | `200` (`100 / 100`) | `118000`: `0.7308 / 0.7106 / 0.6895 / 0.6744` | `369.82` | `118500`: `0.6639 / 0.6279 / 0.5988 / 0.5695` | `597.02` |
| 1 | `fold-1/shared-s84001.safetensors` | `19 / 5` | `174 / 76` | `96` | `200` (`100 / 100`) | `118001`: `0.7467 / 0.7086 / 0.6351 / 0.5158` | `342.16` | `118501`: `0.6617 / 0.6078 / 0.5337 / 0.3670` | `547.45` |
| 2 | `fold-2/shared-s84001.safetensors` | `19 / 5` | `227 / 23` | `48` | `200` (`100 / 100`) | `118002`: `0.7308 / 0.7156 / 0.4741 / 0.2969` | `389.83` | `118502`: `0.6648 / 0.6333 / 0.4780 / 0.2359` | `613.59` |
| 3 | `fold-3/shared-s84001.safetensors` | `20 / 4` | `190 / 60` | `86` | `200` (`100 / 100`) | `118003`: `0.7493 / 0.6687 / 0.4427 / 0.2764` | `363.45` | `118503`: `0.6565 / 0.6201 / 0.5379 / 0.2963` | `608.55` |
| 4 | `fold-4/shared-s84001.safetensors` | `19 / 5` | `227 / 23` | `95` | `200` (`100 / 100`) | `118004`: `0.7346 / 0.7130 / 0.4703 / 0.3013` | `485.97` | `118504`: `0.6729 / 0.5991 / 0.4317 / 0.2324` | `765.78` |

- **Latency benchmark (`latency.json`):** `checkpoint_fold = 0`, `checkpoint_arm = mv118_sec_debiased_oof`, `card = NVIDIA GeForce RTX 3090`, `precision = bfloat16_autocast`, `batch_size = 1`, `max_length = 4096`, `pure_inference_mode = true`, `gradient_checkpointing_disabled_for_inference = true`, `timing_scope = gpu_forward_pass_with_h2d_copy_after_pretokenization_batch_size_1_full_section`, `n_warmup = 10`, `n_sections = 136`:
  - `median_ms = 25.01 ms` (`25.0051 ms`; `median_ms_per_section = 25.0051 ms`)
  - `p95_ms = 70.82 ms` (`70.8177 ms`)
  - `mean_ms = 33.72 ms` (`33.7184 ms`)
  - `pct_under_100ms = 98.53%` (`share_under_100ms = 0.9853`, i.e., `134/136` sections `<= 100 ms`)
  - `peak_vram_mb = 2337.10 MB` (`2337.1011 MB`)

## Diagnostic Summary & Methodological Notes

- **All 4 pre-registered verdicts clear simultaneously at `25.01 ms/section` and `$0.00` USD:** `mv118_sec_debiased_oof` (full-section `[TARGET_PARA]` context + `200`/fold length-debiased intact negatives) resolves `MV-114`'s `B1` volume bottleneck while preserving strong ablation discrimination on all three slices (`all_eligible_250`: `0.8146` `[0.7092, 0.8908]`; `len_ge2_both`: `0.7965` `[0.6896, 0.8780]`; `mv94_b2_74_slice`: `0.8048` `[0.7212, 0.8849]`; `within_pair_acc = 0.9631–0.9865`; `reverse_flip_rate = 0.0000`). On `B1` (`374` unperturbed `C5_high_conf` paragraphs), `mv118_sec_debiased_oof` drops volume from `MV-114`'s `14.4583` (`347/374`) to **`8.8333` flags/doc** (`212/374`, `56.68%`) at `p >= 0.50` (`-5.6250` flags/doc, `-38.9%`) and **`6.9167` flags/doc** (`166/374`, `44.39%`) at `p >= 0.70`, beating slow LLM `mv103_decoupled_qwen38_27b` on both `mv94_b2_74_slice` ablation AUC (`0.8048` vs `0.7750`, `+0.0298`) and `B1` volume (`8.8333` vs `9.7500` flags/doc) at `25.01 ms/section`.
- **Factoring section context vs length-debiased negatives (`B1` `b1_len1` vs `b1_len_ge2`):**
  - Full-section `[TARGET_PARA]` context alone (`mv118_sec_only_oof`) preserves higher raw ablation AUC (`0.8708` / `0.8609` / `0.8787`, `+0.1037` `[+0.0184, +0.1864]` over `mv103_decoupled_qwen38_27b`) and brings `B1` at `p >= 0.70` down to `9.7500` flags/doc (`234/374`), but leaves `p >= 0.50` at `13.7083` (`329/374`) and still flags `96/101` (`95.05%`) of `1`-sentence `B1` paragraphs (`b1_len1`).
  - Adding `200`/fold length-debiased intact negatives (`mv118_sec_debiased_oof`, `100` `1`-sentence + `100` `>= 2`-sentence from cross-paragraph-supported sections) cuts `b1_len1` flags from `96/101` (`95.05%`, `101/101` in `MV-114`) to **`60/101` (`59.41%`)** at `p >= 0.50` (`50/101` = `49.50%` at `p >= 0.70`), matching `b1_len_ge2` (`152/273` = `55.68%` at `p >= 0.50`; `116/273` = `42.49%` at `p >= 0.70`) within `3.7 pp` and neutralizing the `1`-sentence prior at a modest `-0.0563` AUC trade-off (`0.8708 -> 0.8146`) that remains well above all pre-registered bars.
- **Calibration & two-layer fusion trade-off:** Because OOF Platt calibration (`mv118_sec_debiased_cal_oof`) and OOF two-layer L2-logistic fusion (`two_layer_mv118_decoupled_qwen38_oof`, `two_layer_mv118_decoupled_qwen2m_oof`) are fit on balanced 50/50 intact-vs-ablated pairs (without the extra `200`/fold intact negatives), they re-center the `p = 0.50` threshold toward the balanced pair prior (`b1_flags_per_doc` rises from `8.8333` to `11.6250`, `12.5833`, and `12.5417` respectively). Two-layer fusion recovers `mv94_b2_74_slice` ablation AUC to `0.8722` / `0.8731` (`within_pair_acc = 1.0000`, `+0.0972` / `+0.0981` over `mv103_decoupled_qwen38_27b`) with both layers carrying substantial standardized L2-logistic weight (`1.36–1.54` for `mv118_sec_debiased_logit` and `1.08–1.20` for `mv103_decoupled_qwen38_score`), confirming genuine complementarity between the fast section-context detector and the slow decoupled-grounding LLM.
- **Methodological note on `max_length = 4096` truncation coverage:** Using `ModernBERT-large`'s `max_length = 4096` token window (approximately `16,384` characters), full-section formatting keeps `[/TARGET_PARA]` cleanly inside the context window for **`~98.8%`** of items, with only **`3/250` (`1.2%`)** `all_eligible_250` pairs and **`4/374` (`1.1%`)** `B1` items having `[/TARGET_PARA]` past `16,384` characters (where tail truncation can clip part or all of the target paragraph in very long sections). No post-hoc filtering or truncation workaround was applied in Step 2, preserving strict D-034 adherence to the frozen Step-1 implementation.

## Parity, Convergence & Execution Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise `verify-freeze` (pre-Step-2, `gq` lease `9b39645886`) | `ok = true`, `29` upstream raw-byte hashes, strictly `1` private file (`freeze.json`) | Pass |
| `MV-103` / `MV-104` / `MV-114` parity lock (`atol = 1e-12`) | `ok = true`, `n_checked = 64` (`58` `MV-103`/`MV-104` + `6` `MV-114`), `max_abs_diff = 0.0` | Pass |
| Fold leakage & `MV-84` fold alignment (`fit_summary.json`) | `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170/170` encoder keys on `10/10` fold-arm fits | Pass |
| `mv118_sec_debiased_cal_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 7.105e-15` | Pass |
| `two_layer_mv118_decoupled_qwen38_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 3.553e-15` | Pass |
| `two_layer_mv118_decoupled_qwen2m_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 5.473e-14` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every metric and paired delta across all slices & `B1` strata | Pass |

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Stage 1 `verify-freeze` | `9b39645886` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `files = ["freeze.json"]`, `29` upstream raw-byte hashes verified |
| Stage 2 `fit` | `a36e9ee78f` | `gpu.3090:1`, `cpu:4` | 4 | `1h 25m 01s` (`5087.15 s` fit wall; `CUDA_VISIBLE_DEVICES=0`; revised `+40m` at 50m) | 0 | `ok = true`, `250` pairs / `203` `len_ge2_both` / `74` `B2` / `374` `B1`, `zero_doc_leakage_verified = true`, `median_ms_per_section = 25.01 ms`, peak GPU `10.9 / 24 GB`, `$0.00` USD |
| Stage 3 `evaluate` | `9b97e654ef` | `cpu:4` | 4 | `1m 14s` | 0 | `ok = true`, `parity_max_abs_diff = 0.0` (`64/64`), all `4` pre-registered verdicts positive |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv118-r313/`):**
  - `freeze.json`: `d9a3357b0570e187e8c3f560c27c0487ef344d945f44871123e2bf087ca8fdc3`
  - `oof_predictions.npz`: `e4e0cc23e3000b8881f59bce56e185e4d4889a74d2ae217ba0e456895ed6eee7`
  - `fit_summary.json`: `7f676fd44d675e9ee0eb8c1cc96d3b0b08692e0bdade544bb3252733e6683be7`
  - `latency.json`: `74be9a8974757b1320387e3ae8d0c31b8e45c831339a4f3a72057f8ccb8fef58`
  - `results.json`: `416395a71ffc67e199b903c9641c230444fa358af857663fad1cffcbf4c7b1a6`
- **Frozen Step-1 code & preregistration (unmodified):**
  - `experiments/d112_g07_sec_context_unsupported_rescue.py`: `78af8f5738180e6ad6e79d0c0f0f81e8c3134d022a6992ea01ec2448984ee726`
  - `experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json`: `ebc15852cb3b733129b26d56217a84c2b8c779e9d350976069986b116f0fea31`
