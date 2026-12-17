# MV-116 · D-112 `G-07.3` Zero-Shot Pretrained `FactCG-DeBERTa-v3-Large` + `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` Unsupported-Claim & Evidence-Ablation Rescue: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (`100%` offline I9, **`$0.00` USD** cloud spend, **zero** fine-tuning, **zero** new LLM calls, **zero** expert or operator judgment). It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All figures below are measured on `MV-104`/`MV-103`/`MV-114`'s frozen `250` `all_eligible` grounded claim+evidence paragraphs (`500` paired `intact` vs `ablated` items, including the `203`-pair `len_ge2_both` diagnostic slice and `MV-94`/`MV-103`'s `74`-pair `B2` parity slice) plus `MV-94`/`MV-103`'s `374` unperturbed `B1` `C5_high_conf` paragraphs across `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds.

- **Row & lane:** MV-116 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A549` (2026-12-17), pinned base `5582321fd24c10c8641051da140f3797364cb71e` (Step 1 blind freeze merged at `dd250a5be856376fece303355745c083925d7cdb`, `PR #1619`).
- **Frozen code & preregistration (strictly unmodified):**
  - `experiments/d112_g07_zeroshot_nli_ablation_rescue.py` (`sha256: 2af442f66087cd5e77e4bda7e0cb0333947f44296326b15639e804f5b5c2ec55`)
  - `experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json` (`sha256: 8fc8b573995d7612604029e6fae45627e56a14e0448e09e822b208977178d63d`)
  - `/work/embed-write/output/moves/mv116-r313/freeze.json` (`sha256: 2185f1b627c2dae0c2e355d7c16f75c4c022cb9df00ffc72edd3069d87c8cd77`)
- **Step 2 execution & parity:**
  - `verify-freeze`: `gq` lease `3f190e2cb5` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.
  - `score`: `gq` lease `dc03316570` (`gpu.3090:1`, `cpu:4`, thread cap `4`, `CUDA_VISIBLE_DEVICES=1`, `bfloat16_autocast`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO`), exit `0`, `wall_seconds = 539.02 s`, `874` items (`250` pairs = `500` intact/ablated + `374` B1), `35,385` sentence pairs scored, `$0.00` USD.
  - `evaluate`: `gq` lease `6fa0c8e6cb` (`cpu:4`, thread cap `4`, `BOOT_SEED = 116100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs), exit `0`, `ok = true`.
  - **Upstream parity lock (`MV-103` & `MV-104`):** `parity_checks.ok = true`, `n_checked = 58`, `max_abs_diff = 0.0` (`atol = 1e-12`).
  - **Fail-closed synthetic polarity checks (before real-data scoring):**
    - `yaxili96/FactCG-DeBERTa-v3-Large` (`grounded_label_idx = 1`, `ungrounded_label_idx = 0`): `ok = true`, `entailed_grounded_logit = 0.7832`, `contradicted_grounded_logit = -0.3926`.
    - `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`entail = 0`, `neutral = 1`, `contra = 2`): `ok = true`, `entailed_minus_contra = 8.4688`, `contradicted_minus_contra = -8.7969`.

## Pre-Registered 4-Axis Verdicts

| Axis | Pre-Registered Verdict | Exact Basis (`output/moves/mv116-r313/results.json`) |
| --- | --- | --- |
| `g07_3_zeroshot_nli_ablation_verdict` | **`zeroshot_nli_ablation_weak_or_null`** | Best fast/zero-shot arm (`fast_zeroshot_nli_para_sec_oof`) achieves `ablation_roc_auc = 0.6439 [0.5972, 0.6770]` on `all_eligible_250` (`< 0.65` bar) and `0.6262 [0.5806, 0.6844]` on `mv94_b2_74_slice` (`< 0.65` bar); all three section-only fast arms are near chance (`0.4853`–`0.5187` on `all_eligible_250`). |
| `g07_3_zeroshot_nli_vs_slow_verdict` | **`slow_mv103_remains_superior`** | On `mv94_b2_74_slice`, all 4 fast arms lag `mv103_decoupled_qwen38_27b` (`0.7750 [0.7213, 0.8330]`) with paired `delta_ablation_roc_auc` from `-0.2915` to `-0.1488` (best `ci_lo = -0.2116 < -0.05`); neither two-layer arm beats slow `MV-103` (`two_layer_nli_decoupled_qwen38_oof` `delta = -0.0026 [-0.0375, 0.0302]`; `two_layer_nli_decoupled_qwen2m_oof` `delta = -0.0075 [-0.0530, 0.0370]`). |
| `g07_3_zeroshot_nli_b1_volume_verdict` | **`fast_nli_b1_unrescued_or_insensitive`** | Zero fast/zero-shot arms satisfy the ablation-verified precondition (`ablation_roc_auc >= 0.65` and `ci_lo > 0.55` on `all_eligible_250`), so raw B1 flag counts (`6.67`–`7.67` flags/doc at `p >= 0.50`) are not ablation-verified rescues. |
| `nli_ablation_latency_viability_verdict` | **`under_250ms_per_paragraph`** | Both models have finite positive medians on RTX 3090 (`factcg.median_ms = 137.46 ms`, `deberta_nli.median_ms = 170.51 ms`) and `min(factcg.median_ms, deberta_nli.median_ms) = 137.46 ms <= 250.0 ms`. **Caveat for multi-model arms:** combined sequential median latency `factcg.median_ms + deberta_nli.median_ms = 307.98 ms` (`> 250.0 ms`). |

## Slice 1: `all_eligible_250` (`n_pairs = 250`, `n_items = 500`, `24` docs)

| Arm | Ablation ROC-AUC (95% CI) | Ablation PR-AUC (95% CI) | Within-Pair Acc (95% CI) | Intact Flag Rate | Ablated Flag Rate | Delta Flag Rate (95% CI) | Paired Flip | Reverse Flip |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| `factcg_sec_zeroshot` | `0.5049 [0.4924, 0.5215]` | `0.5060 [0.4954, 0.5246]` | `0.5100 [0.4856, 0.5535]` | `0.4680` | `0.4680` | `0.0000 [-0.0294, 0.0383]` | `0.0680` | `0.0680` |
| `deberta_nli_sec_zeroshot` | `0.4853 [0.4608, 0.5071]` | `0.4949 [0.4682, 0.5289]` | `0.5260 [0.4753, 0.5662]` | `0.4280` | `0.4040` | `-0.0240 [-0.0625, 0.0176]` | `0.0440` | `0.0680` |
| `fast_zeroshot_nli_sec_oof` | `0.5187 [0.5020, 0.5350]` | `0.5358 [0.5250, 0.5555]` | `0.5900 [0.5365, 0.6193]` | `0.4560` | `0.4880` | `0.0320 [-0.0121, 0.0573]` | `0.0720` | `0.0400` |
| `fast_zeroshot_nli_para_sec_oof` | `0.6439 [0.5972, 0.6770]` | `0.6981 [0.6524, 0.7322]` | `0.7740 [0.6992, 0.8197]` | `0.1720` | `0.3920` | `0.2200 [0.1607, 0.2735]` | `0.2240` | `0.0040` |

## Slice 2: Length-Controlled Diagnostic `len_ge2_both` (`n_pairs = 203`, `n_items = 406`, `24` docs)

Excluding the `47` pairs where ablating the evidence sentence leaves a single-sentence paragraph (`para_context_empty = 1`) isolates genuine intra-paragraph NLI/FactCG sensitivity from paragraph-emptiness signal:

| Arm | Ablation ROC-AUC (95% CI) | Ablation PR-AUC (95% CI) | Within-Pair Acc (95% CI) | Intact Flag Rate | Ablated Flag Rate | Delta Flag Rate (95% CI) | Paired Flip | Reverse Flip |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| `factcg_sec_zeroshot` | `0.5025 [0.4858, 0.5216]` | `0.5121 [0.4932, 0.5380]` | `0.5222 [0.4844, 0.5665]` | `0.4581` | `0.4433` | `-0.0148 [-0.0423, 0.0204]` | `0.0591` | `0.0739` |
| `deberta_nli_sec_zeroshot` | `0.4791 [0.4442, 0.5087]` | `0.4915 [0.4548, 0.5311]` | `0.5222 [0.4668, 0.5743]` | `0.4532` | `0.4138` | `-0.0394 [-0.0861, 0.0111]` | `0.0296` | `0.0690` |
| `fast_zeroshot_nli_sec_oof` | `0.5139 [0.4990, 0.5324]` | `0.5315 [0.5245, 0.5546]` | `0.5862 [0.5325, 0.6270]` | `0.4335` | `0.4581` | `0.0246 [-0.0215, 0.0510]` | `0.0640` | `0.0394` |
| `fast_zeroshot_nli_para_sec_oof` | `0.5968 [0.5667, 0.6187]` | `0.6146 [0.5875, 0.6393]` | `0.7217 [0.6475, 0.7751]` | `0.1281` | `0.2512` | `0.1232 [0.0849, 0.1825]` | `0.1281` | `0.0049` |

**Diagnostic interpretation:** On `len_ge2_both`, `fast_zeroshot_nli_para_sec_oof` drops by `-0.0471` ROC-AUC (`0.6439 -> 0.5968`), `-0.0835` PR-AUC (`0.6981 -> 0.6146`), and `-0.0968` delta flag rate (`+0.2200 -> +0.1232`). Across the `5` converged OOF logistic folds (`max_grad_norm = 4.59e-14`), `para_context_empty` carries the largest mean standardized weight (`+1.0357`), followed by `sec_max_factcg_grounded_logit` (`+0.6080`) and `para_max_factcg_grounded_logit` (`-0.5470`). Thus a substantial share of the `all_eligible_250` lift comes from single-sentence emptiness (`para_context_empty`), while a real but modest intra-paragraph grounding signal (`0.5968` ROC-AUC, `0.7217` within-pair accuracy) remains when both sides have `>= 2` sentences — still well below the `0.65` bar and slow `MV-103`.

## Slice 3: `mv94_b2_74_slice` Parity Comparison vs Slow `MV-103` (`n_pairs = 74`, `n_items = 148`, `24` docs)

| Arm | Ablation ROC-AUC (95% CI) | Ablation PR-AUC (95% CI) | Within-Pair Acc (95% CI) | Intact Flag | Ablated Flag | Delta Flag (95% CI) | Paired Flip | Reverse Flip |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| `factcg_sec_zeroshot` | `0.5268 [0.4980, 0.5602]` | `0.5216 [0.4990, 0.5730]` | `0.5405 [0.4754, 0.6154]` | `0.4595` | `0.4730` | `0.0135 [-0.0429, 0.0714]` | `0.0541` | `0.0405` |
| `deberta_nli_sec_zeroshot` | `0.4835 [0.4304, 0.5385]` | `0.5010 [0.4497, 0.5659]` | `0.5676 [0.4733, 0.6700]` | `0.5405` | `0.5270` | `-0.0135 [-0.1112, 0.0833]` | `0.0541` | `0.0676` |
| `fast_zeroshot_nli_sec_oof` | `0.5003 [0.4627, 0.5446]` | `0.5449 [0.5050, 0.6232]` | `0.5338 [0.4464, 0.6203]` | `0.5541` | `0.5405` | `-0.0135 [-0.0781, 0.0435]` | `0.0270` | `0.0405` |
| `fast_zeroshot_nli_para_sec_oof` | `0.6262 [0.5806, 0.6844]` | `0.6831 [0.6452, 0.7311]` | `0.7568 [0.6356, 0.8519]` | `0.1486` | `0.3649` | `0.2162 [0.1447, 0.3030]` | `0.2162` | `0.0000` |
| `two_layer_nli_decoupled_qwen38_oof` | `0.7724 [0.7175, 0.8372]` | `0.7835 [0.7332, 0.8484]` | `0.8851 [0.8228, 0.9478]` | `0.3514` | `0.7162` | `0.3649 [0.2359, 0.5070]` | `0.3649` | `0.0000` |
| `two_layer_nli_decoupled_qwen2m_oof` | `0.7675 [0.7134, 0.8321]` | `0.7790 [0.7241, 0.8501]` | `0.9189 [0.8630, 0.9714]` | `0.3514` | `0.7162` | `0.3649 [0.2468, 0.5000]` | `0.3649` | `0.0000` |
| `mv103_decoupled_qwen38_27b` (baseline) | `0.7750 [0.7213, 0.8330]` | `0.7473 [0.6902, 0.8120]` | `0.8784 [0.8148, 0.9333]` | `0.3919` | `0.7027` | `0.3108 [0.1754, 0.4416]` | `0.3378` | `0.0270` |
| `mv103_decoupled_qwen4_35b` (baseline) | `0.7867 [0.7471, 0.8426]` | `0.7746 [0.7344, 0.8289]` | `0.9122 [0.8681, 0.9510]` | `0.5135` | `0.8108` | `0.2973 [0.2029, 0.3889]` | `0.3108` | `0.0135` |
| `mv103_decoupled_2m_qwen` (baseline) | `0.7853 [0.7402, 0.8408]` | `0.7884 [0.7440, 0.8428]` | `0.9257 [0.8824, 0.9667]` | `0.4189` | `0.7568` | `0.3378 [0.2375, 0.4400]` | `0.3378` | `0.0000` |

### Paired Bootstrap Differences vs `mv103_decoupled_qwen38_27b` on `mv94_b2_74_slice`

| Arm (`arm - mv103_decoupled_qwen38_27b`) | `delta_ablation_roc_auc` (95% CI) | `delta_ablation_pr_auc` (95% CI) | `delta_within_pair_acc` (95% CI) | `delta_b2_delta_flag_rate` (95% CI) |
| --- | --- | --- | --- | --- |
| `factcg_sec_zeroshot` | `-0.2482 [-0.3050, -0.1949]` | `-0.2257 [-0.2830, -0.1478]` | `-0.3378 [-0.4194, -0.2500]` | `-0.2973 [-0.4412, -0.1463]` |
| `deberta_nli_sec_zeroshot` | `-0.2915 [-0.3788, -0.2072]` | `-0.2463 [-0.3320, -0.1513]` | `-0.3108 [-0.4238, -0.1887]` | `-0.3243 [-0.4884, -0.1585]` |
| `fast_zeroshot_nli_sec_oof` | `-0.2747 [-0.3441, -0.2036]` | `-0.2024 [-0.2822, -0.1021]` | `-0.3446 [-0.4546, -0.2462]` | `-0.3243 [-0.4375, -0.1999]` |
| `fast_zeroshot_nli_para_sec_oof` | `-0.1488 [-0.2116, -0.0878]` | `-0.0642 [-0.1179, -0.0105]` | `-0.1216 [-0.2405, -0.0145]` | `-0.0946 [-0.2464, 0.0715]` |
| `two_layer_nli_decoupled_qwen38_oof` | `-0.0026 [-0.0375, 0.0302]` | `+0.0363 [-0.0095, 0.0905]` | `+0.0068 [-0.0368, 0.0506]` | `+0.0541 [-0.1013, 0.2029]` |
| `two_layer_nli_decoupled_qwen2m_oof` | `-0.0075 [-0.0530, 0.0370]` | `+0.0317 [-0.0237, 0.1012]` | `+0.0405 [-0.0167, 0.1072]` | `+0.0541 [-0.1096, 0.2223]` |

## Slice 4: `b1_unperturbed_374` Flag Volume (`n_candidates = 374`, `24` docs)

| Arm | `p >= 0.50` Flags | `p >= 0.50` Rate | `p >= 0.50` Flags/Doc Mean (95% CI) | `p >= 0.50` Med / Max | `p >= 0.70` Flags | `p >= 0.70` Rate | `p >= 0.70` Flags/Doc Mean (95% CI) | `p >= 0.70` Med / Max |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `factcg_sec_zeroshot` | `168 / 374` | `0.4492` | `7.0000 [2.7083, 12.6271]` | `1.5 / 62` | `0 / 374` | `0.0000` | `0.0000 [0.0000, 0.0000]` | `0.0 / 0` |
| `deberta_nli_sec_zeroshot` | `160 / 374` | `0.4278` | `6.6667 [3.6667, 10.0833]` | `3.0 / 29` | `0 / 374` | `0.0000` | `0.0000 [0.0000, 0.0000]` | `0.0 / 0` |
| `fast_zeroshot_nli_sec_oof` | `184 / 374` | `0.4920` | `7.6667 [3.5833, 12.6667]` | `2.0 / 49` | `0 / 374` | `0.0000` | `0.0000 [0.0000, 0.0000]` | `0.0 / 0` |
| `fast_zeroshot_nli_para_sec_oof` | `179 / 374` | `0.4786` | `7.4583 [3.2500, 12.5844]` | `2.0 / 52` | `104 / 374` | `0.2781` | `4.3333 [1.4167, 8.2094]` | `1.0 / 39` |
| `two_layer_nli_decoupled_qwen38_oof` | `286 / 374` | `0.7647` | `11.9167 [6.3333, 18.7083]` | `4.0 / 65` | `213 / 374` | `0.5695` | `8.8750 [4.3333, 14.7094]` | `4.0 / 60` |
| `two_layer_nli_decoupled_qwen2m_oof` | `291 / 374` | `0.7781` | `12.1250 [6.3750, 18.9583]` | `4.5 / 66` | `219 / 374` | `0.5856` | `9.1250 [4.4156, 15.0833]` | `4.0 / 60` |
| `mv103_decoupled_qwen38_27b` | `234 / 374` | `0.6257` | `9.7500 [5.6250, 14.7083]` | `4.0 / 42` | `233 / 374` | `0.6230` | `9.7083 [5.0833, 15.1677]` | `4.0 / 51` |
| `mv103_decoupled_qwen4_35b` | `327 / 374` | `0.8743` | `13.6250 [7.0406, 21.5844]` | `4.5 / 68` | `331 / 374` | `0.8850` | `13.7917 [6.6667, 22.2531]` | `4.5 / 69` |
| `mv103_decoupled_2m_qwen` | `288 / 374` | `0.7701` | `12.0000 [6.4156, 18.9167]` | `4.5 / 64` | `279 / 374` | `0.7460` | `11.6250 [5.9156, 18.6250]` | `4.5 / 63` |

Note: For the three section-only fast arms (`factcg_sec_zeroshot`, `deberta_nli_sec_zeroshot`, `fast_zeroshot_nli_sec_oof`), because ablation discrimination is near chance, the OOF Platt/logistic probabilities stay clustered near `0.50`, producing `0 / 374` flags at `p >= 0.70`.

## RTX 3090 Latency Benchmark (`latency_benchmark.json`)

Measured on `NVIDIA GeForce RTX 3090` (`bfloat16_autocast`, `5` warmup + `50` timed paragraphs with `torch.cuda.synchronize()`, scope `gpu_single_paragraph_section_context_batch_forward_pass_with_h2d_copy_after_pretokenization`):

| Model / Configuration | Median (ms) | p95 (ms) | Mean (ms) | `% <= 250 ms` | Peak VRAM (MiB) | `<= 250 ms` Interactive Budget? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `factcg` (`FactCG-DeBERTa-v3-Large`, single-model) | `137.46` | `277.35` | `154.42` | `88.0%` | `3573.73` | Yes (`137.46 <= 250.0`) |
| `deberta_nli` (`DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, single-model) | `170.51` | `322.87` | `168.54` | `84.0%` | `2181.12` | Yes (`170.51 <= 250.0`) |
| **Pre-registered verdict (`min(factcg, deberta_nli)`)** | **`137.46`** | — | — | — | — | **`under_250ms_per_paragraph`** |
| **Combined sequential multi-model (`factcg + deberta_nli`)** | **`307.98`** | — | **`322.95`** | — | — | **No (`307.98 > 250.0` sequential on 1 GPU)** |

## Scientific Takeaways

1. **Section-wide max-pooled zero-shot FactCG and DeBERTa-NLI do not rescue `G-07.3` evidence ablation:** All three section-only fast arms are near chance (`0.4853`–`0.5187` ROC-AUC on `all_eligible_250`; `0.4835`–`0.5268` on `mv94_b2_74_slice`). Removing the target paragraph's evidence sentence leaves the rest of the section intact, and max-pooling pairwise `(e, c*)` across all other section sentences washes out target-paragraph evidence removal.
2. **Intra-paragraph features carry modest real signal (`0.5968` ROC-AUC on `len_ge2_both`), but fall short of both the `0.65` bar and slow `MV-103` (`0.7750`):** `fast_zeroshot_nli_para_sec_oof` reaches `0.6439` on `all_eligible_250` (`0.6262` on `mv94_b2_74_slice`), and drops to `0.5968` on `len_ge2_both` once the `47` single-sentence-after-ablation pairs (`para_context_empty = 1`) are excluded.
3. **Zero-shot section-level NLI/FactCG adds no significant lift to slow `MV-103` in two-layer fusion:** Both `two_layer_nli_decoupled_qwen38_oof` (`0.7724`, `delta = -0.0026 [-0.0375, 0.0302]`) and `two_layer_nli_decoupled_qwen2m_oof` (`0.7675`, `delta = -0.0075 [-0.0530, 0.0370]`) stay statistically indistinguishable from `mv103_decoupled_qwen38_27b` (`0.7750`).
4. **Latency is viable for a single DeBERTa-v3-large cross-encoder (`137.46 ms` / `170.51 ms` median), but not for sequential dual-model execution (`307.98 ms` median):** Even though the single-model latency bar passes (`under_250ms_per_paragraph`), multi-model arms require `307.98 ms` sequential median latency on one RTX 3090 (before tokenization overhead).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Premise `verify-freeze` | `3f190e2cb5` | `cpu:2` | 2 | 0 | `ok = true`, `freeze.json` + `22` upstream raw-byte SHA-256 hashes verified |
| Step 2 `score` + latency benchmark | `dc03316570` | `gpu.3090:1`, `cpu:4` | 4 | 0 | `874` items (`35,385` sentence pairs), `539.02 s`, `5.0 / 24 GB` VRAM, `$0.00` USD |
| Step 2 `evaluate` | `6fa0c8e6cb` | `cpu:4` | 4 | 0 | `ok = true`, `58` parity checks (`max_abs_diff = 0.0`), 4-axis verdicts emitted |

## Private Step 2 Artifact SHA-256 Digests (`/work/embed-write/output/moves/mv116-r313/`)

- `freeze.json`: `2185f1b627c2dae0c2e355d7c16f75c4c022cb9df00ffc72edd3069d87c8cd77`
- `zeroshot_ablation_scores.npz`: `b66e27413c55b79a2b5c8d3c47b40841be3c67b6d129aed9fd12afca444cd0de`
- `score_summary.json`: `fb1f907e47b7f044ad2ff79f46c1cbd8e57247cb9b2f40d89ef31c99d7e8fd60`
- `latency_benchmark.json`: `f3982ae8a690218bff1fe1f0630e4ffeeaf562936d1bc3c9a1181bf9f2b8d617`
- `results.json`: `305cd914cac6f1b816285fb9c291fa68db45e8d1d404686ff443ca431946abd5`
