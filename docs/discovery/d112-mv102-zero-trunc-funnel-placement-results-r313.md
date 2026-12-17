# MV-108 · D-112 Two-Layer Zero-Truncation `MV-102` Placement Funnel (`r85`/`r80`/`r75`) -> Strong Local LLM Verifier: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 216, D-115) executed on the exact D-034-frozen Step-1 code and preregistration (`PR #1600`, base `40d45f009da8a4adc36a1823d813f4ebed35ea74`) over the `MV-91`/`MV-94`/`MV-96`/`MV-97`/`MV-99`/`MV-100`/`MV-102`/`MV-103` exact `5,208`-item placement denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery docs / `5` verbatim folds). Total cloud spend is **`$0.00` USD** (100% local RTX 3090 inference via `gq`), **zero expert or operator judgment** was used, locked private `test_half` remains completely untouched, this is **NOT** a `G-05` pass and **NOT** MV-46's final operator-edited scheme, and it **decides nothing for MV-33, MV-43, MV-44, or MV-46**.

- **Row & lane:** MV-108 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A526` (2026-12-17).
- **Frozen Step-1 inputs (strictly unmodified):**
  - `experiments/d112_mv102_zero_trunc_funnel_placement.py` (`sha256: 0c995772f8cfc98e413075b6e210136ac85f5deceda337a93804db39ffb47bcf`)
  - `experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json` (`sha256: d568d8e1eccb0dd632c3cb4b15b450af7828c2093ff8f1cea3f0430d7efc396a`)
  - `/work/embed-write/output/moves/mv108-r313/freeze.json` (`sha256: 45ab82618024723f3cf7a15b8b5c6ef33a8d5e2a78e26b6d55a1ed8a8e796655`)
- **Parity check vs `MV-91`..`MV-103`:** `ok = true`, `checked_fields = 96`, `max_abs_diff = 0.0`, `atol = 1e-12`.
- **Bootstrap & seeds:** `2000` whole-document cluster bootstrap draws across `24` docs (`BOOT_SEED = 108100`, `part_a_perturb = 91001`, `part_a_insert = 93001`).

## Pre-Registered Verdicts (3 Axes, Verbatim)

| Verdict Axis | Pre-Registered Outcome |
| --- | --- |
| `mv108_placement_g05_verdict` | `no_gain_over_mv103` |
| `mv108_longctx_funnel_gain_verdict` | `longctx_funnel_neutral_or_mixed` |
| `mv108_two_layer_vs_funnel_only_verdict` | `two_layer_beats_funnel_only` |

**Executive takeaway:** Replacing Stage 1 `MV-99` (`max_length = 2048`) with `MV-102`'s zero-truncation long-context hybrid (`hybrid_mv102_mv97_bge_oof`) did **not** close `MV-103`'s `0.33 FF/doc` gap to the `G-05` placement bar (`P@R50 >= 0.70`, `R@R50 >= 0.50`, `FF/doc@R50 <= 1.0`). The strongest MV-108 arm (`two_layer_mv102_qwen2m_oof`) achieved `PR-AUC = 0.6576` (`0.6576 [0.5955, 0.7287]`), `P@R50 = 0.7898`, `R@R50 = 0.5041`, `FF/doc@R50 = 1.3750`, and `R@1FF = 0.4756`, essentially matching `two_layer_mv99_qwen2m_oof` (`PR-AUC = 0.6620`, `FF/doc@R50 = 1.3333`; paired `delta_pr_auc = -0.0044 [-0.0298, +0.0229]`, `delta_recall_at_1ff = +0.0122 [-0.0263, +0.0700]`). Two-layer OOF logistic fusion still significantly outperformed the funnel-only 2-model verifier (`delta_pr_auc = +0.0157 [+0.0049, +0.0328]`).

## Stage-1 Funnel & 3-Source Reuse Telemetry

| Metric | Value |
| --- | ---: |
| Exact placement denominator (`n_total`) | 5208 |
| Planted positives (`n_pos`) / unperturbed negatives (`n_neg`) | 246 / 4962 |
| Stage-1 funnel recall target used | 0.85 (`r85`) |
| Fallback triggered / tier | `false` / `0` |
| Stage-1 funnel candidates (`n_funnel_candidates`) | 989 (207 pos, 782 neg) |
| Stage-1 funnel `>2048`-token candidates | 112 |
| Overlap with `MV-94` / `MV-100` / `MV-103` funnels | 595 / 773 / 790 |
| Reused from `MV-96` | 595 |
| Reused from `MV-100` only | 259 |
| Reused from `MV-103` only | 82 |
| Total verified 3-source reused (`n_reusable_total`) | 936 (770 multi-source verified) |
| Unseen `MV-102` delta candidates queried per arm (`n_delta_new_candidates`) | 53 (5 `>2048`-token) |

## Stage-2 Local LLM Verifier Telemetry (`$0.00` USD)

| Arm | Model (`$GQ_MODEL`) | `max_tokens` | Lease ID | `smoke_ok` | `requests_sent` | `items_ok` | `items_failed` | `http_errors` | `schema_fallbacks` | `parse_repairs` | `truncated_max_tokens` |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4_35b` | `qwen4-35b-a3b-iq4` | 16384 | `f1efa1c2d1` | `true` | 55 | 53 | 0 | 0 | 0 | 0 | 0 |
| `qwen38_27b` | `qwen3.8-27b-hq` | 8192 | `9653468766` | `true` | 55 | 53 | 0 | 0 | 0 | 0 | 0 |

## Primary Arms & Baselines (Exact `5,208`-Item Denominator, 95% Whole-Doc Cluster Bootstrap CIs)

| Arm | Role | PR-AUC (95% CI) | ROC-AUC (95% CI) | P@R50 (95% CI) | R@R50 (95% CI) | FF/doc@R50 (95% CI) | P@1FF (95% CI) | R@1FF (95% CI) | TP/FP @R50 | TP/FP @1FF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fast_bge_centred_loo` | Baseline | 0.1691 [0.1170, 0.2220] | 0.7792 [0.7296, 0.8250] | 0.1415 [0.0857, 0.1824] | 0.4837 [0.3586, 0.6092] | 30.0833 [19.2073, 42.9177] | 0.4186 [0.2647, 0.5556] | 0.0732 [0.0400, 0.1193] | 119/722 | 18/25 |
| `mv102_longctx_large_ens3` | Baseline | 0.4300 [0.3877, 0.4802] | 0.8971 [0.8713, 0.9220] | 0.4039 [0.3608, 0.4937] | 0.5041 [0.3962, 0.5944] | 7.6250 [2.4156, 14.5417] | 0.6438 [0.5676, 0.7778] | 0.1911 [0.1223, 0.2500] | 124/183 | 47/26 |
| `hybrid_mv102_mv97_bge_oof` | Baseline (Stage 1) | 0.5240 [0.4576, 0.5937] | 0.9232 [0.8997, 0.9451] | 0.4979 [0.4112, 0.6062] | 0.4919 [0.4192, 0.5630] | 5.0833 [1.8333, 9.4583] | 0.7033 [0.6081, 0.8462] | 0.2602 [0.1977, 0.3054] | 121/122 | 64/27 |
| `mv103_mv99_funnel_2m_qwen` | Baseline (MV-103) | 0.6466 [0.5842, 0.7202] | 0.9331 [0.9137, 0.9517] | 0.7949 [0.7465, 0.8571] | 0.5041 [0.4335, 0.5815] | 1.3333 [0.5000, 2.3760] | 0.8099 [0.7525, 0.8824] | 0.4675 [0.3846, 0.5590] | 124/32 | 115/27 |
| `two_layer_mv99_qwen2m_oof` | Baseline (MV-103) | 0.6620 [0.6038, 0.7312] | 0.9311 [0.9113, 0.9497] | 0.7908 [0.7436, 0.8467] | 0.4919 [0.4191, 0.5667] | 1.3333 [0.5406, 2.3344] | 0.8143 [0.7634, 0.8989] | 0.4634 [0.3860, 0.5367] | 121/32 | 114/26 |
| `mv108_mv102_funnel_qwen4` | MV-108 Primary | 0.6229 [0.5491, 0.6878] | 0.9313 [0.9103, 0.9506] | 0.7069 [0.6529, 0.7637] | 0.5000 [0.4239, 0.5812] | 2.1250 [0.9583, 3.6250] | 0.8092 [0.7477, 0.8740] | 0.4309 [0.3441, 0.5229] | 123/51 | 106/25 |
| `mv108_mv102_funnel_qwen38` | MV-108 Primary | 0.6138 [0.5526, 0.6971] | 0.9316 [0.9093, 0.9530] | 0.6739 [0.5897, 0.7785] | 0.5041 [0.4380, 0.5981] | 2.5000 [0.9583, 4.4583] | 0.7787 [0.6912, 0.8952] | 0.3862 [0.3306, 0.4493] | 124/60 | 95/27 |
| `mv108_mv102_funnel_2m_qwen` | MV-108 Primary | 0.6419 [0.5773, 0.7143] | 0.9333 [0.9123, 0.9531] | 0.7702 [0.7107, 0.8454] | 0.5041 [0.4375, 0.5944] | 1.5417 [0.5833, 2.7927] | 0.8088 [0.7460, 0.8807] | 0.4472 [0.3705, 0.5362] | 124/37 | 110/26 |
| `two_layer_mv102_qwen4_oof` | MV-108 Primary | 0.6421 [0.5750, 0.7060] | 0.9310 [0.9094, 0.9512] | 0.7669 [0.7251, 0.8500] | 0.5081 [0.4450, 0.5763] | 1.5833 [0.4583, 3.0417] | 0.8261 [0.7772, 0.8954] | 0.4634 [0.3944, 0.5312] | 125/38 | 114/24 |
| `two_layer_mv102_qwen38_oof` | MV-108 Primary | 0.6168 [0.5555, 0.7055] | 0.9311 [0.9086, 0.9527] | 0.6879 [0.6042, 0.8150] | 0.4837 [0.4338, 0.5500] | 2.2500 [0.7083, 4.2917] | 0.7917 [0.7272, 0.9082] | 0.3862 [0.3190, 0.4419] | 119/54 | 95/25 |
| `two_layer_mv102_qwen2m_oof` | MV-108 Primary | 0.6576 [0.5955, 0.7287] | 0.9321 [0.9097, 0.9534] | 0.7898 [0.7368, 0.8812] | 0.5041 [0.4504, 0.5708] | 1.3750 [0.4167, 2.6250] | 0.8182 [0.7528, 0.9221] | 0.4756 [0.4214, 0.5381] | 124/33 | 117/26 |

## Paired Arm Deltas (95% Whole-Doc Cluster Bootstrap CIs)

### MV-108 Primary Arms vs `hybrid_mv102_mv97_bge_oof` (Stage-1 Fast Hybrid)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | --- | --- |
| `mv108_mv102_funnel_qwen4_minus_hybrid_mv102_mv97_bge_oof` | +0.0989 [+0.0663, +0.1409] | +0.1707 [+0.0785, +0.2767] |
| `mv108_mv102_funnel_qwen38_minus_hybrid_mv102_mv97_bge_oof` | +0.0898 [+0.0567, +0.1444] | +0.1260 [+0.0808, +0.2059] |
| `mv108_mv102_funnel_2m_qwen_minus_hybrid_mv102_mv97_bge_oof` | +0.1179 [+0.0850, +0.1657] | +0.1870 [+0.1083, +0.2981] |
| `two_layer_mv102_qwen4_oof_minus_hybrid_mv102_mv97_bge_oof` | +0.1181 [+0.0924, +0.1617] | +0.2033 [+0.1296, +0.2800] |
| `two_layer_mv102_qwen38_oof_minus_hybrid_mv102_mv97_bge_oof` | +0.0928 [+0.0614, +0.1425] | +0.1260 [+0.0909, +0.1720] |
| `two_layer_mv102_qwen2m_oof_minus_hybrid_mv102_mv97_bge_oof` | +0.1337 [+0.1022, +0.1803] | +0.2154 [+0.1512, +0.2941] |

### MV-108 Primary Arms vs `mv103_mv99_funnel_2m_qwen` (MV-103 Funnel-Only)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | --- | --- |
| `mv108_mv102_funnel_qwen4_minus_mv103_mv99_funnel_2m_qwen` | -0.0237 [-0.0713, +0.0058] | -0.0366 [-0.0734, +0.0153] |
| `mv108_mv102_funnel_qwen38_minus_mv103_mv99_funnel_2m_qwen` | -0.0328 [-0.0639, +0.0048] | -0.0813 [-0.1694, +0.0041] |
| `mv108_mv102_funnel_2m_qwen_minus_mv103_mv99_funnel_2m_qwen` | -0.0047 [-0.0308, +0.0185] | -0.0203 [-0.0430, +0.0157] |
| `two_layer_mv102_qwen4_oof_minus_mv103_mv99_funnel_2m_qwen` | -0.0045 [-0.0500, +0.0294] | -0.0041 [-0.0576, +0.0502] |
| `two_layer_mv102_qwen38_oof_minus_mv103_mv99_funnel_2m_qwen` | -0.0298 [-0.0662, +0.0132] | -0.0813 [-0.1819, +0.0042] |
| `two_layer_mv102_qwen2m_oof_minus_mv103_mv99_funnel_2m_qwen` | +0.0110 [-0.0225, +0.0426] | +0.0081 [-0.0435, +0.0659] |

### MV-108 Primary Arms vs `two_layer_mv99_qwen2m_oof` (MV-103 Two-Layer)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | --- | --- |
| `mv108_mv102_funnel_qwen4_minus_two_layer_mv99_qwen2m_oof` | -0.0391 [-0.0811, -0.0109] | -0.0325 [-0.0731, +0.0221] |
| `mv108_mv102_funnel_qwen38_minus_two_layer_mv99_qwen2m_oof` | -0.0482 [-0.0740, -0.0132] | -0.0772 [-0.1491, +0.0000] |
| `mv108_mv102_funnel_2m_qwen_minus_two_layer_mv99_qwen2m_oof` | -0.0201 [-0.0446, +0.0030] | -0.0163 [-0.0476, +0.0412] |
| `two_layer_mv102_qwen4_oof_minus_two_layer_mv99_qwen2m_oof` | -0.0199 [-0.0586, +0.0086] | +0.0000 [-0.0486, +0.0605] |
| `two_layer_mv102_qwen38_oof_minus_two_layer_mv99_qwen2m_oof` | -0.0452 [-0.0769, -0.0045] | -0.0772 [-0.1643, +0.0000] |
| `two_layer_mv102_qwen2m_oof_minus_two_layer_mv99_qwen2m_oof` | -0.0044 [-0.0298, +0.0229] | +0.0122 [-0.0263, +0.0700] |

### MV-108 Two-Layer vs MV-108 Funnel-Only

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | --- | --- |
| `two_layer_mv102_qwen4_oof_minus_mv108_mv102_funnel_qwen4` | +0.0192 [+0.0078, +0.0377] | +0.0325 [-0.0110, +0.0758] |
| `two_layer_mv102_qwen38_oof_minus_mv108_mv102_funnel_qwen38` | +0.0030 [-0.0109, +0.0132] | +0.0000 [-0.0490, +0.0295] |
| `two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen` | +0.0157 [+0.0049, +0.0328] | +0.0285 [-0.0119, +0.0652] |

## Stratified `>2048`-Token vs `<=2048`-Token Diagnostics (`MV-102` Exact Mask)

### `>2048`-Token Sections (`exceeded_2048`) — 1524 items (22 pos, 1502 neg across 11 docs; MV-103 funnel: 113 items / 12 pos; MV-108 funnel: 112 items / 13 pos)

| Arm | PR-AUC (95% CI) | ROC-AUC (95% CI) | `delta_pr_auc` vs `two_layer_mv99_qwen2m_oof` (95% CI) |
| --- | --- | --- | --- |
| `hybrid_mv102_mv97_bge_oof` | 0.3661 [0.1443, 0.6550] | 0.9411 [0.8865, 0.9778] | — |
| `mv103_mv99_funnel_2m_qwen` | 0.4340 [0.2551, 0.6406] | 0.9119 [0.8589, 0.9531] | — |
| `two_layer_mv99_qwen2m_oof` | 0.4546 [0.2637, 0.6498] | 0.9041 [0.8515, 0.9493] | — |
| `mv108_mv102_funnel_qwen4` | 0.4316 [0.2230, 0.6557] | 0.9440 [0.8921, 0.9800] | -0.0230 [-0.2144, +0.1272] |
| `mv108_mv102_funnel_qwen38` | 0.4783 [0.2332, 0.7246] | 0.9439 [0.8892, 0.9818] | +0.0237 [-0.1426, +0.2020] |
| `mv108_mv102_funnel_2m_qwen` | 0.4988 [0.2867, 0.7225] | 0.9454 [0.8926, 0.9823] | +0.0441 [-0.0827, +0.1800] |
| `two_layer_mv102_qwen4_oof` | 0.4629 [0.2280, 0.6896] | 0.9407 [0.8843, 0.9797] | +0.0083 [-0.2141, +0.1717] |
| `two_layer_mv102_qwen38_oof` | 0.4961 [0.2328, 0.7425] | 0.9420 [0.8843, 0.9817] | +0.0414 [-0.1455, +0.2167] |
| `two_layer_mv102_qwen2m_oof` | 0.5055 [0.2767, 0.7320] | 0.9409 [0.8818, 0.9814] | +0.0508 [-0.1063, +0.2051] |

### `<=2048`-Token Sections (`within_2048`) — 3684 items (224 pos, 3460 neg across 19 docs; MV-103 funnel: 921 items / 197 pos; MV-108 funnel: 877 items / 194 pos)

| Arm | PR-AUC (95% CI) | ROC-AUC (95% CI) | `delta_pr_auc` vs `two_layer_mv99_qwen2m_oof` (95% CI) |
| --- | --- | --- | --- |
| `hybrid_mv102_mv97_bge_oof` | 0.5412 [0.4732, 0.6247] | 0.9125 [0.8861, 0.9343] | — |
| `mv103_mv99_funnel_2m_qwen` | 0.6670 [0.5999, 0.7578] | 0.9296 [0.9073, 0.9529] | — |
| `two_layer_mv99_qwen2m_oof` | 0.6835 [0.6168, 0.7689] | 0.9286 [0.9053, 0.9516] | — |
| `mv108_mv102_funnel_qwen4` | 0.6449 [0.5624, 0.7253] | 0.9230 [0.9001, 0.9427] | -0.0386 [-0.0840, -0.0099] |
| `mv108_mv102_funnel_qwen38` | 0.6291 [0.5599, 0.7252] | 0.9232 [0.8993, 0.9445] | -0.0545 [-0.0780, -0.0255] |
| `mv108_mv102_funnel_2m_qwen` | 0.6583 [0.5900, 0.7404] | 0.9252 [0.9029, 0.9446] | -0.0253 [-0.0530, -0.0065] |
| `two_layer_mv102_qwen4_oof` | 0.6605 [0.5833, 0.7381] | 0.9230 [0.8993, 0.9429] | -0.0230 [-0.0622, +0.0025] |
| `two_layer_mv102_qwen38_oof` | 0.6310 [0.5632, 0.7293] | 0.9226 [0.8985, 0.9438] | -0.0526 [-0.0877, -0.0166] |
| `two_layer_mv102_qwen2m_oof` | 0.6733 [0.6036, 0.7515] | 0.9243 [0.9010, 0.9449] | -0.0102 [-0.0385, +0.0094] |

## Binary Misplaced Operating Points & Target Paragraph Hit Rate

| Verifier Funnel | Total Flagged | TP | FP | Precision (95% CI) | Recall (95% CI) | FF/doc (95% CI) | Target Para Hit (Detected Pos) | Target Para Hit (All Funnel Pos) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `mv103_qwen4_35b` | 171 | 125 | 46 | 0.7310 [0.6786, 0.7847] | 0.5081 [0.4304, 0.5833] | 1.9167 [0.8333, 3.2500] | 98/125 (0.7840) | 98/209 (0.4689) |
| `mv103_qwen38_27b` | 206 | 138 | 68 | 0.6699 [0.6000, 0.7556] | 0.5610 [0.4973, 0.6529] | 2.8333 [1.1667, 4.8750] | 112/138 (0.8116) | 112/209 (0.5359) |
| `mv108_qwen4_35b` | 174 | 121 | 53 | 0.6954 [0.6359, 0.7551] | 0.4919 [0.4163, 0.5708] | 2.2083 [0.9990, 3.6250] | 97/121 (0.8017) | 97/207 (0.4686) |
| `mv108_qwen38_27b` | 206 | 133 | 73 | 0.6456 [0.5685, 0.7429] | 0.5407 [0.4743, 0.6364] | 3.0417 [1.2500, 5.2083] | 109/133 (0.8195) | 109/207 (0.5266) |

## Compute Leases & D-089 Unload Outcomes (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Premise `verify-freeze` | `60fa78eea3` | `cpu:2` | 2 | 0 | `ok = true`, `freeze.json` + `record` + `37` upstream raw-byte SHA-256s verified |
| Stage 1 `build-funnel` | `4c3399c259` | `cpu:2` | 2 | 0 | `989` candidates (`936` reused, `53` unseen delta, `r85`, `fallback_triggered = false`) |
| Stage 2 `verify qwen4_35b` | `f1efa1c2d1` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `smoke_ok = true`, `55` requests, `53/53` OK, `0` failed, `0` truncated (`$0.00` USD) |
| Stage 2 `qwen4_35b` D-089 unload | `7b397132d8` | `llm=qwen4-35b-a3b-iq4` | — | 0 | `OK` — unloaded cleanly from llama-swap |
| Stage 2 `verify qwen38_27b` | `9653468766` | `llm=qwen3.8-27b-hq` | 2 | 0 | `smoke_ok = true`, `55` requests, `53/53` OK, `0` failed, `0` truncated (`$0.00` USD) |
| Stage 2 `qwen38_27b` D-089 unload | `33d0fdb67d` | `llm=qwen3.8-27b-hq` | — | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (preserved for queued cross-project lease `535da391a9`) |
| Stage 3 `evaluate` | `a488a7ee5b` | `cpu:2` | 2 | 0 | `parity_check.ok = true` (`96` fields, `max_abs_diff = 0.0`), 3-axis verdicts emitted |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private Step-2 outputs (`/work/embed-write/output/moves/mv108-r313/`):**
  - `freeze.json`: `45ab82618024723f3cf7a15b8b5c6ef33a8d5e2a78e26b6d55a1ed8a8e796655`
  - `funnel_manifest.json`: `18b09bb5f896af2927efa6b924b9b4ae1c7cc50fbb4d3e9b83c4b89bf8b023c1`
  - `part_a_qwen4_35b.jsonl`: `5d892d791ff6ad7c4fece2210aaa7ba1eca6bd3c2d3b91f89d565a904d51ea07`
  - `verify_summary_qwen4_35b.json`: `14f80f6ab19df57e6285683e27b9b7369ee97b739199bb79429bc4ffd10304c8`
  - `part_a_qwen38_27b.jsonl`: `bf3c6010dd288e4e7a418a5519f7801beb682a8ec8f9968fec2f74c9df6559a3`
  - `verify_summary_qwen38_27b.json`: `8f35d325a4540aa303e7ebce8fa586451b29144921a852e2c6283235c7ee5cd6`
  - `results.json`: `c20f34b6e3227c04bada7887718c6c63555cc2489c5d21bd36e6c8fe1a82e3be`
