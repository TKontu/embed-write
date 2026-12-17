# MV-101 · D-112 Move-Initialized `ModernBERT-large` (`MV-84` `395M`, `max_length = 4096`, Unweighted BCE + Per-Role OOF Calibration) Section-Level Missing-Move Detector: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised move-initialized section-level missing-move detector discovery (Round 201, D-112, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-mv84-init-missing-move-detector-r313.md`, `PR #1582`, merge `2bc411315896ede6b1d2146ab1b10de89e005bed`) over `MV-91`/`MV-93`/`MV-98`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim folds, plus `len_gated_ge8` `206`-section / `1,648`-pair subset: `883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All training, inference, latency benchmarking, and evaluation ran 100% locally and offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, **`$0.00` USD** cloud spend, `0` LLM requests, invariant I9) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, or freeze files.

- **Row & lane:** MV-101 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A507` (2026-12-17).
- **Base commit:** `2bc411315896ede6b1d2146ab1b10de89e005bed` (Step 1 D-034 freeze merged via `PR #1582`).
- **Frozen module & preregistration (unmodified):**
  - `experiments/d112_mv84_init_missing_move_detector.py` (`sha256: 8c6bff62fb31fc331950065e1b0e01f61189edc0a16833d3027327529cae0b77`)
  - `experiments/preregistration/d112_mv84_init_missing_move_detector.json` (`sha256: 6169387beb7e8b44bfad74d1697f9617d74a8a1854cd2d9648b7c12b93b4e23c`)
  - `/work/embed-write/output/moves/mv101-r313/freeze.json` (`sha256: 042768ad02ca2f1ac59f387db61ecb43b5c81e33c959c4590d2a9623097a404a`)
- **Model, initialization, hardware & spend:** Local `ModernBERT-large` (`395M`, `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `max_length = 4096`, unweighted BCE `pos_weight = 1.0`) encoder initialized per fold `k` from doc-matched `mv84-r313/fold-{k}/shared-s84001.safetensors` (`20` `heads.*` keys ignored, `strict=True` encoder load), `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=1`, `bfloat16_autocast`), `5` doc-held-out folds × `4` epochs (`K = 1` seed/fold), **`$0.00` USD** cloud spend, `0` LLM requests.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `mv84_init = 84001`, `train_fold = 101000..101004`, `boot = 101100`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv84_init_missing_g05_verdict` | **`beats_mv98_hybrid_below_g05_bar`** | None of the `4` MV-101 arms clears the `G-05` operational bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`) on `full_denominator` (lowest `unperturbed_ff_per_doc_at_r50` is `3.8750` for `hybrid_mv84_large_mv98_cooc_oof`; `len_gated_ge8` G-05 diagnostics also `any_mv101_arm_clears_g05_bar = false`, lowest `2.4583`). However, BOTH `hybrid_mv84_large_cooc_oof` and `hybrid_mv84_large_mv98_cooc_oof` achieve `delta_recall_at_1ff.ci_lo > 0.0` vs BOTH `mv98_hybrid_trained_cooc_oof` (`+0.0357` `[+0.0150, +0.0481]` and `+0.0330` `[+0.0174, +0.0413]`) AND `hybrid_oof` (`+0.0375` `[+0.0189, +0.0481]` and `+0.0348` `[+0.0159, +0.0491]`), and also clear `delta_pr_auc.ci_lo > 0.0` vs `hybrid_oof` (`+0.0061` `[+0.0009, +0.0145]` and `+0.0061` `[+0.0003, +0.0149]`) on `full_denominator`. |
| `mv84_init_missing_standalone_verdict` | **`mv84_large_beats_mv98_base_only`** | Both standalone arms decisively beat `mv98_trained_modernbert_base` on `full_denominator` (`mv84_init_missing_large`: `delta_pr_auc = +0.0779` `[+0.0401, +0.1076]`, `delta_recall_at_1ff = +0.1178` `[+0.0646, +0.1623]`; `mv84_init_missing_large_cal_oof`: `delta_pr_auc = +0.0765` `[+0.0166, +0.1291]`, `delta_recall_at_1ff = +0.1624` `[+0.0464, +0.2411]`), closing most of the standalone gap to `hybrid_oof` (`0.8001` and `0.7987` vs `0.8127`), but neither exceeds `hybrid_oof` with `delta_pr_auc.ci_lo > 0.0` (`-0.0126` `[-0.0341, +0.0221]` and `-0.0139` `[-0.0264, +0.0063]`). |
| `trained_latency_viability_verdict` | **`under_100ms_per_section`** | Live fold-0 CUDA pure-inference benchmark (`LY-01`, `NVIDIA GeForce RTX 3090`, `batch_size = 1`, `max_length = 4096`, `bfloat16_autocast`, `gradient_checkpointing_disabled = true`, `pure_inference_vram_reset = true`) achieved finite `median_ms_per_section = 23.6650 ms <= 100.0 ms` (`100%` / `293` of `293` sections under `100 ms`, `p95 = 36.8778 ms`, `mean = 26.2397 ms`, `peak_vram_mb = 2,303.24 MB`). |

---

## Parity Verification & Denominators

- **Upstream parity check (`length_base_rate`, `mv84_move_cooc`, `bge_topic`, `hybrid_oof`, `mv98_trained_modernbert_base`, `mv98_hybrid_trained_cooc_oof` vs pinned `mv91-r313/results.json`, `mv93-r313/results.json`, and `mv98-r313/results.json` across both `full_denominator` and `len_gated_ge8`):** `ok = true`, `184` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Primary denominator (`full_denominator`):** `293` eligible sections / `2,344` `(section, absent_role)` pairs (`1,121` deleted positives + `1,223` naturally absent negatives across `24` docs / `5` verbatim folds).
- **Length-gated subset (`len_gated_ge8`):** `206` sections (`>= 8` sentences) / `1,648` pairs (`883` deleted positives + `765` naturally absent negatives across `24` docs / `5` verbatim folds).
- **`len_gated_ge8` G-05 diagnostics:** `any_mv101_arm_clears_g05_bar = false`, `cleared_arms = []` (`mv84_init_missing_large = false`, `mv84_init_missing_large_cal_oof = false`, `hybrid_mv84_large_cooc_oof = false`, `hybrid_mv84_large_mv98_cooc_oof = false`).

---

## Primary Ranking & Operating-Point Metrics (`full_denominator`: 293 Sections / 2,344 Pairs, 24 Docs, 2,000 Bootstrap Draws)

All `full_denominator` metrics across all `10` arms had `valid_draws = 2,000 / 2,000`.

### Baselines (`MV-91`, `MV-93`, `MV-98`)

| Metric | `length_base_rate` | `mv84_move_cooc` | `bge_topic` | `hybrid_oof` | `mv98_trained_modernbert_base` | `mv98_hybrid_trained_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8270` (`[0.8100, 0.8515]`) | `0.8287` (`[0.8080, 0.8467]`) | `0.8328` (`[0.8128, 0.8589]`) | `0.8356` (`[0.8099, 0.8538]`) | `0.7537` (`[0.6937, 0.8387]`) | `0.8552` (`[0.8240, 0.8782]`) |
| `recall_at_r50` | `0.5031` (`[0.4587, 0.5605]`) | `0.5004` (`[0.4625, 0.5797]`) | `0.5022` (`[0.4572, 0.5571]`) | `0.4942` (`[0.4605, 0.5652]`) | `0.5022` (`[0.4434, 0.5991]`) | `0.4951` (`[0.4559, 0.5727]`) |
| `unperturbed_ff_per_doc_at_r50` | `4.9167` (`[2.2083, 8.0844]`) | `4.8333` (`[2.6250, 7.4167]`) | `4.7083` (`[2.1240, 7.7500]`) | `4.5417` (`[2.5406, 6.9167]`) | `7.6667` (`[2.9583, 13.4177]`) | `3.9167` (`[2.1667, 6.0000]`) |
| `recall_at_1ff` | `0.1249` (`[0.0587, 0.2005]`) | `0.2596` (`[0.2283, 0.3229]`) | `0.1534` (`[0.0939, 0.2151]`) | `0.2703` (`[0.2389, 0.3280]`) | `0.1106` (`[0.0610, 0.1970]`) | `0.2721` (`[0.2453, 0.3299]`) |
| `precision_at_1ff` | `0.8589` (`[0.7656, 0.9219]`) | `0.9238` (`[0.8837, 0.9516]`) | `0.8912` (`[0.8235, 0.9506]`) | `0.9294` (`[0.8967, 0.9494]`) | `0.8158` (`[0.7325, 0.9216]`) | `0.9271` (`[0.8880, 0.9496]`) |
| `realized_ff_per_doc_at_1ff` | `0.9583` (`[0.3333, 1.7917]`) | `1.0000` (`[0.5833, 1.5000]`) | `0.8750` (`[0.2917, 1.7083]`) | `0.9583` (`[0.5417, 1.4583]`) | `1.1667` (`[0.3333, 2.3333]`) | `1.0000` (`[0.5833, 1.4583]`) |
| `pr_auc` | `0.7586` (`[0.7194, 0.8053]`) | `0.8068` (`[0.7806, 0.8381]`) | `0.7754` (`[0.7419, 0.8171]`) | `0.8127` (`[0.7859, 0.8425]`) | `0.7222` (`[0.6601, 0.8094]`) | `0.8171` (`[0.7876, 0.8509]`) |
| `roc_auc` | `0.7789` (`[0.7531, 0.8080]`) | `0.8129` (`[0.7868, 0.8355]`) | `0.7877` (`[0.7621, 0.8153]`) | `0.8152` (`[0.7888, 0.8356]`) | `0.7589` (`[0.7312, 0.7991]`) | `0.8166` (`[0.7925, 0.8385]`) |
| `tp_at_r50` / `fp_at_r50` | `564` / `118` | `561` / `116` | `563` / `113` | `554` / `109` | `563` / `184` | `555` / `94` |
| `tp_at_1ff` / `fp_at_1ff` | `140` / `23` | `291` / `24` | `172` / `21` | `303` / `23` | `124` / `28` | `305` / `24` |

### `MV-101` Move-Initialized `ModernBERT-large` (`395M`, `max_length = 4096`) & OOF Hybrids

| Metric | `mv84_init_missing_large` | `mv84_init_missing_large_cal_oof` | `hybrid_mv84_large_cooc_oof` | `hybrid_mv84_large_mv98_cooc_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8356` (`[0.7893, 0.8791]`) | `0.8381` (`[0.7997, 0.8785]`) | `0.8549` (`[0.8289, 0.8789]`) | **`0.8578`** (`[0.8288, 0.8803]`) |
| `recall_at_r50` | `0.4987` (`[0.4481, 0.5618]`) | `0.4987` (`[0.4633, 0.5438]`) | `0.4942` (`[0.4648, 0.5510]`) | `0.5004` (`[0.4759, 0.5503]`) |
| `unperturbed_ff_per_doc_at_r50` | `4.5833` (`[2.1240, 7.5000]`) | `4.5000` (`[1.9167, 7.5010]`) | `3.9167` (`[2.0000, 6.2083]`) | **`3.8750`** (`[2.0406, 6.0427]`) |
| `recall_at_1ff` | `0.2284` (`[0.1900, 0.2923]`) | `0.2730` (`[0.2205, 0.3230]`) | **`0.3078`** (`[0.2799, 0.3564]`) | `0.3051` (`[0.2814, 0.3525]`) |
| `precision_at_1ff` | `0.9078` (`[0.8721, 0.9570]`) | `0.9134` (`[0.8652, 0.9602]`) | **`0.9324`** (`[0.8865, 0.9623]`) | `0.9293` (`[0.8818, 0.9595]`) |
| `realized_ff_per_doc_at_1ff` | `1.0833` (`[0.3333, 2.0000]`) | `1.2083` (`[0.3333, 2.2510]`) | `1.0417` (`[0.4990, 1.7094]`) | `1.0833` (`[0.5417, 1.7510]`) |
| `pr_auc` | `0.8001` (`[0.7600, 0.8547]`) | `0.7987` (`[0.7695, 0.8417]`) | **`0.8187`** (`[0.7928, 0.8507]`) | **`0.8187`** (`[0.7920, 0.8507]`) |
| `roc_auc` | `0.8078` (`[0.7907, 0.8330]`) | `0.8047` (`[0.7852, 0.8277]`) | **`0.8190`** (`[0.7948, 0.8421]`) | `0.8182` (`[0.7939, 0.8408]`) |
| `tp_at_r50` / `fp_at_r50` | `559` / `110` | `559` / `108` | `554` / `94` | `561` / `93` |
| `tp_at_1ff` / `fp_at_1ff` | `256` / `26` | `306` / `29` | `345` / `25` | `342` / `26` |

### Paired Deltas (`full_denominator`, 24 Docs, 2,000 Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv84_init_missing_large` − `length_base_rate` | **`+0.0415`** (`[+0.0114, +0.0773]`) | **`+0.1035`** (`[+0.0061, +0.1933]`) |
| `mv84_init_missing_large` − `hybrid_oof` | `-0.0126` (`[-0.0341, +0.0221]`) | `-0.0419` (`[-0.0899, +0.0043]`) |
| `mv84_init_missing_large` − `mv98_trained_modernbert_base` | **`+0.0779`** (`[+0.0401, +0.1076]`) | **`+0.1178`** (`[+0.0646, +0.1623]`) |
| `mv84_init_missing_large` − `mv98_hybrid_trained_cooc_oof` | `-0.0170` (`[-0.0380, +0.0145]`) | `-0.0437` (`[-0.0905, -0.0008]`) |
| `mv84_init_missing_large_cal_oof` − `length_base_rate` | **`+0.0401`** (`[+0.0227, +0.0577]`) | **`+0.1481`** (`[+0.0676, +0.2264]`) |
| `mv84_init_missing_large_cal_oof` − `hybrid_oof` | `-0.0139` (`[-0.0264, +0.0063]`) | `+0.0027` (`[-0.0759, +0.0514]`) |
| `mv84_init_missing_large_cal_oof` − `mv98_trained_modernbert_base` | **`+0.0765`** (`[+0.0166, +0.1291]`) | **`+0.1624`** (`[+0.0464, +0.2411]`) |
| `mv84_init_missing_large_cal_oof` − `mv98_hybrid_trained_cooc_oof` | `-0.0184` (`[-0.0287, -0.0018]`) | `+0.0009` (`[-0.0750, +0.0465]`) |
| `hybrid_mv84_large_cooc_oof` − `length_base_rate` | **`+0.0601`** (`[+0.0381, +0.0795]`) | **`+0.1829`** (`[+0.1109, +0.2556]`) |
| `hybrid_mv84_large_cooc_oof` − `hybrid_oof` | **`+0.0061`** (`[+0.0009, +0.0145]`) | **`+0.0375`** (`[+0.0189, +0.0481]`) |
| `hybrid_mv84_large_cooc_oof` − `mv98_trained_modernbert_base` | **`+0.0966`** (`[+0.0302, +0.1455]`) | **`+0.1971`** (`[+0.1197, +0.2527]`) |
| `hybrid_mv84_large_cooc_oof` − `mv98_hybrid_trained_cooc_oof` | `+0.0016` (`[-0.0028, +0.0079]`) | **`+0.0357`** (`[+0.0150, +0.0481]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `length_base_rate` | **`+0.0601`** (`[+0.0381, +0.0788]`) | **`+0.1802`** (`[+0.1051, +0.2557]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `hybrid_oof` | **`+0.0061`** (`[+0.0003, +0.0149]`) | **`+0.0348`** (`[+0.0159, +0.0491]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `mv98_trained_modernbert_base` | **`+0.0965`** (`[+0.0306, +0.1453]`) | **`+0.1945`** (`[+0.1261, +0.2424]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `mv98_hybrid_trained_cooc_oof` | `+0.0016` (`[-0.0026, +0.0073]`) | **`+0.0330`** (`[+0.0174, +0.0413]`) |
| `mv84_init_missing_large_cal_oof` − `mv84_init_missing_large` | `-0.0014` (`[-0.0269, +0.0237]`) | `+0.0446` (`[-0.0512, +0.1200]`) |
| `hybrid_mv84_large_cooc_oof` − `mv84_init_missing_large_cal_oof` | **`+0.0200`** (`[+0.0053, +0.0297]`) | `+0.0348` (`[-0.0060, +0.0963]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0000` (`[-0.0017, +0.0013]`) | `-0.0027` (`[-0.0130, +0.0082]`) |

---

## Length-Gated Subset Metrics (`len_gated_ge8`: 206 Sections / 1,648 Pairs, 883 Pos + 765 Neg)

All `len_gated_ge8` metrics across all `10` arms had `valid_draws = 2,000 / 2,000`.

### Baselines (`MV-91`, `MV-93`, `MV-98`)

| Metric | `length_base_rate` | `mv84_move_cooc` | `bge_topic` | `hybrid_oof` | `mv98_trained_modernbert_base` | `mv98_hybrid_trained_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8346` (`[0.8091, 0.8715]`) | `0.8438` (`[0.8243, 0.8625]`) | `0.8415` (`[0.8168, 0.8772]`) | `0.8535` (`[0.8309, 0.8694]`) | `0.7710` (`[0.7012, 0.8656]`) | **`0.8831`** (`[0.8566, 0.9121]`) |
| `recall_at_r50` | `0.5028` (`[0.4575, 0.5781]`) | `0.5017` (`[0.4573, 0.5973]`) | `0.5051` (`[0.4612, 0.5728]`) | `0.4949` (`[0.4513, 0.5805]`) | `0.4994` (`[0.4273, 0.6323]`) | `0.4960` (`[0.4460, 0.5841]`) |
| `unperturbed_ff_per_doc_at_r50` | `3.6667` (`[1.4583, 6.4167]`) | `3.4167` (`[1.7500, 5.3344]`) | `3.5000` (`[1.3750, 6.1667]`) | `3.1250` (`[1.5833, 4.9167]`) | `5.4583` (`[1.9167, 10.1250]`) | **`2.4167`** (`[1.1667, 3.9583]`) |
| `recall_at_1ff` | `0.3058` (`[0.2652, 0.3689]`) | `0.3284` (`[0.2947, 0.4017]`) | `0.3364` (`[0.2974, 0.3750]`) | `0.3862` (`[0.3415, 0.4423]`) | `0.1461` (`[0.0814, 0.2488]`) | `0.3930` (`[0.3461, 0.4614]`) |
| `precision_at_1ff` | `0.9060` (`[0.8567, 0.9495]`) | `0.9091` (`[0.8609, 0.9495]`) | `0.9167` (`[0.8844, 0.9519]`) | `0.9266` (`[0.9062, 0.9489]`) | `0.8269` (`[0.7527, 0.9333]`) | `0.9253` (`[0.8900, 0.9593]`) |
| `realized_ff_per_doc_at_1ff` | `1.1667` (`[0.4167, 2.2083]`) | `1.2083` (`[0.5417, 2.1250]`) | `1.1250` (`[0.4167, 1.9583]`) | `1.1250` (`[0.4583, 1.9167]`) | `1.1250` (`[0.2917, 2.3760]`) | `1.1667` (`[0.4583, 2.1667]`) |
| `pr_auc` | `0.7958` (`[0.7558, 0.8511]`) | `0.8322` (`[0.8064, 0.8689]`) | `0.8116` (`[0.7804, 0.8586]`) | `0.8386` (`[0.8157, 0.8714]`) | `0.7554` (`[0.6884, 0.8506]`) | `0.8443` (`[0.8222, 0.8798]`) |
| `roc_auc` | `0.7647` (`[0.7407, 0.8018]`) | `0.8048` (`[0.7795, 0.8286]`) | `0.7752` (`[0.7504, 0.8113]`) | `0.8056` (`[0.7810, 0.8279]`) | `0.7488` (`[0.7175, 0.8023]`) | `0.8095` (`[0.7866, 0.8349]`) |
| `tp_at_r50` / `fp_at_r50` | `444` / `88` | `443` / `82` | `446` / `84` | `437` / `75` | `441` / `131` | `438` / `58` |
| `tp_at_1ff` / `fp_at_1ff` | `270` / `28` | `290` / `29` | `297` / `27` | `341` / `27` | `129` / `27` | `347` / `28` |

### `MV-101` Move-Initialized `ModernBERT-large` & OOF Hybrids (`len_gated_ge8`)

| Metric | `mv84_init_missing_large` | `mv84_init_missing_large_cal_oof` | `hybrid_mv84_large_cooc_oof` | `hybrid_mv84_large_mv98_cooc_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8693` (`[0.8277, 0.9130]`) | `0.8532` (`[0.8152, 0.8958]`) | `0.8762` (`[0.8501, 0.9010]`) | `0.8822` (`[0.8597, 0.9018]`) |
| `recall_at_r50` | `0.4972` (`[0.4619, 0.5670]`) | `0.4938` (`[0.4627, 0.5469]`) | `0.4972` (`[0.4701, 0.5602]`) | `0.5006` (`[0.4714, 0.5559]`) |
| `unperturbed_ff_per_doc_at_r50` | `2.7500` (`[1.1667, 4.7500]`) | `3.1250` (`[1.2500, 5.3760]`) | `2.5833` (`[1.1667, 4.2500]`) | `2.4583` (`[1.1667, 4.0010]`) |
| `recall_at_1ff` | `0.3058` (`[0.2634, 0.3747]`) | `0.3454` (`[0.3017, 0.4163]`) | `0.3873` (`[0.3536, 0.4411]`) | **`0.3975`** (`[0.3608, 0.4568]`) |
| `precision_at_1ff` | `0.8970` (`[0.8447, 0.9579]`) | `0.9215` (`[0.8787, 0.9766]`) | **`0.9370`** (`[0.9046, 0.9601]`) | `0.9286` (`[0.8987, 0.9538]`) |
| `realized_ff_per_doc_at_1ff` | `1.2917` (`[0.3323, 2.6677]`) | `1.0833` (`[0.1667, 2.2083]`) | `0.9583` (`[0.4583, 1.5417]`) | `1.1250` (`[0.5000, 1.8750]`) |
| `pr_auc` | `0.8348` (`[0.7947, 0.8923]`) | `0.8352` (`[0.8107, 0.8767]`) | **`0.8472`** (`[0.8264, 0.8811]`) | **`0.8472`** (`[0.8275, 0.8809]`) |
| `roc_auc` | `0.8041` (`[0.7853, 0.8355]`) | `0.7963` (`[0.7807, 0.8202]`) | **`0.8108`** (`[0.7900, 0.8359]`) | `0.8101` (`[0.7886, 0.8362]`) |
| `tp_at_r50` / `fp_at_r50` | `439` / `66` | `436` / `75` | `439` / `62` | `442` / `59` |
| `tp_at_1ff` / `fp_at_1ff` | `270` / `31` | `305` / `26` | `342` / `23` | `351` / `27` |

### Paired Deltas (`len_gated_ge8`, 24 Docs, 2,000 Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv84_init_missing_large` − `length_base_rate` | **`+0.0391`** (`[+0.0032, +0.0750]`) | `+0.0000` (`[-0.0665, +0.0735]`) |
| `mv84_init_missing_large` − `hybrid_oof` | `-0.0037` (`[-0.0222, +0.0221]`) | `-0.0804` (`[-0.1157, -0.0291]`) |
| `mv84_init_missing_large` − `mv98_trained_modernbert_base` | **`+0.0795`** (`[+0.0379, +0.1092]`) | **`+0.1597`** (`[+0.0953, +0.2143]`) |
| `mv84_init_missing_large` − `mv98_hybrid_trained_cooc_oof` | `-0.0095` (`[-0.0293, +0.0149]`) | `-0.0872` (`[-0.1150, -0.0546]`) |
| `mv84_init_missing_large_cal_oof` − `length_base_rate` | **`+0.0394`** (`[+0.0147, +0.0606]`) | **`+0.0396`** (`[+0.0093, +0.0902]`) |
| `mv84_init_missing_large_cal_oof` − `hybrid_oof` | `-0.0034` (`[-0.0158, +0.0141]`) | `-0.0408` (`[-0.1157, +0.0520]`) |
| `mv84_init_missing_large_cal_oof` − `mv98_trained_modernbert_base` | **`+0.0798`** (`[+0.0190, +0.1334]`) | **`+0.1993`** (`[+0.1030, +0.2808]`) |
| `mv84_init_missing_large_cal_oof` − `mv98_hybrid_trained_cooc_oof` | `-0.0092` (`[-0.0215, +0.0070]`) | `-0.0476` (`[-0.1179, +0.0395]`) |
| `hybrid_mv84_large_cooc_oof` − `length_base_rate` | **`+0.0514`** (`[+0.0227, +0.0769]`) | **`+0.0815`** (`[+0.0377, +0.1302]`) |
| `hybrid_mv84_large_cooc_oof` − `hybrid_oof` | **`+0.0087`** (`[+0.0032, +0.0166]`) | `+0.0011` (`[-0.0282, +0.0384]`) |
| `hybrid_mv84_large_cooc_oof` − `mv98_trained_modernbert_base` | **`+0.0918`** (`[+0.0261, +0.1431]`) | **`+0.2412`** (`[+0.1580, +0.3091]`) |
| `hybrid_mv84_large_cooc_oof` − `mv98_hybrid_trained_cooc_oof` | `+0.0029` (`[-0.0024, +0.0091]`) | `-0.0057` (`[-0.0464, +0.0315]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `length_base_rate` | **`+0.0514`** (`[+0.0223, +0.0776]`) | **`+0.0917`** (`[+0.0454, +0.1481]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `hybrid_oof` | **`+0.0086`** (`[+0.0026, +0.0172]`) | `+0.0113` (`[-0.0140, +0.0472]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `mv98_trained_modernbert_base` | **`+0.0918`** (`[+0.0262, +0.1429]`) | **`+0.2514`** (`[+0.1708, +0.3190]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `mv98_hybrid_trained_cooc_oof` | `+0.0028` (`[-0.0023, +0.0087]`) | `+0.0045` (`[-0.0326, +0.0366]`) |
| `mv84_init_missing_large_cal_oof` − `mv84_init_missing_large` | `+0.0003` (`[-0.0212, +0.0259]`) | `+0.0396` (`[-0.0288, +0.1218]`) |
| `hybrid_mv84_large_cooc_oof` − `mv84_init_missing_large_cal_oof` | `+0.0120` (`[-0.0008, +0.0204]`) | `+0.0419` (`[-0.0186, +0.0956]`) |
| `hybrid_mv84_large_mv98_cooc_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0001` (`[-0.0017, +0.0016]`) | **`+0.0102`** (`[+0.0030, +0.0211]`) |

---

## Per-Role Breakdown (All 8 Substantive Roles, `full_denominator`, 293 Sections, PR-AUC with 95% CI)

All `8` roles × `8` reported arms had `valid_draws = 2,000 / 2,000`.

| Role (`n_pos` / `n_neg`) | `length_base_rate` | `hybrid_oof` | `mv98_trained_modernbert_base` | `mv98_hybrid_trained_cooc_oof` | `mv84_init_missing_large` | `mv84_init_missing_large_cal_oof` | `hybrid_mv84_large_cooc_oof` | `hybrid_mv84_large_mv98_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` (`91` / `202`) | `0.3688` (`[0.2945, 0.5056]`) | `0.4679` (`[0.4001, 0.5929]`) | `0.5371` (`[0.4313, 0.6689]`) | `0.5195` (`[0.4432, 0.6538]`) | **`0.5622`** (`[0.4899, 0.6836]`) | `0.5350` (`[0.4682, 0.6753]`) | `0.5424` (`[0.4748, 0.6542]`) | `0.5536` (`[0.4783, 0.6653]`) |
| `state_limitation_or_caveat` (`137` / `156`) | `0.6178` (`[0.5039, 0.7576]`) | `0.6530` (`[0.5497, 0.7649]`) | `0.6740` (`[0.5478, 0.7779]`) | `0.6720` (`[0.5677, 0.7787]`) | **`0.6915`** (`[0.5473, 0.7801]`) | `0.6717` (`[0.5257, 0.7654]`) | `0.6805` (`[0.5629, 0.7841]`) | `0.6853` (`[0.5691, 0.7844]`) |
| `compare_or_contrast` (`58` / `235`) | `0.4599` (`[0.2874, 0.7167]`) | **`0.5025`** (`[0.3234, 0.7435]`) | `0.3939` (`[0.2414, 0.6512]`) | `0.4829` (`[0.3141, 0.7342]`) | `0.4547` (`[0.3054, 0.6625]`) | `0.3887` (`[0.2527, 0.6251]`) | `0.4827` (`[0.3221, 0.7265]`) | `0.4699` (`[0.3080, 0.7228]`) |
| `define_or_classify` (`64` / `229`) | `0.3303` (`[0.2116, 0.6149]`) | `0.3943` (`[0.2640, 0.6203]`) | `0.4016` (`[0.2208, 0.6841]`) | `0.4183` (`[0.2667, 0.6621]`) | **`0.4261`** (`[0.2208, 0.6823]`) | `0.3366` (`[0.1907, 0.6103]`) | `0.3998` (`[0.2484, 0.6413]`) | `0.3920` (`[0.2499, 0.6400]`) |
| `describe_method_or_procedure` (`107` / `186`) | `0.4404` (`[0.3034, 0.6694]`) | `0.5574` (`[0.4150, 0.7352]`) | `0.4846` (`[0.3639, 0.7563]`) | `0.5457` (`[0.4139, 0.7492]`) | **`0.5796`** (`[0.4538, 0.8142]`) | `0.5096` (`[0.4083, 0.7555]`) | `0.5518` (`[0.4306, 0.7596]`) | `0.5355` (`[0.4179, 0.7534]`) |
| `report_finding_or_observation` (`260` / `33`) | `0.8446` (`[0.7691, 0.9244]`) | `0.9493` (`[0.8957, 0.9774]`) | `0.9244` (`[0.8656, 0.9733]`) | **`0.9540`** (`[0.9002, 0.9814]`) | `0.9278` (`[0.8659, 0.9713]`) | `0.9205` (`[0.8565, 0.9698]`) | `0.9508` (`[0.8931, 0.9820]`) | `0.9526` (`[0.8964, 0.9821]`) |
| `explain_mechanism_or_cause` (`172` / `121`) | `0.7490` (`[0.6465, 0.8836]`) | `0.7937` (`[0.6861, 0.8992]`) | `0.7821` (`[0.6747, 0.9084]`) | **`0.7986`** (`[0.6981, 0.9013]`) | `0.7835` (`[0.6723, 0.9033]`) | `0.7666` (`[0.6644, 0.8960]`) | `0.7961` (`[0.6959, 0.9040]`) | `0.7947` (`[0.6975, 0.9013]`) |
| `provide_background_or_context` (`232` / `61`) | `0.7687` (`[0.7326, 0.8784]`) | `0.8826` (`[0.8362, 0.9596]`) | `0.8704` (`[0.7965, 0.9622]`) | `0.8953` (`[0.8476, 0.9646]`) | **`0.9046`** (`[0.8586, 0.9755]`) | `0.8867` (`[0.8444, 0.9723]`) | `0.9011` (`[0.8559, 0.9686]`) | `0.9014` (`[0.8553, 0.9678]`) |

---

## OOF Newton-IRLS & Per-Role Platt Convergence Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

### Per-Role OOF Platt Calibration (`mv84_init_missing_large_cal_oof`, 5 Folds × 8 Roles = 40 Fits)

All `40 / 40` per-role Platt fits converged cleanly (`converged = true`, overall `max_grad_norm = 7.64e-13`, slopes in `[0.1590, 0.6646]`, intercepts in `[-0.9422, +1.0801]`):

| Role Index | Role | `converged` | Max `grad_norm` | Slope Range (5 Folds) | Intercept Range (5 Folds) |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | `propose_or_recommend` | `5 / 5` | `5.53e-13` | `[0.3201, 0.3983]` | `[-0.1880, +0.2591]` |
| 1 | `state_limitation_or_caveat` | `5 / 5` | `7.64e-13` | `[0.2137, 0.2947]` | `[-0.1231, +0.1089]` |
| 2 | `compare_or_contrast` | `5 / 5` | `1.76e-13` | `[0.3200, 0.4430]` | `[-0.5307, +0.2562]` |
| 3 | `define_or_classify` | `5 / 5` | `2.17e-13` | `[0.1590, 0.2766]` | `[-0.9422, -0.2257]` |
| 4 | `describe_method_or_procedure` | `5 / 5` | `1.31e-13` | `[0.2508, 0.3345]` | `[-0.8058, -0.1208]` |
| 5 | `report_finding_or_observation` | `5 / 5` | `3.81e-13` | `[0.4779, 0.6646]` | `[+0.4476, +0.6713]` |
| 6 | `explain_mechanism_or_cause` | `5 / 5` | `5.41e-15` | `[0.2127, 0.2500]` | `[+0.1410, +0.3144]` |
| 7 | `provide_background_or_context` | `5 / 5` | `2.19e-13` | `[0.1852, 0.3473]` | `[+0.6853, +1.0801]` |

### `hybrid_mv84_large_cooc_oof` (2-Feature OOF L2 Logistic: `hybrid_oof`, `mv84_init_missing_large_cal_oof`)

All `5 / 5` folds converged cleanly (`converged = true`, `grad_norm <= 3.26e-14`), placing substantial positive weight on BOTH `hybrid_oof` (`+0.8893` to `+1.0093`) and `mv84_init_missing_large_cal_oof` (`+0.5012` to `+0.6416`):

| Fold | `converged` | `grad_norm` | `intercept` | `w_hybrid_oof` | `w_mv84_large_cal` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `3.04e-14` | `-0.0485` | `+0.8893` | `+0.5799` |
| 1 | `true` | `3.26e-14` | `-0.1128` | `+1.0093` | `+0.5012` |
| 2 | `true` | `2.39e-14` | `-0.0785` | `+0.9264` | `+0.5246` |
| 3 | `true` | `9.33e-15` | `-0.2340` | `+0.9234` | `+0.6416` |
| 4 | `true` | `1.42e-14` | `+0.0596` | `+0.9515` | `+0.5205` |

### `hybrid_mv84_large_mv98_cooc_oof` (3-Feature OOF L2 Logistic: `hybrid_oof`, `mv98_trained_modernbert_base`, `mv84_init_missing_large_cal_oof`)

All `5 / 5` folds converged cleanly (`converged = true`, `grad_norm <= 2.96e-14`); `mv84_init_missing_large_cal_oof` (`+0.3946` to `+0.6538`) largely subsumes `mv98_trained_modernbert_base` (`-0.0196` to `+0.1842`):

| Fold | `converged` | `grad_norm` | `intercept` | `w_hybrid_oof` | `w_mv98_base` | `w_mv84_large_cal` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `true` | `2.96e-14` | `-0.0538` | `+0.8733` | `+0.0995` | `+0.5138` |
| 1 | `true` | `2.13e-14` | `-0.1198` | `+0.9649` | `+0.1842` | `+0.3946` |
| 2 | `true` | `9.55e-15` | `-0.0823` | `+0.9123` | `+0.0763` | `+0.4769` |
| 3 | `true` | `2.10e-14` | `-0.2328` | `+0.9272` | `-0.0196` | `+0.6538` |
| 4 | `true` | `1.30e-14` | `+0.0509` | `+0.9368` | `+0.1631` | `+0.4089` |

**Interpretation:** Initializing the missing-move detector from `MV-84`'s doc-matched move-trained `ModernBERT-large` (`395M`) backbone with `max_length = 4096` (eliminating all `425` MV-98 truncations down to **`0` train and `0` eval truncated views**) and unweighted BCE (`pos_weight = 1.0`) delivers a large, statistically decisive jump over `MV-98`'s standalone `ModernBERT-base`: `mv84_init_missing_large` lifts `PR-AUC` from `0.7222` to `0.8001` (`+0.0779`, `[+0.0401, +0.1076]`) and `recall_at_1ff` from `0.1106` to `0.2284` (`+0.1178`, `[+0.0646, +0.1623]`), while beating `length_base_rate` decisively (`+0.0415` `PR-AUC`, `+0.1035` `recall_at_1ff`) and achieving the highest per-role point `PR-AUC` of all `10` arms on `5` of `8` substantive roles (`propose_or_recommend = 0.5622`, `state_limitation_or_caveat = 0.6915`, `define_or_classify = 0.4261`, `describe_method_or_procedure = 0.5796`, `provide_background_or_context = 0.9046`). Adding strictly OOF per-role Platt calibration (`mv84_init_missing_large_cal_oof`) raises standalone `recall_at_1ff` further to `0.2730` (matching `hybrid_oof`'s `0.2703` and `mv98_hybrid_trained_cooc_oof`'s `0.2721` without using co-occurrence features). Combining `mv84_init_missing_large_cal_oof` with `hybrid_oof` in `hybrid_mv84_large_cooc_oof` pushes `PR-AUC` to `0.8187` (`+0.0061` `[+0.0009, +0.0145]` vs `hybrid_oof`; `+0.0087` `[+0.0032, +0.0166]` on `len_gated_ge8`) and significantly raises `recall_at_1ff` to `0.3078` (`precision_at_1ff = 0.9324`), beating BOTH `hybrid_oof` (`+0.0375` `[+0.0189, +0.0481]`) AND `mv98_hybrid_trained_cooc_oof` (`+0.0357` `[+0.0150, +0.0481]`). Adding `MV-98` as a third feature (`hybrid_mv84_large_mv98_cooc_oof`) is neutral on `full_denominator` (`delta_pr_auc = -0.0000`, `delta_recall_at_1ff = -0.0027`). Nevertheless, all MV-101 arms remain below the `G-05` operational bar (`unperturbed_ff_per_doc_at_r50 <= 1.0`; best achieved is `3.8750` on `full_denominator` and `2.4583` on `len_gated_ge8`).

---

## Training, Leakage-Check & Truncation Summary (`fit_summary.json`)

- **Device & precision:** `cuda` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`), `bfloat16_autocast`, `gradient_checkpointing_train = true`.
- **Leakage & fold-match guards:** `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true` across all `5` folds; `mv84_ignored_head_keys = 20` per fold (`strict=True` encoder load).
- **Total wall time:** `3,394.69 s` (`56m48s` gq wall), `5` folds × `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `max_length = 4096`, `pos_weight = 1.0`.
- **Truncation totals (`max_length = 4096`):**
  - Training: `n_train_truncated_views = 0` (down from `400` in `MV-98` at `max_length = 2048`)
  - Evaluation: `n_eval_truncated_views = 0` (down from `25` in `MV-98` at `max_length = 2048`)
  - Combined: `n_truncated_views = 0`

| Fold | Seed | `MV-84` Init Checkpoint | Train / Val Docs | Val Secs | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Train Trunc Views | Eval Trunc Views | Wall (s) |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `101000` | `fold-0/shared-s84001.safetensors` | `18` / `4` | `63` | `0.4092` | `0.2259` | `0.0987` | `0.0363` | `0` | `0` | `714.80` |
| 1 | `101001` | `fold-1/shared-s84001.safetensors` | `17` / `5` | `67` | `0.4126` | `0.2248` | `0.1057` | `0.0389` | `0` | `0` | `669.27` |
| 2 | `101002` | `fold-2/shared-s84001.safetensors` | `18` / `4` | `28` | `0.4004` | `0.2107` | `0.0804` | `0.0257` | `0` | `0` | `695.41` |
| 3 | `101003` | `fold-3/shared-s84001.safetensors` | `18` / `4` | `64` | `0.3956` | `0.2148` | `0.0902` | `0.0308` | `0` | `0` | `615.26` |
| 4 | `101004` | `fold-4/shared-s84001.safetensors` | `17` / `5` | `71` | `0.4182` | `0.2441` | `0.1108` | `0.0433` | `0` | `0` | `697.84` |

---

## `LY-01` Pure-Inference Latency Benchmark (`latency.json`)

| Field | Value |
| --- | ---: |
| `benchmark_id` | `LY-01` |
| `checkpoint_fold` | `0` |
| `device` / `card` | `cuda` / `NVIDIA GeForce RTX 3090` |
| `precision` / `batch_size` / `max_length` | `bfloat16_autocast` / `1` / `4096` |
| `pure_inference_vram_reset` / `gradient_checkpointing_disabled` | `true` / `true` |
| `timing_scope` | `gpu_forward_pass_with_h2d_copy_after_pretokenization` |
| `n_warmup` / `n_sections` | `10` / `293` |
| `median_ms_per_section` | **`23.6650 ms`** (budget `<= 100.0 ms`) |
| `p95_ms_per_section` | `36.8778 ms` |
| `mean_ms_per_section` | `26.2397 ms` |
| `share_sections_under_100ms` | `1.0000` (`293 / 293`) |
| `peak_vram_mb` | `2,303.24 MB` (`2303.2363 MB`, inference-only after optimizer free + peak reset) |

---

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise check + `verify-freeze` | `74918c859b` | `cpu:2` | 2 | Exit `0` (`11s`), `ok = true`, strictly `['freeze.json']`, all `3` frozen Step 1 SHA-256 digests + `29` upstream raw-byte SHA-256 digests verified |
| Step 2 `fit` (5-fold train + OOF + `LY-01`) | `ce6f76e7f7` | `gpu.3090:1`, `cpu:4` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`; revised honestly at ~30m via `gq revise ce6f76e7f7 --remaining 38m`) | 4 | Exit `0`, `56m48s` (`3,394.69 s` wall, peak `8.5 / 24 GB` GPU memory), `n_pairs = 2,344`, `n_truncated_views = 0`, `latency_median_ms = 23.67 ms`, `peak_vram_mb = 2,303.24 MB` |
| Step 2 `evaluate` | `cee1c3d890` | `cpu:4` | 4 | Exit `0` (`49s`), `ok = true`, `parity_check.max_abs_diff = 0.0` (`184` fields), all `3` pre-registered verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_mv84_init_missing_move_detector.py`: `8c6bff62fb31fc331950065e1b0e01f61189edc0a16833d3027327529cae0b77`
- `experiments/preregistration/d112_mv84_init_missing_move_detector.json`: `6169387beb7e8b44bfad74d1697f9617d74a8a1854cd2d9648b7c12b93b4e23c`
- `docs/discovery/d112-mv84-init-missing-move-detector-r313.md`: `b9ec0a3116f7047c3beb30fb28f6e72ea8c85269eb2114758e7ec52162587255`
- `/work/embed-write/output/moves/mv101-r313/freeze.json`: `042768ad02ca2f1ac59f387db61ecb43b5c81e33c959c4590d2a9623097a404a`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv101-r313/`, gitignored)

- `fit_summary.json`: `7c01b7841e4000d131064d869a17c98e7bfd44d5bf257dc26e0e2d967a6d5d6e`
- `latency.json`: `a753ce0e0b11c490adeddb982a74b0e82fec1de348724c625200911fdefdad90`
- `oof_predictions.npz`: `02cb3b3cca3212b023273b87d623833b910d4a8ad7d0414e1216f6bafff859fd`
- `results.json`: `8b5d78e00195fd68f9d3054bdac7c418981d27a0fc428d0ee7dbc5a5574abeb6`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv84_init_missing_move_detector.py` remains CLI-only and unwired in product code until `G-05` passes.
- **No frozen files modified:** Zero edits to `experiments/d112_mv84_init_missing_move_detector.py`, `experiments/preregistration/d112_mv84_init_missing_move_detector.json`, `docs/discovery/d112-mv84-init-missing-move-detector-r313.md`, `tests/`, `docs/todo*.md`, `docs/decisions.md`, or `/work/embed-write/output/moves/mv101-r313/freeze.json`.
- **Single-seed / fixed-budget scope:** `fit` trained `K = 1` seed per fold (`4` epochs, `max_length = 4096`, `pos_weight = 1.0`) with `0` truncated views; multi-seed ensembles or alternative calibration families were out of scope for MV-101.
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; NOT a `G-05` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
