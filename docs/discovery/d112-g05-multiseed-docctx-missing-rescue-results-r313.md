# MV-113 · D-112 `G-05` Multi-Seed (`K = 3` `MV-84`) & Document-Context Missing-Move Rescue: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised multi-seed (`K = 3` `MV-84` fold-matched `395M` backbones) and zero-leakage document-context missing-move rescue discovery (Round 226 / Step 2) executed on the frozen Step 1 protocol (`docs/discovery/d112-g05-multiseed-docctx-missing-rescue-r313.md`, `PR #1612`, merge `dc08becff47222940b9ad7f2195af2b65b5366d8`, independent strong-model D-034 review `ready-with-nits` `issuecomment-7800561718`) over `MV-91`/`MV-93`/`MV-98`/`MV-101`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim `MV-84` folds, plus `len_gated_ge8` `206`-section / `1,648`-pair subset: `883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All training, inference, latency benchmarking, and evaluation ran 100% locally and offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, **`$0.00` USD** cloud spend, `0` LLM requests, invariant I9) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, tests, or freeze files.

- **Row & lane:** `MV-113` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A538` (2026-12-17).
- **Base commit:** `dc08becff47222940b9ad7f2195af2b65b5366d8` (Step 1 D-034 freeze merged via `PR #1612`).
- **Frozen module & preregistration (unmodified):**
  - `experiments/d112_g05_multiseed_docctx_missing_rescue.py` (`sha256: 3a72b075d47b0ff1a00de7e9a84368ecb2fe911697103ff3e12d5d2b09a8a956`)
  - `experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json` (`sha256: 12ad37fce30e3a1703f9944ddc93439d0b7a58c043cb76468517999bf4514aa6`)
  - `/work/embed-write/output/moves/mv113-r313/freeze.json` (`sha256: 239d8d4f3f670c45de75da59d19adc7157fdd114b77f2b7e901c0ba1f677f998`)
- **Model, initialization, hardware & spend:** Local `ModernBERT-large` (`395M`, `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `max_length = 4096`, unweighted BCE `pos_weight = 1.0`) reusing audited `MV-101` `s84001` OOF (`<= 1e-12` parity verified, `16` fields, `max_abs_diff = 0.0`) and training the remaining `2` doc-matched `MV-84` seeds `s84002` and `s84003` (`fold-{k}/shared-s8400{2,3}.safetensors`, `20` `heads.*` keys ignored, `strict=True` encoder load) across `5` doc-held-out folds × `4` epochs (`10` new fits) on `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=1`, `bfloat16_autocast`), **`$0.00` USD** cloud spend, `0` LLM requests.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `mv84_init = [84001, 84002, 84003]`, `train_s84002 = 113002..113042`, `train_s84003 = 113003..113043`, `boot = 113100`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv113_missing_g05_full_verdict` | **`no_gain_over_mv101_hybrid`** | None of the `4` primary `MV-113` arms clears the `G-05` operational bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`) on `full_denominator` (lowest `unperturbed_ff_per_doc_at_r50` is `3.7917` for `hybrid_mv113_ens3_cooc_oof`). Furthermore, no primary arm clears `delta_pr_auc.ci_lo > 0.0` or `delta_recall_at_1ff.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` (`hybrid_mv113_ens3_cooc_oof`: `delta_pr_auc = +0.0004` `[-0.0026, +0.0034]`, `delta_recall_at_1ff = -0.0161` `[-0.0377, +0.0061]`; `hybrid_mv113_ens3_cooc_docctx_oof`: `delta_pr_auc = +0.0021` `[-0.0077, +0.0132]`, `delta_recall_at_1ff = -0.0357` `[-0.1062, +0.0152]`; `hybrid_mv101_s1_cooc_docctx_oof`: `delta_pr_auc = +0.0017` `[-0.0075, +0.0128]`, `delta_recall_at_1ff = -0.0303` `[-0.0925, +0.0144]`). |
| `mv113_missing_len_gated_verdict` | **`no_gain_on_len_gated`** | None of the `4` primary `MV-113` arms clears the `G-05` operational bar on `len_gated_ge8` (lowest `unperturbed_ff_per_doc_at_r50` is `2.3750` for `hybrid_mv113_ens3_cooc_oof`), and no primary arm clears `delta_pr_auc.ci_lo > 0.0` or `delta_recall_at_1ff.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` (`hybrid_mv113_ens3_cooc_oof`: `delta_pr_auc = +0.0010` `[-0.0025, +0.0041]`, `delta_recall_at_1ff = -0.0068` `[-0.0212, +0.0083]`; `hybrid_mv113_ens3_cooc_docctx_oof`: `delta_pr_auc = +0.0006` `[-0.0102, +0.0100]`, `delta_recall_at_1ff = -0.0555` `[-0.1156, +0.0154]`; `hybrid_mv101_s1_cooc_docctx_oof`: `delta_pr_auc = +0.0001` `[-0.0096, +0.0097]`, `delta_recall_at_1ff = -0.0396` `[-0.0957, +0.0181]`). |
| `mv113_multiseed_vs_docctx_verdict` | **`neither_improves_over_mv101`** | Neither `hybrid_mv113_ens3_cooc_oof` (`delta_pr_auc = +0.0004`, 95% CI `[-0.0026, +0.0034]`) nor `hybrid_mv101_s1_cooc_docctx_oof` (`delta_pr_auc = +0.0017`, 95% CI `[-0.0075, +0.0128]`) achieves `delta_pr_auc.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` on `full_denominator`. |
| `trained_latency_viability_verdict` | **`under_100ms_k1_and_k3`** | Live fold-0 CUDA pure-inference benchmark (`LY-01`, `NVIDIA GeForce RTX 3090`, `batch_size = 1`, `max_length = 4096`, `bfloat16_autocast`, `gradient_checkpointing_disabled = true`, `pure_inference_vram_reset = true`) achieved BOTH `k1_median_ms = 27.8709 ms <= 100.0 ms` (`100.00%` / `293` of `293` under `100 ms`, `p95 = 43.7040 ms`) AND `k3_median_ms = 85.1287 ms <= 100.0 ms` (`75.09%` / `220` of `293` under `100 ms`, `p95 = 128.0796 ms`), with `K = 3` simultaneous-resident pure-inference `peak_vram_mb = 5,315.25 MB` (`5315.2490 MB`). |

---

## Parity Verification & Denominators

- **Upstream parity lock (`10` upstream arms across `MV-91`, `MV-93`, `MV-98`, and `MV-101` vs pinned `mv91-r313/results.json`, `mv93-r313/results.json`, `mv98-r313/results.json`, and `mv101-r313/results.json` on both `full_denominator` and `len_gated_ge8`):** `ok = true`, **`344` checked fields**, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **`MV-101` `s84001` OOF reuse parity check (during `fit`):** `ok = true`, `16` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Primary denominator (`full_denominator`):** `293` eligible sections / `2,344` `(section, absent_role)` pairs (`1,121` deleted positives + `1,223` naturally absent negatives across `24` docs / `5` verbatim `MV-84` folds).
- **Length-gated subset (`len_gated_ge8`):** `206` sections (`>= 8` sentences) / `1,648` pairs (`883` deleted positives + `765` naturally absent negatives across `24` docs / `5` verbatim `MV-84` folds).

---

## Primary Ranking & Operating-Point Metrics (`full_denominator`: 293 Sections / 2,344 Pairs, 24 Docs, 2,000 Bootstrap Draws)

All `full_denominator` metrics across all `15` arms had `valid_draws = 2,000 / 2,000`.

### Parity-Locked Baselines (`MV-91`, `MV-93`, `MV-98`)

| Metric | `length_base_rate` | `mv84_move_cooc` | `bge_topic` | `hybrid_oof` | `mv98_trained_modernbert_base` | `mv98_hybrid_trained_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8270` (`[0.8095, 0.8496]`) | `0.8287` (`[0.8058, 0.8462]`) | `0.8328` (`[0.8110, 0.8579]`) | `0.8356` (`[0.8105, 0.8529]`) | `0.7537` (`[0.6948, 0.8418]`) | `0.8552` (`[0.8248, 0.8780]`) |
| `recall_at_r50` | `0.5031` (`[0.4590, 0.5610]`) | `0.5004` (`[0.4625, 0.5832]`) | `0.5022` (`[0.4570, 0.5558]`) | `0.4942` (`[0.4591, 0.5639]`) | `0.5022` (`[0.4412, 0.5932]`) | `0.4951` (`[0.4525, 0.5683]`) |
| `unperturbed_ff_per_doc_at_r50` | `4.9167` (`[2.3750, 8.2083]`) | `4.8333` (`[2.7490, 7.3333]`) | `4.7083` (`[2.2917, 7.9167]`) | `4.5417` (`[2.5833, 6.7500]`) | `7.6667` (`[3.1240, 14.1677]`) | `3.9167` (`[2.2500, 5.8750]`) |
| `recall_at_1ff` | `0.1249` (`[0.0594, 0.2015]`) | `0.2596` (`[0.2271, 0.3219]`) | `0.1534` (`[0.0936, 0.2142]`) | `0.2703` (`[0.2389, 0.3240]`) | `0.1106` (`[0.0616, 0.1975]`) | `0.2721` (`[0.2448, 0.3258]`) |
| `precision_at_1ff` | `0.8589` (`[0.7692, 0.9239]`) | `0.9238` (`[0.8848, 0.9518]`) | `0.8912` (`[0.8209, 0.9515]`) | `0.9294` (`[0.8955, 0.9496]`) | `0.8158` (`[0.7358, 0.9200]`) | `0.9271` (`[0.8906, 0.9490]`) |
| `realized_ff_per_doc_at_1ff` | `0.9583` (`[0.3333, 1.7917]`) | `1.0000` (`[0.5417, 1.5000]`) | `0.8750` (`[0.2500, 1.7083]`) | `0.9583` (`[0.5417, 1.4167]`) | `1.1667` (`[0.3333, 2.3750]`) | `1.0000` (`[0.6250, 1.4583]`) |
| `pr_auc` | `0.7586` (`[0.7192, 0.8056]`) | `0.8068` (`[0.7807, 0.8381]`) | `0.7754` (`[0.7406, 0.8162]`) | `0.8127` (`[0.7853, 0.8419]`) | `0.7222` (`[0.6616, 0.8118]`) | `0.8171` (`[0.7879, 0.8500]`) |
| `roc_auc` | `0.7789` (`[0.7527, 0.8060]`) | `0.8129` (`[0.7873, 0.8352]`) | `0.7877` (`[0.7622, 0.8137]`) | `0.8152` (`[0.7899, 0.8353]`) | `0.7589` (`[0.7305, 0.7961]`) | `0.8166` (`[0.7928, 0.8382]`) |
| `tp_at_r50` / `fp_at_r50` | `564` / `118` | `561` / `116` | `563` / `113` | `554` / `109` | `563` / `184` | `555` / `94` |
| `tp_at_1ff` / `fp_at_1ff` | `140` / `23` | `291` / `24` | `172` / `21` | `303` / `23` | `124` / `28` | `305` / `24` |

### Parity-Locked `MV-101` Baselines (`K = 1` `MV-84`-Init `ModernBERT-large` & Hybrids)

| Metric | `mv101_mv84_init_missing_large` | `mv101_mv84_init_missing_large_cal_oof` | `mv101_hybrid_mv84_large_cooc_oof` | `mv101_hybrid_mv84_large_mv98_cooc_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8356` (`[0.7952, 0.8790]`) | `0.8381` (`[0.8011, 0.8789]`) | `0.8549` (`[0.8292, 0.8777]`) | `0.8578` (`[0.8299, 0.8802]`) |
| `recall_at_r50` | `0.4987` (`[0.4451, 0.5607]`) | `0.4987` (`[0.4634, 0.5462]`) | `0.4942` (`[0.4642, 0.5506]`) | `0.5004` (`[0.4761, 0.5500]`) |
| `unperturbed_ff_per_doc_at_r50` | `4.5833` (`[2.2500, 7.7500]`) | `4.5000` (`[2.0406, 7.7917]`) | `3.9167` (`[2.0417, 6.2500]`) | `3.8750` (`[2.0833, 6.0417]`) |
| `recall_at_1ff` | `0.2284` (`[0.1894, 0.2921]`) | `0.2730` (`[0.2210, 0.3261]`) | `0.3078` (`[0.2796, 0.3550]`) | `0.3051` (`[0.2811, 0.3504]`) |
| `precision_at_1ff` | `0.9078` (`[0.8717, 0.9542]`) | `0.9134` (`[0.8674, 0.9581]`) | `0.9324` (`[0.8889, 0.9613]`) | `0.9293` (`[0.8850, 0.9583]`) |
| `realized_ff_per_doc_at_1ff` | `1.0833` (`[0.3333, 2.0417]`) | `1.2083` (`[0.3750, 2.3750]`) | `1.0417` (`[0.5000, 1.7500]`) | `1.0833` (`[0.5417, 1.7917]`) |
| `pr_auc` | `0.8001` (`[0.7612, 0.8560]`) | `0.7987` (`[0.7710, 0.8402]`) | `0.8187` (`[0.7914, 0.8503]`) | `0.8187` (`[0.7909, 0.8506]`) |
| `roc_auc` | `0.8078` (`[0.7908, 0.8314]`) | `0.8047` (`[0.7860, 0.8271]`) | `0.8190` (`[0.7951, 0.8416]`) | `0.8182` (`[0.7941, 0.8407]`) |
| `tp_at_r50` / `fp_at_r50` | `559` / `110` | `559` / `108` | `554` / `94` | `561` / `93` |
| `tp_at_1ff` / `fp_at_1ff` | `256` / `26` | `306` / `29` | `345` / `25` | `342` / `26` |

### `MV-113` Multi-Seed (`K = 3`) & Document-Context Arms (`full_denominator`)

| Metric | `mv113_multiseed_missing_large_ens3_oof` | `mv113_multiseed_missing_large_ens3_cal_oof` | `hybrid_mv113_ens3_cooc_oof` | `hybrid_mv113_ens3_cooc_docctx_oof` | `hybrid_mv101_s1_cooc_docctx_oof` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8487` (`[0.8027, 0.8989]`) | `0.8556` (`[0.8169, 0.8966]`) | `0.8596` (`[0.8314, 0.8869]`) | `0.8472` (`[0.8091, 0.8783]`) | `0.8449` (`[0.8116, 0.8691]`) |
| `recall_at_r50` | `0.5004` (`[0.4535, 0.5548]`) | `0.5022` (`[0.4640, 0.5460]`) | `0.4969` (`[0.4671, 0.5533]`) | `0.4996` (`[0.4695, 0.5460]`) | `0.5004` (`[0.4697, 0.5451]`) |
| `unperturbed_ff_per_doc_at_r50` | `4.1667` (`[1.8750, 7.2500]`) | `3.9583` (`[1.7500, 7.0000]`) | `3.7917` (`[1.9156, 6.2917]`) | `4.2083` (`[2.2500, 6.8750]`) | `4.2917` (`[2.3333, 6.8760]`) |
| `recall_at_1ff` | `0.2516` (`[0.2154, 0.3107]`) | `0.2400` (`[0.1838, 0.3000]`) | `0.2917` (`[0.2541, 0.3405]`) | `0.2721` (`[0.2118, 0.3276]`) | `0.2774` (`[0.2260, 0.3269]`) |
| `precision_at_1ff` | `0.9186` (`[0.8815, 0.9482]`) | `0.8967` (`[0.8311, 0.9635]`) | `0.9316` (`[0.8901, 0.9598]`) | `0.9104` (`[0.8565, 0.9539]`) | `0.9174` (`[0.8660, 0.9586]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.4583, 1.7500]`) | `1.2917` (`[0.2917, 2.7500]`) | `1.0000` (`[0.4583, 1.7083]`) | `1.2500` (`[0.4167, 2.3333]`) | `1.1667` (`[0.3750, 2.2083]`) |
| `pr_auc` | `0.8104` (`[0.7706, 0.8619]`) | `0.8005` (`[0.7645, 0.8451]`) | `0.8191` (`[0.7905, 0.8526]`) | `0.8209` (`[0.7971, 0.8514]`) | `0.8205` (`[0.7980, 0.8501]`) |
| `roc_auc` | `0.8165` (`[0.8024, 0.8385]`) | `0.8100` (`[0.7925, 0.8310]`) | `0.8202` (`[0.7971, 0.8423]`) | `0.8241` (`[0.8000, 0.8450]`) | `0.8229` (`[0.7976, 0.8445]`) |
| `tp_at_r50` / `fp_at_r50` | `561` / `100` | `563` / `95` | `557` / `91` | `560` / `101` | `561` / `103` |
| `tp_at_1ff` / `fp_at_1ff` | `282` / `25` | `269` / `31` | `327` / `24` | `305` / `30` | `311` / `28` |

### Paired Deltas (`full_denominator`, 24 Docs, 2,000 Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) | `delta_precision_at_r50` (95% CI) |
| --- | ---: | ---: | ---: |
| `mv113_multiseed_missing_large_ens3_cal_oof` − `hybrid_oof` | `-0.0121` (`[-0.0311, +0.0133]`) | `-0.0303` (`[-0.1098, +0.0310]`) | `+0.0200` (`[-0.0097, +0.0586]`) |
| `mv113_multiseed_missing_large_ens3_cal_oof` − `mv101_mv84_init_missing_large_cal_oof` | `+0.0018` (`[-0.0079, +0.0103]`) | `-0.0330` (`[-0.0505, -0.0149]`) | **`+0.0175`** (`[+0.0090, +0.0273]`) |
| `mv113_multiseed_missing_large_ens3_cal_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `-0.0182` (`[-0.0348, +0.0007]`) | `-0.0678` (`[-0.1315, -0.0152]`) | `+0.0007` (`[-0.0193, +0.0297]`) |
| `hybrid_mv113_ens3_cooc_oof` − `hybrid_oof` | `+0.0065` (`[-0.0006, +0.0170]`) | `+0.0214` (`[-0.0140, +0.0510]`) | **`+0.0240`** (`[+0.0008, +0.0513]`) |
| `hybrid_mv113_ens3_cooc_oof` − `mv101_mv84_init_missing_large_cal_oof` | **`+0.0204`** (`[+0.0066, +0.0285]`) | `+0.0187` (`[-0.0085, +0.0640]`) | `+0.0215` (`[-0.0029, +0.0410]`) |
| `hybrid_mv113_ens3_cooc_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `+0.0004` (`[-0.0026, +0.0034]`) | `-0.0161` (`[-0.0377, +0.0061]`) | `+0.0046` (`[-0.0040, +0.0192]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `hybrid_oof` | `+0.0082` (`[-0.0023, +0.0217]`) | `+0.0018` (`[-0.0842, +0.0602]`) | `+0.0116` (`[-0.0151, +0.0387]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `mv101_mv84_init_missing_large_cal_oof` | **`+0.0222`** (`[+0.0061, +0.0332]`) | `-0.0009` (`[-0.0390, +0.0422]`) | `+0.0091` (`[-0.0178, +0.0284]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `+0.0021` (`[-0.0077, +0.0132]`) | `-0.0357` (`[-0.1062, +0.0152]`) | `-0.0077` (`[-0.0268, +0.0112]`) |
| `hybrid_mv101_s1_cooc_docctx_oof` − `hybrid_oof` | `+0.0078` (`[-0.0018, +0.0202]`) | `+0.0071` (`[-0.0709, +0.0599]`) | `+0.0093` (`[-0.0150, +0.0304]`) |
| `hybrid_mv101_s1_cooc_docctx_oof` − `mv101_mv84_init_missing_large_cal_oof` | **`+0.0218`** (`[+0.0041, +0.0338]`) | `+0.0045` (`[-0.0308, +0.0488]`) | `+0.0068` (`[-0.0211, +0.0278]`) |
| `hybrid_mv101_s1_cooc_docctx_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `+0.0017` (`[-0.0075, +0.0128]`) | `-0.0303` (`[-0.0925, +0.0144]`) | `-0.0101` (`[-0.0268, +0.0026]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `hybrid_mv113_ens3_cooc_oof` | `+0.0017` (`[-0.0078, +0.0136]`) | `-0.0196` (`[-0.0814, +0.0255]`) | `-0.0124` (`[-0.0310, -0.0019]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `hybrid_mv101_s1_cooc_docctx_oof` | `+0.0004` (`[-0.0017, +0.0028]`) | `-0.0054` (`[-0.0198, +0.0056]`) | `+0.0023` (`[-0.0058, +0.0132]`) |

---

## Length-Gated Subset Metrics (`len_gated_ge8`: 206 Sections / 1,648 Pairs, 883 Pos + 765 Neg)

All `len_gated_ge8` metrics across all `15` arms had `valid_draws = 2,000 / 2,000`.

### Parity-Locked Baselines (`MV-91`, `MV-93`, `MV-98`)

| Metric | `length_base_rate` | `mv84_move_cooc` | `bge_topic` | `hybrid_oof` | `mv98_trained_modernbert_base` | `mv98_hybrid_trained_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8346` (`[0.8072, 0.8708]`) | `0.8438` (`[0.8238, 0.8612]`) | `0.8415` (`[0.8152, 0.8766]`) | `0.8535` (`[0.8309, 0.8693]`) | `0.7710` (`[0.7011, 0.8656]`) | `0.8831` (`[0.8563, 0.9121]`) |
| `recall_at_r50` | `0.5028` (`[0.4598, 0.5784]`) | `0.5017` (`[0.4569, 0.5970]`) | `0.5051` (`[0.4629, 0.5735]`) | `0.4949` (`[0.4485, 0.5800]`) | `0.4994` (`[0.4290, 0.6304]`) | `0.4960` (`[0.4443, 0.5804]`) |
| `unperturbed_ff_per_doc_at_r50` | `3.6667` (`[1.5417, 6.4177]`) | `3.4167` (`[1.8333, 5.2500]`) | `3.5000` (`[1.4583, 6.1260]`) | `3.1250` (`[1.6250, 4.8750]`) | `5.4583` (`[2.1240, 10.5417]`) | `2.4167` (`[1.1667, 3.9583]`) |
| `recall_at_1ff` | `0.3058` (`[0.2656, 0.3730]`) | `0.3284` (`[0.2931, 0.3993]`) | `0.3364` (`[0.2985, 0.3746]`) | `0.3862` (`[0.3396, 0.4426]`) | `0.1461` (`[0.0830, 0.2495]`) | `0.3930` (`[0.3442, 0.4559]`) |
| `precision_at_1ff` | `0.9060` (`[0.8562, 0.9505]`) | `0.9091` (`[0.8632, 0.9507]`) | `0.9167` (`[0.8812, 0.9528]`) | `0.9266` (`[0.9055, 0.9483]`) | `0.8269` (`[0.7546, 0.9327]`) | `0.9253` (`[0.8902, 0.9580]`) |
| `realized_ff_per_doc_at_1ff` | `1.1667` (`[0.4167, 2.2917]`) | `1.2083` (`[0.5417, 2.1260]`) | `1.1250` (`[0.4167, 2.0417]`) | `1.1250` (`[0.4583, 1.8760]`) | `1.1250` (`[0.2917, 2.4167]`) | `1.1667` (`[0.4583, 2.1250]`) |
| `pr_auc` | `0.7958` (`[0.7554, 0.8512]`) | `0.8322` (`[0.8060, 0.8664]`) | `0.8116` (`[0.7804, 0.8592]`) | `0.8386` (`[0.8152, 0.8708]`) | `0.7554` (`[0.6915, 0.8481]`) | `0.8443` (`[0.8214, 0.8785]`) |
| `roc_auc` | `0.7647` (`[0.7398, 0.8000]`) | `0.8048` (`[0.7799, 0.8272]`) | `0.7752` (`[0.7500, 0.8096]`) | `0.8056` (`[0.7830, 0.8274]`) | `0.7488` (`[0.7167, 0.7980]`) | `0.8095` (`[0.7877, 0.8343]`) |
| `tp_at_r50` / `fp_at_r50` | `444` / `88` | `443` / `82` | `446` / `84` | `437` / `75` | `441` / `131` | `438` / `58` |
| `tp_at_1ff` / `fp_at_1ff` | `270` / `28` | `290` / `29` | `297` / `27` | `341` / `27` | `129` / `27` | `347` / `28` |

### Parity-Locked `MV-101` Baselines (`len_gated_ge8`)

| Metric | `mv101_mv84_init_missing_large` | `mv101_mv84_init_missing_large_cal_oof` | `mv101_hybrid_mv84_large_cooc_oof` | `mv101_hybrid_mv84_large_mv98_cooc_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8693` (`[0.8295, 0.9120]`) | `0.8532` (`[0.8145, 0.8969]`) | `0.8762` (`[0.8497, 0.9000]`) | `0.8822` (`[0.8599, 0.9021]`) |
| `recall_at_r50` | `0.4972` (`[0.4606, 0.5666]`) | `0.4938` (`[0.4617, 0.5488]`) | `0.4972` (`[0.4702, 0.5572]`) | `0.5006` (`[0.4710, 0.5537]`) |
| `unperturbed_ff_per_doc_at_r50` | `2.7500` (`[1.2500, 4.7927]`) | `3.1250` (`[1.3323, 5.5417]`) | `2.5833` (`[1.2083, 4.2094]`) | `2.4583` (`[1.2083, 3.9583]`) |
| `recall_at_1ff` | `0.3058` (`[0.2619, 0.3762]`) | `0.3454` (`[0.3008, 0.4199]`) | `0.3873` (`[0.3535, 0.4406]`) | `0.3975` (`[0.3609, 0.4569]`) |
| `precision_at_1ff` | `0.8970` (`[0.8456, 0.9583]`) | `0.9215` (`[0.8759, 0.9739]`) | `0.9370` (`[0.9045, 0.9590]`) | `0.9286` (`[0.8978, 0.9538]`) |
| `realized_ff_per_doc_at_1ff` | `1.2917` (`[0.3333, 2.7083]`) | `1.0833` (`[0.2083, 2.2927]`) | `0.9583` (`[0.4583, 1.6250]`) | `1.1250` (`[0.5000, 1.9583]`) |
| `pr_auc` | `0.8348` (`[0.7952, 0.8890]`) | `0.8352` (`[0.8105, 0.8774]`) | `0.8472` (`[0.8262, 0.8804]`) | `0.8472` (`[0.8268, 0.8801]`) |
| `roc_auc` | `0.8041` (`[0.7852, 0.8329]`) | `0.7963` (`[0.7809, 0.8194]`) | `0.8108` (`[0.7913, 0.8348]`) | `0.8101` (`[0.7897, 0.8349]`) |
| `tp_at_r50` / `fp_at_r50` | `439` / `66` | `436` / `75` | `439` / `62` | `442` / `59` |
| `tp_at_1ff` / `fp_at_1ff` | `270` / `31` | `305` / `26` | `342` / `23` | `351` / `27` |

### `MV-113` Multi-Seed (`K = 3`) & Document-Context Arms (`len_gated_ge8`)

| Metric | `mv113_multiseed_missing_large_ens3_oof` | `mv113_multiseed_missing_large_ens3_cal_oof` | `hybrid_mv113_ens3_cooc_oof` | `hybrid_mv113_ens3_cooc_docctx_oof` | `hybrid_mv101_s1_cooc_docctx_oof` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8848` (`[0.8439, 0.9263]`) | `0.8805` (`[0.8430, 0.9181]`) | `0.8855` (`[0.8544, 0.9155]`) | `0.8703` (`[0.8358, 0.9027]`) | `0.8644` (`[0.8320, 0.8929]`) |
| `recall_at_r50` | `0.4960` (`[0.4623, 0.5578]`) | `0.5006` (`[0.4611, 0.5569]`) | `0.4994` (`[0.4712, 0.5667]`) | `0.4938` (`[0.4695, 0.5455]`) | `0.4983` (`[0.4780, 0.5450]`) |
| `unperturbed_ff_per_doc_at_r50` | `2.3750` (`[1.0417, 4.1667]`) | `2.5000` (`[1.0000, 4.5417]`) | `2.3750` (`[1.0417, 4.0833]`) | `2.7083` (`[1.2917, 4.5833]`) | `2.8750` (`[1.4573, 4.7500]`) |
| `recall_at_1ff` | `0.3352` (`[0.3008, 0.4047]`) | `0.3148` (`[0.2537, 0.4079]`) | `0.3805` (`[0.3521, 0.4312]`) | `0.3318` (`[0.2884, 0.3970]`) | `0.3477` (`[0.3114, 0.3996]`) |
| `precision_at_1ff` | `0.9221` (`[0.8954, 0.9547]`) | `0.9115` (`[0.8494, 0.9745]`) | `0.9307` (`[0.9019, 0.9523]`) | `0.9214` (`[0.8588, 0.9737]`) | `0.9192` (`[0.8645, 0.9665]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.4167, 1.8760]`) | `1.1250` (`[0.2500, 2.4583]`) | `1.0417` (`[0.5000, 1.7083]`) | `1.0417` (`[0.2500, 2.3750]`) | `1.1250` (`[0.3333, 2.3333]`) |
| `pr_auc` | `0.8421` (`[0.8035, 0.8942]`) | `0.8370` (`[0.8049, 0.8796]`) | `0.8482` (`[0.8255, 0.8821]`) | `0.8478` (`[0.8241, 0.8820]`) | `0.8473` (`[0.8248, 0.8809]`) |
| `roc_auc` | `0.8130` (`[0.7974, 0.8392]`) | `0.8019` (`[0.7835, 0.8265]`) | `0.8122` (`[0.7924, 0.8359]`) | `0.8150` (`[0.7940, 0.8375]`) | `0.8138` (`[0.7917, 0.8373]`) |
| `tp_at_r50` / `fp_at_r50` | `438` / `57` | `442` / `60` | `441` / `57` | `436` / `65` | `440` / `69` |
| `tp_at_1ff` / `fp_at_1ff` | `296` / `25` | `278` / `27` | `336` / `25` | `293` / `25` | `307` / `27` |

### Paired Deltas (`len_gated_ge8`, 24 Docs, 2,000 Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) | `delta_precision_at_r50` (95% CI) |
| --- | ---: | ---: | ---: |
| `mv113_multiseed_missing_large_ens3_cal_oof` − `hybrid_oof` | `-0.0016` (`[-0.0227, +0.0220]`) | `-0.0713` (`[-0.1652, +0.0450]`) | `+0.0270` (`[-0.0123, +0.0701]`) |
| `mv113_multiseed_missing_large_ens3_cal_oof` − `mv101_mv84_init_missing_large_cal_oof` | `+0.0018` (`[-0.0104, +0.0118]`) | `-0.0306` (`[-0.0603, -0.0046]`) | **`+0.0272`** (`[+0.0132, +0.0421]`) |
| `mv113_multiseed_missing_large_ens3_cal_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `-0.0102` (`[-0.0280, +0.0067]`) | `-0.0725` (`[-0.1398, +0.0093]`) | `+0.0042` (`[-0.0127, +0.0268]`) |
| `hybrid_mv113_ens3_cooc_oof` − `hybrid_oof` | **`+0.0097`** (`[+0.0018, +0.0200]`) | `-0.0057` (`[-0.0446, +0.0430]`) | `+0.0320` (`[-0.0007, +0.0661]`) |
| `hybrid_mv113_ens3_cooc_oof` − `mv101_mv84_init_missing_large_cal_oof` | **`+0.0130`** (`[+0.0003, +0.0207]`) | `+0.0351` (`[-0.0160, +0.0775]`) | **`+0.0323`** (`[+0.0124, +0.0478]`) |
| `hybrid_mv113_ens3_cooc_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `+0.0010` (`[-0.0025, +0.0041]`) | `-0.0068` (`[-0.0212, +0.0083]`) | `+0.0093` (`[-0.0004, +0.0230]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `hybrid_oof` | `+0.0092` (`[-0.0035, +0.0209]`) | `-0.0544` (`[-0.1292, +0.0426]`) | `+0.0167` (`[-0.0172, +0.0489]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `mv101_mv84_init_missing_large_cal_oof` | `+0.0126` (`[-0.0014, +0.0233]`) | `-0.0136` (`[-0.0586, +0.0177]`) | `+0.0170` (`[-0.0084, +0.0382]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `+0.0006` (`[-0.0102, +0.0100]`) | `-0.0555` (`[-0.1156, +0.0154]`) | `-0.0060` (`[-0.0289, +0.0162]`) |
| `hybrid_mv101_s1_cooc_docctx_oof` − `hybrid_oof` | `+0.0088` (`[-0.0015, +0.0189]`) | `-0.0385` (`[-0.1037, +0.0431]`) | `+0.0109` (`[-0.0216, +0.0399]`) |
| `hybrid_mv101_s1_cooc_docctx_oof` − `mv101_mv84_init_missing_large_cal_oof` | `+0.0121` (`[-0.0029, +0.0237]`) | `+0.0023` (`[-0.0524, +0.0404]`) | `+0.0112` (`[-0.0124, +0.0286]`) |
| `hybrid_mv101_s1_cooc_docctx_oof` − `mv101_hybrid_mv84_large_cooc_oof` | `+0.0001` (`[-0.0096, +0.0097]`) | `-0.0396` (`[-0.0957, +0.0181]`) | `-0.0118` (`[-0.0314, +0.0050]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `hybrid_mv113_ens3_cooc_oof` | `-0.0004` (`[-0.0096, +0.0089]`) | `-0.0487` (`[-0.0995, +0.0098]`) | `-0.0153` (`[-0.0358, -0.0018]`) |
| `hybrid_mv113_ens3_cooc_docctx_oof` − `hybrid_mv101_s1_cooc_docctx_oof` | `+0.0005` (`[-0.0033, +0.0035]`) | `-0.0159` (`[-0.0348, +0.0044]`) | **`+0.0058`** (`[+0.0007, +0.0138]`) |

---

## Per-Role Breakdown (All 8 Substantive Roles, `full_denominator`, 293 Sections, PR-AUC with 95% CI)

All `8` roles × `7` reported arms had `valid_draws = 2,000 / 2,000`.

| Role (`n_pos` / `n_neg`) | `hybrid_oof` | `mv101_mv84_init_missing_large_cal_oof` | `mv101_hybrid_mv84_large_cooc_oof` | `mv113_multiseed_missing_large_ens3_cal_oof` | `hybrid_mv113_ens3_cooc_oof` | `hybrid_mv113_ens3_cooc_docctx_oof` | `hybrid_mv101_s1_cooc_docctx_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` (`91` / `202`) | `0.4679` (`[0.3955, 0.5901]`) | `0.5350` (`[0.4671, 0.6810]`) | `0.5424` (`[0.4757, 0.6552]`) | `0.5898` (`[0.5257, 0.7160]`) | `0.5703` (`[0.4962, 0.6772]`) | **`0.5978`** (`[0.5242, 0.6866]`) | `0.5714` (`[0.4994, 0.6630]`) |
| `state_limitation_or_caveat` (`137` / `156`) | `0.6530` (`[0.5458, 0.7658]`) | `0.6717` (`[0.5282, 0.7700]`) | `0.6805` (`[0.5585, 0.7872]`) | `0.6892` (`[0.5424, 0.7980]`) | `0.6907` (`[0.5744, 0.7961]`) | **`0.6910`** (`[0.5761, 0.7770]`) | `0.6875` (`[0.5733, 0.7716]`) |
| `compare_or_contrast` (`58` / `235`) | **`0.5025`** (`[0.3214, 0.7395]`) | `0.3887` (`[0.2552, 0.6262]`) | `0.4827` (`[0.3201, 0.7220]`) | `0.4388` (`[0.2971, 0.6547]`) | `0.4839` (`[0.3204, 0.7182]`) | `0.4705` (`[0.2957, 0.7112]`) | `0.4676` (`[0.2938, 0.7117]`) |
| `define_or_classify` (`64` / `229`) | `0.3943` (`[0.2542, 0.6127]`) | `0.3366` (`[0.1902, 0.6016]`) | `0.3998` (`[0.2471, 0.6416]`) | `0.3550` (`[0.2082, 0.6093]`) | `0.4017` (`[0.2479, 0.6454]`) | `0.4008` (`[0.2392, 0.6505]`) | **`0.4067`** (`[0.2437, 0.6582]`) |
| `describe_method_or_procedure` (`107` / `186`) | `0.5574` (`[0.4121, 0.7372]`) | `0.5096` (`[0.4069, 0.7532]`) | `0.5518` (`[0.4271, 0.7683]`) | `0.5056` (`[0.3782, 0.7367]`) | `0.5449` (`[0.4172, 0.7628]`) | **`0.5619`** (`[0.4332, 0.7862]`) | `0.5590` (`[0.4289, 0.7817]`) |
| `report_finding_or_observation` (`260` / `33`) | `0.9493` (`[0.8930, 0.9780]`) | `0.9205` (`[0.8560, 0.9694]`) | `0.9508` (`[0.8950, 0.9832]`) | `0.9244` (`[0.8579, 0.9702]`) | `0.9499` (`[0.8904, 0.9823]`) | `0.9606` (`[0.9149, 0.9866]`) | **`0.9613`** (`[0.9146, 0.9874]`) |
| `explain_mechanism_or_cause` (`172` / `121`) | `0.7937` (`[0.6872, 0.8945]`) | `0.7666` (`[0.6626, 0.8975]`) | `0.7961` (`[0.6962, 0.9001]`) | `0.7786` (`[0.6860, 0.8990]`) | `0.7959` (`[0.7001, 0.8989]`) | `0.8012` (`[0.6987, 0.8998]`) | **`0.8030`** (`[0.6982, 0.9021]`) |
| `provide_background_or_context` (`232` / `61`) | `0.8826` (`[0.8367, 0.9611]`) | `0.8867` (`[0.8437, 0.9703]`) | **`0.9011`** (`[0.8559, 0.9678]`) | `0.8487` (`[0.7986, 0.9616]`) | `0.8948` (`[0.8487, 0.9654]`) | `0.8909` (`[0.8290, 0.9656]`) | `0.8983` (`[0.8388, 0.9680]`) |

---

## OOF Newton-IRLS & Per-Role Platt Convergence Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

### Per-Role OOF Platt Calibration (`mv113_multiseed_missing_large_ens3_cal_oof`, 5 Folds × 8 Roles = 40 Fits)

All `40 / 40` per-role Platt fits converged cleanly (`converged = true`, overall `max_grad_norm = 9.41e-13`, slopes in `[0.1732, 0.8047]`, intercepts in `[-0.8065, +1.0232]`):

| Role Index | Role | `converged` | Max `grad_norm` | Slope Range (5 Folds) | Intercept Range (5 Folds) |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | `propose_or_recommend` | `5 / 5` | `1.16e-13` | `[0.4100, 0.4556]` | `[-0.1071, +0.2980]` |
| 1 | `state_limitation_or_caveat` | `5 / 5` | `1.21e-14` | `[0.2518, 0.3443]` | `[-0.1489, +0.1005]` |
| 2 | `compare_or_contrast` | `5 / 5` | `1.48e-14` | `[0.3660, 0.5275]` | `[-0.3896, +0.4836]` |
| 3 | `define_or_classify` | `5 / 5` | `9.41e-13` | `[0.2150, 0.3276]` | `[-0.8065, -0.1242]` |
| 4 | `describe_method_or_procedure` | `5 / 5` | `5.66e-15` | `[0.2301, 0.3091]` | `[-0.7701, -0.1191]` |
| 5 | `report_finding_or_observation` | `5 / 5` | `5.23e-13` | `[0.5898, 0.8047]` | `[+0.1008, +0.3131]` |
| 6 | `explain_mechanism_or_cause` | `5 / 5` | `7.49e-15` | `[0.2449, 0.2793]` | `[+0.0861, +0.2818]` |
| 7 | `provide_background_or_context` | `5 / 5` | `7.02e-14` | `[0.1732, 0.4185]` | `[+0.6627, +1.0232]` |

### `hybrid_mv113_ens3_cooc_oof` (2-Feature OOF L2 Logistic: `mv113_multiseed_missing_large_ens3_cal_oof`, `hybrid_oof`)

All `5 / 5` folds converged cleanly (`converged = true`, `max_grad_norm = 2.70e-14`):

| Fold | `converged` | `grad_norm` | `intercept` | `w_ens3_cal` | `w_hybrid_oof` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `1.65e-14` | `-0.0505` | `+0.6432` | `+0.8269` |
| 1 | `true` | `1.42e-14` | `-0.1145` | `+0.5295` | `+0.9813` |
| 2 | `true` | `1.84e-14` | `-0.0798` | `+0.6015` | `+0.8517` |
| 3 | `true` | `2.70e-14` | `-0.2389` | `+0.7088` | `+0.8559` |
| 4 | `true` | `1.89e-14` | `+0.0583` | `+0.6214` | `+0.8599` |

### `hybrid_mv113_ens3_cooc_docctx_oof` (8-Feature OOF L2 Logistic: `ens3_cal`, `hybrid_oof`, `mv98_base`, + 5 Zero-Leakage Document-Context Features)

All `5 / 5` folds converged cleanly (`converged = true`, `max_grad_norm = 5.18e-14`):

| Fold | `converged` | `grad_norm` | `intercept` | `w_ens3_cal` | `w_hybrid_oof` | `w_mv98_base` | `w_log1p_sents` | `w_norm_pos` | `w_other_mean` | `w_other_max` | `w_role_prior` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `true` | `1.70e-14` | `+0.0265` | `+0.5131` | `+0.9485` | `+0.0899` | `-0.1599` | `-0.0400` | `+0.6210` | `+0.0919` | `-0.4286` |
| 1 | `true` | `3.65e-14` | `-0.0585` | `+0.3724` | `+1.0932` | `+0.1709` | `-0.1561` | `-0.0509` | `+0.5360` | `+0.0936` | `-0.4178` |
| 2 | `true` | `5.18e-14` | `+0.0049` | `+0.4746` | `+1.0379` | `+0.0851` | `-0.2106` | `-0.0268` | `+0.6079` | `-0.0503` | `-0.4642` |
| 3 | `true` | `4.01e-14` | `-0.1714` | `+0.5984` | `+0.8313` | `+0.0140` | `-0.0629` | `-0.0227` | `+0.5063` | `-0.0073` | `-0.1782` |
| 4 | `true` | `1.93e-14` | `+0.1526` | `+0.4874` | `+0.7654` | `+0.0955` | `+0.0318` | `-0.0434` | `+0.7200` | `+0.0622` | `-0.2598` |

### `hybrid_mv101_s1_cooc_docctx_oof` (8-Feature OOF L2 Logistic: `mv101_s1_cal`, `hybrid_oof`, `mv98_base`, + 5 Zero-Leakage Document-Context Features)

All `5 / 5` folds converged cleanly (`converged = true`, `max_grad_norm = 3.91e-14`):

| Fold | `converged` | `grad_norm` | `intercept` | `w_mv101_s1_cal` | `w_hybrid_oof` | `w_mv98_base` | `w_log1p_sents` | `w_norm_pos` | `w_other_mean` | `w_other_max` | `w_role_prior` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `true` | `3.13e-14` | `+0.0254` | `+0.3827` | `+0.9972` | `+0.1458` | `-0.1657` | `-0.0460` | `+0.6185` | `+0.0832` | `-0.3878` |
| 1 | `true` | `2.79e-14` | `-0.0595` | `+0.3374` | `+1.1121` | `+0.1980` | `-0.1613` | `-0.0543` | `+0.5335` | `+0.0873` | `-0.4225` |
| 2 | `true` | `3.91e-14` | `+0.0035` | `+0.3403` | `+1.0925` | `+0.1391` | `-0.2175` | `-0.0299` | `+0.6013` | `-0.0542` | `-0.4223` |
| 3 | `true` | `2.38e-14` | `-0.1714` | `+0.4545` | `+0.8887` | `+0.0787` | `-0.0723` | `-0.0282` | `+0.4871` | `-0.0151` | `-0.1267` |
| 4 | `true` | `2.45e-14` | `+0.1514` | `+0.2953` | `+0.8545` | `+0.1739` | `+0.0084` | `-0.0463` | `+0.7073` | `+0.0554` | `-0.2106` |

**Interpretation:** Averaging `K = 3` doc-matched `MV-84`-initialized `ModernBERT-large` seeds (`s84001`, `s84002`, `s84003`) produces a modest standalone improvement before calibration (`mv113_multiseed_missing_large_ens3_oof` lifts `PR-AUC` from `0.8001` to `0.8104` on `full_denominator` and `0.8348` to `0.8421` on `len_gated_ge8`, with `P@R50 = 0.8487` / `0.8848` and `R@1FF = 0.2516` / `0.3352`), and after per-role OOF Platt calibration (`mv113_multiseed_missing_large_ens3_cal_oof`) raises `P@R50` over `mv101_mv84_init_missing_large_cal_oof` (`+0.0175` `[+0.0090, +0.0273]` on `full_denominator`, `+0.0272` `[+0.0132, +0.0421]` on `len_gated_ge8`) while lowering `R@1FF` (`-0.0330` `[-0.0505, -0.0149]`). Once combined with `hybrid_oof` (`hybrid_mv113_ens3_cooc_oof`), the multi-seed hybrid achieves the highest point `P@R50` (`0.8596` full / `0.8855` `len_gated_ge8`) and lowest `FF/doc@R50` (`3.7917` full / `2.3750` `len_gated_ge8`), but its paired deltas vs `mv101_hybrid_mv84_large_cooc_oof` are statistically indistinguishable from zero (`delta_pr_auc = +0.0004` `[-0.0026, +0.0034]`, `delta_recall_at_1ff = -0.0161` `[-0.0377, +0.0061]`). Adding the `5` zero-leakage document-context features plus `mv98_trained_modernbert_base` (`hybrid_mv113_ens3_cooc_docctx_oof` and `hybrid_mv101_s1_cooc_docctx_oof`) nudges point `PR-AUC` slightly upward on `full_denominator` (`0.8209` and `0.8205` vs `0.8187`, CIs straddling `0`) while significantly degrading `P@R50` relative to `hybrid_mv113_ens3_cooc_oof` (`-0.0124` `[-0.0310, -0.0019]` full, `-0.0153` `[-0.0358, -0.0018]` `len_gated_ge8`) and raising `FF/doc@R50` to `4.2083` / `4.2917`. Thus neither `K = 3` multi-seed ensembling nor document-context linear fusion rescues missing-move detection to the `G-05` bar (`<= 1.0` FF/doc at `R50`), even though both `K = 1` (`27.87 ms`) and `K = 3` (`85.13 ms`) clear the `100 ms/section` `LY-01` latency budget.

---

## Training, Leakage-Check & Truncation Summary (`fit_summary.json`)

- **Device & precision:** `cuda` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`), `bfloat16_autocast`, `gradient_checkpointing_train = true`.
- **Leakage & fold-match guards:** `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `mv101_s84001_parity_verified = true`; `mv84_ignored_head_keys = 20` per fit (`strict=True` encoder load).
- **Total wall time:** `8,855.07 s` (`2h28m` GPU execution wall under `gq` lease `648ce3e8ac`), `2` newly trained seeds (`s84002`, `s84003`) × `5` folds × `4` epochs (`10` fits, plus `s84001` reused verbatim from `MV-101`), `batch_size = 1`, `sections_per_update = 8`, `max_length = 4096`, `pos_weight = 1.0`.
- **Truncation totals (`max_length = 4096`):** `n_train_truncated_views = 0`, `n_eval_truncated_views = 0`, combined `n_truncated_views = 0`.

| Fold | `MV-84` Seed | Train Seed | `MV-84` Init Checkpoint | Train / Val Docs | Val Secs | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Train / Eval Trunc | Wall (s) |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | `84002` | `113002` | `fold-0/shared-s84002.safetensors` | `18` / `4` | `63` | `0.3963` | `0.2108` | `0.0851` | `0.0294` | `0` / `0` | `724.51` |
| 0 | `84003` | `113003` | `fold-0/shared-s84003.safetensors` | `18` / `4` | `63` | `0.4216` | `0.2304` | `0.1091` | `0.0437` | `0` / `0` | `677.29` |
| 1 | `84002` | `113012` | `fold-1/shared-s84002.safetensors` | `17` / `5` | `67` | `0.4087` | `0.2204` | `0.0972` | `0.0323` | `0` / `0` | `657.29` |
| 1 | `84003` | `113013` | `fold-1/shared-s84003.safetensors` | `17` / `5` | `67` | `0.4026` | `0.2187` | `0.0945` | `0.0302` | `0` / `0` | `646.75` |
| 2 | `84002` | `113022` | `fold-2/shared-s84002.safetensors` | `18` / `4` | `28` | `0.4019` | `0.2208` | `0.0946` | `0.0348` | `0` / `0` | `741.77` |
| 2 | `84003` | `113023` | `fold-2/shared-s84003.safetensors` | `18` / `4` | `28` | `0.4062` | `0.2218` | `0.0930` | `0.0303` | `0` / `0` | `874.03` |
| 3 | `84002` | `113032` | `fold-3/shared-s84002.safetensors` | `18` / `4` | `64` | `0.4058` | `0.2585` | `0.1427` | `0.0636` | `0` / `0` | `700.84` |
| 3 | `84003` | `113033` | `fold-3/shared-s84003.safetensors` | `18` / `4` | `64` | `0.3945` | `0.2268` | `0.1049` | `0.0415` | `0` / `0` | `1184.62` |
| 4 | `84002` | `113042` | `fold-4/shared-s84002.safetensors` | `17` / `5` | `71` | `0.4178` | `0.2308` | `0.1054` | `0.0371` | `0` / `0` | `1118.98` |
| 4 | `84003` | `113043` | `fold-4/shared-s84003.safetensors` | `17` / `5` | `71` | `0.4221` | `0.2313` | `0.0988` | `0.0351` | `0` / `0` | `1473.08` |

---

## `LY-01` Pure-Inference Latency Benchmark (`latency.json`)

> **VRAM note (D-034 Step-1 review minor #2):** `latency.json['peak_vram_mb']` (`5,315.25 MB`) measures the **`K = 3` simultaneous-resident pure-inference peak VRAM** (all `3` fold-0 `ModernBERT-large` seed models loaded concurrently on GPU for the `K = 3` ensemble pass, after freeing training/optimizer state and resetting CUDA peak memory stats).

| Field | Value |
| --- | ---: |
| `benchmark_id` | `LY-01` |
| `checkpoint_fold` | `0` |
| `device` / `card` | `cuda` / `NVIDIA GeForce RTX 3090` |
| `precision` / `batch_size` / `max_length` | `bfloat16_autocast` / `1` / `4096` |
| `pure_inference_vram_reset` / `gradient_checkpointing_disabled` | `true` / `true` |
| `timing_scope` | `gpu_forward_pass_with_h2d_copy_after_pretokenization` |
| `n_warmup` / `n_sections` | `10` / `293` |
| `k1_median_ms` | **`27.8709 ms`** (budget `<= 100.0 ms`) |
| `k1_p95_ms` | `43.7040 ms` |
| `k1_mean_ms` | `30.8943 ms` |
| `k1_pct_under_100ms` | `1.0000` (`293 / 293`) |
| `k3_median_ms` | **`85.1287 ms`** (budget `<= 100.0 ms`) |
| `k3_p95_ms` | `128.0796 ms` |
| `k3_mean_ms` | `92.6809 ms` |
| `k3_pct_under_100ms` | `0.7509` (`220 / 293`) |
| `peak_vram_mb` (`K = 3` simultaneous-resident pure inference) | `5,315.25 MB` (`5315.2490 MB`) |

---

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise check (`verify-freeze`) | `581fc4df41` | `cpu:2` | 2 | Exit `0` (`17s`), `ok = true`, strictly `['freeze.json']`, all `3` frozen Step 1 SHA-256 digests + `51` upstream raw-byte SHA-256 digests verified |
| Step 2 `fit` (`s84001` parity reuse + `s84002`/`s84003` 5-fold train + `LY-01`) | `648ce3e8ac` | `gpu.3090:1`, `cpu:4` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`; revised honestly twice via `gq revise 648ce3e8ac --remaining 55m` at 10:04 and 10:29) | 4 | Exit `0`, `2h28m` GPU run (`8,855.07 s` wall; peak `10.1 / 24 GB` GPU memory, `0.9` avg / `2.3` peak threads), `n_pairs = 2,344`, `n_truncated_views = 0`, `k1_median_ms = 27.8709 ms`, `k3_median_ms = 85.1287 ms`, `peak_vram_mb = 5,315.25 MB` |
| Step 2 `evaluate` | `d07b0f4afe` | `cpu:4` | 4 | Exit `0` (`46s`, `1.5` avg / `3.2` peak threads), `ok = true`, `parity_check.max_abs_diff = 0.0` (`344` fields), all `4` pre-registered verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_g05_multiseed_docctx_missing_rescue.py`: `3a72b075d47b0ff1a00de7e9a84368ecb2fe911697103ff3e12d5d2b09a8a956`
- `experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json`: `12ad37fce30e3a1703f9944ddc93439d0b7a58c043cb76468517999bf4514aa6`
- `docs/discovery/d112-g05-multiseed-docctx-missing-rescue-r313.md`: `be128c6b5059b6bbea4bba4fc044756becf1a68a0c89ee757edc8a128f46bc6d`
- `/work/embed-write/output/moves/mv113-r313/freeze.json`: `239d8d4f3f670c45de75da59d19adc7157fdd114b77f2b7e901c0ba1f677f998`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv113-r313/`, gitignored)

- `fit_summary.json`: `7af19ce09ce304fa185f0c14858142334add9996bf76d1d01deb39655a24a223`
- `latency.json`: `ad4f264dd444e84d8d6e16bfd2549255eaf2f4d16fc945281523abf148c90105`
- `oof_predictions.npz`: `fe4f0ef377cfa6f905fb5620a44235cc4671605b3e10100039e0a618e1a2f310`
- `results.json`: `e92234a9e4ab9f4309187aef5a02450befb45cd527bd9e8dc7c2f473cb296bb7`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_g05_multiseed_docctx_missing_rescue.py` remains CLI-only and unwired in product code until `G-05` passes.
- **No frozen files modified:** Zero edits to `experiments/d112_g05_multiseed_docctx_missing_rescue.py`, `experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json`, `tests/test_d112_g05_multiseed_docctx_missing_rescue.py`, `docs/discovery/d112-g05-multiseed-docctx-missing-rescue-r313.md`, `docs/todo*.md`, `docs/decisions.md`, any prior `experiments/*.py`, or `/work/embed-write/output/moves/mv113-r313/freeze.json`.
- **VRAM measurement scope:** `latency.json['peak_vram_mb']` (`5,315.25 MB`) reflects `K = 3` simultaneous-resident fold-0 models during pure inference (per D-034 Step-1 review minor #2); single-model `K = 1` peak inference VRAM was previously measured at `2,303.24 MB` in `MV-101`.
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; `$0.00` USD cloud spend; `0` expert/operator judgment; NOT a `G-05` pass; locked private `test_half` untouched; decides nothing for `MV-33`, `MV-43`, `MV-44`, or `MV-46`.
