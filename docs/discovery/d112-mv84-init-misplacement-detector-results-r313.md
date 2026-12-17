# MV-99 · D-112 Move-Initialized `ModernBERT-large` (`MV-84` `395M`, 5-Fold Doc-Held-Out CV) Cross-Paragraph Misplacement Detector: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised move-initialized cross-paragraph misplacement detector discovery (Round 193, D-112, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-mv84-init-misplacement-detector-r313.md`, `PR #1575`, merge `15663ccb3d63d27e9b2abd13f0573193decb50f3`) over `MV-91`/`MV-94`/`MV-97`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery documents / `5` verbatim folds). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All training, inference, latency benchmarking, and evaluation ran 100% locally and offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, **`$0.00` USD** cloud spend, `0` LLM requests, invariant I9) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, or freeze files.

- **Row & lane:** MV-99 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A501` (2026-12-16/17).
- **Base commit:** `15663ccb3d63d27e9b2abd13f0573193decb50f3` (Step 1 D-034 freeze merged via `PR #1575`).
- **Frozen module & preregistration (unmodified):**
  - `experiments/d112_mv84_init_misplacement_detector.py` (`sha256: 3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`)
  - `experiments/preregistration/d112_mv84_init_misplacement_detector.json` (`sha256: 0bda0a7dfbf107c074b3f5cbf487e60cb1753a505b2eef8c5232d5ff7bf7775e`)
  - `/work/embed-write/output/moves/mv99-r313/freeze.json` (`sha256: 5c610cd67cdcd39376180eb6ecf08f6cc37399cee13222ce37ea666524dcf08f`)
- **Model, initialization, hardware & spend:** Local `ModernBERT-large` (`395M`, `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`) encoder initialized per fold `k` from doc-matched `mv84-r313/fold-{k}/shared-s84001.safetensors` (`20` `heads.*` keys ignored, `strict=True` encoder load), `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`, `bfloat16` autocast), `5` doc-held-out folds × `4` epochs × `4` moves/section/epoch (`K = 1` seed/fold), **`$0.00` USD** cloud spend, `0` LLM requests.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `mv84_init = 84001`, `part_a_perturb = 91001`, `part_a_insert = 93001`, `train_fold = 99000..99004`, `boot = 99100`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv84_init_placement_g05_verdict` | **`beats_mv97_hybrid_and_gemma_below_g05_bar`** | None of the three `MV-99` arms clears the `G-05` operational bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`): best `precision_at_r50` is `0.4286` and lowest `unperturbed_ff_per_doc_at_r50` is `6.8333` (`hybrid_mv84_large_mv97_bge_oof`). However, BOTH `hybrid_mv84_large_bge_oof` and `hybrid_mv84_large_mv97_bge_oof` decisively beat BOTH `mv97_hybrid_trained_bge_oof` (`delta_pr_auc = +0.1913` `[+0.1475, +0.2566]` and `+0.2266` `[+0.1832, +0.2824]`, `ci_lo > 0.0`) AND `slow_gemma_score` (`delta_pr_auc = +0.1732` `[+0.1308, +0.2205]` and `+0.2085` `[+0.1741, +0.2489]`, `ci_lo > 0.0`). |
| `mv84_init_standalone_vs_base_verdict` | **`mv84_large_beats_mv97_base_and_bge`** | Standalone `mv84_init_modernbert_large` (`PR-AUC = 0.3733`) beats BOTH `mv97_trained_modernbert_base` (`delta_pr_auc = +0.2457`, 95% CI `[+0.1942, +0.3190]`, `ci_lo > 0.0`) AND `fast_bge_centred_loo` (`delta_pr_auc = +0.2042`, 95% CI `[+0.1657, +0.2563]`, `ci_lo > 0.0`) — and also beats both `mv97_hybrid_trained_bge_oof` (`+0.1068`) and `slow_gemma_score` (`+0.0887`). |
| `trained_latency_viability_verdict` | **`under_100ms_per_section`** | Live fold-0 CUDA pure-inference benchmark (`LY-01`, `NVIDIA GeForce RTX 3090`, `batch_size = 1`, `bfloat16` autocast) achieved finite `median_ms_per_section = 57.1911 ms <= 100.0 ms` (`84.15%` / `207` of `246` sections under `100 ms`, `p95 = 140.6024 ms`, `mean = 67.0107 ms`, `peak_vram_mb = 2,263.74 MB`). |

---

## Parity Verification & Denominator

- **Upstream parity check (`fast_bge_centred_loo` vs pinned `mv91-r313/results.json`, `mv94-r313/results.json`, `mv97-r313/results.json`; `slow_gemma_score` vs `mv94-r313/results.json`, `mv97-r313/results.json`; `mv97_trained_modernbert_base` and `mv97_hybrid_trained_bge_oof` vs `mv97-r313/results.json`):** `ok = true`, `56` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Exact denominator:** `5,208` items (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds).

---

## Primary Ranking & Operating-Point Metrics (All 7 Arms, 24 Docs, 2,000 Cluster Bootstrap Draws)

### Baselines (`MV-91`, `MV-94`, `MV-97`)

| Metric | `fast_bge_centred_loo` | `slow_gemma_score` | `mv97_trained_modernbert_base` | `mv97_hybrid_trained_bge_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0856, 0.1803]`) | `0.3388` (`[0.2422, 0.4021]`) | `0.1118` (`[0.0905, 0.1250]`) | `0.2276` (`[0.1848, 0.2596]`) |
| `recall_at_r50` | `0.4837` (`[0.3507, 0.6146]`) | `0.5081` (`[0.3861, 0.6357]`) | `0.4919` (`[0.2936, 0.6250]`) | `0.4959` (`[0.3585, 0.5793]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[18.6240, 43.2927]`) | `10.1667` (`[5.7917, 15.3354]`) | `40.0417` (`[13.4479, 72.2917]`) | `17.2500` (`[6.9583, 29.6250]`) |
| `recall_at_1ff` | `0.0732` (`[0.0404, 0.1212]`) | `0.1098` (`[0.0546, 0.1800]`) | `0.0366` (`[0.0000, 0.0631]`) | `0.0772` (`[0.0312, 0.1067]`) |
| `precision_at_1ff` | `0.4186` (`[0.2600, 0.5500]`) | `0.5094` (`[0.3225, 0.6170]`) | `0.2647` (`[0.0000, 0.3535]`)† | `0.4222` (`[0.2857, 0.5278]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5417, 1.6250]`) | `1.0833` (`[0.6250, 1.6667]`) | `1.0417` (`[0.1667, 2.2083]`) | `1.0833` (`[0.2500, 2.1250]`) |
| `pr_auc` | `0.1691` (`[0.1169, 0.2221]`) | `0.2846` (`[0.2042, 0.3678]`) | `0.1275` (`[0.0870, 0.1599]`) | `0.2665` (`[0.1966, 0.3284]`) |
| `roc_auc` | `0.7792` (`[0.7258, 0.8276]`) | `0.8088` (`[0.7535, 0.8623]`) | `0.7204` (`[0.6815, 0.7554]`) | `0.8600` (`[0.8288, 0.8887]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `125` / `244` | `121` / `961` | `122` / `414` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `27` / `26` | `9` / `25` | `19` / `26` |

### `MV-99` Move-Initialized `ModernBERT-large` (`395M`) & OOF Hybrids

| Metric | `mv84_init_modernbert_large` | `hybrid_mv84_large_bge_oof` | `hybrid_mv84_large_mv97_bge_oof` |
| --- | ---: | ---: | ---: |
| `precision_at_r50` | `0.3264` (`[0.2651, 0.4103]`) | `0.3636` (`[0.2924, 0.4527]`) | **`0.4286`** (`[0.3777, 0.4934]`) |
| `recall_at_r50` | `0.5122` (`[0.4556, 0.5805]`) | `0.4878` (`[0.4158, 0.5652]`) | `0.5000` (`[0.4210, 0.5566]`) |
| `unperturbed_ff_per_doc_at_r50` | `10.8333` (`[4.2500, 20.0854]`) | `8.7500` (`[3.8750, 15.6687]`) | **`6.8333`** (`[2.5823, 12.1260]`) |
| `recall_at_1ff` | `0.1545` (`[0.0979, 0.2109]`) | **`0.2439`** (`[0.1716, 0.3247]`) | `0.2317` (`[0.1463, 0.2902]`) |
| `precision_at_1ff` | `0.5758` (`[0.4655, 0.7097]`) | `0.6818` (`[0.5769, 0.8136]`) | **`0.6867`** (`[0.5658, 0.9114]`) |
| `realized_ff_per_doc_at_1ff` | `1.1667` (`[0.3750, 2.2500]`) | `1.1667` (`[0.3750, 2.2083]`) | `1.0833` (`[0.1250, 2.3760]`) |
| `pr_auc` | `0.3733` (`[0.3263, 0.4255]`) | `0.4578` (`[0.3889, 0.5241]`) | **`0.4931`** (`[0.4235, 0.5629]`) |
| `roc_auc` | `0.8740` (`[0.8522, 0.8960]`) | `0.9026` (`[0.8784, 0.9266]`) | **`0.9162`** (`[0.8940, 0.9373]`) |
| `tp_at_r50` / `fp_at_r50` | `126` / `260` | `120` / `210` | `123` / `164` |
| `tp_at_1ff` / `fp_at_1ff` | `38` / `28` | `60` / `28` | `57` / `26` |

† `mv97_trained_modernbert_base` `precision_at_1ff` had `valid_draws = 1,993` / `2,000` (all other metrics across all seven arms had `valid_draws = 2,000`).

---

## All 14 Paired Deltas (24 Docs, 2,000 Cluster Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv84_init_modernbert_large` − `fast_bge_centred_loo` | **`+0.2042`** (`[+0.1657, +0.2563]`) | `+0.0813` (`[0.0000, +0.1539]`) |
| `mv84_init_modernbert_large` − `slow_gemma_score` | **`+0.0887`** (`[+0.0242, +0.1644]`) | `+0.0447` (`[-0.0610, +0.1392]`) |
| `mv84_init_modernbert_large` − `mv97_trained_modernbert_base` | **`+0.2457`** (`[+0.1942, +0.3190]`) | **`+0.1179`** (`[+0.0635, +0.1768]`) |
| `mv84_init_modernbert_large` − `mv97_hybrid_trained_bge_oof` | **`+0.1068`** (`[+0.0616, +0.1736]`) | **`+0.0772`** (`[+0.0174, +0.1589]`) |
| `hybrid_mv84_large_bge_oof` − `fast_bge_centred_loo` | **`+0.2886`** (`[+0.2436, +0.3431]`) | **`+0.1707`** (`[+0.0927, +0.2538]`) |
| `hybrid_mv84_large_bge_oof` − `slow_gemma_score` | **`+0.1732`** (`[+0.1308, +0.2205]`) | **`+0.1341`** (`[+0.0532, +0.2284]`) |
| `hybrid_mv84_large_bge_oof` − `mv97_trained_modernbert_base` | **`+0.3302`** (`[+0.2482, +0.4190]`) | **`+0.2073`** (`[+0.1205, +0.3067]`) |
| `hybrid_mv84_large_bge_oof` − `mv97_hybrid_trained_bge_oof` | **`+0.1913`** (`[+0.1475, +0.2566]`) | **`+0.1667`** (`[+0.0828, +0.2804]`) |
| `hybrid_mv84_large_bge_oof` − `mv84_init_modernbert_large` | **`+0.0845`** (`[+0.0389, +0.1193]`) | **`+0.0894`** (`[+0.0346, +0.1546]`) |
| `hybrid_mv84_large_mv97_bge_oof` − `fast_bge_centred_loo` | **`+0.3240`** (`[+0.2733, +0.3763]`) | **`+0.1585`** (`[+0.0582, +0.2217]`) |
| `hybrid_mv84_large_mv97_bge_oof` − `slow_gemma_score` | **`+0.2085`** (`[+0.1741, +0.2489]`) | **`+0.1220`** (`[+0.0352, +0.1929]`) |
| `hybrid_mv84_large_mv97_bge_oof` − `mv97_trained_modernbert_base` | **`+0.3656`** (`[+0.2761, +0.4583]`) | **`+0.1951`** (`[+0.1000, +0.2755]`) |
| `hybrid_mv84_large_mv97_bge_oof` − `mv97_hybrid_trained_bge_oof` | **`+0.2266`** (`[+0.1832, +0.2824]`) | **`+0.1545`** (`[+0.0702, +0.2289]`) |
| `hybrid_mv84_large_mv97_bge_oof` − `hybrid_mv84_large_bge_oof` | **`+0.0353`** (`[+0.0073, +0.0655]`) | `-0.0122` (`[-0.0849, +0.0273]`) |

### OOF Newton-IRLS L2 Logistic Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

All `5` folds converged cleanly across both `MV-99` hybrids (`converged = true`, `grad_norm <= 1.60e-13`):

#### `hybrid_mv84_large_bge_oof` (2-feature: `bge_centred_loo`, `mv84_init_modernbert_large`)

| Fold | `converged` | `grad_norm` | `intercept` | `w_bge` | `w_mv84_large` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `9.95e-14` | `-4.3811` | `+0.9612` | `+1.2947` |
| 1 | `true` | `3.20e-14` | `-4.3356` | `+0.8052` | `+1.3443` |
| 2 | `true` | `9.81e-14` | `-4.1894` | `+0.8358` | `+1.2787` |
| 3 | `true` | `1.18e-14` | `-4.3579` | `+0.8063` | `+1.3060` |
| 4 | `true` | `1.60e-13` | `-4.4340` | `+0.8955` | `+1.3073` |

#### `hybrid_mv84_large_mv97_bge_oof` (3-feature: `bge_centred_loo`, `mv97_trained_modernbert_base`, `mv84_init_modernbert_large`)

| Fold | `converged` | `grad_norm` | `intercept` | `w_bge` | `w_mv97_base` | `w_mv84_large` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `true` | `2.15e-14` | `-4.6567` | `+1.1436` | `+0.7075` | `+1.1613` |
| 1 | `true` | `1.95e-14` | `-4.6073` | `+0.9958` | `+0.6815` | `+1.1819` |
| 2 | `true` | `1.12e-13` | `-4.3958` | `+0.9832` | `+0.6450` | `+1.1327` |
| 3 | `true` | `4.53e-14` | `-4.6303` | `+0.9793` | `+0.7094` | `+1.1358` |
| 4 | `true` | `3.55e-14` | `-4.6567` | `+1.0545` | `+0.6362` | `+1.1552` |

**Interpretation:** Initializing the cross-paragraph misplacement detector from `MV-84`'s doc-matched move-trained `ModernBERT-large` (`395M`) backbone with richer synthetic swaps (`4` moves/section/epoch) produces a large, statistically decisive jump over every prior baseline on the `5,208`-item denominator. Standalone `mv84_init_modernbert_large` reaches `PR-AUC = 0.3733` and `ROC-AUC = 0.8740` — tripling `mv97_trained_modernbert_base` (`0.1275`, `+0.2457` `[+0.1942, +0.3190]`) and surpassing both `fast_bge_centred_loo` (`0.1691`, `+0.2042`) and `slow_gemma_score` (`0.2846`, `+0.0887` `[+0.0242, +0.1644]`) without any LLM call. Strictly OOF fusion with document-mean-centred BGE-M3 (`hybrid_mv84_large_bge_oof`) lifts `PR-AUC` to `0.4578` (`ROC-AUC = 0.9026`) and more than doubles `recall_at_1ff` over `slow_gemma_score` (`0.2439` vs `0.1098`, `+0.1341` `[+0.0532, +0.2284]`, `precision_at_1ff = 0.6818`). Adding `MV-97`'s `ModernBERT-base` signal in `hybrid_mv84_large_mv97_bge_oof` yields a further statistically significant `PR-AUC` gain to `0.4931` (`+0.0353` `[+0.0073, +0.0655]`, `ROC-AUC = 0.9162`), cutting `unperturbed_ff_per_doc_at_r50` from `30.08` (BGE) and `10.17` (Gemma) down to `6.83` (`precision_at_r50 = 0.4286`, `recall_at_r50 = 0.5000`). Nevertheless, all `MV-99` arms remain below the `G-05` operational bar (`precision_at_r50 >= 0.70`, `unperturbed_ff_per_doc_at_r50 <= 1.0`), and `44` eval sections (`1,314` eval sentences) remain truncated at `max_length = 2048`.

---

## Training, Leakage-Check & Truncation Summary (`fit_summary.json`)

- **Device & precision:** `cuda` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=0`), `bfloat16_autocast`.
- **Leakage & fold-match guards:** `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true` across all `5` folds; `mv84_ignored_head_keys = 20` per fold (`strict=True` encoder load).
- **Total wall time:** `2,472.38 s` (`41m28s` gq wall), `5` folds × `4` epochs, `moves_per_section_per_epoch = 4`, `pos_weight = 20.0` (clamped at `pos_weight_max = 20.0` in all `5` folds).
- **Truncation totals (`max_length = 2048`):**
  - Training: `n_train_truncated_sections = 1,760`, `n_train_truncated_sentences = 52,442`
  - Evaluation: `n_eval_truncated_sections = 44`, `n_eval_truncated_sentences = 1,314`

| Fold | Seed | `MV-84` Init Checkpoint | Train / Val Docs | Val Secs | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Train Trunc (Sec / Sent) | Eval Trunc (Sec / Sent) | Wall (s) |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `99000` | `fold-0/shared-s84001.safetensors` | `18` / `5` | `54` | `1.3122` | `0.9428` | `0.6710` | `0.5191` | `380` / `11,298` | `6` / `182` | `575.11` |
| 1 | `99001` | `fold-1/shared-s84001.safetensors` | `18` / `5` | `69` | `1.3792` | `0.9953` | `0.7436` | `0.5666` | `300` / `9,595` | `14` / `354` | `461.02` |
| 2 | `99002` | `fold-2/shared-s84001.safetensors` | `18` / `5` | `25` | `1.4010` | `0.9148` | `0.5861` | `0.5018` | `340` / `9,427` | `10` / `368` | `606.69` |
| 3 | `99003` | `fold-3/shared-s84001.safetensors` | `19` / `4` | `59` | `1.4583` | `1.1360` | `0.7623` | `0.6240` | `360` / `11,498` | `8` / `161` | `382.93` |
| 4 | `99004` | `fold-4/shared-s84001.safetensors` | `19` / `4` | `39` | `1.2973` | `0.8760` | `0.5870` | `0.4124` | `380` / `10,624` | `6` / `249` | `442.30` |

---

## `LY-01` Pure-Inference Latency Benchmark (`latency.json`)

| Field | Value |
| --- | ---: |
| `benchmark_id` | `LY-01` |
| `checkpoint_fold` | `0` |
| `device` / `card` | `cuda` / `NVIDIA GeForce RTX 3090` |
| `precision` / `batch_size` | `bfloat16_autocast` / `1` |
| `pure_inference_mode` | `true` |
| `timing_scope` | `gpu_forward_pass_with_h2d_copy_after_pretokenization` |
| `n_warmup` / `n_sections` | `10` / `246` |
| `median_ms_per_section` | **`57.1911 ms`** (budget `<= 100.0 ms`) |
| `p95_ms_per_section` | `140.6024 ms` |
| `mean_ms_per_section` | `67.0107 ms` |
| `share_sections_under_100ms` | `0.8415` (`207 / 246`) |
| `peak_vram_mb` | `2,263.74 MB` (`2263.7388 MB`, inference-only after optimizer free + peak reset) |

---

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise check + `verify-freeze` | `7925eb5543` | `cpu:2` | 2 | Exit `0` (`10s`), `ok = true`, strictly `['freeze.json']`, all `3` frozen Step 1 SHA-256 digests + `31` upstream digests verified |
| Step 2 `fit` (5-fold train + OOF + `LY-01`) | `56c4924bde` | `gpu.3090:16GB`, `cpu:4` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=0`) | 4 | Exit `0`, `41m28s` (`2,472.38 s` wall, peak `10.3 / 16 GB` VRAM; revised honestly at 30m via `gq revise 56c4924bde --remaining 22m`), `n_items = 5,208`, `latency_median_ms = 57.19 ms` |
| Step 2 `evaluate` | `84f865e585` | `cpu:4` | 4 | Exit `0` (`15s`), `ok = true`, `parity_check.max_abs_diff = 0.0` (`56` fields), all `3` pre-registered verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
- `experiments/preregistration/d112_mv84_init_misplacement_detector.json`: `0bda0a7dfbf107c074b3f5cbf487e60cb1753a505b2eef8c5232d5ff7bf7775e`
- `/work/embed-write/output/moves/mv99-r313/freeze.json`: `5c610cd67cdcd39376180eb6ecf08f6cc37399cee13222ce37ea666524dcf08f`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv99-r313/`, gitignored)

- `fit_summary.json`: `2f590fe5bb50700dc7e2dc6bc29e6380d7713b2db53ba78f7d0207f559f7385f`
- `latency.json`: `307d9442816e77170f23a28b9eac2f80f59ea8f85e587d57099347007552c113`
- `oof_predictions.npz`: `b86a33b938ce32097cb9d230b1f3d2993a52a5cfe3cc980cee712a38974f97ea`
- `results.json`: `900bac15528aa33cf00e12cf5d704275f211478fa92f8db61647736e22369904`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv84_init_misplacement_detector.py` remains CLI-only and unwired in product code until `G-05` passes.
- **No frozen files modified:** Zero edits to `experiments/d112_mv84_init_misplacement_detector.py`, `experiments/preregistration/d112_mv84_init_misplacement_detector.json`, `docs/discovery/d112-mv84-init-misplacement-detector-r313.md`, `tests/`, `docs/todo*.md`, `docs/decisions.md`, or `/work/embed-write/output/moves/mv99-r313/freeze.json`.
- **Single-seed / fixed-truncation scope:** `fit` trained `K = 1` seed per fold (`4` epochs, `moves_per_section_per_epoch = 4`, `max_length = 2048`), with `44` eval sections (`1,314` eval sentences) truncated at `2,048` tokens; longer-context or multi-seed sweeps were out of scope for MV-99.
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; NOT a `G-05` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
