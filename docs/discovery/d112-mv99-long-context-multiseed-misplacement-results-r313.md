# MV-102 · D-112 Long-Context Zero-Truncation (`max_length = 4096` + Overlapping Paragraph-Aligned Windowing) & Multi-Seed (`K = 3` `MV-84` Seeds `s84001..s84003`) Move-Initialized `ModernBERT-large` Cross-Paragraph Misplacement Detector: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised long-context zero-truncation and multi-seed cross-paragraph misplacement detector discovery (Round 201, D-112, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-mv99-long-context-multiseed-misplacement-r313.md`, `PR #1583`, merge `c1506627645611a78f25e42203bfdf76f145b639`) over `MV-91`/`MV-94`/`MV-97`/`MV-99`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery documents / `5` verbatim folds). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All training, inference, latency benchmarking, and evaluation ran 100% locally and offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, **`$0.00` USD** cloud spend, `0` LLM requests, invariant I9) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, or freeze files.

- **Row & lane:** MV-102 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A508` (2026-12-17).
- **Base commit:** `c1506627645611a78f25e42203bfdf76f145b639` (Step 1 D-034 freeze merged via `PR #1583`).
- **Frozen module & preregistration (unmodified):**
  - `experiments/d112_mv99_long_context_multiseed_misplacement.py` (`sha256: 65312be4fa6a6fa33e9eb03c83440e333260fc5e17cf92895c4cb7b33df5c103`)
  - `experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json` (`sha256: 809ef09092a7e163d73c4d49667fc0e5eafb232004a7d65621627e8bfc6320f0`)
  - `/work/embed-write/output/moves/mv102-r313/freeze.json` (`sha256: 83117caf07e36226ebd72ad7a34139a22134b02f03cee6b3a5f21b267d3e71a0`)
- **Model, initialization, hardware & spend:** Local `ModernBERT-large` (`395M`, `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`) encoder initialized per `(fold, seed)` from doc-matched `mv84-r313/fold-{k}/shared-s{84001,84002,84003}.safetensors` (`20` `heads.*` keys ignored, `strict=True` encoder load across all `15` fits), `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=1`, `bfloat16_autocast`, `max_length = 4096` + deterministic overlapping paragraph-aligned windowing, `n_eval_truncated_sentences = 0`), `5` doc-held-out folds × `3` seeds × `4` epochs × `2` moves/section/epoch, **`$0.00` USD** cloud spend, `0` LLM requests.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `mv84_init = [84001, 84002, 84003]`, `part_a_perturb = 91001`, `part_a_insert = 93001`, `train = 102000..102004 / 102010..102014 / 102020..102024`, `boot = 102100`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv102_placement_g05_verdict` | **`no_gain_over_mv99_hybrid`** | None of the `4` `MV-102` arms clears the `G-05` operational bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`): best `precision_at_r50` is `0.4979` and lowest `unperturbed_ff_per_doc_at_r50` is `5.0833` (`hybrid_mv102_mv97_bge_oof`, `recall_at_r50 = 0.4919`; `hybrid_mv102_bge_oof` has `precision_at_r50 = 0.4642`, `recall_at_r50 = 0.5000`, `unperturbed_ff_per_doc_at_r50 = 5.9167`). Against `mv99_hybrid_mv84_large_mv97_bge_oof` (`PR-AUC = 0.4931`, `recall_at_1ff = 0.2317`), both `MV-102` hybrids have positive point estimates (`hybrid_mv102_bge_oof`: `delta_pr_auc = +0.0304` `[-0.0089, +0.0736]`, `delta_recall_at_1ff = +0.0325` `[-0.0338, +0.1127]`; `hybrid_mv102_mv97_bge_oof`: `delta_pr_auc = +0.0309` `[-0.0016, +0.0665]`, `delta_recall_at_1ff = +0.0285` `[-0.0368, +0.0913]`), but neither clears `ci_lo > 0.0` (falling `0.0016` short on `delta_pr_auc` for `hybrid_mv102_mv97_bge_oof`). Both hybrids do decisively beat `mv99_hybrid_mv84_large_bge_oof` (`delta_pr_auc = +0.0658` `[+0.0284, +0.1041]` and `+0.0662` `[+0.0298, +0.1045]`). |
| `mv102_longctx_multiseed_verdict` | **`longctx_or_multiseed_helps_alone`** | Multi-seed zero-truncation ensemble `mv102_longctx_large_ens3` (`PR-AUC = 0.4300`) significantly beats both `mv99_mv84_init_modernbert_large` (`delta_pr_auc = +0.0567`, 95% CI `[+0.0122, +0.1054]`, `ci_lo > 0.0`) and single-seed `mv102_longctx_large_s1` (`delta_pr_auc = +0.0429`, 95% CI `[+0.0205, +0.0886]`, `ci_lo > 0.0`), while single-seed `mv102_longctx_large_s1` (`2` moves/section/epoch vs `MV-99`'s `4`) did not clear `ci_lo > 0.0` on `delta_pr_auc` vs `mv99_mv84_init_modernbert_large` (`+0.0138`, 95% CI `[-0.0353, +0.0523]`, though `delta_recall_at_1ff = +0.0610` `[+0.0284, +0.0950]`). |
| `trained_latency_viability_verdict` | **`under_100ms_k1_and_k3`** | Live fold-0 CUDA pure-inference windowed benchmark (`LY-01`, `NVIDIA GeForce RTX 3090`, `batch_size = 1`, `bfloat16_autocast`, `246` sections including `2` windowed sections) achieved BOTH `k1_median_ms_per_section = 27.0427 ms <= 100.0 ms` (`97.56%` / `240` of `246` sections `< 100 ms`, `p95 = 71.4392 ms`, `mean = 34.3298 ms`) AND `k3_median_ms_per_section = 86.3081 ms <= 100.0 ms` (`71.54%` / `176` of `246` sections `< 100 ms`, `p95 = 215.6687 ms`, `mean = 106.4254 ms`), with pure-inference `peak_vram_mb = 5,359.21 MB`. |

---

## Parity Verification & Denominator

- **Upstream parity check (`fast_bge_centred_loo` vs pinned `mv91`, `mv94`, `mv97`, `mv99`; `slow_gemma_score` vs `mv94`, `mv97`, `mv99`; `mv97_trained_modernbert_base` and `mv97_hybrid_trained_bge_oof` vs `mv97`, `mv99`; all `3` `MV-99` arms vs `mv99-r313/results.json`):** `ok = true`, `112` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Exact denominator:** `5,208` items (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds), `n_eval_truncated_sentences = 0`, `n_eval_windowed_sections = 2`.

---

## Primary Ranking & Operating-Point Metrics (All 11 Arms, 24 Docs, 2,000 Cluster Bootstrap Draws)

### Baselines (`MV-91`, `MV-94`, `MV-97`)

| Metric | `fast_bge_centred_loo` | `slow_gemma_score` | `mv97_trained_modernbert_base` | `mv97_hybrid_trained_bge_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0894, 0.1827]`) | `0.3388` (`[0.2475, 0.4071]`) | `0.1118` (`[0.0909, 0.1244]`) | `0.2276` (`[0.1883, 0.2597]`) |
| `recall_at_r50` | `0.4837` (`[0.3586, 0.6092]`) | `0.5081` (`[0.3967, 0.6348]`) | `0.4919` (`[0.3077, 0.6194]`) | `0.4959` (`[0.3721, 0.5830]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[18.7490, 43.9177]`) | `10.1667` (`[5.7917, 15.4583]`) | `40.0417` (`[14.5406, 72.5917]`) | `17.2500` (`[7.1667, 29.9167]`) |
| `recall_at_1ff` | `0.0732` (`[0.0427, 0.1220]`) | `0.1098` (`[0.0586, 0.1813]`) | `0.0366` (`[0.0000, 0.0613]`) | `0.0772` (`[0.0359, 0.1067]`) |
| `precision_at_1ff` | `0.4186` (`[0.2778, 0.5610]`) | `0.5094` (`[0.3437, 0.6207]`) | `0.2647` (`[0.0000, 0.3529]`)† | `0.4222` (`[0.2962, 0.5279]`)‡ |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5417, 1.6250]`) | `1.0833` (`[0.6250, 1.6667]`) | `1.0417` (`[0.1667, 2.2083]`) | `1.0833` (`[0.3333, 2.1250]`) |
| `pr_auc` | `0.1691` (`[0.1195, 0.2254]`) | `0.2846` (`[0.2117, 0.3676]`) | `0.1275` (`[0.0891, 0.1576]`) | `0.2665` (`[0.2017, 0.3280]`) |
| `roc_auc` | `0.7792` (`[0.7313, 0.8261]`) | `0.8088` (`[0.7584, 0.8607]`) | `0.7204` (`[0.6820, 0.7543]`) | `0.8600` (`[0.8306, 0.8885]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `125` / `244` | `121` / `961` | `122` / `414` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `27` / `26` | `9` / `25` | `19` / `26` |

### Baselines (`MV-99`, `max_length = 2048`, `K = 1`)

| Metric | `mv99_mv84_init_modernbert_large` | `mv99_hybrid_mv84_large_bge_oof` | `mv99_hybrid_mv84_large_mv97_bge_oof` |
| --- | ---: | ---: | ---: |
| `precision_at_r50` | `0.3264` (`[0.2686, 0.4098]`) | `0.3636` (`[0.2947, 0.4534]`) | `0.4286` (`[0.3791, 0.4976]`) |
| `recall_at_r50` | `0.5122` (`[0.4561, 0.5775]`) | `0.4878` (`[0.4206, 0.5641]`) | `0.5000` (`[0.4262, 0.5573]`) |
| `unperturbed_ff_per_doc_at_r50` | `10.8333` (`[4.1250, 20.7104]`) | `8.7500` (`[3.8333, 16.2927]`) | `6.8333` (`[2.6250, 12.5021]`) |
| `recall_at_1ff` | `0.1545` (`[0.0994, 0.2062]`) | `0.2439` (`[0.1794, 0.3235]`) | `0.2317` (`[0.1538, 0.2922]`) |
| `precision_at_1ff` | `0.5758` (`[0.4727, 0.7083]`) | `0.6818` (`[0.5833, 0.8209]`) | `0.6867` (`[0.5696, 0.9020]`) |
| `realized_ff_per_doc_at_1ff` | `1.1667` (`[0.3750, 2.2917]`) | `1.1667` (`[0.3750, 2.2500]`) | `1.0833` (`[0.1250, 2.3333]`) |
| `pr_auc` | `0.3733` (`[0.3309, 0.4269]`) | `0.4578` (`[0.3959, 0.5234]`) | `0.4931` (`[0.4315, 0.5663]`) |
| `roc_auc` | `0.8740` (`[0.8507, 0.8967]`) | `0.9026` (`[0.8792, 0.9281]`) | `0.9162` (`[0.8944, 0.9377]`) |
| `tp_at_r50` / `fp_at_r50` | `126` / `260` | `120` / `210` | `123` / `164` |
| `tp_at_1ff` / `fp_at_1ff` | `38` / `28` | `60` / `28` | `57` / `26` |

### `MV-102` Long-Context Zero-Truncation (`max_length = 4096` + Windowing) & Multi-Seed (`K = 3`) Arms

| Metric | `mv102_longctx_large_s1` | `mv102_longctx_large_ens3` | `hybrid_mv102_bge_oof` | `hybrid_mv102_mv97_bge_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.3205` (`[0.2833, 0.3704]`) | `0.4039` (`[0.3603, 0.5029]`) | `0.4642` (`[0.3933, 0.5703]`) | **`0.4979`** (`[0.4137, 0.6190]`) |
| `recall_at_r50` | `0.4756` (`[0.3908, 0.5451]`) | `0.5041` (`[0.3951, 0.5896]`) | `0.5000` (`[0.4295, 0.5754]`) | `0.4919` (`[0.4201, 0.5622]`) |
| `unperturbed_ff_per_doc_at_r50` | `10.3333` (`[4.3333, 18.3344]`) | `7.6250` (`[2.3750, 14.2500]`) | `5.9167` (`[2.2500, 10.7094]`) | **`5.0833`** (`[1.7083, 9.4594]`) |
| `recall_at_1ff` | `0.2154` (`[0.1445, 0.2793]`) | `0.1911` (`[0.1234, 0.2500]`) | **`0.2642`** (`[0.2036, 0.3253]`) | `0.2602` (`[0.2039, 0.3021]`) |
| `precision_at_1ff` | `0.6795` (`[0.6111, 0.7407]`) | `0.6438` (`[0.5693, 0.7925]`) | `0.6701` (`[0.5645, 0.8209]`) | **`0.7033`** (`[0.6121, 0.8500]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.4167, 1.9167]`) | `1.0833` (`[0.2083, 2.2510]`) | `1.3333` (`[0.2917, 2.7500]`) | `1.1250` (`[0.2500, 2.3344]`) |
| `pr_auc` | `0.3871` (`[0.3394, 0.4232]`) | `0.4300` (`[0.3917, 0.4828]`) | `0.5236` (`[0.4677, 0.5884]`) | **`0.5240`** (`[0.4655, 0.5955]`) |
| `roc_auc` | `0.8684` (`[0.8421, 0.9003]`) | `0.8971` (`[0.8714, 0.9237]`) | `0.9199` (`[0.8959, 0.9431]`) | **`0.9232`** (`[0.8991, 0.9465]`) |
| `tp_at_r50` / `fp_at_r50` | `117` / `248` | `124` / `183` | `123` / `142` | `121` / `122` |
| `tp_at_1ff` / `fp_at_1ff` | `53` / `25` | `47` / `26` | `65` / `32` | `64` / `27` |

† `mv97_trained_modernbert_base` `precision_at_1ff` had `valid_draws = 1,994` / `2,000`.
‡ `mv97_hybrid_trained_bge_oof` `precision_at_1ff` had `valid_draws = 1,999` / `2,000`. All other metrics across all `11` arms and all `31` paired deltas had `valid_draws = 2,000`.

---

## All 31 Paired Deltas (24 Docs, 2,000 Cluster Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv102_longctx_large_s1` − `fast_bge_centred_loo` | **`+0.2180`** (`[+0.1629, +0.2728]`) | **`+0.1423`** (`[+0.0427, +0.2258]`) |
| `mv102_longctx_large_s1` − `slow_gemma_score` | **`+0.1026`** (`[+0.0197, +0.1693]`) | `+0.1057` (`[-0.0277, +0.2115]`) |
| `mv102_longctx_large_s1` − `mv97_trained_modernbert_base` | **`+0.2596`** (`[+0.2109, +0.3123]`) | **`+0.1789`** (`[+0.1238, +0.2374]`) |
| `mv102_longctx_large_s1` − `mv97_hybrid_trained_bge_oof` | **`+0.1206`** (`[+0.0530, +0.1891]`) | **`+0.1382`** (`[+0.0684, +0.2140]`) |
| `mv102_longctx_large_s1` − `mv99_mv84_init_modernbert_large` | `+0.0138` (`[-0.0353, +0.0523]`) | **`+0.0610`** (`[+0.0284, +0.0950]`) |
| `mv102_longctx_large_s1` − `mv99_hybrid_mv84_large_bge_oof` | `-0.0706` (`[-0.1325, -0.0227]`) | `-0.0285` (`[-0.1111, +0.0455]`) |
| `mv102_longctx_large_s1` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `-0.1060` (`[-0.1757, -0.0514]`) | `-0.0163` (`[-0.1061, +0.0699]`) |
| `mv102_longctx_large_ens3` − `fast_bge_centred_loo` | **`+0.2609`** (`[+0.2078, +0.3308]`) | **`+0.1179`** (`[+0.0155, +0.2009]`) |
| `mv102_longctx_large_ens3` − `slow_gemma_score` | **`+0.1454`** (`[+0.0796, +0.2146]`) | `+0.0813` (`[-0.0531, +0.1854]`) |
| `mv102_longctx_large_ens3` − `mv97_trained_modernbert_base` | **`+0.3025`** (`[+0.2450, +0.3796]`) | **`+0.1545`** (`[+0.1034, +0.2034]`) |
| `mv102_longctx_large_ens3` − `mv97_hybrid_trained_bge_oof` | **`+0.1635`** (`[+0.1027, +0.2506]`) | **`+0.1138`** (`[+0.0460, +0.1812]`) |
| `mv102_longctx_large_ens3` − `mv99_mv84_init_modernbert_large` | **`+0.0567`** (`[+0.0122, +0.1054]`) | `+0.0366` (`[0.0000, +0.0712]`) |
| `mv102_longctx_large_ens3` − `mv99_hybrid_mv84_large_bge_oof` | `-0.0278` (`[-0.0758, +0.0267]`) | `-0.0528` (`[-0.1437, +0.0264]`) |
| `mv102_longctx_large_ens3` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `-0.0631` (`[-0.1132, -0.0102]`) | `-0.0407` (`[-0.1321, +0.0455]`) |
| `hybrid_mv102_bge_oof` − `fast_bge_centred_loo` | **`+0.3544`** (`[+0.3009, +0.4192]`) | **`+0.1911`** (`[+0.1092, +0.2628]`) |
| `hybrid_mv102_bge_oof` − `slow_gemma_score` | **`+0.2390`** (`[+0.1889, +0.2961]`) | **`+0.1545`** (`[+0.0500, +0.2447]`) |
| `hybrid_mv102_bge_oof` − `mv97_trained_modernbert_base` | **`+0.3960`** (`[+0.3204, +0.4879]`) | **`+0.2276`** (`[+0.1676, +0.3000]`) |
| `hybrid_mv102_bge_oof` − `mv97_hybrid_trained_bge_oof` | **`+0.2571`** (`[+0.2023, +0.3372]`) | **`+0.1870`** (`[+0.1197, +0.2798]`) |
| `hybrid_mv102_bge_oof` − `mv99_mv84_init_modernbert_large` | **`+0.1503`** (`[+0.0967, +0.2007]`) | **`+0.1098`** (`[+0.0763, +0.1529]`) |
| `hybrid_mv102_bge_oof` − `mv99_hybrid_mv84_large_bge_oof` | **`+0.0658`** (`[+0.0284, +0.1041]`) | `+0.0203` (`[-0.0375, +0.0641]`) |
| `hybrid_mv102_bge_oof` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.0304` (`[-0.0089, +0.0736]`) | `+0.0325` (`[-0.0338, +0.1127]`) |
| `hybrid_mv102_mv97_bge_oof` − `fast_bge_centred_loo` | **`+0.3548`** (`[+0.3044, +0.4185]`) | **`+0.1870`** (`[+0.1050, +0.2474]`) |
| `hybrid_mv102_mv97_bge_oof` − `slow_gemma_score` | **`+0.2394`** (`[+0.1973, +0.2888]`) | **`+0.1504`** (`[+0.0441, +0.2311]`) |
| `hybrid_mv102_mv97_bge_oof` − `mv97_trained_modernbert_base` | **`+0.3964`** (`[+0.3189, +0.4941]`) | **`+0.2236`** (`[+0.1742, +0.2652]`) |
| `hybrid_mv102_mv97_bge_oof` − `mv97_hybrid_trained_bge_oof` | **`+0.2575`** (`[+0.2053, +0.3326]`) | **`+0.1829`** (`[+0.1278, +0.2429]`) |
| `hybrid_mv102_mv97_bge_oof` − `mv99_mv84_init_modernbert_large` | **`+0.1507`** (`[+0.0957, +0.2052]`) | **`+0.1057`** (`[+0.0733, +0.1280]`) |
| `hybrid_mv102_mv97_bge_oof` − `mv99_hybrid_mv84_large_bge_oof` | **`+0.0662`** (`[+0.0298, +0.1045]`) | `+0.0163` (`[-0.0593, +0.0698]`) |
| `hybrid_mv102_mv97_bge_oof` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.0309` (`[-0.0016, +0.0665]`) | `+0.0285` (`[-0.0368, +0.0913]`) |
| `mv102_longctx_large_ens3` − `mv102_longctx_large_s1` | **`+0.0429`** (`[+0.0205, +0.0886]`) | `-0.0244` (`[-0.0471, -0.0071]`) |
| `hybrid_mv102_bge_oof` − `mv102_longctx_large_ens3` | **`+0.0935`** (`[+0.0619, +0.1212]`) | **`+0.0732`** (`[+0.0249, +0.1317]`) |
| `hybrid_mv102_mv97_bge_oof` − `hybrid_mv102_bge_oof` | `+0.0004` (`[-0.0121, +0.0137]`) | `-0.0041` (`[-0.0455, +0.0198]`) |

---

## Stratified `> 2048` vs `<= 2048` Token Diagnostic (`MV-99` vs `MV-102`)

Comparing `MV-99` (`max_length = 2048`, `1,314` truncated eval sentences) against `MV-102` (`max_length = 4096` + overlapping windowing, `0` truncated eval sentences) split by whether the section exceeded `2,048` tokens:

| Stratum | `n_items` (`pos` / `neg` / `docs`) | Arm | `pr_auc` | `roc_auc` |
| --- | --- | --- | ---: | ---: |
| `exceeded_2048` (`> 2,048` tokens) | `1,524` (`22` / `1,502` / `11`) | `mv99_mv84_init_modernbert_large` | `0.2033` | `0.8177` |
| `exceeded_2048` (`> 2,048` tokens) | `1,524` (`22` / `1,502` / `11`) | `mv99_hybrid_mv84_large_mv97_bge_oof` | `0.2698` | `0.9027` |
| `exceeded_2048` (`> 2,048` tokens) | `1,524` (`22` / `1,502` / `11`) | `mv102_longctx_large_s1` | `0.2169` | `0.8898` |
| `exceeded_2048` (`> 2,048` tokens) | `1,524` (`22` / `1,502` / `11`) | `mv102_longctx_large_ens3` | `0.3480` | `0.9307` |
| `exceeded_2048` (`> 2,048` tokens) | `1,524` (`22` / `1,502` / `11`) | `hybrid_mv102_bge_oof` | **`0.4006`** | **`0.9430`** |
| `exceeded_2048` (`> 2,048` tokens) | `1,524` (`22` / `1,502` / `11`) | `hybrid_mv102_mv97_bge_oof` | `0.3661` | `0.9411` |
| `within_2048` (`<= 2,048` tokens) | `3,684` (`224` / `3,460` / `19`) | `mv99_mv84_init_modernbert_large` | `0.3986` | `0.8709` |
| `within_2048` (`<= 2,048` tokens) | `3,684` (`224` / `3,460` / `19`) | `mv99_hybrid_mv84_large_mv97_bge_oof` | `0.5147` | `0.9090` |
| `within_2048` (`<= 2,048` tokens) | `3,684` (`224` / `3,460` / `19`) | `mv102_longctx_large_s1` | `0.4055` | `0.8512` |
| `within_2048` (`<= 2,048` tokens) | `3,684` (`224` / `3,460` / `19`) | `mv102_longctx_large_ens3` | `0.4427` | `0.8799` |
| `within_2048` (`<= 2,048` tokens) | `3,684` (`224` / `3,460` / `19`) | `hybrid_mv102_bge_oof` | **`0.5416`** | `0.9101` |
| `within_2048` (`<= 2,048` tokens) | `3,684` (`224` / `3,460` / `19`) | `hybrid_mv102_mv97_bge_oof` | `0.5412` | **`0.9125`** |

| Stratified Delta | `exceeded_2048` (`> 2,048` tokens) | `within_2048` (`<= 2,048` tokens) |
| --- | ---: | ---: |
| `mv102_s1` − `mv99` (`pr_auc`) | `+0.0136` | `+0.0069` |
| `mv102_ens3` − `mv99` (`pr_auc`) | **`+0.1447`** | `+0.0441` |
| `mv102_s1` − `mv99` (`roc_auc`) | `+0.0721` | `-0.0197` |
| `mv102_ens3` − `mv99` (`roc_auc`) | **`+0.1130`** | `+0.0090` |
| `hybrid_mv102_mv97_bge` − `mv99_hybrid3` (`pr_auc`) | **`+0.0963`** | `+0.0265` |

### OOF Newton-IRLS L2 Logistic Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

All `5` folds converged cleanly across both `MV-102` hybrids (`converged = true`, `grad_norm <= 2.61e-13`):

#### `hybrid_mv102_bge_oof` (2-feature: `bge_centred_loo`, `mv102_longctx_large_ens3`)

| Fold | `converged` | `grad_norm` | `intercept` | `w_bge` | `w_mv102_ens3` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `7.19e-14` | `-4.6931` | `+0.9658` | `+1.5900` |
| 1 | `true` | `4.53e-14` | `-4.6354` | `+0.8164` | `+1.5838` |
| 2 | `true` | `2.61e-13` | `-4.4591` | `+0.8456` | `+1.5088` |
| 3 | `true` | `1.78e-14` | `-4.6853` | `+0.8151` | `+1.6094` |
| 4 | `true` | `4.47e-14` | `-4.7438` | `+0.8928` | `+1.5699` |

#### `hybrid_mv102_mv97_bge_oof` (3-feature: `bge_centred_loo`, `mv97_trained_modernbert_base`, `mv102_longctx_large_ens3`)

| Fold | `converged` | `grad_norm` | `intercept` | `w_bge` | `w_mv97_base` | `w_mv102_ens3` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `true` | `5.51e-14` | `-4.8031` | `+1.0840` | `+0.3743` | `+1.4489` |
| 1 | `true` | `1.87e-14` | `-4.7600` | `+0.9390` | `+0.3665` | `+1.4443` |
| 2 | `true` | `6.02e-14` | `-4.5379` | `+0.9304` | `+0.3046` | `+1.3931` |
| 3 | `true` | `5.77e-14` | `-4.8280` | `+0.9417` | `+0.4298` | `+1.4454` |
| 4 | `true` | `4.15e-14` | `-4.8514` | `+1.0037` | `+0.3591` | `+1.4372` |

**Interpretation:** Eliminating `MV-99`'s `2,048`-token truncation (`n_eval_truncated_sentences = 0`, `n_eval_windowed_sections = 2`) and ensembling `K = 3` doc-matched `MV-84` seeds (`s84001..s84003`) substantially strengthens standalone placement detection (`mv102_longctx_large_ens3` `PR-AUC = 0.4300`, `ROC-AUC = 0.8971`, `+0.0567` `[+0.0122, +0.1054]` over `mv99_mv84_init_modernbert_large`; `+0.0429` `[+0.0205, +0.0886]` over single-seed `mv102_longctx_large_s1`), with the largest gain concentrated on the previously truncated `> 2,048`-token stratum (`+0.1447` `PR-AUC` and `+0.1130` `ROC-AUC` standalone; `+0.0963` `PR-AUC` in 3-feature hybrid; `hybrid_mv102_bge_oof` reaches `0.4006` `PR-AUC` / `0.9430` `ROC-AUC` on `> 2,048`-token sections). In 2-feature OOF fusion with BGE-M3, `hybrid_mv102_bge_oof` (`PR-AUC = 0.5236`, `ROC-AUC = 0.9199`, `recall_at_1ff = 0.2642`) decisively beats `mv99_hybrid_mv84_large_bge_oof` (`+0.0658` `[+0.0284, +0.1041]`) and absorbs nearly all of `MV-97`'s incremental signal (`hybrid_mv102_mv97_bge_oof` − `hybrid_mv102_bge_oof` `delta_pr_auc = +0.0004` `[-0.0121, +0.0137]`, cutting `w_mv97_base` roughly in half relative to `MV-99`). At `50%` recall, `hybrid_mv102_mv97_bge_oof` reaches `precision_at_r50 = 0.4979` and `unperturbed_ff_per_doc_at_r50 = 5.0833` (and `precision_at_1ff = 0.7033` at `recall_at_1ff = 0.2602`). However, vs `mv99_hybrid_mv84_large_mv97_bge_oof`, the `+0.0309` `PR-AUC` gain (`[-0.0016, +0.0665]`) narrowly misses `ci_lo > 0.0`, and all arms remain below the `G-05` operational bar (`precision_at_r50 >= 0.70`, `unperturbed_ff_per_doc_at_r50 <= 1.0`).

---

## Training, Leakage-Check & Zero-Truncation Summary (`fit_summary.json`)

- **Device & precision:** `cuda` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`), `bfloat16_autocast`.
- **Leakage & fold-match guards:** `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true` across all `5` folds × `3` seeds (`15` fits); `mv84_ignored_head_keys = 20` per fit (`strict=True` encoder load).
- **Zero-truncation & windowing:** `n_eval_truncated_sentences = 0` across all `15` fits, `n_eval_windowed_sections = 2` (out of `246`), `n_eval_items_exceeded_2048 = 1,524` (out of `5,208`).
- **Total wall time:** `8,410.04 s` (`2h21m` gq runtime on GPU 1), `5` folds × `3` seeds × `4` epochs, `moves_per_section_per_epoch = 2`, `pos_weight = 20.0` (clamped at `pos_weight_max = 20.0` in all `15` fits).

| Fold | `MV-84` Seed | Train Seed | `MV-84` Init Checkpoint | Train / Val Docs | Val Secs | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Train Wind. Ex. | Eval Trunc Sent | Wall (s) |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `84001` | `102000` | `fold-0/shared-s84001.safetensors` | `18` / `5` | `54` | `1.2795` | `1.1344` | `0.7840` | `0.6025` | `24` | `0` | `461.89` |
| 0 | `84002` | `102010` | `fold-0/shared-s84002.safetensors` | `18` / `5` | `54` | `1.2925` | `1.1284` | `0.8018` | `0.6420` | `24` | `0` | `425.73` |
| 0 | `84003` | `102020` | `fold-0/shared-s84003.safetensors` | `18` / `5` | `54` | `1.2861` | `1.1355` | `0.8888` | `0.7214` | `24` | `0` | `447.72` |
| 1 | `84001` | `102001` | `fold-1/shared-s84001.safetensors` | `18` / `5` | `69` | `1.3564` | `1.1750` | `0.9384` | `0.7655` | `12` | `0` | `391.08` |
| 1 | `84002` | `102011` | `fold-1/shared-s84002.safetensors` | `18` / `5` | `69` | `1.3642` | `1.2275` | `0.9875` | `0.8276` | `12` | `0` | `381.96` |
| 1 | `84003` | `102021` | `fold-1/shared-s84003.safetensors` | `18` / `5` | `69` | `1.3489` | `1.2165` | `0.9912` | `0.8443` | `12` | `0` | `507.22` |
| 2 | `84001` | `102002` | `fold-2/shared-s84001.safetensors` | `18` / `5` | `25` | `1.3280` | `1.1141` | `0.7468` | `0.6613` | `12` | `0` | `812.26` |
| 2 | `84002` | `102012` | `fold-2/shared-s84002.safetensors` | `18` / `5` | `25` | `1.3256` | `1.1864` | `0.8721` | `0.7321` | `12` | `0` | `1,031.95` |
| 2 | `84003` | `102022` | `fold-2/shared-s84003.safetensors` | `18` / `5` | `25` | `1.3489` | `1.1160` | `0.7769` | `0.6164` | `12` | `0` | `813.50` |
| 3 | `84001` | `102003` | `fold-3/shared-s84001.safetensors` | `19` / `4` | `59` | `1.3766` | `1.2458` | `0.9588` | `0.7674` | `24` | `0` | `745.50` |
| 3 | `84002` | `102013` | `fold-3/shared-s84002.safetensors` | `19` / `4` | `59` | `1.3951` | `1.2107` | `0.9821` | `0.7600` | `24` | `0` | `480.21` |
| 3 | `84003` | `102023` | `fold-3/shared-s84003.safetensors` | `19` / `4` | `59` | `1.3825` | `1.1711` | `0.8376` | `0.6989` | `24` | `0` | `438.30` |
| 4 | `84001` | `102004` | `fold-4/shared-s84001.safetensors` | `19` / `4` | `39` | `1.2690` | `1.0469` | `0.7698` | `0.6116` | `24` | `0` | `454.43` |
| 4 | `84002` | `102014` | `fold-4/shared-s84002.safetensors` | `19` / `4` | `39` | `1.2614` | `1.0414` | `0.7873` | `0.6649` | `24` | `0` | `470.47` |
| 4 | `84003` | `102024` | `fold-4/shared-s84003.safetensors` | `19` / `4` | `39` | `1.2814` | `1.0658` | `0.7559` | `0.6136` | `24` | `0` | `500.37` |

---

## `LY-01` Pure-Inference Latency Benchmark (`latency.json`)

| Field | Value |
| --- | ---: |
| `benchmark_id` | `LY-01` |
| `checkpoint_fold` | `0` |
| `device` / `card` | `cuda` / `NVIDIA GeForce RTX 3090` |
| `precision` / `batch_size` | `bfloat16_autocast` / `1` |
| `pure_inference_mode` | `true` |
| `timing_scope` | `gpu_windowed_forward_pass_with_h2d_copy_after_pretokenization` |
| `n_warmup` / `n_sections` / `n_windowed_sections` | `10` / `246` / `2` |
| `k1_median_ms_per_section` | **`27.0427 ms`** (budget `<= 100.0 ms`) |
| `k1_p95_ms_per_section` | `71.4392 ms` |
| `k1_mean_ms_per_section` | `34.3298 ms` |
| `k1_share_sections_under_100ms` | `0.9756` (`240 / 246`) |
| `k3_median_ms_per_section` | **`86.3081 ms`** (budget `<= 100.0 ms`) |
| `k3_p95_ms_per_section` | `215.6687 ms` |
| `k3_mean_ms_per_section` | `106.4254 ms` |
| `k3_share_sections_under_100ms` | `0.7154` (`176 / 246`) |
| `peak_vram_mb` | `5,359.21 MB` (`5359.2090 MB`, inference-only after optimizer free + peak reset) |

---

## Compute Leases (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise check + `verify-freeze` | `a02d059dd1` | `cpu:2` | 2 | Exit `0` (`21s`), `ok = true`, strictly `['freeze.json']`, all `3` frozen Step 1 SHA-256 digests + `53` upstream digests verified |
| Step 2 `fit` (initial card-agnostic attempt) | `27115d8a32` | `gpu.3090:1`, `cpu:4` (`CUDA_VISIBLE_DEVICES=0`) | 4 | Exit `1` (`32s`), `torch.OutOfMemoryError` (`11.75 MiB` free on GPU 0 due to idle `c2.qwen3.8-27b-hq` occupying `22.7/24 GB`; per D-089 card `c2` was not unloaded) |
| Step 2 `fit` (5-fold × 3-seed train + OOF + `LY-01`) | `1431a75e44` | `gpu.3090#1`, `cpu:4` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`) | 4 | Exit `0`, `2h21m` runtime (`8,410.04 s` wall, peak `10.4 / 24 GB` VRAM, revised honestly via `gq revise 1431a75e44 --remaining 125m` after fit 1/15), `n_items = 5,208`, `n_eval_truncated_sentences = 0`, `k1_median = 27.04 ms`, `k3_median = 86.31 ms` |
| Step 2 `evaluate` | `7b67e77080` | `cpu:4` | 4 | Exit `0` (`34s`), `ok = true`, `parity_check.max_abs_diff = 0.0` (`112` fields), all `3` pre-registered verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_mv99_long_context_multiseed_misplacement.py`: `65312be4fa6a6fa33e9eb03c83440e333260fc5e17cf92895c4cb7b33df5c103`
- `experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json`: `809ef09092a7e163d73c4d49667fc0e5eafb232004a7d65621627e8bfc6320f0`
- `/work/embed-write/output/moves/mv102-r313/freeze.json`: `83117caf07e36226ebd72ad7a34139a22134b02f03cee6b3a5f21b267d3e71a0`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv102-r313/`, gitignored)

- `fit_summary.json`: `8197845f4420fb1ef6a7b0f66cd44addd4aa9ffa89095dc9343bc3d5501060b1`
- `latency.json`: `59df86ed8f97adeafd3d033e4364b35f32bdf6b3be5edaa1e63c8fc4cb9a0648`
- `oof_predictions.npz`: `b4d62ee11addfa56012f341984ac4c055d2e63609baf0e5190cd7f9da4327a48`
- `results.json`: `480c48babea3b3a8f651618c89f7d24d7975a564ee9748d9e6e52b1c56710a9e`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv99_long_context_multiseed_misplacement.py` remains CLI-only and unwired in product code until `G-05` passes.
- **No frozen files modified:** Zero edits to `experiments/d112_mv99_long_context_multiseed_misplacement.py`, `experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json`, `docs/discovery/d112-mv99-long-context-multiseed-misplacement-r313.md`, `tests/`, `docs/todo*.md`, `docs/decisions.md`, or `/work/embed-write/output/moves/mv102-r313/freeze.json`.
- **Single-seed vs multi-seed swap budget:** Each of the `3` seeds trained with `moves_per_section_per_epoch = 2` (`4` epochs, `6` total swaps/section/epoch across the `K = 3` ensemble vs `4` in single-seed `MV-99`), and `hybrid_mv102_mv97_bge_oof` remained below the `G-05` operational bar (`precision_at_r50 = 0.4979 < 0.70`, `unperturbed_ff_per_doc_at_r50 = 5.0833 > 1.0`).
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; NOT a `G-05` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
