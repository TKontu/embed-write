# MV-98 · D-112 Self-Supervised Trained Section-Level Missing-Move Detector (`ModernBERT-base` `149M`, 5-Fold Doc-Held-Out CV): Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised trained section-level missing-move detector discovery (Round 191, D-112, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-trained-missing-move-detector-r313.md`, `PR #1574`, merge `932628a73d030c91e6415aa1115989e3f5fd1095`) over `MV-91`/`MV-93`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim folds, plus `len_gated_ge8` `206`-section subset: `883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All training, inference, latency benchmarking, and evaluation ran 100% locally and offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, **`$0.00` USD** cloud spend, `0` LLM requests, invariant I9) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, or freeze files.

- **Row & lane:** MV-98 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A500` (2026-12-16 / 2026-12-17).
- **Base commit:** `932628a73d030c91e6415aa1115989e3f5fd1095` (Step 1 D-034 freeze merged via `PR #1574`).
- **Frozen module & preregistration (unmodified):**
  - `experiments/d112_trained_missing_move_detector.py` (`sha256: 5c97c57def6e42ff4c462a8b633ab5d4469682f3c182aaaccbccddfac02b82a5`)
  - `experiments/preregistration/d112_trained_missing_move_detector.json` (`sha256: 98257f7e0da1d7f85bcf5bc69d22b32bf2aee320ee2d456158aafe2bab70f18d`)
  - `/work/embed-write/output/moves/mv98-r313/freeze.json` (`sha256: ed773a790624f80c0fa06b1e745dea282febfdee00fc9c341d4c0d26283bf3b7`)
- **Model, hardware & spend:** Local `ModernBERT-base` (`149M`, `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=1`, `bfloat16_autocast`), `5` doc-held-out folds × `4` epochs (`K = 1` seed/fold), **`$0.00` USD** cloud spend, `0` LLM requests.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `train_fold = 98000..98004`, `boot = 98100`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `trained_missing_move_g05_verdict` | **`fails_to_beat_hybrid_oof`** | Neither `trained_modernbert_base` (`precision_at_r50 = 0.7537`, `recall_at_r50 = 0.5022`, `unperturbed_ff_per_doc_at_r50 = 7.6667`) nor `hybrid_trained_cooc_oof` (`precision_at_r50 = 0.8552`, `recall_at_r50 = 0.4951`, `unperturbed_ff_per_doc_at_r50 = 3.9167`) clears the `G-05` bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`). On the secondary bar against `hybrid_oof` (`full_denominator`), `trained_modernbert_base` trails on both (`delta_pr_auc = -0.0905`, `[-0.1357, -0.0227]`; `delta_recall_at_1ff = -0.1597`, `[-0.2133, -0.0898]`), and `hybrid_trained_cooc_oof` has positive point deltas whose 95% CIs barely include zero (`delta_pr_auc = +0.0045`, `ci_lo = -1.63e-05`, `[-0.0000, +0.0102]`; `delta_recall_at_1ff = +0.0018`, `[-0.0104, +0.0133]`). |
| `hybrid_cooc_gain_verdict` | **`cooc_dominates_or_mixed`** | On `full_denominator`, `hybrid_trained_cooc_oof` decisively beats `trained_modernbert_base` (`delta_pr_auc = +0.0950`, `[+0.0309, +0.1397]`, `ci_lo > 0.0`), but its `delta_pr_auc` vs `hybrid_oof` (`+0.0045`, `ci_lo = -1.63e-05`, `ci_hi = +0.0102`) does not strictly clear `ci_lo > 0.0`, while standalone `trained_modernbert_base` trails `hybrid_oof` (`-0.0905`). |
| `trained_latency_viability_verdict` | **`under_100ms_per_section`** | Live fold-0 CUDA inference (`LY-01`, `NVIDIA GeForce RTX 3090`, `batch_size = 1`, `bfloat16_autocast`) achieved finite `median_ms_per_section = 18.2920 ms <= 100.0 ms` (`100%` of `293` sections under `100 ms`, `p95 = 21.4510 ms`, `peak_vram_mb = 878.48 MB`). |

---

## Parity Verification & Denominators

- **Upstream parity check (`length_base_rate`, `mv84_move_cooc`, `bge_topic`, and `hybrid_oof` vs pinned `mv91-r313/results.json` and `mv93-r313/results.json` across both `full_denominator` and `len_gated_ge8`):** `ok = true`, `88` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Primary denominator (`full_denominator`):** `293` eligible sections / `2,344` `(section, absent_role)` pairs (`1,121` deleted positives + `1,223` naturally absent negatives across `24` docs / `5` verbatim folds).
- **Length-gated subset (`len_gated_ge8`):** `206` sections (`>= 8` sentences) / `1,648` pairs (`883` deleted positives + `765` naturally absent negatives across `24` docs / `5` verbatim folds).

---

## Primary Ranking & Operating-Point Metrics (`full_denominator`: 293 Sections / 2,344 Pairs, 24 Docs, 2,000 Bootstrap Draws)

All `full_denominator` metrics across all 6 arms had `valid_draws = 2,000 / 2,000`.

| Metric | `length_base_rate` | `mv84_move_cooc` | `bge_topic` | `hybrid_oof` | `trained_modernbert_base` | `hybrid_trained_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8270` (`[0.8111, 0.8500]`) | `0.8287` (`[0.8074, 0.8475]`) | `0.8328` (`[0.8131, 0.8571]`) | `0.8356` (`[0.8095, 0.8548]`) | `0.7537` (`[0.6925, 0.8400]`) | `0.8552` (`[0.8242, 0.8789]`) |
| `recall_at_r50` | `0.5031` (`[0.4589, 0.5642]`) | `0.5004` (`[0.4640, 0.5915]`) | `0.5022` (`[0.4568, 0.5595]`) | `0.4942` (`[0.4617, 0.5720]`) | `0.5022` (`[0.4443, 0.5969]`) | `0.4951` (`[0.4551, 0.5780]`) |
| `unperturbed_ff_per_doc_at_r50` | `4.9167` (`[2.1250, 8.2083]`) | `4.8333` (`[2.5000, 7.4583]`) | `4.7083` (`[2.0833, 7.8760]`) | `4.5417` (`[2.4167, 6.9177]`) | `7.6667` (`[2.9167, 13.6677]`) | `3.9167` (`[2.0417, 5.9583]`) |
| `recall_at_1ff` | `0.1249` (`[0.0571, 0.2005]`) | `0.2596` (`[0.2269, 0.3311]`) | `0.1534` (`[0.0935, 0.2137]`) | `0.2703` (`[0.2383, 0.3324]`) | `0.1106` (`[0.0635, 0.1987]`) | `0.2721` (`[0.2441, 0.3328]`) |
| `precision_at_1ff` | `0.8589` (`[0.7674, 0.9247]`) | `0.9238` (`[0.8855, 0.9510]`) | `0.8912` (`[0.8227, 0.9520]`) | `0.9294` (`[0.8985, 0.9505]`) | `0.8158` (`[0.7346, 0.9250]`) | `0.9271` (`[0.8889, 0.9503]`) |
| `realized_ff_per_doc_at_1ff` | `0.9583` (`[0.3333, 1.7510]`) | `1.0000` (`[0.5417, 1.5000]`) | `0.8750` (`[0.2500, 1.6677]`) | `0.9583` (`[0.5000, 1.4167]`) | `1.1667` (`[0.2917, 2.3333]`) | `1.0000` (`[0.5833, 1.4583]`) |
| `pr_auc` | `0.7586` (`[0.7215, 0.8080]`) | `0.8068` (`[0.7809, 0.8396]`) | `0.7754` (`[0.7417, 0.8199]`) | `0.8127` (`[0.7870, 0.8432]`) | `0.7222` (`[0.6603, 0.8120]`) | `0.8171` (`[0.7895, 0.8521]`) |
| `roc_auc` | `0.7789` (`[0.7530, 0.8082]`) | `0.8129` (`[0.7872, 0.8365]`) | `0.7877` (`[0.7613, 0.8153]`) | `0.8152` (`[0.7895, 0.8357]`) | `0.7589` (`[0.7298, 0.7985]`) | `0.8166` (`[0.7928, 0.8395]`) |
| `tp_at_r50` / `fp_at_r50` | `564` / `118` | `561` / `116` | `563` / `113` | `554` / `109` | `563` / `184` | `555` / `94` |
| `tp_at_1ff` / `fp_at_1ff` | `140` / `23` | `291` / `24` | `172` / `21` | `303` / `23` | `124` / `28` | `305` / `24` |

### Paired Deltas (`full_denominator`, 24 Docs, 2,000 Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `trained_modernbert_base` − `length_base_rate` | `-0.0364` (`[-0.0926, +0.0326]`) | `-0.0143` (`[-0.1121, +0.1064]`) |
| `hybrid_trained_cooc_oof` − `length_base_rate` | **`+0.0585`** (`[+0.0331, +0.0788]`) | **`+0.1472`** (`[+0.0769, +0.2272]`) |
| `trained_modernbert_base` − `hybrid_oof` | `-0.0905` (`[-0.1357, -0.0227]`) | `-0.1597` (`[-0.2133, -0.0898]`) |
| `hybrid_trained_cooc_oof` − `hybrid_oof` | `+0.0045` (`[-0.000016, +0.0102]`) | `+0.0018` (`[-0.0104, +0.0133]`) |
| `hybrid_trained_cooc_oof` − `trained_modernbert_base` | **`+0.0950`** (`[+0.0309, +0.1397]`) | **`+0.1615`** (`[+0.0987, +0.2063]`) |

---

## Length-Gated Subset Metrics (`len_gated_ge8`: 206 Sections / 1,648 Pairs, 883 Pos + 765 Neg)

All `len_gated_ge8` metrics across all 6 arms had `valid_draws = 2,000 / 2,000`.

| Metric | `length_base_rate` | `mv84_move_cooc` | `bge_topic` | `hybrid_oof` | `trained_modernbert_base` | `hybrid_trained_cooc_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.8346` (`[0.8071, 0.8711]`) | `0.8438` (`[0.8245, 0.8626]`) | `0.8415` (`[0.8159, 0.8756]`) | `0.8535` (`[0.8303, 0.8688]`) | `0.7710` (`[0.7007, 0.8694]`) | `0.8831` (`[0.8554, 0.9112]`) |
| `recall_at_r50` | `0.5028` (`[0.4577, 0.5791]`) | `0.5017` (`[0.4595, 0.6078]`) | `0.5051` (`[0.4614, 0.5774]`) | `0.4949` (`[0.4522, 0.5848]`) | `0.4994` (`[0.4280, 0.6432]`) | `0.4960` (`[0.4485, 0.5916]`) |
| `unperturbed_ff_per_doc_at_r50` | `3.6667` (`[1.4167, 6.3760]`) | `3.4167` (`[1.7083, 5.3760]`) | `3.5000` (`[1.3333, 6.0844]`) | `3.1250` (`[1.5823, 5.0010]`) | `5.4583` (`[1.9167, 10.2510]`) | `2.4167` (`[1.0417, 4.0427]`) |
| `recall_at_1ff` | `0.3058` (`[0.2624, 0.3704]`) | `0.3284` (`[0.2942, 0.4088]`) | `0.3364` (`[0.2949, 0.3745]`) | `0.3862` (`[0.3391, 0.4431]`) | `0.1461` (`[0.0848, 0.2572]`) | `0.3930` (`[0.3472, 0.4620]`) |
| `precision_at_1ff` | `0.9060` (`[0.8571, 0.9521]`) | `0.9091` (`[0.8615, 0.9496]`) | `0.9167` (`[0.8839, 0.9518]`) | `0.9266` (`[0.9042, 0.9503]`) | `0.8269` (`[0.7500, 0.9358]`) | `0.9253` (`[0.8889, 0.9588]`) |
| `realized_ff_per_doc_at_1ff` | `1.1667` (`[0.4167, 2.2094]`) | `1.2083` (`[0.5417, 2.2083]`) | `1.1250` (`[0.4167, 2.0000]`) | `1.1250` (`[0.4583, 1.9583]`) | `1.1250` (`[0.2500, 2.3750]`) | `1.1667` (`[0.4583, 2.2083]`) |
| `pr_auc` | `0.7958` (`[0.7545, 0.8542]`) | `0.8322` (`[0.8069, 0.8696]`) | `0.8116` (`[0.7806, 0.8611]`) | `0.8386` (`[0.8157, 0.8728]`) | `0.7554` (`[0.6906, 0.8512]`) | `0.8443` (`[0.8219, 0.8802]`) |
| `roc_auc` | `0.7647` (`[0.7390, 0.8045]`) | `0.8048` (`[0.7804, 0.8296]`) | `0.7752` (`[0.7486, 0.8129]`) | `0.8056` (`[0.7832, 0.8273]`) | `0.7488` (`[0.7153, 0.8020]`) | `0.8095` (`[0.7877, 0.8342]`) |
| `tp_at_r50` / `fp_at_r50` | `444` / `88` | `443` / `82` | `446` / `84` | `437` / `75` | `441` / `131` | `438` / `58` |
| `tp_at_1ff` / `fp_at_1ff` | `270` / `28` | `290` / `29` | `297` / `27` | `341` / `27` | `129` / `27` | `347` / `28` |

### Paired Deltas (`len_gated_ge8`, 24 Docs, 2,000 Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `trained_modernbert_base` − `length_base_rate` | `-0.0404` (`[-0.1041, +0.0341]`) | `-0.1597` (`[-0.2385, -0.0546]`) |
| `hybrid_trained_cooc_oof` − `length_base_rate` | **`+0.0486`** (`[+0.0167, +0.0782]`) | **`+0.0872`** (`[+0.0195, +0.1579]`) |
| `trained_modernbert_base` − `hybrid_oof` | `-0.0832` (`[-0.1317, -0.0181]`) | `-0.2401` (`[-0.3096, -0.1607]`) |
| `hybrid_trained_cooc_oof` − `hybrid_oof` | **`+0.0058`** (`[+0.0015, +0.0113]`) | `+0.0068` (`[-0.0143, +0.0368]`) |
| `hybrid_trained_cooc_oof` − `trained_modernbert_base` | **`+0.0890`** (`[+0.0246, +0.1374]`) | **`+0.2469`** (`[+0.1881, +0.2975]`) |

---

## Per-Role Breakdown (All 8 Substantive Roles, `full_denominator`, 293 Sections)

| Role (`n_pos` / `n_neg`) | `length_base_rate` PR-AUC | `hybrid_oof` PR-AUC | `trained_modernbert_base` PR-AUC | `hybrid_trained_cooc_oof` PR-AUC | `trained − hybrid_oof` Δ PR-AUC | `hybrid_trained − hybrid_oof` Δ PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` (`91` / `202`) | `0.3688` (`[0.2916, 0.5035]`) | `0.4679` (`[0.3934, 0.5943]`) | `0.5371` (`[0.4210, 0.6713]`) | `0.5195` (`[0.4354, 0.6452]`) | `+0.0692` (`[-0.0431, +0.1551]`) | **`+0.0516`** (`[+0.0150, +0.0968]`) |
| `state_limitation_or_caveat` (`137` / `156`) | `0.6178` (`[0.5016, 0.7537]`) | `0.6530` (`[0.5395, 0.7590]`) | `0.6740` (`[0.5436, 0.7779]`) | `0.6720` (`[0.5589, 0.7726]`) | `+0.0210` (`[-0.0642, +0.0891]`) | **`+0.0191`** (`[+0.0005, +0.0328]`) |
| `compare_or_contrast` (`58` / `235`) | `0.4599` (`[0.2852, 0.7286]`) | `0.5025` (`[0.3237, 0.7500]`) | `0.3939` (`[0.2423, 0.6624]`) | `0.4829` (`[0.3173, 0.7375]`) | `-0.1086` (`[-0.2342, +0.0141]`) | `-0.0195` (`[-0.0300, +0.0062]`) |
| `define_or_classify` (`64` / `229`) | `0.3303` (`[0.2062, 0.6340]`) | `0.3943` (`[0.2588, 0.6382]`) | `0.4016` (`[0.2197, 0.6951]`) | `0.4183` (`[0.2644, 0.6726]`) | `+0.0073` (`[-0.1118, +0.1492]`) | `+0.0240` (`[-0.0082, +0.0608]`) |
| `describe_method_or_procedure` (`107` / `186`) | `0.4404` (`[0.3040, 0.6839]`) | `0.5574` (`[0.4213, 0.7466]`) | `0.4846` (`[0.3634, 0.7553]`) | `0.5457` (`[0.4111, 0.7550]`) | `-0.0728` (`[-0.1345, +0.0464]`) | `-0.0117` (`[-0.0312, +0.0280]`) |
| `report_finding_or_observation` (`260` / `33`) | `0.8446` (`[0.7733, 0.9301]`) | `0.9493` (`[0.8971, 0.9793]`) | `0.9244` (`[0.8675, 0.9759]`) | `0.9540` (`[0.9008, 0.9824]`) | `-0.0248` (`[-0.0647, +0.0158]`) | `+0.0047` (`[-0.0026, +0.0142]`) |
| `explain_mechanism_or_cause` (`172` / `121`) | `0.7490` (`[0.6425, 0.8791]`) | `0.7937` (`[0.6858, 0.9008]`) | `0.7821` (`[0.6705, 0.9057]`) | `0.7986` (`[0.6973, 0.9041]`) | `-0.0116` (`[-0.0443, +0.0242]`) | `+0.0049` (`[-0.0023, +0.0154]`) |
| `provide_background_or_context`† (`232` / `61`) | `0.7687` (`[0.7323, 0.8750]`) | `0.8826` (`[0.8368, 0.9626]`) | `0.8704` (`[0.7953, 0.9603]`) | `0.8953` (`[0.8481, 0.9659]`) | `-0.0122` (`[-0.0654, +0.0377]`) | `+0.0127` (`[-0.0074, +0.0289]`) |

† `provide_background_or_context` had `valid_draws = 1,997 / 2,000` (3 bootstrap draws sampled only positive instances for that role); all other 7 roles had `valid_draws = 2,000 / 2,000`.

### `hybrid_trained_cooc_oof` Newton-IRLS L2 Logistic Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

All `5` folds converged cleanly (`converged = true`, `grad_norm <= 3.60e-14`), placing the primary weight on `hybrid_oof` (`+1.182` to `+1.331`) and a consistent positive secondary weight on `trained_modernbert_base` (`+0.204` to `+0.316`):

| Fold | `converged` | `grad_norm` | `intercept` | `w_hybrid_oof` | `w_trained_modernbert` |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `1.18e-14` | `-0.0745` | `+1.1821` | `+0.2867` |
| 1 | `true` | `2.24e-14` | `-0.1333` | `+1.2110` | `+0.3156` |
| 2 | `true` | `3.60e-14` | `-0.0996` | `+1.2119` | `+0.2360` |
| 3 | `true` | `2.29e-14` | `-0.2512` | `+1.3309` | `+0.2037` |
| 4 | `true` | `3.49e-14` | `+0.0382` | `+1.1916` | `+0.3068` |

**Interpretation:** Standalone `trained_modernbert_base` (`PR-AUC = 0.7222`, `recall_at_1ff = 0.1106`) is substantially weaker than `hybrid_oof` (`PR-AUC = 0.8127`, `recall_at_1ff = 0.2703`) and even slightly below `length_base_rate` (`PR-AUC = 0.7586`) globally, likely because `pos_weight`-clamped multi-label training on `17–18` docs/fold distorts cross-role score calibration relative to the true role base rates (note that within individual roles, `trained_modernbert_base` actually exceeds `length_base_rate` on `7` of `8` roles and exceeds `hybrid_oof` in point `PR-AUC` on `propose_or_recommend` `+0.0692`, `state_limitation_or_caveat` `+0.0210`, and `define_or_classify` `+0.0073`). Combining `trained_modernbert_base` with `hybrid_oof` in `hybrid_trained_cooc_oof` improves `precision_at_r50` (`0.8356 -> 0.8552`, reducing `unperturbed_ff_per_doc_at_r50` from `4.54` to `3.92` on `full_denominator` and `3.13` to `2.42` on `len_gated_ge8`), yields positive `delta_pr_auc` on `len_gated_ge8` (`+0.0058`, `[+0.0015, +0.0113]`) and on `propose_or_recommend` (`+0.0516`, `[+0.0150, +0.0968]`) and `state_limitation_or_caveat` (`+0.0191`, `[+0.0005, +0.0328]`), but on the primary `full_denominator` its `delta_pr_auc` vs `hybrid_oof` (`+0.0045`, `ci_lo = -1.63e-05`) does not clear `ci_lo > 0.0` and it remains far from the `G-05` operational bar (`unperturbed_ff_per_doc_at_r50 <= 1.0`).

---

## Training & Truncation Summary (`fit_summary.json`)

- **Device & precision:** `cuda` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`), `bfloat16_autocast`.
- **Leakage guard:** `zero_doc_leakage_verified = true` across all `5` folds.
- **Total wall time:** `2,442.66 s` (`40m55s` lease duration), `5` folds × `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `max_length = 2048`.
- **Truncation totals (`max_length = 2048`):**
  - Training: `n_train_truncated_views = 400`
  - Evaluation: `n_eval_truncated_views = 25`
  - Combined: `n_truncated_views = 425`

| Fold | Seed | Train / Val Docs | Val Sections | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Train Trunc Views | Eval Trunc Views | Wall (s) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `98000` | `18` / `4` | `63` | `1.1339` | `0.9513` | `0.6856` | `0.4741` | `92` | `2` | `409.17` |
| 1 | `98001` | `17` / `5` | `67` | `1.1636` | `0.9591` | `0.7302` | `0.4669` | `80` | `5` | `449.01` |
| 2 | `98002` | `18` / `4` | `28` | `1.1158` | `0.9405` | `0.7579` | `0.5340` | `56` | `11` | `655.43` |
| 3 | `98003` | `18` / `4` | `64` | `1.1435` | `0.9498` | `0.7539` | `0.5162` | `100` | `0` | `470.22` |
| 4 | `98004` | `17` / `5` | `71` | `1.1516` | `0.9213` | `0.6840` | `0.4137` | `72` | `7` | `455.13` |

---

## `LY-01` Live Latency Benchmark (`latency.json`)

| Field | Value |
| --- | ---: |
| `benchmark_id` | `LY-01` |
| `checkpoint_fold` | `0` |
| `device` / `card` | `cuda` / `NVIDIA GeForce RTX 3090` |
| `precision` / `batch_size` | `bfloat16_autocast` / `1` |
| `pure_inference_vram_reset` | `true` |
| `timing_scope` | `gpu_forward_pass_with_h2d_copy_after_pretokenization` |
| `n_warmup` / `n_sections` | `10` / `293` |
| `median_ms_per_section` | **`18.2920 ms`** (budget `<= 100.0 ms`) |
| `p95_ms_per_section` | `21.4510 ms` |
| `mean_ms_per_section` | `18.8680 ms` |
| `share_sections_under_100ms` | `1.0000` (`293 / 293`) |
| `peak_vram_mb` | `878.48 MB` (`878.4756 MB`, inference-only after optimizer free + peak reset) |

---

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise check + `verify-freeze` | `5a5e6d46ee` | `cpu:2` | 2 | Exit `0`, `ok = true`, strictly `['freeze.json']`, all frozen Step 1 SHA-256 digests + 17 upstream raw-byte SHA-256 digests verified |
| Step 2 `fit` (5-fold train + OOF + `LY-01`) | `7154253811` | `gpu.3090:12GB`, `cpu:4` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=1`; revised `+20m` via `gq revise`) | 4 | Exit `0`, `40m55s` (`2,442.66 s` wall, peak `4.5 / 12 GB` GPU memory), `n_pairs = 2,344`, `latency_median_ms = 18.29 ms`, `peak_vram_mb = 878.48 MB` |
| Step 2 `evaluate` | `457669422a` | `cpu:4` | 4 | Exit `0`, `22 s`, `ok = true`, `parity_check.max_abs_diff = 0.0` (`88` fields), all `3` pre-registered verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_trained_missing_move_detector.py`: `5c97c57def6e42ff4c462a8b633ab5d4469682f3c182aaaccbccddfac02b82a5`
- `experiments/preregistration/d112_trained_missing_move_detector.json`: `98257f7e0da1d7f85bcf5bc69d22b32bf2aee320ee2d456158aafe2bab70f18d`
- `docs/discovery/d112-trained-missing-move-detector-r313.md`: `15d8a1e84cf8835862686875c973243b7ded890f471dd5706c2b18f13b3731d0`
- `/work/embed-write/output/moves/mv98-r313/freeze.json`: `ed773a790624f80c0fa06b1e745dea282febfdee00fc9c341d4c0d26283bf3b7`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv98-r313/`, gitignored)

- `fit_summary.json`: `da3cf3f215f65c473f0435369188ee85bded28e2490759d090e8b1ff12db9b66`
- `latency.json`: `8e939a7cdb232e66317ddf388e5a5238d421038961390aa6391ac5eea1910b19`
- `oof_predictions.npz`: `d1b29eb564330bbbcd82df40bb95231d10d61d6bc73c74c63229d6322d607c55`
- `results.json`: `3c6a122f9e5c0eb7b680440630e3b086c26e0a87e2f64c5215683701f0f88035`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_trained_missing_move_detector.py` remains CLI-only and unwired in product code until `G-05` passes.
- **No frozen files modified:** Zero edits to `experiments/d112_trained_missing_move_detector.py`, `experiments/preregistration/d112_trained_missing_move_detector.json`, `docs/discovery/d112-trained-missing-move-detector-r313.md`, `tests/`, `docs/todo*.md`, `docs/decisions.md`, or `/work/embed-write/output/moves/mv98-r313/freeze.json`.
- **Single-seed / fixed-truncation / cross-role calibration scope:** `fit` trained `K = 1` seed per fold (`4` epochs, `max_length = 2048`) with `400` train views and `25` eval views truncated at `2,048` tokens, using per-role `pos_weight` clamped to `[1.0, 10.0]` without post-hoc per-role prior recalibration.
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; NOT a `G-05` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
