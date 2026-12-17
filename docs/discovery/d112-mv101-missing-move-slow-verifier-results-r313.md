# MV-105 · D-112 Two-Layer `MV-101` `hybrid_mv84_large_cooc_oof` Missing-Move Funnel -> Strong Local LLM Verifier (`qwen3.8-27b-hq` + `qwen4-35b-a3b-iq4`) for `G-05` Missing-Move Detection: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery run (Round 209, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-mv101-missing-move-slow-verifier-r313.md`, `PR #1590`, merge `6d2cea2513f2548e94feecc43cef2c11b8407efd`, reconciled on `main` at `4da5b22fb416d7fb6b2414c2d61f015a1d5e9c2c`, independent strong-model D-034 review `ready` `issuecomment-7794486137`) over `MV-91`/`MV-93`/`MV-98`/`MV-101`'s exact `293`-section / `2,344`-pair `full_denominator` (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim folds) and `len_gated_ge8` `206`-section / `1,648`-pair subset (`883` positives + `765` negatives). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All verification ran 100% locally (`$0.00` USD cloud spend) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, docs, or freeze files.

- **Row & lane:** MV-105 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A516` (2026-12-17).
- **Base commit:** `4da5b22fb416d7fb6b2414c2d61f015a1d5e9c2c` (Step 1 D-034 freeze merged via `PR #1590` and reconciled on `main`).
- **Frozen module, preregistration & freeze (unmodified):**
  - `experiments/d112_mv101_missing_move_slow_verifier.py` (`sha256: f692306fa996e6ac6a728ed5b6b4d79426e7ca10b7549c8bd17d2b9afbde898a`)
  - `experiments/preregistration/d112_mv101_missing_move_slow_verifier.json` (`sha256: 4884cd3378e45a8999f61007db745d136bf32e577dd28ef686c9eb01e3225fa0`)
  - `/work/embed-write/output/moves/mv105-r313/freeze.json` (`sha256: aa1144a556ab268ec4a1c7b0ceeaca7bf8d9df4a0e75ce80a64017ca7ebe37b3`)
- **Models & spend:** `llm=qwen3.8-27b-hq` (`max_tokens = 8192`, Arm 1, run first warm on GPU 0) and `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074, Arm 2) via `$GQ_MODEL` at `temperature = 0.0`, `1,460` requests per arm (`2` synthetic smoke + `1,458` blinded funnel candidates; `2,920` total requests across both arms; `0` HTTP errors, `0` parse repairs, `0` schema fallbacks, `0` truncations, `0` failed items), **`$0.00` USD** cloud spend.
- **Bootstrap & seed basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; `QUERY_SHUFFLE_SEED = 105001`, `BOOT_SEED = 105100`).
- **Upstream 10-arm parity check (`MV-91`/`MV-93`/`MV-98`/`MV-101`):** `ok = true`, **`344` checked fields**, **`max_abs_diff = 0.0`** (`atol = 1e-12`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv105_missing_g05_verdict` | **`no_gain_over_mv101_hybrid`** | On `full_denominator`, no primary MV-105 arm clears all three `G-05` bar clauses (`precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`; minimum `unperturbed_ff_per_doc_at_r50` among MV-105 arms is `3.8333` for `two_layer_mv101_qwen4_oof`), and **no** primary MV-105 arm achieves `delta_pr_auc.ci_lo > 0.0` or `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv84_large_cooc_oof` (best `two_layer_mv101_qwen2m_oof` has `delta_pr_auc = -0.0081` `[-0.0150, +0.0037]`, `delta_recall_at_1ff = -0.0312` `[-0.0878, +0.0159]`). |
| `mv105_missing_len_gated_verdict` | **`no_gain_on_len_gated`** | On `len_gated_ge8`, no primary MV-105 arm clears all three `G-05` bar clauses (minimum `unperturbed_ff_per_doc_at_r50` among MV-105 arms is `2.4167` for `two_layer_mv101_qwen4_oof`), and **no** primary MV-105 arm achieves `delta_pr_auc.ci_lo > 0.0` or `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv84_large_cooc_oof` (best `two_layer_mv101_qwen4_oof` has `delta_pr_auc = -0.0062` `[-0.0131, +0.0046]`, `delta_recall_at_1ff = -0.0306` `[-0.0599, +0.0026]`). |
| `mv105_two_layer_vs_funnel_only_verdict` | **`slow_verifier_no_gain`** | While `two_layer_mv101_qwen2m_oof` significantly beats `mv105_funnel_2m_qwen` (`delta_pr_auc = +0.1586` `[+0.1199, +0.1894]`), neither `two_layer_mv101_qwen2m_oof` nor `mv105_funnel_2m_qwen` achieves `delta_pr_auc.ci_lo > 0.0` or `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv84_large_cooc_oof` on `full_denominator`. |

---

## Stage-1 OOF 3-Tier Funnel Summary (`build-funnel`)

- **Selected tier:** `selected_recall_target = 0.85` (`r85`), `fallback_triggered = false` (under deterministic `<= 1,800` candidate cap).
- **Per-fold OOF thresholds (`tau_k`, folds `0..4`):** `0.300135, 0.291559, 0.300135, 0.328263, 0.318035`.
- **`full_denominator` funnel coverage (`2,344` pairs = `1,121` pos + `1,223` neg):** `1458` admitted candidates (`949` positives + `509` negatives; OOF funnel recall ceiling = **`0.8466`** = `949/1121`, stripping `714` negatives before LLM verification).
- **`len_gated_ge8` funnel coverage (`1,648` pairs = `883` pos + `765` neg):** `1139` admitted candidates (`765` positives + `374` negatives; OOF funnel recall ceiling = **`0.8664`** = `765/883`).
- **Build-funnel 10-arm parity check:** `ok = true`, `344` checked fields, `max_abs_diff = 0.0` (`atol = 1e-12`).

---

## Full Denominator (`293` Sections / `2,344` Pairs: `1,121` Pos + `1,223` Neg)

### 1. Ranking & Operating-Point Metrics — 10 Baseline Arms

| Arm | `precision_at_r50` (95% CI) | `recall_at_r50` (95% CI) | `unperturbed_ff_per_doc_at_r50` (95% CI) | `recall_at_1ff` (95% CI) | `precision_at_1ff` (95% CI) | `realized_ff_per_doc_at_1ff` (95% CI) | `pr_auc` (95% CI) | `roc_auc` (95% CI) | `tp/fp@r50` | `tp/fp@1ff` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `length_base_rate` | `0.8270` (`[0.8105, 0.8503]`) | `0.5031` (`[0.4586, 0.5644]`) | `4.9167` (`[2.1250, 8.2500]`) | `0.1249` (`[0.0608, 0.2016]`) | `0.8589` (`[0.7692, 0.9188]`) | `0.9583` (`[0.3333, 1.7917]`) | `0.7586` (`[0.7220, 0.8075]`) | `0.7789` (`[0.7516, 0.8080]`) | `564` / `118` | `140` / `23` |
| `mv84_move_cooc` | `0.8287` (`[0.8062, 0.8471]`) | `0.5004` (`[0.4621, 0.5883]`) | `4.8333` (`[2.5833, 7.5417]`) | `0.2596` (`[0.2274, 0.3314]`) | `0.9238` (`[0.8851, 0.9505]`) | `1.0000` (`[0.5417, 1.5000]`) | `0.8068` (`[0.7827, 0.8404]`) | `0.8129` (`[0.7865, 0.8359]`) | `561` / `116` | `291` / `24` |
| `bge_topic` | `0.8328` (`[0.8128, 0.8582]`) | `0.5022` (`[0.4570, 0.5592]`) | `4.7083` (`[2.0833, 7.9167]`) | `0.1534` (`[0.0969, 0.2174]`) | `0.8912` (`[0.8257, 0.9494]`) | `0.8750` (`[0.2917, 1.7083]`) | `0.7754` (`[0.7439, 0.8186]`) | `0.7877` (`[0.7600, 0.8153]`) | `563` / `113` | `172` / `21` |
| `hybrid_oof` | `0.8356` (`[0.8085, 0.8527]`) | `0.4942` (`[0.4602, 0.5681]`) | `4.5417` (`[2.5000, 6.9583]`) | `0.2703` (`[0.2388, 0.3301]`) | `0.9294` (`[0.8981, 0.9490]`) | `0.9583` (`[0.5417, 1.4583]`) | `0.8127` (`[0.7889, 0.8440]`) | `0.8152` (`[0.7876, 0.8361]`) | `554` / `109` | `303` / `23` |
| `mv98_trained_modernbert_base` | `0.7537` (`[0.6906, 0.8425]`) | `0.5022` (`[0.4431, 0.6041]`) | `7.6667` (`[2.9156, 13.7083]`) | `0.1106` (`[0.0609, 0.1974]`) | `0.8158` (`[0.7372, 0.9236]`) | `1.1667` (`[0.3333, 2.3344]`) | `0.7222` (`[0.6617, 0.8154]`) | `0.7589` (`[0.7317, 0.7986]`) | `563` / `184` | `124` / `28` |
| `mv98_hybrid_trained_cooc_oof` | `0.8552` (`[0.8209, 0.8777]`) | `0.4951` (`[0.4540, 0.5730]`) | `3.9167` (`[2.2083, 6.0417]`) | `0.2721` (`[0.2443, 0.3347]`) | `0.9271` (`[0.8899, 0.9488]`) | `1.0000` (`[0.5833, 1.4583]`) | `0.8171` (`[0.7910, 0.8515]`) | `0.8166` (`[0.7916, 0.8391]`) | `555` / `94` | `305` / `24` |
| `mv84_init_missing_large` | `0.8356` (`[0.7918, 0.8802]`) | `0.4987` (`[0.4481, 0.5637]`) | `4.5833` (`[2.0833, 7.5427]`) | `0.2284` (`[0.1896, 0.2934]`) | `0.9078` (`[0.8714, 0.9582]`) | `1.0833` (`[0.2917, 2.0417]`) | `0.8001` (`[0.7632, 0.8578]`) | `0.8078` (`[0.7911, 0.8335]`) | `559` / `110` | `256` / `26` |
| `mv84_init_missing_large_cal_oof` | `0.8381` (`[0.8034, 0.8798]`) | `0.4987` (`[0.4632, 0.5488]`) | `4.5000` (`[1.9167, 7.7917]`) | `0.2730` (`[0.2170, 0.3247]`) | `0.9134` (`[0.8708, 0.9588]`) | `1.2083` (`[0.3750, 2.3760]`) | `0.7987` (`[0.7722, 0.8420]`) | `0.8047` (`[0.7859, 0.8290]`) | `559` / `108` | `306` / `29` |
| `hybrid_mv84_large_cooc_oof` | `0.8549` (`[0.8297, 0.8785]`) | `0.4942` (`[0.4645, 0.5550]`) | `3.9167` (`[1.9583, 6.2927]`) | `0.3078` (`[0.2795, 0.3590]`) | `0.9324` (`[0.8879, 0.9601]`) | `1.0417` (`[0.5000, 1.7500]`) | `0.8187` (`[0.7945, 0.8522]`) | `0.8190` (`[0.7941, 0.8430]`) | `554` / `94` | `345` / `25` |
| `hybrid_mv84_large_mv98_cooc_oof` | `0.8578` (`[0.8297, 0.8805]`) | `0.5004` (`[0.4763, 0.5520]`) | `3.8750` (`[2.0000, 6.2083]`) | `0.3051` (`[0.2811, 0.3557]`) | `0.9293` (`[0.8830, 0.9574]`) | `1.0833` (`[0.5417, 1.7917]`) | `0.8187` (`[0.7941, 0.8526]`) | `0.8182` (`[0.7928, 0.8420]`) | `561` / `93` | `342` / `26` |

### 2. Ranking & Operating-Point Metrics — 6 Primary `MV-105` Arms

| Arm | `precision_at_r50` (95% CI) | `recall_at_r50` (95% CI) | `unperturbed_ff_per_doc_at_r50` (95% CI) | `recall_at_1ff` (95% CI) | `precision_at_1ff` (95% CI) | `realized_ff_per_doc_at_1ff` (95% CI) | `pr_auc` (95% CI) | `roc_auc` (95% CI) | `tp/fp@r50` | `tp/fp@1ff` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv105_funnel_qwen4` | `0.6809` (`[0.6364, 0.7385]`) | `0.5424` (`[0.5087, 0.5787]`) | `11.8750` (`[4.7896, 20.1250]`) | `0.0660` (`[0.0130, 0.1497]`) | `0.7708` (`[0.7273, 1.0000]`) | `0.9167` (`[0.0000, 2.5417]`) | `0.6513` (`[0.6136, 0.7079]`) | `0.7211` (`[0.6881, 0.7426]`) | `608` / `285` | `74` / `22` |
| `mv105_funnel_qwen38` | `0.4782` (`[0.4272, 0.5563]`) | `1.0000` (`[1.0000, 1.0000]`) | `50.9583` (`[20.4156, 90.4656]`) | `0.0589` (`[0.0321, 0.0883]`) | `0.7586` (`[0.6813, 0.9091]`) | `0.8750` (`[0.1250, 1.9583]`) | `0.5039` (`[0.4596, 0.5769]`) | `0.5284` (`[0.5160, 0.5407]`) | `1121` / `1223` | `66` / `21` |
| `mv105_funnel_2m_qwen` | `0.6801` (`[0.6360, 0.7385]`) | `0.5424` (`[0.5087, 0.5787]`) | `11.9167` (`[4.7906, 20.2083]`) | `0.0705` (`[0.0438, 0.0981]`) | `0.7745` (`[0.6956, 0.9020]`) | `0.9583` (`[0.1667, 2.0417]`) | `0.6520` (`[0.6179, 0.7095]`) | `0.7216` (`[0.6906, 0.7432]`) | `608` / `286` | `79` / `23` |
| `two_layer_mv101_qwen4_oof` | `0.8580` (`[0.8212, 0.8956]`) | `0.4960` (`[0.4594, 0.5498]`) | `3.8333` (`[1.7490, 6.6250]`) | `0.2774` (`[0.2223, 0.3412]`) | `0.9228` (`[0.8760, 0.9659]`) | `1.0833` (`[0.2917, 2.1250]`) | `0.8097` (`[0.7846, 0.8478]`) | `0.8135` (`[0.7908, 0.8409]`) | `556` / `92` | `311` / `26` |
| `two_layer_mv101_qwen38_oof` | `0.8528` (`[0.8170, 0.8881]`) | `0.4960` (`[0.4620, 0.5546]`) | `4.0000` (`[1.8750, 6.7917]`) | `0.2783` (`[0.2241, 0.3431]`) | `0.9204` (`[0.8750, 0.9626]`) | `1.1250` (`[0.3333, 2.2500]`) | `0.8091` (`[0.7840, 0.8485]`) | `0.8133` (`[0.7898, 0.8416]`) | `556` / `96` | `312` / `27` |
| `two_layer_mv101_qwen2m_oof` | `0.8523` (`[0.8144, 0.8925]`) | `0.4942` (`[0.4580, 0.5507]`) | `4.0000` (`[1.7917, 7.0000]`) | `0.2765` (`[0.2170, 0.3430]`) | `0.9118` (`[0.8658, 0.9521]`) | `1.2500` (`[0.4167, 2.4167]`) | `0.8106` (`[0.7865, 0.8505]`) | `0.8142` (`[0.7916, 0.8414]`) | `554` / `96` | `310` / `30` |

All `15` strictly OOF 4-feature L2-logistic fold fits (`3` two-layer arms × `5` folds, `lambda = 1.0`, `gtol = 1e-12`) converged cleanly:
- `two_layer_mv101_qwen4_oof`: `converged = true`, max `grad_norm = 6.156e-13`, mean standardized weights `[fast_hybrid, cal_large, funnel_ind, slow_score]` = `[1.2895, 0.1345, -0.2055, 0.2422]`
- `two_layer_mv101_qwen38_oof`: `converged = true`, max `grad_norm = 6.906e-13`, mean standardized weights `[fast_hybrid, cal_large, funnel_ind, slow_score]` = `[1.2868, 0.1587, -0.1172, 0.1990]`
- `two_layer_mv101_qwen2m_oof`: `converged = true`, max `grad_norm = 6.019e-13`, mean standardized weights `[fast_hybrid, cal_large, funnel_ind, slow_score]` = `[1.3058, 0.1317, -0.1915, 0.2539]`

### 3. Paired Differences (`full_denominator`, 2,000 Cluster Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv105_funnel_qwen4` − `hybrid_mv84_large_cooc_oof` | `-0.1674` (`[-0.2010, -0.1241]`) | `-0.2417` (`[-0.3261, -0.1568]`) |
| `mv105_funnel_qwen4` − `hybrid_oof` | `-0.1613` (`[-0.1929, -0.1186]`) | `-0.2043` (`[-0.2966, -0.1151]`) |
| `mv105_funnel_qwen38` − `hybrid_mv84_large_cooc_oof` | `-0.3149` (`[-0.3485, -0.2601]`) | `-0.2489` (`[-0.3075, -0.2126]`) |
| `mv105_funnel_qwen38` − `hybrid_oof` | `-0.3088` (`[-0.3415, -0.2525]`) | `-0.2114` (`[-0.2834, -0.1691]`) |
| `mv105_funnel_2m_qwen` − `hybrid_mv84_large_cooc_oof` | `-0.1668` (`[-0.1960, -0.1219]`) | `-0.2373` (`[-0.2976, -0.2028]`) |
| `mv105_funnel_2m_qwen` − `hybrid_oof` | `-0.1607` (`[-0.1877, -0.1158]`) | `-0.1998` (`[-0.2745, -0.1602]`) |
| `two_layer_mv101_qwen4_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0091` (`[-0.0151, +0.0007]`) | `-0.0303` (`[-0.0835, +0.0231]`) |
| `two_layer_mv101_qwen4_oof` − `hybrid_oof` | `-0.0030` (`[-0.0122, +0.0125]`) | `+0.0071` (`[-0.0616, +0.0665]`) |
| `two_layer_mv101_qwen38_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0097` (`[-0.0196, +0.0035]`) | `-0.0294` (`[-0.0773, +0.0105]`) |
| `two_layer_mv101_qwen38_oof` − `hybrid_oof` | `-0.0036` (`[-0.0153, +0.0157]`) | `+0.0080` (`[-0.0557, +0.0554]`) |
| `two_layer_mv101_qwen2m_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0081` (`[-0.0150, +0.0037]`) | `-0.0312` (`[-0.0878, +0.0159]`) |
| `two_layer_mv101_qwen2m_oof` − `hybrid_oof` | `-0.0021` (`[-0.0109, +0.0155]`) | `+0.0062` (`[-0.0685, +0.0605]`) |
| `two_layer_mv101_qwen4_oof` − `mv105_funnel_qwen4` | `+0.1584` (`[+0.1179, +0.1929]`) | `+0.2114` (`[+0.1638, +0.2735]`) |
| `two_layer_mv101_qwen38_oof` − `mv105_funnel_qwen38` | `+0.3052` (`[+0.2569, +0.3385]`) | `+0.2194` (`[+0.1758, +0.2807]`) |
| `two_layer_mv101_qwen2m_oof` − `mv105_funnel_2m_qwen` | `+0.1586` (`[+0.1199, +0.1894]`) | `+0.2061` (`[+0.1615, +0.2644]`) |

### 4. Binary Operating Points (`full_denominator`)

| Operating Point | `total_flagged` (`tp` / `fp`) | `precision` (95% CI) | `recall` (95% CI) | `unperturbed_ff_per_doc` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `missing_flag_qwen4_35b` | `308` (`223` / `85`) | `0.7240` (`[0.6596, 0.8061]`) | `0.1989` (`[0.1493, 0.2560]`) | `3.5417` (`[1.0833, 6.3750]`) |
| `missing_flag_qwen38_27b` | `110` (`85` / `25`) | `0.7727` (`[0.6908, 0.8889]`) | `0.0758` (`[0.0496, 0.1039]`) | `1.0417` (`[0.2500, 2.1250]`) |
| `missing_flag_2m_both` | `96` (`73` / `23`) | `0.7604` (`[0.6532, 0.8975]`) | `0.0651` (`[0.0397, 0.0906]`) | `0.9583` (`[0.1667, 1.8750]`) |
| `missing_flag_2m_either` | `322` (`235` / `87`) | `0.7298` (`[0.6769, 0.8034]`) | `0.2096` (`[0.1568, 0.2624]`) | `3.6250` (`[1.1667, 6.6667]`) |
| `expected_not_present_qwen4_35b` | `308` (`223` / `85`) | `0.7240` (`[0.6605, 0.8171]`) | `0.1989` (`[0.1488, 0.2573]`) | `3.5417` (`[1.0833, 6.4583]`) |
| `expected_not_present_qwen38_27b` | `110` (`85` / `25`) | `0.7727` (`[0.6900, 0.8955]`) | `0.0758` (`[0.0494, 0.1038]`) | `1.0417` (`[0.2083, 2.0833]`) |
| `expected_not_present_2m_both` | `96` (`73` / `23`) | `0.7604` (`[0.6452, 0.8929]`) | `0.0651` (`[0.0389, 0.0893]`) | `0.9583` (`[0.2083, 1.9583]`) |
| `expected_not_present_2m_either` | `322` (`235` / `87`) | `0.7298` (`[0.6768, 0.8113]`) | `0.2096` (`[0.1567, 0.2660]`) | `3.6250` (`[1.1667, 6.6667]`) |

---

## Length-Gated Subset `len_gated_ge8` (`206` Sections >= 8 Sentences / `1,648` Pairs: `883` Pos + `765` Neg, No Refitting)

### 1. Ranking & Operating-Point Metrics — 10 Baseline Arms

| Arm | `precision_at_r50` (95% CI) | `recall_at_r50` (95% CI) | `unperturbed_ff_per_doc_at_r50` (95% CI) | `recall_at_1ff` (95% CI) | `precision_at_1ff` (95% CI) | `realized_ff_per_doc_at_1ff` (95% CI) | `pr_auc` (95% CI) | `roc_auc` (95% CI) | `tp/fp@r50` | `tp/fp@1ff` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `length_base_rate` | `0.8346` (`[0.8070, 0.8731]`) | `0.5028` (`[0.4592, 0.5815]`) | `3.6667` (`[1.4583, 6.4167]`) | `0.3058` (`[0.2638, 0.3740]`) | `0.9060` (`[0.8571, 0.9504]`) | `1.1667` (`[0.4167, 2.2917]`) | `0.7958` (`[0.7552, 0.8548]`) | `0.7647` (`[0.7387, 0.8055]`) | `444` / `88` | `270` / `28` |
| `mv84_move_cooc` | `0.8438` (`[0.8241, 0.8636]`) | `0.5017` (`[0.4579, 0.6068]`) | `3.4167` (`[1.7083, 5.3750]`) | `0.3284` (`[0.2932, 0.4064]`) | `0.9091` (`[0.8590, 0.9482]`) | `1.2083` (`[0.5417, 2.1667]`) | `0.8322` (`[0.8064, 0.8709]`) | `0.8048` (`[0.7804, 0.8278]`) | `443` / `82` | `290` / `29` |
| `bge_topic` | `0.8415` (`[0.8151, 0.8791]`) | `0.5051` (`[0.4611, 0.5784]`) | `3.5000` (`[1.3333, 6.1667]`) | `0.3364` (`[0.2960, 0.3782]`) | `0.9167` (`[0.8845, 0.9509]`) | `1.1250` (`[0.4156, 2.0000]`) | `0.8116` (`[0.7815, 0.8630]`) | `0.7752` (`[0.7485, 0.8149]`) | `446` / `84` | `297` / `27` |
| `hybrid_oof` | `0.8535` (`[0.8293, 0.8692]`) | `0.4949` (`[0.4518, 0.5838]`) | `3.1250` (`[1.6250, 5.0000]`) | `0.3862` (`[0.3409, 0.4436]`) | `0.9266` (`[0.9048, 0.9474]`) | `1.1250` (`[0.5000, 1.9167]`) | `0.8386` (`[0.8157, 0.8745]`) | `0.8056` (`[0.7817, 0.8276]`) | `437` / `75` | `341` / `27` |
| `mv98_trained_modernbert_base` | `0.7710` (`[0.6990, 0.8699]`) | `0.4994` (`[0.4294, 0.6430]`) | `5.4583` (`[1.9573, 10.3333]`) | `0.1461` (`[0.0844, 0.2537]`) | `0.8269` (`[0.7569, 0.9346]`) | `1.1250` (`[0.2917, 2.3760]`) | `0.7554` (`[0.6897, 0.8535]`) | `0.7488` (`[0.7168, 0.8006]`) | `441` / `131` | `129` / `27` |
| `mv98_hybrid_trained_cooc_oof` | `0.8831` (`[0.8549, 0.9118]`) | `0.4960` (`[0.4465, 0.5886]`) | `2.4167` (`[1.1667, 4.0000]`) | `0.3930` (`[0.3460, 0.4604]`) | `0.9253` (`[0.8891, 0.9578]`) | `1.1667` (`[0.4583, 2.1260]`) | `0.8443` (`[0.8229, 0.8828]`) | `0.8095` (`[0.7867, 0.8353]`) | `438` / `58` | `347` / `28` |
| `mv84_init_missing_large` | `0.8693` (`[0.8271, 0.9148]`) | `0.4972` (`[0.4613, 0.5721]`) | `2.7500` (`[1.1667, 4.7094]`) | `0.3058` (`[0.2631, 0.3791]`) | `0.8970` (`[0.8450, 0.9592]`) | `1.2917` (`[0.3333, 2.6667]`) | `0.8348` (`[0.7953, 0.8937]`) | `0.8041` (`[0.7852, 0.8352]`) | `439` / `66` | `270` / `31` |
| `mv84_init_missing_large_cal_oof` | `0.8532` (`[0.8149, 0.8986]`) | `0.4938` (`[0.4617, 0.5515]`) | `3.1250` (`[1.2083, 5.5417]`) | `0.3454` (`[0.3004, 0.4229]`) | `0.9215` (`[0.8775, 0.9779]`) | `1.0833` (`[0.1667, 2.3750]`) | `0.8352` (`[0.8111, 0.8787]`) | `0.7963` (`[0.7804, 0.8206]`) | `436` / `75` | `305` / `26` |
| `hybrid_mv84_large_cooc_oof` | `0.8762` (`[0.8500, 0.9013]`) | `0.4972` (`[0.4704, 0.5636]`) | `2.5833` (`[1.1250, 4.2917]`) | `0.3873` (`[0.3547, 0.4438]`) | `0.9370` (`[0.9040, 0.9594]`) | `0.9583` (`[0.4583, 1.6250]`) | `0.8472` (`[0.8272, 0.8831]`) | `0.8108` (`[0.7902, 0.8355]`) | `439` / `62` | `342` / `23` |
| `hybrid_mv84_large_mv98_cooc_oof` | `0.8822` (`[0.8594, 0.9033]`) | `0.5006` (`[0.4720, 0.5581]`) | `2.4583` (`[1.1250, 4.0000]`) | `0.3975` (`[0.3618, 0.4621]`) | `0.9286` (`[0.8978, 0.9534]`) | `1.1250` (`[0.5000, 1.9167]`) | `0.8472` (`[0.8279, 0.8825]`) | `0.8101` (`[0.7885, 0.8355]`) | `442` / `59` | `351` / `27` |

### 2. Ranking & Operating-Point Metrics — 6 Primary `MV-105` Arms

| Arm | `precision_at_r50` (95% CI) | `recall_at_r50` (95% CI) | `unperturbed_ff_per_doc_at_r50` (95% CI) | `recall_at_1ff` (95% CI) | `precision_at_1ff` (95% CI) | `realized_ff_per_doc_at_1ff` (95% CI) | `pr_auc` (95% CI) | `roc_auc` (95% CI) | `tp/fp@r50` | `tp/fp@1ff` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv105_funnel_qwen4` | `0.6996` (`[0.6466, 0.7692]`) | `0.5379` (`[0.5070, 0.5724]`) | `8.5000` (`[3.1667, 15.0417]`) | `0.1065` (`[0.0552, 0.1530]`) | `0.8624` (`[0.7605, 0.9857]`) | `0.6250` (`[0.0417, 1.5833]`) | `0.6824` (`[0.6399, 0.7484]`) | `0.6997` (`[0.6573, 0.7226]`) | `475` / `204` | `94` / `15` |
| `mv105_funnel_qwen38` | `0.5358` (`[0.4825, 0.6295]`) | `1.0000` (`[1.0000, 1.0000]`) | `31.8750` (`[10.9573, 57.2094]`) | `0.0680` (`[0.0397, 0.0891]`) | `0.8219` (`[0.7164, 0.9070]`) | `0.5417` (`[0.1667, 1.0417]`) | `0.5574` (`[0.5079, 0.6465]`) | `0.5256` (`[0.5110, 0.5345]`) | `883` / `765` | `60` / `13` |
| `mv105_funnel_2m_qwen` | `0.6996` (`[0.6466, 0.7692]`) | `0.5379` (`[0.5070, 0.5724]`) | `8.5000` (`[3.1667, 15.0417]`) | `0.1302` (`[0.0745, 0.1790]`) | `0.8582` (`[0.7618, 0.9562]`) | `0.7917` (`[0.1667, 1.7500]`) | `0.6855` (`[0.6449, 0.7505]`) | `0.7010` (`[0.6593, 0.7236]`) | `475` / `204` | `115` / `19` |
| `two_layer_mv101_qwen4_oof` | `0.8835` (`[0.8453, 0.9209]`) | `0.4983` (`[0.4668, 0.5685]`) | `2.4167` (`[0.9583, 4.2500]`) | `0.3567` (`[0.3247, 0.4098]`) | `0.9265` (`[0.8885, 0.9658]`) | `1.0417` (`[0.3740, 1.9167]`) | `0.8410` (`[0.8191, 0.8824]`) | `0.8061` (`[0.7886, 0.8328]`) | `440` / `58` | `315` / `25` |
| `two_layer_mv101_qwen38_oof` | `0.8795` (`[0.8410, 0.9124]`) | `0.4960` (`[0.4621, 0.5675]`) | `2.5000` (`[1.0833, 4.3333]`) | `0.3726` (`[0.3382, 0.4335]`) | `0.9242` (`[0.8898, 0.9527]`) | `1.1250` (`[0.4583, 2.0417]`) | `0.8377` (`[0.8152, 0.8784]`) | `0.8070` (`[0.7878, 0.8346]`) | `438` / `60` | `329` / `27` |
| `two_layer_mv101_qwen2m_oof` | `0.8765` (`[0.8319, 0.9163]`) | `0.4904` (`[0.4586, 0.5594]`) | `2.5417` (`[1.0417, 4.5417]`) | `0.3556` (`[0.3197, 0.4141]`) | `0.9235` (`[0.8899, 0.9556]`) | `1.0833` (`[0.4583, 1.9167]`) | `0.8397` (`[0.8168, 0.8817]`) | `0.8078` (`[0.7895, 0.8346]`) | `433` / `61` | `314` / `26` |

### 3. Paired Differences (`len_gated_ge8`, 2,000 Cluster Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv105_funnel_qwen4` − `hybrid_mv84_large_cooc_oof` | `-0.1648` (`[-0.1969, -0.1229]`) | `-0.2809` (`[-0.3812, -0.2142]`) |
| `mv105_funnel_qwen4` − `hybrid_oof` | `-0.1561` (`[-0.1882, -0.1133]`) | `-0.2797` (`[-0.3793, -0.1944]`) |
| `mv105_funnel_qwen38` − `hybrid_mv84_large_cooc_oof` | `-0.2898` (`[-0.3249, -0.2304]`) | `-0.3194` (`[-0.3932, -0.2811]`) |
| `mv105_funnel_qwen38` − `hybrid_oof` | `-0.2811` (`[-0.3162, -0.2222]`) | `-0.3182` (`[-0.3960, -0.2614]`) |
| `mv105_funnel_2m_qwen` − `hybrid_mv84_large_cooc_oof` | `-0.1618` (`[-0.1915, -0.1215]`) | `-0.2571` (`[-0.3601, -0.1903]`) |
| `mv105_funnel_2m_qwen` − `hybrid_oof` | `-0.1531` (`[-0.1828, -0.1129]`) | `-0.2559` (`[-0.3598, -0.1692]`) |
| `two_layer_mv101_qwen4_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0062` (`[-0.0131, +0.0046]`) | `-0.0306` (`[-0.0599, +0.0026]`) |
| `two_layer_mv101_qwen4_oof` − `hybrid_oof` | `+0.0025` (`[-0.0080, +0.0178]`) | `-0.0294` (`[-0.0840, +0.0361]`) |
| `two_layer_mv101_qwen38_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0095` (`[-0.0182, +0.0028]`) | `-0.0147` (`[-0.0413, +0.0123]`) |
| `two_layer_mv101_qwen38_oof` − `hybrid_oof` | `-0.0009` (`[-0.0129, +0.0177]`) | `-0.0136` (`[-0.0623, +0.0473]`) |
| `two_layer_mv101_qwen2m_oof` − `hybrid_mv84_large_cooc_oof` | `-0.0076` (`[-0.0167, +0.0051]`) | `-0.0317` (`[-0.0584, +0.0009]`) |
| `two_layer_mv101_qwen2m_oof` − `hybrid_oof` | `+0.0011` (`[-0.0114, +0.0191]`) | `-0.0306` (`[-0.0836, +0.0384]`) |
| `two_layer_mv101_qwen4_oof` − `mv105_funnel_qwen4` | `+0.1586` (`[+0.1238, +0.1916]`) | `+0.2503` (`[+0.2072, +0.3334]`) |
| `two_layer_mv101_qwen38_oof` − `mv105_funnel_qwen38` | `+0.2803` (`[+0.2280, +0.3150]`) | `+0.3046` (`[+0.2739, +0.3744]`) |
| `two_layer_mv101_qwen2m_oof` − `mv105_funnel_2m_qwen` | `+0.1542` (`[+0.1207, +0.1867]`) | `+0.2254` (`[+0.1754, +0.3198]`) |

### 4. Binary Operating Points (`len_gated_ge8`)

| Operating Point | `total_flagged` (`tp` / `fp`) | `precision` (95% CI) | `recall` (95% CI) | `unperturbed_ff_per_doc` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `missing_flag_qwen4_35b` | `201` (`153` / `48`) | `0.7612` (`[0.6903, 0.8527]`) | `0.1733` (`[0.1291, 0.2189]`) | `2.0000` (`[0.5833, 3.7083]`) |
| `missing_flag_qwen38_27b` | `65` (`55` / `10`) | `0.8462` (`[0.7631, 0.9375]`) | `0.0623` (`[0.0385, 0.0830]`) | `0.4167` (`[0.0833, 0.9167]`) |
| `missing_flag_2m_both` | `55` (`46` / `9`) | `0.8364` (`[0.7333, 0.9630]`) | `0.0521` (`[0.0281, 0.0717]`) | `0.3750` (`[0.0417, 0.8750]`) |
| `missing_flag_2m_either` | `211` (`162` / `49`) | `0.7678` (`[0.7068, 0.8425]`) | `0.1835` (`[0.1391, 0.2284]`) | `2.0417` (`[0.6250, 3.8333]`) |
| `expected_not_present_qwen4_35b` | `201` (`153` / `48`) | `0.7612` (`[0.6907, 0.8593]`) | `0.1733` (`[0.1288, 0.2212]`) | `2.0000` (`[0.5417, 3.6667]`) |
| `expected_not_present_qwen38_27b` | `65` (`55` / `10`) | `0.8462` (`[0.7619, 0.9429]`) | `0.0623` (`[0.0392, 0.0839]`) | `0.4167` (`[0.0833, 0.9167]`) |
| `expected_not_present_2m_both` | `55` (`46` / `9`) | `0.8364` (`[0.7308, 0.9643]`) | `0.0521` (`[0.0269, 0.0725]`) | `0.3750` (`[0.0417, 0.8750]`) |
| `expected_not_present_2m_either` | `211` (`162` / `49`) | `0.7678` (`[0.7068, 0.8495]`) | `0.1835` (`[0.1388, 0.2304]`) | `2.0417` (`[0.6250, 3.8333]`) |

---

## Per-Role Breakdown (`full_denominator`, All 8 Substantive Roles)

| Substantive Role | `n_pos` / `n_neg` | `hybrid_oof` (`pr_auc` / `recall_at_1ff`) | `hybrid_mv84_large_cooc_oof` (`pr_auc` / `recall_at_1ff`) | `mv105_funnel_qwen4` (`pr_auc` / `recall_at_1ff`) | `mv105_funnel_qwen38` (`pr_auc` / `recall_at_1ff`) | `mv105_funnel_2m_qwen` (`pr_auc` / `recall_at_1ff`) | `two_layer_mv101_qwen4_oof` (`pr_auc` / `recall_at_1ff`) | `two_layer_mv101_qwen38_oof` (`pr_auc` / `recall_at_1ff`) | `two_layer_mv101_qwen2m_oof` (`pr_auc` / `recall_at_1ff`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | `91` / `202` | `0.4679` / `0.3187` | `0.5424` / `0.3407` | `0.4591` / `0.1319` | `0.3595` / `0.0989` | `0.4737` / `0.1648` | `0.5379` / `0.3736` | `0.5446` / `0.3846` | `0.5480` / `0.3956` |
| `state_limitation_or_caveat` | `137` / `156` | `0.6530` / `0.4307` | `0.6805` / `0.4964` | `0.5094` / `0.0584` | `0.4732` / `0.0219` | `0.5105` / `0.0657` | `0.6612` / `0.4526` | `0.6863` / `0.4818` | `0.6695` / `0.4818` |
| `compare_or_contrast` | `58` / `235` | `0.5025` / `0.5517` | `0.4827` / `0.5000` | `0.3706` / `0.4310` | `0.1980` / `0.0000` | `0.3706` / `0.4310` | `0.4501` / `0.4483` | `0.4490` / `0.4483` | `0.4500` / `0.4483` |
| `define_or_classify` | `64` / `229` | `0.3943` / `0.3125` | `0.3998` / `0.3438` | `0.3051` / `0.1562` | `0.2184` / `0.0000` | `0.3051` / `0.1562` | `0.3571` / `0.3125` | `0.3711` / `0.3281` | `0.3567` / `0.3125` |
| `describe_method_or_procedure` | `107` / `186` | `0.5574` / `0.3738` | `0.5518` / `0.3551` | `0.4757` / `0.2243` | `0.3830` / `0.0187` | `0.4780` / `0.2243` | `0.5477` / `0.3271` | `0.5387` / `0.3271` | `0.5513` / `0.3551` |
| `report_finding_or_observation` | `260` / `33` | `0.9493` / `0.9731` | `0.9508` / `0.9538` | `0.9100` / `0.7692` | `0.8926` / `0.0692` | `0.9125` / `0.7692` | `0.9315` / `0.9615` | `0.9417` / `0.9538` | `0.9403` / `0.9462` |
| `explain_mechanism_or_cause` | `172` / `121` | `0.7937` / `0.5233` | `0.7961` / `0.5233` | `0.6083` / `0.1744` | `0.5954` / `0.2093` | `0.6177` / `0.1919` | `0.7693` / `0.4651` | `0.7542` / `0.4884` | `0.7557` / `0.4767` |
| `provide_background_or_context` | `232` / `61` | `0.8826` / `0.6293` | `0.9011` / `0.6810` | `0.8291` / `0.2284` | `0.8028` / `0.0862` | `0.8350` / `0.2500` | `0.8951` / `0.7112` | `0.9005` / `0.7026` | `0.8997` / `0.7112` |

---

## Stage-2 Local LLM Verifier Telemetry

### 1. Journal & Execution Reliability (`1,458` Funnel Candidates per Arm)

| Model Arm | Model ID | `max_tokens` | `requests_sent` | `items_ok` | `items_failed` | `items_skipped_resume` | `http_errors` | `parse_repairs` | `schema_fallbacks` | `truncated_max_tokens` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen38_27b` | `qwen3.8-27b-hq` | `8192` | `1460` | `1458` | `0` | `0` | `0` | `0` | `0` | `0` |
| `qwen4_35b` | `qwen4-35b-a3b-iq4` | `16384` | `1460` | `1458` | `0` | `0` | `0` | `0` | `0` | `0` |

### 2. Verifier Response Rates, Mean Severity & `reason_code` Distribution

| Model Arm | Slice | `n` | `role_expected_rate` | `role_already_present_rate` | `expected_and_not_present_rate` | `missing_flag_rate` | `mean_missing_severity` | `clear_gap_expected` | `partial_gap_helpful` | `already_covered` | `out_of_scope_for_section` | `too_short_or_unclear` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen38_27b` | `funnel_all` | `1458` | `0.3320` | `0.4314` | `0.0754` | `0.0754` | `0.5864` | `108` | `2` | `548` | `800` | `0` |
| `qwen38_27b` | `funnel_pos` | `949` | `0.4099` | `0.5026` | `0.0896` | `0.0896` | `0.6976` | `84` | `1` | `418` | `446` | `0` |
| `qwen38_27b` | `funnel_neg` | `509` | `0.1866` | `0.2986` | `0.0491` | `0.0491` | `0.3792` | `24` | `1` | `130` | `354` | `0` |
| `qwen4_35b` | `funnel_all` | `1458` | `0.4993` | `0.3587` | `0.2112` | `0.2112` | `2.4492` | `169` | `139` | `465` | `682` | `3` |
| `qwen4_35b` | `funnel_pos` | `949` | `0.5827` | `0.4152` | `0.2350` | `0.2350` | `2.6122` | `134` | `89` | `357` | `366` | `3` |
| `qwen4_35b` | `funnel_neg` | `509` | `0.3438` | `0.2534` | `0.1670` | `0.1670` | `2.1454` | `35` | `50` | `108` | `316` | `0` |

**Diagnostic Interpretation (LLM-built / provisional):** Unlike `G-05` placement (`MV-96`/`MV-100`/`MV-103`), where the same two local reasoning LLMs delivered large positive gains over fast detectors (`+0.15` to `+0.17` `PR-AUC`), zero-shot local LLM missing-move verification on deleted-role sections fails to add signal above `MV-101`'s `hybrid_mv84_large_cooc_oof` (`PR-AUC = 0.8187`, `recall_at_1ff = 0.3078` on `full_denominator`; `0.8472` / `0.3873` on `len_gated_ge8`):
1. **Severe under-flagging and "already covered" attribution on true deletions:** Across the `949` admitted deleted-role positives (`funnel_pos`), `qwen38_27b` marks `role_already_present = 50.26%` (`418` `already_covered` + `446` `out_of_scope_for_section`) and only sets `missing_flag = true` on `8.96%` (`85/949`, mean severity `0.6976`), while `qwen4_35b` marks `role_already_present = 41.52%` (`357` `already_covered` + `366` `out_of_scope_for_section`) and sets `missing_flag = true` on `23.50%` (`223/949`, mean severity `2.6122`).
2. **Weak funnel-only discrimination:** Funnel-only `missing_severity / 10` scores lag `hybrid_mv84_large_cooc_oof` substantially (`mv105_funnel_2m_qwen` `PR-AUC = 0.6520`, `delta_pr_auc = -0.1668` `[-0.1960, -0.1219]`; `mv105_funnel_qwen38` `PR-AUC = 0.5039`, `delta_pr_auc = -0.3149` `[-0.3485, -0.2601]`).
3. **Two-layer OOF fusion does not improve over fast layer:** Adding `slow_score` and `funnel_indicator` to `MV-101`'s fast features yields a slight non-significant dip vs `hybrid_mv84_large_cooc_oof` across all three two-layer arms (`two_layer_mv101_qwen2m_oof`: `PR-AUC = 0.8106`, `delta_pr_auc = -0.0081` `[-0.0150, +0.0037]`; `recall_at_1ff = 0.2765`, `delta_recall_at_1ff = -0.0312` `[-0.0878, +0.0159]`), with the same null pattern on `len_gated_ge8` (`delta_pr_auc = -0.0076` `[-0.0167, +0.0051]`).

---

## Compute Leases & D-089 Unload Outcomes (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 premise `verify-freeze` | `4a83ef2234` | `cpu:2` | 2 | `< 1m` | 0 | `ok = true`, `files = ["freeze.json"]`, `freeze_sha256` & `record_sha256` exact |
| Step 2 `build-funnel` | `3c06d5e380` | `cpu:2` | 2 | `23s` | 0 | `selected_recall_target = 0.85`, `fallback_triggered = false`, `1,458` candidates, parity check exact (`344` fields, `max_abs_diff = 0.0`) |
| Arm 1 `verify --model-arm qwen38_27b` | `494103fe96` | `llm=qwen3.8-27b-hq` | 2 | `45m` | 0 | Revised to `25m` remaining at 30m mark; `1,460` requests (`2` smoke + `1,458` live), `items_ok = 1458`, `items_failed = 0`, `$0.00` USD |
| Arm 1 D-089 conditional unload (`qwen38_27b`) | `44cc03fcc6` | `llm=qwen3.8-27b-hq` | n/a | `< 1m` | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (another queued lease claimed `c2.qwen3.8-27b-hq`, so left loaded per D-089) |
| Arm 2 `verify --model-arm qwen4_35b` | `79c2d4cf88` | `llm=qwen4-35b-a3b-iq4` | 2 | `20m` | 0 | `1,460` requests (`2` smoke + `1,458` live), `items_ok = 1458`, `items_failed = 0`, `$0.00` USD |
| Arm 2 D-089 conditional unload (`qwen4_35b`) | `2c1ce722e8` | `llm=qwen4-35b-a3b-iq4` | n/a | `< 1m` | 0 | `already unloaded: qwen4-35b-a3b-iq4` |
| Step 2 `evaluate` | `5c64e43a74` | `cpu:4` | 4 | `35s` | 0 | `ok = true`, 10-arm parity check exact (`344` fields, `max_abs_diff = 0.0`), all 3 pre-registered verdicts emitted |

---

## Pinned Step-2 Artifact Manifest (SHA-256)

All private Step-2 artifacts reside gitignored under `/work/embed-write/output/moves/mv105-r313/`:

| File | SHA-256 |
| --- | --- |
| `freeze.json` | `aa1144a556ab268ec4a1c7b0ceeaca7bf8d9df4a0e75ce80a64017ca7ebe37b3` |
| `funnel_manifest.json` | `cc4a81efe554835fdcc1cb80b7a853052a87d5a9f8132c0d140df117401ef71e` |
| `missing_qwen38_27b.jsonl` | `5870e6951d7cf18d3fbf9a495e0cba850b5e2bd3eabdd4823ec2fd9393bfba86` |
| `verify_summary_qwen38_27b.json` | `8ac1d6e769552a6c5beab788928fcdd94346f65bd9716fc02c015832f82d31c7` |
| `missing_qwen4_35b.jsonl` | `230ff55defdf6d626c158159d793644182fc7f5e78a7dbaa3e676483890ca209` |
| `verify_summary_qwen4_35b.json` | `bd2685a641d286f149ffdcf0cd18e430f59a6301e4c88399a677b844dba5ceb5` |
| `results.json` | `147684e4e7675bfb7eba7c7177ca28c089c3a1c2350a5e7ac4884dc72db5f6c4` |

---

## Residuals, Scope & Governance Boundaries

- **Strictly read-only on frozen Step 1:** Zero edits to `experiments/d112_mv101_missing_move_slow_verifier.py`, `experiments/preregistration/d112_mv101_missing_move_slow_verifier.json`, `tests/test_d112_mv101_missing_move_slow_verifier.py`, `docs/discovery/d112-mv101-missing-move-slow-verifier-r313.md`, `docs/todo*.md`, `docs/decisions.md`, or any prior `experiments/*.py` or `output/moves/` directories. Only this tracked discovery results document is added in this PR.
- **Privacy (I9):** Zero private corpus text, zero document IDs, zero section IDs, zero headings, zero item IDs, and zero sentence 6-grams appear in this document or PR.
- **Provisional / LLM-built (D-110, D-115):** NOT a `G-05` pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, keeps locked private `test_half` untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
