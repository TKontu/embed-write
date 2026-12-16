# MV-95 · D-112 `5×` `ModernBERT-base` (`MV-88`) vs `ModernBERT-large` (`MV-84`) Complete `G-04` / `G-03` (`EX-02`) / `LY-01` Live-Editor Deployment Frontier: Step 2 Results

> **Disclaimer (D-110, D-112, D-115, D-034, D-039, D-023, I9):** This is a strictly **LLM-built / provisional** live-editor deployment-frontier discovery benchmark comparing `5×` `ModernBERT-base` (`149M`, `MV-88`) against `5×` `ModernBERT-large` (`395M`, `MV-84`) across `K=1` and `K=3` on all `24` non-MV-33 discovery documents (`6,037` zero-overlap eval sentences / `327` unique sections / `5` verbatim document folds, zero document leakage; `4,102` agreed-role sentences on `role` and Part B; private `test_half` untouched) using **100% locally cached offline models (invariant I9, `$0.00` USD cloud spend, `0` LLM requests, `0` new training fits)**. It is **NOT** a `G-03` or `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.

- **Row & lane:** MV-95 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A491` (2026-12-16), follow-up to D-034-approved MV-95 Step 1 (`PR #1565`, merge `8781a6564cf9dd2e15a86e2e0c335d45e87000d5`, strong-model D-034 re-review `ready` `issuecomment-7785316879`, `0` blocking, `0` material, `0` nits).
- **Frozen inputs & code integrity:** Zero Step 1 code, test, preregistration, doc, or freeze files were modified. `experiments/d112_5x_base_vs_large_deployment_frontier.py` (`49adfd742553bf416a8cbdb09d04b58745001ac133549927dedfe9d3dcfeef97`), `experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json` (`f4925fcad95b0ab3800f5a05add045e9ee73486044bf741b6852017e26071b53`), and `/work/embed-write/output/moves/mv95-r313/freeze.json` (`7e42cc732c28e8d553f7e25af6faf35c8d9127babc3759af218f8fa7422aa083`) remained byte-identical before and after Step 2.
- **Bootstrap, parity & reproducibility:** All confidence intervals are `2,000`-draw whole-document cluster bootstrap 95% CIs across `24` documents (`n_valid_draws = 2000` / `valid_draws = 2000` on every metric and paired delta; seeds `PART_A_SEED = 95100`, `PART_B_SEED = 95200`, `PART_C_SEED = 95300`). Fail-closed parity checks against pinned upstream results passed with **`0.0` max absolute difference** (`atol = 1e-12`): `mv90_mv84_parity_ok = true` (`mv90_max_abs_diff = 0.0`), `mv92_bge_and_mv84_parity_ok = true` (`mv92_max_abs_diff = 0.0`).
- **Hardware & offline execution (D-069, D-081, I9):** GPU extraction ran on `NVIDIA GeForce RTX 3090` (`cuda:0`, `CUDA_VISIBLE_DEVICES=0`, `bf16` autocast, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `5.2 GB` peak GPU memory) under `gq` lease `ea3e3f2790`. CPU evaluation ran under `gq` lease `cbb5e9069b` (`cpu:4`, thread cap `4`, `6m 47s` wall).
- **Unwired by design:** `experiments/d112_5x_base_vs_large_deployment_frontier.py` remains CLI-only and unwired in product code until `G-03`/`G-04` pass.

## Exhaustive Pre-Registered Verdicts (`evaluate_verdicts`, 4 Axes)

| Verdict Axis | Pre-Registered Rule | Exact Observed Threshold Check(s) | Verdict |
| --- | --- | --- | --- |
| `base_triage_viability_verdict` | `base_clears_g04_bounds_and_triage_close_to_large` if `MV-88 role_err <= 0.30` AND all `7` passing marks `err <= 0.10` AND paired `g04_10pct_coverage` (`mv88_k3 - mv84_k3`) `ci_lo >= -0.10`; `base_clears_g04_bounds_with_wider_triage_gap` if visibility bounds hold otherwise; else `base_fails_g04_visibility_bounds` | `MV-88 role_err = 0.2470 <= 0.30` (pass) AND worst passing mark `evaluative err = 0.0667 <= 0.10` (pass); however paired `g04_10pct_coverage` `mv88_k3 - mv84_k3 = -0.1243`, `ci_lo = -0.1447 < -0.10` (wider triage gap) | **`base_clears_g04_bounds_with_wider_triage_gap`** |
| `base_exemplar_retrieval_verdict` | `base_oof_matches_large_and_beats_bge` if `mv88(raw) - bge(doc_centred)` `ΔP@5 ci_lo > 0` AND `ΔMRR ci_lo > 0` AND `mv88(raw) - mv84(raw)` `ΔP@5 ci_lo >= -0.03`; `base_oof_beats_bge_but_trails_large` if beats BGE otherwise; else `base_oof_fails_to_beat_bge` | `mv88(raw) - bge(doc_centred)`: `ΔP@5 = +0.2036 [+0.1860, +0.2249]` (`ci_lo > 0`), `ΔMRR = +0.1408 [+0.1278, +0.1599]` (`ci_lo > 0`); however `mv88(raw) - mv84(raw)`: `ΔP@5 = -0.0549 [-0.0661, -0.0445]` (`ci_lo = -0.0661 < -0.03`) | **`base_oof_beats_bge_but_trails_large`** |
| `live_latency_budget_verdict` | `both_k3_under_100ms` if both `K=3` `p95 <= 100.0`; `base_k3_or_k1_unlocks_100ms_budget` if `MV-88 K=3 p95 <= 100.0` OR (`MV-88 K=1 p95 <= 100.0` AND `MV-84 K=3 p95 > 100.0`); else `only_k1_or_neither_under_100ms` | `MV-88 K=3 p95 = 105.08 ms > 100.0`, `MV-84 K=3 p95 = 195.15 ms > 100.0`, and `MV-88 K=1 p95 = 40.55 ms <= 100.0` (note: `MV-84 K=1 p95 = 67.28 ms` also `<= 100.0`) | **`base_k3_or_k1_unlocks_100ms_budget`** |
| `recommended_fast_layer_verdict` | `deploy_large_k3` if `MV-84 K=3 p95 <= 100.0`; else `deploy_large_k1` if `MV-84 K=1 p95 <= 100.0` AND `mv84_k1_mean_minus_mv88_k3` `role_kappa ci_lo > 0`; else `deploy_base_k3` if `MV-88 K=3 p95 <= 100.0`; else `deploy_base_k1` | `MV-84 K=3 p95 = 195.15 ms > 100.0`; `MV-84 K=1 p95 = 67.28 ms <= 100.0` AND `mv84_k1_mean - mv88_k3` `Δrole_kappa = +0.0314 [+0.0196, +0.0437]` (`ci_lo = +0.0196 > 0.0`) | **`deploy_large_k1`** |

**Headline scientific takeaway (provisional, LLM-built):**
1. **`ModernBERT-large` `K=1` (`MV-84 K=1`) strictly dominates `ModernBERT-base` `K=3` (`MV-88 K=3`) on BOTH latency and `role` operational quality (`deploy_large_k1`):** on the `NVIDIA GeForce RTX 3090`, neither 3-seed ensemble clears the `LY-01` `< 100 ms/section` `p95` budget (`MV-84 K=3 p95 = 195.15 ms`, `MV-88 K=3 p95 = 105.08 ms`), whereas single-seed `MV-84 K=1` clears it comfortably (`p95 = 67.28 ms`, `median = 21.15 ms`, `mean = 28.68 ms`, `98.47%` of sections `< 100 ms`, `1,595.13 MB` peak VRAM — `2.07×` faster mean and `235 MB` lower VRAM than `MV-88 K=3`), while simultaneously delivering **`+0.0314` higher `role κ`** (`[+0.0196, +0.0437]`), **`+9.92` pp higher `g04_10pct_policy` accepted coverage** (`[+0.0787, +0.1194]`), **`-0.0203` lower `AURC`** (`[-0.0276, -0.0145]`), and **`-0.0727` lower scaled `NLL`** (`[-0.1017, -0.0501]`) than `MV-88 K=3`.
2. **`MV-88` (`base`) clears `G-04` visibility bounds but leaves a `-12.43` pp `g04_10pct` triage-coverage gap to `MV-84` (`base_clears_g04_bounds_with_wider_triage_gap`):** `MV-88 K=3` keeps `role` overall error at `0.2470` (`cautious`) and all `7` passing marks at `<= 0.0667` (`show_provisional`), but `g04_10pct_policy` coverage drops from `0.6455` (`MV-84 K=3`) to `0.5212` (`MV-88 K=3`, paired `Δ = -0.1243 [-0.1447, -0.1049]`).
3. **`MV-88` `768`-d OOF hidden vectors massively beat frozen `bge_m3_indep(doc_centred)` on cross-document exemplar retrieval (`EX-02`) but trail `MV-84` `1,024`-d (`base_oof_beats_bge_but_trails_large`):** `mv88_oof_hidden(raw)` achieves `P@5 = 0.5895` (`+0.2036` over `bge_m3_indep(doc_centred)`, `CI [+0.1860, +0.2249]`) and `MRR = 0.7217` (`+0.1408` over BGE, `CI [+0.1278, +0.1599]`), while trailing `mv84_oof_hidden(raw)` by `-0.0549` `P@5` (`[-0.0661, -0.0445]`) and `-0.0423` `MRR` (`[-0.0522, -0.0299]`).
4. **When `MV-88 K=1` matters:** if a stricter `< 50 ms` `p95` or `< 1 GB` VRAM envelope is ever needed (`p95 = 40.55 ms`, `100.0%` of sections `< 100 ms`, `654.07 MB` peak VRAM), `MV-88 K=1` is the only arm under `1 GB` VRAM, at the cost of `-0.0461` `role κ` and `-14.62` pp `g04_10pct_coverage` vs `MV-84 K=1`.

---

## Part A (`G-04.2` / `G-04.4` / `LY-03` / `LY-07`): `MV-88` 10-Head Audit & Paired `MV-88` vs `MV-84`

Fail-closed `MV-90` parity check on `MV-84`: **`mv90_mv84_parity_ok = true`**, **`mv90_max_abs_diff = 0.0`** (`atol = 1e-12`).

### A.1 `MV-88` (`K=3`) Overall `role` & Per-Role Visibility Bands (`4,102` Agreed Sents, `24` Docs)

| Head | `n_agreed` / `n_eval` | Overall Accuracy | Overall Error `1 - acc` (95% CI) | Overall Cohen's `κ` (95% CI) | Visibility Band | `n_valid_draws` |
| --- | ---: | ---: | --- | --- | --- | ---: |
| `MV-88` `role` (`9`-class) | `4,102 / 6,037` | `0.7530` | `0.2470` (`[0.2184, 0.2878]`) | `0.6828` (`[0.6387, 0.7109]`) | `cautious` | 2,000 |

*(Bands: `<= 0.10` = `show_provisional`, `(0.10, 0.30]` = `cautious`, `> 0.30` = `hide_provisional`.)*

| Role Class | `n_true` | `n_pred` | `1 - recall` | Recall Band | `1 - precision` | Precision Band |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `propose_or_recommend` | 303 | 273 | `0.2244` | `cautious` | `0.1392` | `cautious` |
| `state_limitation_or_caveat` | 279 | 253 | `0.3763` | `hide_provisional` | `0.3123` | `hide_provisional` |
| `compare_or_contrast` | 147 | 80 | `0.5578` | `hide_provisional` | `0.1875` | `cautious` |
| `define_or_classify` | 159 | 123 | `0.4025` | `hide_provisional` | `0.2276` | `cautious` |
| `describe_method_or_procedure` | 302 | 273 | `0.3179` | `hide_provisional` | `0.2454` | `cautious` |
| `report_finding_or_observation` | 1,500 | 1,704 | `0.1280` | `cautious` | `0.2324` | `cautious` |
| `explain_mechanism_or_cause` | 514 | 499 | `0.2938` | `cautious` | `0.2725` | `cautious` |
| `provide_background_or_context` | 790 | 809 | `0.2684` | `cautious` | `0.2855` | `cautious` |
| `other` | 108 | 88 | `0.3981` | `hide_provisional` | `0.2614` | `cautious` |

### A.2 `MV-88` (`K=3`) All `9` Binary Marks Visibility Audit at `0.50` and Nested-CV `t_oof`

#### Default Threshold `0.50`

| Mark (`*` = non-passing) | `n_agreed` | `n_pos_true` | `n_pos_pred` | `1 - acc` (95% CI) | `1 - F1` | `balanced_err` | `κ` (95% CI) | `TPR` / `TNR` | `F1` | Band |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | ---: | --- |
| `hedged` | 5,749 | 439 | 376 | `0.0186` (`[0.0141, 0.0226]`) | `0.1313` | `0.0989` | `0.8588` (`[0.8309, 0.8910]`) | `0.8064` / `0.9959` | `0.8687` | `show_provisional` |
| `boosted`* | 5,925 | 53 | 45 | `0.0091` (`[0.0062, 0.0137]`) | `0.5510` | `0.2944` | `0.4444` (`[0.2819, 0.5473]`) | `0.4151` / `0.9961` | `0.4490` | `show_provisional` |
| `cites_source` | 5,465 | 495 | 374 | `0.0335` (`[0.0169, 0.0544]`) | `0.2106` | `0.1567` | `0.7716` (`[0.6793, 0.8594]`) | `0.6929` / `0.9938` | `0.7894` | `show_provisional` |
| `quantified` | 5,734 | 948 | 941 | `0.0162` (`[0.0125, 0.0227]`) | `0.0492` | `0.0309` | `0.9411` (`[0.9100, 0.9553]`) | `0.9473` / `0.9910` | `0.9508` | `show_provisional` |
| `evaluative` | 5,199 | 999 | 904 | `0.0667` (`[0.0547, 0.0817]`) | `0.1823` | `0.1256` | `0.7769` (`[0.7419, 0.8070]`) | `0.7788` / `0.9700` | `0.8177` | `show_provisional` |
| `comparative_or_contrastive` | 5,699 | 263 | 193 | `0.0190` (`[0.0156, 0.0241]`) | `0.2368` | `0.1709` | `0.7535` (`[0.6790, 0.8049]`) | `0.6616` / `0.9965` | `0.7632` | `show_provisional` |
| `scope_or_limitation`* | 5,692 | 191 | 63 | `0.0348` (`[0.0249, 0.0470]`) | `0.7795` | `0.4299` | `0.2073` (`[0.1289, 0.2811]`) | `0.1466` / `0.9936` | `0.2205` | `show_provisional` |
| `causal_or_explanatory` | 5,383 | 1,046 | 970 | `0.0528` (`[0.0455, 0.0633]`) | `0.1409` | `0.0980` | `0.8267` (`[0.7776, 0.8525]`) | `0.8279` / `0.9760` | `0.8591` | `show_provisional` |
| `signposting_or_metadiscourse` | 5,814 | 309 | 251 | `0.0200` (`[0.0131, 0.0286]`) | `0.2071` | `0.1434` | `0.7825` (`[0.7098, 0.8431]`) | `0.7184` / `0.9947` | `0.7929` | `show_provisional` |

#### Nested-CV OOF Threshold `t_oof` (`fold != k`)

| Mark (`*` = non-passing) | `n_pos_pred` | `1 - acc` (95% CI) | `1 - F1` | `balanced_err` | `κ` (95% CI) | `TPR` / `TNR` | `F1` | Band | Per-Fold `t_oof` (`0..4`) |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: | --- | --- |
| `hedged` | 424 | `0.0165` (`[0.0129, 0.0203]`) | `0.1101` | `0.0664` | `0.8810` (`[0.8488, 0.9088]`) | `0.8747` / `0.9925` | `0.8899` | `show_provisional` | `[0.325, 0.325, 0.325, 0.325, 0.350]` |
| `boosted`* | 56 | `0.0100` (`[0.0070, 0.0158]`) | `0.5413` | `0.2668` | `0.4537` (`[0.2819, 0.5699]`) | `0.4717` / `0.9947` | `0.4587` | `show_provisional` | `[0.700, 0.325, 0.700, 0.325, 0.350]` |
| `cites_source` | 433 | `0.0366` (`[0.0223, 0.0553]`) | `0.2155` | `0.1393` | `0.7646` (`[0.6733, 0.8551]`) | `0.7354` / `0.9861` | `0.7845` | `show_provisional` | `[0.400, 0.450, 0.400, 0.250, 0.400]` |
| `quantified` | 968 | `0.0160` (`[0.0118, 0.0223]`) | `0.0480` | `0.0248` | `0.9424` (`[0.9118, 0.9577]`) | `0.9620` / `0.9883` | `0.9520` | `show_provisional` | `[0.375, 0.375, 0.375, 0.375, 0.375]` |
| `evaluative` | 1,009 | `0.0677` (`[0.0570, 0.0818]`) | `0.1753` | `0.1071` | `0.7827` (`[0.7448, 0.8121]`) | `0.8288` / `0.9569` | `0.8247` | `show_provisional` | `[0.375, 0.375, 0.375, 0.375, 0.375]` |
| `comparative_or_contrastive` | 225 | `0.0190` (`[0.0152, 0.0244]`) | `0.2213` | `0.1420` | `0.7689` (`[0.7074, 0.8119]`) | `0.7224` / `0.9936` | `0.7787` | `show_provisional` | `[0.375, 0.400, 0.275, 0.300, 0.375]` |
| `scope_or_limitation`* | 219 | `0.0527` (`[0.0342, 0.0796]`) | `0.7317` | `0.3709` | `0.2411` (`[0.1533, 0.3388]`) | `0.2880` / `0.9702` | `0.2683` | `show_provisional` | `[0.125, 0.225, 0.275, 0.175, 0.225]` |
| `causal_or_explanatory` | 985 | `0.0548` (`[0.0478, 0.0643]`) | `0.1452` | `0.0986` | `0.8210` (`[0.7764, 0.8482]`) | `0.8298` / `0.9730` | `0.8548` | `show_provisional` | `[0.500, 0.500, 0.500, 0.525, 0.350]` |
| `signposting_or_metadiscourse` | 281 | `0.0203` (`[0.0135, 0.0296]`) | `0.2000` | `0.1222` | `0.7893` (`[0.7237, 0.8467]`) | `0.7638` / `0.9918` | `0.8000` | `show_provisional` | `[0.450, 0.350, 0.350, 0.375, 0.375]` |

### A.3 `MV-88` (`K=3`) OOF Temperature Scaling, Calibration & Selective Triage

#### `MV-88` Multiclass `role` OOF Temperature Scaling (`max |g| = 5.27e-13 <= 1e-12`)

- Per-fold `T_k`: `[1.492148, 1.530586, 1.516100, 1.501047, 1.494933]` (`|g(u_k^*)| = [5.27e-13, 9.53e-17, 1.63e-17, 7.09e-17, 4.90e-13]`).

| Metric | `raw` (95% CI) | `oof_temp_scaled` (95% CI) | Paired `delta = scaled - raw` (95% CI) | `n_valid_draws` |
| --- | --- | --- | --- | ---: |
| `ECE` (10-bin) | `0.0744` (`[0.0584, 0.0975]`) | `0.0216` (`[0.0154, 0.0404]`) | `-0.0528` (`[-0.0714, -0.0271]`) | 2,000 |
| `NLL` (nats) | `0.7586` (`[0.6692, 0.9055]`) | `0.6938` (`[0.6182, 0.8087]`) | `-0.0648` (`[-0.0933, -0.0440]`) | 2,000 |
| `Brier` (multiclass) | `0.3607` (`[0.3226, 0.4204]`) | `0.3518` (`[0.3164, 0.4065]`) | `-0.0089` (`[-0.0148, -0.0042]`) | 2,000 |

#### `MV-88` Multiclass `role` Error Detection & Selective-Triage Curve (`max_prob`)

- `error_auroc = 0.7772` (`[0.7478, 0.7964]`), `error_pr_auc = 0.5136` (`[0.4684, 0.5552]`), `AURC = 0.1048` (`[0.0853, 0.1393]`), `AURC_oracle = 0.0334` (`[0.0258, 0.0461]`), `E-AURC = 0.0714` (`[0.0586, 0.0933]`).

| Target | `n_acc / n_tot` | `realized_coverage` (95% CI) | `escalation_rate` (95% CI) | `err_accepted` (95% CI) | `kappa_accepted` (95% CI) | `delta_kappa_selective` (95% CI) | Per-Fold `tau_k` (`0..4`) |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `cov = 0.50` | `2,050 / 4,102` | `0.4998` (`[0.4351, 0.5521]`) | `0.5002` (`[0.4479, 0.5649]`) | `0.0966` (`[0.0800, 0.1236]`) | `0.8639` (`[0.8355, 0.8855]`) | `+0.1812` (`[+0.1613, +0.2079]`) | `[0.903166, 0.889650, 0.894268, 0.892643, 0.904595]` |
| `cov = 0.60` | `2,465 / 4,102` | `0.6009` (`[0.5401, 0.6472]`) | `0.3991` (`[0.3528, 0.4599]`) | `0.1201` (`[0.1034, 0.1488]`) | `0.8367` (`[0.8081, 0.8588]`) | `+0.1539` (`[+0.1355, +0.1768]`) | `[0.834619, 0.819471, 0.821936, 0.818107, 0.834190]` |
| `cov = 0.70` | `2,872 / 4,102` | `0.7001` (`[0.6532, 0.7353]`) | `0.2999` (`[0.2647, 0.3468]`) | `0.1483` (`[0.1282, 0.1820]`) | `0.8020` (`[0.7681, 0.8259]`) | `+0.1193` (`[+0.1052, +0.1366]`) | `[0.748281, 0.736485, 0.738710, 0.736044, 0.748303]` |
| `cov = 0.80` | `3,282 / 4,102` | `0.8001` (`[0.7644, 0.8228]`) | `0.1999` (`[0.1772, 0.2356]`) | `0.1764` (`[0.1532, 0.2130]`) | `0.7685` (`[0.7319, 0.7939]`) | `+0.0857` (`[+0.0749, +0.0988]`) | `[0.650160, 0.649739, 0.641397, 0.641309, 0.654148]` |
| `cov = 0.90` | `3,690 / 4,102` | `0.8996` (`[0.8803, 0.9128]`) | `0.1004` (`[0.0872, 0.1197]`) | `0.2049` (`[0.1801, 0.2423]`) | `0.7337` (`[0.6939, 0.7608]`) | `+0.0509` (`[+0.0407, +0.0605]`) | `[0.539801, 0.538961, 0.538961, 0.539853, 0.542407]` |
| `cov = 1.00` | `4,102 / 4,102` | `1.0000` (`[1.0000, 1.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.2470` (`[0.2184, 0.2878]`) | `0.6828` (`[0.6387, 0.7109]`) | `+0.0000` (`[+0.0000, +0.0000]`) | `-inf` |
| `g04_10pct_policy` | `2,138 / 4,102` | `0.5212` (`[0.4664, 0.5589]`) | `0.4788` (`[0.4411, 0.5336]`) | `0.1020` (`[0.0821, 0.1349]`) | `0.8578` (`[0.8235, 0.8834]`) | `+0.1751` (`[+0.1542, +0.1990]`) | `[0.848986, 0.912436, 0.898964, 0.882780, 0.870125]` |

#### `MV-88` (`K=3`) All `9` Binary Marks Calibration & Triage Summary (`max |g| <= 9.56e-13`)

| Mark (`*` = non-passing) | `ECE` `raw -> scaled` | `NLL` `raw -> scaled` | `ΔNLL` (95% CI) | `error_auroc` (95% CI) | `AURC` | `E-AURC` |
| --- | --- | --- | --- | --- | ---: | ---: |
| `hedged` | `0.0060 -> 0.0046` | `0.0528 -> 0.0525` | `-0.0002` (`[-0.0009, +0.0006]`) | `0.9506` (`[0.9158, 0.9713]`) | `0.0013` | `0.0012` |
| `boosted`* | `0.0049 -> 0.0031` | `0.0274 -> 0.0259` | `-0.0015` (`[-0.0030, -0.0002]`) | `0.9696` (`[0.9551, 0.9824]`) | `0.0004` | `0.0003` |
| `cites_source` | `0.0112 -> 0.0096` | `0.0955 -> 0.0969` | `+0.0013` (`[-0.0011, +0.0035]`) | `0.9278` (`[0.9059, 0.9546]`) | `0.0034` | `0.0028` |
| `quantified` | `0.0053 -> 0.0038` | `0.0518 -> 0.0517` | `-0.0001` (`[-0.0011, +0.0006]`) | `0.9457` (`[0.9201, 0.9644]`) | `0.0011` | `0.0010` |
| `evaluative` | `0.0160 -> 0.0053` | `0.1717 -> 0.1677` | `-0.0040` (`[-0.0079, -0.0006]`) | `0.8994` (`[0.8862, 0.9121]`) | `0.0098` | `0.0075` |
| `comparative_or_contrastive` | `0.0082 -> 0.0045` | `0.0569 -> 0.0570` | `+0.0001` (`[-0.0015, +0.0013]`) | `0.9494` (`[0.9150, 0.9695]`) | `0.0013` | `0.0011` |
| `scope_or_limitation`* | `0.0200 -> 0.0107` | `0.1353 -> 0.1199` | `-0.0154` (`[-0.0320, -0.0035]`) | `0.8555` (`[0.8198, 0.8950]`) | `0.0070` | `0.0064` |
| `causal_or_explanatory` | `0.0132 -> 0.0066` | `0.1415 -> 0.1407` | `-0.0008` (`[-0.0030, +0.0014]`) | `0.9081` (`[0.8891, 0.9261]`) | `0.0069` | `0.0055` |
| `signposting_or_metadiscourse` | `0.0081 -> 0.0051` | `0.0640 -> 0.0608` | `-0.0032` (`[-0.0062, +0.0004]`) | `0.9422` (`[0.9307, 0.9543]`) | `0.0015` | `0.0013` |

### A.4 Paired Comparisons: `MV-88` `K=1` vs `K=3`, `MV-88` vs `MV-84`, and `MV-84 K=1` vs `MV-88 K=3` (`role`, `24` Docs)

| Paired Comparison (`A - B`) | `Δrole κ` (95% CI) | `Δoverall_err` (95% CI) | `Δnll_scaled` (95% CI) | `ΔAURC` (95% CI) | `Δg04_10pct_coverage` (95% CI) | `Δkappa@0.70` (95% CI) |
| --- | --- | --- | --- | --- | --- | --- |
| `MV-88 seed_0 - MV-88 K=3` | `-0.0061` (`[-0.0197, +0.0035]`) | `+0.0059` (`[-0.0017, +0.0167]`) | `+0.0261` (`[+0.0126, +0.0407]`) | `+0.0052` (`[+0.0009, +0.0111]`) | `-0.0310` (`[-0.0507, -0.0128]`) | `-0.0055` (`[-0.0173, +0.0037]`) |
| `MV-88 k1_mean - MV-88 K=3` | `-0.0147` (`[-0.0218, -0.0089]`) | `+0.0119` (`[+0.0075, +0.0179]`) | `+0.0404` (`[+0.0351, +0.0468]`) | `+0.0104` (`[+0.0087, +0.0136]`) | `-0.0470` (`[-0.0671, -0.0286]`) | `-0.0146` (`[-0.0233, -0.0057]`) |
| `MV-88 K=3 - MV-84 K=3` | `-0.0429` (`[-0.0525, -0.0341]`) | `+0.0324` (`[+0.0257, +0.0404]`) | `+0.1006` (`[+0.0784, +0.1327]`) | `+0.0262` (`[+0.0203, +0.0347]`) | `-0.1243` (`[-0.1447, -0.1049]`) | `-0.0459` (`[-0.0605, -0.0295]`) |
| `MV-88 seed_0 - MV-84 seed_0` | `-0.0360` (`[-0.0528, -0.0245]`) | `+0.0278` (`[+0.0185, +0.0419]`) | `+0.0988` (`[+0.0723, +0.1389]`) | `+0.0269` (`[+0.0193, +0.0397]`) | `-0.1453` (`[-0.1650, -0.1270]`) | `-0.0434` (`[-0.0625, -0.0275]`) |
| `MV-88 k1_mean - MV-84 k1_mean` | `-0.0461` (`[-0.0573, -0.0353]`) | `+0.0352` (`[+0.0268, +0.0448]`) | `+0.1131` (`[+0.0906, +0.1435]`) | `+0.0308` (`[+0.0252, +0.0398]`) | `-0.1462` (`[-0.1614, -0.1354]`) | `-0.0501` (`[-0.0608, -0.0400]`) |
| **`MV-84 k1_mean - MV-88 K=3`** | **`+0.0314` (`[+0.0196, +0.0437]`)** | **`-0.0232` (`[-0.0332, -0.0143]`)** | **`-0.0727` (`[-0.1017, -0.0501]`)** | **`-0.0203` (`[-0.0276, -0.0145]`)** | **`+0.0992` (`[+0.0787, +0.1194]`)** | **`+0.0355` (`[+0.0218, +0.0487]`)** |
| **`MV-84 seed_0 - MV-88 K=3`** | **`+0.0299` (`[+0.0170, +0.0437]`)** | **`-0.0219` (`[-0.0327, -0.0123]`)** | **`-0.0728` (`[-0.1081, -0.0463]`)** | **`-0.0217` (`[-0.0303, -0.0156]`)** | **`+0.1143` (`[+0.0910, +0.1333]`)** | **`+0.0379` (`[+0.0211, +0.0566]`)** |

On the `7` passing binary marks, `MV-84 k1_mean - MV-88 K=3` is near parity on `κ@0.50` (point deltas within `[-0.0140, +0.0273]`, with `6/7` CIs straddling `0` and only `quantified` slightly negative at `-0.0140 [-0.0297, -0.0037]`), while `MV-88 K=3 - MV-84 K=3` shows significant `nll_scaled` degradation on `evaluative` (`+0.0240 [+0.0159, +0.0329]`), `comparative_or_contrastive` (`+0.0105 [+0.0070, +0.0165]`), `causal_or_explanatory` (`+0.0168 [+0.0082, +0.0297]`), and `signposting_or_metadiscourse` (`+0.0049 [+0.0004, +0.0093]`).

---

## Part B (`G-03.3` / `G-03.4` / `EX-02`): `MV-88` `768`-d OOF Hidden Retrieval & Move Classification

OOF extraction meta (`NVIDIA GeForce RTX 3090`, `cuda:0`, `bf16`, `15` `MV-88` fold checkpoints): `oof_shape = [6037, 768]`, `wall_seconds = 26.9777 s`, `peak_vram_mb = 653.99 MB`. Fail-closed `MV-92` parity check on `bge_m3_indep(doc_centred)` and `mv84_oof_hidden(raw)`: **`mv92_bge_and_mv84_parity_ok = true`**, **`mv92_max_abs_diff = 0.0`** (`atol = 1e-12`). All Task 2 arms enforced **`same_doc_hits == 0`** across all `4,102` queries.

### B.1 Per-Arm Task 1 (Move Classification) & Task 2 (Cross-Document Exemplar Retrieval)

| Arm | Normalization | `n_eval` / `n_queries` | Task 1 `max_grad_inf` | Task 1 `macro_f1` (95% CI) | Task 1 `cohen_kappa` (95% CI) | `same_doc_hits` | Task 2 `P@1` (95% CI) | Task 2 `P@5` (95% CI) | Task 2 `MRR` (95% CI) |
| --- | --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |
| `mv88_oof_hidden` | `raw` | 4,102 | `8.36e-11` | `0.6949` (`[0.6531, 0.7255]`) | `0.6644` (`[0.6227, 0.6939]`) | 0 | `0.5970` (`[0.5551, 0.6328]`) | `0.5895` (`[0.5490, 0.6218]`) | `0.7217` (`[0.6890, 0.7465]`) |
| `mv88_oof_hidden` | `doc_centred` | 4,102 | `9.92e-11` | `0.6654` (`[0.6213, 0.6962]`) | `0.6238` (`[0.5658, 0.6594]`) | 0 | `0.6002` (`[0.5715, 0.6217]`) | `0.5921` (`[0.5559, 0.6206]`) | `0.7214` (`[0.6946, 0.7413]`) |
| `bge_m3_indep` | `doc_centred` | 4,102 | `9.97e-11` | `0.4397` (`[0.3957, 0.4806]`) | `0.4264` (`[0.3659, 0.4711]`) | 0 | `0.4178` (`[0.3739, 0.4470]`) | `0.3859` (`[0.3412, 0.4194]`) | `0.5810` (`[0.5423, 0.6076]`) |
| `mv84_oof_hidden` | `raw` | 4,102 | `9.89e-11` | `0.7384` (`[0.7008, 0.7700]`) | `0.7169` (`[0.6779, 0.7467]`) | 0 | `0.6570` (`[0.6091, 0.6904]`) | `0.6444` (`[0.6017, 0.6768]`) | `0.7640` (`[0.7282, 0.7884]`) |

### B.2 Paired Deltas (`MV-88` vs `bge_m3_indep` and `MV-84`, `24` Docs, `2,000` Draws)

| Paired Comparison | Task 1 `Δmacro_f1` (95% CI) | Task 1 `Δcohen_kappa` (95% CI) | Task 2 `ΔP@1` (95% CI) | Task 2 `ΔP@5` (95% CI) | Task 2 `ΔMRR` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| `mv88(raw) - bge(doc_centred)` | `+0.2551` (`[+0.2169, +0.2976]`) | `+0.2380` (`[+0.2043, +0.2849]`) | `+0.1792` (`[+0.1554, +0.2061]`) | `+0.2036` (`[+0.1860, +0.2249]`) | `+0.1408` (`[+0.1278, +0.1599]`) |
| `mv88(raw) - mv84(raw)` | `-0.0436` (`[-0.0598, -0.0309]`) | `-0.0525` (`[-0.0633, -0.0404]`) | `-0.0600` (`[-0.0750, -0.0406]`) | `-0.0549` (`[-0.0661, -0.0445]`) | `-0.0423` (`[-0.0522, -0.0299]`) |
| `mv88(doc_centred) - bge(doc_centred)` | `+0.2257` (`[+0.1917, +0.2605]`) | `+0.1974` (`[+0.1673, +0.2308]`) | `+0.1824` (`[+0.1584, +0.2142]`) | `+0.2061` (`[+0.1858, +0.2346]`) | `+0.1404` (`[+0.1233, +0.1640]`) |
| `mv88(doc_centred) - mv84(raw)` | `-0.0730` (`[-0.0997, -0.0532]`) | `-0.0931` (`[-0.1267, -0.0730]`) | `-0.0568` (`[-0.0794, -0.0260]`) | `-0.0524` (`[-0.0671, -0.0323]`) | `-0.0427` (`[-0.0601, -0.0221]`) |

---

## Part C (`LY-01`): Live Single-Section Streaming Latency & Peak VRAM (`< 100 ms/section`)

Measured on **`NVIDIA GeForce RTX 3090`** (`cuda:0`, `bf16` autocast, `batch_size = 1`, `10` warmup sections excluded, `torch.cuda.synchronize()` around each of all `327` sections, `fold-0` checkpoints, `2,000`-draw whole-document cluster bootstrap).

| Arm | `n_sections` | `median_ms` | `p95_ms` | `mean_ms` (95% CI) | `share_sections_under_100ms` (95% CI) | `peak_vram_mb` | Clears `p95 <= 100 ms`? |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `mv88_base_k1` (`149M`, `K=1`) | 327 | `20.08` | `40.55` | `22.19` (`[20.77, 24.93]`) | `1.0000` (`[1.0000, 1.0000]`) | `654.07` | **Yes** |
| `mv88_base_k3` (`149M`, `K=3`) | 327 | `53.39` | `105.08` | `59.51` (`[55.71, 67.90]`) | `0.9419` (`[0.8719, 0.9728]`) | `1,830.52` | No (`+5.08 ms` over) |
| **`mv84_large_k1` (`395M`, `K=1`)** | 327 | **`21.15`** | **`67.28`** | **`28.68` (`[24.83, 36.22]`)** | **`0.9847` (`[0.9603, 0.9961]`)** | **`1,595.13`** | **Yes (Recommended)** |
| `mv84_large_k3` (`395M`, `K=3`) | 327 | `65.30` | `195.15` | `85.63` (`[74.93, 106.51]`) | `0.8226` (`[0.6665, 0.9052]`) | `4,607.32` | No (`+95.15 ms` over) |

### Paired Latency Deltas & Mean Speedup Ratios (`A - B`, `speedup = mean_B / mean_A`)

| Paired Latency Comparison (`A - B`) | `Δmean_ms` (95% CI) | `Δshare_under_100ms` (95% CI) | `speedup_ratio_b_over_a` |
| --- | --- | --- | ---: |
| `mv88_base_k3 - mv84_large_k3` | `-26.12` (`[-38.74, -18.97]`) | `+0.1193` (`[+0.0621, +0.2200]`) | `1.4389×` |
| `mv88_base_k1 - mv84_large_k1` | `-6.49` (`[-11.49, -4.00]`) | `+0.0153` (`[+0.0039, +0.0397]`) | `1.2927×` |
| `mv88_base_k3 - mv84_large_k1` | `+30.83` (`[+29.78, +32.44]`) | `-0.0428` (`[-0.0919, -0.0199]`) | `0.4820×` (`MV-84 K=1` is `2.0748×` faster) |

---

## Compute Leases & Hardware (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Device | Exit | Outcome |
| --- | --- | --- | ---: | --- | ---: | --- |
| Premise `verify-freeze` | `a9fedddef4` | `cpu:2` | 2 | CPU | 0 | `ok = true`, `11 s`, strictly `['freeze.json']` before Step 2 |
| Step 2 `extract` | `ea3e3f2790` | `gpu.3090:8GB`, `cpu:2` | 2 | `NVIDIA GeForce RTX 3090` (`cuda:0`) | 0 | `oof_shape = [6037, 768]`, `327` sections benchmarked, `5.2 GB` peak GPU memory, `3m` runtime, 100% offline I9 |
| Step 2 `evaluate` | `cbb5e9069b` | `cpu:4` | 4 | CPU | 0 | `6m 47s` wall (`1.1` threads avg, `3.5` peak), `mv90_max_abs_diff = 0.0`, `mv92_max_abs_diff = 0.0`, all 4 verdicts computed |

*(Head-bound `verify-freeze`, privacy scan, `analysis.signal_gates`, and full `scripts/run_gate.py --jobs 8` leases at the exact final PR head SHA are recorded in the PR body and `/work/embed-write/.agent-runs/R313/incoming/A491-1.json`.)*

## SHA-256 Manifest (Step 1 + Step 2)

- **MV-95 private directory (`/work/embed-write/output/moves/mv95-r313/`):**
  - `freeze.json` (Step 1, byte-identical): `7e42cc732c28e8d553f7e25af6faf35c8d9127babc3759af218f8fa7422aa083`
  - `mv88_oof_vectors.npz` (Step 2 `extract`): `31ebecb123d0278b4d0372a2e71879788f248b2ee6240dbee0f3b8b8fd873e71`
  - `latency.json` (Step 2 `extract`): `7025121d5b92ca51fa6f146745a8137f15fe51cf685e03e7de3c45ecf11c5f86`
  - `results.json` (Step 2 `evaluate`): `218b69c645d2e70a945af6ee86a4c9e16fe8068efdc80b6f1e516bd0e27aca31`
- **Tracked frozen Step 1 preregistration & code (all byte-identical):**
  - `experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json`: `f4925fcad95b0ab3800f5a05add045e9ee73486044bf741b6852017e26071b53`
  - `experiments/d112_5x_base_vs_large_deployment_frontier.py`: `49adfd742553bf416a8cbdb09d04b58745001ac133549927dedfe9d3dcfeef97`
  - `experiments/d112_5x_g04_operational_discovery.py`: `9fdada8be60b27cc3c5ccff2a6a33b90e51a44f222d8d92e84f236b83fef6e96`
  - `experiments/d112_g03_embedding_discovery.py`: `cff03ba56a16c294f22628543410f29cbd3c3a1c774c6bf0c39990b8039dd1ab`
  - `experiments/d112_confidence_triage_discovery.py`: `be46e04fbe48ed598bd40e128d92c72f1f9e39c3056f5d1df4337ebb82f6ef95`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream pinned inputs (`65` files total):** all `65` raw-byte SHA-256 digests (`mv88`, `mv84`, `mv90`, `mv92`, `modernbert_base`, `modernbert_large`) were re-verified by `verify-freeze` and `evaluate`.

## Residuals & Scope Boundaries

- **Provisional / LLM-built only (D-110, D-115):** All figures are evaluated against the `5×` dual-LLM discovery consensus across `24` non-MV-33 discovery documents; private `test_half` remains untouched, zero expert/operator judgment was applied, and nothing here passes `G-03`/`G-04` or decides MV-33/MV-43/MV-44/MV-46.
- **Unwired by design:** `experiments/d112_5x_base_vs_large_deployment_frontier.py` remains CLI-only and unwired in product code until `G-03`/`G-04` pass.
- **Hardware scope:** Part C `LY-01` latency figures are measured on `NVIDIA GeForce RTX 3090` (`bf16`, `batch_size = 1`, warm model in VRAM); CPU-only or smaller-GPU live-editor latencies are not measured here.
