# MV-96 · D-112 Slow-Layer Local LLM Verifier Scaling & Two-Model Ensemble: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-012, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** slow-layer local LLM verifier scaling & two-model ensemble discovery (Round 187, D-012, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-slow-verifier-scaling-r313.md`, `PR #1570`, merge `4a7ab1a28357e115a9b75fb4dc2600106a8dae01`, strong-model D-034 re-review `ready` `issuecomment-7787733361`) over audited `MV-94`'s exact pinned `funnel_manifest.json` (`94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9`: `1,421` Part A funnel items + `374` Part B1 `C5_high_conf` paragraphs + `74` Part B2 evidence-ablation pairs (`148` items) = `1,943` items, zero funnel changes). It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All verification ran 100% locally (`$0.00` USD cloud spend) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, docs, or freeze files.

- **Row & lane:** MV-96 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A497` (2026-12-16).
- **Base commit:** `4a7ab1a28357e115a9b75fb4dc2600106a8dae01` (Step 1 D-034 freeze merged via `PR #1570`).
- **Frozen module, preregistration & freeze (unmodified):**
  - `experiments/d112_slow_verifier_scaling.py` (`sha256: 53f0ca2dad5d5e7e1b524c07b8bc18ae754736202a7d8c52e8f0884fe7f68867`)
  - `experiments/preregistration/d112_slow_verifier_scaling.json` (`sha256: 209974e4cf2ea13d97fb77227947ce8180171850272f55263f5772ff53b9bc58`)
  - `/work/embed-write/output/moves/mv96-r313/freeze.json` (`sha256: 218787ef52b5380a85bd289085276eefb4cc968e718c3e6f23f7bee8afc092ef`)
- **Models & spend:** `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074; routed to `c0.qwen4-35b-a3b-iq4` on GPU 1) and `llm=qwen3.8-27b-hq` (`max_tokens = 4096`; routed to `c2.qwen3.8-27b-hq` on GPU 0) via `$GQ_MODEL` at `temperature = 0.0`, `1,946` requests per arm (`3` synthetic smoke + `1,421` Part A + `522` Part B = `3,892` total requests), **`$0.00` USD** cloud spend.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `part_a_boot = 96100`, `part_b_boot = 96200`).
- **`MV-94` parity check:** `ok = true`, **`33` checked fields** (including `fast_bge_centred_loo`, `slow_gemma_score`, `two_layer_gemma_26b_oof`, and Part B `gemma_26b`), **`max_abs_diff = 0.0`** (`atol = 1e-12`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `slow_scaling_placement_verdict` | **`improves_over_gemma_below_g05_bar`** | No primary scaling arm clears the `G-05` operational bar (`precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`; highest primary `precision_at_r50` is `0.4033` at `7.58 ff/doc`, and diagnostic `ensemble_3m` reaches `0.5415` at `4.38 ff/doc`). However, **all 6 primary scaling arms** beat `slow_gemma_score` with `ci_lo > 0.0` on **both** `delta_pr_auc` and `delta_recall_at_1ff` (strongest primary single arm `slow_qwen4_35b`: `delta_pr_auc = +0.1540` `[+0.0967, +0.2227]`, `delta_recall_at_1ff = +0.1789` `[+0.0970, +0.2594]`). |
| `slow_scaling_ablation_verdict` | **`ablation_signal_weak_or_null`** | No primary Part B arm (`qwen38_27b`, `qwen4_35b`, `ensemble_2m_qwen38_gemma`) clears `ablation_signal_verified` (`delta_flag_rate` `ci_lo > 0.0` AND `ablation_roc_auc >= 0.65` AND `ablation_roc_auc` `ci_lo > 0.55`), nor beats `gemma_26b` on `delta_ablation_roc_auc` (`ci_lo > 0.0`): `qwen38_27b` (`0.5361`), `qwen4_35b` (`0.5288`), and `ensemble_2m_qwen38_gemma` (`0.5904`, `delta = +0.0034` `[-0.0203, +0.0273]`). |
| `slow_scaling_unsupported_verdict` | **`unsupported_unrescued_or_insensitive`** | Although `qwen38_27b` (`1.67 ff/doc`), `qwen4_35b` (`1.71 ff/doc`), and `ensemble_2m_qwen38_gemma` (`1.46 ff/doc`) all reduce Part B1 `C5_high_conf` volume well below `<= 10.0` `flags_per_doc`, both actionable verdicts are gated on the same arm clearing `ablation_signal_verified`, which did not pass. |

---

## Part A — `G-05` Placement Scaling & Ensembling

### 1. Funnel Denominator & `MV-94` Parity

- **Denominator (`mv94-r313/funnel_manifest.json`):** `5,208` total items (`246` planted cross-paragraph misplacements + `4,962` unperturbed negative controls across `24` docs / `5` verbatim folds); Stage 1 funnel = `1,421` items (`160` planted positives, `1,261` unperturbed negatives).
- **`MV-94` parity check:** `ok = true`, `33` checked fields (including `fast_bge_centred_loo`, `slow_gemma_score`, `two_layer_gemma_26b_oof`, and Part B `gemma_26b`), `max_abs_diff = 0.0` (`atol = 1e-12`).

### 2. Primary Ranking & Operating-Point Metrics (24 Docs, 2,000 Cluster Bootstrap Draws)

#### Single-Model & Ensemble Slow Arms (plus Fast Baseline)

| Metric | `fast_bge_centred_loo` | `slow_gemma_score` | `slow_qwen38_27b` | `slow_qwen4_35b` | `ensemble_2m_qwen38_gemma` | `ensemble_3m` (diag.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0857, 0.1798]`) | `0.3388` (`[0.2416, 0.4019]`) | `0.3127` (`[0.2129, 0.3887]`) | `0.3772` (`[0.2939, 0.4491]`) | `0.4000` (`[0.3116, 0.4637]`) | `0.5415` (`[0.4698, 0.5833]`) |
| `recall_at_r50` | `0.4837` (`[0.3510, 0.6070]`) | `0.5081` (`[0.3850, 0.6316]`) | `0.5122` (`[0.4139, 0.6376]`) | `0.5122` (`[0.3881, 0.6250]`) | `0.4878` (`[0.3820, 0.6234]`) | `0.5041` (`[0.3836, 0.6170]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[18.1667, 43.0437]`) | `10.1667` (`[5.5417, 15.2094]`) | `11.5417` (`[6.4583, 17.0010]`) | `8.6667` (`[4.1667, 14.3333]`) | `7.5000` (`[4.0406, 11.5833]`) | `4.3750` (`[2.2500, 6.7917]`) |
| `recall_at_1ff` | `0.0732` (`[0.0420, 0.1221]`) | `0.1098` (`[0.0565, 0.1809]`) | `0.2439` (`[0.1639, 0.3361]`) | `0.2886` (`[0.1787, 0.3988]`) | `0.2276` (`[0.1546, 0.3220]`) | `0.3455` (`[0.2270, 0.4674]`) |
| `precision_at_1ff` | `0.4186` (`[0.2632, 0.5556]`) | `0.5094` (`[0.3243, 0.6129]`) | `0.6977` (`[0.5581, 0.8116]`) | `0.6827` (`[0.5500, 0.7891]`) | `0.6829` (`[0.5294, 0.8182]`) | `0.7589` (`[0.6104, 0.8443]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5417, 1.6250]`) | `1.0833` (`[0.5833, 1.6250]`) | `1.0833` (`[0.3750, 1.9167]`) | `1.3750` (`[0.5823, 2.4167]`) | `1.0833` (`[0.4573, 1.8333]`) | `1.1250` (`[0.5000, 1.8333]`) |
| `pr_auc` | `0.1691` (`[0.1167, 0.2202]`) | `0.2846` (`[0.2049, 0.3641]`) | `0.4123` (`[0.3296, 0.5112]`) | `0.4386` (`[0.3254, 0.5329]`) | `0.4125` (`[0.3129, 0.5226]`) | `0.4810` (`[0.3693, 0.5837]`) |
| `roc_auc` | `0.7792` (`[0.7276, 0.8275]`) | `0.8088` (`[0.7526, 0.8611]`) | `0.8126` (`[0.7598, 0.8658]`) | `0.8156` (`[0.7608, 0.8646]`) | `0.8183` (`[0.7644, 0.8705]`) | `0.8215` (`[0.7683, 0.8718]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `125` / `244` | `126` / `277` | `126` / `208` | `120` / `180` | `124` / `105` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `27` / `26` | `60` / `26` | `71` / `33` | `56` / `26` | `85` / `27` |

#### Strictly OOF Two-Layer L2-Logistic Arms (`[bge_centred_loo, slow_score_raw]`, `lambda = 1.0`, `gtol = 1e-12`)

| Metric | `two_layer_gemma_26b_oof` | `two_layer_qwen38_27b_oof` | `two_layer_qwen4_35b_oof` | `two_layer_ensemble_2m_qwen38_gemma_oof` | `two_layer_ensemble_3m_oof` (diag.) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.3351` (`[0.2415, 0.3983]`) | `0.2894` (`[0.1846, 0.3758]`) | `0.3523` (`[0.2546, 0.4271]`) | `0.4033` (`[0.3120, 0.4696]`) | `0.4884` (`[0.3932, 0.5450]`) |
| `recall_at_r50` | `0.5000` (`[0.3918, 0.6250]`) | `0.5081` (`[0.4105, 0.6376]`) | `0.5041` (`[0.3923, 0.6121]`) | `0.5000` (`[0.3934, 0.6364]`) | `0.5122` (`[0.3838, 0.6369]`) |
| `unperturbed_ff_per_doc_at_r50` | `10.1667` (`[5.6250, 15.2500]`) | `12.7917` (`[7.4156, 18.6677]`) | `9.5000` (`[5.1667, 14.5417]`) | `7.5833` (`[4.0417, 11.7094]`) | `5.5000` (`[2.9583, 8.5000]`) |
| `recall_at_1ff` | `0.1138` (`[0.0558, 0.1941]`) | `0.2398` (`[0.1531, 0.3489]`) | `0.2154` (`[0.1004, 0.3543]`) | `0.1992` (`[0.1174, 0.3166]`) | `0.3333` (`[0.2053, 0.4643]`) |
| `precision_at_1ff` | `0.4516` (`[0.2703, 0.5738]`) | `0.6941` (`[0.5405, 0.8056]`) | `0.6235` (`[0.4444, 0.7556]`) | `0.6282` (`[0.4459, 0.7625]`) | `0.7387` (`[0.5915, 0.8280]`) |
| `realized_ff_per_doc_at_1ff` | `1.4167` (`[0.6667, 2.3750]`) | `1.0833` (`[0.4167, 1.9167]`) | `1.3333` (`[0.4167, 2.5010]`) | `1.2083` (`[0.5833, 1.9167]`) | `1.2083` (`[0.5417, 2.0417]`) |
| `pr_auc` | `0.2759` (`[0.1969, 0.3625]`) | `0.4054` (`[0.3228, 0.5052]`) | `0.4176` (`[0.3085, 0.5059]`) | `0.4085` (`[0.3040, 0.5192]`) | `0.4714` (`[0.3605, 0.5697]`) |
| `roc_auc` | `0.8004` (`[0.7401, 0.8641]`) | `0.8046` (`[0.7493, 0.8659]`) | `0.8095` (`[0.7515, 0.8670]`) | `0.8072` (`[0.7467, 0.8733]`) | `0.8108` (`[0.7512, 0.8743]`) |
| `tp_at_r50` / `fp_at_r50` | `123` / `244` | `125` / `307` | `124` / `228` | `123` / `182` | `126` / `132` |
| `tp_at_1ff` / `fp_at_1ff` | `28` / `34` | `59` / `26` | `53` / `32` | `49` / `29` | `82` / `29` |

All `25` OOF L2-logistic fold fits (`5` arms × `5` folds) converged cleanly (`converged = true`, `grad_norm <= 1.11e-13`).

### 3. Paired Differences vs `slow_gemma_score` and vs `fast_bge_centred_loo`

| Arm | `delta_pr_auc` vs `slow_gemma_score` | `delta_recall_at_1ff` vs `slow_gemma_score` | `delta_pr_auc` vs `fast_bge_centred_loo` | `delta_recall_at_1ff` vs `fast_bge_centred_loo` |
| --- | ---: | ---: | ---: | ---: |
| `slow_gemma_score` | — | — | `+0.1154` (`[+0.0669, +0.1638]`) | `+0.0366` (`[+0.0045, +0.0761]`) |
| `slow_qwen38_27b` | `+0.1277` (`[+0.0900, +0.1938]`) | `+0.1341` (`[+0.0741, +0.1894]`) | `+0.2432` (`[+0.1760, +0.3347]`) | `+0.1707` (`[+0.0880, +0.2426]`) |
| `slow_qwen4_35b` | `+0.1540` (`[+0.0967, +0.2227]`) | `+0.1789` (`[+0.0970, +0.2594]`) | `+0.2694` (`[+0.1785, +0.3620]`) | `+0.2154` (`[+0.1090, +0.3154]`) |
| `ensemble_2m_qwen38_gemma` | `+0.1279` (`[+0.0821, +0.1945]`) | `+0.1179` (`[+0.0696, +0.1704]`) | `+0.2434` (`[+0.1622, +0.3408]`) | `+0.1545` (`[+0.0820, +0.2300]`) |
| `ensemble_3m` (diag.) | `+0.1964` (`[+0.1427, +0.2634]`) | `+0.2358` (`[+0.1421, +0.3232]`) | `+0.3119` (`[+0.2179, +0.4093]`) | `+0.2724` (`[+0.1522, +0.3796]`) |
| `two_layer_gemma_26b_oof` | — | — | `+0.1067` (`[+0.0608, +0.1616]`) | `+0.0407` (`[0.0000, +0.0879]`) |
| `two_layer_qwen38_27b_oof` | `+0.1208` (`[+0.0854, +0.1862]`) | `+0.1301` (`[+0.0615, +0.1847]`) | `+0.2363` (`[+0.1697, +0.3283]`) | `+0.1667` (`[+0.0763, +0.2549]`) |
| `two_layer_qwen4_35b_oof` | `+0.1330` (`[+0.0854, +0.1858]`) | `+0.1057` (`[+0.0178, +0.1850]`) | `+0.2484` (`[+0.1664, +0.3252]`) | `+0.1423` (`[+0.0288, +0.2573]`) |
| `two_layer_ensemble_2m_qwen38_gemma_oof` | `+0.1239` (`[+0.0768, +0.1856]`) | `+0.0894` (`[+0.0348, +0.1442]`) | `+0.2394` (`[+0.1553, +0.3364]`) | `+0.1260` (`[+0.0470, +0.2200]`) |
| `two_layer_ensemble_3m_oof` (diag.) | `+0.1868` (`[+0.1365, +0.2432]`) | `+0.2236` (`[+0.1170, +0.3179]`) | `+0.3023` (`[+0.2119, +0.3908]`) | `+0.2602` (`[+0.1282, +0.3771]`) |

### 4. Binary `misplaced == true` Operating Points & Target-Paragraph Recovery

| Arm | `total_flagged` (`tp` / `fp`) | `precision` (95% CI) | `recall` (95% CI) | `unperturbed_ff_per_doc` (95% CI) | `target_paragraph_hit_rate` (detected / all funnel) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemma_26b` | `392` (`130` / `262`) | `0.3316` (`[0.2397, 0.3957]`) | `0.5285` (`[0.4085, 0.6528]`) | `10.9167` (`[6.0417, 16.2510]`) | `92/130 = 0.7077` / `92/160 = 0.5750` |
| `qwen38_27b` | `186` (`115` / `71`) | `0.6183` (`[0.5287, 0.6953]`) | `0.4675` (`[0.3878, 0.5826]`) | `2.9583` (`[1.4583, 4.7083]`) | `89/115 = 0.7739` / `89/160 = 0.5563` |
| `qwen4_35b` | `170` (`105` / `65`) | `0.6176` (`[0.5190, 0.6945]`) | `0.4268` (`[0.3285, 0.5258]`) | `2.7083` (`[1.4156, 4.3333]`) | `83/105 = 0.7905` / `83/160 = 0.5188` |

**Interpretation (Part A):** Scaling the local slow-layer verifier produces a large, statistically decisive improvement over `gemma-26b` on every ranking and high-precision metric: `slow_qwen4_35b` raises `PR-AUC` from `0.2846` to `0.4386` (`+0.1540`) and `recall_at_1ff` from `0.1098` to `0.2886` (`2.6×`), while `qwen38_27b` and `qwen4_35b` nearly double binary `misplaced == true` precision (`0.332 -> 0.618`), cut binary false flags per document by `~3.8×` (`10.92 -> 2.71–2.96`), and lift exact home-paragraph recovery on detected positives to `77.4%–79.0%`. Ensembling all three local models (`ensemble_3m`, diagnostic) pushes `PR-AUC` to `0.4810`, `recall_at_1ff` to `0.3455` (`precision_at_1ff = 0.7589`), and `precision_at_r50` to `0.5415` (`4.38 ff/doc`). Because no arm yet reaches `G-05`'s `precision_at_r50 >= 0.70` / `<= 1.0 ff/doc` bar (bounded in part by the `65.04%` Stage 1 funnel ceiling), the pre-registered verdict is `improves_over_gemma_below_g05_bar`.

---

## Part B — D-091 / `G-07.3` Unsupported-Claim & Evidence-Ablation Scaling

### 1. Sub-task B1: Unperturbed `MV-93` `C5_high_conf` Volume (`n_candidates = 374` Paragraphs / `24` Docs)

| Arm | `unsupported == true` `total` / `flags_per_doc` Mean (95% CI, med, max) | `severity >= 4` `total` / `flags_per_doc` Mean (95% CI, med, max) | `severity == 5` `total` / `flags_per_doc` Mean (95% CI, med, max) |
| --- | ---: | ---: | ---: |
| `gemma_26b` | `172` / `7.1667` (`[2.9573, 12.2083]`, `2.5`, `47.0`) | `129` / `5.3750` (`[1.8740, 9.9167]`, `1.0`, `46.0`) | `2` / `0.0833` (`[0.0000, 0.2083]`, `0.0`, `1.0`) |
| `qwen38_27b` | `40` / `1.6667` (`[0.6240, 2.9583]`, `0.0`, `13.0`) | `32` / `1.3333` (`[0.3750, 2.5427]`, `0.0`, `13.0`) | `1` / `0.0417` (`[0.0000, 0.1250]`, `0.0`, `1.0`) |
| `qwen4_35b` | `41` / `1.7083` (`[0.4583, 3.2917]`, `0.0`, `16.0`) | `2` / `0.0833` (`[0.0000, 0.2083]`, `0.0`, `1.0`) | `0` / `0.0000` (`[0.0000, 0.0000]`, `0.0`, `0.0`) |
| `ensemble_2m_qwen38_gemma` | `35` / `1.4583` (`[0.4583, 2.7094]`, `0.0`, `13.0`) | `26` / `1.0833` (`[0.2906, 2.2500]`, `0.0`, `13.0`) | `0` / `0.0000` (`[0.0000, 0.0000]`, `0.0`, `0.0`) |
| `ensemble_3m` (diag.) | `55` / `2.2917` (`[0.7500, 4.2500]`, `0.0`, `20.0`) | `1` / `0.0417` (`[0.0000, 0.1250]`, `0.0`, `1.0`) | `0` / `0.0000` (`[0.0000, 0.0000]`, `0.0`, `0.0`) |

**Part B1 `reason_code_counts` (`374` paragraphs each):**
- `gemma_26b`: `supported_in_paragraph = 173`, `empirical_claim_no_citation_or_data = 114`, `causal_claim_unsubstantiated = 42`, `supported_in_section = 34`, `generalization_overstated = 8`, `common_or_methodological_context = 2`, `other = 1`.
- `qwen38_27b`: `supported_in_section = 220`, `supported_in_paragraph = 98`, `empirical_claim_no_citation_or_data = 34`, `common_or_methodological_context = 14`, `causal_claim_unsubstantiated = 6`, `other = 2`.
- `qwen4_35b`: `supported_in_section = 185`, `common_or_methodological_context = 97`, `supported_in_paragraph = 51`, `empirical_claim_no_citation_or_data = 39`, `causal_claim_unsubstantiated = 2`.

### 2. Sub-task B2: Controlled Evidence-Ablation Sensitivity (`n_pairs = 74` Grounded Paragraphs / `148` Items)

| Arm | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) | `ablation_roc_auc` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma_26b` | `0.3108` (`[0.2000, 0.4286]`) | `0.4865` (`[0.3555, 0.6286]`) | `+0.1757` (`[+0.0877, +0.2676]`) | `0.1757` (`[0.0909, 0.2667]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.5870` (`[0.5450, 0.6324]`) |
| `qwen38_27b` | `0.0946` (`[0.0000, 0.2273]`) | `0.1757` (`[0.0769, 0.2895]`) | `+0.0811` (`[-0.0104, +0.1818]`) | `0.1081` (`[0.0377, 0.2025]`) | `0.0270` (`[0.0000, 0.0667]`) | `0.5361` (`[0.4815, 0.5892]`) |
| `qwen4_35b` | `0.0676` (`[0.0000, 0.1912]`) | `0.1486` (`[0.0411, 0.2833]`) | `+0.0811` (`[-0.0244, +0.2132]`) | `0.1081` (`[0.0161, 0.2235]`) | `0.0270` (`[0.0000, 0.0702]`) | `0.5288` (`[0.4724, 0.5843]`) |
| `ensemble_2m_qwen38_gemma` | `0.0811` (`[0.0000, 0.1875]`) | `0.1622` (`[0.0581, 0.2778]`) | `+0.0811` (`[0.0000, +0.1750]`) | `0.0946` (`[0.0270, 0.1892]`) | `0.0135` (`[0.0000, 0.0429]`) | `0.5904` (`[0.5417, 0.6398]`) |
| `ensemble_3m` (diag.) | `0.1081` (`[0.0000, 0.2632]`) | `0.2027` (`[0.0800, 0.3519]`) | `+0.0946` (`[0.0000, +0.2000]`) | `0.1216` (`[0.0513, 0.2154]`) | `0.0270` (`[0.0000, 0.0667]`) | `0.5911` (`[0.5420, 0.6398]`) |

### 3. Paired Part B Differences vs `gemma_26b`

| Comparison | `delta_ablation_roc_auc` (95% CI) | `delta_b2_delta_flag_rate` (95% CI) |
| --- | ---: | ---: |
| `qwen38_27b` − `gemma_26b` | `-0.0509` (`[-0.1153, +0.0161]`) | `-0.0946` (`[-0.2188, +0.0371]`) |
| `qwen4_35b` − `gemma_26b` | `-0.0583` (`[-0.1320, +0.0086]`) | `-0.0946` (`[-0.2298, +0.0469]`) |
| `ensemble_2m_qwen38_gemma` − `gemma_26b` | `+0.0034` (`[-0.0203, +0.0273]`) | `-0.0946` (`[-0.2182, +0.0385]`) |
| `ensemble_3m` − `gemma_26b` (diag.) | `+0.0041` (`[-0.0365, +0.0455]`) | `-0.0811` (`[-0.2030, +0.0533]`) |

**Interpretation (Part B):** Scaling from `gemma-26b` to `qwen3.8-27b-hq` and `qwen4-35b-a3b-iq4` dramatically lowers Part B1 `C5_high_conf` flagging volume (`7.17 -> 1.67 / 1.71` `flags_per_doc`) because both Qwen models classify far more paragraphs as `supported_in_section` (`220` / `185` vs `34`) or `common_or_methodological_context` (`14` / `97` vs `2`). Under controlled citation/evidence removal (Part B2), however, that conservatism reduces sensitivity rather than improving discrimination: `ablated_flag_rate` falls to `17.6%` (`qwen38_27b`) and `14.9%` (`qwen4_35b`), `delta_flag_rate` drops from `+0.1757` to `+0.0811` (95% CIs cross zero), and `ablation_roc_auc` falls to `0.5361` / `0.5288`. Ensembling with `gemma-26b` only recovers `ablation_roc_auc` to `0.5904` (`ensemble_2m`) / `0.5911` (`ensemble_3m`), leaving both Part B verdicts null (`ablation_signal_weak_or_null` and `unsupported_unrescued_or_insensitive`).

---

## Execution, Parse/Truncation Diagnostics, Compute Leases & D-089 Unloads (D-069, D-081, D-089)

### 1. Per-Arm Verification Diagnostics

| Field | `qwen4_35b` | `qwen38_27b` |
| --- | ---: | ---: |
| `model` (`$GQ_MODEL`) | `qwen4-35b-a3b-iq4` (routed to `c0.qwen4-35b-a3b-iq4`, GPU 1) | `qwen3.8-27b-hq` (routed to `c2.qwen3.8-27b-hq`, GPU 0) |
| `max_tokens` | `16,384` (D-074) | `4,096` |
| `lease_id` | `9a257d6c8f` | `c3eb7b9fde` |
| `smoke_ok` | `true` (`3/3` synthetic smoke items) | `true` (`3/3` synthetic smoke items) |
| `requests_sent` | `1,946` (`3` smoke + `1,421` Part A + `522` Part B) | `1,946` (`3` smoke + `1,421` Part A + `522` Part B) |
| `items_ok` / `items_failed` | `1,943` / `0` (`attempts = 1` on all `1,943`) | `1,943` / `0` (`attempts = 1` on all `1,943`) |
| `items_skipped_resume` | `0` | `0` |
| `http_errors` / `schema_fallbacks` / `parse_repairs` | `0` / `0` / `0` | `0` / `0` / `0` |
| `truncated_max_tokens` (`finish_reason == 'length'`) | `0` (`1,943/1,943` `finish_reason == 'stop'`) | `0` (`1,943/1,943` `finish_reason == 'stop'`) |
| Part A latency (`total` / `median` / `max`) | `1,248.4 s` / `0.73 s` / `2.94 s` | `2,320.3 s` / `1.45 s` / `5.81 s` |
| Part B latency (`total` / `median` / `max`) | `447.0 s` / `0.76 s` / `2.53 s` | `986.7 s` / `1.53 s` / `5.88 s` |
| Wall-clock runtime (`gq run`) | `28m20s` | `58m` (`1h10m21s` incl. queue wait) |
| `cloud_spend_usd` | `$0.00` | `$0.00` |

### 2. Compute Leases & D-089 Unload Outcomes

| Step | Lease ID | Claim | Thread Cap | Outcome |
| --- | --- | --- | ---: | --- |
| Premise `verify-freeze` | `d55f39313d` | `cpu:2` | 2 | Exit `0`, `ok = true`, strictly `['freeze.json']` |
| `verify --model-arm qwen4_35b` | `9a257d6c8f` | `llm=qwen4-35b-a3b-iq4` (`-> c0`, GPU 1) | 2 | Exit `0`, `28m20s`, `1,943/1,943` items OK, `0` errors/fallbacks/repairs/truncations |
| D-089 unload (`qwen4_35b`, initial) | `4893134910` | `llm=qwen4-35b-a3b-iq4` | — | Exit `0`, reported `left loaded: 0 leases name qwen4-35b-a3b-iq4` because `gq status` formats routed leases as `llm=qwen4-35b-a3b-iq4->c0.qwen4-35b-a3b-iq4` |
| D-089 unload (`qwen4_35b`, follow-up) | `bc31a6a2fa` | `llm=qwen4-35b-a3b-iq4` | — | Exit `0`, `already unloaded: qwen4-35b-a3b-iq4`; immediate `gq status` confirmed GPU 1 at `0.0/24 GB` VRAM and `c0.qwen4-35b-a3b-iq4` absent from `llama-swap models` |
| `verify --model-arm qwen38_27b` | `c3eb7b9fde` | `llm=qwen3.8-27b-hq` (`-> c2`, GPU 0) | 2 | Initial `-e 120m`, revised honestly via `gq revise c3eb7b9fde --remaining 50m`; exit `0`, `58m` compute, `1,943/1,943` items OK, `0` errors/fallbacks/repairs/truncations |
| D-089 unload (`qwen38_27b`) | `25568d7f2b` | `llm=qwen3.8-27b-hq` | — | Exit `0`, `OK`; immediate `gq status` confirmed `llama-swap models: none loaded` and GPU 0 at `0.0/24 GB` VRAM |
| `evaluate` | `2babc91365` | `cpu:2` | 2 | Exit `0`, `35s`, `ok = true`, `parity_check.max_abs_diff = 0.0` (`33` fields), all 3 verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_slow_verifier_scaling.py`: `53f0ca2dad5d5e7e1b524c07b8bc18ae754736202a7d8c52e8f0884fe7f68867`
- `experiments/preregistration/d112_slow_verifier_scaling.json`: `209974e4cf2ea13d97fb77227947ce8180171850272f55263f5772ff53b9bc58`
- `docs/discovery/d112-slow-verifier-scaling-r313.md`: `752c8f157774a4980d88ed0bbd0af1d5c4131d33216bc3aa495c68c21df17b09`
- `/work/embed-write/output/moves/mv96-r313/freeze.json`: `218787ef52b5380a85bd289085276eefb4cc968e718c3e6f23f7bee8afc092ef`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv96-r313/`, gitignored)

- `part_a_qwen4_35b.jsonl`: `02c3e32566ec0087ec93deac50e710bfe52236db750b5db1e16615a3a540a2b5`
- `part_b_qwen4_35b.jsonl`: `53417d9d8b288aac2a21c613d0f729f6de0519ff672e0f86a7f5352e296837fa`
- `verify_summary_qwen4_35b.json`: `330177486c737fc8982821e94f1b26392d25f246a7252c051fa75ea8dca59f10`
- `part_a_qwen38_27b.jsonl`: `c6177df572ce185126986ff514bce5d5640b460d6c85a5739442bbc4b4cdbb15`
- `part_b_qwen38_27b.jsonl`: `2fbde8c1461f9929be0efe8056bdcf821a013b85eb78bc1935c83a5b1c72dab6`
- `verify_summary_qwen38_27b.json`: `d4b8fdc4e602a3569ab7b30a20eb88dbda616ca63c03efe9db0d8127a9f977c5`
- `results.json`: `db43abcd2940b662cf26e7023af184591dec8486e8abb79d551abde378748ed7`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_slow_verifier_scaling.py` remains CLI-only and unwired in product code until `G-05` / `G-07` pass.
- **No frozen files modified:** Zero edits to `experiments/d112_slow_verifier_scaling.py`, `experiments/preregistration/d112_slow_verifier_scaling.json`, `docs/discovery/d112-slow-verifier-scaling-r313.md`, `tests/`, `docs/todo*.md`, `docs/decisions.md`, or `output/moves/mv94-r313/`.
- **Funnel ceiling & prompt invariance:** Part A is evaluated on `MV-94`'s exact Stage 1 funnel (`65.04%` recall ceiling across `1,421` candidates) and verbatim blinded prompts so the scaling comparison isolates model identity only; wider funnels or prompt redesigns were out of scope for MV-96.
- **Provisional / LLM-built (D-110, D-115):** Strictly LLM-built / provisional discovery; NOT a `G-05` or `G-07` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
