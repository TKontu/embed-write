# MV-103 · D-112 MV-99 Hybrid Funnel (`r85`) & Decoupled `0..10` `evidence_support_score` `G-07.3` Local-Grounding Verifier: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery run (Round 203, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-mv99-funnel-and-decoupled-grounding-r313.md`, `PR #1584`, merge `dd49992ede1eee20ac8ca61a9cf8603bd32a2432`, reconciled on `main` at `b60b43fdf03a5d125f9d4e9261b5f18ce170e4ff`, independent strong-model D-034 review `ready-with-nits` `issuecomment-7792446585`) over `MV-91`/`MV-94`/`MV-96`/`MV-97`/`MV-99`/`MV-100`'s exact `5,208`-item placement denominator and verbatim `MV-94`/`MV-96`/`MV-100` Part B items (`374` `C5_high_conf` paragraphs + `74` evidence-ablation pairs = `522` items). It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All verification ran 100% locally (`$0.00` USD cloud spend) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, docs, or freeze files.

- **Row & lane:** MV-103 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A510` (2026-12-17).
- **Base commit:** `b60b43fdf03a5d125f9d4e9261b5f18ce170e4ff` (Step 1 D-034 freeze merged via `PR #1584` and reconciled on `main`).
- **Frozen module, preregistration & freeze (unmodified):**
  - `experiments/d112_mv99_funnel_and_decoupled_grounding.py` (`sha256: 61e1dca7c6749c18a4d70a57e65c433afe3c7016a176f88f698845e7007ab749`)
  - `experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json` (`sha256: 0c53368be37e28ea35109a4f16725f7b21191f095806ea0660240d1677971257`)
  - `/work/embed-write/output/moves/mv103-r313/freeze.json` (`sha256: d17179c630237c8bf6051a3135e4e0c84f1ca79cab26d0e0c9a3296dcdc8bd60`)
- **Models & spend:** `llm=qwen3.8-27b-hq` (`max_tokens = 8192`, run first warm on GPU 0) and `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) via `$GQ_MODEL` at `temperature = 0.0`, `684` requests per arm (`3` synthetic smoke + `159` fresh delta Part A + `522` Part B; `875` overlapping Part A items reused verbatim from `MV-96` (`606`) + `MV-100`-only (`269`) after fail-closed prompt-hash and `527`-item double-overlap consistency verification; `1,368` total requests across both arms), **`$0.00` USD** cloud spend.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `part_a_boot = 103100`, `part_b_boot = 103200`).
- **Upstream parity check (`MV-91`/`MV-94`/`MV-96`/`MV-97`/`MV-99`/`MV-100`):** `ok = true`, **`142` checked fields**, **`max_abs_diff = 0.0`** (`atol = 1e-12`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv99_funnel_placement_verdict` | **`beats_mv100_and_mv99_below_g05_bar`** | No primary MV-103 Part A arm clears all three `G-05` bar clauses simultaneously (`precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`): `mv103_mv99_funnel_2m_qwen` reaches `precision_at_r50 = 0.7949` (`[0.7466, 0.8572]`) and `recall_at_r50 = 0.5041`, and `mv103_mv99_funnel_qwen4` / `two_layer_mv99_qwen4_oof` also clear `precision_at_r50 >= 0.70` and `recall_at_r50 >= 0.50`, but minimum `unperturbed_ff_per_doc_at_r50` is `1.3333` (`> 1.0`). All `6` primary arms achieve `delta_pr_auc.ci_lo > 0.0` vs **both** `two_layer_mv97_qwen2m_oof` and `mv99_hybrid_mv84_large_mv97_bge_oof` (and both two-model arms `mv103_mv99_funnel_2m_qwen` and `two_layer_mv99_qwen2m_oof` also achieve `delta_recall_at_1ff.ci_lo > 0.0` vs both baselines), satisfying `beats_mv100_and_mv99_below_g05_bar`. |
| `decoupled_grounding_ablation_verdict` | **`ablation_signal_verified`** | All `6` primary MV-103 Part B arms clear `ablation_roc_auc >= 0.65` with `ci_lo > 0.55` (`0.7597` `[0.7131, 0.8173]` through `0.7867` `[0.7477, 0.8364]`) **and** `delta_flag_rate.ci_lo > 0.0` (`+0.2973` `[+0.2048, +0.3816]` through `+0.3378` `[+0.2373, +0.4426]`). |
| `decoupled_grounding_unsupported_verdict` | **`reduces_unsupported_to_actionable_bar`** | Both `qwen38_27b` primary arms (`decoupled_claim_gated_qwen38` and `decoupled_evidence_absence_qwen38`) clear `ablation_signal_verified` (`ablation_roc_auc = 0.7619` `[0.7020, 0.8264]` and `0.7750` `[0.7218, 0.8308]`, `delta_flag_rate = +0.3108` `[+0.1785, +0.4405]`) **and** achieve B1 `unsupported == true` `flags_per_doc` mean `= 9.7500 <= 10.0` (as well as `score >= 0.7` mean `= 8.9583` and `9.7083 <= 10.0`). |

---

## Part A — `G-05` Placement Rescue via `MV-99` `hybrid_mv84_large_mv97_bge_oof` `r85` Funnel

### 1. Funnel Summary & Upstream Parity

- **Denominator (`5,208` total items across `24` docs / `5` verbatim folds):** `246` planted cross-paragraph misplacements + `4,962` unperturbed negative controls.
- **Stage 1 `MV-99` `r85` OOF funnel (`funnel_manifest.json`):** `1,034` candidates (`209` planted positives = **`84.96%` funnel recall ceiling**, up from `196/246 = 79.67%` in `MV-100` and `160/246 = 65.04%` in `MV-94`/`MV-96`; `825` unperturbed negatives, down `409` negatives from `MV-100`'s `1,234`); `funnel_recall_target_used = 0.85`, `fallback_triggered = false`.
- **Fail-closed 2-source (`MV-96` + `MV-100`) overlap reuse:** `875` overlapping Part A candidates reused verbatim (`606` from `MV-96`, `269` from `MV-100`-only; `796` total overlap with `MV-100`, `527` double-overlap items verified consistent across both sources) after exact prompt-text SHA-256 verification; `159` newly admitted delta Part A candidates queried fresh on each local LLM arm.
- **Upstream parity check (`MV-91`/`MV-94`/`MV-96`/`MV-97`/`MV-99`/`MV-100`):** `ok = true`, `142` checked fields, `max_abs_diff = 0.0` (`atol = 1e-12`).

### 2. Primary Ranking & Operating-Point Metrics (24 Docs, 2,000 Cluster Bootstrap Draws)

#### Fast, `MV-99`, `MV-96`, and `MV-100` Baselines

| Metric | `fast_bge_centred_loo` | `mv99_mv84_init_modernbert_large` | `mv99_hybrid_mv84_large_mv97_bge_oof` | `mv96_bge_funnel_2m_qwen` | `mv100_mv97_funnel_2m_qwen` | `two_layer_mv97_qwen2m_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0869, 0.1831]`) | `0.3264` (`[0.2646, 0.4074]`) | `0.4286` (`[0.3778, 0.4918]`) | `0.5351` (`[0.4576, 0.5882]`) | `0.6851` (`[0.6173, 0.7662]`) | `0.6739` (`[0.6196, 0.7500]`) |
| `recall_at_r50` | `0.4837` (`[0.3532, 0.6116]`) | `0.5122` (`[0.4588, 0.5785]`) | `0.5000` (`[0.4293, 0.5545]`) | `0.4959` (`[0.3972, 0.6095]`) | `0.5041` (`[0.4228, 0.5704]`) | `0.5041` (`[0.4223, 0.5678]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[18.5792, 42.8781]`) | `10.8333` (`[4.1250, 19.5833]`) | `6.8333` (`[2.5833, 11.7917]`) | `4.4167` (`[2.3333, 6.9167]`) | `2.3750` (`[0.8333, 4.2917]`) | `2.5000` (`[0.8333, 4.5833]`) |
| `recall_at_1ff` | `0.0732` (`[0.0400, 0.1209]`) | `0.1545` (`[0.0982, 0.2093]`) | `0.2317` (`[0.1475, 0.2915]`) | `0.3618` (`[0.2500, 0.4891]`) | `0.4065` (`[0.3191, 0.4807]`) | `0.4146` (`[0.3285, 0.4982]`) |
| `precision_at_1ff` | `0.4186` (`[0.2683, 0.5526]`) | `0.5758` (`[0.4754, 0.7000]`) | `0.6867` (`[0.5652, 0.9032]`) | `0.7542` (`[0.6377, 0.8361]`) | `0.8065` (`[0.7680, 0.8692]`) | `0.8095` (`[0.7629, 0.8659]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5417, 1.6667]`) | `1.1667` (`[0.3750, 2.1250]`) | `1.0833` (`[0.1250, 2.2094]`) | `1.2083` (`[0.5000, 2.0427]`) | `1.0000` (`[0.2917, 1.8750]`) | `1.0000` (`[0.2917, 1.8333]`) |
| `pr_auc` | `0.1691` (`[0.1187, 0.2224]`) | `0.3733` (`[0.3300, 0.4234]`) | `0.4931` (`[0.4277, 0.5654]`) | `0.4914` (`[0.3962, 0.5874]`) | `0.5693` (`[0.4902, 0.6349]`) | `0.5747` (`[0.4973, 0.6393]`) |
| `roc_auc` | `0.7792` (`[0.7283, 0.8266]`) | `0.8740` (`[0.8516, 0.8967]`) | `0.9162` (`[0.8932, 0.9377]`) | `0.8199` (`[0.7679, 0.8714]`) | `0.8906` (`[0.8639, 0.9133]`) | `0.8865` (`[0.8592, 0.9093]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `126` / `260` | `123` / `164` | `122` / `106` | `124` / `57` | `124` / `60` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `38` / `28` | `57` / `26` | `89` / `29` | `100` / `24` | `102` / `24` |

#### Primary MV-103 `MV-99` `r85`-Funnel & Strictly OOF 4-Feature L2-Logistic Arms (`lambda = 1.0`, `gtol = 1e-12`)

| Metric | `mv103_mv99_funnel_qwen4` | `mv103_mv99_funnel_qwen38` | `mv103_mv99_funnel_2m_qwen` | `two_layer_mv99_qwen4_oof` | `two_layer_mv99_qwen38_oof` | `two_layer_mv99_qwen2m_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.7561` (`[0.7071, 0.8254]`) | `0.6778` (`[0.6000, 0.7874]`) | `0.7949` (`[0.7466, 0.8572]`) | `0.7750` (`[0.7266, 0.8511]`) | `0.7076` (`[0.6338, 0.8267]`) | `0.7908` (`[0.7429, 0.8489]`) |
| `recall_at_r50` | `0.5041` (`[0.4151, 0.5878]`) | `0.4959` (`[0.4370, 0.5947]`) | `0.5041` (`[0.4312, 0.5854]`) | `0.5041` (`[0.4333, 0.5736]`) | `0.4919` (`[0.4201, 0.5728]`) | `0.4919` (`[0.4171, 0.5714]`) |
| `unperturbed_ff_per_doc_at_r50` | `1.6667` (`[0.5833, 2.8344]`) | `2.4167` (`[0.8740, 4.2917]`) | `1.3333` (`[0.4583, 2.3750]`) | `1.5000` (`[0.5000, 2.5833]`) | `2.0833` (`[0.6250, 3.7500]`) | `1.3333` (`[0.5000, 2.3333]`) |
| `recall_at_1ff` | `0.4309` (`[0.3229, 0.5326]`) | `0.3740` (`[0.3077, 0.4463]`) | `0.4675` (`[0.3820, 0.5641]`) | `0.4309` (`[0.3431, 0.5085]`) | `0.3821` (`[0.3137, 0.4272]`) | `0.4634` (`[0.3820, 0.5388]`) |
| `precision_at_1ff` | `0.7910` (`[0.7391, 0.8636]`) | `0.7603` (`[0.6842, 0.8734]`) | `0.8099` (`[0.7565, 0.8880]`) | `0.7910` (`[0.7364, 0.8816]`) | `0.7642` (`[0.6957, 0.8649]`) | `0.8143` (`[0.7653, 0.9020]`) |
| `realized_ff_per_doc_at_1ff` | `1.1667` (`[0.3750, 2.0833]`) | `1.2083` (`[0.2917, 2.2083]`) | `1.1250` (`[0.3333, 2.0833]`) | `1.1667` (`[0.3333, 2.1667]`) | `1.2083` (`[0.3323, 2.2500]`) | `1.0833` (`[0.2500, 2.0417]`) |
| `pr_auc` | `0.6201` (`[0.5515, 0.6865]`) | `0.6110` (`[0.5480, 0.7065]`) | `0.6466` (`[0.5838, 0.7252]`) | `0.6341` (`[0.5689, 0.6955]`) | `0.6216` (`[0.5571, 0.7136]`) | `0.6620` (`[0.6027, 0.7347]`) |
| `roc_auc` | `0.9295` (`[0.9081, 0.9481]`) | `0.9298` (`[0.9071, 0.9515]`) | `0.9331` (`[0.9120, 0.9529]`) | `0.9287` (`[0.9074, 0.9477]`) | `0.9289` (`[0.9059, 0.9501]`) | `0.9311` (`[0.9096, 0.9507]`) |
| `tp_at_r50` / `fp_at_r50` | `124` / `40` | `122` / `58` | `124` / `32` | `124` / `36` | `121` / `50` | `121` / `32` |
| `tp_at_1ff` / `fp_at_1ff` | `106` / `28` | `92` / `29` | `115` / `27` | `106` / `28` | `94` / `29` | `114` / `26` |

All `15` OOF 4-feature L2-logistic fold fits (`3` arms × `5` folds) converged cleanly (`converged = true`, max `grad_norm`: `6.644e-13` for `two_layer_mv99_qwen4_oof`, `4.228e-13` for `two_layer_mv99_qwen38_oof`, `9.184e-13` for `two_layer_mv99_qwen2m_oof`).

### 3. Paired Differences vs `mv99_hybrid_mv84_large_mv97_bge_oof`, `mv100_mv97_funnel_2m_qwen`, and `two_layer_mv97_qwen2m_oof`

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv103_mv99_funnel_qwen4` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.1270` (`[+0.0793, +0.1893]`) | `+0.1992` (`[+0.1385, +0.2933]`) |
| `mv103_mv99_funnel_qwen38` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.1178` (`[+0.0863, +0.1950]`) | `+0.1423` (`[+0.0889, +0.2416]`) |
| `mv103_mv99_funnel_2m_qwen` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.1535` (`[+0.1122, +0.2261]`) | `+0.2358` (`[+0.1776, +0.3333]`) |
| `two_layer_mv99_qwen4_oof` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.1410` (`[+0.1014, +0.1963]`) | `+0.1992` (`[+0.1472, +0.2689]`) |
| `two_layer_mv99_qwen38_oof` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.1285` (`[+0.1012, +0.1958]`) | `+0.1504` (`[+0.1092, +0.2053]`) |
| `two_layer_mv99_qwen2m_oof` − `mv99_hybrid_mv84_large_mv97_bge_oof` | `+0.1689` (`[+0.1354, +0.2324]`) | `+0.2317` (`[+0.1935, +0.3007]`) |
| `mv103_mv99_funnel_qwen4` − `mv100_mv97_funnel_2m_qwen` | `+0.0508` (`[+0.0117, +0.1138]`) | `+0.0244` (`[-0.0244, +0.1000]`) |
| `mv103_mv99_funnel_qwen38` − `mv100_mv97_funnel_2m_qwen` | `+0.0416` (`[+0.0100, +0.1265]`) | `-0.0325` (`[-0.1117, +0.0688]`) |
| `mv103_mv99_funnel_2m_qwen` − `mv100_mv97_funnel_2m_qwen` | `+0.0773` (`[+0.0433, +0.1525]`) | `+0.0610` (`[+0.0338, +0.1250]`) |
| `two_layer_mv99_qwen4_oof` − `mv100_mv97_funnel_2m_qwen` | `+0.0648` (`[+0.0338, +0.1242]`) | `+0.0244` (`[-0.0089, +0.0741]`) |
| `two_layer_mv99_qwen38_oof` − `mv100_mv97_funnel_2m_qwen` | `+0.0523` (`[+0.0240, +0.1278]`) | `-0.0244` (`[-0.0898, +0.0385]`) |
| `two_layer_mv99_qwen2m_oof` − `mv100_mv97_funnel_2m_qwen` | `+0.0927` (`[+0.0648, +0.1616]`) | `+0.0569` (`[+0.0275, +0.1161]`) |
| `mv103_mv99_funnel_qwen4` − `two_layer_mv97_qwen2m_oof` | `+0.0454` (`[+0.0044, +0.1099]`) | `+0.0163` (`[-0.0397, +0.1040]`) |
| `mv103_mv99_funnel_qwen38` − `two_layer_mv97_qwen2m_oof` | `+0.0362` (`[+0.0024, +0.1265]`) | `-0.0407` (`[-0.1255, +0.0584]`) |
| `mv103_mv99_funnel_2m_qwen` − `two_layer_mv97_qwen2m_oof` | `+0.0719` (`[+0.0343, +0.1498]`) | `+0.0528` (`[+0.0192, +0.1250]`) |
| `two_layer_mv99_qwen4_oof` − `two_layer_mv97_qwen2m_oof` | `+0.0594` (`[+0.0267, +0.1199]`) | `+0.0163` (`[-0.0253, +0.0767]`) |
| `two_layer_mv99_qwen38_oof` − `two_layer_mv97_qwen2m_oof` | `+0.0469` (`[+0.0177, +0.1271]`) | `-0.0325` (`[-0.1047, +0.0267]`) |
| `two_layer_mv99_qwen2m_oof` − `two_layer_mv97_qwen2m_oof` | `+0.0873` (`[+0.0565, +0.1578]`) | `+0.0488` (`[+0.0135, +0.1075]`) |

### 4. Binary `misplaced == true` Operating Points & Target-Paragraph Recovery

| Arm | `total_flagged` (`tp` / `fp`) | `precision` (95% CI) | `recall` (95% CI) | `unperturbed_ff_per_doc` (95% CI) | `target_paragraph_hit_rate` (detected / all funnel) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv96_qwen4_35b` | `170` (`105` / `65`) | `0.6176` (`[0.5189, 0.6918]`) | `0.4268` (`[0.3309, 0.5256]`) | `2.7083` (`[1.4573, 4.3750]`) | `83/105 = 0.7905` / `83/160 = 0.5188` |
| `mv96_qwen38_27b` | `186` (`115` / `71`) | `0.6183` (`[0.5288, 0.6954]`) | `0.4675` (`[0.3923, 0.5714]`) | `2.9583` (`[1.5000, 4.6677]`) | `89/115 = 0.7739` / `89/160 = 0.5563` |
| `mv100_qwen4_35b` | `163` (`111` / `52`) | `0.6810` (`[0.6105, 0.7333]`) | `0.4512` (`[0.3561, 0.5234]`) | `2.1667` (`[0.9573, 3.7917]`) | `88/111 = 0.7928` / `88/196 = 0.4490` |
| `mv100_qwen38_27b` | `199` (`124` / `75`) | `0.6231` (`[0.5494, 0.7196]`) | `0.5041` (`[0.4256, 0.5772]`) | `3.1250` (`[1.1250, 5.6250]`) | `98/124 = 0.7903` / `98/196 = 0.5000` |
| `mv103_qwen4_35b` | `171` (`125` / `46`) | `0.7310` (`[0.6796, 0.7864]`) | `0.5081` (`[0.4344, 0.5839]`) | `1.9167` (`[0.8323, 3.2500]`) | `98/125 = 0.7840` / `98/209 = 0.4689` |
| `mv103_qwen38_27b` | `206` (`138` / `68`) | `0.6699` (`[0.6010, 0.7525]`) | `0.5610` (`[0.4942, 0.6592]`) | `2.8333` (`[1.1667, 4.9167]`) | `112/138 = 0.8116` / `112/209 = 0.5359` |

**Interpretation (Part A):** Replacing `MV-100`'s `r80` funnel (`1,430` items, `196` positives = `79.67%` recall ceiling, `1,234` negatives) with `MV-99`'s stronger `r85` funnel (`1,034` items, `209` positives = `84.96%` recall ceiling, `825` negatives) simultaneously raises the recall ceiling by `+5.29 pp` and strips `409` negatives before LLM verification. Every primary MV-103 arm significantly beats both `mv99_hybrid_mv84_large_mv97_bge_oof` and `two_layer_mv97_qwen2m_oof` on `PR-AUC`, and both two-model arms also significantly lift `recall_at_1ff` (`mv103_mv99_funnel_2m_qwen`: `pr_auc = 0.6466`, `precision_at_r50 = 0.7949`, `recall_at_r50 = 0.5041`, `unperturbed_ff_per_doc_at_r50 = 1.3333`, `recall_at_1ff = 0.4675`, `roc_auc = 0.9331`; `two_layer_mv99_qwen2m_oof`: `pr_auc = 0.6620`, `precision_at_r50 = 0.7908`, `recall_at_1ff = 0.4634`, `precision_at_1ff = 0.8143`, `roc_auc = 0.9311`). Only the `unperturbed_ff_per_doc_at_r50 <= 1.0` clause (`1.3333` vs `<= 1.0`, i.e., `32` vs `<= 24` false flags across `24` docs) keeps the verdict at `beats_mv100_and_mv99_below_g05_bar`.

---

## Part B — Decoupled `0..10` `evidence_support_score` `G-07.3` Local-Evidence Grounding

### 1. Sub-task B1: Unperturbed `MV-93` `C5_high_conf` Volume (`n_candidates = 374` Paragraphs / `24` Docs)

#### Baseline Arms (`MV-94`, `MV-96`, `MV-100`)

| Arm | `unsupported == true` `total` / `flags_per_doc` Mean (95% CI, med, max) | `severity >= 4` `total` / `flags_per_doc` Mean (95% CI, med, max) | `severity == 5` `total` / `flags_per_doc` Mean (95% CI, med, max) |
| --- | ---: | ---: | ---: |
| `mv94_gemma_26b` | `172` / `7.1667` (`[3.0417, 12.2917]`, `2.5`, `47.0`) | `129` / `5.3750` (`[1.7500, 10.1667]`, `1.0`, `46.0`) | `2` / `0.0833` (`[0.0000, 0.2083]`, `0.0`, `1.0`) |
| `mv96_generic_qwen4_35b` | `41` / `1.7083` (`[0.4583, 3.2917]`, `0.0`, `16.0`) | `2` / `0.0833` (`[0.0000, 0.2083]`, `0.0`, `1.0`) | `0` / `0.0000` (`[0.0000, 0.0000]`, `0.0`, `0.0`) |
| `mv96_generic_qwen38_27b` | `40` / `1.6667` (`[0.6250, 2.9594]`, `0.0`, `13.0`) | `32` / `1.3333` (`[0.4167, 2.5833]`, `0.0`, `13.0`) | `1` / `0.0417` (`[0.0000, 0.1250]`, `0.0`, `1.0`) |
| `grounded_qwen4_35b` | `142` / `5.9167` (`[2.5823, 9.9594]`, `1.5`, `37.0`) | `137` / `5.7083` (`[2.3750, 9.7927]`, `1.5`, `36.0`) | `10` / `0.4167` (`[0.1250, 0.7917]`, `0.0`, `3.0`) |
| `grounded_qwen38_27b` | `92` / `3.8333` (`[1.6250, 6.5010]`, `1.0`, `24.0`) | `92` / `3.8333` (`[1.5417, 6.5833]`, `1.0`, `24.0`) | `71` / `2.9583` (`[1.1250, 5.0010]`, `0.5`, `17.0`) |
| `grounded_2m_qwen` | `92` / `3.8333` (`[1.5833, 6.5417]`, `1.0`, `25.0`) | `85` / `3.5417` (`[1.4583, 6.0844]`, `1.0`, `22.0`) | `8` / `0.3333` (`[0.1250, 0.5844]`, `0.0`, `2.0`) |

#### Primary MV-103 Decoupled Local-Grounding Arms

| Arm | `unsupported == true` `total` / `flags_per_doc` Mean (95% CI, med, max) | `score >= 0.7` `total` / `flags_per_doc` Mean (95% CI, med, max) | `score >= 0.8` `total` / `flags_per_doc` Mean (95% CI, med, max) |
| --- | ---: | ---: | ---: |
| `decoupled_claim_gated_qwen4` | `327` / `13.6250` (`[6.6250, 22.2083]`, `4.5`, `68.0`) | `326` / `13.5833` (`[6.7917, 21.7500]`, `4.5`, `66.0`) | `268` / `11.1667` (`[5.7073, 17.5833]`, `4.5`, `60.0`) |
| `decoupled_evidence_absence_qwen4` | `327` / `13.6250` (`[6.6250, 22.2083]`, `4.5`, `68.0`) | `331` / `13.7917` (`[6.8333, 22.2500]`, `4.5`, `69.0`) | `273` / `11.3750` (`[5.7490, 18.0417]`, `4.5`, `63.0`) |
| `decoupled_claim_gated_qwen38` | `234` / `9.7500` (`[5.2917, 15.0427]`, `4.0`, `42.0`) | `215` / `8.9583` (`[5.2073, 13.6667]`, `4.0`, `38.0`) | `199` / `8.2917` (`[4.5833, 12.5010]`, `4.0`, `38.0`) |
| `decoupled_evidence_absence_qwen38` | `234` / `9.7500` (`[5.2917, 15.0427]`, `4.0`, `42.0`) | `233` / `9.7083` (`[5.3333, 15.4167]`, `4.0`, `51.0`) | `217` / `9.0417` (`[4.7083, 14.1687]`, `4.0`, `51.0`) |
| `decoupled_claim_gated_2m_qwen` | `270` / `11.2500` (`[5.9990, 17.5833]`, `4.5`, `51.0`) | `261` / `10.8750` (`[5.9583, 16.9594]`, `4.5`, `50.0`) | `202` / `8.4167` (`[4.7073, 12.6260]`, `4.0`, `38.0`) |
| `decoupled_evidence_absence_2m_qwen` | `288` / `12.0000` (`[6.0417, 19.1708]`, `4.5`, `64.0`) | `279` / `11.6250` (`[6.0417, 18.6281]`, `4.5`, `63.0`) | `220` / `9.1667` (`[4.7917, 14.3760]`, `4.0`, `51.0`) |

**Part B1 `reason_code_counts` (`374` paragraphs each, MV-103 decoupled arms):**
- `qwen4_35b` (`decoupled_claim_gated_qwen4` / `decoupled_evidence_absence_qwen4`): `no_local_evidence = 248`, `partial_evidence = 109`, `grounded = 12`, `no_substantive_claim = 5`.
- `qwen38_27b` (`decoupled_claim_gated_qwen38` / `decoupled_evidence_absence_qwen38`): `no_local_evidence = 208`, `partial_evidence = 100`, `grounded = 48`, `no_substantive_claim = 18`.

### 2. Sub-task B2: Controlled Evidence-Ablation Sensitivity (`n_pairs = 74` Grounded Paragraphs / `148` Items)

| Arm | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) | `ablation_roc_auc` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv94_gemma_26b` | `0.3108` (`[0.2000, 0.4314]`) | `0.4865` (`[0.3623, 0.6232]`) | `+0.1757` (`[+0.0875, +0.2692]`) | `0.1757` (`[0.0921, 0.2676]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.5870` (`[0.5455, 0.6332]`) |
| `mv96_generic_qwen4_35b` | `0.0676` (`[0.0000, 0.1858]`) | `0.1486` (`[0.0411, 0.2787]`) | `+0.0811` (`[-0.0253, +0.2059]`) | `0.1081` (`[0.0192, 0.2273]`) | `0.0270` (`[0.0000, 0.0667]`) | `0.5288` (`[0.4715, 0.5817]`) |
| `mv96_generic_qwen38_27b` | `0.0946` (`[0.0000, 0.2258]`) | `0.1757` (`[0.0789, 0.2899]`) | `+0.0811` (`[+0.0000, +0.1918]`) | `0.1081` (`[0.0375, 0.2000]`) | `0.0270` (`[0.0000, 0.0667]`) | `0.5361` (`[0.4853, 0.5895]`) |
| `grounded_qwen4_35b` | `0.1486` (`[0.0723, 0.2464]`) | `0.4189` (`[0.3026, 0.5574]`) | `+0.2703` (`[+0.1562, +0.3919]`) | `0.2973` (`[0.2027, 0.4091]`) | `0.0270` (`[0.0000, 0.0659]`) | `0.5606` (`[0.4860, 0.6331]`) |
| `grounded_qwen38_27b` | `0.0811` (`[0.0241, 0.1618]`) | `0.2162` (`[0.1231, 0.3125]`) | `+0.1351` (`[+0.0312, +0.2245]`) | `0.1757` (`[0.1077, 0.2464]`) | `0.0405` (`[0.0000, 0.1084]`) | `0.4438` (`[0.3841, 0.4954]`) |
| `grounded_2m_qwen` | `0.1081` (`[0.0377, 0.2000]`) | `0.2568` (`[0.1636, 0.3553]`) | `+0.1486` (`[+0.0400, +0.2500]`) | `0.1892` (`[0.1159, 0.2716]`) | `0.0405` (`[0.0000, 0.1084]`) | `0.5422` (`[0.4756, 0.6024]`) |
| `decoupled_claim_gated_qwen4` | `0.5135` (`[0.3750, 0.6607]`) | `0.8108` (`[0.6842, 0.9231]`) | `+0.2973` (`[+0.2048, +0.3816]`) | `0.3108` (`[0.2206, 0.3973]`) | `0.0135` (`[0.0000, 0.0441]`) | `0.7597` (`[0.7131, 0.8173]`) |
| `decoupled_evidence_absence_qwen4` | `0.5135` (`[0.3750, 0.6607]`) | `0.8108` (`[0.6842, 0.9231]`) | `+0.2973` (`[+0.2048, +0.3816]`) | `0.3108` (`[0.2206, 0.3973]`) | `0.0135` (`[0.0000, 0.0441]`) | `0.7867` (`[0.7477, 0.8364]`) |
| `decoupled_claim_gated_qwen38` | `0.3919` (`[0.2823, 0.5082]`) | `0.7027` (`[0.5660, 0.8296]`) | `+0.3108` (`[+0.1785, +0.4405]`) | `0.3378` (`[0.2203, 0.4528]`) | `0.0270` (`[0.0000, 0.0682]`) | `0.7619` (`[0.7020, 0.8264]`) |
| `decoupled_evidence_absence_qwen38` | `0.3919` (`[0.2823, 0.5082]`) | `0.7027` (`[0.5660, 0.8296]`) | `+0.3108` (`[+0.1785, +0.4405]`) | `0.3378` (`[0.2203, 0.4528]`) | `0.0270` (`[0.0000, 0.0682]`) | `0.7750` (`[0.7218, 0.8308]`) |
| `decoupled_claim_gated_2m_qwen` | `0.4189` (`[0.2817, 0.5690]`) | `0.7297` (`[0.5967, 0.8572]`) | `+0.3108` (`[+0.2179, +0.4079]`) | `0.3108` (`[0.2169, 0.4085]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.7645` (`[0.7129, 0.8244]`) |
| `decoupled_evidence_absence_2m_qwen` | `0.4189` (`[0.2817, 0.5690]`) | `0.7568` (`[0.6315, 0.8769]`) | `+0.3378` (`[+0.2373, +0.4426]`) | `0.3378` (`[0.2321, 0.4384]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.7853` (`[0.7388, 0.8380]`) |

**`decoupled_2m_qwen_diagnostics` (unanimous / union):**
- B1 `flags_per_doc` mean: unanimous = `9.6667`, union = `13.7083`.
- B2 unanimous intact / ablated flag rate: `0.3784` / `0.6622`; union intact / ablated flag rate: `0.5270` / `0.8514`.

### 3. Paired Part B Differences vs `MV-94`, `MV-96`, and `MV-100` Baselines

| Comparison | `delta_ablation_roc_auc` (95% CI) | `delta_b2_delta_flag_rate` (95% CI) |
| --- | ---: | ---: |
| `decoupled_claim_gated_qwen4` − `mv94_gemma_26b` | `+0.1727` (`[+0.1113, +0.2469]`) | `+0.1216` (`[-0.0137, +0.2535]`) |
| `decoupled_claim_gated_qwen4` − `mv96_generic_qwen4_35b` | `+0.2309` (`[+0.1688, +0.3017]`) | `+0.2162` (`[+0.0441, +0.3571]`) |
| `decoupled_claim_gated_qwen4` − `mv96_generic_qwen38_27b` | `+0.2236` (`[+0.1626, +0.2981]`) | `+0.2162` (`[+0.0652, +0.3472]`) |
| `decoupled_claim_gated_qwen4` − `grounded_qwen4_35b` | `+0.1991` (`[+0.1271, +0.2757]`) | `+0.0270` (`[-0.1167, +0.1507]`) |
| `decoupled_claim_gated_qwen4` − `grounded_qwen38_27b` | `+0.3159` (`[+0.2459, +0.4016]`) | `+0.1622` (`[+0.0533, +0.2800]`) |
| `decoupled_claim_gated_qwen4` − `grounded_2m_qwen` | `+0.2175` (`[+0.1523, +0.2876]`) | `+0.1486` (`[+0.0322, +0.2540]`) |
| `decoupled_claim_gated_qwen38` − `mv94_gemma_26b` | `+0.1749` (`[+0.1007, +0.2523]`) | `+0.1351` (`[-0.0582, +0.3034]`) |
| `decoupled_claim_gated_qwen38` − `mv96_generic_qwen4_35b` | `+0.2331` (`[+0.1521, +0.3213]`) | `+0.2297` (`[+0.0339, +0.4096]`) |
| `decoupled_claim_gated_qwen38` − `mv96_generic_qwen38_27b` | `+0.2258` (`[+0.1525, +0.3053]`) | `+0.2297` (`[+0.0566, +0.3857]`) |
| `decoupled_claim_gated_qwen38` − `grounded_qwen4_35b` | `+0.2012` (`[+0.1222, +0.2876]`) | `+0.0405` (`[-0.1588, +0.2105]`) |
| `decoupled_claim_gated_qwen38` − `grounded_qwen38_27b` | `+0.3181` (`[+0.2485, +0.3967]`) | `+0.1757` (`[+0.0384, +0.3171]`) |
| `decoupled_claim_gated_qwen38` − `grounded_2m_qwen` | `+0.2197` (`[+0.1496, +0.2957]`) | `+0.1622` (`[+0.0135, +0.3014]`) |
| `decoupled_claim_gated_2m_qwen` − `mv94_gemma_26b` | `+0.1775` (`[+0.1105, +0.2516]`) | `+0.1351` (`[-0.0114, +0.2742]`) |
| `decoupled_claim_gated_2m_qwen` − `mv96_generic_qwen4_35b` | `+0.2358` (`[+0.1643, +0.3127]`) | `+0.2297` (`[+0.0923, +0.3514]`) |
| `decoupled_claim_gated_2m_qwen` − `mv96_generic_qwen38_27b` | `+0.2285` (`[+0.1635, +0.3024]`) | `+0.2297` (`[+0.1077, +0.3514]`) |
| `decoupled_claim_gated_2m_qwen` − `grounded_qwen4_35b` | `+0.2039` (`[+0.1319, +0.2834]`) | `+0.0405` (`[-0.1000, +0.1765]`) |
| `decoupled_claim_gated_2m_qwen` − `grounded_qwen38_27b` | `+0.3208` (`[+0.2545, +0.4003]`) | `+0.1757` (`[+0.0727, +0.2973]`) |
| `decoupled_claim_gated_2m_qwen` − `grounded_2m_qwen` | `+0.2223` (`[+0.1577, +0.2929]`) | `+0.1622` (`[+0.0625, +0.2703]`) |
| `decoupled_evidence_absence_qwen4` − `mv94_gemma_26b` | `+0.1997` (`[+0.1476, +0.2610]`) | `+0.1216` (`[-0.0137, +0.2535]`) |
| `decoupled_evidence_absence_qwen4` − `mv96_generic_qwen4_35b` | `+0.2579` (`[+0.1889, +0.3420]`) | `+0.2162` (`[+0.0441, +0.3571]`) |
| `decoupled_evidence_absence_qwen4` − `mv96_generic_qwen38_27b` | `+0.2506` (`[+0.1927, +0.3178]`) | `+0.2162` (`[+0.0652, +0.3472]`) |
| `decoupled_evidence_absence_qwen4` − `grounded_qwen4_35b` | `+0.2261` (`[+0.1575, +0.2980]`) | `+0.0270` (`[-0.1167, +0.1507]`) |
| `decoupled_evidence_absence_qwen4` − `grounded_qwen38_27b` | `+0.3430` (`[+0.2859, +0.4171]`) | `+0.1622` (`[+0.0533, +0.2800]`) |
| `decoupled_evidence_absence_qwen4` − `grounded_2m_qwen` | `+0.2445` (`[+0.1868, +0.3071]`) | `+0.1486` (`[+0.0322, +0.2540]`) |
| `decoupled_evidence_absence_qwen38` − `mv94_gemma_26b` | `+0.1880` (`[+0.1191, +0.2597]`) | `+0.1351` (`[-0.0582, +0.3034]`) |
| `decoupled_evidence_absence_qwen38` − `mv96_generic_qwen4_35b` | `+0.2463` (`[+0.1688, +0.3290]`) | `+0.2297` (`[+0.0339, +0.4096]`) |
| `decoupled_evidence_absence_qwen38` − `mv96_generic_qwen38_27b` | `+0.2390` (`[+0.1660, +0.3140]`) | `+0.2297` (`[+0.0566, +0.3857]`) |
| `decoupled_evidence_absence_qwen38` − `grounded_qwen4_35b` | `+0.2144` (`[+0.1362, +0.2965]`) | `+0.0405` (`[-0.1588, +0.2105]`) |
| `decoupled_evidence_absence_qwen38` − `grounded_qwen38_27b` | `+0.3313` (`[+0.2665, +0.4027]`) | `+0.1757` (`[+0.0384, +0.3171]`) |
| `decoupled_evidence_absence_qwen38` − `grounded_2m_qwen` | `+0.2328` (`[+0.1645, +0.3031]`) | `+0.1622` (`[+0.0135, +0.3014]`) |
| `decoupled_evidence_absence_2m_qwen` − `mv94_gemma_26b` | `+0.1983` (`[+0.1366, +0.2626]`) | `+0.1622` (`[+0.0161, +0.3016]`) |
| `decoupled_evidence_absence_2m_qwen` − `mv96_generic_qwen4_35b` | `+0.2566` (`[+0.1835, +0.3404]`) | `+0.2568` (`[+0.1098, +0.3846]`) |
| `decoupled_evidence_absence_2m_qwen` − `mv96_generic_qwen38_27b` | `+0.2493` (`[+0.1841, +0.3165]`) | `+0.2568` (`[+0.1265, +0.3827]`) |
| `decoupled_evidence_absence_2m_qwen` − `grounded_qwen4_35b` | `+0.2247` (`[+0.1519, +0.3007]`) | `+0.0676` (`[-0.0769, +0.2000]`) |
| `decoupled_evidence_absence_2m_qwen` − `grounded_qwen38_27b` | `+0.3416` (`[+0.2815, +0.4113]`) | `+0.2027` (`[+0.0976, +0.3200]`) |
| `decoupled_evidence_absence_2m_qwen` − `grounded_2m_qwen` | `+0.2432` (`[+0.1796, +0.3093]`) | `+0.1892` (`[+0.0875, +0.2949]`) |

### 4. Decoupled Grounding Telemetry (`makes_substantive_claim`, `local_evidence_present`, `evidence_support_score`, `evidence_count`)

| Arm & Subset | `n` | `makes_substantive_claim_rate` | `local_evidence_present_rate` | `mean_evidence_support_score` | `mean_evidence_count` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4_35b` — B1 unperturbed | `374` | `0.9866` | `0.3235` | `1.7914` | `0.6818` |
| `qwen4_35b` — B2 intact | `74` | `1.0000` | `0.7838` | `3.9730` | `2.4865` |
| `qwen4_35b` — B2 ablated | `74` | `0.9730` | `0.2973` | `1.8919` | `0.6622` |
| `qwen38_27b` — B1 unperturbed | `374` | `0.9519` | `0.3957` | `2.4064` | `0.8369` |
| `qwen38_27b` — B2 intact | `74` | `1.0000` | `0.8243` | `5.4324` | `2.4730` |
| `qwen38_27b` — B2 ablated | `74` | `0.9865` | `0.4324` | `2.5811` | `0.8514` |

**Interpretation (Part B):** Decoupling `makes_substantive_claim` from `evidence_support_score (0..10)` completely resolves the `MV-100` `has_empirical_claim` collapse: under citation/evidence ablation, `makes_substantive_claim_rate` stays near `1.0` (`1.0000 -> 0.9730` on `qwen4_35b`, `1.0000 -> 0.9865` on `qwen38_27b`) while `mean_evidence_support_score` drops by more than half (`3.9730 -> 1.8919` on `qwen4_35b`, `5.4324 -> 2.5811` on `qwen38_27b`) and `local_evidence_present_rate` drops sharply (`0.7838 -> 0.2973` and `0.8243 -> 0.4324`). Consequently, `ablation_roc_auc` jumps from `0.4438`–`0.5606` (`MV-100`) to `0.7597`–`0.7867` across all `6` primary MV-103 arms, beating every `MV-94`, `MV-96`, and `MV-100` baseline by `+0.1727` to `+0.3430` (`ci_lo >= +0.1007`), with `0.0000` reverse flips on both two-model arms. Both `qwen38_27b` arms simultaneously satisfy `ablation_signal_verified` and B1 `unsupported == true` `flags_per_doc <= 10.0` (`9.7500`), triggering `reduces_unsupported_to_actionable_bar`. Note that B2 intact flag rates (`0.3919`–`0.5135`) and B1 `qwen4_35b` volume (`13.6250` flags/doc) remain elevated and would need operator calibration / threshold tuning before any `G-07` gate evaluation.

---

## Execution, Parse/Truncation Diagnostics, Compute Leases & D-089 Unloads (D-069, D-081, D-089)

### 1. Per-Arm Verification Diagnostics

| Field | `qwen38_27b` (run 1st, warm) | `qwen4_35b` (run 2nd) |
| --- | ---: | ---: |
| `model` (`$GQ_MODEL`) | `qwen3.8-27b-hq` | `qwen4-35b-a3b-iq4` |
| `max_tokens` | `8,192` | `16,384` (D-074) |
| `lease_id` | `bc082a4b0d` | `0bbe32d85f` |
| `smoke_ok` | `true` (`3/3` synthetic smoke items) | `true` (`3/3` synthetic smoke items) |
| `total_funnel_items` (`reused` / `fresh`) | `1,034` (`875` / `159`; `606` `MV-96` + `269` `MV-100`-only) | `1,034` (`875` / `159`; `606` `MV-96` + `269` `MV-100`-only) |
| `reused_overlap_both_verified_count` | `527` | `527` |
| `part_b_total_items` | `522` | `522` |
| `requests_sent` | `684` (`3` smoke + `159` delta Part A + `522` Part B) | `684` (`3` smoke + `159` delta Part A + `522` Part B) |
| `items_ok` / `items_failed` | `681` / `0` | `681` / `0` |
| `items_skipped_resume` | `0` | `0` |
| `http_errors` / `schema_fallbacks` / `parse_repairs` | `0` / `0` / `0` | `0` / `0` / `0` |
| `truncated_max_tokens` (`finish_reason == 'length'`) | `0` (`681/681` `finish_reason == 'stop'`) | `0` (`681/681` `finish_reason == 'stop'`) |
| Fresh Part A latency (`total` / `median` / `max`) | `238.0 s` / `1.39 s` / `3.70 s` | `108.6 s` / `0.63 s` / `1.79 s` |
| Part B latency (`total` / `median` / `max`) | `748.4 s` / `1.43 s` / `2.00 s` | `268.3 s` / `0.51 s` / `0.96 s` |
| Wall-clock runtime (`gq run`) | `16m34s` | `6m30s` |
| `cloud_spend_usd` | `$0.00` | `$0.00` |

### 2. Compute Leases & D-089 Unload Outcomes

| Step | Lease ID | Claim | Thread Cap | Outcome |
| --- | --- | --- | ---: | --- |
| Premise `verify-freeze` | `d4d20ecc9d` | `cpu:2` | 2 | Exit `0`, `ok = true`, strictly `['freeze.json']` |
| `build-funnel` | `8220ebd79b` | `cpu:2` | 2 | Exit `0`, `ok = true`, `1,034` candidates (`875` reusable: `606` `MV-96` + `269` `MV-100`-only; `159` delta), `recall_target_used = 0.85`, `fallback_triggered = false` |
| `verify --model-arm qwen38_27b` | `bc082a4b0d` | `llm=qwen3.8-27b-hq` | 2 | Exit `0`, `16m34s` (warm GPU 0), `681/681` items OK, `0` errors/fallbacks/repairs/truncations |
| D-089 unload (`qwen38_27b`) | `2cc932d181` | `llm=qwen3.8-27b-hq` | — | Exit `0`, `left loaded: 2 leases name qwen3.8-27b-hq` (another project's queued lease `535da391a9` also names `llm=c2.qwen3.8-27b-hq`, so D-089 conditional unload preserved it) |
| `verify --model-arm qwen4_35b` | `0bbe32d85f` | `llm=qwen4-35b-a3b-iq4` | 2 | Exit `0`, `6m30s`, `681/681` items OK, `0` errors/fallbacks/repairs/truncations |
| D-089 unload (`qwen4_35b`) | `c2319bf71b` | `llm=qwen4-35b-a3b-iq4` | — | Exit `0`, `already unloaded: qwen4-35b-a3b-iq4`; `gq status` confirmed `llama-swap models: none loaded` and GPU 0 at `0.0/24 GB` VRAM |
| `evaluate` | `9f6aad8898` | `cpu:2` | 2 | Exit `0`, `24s`, `ok = true`, `parity_check.max_abs_diff = 0.0` (`142` fields), all 3 verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_mv99_funnel_and_decoupled_grounding.py`: `61e1dca7c6749c18a4d70a57e65c433afe3c7016a176f88f698845e7007ab749`
- `experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json`: `0c53368be37e28ea35109a4f16725f7b21191f095806ea0660240d1677971257`
- `docs/discovery/d112-mv99-funnel-and-decoupled-grounding-r313.md`: `cdf14ffe868bc1f40a6c0e6402deedede9e826c4cd39861b170d6c3f6ae829e4`
- `/work/embed-write/output/moves/mv103-r313/freeze.json`: `d17179c630237c8bf6051a3135e4e0c84f1ca79cab26d0e0c9a3296dcdc8bd60`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv103-r313/`, gitignored)

- `funnel_manifest.json`: `7ece51de628d16a2f72ca47e2b668c4cf26bc230304ae5c1b571d22af6900e9c`
- `part_a_qwen38_27b.jsonl`: `e2f71b27c0334b69c2a39bd983493f9bb934293b7bc12fc01f74edb74e68f29f`
- `part_b_qwen38_27b.jsonl`: `137a5437f23d64c8a3a68d4edb958661036ffa42e9b977b490b4e47a926e6b89`
- `verify_summary_qwen38_27b.json`: `ef1f0e2c1ac9e173df11bc8cc571e7681c29e85475910dda4a4aeff12d00c5db`
- `part_a_qwen4_35b.jsonl`: `62009c8df73ef648d40853ec1a757beb252273fb2eec47790b306852f4a281fc`
- `part_b_qwen4_35b.jsonl`: `edf43e6f6555bbbb19776d7dfd074af83411d9811e7e93bc09bacea760d8acee`
- `verify_summary_qwen4_35b.json`: `cb06dab4cf7683782d4e0b2651be9e84f1907fcaed9f39bf593d2d24c9d0757c`
- `results.json`: `91d029cd7392db7387157a1fe2e3fefc0e13bf6338bfbbfa23de28ec4d00e074`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv99_funnel_and_decoupled_grounding.py` remains CLI-only and unwired in product code until `G-05` / `G-07` pass.
- **No frozen files modified:** Zero edits to `experiments/d112_mv99_funnel_and_decoupled_grounding.py`, `experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json`, `tests/test_d112_mv99_funnel_and_decoupled_grounding.py`, `docs/discovery/d112-mv99-funnel-and-decoupled-grounding-r313.md`, `docs/todo*.md`, `docs/decisions.md`, or any prior `experiments/*.py` or prior `output/moves/` directories.
- **Provisional / LLM-built (D-110, D-115):** Strictly LLM-built / provisional discovery; NOT a `G-05` or `G-07` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
