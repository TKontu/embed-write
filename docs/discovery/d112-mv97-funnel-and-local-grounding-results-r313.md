# MV-100 · D-112 MV-97 Trained-Hybrid Funnel (`r80`) & G-07.3 Local-Evidence Grounding Prompt: Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery run (Round 197, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-mv97-funnel-and-local-grounding-r313.md`, `PR #1578`, merge `8e6915e8afe27caf547c1df1bfe23196610302fb`, independent strong-model D-034 review `ready-with-nits` `issuecomment-7790550732`) over `MV-91`/`MV-94`/`MV-96`/`MV-97`'s exact `5,208`-item placement denominator and verbatim `MV-94` Part B items (`374` `C5_high_conf` paragraphs + `74` evidence-ablation pairs = `522` items). It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All verification ran 100% locally (`$0.00` USD cloud spend) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, docs, or freeze files.

- **Row & lane:** MV-100 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A503` (2026-12-17).
- **Base commit:** `8e6915e8afe27caf547c1df1bfe23196610302fb` (Step 1 D-034 freeze merged via `PR #1578`).
- **Frozen module, preregistration & freeze (unmodified):**
  - `experiments/d112_mv97_funnel_and_local_grounding.py` (`sha256: 0482f68b01ab085ee16d7706f84a91eddde47da16a38aaca24d0dc88dfdec8f9`)
  - `experiments/preregistration/d112_mv97_funnel_and_local_grounding.json` (`sha256: c10cfd29bad8cb3896300f64f3f32e5752fbd8c5749df5a87584064cb3902776`)
  - `/work/embed-write/output/moves/mv100-r313/freeze.json` (`sha256: 1ba8d7693a3181cdcfa943e8ead3724fa2fe77f246201ac0973234b1e887fc25`)
- **Models & spend:** `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via `$GQ_MODEL` at `temperature = 0.0`, `1,088` requests per arm (`3` synthetic smoke + `563` fresh delta Part A + `522` Part B; `867` overlapping Part A items reused verbatim from `MV-96` after fail-closed prompt-hash verification; `2,176` total requests across both arms), **`$0.00` USD** cloud spend.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `part_a_boot = 100100`, `part_b_boot = 100200`).
- **Upstream parity check (`MV-91`/`MV-94`/`MV-96`/`MV-97`):** `ok = true`, **`91` checked fields**, **`max_abs_diff = 0.0`** (`atol = 1e-12`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `mv97_funnel_placement_verdict` | **`no_gain_over_mv96_bge_funnel`** | No primary MV-100 Part A arm clears the `G-05` operational bar (`precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`; highest is `mv100_mv97_funnel_2m_qwen` at `precision_at_r50 = 0.6851`, `recall_at_r50 = 0.5041`, `unperturbed_ff_per_doc_at_r50 = 2.3750`). Both two-model MV-100 arms significantly beat `mv96_bge_funnel_2m_qwen` on `delta_pr_auc` (`mv100_mv97_funnel_2m_qwen`: `+0.0779` `[+0.0113, +0.1167]`; `two_layer_mv97_qwen2m_oof`: `+0.0833` `[+0.0119, +0.1260]`), **but** their `delta_recall_at_1ff` 95% CIs cross `0.0` (`+0.0447` `[-0.0459, +0.0912]` and `+0.0528` `[-0.0396, +0.1047]`), failing the conjunctive `beats_mv96_bge_funnel_below_g05_bar` rule requiring `ci_lo > 0.0` on **both** metrics. |
| `local_grounding_ablation_verdict` | **`ablation_signal_weak_or_null`** | All three primary Part B arms achieve `delta_flag_rate` `ci_lo > 0.0` (`grounded_qwen4_35b`: `+0.2703` `[+0.1538, +0.4032]`; `grounded_qwen38_27b`: `+0.1351` `[+0.0227, +0.2254]`; `grounded_2m_qwen`: `+0.1486` `[+0.0351, +0.2500]`), **but** none reaches `ablation_roc_auc >= 0.65` with `ci_lo > 0.55` (`0.5606` `[0.4857, 0.6333]`, `0.4438` `[0.3821, 0.4983]`, `0.5422` `[0.4763, 0.6030]`), and none beats both generic `MV-96` Qwen arms with `ci_lo > 0.0` on `delta_ablation_roc_auc`. |
| `local_grounding_unsupported_verdict` | **`unsupported_unrescued_or_insensitive`** | Although all three grounded Part B arms have binary `unsupported == true` `flags_per_doc` mean well below `<= 10.0` (`5.9167`, `3.8333`, `3.8333`), both actionable verdicts are gated on the **same** arm clearing `ablation_signal_verified`, which did not pass. |

---

## Part A — `G-05` Placement Rescue via `MV-97` Trained-Hybrid `r80` Funnel

### 1. Funnel Summary & Upstream Parity

- **Denominator (`5,208` total items across `24` docs / `5` verbatim folds):** `246` planted cross-paragraph misplacements + `4,962` unperturbed negative controls.
- **Stage 1 `MV-97` `r80` OOF funnel (`funnel_manifest.json`):** `1,430` candidates (`196` planted positives = **`79.67%` funnel recall ceiling**, up from `160/246 = 65.04%` in `MV-94`/`MV-96`; `1,234` unperturbed negatives); `recall_target_used = 0.8`, `fallback_triggered = false`.
- **Fail-closed `MV-96` overlap reuse:** `867` overlapping Part A candidates reused verbatim from `MV-96` after exact prompt-text SHA-256 verification; `563` newly admitted delta Part A candidates queried fresh on each local LLM arm.
- **Upstream parity check (`MV-91`/`MV-94`/`MV-96`/`MV-97`):** `ok = true`, `91` checked fields, `max_abs_diff = 0.0` (`atol = 1e-12`).

### 2. Primary Ranking & Operating-Point Metrics (24 Docs, 2,000 Cluster Bootstrap Draws)

#### Fast & `MV-96` BGE-Funnel Baselines

| Metric | `fast_bge_centred_loo` | `mv97_trained_modernbert_base` | `mv97_hybrid_trained_bge_oof` | `mv96_bge_funnel_qwen4` | `mv96_bge_funnel_qwen38` | `mv96_bge_funnel_2m_qwen` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0883, 0.1810]`) | `0.1118` (`[0.0893, 0.1251]`) | `0.2276` (`[0.1862, 0.2586]`) | `0.3772` (`[0.2937, 0.4450]`) | `0.3127` (`[0.2135, 0.3932]`) | `0.5351` (`[0.4590, 0.5911]`) |
| `recall_at_r50` | `0.4837` (`[0.3594, 0.6092]`) | `0.4919` (`[0.3008, 0.6213]`) | `0.4959` (`[0.3669, 0.5814]`) | `0.5122` (`[0.3970, 0.6260]`) | `0.5122` (`[0.4148, 0.6378]`) | `0.4959` (`[0.3974, 0.6058]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[18.2917, 43.1250]`) | `40.0417` (`[14.2500, 69.7094]`) | `17.2500` (`[7.2083, 28.7917]`) | `8.6667` (`[4.2917, 14.1250]`) | `11.5417` (`[6.3750, 17.3333]`) | `4.4167` (`[2.2917, 6.8344]`) |
| `recall_at_1ff` | `0.0732` (`[0.0403, 0.1228]`) | `0.0366` (`[0.0000, 0.0628]`) | `0.0772` (`[0.0325, 0.1061]`) | `0.2886` (`[0.1893, 0.4026]`) | `0.2439` (`[0.1673, 0.3333]`) | `0.3618` (`[0.2459, 0.4842]`) |
| `precision_at_1ff` | `0.4186` (`[0.2666, 0.5556]`) | `0.2647` (`[0.0000, 0.3529]`) | `0.4222` (`[0.3000, 0.5278]`) | `0.6827` (`[0.5574, 0.7938]`) | `0.6977` (`[0.5686, 0.8088]`) | `0.7542` (`[0.6415, 0.8364]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5417, 1.6250]`) | `1.0417` (`[0.1250, 2.1667]`) | `1.0833` (`[0.2917, 2.0417]`) | `1.3750` (`[0.5833, 2.4583]`) | `1.0833` (`[0.4167, 1.9167]`) | `1.2083` (`[0.5417, 2.0417]`) |
| `pr_auc` | `0.1691` (`[0.1191, 0.2217]`) | `0.1275` (`[0.0868, 0.1591]`) | `0.2665` (`[0.1982, 0.3290]`) | `0.4386` (`[0.3349, 0.5345]`) | `0.4123` (`[0.3314, 0.5106]`) | `0.4914` (`[0.3978, 0.5874]`) |
| `roc_auc` | `0.7792` (`[0.7309, 0.8262]`) | `0.7204` (`[0.6796, 0.7547]`) | `0.8600` (`[0.8298, 0.8879]`) | `0.8156` (`[0.7641, 0.8644]`) | `0.8126` (`[0.7637, 0.8643]`) | `0.8199` (`[0.7703, 0.8698]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `121` / `961` | `122` / `414` | `126` / `208` | `126` / `277` | `122` / `106` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `9` / `25` | `19` / `26` | `71` / `33` | `60` / `26` | `89` / `29` |

#### Primary MV-100 `MV-97` `r80`-Funnel & Strictly OOF Two-Layer L2-Logistic Arms (`lambda = 1.0`, `gtol = 1e-12`)

| Metric | `mv100_mv97_funnel_qwen4` | `mv100_mv97_funnel_qwen38` | `mv100_mv97_funnel_2m_qwen` | `two_layer_mv97_qwen4_oof` | `two_layer_mv97_qwen38_oof` | `two_layer_mv97_qwen2m_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.5775` (`[0.5455, 0.6194]`) | `0.6250` (`[0.5460, 0.7191]`) | `0.6851` (`[0.6180, 0.7628]`) | `0.6119` (`[0.5649, 0.6774]`) | `0.6142` (`[0.5357, 0.7128]`) | `0.6739` (`[0.6176, 0.7447]`) |
| `recall_at_r50` | `0.5000` (`[0.3846, 0.5904]`) | `0.5081` (`[0.4326, 0.5845]`) | `0.5041` (`[0.4247, 0.5714]`) | `0.5000` (`[0.4118, 0.5651]`) | `0.4919` (`[0.4186, 0.5683]`) | `0.5041` (`[0.4232, 0.5651]`) |
| `unperturbed_ff_per_doc_at_r50` | `3.7500` (`[1.4583, 6.5844]`) | `3.1250` (`[1.1250, 5.4167]`) | `2.3750` (`[0.8333, 4.2083]`) | `3.2500` (`[1.2917, 5.7094]`) | `3.1667` (`[1.1656, 5.5417]`) | `2.5000` (`[0.8740, 4.4167]`) |
| `recall_at_1ff` | `0.3659` (`[0.2667, 0.4509]`) | `0.2317` (`[0.1615, 0.2889]`) | `0.4065` (`[0.3171, 0.4833]`) | `0.3415` (`[0.2287, 0.4315]`) | `0.2439` (`[0.1579, 0.3074]`) | `0.4146` (`[0.3263, 0.4984]`) |
| `precision_at_1ff` | `0.7692` (`[0.6759, 0.8427]`) | `0.6867` (`[0.5818, 0.8485]`) | `0.8065` (`[0.7663, 0.8667]`) | `0.7568` (`[0.6639, 0.8475]`) | `0.7059` (`[0.6029, 0.8814]`) | `0.8095` (`[0.7636, 0.8641]`) |
| `realized_ff_per_doc_at_1ff` | `1.1250` (`[0.3750, 2.0417]`) | `1.0833` (`[0.2500, 2.0833]`) | `1.0000` (`[0.3333, 1.8750]`) | `1.1250` (`[0.3750, 2.1250]`) | `1.0417` (`[0.2083, 2.0010]`) | `1.0000` (`[0.3333, 1.7917]`) |
| `pr_auc` | `0.5240` (`[0.4117, 0.6060]`) | `0.4824` (`[0.4114, 0.5700]`) | `0.5693` (`[0.4904, 0.6358]`) | `0.5231` (`[0.4101, 0.6041]`) | `0.4846` (`[0.4142, 0.5778]`) | `0.5747` (`[0.4962, 0.6385]`) |
| `roc_auc` | `0.8870` (`[0.8604, 0.9090]`) | `0.8865` (`[0.8585, 0.9113]`) | `0.8906` (`[0.8640, 0.9132]`) | `0.8839` (`[0.8569, 0.9061]`) | `0.8847` (`[0.8569, 0.9095]`) | `0.8865` (`[0.8608, 0.9095]`) |
| `tp_at_r50` / `fp_at_r50` | `123` / `90` | `125` / `75` | `124` / `57` | `123` / `78` | `121` / `76` | `124` / `60` |
| `tp_at_1ff` / `fp_at_1ff` | `90` / `27` | `57` / `26` | `100` / `24` | `84` / `27` | `60` / `25` | `102` / `24` |

All `15` OOF L2-logistic fold fits (`3` arms × `5` folds) converged cleanly (`converged = true`, max `grad_norm`: `5.385e-14` for `two_layer_mv97_qwen4_oof`, `6.706e-14` for `two_layer_mv97_qwen38_oof`, `7.122e-14` for `two_layer_mv97_qwen2m_oof`).

### 3. Paired Differences vs `MV-96` BGE-Funnel Baselines & vs `mv97_hybrid_trained_bge_oof`

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `mv100_mv97_funnel_qwen4` − `mv96_bge_funnel_2m_qwen` | `+0.0326` (`[-0.0658, +0.0778]`) | `+0.0041` (`[-0.0866, +0.0551]`) |
| `mv100_mv97_funnel_qwen38` − `mv96_bge_funnel_2m_qwen` | `-0.0091` (`[-0.0847, +0.0567]`) | `-0.1301` (`[-0.2547, -0.0415]`) |
| `mv100_mv97_funnel_2m_qwen` − `mv96_bge_funnel_2m_qwen` | `+0.0779` (`[+0.0113, +0.1167]`) | `+0.0447` (`[-0.0459, +0.0912]`) |
| `two_layer_mv97_qwen4_oof` − `mv96_bge_funnel_2m_qwen` | `+0.0317` (`[-0.0682, +0.0770]`) | `-0.0203` (`[-0.1546, +0.0503]`) |
| `two_layer_mv97_qwen38_oof` − `mv96_bge_funnel_2m_qwen` | `-0.0068` (`[-0.0861, +0.0624]`) | `-0.1179` (`[-0.2650, -0.0189]`) |
| `two_layer_mv97_qwen2m_oof` − `mv96_bge_funnel_2m_qwen` | `+0.0833` (`[+0.0119, +0.1260]`) | `+0.0528` (`[-0.0396, +0.1047]`) |
| `mv100_mv97_funnel_qwen4` − `mv96_bge_funnel_qwen4` | `+0.0854` (`[+0.0120, +0.1155]`) | `+0.0772` (`[+0.0000, +0.1191]`) |
| `mv100_mv97_funnel_qwen38` − `mv96_bge_funnel_qwen38` | `+0.0700` (`[+0.0153, +0.1117]`) | `-0.0122` (`[-0.0974, +0.0447]`) |
| `mv100_mv97_funnel_qwen4` − `mv97_hybrid_trained_bge_oof` | `+0.2575` (`[+0.1784, +0.3273]`) | `+0.2886` (`[+0.1779, +0.3944]`) |
| `mv100_mv97_funnel_qwen38` − `mv97_hybrid_trained_bge_oof` | `+0.2159` (`[+0.1767, +0.2817]`) | `+0.1545` (`[+0.0897, +0.2123]`) |
| `mv100_mv97_funnel_2m_qwen` − `mv97_hybrid_trained_bge_oof` | `+0.3028` (`[+0.2481, +0.3622]`) | `+0.3293` (`[+0.2290, +0.4220]`) |
| `two_layer_mv97_qwen4_oof` − `mv97_hybrid_trained_bge_oof` | `+0.2566` (`[+0.1806, +0.3197]`) | `+0.2642` (`[+0.1538, +0.3655]`) |
| `two_layer_mv97_qwen38_oof` − `mv97_hybrid_trained_bge_oof` | `+0.2181` (`[+0.1781, +0.2870]`) | `+0.1667` (`[+0.0931, +0.2283]`) |
| `two_layer_mv97_qwen2m_oof` − `mv97_hybrid_trained_bge_oof` | `+0.3082` (`[+0.2571, +0.3635]`) | `+0.3374` (`[+0.2402, +0.4286]`) |

### 4. Binary `misplaced == true` Operating Points & Target-Paragraph Recovery

| Arm | `total_flagged` (`tp` / `fp`) | `precision` (95% CI) | `recall` (95% CI) | `unperturbed_ff_per_doc` (95% CI) | `target_paragraph_hit_rate` (detected / all funnel) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mv96_qwen4_35b` | `170` (`105` / `65`) | `0.6176` (`[0.5246, 0.6955]`) | `0.4268` (`[0.3333, 0.5327]`) | `2.7083` (`[1.3750, 4.3333]`) | `83/105 = 0.7905` / `83/160 = 0.5188` |
| `mv96_qwen38_27b` | `186` (`115` / `71`) | `0.6183` (`[0.5312, 0.6937]`) | `0.4675` (`[0.3899, 0.5683]`) | `2.9583` (`[1.5000, 4.7083]`) | `89/115 = 0.7739` / `89/160 = 0.5563` |
| `mv100_qwen4_35b` | `163` (`111` / `52`) | `0.6810` (`[0.6161, 0.7317]`) | `0.4512` (`[0.3611, 0.5209]`) | `2.1667` (`[0.9167, 3.6250]`) | `88/111 = 0.7928` / `88/196 = 0.4490` |
| `mv100_qwen38_27b` | `199` (`124` / `75`) | `0.6231` (`[0.5486, 0.7143]`) | `0.5041` (`[0.4293, 0.5757]`) | `3.1250` (`[1.1250, 5.5417]`) | `98/124 = 0.7903` / `98/196 = 0.5000` |

**Interpretation (Part A):** Replacing the `MV-94`/`MV-96` zero-shot BGE funnel (`1,421` items, `65.04%` recall ceiling) with `MV-97`'s trained-hybrid `r80` funnel (`1,430` items, `79.67%` recall ceiling) substantially lifts overall ranking and `r50` operating quality for the same local verifiers: `mv100_mv97_funnel_2m_qwen` reaches `precision_at_r50 = 0.6851` (up from `0.5351`, cutting `unperturbed_ff_per_doc_at_r50` nearly in half from `4.4167` to `2.3750`) and `pr_auc = 0.5693` (`+0.0779`, `[+0.0113, +0.1167]`), while `two_layer_mv97_qwen2m_oof` reaches `pr_auc = 0.5747` (`+0.0833`, `[+0.0119, +0.1260]`), `recall_at_1ff = 0.4146` (`precision_at_1ff = 0.8095`), and `roc_auc = 0.8865`. Single-model matched-verifier gains on `PR-AUC` are also statistically positive (`+0.0854` for `qwen4_35b`, `+0.0700` for `qwen38_27b`). Because `precision_at_r50` stops just below `0.70` (`0.6851`) with `unperturbed_ff_per_doc_at_r50 = 2.3750 > 1.0`, and the paired `delta_recall_at_1ff` CIs against `mv96_bge_funnel_2m_qwen` cross `0.0`, the strict pre-registered verdict is `no_gain_over_mv96_bge_funnel`.

---

## Part B — D-091 / `G-07.3` Local-Evidence Grounding Prompt

### 1. Sub-task B1: Unperturbed `MV-93` `C5_high_conf` Volume (`n_candidates = 374` Paragraphs / `24` Docs)

| Arm | `unsupported == true` `total` / `flags_per_doc` Mean (95% CI, med, max) | `severity >= 4` `total` / `flags_per_doc` Mean (95% CI, med, max) | `severity == 5` `total` / `flags_per_doc` Mean (95% CI, med, max) |
| --- | ---: | ---: | ---: |
| `mv94_gemma_26b` | `172` / `7.1667` (`[3.1250, 12.1260]`, `2.5`, `47.0`) | `129` / `5.3750` (`[1.8323, 10.0833]`, `1.0`, `46.0`) | `2` / `0.0833` (`[0.0000, 0.2083]`, `0.0`, `1.0`) |
| `mv96_generic_qwen4_35b` | `41` / `1.7083` (`[0.4990, 3.3333]`, `0.0`, `16.0`) | `2` / `0.0833` (`[0.0000, 0.2083]`, `0.0`, `1.0`) | `0` / `0.0000` (`[0.0000, 0.0000]`, `0.0`, `0.0`) |
| `mv96_generic_qwen38_27b` | `40` / `1.6667` (`[0.6250, 2.9583]`, `0.0`, `13.0`) | `32` / `1.3333` (`[0.4167, 2.5833]`, `0.0`, `13.0`) | `1` / `0.0417` (`[0.0000, 0.1250]`, `0.0`, `1.0`) |
| `grounded_qwen4_35b` | `142` / `5.9167` (`[2.6667, 9.9594]`, `1.5`, `37.0`) | `137` / `5.7083` (`[2.5000, 9.8344]`, `1.5`, `36.0`) | `10` / `0.4167` (`[0.1250, 0.7917]`, `0.0`, `3.0`) |
| `grounded_qwen38_27b` | `92` / `3.8333` (`[1.7083, 6.5000]`, `1.0`, `24.0`) | `92` / `3.8333` (`[1.6250, 6.5844]`, `1.0`, `24.0`) | `71` / `2.9583` (`[1.1250, 5.2083]`, `0.5`, `17.0`) |
| `grounded_2m_qwen` | `92` / `3.8333` (`[1.6656, 6.5427]`, `1.0`, `25.0`) | `85` / `3.5417` (`[1.5000, 6.1250]`, `1.0`, `22.0`) | `8` / `0.3333` (`[0.0833, 0.5833]`, `0.0`, `2.0`) |

**Part B1 `reason_code_counts` (`374` paragraphs each, MV-100 local-grounding arms):**
- `grounded_qwen4_35b`: `no_empirical_claim = 141`, `no_local_evidence = 140`, `partial_evidence = 67`, `grounded = 26`.
- `grounded_qwen38_27b`: `no_empirical_claim = 188`, `no_local_evidence = 92`, `grounded = 85`, `partial_evidence = 9`.

### 2. Sub-task B2: Controlled Evidence-Ablation Sensitivity (`n_pairs = 74` Grounded Paragraphs / `148` Items)

| Arm | `intact_flag_rate` (95% CI) | `ablated_flag_rate` (95% CI) | `delta_flag_rate` (95% CI) | `paired_flip_rate` (95% CI) | `reverse_flip_rate` (95% CI) | `ablation_roc_auc` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv94_gemma_26b` | `0.3108` (`[0.2000, 0.4328]`) | `0.4865` (`[0.3636, 0.6250]`) | `+0.1757` (`[+0.0857, +0.2687]`) | `0.1757` (`[0.0899, 0.2714]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.5870` (`[0.5446, 0.6343]`) |
| `mv96_generic_qwen4_35b` | `0.0676` (`[0.0000, 0.2000]`) | `0.1486` (`[0.0395, 0.2800]`) | `+0.0811` (`[-0.0244, +0.2027]`) | `0.1081` (`[0.0149, 0.2298]`) | `0.0270` (`[0.0000, 0.0714]`) | `0.5288` (`[0.4759, 0.5828]`) |
| `mv96_generic_qwen38_27b` | `0.0946` (`[0.0000, 0.2222]`) | `0.1757` (`[0.0758, 0.2923]`) | `+0.0811` (`[-0.0127, +0.1833]`) | `0.1081` (`[0.0357, 0.1974]`) | `0.0270` (`[0.0000, 0.0645]`) | `0.5361` (`[0.4875, 0.5918]`) |
| `grounded_qwen4_35b` | `0.1486` (`[0.0674, 0.2466]`) | `0.4189` (`[0.3012, 0.5518]`) | `+0.2703` (`[+0.1538, +0.4032]`) | `0.2973` (`[0.2000, 0.4146]`) | `0.0270` (`[0.0000, 0.0649]`) | `0.5606` (`[0.4857, 0.6333]`) |
| `grounded_qwen38_27b` | `0.0811` (`[0.0235, 0.1618]`) | `0.2162` (`[0.1250, 0.3194]`) | `+0.1351` (`[+0.0227, +0.2254]`) | `0.1757` (`[0.1014, 0.2464]`) | `0.0405` (`[0.0000, 0.1200]`) | `0.4438` (`[0.3821, 0.4983]`) |
| `grounded_2m_qwen` | `0.1081` (`[0.0375, 0.2000]`) | `0.2568` (`[0.1594, 0.3611]`) | `+0.1486` (`[+0.0351, +0.2500]`) | `0.1892` (`[0.1098, 0.2716]`) | `0.0405` (`[0.0000, 0.1200]`) | `0.5422` (`[0.4763, 0.6030]`) |

**`grounded_2m_qwen` unanimous / union diagnostics:**
- B1 `flags_per_doc` mean: unanimous = `3.3750`, union = `6.3750`.
- B2 unanimous intact / ablated flag rate: `0.0811` / `0.2162`; union intact / ablated flag rate: `0.1486` / `0.4189`.

### 3. Paired Part B Differences vs Generic Baselines

| Comparison | `delta_ablation_roc_auc` (95% CI) | `delta_b2_delta_flag_rate` (95% CI) |
| --- | ---: | ---: |
| `grounded_qwen4_35b` − `mv94_gemma_26b` | `-0.0264` (`[-0.0933, +0.0525]`) | `+0.0946` (`[-0.0143, +0.2223]`) |
| `grounded_qwen4_35b` − `mv96_generic_qwen4_35b` | `+0.0319` (`[-0.0416, +0.1227]`) | `+0.1892` (`[+0.0571, +0.3205]`) |
| `grounded_qwen4_35b` − `mv96_generic_qwen38_27b` | `+0.0246` (`[-0.0587, +0.1168]`) | `+0.1892` (`[+0.0533, +0.3333]`) |
| `grounded_qwen38_27b` − `mv94_gemma_26b` | `-0.1433` (`[-0.2118, -0.0801]`) | `-0.0405` (`[-0.1591, +0.0805]`) |
| `grounded_qwen38_27b` − `mv96_generic_qwen4_35b` | `-0.0850` (`[-0.1526, -0.0165]`) | `+0.0541` (`[-0.0964, +0.1765]`) |
| `grounded_qwen38_27b` − `mv96_generic_qwen38_27b` | `-0.0923` (`[-0.1758, -0.0221]`) | `+0.0541` (`[-0.0898, +0.1772]`) |
| `grounded_2m_qwen` − `mv94_gemma_26b` | `-0.0448` (`[-0.1042, +0.0226]`) | `-0.0270` (`[-0.1452, +0.0959]`) |
| `grounded_2m_qwen` − `mv96_generic_qwen4_35b` | `+0.0134` (`[-0.0533, +0.0933]`) | `+0.0676` (`[-0.0448, +0.1728]`) |
| `grounded_2m_qwen` − `mv96_generic_qwen38_27b` | `+0.0061` (`[-0.0713, +0.0858]`) | `+0.0676` (`[-0.0625, +0.1899]`) |

### 4. Local-Evidence Grounding Telemetry (`has_empirical_claim`, `local_evidence_present`, `evidence_count`)

| Arm & Subset | `n` | `has_empirical_claim_rate` | `local_evidence_present_rate` | `mean_evidence_count` |
| --- | ---: | ---: | ---: | ---: |
| `grounded_qwen4_35b` — B1 unperturbed | `374` | `0.6230` | `0.2754` | `0.5936` |
| `grounded_qwen4_35b` — B2 intact | `74` | `0.7297` | `0.6892` | `2.1351` |
| `grounded_qwen4_35b` — B2 ablated | `74` | `0.6081` | `0.2432` | `0.6216` |
| `grounded_qwen38_27b` — B1 unperturbed | `374` | `0.4973` | `0.3209` | `0.5963` |
| `grounded_qwen38_27b` — B2 intact | `74` | `0.6757` | `0.7703` | `1.9054` |
| `grounded_qwen38_27b` — B2 ablated | `74` | `0.4324` | `0.3243` | `0.6351` |

**Interpretation (Part B):** The strictly paragraph-only local-evidence grounding prompt detects citation/evidence removal strongly in its structured fields (`local_evidence_present_rate` drops from `0.6892` to `0.2432` for `qwen4_35b` and from `0.7703` to `0.3243` for `qwen38_27b`; `mean_evidence_count` drops from `2.1351` to `0.6216` and `1.9054` to `0.6351`) and lifts binary ablation `delta_flag_rate` on `qwen4_35b` from `+0.0811` (generic `MV-96`) to `+0.2703` (`[+0.1538, +0.4032]`, beating both generic Qwen arms by `+0.1892` with `ci_lo > 0.0`). However, when citations/numbers are stripped, both models also reduce `has_empirical_claim_rate` (`0.7297 -> 0.6081` on `qwen4_35b`; `0.6757 -> 0.4324` on `qwen38_27b`), assigning `severity = 0` (`no_empirical_claim`) to many ablated paragraphs; consequently `ablation_roc_auc` on `severity / 5.0` stays at `0.5606` (`qwen4_35b`), `0.4438` (`qwen38_27b`), and `0.5422` (`grounded_2m_qwen`), leaving both pre-registered Part B verdicts null (`ablation_signal_weak_or_null` and `unsupported_unrescued_or_insensitive`).

---

## Execution, Parse/Truncation Diagnostics, Compute Leases & D-089 Unloads (D-069, D-081, D-089)

### 1. Per-Arm Verification Diagnostics

| Field | `qwen4_35b` | `qwen38_27b` |
| --- | ---: | ---: |
| `model` (`$GQ_MODEL`) | `qwen4-35b-a3b-iq4` | `qwen3.8-27b-hq` |
| `max_tokens` | `16,384` (D-074) | `8,192` |
| `lease_id` | `69cc326c0a` | `e4fc22c751` |
| `smoke_ok` | `true` (`3/3` synthetic smoke items) | `true` (`3/3` synthetic smoke items) |
| `total_funnel_items` (`reused` / `fresh`) | `1,430` (`867` / `563`) | `1,430` (`867` / `563`) |
| `part_b_total_items` | `522` | `522` |
| `requests_sent` | `1,088` (`3` smoke + `563` delta Part A + `522` Part B) | `1,088` (`3` smoke + `563` delta Part A + `522` Part B) |
| `items_ok` / `items_failed` | `1,085` / `0` | `1,085` / `0` |
| `items_skipped_resume` | `0` | `0` |
| `http_errors` / `schema_fallbacks` / `parse_repairs` | `0` / `0` / `0` | `0` / `0` / `0` |
| `truncated_max_tokens` (`finish_reason == 'length'`) | `0` (`1,085/1,085` `finish_reason == 'stop'`) | `0` (`1,085/1,085` `finish_reason == 'stop'`) |
| Fresh Part A latency (`total` / `median` / `max`) | `264.6 s` / `0.43 s` / `1.77 s` | `547.1 s` / `0.90 s` / `3.61 s` |
| Part B latency (`total` / `median` / `max`) | `264.8 s` / `0.51 s` / `0.85 s` | `843.9 s` / `1.60 s` / `2.11 s` |
| Wall-clock runtime (`gq run`) | `9m3s` | `25m19s` |
| `cloud_spend_usd` | `$0.00` | `$0.00` |

### 2. Compute Leases & D-089 Unload Outcomes

| Step | Lease ID | Claim | Thread Cap | Outcome |
| --- | --- | --- | ---: | --- |
| Premise `verify-freeze` | `4902278e78` | `cpu:2` | 2 | Exit `0`, `ok = true`, strictly `['freeze.json']` |
| `build-funnel` | `01b7e4f6da` | `cpu:2` | 2 | Exit `0`, `ok = true`, `1,430` candidates (`867` overlap, `563` delta), `recall_target_used = 0.8`, `fallback_triggered = false` |
| `verify --model-arm qwen4_35b` | `69cc326c0a` | `llm=qwen4-35b-a3b-iq4` | 2 | Exit `0`, `9m3s`, `1,085/1,085` items OK, `0` errors/fallbacks/repairs/truncations |
| D-089 unload (`qwen4_35b`) | `b32d5670f7` | `llm=qwen4-35b-a3b-iq4` | — | Exit `0`, `OK`; `gq status` confirmed GPU 1 at `0.0/24 GB` VRAM and `qwen4-35b-a3b-iq4` unloaded |
| `verify --model-arm qwen38_27b` | `e4fc22c751` | `llm=qwen3.8-27b-hq` | 2 | Exit `0`, `25m19s`, `1,085/1,085` items OK, `0` errors/fallbacks/repairs/truncations |
| D-089 unload (`qwen38_27b`) | `b2e17cb5f9` | `llm=qwen3.8-27b-hq` | — | Exit `0`, `left loaded: 2 leases name qwen3.8-27b-hq` (another project's queued lease `535da391a9` also names `llm=c2.qwen3.8-27b-hq`, so D-089 conditional unload correctly preserved it) |
| `evaluate` | `646243144f` | `cpu:2` | 2 | Exit `0`, `15s`, `ok = true`, `parity_check.max_abs_diff = 0.0` (`91` fields), all 3 verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_mv97_funnel_and_local_grounding.py`: `0482f68b01ab085ee16d7706f84a91eddde47da16a38aaca24d0dc88dfdec8f9`
- `experiments/preregistration/d112_mv97_funnel_and_local_grounding.json`: `c10cfd29bad8cb3896300f64f3f32e5752fbd8c5749df5a87584064cb3902776`
- `docs/discovery/d112-mv97-funnel-and-local-grounding-r313.md`: `94d64f17b1dc8bdbb3a5c3d4f6310c913fcaac66b12babc2faae1035dc072a80`
- `/work/embed-write/output/moves/mv100-r313/freeze.json`: `1ba8d7693a3181cdcfa943e8ead3724fa2fe77f246201ac0973234b1e887fc25`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv100-r313/`, gitignored)

- `funnel_manifest.json`: `341cff94052babf9da5654e1e7c69df28aa14080d19f64c5909ed1a4943bce78`
- `part_a_qwen4_35b.jsonl`: `b7677cb23cbf045d9d1c7a2c8eb79fa736444c79026a5d0929a7f643ccd568b4`
- `part_b_qwen4_35b.jsonl`: `d022ee9bdaa183ada2adbac7b03a5165ee53a5a1660d1eec99d95823a7d287cd`
- `verify_summary_qwen4_35b.json`: `d336a4e4c0b5bc1fab2d410c179444d23117da8f55b8617a084cab563875f41b`
- `part_a_qwen38_27b.jsonl`: `6cd747a649454adf0bbc3ea1ad2f5c978ab4c9a9755cc4eb4ee8b06e137c9b16`
- `part_b_qwen38_27b.jsonl`: `a3e72c06559df6bf3a9739357e7c26f9424928927358ed8bdd3a12822a279c00`
- `verify_summary_qwen38_27b.json`: `96f5fe4dc50ba5adb29953cf3945fe311d870cbb9b3a1e9b19270e6345bbc991`
- `results.json`: `57aea1ef1d78e0b492711690a72c7bf76f3c6360db55617d3f5949b8d8ec1fb7`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv97_funnel_and_local_grounding.py` remains CLI-only and unwired in product code until `G-05` / `G-07` pass.
- **No frozen files modified:** Zero edits to `experiments/d112_mv97_funnel_and_local_grounding.py`, `experiments/preregistration/d112_mv97_funnel_and_local_grounding.json`, `tests/test_d112_mv97_funnel_and_local_grounding.py`, `docs/discovery/d112-mv97-funnel-and-local-grounding-r313.md`, `docs/todo*.md`, `docs/decisions.md`, or any prior `experiments/*.py` or prior `output/moves/` directories.
- **Provisional / LLM-built (D-110, D-115):** Strictly LLM-built / provisional discovery; NOT a `G-05` or `G-07` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
