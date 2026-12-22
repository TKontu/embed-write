# MV-149 step 2: Stage-1 two-layer (`MV-148` top-4 fast-propose + graded `0–10` local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag results on Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD cloud spend (`cloud_spend_usd = 0.0`), zero retraining, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with mandatory D-089 unloads. Both local slow-layer verifiers, the frozen `MV-148` fast-layer `fast_local_coherence_logistic` transfer fit, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes **no flag, gate, or default**. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-149` (`docs/todo-09-corpus.md`), `D-183` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`; lane `R313/A690`, pinned base `5692f636c3f9db72e83a525696a31320ceb8e985`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv149-graded-two-layer-verify-r313.md` (`PR #1766`, merge `28e49072`), frozen module `experiments/d183_mv149_graded_two_layer_verify.py` (SHA-256 `48afd32dcf41b98af85f6c3d4aa454510d71da2e3b219a3c961f184282a8e9ac`; zero code, test, preregistration, or freeze mutations).
- **Frozen verdicts (`evaluate_verdicts` on unrounded figures in `results.json`):**
  - **`verifier_validity_verdict`:** **`both_verifiers_valid`**
  - **`two_layer_graded_operational_verdict`:** **`graded_two_layer_insufficient_for_g05`**
- **Consequence under `D-183`:** Both local verifiers (`qwen` `c0.qwen3.8-27b-hq` and `gemma` `c2.gemma-26b`) cleared all `5 / 5` frozen per-verifier validity bars (`failed_bars = []`), making all `6` primary arms valid. However, no valid primary arm cleared the `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0`), and no valid primary arm cleared the `MV-147` improvement bar (`P_op >= 0.70`, `FF_clean_per_doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-147` `qwen_top2` CI lo `> 0.0`). Specifically, the highest-recall precision-compliant primary arm is `qwen_top4_argmax_fixed_ge6` (`R_exact = 0.2762` `[0.2043, 0.3543]`, `P_op = 0.8065` `[0.6956, 0.9104]`, `FF_clean_per_doc = 0.0750` `[0.0000, 0.1500]`, `Δ_R_exact = 0.0442` `[-0.0166, 0.1029]`), while `gemma_top4_argmax_fixed_ge6` reached `R_exact = 0.3591` (`Δ_R_exact = 0.1271` `[0.0337, 0.2151]`) only with `P_op = 0.3963` and `FF_clean_per_doc = 1.2750`, and `mean_top4_argmax_tau_oof` reached `R_exact = 0.2597` (`P_op = 0.7966`, `FF_clean_per_doc = 0.1000`). Therefore the operational verdict is strictly **`graded_two_layer_insufficient_for_g05`**. No flag, gate, or default changes.
- **Cloud spend:** `$0.00` USD (`cloud_spend_usd = 0.0`).
- **Population & isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Public OOD-01 (`arxiv` + `gutenberg`): `40` documents (all `40` hold `>= 1` eligible section), `181` `MV-142`–`MV-148` Part B teacher-agreed eligible multi-paragraph sections (`506` Part B eligible paragraphs, `1,657` Part B eligible sentences).
  - Main benchmark: `181` perturbed + `181` clean sections, deterministic top-4 fast candidates per section (`724` perturbed + `724` clean = `1,448` blind main candidate items; `0` sections with `< 4` candidates; `slot_buckets`: `start = 28`, `middle = 128`, `end = 25`), plus `30` repeat items (`15` perturbed + `15` clean) and `16` code-authored synthetic controls (`1,494` total calls per verifier).
  - Isolation: `test_half_docs_checked = 29` (`test_half_overlap = 0`), `discovery_docs_checked = 24` (`discovery_overlap = 0`), `mv40_discovery_docs_checked = 33` (`mv40_discovery_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 documents (`draws_undefined = 0` on every metric); deterministic seeds `shuffle = 149002`, `repeat = 149003`, `fold = 149004`, `boot_qwen_fixed = 149100`, `boot_gemma_fixed = 149101`, `boot_mean_fixed = 149102`, `boot_qwen_oof = 149103`, `boot_gemma_oof = 149104`, `boot_mean_oof = 149105`, `boot_desc = 149106`.
- **Pinned `MV-147` paired baseline:** `qwen_top2` `TP = 42 / 181` (`R_exact = 0.2320`, unrounded `0.23204419889502761`), reconstructed per-doc from pinned `output/moves/mv147-r313/qwen_reads.jsonl` + `mv147-r313/freeze.json` and verified against `mv147-r313/results.json`.

## 1. Per-verifier validity checks (`D-183` frozen bars)

All `5` bars are evaluated unrounded via exact `Fraction` in `experiments/d183_mv149_graded_two_layer_verify.py`. Both local verifiers cleared all `5 / 5` bars (`failed_bars = []`).

| Verifier (`model`) | Validity bar | Frozen threshold | Observed count | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `qwen` (`c0.qwen3.8-27b-hq`) | `main_parse_rate / 1448` | `>= 0.98` (`>= 1,420/1,448`) | `1443 / 1448` | `0.9965` | `0.9965469613259669` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_accuracy / 16` | `>= 0.85` (`>= 14/16`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_answered_twice / 30` | `>= 0.90` (`>= 27/30`) | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_agreement` (binary `>= 6`) | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_agreement` (`\|Δ_score\| <= 2`) | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `zero_unmapped_ids` | `0` unmapped (`100%`) | `0` unmapped | `1.0000` | `true` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | **Overall verifier validity** | All `5` bars pass | `5 / 5` | — | `valid: true` | **Valid** |
| `gemma` (`c2.gemma-26b`) | `main_parse_rate / 1448` | `>= 0.98` (`>= 1,420/1,448`) | `1427 / 1448` | `0.9855` | `0.9854972375690608` | Pass |
| `gemma` (`c2.gemma-26b`) | `synthetic_accuracy / 16` | `>= 0.85` (`>= 14/16`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_answered_twice / 30` | `>= 0.90` (`>= 27/30`) | `30 / 30` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_agreement` (binary `>= 6`) | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_agreement` (`\|Δ_score\| <= 2`) | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `zero_unmapped_ids` | `0` unmapped (`100%`) | `0` unmapped | `1.0000` | `true` | Pass |
| `gemma` (`c2.gemma-26b`) | **Overall verifier validity** | All `5` bars pass | `5 / 5` | — | `valid: true` | **Valid** |

- **Verdict (`verifier_validity_verdict`):** **`both_verifiers_valid`** (all `6` primary arms are valid and eligible for `D-183` operational evaluation).

## 2. Primary operational arms (`40` Public OOD-01 docs, `181` perturbed + `181` clean sections)

All `6` primary arms are valid under `D-183`. Every metric below is read verbatim from `/work/embed-write/output/moves/mv149-r313/results.json` with `95%` whole-document cluster bootstrap CIs (`2,000` draws over `40` docs; `draws_undefined = 0` on all operational metrics and `valid_draws = 2,000` on all `PR-AUC` / `ROC-AUC` cells).

### Counts, threshold, and bar outcomes

| Primary arm | `tau` (or OOF fold `tau`s) | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) | `MV-147` improvement bar (`P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, `Δ_R_exact` CI lo `> 0.0`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `qwen_top4_argmax_fixed_ge6` | `6.0` | `50` | `3` | `9` | `62` | Fails (`R_exact < 0.50`) | Fails (`R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |
| `gemma_top4_argmax_fixed_ge6` | `6.0` | `65` | `51` | `48` | `164` | Fails (`P_op < 0.70`, `R_exact < 0.50`, `FF_clean_per_doc > 1.0`) | Fails (`P_op < 0.70`, `FF_clean_per_doc > 1.0`) |
| `mean_top4_argmax_fixed_ge6` | `6.0` | `43` | `3` | `7` | `53` | Fails (`R_exact < 0.50`) | Fails (`R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |
| `qwen_top4_argmax_tau_oof` | `[1.0, 1.0, 1.0, 1.0, 7.0]` | `50` | `6` | `10` | `66` | Fails (`R_exact < 0.50`) | Fails (`R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |
| `gemma_top4_argmax_tau_oof` | `[9.0, 9.0, 9.0, 9.0, 9.0]` | `15` | `13` | `11` | `39` | Fails (`P_op < 0.70`, `R_exact < 0.50`) | Fails (`P_op < 0.70`, `R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |
| `mean_top4_argmax_tau_oof` | `[5.0, 5.0, 5.5, 5.0, 5.0]` | `47` | `4` | `8` | `59` | Fails (`R_exact < 0.50`) | Fails (`R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |

### Operational metrics, threshold-free AUCs, and paired `Δ_R_exact` vs audited `MV-147` `qwen_top2` (`2,000` draws)

| Primary arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `qwen_top4_argmax_fixed_ge6` | `R_exact` | `0.2762` | `[0.2043, 0.3543]` | `0.27624309392265195` | `0.2042982604289816` | `0.3542910052910052` |
| `qwen_top4_argmax_fixed_ge6` | `P_op` | `0.8065` | `[0.6956, 0.9104]` | `0.8064516129032258` | `0.6956337509211495` | `0.9104477611940298` |
| `qwen_top4_argmax_fixed_ge6` | `FF_clean_per_doc` | `0.0750` | `[0.0000, 0.1500]` | `0.075` | `0.0` | `0.15` |
| `qwen_top4_argmax_fixed_ge6` | `FF_total_per_doc` | `0.3000` | `[0.1250, 0.5000]` | `0.3` | `0.125` | `0.5` |
| `qwen_top4_argmax_fixed_ge6` | `PR-AUC` | `0.6149` | `[0.5079, 0.7195]` | `0.6149107223287977` | `0.5079381204202897` | `0.7194535898077141` |
| `qwen_top4_argmax_fixed_ge6` | `ROC-AUC` | `0.7891` | `[0.7336, 0.8420]` | `0.7890679442508711` | `0.7335592728239724` | `0.8419641142185665` |
| `qwen_top4_argmax_fixed_ge6` | `Δ_R_exact vs MV-147 qwen_top2` | `0.0442` | `[-0.0166, 0.1029]` | `0.04419889502762431` | `-0.01658156930908188` | `0.10286723602484467` |
| `gemma_top4_argmax_fixed_ge6` | `R_exact` | `0.3591` | `[0.2768, 0.4368]` | `0.35911602209944754` | `0.2768162959039548` | `0.4367831215970962` |
| `gemma_top4_argmax_fixed_ge6` | `P_op` | `0.3963` | `[0.3143, 0.4800]` | `0.39634146341463417` | `0.3142857142857143` | `0.48` |
| `gemma_top4_argmax_fixed_ge6` | `FF_clean_per_doc` | `1.2750` | `[1.0000, 1.5500]` | `1.275` | `1.0` | `1.55` |
| `gemma_top4_argmax_fixed_ge6` | `FF_total_per_doc` | `2.4750` | `[2.0000, 2.9500]` | `2.475` | `2.0` | `2.95` |
| `gemma_top4_argmax_fixed_ge6` | `PR-AUC` | `0.3824` | `[0.3092, 0.4682]` | `0.38242562005939945` | `0.30924923468050347` | `0.4681641590105863` |
| `gemma_top4_argmax_fixed_ge6` | `ROC-AUC` | `0.7119` | `[0.6558, 0.7655]` | `0.7118559379621857` | `0.6557796673968737` | `0.7655021594253998` |
| `gemma_top4_argmax_fixed_ge6` | `Δ_R_exact vs MV-147 qwen_top2` | `0.1271` | `[0.0337, 0.2151]` | `0.1270718232044199` | `0.03370315736614148` | `0.2150553263315829` |
| `mean_top4_argmax_fixed_ge6` | `R_exact` | `0.2376` | `[0.1685, 0.3098]` | `0.23756906077348067` | `0.16845792111429314` | `0.30978260869565216` |
| `mean_top4_argmax_fixed_ge6` | `P_op` | `0.8113` | `[0.6964, 0.9184]` | `0.8113207547169812` | `0.6964285714285714` | `0.9183673469387755` |
| `mean_top4_argmax_fixed_ge6` | `FF_clean_per_doc` | `0.0750` | `[0.0000, 0.1750]` | `0.075` | `0.0` | `0.175` |
| `mean_top4_argmax_fixed_ge6` | `FF_total_per_doc` | `0.2500` | `[0.1000, 0.4250]` | `0.25` | `0.1` | `0.425` |
| `mean_top4_argmax_fixed_ge6` | `PR-AUC` | `0.6371` | `[0.5356, 0.7425]` | `0.637097331832202` | `0.5355519553880534` | `0.742510888440121` |
| `mean_top4_argmax_fixed_ge6` | `ROC-AUC` | `0.8099` | `[0.7555, 0.8619]` | `0.8099154135338346` | `0.7554857505132231` | `0.8618673371611465` |
| `mean_top4_argmax_fixed_ge6` | `Δ_R_exact vs MV-147 qwen_top2` | `0.0055` | `[-0.0702, 0.0729]` | `0.0055248618784530384` | `-0.07017543859649122` | `0.0729195926966292` |
| `qwen_top4_argmax_tau_oof` | `R_exact` | `0.2762` | `[0.2022, 0.3539]` | `0.27624309392265195` | `0.20224719101123595` | `0.3539325842696629` |
| `qwen_top4_argmax_tau_oof` | `P_op` | `0.7576` | `[0.6545, 0.8625]` | `0.7575757575757576` | `0.654527972027972` | `0.8625061274509804` |
| `qwen_top4_argmax_tau_oof` | `FF_clean_per_doc` | `0.1500` | `[0.0500, 0.2750]` | `0.15` | `0.05` | `0.275` |
| `qwen_top4_argmax_tau_oof` | `FF_total_per_doc` | `0.4000` | `[0.2000, 0.6250]` | `0.4` | `0.2` | `0.625` |
| `qwen_top4_argmax_tau_oof` | `PR-AUC` | `0.6149` | `[0.5091, 0.7150]` | `0.6149107223287977` | `0.5091325932994077` | `0.7150437896558727` |
| `qwen_top4_argmax_tau_oof` | `ROC-AUC` | `0.7891` | `[0.7348, 0.8405]` | `0.7890679442508711` | `0.7347689617492196` | `0.8405337513703125` |
| `qwen_top4_argmax_tau_oof` | `Δ_R_exact vs MV-147 qwen_top2` | `0.0442` | `[-0.0165, 0.1010]` | `0.04419889502762431` | `-0.016490422984836394` | `0.10101144422952933` |
| `gemma_top4_argmax_tau_oof` | `R_exact` | `0.0829` | `[0.0437, 0.1290]` | `0.08287292817679558` | `0.04371584699453552` | `0.12903678869155488` |
| `gemma_top4_argmax_tau_oof` | `P_op` | `0.3846` | `[0.2249, 0.5526]` | `0.38461538461538464` | `0.22493055555555558` | `0.5526315789473685` |
| `gemma_top4_argmax_tau_oof` | `FF_clean_per_doc` | `0.3250` | `[0.2000, 0.4750]` | `0.325` | `0.2` | `0.475` |
| `gemma_top4_argmax_tau_oof` | `FF_total_per_doc` | `0.6000` | `[0.3750, 0.8500]` | `0.6` | `0.375` | `0.85` |
| `gemma_top4_argmax_tau_oof` | `PR-AUC` | `0.3824` | `[0.3082, 0.4706]` | `0.38242562005939945` | `0.308171564104849` | `0.4706112983660615` |
| `gemma_top4_argmax_tau_oof` | `ROC-AUC` | `0.7119` | `[0.6546, 0.7666]` | `0.7118559379621857` | `0.6546006180985994` | `0.7666402523133512` |
| `gemma_top4_argmax_tau_oof` | `Δ_R_exact vs MV-147 qwen_top2` | `-0.1492` | `[-0.2158, -0.0860]` | `-0.14917127071823205` | `-0.21579246411483255` | `-0.08600164956011741` |
| `mean_top4_argmax_tau_oof` | `R_exact` | `0.2597` | `[0.1885, 0.3298]` | `0.2596685082872928` | `0.18847551586079458` | `0.32977300334041887` |
| `mean_top4_argmax_tau_oof` | `P_op` | `0.7966` | `[0.6825, 0.9014]` | `0.7966101694915254` | `0.6825396825396826` | `0.9014084507042254` |
| `mean_top4_argmax_tau_oof` | `FF_clean_per_doc` | `0.1000` | `[0.0250, 0.2000]` | `0.1` | `0.025` | `0.2` |
| `mean_top4_argmax_tau_oof` | `FF_total_per_doc` | `0.3000` | `[0.1500, 0.4750]` | `0.3` | `0.15` | `0.475` |
| `mean_top4_argmax_tau_oof` | `PR-AUC` | `0.6371` | `[0.5282, 0.7428]` | `0.637097331832202` | `0.5281682672462097` | `0.7427956814384324` |
| `mean_top4_argmax_tau_oof` | `ROC-AUC` | `0.8099` | `[0.7557, 0.8607]` | `0.8099154135338346` | `0.755713787064981` | `0.8606990652021781` |
| `mean_top4_argmax_tau_oof` | `Δ_R_exact vs MV-147 qwen_top2` | `0.0276` | `[-0.0391, 0.0909]` | `0.027624309392265192` | `-0.03910614525139665` | `0.09093228200371045` |

- **Verdict (`two_layer_graded_operational_verdict`):** **`graded_two_layer_insufficient_for_g05`**. Expanding to `MV-148` top-4 raised `qwen` `R_exact` modestly from `0.2320` (`42 / 181` in `MV-147`) to `0.2762` (`50 / 181`, `Δ_R_exact = +0.0442 [-0.0166, 0.1029]`, CI crosses `0`) while preserving `P_op = 0.8065` and `FF_clean_per_doc = 0.0750`. `gemma` at `fixed_ge6` reached `R_exact = 0.3591` (`Δ_R_exact = +0.1271 [0.0337, 0.2151]`) only by violating both precision (`P_op = 0.3963`) and clean-section false flags (`FF_clean_per_doc = 1.2750`); under OOF threshold calibration (`tau_oof = 9.0` on all `5` folds), `gemma` fell to `R_exact = 0.0829` (`P_op = 0.3846`, `FF_clean_per_doc = 0.3250`). Averaging both graded scores (`mean_top4_argmax_tau_oof`, fold `tau` in `(5.0, 5.5)`) achieved the highest threshold-free ranking (`PR-AUC = 0.6371 [0.5282, 0.7428]`, `ROC-AUC = 0.8099 [0.7557, 0.8607]`) but `R_exact = 0.2597` (`P_op = 0.7966`, `FF_clean_per_doc = 0.1000`, `Δ_R_exact = +0.0276 [-0.0391, 0.0909]`).

## 3. Descriptive diagnostics (explicitly descriptive — deciding nothing)

All tables in this section are strictly **descriptive** under `D-183` and decide no verdict, flag, gate, or default.

### 3.1 `fast_proposer_ceiling` (frozen `MV-148` `fast_local_coherence_logistic`, `top1`–`top4`)

| Budget | `hits` / `n_perturbed_sections` | `recall_ceiling` (4 dec) | `recall_ceiling` (unrounded) |
| --- | ---: | ---: | ---: |
| `top1` | `68 / 181` | `0.3757` | `0.3756906077348066` |
| `top2` | `97 / 181` | `0.5359` | `0.5359116022099447` |
| `top3` | `125 / 181` | `0.6906` | `0.6906077348066298` |
| `top4` | `147 / 181` | `0.8122` | `0.8121546961325967` |

Expanding the frozen `MV-148` proposer budget to `top4` raises the proposer recall ceiling to `81.22%` (`147 / 181`), demonstrating that the remaining recall bottleneck in `MV-149` lies primarily in the slow verifier's conditional recall and score separation rather than in top-4 proposal coverage.

### 3.2 Fixed cutoffs (`>= 5`, `>= 7`, `>= 8`) and `top2` / `top3` subsets of the same `top4` reads

| Descriptive arm | `tau` | `TP` | `FP_clean` | `FP_wrong_sent` | `R_exact` (4 dec, 95% CI) | `P_op` (4 dec, 95% CI) | `FF_clean_per_doc` (4 dec, 95% CI) | `FF_total_per_doc` (4 dec, 95% CI) | `Δ_R_exact` vs `MV-147` (4 dec, 95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `qwen_top4_argmax_fixed_ge5` | `5.0` | `50` | `3` | `9` | `0.2762` `[0.2043, 0.3505]` | `0.8065` `[0.6949, 0.9077]` | `0.0750` `[0.0000, 0.1750]` | `0.3000` `[0.1250, 0.5000]` | `0.0442` `[-0.0173, 0.0985]` |
| `gemma_top4_argmax_fixed_ge5` | `5.0` | `65` | `52` | `48` | `0.3591` `[0.2809, 0.4402]` | `0.3939` `[0.3162, 0.4746]` | `1.3000` `[1.0250, 1.5750]` | `2.5000` `[2.0494, 2.9500]` | `0.1271` `[0.0372, 0.2111]` |
| `mean_top4_argmax_fixed_ge5` | `5.0` | `49` | `4` | `8` | `0.2707` `[0.2000, 0.3439]` | `0.8033` `[0.6923, 0.9057]` | `0.1000` `[0.0250, 0.2000]` | `0.3000` `[0.1250, 0.4750]` | `0.0387` `[-0.0294, 0.0963]` |
| `qwen_top4_argmax_fixed_ge7` | `7.0` | `50` | `3` | `9` | `0.2762` `[0.2043, 0.3505]` | `0.8065` `[0.6949, 0.9077]` | `0.0750` `[0.0000, 0.1750]` | `0.3000` `[0.1250, 0.5000]` | `0.0442` `[-0.0173, 0.0985]` |
| `gemma_top4_argmax_fixed_ge7` | `7.0` | `62` | `49` | `45` | `0.3425` `[0.2660, 0.4201]` | `0.3974` `[0.3154, 0.4810]` | `1.2250` `[0.9500, 1.5000]` | `2.3500` `[1.8750, 2.8000]` | `0.1105` `[0.0212, 0.1910]` |
| `mean_top4_argmax_fixed_ge7` | `7.0` | `42` | `3` | `7` | `0.2320` `[0.1609, 0.3039]` | `0.8077` `[0.6851, 0.9211]` | `0.0750` `[0.0000, 0.1750]` | `0.2500` `[0.1000, 0.4250]` | `0.0000` `[-0.0778, 0.0670]` |
| `qwen_top4_argmax_fixed_ge8` | `8.0` | `45` | `3` | `8` | `0.2486` `[0.1790, 0.3189]` | `0.8036` `[0.6812, 0.9091]` | `0.0750` `[0.0000, 0.1750]` | `0.2750` `[0.1000, 0.4750]` | `0.0166` `[-0.0442, 0.0688]` |
| `gemma_top4_argmax_fixed_ge8` | `8.0` | `57` | `41` | `42` | `0.3149` `[0.2485, 0.3830]` | `0.4071` `[0.3200, 0.5000]` | `1.0250` `[0.7750, 1.3000]` | `2.0750` `[1.6000, 2.5500]` | `0.0829` `[0.0000, 0.1564]` |
| `mean_top4_argmax_fixed_ge8` | `8.0` | `36` | `1` | `3` | `0.1989` `[0.1361, 0.2611]` | `0.9000` `[0.7692, 1.0000]` | `0.0250` `[0.0000, 0.0750]` | `0.1000` `[0.0000, 0.2250]` | `-0.0331` `[-0.1000, 0.0263]` |
| `qwen_top2_argmax_fixed_ge6` | `6.0` | `43` | `2` | `6` | `0.2376` `[0.1710, 0.3051]` | `0.8431` `[0.7179, 0.9434]` | `0.0500` `[0.0000, 0.1250]` | `0.2000` `[0.0750, 0.3750]` | `0.0055` `[-0.0398, 0.0447]` |
| `gemma_top2_argmax_fixed_ge6` | `6.0` | `49` | `31` | `29` | `0.2707` `[0.1943, 0.3552]` | `0.4495` `[0.3518, 0.5455]` | `0.7750` `[0.5250, 1.0250]` | `1.5000` `[1.1000, 1.9000]` | `0.0387` `[-0.0318, 0.1023]` |
| `mean_top2_argmax_fixed_ge6` | `6.0` | `37` | `2` | `3` | `0.2044` `[0.1437, 0.2707]` | `0.8810` `[0.7550, 0.9750]` | `0.0500` `[0.0000, 0.1250]` | `0.1250` `[0.0250, 0.2750]` | `-0.0276` `[-0.0833, 0.0211]` |
| `qwen_top3_argmax_fixed_ge6` | `6.0` | `49` | `2` | `7` | `0.2707` `[0.1977, 0.3443]` | `0.8448` `[0.7258, 0.9388]` | `0.0500` `[0.0000, 0.1250]` | `0.2250` `[0.0750, 0.4000]` | `0.0387` `[-0.0118, 0.0838]` |
| `gemma_top3_argmax_fixed_ge6` | `6.0` | `60` | `39` | `37` | `0.3315` `[0.2556, 0.4068]` | `0.4412` `[0.3484, 0.5379]` | `0.9750` `[0.7000, 1.2500]` | `1.9000` `[1.4750, 2.3250]` | `0.0994` `[0.0286, 0.1640]` |
| `mean_top3_argmax_fixed_ge6` | `6.0` | `43` | `2` | `4` | `0.2376` `[0.1705, 0.3056]` | `0.8776` `[0.7636, 0.9630]` | `0.0500` `[0.0000, 0.1250]` | `0.1500` `[0.0500, 0.3000]` | `0.0055` `[-0.0576, 0.0592]` |

### 3.3 Multi-flagging without section-`argmax` (`tau = 6.0`)

| Descriptive arm | `tau` | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `R_exact` (4 dec, 95% CI) | `P_op` (4 dec, 95% CI) | `FF_clean_per_doc` (4 dec, 95% CI) | `FF_total_per_doc` (4 dec, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `qwen_top4_multiflag_ge6` | `6.0` | `53` | `3` | `12` | `68` | `0.2928` `[0.2184, 0.3690]` | `0.7794` `[0.6866, 0.8767]` | `0.0750` `[0.0000, 0.1750]` | `0.3750` `[0.2000, 0.5750]` |
| `gemma_top4_multiflag_ge6` | `6.0` | `78` | `69` | `85` | `232` | `0.4309` `[0.3519, 0.5172]` | `0.3362` `[0.2793, 0.4000]` | `1.7250` `[1.3000, 2.1750]` | `3.8500` `[3.1000, 4.6250]` |

### 3.4 Graded score histograms (`0..10`) and candidate-level AUCs

| Verifier | Candidate population | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` | `10` | Total parsed | Candidate `PR-AUC` | Candidate `ROC-AUC` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen` | True intruders (perturbed) | `90` | `1` | `0` | `0` | `0` | `0` | `0` | `5` | `9` | `34` | `5` | `144` | `0.3635` | `0.6803` |
| `qwen` | Perturbed negatives | `561` | `3` | `0` | `0` | `0` | `0` | `0` | `1` | `4` | `5` | `2` | `576` | — | — |
| `qwen` | Clean negatives | `716` | `4` | `0` | `0` | `0` | `0` | `0` | `0` | `2` | `1` | `0` | `723` | — | — |
| `gemma` | True intruders (perturbed) | `7` | `0` | `31` | `28` | `2` | `0` | `5` | `8` | `49` | `16` | `0` | `146` | `0.2799` | `0.8089` |
| `gemma` | Perturbed negatives | `182` | `6` | `241` | `50` | `1` | `1` | `6` | `9` | `54` | `16` | `0` | `566` | — | — |
| `gemma` | Clean negatives | `281` | `8` | `309` | `47` | `0` | `1` | `3` | `8` | `45` | `12` | `1` | `715` | — | — |

Unrounded candidate-level AUCs: `qwen` `candidate_pr_auc = 0.36347785128449384`, `candidate_roc_auc = 0.6802561799674963`; `gemma` `candidate_pr_auc = 0.27990244351153665`, `candidate_roc_auc = 0.8089115951792799`. Notably, `qwen` remained sharply bimodal (`0`–`1` vs `7`–`10`, with `0` scores in `2`–`6` across all `1,443` parsed main candidates), whereas `gemma` used the intermediate `2`–`3` and `6`–`9` bins more broadly (`candidate_roc_auc = 0.8089`) but assigned `score >= 8` to `58` clean negatives and `70` perturbed negatives.

### 3.5 Target-paragraph exact home accuracy (`R_exact_and_home` and `target_home_accuracy_given_tp`)

| Primary arm | `TP` | `tp_exact_and_home` | `target_home_accuracy_given_tp` (4 dec / unrounded) | `R_exact_and_home` (4 dec, 95% CI) | `R_exact_and_home` (unrounded) |
| --- | ---: | ---: | --- | --- | ---: |
| `qwen_top4_argmax_fixed_ge6` | `50` | `43` | `0.8600` (`0.86`) | `0.2376` `[0.1732, 0.3068]` | `0.23756906077348067` |
| `gemma_top4_argmax_fixed_ge6` | `65` | `47` | `0.7231` (`0.7230769230769231`) | `0.2597` `[0.1899, 0.3314]` | `0.2596685082872928` |
| `mean_top4_argmax_fixed_ge6` | `43` | `36` | `0.8372` (`0.8372093023255814`) | `0.1989` `[0.1366, 0.2623]` | `0.19889502762430938` |
| `qwen_top4_argmax_tau_oof` | `50` | `43` | `0.8600` (`0.86`) | `0.2376` `[0.1714, 0.3043]` | `0.23756906077348067` |
| `gemma_top4_argmax_tau_oof` | `15` | `10` | `0.6667` (`0.6666666666666666`) | `0.0552` `[0.0217, 0.0972]` | `0.055248618784530384` |
| `mean_top4_argmax_tau_oof` | `47` | `40` | `0.8511` (`0.851063829787234`) | `0.2210` `[0.1579, 0.2857]` | `0.22099447513812154` |

### 3.6 Insertion-slot bucket breakdown (`start` = `28`, `middle` = `128`, `end` = `25`)

| Primary arm | `slot_bucket` | `n` | `tp` | `tp_exact_and_home` | `fp_wrong_sent` | `r_exact` (4 dec) | `r_exact` (unrounded) | `r_exact_and_home` (4 dec) | `r_exact_and_home` (unrounded) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_top4_argmax_fixed_ge6` | `start` | `28` | `3` | `1` | `2` | `0.1071` | `0.10714285714285714` | `0.0357` | `0.03571428571428571` |
| `qwen_top4_argmax_fixed_ge6` | `middle` | `128` | `41` | `37` | `5` | `0.3203` | `0.3203125` | `0.2891` | `0.2890625` |
| `qwen_top4_argmax_fixed_ge6` | `end` | `25` | `6` | `5` | `2` | `0.2400` | `0.24` | `0.2000` | `0.2` |
| `gemma_top4_argmax_fixed_ge6` | `start` | `28` | `12` | `5` | `10` | `0.4286` | `0.42857142857142855` | `0.1786` | `0.17857142857142858` |
| `gemma_top4_argmax_fixed_ge6` | `middle` | `128` | `48` | `39` | `31` | `0.3750` | `0.375` | `0.3047` | `0.3046875` |
| `gemma_top4_argmax_fixed_ge6` | `end` | `25` | `5` | `3` | `7` | `0.2000` | `0.2` | `0.1200` | `0.12` |
| `mean_top4_argmax_fixed_ge6` | `start` | `28` | `3` | `1` | `2` | `0.1071` | `0.10714285714285714` | `0.0357` | `0.03571428571428571` |
| `mean_top4_argmax_fixed_ge6` | `middle` | `128` | `35` | `31` | `4` | `0.2734` | `0.2734375` | `0.2422` | `0.2421875` |
| `mean_top4_argmax_fixed_ge6` | `end` | `25` | `5` | `4` | `1` | `0.2000` | `0.2` | `0.1600` | `0.16` |
| `qwen_top4_argmax_tau_oof` | `start` | `28` | `3` | `1` | `2` | `0.1071` | `0.10714285714285714` | `0.0357` | `0.03571428571428571` |
| `qwen_top4_argmax_tau_oof` | `middle` | `128` | `41` | `37` | `6` | `0.3203` | `0.3203125` | `0.2891` | `0.2890625` |
| `qwen_top4_argmax_tau_oof` | `end` | `25` | `6` | `5` | `2` | `0.2400` | `0.24` | `0.2000` | `0.2` |
| `gemma_top4_argmax_tau_oof` | `start` | `28` | `3` | `0` | `2` | `0.1071` | `0.10714285714285714` | `0.0000` | `0.0` |
| `gemma_top4_argmax_tau_oof` | `middle` | `128` | `10` | `8` | `6` | `0.0781` | `0.078125` | `0.0625` | `0.0625` |
| `gemma_top4_argmax_tau_oof` | `end` | `25` | `2` | `2` | `3` | `0.0800` | `0.08` | `0.0800` | `0.08` |
| `mean_top4_argmax_tau_oof` | `start` | `28` | `3` | `1` | `2` | `0.1071` | `0.10714285714285714` | `0.0357` | `0.03571428571428571` |
| `mean_top4_argmax_tau_oof` | `middle` | `128` | `38` | `34` | `5` | `0.2969` | `0.296875` | `0.2656` | `0.265625` |
| `mean_top4_argmax_tau_oof` | `end` | `25` | `6` | `5` | `1` | `0.2400` | `0.24` | `0.2000` | `0.2` |

## 4. Artifact provenance, leases, wall-clock runtimes, and D-089 unloads

### Private Step 2 artifacts (`/work/embed-write/output/moves/mv149-r313/`, gitignored)

| File | SHA-256 |
| --- | --- |
| `freeze.json` | `57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7` |
| `qwen_reads.jsonl` | `2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b` |
| `gemma_reads.jsonl` | `b7c3e83aa2fdc127d566d0409e96337c9e98f59cb362511dbe65354fb2f8adc5` |
| `results.json` | `6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc` |

### `gq` leases, thread caps (`D-081`), runtimes, and D-089 unload outcomes

| Stage | Claim / estimate | Lease ID | Thread caps / env | Wall-clock / outcome |
| --- | --- | --- | --- | --- |
| Pre-run `verify-freeze` | `cpu:2`, `-e 5m` | `c553c5961a` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json"]` |
| Parallel `read-qwen` (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq`, `-e 90m` | `3fadafa65d` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `4,387 s` (`1h 13m 07s`, `19:19:50Z`–`20:32:57Z`), `1,494` items, `1,489` parsed |
| D-089 unload `c0.qwen3.8-27b-hq` | `llm=c0.qwen3.8-27b-hq`, `-e 1m` | `b98cd50250` | D-089 conditional unload | exit `0`, `OK` |
| Parallel `read-gemma` (`c2.gemma-26b`) | `llm=c2.gemma-26b`, `-e 90m` | `dfcfe37985` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `1,445 s` (`24m 05s`, `19:19:50Z`–`19:43:55Z`), `1,494` items, `1,473` parsed |
| D-089 unload `c2.gemma-26b` | `llm=c2.gemma-26b`, `-e 1m` | `13e7860c20` | D-089 conditional unload | exit `0`, `OK` |
| Pure-CPU `score` | `cpu:2`, `-e 10m` | `8013883c44` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `results_sha256: 6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc` |
| Post-run `verify-freeze --allow-step2` | `cpu:2`, `-e 5m` | `caeb12a513` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json", "gemma_reads.jsonl", "qwen_reads.jsonl", "results.json"]` |

Post-unload `gq status` confirmed `llama-swap models: none loaded` (both RTX 3090 GPUs at `0.0 / 24 GB`). Cloud spend: `$0.00` USD.

## 5. Limits, caveats, and next step

- **LLM-built and provisional:** both local slow-layer verifiers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`), the frozen `MV-148` fast-layer `fast_local_coherence_logistic` transfer fit, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public OOD-01 only & zero retraining:** locked private `test_half` (`29` docs), private discovery (`24` / `33` docs), and `MV-33` (`7` docs) were never opened for text (`0` overlap). Zero corpus document IDs or sentences appear in this record.
- **Not a `G-05` pass & unwired by design:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; no flag, gate, or default changes.
- **Unaudited:** awaits independent D-023 clean-room audit of Step 2 before `MV-149` closes.
