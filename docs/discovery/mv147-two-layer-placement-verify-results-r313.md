# MV-147 step 2: Stage-1 two-layer (`MV-145` fast-propose + local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag results on Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD cloud spend (`cloud_spend_usd = 0.0`), zero retraining, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with mandatory D-089 unloads. Both local slow-layer verifiers, the frozen `MV-145` fast-layer logistic transfer fit, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes **no flag, gate, or default**. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-147` (`docs/todo-09-corpus.md`), `D-181` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`; lane `R313/A684`, pinned base `6d05f381af5572fc6cd7fe8e10601130ee29f73a`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv147-two-layer-placement-verify-r313.md` (`PR #1760`, merge `7bead844`), frozen module `experiments/d181_mv147_two_layer_placement_verify.py` (SHA-256 `53fcbdc3ee507c3d69828279b0b3eb05af58586b81756a9f829f1f45c9b7ab97`; zero code, test, preregistration, or freeze mutations).
- **Frozen verdicts (`evaluate_verdicts` on unrounded figures in `results.json`):**
  - **`verifier_validity_verdict`:** **`both_verifiers_valid`**
  - **`two_layer_operational_bar_verdict`:** **`two_layer_insufficient_for_g05`**
- **Consequence under `D-181`:** Both local verifiers (`qwen` `c0.qwen3.8-27b-hq` and `gemma` `c2.gemma-26b`) cleared all `5 / 5` frozen per-verifier validity bars (`16 / 16 = 1.0` synthetic parsed and synthetic accuracy, `724 / 724 = 1.0` main parsed, `30 / 30 = 1.0` repeat parsed and repeat decision agreement), making all `6` primary arms valid. However, no valid primary arm cleared the `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0`) — the highest primary `R_exact` is `qwen_top2` at `0.2320` (`95%` CI `[0.1667, 0.2971]`, `P_op = 0.8077 [0.7000, 0.9216]`, `FF_clean_per_doc = 0.0750 [0.0000, 0.1750]`) — and no valid primary arm cleared `two_layer_partial_signal` (`R_exact` CI lo `> 0.30` AND `P_op` CI lo `> 0.50`; maximum `R_exact` CI lo across all `6` primary arms is `0.1667`). Therefore the operational bar verdict is strictly **`two_layer_insufficient_for_g05`**. No flag, gate, or default changes.
- **Population & isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Public OOD-01 (`arxiv` + `gutenberg`): `40` documents (all `40` hold `>= 1` eligible section), `181` `MV-142`–`MV-146` Part B teacher-agreed eligible multi-paragraph sections (`506` Part B eligible paragraphs, `1,657` Part B eligible sentences).
  - Main benchmark: `181` perturbed + `181` clean sections, deterministic top-2 fast candidates per section (`362` perturbed candidates + `362` clean candidates = `724` blind main candidate items; `slot_buckets`: `start = 28`, `middle = 128`, `end = 25`), plus `30` repeat items (`15` perturbed + `15` clean) and `16` code-authored synthetic controls (`770` total calls per verifier).
  - Isolation: `test_half_docs_checked = 29` (`test_half_overlap = 0`), `discovery_docs_checked = 24` (`discovery_overlap = 0`), `mv40_discovery_docs_checked = 33` (`mv40_discovery_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 documents (`draws_undefined = 0` on every metric); deterministic seeds `shuffle = 147002`, `repeat = 147003`, `boot_qwen_top1 = 147100`, `boot_gemma_top1 = 147101`, `boot_consensus_top1 = 147102`, `boot_qwen_top2 = 147103`, `boot_gemma_top2 = 147104`, `boot_consensus_top2 = 147105`, `boot_desc = 147106`.

## 1. Per-verifier validity checks (`D-181` frozen bars)

All `5` bars are evaluated unrounded via exact `Fraction` in `experiments/d181_mv147_two_layer_placement_verify.py`. Both local verifiers passed `5 / 5` bars with `100%` scores on every bar (`failed_bars = []`), confirming that focused single-candidate verification resolves the synthetic-control validity failure observed in whole-section scanning (`MV-146`).

| Verifier (`model`) | Validity bar | Frozen threshold | Observed count | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_parsed / 16` | `>= 15/16` (`0.9375`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_accuracy` | `>= 0.85` (`>= 14/16`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `main_parsed / 724` | `>= 0.95` (`>= 688/724`) | `724 / 724` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_parsed / 30` | `>= 29/30` (`0.9667`) | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_decision_agreement` | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | **Overall verifier validity** | All `5` bars pass | `5 / 5` | — | `valid: true` | **Valid** |
| `gemma` (`c2.gemma-26b`) | `synthetic_parsed / 16` | `>= 15/16` (`0.9375`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `synthetic_accuracy` | `>= 0.85` (`>= 14/16`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `main_parsed / 724` | `>= 0.95` (`>= 688/724`) | `724 / 724` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_parsed / 30` | `>= 29/30` (`0.9667`) | `30 / 30` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_decision_agreement` | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | **Overall verifier validity** | All `5` bars pass | `5 / 5` | — | `valid: true` | **Valid** |

- **Verdict (`verifier_validity_verdict`):** **`both_verifiers_valid`** (all `6` primary arms are valid and eligible for `D-181` operational-bar evaluation).

## 2. Primary operational arms (`40` Public OOD-01 docs, `181` perturbed + `181` clean sections)

All `6` primary arms are valid under `D-181`. Every metric below is reported verbatim from `/work/embed-write/output/moves/mv147-r313/results.json` with `95%` whole-document cluster bootstrap CIs (`2,000` draws over `40` docs; `draws_undefined = 0` for all cells) and explicit check against the `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean_per_doc <= 1.0`).

### Counts

| Primary arm | Verifier validity | `n_docs` | `n_perturbed` | `n_clean` | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `G-05` bar outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen_top1` | Valid | `40` | `181` | `181` | `34` | `2` | `3` | `39` | Fails (`R_exact < 0.50`) |
| `gemma_top1` | Valid | `40` | `181` | `181` | `33` | `11` | `11` | `55` | Fails (`P_op < 0.70`, `R_exact < 0.50`) |
| `consensus_top1` | Valid | `40` | `181` | `181` | `25` | `1` | `1` | `27` | Fails (`R_exact < 0.50`) |
| `qwen_top2` | Valid | `40` | `181` | `181` | `42` | `3` | `7` | `52` | Fails (`R_exact < 0.50`) |
| `gemma_top2` | Valid | `40` | `181` | `181` | `40` | `19` | `20` | `79` | Fails (`P_op < 0.70`, `R_exact < 0.50`) |
| `consensus_top2` | Valid | `40` | `181` | `181` | `31` | `2` | `2` | `35` | Fails (`R_exact < 0.50`) |

### Operational metrics with 95% whole-document cluster bootstrap CIs (`2,000` draws)

| Primary arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | `G-05` operational bar check |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `qwen_top1` | `R_exact` | `0.1878` | `[0.1344, 0.2515]` | `0.1878453038674033` | `0.13440860215053763` | `0.25149700598802394` | Fails `>= 0.50` (and CI lo `<= 0.30`) |
| `qwen_top1` | `P_op` | `0.8718` | `[0.7419, 1.0000]` | `0.8717948717948718` | `0.7419354838709677` | `1.0` | Meets `>= 0.70` |
| `qwen_top1` | `FF_clean_per_doc` | `0.0500` | `[0.0000, 0.1250]` | `0.05` | `0.0` | `0.125` | Meets `<= 1.0` |
| `qwen_top1` | `FF_total_per_doc` | `0.1250` | `[0.0000, 0.2756]` | `0.125` | `0.0` | `0.2756249999999966` | — |
| `gemma_top1` | `R_exact` | `0.1823` | `[0.1229, 0.2457]` | `0.18232044198895028` | `0.12290502793296089` | `0.2457166799680766` | Fails `>= 0.50` (and CI lo `<= 0.30`) |
| `gemma_top1` | `P_op` | `0.6000` | `[0.4680, 0.7206]` | `0.6` | `0.468020909757887` | `0.7205967852257181` | Fails `>= 0.70` (and CI lo `<= 0.50`) |
| `gemma_top1` | `FF_clean_per_doc` | `0.2750` | `[0.1500, 0.4250]` | `0.275` | `0.15` | `0.425` | Meets `<= 1.0` |
| `gemma_top1` | `FF_total_per_doc` | `0.5500` | `[0.3500, 0.7750]` | `0.55` | `0.35` | `0.775` | — |
| `consensus_top1` | `R_exact` | `0.1381` | `[0.0851, 0.1955]` | `0.13812154696132597` | `0.08509993552546744` | `0.1955366379947385` | Fails `>= 0.50` (and CI lo `<= 0.30`) |
| `consensus_top1` | `P_op` | `0.9259` | `[0.8158, 1.0000]` | `0.9259259259259259` | `0.8157651072124756` | `1.0` | Meets `>= 0.70` |
| `consensus_top1` | `FF_clean_per_doc` | `0.0250` | `[0.0000, 0.0750]` | `0.025` | `0.0` | `0.075` | Meets `<= 1.0` |
| `consensus_top1` | `FF_total_per_doc` | `0.0500` | `[0.0000, 0.1250]` | `0.05` | `0.0` | `0.125` | — |
| `qwen_top2` | `R_exact` | `0.2320` | `[0.1667, 0.2971]` | `0.23204419889502761` | `0.16666666666666666` | `0.2971467181467181` | Fails `>= 0.50` (and CI lo `<= 0.30`) |
| `qwen_top2` | `P_op` | `0.8077` | `[0.7000, 0.9216]` | `0.8076923076923077` | `0.6999603174603174` | `0.9216063348416287` | Meets `>= 0.70` |
| `qwen_top2` | `FF_clean_per_doc` | `0.0750` | `[0.0000, 0.1750]` | `0.075` | `0.0` | `0.175` | Meets `<= 1.0` |
| `qwen_top2` | `FF_total_per_doc` | `0.2500` | `[0.0750, 0.4500]` | `0.25` | `0.075` | `0.45` | — |
| `gemma_top2` | `R_exact` | `0.2210` | `[0.1475, 0.2994]` | `0.22099447513812154` | `0.14752892960462874` | `0.29943578355841566` | Fails `>= 0.50` (and CI lo `<= 0.30`) |
| `gemma_top2` | `P_op` | `0.5063` | `[0.3912, 0.6145]` | `0.5063291139240507` | `0.39124396135265704` | `0.6144810009267839` | Fails `>= 0.70` (and CI lo `<= 0.50`) |
| `gemma_top2` | `FF_clean_per_doc` | `0.4750` | `[0.3000, 0.6750]` | `0.475` | `0.3` | `0.675` | Meets `<= 1.0` |
| `gemma_top2` | `FF_total_per_doc` | `0.9750` | `[0.6750, 1.2750]` | `0.975` | `0.675` | `1.275` | — |
| `consensus_top2` | `R_exact` | `0.1713` | `[0.1087, 0.2381]` | `0.1712707182320442` | `0.10868762047547655` | `0.2381021594684385` | Fails `>= 0.50` (and CI lo `<= 0.30`) |
| `consensus_top2` | `P_op` | `0.8857` | `[0.7559, 1.0000]` | `0.8857142857142857` | `0.7559451219512195` | `1.0` | Meets `>= 0.70` |
| `consensus_top2` | `FF_clean_per_doc` | `0.0500` | `[0.0000, 0.1250]` | `0.05` | `0.0` | `0.125` | Meets `<= 1.0` |
| `consensus_top2` | `FF_total_per_doc` | `0.1000` | `[0.0000, 0.2250]` | `0.1` | `0.0` | `0.225` | — |

- **Verdict (`two_layer_operational_bar_verdict`):** **`two_layer_insufficient_for_g05`**. Four of the six valid primary arms (`qwen_top1`, `consensus_top1`, `qwen_top2`, `consensus_top2`) cleared both `P_op >= 0.70` (`0.8077`–`0.9259`) and `FF_clean_per_doc <= 1.0` (`0.0250`–`0.0750`), but every valid arm fell well below `R_exact >= 0.50` and below the `two_layer_partial_signal` `R_exact` CI lo `> 0.30` threshold.

## 3. Descriptive diagnostics (deciding nothing)

All tables in this section are strictly **descriptive** under `D-181` and decide no verdict, flag, gate, or default.

### 3.1 `fast_proposer_ceiling` (frozen `MV-145` `fast_oof_logistic_frozen_transfer_fit`)

| Metric | Count / denominator | Estimate (4 dec) | Unrounded |
| --- | ---: | ---: | ---: |
| `n_perturbed_sections` | `181` | — | `181` |
| `top1_hits` / `top1_recall_ceiling` | `73 / 181` | `0.4033` | `0.40331491712707185` |
| `top2_hits` / `top2_recall_ceiling` | `99 / 181` | `0.5470` | `0.5469613259668509` |

The frozen fast proposer alone caps top-1 recall at `40.33%` (`73 / 181`, below `0.50` even with a perfect verifier) and top-2 recall at `54.70%` (`99 / 181`).

### 3.2 `conditional_verifier_metrics` (candidate-level behavior over the `724` proposed candidates)

| Verifier | `proposed_true_intruders` | `true_intruders_flagged` | `conditional_recall_on_proposed_intruders` (4 dec / unrounded) | `perturbed_distractors` | `perturbed_distractors_flagged` | `distractor_false_flag_rate` (4 dec / unrounded) | `clean_candidates` | `clean_candidates_flagged` | `clean_candidate_false_flag_rate` (4 dec / unrounded) | `candidate_level_precision` (4 dec / unrounded) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| `qwen` (`c0.qwen3.8-27b-hq`) | `99` | `43` | `0.4343` (`0.43434343434343436`) | `263` | `8` | `0.0304` (`0.030418250950570342`) | `362` | `3` | `0.0083` (`0.008287292817679558`) | `0.7963` (`0.7962962962962963`) |
| `gemma` (`c2.gemma-26b`) | `99` | `40` | `0.4040` (`0.40404040404040403`) | `263` | `26` | `0.0989` (`0.09885931558935361`) | `362` | `21` | `0.0580` (`0.058011049723756904`) | `0.4598` (`0.45977011494252873`) |

Both layers compound the recall bottleneck: the frozen fast proposer surfaces `99 / 181` (`54.70%`) of true intruders in top-2, and conditional on a true intruder being proposed, `qwen` flags `43 / 99` (`43.43%`) and `gemma` flags `40 / 99` (`40.40%`), yielding section-level `R_exact` of `0.2320` (`qwen_top2`, `42 / 181` after per-section tie-breaking) and `0.2210` (`gemma_top2`, `40 / 181`).

### 3.3 Descriptive arms (`high_confidence_only` per verifier and `union_top1` / `union_top2`)

| Descriptive arm | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `R_exact` (4 dec, 95% CI) | `P_op` (4 dec, 95% CI) | `FF_clean_per_doc` (4 dec, 95% CI) | `FF_total_per_doc` (4 dec, 95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `qwen_top1_high_confidence_only` | `34` | `2` | `3` | `39` | `0.1878` `[0.1348, 0.2442]` | `0.8718` `[0.7442, 1.0000]` | `0.0500` `[0.0000, 0.1250]` | `0.1250` `[0.0000, 0.3000]` |
| `gemma_top1_high_confidence_only` | `30` | `9` | `10` | `49` | `0.1657` `[0.1093, 0.2258]` | `0.6122` `[0.4746, 0.7442]` | `0.2250` `[0.1000, 0.3500]` | `0.4750` `[0.2750, 0.7000]` |
| `qwen_top2_high_confidence_only` | `42` | `3` | `7` | `52` | `0.2320` `[0.1694, 0.3000]` | `0.8077` `[0.6949, 0.9216]` | `0.0750` `[0.0000, 0.1750]` | `0.2500` `[0.0994, 0.4500]` |
| `gemma_top2_high_confidence_only` | `36` | `17` | `19` | `72` | `0.1989` `[0.1341, 0.2671]` | `0.5000` `[0.3846, 0.6079]` | `0.4250` `[0.2500, 0.6250]` | `0.9000` `[0.6000, 1.2500]` |
| `union_top1` | `42` | `12` | `13` | `67` | `0.2320` `[0.1720, 0.2938]` | `0.6269` `[0.5132, 0.7385]` | `0.3000` `[0.1750, 0.4500]` | `0.6250` `[0.4000, 0.8750]` |
| `union_top2` | `52` | `20` | `22` | `94` | `0.2873` `[0.2105, 0.3647]` | `0.5532` `[0.4494, 0.6517]` | `0.5000` `[0.3250, 0.7000]` | `1.0500` `[0.7500, 1.4000]` |

Exact unrounded descriptive-arm figures (`2,000` draws, `draws_undefined = 0`):
- `qwen_top1_high_confidence_only`: `R_exact = 0.1878453038674033 [0.1348208892110668, 0.24418934989429172]`, `P_op = 0.8717948717948718 [0.7441860465116279, 1.0]`, `FF_clean_per_doc = 0.05 [0.0, 0.125]`, `FF_total_per_doc = 0.125 [0.0, 0.3]` (all `39` `qwen_top1` flags carried `confidence = "high"`).
- `gemma_top1_high_confidence_only`: `R_exact = 0.16574585635359115 [0.1092896174863388, 0.2258110078367049]`, `P_op = 0.6122448979591837 [0.47455396966993757, 0.7441984166254328]`, `FF_clean_per_doc = 0.225 [0.1, 0.35]`, `FF_total_per_doc = 0.475 [0.275, 0.7]`.
- `qwen_top2_high_confidence_only`: `R_exact = 0.23204419889502761 [0.16939673865903374, 0.3]`, `P_op = 0.8076923076923077 [0.6948893116568662, 0.9215686274509803]`, `FF_clean_per_doc = 0.075 [0.0, 0.175]`, `FF_total_per_doc = 0.25 [0.09937500000000005, 0.45]` (all `52` `qwen_top2` flags carried `confidence = "high"`).
- `gemma_top2_high_confidence_only`: `R_exact = 0.19889502762430938 [0.13414463823409184, 0.26705381016042773]`, `P_op = 0.5 [0.38461538461538464, 0.607864450127877]`, `FF_clean_per_doc = 0.425 [0.25, 0.625]`, `FF_total_per_doc = 0.9 [0.6, 1.25]`.
- `union_top1`: `R_exact = 0.23204419889502761 [0.17202764976958526, 0.29379361914257224]`, `P_op = 0.6268656716417911 [0.5131578947368421, 0.7384615384615385]`, `FF_clean_per_doc = 0.3 [0.175, 0.45]`, `FF_total_per_doc = 0.625 [0.4, 0.875]`.
- `union_top2`: `R_exact = 0.287292817679558 [0.21051883971291865, 0.3646518460054371]`, `P_op = 0.5531914893617021 [0.4494267369869296, 0.651685393258427]`, `FF_clean_per_doc = 0.5 [0.325, 0.7]`, `FF_total_per_doc = 1.05 [0.75, 1.4]`.

### 3.4 `R_exact_and_home` (exact misplaced sentence AND exact home paragraph)

| Arm | Tier | `tp_exact_and_home` | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `qwen_top1` | Primary (valid) | `31` | `0.1713` | `[0.1195, 0.2291]` | `0.1712707182320442` | `0.11954905992949472` | `0.2290711487831502` |
| `gemma_top1` | Primary (valid) | `27` | `0.1492` | `[0.0925, 0.2126]` | `0.14917127071823205` | `0.09247226097933692` | `0.21264936838511433` |
| `consensus_top1` | Primary (valid) | `22` | `0.1215` | `[0.0714, 0.1754]` | `0.12154696132596685` | `0.07142857142857142` | `0.1754482359745517` |
| `qwen_top2` | Primary (valid) | `37` | `0.2044` | `[0.1420, 0.2717]` | `0.20441988950276244` | `0.14202834959543076` | `0.2717391304347826` |
| `gemma_top2` | Primary (valid) | `31` | `0.1713` | `[0.1073, 0.2433]` | `0.1712707182320442` | `0.10733958837772396` | `0.24327011670761658` |
| `consensus_top2` | Primary (valid) | `24` | `0.1326` | `[0.0773, 0.1955]` | `0.13259668508287292` | `0.0773374415639609` | `0.19553376244838472` |
| `qwen_top1_high_confidence_only` | Descriptive | `31` | `0.1713` | `[0.1222, 0.2253]` | `0.1712707182320442` | `0.12222222222222222` | `0.22527472527472528` |
| `gemma_top1_high_confidence_only` | Descriptive | `25` | `0.1381` | `[0.0825, 0.2025]` | `0.13812154696132597` | `0.08247281069446018` | `0.20246878016878941` |
| `qwen_top2_high_confidence_only` | Descriptive | `37` | `0.2044` | `[0.1444, 0.2678]` | `0.20441988950276244` | `0.14444295900178253` | `0.2677694843850169` |
| `gemma_top2_high_confidence_only` | Descriptive | `28` | `0.1547` | `[0.0944, 0.2228]` | `0.15469613259668508` | `0.09444444444444444` | `0.22279940784603994` |
| `union_top1` | Descriptive | `36` | `0.1989` | `[0.1412, 0.2584]` | `0.19889502762430938` | `0.14116268382352942` | `0.2584477736163128` |
| `union_top2` | Descriptive | `45` | `0.2486` | `[0.1754, 0.3250]` | `0.24861878453038674` | `0.1754311626523937` | `0.3250110946745562` |

### 3.5 Insertion-slot bucket breakdown (`start` = `28`, `middle` = `128`, `end` = `25`)

| Arm | `slot_bucket` | `n` | `tp` | `tp_exact_and_home` | `fp_wrong_sent` | `r_exact` (4 dec) | `r_exact` (unrounded) | `r_exact_and_home` (4 dec) | `r_exact_and_home` (unrounded) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_top1` | `start` | `28` | `2` | `1` | `0` | `0.0714` | `0.07142857142857142` | `0.0357` | `0.03571428571428571` |
| `qwen_top1` | `middle` | `128` | `28` | `27` | `3` | `0.2188` | `0.21875` | `0.2109` | `0.2109375` |
| `qwen_top1` | `end` | `25` | `4` | `3` | `0` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `gemma_top1` | `start` | `28` | `5` | `3` | `3` | `0.1786` | `0.17857142857142858` | `0.1071` | `0.10714285714285714` |
| `gemma_top1` | `middle` | `128` | `25` | `21` | `7` | `0.1953` | `0.1953125` | `0.1641` | `0.1640625` |
| `gemma_top1` | `end` | `25` | `3` | `3` | `1` | `0.1200` | `0.12` | `0.1200` | `0.12` |
| `consensus_top1` | `start` | `28` | `2` | `1` | `0` | `0.0714` | `0.07142857142857142` | `0.0357` | `0.03571428571428571` |
| `consensus_top1` | `middle` | `128` | `21` | `19` | `1` | `0.1641` | `0.1640625` | `0.1484` | `0.1484375` |
| `consensus_top1` | `end` | `25` | `2` | `2` | `0` | `0.0800` | `0.08` | `0.0800` | `0.08` |
| `qwen_top2` | `start` | `28` | `4` | `1` | `1` | `0.1429` | `0.14285714285714285` | `0.0357` | `0.03571428571428571` |
| `qwen_top2` | `middle` | `128` | `34` | `33` | `4` | `0.2656` | `0.265625` | `0.2578` | `0.2578125` |
| `qwen_top2` | `end` | `25` | `4` | `3` | `2` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `gemma_top2` | `start` | `28` | `7` | `4` | `5` | `0.2500` | `0.25` | `0.1429` | `0.14285714285714285` |
| `gemma_top2` | `middle` | `128` | `30` | `24` | `11` | `0.2344` | `0.234375` | `0.1875` | `0.1875` |
| `gemma_top2` | `end` | `25` | `3` | `3` | `4` | `0.1200` | `0.12` | `0.1200` | `0.12` |
| `consensus_top2` | `start` | `28` | `4` | `1` | `0` | `0.1429` | `0.14285714285714285` | `0.0357` | `0.03571428571428571` |
| `consensus_top2` | `middle` | `128` | `25` | `21` | `1` | `0.1953` | `0.1953125` | `0.1641` | `0.1640625` |
| `consensus_top2` | `end` | `25` | `2` | `2` | `1` | `0.0800` | `0.08` | `0.0800` | `0.08` |
| `qwen_top1_high_confidence_only` | `start` | `28` | `2` | `1` | `0` | `0.0714` | `0.07142857142857142` | `0.0357` | `0.03571428571428571` |
| `qwen_top1_high_confidence_only` | `middle` | `128` | `28` | `27` | `3` | `0.2188` | `0.21875` | `0.2109` | `0.2109375` |
| `qwen_top1_high_confidence_only` | `end` | `25` | `4` | `3` | `0` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `gemma_top1_high_confidence_only` | `start` | `28` | `4` | `2` | `3` | `0.1429` | `0.14285714285714285` | `0.0714` | `0.07142857142857142` |
| `gemma_top1_high_confidence_only` | `middle` | `128` | `23` | `20` | `6` | `0.1797` | `0.1796875` | `0.1562` | `0.15625` |
| `gemma_top1_high_confidence_only` | `end` | `25` | `3` | `3` | `1` | `0.1200` | `0.12` | `0.1200` | `0.12` |
| `qwen_top2_high_confidence_only` | `start` | `28` | `4` | `1` | `1` | `0.1429` | `0.14285714285714285` | `0.0357` | `0.03571428571428571` |
| `qwen_top2_high_confidence_only` | `middle` | `128` | `34` | `33` | `4` | `0.2656` | `0.265625` | `0.2578` | `0.2578125` |
| `qwen_top2_high_confidence_only` | `end` | `25` | `4` | `3` | `2` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `gemma_top2_high_confidence_only` | `start` | `28` | `6` | `3` | `5` | `0.2143` | `0.21428571428571427` | `0.1071` | `0.10714285714285714` |
| `gemma_top2_high_confidence_only` | `middle` | `128` | `27` | `22` | `10` | `0.2109` | `0.2109375` | `0.1719` | `0.171875` |
| `gemma_top2_high_confidence_only` | `end` | `25` | `3` | `3` | `4` | `0.1200` | `0.12` | `0.1200` | `0.12` |
| `union_top1` | `start` | `28` | `5` | `3` | `3` | `0.1786` | `0.17857142857142858` | `0.1071` | `0.10714285714285714` |
| `union_top1` | `middle` | `128` | `32` | `29` | `9` | `0.2500` | `0.25` | `0.2266` | `0.2265625` |
| `union_top1` | `end` | `25` | `5` | `4` | `1` | `0.2000` | `0.2` | `0.1600` | `0.16` |
| `union_top2` | `start` | `28` | `7` | `4` | `5` | `0.2500` | `0.25` | `0.1429` | `0.14285714285714285` |
| `union_top2` | `middle` | `128` | `40` | `37` | `12` | `0.3125` | `0.3125` | `0.2891` | `0.2890625` |
| `union_top2` | `end` | `25` | `5` | `4` | `5` | `0.2000` | `0.2` | `0.1600` | `0.16` |

### 3.6 Side-by-side reference with pinned `MV-145` (`fast_oof_logistic`) and `MV-146` (`qwen_slow` / `gemma_slow`) on the same `40` Public OOD-01 docs

Note protocol differences: `MV-145` evaluates sentence-level ranking across `181` perturbed sections (`181` positives + `1,476` unperturbed sentences, OOF-calibrated operating point `~R50`); `MV-146` evaluates blind whole-section scanning across `181` perturbed + `181` clean sections (where both readers failed `synthetic_accuracy >= 0.85`); `MV-147` evaluates the two-layer pipeline (`MV-145` top-1/top-2 fast proposer + focused local-LLM candidate verification) on the exact same `181` perturbed + `181` clean sections.

| Reference system | Status / validity | `P_op` (or `P@R50`) | `R_exact` (or `R@R50`) | `FF_clean_per_doc` (or `FF/doc@R50`) | `FF_total_per_doc` | Docs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `MV-145` `fast_oof_logistic` (`PR #1756`) | Audited (`fast_insufficient_for_funnel`) | `0.3745` `[0.3110, 0.4352]` | `0.4862` `[0.4045, 0.5622]` | `3.6750` `[3.0500, 4.3250]` | — | `40` |
| `MV-146` `qwen_slow` (`PR #1759`) | Audited (invalid: `synth_acc = 0.6875`) | `1.0000` `[1.0000, 1.0000]` | `0.1492` `[0.0924, 0.2065]` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `40` |
| `MV-146` `gemma_slow` (`PR #1759`) | Audited (invalid: `synth_acc = 0.8125`) | `0.3187` `[0.2165, 0.4444]` | `0.1602` `[0.1092, 0.2197]` | `0.7750` `[0.5250, 1.0250]` | `1.5500` `[1.0500, 2.0500]` | `40` |
| `MV-147` `qwen_top1` | Valid (`both_verifiers_valid`) | `0.8718` `[0.7419, 1.0000]` | `0.1878` `[0.1344, 0.2515]` | `0.0500` `[0.0000, 0.1250]` | `0.1250` `[0.0000, 0.2756]` | `40` |
| `MV-147` `gemma_top1` | Valid (`both_verifiers_valid`) | `0.6000` `[0.4680, 0.7206]` | `0.1823` `[0.1229, 0.2457]` | `0.2750` `[0.1500, 0.4250]` | `0.5500` `[0.3500, 0.7750]` | `40` |
| `MV-147` `consensus_top1` | Valid (`both_verifiers_valid`) | `0.9259` `[0.8158, 1.0000]` | `0.1381` `[0.0851, 0.1955]` | `0.0250` `[0.0000, 0.0750]` | `0.0500` `[0.0000, 0.1250]` | `40` |
| `MV-147` `qwen_top2` | Valid (`both_verifiers_valid`) | `0.8077` `[0.7000, 0.9216]` | `0.2320` `[0.1667, 0.2971]` | `0.0750` `[0.0000, 0.1750]` | `0.2500` `[0.0750, 0.4500]` | `40` |
| `MV-147` `gemma_top2` | Valid (`both_verifiers_valid`) | `0.5063` `[0.3912, 0.6145]` | `0.2210` `[0.1475, 0.2994]` | `0.4750` `[0.3000, 0.6750]` | `0.9750` `[0.6750, 1.2750]` | `40` |
| `MV-147` `consensus_top2` | Valid (`both_verifiers_valid`) | `0.8857` `[0.7559, 1.0000]` | `0.1713` `[0.1087, 0.2381]` | `0.0500` `[0.0000, 0.1250]` | `0.1000` `[0.0000, 0.2250]` | `40` |

## 4. Artifact provenance, leases, wall-clock runtimes, and D-089 unloads

### Private Step 2 artifacts (`/work/embed-write/output/moves/mv147-r313/`, gitignored)

| File | SHA-256 |
| --- | --- |
| `freeze.json` | `450f163d110342160f02dcb9f3afda61653f4819e319cb2ec0fff560baecfe36` |
| `qwen_reads.jsonl` | `959be74c19070a8cd2517a3e751d006c01a3d41d8a71c2b282cb4050e53651f0` |
| `gemma_reads.jsonl` | `26971ddba11e574bdbfefdca1cff5d5c46b0de17d907547e7074854a0112067b` |
| `results.json` | `9488c88e10ae74f8e4a740c692cca8ab320d43bf199fcdfed706f0a288c0bd28` |

### `gq` leases, thread caps (`D-081`), runtimes, and D-089 unload outcomes

| Stage | Claim / estimate | Lease ID | Thread caps / env | Wall-clock / outcome |
| --- | --- | --- | --- | --- |
| Pre-run `verify-freeze` | `cpu:2`, `-e 5m` | `3b25d4abc2` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json"]` |
| Parallel `read-qwen` (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq`, `-e 45m` | `8a051ee3bc` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `1,574 s` (`26m 14s`), `770` items, `770` parsed |
| D-089 unload `c0.qwen3.8-27b-hq` | `llm=c0.qwen3.8-27b-hq`, `-e 1m` | `f052ae95c0` | D-089 conditional unload | exit `0`, `OK` |
| Parallel `read-gemma` (`c2.gemma-26b`) | `llm=c2.gemma-26b`, `-e 45m` | `8c88a3b40a` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `739 s` (`12m 19s`), `770` items, `770` parsed |
| D-089 unload `c2.gemma-26b` | `llm=c2.gemma-26b`, `-e 1m` | `68b6d87ec8` | D-089 conditional unload | exit `0`, `OK` |
| Pure-CPU `score` | `cpu:2`, `-e 10m` | `35358a2300` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `results_sha256: 9488c88e10ae74f8e4a740c692cca8ab320d43bf199fcdfed706f0a288c0bd28` |
| Post-run `verify-freeze --allow-step2` | `cpu:2`, `-e 5m` | `c29f03e520` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json", "gemma_reads.jsonl", "qwen_reads.jsonl", "results.json"]` |

Post-unload `gq status` confirmed `llama-swap models: none loaded` (both RTX 3090 GPUs at `0.0 / 24 GB`). Cloud spend: `$0.00` USD.

## 5. Limits, caveats, and next step

- **LLM-built and provisional:** both local slow-layer verifiers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`), the frozen `MV-145` fast-layer transfer fit, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public OOD-01 only & zero retraining:** locked private `test_half` (`29` docs), private discovery (`24` / `33` docs), and `MV-33` (`7` docs) were never opened for text (`0` overlap). Zero corpus document IDs or sentences appear in this record.
- **Not a `G-05` pass & unwired by design:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; no flag, gate, or default changes.
- **Unaudited:** awaits independent D-023 clean-room audit of Step 2 before `MV-147` closes.
