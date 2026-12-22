# MV-150 step 2: Stage-1 two-layer (`MV-148` top-4 fast-propose + listwise comparative local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag results on Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD cloud spend (`cloud_spend_usd = 0.0`), zero retraining, local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with mandatory D-089 unloads. Both local slow-layer verifiers, the pinned `MV-148` fast-layer top-4 shortlist, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes **no flag, gate, or default**. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-150` (`docs/todo-09-corpus.md`), `D-184` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`, `D-183`; lane `R313/A694`, pinned base `39340df478afa7a92929608539ba74c9ad7c8d36`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv150-listwise-two-layer-verify-r313.md` (`PR #1770`, merge `c30ba709`), frozen module `experiments/d184_mv150_listwise_two_layer_verify.py` (SHA-256 `52258f612ac960b7229f77178c6b727f88db393ebba8b35294c86d522da9b29b`; zero code, test, preregistration, or freeze mutations).
- **Frozen verdicts (`evaluate_verdicts` on unrounded figures in `results.json`):**
  - **`verifier_validity_verdict`:** **`neither_verifier_valid`**
  - **`listwise_two_layer_operational_verdict`:** **`not_measured`**
- **Consequence under `D-184`:** Neither local verifier cleared the frozen `main_parse_rate >= 0.98` (`>= 355 / 362`) validity bar under the strict 5-key listwise JSON contract (`qwen`: `347 / 362 = 0.9586`, `failed_bars = ["main_parse_rate_below_0.98"]`; `gemma`: `328 / 362 = 0.9061`, `failed_bars = ["main_parse_rate_below_0.98"]`), even though both cleared the other `4 / 5` validity bars (`synthetic_accuracy`, `repeat_answered_twice`, `repeat_decision_agreement`, `zero_unmapped_ids`). Under Priority 1 of `D-184`, `neither_verifier_valid` leaves zero valid primary arms, so `listwise_two_layer_operational_verdict` is strictly **`not_measured`**. Furthermore, even when inspected descriptively without the validity gate, none of the `3` primary arms (`qwen_listwise_top4`, `gemma_listwise_top4`, `consensus_listwise_top4`) would clear either the `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean_per_doc <= 1.0`) or the `MV-149` improvement bar (`P_op >= 0.70`, `FF_clean_per_doc <= 1.0`, `R_exact >= 0.35`, `Δ_R_exact` CI lo `> 0.0`): `qwen_listwise_top4` fell to `R_exact = 0.1934` (`35 / 181`, `Δ_R_exact = -0.0829 [-0.1374, -0.0312]` vs `MV-149` `qwen_top4_argmax_fixed_ge6`), `gemma_listwise_top4` reached `R_exact = 0.2928` (`53 / 181`, `Δ_R_exact = +0.0166 [-0.0426, 0.0761]`) only at `P_op = 0.4862`, and `consensus_listwise_top4` reached `R_exact = 0.1602` (`29 / 181`, `Δ_R_exact = -0.1160 [-0.1761, -0.0625]`). No flag, gate, or default changes.
- **Cloud spend:** `$0.00` USD (`cloud_spend_usd = 0.0`).
- **Population & isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Public OOD-01 (`arxiv` + `gutenberg`): `40` documents (all `40` hold `>= 1` eligible section), `181` perturbed + `181` clean sections (`362` blind main section items, exact `4` shortlisted candidate sentence IDs per section in deterministic blind shuffled order; `slot_buckets`: `start = 28`, `middle = 128`, `end = 25`), plus `30` repeat sections (`15` perturbed + `15` clean) and `16` code-authored synthetic listwise controls (`408` total calls per verifier).
  - Isolation: `test_half_docs_checked = 29` (`test_half_overlap = 0`), `discovery_docs_checked = 24` (`discovery_overlap = 0`), `mv40_discovery_docs_checked = 33` (`mv40_discovery_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 documents (`draws_undefined = 0` on every metric); deterministic seeds `candidate_shuffle = 150001`, `section_shuffle = 150002`, `repeat = 150003`, `synthetic_candidates = 150004`, `boot_qwen = 150100`, `boot_gemma = 150101`, `boot_consensus = 150102`, `boot_desc = 150103`.
- **Pinned `MV-149` paired baseline:** `qwen_top4_argmax_fixed_ge6` `TP = 50 / 181` (`R_exact = 0.2762`, unrounded `0.27624309392265195`; `mv149_qwen_total_seconds = 4311.019`), reconstructed per-doc from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `mv149-r313/freeze.json` and asserted exact match to `mv149-r313/results.json`.

## 1. Per-verifier validity checks (`D-184` frozen bars)

All `5` bars are evaluated unrounded via exact `Fraction` in `experiments/d184_mv150_listwise_two_layer_verify.py`. Both local verifiers cleared `4 / 5` bars and failed `main_parse_rate >= 0.98` (`failed_bars = ["main_parse_rate_below_0.98"]`).

| Verifier (`model`) | Validity bar | Frozen threshold | Observed count | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `qwen` (`c0.qwen3.8-27b-hq`) | `main_parse_rate / 362` | `>= 0.98` (`>= 355/362`) | `347 / 362` | `0.9586` | `0.9585635359116023` | **Fail** |
| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_accuracy / 16` | `>= 0.85` (`>= 14/16`) | `14 / 16` | `0.8750` | `0.875` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_answered_twice / 30` | `>= 0.90` (`>= 27/30`) | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_decision_agreement` | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `zero_unmapped_ids` | `0` unmapped (`100%`) | `0` unmapped | `1.0000` | `true` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | **Overall verifier validity** | All `5` bars pass | `4 / 5` | — | `valid: false` | **Invalid** (`main_parse_rate_below_0.98`) |
| `gemma` (`c2.gemma-26b`) | `main_parse_rate / 362` | `>= 0.98` (`>= 355/362`) | `328 / 362` | `0.9061` | `0.9060773480662984` | **Fail** |
| `gemma` (`c2.gemma-26b`) | `synthetic_accuracy / 16` | `>= 0.85` (`>= 14/16`) | `15 / 16` | `0.9375` | `0.9375` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_answered_twice / 30` | `>= 0.90` (`>= 27/30`) | `27 / 30` | `0.9000` | `0.9` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_decision_agreement` | `>= 0.85` | `27 / 27` | `1.0000` | `1.0` | Pass |
| `gemma` (`c2.gemma-26b`) | `zero_unmapped_ids` | `0` unmapped (`100%`) | `0` unmapped | `1.0000` | `true` | Pass |
| `gemma` (`c2.gemma-26b`) | **Overall verifier validity** | All `5` bars pass | `4 / 5` | — | `valid: false` | **Invalid** (`main_parse_rate_below_0.98`) |

- **Verdict (`verifier_validity_verdict`):** **`neither_verifier_valid`** (zero valid primary arms under `D-184`).

## 2. Primary operational arms (`40` Public OOD-01 docs, `181` perturbed + `181` clean sections)

Because `verifier_validity_verdict = neither_verifier_valid`, **all `3` primary arms are invalid under `D-184` and the frozen operational verdict is `not_measured`**. The observed operational metrics from `/work/embed-write/output/moves/mv150-r313/results.json` are reported in full below with `95%` whole-document cluster bootstrap CIs (`2,000` draws over `40` docs; `draws_undefined = 0` on every metric) and explicit checks against both operational bars.

### Counts and bar outcomes

| Primary arm | Arm validity (`D-184`) | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) | `MV-149` improvement bar (`P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, `Δ_R_exact` CI lo `> 0.0`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `qwen_listwise_top4` | Invalid (`qwen` failed `main_parse_rate >= 0.98`) | `35` | `1` | `5` | `41` | Not measured (invalid verifier); would fail (`R_exact < 0.50`) | Not measured (invalid verifier); would fail (`R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |
| `gemma_listwise_top4` | Invalid (`gemma` failed `main_parse_rate >= 0.98`) | `53` | `33` | `23` | `109` | Not measured (invalid verifier); would fail (`P_op < 0.70`, `R_exact < 0.50`) | Not measured (invalid verifier); would fail (`P_op < 0.70`, `R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |
| `consensus_listwise_top4` | Invalid (both verifiers failed `main_parse_rate >= 0.98`) | `29` | `1` | `1` | `31` | Not measured (invalid verifiers); would fail (`R_exact < 0.50`) | Not measured (invalid verifiers); would fail (`R_exact < 0.35`, `Δ_R_exact CI lo <= 0.0`) |

### Operational metrics and paired `Δ_R_exact` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`2,000` draws)

| Primary arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `qwen_listwise_top4` | `R_exact` | `0.1934` | `[0.1402, 0.2515]` | `0.19337016574585636` | `0.14023521420447366` | `0.25146006144393224` |
| `qwen_listwise_top4` | `P_op` | `0.8537` | `[0.7209, 0.9592]` | `0.8536585365853658` | `0.720875726744186` | `0.9591836734693877` |
| `qwen_listwise_top4` | `FF_clean_per_doc` | `0.0250` | `[0.0000, 0.0750]` | `0.025` | `0.0` | `0.075` |
| `qwen_listwise_top4` | `FF_total_per_doc` | `0.1500` | `[0.0500, 0.3000]` | `0.15` | `0.05` | `0.3` |
| `qwen_listwise_top4` | `Δ_R_exact vs MV-149 qwen_top4_argmax_fixed_ge6` | `-0.0829` | `[-0.1374, -0.0312]` | `-0.08287292817679558` | `-0.13738161010260458` | `-0.03125` |
| `gemma_listwise_top4` | `R_exact` | `0.2928` | `[0.2191, 0.3702]` | `0.292817679558011` | `0.21910112359550563` | `0.37017086146920397` |
| `gemma_listwise_top4` | `P_op` | `0.4862` | `[0.3697, 0.6123]` | `0.48623853211009177` | `0.36971472799646177` | `0.6122540908255194` |
| `gemma_listwise_top4` | `FF_clean_per_doc` | `0.8250` | `[0.5250, 1.1500]` | `0.825` | `0.525` | `1.15` |
| `gemma_listwise_top4` | `FF_total_per_doc` | `1.4000` | `[0.9250, 1.9250]` | `1.4` | `0.925` | `1.925` |
| `gemma_listwise_top4` | `Δ_R_exact vs MV-149 qwen_top4_argmax_fixed_ge6` | `0.0166` | `[-0.0426, 0.0761]` | `0.016574585635359115` | `-0.042556434872859365` | `0.07608695652173914` |
| `consensus_listwise_top4` | `R_exact` | `0.1602` | `[0.1111, 0.2135]` | `0.16022099447513813` | `0.1111111111111111` | `0.21350321027287308` |
| `consensus_listwise_top4` | `P_op` | `0.9355` | `[0.7931, 1.0000]` | `0.9354838709677419` | `0.7931034482758621` | `1.0` |
| `consensus_listwise_top4` | `FF_clean_per_doc` | `0.0250` | `[0.0000, 0.0750]` | `0.025` | `0.0` | `0.075` |
| `consensus_listwise_top4` | `FF_total_per_doc` | `0.0500` | `[0.0000, 0.1500]` | `0.05` | `0.0` | `0.15` |
| `consensus_listwise_top4` | `Δ_R_exact vs MV-149 qwen_top4_argmax_fixed_ge6` | `-0.1160` | `[-0.1761, -0.0625]` | `-0.11602209944751381` | `-0.17613636363636365` | `-0.06249029503105595` |

- **Verdict (`listwise_two_layer_operational_verdict`):** **`not_measured`** (zero valid primary arms under `D-184`). Even setting validity aside, presenting all `4` candidates side-by-side in a single listwise call reduced `qwen` recall significantly below `MV-149`'s isolated graded `qwen_top4_argmax_fixed_ge6` (`35 / 181 = 0.1934` vs `50 / 181 = 0.2762`, `Δ_R_exact = -0.0829 [-0.1374, -0.0312]`), while `gemma` remained below `0.50` precision (`P_op = 0.4862`, `R_exact = 0.2928`) and `consensus` dropped to `R_exact = 0.1602` (`P_op = 0.9355`).

## 3. Descriptive diagnostics (explicitly descriptive — deciding nothing)

All tables in this section are strictly **descriptive** under `D-184` and decide no verdict, flag, gate, or default.

### 3.1 Descriptive arms (`high_conf` and `union_listwise_top4`, `2,000` draws)

| Descriptive arm | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `R_exact` (4 dec, 95% CI) | `P_op` (4 dec, 95% CI) | `FF_clean_per_doc` (4 dec, 95% CI) | `FF_total_per_doc` (4 dec, 95% CI) | `Δ_R_exact` vs `MV-149` (4 dec, 95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `qwen_listwise_top4_high_conf` | `34` | `1` | `5` | `40` | `0.1878` `[0.1326, 0.2470]` | `0.8500` `[0.7179, 0.9565]` | `0.0250` `[0.0000, 0.0750]` | `0.1500` `[0.0500, 0.3000]` | `-0.0884` `[-0.1437, -0.0376]` |
| `gemma_listwise_top4_high_conf` | `50` | `24` | `21` | `95` | `0.2762` `[0.2011, 0.3575]` | `0.5263` `[0.4000, 0.6633]` | `0.6000` `[0.3500, 0.8750]` | `1.1250` `[0.7000, 1.6000]` | `0.0000` `[-0.0546, 0.0598]` |
| `union_listwise_top4` | `58` | `33` | `26` | `117` | `0.3204` `[0.2455, 0.4011]` | `0.4957` `[0.3861, 0.6174]` | `0.8250` `[0.5000, 1.1750]` | `1.4750` `[0.9750, 2.0250]` | `0.0442` `[-0.0053, 0.1006]` |

Unrounded figures for descriptive arms:
- `qwen_listwise_top4_high_conf`: `R_exact = 0.1878453038674033` `[0.13258636565695053, 0.24698972360028346]`, `P_op = 0.85` `[0.717948717948718, 0.9565448658649398]`, `FF_clean_per_doc = 0.025` `[0.0, 0.075]`, `FF_total_per_doc = 0.15` `[0.05, 0.3]`, `Δ_R_exact = -0.08839779005524862` `[-0.14367816091954022, -0.03763440860215054]`.
- `gemma_listwise_top4_high_conf`: `R_exact = 0.27624309392265195` `[0.20105978260869567, 0.35752399317004235]`, `P_op = 0.5263157894736842` `[0.3999557522123894, 0.6632653061224489]`, `FF_clean_per_doc = 0.6` `[0.35, 0.875]`, `FF_total_per_doc = 1.125` `[0.7, 1.6]`, `Δ_R_exact = 0.0` `[-0.0546448087431694, 0.05979077571869799]`.
- `union_listwise_top4`: `R_exact = 0.32044198895027626` `[0.24548236859614103, 0.4011257763975154]`, `P_op = 0.49572649572649574` `[0.38613427132186906, 0.617403676210675]`, `FF_clean_per_doc = 0.825` `[0.5, 1.175]`, `FF_total_per_doc = 1.475` `[0.975, 2.025]`, `Δ_R_exact = 0.04419889502762431` `[-0.0053483123454660456, 0.100569636456733]`.

### 3.2 Target-paragraph exact home accuracy (`target_home_accuracy_given_tp` and `R_exact_and_home`)

| Arm | `TP` | `tp_exact_and_home` | `target_home_accuracy_given_tp` (4 dec / unrounded) | `R_exact_and_home` (4 dec, 95% CI) | `R_exact_and_home` (unrounded) |
| --- | ---: | ---: | --- | --- | --- |
| `qwen_listwise_top4` | `35` | `32` | `0.9143` (`0.9142857142857143`) | `0.1768` `[0.1198, 0.2353]` | `0.17679558011049723` |
| `gemma_listwise_top4` | `53` | `37` | `0.6981` (`0.6981132075471698`) | `0.2044` `[0.1404, 0.2705]` | `0.20441988950276244` |
| `consensus_listwise_top4` | `29` | `26` | `0.8966` (`0.896551724137931`) | `0.1436` `[0.0929, 0.1955]` | `0.143646408839779` |
| `qwen_listwise_top4_high_conf` | `34` | `32` | `0.9412` (`0.9411764705882353`) | `0.1768` `[0.1210, 0.2389]` | `0.17679558011049723` |
| `gemma_listwise_top4_high_conf` | `50` | `36` | `0.7200` (`0.72`) | `0.1989` `[0.1341, 0.2701]` | `0.19889502762430938` |
| `union_listwise_top4` | `58` | `48` | `0.8276` (`0.8275862068965517`) | `0.2652` `[0.1989, 0.3391]` | `0.26519337016574585` |

### 3.3 Insertion-slot bucket breakdown (`start` = `28`, `middle` = `128`, `end` = `25`)

| Arm | `slot_bucket` | `n` | `tp` | `tp_exact_and_home` | `fp_wrong_sent` | `r_exact` (4 dec) | `r_exact` (unrounded) | `r_exact_and_home` (4 dec) | `r_exact_and_home` (unrounded) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_listwise_top4` | `start` | `28` | `0` | `0` | `1` | `0.0000` | `0.0` | `0.0000` | `0.0` |
| `qwen_listwise_top4` | `middle` | `128` | `30` | `27` | `3` | `0.2344` | `0.234375` | `0.2109` | `0.2109375` |
| `qwen_listwise_top4` | `end` | `25` | `5` | `5` | `1` | `0.2000` | `0.2` | `0.2000` | `0.2` |
| `gemma_listwise_top4` | `start` | `28` | `5` | `3` | `5` | `0.1786` | `0.17857142857142858` | `0.1071` | `0.10714285714285714` |
| `gemma_listwise_top4` | `middle` | `128` | `41` | `31` | `15` | `0.3203` | `0.3203125` | `0.2422` | `0.2421875` |
| `gemma_listwise_top4` | `end` | `25` | `7` | `3` | `3` | `0.2800` | `0.28` | `0.1200` | `0.12` |
| `consensus_listwise_top4` | `start` | `28` | `0` | `0` | `0` | `0.0000` | `0.0` | `0.0000` | `0.0` |
| `consensus_listwise_top4` | `middle` | `128` | `25` | `22` | `0` | `0.1953` | `0.1953125` | `0.1719` | `0.171875` |
| `consensus_listwise_top4` | `end` | `25` | `4` | `4` | `1` | `0.1600` | `0.16` | `0.1600` | `0.16` |
| `qwen_listwise_top4_high_conf` | `start` | `28` | `0` | `0` | `1` | `0.0000` | `0.0` | `0.0000` | `0.0` |
| `qwen_listwise_top4_high_conf` | `middle` | `128` | `29` | `27` | `3` | `0.2266` | `0.2265625` | `0.2109` | `0.2109375` |
| `qwen_listwise_top4_high_conf` | `end` | `25` | `5` | `5` | `1` | `0.2000` | `0.2` | `0.2000` | `0.2` |
| `gemma_listwise_top4_high_conf` | `start` | `28` | `4` | `2` | `5` | `0.1429` | `0.14285714285714285` | `0.0714` | `0.07142857142857142` |
| `gemma_listwise_top4_high_conf` | `middle` | `128` | `39` | `31` | `13` | `0.3047` | `0.3046875` | `0.2422` | `0.2421875` |
| `gemma_listwise_top4_high_conf` | `end` | `25` | `7` | `3` | `3` | `0.2800` | `0.28` | `0.1200` | `0.12` |
| `union_listwise_top4` | `start` | `28` | `5` | `3` | `6` | `0.1786` | `0.17857142857142858` | `0.1071` | `0.10714285714285714` |
| `union_listwise_top4` | `middle` | `128` | `45` | `39` | `17` | `0.3516` | `0.3515625` | `0.3047` | `0.3046875` |
| `union_listwise_top4` | `end` | `25` | `8` | `6` | `3` | `0.3200` | `0.32` | `0.2400` | `0.24` |

### 3.4 `fast_proposer_ceiling` (`top4`), confidence distribution, and wall-clock speedup vs `MV-149`

- **`fast_proposer_ceiling` (`top4`):** `147 / 181` perturbed sections (`0.8122`, unrounded `0.8121546961325967`), identical to `MV-149` (same pinned `MV-148` top-4 shortlist).
- **Confidence distribution (parsed main sections):**

| Verifier | `high` | `medium` | `low` | Total parsed main | Unparsed main |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen` (`c0.qwen3.8-27b-hq`) | `346` | `1` | `0` | `347` | `15` |
| `gemma` (`c2.gemma-26b`) | `314` | `14` | `0` | `328` | `34` |

- **Wall-clock speedup vs `MV-149` (summed per-call LLM seconds from `results.json`):**

| Metric | Value |
| --- | ---: |
| `mv150_qwen_total_seconds` (`408` calls) | `2925.999 s` |
| `mv150_gemma_total_seconds` (`408` calls) | `972.045 s` |
| `mv149_qwen_total_seconds` (`1,494` calls) | `4311.019 s` |
| `qwen_speedup_ratio` (`mv149 / mv150`) | `1.4733x` (`1.4733494440702135`) |

## 4. Artifact provenance, leases, wall-clock runtimes, and D-089 unloads

### Private Step 2 artifacts (`/work/embed-write/output/moves/mv150-r313/`, gitignored)

| File | SHA-256 |
| --- | --- |
| `freeze.json` | `7276873b6ff9223df81b9010ac9fa3b506aeb2962c66ab2388427573c1aba58f` |
| `qwen_reads.jsonl` | `28ca5e7cd726e026eea281ef992870d4eb2e70517eb980b2c46b3350f65d74bb` |
| `gemma_reads.jsonl` | `bc3d2dfc6922f2692e66ab80f45309cfa45a35c4e1e89931c64c7bbf802803ee` |
| `results.json` | `f24666a0e4ab3263b05a96b281062d8d888c5257b6474b032d06bd35db592068` |

### `gq` leases, thread caps (`D-081`), runtimes, and D-089 unload outcomes

| Stage | Claim / estimate | Lease ID | Thread caps / env | Wall-clock / outcome |
| --- | --- | --- | --- | --- |
| Pre-run `verify-freeze` | `cpu:2`, `-e 5m` | `23eb69409e` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json"]` |
| Parallel `read-qwen` (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq`, `-e 45m` | `fd63dd77c3` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `2,958 s` (`49m 18s`, `21:49:37Z`–`22:38:55Z`; summed per-call `2,925.999 s`), `408` items, `393` parsed |
| D-089 unload `c0.qwen3.8-27b-hq` | `llm=c0.qwen3.8-27b-hq`, `-e 1m` | `c1501c2ee8` | D-089 conditional unload | exit `0`, `OK` (`22:38:55Z`–`22:39:09Z`) |
| Parallel `read-gemma` (`c2.gemma-26b`) | `llm=c2.gemma-26b`, `-e 30m` | `f8993911bb` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `1,011 s` (`16m 51s`, `21:49:37Z`–`22:06:28Z`; summed per-call `972.045 s`), `408` items, `370` parsed |
| D-089 unload `c2.gemma-26b` | `llm=c2.gemma-26b`, `-e 1m` | `6efa76b079` | D-089 conditional unload | exit `0`, `OK` (`22:06:28Z`–`22:06:30Z`) |
| Pure-CPU `score` | `cpu:2`, `-e 10m` | `9c55968b79` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `results_sha256: f24666a0e4ab3263b05a96b281062d8d888c5257b6474b032d06bd35db592068` |
| Post-run `verify-freeze --allow-step2` | `cpu:2`, `-e 5m` | `ceebb03bfe` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json", "gemma_reads.jsonl", "qwen_reads.jsonl", "results.json"]` |

Cloud spend: `$0.00` USD.

## 5. Limits, caveats, and next step

- **LLM-built and provisional:** both local slow-layer verifiers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`), the pinned `MV-148` fast-layer top-4 shortlist, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public OOD-01 only & zero retraining:** locked private `test_half` (`29` docs), private discovery (`24` / `33` docs), and `MV-33` (`7` docs) were never opened for text (`0` overlap). Zero corpus document IDs or sentences appear in this record.
- **Not a `G-05` pass & unwired by design:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; no flag, gate, or default changes.
- **Unaudited:** awaits independent D-023 clean-room audit of Step 2 before `MV-150` closes.
