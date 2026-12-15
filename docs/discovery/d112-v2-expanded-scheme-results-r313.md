# MV-64 Step 2 (D-112 v2) · Tightened 9-Role + 9-Mark Multi-Document Results

**Status:** MV-64 Step 2 complete (R313/A365, 2026-12-15; `0.00` USD cloud spend; two independent local RTX 3090 readers on `c0` and `c2`).
**Basis & authority:** **LLM-built, unaudited until D-023 clean-room audit; zero expert/operator judgment; decides nothing for MV-33, MV-43, or MV-44.** All figures come from two local language models (`c0.gemma-26b` vs `c2.qwen3.8-27b-hq`) labelling the frozen MV-64 Step 1 multi-document disjoint slice (`61` sections, `76` stretches, `1,220` sentences across `24` documents and `7` corpus areas; `0` overlap with MV-33, MV-40 test half / MV-42, MV-43, MV-51, MV-37, MV-61, or MV-63). Not a reading attempt of D-078.
**Privacy:** Zero private corpus text, zero document IDs or titles, zero section headings, and zero secrets appear in this report. The 9 role names and 9 mark names are public synthetic engineering artifacts from `experiments/d112_v2_scheme.py`.
**Bootstrap protocol:** All 95 % confidence intervals use the frozen `config.json` parameters (`1,000` whole-document bootstrap resamples, fixed seed `64001`, across all `24` documents; `0` resamples left out on every role, mark, and `outside` metric).

---

## 1. Headline outcomes vs MV-63 (v1) and MV-42

| Metric | MV-42 baseline (cloud M vs D) | MV-63 Part B (v1, 4 docs, 801 sents) | MV-64 Step 2 target | MV-64 Step 2 observed (v2, 24 docs, 1,220 sents) | Target status |
| --- | --- | --- | --- | --- | --- |
| `outside` (`other`) share | `43.5 %`–`56.1 %` | `1.47 %` (`[0.20 %, 4.12 %]`) | `<= 25.0 %` | **`3.24 %`** (`A = 2.46 %`, `B = 4.02 %`; 95 % CI `[1.69 %, 5.17 %]`) | **PASS** (`+40.26` to `+52.86` pp vs MV-42) |
| Both readers assign a named role | `39.86 %` (set 2) | `98.08 %` (`767/782`) | — | **`95.24 %`** (`1,161 / 1,219` compared) | — |
| Overall multi-class role Cohen's `kappa` | — | `0.6107` (`[0.5706, 0.6516]`) | — | **`0.5547`** (95 % CI `[0.5024, 0.5992]`, `n_both = 1,219`) | — |
| Roles passing `kappa >= 0.60` | `5 / 14` | `7 / 10` | `kappa >= 0.60` | **`4 / 9`** (1 borderline at `0.5672`) | `4/9` pass |
| Marks passing `kappa >= 0.60` | `4 / 5` (`boosted` dropped) | `6 / 9` | `kappa >= 0.60` | **`7 / 9`** (calibrated `hedged` & `comparative_or_contrastive` now PASS) | `7/9` pass |
| Relabel self-agreement (`10 %` sample) | — | A `98.89 %`, B `99.88 %` | `>= 85.0 %` | **A: `99.47 %`** (`1,322/1,329`), **B: `99.92 %`** (`1,328/1,329`, `1` unans.) | **PASS** (`10/10` tasks hold for both) |

---

## 2. `outside` (`other`) decomposition & coverage gain

Evaluated on `n_both = 1,219` sentences with role answers from both readers (`1` sentence unanswered by Reader B in `1` `status="partial"` role chunk; `0` unanswered by Reader A):

- **Both assigned a named role (roles 1–9):** `1,161 / 1,219` (`95.24 %`).
- **Symmetric `outside` (`both_other`):** `21 / 1,219` (`1.72 %`).
- **Asymmetric `outside`:** `37 / 1,219` (`3.04 %`) — `9` `A=other / B=role` and `28` `A=role / B=other`.
- **Per-reader `outside` share:** Reader A `2.46 %` (`30/1,219`), Reader B `4.02 %` (`49/1,219`), mean `3.24 %` (95 % CI `[1.69 %, 5.17 %]`, `0` bootstrap resamples left out).
- **Coverage gain vs MV-42 (`43.5 %`–`56.1 %`):** **`+40.26` pp** vs MV-42's lower bound (`43.5 %`) and **`+52.86` pp** vs MV-42's upper bound (`56.1 %`).
- **Delta vs MV-63 (`1.47 %` on 4 docs):** `+1.77` pp across the much broader 24-document, 7-area slice — well below the `25.0 %` cap.

---

## 3. Per-role reliability (all 9 roles, `n_both = 1,219`)

| # | Role | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | MV-63 `kappa` | MV-64 `kappa` | 95 % CI (24-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `propose_or_recommend` | `0.0476` | `0.0779` | `0.0628` | `52` | `6 / 43` | `0.7926` | **`0.6596`** | `[0.4877, 0.7508]` | **PASS** |
| 2 | `state_limitation_or_caveat` | `0.0148` | `0.0607` | `0.0377` | `14` | `4 / 60` | `0.6160` | `0.2874` | `[0.1655, 0.4020]` | fail |
| 3 | `refute_or_reject` | `0.0115` | `0.0148` | `0.0131` | `6` | `8 / 12` | `0.6030` | `0.3668` | `[0.0995, 0.5105]` | fail |
| 4 | `compare_or_contrast` | `0.0304` | `0.0451` | `0.0377` | `33` | `4 / 22` | `0.6811` | **`0.7067`** | `[0.6182, 0.7882]` | **PASS** |
| 5 | `define_or_classify` | `0.0410` | `0.0730` | `0.0570` | `41` | `9 / 48` | `0.6764` | `0.5672` | `[0.4543, 0.7014]` | fail (borderline) |
| 6 | `describe_method_or_procedure` | `0.0747` | `0.1214` | `0.0980` | `78` | `13 / 70` | `0.5805` | **`0.6173`** | `[0.4647, 0.7239]` | **PASS** |
| 7 | `report_finding_or_observation` | `0.2084` | `0.2436` | `0.2260` | `195` | `59 / 102` | `0.6453` | **`0.6232`** | `[0.5416, 0.6978]` | **PASS** |
| 8 | `explain_mechanism_or_cause` | `0.2281` | `0.1657` | `0.1969` | `149` | `129 / 53` | `0.6736` | `0.5308` | `[0.4576, 0.5909]` | fail |
| 9 | `provide_background_or_context` | `0.3191` | `0.1575` | `0.2383` | `173` | `216 / 19` | `0.4165` | `0.4874` | `[0.3837, 0.5847]` | fail (asymmetric) |

### 3.1 Top cross-reader role confusion pairs (top 10 off-diagonal)

| Rank | Role 1 | Role 2 | Total | `A=Role 1, B=Role 2` | `A=Role 2, B=Role 1` |
| --- | --- | --- | --- | --- | --- |
| 1 | `report_finding_or_observation` | `provide_background_or_context` | `54` | `9` | `45` |
| 2 | `report_finding_or_observation` | `explain_mechanism_or_cause` | `51` | `9` | `42` |
| 3 | `explain_mechanism_or_cause` | `provide_background_or_context` | `45` | `4` | `41` |
| 4 | `describe_method_or_procedure` | `provide_background_or_context` | `35` | `1` | `34` |
| 5 | `other` | `provide_background_or_context` | `30` | `3` | `27` |
| 6 | `define_or_classify` | `explain_mechanism_or_cause` | `23` | `0` | `23` |
| 7 | `propose_or_recommend` | `provide_background_or_context` | `23` | `2` | `21` |
| 8 | `describe_method_or_procedure` | `report_finding_or_observation` | `22` | `3` | `19` |
| 9 | `state_limitation_or_caveat` | `explain_mechanism_or_cause` | `22` | `0` | `22` |
| 10 | `state_limitation_or_caveat` | `provide_background_or_context` | `20` | `0` | `20` |

**Role diagnostic across 24 documents / 7 areas:**
- **Improvements over MV-63:** `describe_method_or_procedure` rose from `0.5805` (fail) to **`0.6173` (PASS)**, `compare_or_contrast` rose from `0.6811` to **`0.7067` (PASS)**, and `provide_background_or_context` improved by `+0.0709` (`0.4165` → `0.4874`), though it still shows strong one-sided asymmetry (`A=31.91 %` vs `B=15.75 %`).
- **Multi-area generalization drop:** Expanding from 4 documents (2 areas) to 24 documents (7 areas) exposed cross-area drift on `state_limitation_or_caveat` (`0.6160` → `0.2874`, `A=1.48 %` vs `B=6.07 %`, mostly routed by A into `explain_mechanism_or_cause` (`22`) and `provide_background_or_context` (`20`)), `refute_or_reject` (`0.6030` → `0.3668`, rare at `1.31 %`), `explain_mechanism_or_cause` (`0.6736` → `0.5308`, `A=22.81 %` vs `B=16.57 %`), and borderline `define_or_classify` (`0.6764` → `0.5672`).

---

## 4. Per-mark reliability (all 9 marks, `n_both = 1,215`–`1,220`)

| # | Mark | `n_both` | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | `unsure (A/B)` | MV-63 `kappa` | MV-64 `kappa` | 95 % CI (24-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `hedged` *(calibrated)* | `1,219` | `0.1263` | `0.0795` | `0.1029` | `92` | `62 / 5` | `1 / 0` | `0.5877` | **`0.7042`** | `[0.6151, 0.7918]` | **PASS** (`+0.1165`) |
| 2 | `boosted` | `1,219` | `0.0345` | `0.0131` | `0.0238` | `15` | `27 / 1` | `1 / 0` | `0.7096` | `0.5079` | `[0.3033, 0.6305]` | fail |
| 3 | `cites_source` | `1,220` | `0.1328` | `0.0721` | `0.1025` | `80` | `82 / 8` | `0 / 0` | `0.6041` | **`0.6029`** | `[0.5006, 0.6870]` | **PASS** |
| 4 | `quantified` | `1,217` | `0.2149` | `0.1535` | `0.1842` | `181` | `80 / 6` | `1 / 0` | `0.9017` | **`0.7662`** | `[0.6871, 0.8310]` | **PASS** |
| 5 | `evaluative` | `1,215` | `0.2878` | `0.1772` | `0.2325` | `201` | `148 / 15` | `4 / 0` | `0.6886` | **`0.6303`** | `[0.5747, 0.6822]` | **PASS** |
| 6 | `comparative_or_contrastive` *(calibrated)* | `1,219` | `0.1091` | `0.0607` | `0.0849` | `68` | `65 / 6` | `1 / 0` | `0.4843` | **`0.6280`** | `[0.5007, 0.7152]` | **PASS** (`+0.1437`) |
| 7 | `scope_or_limitation` *(calibrated)* | `1,220` | `0.0787` | `0.0385` | `0.0586` | `39` | `57 / 8` | `0 / 0` | `0.5618` | `0.5207` | `[0.3974, 0.6284]` | fail |
| 8 | `causal_or_explanatory` | `1,217` | `0.2572` | `0.1803` | `0.2188` | `199` | `114 / 20` | `3 / 0` | `0.7279` | **`0.6805`** | `[0.6063, 0.7481]` | **PASS** |
| 9 | `signposting_or_metadiscourse` | `1,220` | `0.0967` | `0.0721` | `0.0844` | `67` | `51 / 21` | `0 / 0` | `0.8870` | **`0.6190`** | `[0.4812, 0.7441]` | **PASS** |

### 4.1 Positive-Threshold Calibration & `boosted` vs `evaluative` overlap

- **Mark calibration wins (`7/9` pass, up from `6/9` in MV-63):** Two of the three calibrated marks jumped substantially above `0.60`: `hedged` rose **`+0.1165`** (`0.5877` → **`0.7042`**, CI `[0.6151, 0.7918]`), and `comparative_or_contrastive` rose **`+0.1437`** (`0.4843` → **`0.6280`**, CI `[0.5007, 0.7152]`).
- **`boosted` vs `evaluative` separation:** `P(evaluative=yes | boosted=yes)` fell to `12/42 = 28.57 %` (Reader A) and `2/16 = 12.50 %` (Reader B) — substantially lower than MV-42 (`40.38 %` M / `38.10 %` D) and MV-63 (`66.67 %` A / `50.00 %` B). However, `boosted` kappa dropped on the broader 24-doc slice (`0.7096` → `0.5079`) because Reader A still flagged `2.63x` more sentences (`3.45 %` vs `1.31 %`, `27` `A_only` vs `1` `B_only`).
- **`scope_or_limitation` (`0.5207`):** Still exhibits the same `2.04x` positive-rate shift (`A = 7.87 %` vs `B = 3.85 %`, `57` `A_only` vs `8` `B_only`).

---

## 5. Relabel self-agreement (`10 %` sample, bar `>= 0.85`)

| Task | Reader A (`c0.gemma-26b`) | Reader B (`c2.qwen3.8-27b-hq`) |
| --- | --- | --- |
| `roles` (`n = 139`) | `0.9640` (`134/139`) | `0.9928` (`138/139`, `1` unans.) |
| `mark 1` (`hedged`, `n = 132`) | `0.9924` (`131/132`) | `1.0000` (`132/132`) |
| `mark 2` (`boosted`, `n = 139`) | `1.0000` (`139/139`) | `1.0000` (`139/139`) |
| `mark 3` (`cites_source`, `n = 112`) | `1.0000` (`112/112`) | `1.0000` (`112/112`) |
| `mark 4` (`quantified`, `n = 131`) | `1.0000` (`131/131`) | `1.0000` (`131/131`) |
| `mark 5` (`evaluative`, `n = 131`) | `1.0000` (`131/131`) | `1.0000` (`131/131`) |
| `mark 6` (`comparative_or_contrastive`, `n = 145`) | `1.0000` (`145/145`) | `1.0000` (`145/145`) |
| `mark 7` (`scope_or_limitation`, `n = 121`) | `1.0000` (`121/121`) | `1.0000` (`121/121`) |
| `mark 8` (`causal_or_explanatory`, `n = 135`) | `0.9926` (`134/135`) | `1.0000` (`135/135`) |
| `mark 9` (`signposting_or_metadiscourse`, `n = 144`) | `1.0000` (`144/144`) | `1.0000` (`144/144`) |
| **Micro overall (`n = 1,329`)** | **`0.9947` (`1,322/1,329`, `0` unans.)** | **`0.9992` (`1,328/1,329`, `1` unans.)** |

---

## 6. Execution, F1 chunk status counts, leases, D-089 unloads, and SHA-256 manifest

All runs executed at clean green commit `65b9ab716c36421463b0ed3c96569a8303e9f6a8` with `0.00` USD cloud spend:

| Stage / Reader | `gq` lease ID | `ok` | `partial` (F1) | `error` | Unanswered sents | `cut` (`length`) | Max prompt bytes / tokens | Wall / elapsed | D-089 unload lease & outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reader A (`c0.gemma-26b`) | `998a579643` | `1,670` | `0` | `0` | `0` | `0` (`1,670` `stop`) | `52,947` B / `13,396` tok | `1,171.7 s` (`22m` of `60m`) | `125b014210` — `OK`, `exit 0` |
| Reader B (`c2.qwen3.8-27b-hq`) | `5ba170f3dd` | `1,665` | `5` | `0` | `5` | `0` (`1,670` `stop`) | `52,947` B / `13,150` tok | `2,951.0 s` (`52m` of `90m`) | `daa0be1013` — `OK`, `exit 0` |
| Report (`cpu:4`, threads `4`) | `93eea9d239` | — | — | — | — | — | — | `< 10 s` | n/a |

- **F1 partial-parse breakdown (Reader B, `5` `status="partial"` chunks, `0` `status="error"` chunks, `1,680` total attempts):** Every partial chunk was retried `MAX_PARSE_ATTEMPTS = 3` times and kept strictly as `status="partial"` (never silently promoted to `status="ok"`):
  - `label:roles` (1 chunk, `1/5` unanswered), `relabel:roles` (1 chunk, `1/5` unanswered), `label:mark 4` (`quantified`, 2 chunks, `1/10` and `1/9` unanswered), `label:mark 5` (`evaluative`, 1 chunk, `1/9` unanswered).
- **Context-window check:** Largest role prompt was `52,947` bytes (`13,396` tokens on A, `13,150` tokens on B); `0` responses hit `finish_reason="length"` (`cut_count = 0` on both readers; `1,670/1,670` `finish_reason="stop"`).

### 6.1 Pinned Step 1 freeze & preregistration inputs (verified before every stage)

- `experiments/preregistration/d112_v2_expanded_scheme.json`: `0426cf94d6d77fa15bd2cd898cd5f0614b6bdb4771dcd2e03af54d0f9a71284b`
- `output/moves/mv64-r313/scheme.json`: `d6c87535fc55a4a0c3641babbdbbf3edb3cb00db5924827463edc1703c9a3e07`
- `output/moves/mv64-r313/config.json`: `7b2420a4f1f5edf417857654aaaa9147bfac0c079a2c6cd61052c74c6ee78d10`
- `output/moves/mv64-r313/sections.jsonl`: `9bb3c16a9c6592052521d9147a77468887e340f6f44d51c7097742564c621c69`
- `output/moves/mv64-r313/run/plan.json`: `b95248265d6a4025ae5d4b8d081ad7be11db4bbecb97ee2842bf262debb8671d`
- `output/moves/mv64-r313/freeze.json`: `8a479d74cbb81744a8bb4ba105efcd765ae67e2d88c369fad9187474c1b47b82`

### 6.2 Private Step 2 outputs (`output/moves/mv64-r313/run/`)

- `requests-A.jsonl`: `8ed0ba444a05bb0f9129438a38e1f647fd8be6f7de9a7fd1fdff7b4b13ac5e02`
- `requests-B.jsonl`: `42fb2a36b0a4db63f9eb64fcbddfa1da7802b562e872af5f249093c503226948`
- `table.jsonl`: `0f8326bd5a6edae80d40893e5d8a94c2d2672678926132aa05eebb0eaebe93e1`
- `report.json`: `c48bed514d5cdeb9175f0d2a88c1d67237dca4bc1d4bd4993f471e648dc0487e`

---

## 7. Next steps & residuals

1. **D-023 clean-room audit** is required before any figure here is treated as audited evidence or published to `embed-write-log` (D-111).
2. **Residuals:**
   - **Bootstrap draw count:** `report` honored the frozen D-034 `config.json` setting (`resamples = 1,000`, `seed = 64001`, `unit = whole_document`, `ci = 0.95`) rather than overriding the frozen parameter.
   - **Reader A vs Reader B calibration asymmetry:** On the 24-document, 7-area slice, Reader A (`c0.gemma-26b`) continued to over-assign `provide_background_or_context` (`31.91 %` vs `15.75 %`) and `explain_mechanism_or_cause` (`22.81 %` vs `16.57 %`) while under-assigning `state_limitation_or_caveat` (`1.48 %` vs `6.07 %`), and over-flagged all 9 marks relative to Reader B (`c2.qwen3.8-27b-hq`). Positive-threshold calibration lifted `hedged` (`0.7042`) and `comparative_or_contrastive` (`0.6280`) cleanly above `0.60`, bringing passing marks to `7/9`.
   - **Pre-load `max_model_len` probe:** `probe_model` ran before the first chat request triggered lazy model loading on llama-swap, so `max_model_len` logged `null` in the journal headers; however, `finish_reason="stop"` held on `1,670/1,670` requests for both readers (`0` `cut` / `length` responses, max prompt `13,396` tokens on A and `13,150` tokens on B).
