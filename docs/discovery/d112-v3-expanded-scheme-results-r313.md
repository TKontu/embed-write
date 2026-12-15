# MV-67 Step 2 (D-112 v3) · Tightened 8-Role + 9-Mark Multi-Document Results

**Status:** MV-67 Step 2 complete (R313/A389, 2026-12-15; `0.00` USD cloud spend; two independent local RTX 3090 readers on `c0` and `c2`).
**Basis & authority:** **LLM-built, unaudited until D-023 clean-room audit; zero expert/operator judgment; decides nothing for MV-33, MV-43, or MV-44.** All figures come from two local language models (`c0.gemma-26b` vs `c2.qwen3.8-27b-hq`) labelling the frozen MV-67 Step 1 multi-document disjoint slice (`62` sections, `75` stretches, `1,212` sentences across `14` documents and `5` corpus areas; `0` overlap with all 9 prior slices: MV-33, MV-40 test half / MV-42, MV-43, MV-51, MV-37, MV-61, MV-63, and MV-64). Not a reading attempt of D-078.
**Privacy:** Zero private corpus text, zero document IDs or titles, zero section headings, and zero secrets appear in this report. The 8 role names and 9 mark names are public synthetic engineering artifacts from `experiments/d112_v3_scheme.py`.
**Bootstrap protocol:** All 95 % confidence intervals use the frozen `config.json` parameters (`2,000` whole-document bootstrap resamples, fixed seed `67001`, across all `14` documents; `0` resamples left out on every role, mark, and `outside` metric).

---

## 1. Headline outcomes vs MV-64 (v2), MV-63 (v1), and MV-42

| Metric | MV-42 baseline (cloud M vs D) | MV-63 Part B (v1, 4 docs, 801 sents) | MV-64 Step 2 (v2, 24 docs, 1,220 sents) | MV-67 Step 2 target | MV-67 Step 2 observed (v3, 14 docs, 1,212 sents) | Target status |
| --- | --- | --- | --- | --- | --- | --- |
| `outside` (`other`) share | `43.5 %`–`56.1 %` | `1.47 %` (`[0.20 %, 4.12 %]`) | `3.24 %` (`[1.69 %, 5.17 %]`) | `<= 25.0 %` | **`3.81 %`** (`A = 2.99 %`, `B = 4.64 %`; 95 % CI `[1.83 %, 6.87 %]`) | **PASS** (`+39.69` to `+52.29` pp vs MV-42) |
| Both readers assign a named role | `39.86 %` (set 2) | `98.08 %` (`767/782`) | `95.24 %` (`1,161/1,219`) | — | **`94.94 %`** (`1,145 / 1,206` compared) | — |
| Overall multi-class role Cohen's `kappa` | — | `0.6107` (`[0.5706, 0.6516]`) | `0.5547` (`[0.5024, 0.5992]`) | — | **`0.6126`** (95 % CI `[0.5416, 0.6803]`, `n_both = 1,206`) | **`+0.0579` vs MV-64** |
| Roles passing `kappa >= 0.60` | `5 / 14` | `7 / 10` | `4 / 9` | `kappa >= 0.60` | **`6 / 8`** (`state_limitation_or_caveat` & `explain_mechanism_or_cause` now PASS) | `6/8` pass |
| Marks passing `kappa >= 0.60` | `4 / 5` (`boosted` dropped) | `6 / 9` | `7 / 9` | `kappa >= 0.60` | **`7 / 9`** (`boosted` rose to `0.5803`, borderline) | `7/9` pass |
| Relabel self-agreement (`10 %` sample) | — | A `98.89 %`, B `99.88 %` | A `99.47 %`, B `99.92 %` | `>= 85.0 %` | **A: `99.34 %`** (`1,206/1,214`), **B: `100.00 %`** (`1,214/1,214`, `0` unans.) | **PASS** (`10/10` tasks hold for both) |

---

## 2. `outside` (`other`) decomposition & coverage gain

Evaluated on `n_both = 1,206` sentences with role answers from both readers (`6` sentences unanswered by Reader B in `1` `status="error"` role chunk `label:roles:54`; `0` unanswered role sentences by Reader A):

- **Both assigned a named role (roles 1–8):** `1,145 / 1,206` (`94.94 %`).
- **Symmetric `outside` (`both_other`):** `31 / 1,206` (`2.57 %`).
- **Asymmetric `outside`:** `30 / 1,206` (`2.49 %`) — `5` `A=other / B=role` and `25` `A=role / B=other`.
- **Per-reader `outside` share:** Reader A `2.99 %` (`36/1,206`), Reader B `4.64 %` (`56/1,206`), mean `3.81 %` (95 % CI `[1.83 %, 6.87 %]`, `0` bootstrap resamples left out).
- **Coverage gain vs MV-42 (`43.5 %`–`56.1 %`):** **`+39.69` pp** vs MV-42's lower bound (`43.5 %`) and **`+52.29` pp** vs MV-42's upper bound (`56.1 %`).
- **Delta vs MV-64 (`3.24 %`) and MV-63 (`1.47 %`):** `+0.57` pp vs MV-64 and `+2.34` pp vs MV-63 — well below the `25.0 %` cap.

---

## 3. Per-role reliability (all 8 roles, `n_both = 1,206`)

| # | Role | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | MV-63 `kappa` | MV-64 `kappa` | MV-67 `kappa` | 95 % CI (14-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `propose_or_recommend` | `0.0348` | `0.0531` | `0.0439` | `40` | `2 / 24` | `0.7926` | `0.6596` | **`0.7439`** | `[0.5564, 0.8072]` | **PASS** (`+0.0843`) |
| 2 | `state_limitation_or_caveat` | `0.0464` | `0.0779` | `0.0622` | `48` | `8 / 46` | `0.6160` | `0.2874` | **`0.6178`** | `[0.4647, 0.7240]` | **PASS** (`+0.3304`) |
| 3 | `compare_or_contrast` | `0.0539` | `0.0498` | `0.0518` | `43` | `22 / 17` | `0.6811` | `0.7067` | **`0.6710`** | `[0.6064, 0.7355]` | **PASS** |
| 4 | `define_or_classify` | `0.0307` | `0.0730` | `0.0518` | `35` | `2 / 53` | `0.6764` | `0.5672` | `0.5401` | `[0.4302, 0.7382]` | fail |
| 5 | `describe_method_or_procedure` | `0.0539` | `0.0813` | `0.0676` | `55` | `10 / 43` | `0.5805` | `0.6173` | **`0.6523`** | `[0.5808, 0.7004]` | **PASS** (`+0.0350`) |
| 6 | `report_finding_or_observation` | `0.3035` | `0.3391` | `0.3213` | `294` | `72 / 115` | `0.6453` | `0.6232` | **`0.6450`** | `[0.5472, 0.7288]` | **PASS** (`+0.0218`) |
| 7 | `explain_mechanism_or_cause` | `0.1327` | `0.1119` | `0.1223` | `101` | `59 / 34` | `0.6736` | `0.5308` | **`0.6412`** | `[0.5260, 0.7419]` | **PASS** (`+0.1104`) |
| 8 | `provide_background_or_context` | `0.3143` | `0.1675` | `0.2409` | `179` | `200 / 23` | `0.4165` | `0.4874` | `0.5089` | `[0.4204, 0.5849]` | fail (asymmetric) |

### 3.1 Top cross-reader role confusion pairs (top 10 off-diagonal)

| Rank | Role 1 | Role 2 | Total | `A=Role 1, B=Role 2` | `A=Role 2, B=Role 1` |
| --- | --- | --- | --- | --- | --- |
| 1 | `report_finding_or_observation` | `provide_background_or_context` | `88` | `18` | `70` |
| 2 | `explain_mechanism_or_cause` | `provide_background_or_context` | `31` | `3` | `28` |
| 3 | `define_or_classify` | `provide_background_or_context` | `26` | `2` | `24` |
| 4 | `report_finding_or_observation` | `explain_mechanism_or_cause` | `25` | `2` | `23` |
| 5 | `describe_method_or_procedure` | `report_finding_or_observation` | `23` | `5` | `18` |
| 6 | `other` | `provide_background_or_context` | `23` | `0` | `23` |
| 7 | `state_limitation_or_caveat` | `report_finding_or_observation` | `22` | `2` | `20` |
| 8 | `describe_method_or_procedure` | `provide_background_or_context` | `19` | `0` | `19` |
| 9 | `compare_or_contrast` | `report_finding_or_observation` | `15` | `11` | `4` |
| 10 | `define_or_classify` | `explain_mechanism_or_cause` | `15` | `0` | `15` |

**Role diagnostic (v2 → v3):**
- **Major rule wins (`6/8` roles `>= 0.60`, overall role kappa `0.5547` → `0.6126`):**
  - The new **Limitation-Priority Rule** lifted `state_limitation_or_caveat` by **`+0.3304`** (`0.2874` → **`0.6178`**, PASS), raising Reader A's share from `1.48 %` to `4.64 %` and cutting its confusions against `explain_mechanism_or_cause` (`22` → `11`) and `provide_background_or_context` (`20` → `12`).
  - The new **Background-Exclusion & Causal-Link Rule** lifted `explain_mechanism_or_cause` by **`+0.1104`** (`0.5308` → **`0.6412`**, PASS), cutting its confusions against `report_finding_or_observation` (`51` → `25`) and `provide_background_or_context` (`45` → `31`).
  - `propose_or_recommend` (`0.7439`), `describe_method_or_procedure` (`0.6523`), and `report_finding_or_observation` (`0.6450`) all improved over MV-64, and `compare_or_contrast` (`0.6710`, CI `[0.6064, 0.7355]`) stayed cleanly above `0.60` after absorbing the contrasting cases from dropped `refute_or_reject`.
- **Remaining 2 sub-`0.60` roles:** `provide_background_or_context` ticked up slightly (`0.4874` → `0.5089`) but Reader A still assigns it at `31.43 %` vs Reader B's `16.75 %` (`200` `A_only` vs `23` `B_only`, led by `70` sentences labelled `provide_background_or_context` by A and `report_finding_or_observation` by B); `define_or_classify` (`0.5401`) shows the reverse asymmetry (`A = 3.07 %` vs `B = 7.30 %`, `2` `A_only` vs `53` `B_only`, routed by A mostly to `provide_background_or_context` (`24`) and `explain_mechanism_or_cause` (`15`)).

---

## 4. Per-mark reliability (all 9 marks, `n_both = 1,199`–`1,212`)

| # | Mark | `n_both` | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | `unsure (A/B)` | MV-63 `kappa` | MV-64 `kappa` | MV-67 `kappa` | 95 % CI (14-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `hedged` *(v2 calibrated)* | `1,200` | `0.1250` | `0.0784` | `0.1017` | `95` | `55 / 0` | `2 / 0` | `0.5877` | `0.7042` | **`0.7514`** | `[0.6919, 0.8154]` | **PASS** (`+0.0472`) |
| 2 | `boosted` *(v3 calibrated)* | `1,200` | `0.0283` | `0.0140` | `0.0212` | `15` | `19 / 2` | `2 / 0` | `0.7096` | `0.5079` | `0.5803` | `[0.4035, 0.6656]` | fail (borderline, `+0.0724`) |
| 3 | `cites_source` | `1,211` | `0.1668` | `0.1015` | `0.1341` | `119` | `83 / 4` | `1 / 0` | `0.6041` | `0.6029` | **`0.6936`** | `[0.5808, 0.7816]` | **PASS** (`+0.0907`) |
| 4 | `quantified` | `1,211` | `0.1817` | `0.1378` | `0.1597` | `161` | `59 / 6` | `1 / 0` | `0.9017` | `0.7662` | **`0.8008`** | `[0.7064, 0.8785]` | **PASS** (`+0.0346`) |
| 5 | `evaluative` | `1,199` | `0.2633` | `0.1577` | `0.2105` | `177` | `139 / 13` | `2 / 0` | `0.6886` | `0.6303` | **`0.6255`** | `[0.5192, 0.6906]` | **PASS** |
| 6 | `comparative_or_contrastive` *(v2 calibrated)* | `1,212` | `0.0990` | `0.0495` | `0.0743` | `59` | `61 / 1` | `0 / 0` | `0.4843` | `0.6280` | **`0.6312`** | `[0.5677, 0.6911]` | **PASS** |
| 7 | `scope_or_limitation` *(v3 calibrated)* | `1,202` | `0.0349` | `0.0099` | `0.0224` | `11` | `31 / 1` | `0 / 0` | `0.5618` | `0.5207` | `0.3981` | `[0.1872, 0.5880]` | fail (`-0.1226`) |
| 8 | `causal_or_explanatory` | `1,201` | `0.2531` | `0.1898` | `0.2214` | `209` | `95 / 21` | `1 / 0` | `0.7279` | `0.6805` | **`0.7222`** | `[0.6726, 0.7732]` | **PASS** (`+0.0417`) |
| 9 | `signposting_or_metadiscourse` | `1,202` | `0.0807` | `0.0594` | `0.0701` | `67` | `30 / 5` | `0 / 0` | `0.8870` | `0.6190` | **`0.7776`** | `[0.6916, 0.8703]` | **PASS** (`+0.1586`) |

### 4.1 Positive-Threshold Calibration & `boosted` vs `evaluative` overlap

- **All 7 MV-64 passing marks held and strengthened (`7/9` pass):** `quantified` (`0.8008`), `signposting_or_metadiscourse` (`0.7776`), `hedged` (`0.7514`), `causal_or_explanatory` (`0.7222`), `cites_source` (`0.6936`), `comparative_or_contrastive` (`0.6312`), and `evaluative` (`0.6255`). Four marks (`hedged`, `quantified`, `causal_or_explanatory`, `signposting_or_metadiscourse`) have their entire 95 % CI lower bound above `0.67`.
- **`boosted` *(v3 calibrated)*:** Jumped **`+0.0724`** (`0.5079` → `0.5803`, borderline just `0.0197` below `0.60`), narrowing Reader A's over-flagging from `2.63x` to `2.02x` (`A = 2.83 %` vs `B = 1.40 %`). `P(evaluative=yes | boosted=yes)` was `12/34 = 35.29 %` (Reader A) and `5/17 = 29.41 %` (Reader B) — still below MV-42's `40.38 %` (M) / `38.10 %` (D).
- **`scope_or_limitation` *(v3 calibrated)*:** The stricter v3 exclusion rule compressed both readers' positive rates (`A = 7.87 % → 3.49 %`, `B = 3.85 % → 0.99 %`), but compressed Reader B much harder (`3.53x` rate shift, only `11` `both_yes` vs `31` `A_only`), lowering kappa from `0.5207` to `0.3981`.

---

## 5. Relabel self-agreement (`10 %` sample, bar `>= 0.85`)

| Task | Reader A (`c0.gemma-26b`) | Reader B (`c2.qwen3.8-27b-hq`) |
| --- | --- | --- |
| `roles` (`n = 113`) | `0.9646` (`109/113`) | `1.0000` (`113/113`) |
| `mark 1` (`hedged`, `n = 125`) | `1.0000` (`125/125`) | `1.0000` (`125/125`) |
| `mark 2` (`boosted`, `n = 122`) | `1.0000` (`122/122`) | `1.0000` (`122/122`) |
| `mark 3` (`cites_source`, `n = 127`) | `1.0000` (`127/127`) | `1.0000` (`127/127`) |
| `mark 4` (`quantified`, `n = 139`) | `1.0000` (`139/139`) | `1.0000` (`139/139`) |
| `mark 5` (`evaluative`, `n = 123`) | `1.0000` (`123/123`) | `1.0000` (`123/123`) |
| `mark 6` (`comparative_or_contrastive`, `n = 109`) | `1.0000` (`109/109`) | `1.0000` (`109/109`) |
| `mark 7` (`scope_or_limitation`, `n = 114`) | `1.0000` (`114/114`) | `1.0000` (`114/114`) |
| `mark 8` (`causal_or_explanatory`, `n = 122`) | `0.9918` (`121/122`) | `1.0000` (`122/122`) |
| `mark 9` (`signposting_or_metadiscourse`, `n = 120`) | `0.9750` (`117/120`) | `1.0000` (`120/120`) |
| **Micro overall (`n = 1,214`)** | **`0.9934` (`1,206/1,214`, `0` unans.)** | **`1.0000` (`1,214/1,214`, `0` unans.)** |

---

## 6. Execution, F1 chunk status counts, leases, D-089 unloads, and SHA-256 manifest

All runs executed at clean green commit `c27655b6152ad70ad9822b2f03c3d094a0599505` with `0.00` USD cloud spend:

| Stage / Reader | `gq` lease ID (recorded in journal) | `ok` | `partial` (F1) | `error` | Unanswered sents | `cut` (`length`) | Max prompt bytes / tokens | Wall / elapsed | D-089 unload lease & outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reader A (`c0.gemma-26b`) | `9843e19eb1` | `1,624` | `0` | `6` | `60` | `0` (`1,630` `stop`) | `50,571` B / `10,953` tok | `1,234.86 s` (`23m` of `60m`) | `39155dbabc` — `OK`, `exit 0` |
| Reader B (`c2.qwen3.8-27b-hq`) | `7a7f1cd574` | `1,628` | `1` | `1` | `7` | `0` (`1,630` `stop`) | `50,571` B / `10,634` tok | `3,006.24 s` (`53m` of `90m`) | `338f558c6b` — `OK`, `exit 0` |
| Report (`cpu:4`, threads `4`) | `38f72a7d0e` | — | — | — | — | — | — | `< 10 s` | n/a |

- **F1 strict `ok` / `partial` / `error` breakdown (never promoted to `ok`):**
  - **Reader A (`1,624` `ok`, `0` `partial`, `6` `error`, `1,642` total attempts, `60` unanswered mark cells, `0` unanswered role sentences):** all `6` `status="error"` chunks occurred on job index `24` (`incomplete_parse:10/10` after `MAX_PARSE_ATTEMPTS = 3` deterministic attempts, `finish_reason="stop"`) across `label:mark 1`, `label:mark 2`, `label:mark 5`, `label:mark 7`, `label:mark 8`, and `label:mark 9`.
  - **Reader B (`1,628` `ok`, `1` `partial`, `1` `error`, `1,634` total attempts, `7` unanswered cells):** `1` `status="error"` chunk (`label:roles:54`, `incomplete_parse:6/6` after `3` attempts, `finish_reason="stop"`) and `1` `status="partial"` chunk (`label:mark 5:28`, `incomplete_parse:1/9` after `3` attempts, `finish_reason="stop"`).
- **Context-window check:** Largest role prompt was `50,571` bytes (`10,953` tokens on A, `10,634` tokens on B); `0` responses hit `finish_reason="length"` (`cut_count = 0` on both readers; `1,630/1,630` `finish_reason="stop"`).
- **Lease recording verification:** Both `requests-A.jsonl` (`lease_ids: ["9843e19eb1"]`) and `requests-B.jsonl` (`lease_ids: ["7a7f1cd574"]`) recorded non-null `gq` lease IDs via `os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")`.

### 6.1 Pinned Step 1 freeze & preregistration inputs (verified before every stage)

- `experiments/preregistration/d112_v3_expanded_scheme.json`: `8623d3a65d4ef0ba3a9cd227532192f36761abf2b9ef3254d8a5c5e017af68b2`
- `output/moves/mv67-r313/scheme.json`: `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b`
- `output/moves/mv67-r313/config.json`: `61f72d0911b95083eab7845a4038448409e42ef0782720dcdf34ff26a5abf0d3`
- `output/moves/mv67-r313/sections.jsonl`: `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2`
- `output/moves/mv67-r313/run/plan.json`: `f44620d859894728e99608b8cfec7a03efdf5a7906f716be558dbff5f679612e`
- `output/moves/mv67-r313/freeze.json`: `7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a`

### 6.2 Private Step 2 outputs (`output/moves/mv67-r313/run/`)

- `requests-A.jsonl`: `1f972cc1ec3334eb93ef133870eb261fa92cbc9c90e69fbc47aba64c1768126e`
- `requests-B.jsonl`: `5f54d1455c71c463892bf0687e897d78525cfb196b01f48f48432d2b01b62abe`
- `table.jsonl`: `dea9631c5559f90007ca6459fe2bd221c0a0c732cb944ddd081586ea47ce1023`
- `report.json`: `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000`

---

## 7. Next steps & residuals

1. **D-023 clean-room audit** is required before any figure here is treated as audited evidence or published to `embed-write-log` (D-111).
2. **Residuals:**
   - **Remaining cross-reader asymmetries:** `provide_background_or_context` (`0.5089`, `A = 31.43 %` vs `B = 16.75 %`) and `define_or_classify` (`0.5401`, `A = 3.07 %` vs `B = 7.30 %`) are the only two roles below `0.60`. On marks, `boosted` rose to `0.5803` (borderline), while `scope_or_limitation` dropped to `0.3981` because the stricter v3 exclusion rule drove Reader B's positive rate down to `0.99 %` (`11` `both_yes` vs `31` `A_only`).
   - **Unanswered chunks (`7` full-error + `1` partial across `3,260` total jobs):** Reader A had `6` deterministic `incomplete_parse:10/10` chunks on job index `24` (marks 1, 2, 5, 7, 8, 9; `0` unanswered role sentences), and Reader B had `1` `incomplete_parse:6/6` role chunk (`label:roles:54`) and `1` `incomplete_parse:1/9` mark chunk (`label:mark 5:28`). All were retried `MAX_PARSE_ATTEMPTS = 3` times, cleanly excluded from `n_both`, and tracked separately under F1.
   - **Pre-load `max_model_len` probe:** `probe_model` ran before the first chat request triggered lazy model loading on llama-swap, so `max_model_len` logged `null` in the journal headers; however, `finish_reason="stop"` held on `1,630/1,630` requests for both readers (`0` `cut` / `length` responses, max prompt `10,953` tokens on A and `10,634` tokens on B).
