# MV-63 Part B (D-112) · Strengthened Expanded Stage 1 Scheme Results

**Status:** MV-63 Part B complete (R313/A353, 2026-12-15; `0.00` USD cloud spend; two independent local 3090 readers on `c0` and `c2`).
**Basis & authority:** **LLM-built, unaudited until D-023 clean-room audit; zero expert/operator judgment; decides nothing for MV-33, MV-43, or MV-44.** All figures come from two local language models (`c0.gemma-26b` vs `c2.qwen3.8-27b-hq`) labelling the frozen MV-63 Part A disjoint reverse-tail slice (`69` sections, `69` stretches, `801` sentences across `4` documents and `2` areas; `0` overlap with MV-33, MV-40 test half / MV-42, MV-43, MV-40/MV-56 drawn stretches, or MV-51/MV-37 sections).
**Privacy:** Zero private corpus text, zero document IDs or titles, and zero secrets appear in this report. The 10 role names and 9 mark names are public synthetic engineering artifacts from `experiments/d112_expanded_scheme.py`.
**Bootstrap caveat (D-034 review Nit 6):** All 95 % confidence intervals use `1,000` whole-document bootstrap resamples (fixed seed `63001`) over `4` documents; 4-document whole-document bootstrap intervals are discrete and coarse.

---

## 1. Headline outcomes vs MV-42 and frozen targets

| Metric | MV-42 baseline (cloud M vs D) | MV-63 Part B target | MV-63 Part B observed (`c0.gemma-26b` vs `c2.qwen3.8-27b-hq`) | Target status |
| --- | --- | --- | --- | --- |
| `outside` (`other`) share | `43.5 %`–`56.1 %` | `<= 25.0 %` | **`1.47 %`** (`A = 1.41 %`, `B = 1.53 %`; 95 % CI `[0.20 %, 4.12 %]`) | **PASS** (`+42.0` to `+54.6` pp coverage gain) |
| Both readers assign a named role | `39.86 %` (set 2, 5 passing roles) | — | **`98.08 %`** (`767 / 782` compared) | — |
| Overall multi-class role Cohen's `kappa` | — | — | **`0.6107`** (95 % CI `[0.5706, 0.6516]`, `n_both = 782`) | — |
| Roles passing `kappa >= 0.60` | `5 / 14` (after revision) | `kappa >= 0.60` | **`7 / 10`** (1 borderline at `0.5805`) | `7/10` pass |
| Marks passing `kappa >= 0.60` | `4 / 5` (`boosted` dropped) | `kappa >= 0.60` | **`6 / 9`** (1 borderline at `0.5877`) | `6/9` pass |
| `boosted` mark `kappa` (MV-42 repair) | `0.4428` (set 1) → `0.3621` (set 2) | `kappa >= 0.60` | **`0.7096`** (95 % CI `[0.3304, 0.8348]`) | **PASS** (`+0.3475` over MV-42 set 2) |
| Relabel self-agreement (`10 %` sample) | — | `>= 85.0 %` | **A: `98.89 %`** (`800/809`), **B: `99.88 %`** (`808/809`) | **PASS** (`10/10` tasks hold for both) |

---

## 2. `outside` (`other`) decomposition & coverage gain

Evaluated on `n_both = 782` sentences with role answers from both readers (`19` sentences unanswered by Reader B across `2` parse-error chunks; `0` unanswered by Reader A):

- **Both assigned a named role (roles 1–10):** `767 / 782` (`98.08 %`).
- **Symmetric `outside` (`both_other`):** `8 / 782` (`1.02 %`).
- **Asymmetric `outside`:** `7 / 782` (`0.90 %`) — `3` `A=other / B=role` and `4` `A=role / B=other`.
- **Per-reader `outside` share:** Reader A `1.41 %` (`11/782`), Reader B `1.53 %` (`12/782`), mean `1.47 %` (95 % CI `[0.20 %, 4.12 %]`, `0` bootstrap resamples left out).
- **Coverage gain vs MV-42 (`43.5 %`–`56.1 %`):** **`+42.03` pp** vs MV-42's lower bound (`43.5 %`) and **`+54.63` pp** vs MV-42's upper bound (`56.1 %`).

---

## 3. Per-role reliability (all 10 roles, `n_both = 782`)

| # | Role | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | Cohen's `kappa` | 95 % CI (4-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `propose_or_recommend` | `0.0793` | `0.1036` | `0.0914` | `58` | `4 / 23` | **`0.7926`** | `[0.6933, 0.8720]` | **PASS** |
| 2 | `state_limitation_or_caveat` | `0.0396` | `0.0691` | `0.0543` | `27` | `4 / 27` | **`0.6160`** | `[0.4402, 0.7984]` | **PASS** |
| 3 | `refute_or_reject` | `0.0166` | `0.0128` | `0.0147` | `7` | `6 / 3` | **`0.6030`** | `[0.4384, 1.0000]` (`2` left out) | **PASS** |
| 4 | `compare_or_contrast` | `0.0230` | `0.0179` | `0.0205` | `11` | `7 / 3` | **`0.6811`** | `[0.3898, 1.0000]` | **PASS** |
| 5 | `define_or_classify` | `0.0435` | `0.0563` | `0.0499` | `27` | `7 / 17` | **`0.6764`** | `[0.2877, 0.8817]` | **PASS** |
| 6 | `state_assumption_or_premise` | `0.0013` | `0.0064` | `0.0038` | `1` | `0 / 4` | `0.3319` | `[0.0000, 0.6661]` (`60` left out) | fail (very rare) |
| 7 | `describe_method_or_procedure` | `0.1087` | `0.1688` | `0.1387` | `69` | `16 / 63` | `0.5805` | `[0.4552, 0.6753]` | fail (borderline) |
| 8 | `report_finding_or_observation` | `0.2506` | `0.3504` | `0.3005` | `176` | `20 / 98` | **`0.6453`** | `[0.5603, 0.7187]` | **PASS** |
| 9 | `explain_mechanism_or_cause` | `0.1522` | `0.1023` | `0.1272` | `71` | `48 / 9` | **`0.6736`** | `[0.6003, 0.7603]` | **PASS** |
| 10 | `provide_background_or_context` | `0.2711` | `0.0972` | `0.1841` | `72` | `140 / 4` | `0.4165` | `[0.3718, 0.4748]` | fail (asymmetric) |

### 3.1 Top cross-reader role confusion pairs (top 10 off-diagonal)

| Rank | Role 1 | Role 2 | Total | `A=Role 1, B=Role 2` | `A=Role 2, B=Role 1` |
| --- | --- | --- | --- | --- | --- |
| 1 | `report_finding_or_observation` | `provide_background_or_context` | `46` | `1` | `45` |
| 2 | `describe_method_or_procedure` | `provide_background_or_context` | `42` | `0` | `42` |
| 3 | `report_finding_or_observation` | `explain_mechanism_or_cause` | `28` | `1` | `27` |
| 4 | `describe_method_or_procedure` | `report_finding_or_observation` | `21` | `14` | `7` |
| 5 | `propose_or_recommend` | `provide_background_or_context` | `16` | `2` | `14` |
| 6 | `define_or_classify` | `provide_background_or_context` | `13` | `0` | `13` |
| 7 | `state_limitation_or_caveat` | `provide_background_or_context` | `10` | `0` | `10` |
| 8 | `define_or_classify` | `describe_method_or_procedure` | `9` | `7` | `2` |
| 9 | `explain_mechanism_or_cause` | `provide_background_or_context` | `9` | `1` | `8` |
| 10 | `state_limitation_or_caveat` | `explain_mechanism_or_cause` | `8` | `0` | `8` |

**Key structural diagnostic:** `provide_background_or_context` (role 10) accounts for 5 of the top 7 confusion pairs with near-100 % one-sided asymmetry (`A=provide_background_or_context` vs `B=report_finding_or_observation` `45:1`, `B=describe_method_or_procedure` `42:0`, `B=propose_or_recommend` `14:2`, `B=define_or_classify` `13:0`, `B=state_limitation_or_caveat` `10:0`). Reader A (`c0.gemma-26b`) placed `27.11 %` of sentences into role 10 vs `9.72 %` for Reader B (`c2.qwen3.8-27b-hq`), which directly pulled `describe_method_or_procedure` (`0.5805`) just below `0.60`. Meanwhile, `state_assumption_or_premise` occurred on only `0.38 %` of sentences (`1` `both_yes`, `4` `B_only`), making it too rare in this 4-document slice for stable kappa estimation.

---

## 4. Per-mark reliability (all 9 marks, `n_both = 800`–`801`)

| # | Mark | `n_both` | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | `unsure (A/B)` | Cohen's `kappa` | 95 % CI (4-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `hedged` | `801` | `0.0936` | `0.0524` | `0.0730` | `36` | `39 / 6` | `0 / 0` | `0.5877` | `[0.4250, 0.7075]` | fail (borderline) |
| 2 | `boosted` | `801` | `0.0225` | `0.0125` | `0.0175` | `10` | `8 / 0` | `0 / 0` | **`0.7096`** | `[0.3304, 0.8348]` | **PASS** |
| 3 | `cites_source` | `801` | `0.1835` | `0.0986` | `0.1411` | `74` | `73 / 5` | `0 / 0` | **`0.6041`** | `[0.5129, 0.6593]` | **PASS** |
| 4 | `quantified` | `801` | `0.1998` | `0.1748` | `0.1873` | `138` | `22 / 2` | `0 / 0` | **`0.9017`** | `[0.8735, 0.9322]` | **PASS** |
| 5 | `evaluative` | `801` | `0.3208` | `0.2122` | `0.2665` | `164` | `93 / 6` | `0 / 0` | **`0.6886`** | `[0.6338, 0.7255]` | **PASS** |
| 6 | `comparative_or_contrastive` | `801` | `0.1573` | `0.0637` | `0.1105` | `47` | `79 / 4` | `0 / 0` | `0.4843` | `[0.4498, 0.5378]` | fail |
| 7 | `scope_or_limitation` | `800` | `0.1437` | `0.0824` | `0.1131` | `55` | `60 / 11` | `1 / 0` | `0.5618` | `[0.4678, 0.6223]` | fail |
| 8 | `causal_or_explanatory` | `800` | `0.2725` | `0.1985` | `0.2355` | `149` | `69 / 10` | `1 / 0` | **`0.7279`** | `[0.6579, 0.8012]` | **PASS** |
| 9 | `signposting_or_metadiscourse` | `801` | `0.0637` | `0.0537` | `0.0587` | `42` | `9 / 1` | `0 / 0` | **`0.8870`** | `[0.5954, 0.9881]` | **PASS** |

### 4.1 `boosted` repair & `boosted` vs `evaluative` overlap

- **`boosted` kappa:** rose from `0.4428` (MV-42 set 1) and `0.3621` (MV-42 set 2, dropped) to **`0.7096`** (`both_yes = 10`, `A_only = 8`, `B_only = 0`, `unsure = 0/0`).
- **Prevalence tightened:** `2.25 %` (A) / `1.25 %` (B) vs `9.03 %` (M) / `3.90 %` (D) in MV-42 set 2, eliminating the `2.32x` cross-reader inflation that broke MV-42.
- **Co-occurrence with `evaluative`:** `P(evaluative=yes | boosted=yes)` is `12/18 = 66.67 %` for Reader A and `5/10 = 50.00 %` for Reader B (vs MV-42 set 1's `40.38 %` M / `38.10 %` D), while `evaluative` independently reached `kappa = 0.6886` (`257` A, `170` B). Both readers kept `boosted` narrowly restricted to explicit epistemic-certainty boosters even when those sentences also carried evaluative language.
- **Cross-mark threshold bias:** On all 9 marks, Reader A (`c0.gemma-26b`) had a systematically higher positive rate than Reader B (`c2.qwen3.8-27b-hq`), most pronounced on `comparative_or_contrastive` (`15.73 %` vs `6.37 %`, `kappa = 0.4843`), `cites_source` (`18.35 %` vs `9.86 %`), and `hedged` (`9.36 %` vs `5.24 %`).

---

## 5. Relabel self-agreement (`10 %` sample, bar `>= 0.85`)

| Task | Reader A (`c0.gemma-26b`) | Reader B (`c2.qwen3.8-27b-hq`) |
| --- | --- | --- |
| `roles` (`n = 67`) | `1.0000` (`67/67`) | `1.0000` (`67/67`) |
| `mark 1` (`hedged`, `n = 76`) | `0.9868` (`75/76`) | `1.0000` (`76/76`) |
| `mark 2` (`boosted`, `n = 72`) | `1.0000` (`72/72`) | `1.0000` (`72/72`) |
| `mark 3` (`cites_source`, `n = 87`) | `1.0000` (`87/87`) | `1.0000` (`87/87`) |
| `mark 4` (`quantified`, `n = 82`) | `0.9756` (`80/82`) | `1.0000` (`82/82`) |
| `mark 5` (`evaluative`, `n = 85`) | `0.9882` (`84/85`) | `0.9882` (`84/85`) |
| `mark 6` (`comparative_or_contrastive`, `n = 83`) | `0.9880` (`82/83`) | `1.0000` (`83/83`) |
| `mark 7` (`scope_or_limitation`, `n = 95`) | `0.9684` (`92/95`) | `1.0000` (`95/95`) |
| `mark 8` (`causal_or_explanatory`, `n = 86`) | `0.9884` (`85/86`) | `1.0000` (`86/86`) |
| `mark 9` (`signposting_or_metadiscourse`, `n = 76`) | `1.0000` (`76/76`) | `1.0000` (`76/76`) |
| **Micro overall (`n = 809`)** | **`0.9889` (`800/809`, `0` unanswered)** | **`0.9988` (`808/809`, `0` unanswered)** |

---

## 6. Execution, leases, unloads, and artifact hashes

All runs executed at clean green commit `11729fdb22d3a6539010e56a1226d1f07d7c507b` with `0.00` USD cloud spend:

- **Reader B (`c2.qwen3.8-27b-hq` on `c2`):**
  - Label lease: `6455b60a6b` (revised to `--remaining 45m` after ~50 requests); `1,168 / 1,170` jobs `ok`, `2` parse-error jobs (`19` unanswered sentences across `label:roles`), `1,176` total attempts, `2,036.9 s` elapsed (`36m 32s` wall including model load).
  - Upstream model context confirmed while loaded: `max_model_len = 32768` (`/upstream/c2.qwen3.8-27b-hq/v1/models`; longest prompt `31,991` bytes).
  - D-089 unload lease: `c8f6213bb8` — unloaded cleanly (`OK`, `exit 0`).
- **Reader A (`c0.gemma-26b` on `c0`):**
  - Label lease: `76b6ecce03` (revised to `--remaining 15m` at 520/1,170); `1,170 / 1,170` jobs `ok`, `0` errors, `0` unanswered sentences, `1,170` total attempts, `931.38 s` elapsed after load.
  - Upstream model context confirmed while loaded: `max_model_len = 65536` (`/upstream/c0.gemma-26b/v1/models`).
  - D-089 unload lease: `f5d48ea5ee` — `left loaded: 2 leases name c0.gemma-26b` (`exit 0`, preserved for concurrent active `c0.gemma-26b` lease per D-089).
- **Report (`experiments/d112_part_b.py report`):**
  - Lease: `7b223df212` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`).
- **Pinned Part A freeze inputs (verified before every stage):**
  - `output/moves/mv63-r313/run/plan.json`: `dcd6c0ef67d2487fc1a99d7468100dd0534d41f959c57d26521d0bd2b36dfdcf`
  - `output/moves/mv63-r313/scheme.json`: `643efefafed614e8099483204fa78917c3f493d4e500c54325c4bc19286310e8`
  - `output/moves/mv63-r313/config.json`: `ce227807471eef05a6dd1ea5873c5d171455610839cd580a36c6f9624137d140`
  - `output/moves/mv63-r313/sections.jsonl`: `7b2810a6a41308ea64b2db05070e8662a95ccbc38688291c2beeadd81c4081d6`
  - `output/moves/mv63-r313/freeze.json`: `280ad29ca0bdb24c6eabd81b67e0ed82fc7987867fc9d6a4e46b8b8e3fb25917`
- **Private Part B outputs (`output/moves/mv63-r313/run/`):**
  - `requests-A.jsonl`: `7d33a4e7dbcea55f9f48186ba80879f8cd9291486210639f91dde7a2e216c58d`
  - `requests-B.jsonl`: `c2d425df62303b7f6c176fcc1fbf1ea42841e245a5ad91d42981a32fa0849d92`
  - `table.jsonl`: `d6408b59d393e7fcfb170dcc28705b762eaa8a472898f6ce2dd56d564fc7ff4c`
  - `report.json`: `88c25fb7a16d34f8635491cc6454df809ce96d36ed981d724d61f61e42698e31`

---

## 7. Next steps & residuals

1. **D-023 clean-room audit** is required before any figure here is treated as audited evidence or published to `embed-write-log` (D-111).
2. **Residuals to carry into operator/MV-44 review:**
   - Tightening `provide_background_or_context` vs `report_finding_or_observation` / `describe_method_or_procedure` (which drove 88 of the top disagreements) would likely lift `describe_method_or_procedure` (`0.5805`) above `0.60` as well.
   - `state_assumption_or_premise` (`0.38 %` prevalence) may be too rare as a standalone Stage 1 role on this domain slice.
   - Cross-reader mark threshold calibration (`A` consistently higher than `B` across all 9 marks) is the main driver of sub-`0.60` kappas on `hedged` (`0.5877`), `scope_or_limitation` (`0.5618`), and `comparative_or_contrastive` (`0.4843`).
   - `2` role chunks (`19` sentences) on Reader B returned unparseable replies across all 3 attempts (`99.83 %` job completion); `max_model_len` was queried before initial model load in the journal header (`null`) and confirmed directly from `/upstream/<alias>/v1/models` once loaded (`32768` for `c2.qwen3.8-27b-hq`, `65536` for `c0.gemma-26b`).
