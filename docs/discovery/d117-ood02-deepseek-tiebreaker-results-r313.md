# OOD-02 Step 2 Results: D-117 Track 1 Blinded Cloud DeepSeek 3rd-Judge Tie-Breaker on Public OOD-01 Disagreements (R313)

- **Row / Decision:** `OOD-02` Step 2 (`D-117`, `D-116`, `D-115`, `D-110`, `D-034`, `D-094`, `D-069`, `D-081`, Invariant `I9`).
- **Base SHA / Step-1 Freeze:** `1276c4ab6749527c7b717b4db804f7933deae500` (`PR #1597`; strictly read-only on frozen Step-1 code `experiments/d117_ood02_deepseek_tiebreaker.py` and preregistration `experiments/preregistration/d117_ood02_deepseek_tiebreaker.json`).
- **Authority & Provisional Disclaimer (`D-117`, `D-115`, `D-110`, `I9`):** Strictly **LLM-built / provisional** blinded cloud DeepSeek (`deepseek-v4-pro`) 3rd-judge tie-breaker on verified public `OOD-01` documents (`40` permissive-license `arXiv` papers + US public-domain `Project Gutenberg` non-fiction prose under `/work/embed-write/output/public-ood-eval/`). Carries **`0` expert/operator judgment**, is **NOT a gate pass**, is **NOT** the `MV-46` final operator-edited scheme, and **decides nothing** for `MV-33`, `MV-43`, `MV-44`, or `MV-46`. Zero private corpus text, document IDs, section IDs, paths, or secrets appear anywhere in this report or were transmitted to any cloud API (`i9_violations = 0`).
- **Headline Pre-Registered Outcome:** **`run_integrity_verdict = invalid_run`** (all three downstream verdicts = **`blocked_by_invalid_run`**). Four of five integrity criteria passed (`adjudication_coverage = 0.985000 >= 0.98`, `relabel_mark_exact = 0.957447 >= 0.95`, `actual_spend_usd = $1.869818 <= $6.00`, `i9_violations = 0`), but `10%` intra-judge role relabel exactness was **`relabel_role_exact = 0.806667`** (`121/150`), below the pre-registered `>= 0.88` floor. All downstream metrics below are reported strictly as **exploratory / diagnostic** observations under `blocked_by_invalid_run`.

---

## 1. Verbatim Pre-Registered 4-Axis Verdicts (`results.json`)

| Verdict Axis | Verbatim Pre-Registered Outcome | Gate / Basis |
| --- | --- | --- |
| `run_integrity_verdict` | **`invalid_run`** | `relabel_role_exact = 0.806667 < 0.88` (failed); `adjudication_coverage = 0.985000 >= 0.98`, `relabel_mark_exact = 0.957447 >= 0.95`, `actual_spend_usd = 1.869818 <= 6.0`, `i9_violations = 0` (passed) |
| `scope_or_limitation_disposition_verdict` | **`blocked_by_invalid_run`** | Fail-closed cascade from `run_integrity_verdict = invalid_run` |
| `epistemic_certainty_calibration_verdict` | **`blocked_by_invalid_run`** | Fail-closed cascade from `run_integrity_verdict = invalid_run` |
| `role_tiebreaker_diagnosis_verdict` | **`blocked_by_invalid_run`** | Fail-closed cascade from `run_integrity_verdict = invalid_run` |

---

## 2. Cloud Spend, Token/Cache Telemetry, & Smoke Check (`D-094`)

All values exact against `/work/embed-write/output/public-ood-tiebreaker/adjudicate_summary.json` and `results.json`:

| Telemetry Field | Value | Notes |
| --- | ---: | --- |
| `model` | `deepseek-v4-pro` | Primary Track 1 model |
| `requests_sent` | `662` | `6` smoke + `656` batches (`fallback_estimated_requests = 0`) |
| `prompt_tokens` | `1,560,551` | Total input tokens across `662` requests |
| `cached_tokens` | `739,072` | `47.36%` prompt cache hit rate |
| `completion_tokens` | `190,138` | Total output tokens across `662` requests |
| `actual_spend_usd` | **`$1.869818`** | Frozen estimate `$4.000000`; hard run cap `$6.000000` (`budget_halted = false`) |
| Prior cumulative DeepSeek spend | `$1.540000` | `MV-40`, `MV-56`, `MV-42` |
| **Updated cumulative DeepSeek spend** | **`$3.409818`** | `$1.54 + $1.869818` vs `$48.00` cumulative hard ceiling (`7.10%` of ceiling) |
| `smoke_passed` | `true` | Roles `9/9` (`1.0000`), Marks `10/10` (`1.0000`) |
| `journals.roles` | `300 / 300 ok` | `0` partial, `0` error |
| `journals.marks` | `197 / 198 ok` | `1` partial (`mark_0086`: `1` item rejected by `lim_rule_contradiction`), `0` error |
| `journals.relabel_roles` | `113 / 113 ok` | `0` partial, `0` error |
| `journals.relabel_marks` | `45 / 45 ok` | `0` partial, `0` error |

---

## 3. Adjudication Coverage & `10%` Intra-Judge Relabel Stability

| Integrity / Relabel Metric | Value | Threshold / Detail |
| --- | ---: | --- |
| `adjudication_coverage` | `0.985000` | `>= 0.98` (pass; `min(coverage_roles, coverage_scope, coverage_ec)`) |
| `coverage_roles` | `1.000000` | `1,500 / 1,500` role targets adjudicated |
| `coverage_scope` | `0.993333` | `298 / 300` (eval coverage metric; `299 / 300` parsed in journal) |
| `coverage_ec` | `0.985000` | `197 / 200` (eval coverage metric; `200 / 200` parsed in journal) |
| `relabel_role_exact` | **`0.806667`** | **`< 0.88` (FAILED integrity gate)**: `121 / 150` exact (overall role relabel $\kappa = 0.775935$) |
| `relabel_mark_exact` | `0.957447` | `>= 0.95` (pass): `45 / 47` joint exact across all 3 mark fields |
| `relabel_kappa_ds_flags_limitation` | `0.656934` | `46 / 47` (`0.978723`) exact on `flags_limitation` |
| `relabel_kappa_ds_scope_bounded` | `1.000000` | `47 / 47` (`1.000000`) exact on `scope_bounded` |
| `relabel_kappa_ds_epistemic_certainty` | `0.000000` | `46 / 47` (`0.978723`) exact; $\kappa = 0$ due to `0` positives in one pass (`1` flip out of `47`) |
| `i9_violations` | `0` | Verified public `OOD-01` text only (`40` docs) |

**Diagnostic stratification of `relabel_role_exact` (`n = 150`):**
- Teachers-agreed subset (`n = 78`): `66 / 78` = `0.846154` ($\kappa = 0.823895$).
- Teachers-disagreed subset (`n = 72`): `55 / 72` = `0.763889` ($\kappa = 0.713885$).

Because the `1,500`-sentence role sample is heavily enriched for dual-teacher boundary disagreements (`1,151 / 1,500 = 76.7%`), even a strong cloud judge (`deepseek-v4-pro`) exhibits `19.3%` self-flip rate across freshly shuffled section batches, tripping the pre-registered `0.88` integrity floor.

---

## 4. Exploratory Diagnostics: `scope_or_limitation` Orthogonal Decomposition (`blocked_by_invalid_run`)

> **Status:** Exploratory / diagnostic only (`scope_or_limitation_disposition_verdict = blocked_by_invalid_run`).

### 4.1 Exact `results.json` Metrics (`2,000`-draw whole-document bootstrap, seed `117100`)

| Metric | Value | 95% Doc-Bootstrap CI |
| --- | ---: | --- |
| `kappa_ipw_ds_or_gemma` | `0.502377` | `[0.415851, 0.585085]` |
| `kappa_ipw_ds_or_qwen` | `0.359215` | — |
| `p_ds_or_yes_given_gemma_only` | `0.571429` | — |
| `p_ds_or_no_given_gemma_only` | `0.428571` | — |
| `relabel_kappa_ds_flags_limitation` | `0.656934` | — |
| `p_ds_flags_lim_yes_given_role_lim_and_both_no` | `0.547619` | — |
| `p_non_lim_role_given_ds_or_yes` | `0.526596` | — |
| `p_non_lim_role_given_ds_flags_lim_yes` | `0.258065` | — |

### 4.2 Orthogonal `2 × 2` Decomposition (`flags_limitation` vs `scope_bounded`, `n = 299` parsed / `300` slice)

| Stratum (`OOD-01` pop `N = 3,322`) | Pop `N` | Sample `n_obs` | `fl=yes, sb=yes` | `fl=yes, sb=no` | `fl=no, sb=yes` | `fl=no, sb=no` | `P(fl=yes)` | `P(sb=yes)` | `P(OR=yes)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scope_both_yes` | `72` | `71` | `20` | `17` | `27` | `7` | `0.5211` | `0.6620` | `0.9014` |
| `scope_gemma_only` | `140` | `140` | `11` | `16` | `53` | `60` | `0.1929` | `0.4571` | `0.5714` |
| `scope_qwen_only` | `26` | `26` | `2` | `4` | `11` | `9` | `0.2308` | `0.5000` | `0.6538` |
| `scope_both_no_role_lim` | `252` | `42` | `2` | `21` | `4` | `15` | `0.5476` | `0.1429` | `0.6429` |
| `scope_both_no_random` | `2,832` | `20` | `0` | `0` | `0` | `20` | `0.0000` | `0.0000` | `0.0000` |
| **Total (unweighted sample)** | **`3,322`** | **`299`** | **`35`** | **`58`** | **`95`** | **`111`** | `0.3110` | `0.4348` | `0.6288` |

**IPW population prevalence on complete `OOD-01` (`N = 3,322`):**
- `flags_limitation = yes`: **`6.28%`** (`0.062770`)
- `scope_bounded = yes`: **`4.84%`** (`0.048363`)
- `OR` (`flags_limitation = yes` or `scope_bounded = yes`): **`9.75%`** (`0.097502`)
- `both_yes`: **`1.36%`** (`0.013631`)

---

## 5. Exploratory Diagnostics: `epistemic_certainty` Calibration & `ec_rule` Consistency (`blocked_by_invalid_run`)

> **Status:** Exploratory / diagnostic only (`epistemic_certainty_calibration_verdict = blocked_by_invalid_run`).

### 5.1 Exact `results.json` Metrics

| Metric | Value |
| --- | ---: |
| `relabel_kappa_ds_epistemic_certainty` | `0.000000` |
| `p_ds_ec_no_given_gemma_only_boosted` | `0.909091` |
| `p_ds_ec_no_given_hard_neg_128` | `1.000000` |
| `p_ds_ec_yes_given_both_yes` | `0.000000` |

### 5.2 Stratum Counts & `ec_rule` Consistency (`n = 200` EC slice; `n = 475` all unique mark targets)

| EC Stratum | `n` | DeepSeek `yes` | DeepSeek `no` |
| --- | ---: | ---: | ---: |
| `ec_both_yes` | `22` | `0` | `22` |
| `ec_gemma_only` | `45` | `4` | `41` |
| `ec_qwen_only` | `5` | `0` | `5` |
| `ec_hard_neg_evaluative` | `64` | `0` | `64` |
| `ec_hard_neg_lexical_trap` | `32` | `0` | `32` |
| `ec_hard_neg_plain` | `32` | `0` | `32` |
| **Total (`ec` slice)** | **`200`** | **`4`** | **`196`** |

- **`ec_rule` consistency:** **`200 / 200` (`100.0%`)** on the EC slice (`475 / 475` across all unique mark targets): every `yes` (`4/4`) cites `explicit_epistemic_booster`, and every `no` (`196/196`) cites an explicit exclusion rule (`plain_declarative_or_routine_proof = 105`, `deontic_or_constraint_must = 48`, `concessive_negated_or_attributed = 24`, `evaluative_merit_or_importance = 8`, `magnitude_or_stat_sig = 6`, `visual_or_manner_clearly = 5`).
- Under the strict D-117 rubric, `deepseek-v4-pro` rejects `100%` (`128/128`) of hard negatives, `90.9%` of Gemma-only boosted cases, and `100%` (`22/22`) of dual-teacher `both_yes` cases, yielding only `4` total `epistemic_certainty = yes` calls across all `475` adjudicated mark targets.

---

## 6. Exploratory Diagnostics: Role Disagreement Tie-Breaker Matrix (`blocked_by_invalid_run`)

> **Status:** Exploratory / diagnostic only (`role_tiebreaker_diagnosis_verdict = blocked_by_invalid_run`).

### 6.1 Exact `results.json` Role Metrics & Super-Domain Breakdown

| Metric | Overall (`OOD-01`) | `stem_arxiv` | `gutenberg_prose` |
| --- | ---: | ---: | ---: |
| `control_role_kappa` (`95%` CI) | `0.745553` (`[0.698328, 0.791236]`) | `0.790423` (`n = 266`) | `0.600233` (`n = 83`) |
| `control_roles_1_4_kappa` | `0.725851` | — | — |
| `top3_qwen_win_rate` | `0.369863` | `0.421053` (`n = 190`) | `0.274510` (`n = 102`) |
| `three_way_split_rate` | `0.202381` | `0.223171` | `0.244713` |
| `mv84_consensus_role_kappa` (`n = 3,058`) | `0.640961` | — | — |

### 6.2 Agreed-Role Controls (`n = 349`: Roles 1–4 vs Roles 5–8)

| Role Group / Role | Agreed `n` | DeepSeek Matches | DeepSeek Differs | Exact Match Rate |
| --- | ---: | ---: | ---: | ---: |
| `propose_or_recommend` (R1) | `42` | `41` | `1` | `97.6%` |
| `state_limitation_or_caveat` (R2) | `40` | `29` | `11` | `72.5%` |
| `compare_or_contrast` (R3) | `48` | `31` | `17` | `64.6%` |
| `define_or_classify` (R4) | `48` | `38` | `10` | `79.2%` |
| **Subtotal Roles 1–4** | **`178`** | **`139`** | **`39`** | **`78.1%`** |
| `describe_method_or_procedure` (R5) | `43` | `34` | `9` | `79.1%` |
| `report_finding_or_observation` (R6) | `40` | `27` | `13` | `67.5%` |
| `explain_mechanism_or_cause` (R7) | `48` | `38` | `10` | `79.2%` |
| `provide_background_or_context` (R8) | `40` | `33` | `7` | `82.5%` |
| **Subtotal Roles 5–8** | **`171`** | **`132`** | **`39`** | **`77.2%`** |
| **All Agreed Controls** | **`349`** | **`271`** | **`78`** | **`77.7%`** |

### 6.3 Role Disagreements Tie-Breaker Summary (`n = 1,151`) & Top 10 `(Gemma, Qwen)` Pairs

Across all `1,151` dual-teacher role disagreements:
- **DeepSeek sides with Qwen:** `537` (`46.7%`)
- **DeepSeek sides with Gemma:** `350` (`30.4%`)
- **Three-way split (DeepSeek picks a 3rd role):** `264` (`22.9%`)

| Gemma (`role_A`) | Qwen (`role_B`) | `n` | DS = Gemma | DS = Qwen | 3-Way Split |
| --- | --- | ---: | ---: | ---: | ---: |
| `provide_background_or_context` | `describe_method_or_procedure` | `126` | `42` (`33.3%`) | `65` (`51.6%`) | `19` (`15.1%`) |
| `provide_background_or_context` | `report_finding_or_observation` | `92` | `56` (`60.9%`) | `17` (`18.5%`) | `19` (`20.7%`) |
| `explain_mechanism_or_cause` | `report_finding_or_observation` | `74` | `27` (`36.5%`) | `26` (`35.1%`) | `21` (`28.4%`) |
| `provide_background_or_context` | `explain_mechanism_or_cause` | `55` | `8` (`14.5%`) | `32` (`58.2%`) | `15` (`27.3%`) |
| `provide_background_or_context` | `define_or_classify` | `50` | `11` (`22.0%`) | `30` (`60.0%`) | `9` (`18.0%`) |
| `explain_mechanism_or_cause` | `state_limitation_or_caveat` | `47` | `20` (`42.6%`) | `16` (`34.0%`) | `11` (`23.4%`) |
| `provide_background_or_context` | `propose_or_recommend` | `44` | `7` (`15.9%`) | `30` (`68.2%`) | `7` (`15.9%`) |
| `compare_or_contrast` | `report_finding_or_observation` | `41` | `10` (`24.4%`) | `18` (`43.9%`) | `13` (`31.7%`) |
| `provide_background_or_context` | `state_limitation_or_caveat` | `38` | `16` (`42.1%`) | `12` (`31.6%`) | `10` (`26.3%`) |
| `provide_background_or_context` | `compare_or_contrast` | `37` | `13` (`35.1%`) | `15` (`40.5%`) | `9` (`24.3%`) |

### 6.4 Exact `8 × 8` Confusion Matrices (`results.json`, rows = DeepSeek, cols = Local Teacher)

Role abbreviations: `R1`=`propose_or_recommend`, `R2`=`state_limitation_or_caveat`, `R3`=`compare_or_contrast`, `R4`=`define_or_classify`, `R5`=`describe_method_or_procedure`, `R6`=`report_finding_or_observation`, `R7`=`explain_mechanism_or_cause`, `R8`=`provide_background_or_context`.

#### `ds_vs_gemma_8x8`

| DeepSeek \ Gemma | `R1` | `R2` | `R3` | `R4` | `R5` | `R6` | `R7` | `R8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1` | `47` | `3` | `7` | `1` | `7` | `6` | `10` | `53` |
| `R2` | `0` | `34` | `9` | `1` | `4` | `7` | `17` | `15` |
| `R3` | `0` | `3` | `49` | `0` | `6` | `19` | `2` | `22` |
| `R4` | `0` | `0` | `6` | `52` | `15` | `23` | `37` | `56` |
| `R5` | `3` | `4` | `5` | `22` | `66` | `31` | `41` | `82` |
| `R6` | `0` | `6` | `32` | `1` | `3` | `63` | `36` | `21` |
| `R7` | `0` | `3` | `11` | `0` | `1` | `20` | `97` | `44` |
| `R8` | `1` | `8` | `20` | `7` | `6` | `41` | `11` | `191` |

#### `ds_vs_qwen_8x8`

| DeepSeek \ Qwen | `R1` | `R2` | `R3` | `R4` | `R5` | `R6` | `R7` | `R8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1` | `90` | `8` | `5` | `3` | `6` | `10` | `9` | `3` |
| `R2` | `2` | `78` | `1` | `1` | `0` | `4` | `1` | `0` |
| `R3` | `0` | `7` | `67` | `2` | `1` | `15` | `7` | `2` |
| `R4` | `1` | `10` | `3` | `138` | `27` | `17` | `10` | `3` |
| `R5` | `7` | `18` | `5` | `24` | `174` | `24` | `8` | `4` |
| `R6` | `1` | `15` | `31` | `3` | `3` | `93` | `11` | `2` |
| `R7` | `3` | `24` | `10` | `2` | `7` | `35` | `90` | `4` |
| `R8` | `10` | `30` | `19` | `12` | `62` | `82` | `9` | `63` |

---

## 7. Provenance: `gq` Leases (`D-069`, `D-081`) & Step-2 Artifact SHA-256 Digests

### 7.1 `gq` Leases & Thread Caps

| Stage | `gq` Lease ID | Claim | Math Thread Cap | Outcome |
| --- | --- | --- | --- | --- |
| Step 1 `freeze` (prior PR #1597) | `4b9e4bef97` | `cpu:2` | `2` (`OPENBLAS`/`OMP`/`MKL`) | `ok=true` |
| Step 2 premise `verify-freeze` | `40ae14c0f5` | `cpu:2` | `2` (`OPENBLAS`/`OMP`/`MKL`) | `ok=true` (`n_documents=40`, `i9_violations=0`) |
| Step 2 Stage 1 `build-batches` | `c24240e511` | `cpu:2` | `2` (`OPENBLAS`/`OMP`/`MKL`) | `ok=true` (`656` batches) |
| Step 2 Stage 2 `adjudicate` (initial worktree `.env` path check) | `0b902768f1` | `cpu:2` | `2` (`OPENBLAS`/`OMP`/`MKL`) | Refused (`0` API calls, `$0.00` USD; `.env` lives in primary repo) |
| Step 2 Stage 2 `adjudicate --model deepseek-v4-pro` | `3c346ea7b4` | `cpu:2` | `2` (`OPENBLAS`/`OMP`/`MKL`) | Exit `0` in `36m47s`, `662` requests, `$1.869818` USD |
| Step 2 Stage 3 `evaluate` | `7c9adcf425` | `cpu:4` | `4` (`OPENBLAS`/`OMP`/`MKL`) | Exit `0`, `results.json` written |

### 7.2 Pinned Artifact SHA-256 Digests (`/work/embed-write/output/public-ood-tiebreaker/`)

| Artifact | SHA-256 |
| --- | --- |
| `freeze.json` | `0e3e70f995f1a6b6b9d5d42aa49f3eb5874f5e6182aaa8e77c2fd02165b2953b` |
| `batches_manifest.json` | `601d92c3945c1a05c505a7fdbcf879fb4d925a7bfe2343a9b246e8ef258a3cc5` |
| `smoke_result.json` | `03e654b4d29b6a9279e5ba958733e3a95eeaca04df114033ca74dcb876388fd1` |
| `adjudicate_roles.jsonl` | `3fafa58caf170fc4e68f5ee4cd799b45924110ca6dbf979f53f65b9f1a22cdfa` |
| `adjudicate_marks.jsonl` | `a7fb89fab3f0b287d2b20cb577f9e40c46f650a842b8e2680e436a818e69cb5a` |
| `relabel_roles.jsonl` | `90b7a573a6f8286087c3fb9fff55e629034638391759b964caf99c6af8bd9a53` |
| `relabel_marks.jsonl` | `7b1fc065b6b27b92105db1f2c9e412961be2acd99af95ae96291b6326d613f9d` |
| `adjudicate_summary.json` | `3d9916d7d4a21af8f69e8ddb572aa3049d4ae43386e2dc141f15ae45974afe60` |
| `results.json` | `59764750d8c36f675a3c945b1e82790c99a28c41e5ef50128c782971bb7cf49f` |
