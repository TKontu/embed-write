# D-206 / D-201 Public-Only ModernBERT-large Training, 3-Arm Ablation, Calibration & Disjoint OOD Evaluation (R313/A824)

> **Basis & Provenance:** Strictly **LLM-built / public-only provisional** (`expert_count = 0`, `cloud_spend_usd = $0.00`). Trained and evaluated exclusively on verified open-license public documents (`CC BY 4.0`, `CC BY-SA 4.0`, `Public Domain (Project Gutenberg)`): `80` training/CV documents (`5,664` dual-teacher labelled sentences across `251` sections / `5,756` frame sentences from `A814` `gemma-26b` + `qwen3.8-27b-hq`) and `40` disjoint OOD evaluation documents (`3,360` sentences across `259` sections; `0` document overlap, `0` disallowed markers, `100%` open-license verified). Zero corpus prose quoted.

## 1. Executive Summary

Following the locked **D-206 Advisory Run #1** specification, we trained and evaluated a public-only `ModernBertForRhetoricalMoves` (`ModernBERT-large` backbone + `HybridSpanPool` `[mean_pool; attn_pool; sep_pool]` + decoupled `role_head` and `mark_head` trunks) across three stages:

1. **Stage A (3-arm 5-fold stratified doc-CV ablation, `seed=202601`, `15` fits):** Deterministic selection on `80`-doc OOF (`J = role_kappa_oof + 0.20 * cov_5pct_oof` subject to `min_m mark_kappa_oof >= 0.65` and `ECE <= 0.035`) locked **`A3_section_span_soft_split`** (`J = 0.8890`, `role_kappa = 0.7808`, `cov_5pct = 54.1%`, `ECE = 0.0151`, `min_mark_kappa = 0.7096`), beating both `A2_section_span_agreed_only` (`J = 0.8787`, `+0.0103`) and `A1_narrow_window_soft` (`J = 0.8424`, `+0.0466`).
2. **Stage B (2nd OOF seed + Calibration + 2-seed all-80 production fit):** Pooled 2-seed OOF (`seed=202601,202602`, `7,872` agreed role observations) yielded `T_role = 0.8872`, `tau_5pct = 0.8871` (`cov = 55.0%`, `err = 4.39%`, `UCB_90 = 4.99%`), `tau_10pct = 0.6903` (`cov = 76.2%`, `err = 9.30%`, `UCB_90 = 10.00%`), and median best epoch `E* = 10`. Among two all-80-doc candidate seeds (`202610`, `202611`), **`seed=202611`** achieved the lowest mean KL divergence vs 5-fold OOF consensus (`0.738120` vs `0.752451`, both finite and healthy) and was promoted to `best_model/model.safetensors`.
3. **Stage C (One-shot disjoint `40`-doc `public-ood-eval`, `3,360` sentences, `2,000`-draw whole-doc cluster bootstrap `seed=206001`):**
   - **Single shipped model (`seed=202611`):** **Role κ = `0.7946`** (`95% CI [0.7680, 0.8205]`), **Macro-F1 = `0.8087`** (`95% CI [0.7826, 0.8340]`), **ECE = `0.0183`** (`95% CI [0.0136, 0.0377]`), **Selective `<= 5%` (`tau_5pct = 0.8871`)**: **Coverage = `56.90%`** (`95% CI [53.44%, 60.04%]`) at **Error = `4.08%`** (`95% CI [2.73%, 5.60%]`); **All 8 Marks**: **Min κ = `0.6996`**, **Mean κ = `0.7951`**.
   - **5-fold ensemble ceiling (`seed=202601`):** **Role κ = `0.7996`** (`95% CI [0.7702, 0.8266]`), **Macro-F1 = `0.8087`**, **ECE = `0.0127`**, **Min mark κ = `0.7065`**, **Mean mark κ = `0.8016`**. The single shipped model captures `99.4%` of the 5-fold ensemble ceiling on role κ and outperforms it on Gutenberg (`0.7027` vs `0.6871`).

## 2. Provenance & Isolation Verification

- **Training/CV corpus (`80` docs):** `CC BY 4.0` (`58`), `CC BY-SA 4.0` (`2`), `Public Domain (Project Gutenberg)` (`20`); `251` sections, `5,756` frame sentences (`5,664` dual-teacher labelled + `92` trailing unlabelled context sentences retained with `weight = 0.0`).
- **Stratified 5-fold doc split:** `16` docs/fold (`2` docs/stratum/fold across all `8` strata), with all `8` `cal_val` docs placed inside Fold 0.
- **Disjoint OOD evaluation corpus (`40` docs):** `CC BY 4.0` (`29`), `CC BY-SA 4.0` (`1`), `Public Domain (Project Gutenberg)` (`10`); `259` target sections, `7,581` frame sentences, `3,360` labelled sentences (`2,283` dual-teacher-agreed role sentences).
- **Programmatic isolation checks:** `doc_overlap = 0`, `all_licenses_allowed = True`, `disallowed_marker_hits = 0`.

## 3. Stage A — 3-Arm 5-Fold Stratified Doc-CV Ablation (`80` Docs, `seed=202601`)

| Arm | Selection `J` | Guards (`min_mk >= 0.65`, `ECE <= 0.035`) | Role κ (OOF) | Role Macro-F1 (OOF) | Cov @ 5% | Err @ 5% | ECE (OOF) | Min Mark κ | Mean Mark κ | `cal_val` Role κ (`8` docs) | Fold Best Epochs |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A1_narrow_window_soft` | `0.8424` | Pass | `0.7465` | `0.7632` | `47.9%` | `4.35%` | `0.0256` | `0.7258` | `0.8042` | `0.7092` | `[5, 4, 5, 5, 6]` |
| `A2_section_span_agreed_only` | `0.8787` | Pass | `0.7762` | `0.7954` | `51.2%` | `4.36%` | `0.0246` | `0.7212` | `0.8021` | `0.7327` | `[8, 10, 8, 9, 10]` |
| **`A3_section_span_soft_split` (Winner)** | **`0.8890`** | **Pass** | **`0.7808`** | **`0.8066`** | **`54.1%`** | **`4.37%`** | **`0.0151`** | **`0.7096`** | **`0.8001`** | **`0.7413`** | **`[10, 10, 10, 9, 10]`** |

## 4. Stage B — 2-Seed Pooled OOF Calibration & All-80 Production Fit

### 4.1 2-Seed Pooled OOF Calibration (`A3_section_span_soft_split`, `seeds = 202601, 202602`, `7,872` agreed role obs)

- **Role head:** `T_role = 0.8872`, `role_kappa = 0.7860`, `macro_f1 = 0.8092`, `ECE = 0.0137`, `NLL = 0.5250`, `Brier = 0.2611`.
- **Risk-controlled selective thresholds (`n_eff = n_obs / 2 >= 200`, Wilson `UCB_90`):**
  - `tau_5pct = 0.8871` (default `role_accept_tau`): OOF `coverage = 55.01%` (`n_eff = 2,165`), `err_hat = 4.39%`, `UCB_90 = 4.99% <= 5.00%`.
  - `tau_10pct = 0.6903`: OOF `coverage = 76.24%` (`n_eff = 3,001`), `err_hat = 9.30%`, `UCB_90 = 10.00% <= 10.00%`.
- **Per-mark temperatures & thresholds (`tau_m in [0.35, 0.65]`):**
  - `hedged`: `T=0.7827, tau=0.450`
  - `cites_source`: `T=0.7089, tau=0.425`
  - `quantified`: `T=0.8596, tau=0.400`
  - `evaluative`: `T=0.9074, tau=0.550`
  - `comparative_or_contrastive`: `T=0.7417, tau=0.425`
  - `causal_or_explanatory`: `T=0.9644, tau=0.500`
  - `signposting_or_metadiscourse`: `T=0.8133, tau=0.425`
  - `states_own_conclusion`: `T=0.9547, tau=0.475`
- **Median best epoch across 10 folds:** `all_fold_best_epochs = [10, 10, 10, 9, 10, 10, 8, 9, 10, 9]` -> **`E* = 10`**.

### 4.2 Production Candidate Selection (All `80` Public Docs, `E* = 10` Epochs, Zero OOD Peeking)

| Candidate Seed | Weights & Logits Finite | Mean KL vs 5-Fold OOF Consensus | Wall Time | Selected |
|---:|:---:|---:|---:|:---:|
| `202610` | `True` | `0.752451` | `404.1 s` | No |
| **`202611`** | **`True`** | **`0.738120`** | **`402.5 s`** | **Yes (`best_model/`)** |

## 5. Stage C — Disjoint `40`-Doc `public-ood-eval` Results (`2,000`-Draw Cluster Bootstrap, `seed=206001`)

### 5.1 Overall & Selective Prediction (Single Shipped Model vs 5-Fold Ensemble Ceiling)

| Metric | Single Shipped Model (`seed=202611`) | 95% Cluster Bootstrap CI | 5-Fold Ensemble Ceiling (`seed=202601`) | 95% Cluster Bootstrap CI |
|---|---:|---|---:|---|
| Role κ (`n = 2,283` agreed) | **`0.7946`** | `[0.7680, 0.8205]` | `0.7996` | `[0.7702, 0.8266]` |
| Role Macro-F1 | **`0.8087`** | `[0.7826, 0.8340]` | `0.8087` | — |
| Role Accuracy | `0.8252` | — | — | — |
| ECE (15-bin, `T_role = 0.8872`) | **`0.0183`** | `[0.0136, 0.0377]` | `0.0127` | — |
| NLL | `0.5152` | — | `0.4757` | — |
| Brier Score | `0.2563` | — | `0.2414` | — |
| Coverage @ `tau_5pct = 0.8871` | **`56.90%`** (`1,299/2,283`) | `[53.44%, 60.04%]` | `55.02%` | — |
| Error @ `tau_5pct = 0.8871` | **`4.08%`** | `[2.73%, 5.60%]` | `3.50%` | — |
| Coverage @ `tau_10pct = 0.6903` | **`77.53%`** (`1,770/2,283`) | `[74.86%, 80.25%]` | `76.08%` | — |
| Error @ `tau_10pct = 0.6903` | **`8.93%`** | `[7.16%, 10.78%]` | `7.66%` | — |
| Min Mark κ (across 8 marks) | **`0.6996`** | — | `0.7065` | — |
| Mean Mark κ (across 8 marks) | **`0.7951`** | — | `0.8016` | — |

### 5.2 Domain Breakdown (`arxiv` `30` Docs vs `gutenberg` `10` Docs — Single Shipped Model)

| Source | Agreed `n` | Role κ | 95% CI | Role Macro-F1 | ECE | Cov @ `tau_5pct` | Err @ `tau_5pct` |
|---|---:|---:|---|---:|---:|---:|---:|
| `arxiv` (`30` docs) | `1,776` | **`0.8151`** | `[0.7904, 0.8402]` | `0.8034` | `0.0175` | `60.92%` | `3.60%` |
| `gutenberg` (`10` docs) | `507` | **`0.7027`** | `[0.6408, 0.7614]` | `0.7336` | `0.0485` | `42.80%` | `6.45%` |

### 5.3 Per-Role Performance (Single Shipped Model on `public-ood-eval`)

| Role | Support (`n`) | F1 | Recall |
|---|---:|---:|---:|
| `propose_or_recommend` | `88` | `0.8605` | `0.8409` |
| `state_limitation_or_caveat` | `182` | `0.8065` | `0.8132` |
| `compare_or_contrast` | `175` | `0.7410` | `0.7029` |
| `define_or_classify` | `194` | `0.8485` | `0.8660` |
| `describe_method_or_procedure` | `446` | `0.8757` | `0.8767` |
| `report_finding_or_observation` | `452` | `0.7928` | `0.7788` |
| `explain_mechanism_or_cause` | `318` | `0.8206` | `0.8270` |
| `provide_background_or_context` | `400` | `0.8418` | `0.8650` |
| `other` | `28` | `0.6909` | `0.6786` |

### 5.4 Binary Marks Performance (Single Shipped Model on `public-ood-eval`)

| Mark | Agreed `n` | Positives | κ | 95% Cluster Bootstrap CI | Pos F1 | `T_m` | `tau_m` |
|---|---:|---:|---:|---|---:|---:|---:|
| `hedged` | `3,196` | `196` | `0.7954` | `[0.7538, 0.8336]` | `0.8067` | `0.7827` | `0.450` |
| `cites_source` | `3,231` | `422` | `0.9078` | `[0.8438, 0.9561]` | `0.9193` | `0.7089` | `0.425` |
| `quantified` | `3,231` | `272` | `0.8050` | `[0.7358, 0.8507]` | `0.8214` | `0.8596` | `0.400` |
| `evaluative` | `2,916` | `395` | `0.6996` | `[0.6442, 0.7464]` | `0.7370` | `0.9074` | `0.550` |
| `comparative_or_contrastive` | `3,024` | `268` | `0.7585` | `[0.7179, 0.7943]` | `0.7789` | `0.7417` | `0.425` |
| `causal_or_explanatory` | `2,889` | `561` | `0.7270` | `[0.6979, 0.7509]` | `0.7777` | `0.9644` | `0.500` |
| `signposting_or_metadiscourse` | `3,128` | `458` | `0.8362` | `[0.8071, 0.8670]` | `0.8597` | `0.8133` | `0.425` |
| `states_own_conclusion` | `2,869` | `864` | `0.8310` | `[0.7997, 0.8572]` | `0.8818` | `0.9547` | `0.475` |

## 6. Compute Leases (`gq`, D-069 / D-081) & Artifact Digests

### 6.1 GPU Leases

| Lease ID | Claim | Thread Caps | Wall Time | Purpose |
|---|---|---|---|---|
| `99a7c105a3` | `gpu.3090:1 cpu:2` | `OPENBLAS/OMP/MKL=2` | `79m30s` | Stage A Worker 1: `A3` folds `0–4` (with checkpoints) + `A2` folds `0–1` |
| `d8fc017702` | `gpu.3090:1 cpu:2` | `OPENBLAS/OMP/MKL=2` | `30m13s` | Stage A Worker 2: `A1` folds `0–2` (hit 24 GB OOM on fold 3 before micro-batch fix) |
| `0af6ec9476` | `gpu.3090:1 cpu:2` | `OPENBLAS/OMP/MKL=2` | `60m` | Stage A Worker 2b: `A1` folds `3–4` + `A2` folds `2–3` (cancelled cleanly once fold 3 finished) |
| `d589a36c95` | `gpu.3090:1 cpu:1` | `OPENBLAS/OMP/MKL=1` | `12m07s` | Stage A parallel worker: `A2` fold `4` |
| `374b08e2e3` | `gpu.3090:1 cpu:1` | `OPENBLAS/OMP/MKL=1` | `14m45s` | Stage B seed `202602` Worker 1: `A3` folds `0–2` |
| `15a13dcbc6` | `gpu.3090:1 cpu:1` | `OPENBLAS/OMP/MKL=1` | `13m51s` | Stage B seed `202602` Worker 2: `A3` folds `3–4` |
| `6e42a3ea0e` | `gpu.3090:1 cpu:1` | `OPENBLAS/OMP/MKL=1` | `8m36s` | Stage B production candidate `seed=202610` (all `80` docs, `10` epochs) |
| `44c3b40a72` | `gpu.3090:1 cpu:1` | `OPENBLAS/OMP/MKL=1` | `8m23s` | Stage B production candidate `seed=202611` (all `80` docs, `10` epochs) |
| `110d5bbdf1` | `gpu.3090:1 cpu:1` | `OPENBLAS/OMP/MKL=1` | `5m04s` | Stage C one-shot `40`-doc `public-ood-eval` (single + 5-fold ensemble + 2,000-draw bootstrap) |

### 6.2 Gitignored Output Artifacts (`/work/embed-write/output/d206-public-modernbert-r313/`, mode `0o600`)

- `best_model/model.safetensors`: `sha256 = 4d8e36f03d944243b6cac63fe6c6770e29b683e20ccf33a9db865fb66d66f5d1`
- `best_model/architecture_config.json`: `sha256 = 4a741515eb8ffcb1790933c16c2993fccca0ace8b876f404491a37f3c7ad5bff`
- `calibration.json`: `sha256 = 55a48172b0e3b84a0cdb64d59f1efd5e6f24fdaec9d6594d1abae80088843df9`
- `eval_summary.json`: `sha256 = 68b5954bdf9a73f10f9a1c6a37ace8b0197e92f39282ce71019ebd2c554610a2`
- `ablation_selection.json`: `sha256 = 07679a5178033f932205a261caf41ce9bad72a261eaa86357a2e0b368ceb3c27`

## 7. Residuals & Handoff to `A825`

- **Provisional status:** All labels are dual-teacher LLM-built (`gemma-26b` + `qwen3.8-27b-hq`, `expert_count = 0`); human expert evaluation remains a separate `[H]` gate.
- **Gutenberg calibration tail:** On the `10` Gutenberg OOD docs (`n = 507`), `err_5pct = 6.45%` (`cov = 42.80%`, `ECE = 0.0485`), while overall OOD error is `4.08%` (`<= 5.0%`) and `arxiv` error is `3.60%`. Per-domain threshold tuning was intentionally omitted to avoid OOD peeking.
- **Ready for `A825` HF packaging:** `best_model/model.safetensors`, `best_model/architecture_config.json`, `calibration.json`, and `eval_summary.json` are written cleanly under `/work/embed-write/output/d206-public-modernbert-r313/` (mode `0o600`, sanitized).
