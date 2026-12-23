# MV-152 step 2: Stage-1 comparative two-paragraph `D-161`-initialized `ModernBERT-large` cross-encoder + `MV-148` top-4 fast fusion (terminal synthetic single-sentence placement run) results on Discovery 5-fold CV and Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185, D-186):** strictly **self-supervised / LLM-built and provisional**, `$0.00` USD cloud spend (`cloud_spend_usd = 0.0`), zero LLM calls, offline local `ModernBERT-large` (`45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`) initialized fold-for-fold from `mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors`, trained strictly on self-supervised comparative two-paragraph relocations from the `24` Discovery documents (`5` verbatim document-held-out folds) and evaluated zero-shot on the exact `724` perturbed + `724` clean pinned Public OOD-01 `MV-148` top-4 candidates (`40` docs). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes **no flag, gate, or default**. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened for text (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record. **Binding terminal pivot rule (`D-186`):** upon `MV-152`'s independent D-023 audit under **any** verdict, close synthetic single-sentence placement iteration and proceed immediately to `MV-153` (`D-161` Missing-Move operational check) and the `G-05` Gate-Readiness Brief (`[A→H]`). **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-152` (`docs/todo-09-corpus.md`), `D-186` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`, `D-183`, `D-184`, `D-185`; lane `R313/A704`, pinned base `7f5eb2383c24608502f430cea1f74cd87dd4898a`, executed on 2026-12-23 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv152-comp-xenc-placement-r313.md` (`PR #1779`, base `7f5eb2383c24608502f430cea1f74cd87dd4898a`), frozen module `experiments/d186_mv152_comp_xenc_placement.py` (SHA-256 `39bb90e3e8861a801d67f554a7f8f30a958e22b669cb16fd92c9b77e14d95814`; zero code, test, preregistration, or `freeze.json` mutations).
- **Frozen verdict (`evaluate_verdicts` on unrounded figures in `results.json`):**
  - **`comp_xenc_operational_verdict`:** **`comp_xenc_insufficient_close_synthetic_placement`**
- **Consequence under `D-186`:** Neither primary arm (`comp_xenc_top4_argmax_tau_oof` nor `comp_xenc_mv148_hybrid_top4_argmax_tau_oof`) cleared the `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) or the `MV-149` replacement/improvement bar (`P_op >= 0.70`, `FF_clean/doc <= 1.0`, `ensemble_5fold_sum_ms_per_doc < 5000.0`, and either `R_exact >= 0.30` with paired `Δ_R_exact` CI lo `>= -0.03` or `R_exact >= 0.35` with paired `Δ_R_exact` CI lo `> 0.0`). On Discovery 5-fold OOF (`191` perturbed sections across `22` Discovery docs), `comp_xenc_top4_argmax_tau_oof` triggered the frozen fallback (`used_fallback: true`) at `tau_oof = 2.96875` (`oof_r_exact = 0.1204`, `oof_p_op = 0.4107`, `oof_ff_clean_per_doc = 0.6364`), while `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` cleared `P_op >= 0.70` (`used_fallback: false`) only at `tau_oof = 0.5568401007765879` with `1` section flagged (`oof_tp = 1`, `oof_r_exact = 0.0052`, `oof_p_op = 1.0000`, `oof_ff_clean_per_doc = 0.0000`). Applied zero-shot to the `5`-fold mean logit ensemble on Public OOD-01 (`40` docs, `181` perturbed + `181` clean sections, `724` + `724` pinned top-4 candidates), `comp_xenc_top4_argmax_tau_oof` flagged `20` sections (`TP = 5`, `FP_clean = 7`, `FP_wrong = 8`, `R_exact = 0.0276` `[0.0058, 0.0517]`, `P_op = 0.2500` `[0.0769, 0.4768]`, `FF_clean/doc = 0.1750` `[0.0750, 0.3000]`, `Δ_R_exact = -0.2486` `[-0.3220, -0.1768]` vs audited `MV-149`), and `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` flagged `0` sections (`TP = 0`, `FP_clean = 0`, `FP_wrong = 0`, `R_exact = 0.0000`, `P_op = null`, `FF_clean/doc = 0.0000`, `Δ_R_exact = -0.2762` `[-0.3523, -0.2047]` vs audited `MV-149`). Although the 3-feature hybrid improved top-4 ranking over audited `MV-148` `local_coherence_full` (`Δ_PR_AUC = +0.0339` `[0.0007, 0.0745]`; Public OOD-01 top-4 `PR-AUC = 0.4069`, `ROC-AUC = 0.7582`) and ran `46.06x` faster than `MV-149` `qwen` (`2339.923 ms/doc` 5-fold sum vs `107775.475 ms/doc`), neither arm produced operational precision-recall separation on Public OOD-01. Under the binding `D-186` terminal pivot rule, synthetic single-sentence placement iteration closes upon independent D-023 audit, and work proceeds immediately to `MV-153` and the `G-05` Gate-Readiness Brief (`[A→H]`). No flag, gate, or default changes.
- **Cloud spend:** `$0.00` USD (`cloud_spend_usd = 0.0`).
- **Population & isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery (`24` docs across `5` verbatim document-held-out folds; `327` total sections; `104` multi-paragraph sections; `191` Discovery OOF perturbed top-4 evaluation sections across `22` Discovery docs, `764` top-4 candidates, `135` positives).
  - Public OOD-01 (`arxiv` + `gutenberg`): `40` documents (all `40` hold evaluation sections), `181` perturbed + `181` clean sections, `724` perturbed + `724` clean pinned `MV-148` top-4 candidates (`1,448` aligned with `mv149/freeze.json`; `147` positives in top-4; `slot_buckets`: `start = 28`, `middle = 128`, `end = 25`; `discovery_table_oob = 0`, `public_table_oob = 0`).
  - Isolation: `discovery_docs = 24`, `discovery_superset_docs_mv40 = 33`, `public_ood_docs = 40`, `test_half_docs = 29`, `mv33_docs = 7`; all `6` pairwise overlaps = `0`.
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 documents (and `22` Discovery docs for Discovery OOF top-4 CIs); deterministic seeds `train_fold_seeds = [152000..152004]`, `pair_gen_seed_base = 152010`, `discovery_eval_seed = 148101`, `d161_init_seed = 84002`, `boot_standalone = 152100`, `boot_hybrid = 152101`, `boot_desc = 152102`.
- **Pinned `MV-149` paired baseline:** `qwen_top4_argmax_fixed_ge6` `TP = 50 / 181` (`R_exact = 0.2762`, unrounded `0.27624309392265195`; `mv149_qwen_total_seconds = 4311.019`, `mv149_qwen_ms_per_doc = 107775.475`), reconstructed per-doc from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `freeze.json` and parity-verified against `mv149-r313/results.json`.

## 1. Discovery 5-fold OOF calibration & 3-feature fusion (`tau_oof` frozen before Public OOD-01)

### 1.1 Section-argmax threshold calibration (`discovery_oof_calibration`, `191` perturbed sections)

| Primary arm | `tau_oof` | `used_fallback` | `oof_tp` | `oof_fp_clean` | `oof_fp_wrong` | `oof_n_perturbed` | `oof_r_exact` (4 dec / unrounded) | `oof_p_op` (4 dec / unrounded) | `oof_ff_clean_per_doc` (4 dec / unrounded) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `comp_xenc_top4_argmax_tau_oof` | `2.96875` | `true` | `23` | `14` | `19` | `191` | `0.1204` (`0.12041884816753927`) | `0.4107` (`0.4107142857142857`) | `0.6364` (`0.6363636363636364`) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `0.5568401007765879` | `false` | `1` | `0` | `0` | `191` | `0.0052` (`0.005235602094240838`) | `1.0000` (`1.0`) | `0.0000` (`0.0`) |

### 1.2 Full-Discovery 3-feature logistic fusion fit (`hybrid_3feature_full_discovery_fit`)

- **Inner-CV selected regularization:** `C = 0.1` (inner Discovery fold CV `PR-AUC`: `C = 0.1` → `0.25827794368742146`, `C = 1.0` → `0.25700114133827257`, `C = 10.0` → `0.25664990581706915`).
- **Intercept (`b`):** `-2.7359607974751037`

| Feature | Standardization `mean` | Standardization `std` | Weight `w` |
| --- | ---: | ---: | ---: |
| `comp_logit` | `-1.3329497631931804` | `2.473696202197102` | `0.29182075321929546` |
| `comp_gap` | `-1.4246931325702767` | `2.501984188729994` | `0.7560400470707527` |
| `mv148_fast_logit` | `-2.1159382681825716` | `0.9104159024829845` | `0.4988345394896619` |

### 1.3 Discovery 5-fold OOF top-4 ranking (`764` candidates, `135` positives, `22` docs, `2,000` draws)

| Arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `discovery_oof_top4_standalone` | `PR-AUC` | `0.3614` | `[0.2973, 0.4543]` | `0.3614314638844638` | `0.29733587930480165` | `0.45425718091636724` |
| `discovery_oof_top4_standalone` | `ROC-AUC` | `0.7248` | `[0.6739, 0.7739]` | `0.7247777188953659` | `0.6738985798491197` | `0.7739224060826077` |
| `discovery_oof_top4_hybrid` | `PR-AUC` | `0.4198` | `[0.3487, 0.5133]` | `0.41978345788089516` | `0.3487430250600188` | `0.5133351301596775` |
| `discovery_oof_top4_hybrid` | `ROC-AUC` | `0.7565` | `[0.7049, 0.8094]` | `0.756497674144733` | `0.7049457325997177` | `0.8094264425562802` |

## 2. Public OOD-01 primary operational arms (`40` docs, `181` perturbed + `181` clean sections, `724` + `724` pinned top-4 candidates)

### 2.1 Counts and frozen `D-186` bar outcomes

| Primary arm | `tau_oof` | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `G-05` bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) | `MV-149` replacement/improvement bar (`P_op >= 0.70`, `FF_clean/doc <= 1.0`, `5-fold < 5000 ms/doc`, `R_exact >= 0.30` w/ `Δ CI lo >= -0.03` OR `R_exact >= 0.35` w/ `Δ CI lo > 0.0`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `comp_xenc_top4_argmax_tau_oof` | `2.96875` | `5` | `7` | `8` | `20` | **Fail** (`P_op = 0.2500 < 0.70`, `R_exact = 0.0276 < 0.50`) | **Fail** (`P_op = 0.2500 < 0.70`, `R_exact = 0.0276 < 0.30`, `Δ_R_exact CI lo = -0.3220`) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `0.5568401007765879` | `0` | `0` | `0` | `0` | **Fail** (`P_op = null`, `R_exact = 0.0000 < 0.50`) | **Fail** (`P_op = null`, `R_exact = 0.0000 < 0.30`, `Δ_R_exact CI lo = -0.3523`) |

### 2.2 Operational metrics and paired comparisons (`2,000`-draw whole-doc cluster bootstrap over `40` docs)

| Primary arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | `draws_undefined` / `valid_draws` |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `comp_xenc_top4_argmax_tau_oof` | `R_exact` | `0.0276` | `[0.0058, 0.0517]` | `0.027624309392265192` | `0.0058471032231742145` | `0.051733117816091904` | `0` undefined (`2000` draws) |
| `comp_xenc_top4_argmax_tau_oof` | `P_op` | `0.2500` | `[0.0769, 0.4768]` | `0.25` | `0.07692307692307693` | `0.47678571428571104` | `0` undefined (`2000` draws) |
| `comp_xenc_top4_argmax_tau_oof` | `FF_clean_per_doc` | `0.1750` | `[0.0750, 0.3000]` | `0.175` | `0.075` | `0.3` | `0` undefined (`2000` draws) |
| `comp_xenc_top4_argmax_tau_oof` | `FF_total_per_doc` | `0.3750` | `[0.1750, 0.6000]` | `0.375` | `0.175` | `0.6` | `0` undefined (`2000` draws) |
| `comp_xenc_top4_argmax_tau_oof` | `Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6` | `-0.2486` | `[-0.3220, -0.1768]` | `-0.24861878453038674` | `-0.3220338983050847` | `-0.1767874553136172` | `0` undefined (`2000` draws) |
| `comp_xenc_top4_argmax_tau_oof` | `Δ_PR_AUC` vs `MV-148` `local_coherence_full` | `-0.0075` | `[-0.0689, 0.0534]` | `-0.007471563486105531` | `-0.06885002738582995` | `0.0534277890565916` | `2000` valid draws (`40` docs) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `R_exact` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `P_op` | `null` | `[null, null]` | `null` | `null` | `null` | `2000` undefined (`0` flagged) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `FF_clean_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `FF_total_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6` | `-0.2762` | `[-0.3523, -0.2047]` | `-0.27624309392265195` | `-0.35228233421168204` | `-0.2046750398724083` | `0` undefined (`2000` draws) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `Δ_PR_AUC` vs `MV-148` `local_coherence_full` | `+0.0339` | `[0.0007, 0.0745]` | `0.03385609489043817` | `0.0006927465295528124` | `0.07450331296677971` | `2000` valid draws (`40` docs) |

- **Verdict (`comp_xenc_operational_verdict`):** **`comp_xenc_insufficient_close_synthetic_placement`**.

## 3. Descriptive diagnostics on Public OOD-01 (explicitly descriptive — deciding nothing)

All tables in this section are strictly **descriptive** under `D-186` and decide no verdict, flag, gate, or default.

### 3.1 Public OOD-01 top-4 ranking (`724` candidates, `147` positives, `40` docs, `2,000` draws)

| Arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `public_ood_top4_standalone` | `PR-AUC` | `0.3482` | `[0.2767, 0.4407]` | `0.34817770726134134` | `0.2767205541720641` | `0.44069987258176846` |
| `public_ood_top4_standalone` | `ROC-AUC` | `0.6975` | `[0.6444, 0.7466]` | `0.6975206026951508` | `0.6444277230122819` | `0.7466418481251291` |
| `public_ood_top4_hybrid` | `PR-AUC` | `0.4069` | `[0.3326, 0.5004]` | `0.40693701827569384` | `0.3325795702588685` | `0.5003513286916458` |
| `public_ood_top4_hybrid` | `ROC-AUC` | `0.7582` | `[0.7122, 0.8031]` | `0.7581673917400582` | `0.7121595429632968` | `0.8031356947477356` |

### 3.2 Insertion-slot bucket breakdown (`start` = `28`, `middle` = `128`, `end` = `25`)

| Primary arm | `slot_bucket` | `n` | `tp` | `fp_wrong_sent` | `r_exact` (4 dec / unrounded) |
| --- | --- | ---: | ---: | ---: | --- |
| `comp_xenc_top4_argmax_tau_oof` | `start` | `28` | `2` | `1` | `0.0714` (`0.07142857142857142`) |
| `comp_xenc_top4_argmax_tau_oof` | `middle` | `128` | `3` | `3` | `0.0234` (`0.0234375`) |
| `comp_xenc_top4_argmax_tau_oof` | `end` | `25` | `0` | `4` | `0.0000` (`0.0`) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `start` | `28` | `0` | `0` | `0.0000` (`0.0`) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `middle` | `128` | `0` | `0` | `0.0000` (`0.0`) |
| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` | `end` | `25` | `0` | `0` | `0.0000` (`0.0`) |

### 3.3 Per-fold Public OOD-01 variance (`per_fold_public_ood_standalone`) and batched GPU inference latency vs `MV-149`

| Fold | `train_seconds` | `oof_infer_seconds` | `ood_infer_seconds` | `ms_per_doc` | `r_exact` at `tau_oof` (4 dec / unrounded) | `p_op` at `tau_oof` (4 dec / unrounded) | `ff_clean_per_doc` at `tau_oof` |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `0` | `212.975` | `3.3748` | `18.0933` | `452.332` | `0.1713` (`0.1712707182320442`) | `0.2460` (`0.24603174603174602`) | `1.5` |
| `1` | `168.851` | `5.8359` | `19.1657` | `479.144` | `0.0110` (`0.011049723756906077`) | `0.2500` (`0.25`) | `0.1` |
| `2` | `233.243` | `1.2768` | `18.5938` | `464.845` | `0.0221` (`0.022099447513812154`) | `0.1481` (`0.14814814814814814`) | `0.275` |
| `3` | `216.489` | `4.5181` | `18.7942` | `469.856` | `0.0608` (`0.06077348066298342`) | `0.1897` (`0.1896551724137931`) | `0.75` |
| `4` | `240.369` | `1.7413` | `18.9498` | `473.746` | `0.0110` (`0.011049723756906077`) | `0.1111` (`0.1111111111111111`) | `0.225` |

| Latency comparison (`Public OOD-01`, `40` docs) | `ms_per_doc` | Relative to `MV-149` `qwen` |
| --- | ---: | --- |
| `single_fold_mean_ms_per_doc` | `467.985` | `230.30x` faster |
| `ensemble_5fold_sum_ms_per_doc` | `2339.923` | `46.06x` faster |
| `mv149_qwen_ms_per_doc` (`4311.019 s / 40 docs`) | `107775.475` | `1.00x` (baseline) |

## 4. Artifact provenance, leases, and wall-clock runtimes

### Private Step 2 artifacts (`/work/embed-write/output/moves/mv152-r313/`, gitignored)

| File / directory | SHA-256 / contents |
| --- | --- |
| `freeze.json` | `ed41d6cf5a5b443b419c99c109faf1697959d91d340472f93cab40a30e7e0f8f` |
| `results.json` | `db5c0bdad333140674529f8f49cc1063ebbf673d58b4ea3c244e770aab6b6295` |
| `fold-0/` .. `fold-4/` | `5` per-fold `train-fold` outputs (Discovery OOF + Public OOD-01 comparative logits and timings) |

### `gq` leases, thread caps (`D-081`), and wall-clock runtimes

| Stage | Claim / estimate | Lease ID | Thread caps / env | Wall-clock / outcome |
| --- | --- | --- | --- | --- |
| Pre-run `verify-freeze` | `cpu:2`, `-e 5m` | `ac18d6f301` | `OPENBLAS/OMP/MKL=2`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json"]` |
| Parallel `train-fold` `0, 1, 2` | `gpu.3090:1`, `cpu:4`, `-e 45m` | `02ce4438a4` | `OPENBLAS/OMP/MKL=4`, `CUDA_VISIBLE_DEVICES=0`, offline + blocked `LLAMASWAP_URL` (`/work/embed-write-train/venv/bin/python`) | exit `0`, `15m 20s` (`22.9/24 GB` VRAM, `73%` GPU util); fold 0 `212.975 s`, fold 1 `168.851 s`, fold 2 `233.243 s` train |
| Parallel `train-fold` `3, 4` | `gpu.3090:1`, `cpu:4`, `-e 35m` | `47db4e92f1` | `OPENBLAS/OMP/MKL=4`, `CUDA_VISIBLE_DEVICES=1`, offline + blocked `LLAMASWAP_URL` (`/work/embed-write-train/venv/bin/python`) | exit `0`, `10m 34s` (`23.0/24 GB` VRAM, `77%` GPU util); fold 3 `216.489 s`, fold 4 `240.369 s` train |
| Pure-CPU `score` | `cpu:2`, `-e 10m` | `bcf0617618` | `OPENBLAS/OMP/MKL=2`, offline + blocked `LLAMASWAP_URL` | exit `0`, `~35 s`, `results_sha256: db5c0bdad333140674529f8f49cc1063ebbf673d58b4ea3c244e770aab6b6295` |
| Post-run `verify-freeze --allow-step2` | `cpu:2`, `-e 5m` | `976a08cde5` | `OPENBLAS/OMP/MKL=2`, offline + blocked `LLAMASWAP_URL` | exit `0`, `ok: true`, `files: ["fold-0", "fold-1", "fold-2", "fold-3", "fold-4", "freeze.json", "results.json"]` |

Cloud spend: `$0.00` USD.

## 5. Limits, caveats, and binding terminal pivot (`D-186`)

- **Self-supervised / LLM-built and provisional:** training labels are dynamic synthetic cross-paragraph relocations from the `24` Discovery documents; Public OOD-01 evaluation sections and top-4 shortlists come from `MV-146`/`MV-149`. **No person judged a sentence.**
- **Not a `G-05` pass & unwired by design:** `experiments/d186_mv152_comp_xenc_placement.py` is called only via its CLI; no product module imports or wires it; no flag, gate, or default changes.
- **Locked private splits untouched:** `test_half` (`29` docs) and `MV-33` (`7` docs) were never opened for text (`0` overlap verified mechanically). Zero corpus document IDs or corpus sentences appear in this record.
- **Binding terminal pivot rule (`D-186`):** `MV-152` is the final synthetic single-sentence within-section misplacement modeling row. Immediately upon independent D-023 clean-room audit of Step 2 — under any verdict — synthetic placement iteration closes and the project proceeds to **`MV-153`** (`D-161` Missing-Move operational check on Discovery CV + Public OOD-01, pure CPU, `$0.00` USD) and the **`G-05` Gate-Readiness Brief (`[A→H]`)** for the operator.
- **Unaudited:** awaits independent D-023 clean-room audit of Step 2 before `MV-152` closes.
