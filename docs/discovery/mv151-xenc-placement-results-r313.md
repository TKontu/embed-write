# MV-151 step 2: Stage-1 self-supervised fine-tuned `ModernBERT-large` cross-encoder for cross-paragraph misplacement flagging and clean-section false-flag results on Discovery 5-fold CV and Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185):** strictly **self-supervised / LLM-built and provisional**, `$0.00` USD cloud spend (`cloud_spend_usd = 0.0`), zero LLM calls, offline local `ModernBERT-large` (`45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`) trained strictly on self-supervised synthetic cross-paragraph relocations from the `24` Discovery documents (`5` verbatim document-held-out folds) and evaluated zero-shot on the exact `40` Public OOD-01 documents (`181` perturbed + `181` clean sections). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes **no flag, gate, or default**. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened for text (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-151` (`docs/todo-09-corpus.md`), `D-185` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`, `D-183`, `D-184`; lane `R313/A697`, pinned base `c24056cbb92e47c73465994fe335285696f10601`, executed on 2026-12-23 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv151-xenc-placement-r313.md` (`PR #1773`, base `c24056cbb92e47c73465994fe335285696f10601`), frozen module `experiments/d185_mv151_xenc_placement.py` (SHA-256 `39bd20390f40820a0d24bd93cdace0f3bb6cfd47ed5b9c477d7d4fd85906fb5d`; zero code, test, preregistration, or `freeze.json` mutations).
- **Frozen verdict (`evaluate_verdicts` on unrounded figures in `results.json`):**
  - **`xenc_operational_verdict`:** **`xenc_insufficient_for_g05`**
- **Consequence under `D-185`:** Neither primary arm (`xenc_all_argmax_tau_oof` nor `xenc_top4_argmax_tau_oof`) cleared the `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) or the `MV-149` improvement bar (`P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, paired `Δ_R_exact` CI lo `> 0.0`). On Discovery 5-fold OOF (`104` perturbed + `104` clean sections, `1,804` sentences/arm), no threshold cleared `P_op >= 0.70` with `FF_clean/doc <= 1.0`, triggering the frozen fallback (`used_fallback: true`) at `tau_oof = 1.0` (`oof_r_exact = 0.0096`, `oof_p_op = 0.5000`, `oof_ff_clean_per_doc = 0.0714`). Applied zero-shot to the `5`-fold mean probability ensemble on Public OOD-01 (`40` docs, `181` perturbed + `181` clean sections), both primary arms flagged `0` sentences (`TP = 0`, `FP_clean = 0`, `FP_wrong = 0`, `R_exact = 0.0000`, `P_op = null`, `FF_clean/doc = 0.0000`, `Δ_R_exact = -0.2762` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6`). Threshold-free sentence-level ranking confirms this is not merely a threshold artifact: Public OOD-01 `PR-AUC = 0.1052` `[0.0835, 0.1410]` (`Δ_PR_AUC = -0.0263` `[-0.1069, 0.0535]` vs audited `MV-148` `local_coherence_full`), `ROC-AUC = 0.7504` `[0.7153, 0.7830]`, `P@R50 = 0.0953`, `FF/doc@R50 = 21.6000`. No flag, gate, or default changes.
- **Cloud spend:** `$0.00` USD (`cloud_spend_usd = 0.0`).
- **Population & isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery (`24` docs across `5` verbatim document-held-out folds; `327` total sections; `104` multi-paragraph sections → `104` perturbed + `104` clean evaluation sections, `1,804` sentences/arm across `14` Discovery docs holding multi-paragraph sections).
  - Public OOD-01 (`arxiv` + `gutenberg`): `40` documents (all `40` hold evaluation sections), `181` perturbed + `181` clean sections, `5,868` sentences/arm, `724` perturbed + `724` clean pinned `MV-148` top-4 candidates (`slot_buckets`: `start = 28`, `middle = 128`, `end = 25`).
  - Isolation: `discovery_docs = 24`, `discovery_superset_docs_mv40 = 33`, `public_ood_docs = 40`, `test_half_docs = 29`, `mv33_docs = 7`; all `6` pairwise overlaps = `0`.
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 documents (and `14` Discovery multi-paragraph docs for Discovery OOF sentence-level CIs); deterministic seeds `train_fold_seeds = [151000..151004]`, `pair_gen_fold_seeds = [151010..151014]`, `discovery_eval_seed = 151020`, `boot_all = 151100`, `boot_top4 = 151101`, `boot_desc = 151102`.
- **Pinned `MV-149` paired baseline:** `qwen_top4_argmax_fixed_ge6` `TP = 50 / 181` (`R_exact = 0.2762`, unrounded `0.27624309392265195`; `mv149_qwen_total_seconds = 4311.019`, `mv149_qwen_ms_per_doc = 107775.475`), reconstructed per-doc from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `freeze.json` and parity-verified against `mv149-r313/results.json`.

## 1. Discovery 5-fold OOF calibration (`tau_oof` frozen before Public OOD-01)

### Section-argmax threshold calibration (`discovery_oof_calibration`)

| Primary arm | `tau_oof` | `used_fallback` | `tau_oof_source` | `oof_tp` | `oof_fp_clean` | `oof_fp_wrong` | `oof_n_perturbed` | `oof_r_exact` (4 dec / unrounded) | `oof_p_op` (4 dec / unrounded) | `oof_ff_clean_per_doc` (4 dec / unrounded) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `xenc_all_argmax_tau_oof` | `1.0` | `true` | `xenc_all_discovery_oof` | `1` | `1` | `0` | `104` | `0.0096` (`0.009615384615384616`) | `0.5000` (`0.5`) | `0.0714` (`0.07142857142857142`) |
| `xenc_top4_argmax_tau_oof` | `1.0` | `true` | `shared_from_xenc_all_discovery_oof` | `1` | `1` | `0` | `104` | `0.0096` (`0.009615384615384616`) | `0.5000` (`0.5`) | `0.0714` (`0.07142857142857142`) |

### Discovery 5-fold OOF threshold-free sentence-level ranking (`1,804` sentences, `104` positives, `14` docs with multi-paragraph sections, `2,000` draws)

| Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | ---: | --- | ---: | ---: | ---: |
| `PR-AUC` | `0.1765` | `[0.1350, 0.3408]` | `0.17654891309529275` | `0.1349705458524565` | `0.34078269132833033` |
| `ROC-AUC` | `0.7497` | `[0.7200, 0.7923]` | `0.7496860859728507` | `0.7199594982761993` | `0.7922890968372074` |
| `P@R50` | `0.1640` | — | `0.1640378548895899` | — | — |
| `FF/doc@R50` | `18.9286` | — | `18.928571428571427` | — | — |

## 2. Public OOD-01 primary operational arms (`40` docs, `181` perturbed + `181` clean sections)

### Counts and frozen `D-185` bar outcomes

| Primary arm | `tau_oof` (`tau_oof_source`) | `restrict_to_top4` | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `G-05` operational bar (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) | `MV-149` improvement bar (`P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, `Δ_R_exact` CI lo `> 0.0`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `xenc_all_argmax_tau_oof` | `1.0` (`xenc_all_discovery_oof`) | `false` | `0` | `0` | `0` | `0` | **Fail** (`P_op = null`, `R_exact = 0.0000 < 0.50`) | **Fail** (`P_op = null`, `R_exact = 0.0000 < 0.35`, `Δ_R_exact CI lo = -0.3524 <= 0.0`) |
| `xenc_top4_argmax_tau_oof` | `1.0` (`shared_from_xenc_all_discovery_oof`) | `true` | `0` | `0` | `0` | `0` | **Fail** (`P_op = null`, `R_exact = 0.0000 < 0.50`) | **Fail** (`P_op = null`, `R_exact = 0.0000 < 0.35`, `Δ_R_exact CI lo = -0.3545 <= 0.0`) |

### Operational metrics and paired comparisons (`2,000`-draw whole-doc cluster bootstrap over `40` docs)

| Primary arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | `draws_undefined` / `valid_draws` |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `xenc_all_argmax_tau_oof` | `R_exact` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `xenc_all_argmax_tau_oof` | `P_op` | `null` | `[null, null]` | `null` | `null` | `null` | `2000` undefined (`0` flagged) |
| `xenc_all_argmax_tau_oof` | `FF_clean_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `xenc_all_argmax_tau_oof` | `FF_total_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `xenc_all_argmax_tau_oof` | `Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6` | `-0.2762` | `[-0.3524, -0.2043]` | `-0.27624309392265195` | `-0.3523556513915175` | `-0.20430107526881722` | `0` undefined (`2000` draws) |
| `xenc_all_argmax_tau_oof` | `Δ_PR_AUC` vs `MV-148` `local_coherence_full` | `-0.0263` | `[-0.1069, 0.0535]` | `-0.02633133989934061` | `-0.1069334206106808` | `0.05354024973972881` | `2000` valid draws (`40` docs) |
| `xenc_top4_argmax_tau_oof` | `R_exact` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `xenc_top4_argmax_tau_oof` | `P_op` | `null` | `[null, null]` | `null` | `null` | `null` | `2000` undefined (`0` flagged) |
| `xenc_top4_argmax_tau_oof` | `FF_clean_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `xenc_top4_argmax_tau_oof` | `FF_total_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | `0` undefined (`2000` draws) |
| `xenc_top4_argmax_tau_oof` | `Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6` | `-0.2762` | `[-0.3545, -0.2044]` | `-0.27624309392265195` | `-0.3545011997046881` | `-0.20441988950276244` | `0` undefined (`2000` draws) |
| `xenc_top4_argmax_tau_oof` | `Δ_PR_AUC` vs `MV-148` `local_coherence_full` | `-0.0263` | `[-0.1079, 0.0530]` | `-0.02633133989934061` | `-0.1079431848667222` | `0.052971668800831775` | `2000` valid draws (`40` docs) |

- **Verdict (`xenc_operational_verdict`):** **`xenc_insufficient_for_g05`**.

## 3. Descriptive diagnostics on Public OOD-01 (explicitly descriptive — deciding nothing)

All tables in this section are strictly **descriptive** under `D-185` and decide no verdict, flag, gate, or default.

### 3.1 Public OOD-01 threshold-free sentence-level ranking (`5,868` sentences, `181` positives, `40` docs, `2,000` draws)

| Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | ---: | --- | ---: | ---: | ---: |
| `PR-AUC` | `0.1052` | `[0.0835, 0.1410]` | `0.10523735475691673` | `0.0835064506003133` | `0.14103264447354594` |
| `ROC-AUC` | `0.7504` | `[0.7153, 0.7830]` | `0.7504048683291445` | `0.7152962778556494` | `0.7830430603280135` |
| `P@R50` | `0.0953` | — | `0.09528795811518324` | — | — |
| `FF/doc@R50` | `21.6000` | — | `21.6` | — | — |

### 3.2 Insertion-slot bucket breakdown (`start` = `28`, `middle` = `128`, `end` = `25`)

| Primary arm | `slot_bucket` | `n` | `tp` | `fp_wrong_sent` | `r_exact` (4 dec / unrounded) |
| --- | --- | ---: | ---: | ---: | ---: |
| `xenc_all_argmax_tau_oof` | `start` | `28` | `0` | `0` | `0.0000` (`0.0`) |
| `xenc_all_argmax_tau_oof` | `middle` | `128` | `0` | `0` | `0.0000` (`0.0`) |
| `xenc_all_argmax_tau_oof` | `end` | `25` | `0` | `0` | `0.0000` (`0.0`) |
| `xenc_top4_argmax_tau_oof` | `start` | `28` | `0` | `0` | `0.0000` (`0.0`) |
| `xenc_top4_argmax_tau_oof` | `middle` | `128` | `0` | `0` | `0.0000` (`0.0`) |
| `xenc_top4_argmax_tau_oof` | `end` | `25` | `0` | `0` | `0.0000` (`0.0`) |

### 3.3 Per-fold Public OOD-01 variance (`per_fold_public_ood_all_argmax`) and batched GPU inference latency vs `MV-149`

| Fold | `train_seconds` | `oof_infer_seconds` | `ood_infer_seconds` | `ms_per_doc` | `r_exact` at `tau_oof` | `p_op` at `tau_oof` | `ff_clean_per_doc` at `tau_oof` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `353.327` | `4.6635` | `75.6358` | `1890.894` | `0.0` | `null` | `0.0` |
| `1` | `328.821` | `5.9606` | `75.6289` | `1890.723` | `0.0` | `null` | `0.0` |
| `2` | `430.102` | `1.3874` | `75.7309` | `1893.273` | `0.0` | `null` | `0.0` |
| `3` | `296.358` | `8.2012` | `74.7901` | `1869.753` | `0.0` | `null` | `0.0` |
| `4` | `427.828` | `0.8042` | `74.1359` | `1853.397` | `0.0` | `null` | `0.0` |

| Latency comparison (`Public OOD-01`, `40` docs) | `ms_per_doc` | Relative to `MV-149` `qwen` |
| --- | ---: | ---: |
| `single_fold_mean_ms_per_doc` | `1879.608` | `57.34x` faster |
| `ensemble_5fold_sum_ms_per_doc` | `9398.04` | `11.47x` faster |
| `mv149_qwen_ms_per_doc` (`4311.019 s / 40 docs`) | `107775.475` | `1.00x` (baseline) |

## 4. Artifact provenance, leases, and wall-clock runtimes

### Private Step 2 artifacts (`/work/embed-write/output/moves/mv151-r313/`, gitignored)

| File / directory | SHA-256 / contents |
| --- | --- |
| `freeze.json` | `a7fb0df0b4aa1a1e7e244c50b1d5a4ca6a4bde292d9cdac6bfde1d2dab496fcf` |
| `results.json` | `603ddd278b8bc970334b9cb2076e4c20c3622c638c19b8cdb7278ae23e2129e5` |
| `fold-0/` .. `fold-4/` | `5` per-fold `train-fold` outputs (Discovery OOF + Public OOD-01 probabilities and timings) |

### `gq` leases, thread caps (`D-081`), and wall-clock runtimes

| Stage | Claim / estimate | Lease ID | Thread caps / env | Wall-clock / outcome |
| --- | --- | --- | --- | --- |
| Pre-run `verify-freeze` | `cpu:2`, `-e 5m` | `9d51664b9a` | `OPENBLAS/OMP/MKL=2`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json"]` |
| Parallel `train-fold` `3, 4` | `gpu.3090:1`, `cpu:4`, `-e 35m` | `4148fc1aa3` | `OPENBLAS/OMP/MKL=4`, `CUDA_VISIBLE_DEVICES=0`, offline + blocked `LLAMASWAP_URL` (`/work/embed-write-train/venv/bin/python`) | exit `0`, `15m 57s` (`19.3/24 GB` VRAM, `90%` GPU util); fold 3 `296.358 s` train, fold 4 `427.828 s` train |
| Parallel `train-fold` `0, 1, 2` | `gpu.3090:1`, `cpu:4`, `-e 45m` | `a6fc68e34c` | `OPENBLAS/OMP/MKL=4`, `CUDA_VISIBLE_DEVICES=1`, offline + blocked `LLAMASWAP_URL` (`/work/embed-write-train/venv/bin/python`) | exit `0`, `25m` run (`35m 0s` incl. queue wait; `20.0/24 GB` VRAM, `90%` GPU util); fold 0 `353.327 s`, fold 1 `328.821 s`, fold 2 `430.102 s` train |
| Pure-CPU `score` | `cpu:2`, `-e 10m` | `613a7952f7` | `OPENBLAS/OMP/MKL=2`, offline + blocked `LLAMASWAP_URL` | exit `0`, `results_sha256: 603ddd278b8bc970334b9cb2076e4c20c3622c638c19b8cdb7278ae23e2129e5` |
| Post-run `verify-freeze --allow-step2` | `cpu:2`, `-e 5m` | `4fefd866db` | `OPENBLAS/OMP/MKL=2`, offline + blocked `LLAMASWAP_URL` | exit `0`, `ok: true`, `files: ["fold-0", "fold-1", "fold-2", "fold-3", "fold-4", "freeze.json", "results.json"]` |

Cloud spend: `$0.00` USD.

## 5. Limits, caveats, and next step (`D-185`)

- **Self-supervised / LLM-built and provisional:** training labels are synthetic cross-paragraph relocations from the `24` Discovery documents; Public OOD-01 evaluation sections come from `MV-146`/`MV-149`. **No person judged a sentence.**
- **Not a `G-05` pass & unwired by design:** `experiments/d185_mv151_xenc_placement.py` is called only via its CLI; no product module imports or wires it; no flag, gate, or default changes.
- **Locked private splits untouched:** `test_half` (`29` docs) and `MV-33` (`7` docs) were never opened for text (`0` overlap verified mechanically). Zero corpus document IDs or corpus sentences appear in this record.
- **Unaudited:** awaits independent D-023 clean-room audit of Step 2 before `MV-151` closes.
