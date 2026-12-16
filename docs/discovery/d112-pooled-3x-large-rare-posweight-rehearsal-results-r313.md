# MV-81 · D-112 `3x` pooled `ModernBERT-large` (`395M`) rare-mark `mark_pos_weights` multi-head rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, over `3,633` pooled `main` evaluation sentences across `24` non-MV-33 discovery documents, `7` corpus areas, `160` unique `(doc, sec)` sections, and `182` tokenized units). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-81 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A452` (2026-12-16), following D-034-approved MV-81 Step 1 (`PR #1526`, merge `25954e94a8dc1a50593b891fec824fe252a1ec9e`, strong-model D-034 re-review `ready-with-nits` `issuecomment-7761631795`, `0` blocking, `0` material, `1` minor nit).
- **Controlled design (single factor `mark_pos_weights` on rare marks at `$0.00` USD):** Hold the exact `3x` pooled D-112 dataset, verbatim `24/24` MV-74/MV-75/MV-76 document folds, tokenization (`plan_token_ids_sha256` and `plan_targets_sha256` byte-identical to MV-76), local `answerdotai/ModernBERT-large` (`395M`, rev `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `bf16` autocast, `sdpa`), `include_heading_and_para_marks = false`, `loss_weights = {role: 1.0, each of 9 marks: 1/9}` (sum `2.0`), `lr = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, and `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`) constant while adding **`mark_pos_weights = {'scope_or_limitation': 5.0, 'boosted': 10.0}`** (`arms = ['shared']` ONLY, fresh seeds `81001..81003` base / `81004..81006` replacement, subset bootstrap seeds `81100` / `81200` / `81300`).
- **Headline outcome (`results.json['complete'] = true`, pre-registered verdict `partial_gain_needs_more_positives`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` under `72024bffa3` and `folds 3 4` under `aae0a69247`) exited `0`, fitting **`15` base `shared` models** (`0` replacements, `0` stalled heads, `0` non-finite losses, `0` short cells; `shared_train_floor.ok = true` with minimum final training agreement **`0.9977`** [`0.997725`] across all `15` selected models and `150` head slots).
  - **Pre-registered verdict (`evaluate_verdict`):** **`partial_gain_needs_more_positives`** (`non_rare_safe = true`, `role_safe = true`, `unsafe_passing_marks = []`, `any_rare_hits_bar = false`, `any_rare_sig_gain = true`, `rare_marks_with_sig_gain = ['boosted']`):
    - **Zero collateral damage to `role` or any of the `7` passing marks (`non_rare_safe = true`):** `shared__role = 0.6942` (`[0.6585, 0.7222]`, `+0.0031` vs MV-76 `[-0.0072, +0.0147]`), and all `7/7` passing marks clear `0.60` (`0.7082..0.8939`) with `6/7` clearing the `0.60` 95% CI lower-bound bar (`signposting_or_metadiscourse` rose `+0.0266` to `0.7082` `[0.6211, 0.7899]`, newly clearing `ci_meets_bar = true`).
    - **Large, statistically significant recovery on `boosted` (`pos_weight = 10.0`, `35` agreed positives):** jumped from `0.0000` in MV-76 to **`0.3611`** (`[0.1648, 0.5940]`) at default `0.50` (`delta_050 = +0.3611` `[+0.1648, +0.5917]`, `precision = 0.8889`, `recall = 0.2286`, `8` TP / `1` FP), `kappa_oof = 0.3521` (`delta_oof = +0.2005`, `[+0.0302, +0.3495]`), fixed-operating-point `delta_best = +0.2094` (`[+0.0822, +0.3442]`, `mv81_best_mode = "0.50"` vs `mv76_best_mode = "oof"`), **`PR-AUC = 0.4803`** vs `0.1831` (**`+0.2972`**, `[+0.1693, +0.3823]`), and `ROC-AUC = 0.9487` vs `0.9084` (`+0.0404`). Still below the `0.60` adoption bar with only `35` agreed positives in `3x`.
    - **Null-to-mixed effect on `scope_or_limitation` (`pos_weight = 5.0`, `152` agreed positives):** default `0.50` kappa rose from `0.1850` to `0.2305` (`delta_050 = +0.0454`, `[-0.0022, +0.0942]`), but calibrated `kappa_oof` was `0.3115` vs MV-76 `0.3416` (`delta_oof = delta_best = -0.0300`, `[-0.0669, +0.0130]`, both `best_mode = "oof"`), `PR-AUC` was flat (`0.2837` vs `0.2855`, `delta = -0.0018`, `[-0.0247, +0.0225]`), and `ROC-AUC` edged up (`0.8754` vs `0.8624`, `+0.0131`).
  - **Fold-0 live serving parity (`move_tagger_serve`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256 = 9d1634d0fbd69f67d6e18e1ef26b440e53f07b56d30be443ffca17e424196702`, `3` checkpoints `81001, 81002, 81003` routed uniformly across all `10` heads), and `score --device cuda` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `669/669` fold-0 held-out eval sentences and `827/827` all fold-0 document sentences, `0` label mismatches across all `10` heads)** in `52.4113 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches) after execution:

- `experiments/preregistration/d112_pooled_3x_large_rare_posweight_rehearsal.json`: `6a662aa334f1517b250454a23a4140e7e286e00252b4b72f7b480dc59e6e287d`
- `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py`: `453d5accb2b7a47fdbdc0def091dfd792f0630862bfde5578cef2032bb6e1df1`
- `/work/embed-write/output/moves/mv81-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv81-r313/report_compat.json`: `78118198405d9a913a546cdaae2d8872dab2172d9e23fbf0a5378a875e6ac932`
- `/work/embed-write/output/moves/mv81-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv81-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv81-r313/config.json`: `5e805288099139f1d344bbc10569fd476b7aa6914cfe338788f656f371c823c9`
- `/work/embed-write/output/moves/mv81-r313/plan.json`: `0d3bcfb144308c18aa4d87e901830b7de8557850375f078a8b8388a23d1b9261`
- `/work/embed-write/output/moves/mv81-r313/freeze.json`: `328d8331c845b340151145add89ddde92b8330ddf7c3d7f04f2a93d270623864`
- Prior fits/predictions in `/work/embed-write/output/moves/mv81-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- PR #1526 (`25954e94a8dc1a50593b891fec824fe252a1ec9e`, strong-model D-034 re-review `ready-with-nits` `issuecomment-7761631795`) confirmed merged on `main`.
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py`, `experiments/preregistration/d112_pooled_3x_large_rare_posweight_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv81-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Both parallel RTX 3090 fit jobs claimed `-c gpu.3090:14GB -c cpu:2` to prevent co-scheduling OOM on 24 GB RTX 3090 while maintaining exact `bf16` parity with MV-76 and stocking both RTX 3090s in parallel (D-102); `72024bffa3` was revised honestly via `gq revise --remaining 10m` on its final model. Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `72024bffa3` | `gpu.3090:14GB` + `cpu:2` (GPU 0) | 2 | `1h22m56s` | 0 | `complete: true`, `9` base models (`0` replacements), peak `9.2 GB` VRAM |
| Parallel GPU fit (folds `3 4`) | `aae0a69247` | `gpu.3090:14GB` + `cpu:2` (GPU 1) | 2 | `53m` GPU (`1h21m16s` w/ queue) | 0 | `complete: true`, `6` base models (`0` replacements), peak `9.4 GB` VRAM |
| Held-out `predict` | `f46b8fab93` | `gpu.3090:12GB` + `cpu:2` (GPU 0) | 2 | `1m12s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`43.523 s` GPU inference; peak `2.1 GB` VRAM) |
| Held-out `read` | `7282bd4f72` | `cpu:2` | 2 | `14s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` `shared` heads scored |
| Paired `compare` vs MV-76 | `a9ce443065` | `cpu:2` | 2 | `56s` | 0 | `compare.json` written (`5` blocks + `shared_train_floor` + `verdict = partial_gain_needs_more_positives`) |
| `move_tagger_serve export` (`shared`, fold `0`) | `fcb92b7ce7` | `cpu:2` | 2 | `1m8s` | 0 | `bundle_sha256` written, `n_models = 3` (`81001..81003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `4526780fae` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `2m42s` | 0 | `160` sections, `4,724` sentences, `182` chunks, `52.4113 s` scoring on RTX 3090 (`bfloat16 autocast`) |
| Step 1 re-check & fold-0 parity verification | `a88934f503` / `d1f04581a1` | `cpu:2` | 2 | `<5s` | 0 | `9/9` Step 1 SHA-256 unchanged; `669/669` eval & `827/827` all fold-0 sentences `max_abs_diff = 0.000e+00`, `0` mismatches |

- **Combined GPU training time (`seconds` summed across `15` model logs):** `8,090.1 s` (`134.8 min`; all `shared`).
- **Peak PyTorch VRAM across all `15` fits:** `7,813.23 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `9.4 GB`).

## Fit, Replacement, Stall Counts & `shared_train_floor`

Base seeds: `81001, 81002, 81003`; replacement seeds: `81004, 81005, 81006` (`max_replacements = 3`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold weighted `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Peak PyTorch VRAM (MB) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 2,030.0 | 7,813.23 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 1,446.5 | 7,802.16 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 1,472.5 | 7,762.32 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 1,591.1 | 7,800.07 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 1,550.1 | 7,801.89 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **8,090.1** | **7,813.23** | **`5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls, `0` non-finite, `0` short)** |

- **`shared_train_floor` (`compare.json['shared_train_floor']`):** `bar = 0.60`, **`ok = true`**, `checked_models = 15`, `checked_head_slots = 150`, `failures = []`. Minimum final training agreement per head across all `15` selected models:
  - `role`: `0.997725` (`0.9977`)
  - `hedged`: `0.999605` (`0.9996`)
  - `boosted`: `1.000000` (`1.0000`)
  - `cites_source`: `1.000000` (`1.0000`)
  - `quantified`: `0.999604` (`0.9996`)
  - `evaluative`: `0.999567` (`0.9996`)
  - `comparative_or_contrastive`: `0.999204` (`0.9992`)
  - `scope_or_limitation`: `0.999600` (`0.9996`)
  - `causal_or_explanatory`: `0.999581` (`0.9996`)
  - `signposting_or_metadiscourse`: `0.999219` (`0.9992`)

## Pooled Held-Out Kappas & 95% CIs (`results.json`, `24` Docs / `3,633` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `7` corpus areas, `5` document-level folds), LLM-built agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 81100`), `role_other_is_miss = false`, `bar = 0.60`, `arms = ['shared']`.

| Head | `mark_pos_weight` | Eval sents (docs) | MV-81 `shared` kappa (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | --- |
| `role` | n/a | 2,408 (24) | **`0.6942`** (`[0.6585, 0.7222]`) | **`true` / `true`** |
| `hedged` | `1.0` | 3,435 (24) | **`0.8012`** (`[0.7509, 0.8522]`) | **`true` / `true`** |
| `boosted` | **`10.0`** | 3,567 (24) | `0.3611` (`[0.1648, 0.5940]`) | `false` / `false` |
| `cites_source` | `1.0` | 3,366 (24) | **`0.7144`** (`[0.5859, 0.8099]`) | **`true` / `false`** |
| `quantified` | `1.0` | 3,431 (24) | **`0.8939`** (`[0.8411, 0.9259]`) | **`true` / `true`** |
| `evaluative` | `1.0` | 3,137 (24) | **`0.7597`** (`[0.7187, 0.7945]`) | **`true` / `true`** |
| `comparative_or_contrastive` | `1.0` | 3,420 (24) | **`0.7460`** (`[0.6559, 0.8145]`) | **`true` / `true`** |
| `scope_or_limitation` | **`5.0`** | 3,385 (24) | `0.2305` (`[0.1333, 0.3325]`) | `false` / `false` |
| `causal_or_explanatory` | `1.0` | 3,244 (24) | **`0.7717`** (`[0.7267, 0.8088]`) | **`true` / `true`** |
| `signposting_or_metadiscourse` | `1.0` | 3,472 (24) | **`0.7082`** (`[0.6211, 0.7899]`) | **`true` / `true`** |

## Pre-Registered Paired Comparisons vs. MV-76 (`compare.json`, `5` Blocks)

All five comparison blocks hold the `3x` pooled dataset, tokenization, and `24/24` document folds byte-for-byte identical (`folds_identical = true`), isolating **`mark_pos_weights = {'scope_or_limitation': 5.0, 'boosted': 10.0}` (MV-81) minus unweighted (MV-76)**.

### 1. `pooled_3x_vs_mv76_shared` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 81100`)

| Arm / Head | Eval sents (docs) | MV-81 kappa (95% CI) | MV-76 kappa (95% CI) | Paired delta `MV-81 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.6942`** (`[0.6585, 0.7222]`) | `0.6911` (`[0.6584, 0.7171]`) | `+0.0031` (`[-0.0072, +0.0147]`) |
| `shared__hedged` | 3,435 (24) | **`0.8012`** (`[0.7509, 0.8522]`) | `0.8132` (`[0.7639, 0.8565]`) | `-0.0120` (`[-0.0344, +0.0150]`) |
| `shared__boosted` | 3,567 (24) | **`0.3611`** (`[0.1648, 0.5940]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.3611`** (`[+0.1648, +0.5940]`) |
| `shared__cites_source` | 3,366 (24) | **`0.7144`** (`[0.5859, 0.8099]`) | `0.7048` (`[0.5827, 0.8010]`) | `+0.0097` (`[-0.0178, +0.0426]`) |
| `shared__quantified` | 3,431 (24) | **`0.8939`** (`[0.8411, 0.9259]`) | `0.8863` (`[0.8252, 0.9243]`) | `+0.0076` (`[-0.0061, +0.0229]`) |
| `shared__evaluative` | 3,137 (24) | **`0.7597`** (`[0.7187, 0.7945]`) | `0.7509` (`[0.7073, 0.7868]`) | `+0.0089` (`[-0.0098, +0.0322]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | **`0.7460`** (`[0.6559, 0.8145]`) | `0.7579` (`[0.6813, 0.8128]`) | `-0.0118` (`[-0.0504, +0.0211]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.2305` (`[0.1333, 0.3325]`) | `0.1850` (`[0.1011, 0.2830]`) | `+0.0454` (`[-0.0004, +0.0965]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.7717`** (`[0.7267, 0.8088]`) | `0.7848` (`[0.7379, 0.8202]`) | `-0.0131` (`[-0.0338, +0.0061]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.7082`** (`[0.6211, 0.7899]`) | `0.6817` (`[0.5747, 0.7713]`) | `+0.0266` (`[-0.0279, +0.0821]`) |

### 2. `rare_marks_calibrated_vs_mv76` (`24` Docs / `3,633` Aligned Eval Sentences, `35`-Point Nested-CV Grid `0.050..0.900`, `seed = 81100`)

For `delta_best`, each model fixes its winning operating point once on the full sample before bootstrapping (`mv81_best_mode` and `mv76_best_mode`), with no per-draw `max()`.

| Rare mark (`agreed_yes` / `agreed_total`) | Metric | MV-81 (95% CI) | MV-76 (95% CI) | Paired delta `MV-81 - MV-76` (95% CI) |
| --- | --- | ---: | ---: | ---: |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_050` | `0.2305` (`[0.1299, 0.3352]`) | `0.1850` (`[0.1061, 0.2852]`) | `+0.0454` (`[-0.0022, +0.0942]`) |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_oof` | `0.3115` (`[0.2549, 0.3682]`) | `0.3416` (`[0.2744, 0.3976]`) | `-0.0300` (`[-0.0669, +0.0130]`) |
| `scope_or_limitation` (`152 / 3,385`) | `best_kappa` (`oof` vs `oof`) | `0.3115` (`[0.2549, 0.3682]`) | `0.3416` (`[0.2744, 0.3976]`) | `-0.0300` (`[-0.0669, +0.0130]`) |
| `scope_or_limitation` (`152 / 3,385`) | `pr_auc` | `0.2837` (`[0.2078, 0.3781]`) | `0.2855` (`[0.2112, 0.3756]`) | `-0.0018` (`[-0.0247, +0.0225]`) |
| `scope_or_limitation` (`152 / 3,385`) | `roc_auc` | `0.8754` | `0.8624` | `+0.0131` |
| `boosted` (`35 / 3,567`) | `kappa_050` | **`0.3611`** (`[0.1648, 0.5917]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.3611`** (`[+0.1648, +0.5917]`) |
| `boosted` (`35 / 3,567`) | `kappa_oof` | **`0.3521`** (`[0.2082, 0.4763]`) | `0.1516` (`[-0.0040, 0.3555]`) | **`+0.2005`** (`[+0.0302, +0.3495]`) |
| `boosted` (`35 / 3,567`) | `best_kappa` (`0.50` vs `oof`) | **`0.3611`** (`[0.1648, 0.5917]`) | `0.1516` (`[-0.0040, 0.3555]`) | **`+0.2094`** (`[+0.0822, +0.3442]`) |
| `boosted` (`35 / 3,567`) | `pr_auc` | **`0.4803`** (`[0.3146, 0.6235]`) | `0.1831` (`[0.0819, 0.3488]`) | **`+0.2972`** (`[+0.1693, +0.3823]`) |
| `boosted` (`35 / 3,567`) | `roc_auc` | **`0.9487`** | `0.9084` | **`+0.0404`** |

- **Per-fold nested-CV thresholds `t_oof` & operating modes:**
  - `scope_or_limitation`: `mv81_best_mode = "oof"`, `mv81_fold_thresholds = [0.200, 0.100, 0.200, 0.225, 0.100]`; `mv76_best_mode = "oof"`, `mv76_fold_thresholds = [0.225, 0.225, 0.225, 0.225, 0.225]`.
    - MV-81 `@0.50`: `P = 0.4000`, `R = 0.1842`, `F1 = 0.2523` (`TP = 28, FP = 42, FN = 124, TN = 3,191`, `predicted_yes = 70`).
    - MV-81 `@oof`: `P = 0.2963`, `R = 0.4211`, `F1 = 0.3478` (`TP = 64, FP = 152, FN = 88, TN = 3,081`, `predicted_yes = 216`).
    - MV-76 `@0.50`: `P = 0.4348`, `R = 0.1316`, `F1 = 0.2020` (`TP = 20, FP = 26, FN = 132, TN = 3,207`, `predicted_yes = 46`).
    - MV-76 `@oof`: `P = 0.4167`, `R = 0.3289`, `F1 = 0.3676` (`TP = 50, FP = 70, FN = 102, TN = 3,163`, `predicted_yes = 120`).
  - `boosted`: `mv81_best_mode = "0.50"`, `mv81_fold_thresholds = [0.125, 0.075, 0.500, 0.075, 0.125]`; `mv76_best_mode = "oof"`, `mv76_fold_thresholds = [0.100, 0.100, 0.175, 0.125, 0.100]`.
    - MV-81 `@0.50`: `P = 0.8889`, `R = 0.2286`, `F1 = 0.3636` (`TP = 8, FP = 1, FN = 27, TN = 3,531`, `predicted_yes = 9`).
    - MV-81 `@oof`: `P = 0.3750`, `R = 0.3429`, `F1 = 0.3582` (`TP = 12, FP = 20, FN = 23, TN = 3,512`, `predicted_yes = 32`).
    - MV-76 `@0.50`: `P = 0.0000`, `R = 0.0000`, `F1 = 0.0000` (`TP = 0, FP = 0, FN = 35, TN = 3,532`, `predicted_yes = 0`).
    - MV-76 `@oof`: `P = 0.2500`, `R = 0.1143`, `F1 = 0.1569` (`TP = 4, FP = 12, FN = 31, TN = 3,520`, `predicted_yes = 16`).

### 3. `mv67_subset_vs_mv76` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 81100`)

| Arm / Head | Eval sents (docs) | MV-81 kappa (95% CI) | MV-76 kappa (95% CI) | Paired delta `MV-81 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6732`** (`[0.6109, 0.7270]`) | `0.6692` (`[0.6055, 0.7255]`) | `+0.0040` (`[-0.0133, +0.0235]`) |
| `shared__hedged` | 1,145 (14) | **`0.8184`** (`[0.7679, 0.8706]`) | `0.8277` (`[0.7679, 0.8783]`) | `-0.0093` (`[-0.0352, +0.0156]`) |
| `shared__boosted` | 1,179 (14) | `0.3121` (`[-0.0014, 0.6982]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.3121` (`[-0.0014, +0.6982]`) |
| `shared__cites_source` | 1,124 (14) | **`0.6727`** (`[0.5025, 0.8199]`) | `0.6685` (`[0.5110, 0.8063]`) | `+0.0042` (`[-0.0447, +0.0458]`) |
| `shared__quantified` | 1,146 (14) | **`0.8881`** (`[0.8432, 0.9312]`) | `0.8753` (`[0.8157, 0.9208]`) | `+0.0129` (`[-0.0046, +0.0374]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7863`** (`[0.7220, 0.8302]`) | `0.7664` (`[0.6738, 0.8314]`) | `+0.0199` (`[-0.0184, +0.0659]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | **`0.7951`** (`[0.6774, 0.8938]`) | `0.7703` (`[0.6471, 0.8641]`) | `+0.0247` (`[-0.0230, +0.0810]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `0.0448` (`[-0.0178, 0.2300]`) | `0.0739` (`[-0.0132, 0.2941]`) | `-0.0291` (`[-0.0911, -0.0004]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | **`0.7532`** (`[0.6953, 0.8004]`) | `0.7671` (`[0.6974, 0.8283]`) | `-0.0139` (`[-0.0537, +0.0226]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | **`0.6193`** (`[0.4706, 0.7442]`) | `0.6064` (`[0.4641, 0.7457]`) | `+0.0128` (`[-0.0310, +0.0499]`) |

### 4. `mv64_subset_vs_mv76` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = true`, `seed = 81200`)

| Arm / Head | Eval sents (docs) | MV-81 kappa (95% CI) | MV-76 kappa (95% CI) | Paired delta `MV-81 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | **`0.7084`** (`[0.6611, 0.7534]`) | `0.7019` (`[0.6594, 0.7470]`) | `+0.0064` (`[-0.0189, +0.0297]`) |
| `shared__hedged` | 1,152 (24) | **`0.8079`** (`[0.7236, 0.8900]`) | `0.8295` (`[0.7555, 0.9027]`) | `-0.0216` (`[-0.0592, +0.0173]`) |
| `shared__boosted` | 1,191 (24) | **`0.4180`** (`[0.1653, 0.5985]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4180`** (`[+0.1653, +0.5985]`) |
| `shared__cites_source` | 1,130 (24) | **`0.6630`** (`[0.5271, 0.7912]`) | `0.6427` (`[0.5092, 0.7581]`) | `+0.0203` (`[-0.0441, +0.0789]`) |
| `shared__quantified` | 1,131 (24) | **`0.8551`** (`[0.7851, 0.9162]`) | `0.8441` (`[0.7695, 0.9061]`) | `+0.0110` (`[-0.0222, +0.0452]`) |
| `shared__evaluative` | 1,052 (24) | **`0.7689`** (`[0.7087, 0.8163]`) | `0.7422` (`[0.6952, 0.7860]`) | `+0.0267` (`[-0.0061, +0.0554]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | **`0.7191`** (`[0.5899, 0.8409]`) | `0.7307` (`[0.5922, 0.8539]`) | `-0.0116` (`[-0.0888, +0.0430]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.2194` (`[0.0765, 0.3600]`) | `0.1355` (`[0.0186, 0.2569]`) | `+0.0839` (`[-0.0507, +0.2130]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | **`0.7908`** (`[0.7295, 0.8452]`) | `0.7908` (`[0.7172, 0.8483]`) | `+0.0000` (`[-0.0331, +0.0363]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | **`0.8037`** (`[0.7150, 0.8794]`) | `0.7349` (`[0.6273, 0.8316]`) | `+0.0687` (`[+0.0000, +0.1494]`) |

### 5. `mv73_subset_vs_mv76` (`13` Docs / `1,201` Aligned Eval Sentences, `folds_identical = true`, `seed = 81300`)

| Arm / Head | Eval sents (docs) | MV-81 kappa (95% CI) | MV-76 kappa (95% CI) | Paired delta `MV-81 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (13) | **`0.6966`** (`[0.6356, 0.7545]`) | `0.6978` (`[0.6378, 0.7525]`) | `-0.0012` (`[-0.0200, +0.0186]`) |
| `shared__hedged` | 1,138 (13) | **`0.7747`** (`[0.6661, 0.8708]`) | `0.7778` (`[0.6801, 0.8559]`) | `-0.0031` (`[-0.0547, +0.0615]`) |
| `shared__boosted` | 1,197 (13) | `0.3324` (`[0.0000, 0.8885]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.3324` (`[+0.0000, +0.8885]`) |
| `shared__cites_source` | 1,112 (13) | **`0.8120`** (`[0.6907, 0.8975]`) | `0.8036` (`[0.6690, 0.9005]`) | `+0.0084` (`[-0.0199, +0.0462]`) |
| `shared__quantified` | 1,154 (13) | **`0.9334`** (`[0.8784, 0.9667]`) | `0.9331` (`[0.8723, 0.9684]`) | `+0.0003` (`[-0.0094, +0.0112]`) |
| `shared__evaluative` | 1,038 (13) | **`0.7167`** (`[0.6349, 0.7867]`) | `0.7423` (`[0.6521, 0.8029]`) | `-0.0256` (`[-0.0801, +0.0276]`) |
| `shared__comparative_or_contrastive` | 1,122 (13) | **`0.7161`** (`[0.5668, 0.8163]`) | `0.7819` (`[0.6866, 0.8562]`) | `-0.0658` (`[-0.1865, +0.0145]`) |
| `shared__scope_or_limitation` | 1,060 (13) | `0.2845` (`[0.1422, 0.4437]`) | `0.2245` (`[0.1194, 0.3746]`) | `+0.0600` (`[-0.0122, +0.1172]`) |
| `shared__causal_or_explanatory` | 1,076 (13) | **`0.7713`** (`[0.7022, 0.8286]`) | `0.7971` (`[0.7319, 0.8546]`) | `-0.0258` (`[-0.0539, -0.0019]`) |
| `shared__signposting_or_metadiscourse` | 1,157 (13) | **`0.6954`** (`[0.5854, 0.8192]`) | `0.7005` (`[0.5573, 0.8182]`) | `-0.0050` (`[-0.1034, +0.0876]`) |

## Pre-Registered Verdict (`evaluate_verdict`)

- **Verdict:** **`partial_gain_needs_more_positives`**
- **`non_rare_safe`:** `true` (`role_safe = true`: `role_delta_vs_mv76_shared_ci = [-0.0072, +0.0147]` with `ci_hi = +0.0147 >= -0.01`; `unsafe_passing_marks = []`: all `7/7` passing marks have `mv81_kappa >= 0.7082 >= 0.60` and `delta_vs_mv76_ci_hi >= +0.0061 >= -0.02`).
- **`any_rare_hits_bar`:** `false` (`rare_marks_hitting_bar = []`: `scope_or_limitation` `best_kappa = 0.3115 < 0.60`; `boosted` `best_kappa = 0.3611 < 0.60`).
- **`any_rare_sig_gain`:** `true` (`rare_marks_with_sig_gain = ['boosted']`: `boosted` `delta_oof_ci_lo = +0.0302 > 0.0`, `delta_pr_auc_ci_lo = +0.1693 > 0.0`, and `delta_best_ci_lo = +0.0822 > 0.0`; `scope_or_limitation` `delta_oof_ci_lo = -0.0669`, `delta_pr_auc_ci_lo = -0.0247`).
- **Provisional interpretation (LLM-built rehearsal only):** Positive-class loss weighting (`pos_weight = 10.0`) rescues the severely under-predicted `boosted` head (`0.98%` prevalence, `35` agreed positives) from a `0.0000` collapse to `0.3611` kappa and `0.4803` PR-AUC with zero collateral regression on `role` or any of the `7` passing marks; however, neither rare mark crosses the `0.60` bar on `3x` alone (`35` and `152` positives), confirming that more positive training examples (e.g., `5x` pooled data) are still needed alongside rare-mark `pos_weight`.

## Fold-0 Live Serving Export & Parity Check (`move_tagger_serve`)

- **Export (`fcb92b7ce7`, `cpu:2`, `1m8s`):** `move_tagger_serve export --run-dir /work/embed-write/output/moves/mv81-r313 --arm shared --fold 0 --out /work/embed-write/output/moves/mv81-r313/bundle-fold0` exited `0`, writing `bundle_sha256 = 9d1634d0fbd69f67d6e18e1ef26b440e53f07b56d30be443ffca17e424196702` (`n_models = 3`, seeds `81001, 81002, 81003` routed uniformly across all `10` active heads).
- **Live scoring (`4526780fae`, `gpu.3090:6GB + cpu:2`, `2m42s` wall, `52.4113 s` scoring):** `move_tagger_serve score --device cuda` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`) scored all `160` sections, `4,724` sentences, and `182` chunks (`serve-preds-fold0.jsonl` SHA-256 `fc1c7da52ffdfc67a400305e125bd1ae4dc951069780fae7bf766a51751664be`).
- **Fold-0 parity against `predictions.npz` (`d1f04581a1`, `cpu:2`):**
  - Fold-0 held-out eval sentences (`669/669`): **`max_abs_diff = 0.000e+00`** across all `10` heads, **`0` label mismatches** (`100.00%` exact parity).
  - All fold-0 document sentences (`827/827`): **`max_abs_diff = 0.000e+00`** across all `10` heads, **`0` label mismatches** (`100.00%` exact parity).

## Private Artifact SHA-256 Manifest (`/work/embed-write/output/moves/mv81-r313/`)

### Step 1 Freeze Files (Verified Unchanged)

- `sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `report_compat.json`: `78118198405d9a913a546cdaae2d8872dab2172d9e23fbf0a5378a875e6ac932`
- `table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `config.json`: `5e805288099139f1d344bbc10569fd476b7aa6914cfe338788f656f371c823c9`
- `plan.json`: `0d3bcfb144308c18aa4d87e901830b7de8557850375f078a8b8388a23d1b9261`
- `freeze.json`: `328d8331c845b340151145add89ddde92b8330ddf7c3d7f04f2a93d270623864`

### Step 2 Execution Artifacts (Private, Gitignored)

- `predictions.json`: `7d3a83f763c6b4db808f1a1ecb304032c49fc25584215f77b8e4caf8e8d73c02` (`28,213` bytes)
- `predictions.npz`: `7d780b749ae9022aaf693b667ee0b8e6ec7420897014f3f2b69edb526641530c` (`3,063,940` bytes)
- `results.json`: `bb57f41c6c88b35f9758a2d02c7acaf2f0c8702242a1cbb882b0e9c57607c74f` (`4,601` bytes)
- `compare.json`: `6c9f60b53b9d6fcde7cd39144fe3824952dbad76b5f6fdd723a9581ce246bfcc` (`48,425` bytes)
- `bundle-fold0/bundle.json`: `0b5d1cd257012348462608b846e9c02f45f26cf246f557bc45300e9fa33912bd` (`3,321` bytes; `bundle_sha256 = 9d1634d0fbd69f67d6e18e1ef26b440e53f07b56d30be443ffca17e424196702`)
- `serve-preds-fold0.jsonl`: `fc1c7da52ffdfc67a400305e125bd1ae4dc951069780fae7bf766a51751664be` (`6,245,256` bytes)
- `fold-0..4/`: `15` `shared-s8100{1,2,3}.{json,safetensors}` checkpoints (`3` per fold, `0` replacements).

## Residuals

- **Provisional LLM-built labels (D-110, D-112):** All labels come from two local LLMs (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired in product code by design:** `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py` and the exported `bundle-fold0/` remain unwired from product code until MV-46 / G-01 / G-04 pass.
- **Awaiting D-023 clean-room audit:** This PR must pass independent clean-room audit before reconciliation into `docs/todo.md` / `docs/todo-09-corpus.md`.
