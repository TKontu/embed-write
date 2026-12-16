# MV-84 · D-112 `5x` pooled `ModernBERT-large` (`395M`) multi-head encoder rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling all four D-023-audited zero-overlap D-112 batches: **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` sections; `26` retired v2 `refute_or_reject` roles masked while preserving all `9` shared marks), **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` sections), and **MV-78** (`2,404` sentences across `9` non-MV-33 discovery documents, `180` unique sections) — **`6,037` zero-overlap `main` evaluation sentences** across `24` non-MV-33 discovery documents, `7` corpus areas, `327` unique `(doc, sec)` sections, `353` tokenized units, and `7,241` total context sentences. All labels come from two local language models (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-84 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A459` (2026-12-16), following D-034-approved MV-84 Step 1 (`PR #1535`, merge `03e7e3b03fe656526e829fb97fa3538fd71d7816`, strong-model D-034 review on `gemini-4-neon-high` `ready-with-nits` `issuecomment-7764907027`, `0` blocking, `0` material, `3` minor nits).
- **Evidence-settled `5x` recipe (incorporating all four audited `3x` ablations at `$0.00` USD):** Local cached `answerdotai/ModernBERT-large` (`395M`, rev `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `bf16` autocast, `sdpa`), `include_heading_and_para_marks = false` (MV-77), `loss_weights = {role: 1.0, each of 9 marks: 1/9}` (sum `2.0`, 1:1 role:marks, MV-80), **`mark_pos_weights = {'boosted': 10.0}` ONLY** (`scope_or_limitation` and all `7` passing marks at `1.0`, MV-81), `arms = ['shared']` ONLY, `lr = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), fresh seeds `84001..84003` base / `84004..84006` replacement, subset bootstrap seeds `84100..84400`, and verbatim `24/24` + `9/9` MV-75/MV-76/MV-78 document folds (`0` document fold leakage).
- **Headline outcome (`results.json['complete'] = true`, pre-registered verdict `scales_beyond_3x`):**
  - Both parallel dual-RTX-3090 GPU fit jobs (`folds 0 1 2` under `a04a1e6342` and `folds 3 4` under `8894979c3f`) exited `0`, fitting **`15` base `shared` models** (`0` replacements, `0` stalled heads, `0` non-finite losses, `0` short cells; `shared_train_floor.ok = true` with minimum final training agreement **`0.9998`** [`0.999778` on `scope_or_limitation` and `1.000000` on all other `9` heads] across all `15` selected models and `150` head slots).
  - **Full `5x` held-out performance (`6,037` eval sents, `24` docs):** `shared__role = 0.7257` (`[0.6890, 0.7517]`, `ci_meets_bar = true`), **all `7/7` passing marks clear `0.60` AND `ci_meets_bar = true`** at default `0.50` (`0.7647..0.9328`: `quantified 0.9328`, `hedged 0.8725`, `causal_or_explanatory 0.8344`, `evaluative 0.7984`, `comparative_or_contrastive 0.7891`, `signposting_or_metadiscourse 0.7788`, `cites_source 0.7647`), `boosted = 0.4589` (`[0.3152, 0.5509]`, `PR-AUC = 0.5671`, `ROC-AUC = 0.9773`), and `scope_or_limitation = 0.2044` (`[0.1236, 0.2837]`, rising to `0.2752` under nested-CV `t_oof`, `delta_oof_vs_050 = +0.0707 [+0.0211, +0.1244]`).
  - **Pre-registered verdict (`evaluate_verdicts`):** **`scales_beyond_3x`** (`shared_train_floor_ok = true`, `non_regression_safe = true`, `role_safe = true`, `unsafe_passing_marks = []`):
    - **Significant `role` scaling on `3x` (`mv75_3x_subset_vs_mv76`, `24` docs / `3,633` sents):** `0.7137` vs `0.6911` (**`+0.0225`**, `[+0.0068, +0.0372]`, `role_3x_beats_mv76 = true`).
    - **Significant gains on `8/9` marks vs MV-76 at `0.50`:** `hedged` (`+0.0805`), `boosted` (`+0.4585`; `kappa_oof = 0.5295`, `PR-AUC = 0.5767` vs `0.1831`, `+0.3936 [+0.2092, +0.5304]`, `ROC-AUC = 0.9800`), `cites_source` (`+0.0967`), `quantified` (`+0.0354`), `evaluative` (`+0.0665`), `comparative_or_contrastive` (`+0.0429`), `causal_or_explanatory` (`+0.0325`), and `signposting_or_metadiscourse` (`+0.0689`) all have 95% CI lower bounds strictly `> 0.0`.
    - **Pure `3x -> 5x` data scaling (`mv75_3x_subset_vs_mv81`):** `shared__role` gains `+0.0195` (`[+0.0031, +0.0332]`), all `7/7` passing marks gain significantly (`+0.0277..+0.0926`, every CI lower bound `> 0.0`), and `boosted` rises further (`kappa_050: 0.3611 -> 0.4585`, `kappa_oof: 0.3521 -> 0.5295`, `PR-AUC: 0.4803 -> 0.5767`, `ROC-AUC: 0.9487 -> 0.9800`).
    - **MV-78 subset (`mv78_subset_vs_mv82_mv76`, `9` docs / `2,404` sents):** `shared__role = 0.7397` vs zero-shot `0.7191` (`+0.0206`, `[-0.0108, +0.0421]`), with `6/9` marks significantly ahead (`hedged +0.0812`, `boosted +0.4590`, `quantified +0.0431`, `evaluative +0.0484`, `comparative_or_contrastive +0.0746`, `causal_or_explanatory +0.0337`).
  - **Fold-0 live serving parity (`move_tagger_serve`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256 = fbc09324fb3107337b9aff22d510c3af14f32edc45e9acf3d25d0caf34f59c23`, `3` checkpoints `84001, 84002, 84003` routed uniformly across all `10` heads), and `score --device cuda` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`) scored all `327` sections (`7,241` sentences, `353` chunks) in `38.8612 s`, achieving **float32-exact probability parity (`max_abs_diff = 7.885e-08`) and `100.00%` label parity (`0` label mismatches across all `10` heads)** on both `1,252/1,252` fold-0 held-out eval sentences and `1,314/1,314` all fold-0 document context sentences.

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches, `0` mismatches under `gq` lease `96d7f70ded`) after execution:

- `experiments/preregistration/d112_pooled_5x_large_rehearsal.json`: `8b087bd7a37fa17dea28357a01be9406585023034ec87df25f9bd234eb8baa13`
- `experiments/d112_pooled_5x_large_rehearsal.py`: `989867dacf96729dcfcce3da768d653d69af0d58c74c6c54e0cb71b3042bd9f9`
- `/work/embed-write/output/moves/mv84-r313/sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
- `/work/embed-write/output/moves/mv84-r313/report_compat.json`: `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
- `/work/embed-write/output/moves/mv84-r313/table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
- `/work/embed-write/output/moves/mv84-r313/slice_map.json`: `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
- `/work/embed-write/output/moves/mv84-r313/config.json`: `27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527`
- `/work/embed-write/output/moves/mv84-r313/plan.json`: `b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a`
- `/work/embed-write/output/moves/mv84-r313/freeze.json`: `28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c`
- Prior fits/predictions in `/work/embed-write/output/moves/mv84-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- PR #1535 (`03e7e3b03fe656526e829fb97fa3538fd71d7816`, strong-model D-034 review `ready-with-nits` `issuecomment-7764907027`) confirmed merged on `main`.
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_5x_large_rehearsal.py`, `experiments/preregistration/d112_pooled_5x_large_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv84-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Both parallel RTX 3090 fit jobs claimed `-c gpu.3090:14GB -c cpu:2` to prevent co-scheduling OOM on 24 GB RTX 3090 while maintaining exact `bf16` parity with MV-76/MV-80/MV-81 and stocking both RTX 3090s in parallel (D-102). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `a04a1e6342` | `gpu.3090:14GB` + `cpu:2` (GPU 0) | 2 | `2h50m` GPU (`4h54m37s` w/ queue) | 0 | `complete: true`, `9` base models (`0` replacements), peak `9.4/14 GB` VRAM |
| Parallel GPU fit (folds `3 4`) | `8894979c3f` | `gpu.3090:14GB` + `cpu:2` (GPU 1) | 2 | `1h51m` GPU (`3h55m26s` w/ queue) | 0 | `complete: true`, `6` base models (`0` replacements), peak `9.2/14 GB` VRAM |
| Held-out `predict` | `de28eec4cd` | `gpu.3090:12GB` + `cpu:2` (GPU 0) | 2 | `1m10s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`50.354 s` GPU inference; peak `2.1/12 GB` VRAM) |
| Held-out `read` | `11ad99cbab` | `cpu:2` | 2 | `26s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` `shared` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `5b772da282` | `cpu:2` | 2 | `1m21s` | 0 | `bundle_sha256` written, `n_models = 3` (`84001..84003`) across `10` heads |
| Paired `compare` (`6` blocks + verdict) | `1c45b105b9` | `cpu:2` | 2 | `2m26s` | 0 | `compare.json` written (`6` blocks + `shared_train_floor` + `verdict = scales_beyond_3x`) |
| `move_tagger_serve score` (fold `0`, `cuda`) | `b7c8d413b4` | `gpu.3090:12GB` + `cpu:2` (GPU 0) | 2 | `1m23s` | 0 | `327` sections, `7,241` sentences, `353` chunks, `38.8612 s` scoring on RTX 3090 (`bfloat16 autocast`, `2.1/12 GB` VRAM) |
| Step 1 re-check, manifest & fold-0 parity | `96d7f70ded` / `77775b01c1` / `b6c3750402` | `cpu:2` | 2 | `<5s` each | 0 | `9/9` Step 1 SHA-256 unchanged; `1,252/1,252` eval & `1,314/1,314` all fold-0 context sents `max_abs_diff = 7.885e-08`, `0` label mismatches |

- **Combined GPU training time (`seconds` summed across `15` model logs):** `16,722.2 s` (`278.7 min`; all `shared`).
- **Peak PyTorch VRAM across all `15` fits:** `7,804.28 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `9.4 GB`).

## Fit, Replacement, Stall Counts & `shared_train_floor`

Base seeds: `84001, 84002, 84003`; replacement seeds: `84004, 84005, 84006` (`max_replacements = 3`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold weighted `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Peak PyTorch VRAM (MB) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 2,866.7 | 7,801.55 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 3,701.4 | 7,804.28 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 3,567.3 | 7,797.39 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 2,837.5 | 7,803.94 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 3,749.3 | 7,804.13 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **16,722.2** | **7,804.28** | **`5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls, `0` non-finite, `0` short)** |

- **`shared_train_floor` (`compare.json['shared_train_floor']`):** `bar = 0.60`, **`ok = true`**, `checked_models = 15`, `checked_head_slots = 150`, `failures = []`. Minimum final training agreement per head across all `15` selected models:
  - `role`: `1.000000` (`1.0000`)
  - `hedged`: `1.000000` (`1.0000`)
  - `boosted`: `1.000000` (`1.0000`)
  - `cites_source`: `1.000000` (`1.0000`)
  - `quantified`: `1.000000` (`1.0000`)
  - `evaluative`: `1.000000` (`1.0000`)
  - `comparative_or_contrastive`: `1.000000` (`1.0000`)
  - `scope_or_limitation`: `0.999778` (`0.9997778271495223`)
  - `causal_or_explanatory`: `1.000000` (`1.0000`)
  - `signposting_or_metadiscourse`: `1.000000` (`1.0000`)

## Pooled `5x` Held-Out Kappas & 95% CIs (`results.json`, `24` Docs / `6,037` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`7` corpus areas, `5` document-level folds, `327` unique sections, `353` tokenized units), LLM-built agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 84100`), `role_other_is_miss = false`, `bar = 0.60`, `arms = ['shared']`.

| Head | `mark_pos_weight` | Eval sents (docs) | MV-84 `shared` kappa (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | --- |
| `role` | n/a | 4,102 (24) | **`0.7257`** (`[0.6890, 0.7517]`) | **`true` / `true`** |
| `hedged` | `1.0` | 5,749 (24) | **`0.8725`** (`[0.8417, 0.9106]`) | **`true` / `true`** |
| `boosted` | **`10.0`** | 5,925 (24) | `0.4589` (`[0.3152, 0.5509]`) | `false` / `false` |
| `cites_source` | `1.0` | 5,465 (24) | **`0.7647`** (`[0.6701, 0.8573]`) | **`true` / `true`** |
| `quantified` | `1.0` | 5,734 (24) | **`0.9328`** (`[0.8956, 0.9512]`) | **`true` / `true`** |
| `evaluative` | `1.0` | 5,199 (24) | **`0.7984`** (`[0.7653, 0.8356]`) | **`true` / `true`** |
| `comparative_or_contrastive` | `1.0` | 5,699 (24) | **`0.7891`** (`[0.7232, 0.8446]`) | **`true` / `true`** |
| `scope_or_limitation` | `1.0` | 5,692 (24) | `0.2044` (`[0.1236, 0.2837]`) | `false` / `false` |
| `causal_or_explanatory` | `1.0` | 5,383 (24) | **`0.8344`** (`[0.7935, 0.8614]`) | **`true` / `true`** |
| `signposting_or_metadiscourse` | `1.0` | 5,814 (24) | **`0.7788`** (`[0.6953, 0.8410]`) | **`true` / `true`** |

## Pre-Registered Paired Comparisons (`compare.json`, All `6` Blocks)

> **D-034 Review Nit #1 (Rare-Mark Bootstrap Seed Provenance):** In `mv75_3x_subset_vs_mv76` and `mv75_3x_subset_vs_mv81`, the `shared_heads` sub-block seeds its `2,000`-draw document bootstrap as `84100 + head_idx` across all `10` heads (`shared__boosted` = `84102`, `shared__scope_or_limitation` = `84107`), whereas `rare_marks_calibrated` seeds as `84100 + rare_idx` across the `2` rare marks (`scope_or_limitation` = `84100`, `boosted` = `84101`). Default-`0.50` point estimates are identical between the two sub-blocks while 95% CIs differ slightly due to RNG seed offset. `evaluate_verdicts` reads `0.50` deltas strictly from `shared_heads` and `delta_pr_auc` strictly from `rare_marks_calibrated`; each table below states its exact source sub-block.

### 1. `mv75_3x_subset_vs_mv76` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 84100`)

#### 1a. `shared_heads` Sub-Block (`0.50` Threshold; Supplies `evaluate_verdicts` `0.50` Role & Mark Deltas)

| Arm / Head | Eval sents (docs) | MV-84 kappa (95% CI) | MV-76 kappa (95% CI) | Paired delta `MV-84 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.7137`** (`[0.6759, 0.7445]`) | `0.6911` (`[0.6589, 0.7173]`) | **`+0.0225`** (`[+0.0068, +0.0372]`) |
| `shared__hedged` | 3,435 (24) | **`0.8937`** (`[0.8529, 0.9259]`) | `0.8132` (`[0.7658, 0.8569]`) | **`+0.0805`** (`[+0.0487, +0.1066]`) |
| `shared__boosted` | 3,567 (24) | **`0.4585`** (`[0.2681, 0.5663]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4585`** (`[+0.2681, +0.5663]`) |
| `shared__cites_source` | 3,366 (24) | **`0.8015`** (`[0.7005, 0.8762]`) | `0.7048` (`[0.5856, 0.7969]`) | **`+0.0967`** (`[+0.0589, +0.1338]`) |
| `shared__quantified` | 3,431 (24) | **`0.9217`** (`[0.8791, 0.9509]`) | `0.8863` (`[0.8286, 0.9239]`) | **`+0.0354`** (`[+0.0141, +0.0620]`) |
| `shared__evaluative` | 3,137 (24) | **`0.8173`** (`[0.7747, 0.8590]`) | `0.7509` (`[0.7041, 0.7885]`) | **`+0.0665`** (`[+0.0380, +0.0967]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | **`0.8008`** (`[0.7161, 0.8576]`) | `0.7579` (`[0.6698, 0.8129]`) | **`+0.0429`** (`[+0.0127, +0.0731]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1815` (`[0.1116, 0.2608]`) | `0.1850` (`[0.0995, 0.2725]`) | `-0.0035` (`[-0.0582, +0.0820]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.8173`** (`[0.7797, 0.8474]`) | `0.7848` (`[0.7429, 0.8214]`) | **`+0.0325`** (`[+0.0152, +0.0510]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.7505`** (`[0.6606, 0.8367]`) | `0.6817` (`[0.5759, 0.7694]`) | **`+0.0689`** (`[+0.0220, +0.1224]`) |

#### 1b. `rare_marks_calibrated` Sub-Block (`35`-Point Nested-CV Grid `0.050..0.900`; Supplies `delta_pr_auc`, `delta_oof`, `delta_best`)

For `delta_best`, each model fixes its winning operating point once on the full sample before bootstrapping (`mv84_best_mode` and `baseline_best_mode`), with zero per-draw `max()`.

| Rare mark (`agreed_yes` / `agreed_sentences`) | Metric | MV-84 (95% CI) | MV-76 (95% CI) | Paired delta `MV-84 - MV-76` (95% CI) |
| --- | --- | ---: | ---: | ---: |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_050` | `0.1815` (`[0.1149, 0.2678]`) | `0.1850` (`[0.1007, 0.2818]`) | `-0.0035` (`[-0.0636, +0.0779]`) |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_oof` | `0.2920` (`[0.2346, 0.3567]`) | `0.3416` (`[0.2719, 0.3978]`) | `-0.0495` (`[-0.1110, +0.0249]`) |
| `scope_or_limitation` (`152 / 3,385`) | `best_kappa` (`oof` vs `oof`) | `0.2920` (`[0.2346, 0.3567]`) | `0.3416` (`[0.2719, 0.3978]`) | `-0.0495` (`[-0.1110, +0.0249]`) |
| `scope_or_limitation` (`152 / 3,385`) | `pr_auc` | `0.3100` (`[0.2463, 0.3863]`) | `0.2855` (`[0.2046, 0.3741]`) | `+0.0245` (`[-0.0297, +0.0818]`) |
| `scope_or_limitation` (`152 / 3,385`) | `roc_auc` | `0.8543` | `0.8624` | `-0.0081` |
| `boosted` (`35 / 3,567`) | `kappa_050` | **`0.4585`** (`[0.2597, 0.5697]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4585`** (`[+0.2597, +0.5697]`) |
| `boosted` (`35 / 3,567`) | `kappa_oof` | **`0.5295`** (`[0.3190, 0.6372]`) | `0.1516` (`[-0.0037, 0.3562]`) | **`+0.3778`** (`[+0.1365, +0.5422]`) |
| `boosted` (`35 / 3,567`) | `best_kappa` (`oof` vs `oof`) | **`0.5295`** (`[0.3190, 0.6372]`) | `0.1516` (`[-0.0037, 0.3562]`) | **`+0.3778`** (`[+0.1365, +0.5422]`) |
| `boosted` (`35 / 3,567`) | `pr_auc` | **`0.5767`** (`[0.3871, 0.7027]`) | `0.1831` (`[0.0821, 0.3485]`) | **`+0.3936`** (`[+0.2092, +0.5304]`) |
| `boosted` (`35 / 3,567`) | `roc_auc` | **`0.9800`** | `0.9084` | **`+0.0716`** |

- **Per-fold nested-CV thresholds `t_oof` & classification counts (`mv75_3x`):**
  - `scope_or_limitation`: `mv84_fold_thresholds = [0.125, 0.125, 0.150, 0.150, 0.125]`; `mv76_fold_thresholds = [0.225, 0.225, 0.225, 0.225, 0.225]`.
    - MV-84 `@0.50`: `P = 0.5455`, `R = 0.1184`, `F1 = 0.1946` (`TP = 18, FP = 15, FN = 134, TN = 3,218`, `predicted_yes = 33`).
    - MV-84 `@oof`: `P = 0.3675`, `R = 0.2829`, `F1 = 0.3197` (`TP = 43, FP = 74, FN = 109, TN = 3,159`, `predicted_yes = 117`).
  - `boosted`: `mv84_fold_thresholds = [0.625, 0.625, 0.600, 0.625, 0.625]`; `mv76_fold_thresholds = [0.100, 0.100, 0.175, 0.125, 0.100]`.
    - MV-84 `@0.50`: `P = 0.4706`, `R = 0.4571`, `F1 = 0.4638` (`TP = 16, FP = 18, FN = 19, TN = 3,514`, `predicted_yes = 34`).
    - MV-84 `@oof`: `P = 0.6400`, `R = 0.4571`, `F1 = 0.5333` (`TP = 16, FP = 9, FN = 19, TN = 3,523`, `predicted_yes = 25`).

### 2. `mv75_3x_subset_vs_mv81` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 84100`; Pure `3x -> 5x` Scaling)

#### 2a. `shared_heads` Sub-Block (`0.50` Threshold)

| Arm / Head | Eval sents (docs) | MV-84 kappa (95% CI) | MV-81 kappa (95% CI) | Paired delta `MV-84 - MV-81` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.7137`** (`[0.6759, 0.7445]`) | `0.6942` (`[0.6572, 0.7222]`) | **`+0.0195`** (`[+0.0031, +0.0332]`) |
| `shared__hedged` | 3,435 (24) | **`0.8937`** (`[0.8529, 0.9259]`) | `0.8012` (`[0.7525, 0.8500]`) | **`+0.0926`** (`[+0.0633, +0.1139]`) |
| `shared__boosted` | 3,567 (24) | `0.4585` (`[0.2681, 0.5663]`) | `0.3611` (`[0.1751, 0.5813]`) | `+0.0975` (`[-0.1750, +0.3060]`) |
| `shared__cites_source` | 3,366 (24) | **`0.8015`** (`[0.7005, 0.8762]`) | `0.7144` (`[0.5920, 0.8093]`) | **`+0.0871`** (`[+0.0480, +0.1212]`) |
| `shared__quantified` | 3,431 (24) | **`0.9217`** (`[0.8791, 0.9509]`) | `0.8939` (`[0.8445, 0.9267]`) | **`+0.0277`** (`[+0.0093, +0.0509]`) |
| `shared__evaluative` | 3,137 (24) | **`0.8173`** (`[0.7747, 0.8590]`) | `0.7597` (`[0.7168, 0.7974]`) | **`+0.0576`** (`[+0.0314, +0.0797]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | **`0.8008`** (`[0.7161, 0.8576]`) | `0.7460` (`[0.6461, 0.8142]`) | **`+0.0548`** (`[+0.0214, +0.0908]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1815` (`[0.1116, 0.2608]`) | `0.2305` (`[0.1296, 0.3294]`) | `-0.0490` (`[-0.1041, +0.0198]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.8173`** (`[0.7797, 0.8474]`) | `0.7717` (`[0.7317, 0.8092]`) | **`+0.0456`** (`[+0.0261, +0.0677]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.7505`** (`[0.6606, 0.8367]`) | `0.7082` (`[0.6205, 0.7939]`) | **`+0.0423`** (`[+0.0001, +0.0850]`) |

#### 2b. `rare_marks_calibrated` Sub-Block (`mv75_3x` vs MV-81)

| Rare mark (`agreed_yes` / `agreed_sentences`) | Metric | MV-84 (95% CI) | MV-81 (95% CI) | Paired delta `MV-84 - MV-81` (95% CI) |
| --- | --- | ---: | ---: | ---: |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_050` | `0.1815` (`[0.1149, 0.2678]`) | `0.2305` (`[0.1297, 0.3401]`) | `-0.0490` (`[-0.1062, +0.0203]`) |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_oof` | `0.2920` (`[0.2346, 0.3567]`) | `0.3115` (`[0.2519, 0.3658]`) | `-0.0195` (`[-0.0815, +0.0473]`) |
| `scope_or_limitation` (`152 / 3,385`) | `best_kappa` (`oof` vs `oof`) | `0.2920` (`[0.2346, 0.3567]`) | `0.3115` (`[0.2519, 0.3658]`) | `-0.0195` (`[-0.0815, +0.0473]`) |
| `scope_or_limitation` (`152 / 3,385`) | `pr_auc` | `0.3100` (`[0.2463, 0.3863]`) | `0.2837` (`[0.2035, 0.3766]`) | `+0.0263` (`[-0.0276, +0.0801]`) |
| `scope_or_limitation` (`152 / 3,385`) | `roc_auc` | `0.8543` | `0.8754` | `-0.0212` |
| `boosted` (`35 / 3,567`) | `kappa_050` | `0.4585` (`[0.2597, 0.5697]`) | `0.3611` (`[0.1722, 0.5867]`) | `+0.0975` (`[-0.1841, +0.3068]`) |
| `boosted` (`35 / 3,567`) | `kappa_oof` | `0.5295` (`[0.3190, 0.6372]`) | `0.3521` (`[0.2003, 0.4751]`) | `+0.1773` (`[-0.0506, +0.3513]`) |
| `boosted` (`35 / 3,567`) | `best_kappa` (`oof` vs `0.50`) | `0.5295` (`[0.3190, 0.6372]`) | `0.3611` (`[0.1722, 0.5867]`) | `+0.1684` (`[-0.0865, +0.3567]`) |
| `boosted` (`35 / 3,567`) | `pr_auc` | `0.5767` (`[0.3871, 0.7027]`) | `0.4803` (`[0.3207, 0.6330]`) | `+0.0964` (`[-0.0628, +0.2139]`) |
| `boosted` (`35 / 3,567`) | `roc_auc` | **`0.9800`** | `0.9487` | **`+0.0313`** |

### 3. `mv75_3x_subset_vs_mv75` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 84100`; vs `ModernBERT-base`)

| Arm / Head | Eval sents (docs) | MV-84 kappa (95% CI) | MV-75 kappa (95% CI) | Paired delta `MV-84 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.7137`** (`[0.6759, 0.7445]`) | `0.6440` (`[0.6095, 0.6713]`) | **`+0.0697`** (`[+0.0518, +0.0902]`) |
| `shared__hedged` | 3,435 (24) | **`0.8937`** (`[0.8529, 0.9259]`) | `0.8151` (`[0.7588, 0.8662]`) | **`+0.0786`** (`[+0.0455, +0.1109]`) |
| `shared__boosted` | 3,567 (24) | **`0.4585`** (`[0.2681, 0.5663]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4585`** (`[+0.2681, +0.5663]`) |
| `shared__cites_source` | 3,366 (24) | **`0.8015`** (`[0.7005, 0.8762]`) | `0.7347` (`[0.6048, 0.8310]`) | **`+0.0668`** (`[+0.0243, +0.1118]`) |
| `shared__quantified` | 3,431 (24) | **`0.9217`** (`[0.8791, 0.9509]`) | `0.8849` (`[0.8396, 0.9162]`) | **`+0.0368`** (`[+0.0134, +0.0654]`) |
| `shared__evaluative` | 3,137 (24) | **`0.8173`** (`[0.7747, 0.8590]`) | `0.7426` (`[0.6865, 0.7925]`) | **`+0.0747`** (`[+0.0494, +0.1061]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | **`0.8008`** (`[0.7161, 0.8576]`) | `0.7100` (`[0.6410, 0.7614]`) | **`+0.0908`** (`[+0.0417, +0.1376]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1815` (`[0.1116, 0.2608]`) | `0.1639` (`[0.0828, 0.2480]`) | `+0.0176` (`[-0.0345, +0.1018]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.8173`** (`[0.7797, 0.8474]`) | `0.7589` (`[0.7101, 0.8064]`) | **`+0.0584`** (`[+0.0314, +0.0835]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.7505`** (`[0.6606, 0.8367]`) | `0.6936` (`[0.5839, 0.7976]`) | **`+0.0570`** (`[+0.0135, +0.0962]`) |

### 4. `mv67_subset_scaling_curve` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 84200`; `1x -> 2x -> 3x -> 5x`)

| Arm / Head (`n`) | `1x` MV-69 | `2x` MV-74 | `3x` base MV-75 | `3x` large MV-76 | `5x` large MV-84 (95% CI) | Paired `MV-84 - MV-69` (95% CI) | Paired `MV-84 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared__role` (`826`) | `0.5350` | `0.6136` | `0.6296` | `0.6692` | **`0.6926`** (`[0.6336, 0.7450]`) | **`+0.1576`** (`[+0.1137, +0.2003]`) | `+0.0234` (`[-0.0018, +0.0486]`) |
| `shared__hedged` (`1,145`) | `0.5678` | `0.7614` | `0.8184` | `0.8277` | **`0.9466`** (`[0.9135, 0.9754]`) | **`+0.3787`** (`[+0.2940, +0.4608]`) | **`+0.1188`** (`[+0.0648, +0.1703]`) |
| `shared__boosted` (`1,179`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **`0.7171`** (`[0.4584, 0.8702]`) | **`+0.7171`** (`[+0.4584, +0.8702]`) | **`+0.7171`** (`[+0.4584, +0.8702]`) |
| `shared__cites_source` (`1,124`) | `0.4196` | `0.6636` | `0.6957` | `0.6685` | **`0.7658`** (`[0.5913, 0.8870]`) | **`+0.3463`** (`[+0.2371, +0.4319]`) | **`+0.0973`** (`[+0.0333, +0.1601]`) |
| `shared__quantified` (`1,146`) | `0.7758` | `0.8459` | `0.8938` | `0.8753` | **`0.9322`** (`[0.9130, 0.9609]`) | **`+0.1565`** (`[+0.0617, +0.2947]`) | **`+0.0570`** (`[+0.0111, +0.1184]`) |
| `shared__evaluative` (`1,047`) | `0.5552` | `0.7068` | `0.7572` | `0.7664` | **`0.8460`** (`[0.7879, 0.9019]`) | **`+0.2908`** (`[+0.1842, +0.3686]`) | **`+0.0795`** (`[+0.0398, +0.1347]`) |
| `shared__comparative_or_contrastive` (`1,150`) | `0.5047` | `0.6236` | `0.7100` | `0.7703` | **`0.8156`** (`[0.6992, 0.9047]`) | **`+0.3108`** (`[+0.2094, +0.4360]`) | `+0.0452` (`[-0.0043, +0.1079]`) |
| `shared__scope_or_limitation` (`1,170`) | `0.0000` | `0.0000` | `-0.0095` | `0.0739` | `0.2042` (`[-0.0074, 0.4582]`) | `+0.2042` (`[-0.0074, +0.4582]`) | `+0.1303` (`[-0.0007, +0.2878]`) |
| `shared__causal_or_explanatory` (`1,085`) | `0.6448` | `0.6979` | `0.7460` | `0.7671` | **`0.8022`** (`[0.7501, 0.8499]`) | **`+0.1574`** (`[+0.0933, +0.2300]`) | `+0.0350` (`[-0.0047, +0.0788]`) |
| `shared__signposting_or_metadiscourse` (`1,167`) | `0.4048` | `0.5365` | `0.6192` | `0.6064` | **`0.6869`** (`[0.5338, 0.8429]`) | **`+0.2822`** (`[+0.1667, +0.4178]`) | **`+0.0805`** (`[+0.0334, +0.1394]`) |

- **Additional paired scaling deltas on `mv67` (`14` docs / `1,212` sents):**
  - `MV-84 - MV-74` (`2x -> 5x`): `role +0.0790 [+0.0508, +0.1135]`, all `8/9` non-`scope` marks strictly `> 0.0` (`+0.0864..+0.7171`).
  - `MV-84 - MV-75` (`3x base -> 5x large`): `role +0.0630 [+0.0371, +0.0926]`, **all `9/9` marks** strictly `> 0.0` (`+0.0384..+0.7171`, including `scope_or_limitation +0.2137 [+0.0002, +0.4644]`).

### 5. `mv78_subset_vs_mv82_mv76` (`9` Docs / `2,404` Aligned Eval Sentences, `folds_identical = true`, `seed = 84300`)

| Arm / Head | Eval sents (docs) | MV-84 CV kappa (95% CI) | MV-82 (MV-76 zero-shot) kappa (95% CI) | Paired delta `MV-84 - MV-82` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 1,694 (9) | **`0.7397`** (`[0.6795, 0.7772]`) | `0.7191` (`[0.6714, 0.7542]`) | `+0.0206` (`[-0.0108, +0.0421]`) |
| `shared__hedged` | 2,314 (9) | **`0.8389`** (`[0.7927, 0.8853]`) | `0.7578` (`[0.6947, 0.8195]`) | **`+0.0812`** (`[+0.0316, +0.1366]`) |
| `shared__boosted` | 2,358 (9) | **`0.4590`** (`[0.1726, 0.6392]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4590`** (`[+0.1726, +0.6392]`) |
| `shared__cites_source` | 2,099 (9) | **`0.7125`** (`[0.5982, 0.8141]`) | `0.6449` (`[0.5114, 0.7981]`) | `+0.0676` (`[-0.0115, +0.1252]`) |
| `shared__quantified` | 2,303 (9) | **`0.9476`** (`[0.9204, 0.9638]`) | `0.9046` (`[0.8416, 0.9307]`) | **`+0.0431`** (`[+0.0242, +0.0832]`) |
| `shared__evaluative` | 2,062 (9) | **`0.7728`** (`[0.7186, 0.8339]`) | `0.7245` (`[0.6965, 0.7549]`) | **`+0.0484`** (`[+0.0128, +0.0800]`) |
| `shared__comparative_or_contrastive` | 2,279 (9) | **`0.7672`** (`[0.6587, 0.8596]`) | `0.6926` (`[0.5977, 0.7887]`) | **`+0.0746`** (`[+0.0373, +0.1223]`) |
| `shared__scope_or_limitation` | 2,307 (9) | `0.2716` (`[0.1128, 0.4117]`) | `0.1774` (`[0.0475, 0.3890]`) | `+0.0943` (`[-0.0223, +0.1354]`) |
| `shared__causal_or_explanatory` | 2,139 (9) | **`0.8574`** (`[0.7966, 0.8907]`) | `0.8238` (`[0.7727, 0.8462]`) | **`+0.0337`** (`[+0.0089, +0.0554]`) |
| `shared__signposting_or_metadiscourse` | 2,342 (9) | **`0.8309`** (`[0.7048, 0.8801]`) | `0.7692` (`[0.6600, 0.8049]`) | `+0.0617` (`[-0.0276, +0.1347]`) |

### 6. `pooled_5x_full_calibration` (`24` Docs / `6,037` Eval Sentences, Role Seed `84100`, Marks Seed `84400`, `35`-Point Nested-CV Grid `0.050..0.900`)

- **`shared__role`:** `0.7257` (`[0.6890, 0.7517]`, `4,102` agreed eval sents across `24` docs).

| Mark (`agreed_yes` / `agreed_total`) | `kappa_050` (95% CI) | `kappa_oof` (95% CI) | `delta_oof_vs_050` (95% CI) | `PR-AUC` | `ROC-AUC` | `Brier` | `ECE_10` | Per-fold `t_oof` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `hedged` (`439 / 5,749`) | `0.8725` (`[0.8398, 0.9118]`) | **`0.8834`** (`[0.8577, 0.9069]`) | `+0.0109` (`[-0.0172, +0.0326]`) | `0.9437` | `0.9863` | `0.0135` | `0.0065` | `[0.275, 0.300, 0.300, 0.300, 0.300]` |
| `boosted` (`53 / 5,925`) | `0.4589` (`[0.3202, 0.5568]`) | `0.4524` (`[0.2902, 0.5604]`) | `-0.0065` (`[-0.0557, +0.0256]`) | `0.5671` | `0.9773` | `0.0062` | `0.0049` | `[0.625, 0.425, 0.450, 0.425, 0.625]` |
| `cites_source` (`495 / 5,465`) | `0.7647` (`[0.6655, 0.8613]`) | **`0.7908`** (`[0.7173, 0.8675]`) | `+0.0261` (`[-0.0200, +0.0582]`) | `0.8879` | `0.9773` | `0.0261` | `0.0149` | `[0.200, 0.275, 0.275, 0.275, 0.275]` |
| `quantified` (`948 / 5,734`) | `0.9328` (`[0.8951, 0.9505]`) | **`0.9415`** (`[0.9084, 0.9567]`) | `+0.0087` (`[-0.0037, +0.0201]`) | `0.9839` | `0.9952` | `0.0138` | `0.0050` | `[0.350, 0.350, 0.350, 0.350, 0.350]` |
| `evaluative` (`999 / 5,199`) | `0.7984` (`[0.7662, 0.8352]`) | **`0.8224`** (`[0.7837, 0.8523]`) | **`+0.0240`** (`[+0.0007, +0.0417]`) | `0.9284` | `0.9791` | `0.0428` | `0.0134` | `[0.350, 0.350, 0.350, 0.350, 0.350]` |
| `comparative_or_contrastive` (`263 / 5,699`) | `0.7891` (`[0.7255, 0.8478]`) | **`0.8187`** (`[0.7626, 0.8634]`) | `+0.0296` (`[-0.0095, +0.0659]`) | `0.9013` | `0.9916` | `0.0127` | `0.0068` | `[0.275, 0.300, 0.275, 0.250, 0.300]` |
| `scope_or_limitation` (`191 / 5,692`) | `0.2044` (`[0.1252, 0.2808]`) | **`0.2752`** (`[0.2041, 0.3460]`) | **`+0.0707`** (`[+0.0211, +0.1244]`) | `0.2830` | `0.8645` | `0.0288` | `0.0188` | `[0.125, 0.125, 0.275, 0.125, 0.150]` |
| `causal_or_explanatory` (`1,046 / 5,383`) | `0.8344` (`[0.7923, 0.8612]`) | **`0.8391`** (`[0.7981, 0.8669]`) | `+0.0047` (`[-0.0049, +0.0134]`) | `0.9482` | `0.9847` | `0.0369` | `0.0104` | `[0.375, 0.375, 0.350, 0.375, 0.400]` |
| `signposting_or_metadiscourse` (`309 / 5,814`) | `0.7788` (`[0.6947, 0.8394]`) | **`0.8093`** (`[0.7650, 0.8494]`) | `+0.0305` (`[-0.0020, +0.0749]`) | `0.8912` | `0.9843` | `0.0149` | `0.0091` | `[0.325, 0.250, 0.250, 0.325, 0.350]` |

## Pre-Registered Verdict (`evaluate_verdicts`)

- **Verdict:** **`scales_beyond_3x`**
- **`shared_train_floor_ok`:** `true` (`15` models, `150` head slots, min agreement `0.9998`, `failures = []`).
- **`non_regression_safe`:** `true` (`role_safe = true`: `mv75_3x_vs_mv76_ci = [+0.0068, +0.0372]` with `ci_hi = +0.0372 >= -0.02`; `unsafe_passing_marks = []`: all `7/7` passing marks have `mv84_kappa >= 0.7505 >= 0.60` and `delta_vs_mv76_ci_hi >= +0.0510 >= -0.02`).
- **Triggered `scales_beyond_3x` clauses:**
  - `role_3x_beats_mv76 = true` (`mv75_3x_vs_mv76_delta = +0.0225`, `ci_lo = +0.0068 > 0.0`).
  - `sig_marks_vs_mv76_050` has **`8` marks** (`>= 3` bar): `['hedged', 'boosted', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive', 'causal_or_explanatory', 'signposting_or_metadiscourse']`.
  - (`mv78_beats_mv82_without_3x_drop = false` solely because `mv78_vs_mv82_ci = [-0.0108, +0.0421]` includes `0` on `9` docs, though point estimate is `+0.0206`.)
- **Secondary flags:** `boosted_pr_auc_vs_mv76_gain = true` (`+0.3936 [+0.2092, +0.5304]`), `scope_pr_auc_vs_mv76_gain = false` (`+0.0245 [-0.0297, +0.0818]`), `calibrated_gain_passing_marks_5x = ['evaluative']` (`+0.0240 [+0.0007, +0.0417]`).
- **Provisional interpretation (LLM-built rehearsal only):** Pooling to `5x` (`6,037` sentences) with the evidence-settled recipe (`1:1` loss weights, `mark_pos_weights = {'boosted': 10.0}` only, `include_heading_and_para_marks = false`) produces statistically significant scaling beyond `3x` on `role` AND on `8/9` marks vs MV-76 (and on `role` + `7/7` passing marks vs MV-81), pushing all `7/7` passing marks above the `0.60` CI lower-bound bar (`0.7647..0.9328` at `0.50`, `0.7908..0.9415` calibrated) and lifting `boosted` to `0.5295` calibrated (`PR-AUC 0.5767`, `ROC-AUC 0.9800` on `mv75_3x`; `0.4589` / `PR-AUC 0.5671` on full `5x`). Only `scope_or_limitation` remains structurally weak (`0.2044` at `0.50`, `0.2752` calibrated, `PR-AUC 0.2830`), consistent with label-definition ambiguity rather than sample-size scarcity alone.

## Fold-0 Live Serving Export & Parity Check (`move_tagger_serve`)

- **Export (`5b772da282`, `cpu:2`, `1m21s`):** `move_tagger_serve export --run-dir /work/embed-write/output/moves/mv84-r313 --arm shared --fold 0 --out /work/embed-write/output/moves/mv84-r313/bundle-fold0` exited `0`, writing `bundle_sha256 = fbc09324fb3107337b9aff22d510c3af14f32edc45e9acf3d25d0caf34f59c23` (`n_models = 3`, seeds `84001, 84002, 84003` routed uniformly across all `10` active heads).
- **Live scoring (`b7c8d413b4`, `gpu.3090:12GB + cpu:2`, `1m23s` wall, `38.8612 s` scoring):** `move_tagger_serve score --device cuda` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`, peak `2.1/12 GB` VRAM) scored all `327` sections, `7,241` sentences, and `353` chunks (`serve-preds-fold0.jsonl` SHA-256 `6eb2ce6f0cf4b9100813d3ca61c23e818fcfec7cb4f2b0a459cfc91892f8932b`).
- **Fold-0 parity against `predictions.npz` (`b6c3750402`, `cpu:2`):**
  - Fold-0 held-out eval sentences (`1,252/1,252`): **`max_abs_diff = 7.885e-08`** across all `10` heads, **`0` label mismatches** (`100.00%` exact label parity).
  - All fold-0 document context sentences (`1,314/1,314`): **`max_abs_diff = 7.885e-08`** across all `10` heads, **`0` label mismatches** (`100.00%` exact label parity).

## Private Artifact SHA-256 Manifest (`/work/embed-write/output/moves/mv84-r313/`)

### Step 1 Freeze Files (Verified Unchanged)

- `sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
- `report_compat.json`: `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
- `table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
- `slice_map.json`: `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
- `config.json`: `27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527`
- `plan.json`: `b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a`
- `freeze.json`: `28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c`

### Step 2 Execution Artifacts (Private, Gitignored)

- `predictions.json`: `4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0` (`28,213` bytes)
- `predictions.npz`: `8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8` (`4,694,956` bytes)
- `results.json`: `d6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45` (`4,600` bytes)
- `compare.json`: `f97b5374ecbcbb3ce9675579d1bff9b83d83af3b01e2c1a8e2ebcfa3f357dd7e` (`114,257` bytes)
- `bundle-fold0/bundle.json`: `218157177df51ef224ce63ecb5880aebe99bad0d8cd5201631b00d4a09595bad` (`3,321` bytes; `bundle_sha256 = fbc09324fb3107337b9aff22d510c3af14f32edc45e9acf3d25d0caf34f59c23`)
- `serve-preds-fold0.jsonl`: `6eb2ce6f0cf4b9100813d3ca61c23e818fcfec7cb4f2b0a459cfc91892f8932b` (`9,568,746` bytes)
- `fold-0..4/`: `15` `shared-s8400{1,2,3}.{json,safetensors}` checkpoints (`3` per fold, `0` replacements).

## Residuals

- **Provisional LLM-built labels (D-110, D-112):** All labels come from two local LLMs (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired in product code by design:** `experiments/d112_pooled_5x_large_rehearsal.py` and the exported `bundle-fold0/` remain unwired from product code until MV-46 / G-01 / G-04 pass.
- **Awaiting D-023 clean-room audit:** This PR must pass independent clean-room audit before reconciliation into `docs/todo.md` / `docs/todo-09-corpus.md`.
