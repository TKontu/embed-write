# MV-76 · D-112 `3x` pooled `ModernBERT-large` (`395M`) multi-head encoder rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, over `3,633` pooled `main` evaluation sentences across `24` non-MV-33 discovery documents, `7` corpus areas, `160` unique `(doc, sec)` sections, and `182` tokenized units). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-76 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A435` (2026-12-16), following MV-76 Step 1 (`PR #1511`, merge `a390063`, strong-model D-034 review `ready` `issuecomment-7753580675`, `0` blocking, `0` material, `0` minor).
- **Controlled design (backbone scaling `ModernBERT-base` `149M` -> `ModernBERT-large` `395M` at `$0.00` USD):** Hold the exact `3x` pooled D-112 dataset, verbatim `24/24` MV-74/MV-75 document folds, tokenization (`plan_token_ids_sha256` and `plan_targets_sha256` byte-identical to MV-75), balanced loss weights (`role = 1.0`, each of `9` marks `= 1/9`, total sum `2.0`), `arms = ['shared', 'only:role']`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, and `stall[h].epoch_share = 0.5` (`judge_ep = 12`, `threshold = 0.95`) constant while scaling the shared encoder to local `answerdotai/ModernBERT-large` (`395M`, revision `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `bf16` autocast, `sdpa`) with MV-52's winning learning rate **`lr = 5e-5`**, `max_replacements = 3`, and fresh MV-76 seeds (`76001..76003` base, `76004..76006` replacement, subset bootstrap seeds `76100` / `76200` / `76300`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` under `ce1e47ef9a` and `folds 3 4` under `3b788fc5da`) exited `0`, fitting **`31` models** (`16` `shared` [`15` base + `1` replacement `fold-1/shared-s76004`], `15` `only:role` [`15` base + `0` replacements]; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`0.7873`** overall across all `30` selected models — `0.7873` (`0.787258`) on slow-starting `fold-1/only_3a_role-s76003` (`role`, ep-12 loss `1.6409 < 1.8074` stall threshold) and **`0.9990`** (`0.998997`) across all `15` selected `shared` models).
  - The MV-52 stall-replacement mechanism worked as designed: `fold-1/shared-s76003` stalled at epoch 12 across all `10` heads (`role` loss `1.8078 >= 0.95 * 1.9025 = 1.8074`, final agreement `0.7321`), and replacement seed `fold-1/shared-s76004` converged cleanly (`role` epoch-12 loss `0.3200`, final agreement `1.0000`, `0` stalled heads).
  - **Pooled `24`-doc / `3,633`-sentence held-out kappas (`results.json`):**
    - **`role` clears both the `0.60` point bar AND the `0.60` 95% CI lower-bound bar (`ci_meets_bar = true`) on both arms:** `shared = 0.6911` (`[0.6596, 0.7179]`) vs. `only:role = 0.7037` (`[0.6644, 0.7351]`), with interference **`D = -0.0125`** (`[-0.0296, +0.0065]`, `margin = 0.02`, **`costs_more_than_margin = false`**).
    - **`7/9` marks clear the `0.60` point bar, and `5/9` clear the `0.60` 95% CI lower-bound bar (`ci_meets_bar = true`):** `quantified = 0.8863` (`[0.8300, 0.9246]`), `hedged = 0.8132` (`[0.7644, 0.8544]`), `causal_or_explanatory = 0.7848` (`[0.7370, 0.8209]`), `comparative_or_contrastive = 0.7579` (`[0.6760, 0.8142]`), `evaluative = 0.7509` (`[0.7043, 0.7855]`), `cites_source = 0.7048` (`[0.5780, 0.7993]`), and `signposting_or_metadiscourse = 0.6817` (`[0.5732, 0.7693]`). `scope_or_limitation` reached `0.1850` (`[0.1027, 0.2856]`, strictly positive 95% CI, `152` agreed positives), while `boosted` remained `0.0000` (`35` agreed positives).
  - **Pre-registered paired backbone-scaling comparisons vs. MV-75 (`ModernBERT-base`, identical `3x` data & `24/24` folds, `subset_compare.json`):**
    - **`pooled_3x_vs_mv75` (`24` docs / `3,633` sents, `folds_identical = true`, `seed = 76100`):** Scaling `ModernBERT-base -> ModernBERT-large` produced strictly positive 95% paired bootstrap gains on **`shared__role` (`+0.0472`, `[+0.0254, +0.0724]`, `0.6440 -> 0.6911`)**, **`only:role__role` (`+0.0649`, `[+0.0468, +0.0845]`, `0.6388 -> 0.7037`)**, **`shared__comparative_or_contrastive` (`+0.0479`, `[+0.0081, +0.0877]`, `0.7100 -> 0.7579`)**, and **`shared__causal_or_explanatory` (`+0.0260`, `[+0.0053, +0.0450]`, `0.7589 -> 0.7848`)**. Both `role` arms improved with strictly positive 95% CIs on **all three individual slices** (`mv67`: `+0.0396` / `+0.0472`, `mv64`: `+0.0527` / `+0.0725`, `mv73`: `+0.0496` / `+0.0750`). Marks were broadly flat-to-positive on pooled `3x` (`scope_or_limitation` `+0.0211`, `evaluative` `+0.0082`, `quantified` `+0.0014`, `hedged` `-0.0019`, `signposting_or_metadiscourse` `-0.0119`, `cites_source` `-0.0300` [`[-0.0773, +0.0194]`, driven by `-0.0762` on `mv64`], `boosted` `+0.0000`).
  - **Fold-0 live serving parity (`move_tagger_serve`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256: 6dffb6fbb59f084205ac78d6e925c5230d5c829380e876ba83222ab47d85ddf3`, `3` unique checkpoints `76001, 76002, 76003` routed uniformly across all `10` heads), and `score --device cuda` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `669/669` fold-0 held-out eval sentences and `827/827` all fold-0 document sentences, `0` label mismatches across all `10` heads)** in `45.9098 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches) after execution:

- `experiments/preregistration/d112_pooled_3x_large_rehearsal.json`: `bc3ee8b56b8309fe32e90f62c8469c3aefc31d9ba5f7b37632ee44bb5e4e5ca3`
- `experiments/d112_pooled_3x_large_rehearsal.py`: `af5ea15793b0811133084d1309b8cc33586e871dc759f8d13f9521019f6981e2`
- `/work/embed-write/output/moves/mv76-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv76-r313/report_compat.json`: `5276b48e37ae4d0c766b5ceb34b15996455ee5ce8dc9c29f8d15f4f570168278`
- `/work/embed-write/output/moves/mv76-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv76-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv76-r313/config.json`: `51bee0d4fe97fa1f476c911380e8c0406b2171e1d16f1c425dadc1edf7847c9f`
- `/work/embed-write/output/moves/mv76-r313/plan.json`: `7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137`
- `/work/embed-write/output/moves/mv76-r313/freeze.json`: `d39bc83b9d2e273236e5c92a7b20831ce20634f8dc2d9571b5278cee78dce627`
- Prior fits/predictions in `/work/embed-write/output/moves/mv76-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- PR #1511 (`a390063`, strong-model D-034 review `ready` `issuecomment-7753580675`) confirmed merged on `main`.
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_3x_large_rehearsal.py`, `experiments/preregistration/d112_pooled_3x_large_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv76-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Both dual-3090 fit jobs claimed `-c gpu.3090:1 -c cpu:2` for full 24 GB VRAM headroom and exact `bf16` hardware parity with MV-75 while stocking both RTX 3090s in parallel (D-102); both fit estimates were honestly revised mid-run via `gq revise` once fold 0 / fold 3 completed (and `ce1e47ef9a` again after `fold-1/shared-s76004` triggered). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `ce1e47ef9a` | `gpu.3090:1` + `cpu:2` (GPU 0) | 2 | `3h3m37s` | 0 | `complete: true`, `19` models checked (`18` base + `1` replacement `fold-1/shared-s76004`), peak `9.3 GB` VRAM |
| Parallel GPU fit (folds `3 4`) | `3b788fc5da` | `gpu.3090:1` + `cpu:2` (GPU 1) | 2 | `2h1m29s` | 0 | `complete: true`, `12` models checked (`12` base + `0` replacements), peak `9.4 GB` VRAM |
| Held-out `predict` | `af2b7277da` | `gpu.3090:12GB` + `cpu:2` (GPU 0) | 2 | `11m57s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`148.376 s` GPU inference; peak `2.0 GB` VRAM) |
| Held-out `read` | `522a3f6031` | `cpu:4` | 4 | `33s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| Paired subset `compare` | `a9f4bea58a` | `cpu:4` | 4 | `1m40s` | 0 | `subset_compare.json` written (all `9` comparison blocks vs MV-75, MV-74, MV-69, MV-68 + standalone MV-73) |
| `move_tagger_serve export` (`shared`, fold `0`) | `9bbd42f4bc` | `cpu:2` | 2 | `1m34s` | 0 | `bundle_sha256` written, `n_models = 3` (`76001..76003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `b9542a495e` | `gpu.3090:12GB` + `cpu:2` (GPU 0) | 2 | `2m14s` | 0 | `160` sections, `4,724` sentences, `182` chunks, `45.9098 s` scoring (peak `2.1 GB` VRAM) |
| Fold-0 parity & manifest verification | `fbb7eed190` | `cpu:2` | 2 | `<5s` | 0 | `669/669` eval & `827/827` all fold-0 sentences, `max_abs_diff = 0.000e+00`, `0` label mismatches |

- **Combined GPU training time (`seconds` summed across `31` model logs):** `18,162.1 s` (`302.7 min`; `shared`: `9,512.8 s` / `158.5 min` across `16` fits, `only:role`: `8,649.3 s` / `144.2 min` across `15` fits).
- **Peak PyTorch VRAM across all `31` fits:** `7,804.50 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `9.4 GB`).
- **`gq advice` note for future `ModernBERT-large` runs:** `gq` recorded `9.4/24 GB` peak VRAM and ~`66–67%` card load, suggesting `-c gpu.3090:12GB` is sufficient for future `ModernBERT-large` fits without full-card reservation.

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `76001, 76002, 76003`; replacement seeds: `76004, 76005, 76006` (`max_replacements = 3`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 1,645.6 | None (`0`) |
| `shared` | 1 | 3 | 1 | 4 | 2,467.0 | `s76003` stalled on all `10` heads (`role` ep-12 loss `1.8078 >= 0.95 * 1.9025`); replaced cleanly by `s76004` (`0` stalls) |
| `shared` | 2 | 3 | 0 | 3 | 1,762.9 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 1,615.5 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 2,021.8 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **1** | **16** | **9,512.8** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`1` stalled seed replaced) |
| `only:role` | 0 | 3 | 0 | 3 | 1,524.8 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 2,103.6 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 1,447.1 | None (`0`) |
| `only:role` | 3 | 3 | 0 | 3 | 1,513.9 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 2,059.9 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **8,649.3** | `5/5` folds reached `3/3` non-stalled finite seeds (`0` stalls) |
| **Combined** | **0–4** | **30** | **1** | **31** | **18,162.1** | `0` non-finite models; `0` short cells; `1` stalled seed cleanly replaced |

- **`results.json['stalled']` counts by arm and head:** `1` across each of the `10` heads on `shared` (the single replaced model `fold-1/shared-s76003`), `0` on `only:role`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `30` selected models and all active heads was **`0.7873`** [`0.787258`, on slow-starting `fold-1/only_3a_role-s76003` `role`, ep-12 loss `1.6409 < 1.8074`], with **`0.9990`** [`0.998997`] across the `15` selected `shared` models; across all `31` fitted models including the excluded stalled `fold-1/shared-s76003`, minimum final agreement was `0.7321`).

## Pooled Held-Out Kappas, 95% CIs, and Interference `D` (`24` Docs / `3,633` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `7` corpus areas, `5` document-level folds), LLM-built agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 76100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

| Head | Eval sentences (docs) | MV-76 `shared` kappa (95% CI) | MV-76 `only:role` kappa (95% CI) | MV-76 `D = shared - only:role` (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | --- |
| `role` | 2,408 (24) | **`0.6911`** (`[0.6596, 0.7179]`) | **`0.7037`** (`[0.6644, 0.7351]`) | **`-0.0125`** (`[-0.0296, +0.0065]`) | **`true` / `true`** |
| `hedged` | 3,435 (24) | **`0.8132`** (`[0.7644, 0.8544]`) | n/a | n/a | **`true` / `true`** |
| `boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `cites_source` | 3,366 (24) | **`0.7048`** (`[0.5780, 0.7993]`) | n/a | n/a | **`true`** / `false` |
| `quantified` | 3,431 (24) | **`0.8863`** (`[0.8300, 0.9246]`) | n/a | n/a | **`true` / `true`** |
| `evaluative` | 3,137 (24) | **`0.7509`** (`[0.7043, 0.7855]`) | n/a | n/a | **`true` / `true`** |
| `comparative_or_contrastive` | 3,420 (24) | **`0.7579`** (`[0.6760, 0.8142]`) | n/a | n/a | **`true` / `true`** |
| `scope_or_limitation` | 3,385 (24) | `0.1850` (`[0.1027, 0.2856]`) | n/a | n/a | `false` / `false` |
| `causal_or_explanatory` | 3,244 (24) | **`0.7848`** (`[0.7370, 0.8209]`) | n/a | n/a | **`true` / `true`** |
| `signposting_or_metadiscourse` | 3,472 (24) | **`0.6817`** (`[0.5732, 0.7693]`) | n/a | n/a | **`true`** / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`):**
  - **`D = -0.0125`** (`[-0.0296, +0.0065]`), `margin = 0.02`, **`costs_more_than_margin = false`**.
  - Leave-one-seed-slot-out sensitivity:
    - `D_without_1`: **`+0.0122`** (`[-0.0098, +0.0378]`)
    - `D_without_2`: **`-0.0039`** (`[-0.0163, +0.0091]`)
    - `D_without_3`: **`-0.0158`** (`[-0.0302, -0.0006]`)

## Pre-Registered Paired Backbone-Scaling Comparisons vs. MV-75 (`ModernBERT-base`, `subset_compare.json`)

All four comparisons below hold the `3x` pooled dataset, tokenization, and `24/24` document folds byte-for-byte identical (`folds_identical = true`), isolating **`ModernBERT-large` (`395M`, `lr = 5e-5`, MV-76) minus `ModernBERT-base` (`149M`, `lr = 1e-4`, MV-75)**.

### 1. `pooled_3x_vs_mv75` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 76100`)

| Arm / Head | Eval sents (docs) | MV-76 `ModernBERT-large` kappa (95% CI) | MV-75 `ModernBERT-base` kappa (95% CI) | Paired delta `MV-76 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.6911`** (`[0.6596, 0.7179]`) | `0.6440` (`[0.6099, 0.6712]`) | **`+0.0472`** (`[+0.0254, +0.0724]`) |
| `only:role__role` | 2,408 (24) | **`0.7037`** (`[0.6636, 0.7361]`) | `0.6388` (`[0.5973, 0.6705]`) | **`+0.0649`** (`[+0.0468, +0.0845]`) |
| `shared__hedged` | 3,435 (24) | **`0.8132`** (`[0.7637, 0.8549]`) | `0.8151` (`[0.7587, 0.8663]`) | `-0.0019` (`[-0.0297, +0.0272]`) |
| `shared__boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 3,366 (24) | **`0.7048`** (`[0.5784, 0.7970]`) | `0.7347` (`[0.6009, 0.8311]`) | `-0.0300` (`[-0.0773, +0.0194]`) |
| `shared__quantified` | 3,431 (24) | **`0.8863`** (`[0.8273, 0.9245]`) | `0.8849` (`[0.8395, 0.9156]`) | `+0.0014` (`[-0.0209, +0.0223]`) |
| `shared__evaluative` | 3,137 (24) | **`0.7509`** (`[0.7044, 0.7856]`) | `0.7426` (`[0.6890, 0.7878]`) | `+0.0082` (`[-0.0171, +0.0371]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | **`0.7579`** (`[0.6783, 0.8109]`) | `0.7100` (`[0.6420, 0.7615]`) | **`+0.0479`** (`[+0.0081, +0.0877]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1850` (`[0.0965, 0.2820]`) | `0.1639` (`[0.0845, 0.2576]`) | `+0.0211` (`[-0.0222, +0.0607]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.7848`** (`[0.7413, 0.8217]`) | `0.7589` (`[0.7107, 0.8069]`) | **`+0.0260`** (`[+0.0053, +0.0450]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.6817`** (`[0.5726, 0.7720]`) | `0.6936` (`[0.5820, 0.8009]`) | `-0.0119` (`[-0.0759, +0.0450]`) |

### 2. `mv67_subset_vs_mv75` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 76100`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-75 kappa (95% CI) | Paired delta `MV-76 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6692`** (`[0.6042, 0.7258]`) | `0.6296` (`[0.5642, 0.6948]`) | **`+0.0396`** (`[+0.0057, +0.0771]`) |
| `only:role__role` | 826 (14) | **`0.6866`** (`[0.6054, 0.7443]`) | `0.6395` (`[0.5614, 0.6998]`) | **`+0.0472`** (`[+0.0229, +0.0715]`) |
| `shared__hedged` | 1,145 (14) | **`0.8277`** (`[0.7702, 0.8783]`) | `0.8184` (`[0.7611, 0.8771]`) | `+0.0093` (`[-0.0343, +0.0477]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | **`0.6685`** (`[0.4911, 0.8015]`) | `0.6957` (`[0.4741, 0.8423]`) | `-0.0272` (`[-0.1013, +0.0610]`) |
| `shared__quantified` | 1,146 (14) | **`0.8753`** (`[0.8182, 0.9229]`) | `0.8938` (`[0.8587, 0.9277]`) | `-0.0186` (`[-0.0653, +0.0202]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7664`** (`[0.6763, 0.8327]`) | `0.7572` (`[0.6728, 0.8250]`) | `+0.0092` (`[-0.0242, +0.0449]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | **`0.7703`** (`[0.6519, 0.8621]`) | `0.7100` (`[0.5854, 0.8235]`) | `+0.0603` (`[-0.0240, +0.1415]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `0.0739` (`[-0.0127, 0.3102]`) | `-0.0095` (`[-0.0142, -0.0030]`) | `+0.0834` (`[-0.0012, +0.3162]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | **`0.7671`** (`[0.6918, 0.8292]`) | `0.7460` (`[0.6719, 0.8109]`) | `+0.0211` (`[-0.0183, +0.0657]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | **`0.6064`** (`[0.4602, 0.7430]`) | `0.6192` (`[0.4598, 0.7748]`) | `-0.0127` (`[-0.0740, +0.0306]`) |

### 3. `mv64_subset_vs_mv75` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = true`, `seed = 76200`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-75 kappa (95% CI) | Paired delta `MV-76 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | **`0.7019`** (`[0.6575, 0.7437]`) | `0.6492` (`[0.5884, 0.7056]`) | **`+0.0527`** (`[+0.0160, +0.0891]`) |
| `only:role__role` | 756 (24) | **`0.7135`** (`[0.6755, 0.7523]`) | `0.6410` (`[0.5926, 0.6903]`) | **`+0.0725`** (`[+0.0448, +0.1008]`) |
| `shared__hedged` | 1,152 (24) | **`0.8295`** (`[0.7522, 0.9031]`) | `0.8143` (`[0.7294, 0.8896]`) | `+0.0152` (`[-0.0290, +0.0665]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | **`0.6427`** (`[0.5100, 0.7614]`) | `0.7189` (`[0.6082, 0.8140]`) | `-0.0762` (`[-0.1507, -0.0055]`) |
| `shared__quantified` | 1,131 (24) | **`0.8441`** (`[0.7703, 0.9038]`) | `0.8434` (`[0.7721, 0.9042]`) | `+0.0008` (`[-0.0264, +0.0309]`) |
| `shared__evaluative` | 1,052 (24) | **`0.7422`** (`[0.6976, 0.7856]`) | `0.7689` (`[0.7103, 0.8267]`) | `-0.0267` (`[-0.0791, +0.0244]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | **`0.7307`** (`[0.5889, 0.8475]`) | `0.6935` (`[0.5839, 0.7892]`) | `+0.0372` (`[-0.0248, +0.1094]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1355` (`[0.0217, 0.2584]`) | `0.1879` (`[0.0598, 0.3050]`) | `-0.0524` (`[-0.1315, +0.0000]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | **`0.7908`** (`[0.7140, 0.8455]`) | `0.7591` (`[0.6923, 0.8148]`) | `+0.0317` (`[-0.0079, +0.0655]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | **`0.7349`** (`[0.6256, 0.8341]`) | `0.7853` (`[0.6903, 0.8744]`) | `-0.0504` (`[-0.1504, +0.0387]`) |

### 4. `mv73_subset_vs_mv75` (`13` Docs / `1,201` Aligned Eval Sentences, `folds_identical = true`, `seed = 76300`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-75 kappa (95% CI) | Paired delta `MV-76 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (13) | **`0.6978`** (`[0.6341, 0.7518]`) | `0.6482` (`[0.5813, 0.7016]`) | **`+0.0496`** (`[+0.0086, +0.0885]`) |
| `only:role__role` | 826 (13) | **`0.7060`** (`[0.6429, 0.7591]`) | `0.6310` (`[0.5584, 0.6883]`) | **`+0.0750`** (`[+0.0376, +0.1190]`) |
| `shared__hedged` | 1,138 (13) | **`0.7778`** (`[0.6768, 0.8559]`) | `0.8122` (`[0.7083, 0.8934]`) | `-0.0344` (`[-0.0808, +0.0051]`) |
| `shared__boosted` | 1,197 (13) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,112 (13) | **`0.8036`** (`[0.6629, 0.8987]`) | `0.7976` (`[0.6416, 0.9055]`) | `+0.0060` (`[-0.0528, +0.0788]`) |
| `shared__quantified` | 1,154 (13) | **`0.9331`** (`[0.8700, 0.9679]`) | `0.9140` (`[0.8601, 0.9547]`) | `+0.0191` (`[-0.0045, +0.0407]`) |
| `shared__evaluative` | 1,038 (13) | **`0.7423`** (`[0.6612, 0.8013]`) | `0.6935` (`[0.6168, 0.7495]`) | **`+0.0489`** (`[+0.0051, +0.0985]`) |
| `shared__comparative_or_contrastive` | 1,122 (13) | **`0.7819`** (`[0.6790, 0.8533]`) | `0.7348` (`[0.5972, 0.8309]`) | `+0.0472` (`[-0.0080, +0.1107]`) |
| `shared__scope_or_limitation` | 1,060 (13) | `0.2245` (`[0.1194, 0.3840]`) | `0.1820` (`[0.0811, 0.3329]`) | **`+0.0425`** (`[+0.0027, +0.1092]`) |
| `shared__causal_or_explanatory` | 1,076 (13) | **`0.7971`** (`[0.7317, 0.8539]`) | `0.7722` (`[0.7022, 0.8317]`) | `+0.0249` (`[-0.0028, +0.0596]`) |
| `shared__signposting_or_metadiscourse` | 1,157 (13) | **`0.7005`** (`[0.5632, 0.8264]`) | `0.6640` (`[0.5139, 0.8322]`) | `+0.0364` (`[-0.0422, +0.1213]`) |

## Pre-Registered Paired Comparisons vs. MV-74, MV-69, MV-68 & Standalone MV-73 (`subset_compare.json`)

### 5. `mv67_subset_vs_mv69` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 76100`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-69 `1x` base kappa (95% CI) | Paired delta `MV-76 - MV-69` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6692`** (`[0.6042, 0.7258]`) | `0.5350` (`[0.4749, 0.5955]`) | **`+0.1342`** (`[+0.0794, +0.1876]`) |
| `only:role__role` | 826 (14) | **`0.6866`** (`[0.6054, 0.7443]`) | `0.5378` (`[0.4795, 0.5901]`) | **`+0.1489`** (`[+0.1042, +0.1914]`) |
| `shared__hedged` | 1,145 (14) | **`0.8277`** (`[0.7702, 0.8783]`) | `0.5678` (`[0.4880, 0.6496]`) | **`+0.2599`** (`[+0.1862, +0.3244]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | **`0.6685`** (`[0.4911, 0.8015]`) | `0.4196` (`[0.2845, 0.5597]`) | **`+0.2489`** (`[+0.1438, +0.3628]`) |
| `shared__quantified` | 1,146 (14) | **`0.8753`** (`[0.8182, 0.9229]`) | `0.7758` (`[0.6577, 0.8581]`) | **`+0.0995`** (`[+0.0366, +0.1987]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7664`** (`[0.6763, 0.8327]`) | `0.5552` (`[0.4807, 0.6278]`) | **`+0.2113`** (`[+0.1029, +0.2945]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | **`0.7703`** (`[0.6519, 0.8621]`) | `0.5047` (`[0.3615, 0.6275]`) | **`+0.2656`** (`[+0.1536, +0.3899]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `0.0739` (`[-0.0127, 0.3102]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0739` (`[-0.0127, +0.3102]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | **`0.7671`** (`[0.6918, 0.8292]`) | `0.6448` (`[0.5465, 0.7298]`) | **`+0.1224`** (`[+0.0469, +0.2084]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | **`0.6064`** (`[0.4602, 0.7430]`) | `0.4048` (`[0.2927, 0.5221]`) | **`+0.2017`** (`[+0.1124, +0.2956]`) |

### 6. `mv67_subset_vs_mv74` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 76100`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-74 `2x` base kappa (95% CI) | Paired delta `MV-76 - MV-74` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6692`** (`[0.6042, 0.7258]`) | `0.6136` (`[0.5459, 0.6703]`) | **`+0.0556`** (`[+0.0355, +0.0836]`) |
| `only:role__role` | 826 (14) | **`0.6866`** (`[0.6054, 0.7443]`) | `0.6238` (`[0.5568, 0.6766]`) | **`+0.0628`** (`[+0.0352, +0.0881]`) |
| `shared__hedged` | 1,145 (14) | **`0.8277`** (`[0.7702, 0.8783]`) | `0.7614` (`[0.6799, 0.8454]`) | **`+0.0663`** (`[+0.0163, +0.1208]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | **`0.6685`** (`[0.4911, 0.8015]`) | `0.6636` (`[0.4713, 0.8045]`) | `+0.0049` (`[-0.0901, +0.1029]`) |
| `shared__quantified` | 1,146 (14) | **`0.8753`** (`[0.8182, 0.9229]`) | `0.8459` (`[0.7742, 0.9074]`) | `+0.0294` (`[-0.0102, +0.0816]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7664`** (`[0.6763, 0.8327]`) | `0.7068` (`[0.6255, 0.7644]`) | **`+0.0596`** (`[+0.0217, +0.0937]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | **`0.7703`** (`[0.6519, 0.8621]`) | `0.6236` (`[0.4455, 0.7533]`) | **`+0.1467`** (`[+0.0271, +0.2885]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `0.0739` (`[-0.0127, 0.3102]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0739` (`[-0.0127, +0.3102]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | **`0.7671`** (`[0.6918, 0.8292]`) | `0.6979` (`[0.6134, 0.7769]`) | **`+0.0693`** (`[+0.0076, +0.1385]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | **`0.6064`** (`[0.4602, 0.7430]`) | `0.5365` (`[0.3893, 0.6883]`) | `+0.0699` (`[-0.0065, +0.1712]`) |

### 7. `mv64_subset_vs_mv68` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = false`, `26` `refute_or_reject` Masked, `seed = 76200`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-68 `1x` base kappa (95% CI) | Paired delta `MV-76 - MV-68` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | **`0.7019`** (`[0.6575, 0.7437]`) | `0.5338` (`[0.4868, 0.5780]`) | **`+0.1682`** (`[+0.1366, +0.2013]`) |
| `only:role__role` | 756 (24) | **`0.7135`** (`[0.6755, 0.7523]`) | `0.5018` (`[0.4403, 0.5660]`) | **`+0.2117`** (`[+0.1674, +0.2527]`) |
| `shared__hedged` | 1,152 (24) | **`0.8295`** (`[0.7522, 0.9031]`) | `0.4158` (`[0.2924, 0.5476]`) | **`+0.4137`** (`[+0.2946, +0.5184]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | **`0.6427`** (`[0.5100, 0.7614]`) | `0.4579` (`[0.3141, 0.5963]`) | **`+0.1848`** (`[+0.0417, +0.3203]`) |
| `shared__quantified` | 1,131 (24) | **`0.8441`** (`[0.7703, 0.9038]`) | `0.7218` (`[0.6066, 0.8181]`) | **`+0.1223`** (`[+0.0597, +0.1932]`) |
| `shared__evaluative` | 1,052 (24) | **`0.7422`** (`[0.6976, 0.7856]`) | `0.5696` (`[0.4949, 0.6453]`) | **`+0.1726`** (`[+0.0929, +0.2469]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | **`0.7307`** (`[0.5889, 0.8475]`) | `0.3543` (`[0.1739, 0.5381]`) | **`+0.3764`** (`[+0.2594, +0.5075]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1355` (`[0.0217, 0.2584]`) | `0.0946` (`[0.0000, 0.2151]`) | `+0.0409` (`[-0.1171, +0.1952]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | **`0.7908`** (`[0.7140, 0.8455]`) | `0.5298` (`[0.4410, 0.6041]`) | **`+0.2610`** (`[+0.1931, +0.3232]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | **`0.7349`** (`[0.6256, 0.8341]`) | `0.4776` (`[0.3213, 0.6006]`) | **`+0.2573`** (`[+0.1251, +0.4012]`) |

### 8. `mv64_subset_vs_mv74` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = true`, `seed = 76200`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) | MV-74 `2x` base kappa (95% CI) | Paired delta `MV-76 - MV-74` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | **`0.7019`** (`[0.6575, 0.7437]`) | `0.6215` (`[0.5700, 0.6709]`) | **`+0.0804`** (`[+0.0446, +0.1175]`) |
| `only:role__role` | 756 (24) | **`0.7135`** (`[0.6755, 0.7523]`) | `0.6404` (`[0.5898, 0.6889]`) | **`+0.0730`** (`[+0.0417, +0.1057]`) |
| `shared__hedged` | 1,152 (24) | **`0.8295`** (`[0.7522, 0.9031]`) | `0.7749` (`[0.6992, 0.8430]`) | `+0.0546` (`[-0.0055, +0.1244]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | **`0.6427`** (`[0.5100, 0.7614]`) | `0.6834` (`[0.5782, 0.7826]`) | `-0.0407` (`[-0.1194, +0.0266]`) |
| `shared__quantified` | 1,131 (24) | **`0.8441`** (`[0.7703, 0.9038]`) | `0.8028` (`[0.7170, 0.8773]`) | `+0.0413` (`[-0.0007, +0.0892]`) |
| `shared__evaluative` | 1,052 (24) | **`0.7422`** (`[0.6976, 0.7856]`) | `0.6940` (`[0.6430, 0.7476]`) | `+0.0482` (`[-0.0082, +0.1012]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | **`0.7307`** (`[0.5889, 0.8475]`) | `0.5509` (`[0.4024, 0.6885]`) | **`+0.1798`** (`[+0.0951, +0.2898]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1355` (`[0.0217, 0.2584]`) | `0.1341` (`[0.0000, 0.3019]`) | `+0.0014` (`[-0.2160, +0.1935]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | **`0.7908`** (`[0.7140, 0.8455]`) | `0.7363` (`[0.6632, 0.7959]`) | **`+0.0545`** (`[+0.0152, +0.0987]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | **`0.7349`** (`[0.6256, 0.8341]`) | `0.6983` (`[0.5873, 0.7921]`) | `+0.0366` (`[-0.0499, +0.1158]`) |

### 9. `mv73_subset` (Standalone MV-76 Held-Out on MV-73, `13` Docs / `1,201` Sentences, `seed = 76300`)

| Arm / Head | Eval sents (docs) | MV-76 kappa (95% CI) |
| --- | ---: | ---: |
| `shared__role` | 826 (13) | **`0.6978`** (`[0.6341, 0.7518]`) |
| `only:role__role` | 826 (13) | **`0.7060`** (`[0.6429, 0.7591]`) |
| `shared__hedged` | 1,138 (13) | **`0.7778`** (`[0.6768, 0.8559]`) |
| `shared__boosted` | 1,197 (13) | `0.0000` (`[0.0000, 0.0000]`) |
| `shared__cites_source` | 1,112 (13) | **`0.8036`** (`[0.6629, 0.8987]`) |
| `shared__quantified` | 1,154 (13) | **`0.9331`** (`[0.8700, 0.9679]`) |
| `shared__evaluative` | 1,038 (13) | **`0.7423`** (`[0.6612, 0.8013]`) |
| `shared__comparative_or_contrastive` | 1,122 (13) | **`0.7819`** (`[0.6790, 0.8533]`) |
| `shared__scope_or_limitation` | 1,060 (13) | `0.2245` (`[0.1194, 0.3840]`) |
| `shared__causal_or_explanatory` | 1,076 (13) | **`0.7971`** (`[0.7317, 0.8539]`) |
| `shared__signposting_or_metadiscourse` | 1,157 (13) | **`0.7005`** (`[0.5632, 0.8264]`) |

## Fold-0 Live Serving Parity (`move_tagger_serve`) & Inference Timing vs. `ModernBERT-base`

- **Export (`9bbd42f4bc`):** `experiments.move_tagger_serve export --arm shared --fold 0` produced `bundle_sha256 = 6dffb6fbb59f084205ac78d6e925c5230d5c829380e876ba83222ab47d85ddf3` (`bundle-fold0/bundle.json` `sha256 = 4b2a908586ee5b1cfdb8988221bbeb9d8a484a64de6065a53e788daacc183640`), `n_models = 3` (`76001, 76002, 76003` routed uniformly across all `10` heads).
- **Live CUDA scoring (`b9542a495e`):** `experiments.move_tagger_serve score --device cuda` scored all `160` sections / `4,724` sentences / `182` chunks across `3` models in **`45.9098 s`** (`bfloat16 autocast`, `NVIDIA GeForce RTX 3090`, peak `2.1 GB` VRAM, `serve-preds-fold0.jsonl` `sha256 = 1b594472663df1aaae8e3b6390d7c2d77ccdcc45d2e262690cabeb3eef6cb984`).
- **Bit-for-bit parity (`fbb7eed190`):**
  - Fold-0 held-out eval sentences (`669/669`): **`max_abs_diff = 0.000e+00`**, **`0` label mismatches** across all `10` heads (`role` + `9` marks).
  - All fold-0 document sentences (`827/827`): **`max_abs_diff = 0.000e+00`**, **`0` label mismatches** across all `10` heads.
- **Inference timing vs. `ModernBERT-base` (`NVIDIA GeForce RTX 3090`, `bfloat16 autocast`):**
  - Held-out `predict` (`30` selected models across `5` folds on the identical `182`-chunk `3x` dataset): `148.376 s` (`MV-76` `ModernBERT-large`) vs. `42.364 s` (`MV-75` `ModernBERT-base`) — **`3.50×`** GPU inference time.
  - Fold-0 `move_tagger_serve score` (`3` models): `45.9098 s` (`9.72 ms/sent` across `4,724` sentences / `182` chunks) vs. MV-74 `ModernBERT-base` `27.3281 s` (`7.12 ms/sent` across `3,839` sentences / `135` chunks).

## Private Artifact SHA-256 Manifest (`/work/embed-write/output/moves/mv76-r313/`)

| Artifact | Step | SHA-256 |
| --- | --- | --- |
| `sections_compat.jsonl` | Step 1 (unchanged) | `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935` |
| `report_compat.json` | Step 1 (unchanged) | `5276b48e37ae4d0c766b5ceb34b15996455ee5ce8dc9c29f8d15f4f570168278` |
| `table_compat.jsonl` | Step 1 (unchanged) | `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512` |
| `slice_map.json` | Step 1 (unchanged) | `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba` |
| `config.json` | Step 1 (unchanged) | `51bee0d4fe97fa1f476c911380e8c0406b2171e1d16f1c425dadc1edf7847c9f` |
| `plan.json` | Step 1 (unchanged) | `7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137` |
| `freeze.json` | Step 1 (unchanged) | `d39bc83b9d2e273236e5c92a7b20831ce20634f8dc2d9571b5278cee78dce627` |
| `predictions.npz` | Step 2 | `953889f4c55d26aa885d51e3705255dc43614243cffb85fb08ee630d82478414` |
| `predictions.json` | Step 2 | `1af56881d298503a837d00c1db35e3e8c69a7d441687a4e0657797d66ec45b46` |
| `results.json` | Step 2 | `e9c11ef3a8d2e51ca051ba12cb900711e2a6e2dc4e65a650229671feeafaa767` |
| `subset_compare.json` | Step 2 | `733137e933d974b3b4a5ce7d617fec91bbb613b084a08238fbae97624a6625c1` |
| `bundle-fold0/bundle.json` | Step 2 | `4b2a908586ee5b1cfdb8988221bbeb9d8a484a64de6065a53e788daacc183640` |
| `serve-preds-fold0.jsonl` | Step 2 | `1b594472663df1aaae8e3b6390d7c2d77ccdcc45d2e262690cabeb3eef6cb984` |

## Residuals

- **Provisional LLM-built labels (D-110, D-112):** All targets are local-LLM labels (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired in product code by design:** `experiments/d112_pooled_3x_large_rehearsal.py` remains CLI-only and unwired from product code until MV-46 / G-01 / G-04 pass.
- **Rare binary marks:** `boosted` (`35` agreed positives across `3,567` sentences) remained `0.0000`, and `scope_or_limitation` (`152` agreed positives across `3,385` sentences) reached `0.1850` (`[0.1027, 0.2856]`), below the `0.60` bar.
- **D-023 clean-room audit pending:** This PR awaits independent clean-room audit before reconciliation into `docs/todo.md` / `docs/todo-09-corpus.md`.
