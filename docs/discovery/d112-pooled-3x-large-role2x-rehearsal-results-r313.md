# MV-80 · D-112 `3x` pooled `ModernBERT-large` (`395M`) role-2x (`2:1` loss-weight) multi-head rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, over `3,633` pooled `main` evaluation sentences across `24` non-MV-33 discovery documents, `7` corpus areas, `160` unique `(doc, sec)` sections, and `182` tokenized units). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-80 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A446` (2026-12-16), following MV-80 Step 1 (`PR #1521`, merge `4f51ae65bddad1b86648312f7598e207aebf90c7`, strong-model D-034 review `ready-with-nits` `issuecomment-7759394231`, `0` blocking, `0` material, `2` minor).
- **Controlled design (single multi-task loss-weight factor vs. MV-76 at `$0.00` USD):** Raise `loss_weights['role']` from `1.0` (`1:1` = `50%` role / `50%` marks in MV-76) to **`2.0`** while keeping each of the `9` marks at **`1/9`** (total mark weight `1.0`, sum `3.0` -> **`2:1` = `66.7%` role / `33.3%` marks**), holding everything else verbatim from D-023-audited MV-76: local `answerdotai/ModernBERT-large` (`395M`, rev `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`), `include_heading_and_para_marks = false`, `arms = ['shared']` only, `lr = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `dropout = 0.1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), fresh disjoint seeds `80001..80003` (base) + `80004..80006` (replacement), and byte-identical `sections_compat.jsonl`, `table_compat.jsonl`, `slice_map.json`, `plan_token_ids_sha256`, `plan_targets_sha256`, and `24/24` verbatim MV-74/MV-75/MV-76 document folds (`0` pairwise sentence-key overlap, `0` MV-33 overlap across `7` checked docs, `0` test-half overlap, `26` MV-64 `refute_or_reject` roles masked while preserving all `9` shared marks).
- **Pre-registered verdict (`compare.json['verdict']`):** **`reject_role2x_keep_mv76_1to1`**.
  - **Role is completely flat vs. MV-76 `1:1`:** `shared__role = 0.6914` (`[0.6554, 0.7176]`) vs. MV-76 `shared__role = 0.6911` (`[0.6581, 0.7153]`), paired delta **`+0.0002`** (`[-0.0097, +0.0117]`). Cross-run interference vs. audited MV-76 `only:role__role` (`0.7037 [0.6620, 0.7328]`) is virtually unchanged at **`D_vs_mv76_only_role = -0.0123`** (`[-0.0216, +0.0004]`, `margin = 0.02`, `costs_more_than_margin = false`) vs. MV-76's `-0.0125`.
  - **Mark heads regress broadly (`marks_safe = false`, `unsafe_marks = ['hedged', 'comparative_or_contrastive']`):** Cutting mark loss share from `50%` to `33.3%` degrades **`6/7` already-passing marks** with strictly negative 95% paired bootstrap CIs vs. MV-76, and pushes two passing marks below the pre-registered `-0.02` upper-bound safety bar (`hedged`: `-0.0532 [-0.0871, -0.0231]`, `comparative_or_contrastive`: `-0.0621 [-0.1029, -0.0243]`).
  - **Actionable takeaway for provisional `5x` pooled `ModernBERT-large`:** Keep MV-76's balanced **`1:1` (`role = 1.0`, each mark `= 1/9`)** multi-task loss weighting; do **not** adopt `2:1` role weighting.
- **Headline execution outcome (`results.json['complete'] = true`):**
  - Both parallel RTX 3090 fit jobs (`folds 0 1 2` under `d386c6b6a0` and `folds 3 4` under `cbca83ee5b`) exited `0`, training **`16` models** (`15` base + `1` replacement on fold `3`; `0` non-finite models; `0` short cells).
  - **`shared_train_floor.ok = true`** across all `16` checked models and all `150` selected head slots (`15` per head x `10` heads, `bar = 0.60`, `failures = []`): minimum final training agreement is **`0.7529`** on `role` (from `fold-3/shared-s80003`, which passed `role`'s epoch-12 stall check while stalling on the `9` mark heads) and **`>= 0.9996`** on all `9` mark heads (`1.0000` on `hedged`, `quantified`, `comparative_or_contrastive`, and `signposting_or_metadiscourse`).
  - **Fold-0 live serving parity (`move_tagger_serve`, `include_heading_and_para_marks = false`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256: 05e9f80d81739c0d9f45ac1722cec239838441999689e1dc6e84d0b3864c67f2`, `3` unique checkpoints `80001, 80002, 80003` routed uniformly across all `10` heads), and `score --device cuda` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `669/669` fold-0 held-out eval sentences and `827/827` all fold-0 document sentences, `100%` label parity across all `10` heads)** in **`27.3302 s`** on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`, `160` sections, `4,724` sentences, `182` chunks).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches) after execution:

- `experiments/preregistration/d112_pooled_3x_large_role2x_rehearsal.json`: `72609bc9f180bddcc6e697275081584159902e4471c5d24bb1cd1013031e7909`
- `experiments/d112_pooled_3x_large_role2x_rehearsal.py`: `36ec4f00b978521764303cc70b22018e976e1c071b9fe45f9b05ee4aa73e5dec`
- `/work/embed-write/output/moves/mv80-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv80-r313/report_compat.json`: `3a570d6b3313775d3a09d37d50f9dc17accf63ea96fc5893c805e878c80fad26`
- `/work/embed-write/output/moves/mv80-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv80-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv80-r313/config.json`: `87c47895f03888842402038e72971a0f5fbe01e8b2ef138e2c5e4bad506f7d8a`
- `/work/embed-write/output/moves/mv80-r313/plan.json`: `c6d11cbee67ce7b2a336254530a41c99cf1c84e50d8dc16ec5d60332e5a55f24`
- `/work/embed-write/output/moves/mv80-r313/freeze.json`: `011c171126adb57a65edeeb3db4e8f62293a4180c7477c7b47954cdb84e289fd`
- Prior fits/predictions in `/work/embed-write/output/moves/mv80-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- PR #1521 (`4f51ae65bddad1b86648312f7598e207aebf90c7`, strong-model D-034 review `ready-with-nits` `issuecomment-7759394231`) confirmed merged on `main`.
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_3x_large_role2x_rehearsal.py`, `experiments/preregistration/d112_pooled_3x_large_role2x_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv80-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Both fit jobs were submitted immediately in parallel under `-c gpu.3090:14GB -c cpu:2` to prevent two ~9.4 GB `ModernBERT-large` fits from co-scheduling onto a single 24 GB RTX 3090 while maintaining exact RTX 3090 `bf16` parity with MV-76 and keeping both 3090s stocked (D-102). Both fit lease estimates were honestly revised mid-run via `gq revise` after fold 0 completed (`d386c6b6a0` to `55m` remaining, `cbca83ee5b` to `70m` remaining). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `d386c6b6a0` | `gpu.3090:14GB` + `cpu:2` (GPU 0) | 2 | `1h42m06s` (`1h43m` run) | 0 | `complete: true`, `9` models checked (`9` base + `0` replacements), peak `9.4 GB` VRAM |
| Parallel GPU fit (folds `3 4`) | `cbca83ee5b` | `gpu.3090:14GB` + `cpu:2` (GPU 1) | 2 | `2h27m40s` (`1h31m` run + queue) | 0 | `complete: true`, `7` models checked (`6` base + `1` replacement on fold `3`), peak `9.1 GB` VRAM |
| Held-out `predict` | `b1fbde1818` | `gpu.3090:12GB` + `cpu:2` (GPU 1) | 2 | `4m` run (+ queue) | 0 | `complete: true`, `short: []`, `nonfinite: []` (`37.372 s` GPU inference, `2.0 GB` VRAM) |
| Held-out `read` | `bc80055f0e` | `cpu:2` | 2 | `<1m` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| Paired `compare` + verdict | `b6b2309045` | `cpu:2` | 2 | `~2m` | 0 | `compare.json` written (all `6` pre-registered comparisons + verdict `reject_role2x_keep_mv76_1to1`) |
| `move_tagger_serve export` (`shared`, fold `0`) | `87e5930f97` | `cpu:2` | 2 | `~2m` | 0 | `bundle_sha256` written, `n_models = 3` (`80001..80003`), `include_heading_and_para_marks = false` |
| `move_tagger_serve score` (fold `0`, `cuda`) | `f9486ce330` | `gpu.3090:12GB` + `cpu:2` (GPU 1) | 2 | `~2m` | 0 | `160` sections, `4,724` sentences, `182` chunks, `27.3302 s` live scoring (`1.6 GB` VRAM) |
| Fold-0 parity & hash verification | `06e0a28879` | `cpu:2` | 2 | `<5s` | 0 | `669/669` eval & `827/827` all fold-0 sentences, `max_abs_diff = 0.000e+00`, `0` label mismatches |

- **Combined GPU training time (`seconds` summed across `16` model logs):** `11,474.6 s` (`191.2 min`).
- **Peak PyTorch VRAM across all `16` fits:** `7,814.85 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `9.4 GB` on folds `0–2` and `9.1 GB` on folds `3–4`).

## Fit, Replacement, Stall, and `shared_train_floor` Summary

Base seeds: `80001, 80002, 80003`; replacement seeds: `80004, 80005, 80006` (`max_replacements = 3`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 1,640.2 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 2,063.7 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 2,390.1 | None (`0`) |
| `shared` | 3 | 3 | 1 (`80004`) | 4 | 3,357.1 | `s80003` stalled on all `9` mark heads (`role` did not stall; `80004` replaced `80003` on all `9` marks while `role` kept `80001..80003`) |
| `shared` | 4 | 3 | 0 | 3 | 2,023.6 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **1** | **16** | **11,474.6** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` non-finite, `0` short cells) |

- **`results.json['stalled']['shared']`:** `role: 0`, and `1` on each of the `9` mark heads (`hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`) — all from the single `fold-3/shared-s80003` seed.
- **`compare.json['shared_train_floor']`:** `bar = 0.60`, **`ok = true`**, `checked_models = 16`, `checked_head_slots = 150`, `failures = []`. Minimum final training agreement across the `15` selected models per head:
  - `role`: **`0.7529`** (from `fold-3/shared-s80003`; all other `14` selected models reached `1.0000`)
  - `hedged`: `1.0000`
  - `boosted`: `0.9996`
  - `cites_source`: `0.9996`
  - `quantified`: `1.0000`
  - `evaluative`: `0.9996`
  - `comparative_or_contrastive`: `1.0000`
  - `scope_or_limitation`: `0.9996`
  - `causal_or_explanatory`: `0.9996`
  - `signposting_or_metadiscourse`: `1.0000`

## Pooled Held-Out Kappas & 95% CIs (`24` Docs / `3,633` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `7` corpus areas, `5` verbatim MV-74/MV-75/MV-76 document-level folds), LLM-built agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 80100`), `role_other_is_miss = false`, `bar = 0.60`.

| Head | Eval sentences (docs) | MV-80 `shared` kappa (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | --- |
| `role` | 2,408 (24) | **`0.6914`** (`[0.6554, 0.7176]`) | **`true` / `true`** |
| `hedged` | 3,435 (24) | **`0.7601`** (`[0.7196, 0.7977]`) | **`true` / `true`** |
| `boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | `false` / `false` |
| `cites_source` | 3,366 (24) | **`0.6841`** (`[0.5383, 0.7853]`) | **`true`** / `false` |
| `quantified` | 3,431 (24) | **`0.8588`** (`[0.7962, 0.9003]`) | **`true` / `true`** |
| `evaluative` | 3,137 (24) | **`0.7154`** (`[0.6711, 0.7513]`) | **`true` / `true`** |
| `comparative_or_contrastive` | 3,420 (24) | **`0.6958`** (`[0.6025, 0.7684]`) | **`true` / `true`** |
| `scope_or_limitation` | 3,385 (24) | `0.1940` (`[0.1010, 0.2931]`) | `false` / `false` |
| `causal_or_explanatory` | 3,244 (24) | **`0.7613`** (`[0.7130, 0.8036]`) | **`true` / `true`** |
| `signposting_or_metadiscourse` | 3,472 (24) | **`0.6666`** (`[0.5682, 0.7428]`) | **`true`** / `false` |

## Pre-Registered Verdict (`evaluate_verdict`)

- **Verdict:** **`reject_role2x_keep_mv76_1to1`**
- **`marks_safe`:** **`false`** (`unsafe_marks = ['hedged', 'comparative_or_contrastive']`; rule requires `mv80_kappa[m] >= 0.60` AND `delta_vs_mv76_ci_hi[m] >= -0.02` for all `7` `PASSING_MARKS`).
- **`role_summary`:** `mv80_shared_role = 0.6914`, `mv76_shared_role = 0.6911`, `role_delta_vs_mv76_shared = +0.0002` (`[-0.0097, +0.0117]`).
- **`passing_marks_status`:**
  - `hedged`: `mv80_kappa = 0.7601`, `delta_vs_mv76_ci_hi = -0.0231` -> **`safe = false`**
  - `cites_source`: `mv80_kappa = 0.6841`, `delta_vs_mv76_ci_hi = -0.0016` -> `safe = true`
  - `quantified`: `mv80_kappa = 0.8588`, `delta_vs_mv76_ci_hi = -0.0112` -> `safe = true`
  - `evaluative`: `mv80_kappa = 0.7154`, `delta_vs_mv76_ci_hi = -0.0149` -> `safe = true`
  - `comparative_or_contrastive`: `mv80_kappa = 0.6958`, `delta_vs_mv76_ci_hi = -0.0243` -> **`safe = false`**
  - `causal_or_explanatory`: `mv80_kappa = 0.7613`, `delta_vs_mv76_ci_hi = -0.0033` -> `safe = true`
  - `signposting_or_metadiscourse`: `mv80_kappa = 0.6666`, `delta_vs_mv76_ci_hi = +0.0218` -> `safe = true`

## Pre-Registered Paired Comparisons (`compare.json`)

### 1. `pooled_3x_vs_mv76_shared` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 80100`)

Single controlled factor: MV-80 (`ModernBERT-large`, `2:1` role-vs-marks) minus audited MV-76 (`ModernBERT-large`, `1:1` role-vs-marks).

| Arm / Head | Eval sents (docs) | MV-80 (`2:1`) kappa (95% CI) | MV-76 (`1:1`) kappa (95% CI) | Paired delta `MV-80 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | `0.6914` (`[0.6554, 0.7176]`) | `0.6911` (`[0.6581, 0.7153]`) | `+0.0002` (`[-0.0097, +0.0117]`) |
| `shared__hedged` | 3,435 (24) | `0.7601` (`[0.7196, 0.7977]`) | `0.8132` (`[0.7662, 0.8570]`) | **`-0.0532`** (`[-0.0871, -0.0231]`) |
| `shared__boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 3,366 (24) | `0.6841` (`[0.5383, 0.7853]`) | `0.7048` (`[0.5774, 0.7921]`) | **`-0.0206`** (`[-0.0471, -0.0016]`) |
| `shared__quantified` | 3,431 (24) | `0.8588` (`[0.7962, 0.9003]`) | `0.8863` (`[0.8285, 0.9248]`) | **`-0.0275`** (`[-0.0541, -0.0112]`) |
| `shared__evaluative` | 3,137 (24) | `0.7154` (`[0.6711, 0.7513]`) | `0.7509` (`[0.7068, 0.7858]`) | **`-0.0354`** (`[-0.0575, -0.0149]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | `0.6958` (`[0.6025, 0.7684]`) | `0.7579` (`[0.6737, 0.8165]`) | **`-0.0621`** (`[-0.1029, -0.0243]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1940` (`[0.1010, 0.2931]`) | `0.1850` (`[0.1061, 0.2825]`) | `+0.0089` (`[-0.0556, +0.0731]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | `0.7613` (`[0.7130, 0.8036]`) | `0.7848` (`[0.7394, 0.8216]`) | **`-0.0235`** (`[-0.0465, -0.0033]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | `0.6666` (`[0.5682, 0.7428]`) | `0.6817` (`[0.5760, 0.7673]`) | `-0.0151` (`[-0.0515, +0.0218]`) |

### 2. `pooled_3x_role_vs_mv76_only_role` (`24` Docs / `2,408` Agreed Role Sentences, `folds_identical = true`, `seed = 80100`)

Cross-run interference check pairing MV-80 `shared__role` against audited MV-76 `only:role__role`:

- **MV-80 `shared__role`:** `0.6914` (`[0.6554, 0.7176]`)
- **MV-76 `only:role__role`:** `0.7037` (`[0.6620, 0.7328]`)
- **`D_vs_mv76_only_role`:** **`-0.0123`** (`[-0.0216, +0.0004]`), `margin = 0.02`, **`costs_more_than_margin = false`**. (Raising `role` weight from `1.0` to `2.0` closed virtually none of the `-0.0125` gap between `shared__role` and `only:role__role`.)

### 3. `pooled_3x_vs_mv75_shared` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 80100`)

MV-80 (`ModernBERT-large`, `2:1`) minus audited MV-75 (`ModernBERT-base`, `1:1`):

| Arm / Head | Eval sents (docs) | MV-80 (`large 2:1`) kappa (95% CI) | MV-75 (`base 1:1`) kappa (95% CI) | Paired delta `MV-80 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.6914`** (`[0.6554, 0.7176]`) | `0.6440` (`[0.6073, 0.6708]`) | **`+0.0474`** (`[+0.0249, +0.0762]`) |
| `shared__hedged` | 3,435 (24) | `0.7601` (`[0.7196, 0.7977]`) | `0.8151` (`[0.7584, 0.8683]`) | **`-0.0551`** (`[-0.0873, -0.0214]`) |
| `shared__boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 3,366 (24) | `0.6841` (`[0.5383, 0.7853]`) | `0.7347` (`[0.5986, 0.8303]`) | `-0.0506` (`[-0.1020, +0.0037]`) |
| `shared__quantified` | 3,431 (24) | `0.8588` (`[0.7962, 0.9003]`) | `0.8849` (`[0.8379, 0.9156]`) | **`-0.0261`** (`[-0.0509, -0.0050]`) |
| `shared__evaluative` | 3,137 (24) | `0.7154` (`[0.6711, 0.7513]`) | `0.7426` (`[0.6918, 0.7890]`) | **`-0.0272`** (`[-0.0469, -0.0054]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | `0.6958` (`[0.6025, 0.7684]`) | `0.7100` (`[0.6471, 0.7627]`) | `-0.0142` (`[-0.0604, +0.0310]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1940` (`[0.1010, 0.2931]`) | `0.1639` (`[0.0921, 0.2553]`) | `+0.0300` (`[-0.0356, +0.0962]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | `0.7613` (`[0.7130, 0.8036]`) | `0.7589` (`[0.7080, 0.8048]`) | `+0.0025` (`[-0.0205, +0.0265]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | `0.6666` (`[0.5682, 0.7428]`) | `0.6936` (`[0.5800, 0.7931]`) | `-0.0270` (`[-0.0937, +0.0279]`) |

### 4. `mv67_subset_vs_mv76` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 80100`)

| Arm / Head | Eval sents (docs) | MV-80 (`2:1`) kappa (95% CI) | MV-76 (`1:1`) kappa (95% CI) | Paired delta `MV-80 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | `0.6729` (`[0.6143, 0.7233]`) | `0.6692` (`[0.6045, 0.7240]`) | `+0.0037` (`[-0.0164, +0.0276]`) |
| `shared__hedged` | 1,145 (14) | `0.7718` (`[0.6868, 0.8486]`) | `0.8277` (`[0.7689, 0.8807]`) | `-0.0559` (`[-0.1091, +0.0033]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | `0.6842` (`[0.5037, 0.8305]`) | `0.6685` (`[0.5105, 0.8077]`) | `+0.0157` (`[-0.0339, +0.0540]`) |
| `shared__quantified` | 1,146 (14) | `0.8390` (`[0.7490, 0.9068]`) | `0.8753` (`[0.8152, 0.9203]`) | `-0.0362` (`[-0.0984, +0.0053]`) |
| `shared__evaluative` | 1,047 (14) | `0.7345` (`[0.6503, 0.7984]`) | `0.7664` (`[0.6790, 0.8332]`) | **`-0.0320`** (`[-0.0559, -0.0047]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | `0.6944` (`[0.5570, 0.8014]`) | `0.7703` (`[0.6469, 0.8594]`) | **`-0.0759`** (`[-0.1184, -0.0352]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `-0.0115` (`[-0.0180, -0.0028]`) | `0.0739` (`[-0.0132, 0.2899]`) | `-0.0854` (`[-0.2990, +0.0008]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | `0.7450` (`[0.6738, 0.8058]`) | `0.7671` (`[0.6965, 0.8281]`) | `-0.0221` (`[-0.0550, +0.0056]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | `0.5863` (`[0.4333, 0.7323]`) | `0.6064` (`[0.4606, 0.7464]`) | `-0.0201` (`[-0.0552, +0.0000]`) |

### 5. `mv64_subset_vs_mv76` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = true`, `seed = 80200`)

| Arm / Head | Eval sents (docs) | MV-80 (`2:1`) kappa (95% CI) | MV-76 (`1:1`) kappa (95% CI) | Paired delta `MV-80 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | `0.7094` (`[0.6648, 0.7557]`) | `0.7019` (`[0.6575, 0.7470]`) | `+0.0074` (`[-0.0107, +0.0271]`) |
| `shared__hedged` | 1,152 (24) | `0.7640` (`[0.6883, 0.8312]`) | `0.8295` (`[0.7554, 0.9009]`) | **`-0.0655`** (`[-0.1167, -0.0193]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | `0.5710` (`[0.4186, 0.7057]`) | `0.6427` (`[0.5122, 0.7528]`) | **`-0.0717`** (`[-0.1339, -0.0231]`) |
| `shared__quantified` | 1,131 (24) | `0.8149` (`[0.7394, 0.8745]`) | `0.8441` (`[0.7713, 0.9035]`) | **`-0.0292`** (`[-0.0636, -0.0022]`) |
| `shared__evaluative` | 1,052 (24) | `0.6983` (`[0.6440, 0.7436]`) | `0.7422` (`[0.6950, 0.7840]`) | **`-0.0439`** (`[-0.0894, -0.0077]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | `0.6953` (`[0.5484, 0.8143]`) | `0.7307` (`[0.5892, 0.8486]`) | `-0.0353` (`[-0.1167, +0.0281]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.2176` (`[0.0322, 0.4416]`) | `0.1355` (`[0.0203, 0.2549]`) | `+0.0820` (`[-0.0725, +0.2491]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | `0.7824` (`[0.7135, 0.8335]`) | `0.7908` (`[0.7148, 0.8477]`) | `-0.0083` (`[-0.0484, +0.0379]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | `0.7261` (`[0.6241, 0.8069]`) | `0.7349` (`[0.6209, 0.8332]`) | `-0.0088` (`[-0.0881, +0.0860]`) |

### 6. `mv73_subset_vs_mv76` (`13` Docs / `1,201` Aligned Eval Sentences, `folds_identical = true`, `seed = 80300`)

| Arm / Head | Eval sents (docs) | MV-80 (`2:1`) kappa (95% CI) | MV-76 (`1:1`) kappa (95% CI) | Paired delta `MV-80 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (13) | `0.6876` (`[0.6192, 0.7452]`) | `0.6978` (`[0.6352, 0.7514]`) | `-0.0102` (`[-0.0358, +0.0166]`) |
| `shared__hedged` | 1,138 (13) | `0.7424` (`[0.6515, 0.8159]`) | `0.7778` (`[0.6790, 0.8582]`) | `-0.0354` (`[-0.0850, +0.0092]`) |
| `shared__boosted` | 1,197 (13) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,112 (13) | `0.7800` (`[0.6372, 0.8862]`) | `0.8036` (`[0.6684, 0.8996]`) | `-0.0237` (`[-0.0511, +0.0100]`) |
| `shared__quantified` | 1,154 (13) | `0.9140` (`[0.8572, 0.9528]`) | `0.9331` (`[0.8748, 0.9672]`) | **`-0.0191`** (`[-0.0389, -0.0028]`) |
| `shared__evaluative` | 1,038 (13) | `0.7136` (`[0.6477, 0.7666]`) | `0.7423` (`[0.6583, 0.8043]`) | `-0.0287` (`[-0.0680, +0.0176]`) |
| `shared__comparative_or_contrastive` | 1,122 (13) | `0.6970` (`[0.5821, 0.7883]`) | `0.7819` (`[0.6839, 0.8573]`) | **`-0.0850`** (`[-0.1418, -0.0361]`) |
| `shared__scope_or_limitation` | 1,060 (13) | `0.2310` (`[0.1237, 0.3714]`) | `0.2245` (`[0.1235, 0.3904]`) | `+0.0065` (`[-0.0582, +0.0598]`) |
| `shared__causal_or_explanatory` | 1,076 (13) | `0.7568` (`[0.6935, 0.8095]`) | `0.7971` (`[0.7315, 0.8543]`) | **`-0.0403`** (`[-0.0784, -0.0089]`) |
| `shared__signposting_or_metadiscourse` | 1,157 (13) | `0.6848` (`[0.5646, 0.8015]`) | `0.7005` (`[0.5549, 0.8206]`) | `-0.0156` (`[-0.0780, +0.0577]`) |

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity

- **`export` (`--arm shared --fold 0`, lease `87e5930f97`):** exited `0` in `~2m`.
  - `bundle_sha256`: `05e9f80d81739c0d9f45ac1722cec239838441999689e1dc6e84d0b3864c67f2`
  - `bundle.json['input']`: `include_heading_and_para_marks = false`, `max_tokens = 2048`.
  - `n_models`: `3` unique checkpoints (`80001, 80002, 80003`) routed uniformly across all `10` active heads (`0` fold-0 stalls).
- **`score` (`--device cuda`, lease `f9486ce330`):** exited `0` (`27.3302 s` live scoring wall time across `160` sections / `4,724` sentences / `182` chunks / `3` `ModernBERT-large` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`, `1.6 GB` GPU memory).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of `3` selected seeds per head, lease `06e0a28879`):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`669 / 669` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`669 / 669` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents (`sections_compat.jsonl`): **`827 / 827` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`827 / 827` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

Step 1 freeze artifacts (re-verified unchanged):
- `/work/embed-write/output/moves/mv80-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv80-r313/report_compat.json`: `3a570d6b3313775d3a09d37d50f9dc17accf63ea96fc5893c805e878c80fad26`
- `/work/embed-write/output/moves/mv80-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv80-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv80-r313/config.json`: `87c47895f03888842402038e72971a0f5fbe01e8b2ef138e2c5e4bad506f7d8a`
- `/work/embed-write/output/moves/mv80-r313/plan.json`: `c6d11cbee67ce7b2a336254530a41c99cf1c84e50d8dc16ec5d60332e5a55f24`
- `/work/embed-write/output/moves/mv80-r313/freeze.json`: `011c171126adb57a65edeeb3db4e8f62293a4180c7477c7b47954cdb84e289fd`

Step 2 execution artifacts:
- `/work/embed-write/output/moves/mv80-r313/results.json`: `d7976e630f8d1192a58d9bf1f5f0c1b858ae951847a5d121a36a449cba308da0` (`4,558` bytes)
- `/work/embed-write/output/moves/mv80-r313/predictions.json`: `1b891650f23b650156deeaac1cca341b54a0bbd3f128f9508ecde4d1505209a1` (`28,213` bytes)
- `/work/embed-write/output/moves/mv80-r313/predictions.npz`: `5c426321d30c79b05ce9d3f812a429a42cbece0adce45a2c3cd68da883eb1bfd` (`3,063,940` bytes)
- `/work/embed-write/output/moves/mv80-r313/compare.json`: `1cd0cd65518ac624f7905c6ab3ab3b55e10376566544389140eb58471a98560f` (`44,956` bytes)
- `/work/embed-write/output/moves/mv80-r313/bundle-fold0/bundle.json`: `921cec37262ec911ac7b840caebed6fadd02607f2e21a7f2a099f947223b09f9` (`3,321` bytes; `bundle_sha256`: `05e9f80d81739c0d9f45ac1722cec239838441999689e1dc6e84d0b3864c67f2`)
- `/work/embed-write/output/moves/mv80-r313/serve-preds-fold0.jsonl`: `aedb1aeb28f36c83ff19166d18ee93f118c2b63dbb99404f24ae5ea69e6e3393` (`6,239,036` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are local-LLM agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`) pooled from D-023-audited MV-64, MV-67, and MV-73 rolled-up, with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Pre-registered verdict `reject_role2x_keep_mv76_1to1`:** Raising `role` loss weight from `1.0` to `2.0` (`2:1` vs. `1:1`) yielded zero gain on `shared__role` (`+0.0002 [-0.0097, +0.0117]`) and did not close the cross-run gap vs. MV-76 `only:role__role` (`D = -0.0123 [-0.0216, +0.0004]`), while significantly degrading `6/7` already-passing marks and tripping the `-0.02` safety bar on `hedged` (`-0.0532`) and `comparative_or_contrastive` (`-0.0621`). Keep MV-76's `1:1` balanced weighting as the provisional default for `5x` pooled `ModernBERT-large`.
3. **Single fold-3 seed stall (`shared-s80003`):** `fold-3/shared-s80003` stalled at epoch 12 on all `9` mark heads (while passing `role` with `0.7529` final training agreement); replacement seed `80004` converged cleanly (`1.0000` training agreement on all `10` heads) and restored `3/3` non-stalled seeds on every head.
4. **Persistent ultra-rare mark sparsity (`boosted`, `scope_or_limitation`):** Even at `3,633` pooled sentences, `boosted` remains `0.0000` (`35` agreed positives) and `scope_or_limitation` reaches `0.1940` (`152` agreed positives).
5. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, and `experiments/d112_pooled_3x_large_role2x_rehearsal.py` remain CLI-only until MV-46 and G-01/G-04 pass.
6. **Independent D-023 audit pending:** This PR awaits clean-room audit before reconciliation.
