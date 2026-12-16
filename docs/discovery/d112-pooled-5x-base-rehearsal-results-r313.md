# MV-88 · D-112 `5×` pooled `ModernBERT-base` (`149M`) multi-head encoder rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** training `ModernBERT-base` (`149M`) on the exact byte-for-byte identical `5×` pooled dataset frozen by **MV-84**, pooling all four D-023-audited zero-overlap D-112 batches: **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` sections; `26` retired v2 `refute_or_reject` roles masked while preserving all `9` shared marks), **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` sections), and **MV-78** (`2,404` sentences across `9` non-MV-33 discovery documents, `180` unique sections; cross-checked against audited **MV-82** `sections_compat.jsonl` and `table_compat.jsonl`). All labels come from two local language models (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`) over `6,037` zero-overlap `main` evaluation sentences (`7,241` total section context sentences, `24` non-MV-33 discovery documents, `7` corpus areas, `327` unique sections, `353` tokenized units). It is **NOT** a `G-04` pass or MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-88 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A470` (2026-12-16), following D-034-approved MV-88 Step 1 (`PR #1546`, merge `bd53e4fbfadbbc4c79a920252e86dff84705d72f`, strong-model D-034 review on `gemini-4-neon-high` `ready-with-nits` `issuecomment-7772360195`, `0` blocking, `0` material, `3` cosmetic nits).
- **Controlled `2×2` Scaling (`3×` vs `5×`) × Backbone (`ModernBERT-base` `149M` vs `ModernBERT-large` `395M`) recipe:** Local cached `answerdotai/ModernBERT-base` (`149M`, rev `8949b909ec900327062f0ebf497f51aef5e6f0c8`, Apache-2.0, `bf16` autocast, `sdpa`), `include_heading_and_para_marks = false`, `loss_weights = {role: 1.0, each of 9 marks: 1/9}` (sum `2.0`), **`mark_pos_weights = {'boosted': 10.0}` ONLY**, `arms = ['shared']` ONLY, `lr = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), fresh disjoint seeds `88001..88003` (base) / `88004..88006` (replacement), verbatim `24/24` + `9/9` MV-75/MV-76/MV-78/MV-84 folds, and byte-identical `5×` dataset to `mv84-r313/`.
- **Headline outcome (`results.json['complete'] = true`, `scaling_verdict = base_scales_beyond_3x`, `fast_vs_3x_large_verdict = base_5x_narrows_but_trails_large_3x`):**
  - Both parallel dual-RTX-3090 fit jobs (`folds 3 4` under `294f6675e4` and `folds 0 1 2` under `e316ee9b7f`) exited `0`, fitting **`15` base `shared` models** (`0` replacements, `0` stalled heads, `0` non-finite losses, `0` short cells; `shared_train_floor.ok = true` with minimum final training agreement **`1.0000`** across all `15` selected models and all `150` head slots).
  - **Full `5×` (`24` docs / `6,037` eval sentences) held-out kappas (`results.json`):** **`8/10` active heads clear BOTH the `0.60` point bar AND the `0.60` lower-95%-CI bar**:
    - `shared__role = 0.6828` (`[0.6391, 0.7113]`, `4,102` sents / `24` docs), `quantified = 0.9411`, `hedged = 0.8588`, `causal_or_explanatory = 0.8267`, `signposting_or_metadiscourse = 0.7825`, `evaluative = 0.7769`, `cites_source = 0.7716`, `comparative_or_contrastive = 0.7535`; rare marks: `boosted = 0.4444` (`[0.2900, 0.5445]`, `kappa_oof = 0.4537`, `PR-AUC = 0.4995`, `ROC-AUC = 0.9706`), `scope_or_limitation = 0.2073` (`[0.1288, 0.2831]`, `kappa_oof = 0.2411`, `PR-AUC = 0.2443`, `ROC-AUC = 0.8510`).
  - **Pre-registered verdicts (`compare.json['verdict']`, pinned strictly to audited `MV-75`, `MV-76`, `MV-82`):**
    - **`scaling_verdict = base_scales_beyond_3x`** (`non_regression_safe = true`, `role_safe = true`, `unsafe_passing_marks = []`): on the exact `3×` `MV-75` slice (`3,633` sents), `MV-88` significantly beats `MV-75` on `shared__role` (**`+0.0209`** `[+0.0003, +0.0420]`) AND on **`8/9` marks** at `0.50` (`hedged +0.0536`, `boosted +0.4388`, `cites_source +0.0739`, `quantified +0.0383`, `evaluative +0.0391`, `comparative_or_contrastive +0.0430`, `causal_or_explanatory +0.0468`, `signposting_or_metadiscourse +0.0747`), and on the `MV-78` slice (`2,404` sents) beats zero-shot `MV-82/MV-75` on `shared__role` by **`+0.0516`** (`[+0.0250, +0.0782]`).
    - **`fast_vs_3x_large_verdict = base_5x_narrows_but_trails_large_3x`** (`passing_marks_below_mv76_margin = []`): on the `3×` slice, `5×` `ModernBERT-base` (`149M`) narrows the `role` gap vs `3×` `ModernBERT-large` (`395M`, `MV-76`) from `-0.0471` (`MV-75 - MV-76`) to **`-0.0263`** (`[-0.0461, -0.0076]`), while **beating `3×` `ModernBERT-large` (`MV-76`) on `6/7` passing marks** (statistically significant gains on `hedged +0.0555`, `cites_source +0.1038`, `quantified +0.0369`, `signposting_or_metadiscourse +0.0866`) plus `boosted` (`+0.4388` at `0.50`, `+0.3123` calibrated, `+0.2932` PR-AUC).
  - **Optional `5×` backbone-parity diagnostic (`mv84_5x_large_parity`, outside verdicts):** At `5×` (`6,037` sents), `ModernBERT-base` (`149M`) trails `ModernBERT-large` (`395M`, `MV-84`) on `shared__role` by **`-0.0429`** (`[-0.0522, -0.0336]`, `0.6828` vs `0.7257`)—virtually identical to the `-0.0471` backbone gap at `3×`—while matching `ModernBERT-large` within noise on `8/9` marks (`evaluative` is the sole significant mark gap at `-0.0215` `[-0.0416, -0.0052]`).
  - **Fold-0 live serving parity (`move_tagger_serve`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256 = 9d588d16bb94eceec00226f001ea3557a7acb9a97a263c97947bdeedfa0fd3a5`, `3` checkpoints `88001..88003` across all `10` heads), and `score --device cuda` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`) scored all `327` sections / `7,241` sentences / `353` chunks in **`33.7684 s`** with **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `0` label mismatches across all `10` heads on both `1,252/1,252` fold-0 eval sentences and `1,314/1,314` all fold-0 document context sentences)**.

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches, lease `aed7bac848`) after execution:

- `experiments/preregistration/d112_pooled_5x_base_rehearsal.json`: `d46ca3cc4dadd27c8631831a59ac123917a1a988cb7f0fc2f2b3afdcf87c0428`
- `experiments/d112_pooled_5x_base_rehearsal.py`: `eb75e7d7e6e54c64de9be2f410eee81414790c082635a36b55d816d33e6fde89`
- `/work/embed-write/output/moves/mv88-r313/sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
- `/work/embed-write/output/moves/mv88-r313/report_compat.json`: `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
- `/work/embed-write/output/moves/mv88-r313/table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
- `/work/embed-write/output/moves/mv88-r313/slice_map.json`: `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
- `/work/embed-write/output/moves/mv88-r313/config.json`: `369cd224693ea1b3c1e75c10c76c568cc5370cee0a105117029970688597e6f9`
- `/work/embed-write/output/moves/mv88-r313/plan.json`: `d2b6adf6cb8f38a64d553cefbd2e89017d8227faec24f83de5017c609e91baa6`
- `/work/embed-write/output/moves/mv88-r313/freeze.json`: `7e8f6e5ca7fd9c3a80da69d453c8762acd35e7b1dd417d3f24017c2ff4949a2e`
- Prior fits/predictions in `/work/embed-write/output/moves/mv88-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_5x_base_rehearsal.py`, `experiments/preregistration/d112_pooled_5x_base_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv88-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Both parallel RTX 3090 fit jobs claimed `-c gpu.3090:14GB -c cpu:2` per `gq advice` to prevent card contention while keeping both RTX 3090s stocked (D-102) and preserving exact `bf16` parity with `MV-75`/`MV-76`/`MV-84`; `e316ee9b7f` was revised honestly via `gq revise --remaining 40m` after folds `0` and `1` finished. Initial `predict` (`2d2dde7330`) and `score` (`7ac17b64ff`) attempts hit transient CUDA OOM on GPU 1 while another lane's `c0.gemma-26b` awaited unload; after waiting for GPU 1 to clear (`0.0/24 GB`), both succeeded cleanly on retry (`6566de7f21` and `365cd8f2ff`). Zero llama-swap models were loaded (`$0.00` USD cloud spend, `0` LLM requests).

| Step | Lease ID | Claim | Thread cap | Active / total wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `3 4`) | `294f6675e4` | `gpu.3090:14GB` + `cpu:2` (GPU 0) | 2 | `58m` active (`4h28m09s` w/ queue) | 0 | `complete: true`, `6` base models (`0` replacements), peak `4.1 GB` VRAM |
| Parallel GPU fit (folds `0 1 2`) | `e316ee9b7f` | `gpu.3090:14GB` + `cpu:2` (GPU 1) | 2 | `1h27m` active (`4h56m52s` w/ queue) | 0 | `complete: true`, `9` base models (`0` replacements), peak `4.0 GB` VRAM; revised `--remaining 40m` |
| `move_tagger_serve export` (`shared`, fold `0`) | `9317e84e27` | `cpu:2` | 2 | `28s` | 0 | `bundle_sha256` written, `n_models = 3` (`88001..88003`) across `10` heads |
| Held-out `predict` (retry after GPU 1 cleared) | `6566de7f21` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `54s` (`42.412 s` GPU inference) | 0 | `complete: true`, `short: []`, `nonfinite: []`, peak `1.0 GB` VRAM |
| `move_tagger_serve score` (fold `0`, `cuda`, retry) | `365cd8f2ff` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `37s` (`33.7684 s` GPU scoring) | 0 | `327` sections, `7,241` sents, `353` chunks, RTX 3090 (`bf16`), peak `1.1 GB` VRAM |
| Held-out `read` | `fc5b18e3a9` | `cpu:2` | 2 | `24s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` `shared` heads scored |
| Paired `compare` (`--mv84-dir` included) | `cba101e466` | `cpu:2` | 2 | `3m44s` | 0 | `compare.json` written (`5` required + `1` optional block + `shared_train_floor` + verdicts) |
| Fold-0 parity & Step 1 hash re-check | `aed7bac848` | `cpu:2` | 2 | `<5s` | 0 | `max_abs_diff = 0.000e+00`, `0` mismatches (`1,252` eval & `1,314` all fold-0); `9/9` Step 1 SHA-256 OK |

- **Combined GPU training time (`seconds` summed across `15` model logs):** `8,604.3 s` (`143.4 min`; all `shared`).
- **Peak PyTorch VRAM across all `15` fits:** `3,293.75 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.1 / 14 GB`).

## Fit, Replacement, Stall Counts & `shared_train_floor`

Base seeds: `88001, 88002, 88003`; replacement seeds: `88004, 88005, 88006` (`max_replacements = 3`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold weighted `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Peak PyTorch VRAM (MB) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 1,820.3 | 3,291.98 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 1,538.5 | 3,293.24 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 1,802.3 | 3,293.75 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 1,910.6 | 3,293.44 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 1,532.6 | 3,291.55 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **8,604.3** | **3,293.75** | **`5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls, `0` non-finite, `0` short)** |

- **`shared_train_floor` (`compare.json['shared_train_floor']`):** `bar = 0.60`, **`ok = true`**, `checked_models = 15`, `checked_head_slots = 150`, `failures = []`. Minimum final training agreement per head across all `15` selected models: **`1.0000`** on all `10/10` heads (`role`, `hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`).

## Pooled `5×` Held-Out Kappas & 95% CIs (`results.json`, `24` Docs / `6,037` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`7` corpus areas, `327` unique sections, `353` tokenized units, `5` document-level folds verbatim from `MV-75`/`MV-76`/`MV-78`/`MV-84`), LLM-built agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 88100`), `role_other_is_miss = false`, `bar = 0.60`, `arms = ['shared']`.

| Head | `mark_pos_weight` | Eval sents (docs) | MV-88 `shared` kappa (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | --- |
| `role` | n/a | 4,102 (24) | **`0.6828`** (`[0.6391, 0.7113]`) | **`true` / `true`** |
| `hedged` | `1.0` | 5,749 (24) | **`0.8588`** (`[0.8304, 0.8910]`) | **`true` / `true`** |
| `boosted` | **`10.0`** | 5,925 (24) | `0.4444` (`[0.2900, 0.5445]`) | `false` / `false` |
| `cites_source` | `1.0` | 5,465 (24) | **`0.7716`** (`[0.6777, 0.8623]`) | **`true` / `true`** |
| `quantified` | `1.0` | 5,734 (24) | **`0.9411`** (`[0.9105, 0.9558]`) | **`true` / `true`** |
| `evaluative` | `1.0` | 5,199 (24) | **`0.7769`** (`[0.7401, 0.8061]`) | **`true` / `true`** |
| `comparative_or_contrastive` | `1.0` | 5,699 (24) | **`0.7535`** (`[0.6818, 0.8052]`) | **`true` / `true`** |
| `scope_or_limitation` | `1.0` | 5,692 (24) | `0.2073` (`[0.1288, 0.2831]`) | `false` / `false` |
| `causal_or_explanatory` | `1.0` | 5,383 (24) | **`0.8267`** (`[0.7794, 0.8518]`) | **`true` / `true`** |
| `signposting_or_metadiscourse` | `1.0` | 5,814 (24) | **`0.7825`** (`[0.7087, 0.8397]`) | **`true` / `true`** |

## Pre-Registered Comparisons (`compare.json`, `5` Required + `1` Optional Diagnostic Block)

All paired comparisons use `2,000`-draw whole-document cluster bootstraps on verbatim identical document folds (`folds_identical = true`) with fixed operating points and zero per-draw `max()` bias.

### 1. `mv75_3x_subset_vs_mv75` (`24` Docs / `3,633` Aligned Eval Sentences, `seed = 88100`: Pure `3× -> 5×` `ModernBERT-base` Scaling)

| Arm / Head | Eval sents (docs) | MV-88 (`5×` base) kappa (95% CI) | MV-75 (`3×` base) kappa (95% CI) | Paired delta `MV-88 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | **`0.6649`** (`[0.6225, 0.7023]`) | `0.6440` (`[0.6082, 0.6727]`) | **`+0.0209`** (`[+0.0003, +0.0420]`) |
| `shared__hedged` | 3,435 (24) | **`0.8687`** (`[0.8326, 0.9048]`) | `0.8151` (`[0.7594, 0.8650]`) | **`+0.0536`** (`[+0.0197, +0.0880]`) |
| `shared__boosted` | 3,567 (24) | **`0.4388`** (`[0.2541, 0.5630]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4388`** (`[+0.2541, +0.5630]`) |
| `shared__cites_source` | 3,366 (24) | **`0.8086`** (`[0.7018, 0.8851]`) | `0.7347` (`[0.5937, 0.8328]`) | **`+0.0739`** (`[+0.0304, +0.1198]`) |
| `shared__quantified` | 3,431 (24) | **`0.9232`** (`[0.8870, 0.9447]`) | `0.8849` (`[0.8383, 0.9157]`) | **`+0.0383`** (`[+0.0149, +0.0666]`) |
| `shared__evaluative` | 3,137 (24) | **`0.7817`** (`[0.7380, 0.8151]`) | `0.7426` (`[0.6871, 0.7884]`) | **`+0.0391`** (`[+0.0107, +0.0704]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | **`0.7530`** (`[0.6793, 0.8118]`) | `0.7100` (`[0.6461, 0.7612]`) | **`+0.0430`** (`[+0.0057, +0.0792]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1815` (`[0.1282, 0.2458]`) | `0.1639` (`[0.0867, 0.2515]`) | `+0.0176` (`[-0.0482, +0.0985]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.8057`** (`[0.7604, 0.8415]`) | `0.7589` (`[0.7065, 0.8048]`) | **`+0.0468`** (`[+0.0241, +0.0663]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.7683`** (`[0.6952, 0.8411]`) | `0.6936` (`[0.5834, 0.7977]`) | **`+0.0747`** (`[+0.0219, +0.1231]`) |

Rare-mark calibrated comparison vs. `MV-75` (`35`-point nested-CV grid `0.050..0.900`):

| Rare mark (`yes / total`) | Metric | MV-88 (95% CI) | MV-75 (95% CI) | Paired delta `MV-88 - MV-75` (95% CI) |
| --- | --- | ---: | ---: | ---: |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_050` | `0.1815` (`[0.1269, 0.2479]`) | `0.1639` (`[0.0874, 0.2580]`) | `+0.0176` (`[-0.0491, +0.1006]`) |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_oof` / `best_kappa` (`oof` vs `oof`) | `0.3169` (`[0.2575, 0.3715]`) | `0.2686` (`[0.1755, 0.3451]`) | `+0.0483` (`[-0.0189, +0.1229]`) |
| `scope_or_limitation` (`152 / 3,385`) | `pr_auc` | `0.2879` (`[0.2223, 0.3581]`) | `0.2716` (`[0.1838, 0.3569]`) | `+0.0163` (`[-0.0386, +0.0908]`) |
| `scope_or_limitation` (`152 / 3,385`) | `roc_auc` | `0.8423` | `0.8538` | `-0.0115` |
| `boosted` (`35 / 3,567`) | `kappa_050` | **`0.4388`** (`[0.2503, 0.5686]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4388`** (`[+0.2503, +0.5686]`) |
| `boosted` (`35 / 3,567`) | `kappa_oof` / `best_kappa` (`oof` vs `oof`) | `0.4640` (`[0.2456, 0.6117]`) | `0.3755` (`[0.1781, 0.4967]`) | `+0.0885` (`[-0.0620, +0.2325]`) |
| `boosted` (`35 / 3,567`) | `pr_auc` | `0.4762` (`[0.3044, 0.6299]`) | `0.3213` (`[0.1635, 0.4515]`) | `+0.1549` (`[-0.0008, +0.2952]`) |
| `boosted` (`35 / 3,567`) | `roc_auc` | **`0.9668`** | `0.9222` | **`+0.0446`** |

- Per-fold `t_oof` on `3×` slice: `scope_or_limitation` MV-88 `[0.125, 0.125, 0.125, 0.125, 0.125]` vs MV-75 `[0.125, 0.100, 0.275, 0.125, 0.125]`; `boosted` MV-88 `[0.700, 0.700, 0.700, 0.350, 0.700]` vs MV-75 `[0.075, 0.075, 0.075, 0.075, 0.075]`.

### 2. `mv75_3x_subset_vs_mv76` (`24` Docs / `3,633` Aligned Eval Sentences, `seed = 88100`: `5×` `ModernBERT-base` vs. `3×` `ModernBERT-large`)

| Arm / Head | Eval sents (docs) | MV-88 (`5×` base `149M`) (95% CI) | MV-76 (`3×` large `395M`) (95% CI) | Paired delta `MV-88 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | `0.6649` (`[0.6225, 0.7023]`) | **`0.6911`** (`[0.6578, 0.7176]`) | `-0.0263` (`[-0.0461, -0.0076]`) |
| `shared__hedged` | 3,435 (24) | **`0.8687`** (`[0.8326, 0.9048]`) | `0.8132` (`[0.7678, 0.8559]`) | **`+0.0555`** (`[+0.0248, +0.0902]`) |
| `shared__boosted` | 3,567 (24) | **`0.4388`** (`[0.2541, 0.5630]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4388`** (`[+0.2541, +0.5630]`) |
| `shared__cites_source` | 3,366 (24) | **`0.8086`** (`[0.7018, 0.8851]`) | `0.7048` (`[0.5802, 0.7967]`) | **`+0.1038`** (`[+0.0652, +0.1419]`) |
| `shared__quantified` | 3,431 (24) | **`0.9232`** (`[0.8870, 0.9447]`) | `0.8863` (`[0.8264, 0.9248]`) | **`+0.0369`** (`[+0.0089, +0.0799]`) |
| `shared__evaluative` | 3,137 (24) | **`0.7817`** (`[0.7380, 0.8151]`) | `0.7509` (`[0.7033, 0.7871]`) | `+0.0309` (`[-0.0017, +0.0668]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | `0.7530` (`[0.6793, 0.8118]`) | `0.7579` (`[0.6847, 0.8144]`) | `-0.0049` (`[-0.0553, +0.0401]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1815` (`[0.1282, 0.2458]`) | `0.1850` (`[0.1030, 0.2831]`) | `-0.0035` (`[-0.0866, +0.0801]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | **`0.8057`** (`[0.7604, 0.8415]`) | `0.7848` (`[0.7393, 0.8217]`) | `+0.0209` (`[-0.0035, +0.0466]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | **`0.7683`** (`[0.6952, 0.8411]`) | `0.6817` (`[0.5744, 0.7697]`) | **`+0.0866`** (`[+0.0373, +0.1379]`) |

Rare-mark calibrated comparison vs. `MV-76`:

| Rare mark (`yes / total`) | Metric | MV-88 (95% CI) | MV-76 (95% CI) | Paired delta `MV-88 - MV-76` (95% CI) |
| --- | --- | ---: | ---: | ---: |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_050` | `0.1815` (`[0.1269, 0.2479]`) | `0.1850` (`[0.0988, 0.2872]`) | `-0.0035` (`[-0.0813, +0.0814]`) |
| `scope_or_limitation` (`152 / 3,385`) | `kappa_oof` / `best_kappa` (`oof` vs `oof`) | `0.3169` (`[0.2575, 0.3715]`) | `0.3416` (`[0.2708, 0.3986]`) | `-0.0246` (`[-0.0866, +0.0380]`) |
| `scope_or_limitation` (`152 / 3,385`) | `pr_auc` | `0.2879` (`[0.2223, 0.3581]`) | `0.2855` (`[0.2039, 0.3772]`) | `+0.0024` (`[-0.0599, +0.0689]`) |
| `scope_or_limitation` (`152 / 3,385`) | `roc_auc` | `0.8423` | `0.8624` | `-0.0200` |
| `boosted` (`35 / 3,567`) | `kappa_050` | **`0.4388`** (`[0.2503, 0.5686]`) | `0.0000` (`[0.0000, 0.0000]`) | **`+0.4388`** (`[+0.2503, +0.5686]`) |
| `boosted` (`35 / 3,567`) | `kappa_oof` / `best_kappa` (`oof` vs `oof`) | **`0.4640`** (`[0.2456, 0.6117]`) | `0.1516` (`[-0.0038, 0.3384]`) | **`+0.3123`** (`[+0.0677, +0.5123]`) |
| `boosted` (`35 / 3,567`) | `pr_auc` | **`0.4762`** (`[0.3044, 0.6299]`) | `0.1831` (`[0.0859, 0.3503]`) | **`+0.2932`** (`[+0.1090, +0.4411]`) |
| `boosted` (`35 / 3,567`) | `roc_auc` | **`0.9668`** | `0.9084` | **`+0.0584`** |

### 3. `mv67_subset_scaling_curve` (`14` Docs / `1,212` Aligned Eval Sentences, `seed = 88200`: `1× -> 2× -> 3× -> 5×` + `MV-76`)

| Arm / Head | MV-69 (`1×` base) | MV-74 (`2×` base) | MV-75 (`3×` base) | MV-76 (`3×` large) | **MV-88 (`5×` base)** | `MV-88 - MV-75` (95% CI) | `MV-88 - MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared__role` | `0.5350` | `0.6136` | `0.6296` | `0.6692` | **`0.6662`** | **`+0.0366`** (`[+0.0153, +0.0621]`) | `-0.0030` (`[-0.0431, +0.0322]`) |
| `shared__hedged` | `0.5678` | `0.7614` | `0.8184` | `0.8277` | **`0.9055`** | **`+0.0870`** (`[+0.0348, +0.1436]`) | **`+0.0777`** (`[+0.0189, +0.1405]`) |
| `shared__boosted` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **`0.7171`** | **`+0.7171`** (`[+0.4676, +0.9226]`) | **`+0.7171`** (`[+0.4676, +0.9226]`) |
| `shared__cites_source` | `0.4196` | `0.6636` | `0.6957` | `0.6685` | **`0.7823`** | **`+0.0866`** (`[+0.0316, +0.1782]`) | **`+0.1138`** (`[+0.0465, +0.1878]`) |
| `shared__quantified` | `0.7758` | `0.8459` | `0.8938` | `0.8753` | **`0.9285`** | `+0.0346` (`[-0.0018, +0.0799]`) | **`+0.0532`** (`[+0.0090, +0.1213]`) |
| `shared__evaluative` | `0.5552` | `0.7068` | `0.7572` | `0.7664` | **`0.8256`** | **`+0.0683`** (`[+0.0337, +0.1209]`) | **`+0.0591`** (`[+0.0175, +0.1210]`) |
| `shared__comparative_or_contrastive` | `0.5047` | `0.6236` | `0.7100` | `0.7703` | **`0.7828`** | **`+0.0728`** (`[+0.0042, +0.1464]`) | `+0.0125` (`[-0.0484, +0.0599]`) |
| `shared__scope_or_limitation` | `0.0000` | `0.0000` | `-0.0095` | `0.0739` | `-0.0050` | `+0.0045` (`[+0.0011, +0.0077]`) | `-0.0789` (`[-0.2961, +0.0070]`) |
| `shared__causal_or_explanatory` | `0.6448` | `0.6979` | `0.7460` | `0.7671` | **`0.8024`** | **`+0.0564`** (`[+0.0118, +0.1088]`) | `+0.0353` (`[-0.0104, +0.0844]`) |
| `shared__signposting_or_metadiscourse` | `0.4048` | `0.5365` | `0.6192` | `0.6064` | **`0.7463`** | **`+0.1271`** (`[+0.0351, +0.2030]`) | **`+0.1399`** (`[+0.0723, +0.1966]`) |

- Cumulative `1× -> 5×` (`MV-88 - MV-69`) and `2× -> 5×` (`MV-88 - MV-74`) on `shared__role`: **`+0.1312`** (`[+0.0879, +0.1742]`) vs `1×`, and **`+0.0526`** (`[+0.0247, +0.0825]`) vs `2×`. Every passing mark + `role` scales strictly monotonically across `1× -> 2× -> 3× -> 5×`.

### 4. `mv78_subset_vs_mv82` (`9` Docs / `2,404` Aligned Eval Sentences, `seed = 88300`)

| Arm / Head | Eval sents (docs) | MV-88 (`5×` CV) (95% CI) | MV-82/MV-75 (`3×` base) | `MV-88 - MV-82/MV-75` (95% CI) | MV-82/MV-76 (`3×` large) | `MV-88 - MV-82/MV-76` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared__role` | 1,694 (9) | **`0.7049`** (`[0.6388, 0.7480]`) | `0.6533` | **`+0.0516`** (`[+0.0250, +0.0782]`) | `0.7191` | `-0.0142` (`[-0.0443, +0.0062]`) |
| `shared__hedged` | 2,314 (9) | **`0.8429`** (`[0.7866, 0.8980]`) | `0.7753` | **`+0.0677`** (`[+0.0159, +0.0911]`) | `0.7578` | **`+0.0852`** (`[+0.0508, +0.1350]`) |
| `shared__boosted` | 2,358 (9) | **`0.4590`** (`[0.1810, 0.6638]`) | `0.0000` | **`+0.4590`** (`[+0.1810, +0.6638]`) | `0.0000` | **`+0.4590`** (`[+0.1810, +0.6638]`) |
| `shared__cites_source` | 2,099 (9) | **`0.7189`** (`[0.6122, 0.8285]`) | `0.5841` | `+0.1348` (`[+0.0000, +0.1920]`) | `0.6449` | `+0.0740` (`[-0.0770, +0.1097]`) |
| `shared__quantified` | 2,303 (9) | **`0.9646`** (`[0.9477, 0.9772]`) | `0.9119` | **`+0.0527`** (`[+0.0344, +0.0941]`) | `0.9046` | **`+0.0600`** (`[+0.0413, +0.1056]`) |
| `shared__evaluative` | 2,062 (9) | **`0.7698`** (`[0.7083, 0.8240]`) | `0.7336` | **`+0.0362`** (`[+0.0011, +0.0833]`) | `0.7245` | `+0.0454` (`[-0.0032, +0.0897]`) |
| `shared__comparative_or_contrastive` | 2,279 (9) | **`0.7542`** (`[0.5886, 0.8295]`) | `0.6741` | `+0.0801` (`[-0.0298, +0.1477]`) | `0.6926` | `+0.0617` (`[-0.0339, +0.1750]`) |
| `shared__scope_or_limitation` | 2,307 (9) | `0.2793` (`[0.0903, 0.4516]`) | `0.1262` | **`+0.1531`** (`[+0.0738, +0.2367]`) | `0.1774` | `+0.1019` (`[-0.0494, +0.2245]`) |
| `shared__causal_or_explanatory` | 2,139 (9) | **`0.8556`** (`[0.8253, 0.8687]`) | `0.7884` | **`+0.0672`** (`[+0.0349, +0.0948]`) | `0.8238` | **`+0.0319`** (`[+0.0194, +0.0536]`) |
| `shared__signposting_or_metadiscourse` | 2,342 (9) | **`0.8091`** (`[0.6579, 0.8705]`) | `0.7452` | `+0.0638` (`[-0.0439, +0.1267]`) | `0.7692` | `+0.0399` (`[-0.0847, +0.1617]`) |

### 5. `pooled_5x_full_calibration` (`24` Docs / `6,037` Eval Sentences, `role` seed `88100`, marks seed `88400`, `35`-Point Nested-CV Grid `0.050..0.900`)

`shared__role`: **`0.6828`** (`[0.6391, 0.7113]`, `4,102` sents / `24` docs).

| Mark (`yes / total`) | `kappa_050` (95% CI) | `kappa_oof` (95% CI) | `delta_oof_vs_050` (95% CI) | `PR-AUC` | `ROC-AUC` | `Brier` | `ECE (10-bin)` | Per-fold `t_oof` (`0..4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `hedged` (`439 / 5,749`) | `0.8588` (`[0.8304, 0.8951]`) | `0.8810` (`[0.8472, 0.9142]`) | `+0.0222` (`[-0.0016, +0.0443]`) | `0.9447` | `0.9904` | `0.0140` | `0.0060` | `[0.325, 0.325, 0.325, 0.325, 0.350]` |
| `boosted` (`53 / 5,925`) | `0.4444` (`[0.2909, 0.5458]`) | `0.4537` (`[0.2951, 0.5666]`) | `+0.0093` (`[-0.0821, +0.1019]`) | `0.4995` | `0.9706` | `0.0066` | `0.0049` | `[0.700, 0.325, 0.700, 0.325, 0.350]` |
| `cites_source` (`495 / 5,465`) | `0.7716` (`[0.6798, 0.8617]`) | `0.7646` (`[0.6704, 0.8550]`) | `-0.0070` (`[-0.0508, +0.0155]`) | `0.8862` | `0.9780` | `0.0262` | `0.0112` | `[0.400, 0.450, 0.400, 0.250, 0.400]` |
| `quantified` (`948 / 5,734`) | `0.9411` (`[0.9097, 0.9552]`) | `0.9424` (`[0.9111, 0.9580]`) | `+0.0013` (`[-0.0074, +0.0099]`) | `0.9853` | `0.9959` | `0.0135` | `0.0053` | `[0.375, 0.375, 0.375, 0.375, 0.375]` |
| `evaluative` (`999 / 5,199`) | `0.7769` (`[0.7412, 0.8082]`) | `0.7827` (`[0.7428, 0.8137]`) | `+0.0058` (`[-0.0109, +0.0179]`) | `0.9051` | `0.9703` | `0.0505` | `0.0160` | `[0.375, 0.375, 0.375, 0.375, 0.375]` |
| `comparative_or_contrastive` (`263 / 5,699`) | `0.7535` (`[0.6772, 0.8080]`) | `0.7689` (`[0.7049, 0.8128]`) | `+0.0153` (`[-0.0099, +0.0408]`) | `0.8459` | `0.9847` | `0.0150` | `0.0082` | `[0.375, 0.400, 0.275, 0.300, 0.375]` |
| `scope_or_limitation` (`191 / 5,692`) | `0.2073` (`[0.1295, 0.2866]`) | `0.2411` (`[0.1603, 0.3401]`) | `+0.0338` (`[-0.0133, +0.1095]`) | `0.2443` | `0.8510` | `0.0301` | `0.0200` | `[0.125, 0.225, 0.275, 0.175, 0.225]` |
| `causal_or_explanatory` (`1,046 / 5,383`) | `0.8267` (`[0.7812, 0.8537]`) | `0.8210` (`[0.7787, 0.8497]`) | `-0.0057` (`[-0.0155, +0.0023]`) | `0.9343` | `0.9793` | `0.0411` | `0.0132` | `[0.500, 0.500, 0.500, 0.525, 0.350]` |
| `signposting_or_metadiscourse` (`309 / 5,814`) | `0.7825` (`[0.7132, 0.8408]`) | `0.7893` (`[0.7213, 0.8483]`) | `+0.0068` (`[-0.0201, +0.0288]`) | `0.8688` | `0.9816` | `0.0161` | `0.0081` | `[0.450, 0.350, 0.350, 0.375, 0.375]` |

### 6. Optional Diagnostic Block: `mv84_5x_large_parity` (`24` Docs / `6,037` Aligned Eval Sentences, `seed = 88100`, Excluded From Verdicts)

Computed read-only because `/work/embed-write/output/moves/mv84-r313/predictions.json` was already complete (`complete: true`, `predictions_sha256 = 8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8`). Per Step 1 preregistration, this block is diagnostic only and never enters `evaluate_verdicts`.

| Arm / Head | Eval sents (docs) | MV-88 (`5×` base `149M`) (95% CI) | MV-84 (`5×` large `395M`) (95% CI) | Paired delta `MV-88 - MV-84` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 4,102 (24) | `0.6828` (`[0.6391, 0.7113]`) | **`0.7257`** (`[0.6865, 0.7515]`) | `-0.0429` (`[-0.0522, -0.0336]`) |
| `shared__hedged` | 5,749 (24) | `0.8588` (`[0.8304, 0.8910]`) | `0.8725` (`[0.8427, 0.9112]`) | `-0.0137` (`[-0.0330, +0.0027]`) |
| `shared__boosted` | 5,925 (24) | `0.4444` (`[0.2900, 0.5445]`) | `0.4589` (`[0.3041, 0.5477]`) | `-0.0145` (`[-0.0686, +0.0408]`) |
| `shared__cites_source` | 5,465 (24) | `0.7716` (`[0.6777, 0.8623]`) | `0.7647` (`[0.6655, 0.8578]`) | `+0.0069` (`[-0.0138, +0.0253]`) |
| `shared__quantified` | 5,734 (24) | `0.9411` (`[0.9105, 0.9558]`) | `0.9328` (`[0.8981, 0.9520]`) | `+0.0082` (`[-0.0058, +0.0228]`) |
| `shared__evaluative` | 5,199 (24) | `0.7769` (`[0.7401, 0.8061]`) | **`0.7984`** (`[0.7646, 0.8322]`) | `-0.0215` (`[-0.0416, -0.0052]`) |
| `shared__comparative_or_contrastive` | 5,699 (24) | `0.7535` (`[0.6818, 0.8052]`) | `0.7891` (`[0.7232, 0.8461]`) | `-0.0355` (`[-0.0837, +0.0129]`) |
| `shared__scope_or_limitation` | 5,692 (24) | `0.2073` (`[0.1288, 0.2831]`) | `0.2044` (`[0.1268, 0.2843]`) | `+0.0028` (`[-0.0382, +0.0428]`) |
| `shared__causal_or_explanatory` | 5,383 (24) | `0.8267` (`[0.7794, 0.8518]`) | `0.8344` (`[0.7919, 0.8608]`) | `-0.0077` (`[-0.0253, +0.0056]`) |
| `shared__signposting_or_metadiscourse` | 5,814 (24) | `0.7825` (`[0.7087, 0.8397]`) | `0.7788` (`[0.6977, 0.8392]`) | `+0.0037` (`[-0.0268, +0.0380]`) |

## Pre-Registered Verdicts (`evaluate_verdicts`)

- **`scaling_verdict`:** **`base_scales_beyond_3x`**
  - `shared_train_floor_ok = true`, `non_regression_safe = true`, `role_safe = true`, `unsafe_passing_marks = []`.
  - All three positive scaling triggers fired simultaneously:
    1. `role_3x_beats_mv75 = true`: `shared__role` delta vs `MV-75` = **`+0.0209`** (`[+0.0003, +0.0420]`, `ci_lo > 0.0`).
    2. `sig_marks_vs_mv75_050` has **`8/9` marks** (`>= 3` threshold): `hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`.
    3. `mv78_beats_mv82_mv75_without_3x_drop = true`: `MV-78` `shared__role` delta vs `MV-82/MV-75` = **`+0.0516`** (`[+0.0250, +0.0782]`) with positive `3×` delta.
- **`fast_vs_3x_large_verdict`:** **`base_5x_narrows_but_trails_large_3x`**
  - `passing_marks_below_mv76_margin = []` (zero of `7` passing marks trail `MV-76` by `-0.02`; `6/7` are numerically ahead and `4/7` are significantly ahead of `3×` `ModernBERT-large`).
  - `shared__role` on `3×` narrows the `MV-75 - MV-76` gap (`-0.0471`) to `-0.0263` (`[-0.0461, -0.0076]`), which remains outside the `-0.02` equivalence margin.
- **Provisional `2×2` synthesis (LLM-built rehearsal only):** Both `ModernBERT-base` (`149M`) and `ModernBERT-large` (`395M`) scale cleanly from `3×` to `5×` with zero saturation. For binary marks, `5×` `ModernBERT-base` (`149M`) already surpasses `3×` `ModernBERT-large` (`395M`) and nearly matches `5×` `ModernBERT-large` (`MV-84`) at `~2.6×` fewer parameters and `~3.3 GB` peak training VRAM; for `role`, the `~0.043` backbone advantage of `ModernBERT-large` (`395M`) persists at `5×` (`0.7257` vs `0.6828`), keeping `ModernBERT-base` as a strong fast-layer candidate and `ModernBERT-large` as the higher-accuracy role backbone.

## Fold-0 Live Serving Export & Parity Check (`move_tagger_serve`)

- **Export (`9317e84e27`, `cpu:2`, `28s`):** `move_tagger_serve export --run-dir /work/embed-write/output/moves/mv88-r313 --arm shared --fold 0 --out /work/embed-write/output/moves/mv88-r313/bundle-fold0` exited `0`, writing `bundle_sha256 = 9d588d16bb94eceec00226f001ea3557a7acb9a97a263c97947bdeedfa0fd3a5` (`n_models = 3`, seeds `88001, 88002, 88003` routed uniformly across all `10` active heads).
- **Live scoring (`365cd8f2ff`, `gpu.3090:6GB + cpu:2`, `37s` wall, `33.7684 s` scoring):** `move_tagger_serve score --device cuda` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`) scored all `327` sections, `7,241` sentences, and `353` chunks (`serve-preds-fold0.jsonl` SHA-256 `575e09fa57ccaae885a15896ac4f867e4ad6bd832d2f9c443e72041e08b33657`, peak `1.1 GB` GPU memory).
- **Fold-0 parity against `predictions.npz` (`aed7bac848`, `cpu:2`):**
  - Fold-0 held-out eval sentences (`1,252/1,252`): **`max_abs_diff = 0.000e+00`** across all `10` heads, **`0` label mismatches** (`100.00%` exact parity).
  - All fold-0 document context sentences (`1,314/1,314`): **`max_abs_diff = 0.000e+00`** across all `10` heads, **`0` label mismatches** (`100.00%` exact parity).

## Private Artifact SHA-256 Manifest (`/work/embed-write/output/moves/mv88-r313/`)

### Step 1 Freeze Files (Verified Unchanged)

- `sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
- `report_compat.json`: `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
- `table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
- `slice_map.json`: `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
- `config.json`: `369cd224693ea1b3c1e75c10c76c568cc5370cee0a105117029970688597e6f9`
- `plan.json`: `d2b6adf6cb8f38a64d553cefbd2e89017d8227faec24f83de5017c609e91baa6`
- `freeze.json`: `7e8f6e5ca7fd9c3a80da69d453c8762acd35e7b1dd417d3f24017c2ff4949a2e`

### Step 2 Execution Artifacts (Private, Gitignored)

- `predictions.json`: `963eb0da376b4e7e59f39cc6ff7108239e439e6e9741b4189624f78151580eb4` (`28,213` bytes)
- `predictions.npz`: `923878d23afd760ce7a2009f6795e3a0c3e4bc15d02673f6a79a3f50d72ebf63` (`4,694,956` bytes)
- `results.json`: `cf4a5eae66df44b3180b808850e7efd589141cb710846b792926ed91855de422` (`4,595` bytes)
- `compare.json`: `4ee22bc6f45d6fa6aadc4d4fa37240dff01af8af25c1a55ffcf0fb7aab7c086d` (`124,523` bytes)
- `bundle-fold0/bundle.json`: `5787b91acf04abbff48711bb1dda374792013e1d584415aa4abf117cc61d4cf9` (`3,320` bytes; `bundle_sha256 = 9d588d16bb94eceec00226f001ea3557a7acb9a97a263c97947bdeedfa0fd3a5`)
- `serve-preds-fold0.jsonl`: `575e09fa57ccaae885a15896ac4f867e4ad6bd832d2f9c443e72041e08b33657` (`9,571,955` bytes)
- `fold-0..4/`: `15` `shared-s8800{1,2,3}.{json,safetensors}` checkpoints (`3` per fold, `0` replacements).

## Residuals

- **Provisional LLM-built labels (D-110, D-112):** All labels come from two local LLMs (`c0.qwen3.8-27b-hq` and `c2.gemma-26b`); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired in product code by design:** `experiments/d112_pooled_5x_base_rehearsal.py` and the exported `bundle-fold0/` remain unwired from product code until MV-46 / G-01 / G-04 pass.
- **Rare marks below `0.60`:** `boosted` (`53` agreed positives in `5×`, `kappa_050 = 0.4444`, `kappa_oof = 0.4537`, `PR-AUC = 0.4995`) and `scope_or_limitation` (`191` agreed positives, `kappa_050 = 0.2073`, `kappa_oof = 0.2411`, `PR-AUC = 0.2443`) remain below the `0.60` bar despite `5×` pooling.
- **Awaiting D-023 clean-room audit:** This PR must pass independent clean-room audit before reconciliation into `docs/todo.md` / `docs/todo-09-corpus.md`.
