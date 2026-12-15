# MV-72 · D-112 v3 midweight (`1/3` per mark) multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** on MV-67's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,212` non-MV-33 discovery sentences across `14` remaining disjoint documents and `5` corpus areas). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-72 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A411` (2026-12-15), following MV-72 Step 1 (`PR #1487`, merge `093126f8`, strong-model D-034 review `ready` `issuecomment-7744523083`, `0` blocking, `0` minor).
- **Controlled delta vs. MV-69 (`PR #1485`, merge `b0c53b1`):** Holds MV-67's identical D-023-audited D-112 v3 population (`1,212` eval sentences across `14` remaining disjoint non-MV-33 discovery docs / `5` areas / `62` sections / `75` tokenized units / `5` document-level folds `seed = 67004`, byte-identical `report_compat.json` and `table_compat.jsonl`, identical `plan_token_ids_sha256` and `plan_targets_sha256`), `ModernBERT-base` encoder (`sdpa`, `bf16`), `10` active heads (`8` tightened D-112 v3 roles + `other` and `9` D-112 v3 binary marks, `skip_marks = []`), `arms = ['shared', 'only:role']`, and training schedule (`lr = 1e-4`, `24` epochs, `warmup_share = 0.1`, `stall.epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95`, `max_replacements = 2`) constant, changing **only** `loss_weights` from MV-69's balanced `1/9` per mark (`50%` role / `50%` marks, sum `2.0`) to MV-70's geometric-midpoint `1/3` per mark (`role = 1.0`, each of `9` marks `= 1/3`, total mark weight `= 3.0`, sum `= 4.0`, `25%` role / `75%` marks) and fresh disjoint MV-72 seeds (`72001..72003` base, `72004..72005` replacement, `bootstrap_seed = 72100`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` and `folds 3 4`) exited `0`, fitting **`33` models** (`17` `shared` with `2` replacements, `16` `only:role` with `1` replacement; `30` base seeds + `3` replacement seeds; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`0.8048`** across all `33` models and all active heads).
  - Under the frozen `stall[h].epoch_share = 0.5` rule (`judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`, `max_replacements = 2`), every arm/fold/head cell reached `3/3` non-stalled finite seeds. Three seeds triggered replacement: `shared` fold `0` seed `72002` (`hedged`, `cites_source`, `signposting_or_metadiscourse`, replaced by `72004`), `shared` fold `3` seed `72003` (`scope_or_limitation`, `signposting_or_metadiscourse`, replaced by `72004`), and `only:role` fold `3` seed `72001` (`role`, replaced by `72004`).
  - `move_tagger_multi predict` and `read` exited `0` with **`complete: true`**, `short: []`, `nonfinite: []`, and held-out kappas + 95% CIs across all **10 active heads** (`role` + `9` D-112 v3 marks).
  - **Role held-out kappa & interference (`role`):** `shared = 0.4715` (`[0.3981, 0.5377]`, `-0.0635` vs. MV-69's `0.5350`) vs. `only:role = 0.3936` (`[0.3224, 0.4469]`, `-0.1442` vs. MV-69's `0.5378`), yielding positive multi-head lift **`D = +0.0779`** (`[+0.0101, +0.1561]`, `margin = 0.02`, **`costs_more_than_margin = false`**), positive across all three leave-one-seed-slot-out checks (`+0.0621`, `+0.0526`, `+0.0311`). Note that `only:role` is mathematically identical in loss to MV-69's `only:role` and differed only in random seeds (`72001..72005` vs. `69001..69005`); several `only:role` seeds in folds `2–4` exhibited slow-start trajectories just under the epoch-12 `0.95 * CSL` stall threshold (final training agreement down to `0.8048`), pulling the fresh-seed `only:role` baseline down substantially on this `14`-doc slice.
  - **Mark-head results (`shared`) & 2×2 matrix takeaways:** `quantified` reached **`0.7866`** (`[0.6836, 0.8627]`, **`+0.0108`** vs. MV-69's `0.7758`, highest across all four 2×2 cells, meeting both `0.60` point and CI bars), `hedged` reached **`0.5976`** (`[0.4898, 0.6836]`, **`+0.0298`** vs. MV-69's `0.5678`, highest across all four 2×2 cells and `0.0024` shy of `0.60`), and `signposting_or_metadiscourse` rose to **`0.4279`** (`[0.2924, 0.5629]`, **`+0.0231`** vs. MV-69's `0.4048`). Conversely, `causal_or_explanatory` (`0.5820`, `-0.0628`), `comparative_or_contrastive` (`0.4477`, `-0.0570`), `evaluative` (`0.5382`, `-0.0170`), and `cites_source` (`0.4133`, `-0.0063`) were lower than MV-69, while ultra-sparse `boosted` (`15` agreed positives) and `scope_or_limitation` (`11` agreed positives, `0` in fold `0`) remained `0.0000`.
  - `move_tagger_serve export --arm shared --fold 0` exited `0` (`bundle_sha256: edd1ae3301cb9395ee445d1370d7e4c3ba4a8512279fd0d7cb0f1e011625ed89`, exercising heterogeneous **`n_models = 4`** checkpoint routing: `[72001, 72003, 72004]` for `hedged`, `cites_source`, `signposting_or_metadiscourse` and `[72001, 72002, 72003]` for the other `7` heads), and `move_tagger_serve score` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `215/215` fold-0 held-out eval sentences and `404/404` all fold-0 document sentences, `100%` label parity across all `10` heads)** in `26.0264 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged after execution:

- `experiments/preregistration/d112_v3_midweight_rehearsal.json` sha256: `83dd5dc321f876cbb9ef81b46aa3e15a906527ba9238bf540f7e2e1b2695d2b4`
- `/work/embed-write/output/moves/mv72-r313/report_compat.json` sha256: `4a9cf9772ce55e79d794516affbdf0bf08bcdd7852708cd72568280d2f4156a8`
- `/work/embed-write/output/moves/mv72-r313/table_compat.jsonl` sha256: `357e2f070f1237e38e95432c9754e7ab614a27c900f4f3b668fe963f8d05a1e6`
- `/work/embed-write/output/moves/mv72-r313/config.json` sha256: `860ec4dad46cfca3564dead71d4fe218f2d9d5feeac708cdc64c76f37471ecde`
- `/work/embed-write/output/moves/mv72-r313/plan.json` sha256: `000ee9f0dc7c6dace0abe999d407b67b2d28657acc9dad368eebe4ec1b869705`
- `/work/embed-write/output/moves/mv72-r313/freeze.json` sha256: `739afbb12adafe7562dd4c3d4ea71f9cc20793a423d73b4aaec4021153eaff5f`
- Prior fits in `/work/embed-write/output/moves/mv72-r313/`: `0`.
- PR #1487 (`093126f8`, D-034 strong-model review `ready` `issuecomment-7744523083`) confirmed merged on `main`.
- Neither `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_v3_midweight_rehearsal.py`, any Step 1 freeze file, any other `output/moves/` directory, nor `docs/todo*.md` was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1` on training/serving runs). Both GPU fit jobs used `-c gpu.3090:1 -c cpu:2` for exact RTX 3090 `bf16` parity with MV-68/MV-69/MV-70 and dual-3090 stocking per D-102; both leases were honestly revised via `gq revise` when replacement fits and concurrent host CPU load extended wall time beyond the initial `45m` estimate. Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Execution wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `db3219f130` | `gpu.3090:1` + `cpu:2` (GPU 0) | 2 | `1h03m25s` (`1h04m` `gq`) | 0 | `complete: true`, `19` models checked (`18` base + `1` replacement) |
| Parallel GPU fit (folds `3 4`) | `9f8a55a3a8` | `gpu.3090:1` + `cpu:2` (GPU 1) | 2 | `54m37s` (`55m` `gq`) | 0 | `complete: true`, `14` models checked (`12` base + `2` replacements) |
| Held-out `predict` | `7aa7704297` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `50s` (`33.59 s` inference) | 0 | `complete: true`, `short: []`, `nonfinite: []` |
| Held-out `read` | `73eb0340d4` | `cpu:2` | 2 | `<10s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `ec394cb7fc` | `cpu:2` | 2 | `44s` | 0 | `bundle_sha256` written, `n_models = 4` (`72001..72004`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `08b1f9dea7` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `50s` (`26.0264 s` scoring) | 0 | `62` sections, `2,369` sentences, `75` chunks, `4` models, exact `0.000e+00` parity |

- **Combined GPU training time (`seconds` summed across `33` model logs):** `7,018.9 s` (`117.0 min`; `shared`: `3,769.0 s` / `62.8 min`, `only:role`: `3,250.0 s` / `54.2 min`).
- **Peak PyTorch VRAM across all `33` fits:** `3,293.81 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.1 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `72001, 72002, 72003`; replacement seeds: `72004, 72005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances (`ep12/CSL -> ep24/CSL`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 1 | 4 | 1,128.5 | `72002`: `hedged` (`0.967 -> 0.163`), `cites_source` (`0.964 -> 0.204`), `signposting_or_metadiscourse` (`0.991 -> 0.142`), replaced by `72004` |
| `shared` | 1 | 3 | 0 | 3 | 452.7 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 388.3 | None (`0`) |
| `shared` | 3 | 3 | 1 | 4 | 1,114.3 | `72003`: `scope_or_limitation` (`1.000 -> 0.206`), `signposting_or_metadiscourse` (`0.965 -> 0.083`), replaced by `72004` |
| `shared` | 4 | 3 | 0 | 3 | 685.1 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **2** | **17** | **3,769.0** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads |
| `only:role` | 0 | 3 | 0 | 3 | 712.3 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 752.9 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 335.2 | None (`0`) |
| `only:role` | 3 | 3 | 1 | 4 | 926.1 | `72001`: `role` (`0.974 -> 0.329`), replaced by `72004` |
| `only:role` | 4 | 3 | 0 | 3 | 523.6 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **1** | **16** | **3,250.0** | `5/5` folds reached `3/3` non-stalled finite seeds |
| **Combined** | **0–4** | **30** | **3** | **33** | **7,018.9** | `0` non-finite models; `0` short cells |

- **`results.json['stalled']` counts by arm and head:**
  - `shared`: `hedged = 1`, `cites_source = 1`, `scope_or_limitation = 1`, `signposting_or_metadiscourse = 2`; all other `6` heads (`role`, `boosted`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`) `= 0`.
  - `only:role`: `role = 1` (fold `3`, seed `72001`).
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `33` models and all active heads was **`0.8048`**, observed on `only:role` fold `4` seed `72003` head `role`; all `17` `shared` models reached `1.0000` final training agreement on `role`).

## Held-Out Kappas, 95% CIs, Interference `D`, and Direct Controlled Delta vs. MV-69 (All 10 Active Heads)

Basis: `14` remaining disjoint non-MV-33 discovery documents (`5` corpus areas, `5` document-level folds `seed = 67004`), LLM-built MV-67 agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 72100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`. MV-69 (`PR #1485`, `bootstrap_seed = 69100`) used the exact same MV-67 population, folds, and adapter files, differing only in `loss_weights` (`1/9`/mark vs. `1/3`/mark) and fresh seeds (`69001..69005` vs. `72001..72005`).

| Head | Eval sentences (docs) | MV-72 `shared` kappa (95% CI) | MV-72 `only:role` kappa (95% CI) | MV-72 `D = shared - only:role` (95% CI) | MV-69 `shared` kappa | Delta (`MV-72 - MV-69` `shared`) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `role` | 826 (14) | `0.4715` (`[0.3981, 0.5377]`) | `0.3936` (`[0.3224, 0.4469]`) | **`+0.0779`** (`[+0.0101, +0.1561]`) | `0.5350` | `-0.0635` | `false` / `false` |
| `hedged` | 1,145 (14) | **`0.5976`** (`[0.4898, 0.6836]`) | n/a | n/a | `0.5678` | **`+0.0298`** | `false` / `false` |
| `boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `0.0000` | `0.0000` | `false` / `false` |
| `cites_source` | 1,124 (14) | `0.4133` (`[0.2768, 0.5456]`) | n/a | n/a | `0.4196` | `-0.0063` | `false` / `false` |
| `quantified` | 1,146 (14) | **`0.7866`** (`[0.6836, 0.8627]`) | n/a | n/a | `0.7758` | **`+0.0108`** | **`true` / `true`** |
| `evaluative` | 1,047 (14) | `0.5382` (`[0.4204, 0.6279]`) | n/a | n/a | `0.5552` | `-0.0170` | `false` / `false` |
| `comparative_or_contrastive` | 1,150 (14) | `0.4477` (`[0.3296, 0.5654]`) | n/a | n/a | `0.5047` | `-0.0570` | `false` / `false` |
| `scope_or_limitation` | 1,170 (14) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `0.0000` | `0.0000` | `false` / `false` |
| `causal_or_explanatory` | 1,085 (14) | `0.5820` (`[0.4760, 0.6721]`) | n/a | n/a | `0.6448` | `-0.0628` | `false` / `false` |
| `signposting_or_metadiscourse` | 1,167 (14) | `0.4279` (`[0.2924, 0.5629]`) | n/a | n/a | `0.4048` | **`+0.0231`** | `false` / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`) vs. MV-69:**
  - MV-72 (D-112 v3, `1/3` per mark): **`D = +0.0779`** (`[+0.0101, +0.1561]`), `margin = 0.02`, **`costs_more_than_margin = false`** (`shared = 0.4715`, `only:role = 0.3936`).
  - MV-69 (D-112 v3, `1/9` per mark): `D = -0.0028` (`[-0.0393, +0.0311]`), `margin = 0.02`, `costs_more_than_margin = false` (`shared = 0.5350`, `only:role = 0.5378`).
  - Leave-one-seed-slot-out sensitivity (all three positive in MV-72):
    - `D_without_1`: **`+0.0621`** (`[-0.0096, +0.1401]`) (MV-69: `-0.0157`)
    - `D_without_2`: **`+0.0526`** (`[-0.0132, +0.1205]`) (MV-69: `-0.0016`)
    - `D_without_3`: **`+0.0311`** (`[-0.0726, +0.1306]`) (MV-69: `-0.0353`)

## Complete 2×2 Matrix: Scheme (`v2` vs. `v3`) × Mark Loss Weight (`1/9` Balanced vs. `1/3` Midweight)

MV-72 completes the four-cell rehearsal matrix across MV-68 (`v2`, `1/9`), MV-70 (`v2`, `1/3`), MV-69 (`v3`, `1/9`), and MV-72 (`v3`, `1/3`). Remember that the two `v2` cells evaluate on MV-64's `24`-doc / `7`-area slice (`1,220` sentences, `9` roles + `other`) whereas the two `v3` cells evaluate on MV-67's disjoint `14`-doc / `5`-area slice (`1,212` sentences, `8` tightened roles + `other`).

| Summary metric | MV-68 (`v2`, `1/9`) | MV-70 (`v2`, `1/3`) | MV-69 (`v3`, `1/9`) | MV-72 (`v3`, `1/3`) |
| --- | ---: | ---: | ---: | ---: |
| Slice (docs / areas / eval sents) | `24 / 7 / 1,220` | `24 / 7 / 1,220` | `14 / 5 / 1,212` | `14 / 5 / 1,212` |
| Total models fit (`base + replacements`) | `31` (`30 + 1`) | **`30` (`30 + 0`)** | `31` (`30 + 1`) | `33` (`30 + 3`) |
| `shared` stalls (head-instances) | `2` (`1` seed) | **`0`** | **`0`** | `5` (`2` seeds) |
| `only:role` stalls (seeds) | `0` | `0` | `1` | `1` |
| Min final training agreement | `0.9896` | `0.9900` | `0.9968` | `0.8048` |
| `role` `shared` kappa (95% CI) | `0.5285` (`[0.4834, 0.5738]`) | `0.5272` (`[0.4751, 0.5802]`) | **`0.5350`** (`[0.4704, 0.5959]`) | `0.4715` (`[0.3981, 0.5377]`) |
| `role` `only:role` kappa (95% CI) | `0.4970` (`[0.4353, 0.5561]`) | `0.5300` (`[0.4771, 0.5824]`) | **`0.5378`** (`[0.4787, 0.5925]`) | `0.3936` (`[0.3224, 0.4469]`) |
| `role` `D = shared - only:role` (95% CI) | `+0.0316` (`[-0.0020, +0.0689]`) | `-0.0028` (`[-0.0260, +0.0202]`) | `-0.0028` (`[-0.0393, +0.0311]`) | **`+0.0779`** (`[+0.0101, +0.1561]`) |
| Heads meeting `0.60` point / CI bar | `1 / 1` | `1 / 1` | **`2 / 1`** | `1 / 1` |

Per-head `shared` kappa across all four cells (`10` active heads):

| Head | MV-68 (`v2`, `1/9`) | MV-70 (`v2`, `1/3`) | MV-69 (`v3`, `1/9`) | MV-72 (`v3`, `1/3`) | `v2` weight delta (`MV-70 - MV-68`) | `v3` weight delta (`MV-72 - MV-69`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `role` | `0.5285` | `0.5272` | **`0.5350`** | `0.4715` | `-0.0013` | `-0.0635` |
| `hedged` | `0.4158` | `0.5189` | `0.5678` | **`0.5976`** | **`+0.1031`** | **`+0.0298`** |
| `boosted` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `cites_source` | **`0.4579`** | `0.4036` | `0.4196` | `0.4133` | `-0.0543` | `-0.0063` |
| `quantified` | `0.7218` | `0.7556` | `0.7758` | **`0.7866`** | **`+0.0338`** | **`+0.0108`** |
| `evaluative` | **`0.5696`** | `0.5576` | `0.5552` | `0.5382` | `-0.0120` | `-0.0170` |
| `comparative_or_contrastive` | `0.3543` | `0.2664` | **`0.5047`** | `0.4477` | `-0.0879` | `-0.0570` |
| `scope_or_limitation` | **`0.0946`** | `0.0000` | `0.0000` | `0.0000` | `-0.0946` | `0.0000` |
| `causal_or_explanatory` | `0.5298` | `0.5495` | **`0.6448`** | `0.5820` | `+0.0197` | `-0.0628` |
| `signposting_or_metadiscourse` | `0.4776` | **`0.5775`** | `0.4048` | `0.4279` | **`+0.0999`** | **`+0.0231`** |

Consistent cross-scheme weight patterns (`1/3` vs. `1/9` on both `v2` and `v3`):

1. **Consistent mark winners under `1/3`/mark:** `hedged` (`+0.1031` on `v2`, `+0.0298` on `v3` -> `0.5976`), `quantified` (`+0.0338` on `v2`, `+0.0108` on `v3` -> `0.7866`), and `signposting_or_metadiscourse` (`+0.0999` on `v2`, `+0.0231` on `v3` -> `0.4279`) improved under `1/3` on **both** schemes.
2. **Consistent mark losers under `1/3`/mark:** `comparative_or_contrastive` (`-0.0879` on `v2`, `-0.0570` on `v3`), `evaluative` (`-0.0120` on `v2`, `-0.0170` on `v3`), and `cites_source` (`-0.0543` on `v2`, `-0.0063` on `v3`) were lower under `1/3` on **both** schemes.
3. **Overall `v3` cell comparison:** On MV-67's `14`-doc v3 slice, MV-69 (`1/9`/mark) achieved higher `role` (`0.5350` vs. `0.4715`), higher `causal_or_explanatory` (`0.6448` vs. `0.5820`, clearing `0.60`), higher `comparative_or_contrastive` (`0.5047` vs. `0.4477`), and zero `shared` stalls (`0` vs. `5`), whereas MV-72 (`1/3`/mark) set the 2×2 highs on `quantified` (`0.7866`) and `hedged` (`0.5976`) and showed strong positive multi-head lift over its own fresh-seed `only:role` baseline (`D = +0.0779`, `[+0.0101, +0.1561]`).

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `ec394cb7fc`):** exited `0` in `44s`.
  - `bundle_sha256`: `edd1ae3301cb9395ee445d1370d7e4c3ba4a8512279fd0d7cb0f1e011625ed89`
  - `n_models`: `4` unique checkpoints (`72001, 72002, 72003, 72004`) with heterogeneous per-head routing exercised live: `[72001, 72003, 72004]` for `hedged`, `cites_source`, and `signposting_or_metadiscourse` (where `72002` tripped the epoch-12 stall rule), and `[72001, 72002, 72003]` for the remaining `7` heads (`role`, `boosted`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`).
- **`score` (`--device cuda`, lease `08b1f9dea7`):** exited `0` in `50s` (`26.0264 s` live scoring wall time across `62` sections / `2,369` sentences / `75` chunks / `4` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, `float64` mean of `3` selected seeds per head):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`215 / 215` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads (`7.947e-08` if averaged in `float32`), **`215 / 215` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents: **`404 / 404` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads (`7.947e-08` if averaged in `float32`), **`404 / 404` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

- `/work/embed-write/output/moves/mv72-r313/results.json`: `1a1815e01e3c1bdaf39fbd91ff232ee2440c9106e17d365b61fa66d7bcfb34b2` (`5,903` bytes)
- `/work/embed-write/output/moves/mv72-r313/predictions.json`: `8162970ae5d19598918f163149cf6aaf3dc6cf0b96e0cbceb5178342d0ef4286` (`31,078` bytes)
- `/work/embed-write/output/moves/mv72-r313/predictions.npz`: `3aedc80c4b49f54d0652faf73368db4c6be48da92f5b3baeb1c0f57d895e4dde` (`2,049,866` bytes)
- `/work/embed-write/output/moves/mv72-r313/bundle-fold0/bundle.json`: `73a45f44165e68226d2ebc545f0b4549956863710dc34d7027c28dc7ef0da6f5` (`3,495` bytes; `bundle_sha256`: `edd1ae3301cb9395ee445d1370d7e4c3ba4a8512279fd0d7cb0f1e011625ed89`)
- `/work/embed-write/output/moves/mv72-r313/serve-preds-fold0.jsonl`: `cf3a43345b6b68171091ff9f7adb4b450d6de11ed0e2ac9296c5d3e9ef8a34d2` (`3,124,915` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are MV-67 local-LLM agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Fresh-seed slow-start sensitivity on `only:role` and `role` (`14`-doc slice):** Although `only:role` is loss-identical between MV-69 (`0.5378`) and MV-72 (`0.3936`), several MV-72 `only:role` seeds in folds `2–4` experienced slow-start trajectories that stayed just below the epoch-12 `0.95 * CSL` stall cutoff (`role` final training agreement `0.9248` on fold `2` seed `72001`, `0.8561` on fold `3` seed `72003`, `0.8048` on fold `4` seed `72003`; all above `train_floor = 0.60`). Similarly, `shared` fold `0` seed `72002` and fold `3` seed `72003` were slow-starting on `role` (`ep12` loss `1.173` and `0.816`) while only tripping the stall rule on mark heads, so those seeds remained in the `role` ensemble. This highlights seed-to-seed optimization variance at `lr = 1e-4` over `14` documents (`~50` training sections per fold) and shows why `D` (`+0.0779`) must be read alongside the absolute MV-69 vs. MV-72 `shared` comparison (`0.5350` vs. `0.4715`).
3. **Acute rare-mark sparsity (`scope_or_limitation`, `boosted`):** `scope_or_limitation` (`11` agreed positives across `1,170` sentences; `0` in fold `0`) and `boosted` (`15` agreed positives across `1,179` sentences) remained `0.0000` even under `3×` higher mark loss weight (`1/3` vs. `1/9`), confirming that extreme positive scarcity on the `14`-doc slice—not mark loss weight—is the bottleneck.
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit on `gemini-4-neon-high` before reconciliation.
