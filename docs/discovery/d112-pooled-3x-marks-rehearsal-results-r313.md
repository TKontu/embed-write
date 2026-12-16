# MV-77 · D-112 `3x` pooled `ModernBERT-base` heading + paragraph-mark rehearsal (`include_heading_and_para_marks = true`): step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, over `3,633` pooled `main` evaluation sentences across `24` non-MV-33 discovery documents, `7` corpus areas, `160` unique `(doc, sec)` sections [`159` headed, `138` multi-paragraph, `1,428` non-empty frame paragraphs out of `2,019` stored], and `182` tokenized units). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-77 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A438` (2026-12-16), following MV-77 Step 1 (`PR #1513`, merge `b448fd8`, strong-model D-034 review `ready` `issuecomment-7756088955`, `0` blocking, `0` material, `2` minor non-blocking notes).
- **Controlled design (single input toggle vs. MV-75 at `$0.00` USD):** Flip **`input.include_heading_and_para_marks = true`** (natively implemented in unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`, left `false` in MV-61..76) while holding MV-75's exact `ModernBERT-base` (`149M`, revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`) backbone, balanced-loss multi-head recipe (`10` active heads, `skip_marks = []`, `loss_weights`: `role = 1.0` and each of `9` marks `= 1/9`, total sum `2.0`, `arms = ['shared', 'only:role']`, `lr = 1e-4`, `24` epochs, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `dropout = 0.1`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12`, `threshold = 0.95`, `max_replacements = 2`), verbatim `24/24` MV-74/MV-75 document folds (`0` sentence-key overlap across `64∩67`, `64∩73`, `67∩73`, `0` document fold leakage, `0` MV-33 overlap across `7` checked docs, `0` test-half overlap, `26` MV-64 `refute_or_reject` role rows masked while preserving all `9` shared marks verbatim), and fresh MV-77 seeds (`77001..77003` base, `77004..77005` replacement, `bootstrap_seed = 77100`, subset seeds `77100`/`77200`/`77300`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` under `7858c338f7` and `folds 3 4` under `beb627f116`) exited `0`, fitting **`30` models** (`15` `shared`, `15` `only:role`; **`0` replacements** across all `5` folds and both arms; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`0.9903`** across all `30` models and all active heads).
  - Under the frozen `stall[h].epoch_share = 0.5` rule (`judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`), every arm/fold/head cell reached `3/3` non-stalled finite seeds on the first try (**`0` stalls** on `shared` across all `10` heads and **`0` stalls** on `only:role`).
  - **Pooled `24`-doc / `3,633`-sentence held-out kappas (`results.json`):**
    - **`role` clears both the `0.60` point bar and the 95% CI lower-bound bar (`ci_meets_bar = true`) on both arms:** `shared = 0.6449` (`[0.6090, 0.6758]`) vs. `only:role = 0.6434` (`[0.6008, 0.6771]`), with interference **`D = +0.0015`** (`[-0.0181, +0.0228]`, `margin = 0.02`, **`costs_more_than_margin = false`**).
    - **`7/9` marks clear the `0.60` point bar, and `5/9` clear the 95% CI lower-bound bar (`ci_meets_bar = true`):** `quantified = 0.8886` (`[0.8446, 0.9190]`), `hedged = 0.8080` (`[0.7556, 0.8604]`), `causal_or_explanatory = 0.7529` (`[0.6966, 0.7988]`), `evaluative = 0.7180` (`[0.6672, 0.7539]`), `cites_source = 0.7070` (`[0.5731, 0.7953]`), `signposting_or_metadiscourse = 0.6754` (`[0.5919, 0.7519]`), and `comparative_or_contrastive = 0.6594` (`[0.6016, 0.7066]`). `scope_or_limitation` reached `0.1773` (`[0.0804, 0.2666]`, `152` agreed positives), and `boosted` remained `0.0000` (`35` agreed positives).
  - **Pre-registered paired heading + paragraph-mark delta vs. MV-75 (`include_heading_and_para_marks = false`, `subset_compare.json`):**
    - **`pooled_3x_vs_mv75` (`24` docs / `3,633` sents, `folds_identical = true`, `seed = 77100`):** Flipping `include_heading_and_para_marks = true` on `3x` pooled D-112 `ModernBERT-base` produces **no net gain over MV-75**: `shared__role` **`+0.0009`** (`[-0.0158, +0.0152]`, `0.6440 -> 0.6449`), `only:role__role` **`+0.0046`** (`[-0.0073, +0.0159]`, `0.6388 -> 0.6434`), `0/11` head-arm cells show a strictly positive 95% CI, and `1/11` (`shared__comparative_or_contrastive`) drops significantly (`-0.0506`, `[-0.0849, -0.0095]`, `0.7100 -> 0.6594`).
    - **Per-slice paired deltas vs. MV-75 (`folds_identical = true`):** `mv67_subset_vs_mv75` (`14` docs / `1,212` sents, `seed = 77100`): `shared__role` `+0.0120` (`[-0.0070, +0.0326]`), all 11 CIs span `0` (`shared__comparative_or_contrastive` `-0.0711 [-0.1478, +0.0000]`); `mv64_subset_vs_mv75` (`24` docs / `1,220` sents, `seed = 77200`): `shared__role` `-0.0017` (`[-0.0257, +0.0197]`), with statistically significant drops on `shared__evaluative` (`-0.0624 [-0.1158, -0.0101]`) and `shared__signposting_or_metadiscourse` (`-0.0580 [-0.1120, -0.0190]`); `mv73_subset_vs_mv75` (`13` docs / `1,201` sents, `seed = 77300`): `shared__role` `-0.0082` (`[-0.0351, +0.0144]`), all 11 CIs span `0`.
  - **Pre-registered paired deltas vs. MV-74 (`2x`), MV-69 (`1x`), MV-68 (`1x`), and standalone MV-73:**
    - `mv67_subset_vs_mv74` (`14` docs / `1,212` sents): `shared__role` **`+0.0280`** (`[+0.0039, +0.0526]`), `shared__quantified` **`+0.0626`** (`[+0.0122, +0.1288]`), `shared__evaluative` **`+0.0626`** (`[+0.0258, +0.1011]`).
    - `mv64_subset_vs_mv74` (`24` docs / `1,220` sents): `shared__role` `+0.0260` (`[-0.0036, +0.0528]`), `shared__comparative_or_contrastive` **`+0.1130`** (`[+0.0240, +0.2101]`), `shared__hedged` **`+0.0490`** (`[+0.0004, +0.1019]`), `shared__quantified` **`+0.0303`** (`[+0.0064, +0.0561]`).
    - `mv67_subset_vs_mv69` (`14` docs / `1,212` sents) and `mv64_subset_vs_mv68` (`24` docs / `1,220` sents): every non-degenerate head (`9/9` on both slices) shows a large, strictly positive 95% paired bootstrap CI (`shared__role` `+0.1066` vs. MV-69, `+0.1138` vs. MV-68).
    - `mv73_subset` standalone (`13` docs / `1,201` sents): `shared__role = 0.6400` (`[0.5709, 0.7063]`), `only:role__role = 0.6421` (`[0.5580, 0.7025]`), `7/9` marks above `0.60`.
  - **Fold-0 live serving parity (`move_tagger_serve`, `include_heading_and_para_marks = true`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256: ebc8a748d74e9eb67608e81341ea7e0fcf40e4bb4d4c64588564ec1ac612ab74`, `bundle.json['input']['include_heading_and_para_marks'] = true`, `3` unique checkpoints `77001, 77002, 77003` routed uniformly across all `10` heads), and `score --device cuda` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `669/669` fold-0 held-out eval sentences and `827/827` all fold-0 document sentences, `100%` label parity across all `10` heads)** in **`34.1888 s`** on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`, `160` sections, `4,724` sentences, `182` chunks — matching MV-75's `182` chunks and faster than MV-75's `49.5334 s` live scoring wall time).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches) after execution:

- `experiments/preregistration/d112_pooled_3x_marks_rehearsal.json`: `1d1431533068e4ec19473a8a9c2870bc52e6c9de757a9dbb9d333261090e3655`
- `experiments/d112_pooled_3x_marks_rehearsal.py`: `e1a55d42b4a68e5f028a259fabf199c007ea0e8267ccdbe51e43bd0095a1fcab`
- `/work/embed-write/output/moves/mv77-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv77-r313/report_compat.json`: `51043c88a844cd13a74e3ed34a9747b18c5916cc21a5bf1feb02fe294cbd0751`
- `/work/embed-write/output/moves/mv77-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv77-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv77-r313/config.json`: `fec05a3f343468f008bd7d5246ca9b53518067d3fae7340be00f18888b265479`
- `/work/embed-write/output/moves/mv77-r313/plan.json`: `58ad6616352cff185a070a386b2e27b68301d1a5f981d5b231d521adad17199e`
- `/work/embed-write/output/moves/mv77-r313/freeze.json`: `8066fb9fb5eaafbbfb8eac817cbe2335835e71df392c76cb09f9a6a07efe9cbe`
- Prior fits/predictions in `/work/embed-write/output/moves/mv77-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- PR #1513 (`b448fd8`, strong-model D-034 review `ready` `issuecomment-7756088955`) confirmed merged on `main`.
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_3x_marks_rehearsal.py`, `experiments/preregistration/d112_pooled_3x_marks_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv77-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Per `gq advice` (`4.1/6 GB` VRAM, `1.0/2` CPU threads), GPU fits used `-c gpu.3090:6GB -c cpu:2` rather than A2000 to preserve exact `bf16` RTX 3090 hardware parity with MV-69, MV-74, and MV-75 while keeping RTX 3090 slots stocked in parallel (D-102); both fit lease estimates were honestly revised mid-run via `gq revise` after folds 0 and 3 completed (`7858c338f7` to `105m` remaining, `beb627f116` to `50m` remaining). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `7858c338f7` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `2h05m37s` (`2h04m` run) | 0 | `complete: true`, `18` models checked (`18` base + `0` replacements), peak `4.1 GB` VRAM |
| Parallel GPU fit (folds `3 4`) | `beb627f116` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `1h37m40s` (`1h36m` run) | 0 | `complete: true`, `12` models checked (`12` base + `0` replacements), peak `4.0 GB` VRAM |
| Held-out `predict` | `fee76819be` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `3m08s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`43.172 s` GPU inference) |
| Held-out `read` | `feded40051` | `cpu:2` | 2 | `<1m` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| Paired subset `compare` | `e7eafd39b3` | `cpu:2` | 2 | `~3m` | 0 | `subset_compare.json` written (all `9` pre-registered comparisons) |
| `move_tagger_serve export` (`shared`, fold `0`) | `7bb050377e` | `cpu:2` | 2 | `<1m` | 0 | `bundle_sha256` written, `n_models = 3` (`77001..77003`), `include_heading_and_para_marks = true` |
| `move_tagger_serve score` (fold `0`, `cuda`) | `796a36d675` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `1m40s` | 0 | `160` sections, `4,724` sentences, `182` chunks, `34.1888 s` live scoring |
| Fold-0 parity & hash verification | `3b09b113eb` | `cpu:2` | 2 | `<5s` | 0 | `669/669` eval & `827/827` all fold-0 sentences, `max_abs_diff = 0.000e+00`, `0` label mismatches |

- **Combined GPU training time (`seconds` summed across `30` model logs):** `13,002.6 s` (`216.7 min`; `shared`: `7,148.1 s` / `119.1 min`, `only:role`: `5,854.5 s` / `97.6 min`).
- **Peak PyTorch VRAM across all `30` fits:** `3,320.94 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.1 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `77001, 77002, 77003`; replacement seeds: `77004, 77005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 1,792.1 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 1,338.3 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 890.6 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 1,774.0 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 1,353.0 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **7,148.1** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls) |
| `only:role` | 0 | 3 | 0 | 3 | 1,309.5 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 1,211.5 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 789.0 | None (`0`) |
| `only:role` | 3 | 3 | 0 | 3 | 1,294.9 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 1,249.6 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **5,854.5** | `5/5` folds reached `3/3` non-stalled finite seeds (`0` stalls) |
| **Combined** | **0–4** | **30** | **0** | **30** | **13,002.6** | `0` non-finite models; `0` short cells; `0` stalls |

- **`results.json['stalled']` counts by arm and head:** `0` across all `10` heads on `shared` and `0` on `only:role`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `30` models and all active heads was **`0.9903`**).

## Pooled Held-Out Kappas, 95% CIs, and Interference `D` (`24` Docs / `3,633` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `7` corpus areas, `5` verbatim MV-74/MV-75 document-level folds), LLM-built agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 77100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

| Head | Eval sentences (docs) | MV-77 `shared` kappa (95% CI) | MV-77 `only:role` kappa (95% CI) | MV-77 `D = shared - only:role` (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | --- |
| `role` | 2,408 (24) | **`0.6449`** (`[0.6090, 0.6758]`) | **`0.6434`** (`[0.6008, 0.6771]`) | **`+0.0015`** (`[-0.0181, +0.0228]`) | **`true` / `true`** |
| `hedged` | 3,435 (24) | **`0.8080`** (`[0.7556, 0.8604]`) | n/a | n/a | **`true` / `true`** |
| `boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `cites_source` | 3,366 (24) | **`0.7070`** (`[0.5731, 0.7953]`) | n/a | n/a | **`true`** / `false` |
| `quantified` | 3,431 (24) | **`0.8886`** (`[0.8446, 0.9190]`) | n/a | n/a | **`true` / `true`** |
| `evaluative` | 3,137 (24) | **`0.7180`** (`[0.6672, 0.7539]`) | n/a | n/a | **`true` / `true`** |
| `comparative_or_contrastive` | 3,420 (24) | **`0.6594`** (`[0.6016, 0.7066]`) | n/a | n/a | **`true` / `true`** |
| `scope_or_limitation` | 3,385 (24) | `0.1773` (`[0.0804, 0.2666]`) | n/a | n/a | `false` / `false` |
| `causal_or_explanatory` | 3,244 (24) | **`0.7529`** (`[0.6966, 0.7988]`) | n/a | n/a | **`true` / `true`** |
| `signposting_or_metadiscourse` | 3,472 (24) | **`0.6754`** (`[0.5919, 0.7519]`) | n/a | n/a | **`true`** / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`):**
  - **`D = +0.0015`** (`[-0.0181, +0.0228]`), `margin = 0.02`, **`costs_more_than_margin = false`**.
  - Leave-one-seed-slot-out sensitivity:
    - `D_without_1`: **`+0.0142`** (`[-0.0171, +0.0522]`)
    - `D_without_2`: **`-0.0022`** (`[-0.0204, +0.0149]`)
    - `D_without_3`: **`+0.0234`** (`[-0.0123, +0.0681]`)

## Pre-Registered Paired Heading + Paragraph-Mark Deltas vs. MV-75 (`include_heading_and_para_marks = false`)

### 1. `pooled_3x_vs_mv75` (`24` Docs / `3,633` Aligned Eval Sentences, `folds_identical = true`, `seed = 77100`)

Basis: Full `3x` pooled population (`24` non-MV-33 discovery docs, `7` corpus areas, `3,633` eval sentences, verbatim identical `24/24` folds), document-level paired bootstrap (`2,000` draws, `bootstrap_seed = 77100`), LLM-built agreed targets (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`). Single controlled delta: MV-77 (`include_heading_and_para_marks = true`) minus MV-75 (`include_heading_and_para_marks = false`).

| Arm / Head | Eval sents (docs) | MV-77 (+marks) kappa (95% CI) | MV-75 (no marks) kappa (95% CI) | Paired delta `MV-77 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 2,408 (24) | `0.6449` (`[0.6090, 0.6758]`) | `0.6440` (`[0.6110, 0.6719]`) | `+0.0009` (`[-0.0158, +0.0152]`) |
| `only:role__role` | 2,408 (24) | `0.6434` (`[0.6016, 0.6784]`) | `0.6388` (`[0.5991, 0.6713]`) | `+0.0046` (`[-0.0073, +0.0159]`) |
| `shared__hedged` | 3,435 (24) | `0.8080` (`[0.7544, 0.8575]`) | `0.8151` (`[0.7531, 0.8652]`) | `-0.0071` (`[-0.0346, +0.0247]`) |
| `shared__boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 3,366 (24) | `0.7070` (`[0.5714, 0.7962]`) | `0.7347` (`[0.5999, 0.8345]`) | `-0.0277` (`[-0.0718, +0.0109]`) |
| `shared__quantified` | 3,431 (24) | `0.8886` (`[0.8421, 0.9189]`) | `0.8849` (`[0.8369, 0.9176]`) | `+0.0037` (`[-0.0135, +0.0221]`) |
| `shared__evaluative` | 3,137 (24) | `0.7180` (`[0.6689, 0.7538]`) | `0.7426` (`[0.6895, 0.7894]`) | `-0.0246` (`[-0.0554, +0.0037]`) |
| `shared__comparative_or_contrastive` | 3,420 (24) | `0.6594` (`[0.6035, 0.7086]`) | `0.7100` (`[0.6435, 0.7610]`) | **`-0.0506`** (`[-0.0849, -0.0095]`) |
| `shared__scope_or_limitation` | 3,385 (24) | `0.1773` (`[0.0807, 0.2744]`) | `0.1639` (`[0.0890, 0.2550]`) | `+0.0134` (`[-0.0481, +0.0581]`) |
| `shared__causal_or_explanatory` | 3,244 (24) | `0.7529` (`[0.6979, 0.7962]`) | `0.7589` (`[0.7094, 0.8053]`) | `-0.0060` (`[-0.0270, +0.0115]`) |
| `shared__signposting_or_metadiscourse` | 3,472 (24) | `0.6754` (`[0.5855, 0.7493]`) | `0.6936` (`[0.5771, 0.7945]`) | `-0.0181` (`[-0.0642, +0.0224]`) |

### 2. `mv67_subset_vs_mv75` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 77100`)

| Arm / Head | Eval sents (docs) | MV-77 (+marks) kappa (95% CI) | MV-75 (no marks) kappa (95% CI) | Paired delta `MV-77 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | `0.6416` (`[0.5806, 0.6966]`) | `0.6296` (`[0.5624, 0.6900]`) | `+0.0120` (`[-0.0070, +0.0326]`) |
| `only:role__role` | 826 (14) | `0.6333` (`[0.5593, 0.6948]`) | `0.6395` (`[0.5659, 0.7017]`) | `-0.0062` (`[-0.0346, +0.0221]`) |
| `shared__hedged` | 1,145 (14) | `0.7979` (`[0.7335, 0.8631]`) | `0.8184` (`[0.7612, 0.8741]`) | `-0.0205` (`[-0.0645, +0.0195]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | `0.7028` (`[0.5334, 0.8173]`) | `0.6957` (`[0.4820, 0.8445]`) | `+0.0071` (`[-0.0465, +0.0935]`) |
| `shared__quantified` | 1,146 (14) | `0.9085` (`[0.8721, 0.9422]`) | `0.8938` (`[0.8600, 0.9264]`) | `+0.0146` (`[-0.0130, +0.0481]`) |
| `shared__evaluative` | 1,047 (14) | `0.7694` (`[0.6939, 0.8235]`) | `0.7572` (`[0.6775, 0.8260]`) | `+0.0122` (`[-0.0239, +0.0561]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | `0.6389` (`[0.5057, 0.7570]`) | `0.7100` (`[0.5894, 0.8253]`) | `-0.0711` (`[-0.1478, +0.0000]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `-0.0095` (`[-0.0143, -0.0021]`) | `-0.0095` (`[-0.0143, -0.0036]`) | `+0.0000` (`[-0.0013, +0.0033]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | `0.7450` (`[0.6634, 0.8134]`) | `0.7460` (`[0.6691, 0.8164]`) | `-0.0010` (`[-0.0506, +0.0444]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | `0.6191` (`[0.4557, 0.7650]`) | `0.6192` (`[0.4575, 0.7681]`) | `-0.0001` (`[-0.0587, +0.0382]`) |

### 3. `mv64_subset_vs_mv75` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = true`, `seed = 77200`)

| Arm / Head | Eval sents (docs) | MV-77 (+marks) kappa (95% CI) | MV-75 (no marks) kappa (95% CI) | Paired delta `MV-77 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | `0.6476` (`[0.5938, 0.6988]`) | `0.6492` (`[0.5916, 0.7068]`) | `-0.0017` (`[-0.0257, +0.0197]`) |
| `only:role__role` | 756 (24) | `0.6503` (`[0.5971, 0.7025]`) | `0.6410` (`[0.5916, 0.6897]`) | `+0.0093` (`[-0.0187, +0.0320]`) |
| `shared__hedged` | 1,152 (24) | `0.8239` (`[0.7565, 0.8910]`) | `0.8143` (`[0.7344, 0.8881]`) | `+0.0096` (`[-0.0310, +0.0554]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | `0.6313` (`[0.4813, 0.7628]`) | `0.7189` (`[0.5957, 0.8185]`) | `-0.0876` (`[-0.1737, +0.0000]`) |
| `shared__quantified` | 1,131 (24) | `0.8331` (`[0.7658, 0.8910]`) | `0.8434` (`[0.7709, 0.9041]`) | `-0.0103` (`[-0.0292, +0.0076]`) |
| `shared__evaluative` | 1,052 (24) | `0.7065` (`[0.6399, 0.7735]`) | `0.7689` (`[0.7116, 0.8258]`) | **`-0.0624`** (`[-0.1158, -0.0101]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | `0.6639` (`[0.5578, 0.7650]`) | `0.6935` (`[0.5823, 0.7892]`) | `-0.0296` (`[-0.0929, +0.0291]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1930` (`[-0.0073, 0.3737]`) | `0.1879` (`[0.0573, 0.3090]`) | `+0.0050` (`[-0.1478, +0.1306]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | `0.7601` (`[0.6887, 0.8143]`) | `0.7591` (`[0.6879, 0.8147]`) | `+0.0010` (`[-0.0313, +0.0354]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | `0.7273` (`[0.6252, 0.8205]`) | `0.7853` (`[0.6897, 0.8781]`) | **`-0.0580`** (`[-0.1120, -0.0190]`) |

### 4. `mv73_subset_vs_mv75` (`13` Docs / `1,201` Aligned Eval Sentences, `folds_identical = true`, `seed = 77300`)

| Arm / Head | Eval sents (docs) | MV-77 (+marks) kappa (95% CI) | MV-75 (no marks) kappa (95% CI) | Paired delta `MV-77 - MV-75` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (13) | `0.6400` (`[0.5709, 0.7063]`) | `0.6482` (`[0.5859, 0.7031]`) | `-0.0082` (`[-0.0351, +0.0144]`) |
| `only:role__role` | 826 (13) | `0.6421` (`[0.5580, 0.7025]`) | `0.6310` (`[0.5506, 0.6889]`) | `+0.0111` (`[-0.0083, +0.0349]`) |
| `shared__hedged` | 1,138 (13) | `0.8013` (`[0.6857, 0.8995]`) | `0.8122` (`[0.7089, 0.8909]`) | `-0.0109` (`[-0.0587, +0.0416]`) |
| `shared__boosted` | 1,197 (13) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,112 (13) | `0.7773` (`[0.6221, 0.8688]`) | `0.7976` (`[0.6378, 0.9015]`) | `-0.0203` (`[-0.0832, +0.0158]`) |
| `shared__quantified` | 1,154 (13) | `0.9207` (`[0.8620, 0.9599]`) | `0.9140` (`[0.8592, 0.9563]`) | `+0.0067` (`[-0.0240, +0.0340]`) |
| `shared__evaluative` | 1,038 (13) | `0.6727` (`[0.6049, 0.7225]`) | `0.6935` (`[0.6146, 0.7471]`) | `-0.0207` (`[-0.0446, +0.0035]`) |
| `shared__comparative_or_contrastive` | 1,122 (13) | `0.6789` (`[0.5154, 0.8082]`) | `0.7348` (`[0.6024, 0.8385]`) | `-0.0558` (`[-0.1731, +0.0628]`) |
| `shared__scope_or_limitation` | 1,060 (13) | `0.2025` (`[0.0687, 0.3659]`) | `0.1820` (`[0.0844, 0.3350]`) | `+0.0205` (`[-0.0329, +0.0797]`) |
| `shared__causal_or_explanatory` | 1,076 (13) | `0.7535` (`[0.6715, 0.8198]`) | `0.7722` (`[0.6967, 0.8322]`) | `-0.0186` (`[-0.0578, +0.0169]`) |
| `shared__signposting_or_metadiscourse` | 1,157 (13) | `0.6709` (`[0.5567, 0.7866]`) | `0.6640` (`[0.5051, 0.8369]`) | `+0.0068` (`[-0.0686, +0.0776]`) |

## Pre-Registered Paired Deltas vs. MV-74, MV-69, MV-68 & Standalone MV-73

### 5. `mv67_subset_vs_mv74` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 77100`)

| Arm / Head | Eval sents (docs) | MV-77 (3x +marks) kappa (95% CI) | MV-74 (2x base) kappa (95% CI) | Paired delta `MV-77 - MV-74` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6416`** (`[0.5806, 0.6966]`) | `0.6136` (`[0.5423, 0.6678]`) | **`+0.0280`** (`[+0.0039, +0.0526]`) |
| `only:role__role` | 826 (14) | `0.6333` (`[0.5593, 0.6948]`) | `0.6238` (`[0.5590, 0.6773]`) | `+0.0094` (`[-0.0277, +0.0454]`) |
| `shared__hedged` | 1,145 (14) | `0.7979` (`[0.7335, 0.8631]`) | `0.7614` (`[0.6793, 0.8460]`) | `+0.0365` (`[+0.0000, +0.0791]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | `0.7028` (`[0.5334, 0.8173]`) | `0.6636` (`[0.4801, 0.8127]`) | `+0.0392` (`[-0.0357, +0.1094]`) |
| `shared__quantified` | 1,146 (14) | **`0.9085`** (`[0.8721, 0.9422]`) | `0.8459` (`[0.7724, 0.9104]`) | **`+0.0626`** (`[+0.0122, +0.1288]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7694`** (`[0.6939, 0.8235]`) | `0.7068` (`[0.6261, 0.7637]`) | **`+0.0626`** (`[+0.0258, +0.1011]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | `0.6389` (`[0.5057, 0.7570]`) | `0.6236` (`[0.4510, 0.7532]`) | `+0.0152` (`[-0.1023, +0.1623]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `-0.0095` (`[-0.0143, -0.0021]`) | `0.0000` (`[0.0000, 0.0000]`) | **`-0.0095`** (`[-0.0143, -0.0022]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | `0.7450` (`[0.6634, 0.8134]`) | `0.6979` (`[0.6091, 0.7734]`) | `+0.0471` (`[-0.0076, +0.1092]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | `0.6191` (`[0.4557, 0.7650]`) | `0.5365` (`[0.3835, 0.6818]`) | `+0.0825` (`[+0.0000, +0.1785]`) |

### 6. `mv64_subset_vs_mv74` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = true`, `seed = 77200`)

| Arm / Head | Eval sents (docs) | MV-77 (3x +marks) kappa (95% CI) | MV-74 (2x base) kappa (95% CI) | Paired delta `MV-77 - MV-74` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | `0.6476` (`[0.5938, 0.6988]`) | `0.6215` (`[0.5732, 0.6703]`) | `+0.0260` (`[-0.0036, +0.0528]`) |
| `only:role__role` | 756 (24) | `0.6503` (`[0.5971, 0.7025]`) | `0.6404` (`[0.5917, 0.6901]`) | `+0.0098` (`[-0.0174, +0.0343]`) |
| `shared__hedged` | 1,152 (24) | **`0.8239`** (`[0.7565, 0.8910]`) | `0.7749` (`[0.7017, 0.8413]`) | **`+0.0490`** (`[+0.0004, +0.1019]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | `0.6313` (`[0.4813, 0.7628]`) | `0.6834` (`[0.5723, 0.7790]`) | `-0.0521` (`[-0.1208, +0.0091]`) |
| `shared__quantified` | 1,131 (24) | **`0.8331`** (`[0.7658, 0.8910]`) | `0.8028` (`[0.7185, 0.8763]`) | **`+0.0303`** (`[+0.0064, +0.0561]`) |
| `shared__evaluative` | 1,052 (24) | `0.7065` (`[0.6399, 0.7735]`) | `0.6940` (`[0.6435, 0.7474]`) | `+0.0125` (`[-0.0527, +0.0747]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | **`0.6639`** (`[0.5578, 0.7650]`) | `0.5509` (`[0.4028, 0.6869]`) | **`+0.1130`** (`[+0.0240, +0.2101]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1930` (`[-0.0073, 0.3737]`) | `0.1341` (`[0.0000, 0.2949]`) | `+0.0589` (`[-0.2096, +0.3254]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | `0.7601` (`[0.6887, 0.8143]`) | `0.7363` (`[0.6574, 0.7953]`) | `+0.0238` (`[-0.0076, +0.0628]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | `0.7273` (`[0.6252, 0.8205]`) | `0.6983` (`[0.5878, 0.7876]`) | `+0.0290` (`[-0.0509, +0.1300]`) |

### 7. `mv67_subset_vs_mv69` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`, `seed = 77100`)

| Arm / Head | Eval sents (docs) | MV-77 (3x +marks) kappa (95% CI) | MV-69 (1x base) kappa (95% CI) | Paired delta `MV-77 - MV-69` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6416`** (`[0.5806, 0.6966]`) | `0.5350` (`[0.4717, 0.5910]`) | **`+0.1066`** (`[+0.0502, +0.1553]`) |
| `only:role__role` | 826 (14) | **`0.6333`** (`[0.5593, 0.6948]`) | `0.5378` (`[0.4808, 0.5914]`) | **`+0.0955`** (`[+0.0387, +0.1487]`) |
| `shared__hedged` | 1,145 (14) | **`0.7979`** (`[0.7335, 0.8631]`) | `0.5678` (`[0.4866, 0.6422]`) | **`+0.2301`** (`[+0.1765, +0.2934]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | **`0.7028`** (`[0.5334, 0.8173]`) | `0.4196` (`[0.2848, 0.5641]`) | **`+0.2832`** (`[+0.1538, +0.3889]`) |
| `shared__quantified` | 1,146 (14) | **`0.9085`** (`[0.8721, 0.9422]`) | `0.7758` (`[0.6639, 0.8581]`) | **`+0.1327`** (`[+0.0530, +0.2480]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7694`** (`[0.6939, 0.8235]`) | `0.5552` (`[0.4778, 0.6302]`) | **`+0.2142`** (`[+0.1102, +0.2944]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | **`0.6389`** (`[0.5057, 0.7570]`) | `0.5047` (`[0.3608, 0.6192]`) | **`+0.1342`** (`[+0.0213, +0.2828]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `-0.0095` (`[-0.0143, -0.0021]`) | `0.0000` (`[0.0000, 0.0000]`) | **`-0.0095`** (`[-0.0143, -0.0022]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | **`0.7450`** (`[0.6634, 0.8134]`) | `0.6448` (`[0.5454, 0.7314]`) | **`+0.1002`** (`[+0.0317, +0.1747]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | **`0.6191`** (`[0.4557, 0.7650]`) | `0.4048` (`[0.2853, 0.5234]`) | **`+0.2143`** (`[+0.1050, +0.3296]`) |

### 8. `mv64_subset_vs_mv68` (`24` Docs / `1,220` Aligned Eval Sentences, `folds_identical = false`, `seed = 77200`)

Note: `26` retired v2 `refute_or_reject` rows excluded from the `role` intersection; all `9` shared marks evaluated on the full agreed intersection. MV-68 and MV-77 use different document-level fold partitions on the `10` MV-64-only documents, while both hold out every evaluated document cleanly.

| Arm / Head | Eval sents (docs) | MV-77 (3x +marks) kappa (95% CI) | MV-68 (1x base) kappa (95% CI) | Paired delta `MV-77 - MV-68` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | **`0.6476`** (`[0.5938, 0.6988]`) | `0.5338` (`[0.4890, 0.5767]`) | **`+0.1138`** (`[+0.0824, +0.1451]`) |
| `only:role__role` | 756 (24) | **`0.6503`** (`[0.5971, 0.7025]`) | `0.5018` (`[0.4402, 0.5612]`) | **`+0.1485`** (`[+0.1082, +0.1897]`) |
| `shared__hedged` | 1,152 (24) | **`0.8239`** (`[0.7565, 0.8910]`) | `0.4158` (`[0.2951, 0.5456]`) | **`+0.4081`** (`[+0.2967, +0.5172]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | **`0.6313`** (`[0.4813, 0.7628]`) | `0.4579` (`[0.3163, 0.5996]`) | **`+0.1734`** (`[+0.0351, +0.3272]`) |
| `shared__quantified` | 1,131 (24) | **`0.8331`** (`[0.7658, 0.8910]`) | `0.7218` (`[0.6080, 0.8187]`) | **`+0.1113`** (`[+0.0462, +0.1835]`) |
| `shared__evaluative` | 1,052 (24) | **`0.7065`** (`[0.6399, 0.7735]`) | `0.5696` (`[0.4947, 0.6436]`) | **`+0.1369`** (`[+0.0573, +0.2078]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | **`0.6639`** (`[0.5578, 0.7650]`) | `0.3543` (`[0.1688, 0.5305]`) | **`+0.3096`** (`[+0.1801, +0.4345]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1930` (`[-0.0073, 0.3737]`) | `0.0946` (`[0.0000, 0.2069]`) | `+0.0984` (`[-0.1399, +0.3378]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | **`0.7601`** (`[0.6887, 0.8143]`) | `0.5298` (`[0.4413, 0.6055]`) | **`+0.2303`** (`[+0.1696, +0.2930]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | **`0.7273`** (`[0.6252, 0.8205]`) | `0.4776` (`[0.3143, 0.5992]`) | **`+0.2497`** (`[+0.1650, +0.3765]`) |

### 9. `mv73_subset` Standalone (`13` Docs / `1,201` Eval Sentences, `seed = 77300`)

| Arm / Head | Eval sents (docs) | MV-77 (3x +marks) kappa (95% CI) |
| --- | ---: | ---: |
| `shared__role` | 826 (13) | **`0.6400`** (`[0.5709, 0.7063]`) |
| `only:role__role` | 826 (13) | **`0.6421`** (`[0.5580, 0.7025]`) |
| `shared__hedged` | 1,138 (13) | **`0.8013`** (`[0.6857, 0.8995]`) |
| `shared__boosted` | 1,197 (13) | `0.0000` (`[0.0000, 0.0000]`) |
| `shared__cites_source` | 1,112 (13) | **`0.7773`** (`[0.6221, 0.8688]`) |
| `shared__quantified` | 1,154 (13) | **`0.9207`** (`[0.8620, 0.9599]`) |
| `shared__evaluative` | 1,038 (13) | **`0.6727`** (`[0.6049, 0.7225]`) |
| `shared__comparative_or_contrastive` | 1,122 (13) | **`0.6789`** (`[0.5154, 0.8082]`) |
| `shared__scope_or_limitation` | 1,060 (13) | `0.2025` (`[0.0687, 0.3659]`) |
| `shared__causal_or_explanatory` | 1,076 (13) | **`0.7535`** (`[0.6715, 0.8198]`) |
| `shared__signposting_or_metadiscourse` | 1,157 (13) | **`0.6709`** (`[0.5567, 0.7866]`) |

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (`include_heading_and_para_marks = true`)

- **`export` (`--arm shared --fold 0`, lease `7bb050377e`):** exited `0` in `<1m`.
  - `bundle_sha256`: `ebc8a748d74e9eb67608e81341ea7e0fcf40e4bb4d4c64588564ec1ac612ab74`
  - `bundle.json['input']`: `include_heading_and_para_marks = true`, `max_tokens = 2048`.
  - `n_models`: `3` unique checkpoints (`77001, 77002, 77003`) routed uniformly across all `10` active heads (`0` fold-0 stalls).
- **`score` (`--device cuda`, lease `796a36d675`):** exited `0` (`34.1888 s` live scoring wall time across `160` sections / `4,724` sentences / `182` chunks / `3` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`; compared with MV-75's `49.5334 s` across the same `160` sections / `4,724` sentences / `182` chunks / `3` models on RTX 3090 — confirming zero serving slowdown from heading + paragraph marks).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of `3` selected seeds per head, lease `3b09b113eb`):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`669 / 669` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`669 / 669` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents (`sections_compat.jsonl`): **`827 / 827` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`827 / 827` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

Step 1 freeze artifacts (re-verified unchanged):
- `/work/embed-write/output/moves/mv77-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv77-r313/report_compat.json`: `51043c88a844cd13a74e3ed34a9747b18c5916cc21a5bf1feb02fe294cbd0751`
- `/work/embed-write/output/moves/mv77-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv77-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv77-r313/config.json`: `fec05a3f343468f008bd7d5246ca9b53518067d3fae7340be00f18888b265479`
- `/work/embed-write/output/moves/mv77-r313/plan.json`: `58ad6616352cff185a070a386b2e27b68301d1a5f981d5b231d521adad17199e`
- `/work/embed-write/output/moves/mv77-r313/freeze.json`: `8066fb9fb5eaafbbfb8eac817cbe2335835e71df392c76cb09f9a6a07efe9cbe`

Step 2 execution artifacts:
- `/work/embed-write/output/moves/mv77-r313/results.json`: `733bdb0f0d2de7775a11bfda06fe709e37561e184fedd5387440c4bd5bf71eb8` (`5,942` bytes)
- `/work/embed-write/output/moves/mv77-r313/predictions.json`: `1f73d3e531e4e4105e6bae96c719c0a35b466fad4f938fe5b111104060971925` (`31,079` bytes)
- `/work/embed-write/output/moves/mv77-r313/predictions.npz`: `7542ded2de29906445060a01af71cbee1f04a7b7db2734d7f1bacd234ad43c66` (`4,084,586` bytes)
- `/work/embed-write/output/moves/mv77-r313/subset_compare.json`: `70386f1abe75702410c815fb81d86c20e85ea044889594b6e1ed176c4186e9dd` (`73,798` bytes)
- `/work/embed-write/output/moves/mv77-r313/bundle-fold0/bundle.json`: `75b9a0bbe90c13e412dd1c5817877f6201f227f5f0bdd8c0d6290b60d3fadbec` (`3,319` bytes; `bundle_sha256`: `ebc8a748d74e9eb67608e81341ea7e0fcf40e4bb4d4c64588564ec1ac612ab74`)
- `/work/embed-write/output/moves/mv77-r313/serve-preds-fold0.jsonl`: `b985a1137708f2502b25b76754da4ba78a2e67ff48c69c556f10cc278b07d558` (`6,248,126` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are local-LLM agreed labels (`c0.qwen3.8-27b-hq` & `c2.gemma-26b`) pooled from D-023-audited MV-64, MV-67, and MV-73 rolled-up, with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Heading + paragraph marks did not replicate MV-53's gain on `3x` pooled D-112 multi-head:** Against MV-75 (`include_heading_and_para_marks = false`), `shared__role` was flat (`+0.0009 [-0.0158, +0.0152]`), `only:role__role` was flat (`+0.0046 [-0.0073, +0.0159]`), `0/11` head-arm cells had a strictly positive 95% CI, and `shared__comparative_or_contrastive` dropped significantly (`-0.0506 [-0.0849, -0.0095]`). Keeping `include_heading_and_para_marks = false` remains the stronger provisional default unless re-tested on operator-judged MV-46 data.
3. **Persistent ultra-rare mark sparsity (`boosted`, `scope_or_limitation`):** Even at `3,633` pooled sentences, `boosted` has only `35` agreed positives (`0.0000` kappa) and `scope_or_limitation` has `152` agreed positives (`0.1773` pooled kappa, `-0.0095` on the MV-67 subset where it has `11` agreed positives).
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, and `experiments/d112_pooled_3x_marks_rehearsal.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit before reconciliation.
