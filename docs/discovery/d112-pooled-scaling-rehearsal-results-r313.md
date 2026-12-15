# MV-74 · D-112 pooled-data scaling (`MV-64` + `MV-67`) multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections) and **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections; labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `2,432` pooled `main` evaluation sentences across `24` non-MV-33 discovery documents, `7` corpus areas, `113` unique sections, and `135` tokenized units). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-74 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A422` (2026-12-15), following MV-74 Step 1 (`PR #1498`, merge `85aba8b1`, strong-model D-034 review on `gemini-4-neon-high` `ready` `issuecomment-7748791996`, `0` blocking, `0` material, `3` minor nits).
- **Controlled design (doubling per-fold training sentences at `$0.00` USD):** Hold MV-69's balanced-loss multi-head `ModernBERT-base` recipe constant (`10` active heads, `skip_marks = []`, `loss_weights`: `role = 1.0` and each of `9` marks `= 1/9`, total sum `2.0`, `arms = ['shared', 'only:role']`, `lr = 1e-4`, `24` epochs, `warmup_share = 0.1`, `sections_per_update = 1`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12`, `threshold = 0.95`, `max_replacements = 2`), pooling D-023-audited MV-67 (`1,212` sentences, `14/14` document folds preserved verbatim from `seed = 67004`) and MV-64 (`1,220` sentences, `10` MV-64-only documents assigned deterministically with `seed = 74000`, `2` per fold; `26` retired v2 `refute_or_reject` role rows masked while preserving all `9` shared marks verbatim; `0` sentence-key overlap, `0` document fold leakage, `0` MV-33 overlap, `0` test-half overlap) with fresh MV-74 seeds (`74001..74003` base, `74004..74005` replacement, `bootstrap_seed = 74100`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` under `422e9dd1cc` and `folds 3 4` under `900b6586e0`) exited `0`, fitting **`30` models** (`15` `shared`, `15` `only:role`; **`0` replacements** across all `5` folds and both arms; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`1.0000`** across all `30` models and all active heads).
  - Under the frozen `stall[h].epoch_share = 0.5` rule (`judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`), every arm/fold/head cell reached `3/3` non-stalled finite seeds on the first try (**`0` stalls** on `shared` across all `10` heads and **`0` stalls** on `only:role`).
  - **Pooled `24`-doc / `2,432`-sentence held-out kappas (`results.json`):**
    - **`role` clears the `0.60` point bar on both arms:** `shared = 0.6195` (`[0.5734, 0.6580]`, `meets_bar = true`) vs. `only:role = 0.6333` (`[0.5926, 0.6701]`, `meets_bar = true`), with interference **`D = -0.0138`** (`[-0.0312, +0.0032]`, `margin = 0.02`, **`costs_more_than_margin = false`**).
    - **`6/9` marks clear the `0.60` point bar, and `4/9` clear the 95% CI lower-bound bar (`ci_meets_bar = true`):** `quantified = 0.8236` (`[0.7600, 0.8795]`), `hedged = 0.7681` (`[0.7155, 0.8155]`), `causal_or_explanatory = 0.7171` (`[0.6606, 0.7648]`), `evaluative = 0.7002` (`[0.6581, 0.7375]`), `cites_source = 0.6725` (`[0.5502, 0.7815]`), and `signposting_or_metadiscourse = 0.6223` (`[0.5207, 0.7253]`). `comparative_or_contrastive` reached `0.5848` (`[0.4642, 0.6741]`), `scope_or_limitation` became non-zero (`0.1083`, `[0.0000, 0.2678]`, `50` agreed positives), and `boosted` remained `0.0000` (`30` agreed positives).
  - **Pre-registered paired document-level bootstrap subset comparisons (`subset_compare.json`):**
    - **`mv67_subset_vs_mv69` (`14` docs / `1,212` sents, `folds_identical = true`, `seed = 74100`):** Doubling per-fold training data lifted **every non-degenerate head (`9/9`) with strictly positive 95% paired bootstrap CIs**: `shared__role` **`+0.0786`** (`[+0.0289, +0.1208]`, `0.5350 -> 0.6136`), `only:role__role` **`+0.0861`** (`[+0.0542, +0.1225]`, `0.5378 -> 0.6238`), `shared__cites_source` **`+0.2440`**, `shared__hedged` **`+0.1936`**, `shared__evaluative` **`+0.1516`**, `shared__signposting_or_metadiscourse` **`+0.1318`**, `shared__comparative_or_contrastive` **`+0.1189`**, `shared__quantified` **`+0.0701`** (`0.7758 -> 0.8459`), and `shared__causal_or_explanatory` **`+0.0531`**.
    - **`mv64_subset_vs_mv68` (`24` docs / `1,220` sents, `26` `refute_or_reject` rows excluded from role intersection, `seed = 74200`):** Lifted **all `9/9` non-degenerate heads with strictly positive 95% paired bootstrap CIs** plus non-negative gain on `scope_or_limitation` (`+0.0395`): `shared__role` **`+0.0878`** (`[+0.0637, +0.1115]`, `0.5338 -> 0.6215`), `only:role__role` **`+0.1387`** (`[+0.1023, +0.1767]`, `0.5018 -> 0.6404`), `shared__hedged` **`+0.3591`**, `shared__cites_source` **`+0.2255`**, `shared__signposting_or_metadiscourse` **`+0.2208`**, `shared__causal_or_explanatory` **`+0.2065`**, `shared__comparative_or_contrastive` **`+0.1966`**, `shared__evaluative` **`+0.1244`**, and `shared__quantified` **`+0.0810`**.
  - **Fold-0 live serving parity (`move_tagger_serve`):** `export --arm shared --fold 0` exited `0` (`bundle_sha256: deb217674acb7263b138925f3fde84f469f45e903d4a558655fe77b372bb1348`, `3` unique checkpoints `74001, 74002, 74003` routed uniformly across all `10` heads), and `score --device cuda` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `481/481` fold-0 held-out eval sentences and `617/617` all fold-0 document sentences, `100%` label parity across all `10` heads)** in `27.3281 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged (`9/9` SHA-256 matches) after execution:

- `experiments/preregistration/d112_pooled_scaling_rehearsal.json`: `37f5b2dd7c0c620a30344f6ff209efdb3035b35225599b61677e7d6b7fe1f6d3`
- `experiments/d112_pooled_scaling_rehearsal.py`: `033a8c1e56844a36235d1af5de6988990bfe9aa3411538345e52729463205224`
- `/work/embed-write/output/moves/mv74-r313/sections_compat.jsonl`: `0c67a45097b365d3a40f81c76acd2fcd9891e4c1c3c41ab99b3b410b78390e3d`
- `/work/embed-write/output/moves/mv74-r313/report_compat.json`: `b2e730f67a3dd305d4dc35da7473641fb305d96fe4d6f99a4b0b2bfbc583c9ff`
- `/work/embed-write/output/moves/mv74-r313/table_compat.jsonl`: `711d6662a7e56c761156c984800ee7cfd1be4886242412b8277e87042937a298`
- `/work/embed-write/output/moves/mv74-r313/slice_map.json`: `ae87c46a710aeb8ab1e08b03f5e6dcdae3902706df591a70ba189a98ef0c7eed`
- `/work/embed-write/output/moves/mv74-r313/config.json`: `22762cb25dd869bcd104a1c4c5783b7a4cea49871eba9406ae50ec237a7918e1`
- `/work/embed-write/output/moves/mv74-r313/plan.json`: `9d2d75267b2a47f35dbd8473a9c789692de36727a0532fd1080e15d64bad112d`
- `/work/embed-write/output/moves/mv74-r313/freeze.json`: `a8c2462d1ccd5090170297cfc1bfbcab07d0c3d19fd345cdea7df770a11a3cdb`
- Prior fits/predictions in `/work/embed-write/output/moves/mv74-r313/` before Step 2: `0` (strictly the `7` Step 1 freeze files).
- PR #1498 (`85aba8b1`, strong-model D-034 review `ready` `issuecomment-7748791996`) confirmed merged on `main`.
- Zero modifications to `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/preregistration/d112_pooled_scaling_rehearsal.json`, tests, Step 1 freeze files, `docs/todo*.md`, or any `output/moves/` directory outside `mv74-r313/`.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Per `gq advice` (`4.1/6 GB` VRAM, `1.0/2` CPU threads), GPU fits used `-c gpu.3090:6GB -c cpu:2` rather than A2000 to preserve exact `bf16` RTX 3090 hardware parity with MV-68/69/70/72 while stocking both 3090 slots in parallel (D-102); both fit lease estimates were honestly revised mid-run via `gq revise`. Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `422e9dd1cc` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `1h58m43s` | 0 | `complete: true`, `18` models checked (`18` base + `0` replacements), peak `4.1 GB` VRAM |
| Parallel GPU fit (folds `3 4`) | `900b6586e0` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `1h29m12s` | 0 | `complete: true`, `12` models checked (`12` base + `0` replacements), peak `4.0 GB` VRAM |
| Held-out `predict` | `f820f8017c` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `2m15s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`55.039 s` GPU inference) |
| Held-out `read` | `776a203ef1` | `cpu:4` | 4 | `21s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| Paired subset `compare` | `970008abcb` | `cpu:4` | 4 | `28s` | 0 | `subset_compare.json` written (`mv67_subset_vs_mv69` & `mv64_subset_vs_mv68`) |
| `move_tagger_serve export` (`shared`, fold `0`) | `7794804709` | `cpu:2` | 2 | `28s` | 0 | `bundle_sha256` written, `n_models = 3` (`74001..74003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `72721de7cc` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `45s` | 0 | `113` sections, `3,839` sentences, `135` chunks, `27.3281 s` scoring |
| Fold-0 parity & summary verification | `8386f382b5` | `cpu:2` | 2 | `<5s` | 0 | `481/481` eval & `617/617` all fold-0 sentences, `max_abs_diff = 0.000e+00`, `0` label mismatches |

- **Combined GPU training time (`seconds` summed across `30` model logs):** `12,414.4 s` (`206.9 min`; `shared`: `6,827.5 s` / `113.8 min`, `only:role`: `5,586.9 s` / `93.1 min`).
- **Peak PyTorch VRAM across all `30` fits:** `3,302.48 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.1 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `74001, 74002, 74003`; replacement seeds: `74004, 74005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 1,701.6 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 1,196.9 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 994.3 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 1,695.5 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 1,239.2 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **6,827.5** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls) |
| `only:role` | 0 | 3 | 0 | 3 | 1,242.5 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 1,076.1 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 879.4 | None (`0`) |
| `only:role` | 3 | 3 | 0 | 3 | 1,239.8 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 1,149.1 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **5,586.9** | `5/5` folds reached `3/3` non-stalled finite seeds (`0` stalls) |
| **Combined** | **0–4** | **30** | **0** | **30** | **12,414.4** | `0` non-finite models; `0` short cells; `0` stalls |

- **`results.json['stalled']` counts by arm and head:** `0` across all `10` heads on `shared` and `0` on `only:role`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `30` models and all active heads was **`1.0000`**).

## Pooled Held-Out Kappas, 95% CIs, and Interference `D` (`24` Docs / `2,432` Eval Sentences)

Basis: `24` non-MV-33 discovery documents (`14` MV-67 + `10` MV-64-only; `7` corpus areas, `5` document-level folds), LLM-built agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 74100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

| Head | Eval sentences (docs) | MV-74 `shared` kappa (95% CI) | MV-74 `only:role` kappa (95% CI) | MV-74 `D = shared - only:role` (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | --- |
| `role` | 1,582 (24) | **`0.6195`** (`[0.5734, 0.6580]`) | **`0.6333`** (`[0.5926, 0.6701]`) | **`-0.0138`** (`[-0.0312, +0.0032]`) | **`true`** / `false` |
| `hedged` | 2,297 (24) | **`0.7681`** (`[0.7155, 0.8155]`) | n/a | n/a | **`true` / `true`** |
| `boosted` | 2,370 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `cites_source` | 2,254 (24) | **`0.6725`** (`[0.5502, 0.7815]`) | n/a | n/a | **`true`** / `false` |
| `quantified` | 2,277 (24) | **`0.8236`** (`[0.7600, 0.8795]`) | n/a | n/a | **`true` / `true`** |
| `evaluative` | 2,099 (24) | **`0.7002`** (`[0.6581, 0.7375]`) | n/a | n/a | **`true` / `true`** |
| `comparative_or_contrastive` | 2,298 (24) | `0.5848` (`[0.4642, 0.6741]`) | n/a | n/a | `false` / `false` |
| `scope_or_limitation` | 2,325 (24) | `0.1083` (`[0.0000, 0.2678]`) | n/a | n/a | `false` / `false` |
| `causal_or_explanatory` | 2,168 (24) | **`0.7171`** (`[0.6606, 0.7648]`) | n/a | n/a | **`true` / `true`** |
| `signposting_or_metadiscourse` | 2,315 (24) | **`0.6223`** (`[0.5207, 0.7253]`) | n/a | n/a | **`true`** / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`):**
  - **`D = -0.0138`** (`[-0.0312, +0.0032]`), `margin = 0.02`, **`costs_more_than_margin = false`**.
  - Leave-one-seed-slot-out sensitivity:
    - `D_without_1`: **`-0.0023`** (`[-0.0224, +0.0188]`)
    - `D_without_2`: **`-0.0226`** (`[-0.0387, -0.0059]`)
    - `D_without_3`: **`-0.0116`** (`[-0.0346, +0.0134]`)

## Pre-Registered Paired Subset Comparisons (`subset_compare.json`)

### 1. `mv67_subset_vs_mv69` (`14` Docs / `1,212` Aligned Eval Sentences, `folds_identical = true`)

Basis: Exact same `14` MV-67 non-MV-33 discovery documents and verbatim identical `5` document-level folds (`seed = 67004`), document-level paired bootstrap (`2,000` draws, `bootstrap_seed = 74100`), LLM-built agreed MV-67 targets (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`).

| Arm / Head | Eval sents (docs) | MV-74 pooled kappa (95% CI) | MV-69 baseline kappa (95% CI) | Paired delta `MV-74 - MV-69` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 826 (14) | **`0.6136`** (`[0.5431, 0.6708]`) | `0.5350` (`[0.4729, 0.5933]`) | **`+0.0786`** (`[+0.0289, +0.1208]`) |
| `only:role__role` | 826 (14) | **`0.6238`** (`[0.5592, 0.6762]`) | `0.5378` (`[0.4822, 0.5901]`) | **`+0.0861`** (`[+0.0542, +0.1225]`) |
| `shared__hedged` | 1,145 (14) | **`0.7614`** (`[0.6767, 0.8408]`) | `0.5678` (`[0.4908, 0.6441]`) | **`+0.1936`** (`[+0.1326, +0.2562]`) |
| `shared__boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 (14) | **`0.6636`** (`[0.4802, 0.8086]`) | `0.4196` (`[0.2909, 0.5539]`) | **`+0.2440`** (`[+0.1191, +0.3367]`) |
| `shared__quantified` | 1,146 (14) | **`0.8459`** (`[0.7743, 0.9049]`) | `0.7758` (`[0.6609, 0.8576]`) | **`+0.0701`** (`[+0.0214, +0.1545]`) |
| `shared__evaluative` | 1,047 (14) | **`0.7068`** (`[0.6173, 0.7634]`) | `0.5552` (`[0.4734, 0.6287]`) | **`+0.1516`** (`[+0.0582, +0.2213]`) |
| `shared__comparative_or_contrastive` | 1,150 (14) | **`0.6236`** (`[0.4581, 0.7569]`) | `0.5047` (`[0.3650, 0.6237]`) | **`+0.1189`** (`[+0.0523, +0.1691]`) |
| `shared__scope_or_limitation` | 1,170 (14) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__causal_or_explanatory` | 1,085 (14) | **`0.6979`** (`[0.6106, 0.7733]`) | `0.6448` (`[0.5480, 0.7320]`) | **`+0.0531`** (`[+0.0017, +0.1104]`) |
| `shared__signposting_or_metadiscourse` | 1,167 (14) | `0.5365` (`[0.3864, 0.6959]`) | `0.4048` (`[0.2945, 0.5349]`) | **`+0.1318`** (`[+0.0440, +0.2287]`) |

### 2. `mv64_subset_vs_mv68` (`24` Docs / `1,220` Aligned Eval Sentences, `26` `refute_or_reject` Excluded from Role Intersection)

Basis: `24` MV-64 non-MV-33 discovery documents (`7` corpus areas), document-level paired bootstrap (`2,000` draws, `bootstrap_seed = 74200`), LLM-built agreed MV-64 targets (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`; `26` retired v2 `refute_or_reject` rows excluded from the `role` intersection; all `9` shared marks evaluated on the full agreed intersection). Note that MV-68 and MV-74 use different document-level fold partitions on the `10` MV-64-only documents, while both hold out every evaluated document cleanly.

| Arm / Head | Eval sents (docs) | MV-74 pooled kappa (95% CI) | MV-68 baseline kappa (95% CI) | Paired delta `MV-74 - MV-68` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `shared__role` | 756 (24) | **`0.6215`** (`[0.5723, 0.6753]`) | `0.5338` (`[0.4901, 0.5808]`) | **`+0.0878`** (`[+0.0637, +0.1115]`) |
| `only:role__role` | 756 (24) | **`0.6404`** (`[0.5901, 0.6897]`) | `0.5018` (`[0.4368, 0.5633]`) | **`+0.1387`** (`[+0.1023, +0.1767]`) |
| `shared__hedged` | 1,152 (24) | **`0.7749`** (`[0.6976, 0.8418]`) | `0.4158` (`[0.2957, 0.5509]`) | **`+0.3591`** (`[+0.2455, +0.4709]`) |
| `shared__boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 (24) | **`0.6834`** (`[0.5729, 0.7785]`) | `0.4579` (`[0.3181, 0.5989]`) | **`+0.2255`** (`[+0.0809, +0.3652]`) |
| `shared__quantified` | 1,131 (24) | **`0.8028`** (`[0.7175, 0.8787]`) | `0.7218` (`[0.6047, 0.8255]`) | **`+0.0810`** (`[+0.0291, +0.1378]`) |
| `shared__evaluative` | 1,052 (24) | **`0.6940`** (`[0.6406, 0.7454]`) | `0.5696` (`[0.4903, 0.6414]`) | **`+0.1244`** (`[+0.0658, +0.1837]`) |
| `shared__comparative_or_contrastive` | 1,148 (24) | `0.5509` (`[0.3943, 0.6913]`) | `0.3543` (`[0.1670, 0.5321]`) | **`+0.1966`** (`[+0.0816, +0.3036]`) |
| `shared__scope_or_limitation` | 1,155 (24) | `0.1341` (`[0.0000, 0.3041]`) | `0.0946` (`[0.0000, 0.2137]`) | `+0.0395` (`[+0.0000, +0.1049]`) |
| `shared__causal_or_explanatory` | 1,083 (24) | **`0.7363`** (`[0.6590, 0.7969]`) | `0.5298` (`[0.4394, 0.6032]`) | **`+0.2065`** (`[+0.1435, +0.2673]`) |
| `shared__signposting_or_metadiscourse` | 1,148 (24) | **`0.6983`** (`[0.5885, 0.7907]`) | `0.4776` (`[0.3193, 0.5996]`) | **`+0.2208`** (`[+0.1444, +0.3315]`) |

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `7794804709`):** exited `0` in `28s`.
  - `bundle_sha256`: `deb217674acb7263b138925f3fde84f469f45e903d4a558655fe77b372bb1348`
  - `n_models`: `3` unique checkpoints (`74001, 74002, 74003`) routed uniformly across all `10` active heads (`0` fold-0 stalls).
- **`score` (`--device cuda`, lease `72721de7cc`):** exited `0` (`27.3281 s` live scoring wall time across `113` sections / `3,839` sentences / `135` chunks / `3` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of `3` selected seeds per head, lease `8386f382b5`):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`481 / 481` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`481 / 481` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents (`sections_compat.jsonl`): **`617 / 617` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`617 / 617` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

- `/work/embed-write/output/moves/mv74-r313/results.json`: `83f9df69ecad6bfab6cecbb4f5edf41bdae29edbcbf412de1a1df7ed4ce49b4a` (`5,937` bytes)
- `/work/embed-write/output/moves/mv74-r313/predictions.json`: `29b03c13697bb787219ae894938f5f9844d3a980d10692fabbcc6fc424ee1cf3` (`31,079` bytes)
- `/work/embed-write/output/moves/mv74-r313/predictions.npz`: `db49f7cac4775ec71ec9a617013a0e3025d475822afd7dd675a20a18a1b17e22` (`3,319,946` bytes)
- `/work/embed-write/output/moves/mv74-r313/subset_compare.json`: `fa4807627ade70cf11b691a5aa9a1e80dca36e0ce72be56116035959cfb06867` (`18,119` bytes)
- `/work/embed-write/output/moves/mv74-r313/bundle-fold0/bundle.json`: `2bd7760502d0c1459fc899af4effa91cd9b95f4b76e8e701b5a55db3027e890d` (`3,320` bytes; `bundle_sha256`: `deb217674acb7263b138925f3fde84f469f45e903d4a558655fe77b372bb1348`)
- `/work/embed-write/output/moves/mv74-r313/serve-preds-fold0.jsonl`: `72ac270e57029c04ccd84f43649b147a39d9c60edbd80bf2632adc02e28abd42` (`5,073,441` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are local-LLM agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`) pooled from D-023-audited MV-64 and MV-67, with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Same-document cross-section training on the `14` shared documents:** All `14` MV-67 documents are also in MV-64 (different sections, `0` sentence-key overlap). Because all `14/14` MV-67 documents kept their exact MV-67 fold assignment, zero document leakage occurred between train and eval folds; the `~2x` gain reflects genuine doubling of training documents/sections per fold (`~1,945` vs. `~970` training sentences per fold).
3. **Persistent ultra-rare mark sparsity (`boosted`, `scope_or_limitation`):** Even at `2,432` pooled sentences, `boosted` has only `30` agreed positives (`0.0000` kappa) and `scope_or_limitation` has `50` agreed positives (`0.1083` pooled kappa, `0.0000` on the MV-67 subset where it has `11` agreed positives). Addressing these two ultra-rare marks requires either larger positive counts or rare-class weighting/thresholding rather than standard `1/9` BCE alone.
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, and `experiments/d112_pooled_scaling_rehearsal.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit on `gemini-4-neon-high` before reconciliation.
