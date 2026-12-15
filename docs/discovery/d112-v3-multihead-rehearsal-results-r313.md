# MV-69 · D-112 v3 balanced-loss multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** on MV-67's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,212` non-MV-33 discovery sentences across `14` remaining disjoint documents and `5` corpus areas). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-69 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A404` (2026-12-15), following MV-69 Step 1 (`PR #1482`, merge `5d52ded`, strong-model D-034 review `ready-with-nits` `issuecomment-7740096335`).
- **Controlled delta vs. MV-68 (`PR #1471` / `PR #1477`, lane `R313/A394`):** Hold MV-68's balanced-loss multi-head `ModernBERT-base` recipe constant (`10` active heads, `skip_marks = []`, `loss_weights` `role = 1.0` and each of `9` marks `= 1/9`, total sum `2.0`, 50% role / 50% total mark weight, `arms = ['shared', 'only:role']`, `lr = 1e-4`, `24` epochs, `warmup_share = 0.1`, `stall.epoch_share = 0.5` -> `judge_ep = 12`, `threshold = 0.95`, `max_replacements = 2`), replacing MV-64's D-112 v2 labels (`1,220` sentences, `24` docs, `7` areas, `9` roles + `other`, overall role kappa `0.5547`) with MV-67's tightened D-112 v3 labels (`1,212` sentences, `14` remaining disjoint non-MV-33 discovery docs, `5` areas, `62` sections, `75` tokenized units, `5` document-level folds `seed = 67004`, `8` tightened roles + `other`, overall role kappa `0.6126`, `6/8` roles `>= 0.60`, `7/9` marks `>= 0.60`, `outside = 3.81%`) and fresh MV-69 seeds (`69001..69005`, `bootstrap_seed = 69100`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` and `folds 3 4`) exited `0`, fitting **`31` models** (`15` `shared` with **`0` replacements**, `16` `only:role` with `1` replacement; `30` base seeds + `1` replacement seed; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`0.9968`** across all `31` models and all active heads).
  - Under the frozen `stall[h].epoch_share = 0.5` rule (`judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`, `max_replacements = 2`), every arm/fold/head cell reached `3/3` non-stalled finite seeds, with **zero stalls on `shared` across all `5` folds and all `10` heads** and `1` stall on `only:role` (fold `2`, seed `69003`, `role` `0.976 -> 0.158`, replaced by seed `69004`).
  - `move_tagger_multi predict` and `read` exited `0` with **`complete: true`**, `short: []`, `nonfinite: []`, and held-out kappas + 95% CIs across all **10 active heads** (`role` + `9` D-112 v3 marks).
  - **Role held-out kappa & interference (`role`):** `shared = 0.5350` (`[0.4704, 0.5959]`, `+0.0065` vs. MV-68's `0.5285`) vs. `only:role = 0.5378` (`[0.4787, 0.5925]`, **`+0.0408`** vs. MV-68's `0.4970`), yielding near-zero interference **`D = -0.0028`** (`[-0.0393, +0.0311]`, `margin = 0.02`, **`costs_more_than_margin = false`**).
  - **Mark-head gains & rare-mark sparsity (`shared`):** **`2/9` marks** met the `0.60` point bar (vs. `1/9` in MV-68): `quantified` reached **`0.7758`** (`[0.6565, 0.8606]`, `+0.0540` vs. MV-68, meeting both the point bar and CI bar) and `causal_or_explanatory` reached **`0.6448`** (`[0.5476, 0.7292]`, **`+0.1150`** vs. MV-68, meeting the point bar). Large gains also appeared on `hedged` (`0.5678`, **`+0.1520`**) and `comparative_or_contrastive` (`0.5047`, **`+0.1504`**), while `evaluative` (`0.5552`, `-0.0144`), `cites_source` (`0.4196`, `-0.0383`), and `signposting_or_metadiscourse` (`0.4048`, `-0.0728`) were lower on the smaller `14`-doc / `5`-area MV-67 slice. Both ultra-sparse marks (`boosted`: `15` agreed positives; `scope_or_limitation`: `11` agreed positives, `0` in fold `0`) scored `0.0000`.
  - `move_tagger_serve export --arm shared --fold 0` exited `0` (`bundle_sha256: 0f4618ab880e006ed421162bc6194f35206a91b7f91a38897b9daacc08461a00`, `3` unique checkpoints `69001, 69002, 69003` routed uniformly across all `10` heads), and `move_tagger_serve score` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `215/215` fold-0 held-out eval sentences and `404/404` all fold-0 document sentences, `100%` label parity across all `10` heads)** in `18.1535 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged after execution:

- `experiments/preregistration/d112_v3_multihead_rehearsal.json` sha256: `e0caca3df633b62b1998d12b392ccda49a25806c03e2be60f022b4f3ab19287b`
- `/work/embed-write/output/moves/mv69-r313/report_compat.json` sha256: `4a9cf9772ce55e79d794516affbdf0bf08bcdd7852708cd72568280d2f4156a8`
- `/work/embed-write/output/moves/mv69-r313/table_compat.jsonl` sha256: `357e2f070f1237e38e95432c9754e7ab614a27c900f4f3b668fe963f8d05a1e6`
- `/work/embed-write/output/moves/mv69-r313/config.json` sha256: `c259a3e53dc07c1012b67d39851ccfba1e1db272a3fb3e103c8f423cc43a1b87`
- `/work/embed-write/output/moves/mv69-r313/plan.json` sha256: `6491cba1d5518b4ad2cffd0251f6839012a6310ac2299305bc6a61c579eb5ad5`
- `/work/embed-write/output/moves/mv69-r313/freeze.json` sha256: `d597d9a3f0ffa74fbef3c5af1829fda7a0dc1a5988f23da386a1090ae53a523d`
- Prior fits in `/work/embed-write/output/moves/mv69-r313/`: `0`.
- PR #1482 (`5d52ded`, D-034 strong-model review `ready-with-nits` `issuecomment-7740096335`) confirmed merged on `main`.
- Neither `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_v3_multihead_rehearsal.py`, any Step 1 freeze file, any MV-61..MV-68 file, nor `docs/todo*.md` was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1` on training/serving runs). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Active / total wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `15737f6467` | `gpu.3090:1` + `cpu:2` (GPU 0) | 2 | `39m00s` | 0 | `complete: true`, `19` models checked (`18` base + `1` replacement) |
| Parallel GPU fit (folds `3 4`) | `dd5559e498` | `gpu.3090:1` + `cpu:2` (GPU 1) | 2 | `25m56s` | 0 | `complete: true`, `12` models checked (`12` base + `0` replacements) |
| Held-out `predict` | `62700afe73` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `~1m` active (`27m04s` incl. queue) | 0 | `complete: true`, `short: []`, `nonfinite: []` (`37.215 s` inference) |
| Held-out `read` | `cbe69b5642` | `cpu:2` | 2 | `14s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `15f2e0d905` | `cpu:2` | 2 | `37s` | 0 | `bundle_sha256` written, `n_models = 3` (`69001..69003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `eae7079bda` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `~1m` active (`20m31s` incl. queue) | 0 | `62` sections, `2,369` sentences, `75` chunks, `18.1535 s` scoring, exact `0.000e+00` parity |

- **Combined GPU training time (`seconds` summed across `31` model logs):** `3,853.3 s` (`64.2 min`; `shared`: `1,885.2 s` / `31.4 min`, `only:role`: `1,968.1 s` / `32.8 min`).
- **Peak PyTorch VRAM across all `31` fits:** `3,297.64 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.0 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `69001, 69002, 69003`; replacement seeds: `69004, 69005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances (`ep12/CSL -> ep24/CSL`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 385.1 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 350.0 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 367.4 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 395.3 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 387.4 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **1,885.2** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls) |
| `only:role` | 0 | 3 | 0 | 3 | 382.4 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 343.1 | None (`0`) |
| `only:role` | 2 | 3 | 1 | 4 | 483.5 | `69003`: `role` (`0.976 -> 0.158`), replaced by `69004` |
| `only:role` | 3 | 3 | 0 | 3 | 383.7 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 375.6 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **1** | **16** | **1,968.1** | `5/5` folds reached `3/3` non-stalled finite seeds |
| **Combined** | **0–4** | **30** | **1** | **31** | **3,853.3** | `0` non-finite models; `0` short cells |

- **`results.json['stalled']` counts by arm and head:**
  - `shared`: `0` across all `10` heads (`role`, `hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`).
  - `only:role`: `role = 1` (fold `2`, seed `69003`).
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `31` models and all active heads was **`0.9968`**, observed on `only:role` fold `2` seed `69003` head `role`).

## Held-Out Kappas, 95% CIs, Interference `D`, and Comparison vs. MV-68 (All 10 Active Heads)

Basis: `14` remaining disjoint non-MV-33 discovery documents (`5` corpus areas, `5` document-level folds `seed = 67004`), LLM-built MV-67 agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 69100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

> **Slice-difference note (MV-67 vs. MV-64):** MV-69 evaluates on MV-67's `14`-document / `5`-area slice (`1,212` sentences; `8` tightened D-112 v3 roles + `other`), whereas MV-68 (`PR #1477`, `bootstrap_seed = 68100`) evaluated on MV-64's larger `24`-document / `7`-area slice (`1,220` sentences; `9` D-112 v2 roles + `other`). Because the two document slices are disjoint and differ in document count (`14` vs. `24`) and area coverage (`5` vs. `7`), direct deltas reflect both D-112 v3 scheme tightening and document-slice composition (including wider cluster-bootstrap CIs on `14` docs and acute rare-mark sparsity on `scope_or_limitation` and `boosted`).

| Head | Eval sentences (docs) | MV-69 `shared` kappa (95% CI) | MV-69 `only:role` kappa (95% CI) | MV-69 `D = shared - only:role` (95% CI) | MV-68 `shared` kappa | Delta (`MV-69 - MV-68` `shared`) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `role` | 826 (14) | **`0.5350`** (`[0.4704, 0.5959]`) | **`0.5378`** (`[0.4787, 0.5925]`) | **`-0.0028`** (`[-0.0393, +0.0311]`) | `0.5285` | `+0.0065` | `false` / `false` |
| `hedged` | 1,145 (14) | `0.5678` (`[0.4843, 0.6427]`) | n/a | n/a | `0.4158` | **`+0.1520`** | `false` / `false` |
| `boosted` | 1,179 (14) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `0.0000` | `0.0000` | `false` / `false` |
| `cites_source` | 1,124 (14) | `0.4196` (`[0.2845, 0.5599]`) | n/a | n/a | `0.4579` | `-0.0383` | `false` / `false` |
| `quantified` | 1,146 (14) | **`0.7758`** (`[0.6565, 0.8606]`) | n/a | n/a | `0.7218` | **`+0.0540`** | **`true` / `true`** |
| `evaluative` | 1,047 (14) | `0.5552` (`[0.4814, 0.6341]`) | n/a | n/a | `0.5696` | `-0.0144` | `false` / `false` |
| `comparative_or_contrastive` | 1,150 (14) | `0.5047` (`[0.3522, 0.6194]`) | n/a | n/a | `0.3543` | **`+0.1504`** | `false` / `false` |
| `scope_or_limitation` | 1,170 (14) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `0.0946` | `-0.0946` | `false` / `false` |
| `causal_or_explanatory` | 1,085 (14) | **`0.6448`** (`[0.5476, 0.7292]`) | n/a | n/a | `0.5298` | **`+0.1150`** | **`true` / `false`** |
| `signposting_or_metadiscourse` | 1,167 (14) | `0.4048` (`[0.2941, 0.5264]`) | n/a | n/a | `0.4776` | `-0.0728` | `false` / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`) vs. MV-68:**
  - MV-69 (D-112 v3, `14` docs / `5` areas, balanced weights): **`D = -0.0028`** (`[-0.0393, +0.0311]`), `margin = 0.02`, **`costs_more_than_margin = false`** (`shared = 0.5350`, `only:role = 0.5378`).
  - MV-68 (D-112 v2, `24` docs / `7` areas, balanced weights): `D = +0.0316` (`[-0.0020, +0.0689]`), `margin = 0.02`, `costs_more_than_margin = false` (`shared = 0.5285`, `only:role = 0.4970`). Both arms rose on v3 (`only:role` `+0.0408`, `shared` `+0.0065`), narrowing `D` to statistical parity (`-0.0028`, well inside `margin = 0.02`).
  - Leave-one-seed-slot-out sensitivity (`results.json['heads']['role']['interference']`):
    - `D_without_1`: **`-0.0157`** (`[-0.0537, +0.0192]`) (MV-68: `+0.0212`)
    - `D_without_2`: **`-0.0016`** (`[-0.0312, +0.0261]`) (MV-68: `+0.0451`)
    - `D_without_3`: **`-0.0353`** (`[-0.0630, -0.0081]`) (MV-68: `+0.0527`)

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `15f2e0d905`):** exited `0` in `37s`.
  - `bundle_sha256`: `0f4618ab880e006ed421162bc6194f35206a91b7f91a38897b9daacc08461a00`
  - `n_models`: `3` unique checkpoints (`69001, 69002, 69003`) routed uniformly across all `10` active heads (zero fold-0 stalls).
- **`score` (`--device cuda`, lease `eae7079bda`):** exited `0` (`18.1535 s` live scoring wall time across `62` sections / `2,369` sentences / `75` chunks / `3` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of 3 selected seeds per head):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`215 / 215` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`215 / 215` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents: **`404 / 404` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`404 / 404` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

- `/work/embed-write/output/moves/mv69-r313/results.json`: `3fd561e18303ec31c2ed4e3893baab517ba9b2d8238cbf32defc163d0a99a926` (`5,907` bytes)
- `/work/embed-write/output/moves/mv69-r313/predictions.json`: `3880efe2fcaccaa76c82000490b30e8d16972b70c25b636ee27f6db0fa16b596` (`31,079` bytes)
- `/work/embed-write/output/moves/mv69-r313/predictions.npz`: `d5b19ff211673cf9428d45585e06c86f07ca785e010f97277665f8a8e33ab2e0` (`2,049,866` bytes)
- `/work/embed-write/output/moves/mv69-r313/bundle-fold0/bundle.json`: `feaee931f3e39942f80e40641e1ff7486e98609c36975ea42d09877e106c983a` (`3,320` bytes; `bundle_sha256`: `0f4618ab880e006ed421162bc6194f35206a91b7f91a38897b9daacc08461a00`)
- `/work/embed-write/output/moves/mv69-r313/serve-preds-fold0.jsonl`: `5632ffaffccb253a97afec868f340a012c408cca8e0b343452a0e6b025c7ee72` (`3,128,546` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are MV-67 local-LLM agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Disjoint `14`-doc / `5`-area slice vs. MV-68's `24`-doc / `7`-area slice:** MV-67 used the `14` remaining non-MV-33 discovery documents across `5` areas (`1,212` sentences), whereas MV-68 used MV-64's `24` documents across `7` areas (`1,220` sentences). Both `role` arms improved (`only:role` `0.4970 -> 0.5378`, `shared` `0.5285 -> 0.5350`, `D = -0.0028` within `margin = 0.02`) and `shared` had `0` stalls across all `10` heads, while `quantified` (`0.7758`) and `causal_or_explanatory` (`0.6448`) cleared the `0.60` point bar.
3. **Acute rare-mark sparsity (`scope_or_limitation`, `boosted`):** `scope_or_limitation` had only `11` agreed positives across `1,170` sentences (`[0, 4, 1, 4, 2]` by fold; `0` in fold `0`, MV-67 inter-reader kappa `0.3981`), and `boosted` had `15` agreed positives across `1,179` sentences (`[1, 5, 6, 1, 2]` by fold, MV-67 inter-reader kappa `0.5803`). Both scored `0.0000` under `1/9` per-mark weight; this reflects extreme positive sparsity on the `14`-doc slice rather than pipeline failure.
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit on `gemini-4-neon-high` before reconciliation.
