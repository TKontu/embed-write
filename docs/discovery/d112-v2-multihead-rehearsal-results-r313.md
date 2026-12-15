# MV-66 · D-112 v2 multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** on MV-64's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,220` non-MV-33 discovery sentences across `24` documents and `7` corpus areas). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-66 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A381` (2026-12-15), following MV-66 Step 1 (`PR #1459`, `634c63c9`, reconciled at `8474e83d`) and MV-65 Step 2 (`R313/A377`, confirming `stall.epoch_share = 0.5` -> `results.json['complete'] == true`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` and `folds 3 4`) exited `0`, fitting **`35` models** (`18` `shared`, `17` `only:role`; `30` base seeds + `5` replacement seeds; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement `0.7520` across all `35` models and all active heads).
  - Under the frozen `stall[h].epoch_share = 0.5` rule (`judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`, `max_replacements = 2`), every arm/fold/head cell reached `3/3` non-stalled finite seeds.
  - `move_tagger_multi predict` and `read` exited `0` with **`complete: true`**, `short: []`, `nonfinite: []`, and held-out kappas + 95% CIs across all **10 active heads** (`role` + `9` D-112 v2 marks, `skip_marks = []`).
  - `role` held-out kappa: `shared` = **`0.4553`** (`[0.4063, 0.5042]`) vs. `only:role` = **`0.5050`** (`[0.4533, 0.5580]`), interference **`D = -0.0498`** (`[-0.0882, -0.0108]`, `margin = 0.02`, `costs_more_than_margin = false` because the 95% CI upper bound `-0.0108 > -0.02`).
  - Mark heads (`shared`): `1/9` marks met the `0.60` bar and CI bar (`quantified` = **`0.7711`** `[0.6753, 0.8628]`); three marks landed in `0.55–0.57` (`signposting_or_metadiscourse` `0.5696`, `evaluative` `0.5609`, `hedged` `0.5532`); `causal_or_explanatory` `0.5131`; `cites_source` `0.4554`; low-support marks scored lower (`comparative_or_contrastive` `0.2664`, `scope_or_limitation` `0.0873`, and `boosted` `0.0000` on `15` agreed positives).
  - `move_tagger_serve export --arm shared --fold 0` exited `0` (`bundle_sha256: d65435fb9d5d4d79feb7548def696658034fcfc7e4ba1438c37af6dadde18f93`, `5` unique checkpoints routed across fold `0`'s `10` heads), and `move_tagger_serve score` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `257/257` fold-0 held-out eval sentences and `329/329` all fold-0 document sentences, `100%` label match across all `10` heads)** in `44.985 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit:

- `experiments/preregistration/d112_v2_multihead_rehearsal.json` sha256: `7707d18b3a5a30d67a62f075e87dce329e90b062a145402b5a059a446d1a345b`
- `/work/embed-write/output/moves/mv66-r313/report_compat.json` sha256: `de381a1fcfc1707ec7979ffec58cf1e3c3a8389869362ae58f32b5c54c65219c`
- `/work/embed-write/output/moves/mv66-r313/table_compat.jsonl` sha256: `6744f6e3366fb2cfa1a4079a64b13dd13939ac7061ed18ba588efe437412d9c2`
- `/work/embed-write/output/moves/mv66-r313/config.json` sha256: `0e1ce7ed2209944869c941f65bd05fea4e5531cbb2edd6f07ecba9aa68b5ad4a`
- `/work/embed-write/output/moves/mv66-r313/plan.json` sha256: `1e0af17a5dca893d3618490ec175656768917c9642a72b5e7c10e2995036e635`
- `/work/embed-write/output/moves/mv66-r313/freeze.json` sha256: `e1a217a76f9b0b63710bc5527ae91574e8ea889c5fb7850514307c6262f773f6`
- Prior fits in `/work/embed-write/output/moves/mv66-r313/`: `0`.
- MV-65 Step 2 precondition: `/work/embed-write/output/moves/mv65-r313/results.json['complete'] == true`.
- Neither `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_v2_multihead_rehearsal.py`, any Step 1 freeze file, any MV-61..MV-65 file, nor `docs/todo*.md` was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1` on training/serving runs). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `a2e5040eac` | `gpu.3090:1` + `cpu:4` (GPU 0) | 4 | `1h3m16s` | 0 | `complete: true`, `22` models checked (`18` base + `4` replacements) |
| Parallel GPU fit (folds `3 4`) | `ecab66c1b5` | `gpu.3090:1` + `cpu:4` (GPU 1) | 4 | `26m43s` | 0 | `complete: true`, `13` models checked (`12` base + `1` replacement) |
| Held-out `predict` | `7b6c03a0dd` | `gpu.3090:6GB` + `cpu:4` (GPU 0) | 4 | `3m34s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`47.827 s` inference) |
| Held-out `read` | `ab9ca8151c` | `cpu:4` | 4 | `14s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `c71481dca3` | `cpu:4` | 4 | `53s` | 0 | `bundle_sha256` written, `n_models = 5` across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `d3b3f475bd` | `gpu.3090:6GB` + `cpu:4` (GPU 0) | 4 | `1m15s` | 0 | `61` sections, `2,260` sentences, `77` chunks, `44.985 s` scoring, exact `0.000e+00` parity |

- **Combined GPU training time (`seconds` summed across `35` model logs):** `5,342.0 s` (`89.0 min`; `shared`: `2,621.4 s` / `43.7 min`, `only:role`: `2,720.6 s` / `45.3 min`).
- **Peak PyTorch VRAM across all `35` fits:** `3,254.70 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.0 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `66001, 66002, 66003`; replacement seeds: `66004, 66005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances (`ep12/CSL -> ep24/CSL`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 2 | 5 | 662.0 | `66002`: `9/10` heads (`role`, `hedged`, `boosted`, `cites_source`, `quantified`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`, ratios `1.010–1.088 -> 0.215–0.491`); `66003`: `hedged` (`0.990 -> 0.301`), `scope_or_limitation` (`1.012 -> 0.417`) |
| `shared` | 1 | 3 | 0 | 3 | 450.5 | None (`0`) |
| `shared` | 2 | 3 | 1 | 4 | 755.7 | `66002`: `9/10` heads (`hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`, ratios `0.954–1.000 -> 0.153–0.400`) |
| `shared` | 3 | 3 | 0 | 3 | 374.2 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 379.0 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **3** | **18** | **2,621.4** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads |
| `only:role` | 0 | 3 | 1 | 4 | 531.0 | `66001`: `role` (`1.025 -> 0.241`) |
| `only:role` | 1 | 3 | 0 | 3 | 852.3 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 505.5 | None (`0`) |
| `only:role` | 3 | 3 | 1 | 4 | 483.5 | `66001`: `role` (`1.096 -> 0.554`) |
| `only:role` | 4 | 3 | 0 | 3 | 348.1 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **2** | **17** | **2,720.6** | `5/5` folds reached `3/3` non-stalled finite seeds |
| **Combined** | **0–4** | **30** | **5** | **35** | **5,342.0** | `0` non-finite models; `0` short cells |

- **`results.json['stalled']` counts by arm and head:**
  - `shared`: `role = 1`, `hedged = 3`, `boosted = 2`, `cites_source = 2`, `quantified = 2`, `evaluative = 1`, `comparative_or_contrastive = 2`, `scope_or_limitation = 3`, `causal_or_explanatory = 2`, `signposting_or_metadiscourse = 2`.
  - `only:role`: `role = 2`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `35` models and all active heads was `0.7520`, observed on `only:role` fold `3` seed `66001` which was itself replaced due to epoch-12 stall).

## Held-Out Kappas, 95% CIs, and Interference `D` (All 10 Active Heads)

Basis: `24` non-MV-33 discovery documents (`7` corpus areas, `5` document-level folds `seed = 64004`), LLM-built MV-64 agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 66100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

| Head | Eval sentences (docs) | `shared` kappa (95% CI) | `only:role` kappa (95% CI) | Interference `D = shared - only:role` (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | --- |
| `role` | 762 (24) | `0.4553` (`[0.4063, 0.5042]`) | `0.5050` (`[0.4533, 0.5580]`) | `-0.0498` (`[-0.0882, -0.0108]`) | `false` / `false` |
| `hedged` | 1,152 (24) | `0.5532` (`[0.4265, 0.6666]`) | n/a | n/a | `false` / `false` |
| `boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `cites_source` | 1,130 (24) | `0.4554` (`[0.3182, 0.5833]`) | n/a | n/a | `false` / `false` |
| `quantified` | 1,131 (24) | **`0.7711`** (`[0.6753, 0.8628]`) | n/a | n/a | **`true` / `true`** |
| `evaluative` | 1,052 (24) | `0.5609` (`[0.4488, 0.6702]`) | n/a | n/a | `false` / `false` |
| `comparative_or_contrastive` | 1,148 (24) | `0.2664` (`[0.0880, 0.4668]`) | n/a | n/a | `false` / `false` |
| `scope_or_limitation` | 1,155 (24) | `0.0873` (`[-0.0050, 0.1984]`) | n/a | n/a | `false` / `false` |
| `causal_or_explanatory` | 1,083 (24) | `0.5131` (`[0.4198, 0.5871]`) | n/a | n/a | `false` / `false` |
| `signposting_or_metadiscourse` | 1,148 (24) | `0.5696` (`[0.4011, 0.6875]`) | n/a | n/a | `false` / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`):**
  - `D = -0.0498` (`[-0.0882, -0.0108]`), `margin = 0.02`, **`costs_more_than_margin = false`** (the 95% CI upper bound `-0.0108` does not fall below `-0.02`, although the entire 95% CI is negative).
  - Leave-one-seed-slot-out sensitivity:
    - `D_without_1`: `-0.1383` (`[-0.1898, -0.0879]`)
    - `D_without_2`: `+0.0059` (`[-0.0385, +0.0570]`)
    - `D_without_3`: `-0.0390` (`[-0.0888, +0.0138]`)

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `c71481dca3`):** exited `0` in `53s`.
  - `bundle_sha256`: `d65435fb9d5d4d79feb7548def696658034fcfc7e4ba1438c37af6dadde18f93`
  - `n_models`: `5` unique checkpoints (`66001..66005`) routed per head:
    - `evaluative`: `[66001, 66002, 66003]`
    - `hedged`, `scope_or_limitation`: `[66001, 66004, 66005]`
    - `role`, `boosted`, `cites_source`, `quantified`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`: `[66001, 66003, 66004]`
- **`score` (`--device cuda`, lease `d3b3f475bd`):** exited `0` in `1m15s` (`44.985 s` live scoring wall time across `61` sections / `2,260` sentences / `77` chunks / `5` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of 3 selected seeds per head):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`257 / 257` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`257 / 257` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents: **`329 / 329` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`329 / 329` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

- `/work/embed-write/output/moves/mv66-r313/results.json`: `16ebe2554b7710d560cb5faa5b6cc7a366687391f8b095d30d30843bb543a60b` (`5,958` bytes)
- `/work/embed-write/output/moves/mv66-r313/predictions.json`: `3eddb769d4a3b9efc3bef59f03dc35812395fb8d86adc9b28cc5f5c5cff7dc34` (`31,079` bytes)
- `/work/embed-write/output/moves/mv66-r313/predictions.npz`: `c5dd8d450b88b9fbf5486fd3f2ccc3a1e7ebc6923fbeac9e650a30f2512b4f8a` (`2,064,170` bytes)
- `/work/embed-write/output/moves/mv66-r313/bundle-fold0/bundle.json`: `d789470f359550672f346a320046a754779f56259a62e875475bfb100490bdbe` (`3,694` bytes; `bundle_sha256`: `d65435fb9d5d4d79feb7548def696658034fcfc7e4ba1438c37af6dadde18f93`)
- `/work/embed-write/output/moves/mv66-r313/serve-preds-fold0.jsonl`: `f96d0e159776da1db2dcbd449bb6816d65576a30e37d8140488778ad82019840` (`3,067,346` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are MV-64 local-LLM agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Low-support mark heads (`boosted`, `scope_or_limitation`):** `boosted` (`15` agreed positives across `1,191` sentences) collapsed to all-negative predictions (`kappa = 0.0000`), and `scope_or_limitation` (`39` agreed positives) scored `0.0873`. Both reflect sparse positive counts and lower MV-64 inter-reader agreement (`0.5079` and `0.5207`) rather than pipeline failure.
3. **10-head shared interference signal on `role`:** Although `costs_more_than_margin = false` under the frozen `0.02` margin test (`CI_hi = -0.0108`), the point estimate `D = -0.0498` (`[-0.0882, -0.0108]`) is negative across the full 95% CI, and `D_without_1 = -0.1383` shows seed-slot sensitivity across the `10`-head unit-weighted loss. Worth watching when MV-46 eventually freezes on real operator-edited labels.
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit on `gemini-4-neon-high` before reconciliation.
