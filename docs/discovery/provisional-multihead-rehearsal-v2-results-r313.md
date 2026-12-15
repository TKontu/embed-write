# MV-65 · Provisional multi-head `ModernBERT-base` rehearsal v2: step 2 execution results

> **Disclaimer (D-110, D-034, D-023):** This is a strictly **LLM-built provisional rehearsal** on MV-61's D-023-audited `table.jsonl` (labels of two local language models over `1,507` disjoint discovery sentences across `9` documents). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-43, MV-44, or MV-46**. All categories are rendered strictly by their opaque slots (`role-3, 7, 9, 11, 13`, `other`, `mark-1, 3, 4, 5`). Awaiting D-023 clean-room audit.

- **Row & lane:** MV-65 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A377` (2026-12-15), following MV-65 Step 1 (`PR #1455` / `6dc7034`) and MV-62 (`PR #1451` / `fa01a22`).
- **Cloud spend:** `$0.00` USD (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded, PyTorch releases VRAM on process exit).
- **Headline outcome (`results.json['complete'] = true`):**
  - Moving only the frozen stall check from MV-62's `epoch_share = 0.125` (epoch `3` of `24`) to MV-65's `epoch_share = 0.50` (epoch `12` of `24`) completely eliminated the false-positive stall cascade: both parallel dual-3090 GPU fit jobs completed with exit `0` in **`30` base fits** (`15` `shared`, `15` `only:role`), **`0` replacement fits**, **`0` stalled head-seed instances**, **`0` non-finite models**, and `train_floor.ok = true` (minimum final training agreement `0.9810` across all `30` models and all active heads).
  - `move_tagger_multi predict` and `read` exited `0` with **`complete: true`**, `short: []`, `nonfinite: []`, and full held-out kappas, 95% document-bootstrap CIs (`2,000` draws), and `role` interference `D = shared - only:role` (`+0.0067 [-0.2324, +0.1999]`, `costs_more_than_margin = false`).
  - On this small 9-document LLM-built rehearsal slice, `mark-4` met the `0.60` rehearsal bar (`0.8235 [0.7825, 0.8601]`, `ci_meets_bar = true`), while `role` (`0.4554`), `mark-1` (`0.5263`), `mark-3` (`0.4792`), and `mark-5` (`0.5632`) fell below `0.60`.
  - `move_tagger_serve export --arm shared --fold 0` exited `0`, writing `bundle-fold0` (`bundle_sha256: d18220147cd409334884d6d6f9a4330d2ff3d138080467762354b8c67a1af959`, `3` models: seeds `65001..65003`).
  - `move_tagger_serve score` scored all `12` unique fold-0 sections (`569` sentences total, including all `358` fold-0 held-out eval sentences) in `10.23 s` on an RTX 3090 (`bf16` autocast) with **`100%` (`569/569` all, `358/358` eval) predicted-label parity** against `predictions.npz` across all `5` heads and maximum absolute probability difference **`0.000e+00`** on `role` and **`<= 6.676e-08`** across all `4` marks.

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit:

- `experiments/preregistration/provisional_multihead_rehearsal_v2.json` sha256: `9b597fb0f1c762e047a0166a7b8e6a4ca692328af3920167aa014f0ff8191136` (matches PR #1455 merged at `6dc7034`).
- `/work/embed-write/output/moves/mv65-r313/config.json` sha256: `a43b7ae05502c13e073b5d7b5022760f695e78f972ee446c084374c6d74aea89`.
- `/work/embed-write/output/moves/mv65-r313/plan.json` sha256: `09bcfc3d5e613e530b0d5eade41bd616734baf1e115e333214707dbdce0e8c57`.
- `/work/embed-write/output/moves/mv65-r313/freeze.json` sha256: `0bfa0c32dfb5b2935a76c322ae31529b25a6529a36ee9e0e569325b64b24bea4`.
- Prior fits present before Step 2: `0`.
- Training environment: `/work/embed-write-train/venv/bin/python` (PyTorch CUDA) and intact local `ModernBERT-base` snapshot (`8949b909ec900327062f0ebf497f51aef5e6f0c8`).
- Neither `experiments/move_tagger_multi.py` (MV-58), `experiments/move_tagger_serve.py` (MV-60), `experiments/provisional_multihead_rehearsal_v2.py`, nor any Step 1 freeze file was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N`:

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `dbfa2ea42d` | `gpu.3090:1 cpu:4` (`CUDA_VISIBLE_DEVICES=0`) | 4 | `45m02s` | 0 | `complete: true`, `18` models checked (`0` replacements) |
| Parallel GPU fit (folds `3 4`) | `ff6bb4f8d3` | `gpu.3090:1 cpu:4` (`CUDA_VISIBLE_DEVICES=1`) | 4 | `29m15s` | 0 | `complete: true`, `12` models checked (`0` replacements) |
| Held-out `predict` | `9e2d3c9f05` | `gpu.3090:6GB cpu:4` (`CUDA_VISIBLE_DEVICES=0`) | 4 | `44s` (`28.97s` compute) | 0 | `complete: true`, `short: []`, `nonfinite: []`, `predictions.npz` written |
| Held-out `read` | `4d063b16f5` | `cpu:4` | 4 | `<5s` | 0 | `complete: true`, `train_floor.ok: true`, all `5` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `1a196ae581` | `cpu:4` | 4 | `31s` | 0 | Exported `bundle-fold0` (`3` models, `bundle_sha256: d1822014...`) |
| `move_tagger_serve score` (fold `0`) | `ca075f4c6f` | `gpu.3090:6GB cpu:4` (`CUDA_VISIBLE_DEVICES=1`) | 4 | `10.23s` compute (`26m20s` incl. queue) | 0 | Scored `12` sections / `569` sentences (`358` eval); `100%` label parity |

- **Combined GPU training time (`seconds` summed across `30` model logs):** `4,402.8 s` (`73.4 min`; `shared`: `2,238.5 s` / `37.3 min`, `only:role`: `2,164.3 s` / `36.1 min`) — a `56.6%` reduction vs. MV-62's `10,151.0 s` (`169.2 min`) across `47` models.
- **Peak PyTorch VRAM across all `30` fits:** `3,254.67 MB` (`bf16` autocast on 24 GB RTX 3090).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `65001, 65002, 65003`; replacement seeds: `65004, 65005` (`max_replacements = 2`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Non-stalled seeds (`ok / 3` required) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 465.2 | `role`: 3, `mark-1`: 3, `mark-3`: 3, `mark-4`: 3, `mark-5`: 3 |
| `shared` | 1 | 3 | 0 | 3 | 470.5 | `role`: 3, `mark-1`: 3, `mark-3`: 3, `mark-4`: 3, `mark-5`: 3 |
| `shared` | 2 | 3 | 0 | 3 | 421.9 | `role`: 3, `mark-1`: 3, `mark-3`: 3, `mark-4`: 3, `mark-5`: 3 |
| `shared` | 3 | 3 | 0 | 3 | 403.7 | `role`: 3, `mark-1`: 3, `mark-3`: 3, `mark-4`: 3, `mark-5`: 3 |
| `shared` | 4 | 3 | 0 | 3 | 477.2 | `role`: 3, `mark-1`: 3, `mark-3`: 3, `mark-4`: 3, `mark-5`: 3 |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **2,238.5** | `5/5` folds have `3/3` on all heads |
| `only:role` | 0 | 3 | 0 | 3 | 446.9 | `role`: 3 (`65001, 65002, 65003`) |
| `only:role` | 1 | 3 | 0 | 3 | 472.5 | `role`: 3 (`65001, 65002, 65003`) |
| `only:role` | 2 | 3 | 0 | 3 | 397.5 | `role`: 3 (`65001, 65002, 65003`) |
| `only:role` | 3 | 3 | 0 | 3 | 380.8 | `role`: 3 (`65001, 65002, 65003`) |
| `only:role` | 4 | 3 | 0 | 3 | 466.5 | `role`: 3 (`65001, 65002, 65003`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **2,164.3** | `5/5` folds have `3/3` |
| **Combined** | **0–4** | **30** | **0** | **30** | **4,402.8** | `0` non-finite models, `0` stalled, `0` short cells |

- **`results.json['stalled']`:** `0` for every arm and every opaque head (`shared`: `role=0`, `mark-1=0`, `mark-3=0`, `mark-4=0`, `mark-5=0`; `only:role`: `role=0`).
- **`results.json['short']`:** `[]` (`0` entries).

## Held-Out Kappas, Interference `D`, and Train-Floor Checks

- **`results.json['complete']`:** `true`
- **`results.json['nonfinite']`:** `[]` (`0` non-finite models)
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `30` models and all active heads was `0.9810`).
- **Held-out kappas, 95% document-bootstrap CIs (`2,000` draws across `9` documents), and interference `D = shared - only:role` (bar = `0.60`, margin = `0.02`):**

| Opaque head | Agreed sentences (`n`) | `shared` kappa (95% CI) | `only:role` kappa (95% CI) | Interference `D = shared - only:role` (95% CI) | Meets bar (`>= 0.60`) / CI meets bar |
| --- | ---: | --- | --- | --- | --- |
| `role` | 1,158 | `0.4554` (`[0.3301, 0.5254]`) | `0.4487` (`[0.3087, 0.6029]`) | `+0.0067` (`[-0.2324, +0.1999]`) | `false` / `false` (`costs_more_than_margin = false`) |
| `mark-1` | 1,447 | `0.5263` (`[0.3036, 0.6596]`) | n/a | n/a | `false` / `false` |
| `mark-3` | 1,342 | `0.4792` (`[0.3541, 0.6478]`) | n/a | n/a | `false` / `false` |
| `mark-4` | 1,431 | `0.8235` (`[0.7825, 0.8601]`) | n/a | n/a | **`true` / `true`** |
| `mark-5` | 1,366 | `0.5632` (`[0.3879, 0.6790]`) | n/a | n/a | `false` / `false` |

- **Leave-one-seed-out `role` interference diagnostics (`results.json['heads']['role']['interference']`):**
  - `D_without_1`: `-0.0177` (`[-0.1986, +0.1560]`)
  - `D_without_2`: `-0.0607` (`[-0.3310, +0.1570]`)
  - `D_without_3`: `+0.0965` (`[-0.1597, +0.2671]`)
  - `margin = 0.02`, `costs_more_than_margin = false` (point estimate `D = +0.0067` is slightly positive, though the 9-document bootstrap CI is wide at `[-0.2324, +0.1999]`).

## Direct Comparison vs. MV-62 (`epoch_share = 0.125` vs. `0.50`)

MV-65 held every training, data, model, and evaluation setting identical to MV-62 (`PR #1451` / `fa01a22`) except `stall.epoch_share` (`0.125` → `0.50`, moving the stall judge epoch from epoch `3` to epoch `12` of `24`) and fresh base/replacement seed numbers (`65001..65005` vs. `62001..62005`):

| Metric | MV-62 (`epoch_share = 0.125`, judge ep `3`) | MV-65 (`epoch_share = 0.50`, judge ep `12`) |
| --- | --- | --- |
| Total models trained (`base + replacement`) | `47` (`30 + 17`) | **`30` (`30 + 0`)** |
| Combined GPU fit time | `10,151.0 s` (`169.2 min`) | **`4,402.8 s` (`73.4 min`)** |
| Stalled head-seed instances (under frozen rule) | `83` across `47` models | **`0` across `30` models** |
| Short arm/fold/head cells (`< 3/3` seeds) | `19` | **`0`** |
| `results.json['complete']` | `false` (`heads: null`) | **`true` (all `5` heads scored)** |
| `train_floor.ok` / min final train agreement | `true` / `0.9906` | **`true` / `0.9810`** |
| `move_tagger_serve export` (`shared`, fold `0`) | Refused (exit `1`) | **Succeeded (exit `0`, `bundle-fold0`)** |
| `move_tagger_serve score` fold-0 parity | Not run | **Verified (`569/569` all, `358/358` eval)** |

- **Trajectory confirmation on MV-65's own `90` head-seed instances (`15 × 5 + 15 × 1`):**
  - At **epoch 3**, `65/90` head-seed instances had `loss / CSL >= 0.95` (range `[0.4325, 1.2144]`), confirming that MV-62's epoch-3 failure was systematic under `warmup_share = 0.1` (`2.4` warmup epochs) rather than seed luck.
  - At **epoch 12**, **`0/90`** remained at `>= 0.95 × CSL` (`epoch-12 loss / CSL` range `[0.0789, 0.8472]`).
  - At **epoch 24**, **`90/90`** converged cleanly (`epoch-24 loss / CSL` range `[0.0529, 0.2581]`).

## `move_tagger_serve` Export and Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `1a196ae581`, `31 s`):** exited `0`, creating `/work/embed-write/output/moves/mv65-r313/bundle-fold0/` with `3` ensemble models (seeds `65001, 65002, 65003` for all `5` active heads) and `bundle_sha256: d18220147cd409334884d6d6f9a4330d2ff3d138080467762354b8c67a1af959`.
- **`score` (fold-0 held-out sections, lease `ca075f4c6f`, `10.23 s` compute on RTX 3090 `bf16` autocast):** exited `0`, scoring `12` unique fold-0 sections (`15` tokenized chunks, `569` sentences total, including all `358` fold-0 `eval_mask` sentences) into `serve-preds-fold0.jsonl`.
- **Live scoring parity vs. `predictions.npz` (`shared` arm, fold `0`, 3-seed mean probabilities):**

| Opaque head | All fold-0 sentences (`569`) label match | All fold-0 max abs prob diff | Fold-0 eval sentences (`358`) label match | Fold-0 eval max abs prob diff |
| --- | ---: | ---: | ---: | ---: |
| `role` | `569 / 569` (`100%`) | `0.000e+00` | `358 / 358` (`100%`) | `0.000e+00` |
| `mark-1` | `569 / 569` (`100%`) | `5.805e-08` | `358 / 358` (`100%`) | `5.805e-08` |
| `mark-3` | `569 / 569` (`100%`) | `5.308e-08` | `358 / 358` (`100%`) | `5.308e-08` |
| `mark-4` | `569 / 569` (`100%`) | `6.676e-08` | `358 / 358` (`100%`) | `6.183e-08` |
| `mark-5` | `569 / 569` (`100%`) | `5.843e-08` | `358 / 358` (`100%`) | `5.843e-08` |

Every sentence matched on predicted label across all `5` heads (`569/569` all, `358/358` eval), with exact `0.000e+00` difference on `role` and `<= 6.676e-08` (float32 / JSON rounding level) across all `4` marks.

## Private Artifact Hashes (sha256)

- `/work/embed-write/output/moves/mv65-r313/results.json`: `7f3ca7bf7ed403211714c627c75ab36abcdf0a5aeba2143007d69338671f0284`
- `/work/embed-write/output/moves/mv65-r313/predictions.json`: `dbb8d48069df9d2659106c8ac86dd33a33c387d37a212a9af36ba29da8147141`
- `/work/embed-write/output/moves/mv65-r313/predictions.npz`: `36e5dc4632202f1f1332adbde18097b0d51ed4f281469130f696092e6730d82f`
- `/work/embed-write/output/moves/mv65-r313/bundle-fold0/bundle.json`: `87a80378a3743857c8e37d3fe240c9109cc46162195ea360adc4c4bb3c5062f5` (`bundle_sha256`: `d18220147cd409334884d6d6f9a4330d2ff3d138080467762354b8c67a1af959`)
- `/work/embed-write/output/moves/mv65-r313/serve-preds-fold0.jsonl`: `f3ede10cf2a8eb2a3ff1ff0b6831e7d58dc1038bdbd07962cca5d72a763a41b2`

## Residuals

1. **D-023 clean-room audit pending:** Planner runs independent clean-room audit during PR review before reconciling `docs/todo.md` / `docs/todo-09-corpus.md`.
2. **D-110 provisional scope:** Strictly LLM-built rehearsal (`$0.00` cloud spend, `0` expert/operator judgment); decides nothing for MV-43, MV-44, or MV-46.
3. **Small 9-document rehearsal sample:** On MV-61's 9-document LLM-built slice, `4/5` opaque heads (`role`, `mark-1`, `mark-3`, `mark-5`) scored below `0.60` (`[0.4554, 0.5632]`) while `mark-4` scored `0.8235 [0.7825, 0.8601]`, and the `role` interference CI `[-0.2324, +0.1999]` is wide because document-level bootstrap has only `9` clusters.
4. **Unwired in product code by design:** Both `move_tagger_multi.py` and `move_tagger_serve.py` remain unwired from product code until MV-46 trains real weights and G-01/G-04 pass.
