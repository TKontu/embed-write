# MV-62 · Provisional multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-034, D-023):** This is a strictly **LLM-built provisional rehearsal** on MV-61's D-023-audited `table.jsonl` (labels of two local language models over `1,507` disjoint discovery sentences). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-43, MV-44, or MV-46**. All categories are rendered strictly by their opaque slots (`role-3, 7, 9, 11, 13`, `other`, `mark-1, 3, 4, 5`). Awaiting D-023 clean-room audit.

- **Row & lane:** MV-62 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A364` (2026-12-15).
- **Cloud spend:** `$0.00` USD (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded, PyTorch releases VRAM on process exit).
- **Headline outcome (`results.json['complete'] = false`):**
  - Both parallel dual-3090 GPU fit jobs (`c2` folds `0 1 2` and `c0` folds `3 4`) completed with exit `0`, fitting **`47` models** (`25` `shared`, `22` `only:role`; `0` non-finite models; `train_floor.ok = true`, minimum training agreement `0.9906` across all `47` models and all heads).
  - Under the frozen MV-47 stall rule (`epoch_share = 0.125` → epoch `3` of `24`, `threshold = 0.95` of per-fold `class_share_loss`, `max_replacements = 2`), **`19` arm/fold/head cells finished with `< 3/3` non-stalled finite seeds** even after exhausting both replacement seeds (`62004`, `62005`).
  - Consequently, `move_tagger_multi predict` and `read` exited `0` with **`complete: false`**, `predictions_sha256: null`, and `heads: null` (held-out kappas, 95% CIs, and interference `D = shared - only:role` were not computed).
  - `move_tagger_serve export --arm shared --fold 0` exited `1` with its designed safety refusal (`< 3/3` non-stalled finite seeds in fold `0` for `mark-1` and `mark-3`); therefore `bundle-fold0` was not created and `move_tagger_serve score` / 358-sentence fold-0 parity could not run.
  - **Key diagnostic observation (from stored training logs; zero post-hoc re-scoring):** Every single one of the `83` epoch-3 stalled head-seed instances (`epoch-3 loss / CSL` in `[0.9534, 1.2255]`) actually converged cleanly by epoch `24` (`epoch-24 loss / CSL` in `[0.0524, 0.2146]`, `0/83` remained flat at `>= 0.90 × CSL`, minimum training agreement `0.9906`). With `24` epochs and `warmup_share = 0.1` (`2.4` epochs of linear warmup) on MV-61's smaller `~72`-unit/fold training slice, checking stall at epoch `3` (`0.6` epochs post-warmup) produced widespread false-positive early-stall flags rather than true optimization collapse.

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit:

- `experiments/preregistration/provisional_multihead_rehearsal.json` sha256: `362b02d231b4d3fc9806ff4d2cc640e7618c698aa795275b062910b96c4cc414` (matches PR #1439 merged at `15a173abd78ed863457c14830f94c663fa4b878a`).
- `/work/embed-write/output/moves/mv62-r313/plan.json` sha256: `04e9423f2076436e78399471cebea07b2fe0d76cad3312781f36047e371c89e4`.
- `/work/embed-write/output/moves/mv62-r313/config.json` sha256: `412f0fdeae9b6525d28ae81672e350ac6775c8da31b66ae95c373a87dba22f35`.
- `/work/embed-write/output/moves/mv62-r313/freeze.json` sha256: `82f9e70f0516650b22988eb85c796f491081f3468098c2438096ab864c7eef63`.
- Prior fits present before Step 2: `0`.
- Training environment: `/work/embed-write-train/venv/bin/python` (PyTorch `2.15.0+cu132`, CUDA available, `5` devices) and intact local `ModernBERT-base` snapshot (`8949b909ec900327062f0ebf497f51aef5e6f0c8`).
- Neither `experiments/move_tagger_multi.py` (MV-58) nor `experiments/move_tagger_serve.py` (MV-60) nor any Step 1 freeze file was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N`:

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit `c2` (folds `0 1 2`) | `ad08e11bc6` | `gpu.3090#0 cpu:4` | 4 | `1h37m35s` | 0 | `complete: true`, `28` models checked |
| Parallel GPU fit `c0` (folds `3 4`) | `3474b7e5ab` | `gpu.3090#1 cpu:4` | 4 | `1h13m10s` | 0 | `complete: true`, `19` models checked (`gq revise` used) |
| Held-out `predict` | `9de20efbe8` | `gpu.3090:6GB cpu:4` | 4 | `3m49s` | 0 | `complete: false`, `19` short cells, `predictions_sha256: null` |
| Held-out `read` | `7dd0074251` | `cpu:4` | 4 | `<1m` | 0 | `complete: false`, `train_floor.ok: true`, `heads: null` |
| `move_tagger_serve export` (`shared`, fold `0`) | `4feedb9a40` | `cpu:4` | 4 | `25s` | 1 | Refused: fold `0` has `< 3/3` non-stalled finite seeds (`mark-1`, `mark-3`) |
| `move_tagger_serve score` (fold `0`) | *(not run)* | — | — | — | — | Blocked by `export` refusal (no `bundle-fold0`) |

- **Combined GPU training time (`seconds` summed across `47` model logs):** `10,151.0 s` (`169.2 min`; `shared`: `5,550.7 s` / `92.5 min`, `only:role`: `4,600.3 s` / `76.7 min`).
- **Peak PyTorch VRAM across all `47` fits:** `3,255.54 MB` (`bf16` autocast on 24 GB RTX 3090).

## Fit, Replacement, and Stall Counts per Arm and Fold

### Per-fold fit counts and training wall times

Base seeds: `62001, 62002, 62003`; replacement seeds: `62004, 62005` (`max_replacements = 2`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Non-stalled seeds (`ok / 3` required) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 2 | 5 | 770.0 | `role`: 3, `mark-1`: **2**, `mark-3`: **2**, `mark-4`: 3, `mark-5`: 3 |
| `shared` | 1 | 3 | 2 | 5 | 1,577.0 | `role`: **1**, `mark-1`: **1**, `mark-3`: **1**, `mark-4`: **1**, `mark-5`: **1** |
| `shared` | 2 | 3 | 2 | 5 | 753.0 | `role`: 3, `mark-1`: **2**, `mark-3`: 3, `mark-4`: 3, `mark-5`: 3 |
| `shared` | 3 | 3 | 2 | 5 | 653.8 | `role`: **2**, `mark-1`: **1**, `mark-3`: 3, `mark-4`: **1**, `mark-5`: 3 |
| `shared` | 4 | 3 | 2 | 5 | 1,796.9 | `role`: **2**, `mark-1`: **2**, `mark-3`: **2**, `mark-4`: **2**, `mark-5`: **2** |
| **`shared` total** | **0–4** | **15** | **10** | **25** | **5,550.7** | `0/5` folds have `3/3` on all heads |
| `only:role` | 0 | 3 | 2 | 5 | 1,130.1 | `role`: **2** |
| `only:role` | 1 | 3 | 0 | 3 | 881.2 | `role`: 3 (`62001, 62002, 62003`) |
| `only:role` | 2 | 3 | 2 | 5 | 699.8 | `role`: **2** |
| `only:role` | 3 | 3 | 1 | 4 | 537.9 | `role`: 3 (`62001, 62002, 62004`) |
| `only:role` | 4 | 3 | 2 | 5 | 1,351.4 | `role`: **2** |
| **`only:role` total** | **0–4** | **15** | **7** | **22** | **4,600.3** | `2/5` folds (`1, 3`) have `3/3` |
| **Combined** | **0–4** | **30** | **17** | **47** | **10,151.0** | `0` non-finite models |

### `results.json` stall totals by arm and opaque head

`move_tagger_multi read` scans seeds in order (`62001..62005`) per head until `3` non-stalled finite seeds are collected (so a stalled replacement seed triggered solely by another head in the same `shared` fold is not counted against a head that already reached `3/3`).

| Arm | Opaque head | `results.json['stalled']` count | Total stalled across all trained seeds | Short folds (`< 3/3` non-stalled) |
| --- | --- | ---: | ---: | --- |
| `shared` | `role` | 12 | 14 | folds `1` (1/3), `3` (2/3), `4` (2/3) |
| `shared` | `mark-1` | 17 | 17 | folds `0` (2/3), `1` (1/3), `2` (2/3), `3` (1/3), `4` (2/3) |
| `shared` | `mark-3` | 13 | 14 | folds `0` (2/3), `1` (1/3), `4` (2/3) |
| `shared` | `mark-4` | 13 | 15 | folds `1` (1/3), `3` (1/3), `4` (2/3) |
| `shared` | `mark-5` | 11 | 13 | folds `1` (1/3), `4` (2/3) |
| `only:role` | `role` | 10 | 10 | folds `0` (2/3), `2` (2/3), `4` (2/3) |

### Exact `results.json['short']` list (rendered in opaque slots, `19` entries)

- `shared` fold `0`: `mark-1` (`2/3`), `mark-3` (`2/3`)
- `shared` fold `1`: `role` (`1/3`), `mark-1` (`1/3`), `mark-3` (`1/3`), `mark-4` (`1/3`), `mark-5` (`1/3`)
- `shared` fold `2`: `mark-1` (`2/3`)
- `shared` fold `3`: `role` (`2/3`), `mark-1` (`1/3`), `mark-4` (`1/3`)
- `shared` fold `4`: `role` (`2/3`), `mark-1` (`2/3`), `mark-3` (`2/3`), `mark-4` (`2/3`), `mark-5` (`2/3`)
- `only:role` fold `0`: `role` (`2/3`)
- `only:role` fold `2`: `role` (`2/3`)
- `only:role` fold `4`: `role` (`2/3`)

## Held-Out Kappas, Interference `D`, and Train-Floor Checks

- **`results.json['complete']`:** `false`
- **`results.json['nonfinite']`:** `[]` (`0` non-finite models)
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `47` models and all active heads was `0.9906`).
- **Held-out kappas, 95% CIs, and interference `D = shared - only:role`:**

| Opaque head | `shared` kappa (95% CI) | `only:role` kappa (95% CI) | Interference `D = shared - only:role` (95% CI) | Status |
| --- | --- | --- | --- | --- |
| `role` | `null` | `null` | `null` | Not computed (`complete = false`) |
| `mark-1` | `null` | n/a | n/a | Not computed (`complete = false`) |
| `mark-3` | `null` | n/a | n/a | Not computed (`complete = false`) |
| `mark-4` | `null` | n/a | n/a | Not computed (`complete = false`) |
| `mark-5` | `null` | n/a | n/a | Not computed (`complete = false`) |

### Diagnostic: Early-Epoch Stall Rule vs. Final Convergence

Inspecting the stored epoch-3 and epoch-24 training losses across all `47` completed fits (without altering any frozen prediction or decision rule):

- Across all `47` models and all active heads, `83` head-seed instances triggered the epoch-3 stall check (`epoch-3 loss / CSL` in `[0.9534, 1.2255]`, threshold `0.95`).
- By epoch `24`, **`83/83` (`100%`) of those flagged instances had converged cleanly** (`epoch-24 loss / CSL` in `[0.0524, 0.2146]`; **`0/83` remained flat at `>= 0.90 × CSL`**; minimum final training agreement across all `47` models and all heads was `0.9906`).
- **Mechanism:** Under MV-62's frozen schedule (`24` epochs, `warmup_share = 0.1` → `2.4` epochs of linear warmup) on MV-61's `~72` training units/fold, `epoch_share = 0.125` evaluates the stall threshold at epoch `3` — only `0.6` epochs after warmup finishes. This suggests that for MV-46's eventual freeze, evaluating the stall rule later in the schedule (e.g. after warmup + several full-LR epochs, or verifying `epoch_share` against dataset update count) warrants explicit attention before freezing MV-46.

## `move_tagger_serve` Export and Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `4feedb9a40`):** exited `1` with `refused` because fold `0` `shared` had only `2/3` non-stalled finite seeds on `mark-1` (and `mark-3`). No `bundle-fold0` directory or `manifest.json` was written.
- **`score` & 358-sentence fold-0 live parity check:** Not run (blocked by `export` refusal and `predictions_sha256: null`).

## Private Artifact Hashes (sha256)

- `/work/embed-write/output/moves/mv62-r313/results.json`: `95f50bd33b25c7af081399b1022cac816358351fcd39636463a879096d3e1f68`
- `/work/embed-write/output/moves/mv62-r313/predictions.json`: `b56a6fb4d76b2bf534a88a787b06a3a1666d18143dfdabd63edc4d3f37fd8255`
- `/work/embed-write/output/moves/mv62-r313/predictions.jsonl`: not created (`complete: false`)
- `/work/embed-write/output/moves/mv62-r313/bundle-fold0/manifest.json`: not created (`export` refused)
- `/work/embed-write/output/moves/mv62-r313/serve-preds-fold0.jsonl`: not created (`export` refused)

## Residuals

1. **`results.json['complete'] = false`:** `19` arm/fold/head cells finished with `< 3/3` non-stalled finite seeds under the frozen epoch-3 stall rule, so held-out `predictions.jsonl`, held-out kappas, 95% CIs, and interference `D` were not computed (`heads: null`).
2. **Serving bundle export & 358-sentence fold-0 parity check unrun:** `move_tagger_serve export --arm shared --fold 0` cleanly refused due to `< 3/3` non-stalled finite seeds in fold `0`, so `score` and fold-0 live parity could not be exercised on this run.
3. **D-023 clean-room audit pending:** Planner runs independent clean-room audit during PR review before reconciling `docs/todo.md` / `docs/todo-09-corpus.md`.
4. **D-110 provisional scope:** LLM-built rehearsal only; decides nothing for MV-43, MV-44, or MV-46.
