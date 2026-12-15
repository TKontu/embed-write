# MV-65 · Provisional multi-head `ModernBERT-base` rehearsal v2: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-034):** This is a strictly **LLM-built provisional rehearsal** on MV-61's D-023-audited `table.jsonl` (labels of two local language models, `c0.qwen3.8-27b-hq` and `c0.gemma-26b`, over `1,507` disjoint discovery sentences). It is **NOT** MV-46's final operator-edited scheme, carries zero expert or operator judgment, and **decides nothing for MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-65 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A375` (2026-12-15).
- **Module & tests:** `experiments/provisional_multihead_rehearsal_v2.py` (`freeze`, `build_config`, `verify_mv61_inputs`; caller: CLI, unwired in product code by design), `tests/test_provisional_multihead_rehearsal_v2.py` (`5` tests, `0` skips, lease `0747fdd28f`). Neither `experiments/move_tagger_multi.py` (MV-58) nor `experiments/move_tagger_serve.py` (MV-60) nor `experiments/provisional_multihead_rehearsal.py` (MV-62) nor any MV-61/MV-62 artifact was modified.
- **Preregistration record:** `experiments/preregistration/provisional_multihead_rehearsal_v2.json` (opaque slots, counts, and hashes only; zero candidate names, zero private corpus text, zero document IDs).
- **Private freeze folder:** `/work/embed-write/output/moves/mv65-r313/` (`config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed once under `gq` lease `4a17bf4020` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Controlled Comparison Against MV-62 (`PR #1451`, `fa01a22`)

MV-62 Step 2 (`docs/discovery/provisional-multihead-rehearsal-results-r313.md`, merged in `PR #1451` / `fa01a22`) completed `47` GPU fits (`25` `shared`, `22` `only:role`; `0` non-finite models; `train_floor.ok = true` with minimum final training agreement `0.9906` across all `47` models and all heads), yet finished with `results.json['complete'] = false` (`19` short arm/fold/head cells; `heads: null`; `move_tagger_serve export` refused) because MV-47's inherited stall rule (`epoch_share = 0.125` → epoch `3` of `24`) evaluated stall only `0.6` epochs after the `2.4`-epoch linear warmup (`warmup_share = 0.1`). Every single one of the `83/83` epoch-3 flagged head-seed instances converged cleanly by epoch `24` (`epoch-24 loss / CSL` in `[0.0524, 0.2146]`, `0/83` remained flat at `>= 0.90 × CSL`).

MV-65 tests the **single controlled stall-rule adjustment** diagnosed by MV-62 while holding all inputs, tokenization (`token_ids_sha256` and `targets_sha256` are byte-for-byte identical to MV-62), architecture, arms, optimizer schedule, and evaluation bars fixed:

| Setting | MV-62 (`PR #1451` / `fa01a22`) | MV-65 (this freeze) |
| --- | --- | --- |
| `stall[h].epoch_share` (all 5 active heads) | `0.125` | **`0.5`** |
| Stall judge epoch (`ceil(24 * epoch_share)`) | Epoch `3` (`0.6` ep post-warmup) | **Epoch `12`** (`9.6` ep post-warmup) |
| `stall[h].threshold` / `max_replacements` | `0.95` / `2` | `0.95` / `2` (unchanged) |
| Base / replacement / bootstrap seeds | `62001..62003` / `62004..62005` / `62100` | `65001..65003` / `65004..65005` / `65100` |
| `learning_rate`, `epochs`, `warmup_share` | `1e-4`, `24`, `0.1` | `1e-4`, `24`, `0.1` (unchanged) |
| `arms`, `max_tokens`, `top_up_in_train` | `['shared', 'only:role']`, `2048`, `false` | `['shared', 'only:role']`, `2048`, `false` (unchanged) |
| `include_heading_and_para_marks` | `false` | `false` (unchanged) |
| Inputs (`MV-61` `table.jsonl`, `sections.jsonl`, `report.json`) | Identical sha256s | Identical sha256s |

`experiments/move_tagger_multi.py` accepts `stall[h].epoch_share = 0.5` (`0 < x <= 1`, `check_config`) and computes `judge_ep = max(1, min(24, ceil(24 * 0.5))) = 12` (`is_stalled`) with zero code changes to `move_tagger_multi.py`.

## Frozen Population, Folds, and Class Counts (Opaque Slots Only)

- **Population:** `9` discovery documents (`0` MV-33 documents, `0` test-half documents), `81` sections, `90` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `1,507` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **MV-61 rehearsal gate status:** `move_tagger_multi.plan` accepts MV-61's D-023-audited `report.json` cleanly; all `4` provisional marks passed Gate 7 (`>= 50` agreed positives), so `skip_marks = []` and all `5` heads (`role`, `mark-1`, `mark-3`, `mark-4`, `mark-5`) are active. (MV-61 provisional Gate 3 below `0.60`: `role-7 = 0.5431`, `role-9 = 0.5352`, `role-11 = 0.5895`, `mark-3 = 0.5757`; Gate 7 below `50`: `role-7 = 16`, `role-9 = 36`.)
- **Document-held-out folds (`5`):**

| Fold | Documents | Eval sentences | `role` CSL | `mark-1` CSL | `mark-3` CSL | `mark-4` CSL | `mark-5` CSL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 358 | 1.059818 | 0.190791 | 0.410239 | 0.401487 | 0.438896 |
| 1 | 1 | 257 | 0.971820 | 0.211479 | 0.445508 | 0.373459 | 0.464085 |
| 2 | 3 | 247 | 1.030128 | 0.228318 | 0.376650 | 0.399543 | 0.404225 |
| 3 | 2 | 350 | 1.155968 | 0.244386 | 0.413294 | 0.362652 | 0.487337 |
| 4 | 1 | 295 | 1.054284 | 0.213479 | 0.441116 | 0.406381 | 0.457919 |

- **Role head (`6` classes: `role-3, 7, 9, 11, 13` + `other`; `1,158` agreed sentences, `1,507` soft training targets, `role_other_is_miss = false`):**

| Opaque role slot | Agreed (`main`) | Reader A (`main`) | Reader B (`main`) | Soft target mass | MV-61 Gate 7 (`>= 50`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `role-3` | 79 | 113 | 92 | 102.5 | pass |
| `role-7` | 16 | 25 | 33 | 29.0 | **fail (`< 50`)** |
| `role-9` | 36 | 82 | 48 | 65.0 | **fail (`< 50`)** |
| `role-11` | 74 | 113 | 125 | 119.0 | pass |
| `role-13` | 816 | 1,010 | 879 | 944.5 | pass |
| `other` | 137 | 164 | 330 | 247.0 | n/a |

- **Mark heads (`4` active heads, `skip_marks = []`):**

| Opaque mark slot | Agreed `yes` | Agreed `no` | Agreed total | Train targets | Soft `yes` mass | MV-61 Gate 7 (`>= 50`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `mark-1` | 83 | 1,364 | 1,447 | 1,506 | 112.5 | pass |
| `mark-3` | 142 | 1,200 | 1,342 | 1,507 | 224.5 | pass |
| `mark-4` | 198 | 1,233 | 1,431 | 1,507 | 236.0 | pass |
| `mark-5` | 201 | 1,165 | 1,366 | 1,499 | 267.5 | pass |

## Frozen Training & Evaluation Settings (Zero Hidden Defaults)

- **Encoder:** local `ModernBERT-base` (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 5 active heads, equal unit `loss_weights = 1.0`) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`65001`, `65002`, `65003`) + `2` replacement seeds (`65004`, `65005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms × `5` folds × `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation:** `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 65100`.

## Pinned Hashes (sha256)

- **Private `output/moves/mv65-r313/config.json`:** `a43b7ae05502c13e073b5d7b5022760f695e78f972ee446c084374c6d74aea89`
- **Private `output/moves/mv65-r313/plan.json`:** `09bcfc3d5e613e530b0d5eade41bd616734baf1e115e333214707dbdce0e8c57`
- **Private `output/moves/mv65-r313/freeze.json`:** `0bfa0c32dfb5b2935a76c322ae31529b25a6529a36ee9e0e569325b64b24bea4`
- **Plan `token_ids_sha256`:** `a1f85e7c57353426535d3526a5c410ec28f2898817a5ecdbdb2772bb2124c8c3`
- **Plan `targets_sha256`:** `00fb7cef9110c91ed8820fadcd2ed310d6269509570ba5066b5666783c4832d1`
- **Tracked `experiments/preregistration/provisional_multihead_rehearsal_v2.json`:** `9b597fb0f1c762e047a0166a7b8e6a4ca692328af3920167aa014f0ff8191136`
- **MV-61 `run/table.jsonl`:** `3a024aadb9d8e665c0103e135c15735c9ab30fd2573881f32c478047144a1290`
- **MV-61 `run/report.json`:** `17466e3387ee3f48e13cb529bcb99b6e0eb8bc7b9f8dd731f6aada3eb86325da`
- **MV-61 `sections.jsonl`:** `424e400c62e79ab4c9e7faf9b152aa8b596912ee5343d38a40703cd8e1b97f12`
- **MV-61 `freeze.json`:** `96ca04380c9396b56da038be47a9ffed71a021938f1e3837126311a4aaed17b9`
- **ModernBERT-base `config.json`:** `1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f`
- **ModernBERT-base `model.safetensors`:** `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9`
- **ModernBERT-base `special_tokens_map.json`:** `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
- **ModernBERT-base `tokenizer.json`:** `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
- **ModernBERT-base `tokenizer_config.json`:** `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Module `experiments/provisional_multihead_rehearsal_v2.py`:** `ae60c77d5739320c8a09d7d0e793ea30e1cc4634fdae8fce7d70e3a104419090`
- **Module `experiments/move_tagger_multi.py`:** `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
- **Module `experiments/move_tagger_serve.py`:** `02a0d6cdbe3960d80bcede8f54ad63aa6ca0b04c095d30a74b1487eefa371807`
- **Module `experiments/moves_inventory.py`:** `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Step 2 Commands (Only After Step 1 Passes Review and Merges to `main`)

Run `fit` on a leased RTX 3090 (`gpu.3090:1`, or split folds across `c0`/`c2` if both cards are free; `move_tagger_multi.fit` holds per-fold locks `fold-<k>/.lock`), then run `predict`, `read`, and `move_tagger_serve` `export` + `score` fold-0 parity verification:

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 120m -n "embed-write MV-65 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv65-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m -n "embed-write MV-65 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv65-r313

# 3. Read held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-65 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv65-r313

# 4. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-65 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv65-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv65-r313/bundle-fold0

# 5. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-65 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv65-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv61-r313/sections.jsonl \
  --out /work/embed-write/output/moves/mv65-r313/serve-preds-fold0.jsonl --device cuda
```
