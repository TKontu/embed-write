# MV-62 · Provisional multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-034):** This is a strictly **LLM-built provisional rehearsal** on MV-61's D-023-audited `table.jsonl` (labels of two local language models, `c0.qwen3.8-27b-hq` and `c0.gemma-26b`, over `1,507` disjoint discovery sentences). It is **NOT** MV-46's final operator-edited scheme, carries zero expert or operator judgment, and **decides nothing for MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-62 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A360` (2026-12-15).
- **Module & tests:** `experiments/provisional_multihead_rehearsal.py` (`freeze`, `build_config`, `verify_mv61_inputs`; caller: CLI, unwired in product code by design), `tests/test_provisional_multihead_rehearsal.py` (4 tests, 0 skips, lease `12ef9a9661`). Neither `experiments/move_tagger_multi.py` (MV-58) nor `experiments/move_tagger_serve.py` (MV-60) nor any MV-61 artifact was modified.
- **Preregistration record:** `experiments/preregistration/provisional_multihead_rehearsal.json` (opaque slots, counts, and hashes only; zero candidate names, zero private corpus text, zero document IDs).
- **Private freeze folder:** `/work/embed-write/output/moves/mv62-r313/` (`config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** run once at clean green commit `fdcc79af4464d0398c7eb42a108b93b9f6f15bd2`, lease `811e015293` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00`, log `/tmp/a360/freeze.log`.

## Premise & MV-58 Compatibility Check

- **`experiments/move_tagger_multi.py plan` acceptance of MV-61 `report.json`:** Verified. `move_tagger_multi.check_report` inspects `roles` and `marks` and accepts MV-61's D-023-audited `report.json` cleanly without modifying `move_tagger_multi.py` or tampering with `report.json`, even though MV-61's provisional rehearsal failed Gate 3 (`kappa >= 0.60`: missed `role-7 = 0.5431`, `role-9 = 0.5352`, `role-11 = 0.5895`, `mark-3 = 0.5757`) and Gate 7 (`>= 50` agreed positives: missed `role-7 = 16`, `role-9 = 36`).
- **Marks & `skip_marks`:** All `4` provisional marks passed MV-61 Gate 7 with `>= 50` agreed positives (`mark-1 = 83`, `mark-3 = 142`, `mark-4 = 198`, `mark-5 = 201`), so `skip_marks = []` and all `5` heads (`role`, `mark-1`, `mark-3`, `mark-4`, `mark-5`) are active in this rehearsal.
- **Learning rate & MV-58 contract:** `experiments/move_tagger_multi.py` takes a fixed `learning_rate` rather than an internal grid search. From MV-47's audited wider grid (`{1e-4, 2e-4, 3e-4}`), `1e-4` won all `5/5` folds (`1e-4 > 2e-4 > 3e-4` in every fold); therefore MV-62 freezes `learning_rate = 1e-4` with `0` separate search fits and `24` epochs with MV-47's stalled-start rule (`epoch_share = 0.125` → epoch 3 of 24, `threshold = 0.95` of per-fold `class_share_loss`, `max_replacements = 2`).

## Frozen Population, Folds, and Class Counts (Opaque Slots Only)

- **Population:** `9` discovery documents (`0` MV-33 documents, `0` test-half documents), `81` sections, `90` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `1,507` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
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
- **Seeds & stall rule:** `3` base seeds (`62001`, `62002`, `62003`) + `2` replacement seeds (`62004`, `62005`); per-head stall rule `{epoch_share: 0.125, threshold: 0.95, max_replacements: 2}`.
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms × `5` folds × `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation:** `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 62100`.

## Pinned Hashes (sha256)

- **Private `output/moves/mv62-r313/plan.json`:** `04e9423f2076436e78399471cebea07b2fe0d76cad3312781f36047e371c89e4`
- **Private `output/moves/mv62-r313/config.json`:** `412f0fdeae9b6525d28ae81672e350ac6775c8da31b66ae95c373a87dba22f35`
- **Private `output/moves/mv62-r313/freeze.json`:** `82f9e70f0516650b22988eb85c796f491081f3468098c2438096ab864c7eef63`
- **Plan `token_ids_sha256`:** `a1f85e7c57353426535d3526a5c410ec28f2898817a5ecdbdb2772bb2124c8c3`
- **Plan `targets_sha256`:** `00fb7cef9110c91ed8820fadcd2ed310d6269509570ba5066b5666783c4832d1`
- **Tracked `experiments/preregistration/provisional_multihead_rehearsal.json`:** `362b02d231b4d3fc9806ff4d2cc640e7618c698aa795275b062910b96c4cc414`
- **MV-61 `run/table.jsonl`:** `3a024aadb9d8e665c0103e135c15735c9ab30fd2573881f32c478047144a1290`
- **MV-61 `run/report.json`:** `17466e3387ee3f48e13cb529bcb99b6e0eb8bc7b9f8dd731f6aada3eb86325da`
- **MV-61 `sections.jsonl`:** `424e400c62e79ab4c9e7faf9b152aa8b596912ee5343d38a40703cd8e1b97f12`
- **MV-61 `freeze.json`:** `96ca04380c9396b56da038be47a9ffed71a021938f1e3837126311a4aaed17b9`
- **Module `experiments/provisional_multihead_rehearsal.py`:** `28a44de39c64260063a29dcc8fbad24e05c6f9f1affa116d7dbec34bc3951eb8`
- **Module `experiments/move_tagger_multi.py`:** `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
- **Module `experiments/move_tagger_serve.py`:** `02a0d6cdbe3960d80bcede8f54ad63aa6ca0b04c095d30a74b1487eefa371807`

## Step 2 Commands (Only After Step 1 Passes Review and Merges to `origin/main`)

Run folds `0 1 2` on `c2` (`gpu.3090#0`) and folds `3 4` on `c0` (`gpu.3090#1`) in parallel (`move_tagger_multi.fit` holds per-fold locks `fold-<k>/.lock`), then run `predict`, `read`, and `move_tagger_serve` `export` + `score` parity verification:

```sh
# 1a. Parallel GPU fits on c2 (gpu.3090#0): folds 0 1 2 (18 base fits; up to 30 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090#0 -c cpu:4 -e 90m -n "embed-write MV-62 fit c2 folds 0 1 2" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv62-r313 --folds 0 1 2

# 1b. Parallel GPU fits on c0 (gpu.3090#1): folds 3 4 (12 base fits; up to 20 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090#1 -c cpu:4 -e 70m -n "embed-write MV-62 fit c0 folds 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv62-r313 --folds 3 4

# 2. Held-out predictions across all 5 folds (after both fit jobs finish)
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m -n "embed-write MV-62 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv62-r313

# 3. Read held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-62 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv62-r313

# 4. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-62 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv62-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv62-r313/bundle-fold0

# 5. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-62 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv62-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv61-r313/sections.jsonl \
  --out /work/embed-write/output/moves/mv62-r313/serve-preds-fold0.jsonl --device cuda
```
