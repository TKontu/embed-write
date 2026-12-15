# MV-75 · D-112 `3x` pooled-data scaling (`MV-64` + `MV-67` + `MV-73` rolled-up) multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-75 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A425` (2026-12-15).
- **Module & tests:** `experiments/d112_pooled_3x_rehearsal.py` (`verify_inputs`, `_collect_mv33_docs`, `build_pooled_3x_compat`, `build_config`, `freeze`, `compare_subsets`, `BALANCED_LOSS_WEIGHTS`, `SUBSET_BOOTSTRAP_SEEDS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_3x_rehearsal.py` (`7` tests, `0` skips; tests-first red commit `654390e5bf388f427dde03c550581c8c086604ce` under `gq` lease `75e70774c8`, green commit `51a120c33bb60786f1e74f2a724a8c5e501f3a8c` under `gq` lease `ba086ca767`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/d112_v3_multihead_rehearsal.py`, `experiments/d112_v2_balanced_loss_rehearsal.py`, and `experiments/d112_v2_multihead_rehearsal.py`, and delegates tokenization/plan to unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_3x_rehearsal.json` (aggregate counts, fold/head/source comparisons, balanced weights, pre-registered Step 2 comparison rules with explicit subset bootstrap seeds `75100`/`75200`/`75300`, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles or headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv75-r313/` (`sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed under `gq` lease `59810b56fc` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation: Completing the Clean `1x -> 2x -> 3x` Data-Scaling Curve at `$0.00` USD

Directly extends audited **MV-69** (`1x`: `1,212` sentences), **MV-74** (`2x`: `2,432` sentences), and **MV-73** (`PR #1499`, `table_rolled_up.jsonl`, `13` docs / `66` sections / `1,201` sentences) to complete the clean **`1x (MV-69: 1,212 sents) -> 2x (MV-74: 2,432 sents) -> 3x (MV-75: 3,633 sents)`** multi-head `ModernBERT-base` data-scaling curve at **`$0.00` USD cloud spend** and **`0` LLM requests**:

- **`0` pairwise sentence-key overlap** `(doc, section, sentence)` across all three pairs (`64∩67 = 0`, `64∩73 = 0`, `67∩73 = 0`) across all `3,633` sentences (`1,212` MV-67 + `1,220` MV-64 + `1,201` MV-73).
- **Exact canonical section match** (`paragraphs`, `heading`, `area`) on every shared `(doc, section)` entry (`10/10` `64∩67`, `10/10` `64∩73`, `13/13` `67∩73`) -> **`160` unique sections**, **`182` tokenized units**, **`3,633` main eval sentences** (`~2,906` training sentences per fold vs. `~1,945` in MV-74 and `~970` in MV-69).
- **Shape-aware MV-33 overlap guard (closes MV-74 Step 1 minor nit #1):** `_collect_mv33_docs` directly parses `mv33-r313/freeze.json` (`sections[i]['key'][0]`) and fails closed if zero docs are found or any doc overlaps — verified **`7` MV-33 docs checked, `0` overlap** (`0` test-half overlap from MV-64, MV-67, and MV-73 provenance).
- **Clean role handling:** `0` `None` roles in MV-73 rolled-up; on the **`26`** MV-64 rows where either reader answered retired v2 role `refute_or_reject`, the role cell is deterministically masked (`{"A": None, "B": None, "soft": None}`) while preserving all `9` shared marks verbatim with **zero invented label mapping**.
- **Zero document leakage & verbatim `24/24` MV-74 folds:** all `24/24` documents keep their exact MV-74 fold assignment (`14/14` MV-67 docs with `seed = 67004` — automatically covering all `13/13` MV-73 docs — plus `10/10` MV-64-only docs with `seed = 74000`, cross-checked verbatim against both `mv69-r313/table_compat.jsonl` and `mv74-r313/table_compat.jsonl`), guaranteeing exact paired fold alignment across `1x -> 2x -> 3x`.
- **Rare-mark lift:** `scope_or_limitation` agreed `yes` climbs from `11` (`1x` MV-69) -> `50` (`2x` MV-74) -> **`152`** (`3x` MV-75, `[22, 30, 40, 32, 28]` across folds `0..4`); `boosted` climbs from `15` -> `30` -> **`35`** (`[3, 9, 13, 4, 6]`).

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-75 Step 2 is submitted by the planner **only after**:

1. **MV-75 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen Population, Folds, and Per-Head Source Comparison

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `0` MV-33 docs across `7` checked, `0` test-half docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `160` unique sections, `182` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `3,633` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `2,408` agreed sentences, `3,600` soft training targets, `26` MV-64 `refute_or_reject` rows masked, `loss_weight = 1.0`) + `9` binary mark heads (each `loss_weight = 1/9`, total sum `2.0`).

### Document-Held-Out Folds (`5`, Verbatim MV-74 `24/24` Folds: MV-67 `seed = 67004` + MV-64-only `seed = 74000`)

| Fold | Docs (`MV-67` / `MV-73` / `MV-64-only`) | Sections | Eval sents (`MV-67 + MV-64 + MV-73`) | Areas (`count`) | Area names | `role` CSL |
| ---: | --- | ---: | --- | ---: | --- | ---: |
| 0 | 5 (`3 / 2 / 2`) | 25 | 669 (`215 + 266 + 188`) | 4 | `computing`, `engineering`, `physics`, `top10` | 1.910014 |
| 1 | 5 (`3 / 3 / 2`) | 35 | 957 (`296 + 323 + 338`) | 5 | `biology`, `computing`, `engineering`, `physics`, `social-science` | 1.902519 |
| 2 | 5 (`3 / 3 / 2`) | 33 | 831 (`282 + 246 + 303`) | 3 | `essays`, `social-science`, `top10` | 1.892659 |
| 3 | 4 (`2 / 2 / 2`) | 32 | 606 (`218 + 207 + 181`) | 3 | `computing`, `engineering`, `top10` | 1.870831 |
| 4 | 5 (`3 / 3 / 2`) | 35 | 570 (`201 + 178 + 191`) | 4 | `biology`, `engineering`, `physics`, `top10` | 1.839819 |

### Role Class Counts (`9` Classes = `8` D-112 v3 Named Roles + `other`; `26` MV-64 `refute_or_reject` Masked)

| Role class | Agreed pooled | Agreed MV-67 | Agreed MV-64 | Agreed MV-73 | Reader A (`main`) | Reader B (`main`) | Soft mass (`main`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 134 | 40 | 52 | 42 | 167 | 205 | 186.0 |
| `state_limitation_or_caveat` | 117 | 48 | 14 | 55 | 199 | 228 | 213.0 |
| `compare_or_contrast` | 97 | 43 | 33 | 21 | 135 | 161 | 147.5 |
| `define_or_classify` | 121 | 35 | 41 | 45 | 173 | 227 | 200.0 |
| `describe_method_or_procedure` | 208 | 55 | 78 | 75 | 285 | 333 | 309.0 |
| `report_finding_or_observation` | 804 | 294 | 195 | 315 | 1,048 | 1,085 | 1,066.5 |
| `explain_mechanism_or_cause` | 349 | 101 | 149 | 99 | 560 | 516 | 538.0 |
| `provide_background_or_context` | 502 | 179 | 173 | 150 | 945 | 694 | 817.0 |
| `other` | 76 | 31 | 21 | 24 | 95 | 151 | 123.0 |

### Binary Mark Class Counts (`9` Active Marks, `skip_marks = []`)

| Mark head | Agreed `yes` pooled | Agreed `yes` MV-67 | Agreed `yes` MV-64 | Agreed `yes` MV-73 | Agreed total | Train targets | Soft `yes` mass | Agreed `yes` by fold (`0..4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `hedged` | 267 | 95 | 92 | 80 | 3,435 | 3,619 | 359.0 | `[40, 62, 67, 38, 60]` |
| `boosted` | 35 | 15 | 15 | 5 | 3,567 | 3,620 | 61.5 | `[3, 9, 13, 4, 6]` |
| `cites_source` | 283 | 119 | 80 | 84 | 3,366 | 3,632 | 416.0 | `[40, 123, 71, 11, 38]` |
| `quantified` | 534 | 161 | 181 | 192 | 3,431 | 3,629 | 633.0 | `[86, 175, 138, 91, 44]` |
| `evaluative` | 542 | 177 | 201 | 164 | 3,137 | 3,613 | 780.0 | `[135, 148, 112, 67, 80]` |
| `comparative_or_contrastive` | 167 | 59 | 68 | 40 | 3,420 | 3,632 | 273.0 | `[28, 52, 41, 23, 23]` |
| `scope_or_limitation` | 152 | 11 | 39 | 102 | 3,385 | 3,623 | 271.0 | `[22, 30, 40, 32, 28]` |
| `causal_or_explanatory` | 597 | 209 | 199 | 189 | 3,244 | 3,615 | 782.5 | `[122, 160, 114, 97, 104]` |
| `signposting_or_metadiscourse` | 202 | 67 | 67 | 68 | 3,472 | 3,619 | 275.5 | `[25, 72, 38, 39, 28]` |

## Frozen Training & Evaluation Settings (Zero Hidden Defaults)

- **Encoder:** local `ModernBERT-base` (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 10 active heads, MV-69/MV-74 balanced `loss_weights`: `role = 1.0`, each of 9 marks `= 1/9`, total sum `= 2.0`) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`75001`, `75002`, `75003`) + `2` replacement seeds (`75004`, `75005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms x `5` folds x `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation & Pre-registered Step 2 Paired Subset Comparison (`compare` subcommand; closes MV-74 Step 1 minor nits #2 & #3):**
  - Fail-closed `predictions.json` cross-check (`complete == true`, empty `short`/`nonfinite`, `plan_sha256` and `predictions_sha256` parity) on every evaluated run.
  - `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, explicit subset bootstrap seeds `75100` (`mv67_subset`), `75200` (`mv64_subset`), `75300` (`mv73_subset`).
  - **`mv67_subset_vs_mv69`:** `MV-75 minus MV-69` on `14` docs / `1,212` sents (`14/14` verbatim folds, `seed = 75100`).
  - **`mv64_subset_vs_mv68`:** `MV-75 minus MV-68` on `24` docs / `1,220` sents (`seed = 75200`; `26` `refute_or_reject` rows excluded from role intersection).
  - **`mv73_subset`:** `MV-75` standalone held-out on `13` docs / `1,201` sents (`seed = 75300`).
  - **`mv67_subset_vs_mv74` & `mv64_subset_vs_mv74`** (when `--mv74-dir` is supplied): `MV-75 (3x) minus MV-74 (2x)` on identical `24/24` folds (`seeds = 75100` and `75200`), completing the exact `1x -> 2x -> 3x` curve.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `75e70774c8` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (green) | `ba086ca767` | `cpu:2` | 2 | 0 | `7` tests OK, `0` skips (`7.557 s`) |
| Step 1 `freeze` | `59810b56fc` | `cpu:4` | 4 | 0 | `0` fits, `0` requests, `$0.00` USD, all 7 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **Private `output/moves/mv75-r313/sections_compat.jsonl`:** `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- **Private `output/moves/mv75-r313/report_compat.json`:** `fcef39ce0215c55d4ca6c606c24fcf1d663011d16ebf36fec06db34d924109a6`
- **Private `output/moves/mv75-r313/table_compat.jsonl`:** `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- **Private `output/moves/mv75-r313/slice_map.json`:** `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- **Private `output/moves/mv75-r313/config.json`:** `c4ed05411aa6fa01d923182192d49e5a69f23123471bd09b5b7201bf26f14f0a`
- **Private `output/moves/mv75-r313/plan.json`:** `f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e`
- **Private `output/moves/mv75-r313/freeze.json`:** `55d8d177b4744e6f7de09a7cacedb67142b2c57c6b674531a8731758fec1a7e9`
- **Plan `token_ids_sha256`:** `79a1a659811c8c4f5b96d6caeabc9766e2b67857e271330f4f6780bd62e3b089`
- **Plan `targets_sha256`:** `e495a0069c07ec7d6d16edc80f92f9d98af18e52acc9528e999578dcbb31754d`
- **Tracked `experiments/preregistration/d112_pooled_3x_rehearsal.json`:** `6042715c17804808ccd437bc2ef7055b85396f514e3a3d92780754b9b424ab2a`
- **Module `experiments/d112_pooled_3x_rehearsal.py`:** `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 240m -n "embed-write MV-75 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv75-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 20m -n "embed-write MV-75 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv75-r313

# 3. Read pooled held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-75 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv75-r313

# 4. Paired document-level bootstrap subset comparisons (MV-75 vs MV-69, MV-68, standalone MV-73, and MV-74 2x->3x)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-75 compare subsets" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_3x_rehearsal compare \
  --out /work/embed-write/output/moves/mv75-r313 \
  --mv69-dir /work/embed-write/output/moves/mv69-r313 \
  --mv68-dir /work/embed-write/output/moves/mv68-r313 \
  --mv74-dir /work/embed-write/output/moves/mv74-r313 \
  --write /work/embed-write/output/moves/mv75-r313/subset_compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-75 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv75-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv75-r313/bundle-fold0

# 6. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-75 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv75-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv75-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv75-r313/serve-preds-fold0.jsonl --device cuda
```
