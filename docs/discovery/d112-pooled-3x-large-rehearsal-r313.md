# MV-76 · D-112 `3x` pooled `ModernBERT-large` (`395M`) multi-head encoder rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-76 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A433` (2026-12-15).
- **Module & tests:** `experiments/d112_pooled_3x_large_rehearsal.py` (`verify_inputs`, `_check_pinned_exclusions`, `build_config`, `_summarize_pooled_3x_by_source`, `freeze`, `_compare_pooled_all`, `compare_subsets`, `MODERNBERT_LARGE_DIR`, `MODERNBERT_LARGE_SHA256`, `SUBSET_BOOTSTRAP_SEEDS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_3x_large_rehearsal.py` (`6` tests, `0` skips; tests-first red commit `5564f0b8ea78ecd2b7c7111caa273cdf7a28cbdf` under `gq` lease `c87c18a164`, green commit `19bcd9051981e585bb180ff049e5ec21521d49e5` under `gq` lease `371f7290a5`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_pooled_3x_rehearsal.py`, `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/d112_v3_multihead_rehearsal.py`, `experiments/d112_v2_balanced_loss_rehearsal.py`, and `experiments/d112_v2_multihead_rehearsal.py` without modifying any of them, and delegates tokenization/plan to unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_3x_large_rehearsal.json` (aggregate counts, fold/head/source comparisons, balanced weights, `ModernBERT-large` snapshot hashes, pre-registered Step 2 comparison rules with explicit subset bootstrap seeds `76100`/`76200`/`76300`, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles or headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv76-r313/` (`sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed under `gq` lease `f14ee17bb2` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation: Backbone Scaling (`ModernBERT-base` 149M -> `ModernBERT-large` 395M) + MV-52 LR & Replacement Lesson

Directly extends audited **MV-74** (`PR #1508`, `2x` `ModernBERT-base`) and frozen **MV-75** (`PR #1502`, `3x` `ModernBERT-base`) to test whether scaling the shared encoder backbone from `ModernBERT-base` (`149M`, 22 layers of 768) to already-cached local **`answerdotai/ModernBERT-large`** (`395M`, 28 layers of 1,024, revision `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, Apache-2.0, identical tokenizer producing byte-identical `plan_token_ids_sha256`) on the **exact same `3x` pooled D-112 dataset** lifts held-out `role` and mark kappas at **`$0.00` USD cloud spend** and **`0` LLM requests**:

- **MV-52 `ModernBERT-large` lesson applied:** Uses MV-52's winning learning rate **`lr = 5e-5`** (chosen in `4/5` MV-52 folds where `1e-4` stalled) and raises stall replacements to **`max_replacements = 3`** (`3` base seeds `76001..76003` + `3` replacement seeds `76004..76006`), closing MV-52's short-fold failure mode while keeping `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12` of `24`).
- **Byte-identical data, folds, and tokenization with MV-75:** `sections_compat.jsonl`, `table_compat.jsonl`, `slice_map.json`, `plan_token_ids_sha256`, and `plan_targets_sha256` match MV-75 byte for byte (`24/24` verbatim MV-74/MV-75 document folds, `0` pairwise sentence-key overlap across `64∩67`, `64∩73`, `67∩73`, `0` document fold leakage).
- **Closes MV-75 Step 1's two minor nits:**
  1. Per-fold unique section counting in `_summarize_pooled_3x_by_source` is keyed by `(doc, sec)` rather than bare `sec`.
  2. `_check_pinned_exclusions` fails closed if either `mv33_docs_overlap` or `test_half_docs_overlap` is missing from `slice.exclusions` or non-zero across MV-64, MV-67, and MV-73 `freeze.json` files (in addition to shape-aware `_collect_mv33_docs` checking `7` MV-33 docs with `0` overlap).
- **Clean role handling:** `0` `None` roles in MV-73 rolled-up; on the **`26`** MV-64 rows where either reader answered retired v2 role `refute_or_reject`, the role cell is deterministically masked (`{"A": None, "B": None, "soft": None}`) while preserving all `9` shared marks verbatim.

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-76 Step 2 is submitted by the planner **only after**:

1. **MV-76 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen Population, Folds, and Per-Head Source Comparison

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `0` MV-33 docs across `7` checked, `0` test-half docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `160` unique sections, `182` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `3,633` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `2,408` agreed sentences, `3,600` soft training targets, `26` MV-64 `refute_or_reject` rows masked, `loss_weight = 1.0`) + `9` binary mark heads (each `loss_weight = 1/9`, total sum `2.0`).

### Document-Held-Out Folds (`5`, Verbatim MV-74/MV-75 `24/24` Folds: MV-67 `seed = 67004` + MV-64-only `seed = 74000`)

| Fold | Docs (`MV-67` / `MV-73` / `MV-64-only`) | Unique `(doc, sec)` | Eval sents (`MV-67 + MV-64 + MV-73`) | Areas (`count`) | Area names | `role` CSL |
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

- **Encoder:** local `answerdotai/ModernBERT-large` (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, Apache-2.0, `395M` params), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 10 active heads, MV-69/MV-74/MV-75 balanced `loss_weights`: `role = 1.0`, each of 9 marks `= 1/9`, total sum `= 2.0`) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 5e-5` (MV-52 winning `ModernBERT-large` LR), `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`76001`, `76002`, `76003`) + `3` replacement seeds (`76004`, `76005`, `76006`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms x `5` folds x `3` base seeds), at most **`60` fits** if all replacement seeds are triggered.
- **Evaluation & Pre-registered Step 2 Paired Comparisons (`compare` subcommand):**
  - Fail-closed `predictions.json` cross-check (`complete == true`, empty `short`/`nonfinite`, `plan_sha256` and `predictions_sha256` parity) on every evaluated run.
  - `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, explicit subset bootstrap seeds `76100` (`pooled_3x` & `mv67_subset`), `76200` (`mv64_subset`), `76300` (`mv73_subset`).
  - **`pooled_3x_vs_mv75`:** `MV-76 (ModernBERT-large) minus MV-75 (ModernBERT-base)` on full pooled `3x` (`24` docs / `3,633` sents, identical `24/24` folds, `seed = 76100`).
  - **`mv67_subset_vs_mv75` / `mv64_subset_vs_mv75` / `mv73_subset_vs_mv75`:** paired backbone-scaling deltas on each slice (`seeds = 76100`, `76200`, `76300`, identical folds).
  - **`mv67_subset_vs_mv69` & `mv67_subset_vs_mv74`:** paired deltas on MV-67 (`14` docs / `1,212` sents, identical folds, `seed = 76100`).
  - **`mv64_subset_vs_mv68` & `mv64_subset_vs_mv74`:** paired deltas on MV-64 (`24` docs / `1,220` sents, `seed = 76200`; `26` `refute_or_reject` rows excluded from role intersection).
  - **`mv73_subset`:** `MV-76` standalone held-out on MV-73 (`13` docs / `1,201` sents, `seed = 76300`).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `c87c18a164` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (green) | `371f7290a5` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`2.293 s`) |
| Step 1 `freeze` | `f14ee17bb2` | `cpu:4` | 4 | 0 | `0` fits, `0` requests, `$0.00` USD, all 7 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **`ModernBERT-large` snapshot (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`):**
  - `config.json`: `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca`
  - `model.safetensors`: `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`
  - `special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Private `output/moves/mv76-r313/sections_compat.jsonl`:** `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- **Private `output/moves/mv76-r313/report_compat.json`:** `5276b48e37ae4d0c766b5ceb34b15996455ee5ce8dc9c29f8d15f4f570168278`
- **Private `output/moves/mv76-r313/table_compat.jsonl`:** `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- **Private `output/moves/mv76-r313/slice_map.json`:** `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- **Private `output/moves/mv76-r313/config.json`:** `51bee0d4fe97fa1f476c911380e8c0406b2171e1d16f1c425dadc1edf7847c9f`
- **Private `output/moves/mv76-r313/plan.json`:** `7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137`
- **Private `output/moves/mv76-r313/freeze.json`:** `d39bc83b9d2e273236e5c92a7b20831ce20634f8dc2d9571b5278cee78dce627`
- **Plan `token_ids_sha256`:** `79a1a659811c8c4f5b96d6caeabc9766e2b67857e271330f4f6780bd62e3b089` (identical to MV-75)
- **Plan `targets_sha256`:** `e495a0069c07ec7d6d16edc80f92f9d98af18e52acc9528e999578dcbb31754d` (identical to MV-75)
- **Tracked `experiments/preregistration/d112_pooled_3x_large_rehearsal.json`:** `bc3ee8b56b8309fe32e90f62c8469c3aefc31d9ba5f7b37632ee44bb5e4e5ca3`
- **Module `experiments/d112_pooled_3x_large_rehearsal.py`:** `af5ea15793b0811133084d1309b8cc33586e871dc759f8d13f9521019f6981e2`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 60 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 360m -n "embed-write MV-76 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv76-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 25m -n "embed-write MV-76 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv76-r313

# 3. Read pooled held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-76 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv76-r313

# 4. Paired document-level bootstrap comparisons (MV-76 vs MV-75 pooled 3x & subsets, MV-74, MV-69, MV-68, standalone MV-73)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-76 compare subsets" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_3x_large_rehearsal compare \
  --out /work/embed-write/output/moves/mv76-r313 \
  --mv69-dir /work/embed-write/output/moves/mv69-r313 \
  --mv68-dir /work/embed-write/output/moves/mv68-r313 \
  --mv74-dir /work/embed-write/output/moves/mv74-r313 \
  --mv75-dir /work/embed-write/output/moves/mv75-r313 \
  --write /work/embed-write/output/moves/mv76-r313/subset_compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-76 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv76-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv76-r313/bundle-fold0

# 6. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 10m -n "embed-write MV-76 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv76-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv76-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv76-r313/serve-preds-fold0.jsonl --device cuda
```

## Residuals

- **Step 1 only (zero fits):** No GPU training, held-out predictions, paired comparisons, or fold-0 serving bundle parity have been executed yet; all are deferred to MV-76 Step 2 after independent D-034 review and merge.
- **Unwired in product code by design:** `experiments/d112_pooled_3x_large_rehearsal.py` is CLI-only and unwired from product code until MV-46 / G-01 / G-04 pass.
- **Provisional LLM-built labels:** All labels come from two local LLMs (D-112); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
