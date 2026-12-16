# MV-80 · D-112 `3x` pooled `ModernBERT-large` (`395M`) role-2x (`2:1` loss-weight) multi-head rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-80 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A444` (2026-12-16).
- **Module & tests:** `experiments/d112_pooled_3x_large_role2x_rehearsal.py` (`verify_inputs`, `build_config`, `freeze`, `verify_shared_train_floor`, `compare`, `evaluate_verdict`, `ROLE2X_LOSS_WEIGHTS`, `PASSING_MARKS`, `SUBSET_BOOTSTRAP_SEEDS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_3x_large_role2x_rehearsal.py` (`6` tests, `0` skips; tests-first red commit `e21b97fa91b38f6beddc566a918ab06013573752` under `gq` lease `8a82482471`, green commit `447845b37e047b37214ed68d9fa7dc98be8e5c63` under `gq` lease `9658a9d071`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_pooled_3x_large_rehearsal.py`, `experiments/d112_pooled_3x_rehearsal.py`, `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/d112_v2_multihead_rehearsal.py`, and unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_3x_large_role2x_rehearsal.json` (aggregate counts, fold/head/source comparisons, `2:1` loss weights, `ModernBERT-large` snapshot hashes, pre-registered 6 paired comparisons, shared-arm `train_floor` check, exhaustive verdict rule, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles or headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv80-r313/` (strictly 7 Step 1 files: `sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed under `gq` lease `8157f6b369` (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation: Single Controlled Multi-Task Loss-Weight Factor (`1:1` -> `2:1` Role vs. Marks)

Directly extends D-023-audited **MV-76** (`PR #1517`, `3x` pooled `ModernBERT-large` `395M`, `lr = 5e-5`, `1:1` role-vs-marks weighting) and **MV-77** (which ruled out `include_heading_and_para_marks = true`: `+0.0009` on role, `-0.0506` regression on `comparative_or_contrastive`) to settle the `ModernBERT-large` multi-task loss-weight balance **before** `5x` pooled training:

- **Observation on audited MV-76:** `only:role__role` reached **`0.7037 [0.6644, 0.7351]`** (`+0.0649` over `ModernBERT-base`), whereas `shared__role` reached **`0.6911 [0.6596, 0.7179]`** (`+0.0472` over `ModernBERT-base`; `D = -0.0125 [-0.0296, +0.0065]`), losing ~18% of `ModernBERT-large`'s backbone scaling gain to multi-task gradient interference under `50/50` role-vs-marks weighting.
- **Single controlled change in MV-80:** Raise `loss_weights['role']` from `1.0` to **`2.0`** while keeping each of the `9` marks at **`1/9`** (total mark weight `1.0`, total sum `3.0` -> **`2:1` = `66.7%` role / `33.3%` marks** vs. MV-76's `1:1` = `50%` / `50%`).
- **Everything else held verbatim from MV-76:**
  - Byte-identical `sections_compat.jsonl`, `table_compat.jsonl`, `slice_map.json`, `plan_token_ids_sha256`, and `plan_targets_sha256` with MV-76 (`24/24` verbatim MV-74/MV-75/MV-76 document folds via `EXTRA_FOLDS_SEED = 74000`, `0` pairwise sentence-key overlap, `0` MV-33 overlap across `7` checked docs, `0` test-half overlap, `26` MV-64 `refute_or_reject` roles masked while preserving all `9` shared marks).
  - Same local `answerdotai/ModernBERT-large` (`395M`, rev `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`), `include_heading_and_para_marks = false`, `lr = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), fresh disjoint seeds `BASE_SEEDS = [80001, 80002, 80003]`, `REPLACEMENT_SEEDS = [80004, 80005, 80006]`.
  - **`arms = ["shared"]` ONLY** (`15` base models across `5` folds, at most `30` with replacements — half the GPU time of MV-76, because audited MV-76 already supplies the verbatim-fold `only:role` `0.7037` and `shared` `0.6911` baselines).

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-80 Step 2 is submitted by the planner **only after**:

1. **MV-80 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen Population, Folds, and Training Settings (Zero Hidden Defaults)

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `0` MV-33 docs across `7` checked, `0` test-half docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `160` unique `(doc, sec)` sections, `182` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `3,633` `main` counting eval sentences (`4,724` total sentences across sections including `1,091` non-eval context sentences; `0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `2,408` agreed sentences, `3,600` soft training targets, `26` MV-64 `refute_or_reject` rows masked, **`loss_weight = 2.0`**) + `9` binary mark heads (each **`loss_weight = 1/9`**, total sum **`3.0`**).
- **Encoder:** local `answerdotai/ModernBERT-large` (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, Apache-2.0, `395M` params), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arm (`1`):** `shared` only (`15` base final fits across `5` folds x `3` base seeds; max `30` fits with replacements).
- **Schedule:** `learning_rate = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`80001`, `80002`, `80003`) + `3` replacement seeds (`80004`, `80005`, `80006`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12` of `24`).

### Pre-registered Step 2 Paired Comparisons & Exhaustive Verdict Rule (`compare` subcommand)

- **Fail-closed metadata & shared `train_floor` checks:**
  - Verifies `predictions.json['complete'] == true`, empty `short`/`nonfinite`, `plan_sha256`, and `predictions_sha256` on MV-80, MV-76, and MV-75.
  - Because `move_tagger_multi.read` only checks `min_train_floor` on `only:*` arms, `verify_shared_train_floor` enforces `agreement[h] >= 0.60` across every selected MV-80 `shared` model and all `10` active heads (`15` models x `10` heads = `150` slots).
- **`2,000`-draw paired whole-document bootstrap (`SUBSET_BOOTSTRAP_SEEDS = {'pooled_3x': 80100, 'mv67_subset': 80100, 'mv64_subset': 80200, 'mv73_subset': 80300}`):**
  1. `pooled_3x_vs_mv76_shared` (`24` docs / `3,633` sents, `seed = 80100`): all `10` active `shared__*` heads vs. audited MV-76 `shared__*`.
  2. `pooled_3x_role_vs_mv76_only_role` (`24` docs / `2,408` agreed role sents, `seed = 80100`): MV-80 `shared__role` paired against audited MV-76 `only:role__role` (`0.7037`), reporting cross-run interference `D_vs_mv76_only_role` (`95%` CI, `costs_more_than_margin` at `0.02`).
  3. `pooled_3x_vs_mv75_shared` (`24` docs / `3,633` sents, `seed = 80100`): all `10` active `shared__*` heads vs. audited MV-75 (`ModernBERT-base`).
  4. `mv67_subset_vs_mv76` (`14` docs / `1,212` sents, `seed = 80100`): all `10` `shared__*` heads vs. MV-76.
  5. `mv64_subset_vs_mv76` (`24` docs / `1,220` sents, `seed = 80200`): all `10` `shared__*` heads vs. MV-76.
  6. `mv73_subset_vs_mv76` (`13` docs / `1,201` sents, `seed = 80300`): all `10` `shared__*` heads vs. MV-76.
- **Pre-registered exhaustive verdict rule (`evaluate_verdict`):**
  - `PASSING_MARKS = ('hedged', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive', 'causal_or_explanatory', 'signposting_or_metadiscourse')` (`7` already-passing marks on MV-76).
  - `marks_safe = all(mv80_kappa[m] >= 0.60 and delta_vs_mv76_ci_hi[m] >= -0.02 for m in PASSING_MARKS)`.
  - **`adopt_role2x_for_5x`:** `marks_safe` AND (`role_delta_vs_mv76_shared_ci_lo > 0.0` OR (`mv80_shared_role >= 0.70` AND `role_delta_vs_mv76_shared > 0.0`)).
  - **`neutral_keep_mv76_1to1`:** `marks_safe` AND `role_delta_vs_mv76_shared_ci_hi >= -0.01` (and does not trigger `adopt_role2x_for_5x`).
  - **`reject_role2x_keep_mv76_1to1`:** otherwise (`not marks_safe` OR `role_delta_vs_mv76_shared_ci_hi < -0.01`).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `8a82482471` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation (`e21b97fa91b38f6beddc566a918ab06013573752`) |
| Targeted unit tests (green) | `9658a9d071` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`1.531 s`) |
| Step 1 `freeze` | `8157f6b369` | `cpu:2` | 2 | 0 | `0` fits, `0` requests, `$0.00` USD, strictly 7 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **`ModernBERT-large` snapshot (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`):**
  - `config.json`: `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca`
  - `model.safetensors`: `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`
  - `special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Private `output/moves/mv80-r313/sections_compat.jsonl`:** `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935` (byte-identical to MV-76)
- **Private `output/moves/mv80-r313/report_compat.json`:** `3a570d6b3313775d3a09d37d50f9dc17accf63ea96fc5893c805e878c80fad26`
- **Private `output/moves/mv80-r313/table_compat.jsonl`:** `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512` (byte-identical to MV-76)
- **Private `output/moves/mv80-r313/slice_map.json`:** `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba` (byte-identical to MV-76)
- **Private `output/moves/mv80-r313/config.json`:** `87c47895f03888842402038e72971a0f5fbe01e8b2ef138e2c5e4bad506f7d8a`
- **Private `output/moves/mv80-r313/plan.json`:** `c6d11cbee67ce7b2a336254530a41c99cf1c84e50d8dc16ec5d60332e5a55f24`
- **Private `output/moves/mv80-r313/freeze.json`:** `011c171126adb57a65edeeb3db4e8f62293a4180c7477c7b47954cdb84e289fd`
- **Plan `token_ids_sha256`:** `79a1a659811c8c4f5b96d6caeabc9766e2b67857e271330f4f6780bd62e3b089` (identical to MV-75 & MV-76)
- **Plan `targets_sha256`:** `e495a0069c07ec7d6d16edc80f92f9d98af18e52acc9528e999578dcbb31754d` (identical to MV-75 & MV-76)
- **Tracked `experiments/preregistration/d112_pooled_3x_large_role2x_rehearsal.json`:** `72609bc9f180bddcc6e697275081584159902e4471c5d24bb1cd1013031e7909`
- **Module `experiments/d112_pooled_3x_large_role2x_rehearsal.py`:** `36ec4f00b978521764303cc70b22018e976e1c071b9fe45f9b05ee4aa73e5dec`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (15 base shared fits; up to 30 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 180m -n "embed-write MV-80 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv80-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m -n "embed-write MV-80 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv80-r313

# 3. Read pooled held-out kappas and CIs
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-80 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv80-r313

# 4. Shared train-floor check + 6 paired document-level bootstrap comparisons + pre-registered verdict
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-80 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_3x_large_role2x_rehearsal compare \
  --out /work/embed-write/output/moves/mv80-r313 \
  --mv76-dir /work/embed-write/output/moves/mv76-r313 \
  --mv75-dir /work/embed-write/output/moves/mv75-r313 \
  --write /work/embed-write/output/moves/mv80-r313/compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-80 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv80-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv80-r313/bundle-fold0

# 6. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 10m -n "embed-write MV-80 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv80-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv80-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv80-r313/serve-preds-fold0.jsonl --device cuda
```

## Residuals

- **Step 1 only (zero fits):** No GPU training, held-out predictions, paired comparisons, or fold-0 serving bundle parity have been executed yet; all are deferred to MV-80 Step 2 after independent D-034 review and merge.
- **Unwired in product code by design:** `experiments/d112_pooled_3x_large_role2x_rehearsal.py` is CLI-only and unwired from product code until MV-46 / G-01 / G-04 pass.
- **Provisional LLM-built labels:** All labels come from two local LLMs (D-112); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
