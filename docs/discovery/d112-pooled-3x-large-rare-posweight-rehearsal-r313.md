# MV-81 · D-112 `3x` pooled `ModernBERT-large` (`395M`) rare-mark `mark_pos_weights` multi-head rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents, `66` unique sections; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-81 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A450` (repair `A450-2`, 2026-12-16).
- **Module & tests:** `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py` (`verify_inputs`, `build_config`, `freeze`, `compare`, `evaluate_verdict`, `RARE_MARK_POS_WEIGHTS`, `RARE_MARKS`, `PASSING_MARKS`, `SUBSET_BOOTSTRAP_SEEDS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_3x_large_rare_posweight_rehearsal.py` (`8` tests, `0` skips; initial tests-first red commit `c63584ef34078396fe04af16619cd6ba4e99d210` under `gq` lease `e61f94c3a6` & green commit `15d884f5f62017df0fa1e52ca9ce468f4582ad36` under `gq` lease `0a56517af8`; `A450-2` repair red commit `81bc4c57072c7a96d99a8f6b6cf2738de3d95bad` under `gq` lease `a6166fa3cb` & green commit `b53b9691799e1ebc5b5351a75aa55c34bdf0bc82` under `gq` lease `e69c606c24`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_pooled_3x_large_role2x_rehearsal.py`, `experiments/d112_pooled_3x_large_rehearsal.py`, `experiments/d112_pooled_3x_rehearsal.py`, `experiments/d112_pooled_scaling_rehearsal.py`, `experiments/d112_mark_threshold_calibration.py`, `experiments/d112_v2_multihead_rehearsal.py`, and unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_3x_large_rare_posweight_rehearsal.json` (aggregate counts, fold/head/source comparisons, `mark_pos_weights`, weighted `class_share_loss`, `ModernBERT-large` snapshot hashes, pre-registered 5 comparison blocks, shared-arm `train_floor` check, exhaustive verdict rule, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles or headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv81-r313/` (strictly 7 Step 1 files: `sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed under `gq` lease `f55aa1c4c7` (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`; prior A450-1 freeze lease `484ea369b6`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation: Single Controlled Factor (`mark_pos_weights` on Rare Marks)

Directly extends D-023-audited **MV-76** (`PR #1517`, `3x` pooled `ModernBERT-large` `395M`, `lr = 5e-5`, `1:1` role-vs-marks loss weights) and **MV-79** (`PR #1522`, nested-CV binary-mark threshold calibration) using **MV-58**'s newly merged `mark_pos_weights` (`PR #1525`) to test whether square-root inverse-prevalence positive-class training loss weighting recovers rare marks **before** `5x` pooled training (freezing ahead per D-102):

- **Observation on audited MV-76 + MV-79:** All `7/7` passing marks exceeded `0.70` kappa, whereas the `2` rare marks remained below the `0.60` bar even after nested-CV threshold calibration:
  - `scope_or_limitation` (`4.49%` positive prevalence): `kappa_050 = 0.1850`, `kappa_oof = 0.3416`, `PR-AUC = 0.2855`.
  - `boosted` (`0.98%` positive prevalence): `kappa_050 = 0.0000`, `kappa_oof = 0.1516`, `PR-AUC = 0.1831`.
- **Single controlled change in MV-81:** Set `config['heads']['mark_pos_weights'] = {'scope_or_limitation': 5.0, 'boosted': 10.0}` (matching `~sqrt(neg/pos)` on `4.49%` and `0.98%` positive prevalence; all `7` passing marks omitted / default `1.0`).
- **Weighted `class_share_loss` confirmation (`mv81-r313/plan.json` vs. `mv76-r313/plan.json`):**
  - Across all `5` folds, `role` and all `7` passing marks have bit-for-bit identical `class_share_loss` to MV-76.
  - `scope_or_limitation` rises from `0.267331..0.288269` (unweighted MV-76) to `0.526029..0.544231` (weighted `pos_weight = 5.0`).
  - `boosted` rises from `0.061972..0.077051` (unweighted MV-76) to `0.272142..0.311518` (weighted `pos_weight = 10.0`).
- **Everything else held verbatim from MV-76:**
  - Byte-identical `sections_compat.jsonl`, `table_compat.jsonl`, `slice_map.json`, `plan_token_ids_sha256`, and `plan_targets_sha256` with MV-76 (`24/24` verbatim MV-74/MV-75/MV-76 document folds via `EXTRA_FOLDS_SEED = 74000`, `0` pairwise sentence-key overlap, `0` MV-33 overlap across `7` checked docs, `0` test-half overlap, `26` MV-64 `refute_or_reject` roles masked while preserving all `9` shared marks).
  - Same local `answerdotai/ModernBERT-large` (`395M`, rev `45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`), `include_heading_and_para_marks = false`, verbatim MV-76 `1:1` `loss_weights = {role: 1.0, each of 9 marks: 1/9}` (sum `2.0`), `lr = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12`), fresh disjoint seeds `BASE_SEEDS = [81001, 81002, 81003]`, `REPLACEMENT_SEEDS = [81004, 81005, 81006]`.
  - **`arms = ["shared"]` ONLY** (`15` base models across `5` folds, at most `30` with replacements — half the GPU time of MV-76, because audited MV-76 already supplies the verbatim-fold unweighted `shared` and `only:role` baselines).

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-81 Step 2 is submitted by the planner **only after**:

1. **MV-81 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen Population, Folds, and Training Settings (Zero Hidden Defaults)

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 [including all `13` MV-73 docs] + `10` MV-64-only; `0` MV-33 docs across `7` checked, `0` test-half docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `160` unique `(doc, sec)` sections, `182` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `3,633` `main` counting eval sentences (`4,724` total sentences across sections including `1,091` non-eval context sentences; `0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `2,408` agreed sentences, `3,600` soft training targets, `26` MV-64 `refute_or_reject` rows masked, `loss_weight = 1.0`) + `9` binary mark heads (each `loss_weight = 1/9`, total sum `2.0`; **`mark_pos_weights = {'scope_or_limitation': 5.0, 'boosted': 10.0}`**, all `7` passing marks unweighted at `1.0`).
- **Encoder:** local `answerdotai/ModernBERT-large` (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, Apache-2.0, `395M` params), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arm (`1`):** `shared` only (`15` base final fits across `5` folds x `3` base seeds; max `30` fits with replacements).
- **Schedule:** `learning_rate = 5e-5`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`81001`, `81002`, `81003`) + `3` replacement seeds (`81004`, `81005`, `81006`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 3}` (`judge_ep = 12` of `24`).

### Pre-registered Step 2 Paired Comparisons & Exhaustive Verdict Rule (`compare` subcommand)

- **Fail-closed metadata & shared `train_floor` checks:**
  - Loads MV-81 strictly via `mtm._planned(pooled_dir)` and loads archived MV-76 via local fail-closed `_load_archived_plan(mv76_dir, 'mv76')` (verifies `files_sha256` against on-disk files, validates `code_sha256` structure as a non-empty `dict[str, str]` of 64-char hex digests, and asserts rebuilt `mtm.build_plan(held['files']).snapshot` equals `held` on every key except `code_sha256`).
  - Verifies `predictions.json['complete'] == true`, empty `short`/`nonfinite`, `plan_sha256`, and `predictions_sha256` on MV-81 and MV-76.
  - Reuses `d112_pooled_3x_large_role2x_rehearsal.verify_shared_train_floor` to enforce `agreement[h] >= 0.60` across every selected MV-81 `shared` model and all `10` active heads (`15` models x `10` heads = `150` slots).
- **`2,000`-draw paired whole-document bootstrap (`SUBSET_BOOTSTRAP_SEEDS = {'pooled_3x': 81100, 'mv67_subset': 81100, 'mv64_subset': 81200, 'mv73_subset': 81300}`):**
  1. `pooled_3x_vs_mv76_shared` (`24` docs / `3,633` sents, `seed = 81100`): all `10` active `shared__*` heads at default `0.50` vs. audited MV-76 `shared__*`.
  2. `rare_marks_calibrated_vs_mv76` (`24` docs, `seed = 81100`): for `RARE_MARKS = ('scope_or_limitation', 'boosted')`, strict nested-CV `t_oof` calibration (`35`-point grid `0.050..0.900`, reusing `d112_mark_threshold_calibration`), threshold-free `pr_auc` and `roc_auc`, and paired `2,000`-draw whole-document bootstrap deltas (`kappa_050`, `kappa_oof`, fixed-operating-point `best_kappa`/`delta_best`, `pr_auc`) against audited MV-76 `shared` predictions recomputed identically from `mv76-r313/predictions.npz`. For `delta_best`, each model fixes its winning operating point once on the full sample before bootstrapping (`mv81_best_mode = "0.50" if pk0_full >= pko_full else "oof"`, finite beats NaN; likewise `mv76_best_mode` for MV-76), records both modes in the output, and evaluates `delta_best(w) = binary_kappa(p_best_pred, y_true, w) - binary_kappa(b_best_pred, y_true, w)` per bootstrap draw with no per-draw `max()`.
  3. `mv67_subset_vs_mv76` (`14` docs / `1,212` sents, `seed = 81100`): all `10` `shared__*` heads vs. MV-76.
  4. `mv64_subset_vs_mv76` (`24` docs / `1,220` sents, `seed = 81200`): all `10` `shared__*` heads vs. MV-76.
  5. `mv73_subset_vs_mv76` (`13` docs / `1,201` sents, `seed = 81300`): all `10` `shared__*` heads vs. MV-76.
- **Pre-registered exhaustive verdict rule (`evaluate_verdict`):**
  - `PASSING_MARKS = ('hedged', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive', 'causal_or_explanatory', 'signposting_or_metadiscourse')`, `RARE_MARKS = ('scope_or_limitation', 'boosted')`.
  - `non_rare_safe = (role_delta_vs_mv76_ci_hi >= -0.01) and all(mv81_kappa[m] >= 0.60 and delta_vs_mv76_ci_hi[m] >= -0.02 for m in PASSING_MARKS)`.
  - `any_rare_hits_bar = any(max(rare[m]['kappa_050'], rare[m]['kappa_oof']) >= 0.60 and rare[m]['delta_best_ci_lo'] > 0.0 for m in RARE_MARKS)` (using fixed full-sample operating points `mv81_best_mode` and `mv76_best_mode`, no per-draw `max()`).
  - `any_rare_sig_gain = any((rare[m]['delta_oof_ci_lo'] > 0.0 or rare[m]['delta_pr_auc_ci_lo'] > 0.0) for m in RARE_MARKS)`.
  - **`adopt_rare_pos_weights_for_5x`:** `non_rare_safe` AND `any_rare_hits_bar`.
  - **`partial_gain_needs_more_positives`:** `non_rare_safe` AND (not `any_rare_hits_bar`) AND `any_rare_sig_gain`.
  - **`neutral_or_regressed_keep_unweighted`:** otherwise (`not non_rare_safe` OR neither rare mark shows a significant `kappa_oof` or `pr_auc` gain).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `e61f94c3a6` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation (`c63584ef34078396fe04af16619cd6ba4e99d210`) |
| Targeted unit tests (green) | `0a56517af8` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`2.558 s`) |
| Step 1 `freeze` (`A450-1`) | `484ea369b6` | `cpu:2` | 2 | 0 | `0` fits, `0` requests, `$0.00` USD, strictly 7 private files + preregistration JSON written |
| Targeted unit tests (`A450-2` red) | `a6166fa3cb` | `cpu:2` | 2 | 1 | Intended red failure on archived plan loader & `delta_best` bias regression (`81bc4c57072c7a96d99a8f6b6cf2738de3d95bad`) |
| Targeted unit tests (`A450-2` green) | `e69c606c24` | `cpu:2` | 2 | 0 | `8` tests OK, `0` skips (`4.191 s`; `b53b9691799e1ebc5b5351a75aa55c34bdf0bc82`) |
| Step 1 `freeze` (`A450-2` refresh) | `f55aa1c4c7` | `cpu:2` | 2 | 0 | `0` fits, `0` requests, `$0.00` USD, strictly 7 private files + refreshed preregistration JSON written |

## Pinned Hashes (sha256)

- **`ModernBERT-large` snapshot (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`):**
  - `config.json`: `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca`
  - `model.safetensors`: `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`
  - `special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Private `output/moves/mv81-r313/sections_compat.jsonl`:** `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935` (byte-identical to MV-76)
- **Private `output/moves/mv81-r313/report_compat.json`:** `78118198405d9a913a546cdaae2d8872dab2172d9e23fbf0a5378a875e6ac932`
- **Private `output/moves/mv81-r313/table_compat.jsonl`:** `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512` (byte-identical to MV-76)
- **Private `output/moves/mv81-r313/slice_map.json`:** `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba` (byte-identical to MV-76)
- **Private `output/moves/mv81-r313/config.json`:** `5e805288099139f1d344bbc10569fd476b7aa6914cfe338788f656f371c823c9`
- **Private `output/moves/mv81-r313/plan.json`:** `0d3bcfb144308c18aa4d87e901830b7de8557850375f078a8b8388a23d1b9261`
- **Private `output/moves/mv81-r313/freeze.json`:** `328d8331c845b340151145add89ddde92b8330ddf7c3d7f04f2a93d270623864`
- **Plan `token_ids_sha256`:** `79a1a659811c8c4f5b96d6caeabc9766e2b67857e271330f4f6780bd62e3b089` (identical to MV-75 & MV-76)
- **Plan `targets_sha256`:** `e495a0069c07ec7d6d16edc80f92f9d98af18e52acc9528e999578dcbb31754d` (identical to MV-75 & MV-76)
- **Tracked `experiments/preregistration/d112_pooled_3x_large_rare_posweight_rehearsal.json`:** `6a662aa334f1517b250454a23a4140e7e286e00252b4b72f7b480dc59e6e287d`
- **Module `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py`:** `453d5accb2b7a47fdbdc0def091dfd792f0630862bfde5578cef2032bb6e1df1`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (15 base shared fits; up to 30 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 180m -n "embed-write MV-81 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv81-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m -n "embed-write MV-81 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv81-r313

# 3. Read pooled held-out kappas and CIs
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-81 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv81-r313

# 4. Shared train-floor check + 5 paired comparisons (incl. nested-CV rare-mark calibration) + verdict
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-81 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_3x_large_rare_posweight_rehearsal compare \
  --out /work/embed-write/output/moves/mv81-r313 \
  --mv76-dir /work/embed-write/output/moves/mv76-r313 \
  --write /work/embed-write/output/moves/mv81-r313/compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-81 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv81-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv81-r313/bundle-fold0

# 6. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 10m -n "embed-write MV-81 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv81-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv81-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv81-r313/serve-preds-fold0.jsonl --device cuda
```

## Residuals

- **Step 1 only (zero fits):** No GPU training, held-out predictions, paired comparisons, or fold-0 serving bundle parity have been executed yet; all are deferred to MV-81 Step 2 after independent D-034 review and merge.
- **Unwired in product code by design:** `experiments/d112_pooled_3x_large_rare_posweight_rehearsal.py` is CLI-only and unwired from product code until MV-46 / G-01 / G-04 pass.
- **Provisional LLM-built labels:** All labels come from two local LLMs (D-112); results carry zero expert/operator judgment and decide nothing for MV-33, MV-43, MV-44, or MV-46.
