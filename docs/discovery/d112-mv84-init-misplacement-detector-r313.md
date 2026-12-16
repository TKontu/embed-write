# MV-99 · D-112 Move-Initialized `ModernBERT-large` (`MV-84` `395M`, 5-Fold Doc-Held-Out CV) Cross-Paragraph Misplacement Detector: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised placement-detector discovery (Round 193, directly following audited `MV-97` `PR #1573` and stocking a second RTX 3090 PyTorch run ahead per D-102) on `MV-91`/`MV-94`/`MV-97`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery documents / `5` verbatim folds). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero GPU fits**, **zero model weight loads**, **zero `safetensors` loads**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or `mv91`/`mv94`/`mv97` `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-99 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A499` (2026-12-16).
- **Module & tests:** `experiments/d112_mv84_init_misplacement_detector.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_zero_doc_leakage`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, `format_section_with_spans`, `map_char_spans_to_token_spans`, `pool_sentence_spans_numpy`, `generate_synthetic_training_examples`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_mv84_init_misplacement_detector.py` (`9` tests, `0` failed, `0` skipped; TDD red commit `89d3356d468edb193307064dff18f0b86ae8ea4a` under `gq` lease `42ddedfaa7`, TDD green commit `75bf5214c75c07b07ba08474266d3dd763aa03b6` under `gq` lease `23dcd5215f`, A499-2 repair re-freeze under `gq` lease `3cb5bd33aa`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv84_init_misplacement_detector.json` (model/training/evaluation/latency specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `31` pinned upstream files across `7` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv99-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `gpu_fits_run = 0`, `model_weights_loaded = false`, `np_load_called = false`, `upstream_contents_read = false`, `mv91_results_parsed = false`, `mv94_results_parsed = false`, `mv97_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `3cb5bd33aa` (`cpu:2`, thread cap `2`; prior initial freeze `b44d482276`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-99 tests whether initializing the self-supervised cross-paragraph misplacement detector directly from **`MV-84`'s doc-matched `fold-{k}/shared-s84001` move-trained `ModernBERT-large` (`395M`) backbone** (trained strictly on `fold != k` only — zero document leakage, zero human labels, 100% offline I9, `$0.00` USD) with richer synthetic swaps (`moves_per_section_per_epoch = 4`, `4` epochs, `bfloat16`, `max_length = 2048`) — and its strictly OOF L2-logistic fusions with `bge_centred_loo` (`hybrid_mv84_large_bge_oof`) and with both `bge_centred_loo` + `MV-97` (`hybrid_mv84_large_mv97_bge_oof`) — outperform audited `MV-97` (`mv97_trained_modernbert_base`, `mv97_hybrid_trained_bge_oof`), surpass `slow_gemma_score`, or operationally rescue `G-05` placement (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`, `recall_at_1ff`) on `MV-91`/`MV-94`/`MV-97`'s exact `5,208`-item denominator (`246` planted positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds):

1. **Move-initialized architecture & checkpoint-loader safety:**
   - Per fold `k`, initializes `ModernBERT-large` (`395M`, `hidden_size = 1024`) encoder weights strictly from `mv84-r313/fold-{k}/shared-s84001.safetensors` after fail-closed verification of exact full-corpus fold-map identity (`fold_of_doc == mv84/table_compat.jsonl`), that active eligible `train_docs` and `val_docs` are non-empty, disjoint, and subsets of the corresponding MV-84 fold-`k` splits with zero cross-fold leakage (`assert_mv84_fold_match`), and that `shared-s84001.json` matches `fold`, `arm == "shared"`, `seed == 84001`, `plan_sha256`, and `weights_sha256`.
   - `extract_mv84_encoder_state_dict` extracts `encoder.*` keys (stripping `encoder.`), ignores ONLY `heads.*` multi-task classification head keys, rejects any unknown prefix, and asserts `missing == []` and `unexpected == []` before `encoder.load_state_dict(enc_state, strict=True)`.
   - Attaches a fresh linear `1024 -> 1` binary misplacement head over mean-pooled valid non-truncated sentence token spans (`[P1] ... [P2] ...`, `max_length = 2048`, `dropout = 0.10`, 100% offline local `ModernBERT-large` files at `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`).
2. **Self-supervised 5-fold doc-held-out training (`fit`):**
   - Strictly `fold != k` multi-paragraph sections ONLY (`K = 1` seed per fold, `TRAIN_SEED = 99000 + fold`).
   - `4` epochs per fold, generating `4` deterministic seeded synthetic cross-paragraph swaps per multi-paragraph section per epoch plus `1` unperturbed view per section per epoch (`moves_per_section_per_epoch = 4`, `include_unperturbed_view = true`).
   - `BCEWithLogitsLoss` with positive class weight `n_neg / n_pos` computed strictly on `fold != k` training examples (clamped to `[1.0, 20.0]`), evaluated strictly on non-empty/untruncated sentences via `valid_mask` (with fail-fast `RuntimeError` on non-finite step loss), `AdamW` (`encoder_lr = 2e-5`, `head_lr = 1e-4`, `weight_decay = 0.01`), `10%` linear warmup + cosine decay, `sections_per_update = 8`, `max_grad_norm = 1.0`, `bfloat16` autocast on CUDA.
   - Held-out fold `k` inference scores every sentence of the exact `MV-91`/`MV-94`/`MV-97` `5,208`-item set (`PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`), writing `oof_predictions.npz` + `fit_summary.json` (reporting train vs eval truncation counts separately without exact-length overcounting, and `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`).
3. **Pure-inference live latency benchmark (`LY-01`):**
   - Fold-0 checkpoint after explicitly calling `model.zero_grad(set_to_none=True)`, deleting `opt`, `loss_fn`, `epoch_examples`, and last-step GPU tensors, calling `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.reset_peak_memory_stats(device)` BEFORE benchmarking in `torch.no_grad()`.
   - `batch_size = 1`, `torch.cuda.synchronize()` around `_fwd_one` per section across all `246` multi-paragraph sections after `10` warmup sections, recording `timing_scope = "gpu_forward_pass_with_h2d_copy_after_pretokenization"`, `median_ms_per_section`, `p95_ms_per_section`, `mean_ms_per_section`, `share_sections_under_100ms`, and `peak_vram_mb` into `latency.json`.
4. **Offline evaluation (`evaluate`):**
   - Fail-closed 56-field parity check (`<= 1e-12`) on `fast_bge_centred_loo` (vs `mv91`/`mv94`/`mv97`), `slow_gemma_score` (vs `mv94`/`mv97`), `mv97_trained_modernbert_base` (vs `mv97`), and `mv97_hybrid_trained_bge_oof` (vs `mv97`).
   - Evaluates all `7` arms (`fast_bge_centred_loo`, `slow_gemma_score`, `mv97_trained_modernbert_base`, `mv97_hybrid_trained_bge_oof`, `mv84_init_modernbert_large`, strictly OOF 2-feature L2-logistic `hybrid_mv84_large_bge_oof`, and strictly OOF 3-feature L2-logistic `hybrid_mv84_large_mv97_bge_oof`, `lambda = 1.0`, `gtol = 1e-12`) and `14` paired deltas with `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOT_SEED = 99100`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `31` pinned upstream files (`mv84` 17 including 10 `fold-{0..4}/shared-s84001.{safetensors,json}`, `mv91` 1, `mv94` 3, `mv97` 2, `v3_units` 1, `v3_vectors` 2, `modernbert_large` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL, without calling `numpy.load`, and without loading model weights or safetensors (enforced by `test_step1_blindness_hashes_raw_bytes_only_and_forbids_np_load_or_json_parse`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `MV84_INIT_SEED = 84001`, `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `TRAIN_SEED = 99000 + fold` (`99000..99004`), `BOOT_SEED = 99100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `mv84_init_placement_g05_verdict`:
     - `rescues_placement_to_g05_bar`: any of `mv84_init_modernbert_large`, `hybrid_mv84_large_bge_oof`, `hybrid_mv84_large_mv97_bge_oof` clears `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv97_hybrid_and_gemma_below_g05_bar`: none clears the `G-05` bar, AND `hybrid_mv84_large_bge_oof` OR `hybrid_mv84_large_mv97_bge_oof` beats BOTH `mv97_hybrid_trained_bge_oof` AND `slow_gemma_score` on `delta_pr_auc` (`ci_lo > 0.0`).
     - `beats_mv97_hybrid_only_below_g05_bar`: not above, AND `hybrid_mv84_large_bge_oof` OR `hybrid_mv84_large_mv97_bge_oof` beats `mv97_hybrid_trained_bge_oof` on `delta_pr_auc` (`ci_lo > 0.0`).
     - `no_gain_over_mv97_hybrid`: otherwise.
  2. `mv84_init_standalone_vs_base_verdict`:
     - `mv84_large_beats_mv97_base_and_bge`: `mv84_init_modernbert_large` beats BOTH `mv97_trained_modernbert_base` AND `fast_bge_centred_loo` on `delta_pr_auc` (`ci_lo > 0.0`).
     - `mv84_large_beats_mv97_base_only`: not above, AND `mv84_init_modernbert_large` beats `mv97_trained_modernbert_base` on `delta_pr_auc` (`ci_lo > 0.0`).
     - `no_standalone_gain_over_mv97_base`: otherwise.
  3. `trained_latency_viability_verdict` (**strictly fail-closed raising `ValueError` on `None`/`NaN`/`inf`/`<= 0.0`/`bool`/non-numeric**):
     - `under_100ms_per_section`: finite `median_ms_per_section <= 100.0` (`> 0.0`).
     - `above_100ms_per_section`: finite `median_ms_per_section > 100.0`.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-99 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`89d3356d468e`) | `42ddedfaa7` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`75bf5214c75c`) | `23dcd5215f` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`0.214 s`) |
| Step 1 `freeze` + `verify-freeze` (initial) | `b44d482276` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `31` upstream raw-byte SHA-256s verified |
| Step 1 `A499-2` re-freeze + `verify-freeze` | `3cb5bd33aa` | `cpu:2` | 2 | 0 | `9` tests OK, `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `31` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-99 Step 1 private file (`/work/embed-write/output/moves/mv99-r313/`):**
  - `freeze.json`: `5c610cd67cdcd39376180eb6ecf08f6cc37399cee13222ce37ea666524dcf08f`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv84_init_misplacement_detector.json`: `0bda0a7dfbf107c074b3f5cbf487e60cb1753a505b2eef8c5232d5ff7bf7775e`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_trained_misplacement_detector.py`: `06ef8072616b3f68d2e8570cdc169d02aef1d8876c6109eb441f2b907ca09f3c`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv91`, `mv94`, `mv97`, `v3_units`, `v3_vectors`, `modernbert_large`):** all `31` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv84_init_misplacement_detector.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weights)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-99 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv84_init_misplacement_detector verify-freeze \
  --out /work/embed-write/output/moves/mv99-r313 \
  --record experiments/preregistration/d112_mv84_init_misplacement_detector.json

# 2. 5-fold doc-held-out MV-84-initialized ModernBERT-large self-supervised training + OOF inference + LY-01 latency benchmark (RTX 3090, $0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:16GB cpu:4" -e 45m -n "embed-write MV-99 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_mv84_init_misplacement_detector fit \
  --out /work/embed-write/output/moves/mv99-r313 \
  --record experiments/preregistration/d112_mv84_init_misplacement_detector.json

# 3. Offline evaluation (56-field parity check, OOF 2- & 3-feature logistic, cluster bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-99 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv84_init_misplacement_detector evaluate \
  --out /work/embed-write/output/moves/mv99-r313 \
  --record experiments/preregistration/d112_mv84_init_misplacement_detector.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv84_init_misplacement_detector.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero GPU fits, zero model weight loads, zero `safetensors` loads, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`fit`, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** `fit` trains `K = 1` seed per fold (`5` folds, `4` epochs, `moves_per_section_per_epoch = 4`, `batch_size = 1`, `sections_per_update = 8`, `max_length = 2048`, `bfloat16` autocast), explicitly calls `model.zero_grad(set_to_none=True)`, deletes `opt`, `loss_fn`, `epoch_examples`, and last-step GPU tensors, calls `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.reset_peak_memory_stats(device)` before `LY-01` pure-inference benchmarking so `peak_vram_mb` reflects inference-only VRAM, and frees `model, encoder` after each fold; truncated/empty sentences are masked via `valid_mask` and reported separately for train vs eval in `fit_summary.json` without exact-length overcounting.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
