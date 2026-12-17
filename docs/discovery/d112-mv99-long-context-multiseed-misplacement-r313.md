# MV-102 · D-112 Long-Context Zero-Truncation (`max_length = 4096` + Overlapping Paragraph-Aligned Windowing) & Multi-Seed (`K = 3` `MV-84` Seeds `s84001..s84003`) Move-Initialized `ModernBERT-large` Cross-Paragraph Misplacement Detector: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised placement-detector discovery (Round 201, directly closing audited `MV-99`'s `25.2%` [`1,314/5,208`] `max_length = 2048` eval truncation loss and single-seed variance while stocking a second RTX 3090 PyTorch run ahead per D-102) on `MV-91`/`MV-94`/`MV-97`/`MV-99`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery documents / `5` verbatim folds). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero GPU fits**, **zero model weight loads**, **zero `safetensors` loads**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or `mv91`/`mv94`/`mv97`/`mv99` `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-102 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A506` (2026-12-17).
- **Module & tests:** `experiments/d112_mv99_long_context_multiseed_misplacement.py` (`verify_inputs`, `freeze`, `verify_freeze`, `format_paragraph_slice_with_spans`, `build_section_windows`, `aggregate_window_logits`, `assert_zero_doc_leakage`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_mv99_long_context_multiseed_misplacement.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `48aaef6d8f7ca882d34ae8f1cf3bd3046f1736a4` under `gq` lease `817b7811ed`, TDD green commit `ca4d63d9b18e6f176cafae325cb6a011feb8cd95` under `gq` lease `ba98ec152f`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json` (model/training/evaluation/latency specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `53` pinned upstream files across `8` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv102-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `gpu_fits_run = 0`, `model_weights_loaded = false`, `np_load_called = false`, `upstream_contents_read = false`, `mv91_results_parsed = false`, `mv94_results_parsed = false`, `mv97_results_parsed = false`, `mv99_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `4411020df3` (`cpu:2`, thread cap `2`, `33s`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-102 directly closes audited `MV-99`'s `25.2%` (`1,314/5,208`) `max_length = 2048` eval truncation loss and single-seed variance by combining **long-context zero-truncation windowing (`MAX_LENGTH = 4096` + deterministic overlapping paragraph-aligned windowing, `n_eval_truncated_sentences == 0`)** with **multi-seed `MV-84` initialization (`K = 3` seeds `84001`, `84002`, `84003` per fold)** on `MV-91`/`MV-94`/`MV-97`/`MV-99`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds, `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`):

1. **Deterministic Overlapping Paragraph-Aligned Windowing (`MAX_LENGTH = 4096`, `n_eval_truncated_sentences == 0`):**
   - Preserves exact `[P1] ... [P2] ...` paragraph-boundary markers matching `MV-97`/`MV-99`.
   - Short/medium sections (`<= 4,096` tokens) encode in a single forward pass (`n_windows = 1`, zero overhead).
   - Long sections (`> 4,096` tokens) deterministically partition paragraphs into contiguous windows each `<= 4,096` tokens with `1`-paragraph overlap between consecutive windows; if a single paragraph alone exceeds `4,096` tokens, it falls back deterministically to contiguous sentence windows with `1`-sentence overlap so NO sentence is ever dropped or truncated (failing closed if any single sentence alone exceeds `4,096` tokens).
   - During inference/evaluation, every window covering a section is run and each sentence's raw logit is averaged across all windows in which it is fully present (`aggregate_window_logits`), guaranteeing `n_eval_truncated_sentences == 0` (asserted fail-closed in `fit()` and enforced fail-closed in `evaluate()`).
   - During training, windowed sections backpropagate per window (`loss / (len(batch) * len(windows))`) with `encoder.gradient_checkpointing_enable()` and `bfloat16` autocast (disabled before inference and `LY-01`), keeping peak VRAM safely `<= 16 GB` on an RTX 3090 (`claim = gpu.3090:18GB cpu:4`).
2. **Multi-Seed `MV-84` Initialization & Fold Alignment (`K = 3` seeds `MV84_INIT_SEEDS = (84001, 84002, 84003)`):**
   - Per fold `k in 0..4` and seed index `s_idx in 0..2` (`train_seed = 102000 + s_idx * 10 + k`), verifies `mv84-r313/fold-{k}/shared-s{mv84_seed}.json` (`fold == k`, `arm == "shared"`, `seed == mv84_seed`, `plan_sha256`, `weights_sha256`) and full 24-doc fold alignment (`assert_mv84_fold_match`), ignores strictly the `20` `heads.*` keys, and loads all `170` encoder keys with `strict=True` into local `ModernBERT-large` (`/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, 100% offline I9).
   - Trains `EPOCHS = 4`, `MOVES_PER_SECTION_PER_EPOCH = 2` per seed (`3 × 2 = 6` synthetic swaps/section/epoch across the 3-seed ensemble, `lr = 3e-5`, `weight_decay = 0.01`, `warmup_frac = 0.1`, `pos_weight_max = 20.0`, `sections_per_update = 8`, `max_grad_norm = 1.0`).
   - Saves per-seed OOF logits `(3, 5208)`, per-seed probabilities, ensemble mean logits `(5208,)`, ensemble probabilities `sigmoid(mean_logit)`, `eval_section_n_windows`, and `eval_section_exceeded_2048` into `oof_predictions.npz`, and records `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `n_eval_truncated_sentences = 0`, `n_eval_windowed_sections`, and per-(fold, seed) stats in `fit_summary.json`.
3. **`LY-01` Pure-Inference Latency Benchmark (`latency.json`):**
   - Frees optimizer, disables gradient checkpointing, resets CUDA peak memory stats, and benchmarks fold-0 checkpoints across all `246` eligible sections using the exact windowed forward path (`n_warmup = 10`, `batch_size = 1`, `bfloat16`) for both single-seed `K = 1` (`s84001`) and sequential `K = 3` (`s84001..s84003`), recording `k1_*`, `k3_*`, and pure-inference `peak_vram_mb`.
4. **Offline Evaluation (`evaluate`, `boot_seed = 102100`, `2,000` whole-document cluster bootstrap draws across `24` docs):**
   - Fail-closed parity check (`<= 1e-12`) on all `7` baseline arms against pinned `mv91`, `mv94`, `mv97`, and `mv99` `results.json`.
   - Evaluates all `11` arms (`7` parity-checked baselines + `mv102_longctx_large_s1`, `mv102_longctx_large_ens3`, strictly OOF 2-feature L2-logistic `hybrid_mv102_bge_oof`, and strictly OOF 3-feature L2-logistic `hybrid_mv102_mv97_bge_oof`, `lambda = 1.0`, `gtol = 1e-12`), paired deltas, and a stratified diagnostic comparing `MV-99` vs `MV-102` on sections `> 2048` tokens (previously truncated in `MV-99`) vs `<= 2048` tokens.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `53` pinned upstream files (`mv84` 37 including all 30 `fold-{0..4}/shared-s{84001,84002,84003}.{safetensors,json}`, `mv91` 1, `mv94` 3, `mv97` 2, `mv99` 2, `v3_units` 1, `v3_vectors` 2, `modernbert_large` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL, without calling `numpy.load`, and without loading model weights or safetensors (enforced by `test_step1_blindness_hashes_raw_bytes_only_and_forbids_np_load_or_json_parse`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `MV84_INIT_SEEDS = (84001, 84002, 84003)`, `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `train_seed = 102000 + s_idx * 10 + fold` (`102000..102004`, `102010..102014`, `102020..102024`), `BOOT_SEED = 102100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `mv102_placement_g05_verdict`:
     - `rescues_placement_to_g05_bar`: any of the `4` `MV-102` arms clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv99_hybrid_below_g05_bar`: else if any of the `4` `MV-102` arms achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `mv99_hybrid_mv84_large_mv97_bge_oof`.
     - `no_gain_over_mv99_hybrid`: otherwise.
  2. `mv102_longctx_multiseed_verdict`:
     - `longctx_and_multiseed_both_help`: `mv102_longctx_large_s1 - mv99_mv84_init_modernbert_large` has `delta_pr_auc.ci_lo > 0.0` AND `mv102_longctx_large_ens3 - mv102_longctx_large_s1` has `delta_pr_auc.ci_lo > 0.0`.
     - `longctx_or_multiseed_helps_alone`: else if `mv102_longctx_large_ens3 - mv99_mv84_init_modernbert_large` has `delta_pr_auc.ci_lo > 0.0` OR `mv102_longctx_large_s1 - mv99_mv84_init_modernbert_large` has `delta_pr_auc.ci_lo > 0.0`.
     - `no_gain_over_mv99_standalone`: otherwise.
  3. `trained_latency_viability_verdict` (**strictly fail-closed raising `ValueError` on `None`/`NaN`/`inf`/`<= 0.0`/`bool`/non-numeric for BOTH `k1_median_ms_per_section` and `k3_median_ms_per_section`**):
     - `under_100ms_k1_and_k3`: both `k1_median_ms_per_section <= 100.0` AND `k3_median_ms_per_section <= 100.0`.
     - `under_100ms_k1_only`: `k1_median_ms_per_section <= 100.0 < k3_median_ms_per_section`.
     - `above_100ms_per_section`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-102 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`48aaef6d8f7c`) | `817b7811ed` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`ca4d63d9b18e`) | `ba98ec152f` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`0.444 s`) |
| Step 1 `freeze` + `verify-freeze` | `4411020df3` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `53` upstream raw-byte SHA-256s verified (`33 s`) |

## Pinned Hashes (sha256)

- **MV-102 Step 1 private file (`/work/embed-write/output/moves/mv102-r313/`):**
  - `freeze.json`: `83117caf07e36226ebd72ad7a34139a22134b02f03cee6b3a5f21b267d3e71a0`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json`: `809ef09092a7e163d73c4d49667fc0e5eafb232004a7d65621627e8bfc6320f0`
  - `experiments/d112_mv99_long_context_multiseed_misplacement.py`: `65312be4fa6a6fa33e9eb03c83440e333260fc5e17cf92895c4cb7b33df5c103`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_trained_misplacement_detector.py`: `06ef8072616b3f68d2e8570cdc169d02aef1d8876c6109eb441f2b907ca09f3c`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv91`, `mv94`, `mv97`, `mv99`, `v3_units`, `v3_vectors`, `modernbert_large`):** all `53` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weights)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-102 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_long_context_multiseed_misplacement verify-freeze \
  --out /work/embed-write/output/moves/mv102-r313 \
  --record experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json

# 2. 5-fold × 3-seed doc-held-out long-context zero-truncation training + OOF inference + LY-01 latency (RTX 3090, $0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:18GB cpu:4" -e 120m -n "embed-write MV-102 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_mv99_long_context_multiseed_misplacement fit \
  --out /work/embed-write/output/moves/mv102-r313 \
  --record experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json

# 3. Offline evaluation (parity check, OOF 2- & 3-feature logistic, stratified >2048 diagnostic, cluster bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-102 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_long_context_multiseed_misplacement evaluate \
  --out /work/embed-write/output/moves/mv102-r313 \
  --record experiments/preregistration/d112_mv99_long_context_multiseed_misplacement.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv99_long_context_multiseed_misplacement.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero GPU fits, zero model weight loads, zero `safetensors` loads, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`fit`, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** `fit` trains `K = 3` seeds per fold (`5` folds × `3` seeds = `15` fits, `4` epochs, `moves_per_section_per_epoch = 2`, `batch_size = 1`, `sections_per_update = 8`, `max_length = 4096` with deterministic overlapping paragraph-aligned windowing, `gradient_checkpointing_enable()` during training, `bfloat16` autocast), backpropagating per window to bound peak VRAM `<= 16 GB` on an RTX 3090 (`claim = gpu.3090:18GB cpu:4`). Before inference and `LY-01`, it explicitly calls `model.zero_grad(set_to_none=True)`, disables gradient checkpointing, deletes `opt`, `loss_fn`, and `epoch_examples`, calls `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.reset_peak_memory_stats(device)` so `peak_vram_mb` reflects pure inference only, and guarantees `n_eval_truncated_sentences == 0`.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
