# MV-101 · D-112 Move-Initialized `ModernBERT-large` (`MV-84` `395M`, Long-Context `max_length = 4096`, Unweighted BCE + Per-Role OOF Calibration) Section-Level Missing-Move Detector: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised missing-move detector discovery (Round 201, directly transferring audited `MV-99`'s `MV-84`-initialized `ModernBERT-large` breakthrough to `MV-98`'s missing-move task while fixing `MV-98`'s `pos_weight` cross-role calibration distortion and `max_length = 2048` truncation, and freezing ahead per D-102) on `MV-91`/`MV-93`/`MV-98`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim folds, plus `len_gated_ge8` `206`-section subset: `883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero GPU fits**, **zero model weight loads**, **zero `safetensors` loads**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or `mv91`/`mv93`/`mv98` `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-101 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A505` (2026-12-17).
- **Module & tests:** `experiments/d112_mv84_init_missing_move_detector.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_zero_doc_leakage`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, `render_section_prose`, `pool_valid_tokens_numpy`, `generate_synthetic_deletion_views`, `measure_pure_inference_latency`, `fit_per_role_platt_oof`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_mv84_init_missing_move_detector.py` (`8` tests, `0` failed, `0` skipped; TDD red commit `c22d87c3d9486ac0362b09ca0567c6e99873e72a` under `gq` lease `51ed8730e6`, TDD green commit `274259366140e1462270b4bfb30b2922c4ed1a77` under `gq` lease `fa1c7a7b7a`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv84_init_missing_move_detector.json` (model/training/evaluation/latency specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `29` pinned upstream files across `7` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv101-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `gpu_fits_run = 0`, `model_weights_loaded = false`, `np_load_called = false`, `upstream_contents_read = false`, `mv91_results_parsed = false`, `mv93_results_parsed = false`, `mv98_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `dcc7631afb` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-101 tests whether initializing the self-supervised section-level missing-move detector directly from **`MV-84`'s doc-matched `fold-{k}/shared-s84001` move-trained `ModernBERT-large` (`395M`) backbone** (trained strictly on `fold != k` only — zero document leakage across all `24` docs / `5` verbatim folds, zero human labels, 100% offline I9, `$0.00` USD) with long-context `max_length = 4096` and **unweighted BCE (`pos_weight = 1.0`)** — along with strictly OOF per-role Platt calibration (`mv84_init_missing_large_cal_oof`), OOF 2-feature fusion with `hybrid_oof` (`hybrid_mv84_large_cooc_oof`), and OOF 3-feature fusion with `hybrid_oof` + `MV-98` (`hybrid_mv84_large_mv98_cooc_oof`) — operationally rescue `G-05` missing-move flagging (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`) or decisively beat audited `MV-98` and `hybrid_oof` on `MV-91`/`MV-93`/`MV-98`'s exact `293`-section / `2,344`-pair `full_denominator` (`1,121` deleted positives + `1,223` naturally absent negatives) and `206`-section / `1,648`-pair `len_gated_ge8` subset (`883` pos + `765` neg):

1. **Move-initialized architecture & checkpoint-loader safety:**
   - Per fold `k`, initializes `ModernBERT-large` (`395M`, `hidden_size = 1024`) encoder weights strictly from `mv84-r313/fold-{k}/shared-s84001.safetensors` after fail-closed verification of exact full-corpus 24-doc fold-map identity (`fold_of_doc == mv84/table_compat.jsonl`), that active eligible `train_docs` and `val_docs` are non-empty, disjoint, and subsets of the corresponding MV-84 fold-`k` splits with zero cross-fold leakage (`assert_mv84_fold_match`, guarding against MV-99's B-1 zero-eligible-section doc bug), and that `shared-s84001.json` matches `fold == k`, `arm == "shared"`, `seed == 84001`, `plan_sha256`, and `weights_sha256`.
   - `extract_mv84_encoder_state_dict` extracts `encoder.*` keys (stripping `encoder.`), ignores strictly the `20` `heads.*` multi-task classification head keys, rejects any unknown prefix, and asserts `missing == []` and `unexpected == []` before `encoder.load_state_dict(enc_state, strict=True)`.
   - Attaches a fresh linear `1024 -> 8` binary missing-move head over valid non-pad, non-special token mean pooling (`attention_mask & ~special_tokens_mask`, `max_length = 4096`, `dropout = 0.10`, 100% offline local `ModernBERT-large` files at `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`).
2. **Self-supervised 5-fold doc-held-out training (`fit`):**
   - Reuses `MV-98`'s verified section-deletion view builder (`render_section_prose`, `generate_synthetic_deletion_views`, skipping unannotated context sentences and guaranteeing `0` leaked role-`r` sentences on positive deletions or naturally absent negatives) strictly on `fold != k` eligible sections (`2 <= |M(sec)| <= 7`, `K = 1` seed per fold, `TRAIN_SEED = 101000 + fold`).
   - Enables `model.gradient_checkpointing_enable()` during training for `max_length = 4096` VRAM safety; trains `4` epochs with `batch_size = 1`, `sections_per_update = 8`, `AdamW` (`lr = 3e-5`, `weight_decay = 0.01`), `10%` linear warmup + linear decay, `max_grad_norm = 1.0`, `bfloat16` autocast on CUDA, and **unweighted masked BCE (`pos_weight = 1.0`)** over absent roles only so logits preserve cross-role base-rate calibration.
   - Disables gradient checkpointing (`model.gradient_checkpointing_disable()`), clears gradients, frees optimizer and last-step GPU tensors, and calls `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.reset_peak_memory_stats(device)` before held-out fold `k` inference and `LY-01` latency benchmarking.
   - Records `zero_doc_leakage_verified = true` and `mv84_fold_doc_match_verified = true` in `fit_summary.json` (both enforced fail-closed in `evaluate()`).
3. **Pure-inference live latency benchmark (`LY-01`):**
   - Fold-0 checkpoint in `model.eval()` + `torch.no_grad()` with `gradient_checkpointing` disabled, `batch_size = 1`, `max_length = 4096`, `bfloat16`, `torch.cuda.synchronize()` per section across all `293` eligible sections after `10` warmup sections, recording `median_ms_per_section`, `p95_ms_per_section`, `mean_ms_per_section`, `share_sections_under_100ms`, and pure-inference `peak_vram_mb` into `latency.json`.
4. **Offline evaluation (`evaluate`):**
   - Fail-closed 184-field parity check (`<= 1e-12`) on all `6` baseline arms (`length_base_rate`, `mv84_move_cooc`, `bge_topic`, `hybrid_oof`, `mv98_trained_modernbert_base`, `mv98_hybrid_trained_cooc_oof`) against pinned `mv91-r313/results.json`, `mv93-r313/results.json`, and `mv98-r313/results.json` across both `full_denominator` and `len_gated_ge8`.
   - Evaluates all `10` arms (`6` baselines + `mv84_init_missing_large`, strictly OOF per-role Platt-calibrated `mv84_init_missing_large_cal_oof`, strictly OOF 2-feature L2-logistic `hybrid_mv84_large_cooc_oof`, and strictly OOF 3-feature L2-logistic `hybrid_mv84_large_mv98_cooc_oof`, `lambda = 1.0`, `gtol = 1e-12`), paired deltas vs `length_base_rate`, `hybrid_oof`, `mv98_trained_modernbert_base`, and `mv98_hybrid_trained_cooc_oof`, per-role breakdown across all `8` substantive roles, `len_gated_ge8` G-05 diagnostics, and IRLS convergence diagnostics, with `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOT_SEED = 101100`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `29` pinned upstream files (`mv84` 17 including 10 `fold-{0..4}/shared-s84001.{safetensors,json}`, `mv91` 1, `mv93` 1, `mv98` 2, `v3_units` 1, `v3_vectors` 2, `modernbert_large` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL, without calling `numpy.load`, and without loading model weights or safetensors (enforced by `test_step1_blindness_raw_byte_hashes_only_forbids_np_load_and_weight_load`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `MV84_INIT_SEED = 84001`, `TRAIN_SEED = 101000 + fold` (`101000..101004`), `BOOT_SEED = 101100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `mv84_init_missing_g05_verdict`:
     - `rescues_missing_move_to_g05_bar`: any of the `4` MV-101 arms clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0` on `full_denominator` (with `len_gated_ge8` G-05 status also reported in diagnostics).
     - `beats_mv98_hybrid_below_g05_bar`: else if any MV-101 arm achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs BOTH `mv98_hybrid_trained_cooc_oof` AND `hybrid_oof` on `full_denominator`.
     - `beats_hybrid_oof_only_below_g05_bar`: else if any MV-101 arm achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_oof` on `full_denominator`.
     - `fails_to_beat_hybrid_oof`: otherwise.
  2. `mv84_init_missing_standalone_verdict`:
     - `mv84_large_beats_mv98_base_and_cooc`: either `mv84_init_missing_large` or `mv84_init_missing_large_cal_oof` achieves `delta_pr_auc.ci_lo > 0.0` vs BOTH `mv98_trained_modernbert_base` AND `hybrid_oof` on `full_denominator`.
     - `mv84_large_beats_mv98_base_only`: else if either achieves `delta_pr_auc.ci_lo > 0.0` vs `mv98_trained_modernbert_base` on `full_denominator`.
     - `no_standalone_gain_over_mv98_base`: otherwise.
  3. `trained_latency_viability_verdict` (**strictly fail-closed raising `ValueError` on `None`/`NaN`/`inf`/`<= 0.0`/`bool`/non-numeric**):
     - `under_100ms_per_section`: finite `median_ms_per_section <= 100.0` (`> 0.0`).
     - `above_100ms_per_section`: finite `median_ms_per_section > 100.0`.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-101 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`c22d87c3d948`) | `51ed8730e6` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`274259366140`) | `fa1c7a7b7a` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`2.094 s`) |
| Step 1 `freeze` + `verify-freeze` | `dcc7631afb` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `29` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-101 Step 1 private file (`/work/embed-write/output/moves/mv101-r313/`):**
  - `freeze.json`: `042768ad02ca2f1ac59f387db61ecb43b5c81e33c959c4590d2a9623097a404a`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv84_init_missing_move_detector.json`: `6169387beb7e8b44bfad74d1697f9617d74a8a1854cd2d9648b7c12b93b4e23c`
  - `experiments/d112_mv84_init_missing_move_detector.py`: `8c6bff62fb31fc331950065e1b0e01f61189edc0a16833d3027327529cae0b77`
  - `experiments/d112_trained_missing_move_detector.py`: `5c97c57def6e42ff4c462a8b633ab5d4469682f3c182aaaccbccddfac02b82a5`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv91`, `mv93`, `mv98`, `v3_units`, `v3_vectors`, `modernbert_large`):** all `29` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv84_init_missing_move_detector.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weights)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-101 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv84_init_missing_move_detector verify-freeze \
  --out /work/embed-write/output/moves/mv101-r313 \
  --record experiments/preregistration/d112_mv84_init_missing_move_detector.json

# 2. 5-fold doc-held-out MV-84-initialized ModernBERT-large (4096, unweighted BCE) + OOF + LY-01 latency (RTX 3090, $0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:16GB cpu:4" -e 45m -n "embed-write MV-101 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_mv84_init_missing_move_detector fit \
  --out /work/embed-write/output/moves/mv101-r313 \
  --record experiments/preregistration/d112_mv84_init_missing_move_detector.json

# 3. Offline evaluation (184-field parity check, per-role OOF Platt, OOF 2- & 3-feature logistic, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-101 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv84_init_missing_move_detector evaluate \
  --out /work/embed-write/output/moves/mv101-r313 \
  --record experiments/preregistration/d112_mv84_init_missing_move_detector.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv84_init_missing_move_detector.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero GPU fits, zero model weight loads, zero `safetensors` loads, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`fit`, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** `fit` trains `K = 1` seed per fold (`5` folds, `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `max_length = 4096`, `bfloat16` autocast, `pos_weight = 1.0`), enables `gradient_checkpointing` during training, disables it and frees optimizer/grad/tensor references (`model.gradient_checkpointing_disable()`, `model.zero_grad(set_to_none=True)`, `del opt, ...`, `gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.reset_peak_memory_stats(device)`) before eval and `LY-01` pure-inference benchmarking so `peak_vram_mb` reflects inference-only VRAM, and frees `model, encoder` after each fold; train vs eval truncated views are reported separately in `fit_summary.json`.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
