# MV-98 · D-112 Self-Supervised Trained Section-Level Missing-Move Detector (`ModernBERT-base` `149M`, 5-Fold Doc-Held-Out CV): Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised missing-move detector discovery (Round 191, directly answering audited `MV-91`/`MV-93` `G-05` missing-move operational shortfalls & freezing a fresh RTX 3090 PyTorch run ahead per D-102) on `MV-91`/`MV-93`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim folds, plus `len_gated_ge8` `206`-section subset: `883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero GPU fits**, **zero model weight loads**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or `mv91`/`mv93` `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-98 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A498` (2026-12-16).
- **Module & tests:** `experiments/d112_trained_missing_move_detector.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_zero_doc_leakage`, `render_section_prose`, `pool_valid_tokens_numpy`, `generate_synthetic_deletion_views`, `measure_pure_inference_latency`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_trained_missing_move_detector.py` (`10` tests, `0` failed, `0` skipped; TDD red commit `92b2c74c67d51889d18395427f25c01c45e90173` under `gq` lease `8f38ffd8b1`, TDD green commit `aa0787ace98cf69b0bbddbdb9286fa77c079d77c` under `gq` lease `0e040afbd0`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_trained_missing_move_detector.json` (model/training/evaluation/latency specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `17` pinned upstream files across `6` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv98-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `gpu_fits_run = 0`, `model_weights_loaded = false`, `np_load_called = false`, `upstream_contents_read = false`, `mv91_results_parsed = false`, `mv93_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `8ce59ef94c` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-98 tests whether a fast-layer **`ModernBERT-base` (`149M`)** section-level missing-move detector — reading the full remaining section prose (`max_length = 2048`) and trained strictly on synthetic single-role move deletions generated ONLY from `fold != k` training documents (zero human labels, zero document leakage, 100% offline I9, `$0.00` USD) — and its strictly OOF 2-feature L2-logistic combination with `MV-91`/`MV-93`'s `hybrid_oof` (`hybrid_trained_cooc_oof`) operationally rescue `G-05` missing-move flagging (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`, `recall_at_1ff`, `pr_auc`) on `MV-91`/`MV-93`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` docs / `5` verbatim folds, plus `len_gated_ge8` `206`-section subset: `883` pos + `765` neg):

1. **Input representation & architecture:**
   - Full remaining section prose in reading order (after deleting all sentences of target role `r` for a deleted view, or full unperturbed section prose for a negative view), tokenized up to `max_length = 2048` with `ModernBERT-base` (`149M`, `bfloat16` autocast on CUDA), mean-pooled strictly over valid non-pad, non-special tokens (`attention_mask & ~special_tokens_mask`, avoiding any truncation-edge aliasing), followed by dropout (`0.10`) and a linear `768 -> 8` binary missing-move head (one independent logit per canonical substantive D-112 role).
   - 100% offline local weights at `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `local_files_only=True`, `use_kernels=False`, fail-closed on missing/mismatched keys).
2. **Self-supervised 5-fold doc-held-out training (`fit`):**
   - Strictly `fold != k` eligible sections (`2 <= |M(sec)| <= 7`) ONLY (`assert_zero_doc_leakage` fail-closed before every fold; `K = 1` seed per fold, `TRAIN_SEED = 98000 + fold`).
   - Uses `MV-84` OOF predicted role set `M(sec)` (exact same role set as `MV-91`/`MV-93` Part B, computed strictly on `fold != k`). For every eligible training section, generates: (i) every single-role deletion view `sec \ {r}` for `r in M(sec)` where `y_r = 1.0` and all other absent roles `r' not in M(sec)` have `y_{r'} = 0.0` (present roles masked out of the loss), and (ii) the unperturbed view `sec` where all absent roles `r' not in M(sec)` have `y_{r'} = 0.0` (present roles masked out of the loss).
   - Masked `BCEWithLogitsLoss` over absent roles only with per-role `pos_weight` computed strictly on `fold != k` training views and clamped to `[1.0, 10.0]` (fail-fast `RuntimeError` on non-finite step loss), `4` epochs, `AdamW` (`lr = 3e-5`, `weight_decay = 0.01`), `10%` linear warmup + linear decay, `sections_per_update = 8`, `max_grad_norm = 1.0`, `bfloat16` autocast on CUDA.
   - Held-out fold `k` inference scores every `(section, absent_role)` item of the exact `MV-91`/`MV-93` Part B `293`-section / `2,344`-pair denominator (for each deleted positive `(sec, r)`, score `sec \ {r}` and read `sigmoid(logit[r])`; for each unperturbed negative `(sec, r')`, score `sec` and read `sigmoid(logit[r'])`), writing `oof_predictions.npz` + `fit_summary.json` (reporting train vs eval truncated view counts separately).
3. **Pure-inference live latency benchmark (`LY-01`):**
   - Runs in pure inference mode (`model.eval()` + `torch.no_grad()` on fold-0 checkpoint) strictly AFTER freeing optimizer states, gradients, and last-step GPU tensors (`param.grad = None`, `del opt, pos_weight_t, ids_t, attn_t, spec_t, y_t, mask_t, logits, raw_bce, loss`, `gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.reset_peak_memory_stats(device)`), `batch_size = 1`, `torch.cuda.synchronize()` per section across all `293` eligible sections after `10` warmup sections, recording `median_ms_per_section` (`timing_scope = "gpu_forward_pass_with_h2d_copy_after_pretokenization"`), `p95_ms_per_section`, `mean_ms_per_section`, `share_sections_under_100ms`, and pure-inference `peak_vram_mb` into `latency.json`.
4. **Offline evaluation (`evaluate`):**
   - Fail-closed parity check (`<= 1e-12`) on `length_base_rate`, `mv84_move_cooc`, `bge_topic`, and `hybrid_oof` vs `mv91-r313/results.json` and `mv93-r313/results.json` (both full `293`-section denominator and `len_gated_ge8` `206`-section subset).
   - Evaluates `length_base_rate`, `mv84_move_cooc`, `bge_topic`, `hybrid_oof`, `trained_modernbert_base`, and strictly OOF 2-feature L2-logistic `hybrid_trained_cooc_oof` (`[hybrid_oof, trained_modernbert_base]`, fit strictly on `fold != k`, `lambda = 1.0`, `gtol = 1e-12`) on `precision_at_r50`, `recall_at_r50`, `unperturbed_ff_per_doc_at_r50`, `recall_at_1ff`, `precision_at_1ff`, `realized_ff_per_doc_at_1ff`, `pr_auc`, `roc_auc`, paired deltas vs `hybrid_oof` and `length_base_rate`, on BOTH full `293`-section primary denominator AND `len_gated_ge8` (`206`-section subset) + per-role breakdown across all `8` substantive roles, with `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOT_SEED = 98100`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files (`mv84` 7, `mv91` 1, `mv93` 1, `v3_units` 1, `v3_vectors` 2, `modernbert_base` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_forbids_np_load_and_json_parse`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `TRAIN_SEED = 98000 + fold` (`98000..98004`), `BOOT_SEED = 98100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `trained_missing_move_g05_verdict`:
     - `rescues_missing_move_to_g05_bar`: `trained_modernbert_base` OR `hybrid_trained_cooc_oof` achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0` AND beats `length_base_rate` on `pr_auc` (`ci_lo > 0.0`).
     - `beats_hybrid_oof_below_g05_bar`: neither clears the `G-05` bar, AND at least one of `{trained_modernbert_base, hybrid_trained_cooc_oof}` beats `hybrid_oof` on `delta_pr_auc` (`ci_lo > 0.0`) OR `delta_recall_at_1ff` (`ci_lo > 0.0`) without hurting the other (`ci_hi >= 0.0`).
     - `fails_to_beat_hybrid_oof`: otherwise.
  2. `hybrid_cooc_gain_verdict`:
     - `hybrid_beats_both_components`: `hybrid_trained_cooc_oof` beats BOTH `hybrid_oof` (`delta_pr_auc ci_lo > 0.0`) AND `trained_modernbert_base` (`delta_pr_auc ci_lo > 0.0`).
     - `trained_alone_sufficient`: not above, AND `trained_modernbert_base` beats `hybrid_oof` (`delta_pr_auc ci_lo > 0.0`) AND `hybrid_trained_cooc_oof` does not beat `trained_modernbert_base` (`delta_pr_auc ci_lo <= 0.0`).
     - `cooc_dominates_or_mixed`: otherwise.
  3. `trained_latency_viability_verdict` (**strictly fail-closed on `None`/`NaN`/`inf`/non-positive/bool**):
     - `under_100ms_per_section`: finite `median_ms_per_section <= 100.0` (`> 0.0`).
     - `above_100ms_per_section`: finite `median_ms_per_section > 100.0`.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-98 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`92b2c74c67d5`) | `8f38ffd8b1` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`aa0787ace98c`) | `0e040afbd0` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`1.315 s`) |
| Step 1 `freeze` + `verify-freeze` (re-freeze after B-1/N-1..N-3) | `8ce59ef94c` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, `files = ["freeze.json"]`, all `17` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-98 Step 1 private file (`/work/embed-write/output/moves/mv98-r313/`):**
  - `freeze.json`: `ed773a790624f80c0fa06b1e745dea282febfdee00fc9c341d4c0d26283bf3b7`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_trained_missing_move_detector.json`: `98257f7e0da1d7f85bcf5bc69d22b32bf2aee320ee2d456158aafe2bab70f18d`
  - `experiments/d112_trained_missing_move_detector.py`: `5c97c57def6e42ff4c462a8b633ab5d4469682f3c182aaaccbccddfac02b82a5`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv91`, `mv93`, `v3_units`, `v3_vectors`, `modernbert_base`):** all `17` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_trained_missing_move_detector.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weights)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-98 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_trained_missing_move_detector verify-freeze \
  --out /work/embed-write/output/moves/mv98-r313 \
  --record experiments/preregistration/d112_trained_missing_move_detector.json

# 2. 5-fold doc-held-out ModernBERT-base self-supervised training + OOF inference + LY-01 latency benchmark (RTX 3090, $0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:12GB cpu:4" -e 30m -n "embed-write MV-98 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_trained_missing_move_detector fit \
  --out /work/embed-write/output/moves/mv98-r313 \
  --record experiments/preregistration/d112_trained_missing_move_detector.json

# 3. Offline evaluation (parity check, OOF 2-feature logistic, cluster bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-98 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_trained_missing_move_detector evaluate \
  --out /work/embed-write/output/moves/mv98-r313 \
  --record experiments/preregistration/d112_trained_missing_move_detector.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_trained_missing_move_detector.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero GPU fits, zero model weight loads, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`fit`, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** `fit` trains `K = 1` seed per fold (`5` folds, `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `max_length = 2048`, `bfloat16` autocast), frees `opt`, `pos_weight_t`, all gradients, and last-step GPU tensor bindings (`param.grad = None; del opt, pos_weight_t, ids_t, attn_t, spec_t, y_t, mask_t, logits, raw_bce, loss; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)`) immediately after training before `model.eval()` and `LY-01` so `peak_vram_mb` reflects pure inference VRAM, and frees `model, encoder` after each fold; any views truncated at `max_length = 2048` are reported separately for train vs eval in `fit_summary.json` (`n_train_truncated_views`, `n_eval_truncated_views`).
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
