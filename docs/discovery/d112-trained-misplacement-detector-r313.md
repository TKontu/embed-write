# MV-97 · D-112 Self-Supervised Trained Cross-Paragraph Misplacement Detector (`ModernBERT-base` `149M`, 5-Fold Doc-Held-Out CV): Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised placement-detector discovery (Round 187, directly answering audited `MV-91`/`MV-93`/`MV-94` `G-05` placement shortfalls & stocking RTX 3090 PyTorch per D-102) on `MV-91`/`MV-93`/`MV-94`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery documents / `5` verbatim folds). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero GPU fits**, **zero model weight loads**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or `mv91`/`mv94` `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-97 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A494` (2026-12-16).
- **Module & tests:** `experiments/d112_trained_misplacement_detector.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_zero_doc_leakage`, `format_section_with_spans`, `map_char_spans_to_token_spans`, `pool_sentence_spans_numpy`, `generate_synthetic_training_examples`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_trained_misplacement_detector.py` (`9` tests, `0` failed, `0` skipped; TDD red commit `22c85da200eb3be322b8d1d069533e2061482d5d` under `gq` lease `a120f210f2`, TDD green commit `a50451bd60a2186cfad42512ee8787045bf51bb9` under `gq` lease `ba0b90ab8f`, D-034 review repair pass `A494-2` verified under `gq` lease `e32ff76559`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_trained_misplacement_detector.json` (model/training/evaluation/latency specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `17` pinned upstream files across `6` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv97-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `gpu_fits_run = 0`, `model_weights_loaded = false`, `np_load_called = false`, `upstream_contents_read = false`, `mv91_results_parsed = false`, `mv94_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `5aef855c62` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-97 tests whether a fast-layer **`ModernBERT-base` (`149M`)** cross-paragraph coherence/misplacement detector — trained strictly on synthetic planted cross-paragraph swaps generated ONLY from `fold != k` training documents (zero human labels, zero document leakage, 100% offline I9, `$0.00` USD) — and its strictly OOF 2-feature L2-logistic combination with `bge_centred_loo` (`hybrid_trained_bge_oof`) operationally rescue `G-05` placement (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`, `recall_at_1ff`) on `MV-91`/`MV-93`/`MV-94`'s exact `5,208`-item denominator (`246` planted positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds):

1. **Input representation & architecture:**
   - Full multi-paragraph section formatted with explicit paragraph markers (`[P1] ... [P2] ...`), mapping exact sentence character spans to token spans (`max_length = 2048`), mean-pooling `ModernBERT-base` (`768`-d) token hidden states per sentence, followed by dropout (`0.10`) and a single linear binary misplacement head (`768 -> 1` logit per sentence).
   - 100% offline local weights at `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `local_files_only=True`, `use_kernels=False`, fail-closed on missing/mismatched keys).
2. **Self-supervised 5-fold doc-held-out training (`fit`):**
   - Strictly `fold != k` multi-paragraph sections ONLY (`assert_zero_doc_leakage` fail-closed before every fold; `K = 1` seed per fold, `TRAIN_SEED = 97000 + fold`).
   - `4` epochs per fold, generating `2` deterministic seeded synthetic cross-paragraph swaps per multi-paragraph section per epoch (same cross-paragraph swap rules as `MV-91`/`MV-94`) plus `1` unperturbed view per section per epoch so the detector learns both misplacement detection and low false-flag rate on unperturbed prose.
   - `BCEWithLogitsLoss` with positive class weight `n_neg / n_pos` computed strictly on `fold != k` training examples (clamped to `[1.0, 20.0]`), evaluated strictly on non-empty/untruncated sentences via `valid_mask` (with fail-fast `RuntimeError` on non-finite step loss), `AdamW` (`lr = 3e-5`, `weight_decay = 0.01`), `10%` linear warmup + linear decay, `sections_per_update = 8`, `max_grad_norm = 1.0`, `bfloat16` autocast on CUDA.
   - Held-out fold `k` inference scores every sentence of the exact `MV-91`/`MV-94` `5,208`-item set (`PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`), writing `oof_predictions.npz` + `fit_summary.json` (reporting train vs eval truncation counts separately).
3. **Live latency benchmark (`LY-01`):**
   - Fold-0 checkpoint (after freeing `AdamW` optimizer states and resetting CUDA peak memory stats before `model.eval()` so `peak_vram_mb` measures inference-only VRAM), `batch_size = 1`, `torch.cuda.synchronize()` per section across all `246` multi-paragraph sections after `10` warmup sections, recording `median_ms_per_section` (measuring GPU forward-pass latency after pre-tokenization and host-to-device copy; `timing_scope = "gpu_forward_pass_after_pretokenization_and_h2d_copy"`), `p95_ms_per_section`, `mean_ms_per_section`, `share_sections_under_100ms`, and `peak_vram_mb` into `latency.json`.
4. **Offline evaluation (`evaluate`):**
   - Fail-closed parity check (`<= 1e-12`) on `fast_bge_centred_loo` vs `mv91-r313/results.json` and `mv94-r313/results.json`, and `slow_gemma_score` vs `mv94-r313/results.json`.
   - Evaluates `fast_bge_centred_loo`, `slow_gemma_score`, `trained_modernbert_base`, and strictly OOF 2-feature L2-logistic `hybrid_trained_bge_oof` (`[bge_centred_loo, trained_modernbert_base]`, `fold != k`, `lambda = 1.0`, `gtol = 1e-12`) on `precision_at_r50`, `recall_at_r50`, `unperturbed_ff_per_doc_at_r50`, `recall_at_1ff`, `precision_at_1ff`, `realized_ff_per_doc_at_1ff`, `pr_auc`, `roc_auc`, and paired deltas vs `fast_bge_centred_loo`, `slow_gemma_score`, and `trained_modernbert_base`, with `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOT_SEED = 97100`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files (`mv84` 5, `mv91` 1, `mv94` 3, `v3_units` 1, `v3_vectors` 2, `modernbert_base` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_hashes_raw_bytes_only_and_forbids_np_load_or_json_parse`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `TRAIN_SEED = 97000 + fold` (`97000..97004`), `BOOT_SEED = 97100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `trained_placement_g05_verdict`:
     - `rescues_placement_to_g05_bar`: `trained_modernbert_base` OR `hybrid_trained_bge_oof` achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_bge_and_gemma_below_g05_bar`: neither clears the `G-05` bar, AND at least one of `{trained_modernbert_base, hybrid_trained_bge_oof}` beats BOTH `fast_bge_centred_loo` and `slow_gemma_score` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`).
     - `beats_bge_only_below_g05_bar`: not above, AND at least one of `{trained_modernbert_base, hybrid_trained_bge_oof}` beats `fast_bge_centred_loo` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`).
     - `fails_to_beat_bge`: otherwise.
  2. `hybrid_bge_gain_verdict`:
     - `hybrid_beats_both_components`: `hybrid_trained_bge_oof` beats BOTH `fast_bge_centred_loo` (`delta_pr_auc ci_lo > 0.0`) AND `trained_modernbert_base` (`delta_pr_auc ci_lo > 0.0`).
     - `trained_alone_sufficient`: not above, AND `trained_modernbert_base` beats `fast_bge_centred_loo` (`delta_pr_auc ci_lo > 0.0`).
     - `bge_dominates_or_mixed`: otherwise.
  3. `trained_latency_viability_verdict` (**strictly fail-closed on `None`/`NaN`/non-positive**):
     - `under_100ms_per_section`: finite `median_ms_per_section <= 100.0` (`> 0.0`).
     - `above_100ms_per_section`: finite `median_ms_per_section > 100.0`.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-97 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`22c85da200eb`) | `a120f210f2` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`a50451bd60a2`) | `ba0b90ab8f` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`0.101 s`) |
| Step 1 `freeze` (initial) | `76f3937f09` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` (initial) | `b4a0b784b9` | `cpu:2` | 2 | 0 | `ok = true`, `files = ["freeze.json"]`, all `17` upstream raw-byte SHA-256s verified |
| Repair `A494-2` unit tests | `e32ff76559` | `cpu:2` | 2 | 0 | `9` tests OK, `0` failed, `0` skipped (`0.125 s`) |
| Step 1 `freeze` + `verify-freeze` (`A494-2`) | `5aef855c62` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, `files = ["freeze.json"]`, all `17` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-97 Step 1 private file (`/work/embed-write/output/moves/mv97-r313/`):**
  - `freeze.json`: `9b2bbf16eeed3d6eb13077cc498de75facf95f28ead986d36b61ed6dcecfce37`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_trained_misplacement_detector.json`: `adef0693e4d5fb7c420650ce865762922a5c162206fca534cba2c1aeef43c82d`
  - `experiments/d112_trained_misplacement_detector.py`: `06ef8072616b3f68d2e8570cdc169d02aef1d8876c6109eb441f2b907ca09f3c`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv91`, `mv94`, `v3_units`, `v3_vectors`, `modernbert_base`):** all `17` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_trained_misplacement_detector.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weights)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-97 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_trained_misplacement_detector verify-freeze \
  --out /work/embed-write/output/moves/mv97-r313 \
  --record experiments/preregistration/d112_trained_misplacement_detector.json

# 2. 5-fold doc-held-out ModernBERT-base self-supervised training + OOF inference + LY-01 latency benchmark (RTX 3090, $0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:12GB cpu:4" -e 30m -n "embed-write MV-97 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_trained_misplacement_detector fit \
  --out /work/embed-write/output/moves/mv97-r313 \
  --record experiments/preregistration/d112_trained_misplacement_detector.json

# 3. Offline evaluation (parity check, OOF 2-feature logistic, cluster bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-97 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_trained_misplacement_detector evaluate \
  --out /work/embed-write/output/moves/mv97-r313 \
  --record experiments/preregistration/d112_trained_misplacement_detector.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_trained_misplacement_detector.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero GPU fits, zero model weight loads, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`fit`, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** `fit` trains `K = 1` seed per fold (`5` folds, `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `max_length = 2048`, `bfloat16` autocast), frees `opt` (`del opt; gc.collect(); torch.cuda.empty_cache()`) immediately after training before `model.eval()` and `LY-01` `torch.cuda.reset_peak_memory_stats(device)` so `peak_vram_mb` reflects inference-only VRAM, and frees `model, encoder` after each fold; any sections/sentences exceeding `max_length = 2048` (or empty) are excluded from training loss via `valid_mask` and reported separately for train vs eval in `fit_summary.json` (`n_train_truncated_sections`, `n_train_truncated_sentences`, `n_eval_truncated_sections`, `n_eval_truncated_sentences`).
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
