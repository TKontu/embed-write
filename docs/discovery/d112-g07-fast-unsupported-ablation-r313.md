# MV-114 · D-112 `G-07.3` Fast-Layer `MV-84`-Init `ModernBERT-large` Unsupported-Claim & Evidence-Ablation Detector + Two-Layer Decoupled-Grounding Fusion: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** Step 1 blind freeze for `MV-114` (`G-07.3` fast-layer unsupported-claim & evidence-ablation detector + zero-new-LLM-cost two-layer decoupled-grounding fusion on `MV-104`'s frozen `250` `all_eligible` grounded claim+evidence paragraphs, `MV-94`/`MV-103`'s exact `74`-pair `B2` parity slice, and `MV-94`/`MV-103`'s `374` unperturbed `B1` `C5_high_conf` paragraphs across `24` non-MV-33 discovery documents / `5` verbatim `MV-84` document folds; Round 228, freezing ahead per D-102). It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero model weight loads**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend (100% offline invariant I9).

- **Row & lane:** MV-114 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A539` (repaired in `R313/A539-2`, 2026-12-17).
- **Module & tests:** `experiments/d112_g07_fast_unsupported_ablation.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_fast_unsupported_ablation.py` (`7` tests, `0` failed, `0` skipped; initial TDD red `8180095d216b` under `gq` lease `41d7b53637`, TDD green `64a1d156e357` under `gq` lease `74baa74032`; repair `A539-2` TDD red under `gq` lease `ce38553631`, TDD green under `gq` lease `ecdec06f3e`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_fast_unsupported_ablation.json` (fast-layer `MV-84`-init `ModernBERT-large` & latency specs, 4-arm 5-fold OOF evaluation & `MV-103`/`MV-104` parity lock specs, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 `gq` commands, `13` code SHA-256 digests, and `28` pinned upstream raw-byte SHA-256 digests across `6` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv114-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `b58b6868c6` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

Audited `MV-103` Part B established a slow-LLM decoupled-grounding breakthrough on `G-07.3` (`ablation_roc_auc = 0.7867` on `decoupled_evidence_absence_qwen4`, `0.7750` on `decoupled_evidence_absence_qwen38` with `9.7500` B1 `flags_per_doc <= 10.0`), while `MV-109` showed that fine-tuning `MV-84`-init `ModernBERT-large` (`395M`) brings heavy signals into `< 100 ms` live fast-layer inference. `MV-114` directly tests whether a 5-fold doc-held-out `MV-84`-init `ModernBERT-large` evidence-ablation detector brings `MV-103` Part B's breakthrough into `<= 100 ms/paragraph` fast-layer inference and/or improves via zero-new-LLM-cost two-layer fusion (`0` new LLM calls, `$0.00` USD, 100% offline I9, private `test_half` untouched):

1. **5-Fold Doc-Held-Out `MV-84`-Init `ModernBERT-large` Evidence-Ablation Detector (`fit`, RTX 3090 `gpu.3090:1 cpu:4`, `bfloat16`, `$0.00` USD):**
   - Deterministically reconstructs `MV-104`'s exact frozen `250` `all_eligible` grounded claim+evidence paragraphs (`500` paired `intact y=0` vs `ablated y=1` paragraph texts, verifying exact ID, fold, and verbatim intact/ablated text alignment with `mv104-r313/candidates_manifest.json`, `mv94-r313/funnel_manifest.json`, and `mv103-r313/funnel_manifest.json`, including the exact `74`-pair `mv94_b2_74_slice` parity slice and `374` unperturbed `B1` `C5_high_conf` paragraphs across `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds).
   - For each fold `k in 0..4`, loads `ModernBERT-large` initialized strictly from fold `k`'s own `MV-84` encoder checkpoint (`fold-{k}/shared-s84001.safetensors`, `170/170` exact encoder keys check, ignoring ONLY `heads.*`, strictly `fold != k` training docs only — zero document leakage), fine-tunes a mean-pooled binary classification head (`max_length = 1024`, `gradient_checkpointing` enabled during training / disabled during inference, `bfloat16` autocast on CUDA, unweighted `BCEWithLogitsLoss`, AdamW `lr = 2e-5`, `4` epochs, `batch_size = 4`, cosine warmup `10%`, fixed seed `114000 + k`), and emits strictly OOF unsupported-claim logits & probabilities for all `500` `all_eligible` items and all `374` `B1` paragraphs.
   - Saves `oof_predictions.npz`, `fit_summary.json`, and `latency.json` (RTX 3090 `bfloat16` single-paragraph `batch_size = 1` pure-inference `median_ms`, `median_ms_per_paragraph`, `p95_ms`, `pct_under_100ms`, `peak_vram_mb` after `10` warmup steps with `torch.cuda.synchronize()`).
2. **5-Fold Doc-Held-Out Evaluation & Two-Layer Fusion (`evaluate`, pure CPU `cpu:4`, `BOOT_SEED = 114100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity against `mv103-r313/results.json` across all `6` MV-103 Part B decoupled arms (both B2 `74`-pair ablation metrics and B1 `374`-paragraph volume metrics) and denominator parity against `mv104-r313/results.json`.
   - Evaluates **`4` primary arms** alongside `MV-103` baselines (`mv103_decoupled_qwen38_27b`, `mv103_decoupled_qwen4_35b`, `mv103_decoupled_2m_qwen`):
     1. `mv114_modernbert_large_oof` (standalone fast-layer OOF probability on `all_eligible_250`, `mv94_b2_74_slice`, and `B1`)
     2. `mv114_modernbert_large_cal_oof` (strictly OOF Platt-calibrated `mv114_modernbert_large_oof` on `all_eligible_250`, `mv94_b2_74_slice`, and `B1`)
     3. `two_layer_mv114_decoupled_qwen38_oof` (strictly OOF L2-logistic combining `[mv114_modernbert_large_logit, mv103_decoupled_qwen38_score]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold, evaluated on `mv94_b2_74_slice` and `B1`)
     4. `two_layer_mv114_decoupled_qwen2m_oof` (strictly OOF L2-logistic combining `[mv114_modernbert_large_logit, mv103_decoupled_qwen4_score, mv103_decoupled_qwen38_score]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold, evaluated on `mv94_b2_74_slice` and `B1`)
   - Reports `ablation_roc_auc`, `ablation_pr_auc`, `within_pair_acc`, `intact_flag_rate`, `ablated_flag_rate`, `delta_flag_rate`, `paired_flip_rate`, `reverse_flip_rate`, `b1_flags_per_doc` (`p >= 0.50` and `p >= 0.70`), and paired deltas vs `MV-103` on `mv94_b2_74_slice`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `28` pinned upstream files (`mv84` 14, `mv94` 2, `mv103` 4, `mv104` 2, `v3_units` 1, `modernbert_large` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL/NPZ file, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `FIT_SEED_BASE = 114000` (fold `k` uses `114000 + k`), `BOOT_SEED = 114100`, `MV84_INIT_SEED = 84001` (`2,000` whole-document cluster bootstrap draws across `24` docs).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_3_fast_ablation_verdict`:
     - `fast_clears_ablation_bar`: `mv114_modernbert_large_oof` achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` on BOTH `all_eligible_250` and `mv94_b2_74_slice`.
     - `fast_clears_all_eligible_only`: else if `mv114_modernbert_large_oof` achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` on `all_eligible_250`.
     - `fast_ablation_weak_or_null`: otherwise.
  2. `g07_3_fast_vs_slow_verdict`:
     - `fast_matches_or_beats_slow_mv103`: on `mv94_b2_74_slice`, `mv114_modernbert_large_oof` achieves `ablation_roc_auc >= mv103_decoupled_qwen38_27b` OR paired `delta_ablation_roc_auc.ci_lo >= -0.05`.
     - `two_layer_beats_slow_mv103`: else if either `two_layer_mv114_decoupled_qwen38_oof` or `two_layer_mv114_decoupled_qwen2m_oof` achieves paired `delta_ablation_roc_auc.ci_lo > 0.0` vs `mv103_decoupled_qwen38_27b` on `mv94_b2_74_slice`.
     - `slow_mv103_remains_superior`: otherwise.
  3. `g07_3_b1_volume_verdict`:
     - `fast_reduces_b1_to_actionable_bar`: `g07_3_fast_ablation_verdict != "fast_ablation_weak_or_null"` AND `mv114_modernbert_large_oof` achieves `b1_flags_per_doc <= 10.0` at `p >= 0.50`.
     - `fast_high_conf_reduces_b1_to_actionable_bar`: else if `g07_3_fast_ablation_verdict != "fast_ablation_weak_or_null"` AND `mv114_modernbert_large_oof` achieves `b1_flags_per_doc_at_07 <= 10.0` at `p >= 0.70`.
     - `fast_b1_unrescued_or_insensitive`: otherwise.
  4. `trained_latency_viability_verdict`:
     - `under_100ms_per_paragraph`: strictly finite non-bool `0.0 < median_ms_per_paragraph <= 100.0`.
     - `above_100ms_per_paragraph`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-114 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`8180095d216b`) | `41d7b53637` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`64a1d156e357`) | `74baa74032` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`0.323 s`) |
| Step 1 `freeze` + `verify-freeze` (initial) | `8a4f8e2130` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`) |
| Repair `A539-2` TDD red | `ce38553631` | `cpu:2` | 2 | 1 | Intended `B2 intact_text mismatch` on unindexed frame sentence before fix |
| Repair `A539-2` TDD green | `ecdec06f3e` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`0.349 s`) |
| Repair `A539-2` re-`freeze` + `verify-freeze` | `b58b6868c6` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `28` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-114 Step 1 private file (`/work/embed-write/output/moves/mv114-r313/`):**
  - `freeze.json`: `baaa87ee67fe50b7f4525ba58ff29723633932f9d5d3ad6a8f2387d251d82220`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_fast_unsupported_ablation.json`: `00925d1673b57b993ccd014c12a338ff975e7c38883ec4a5af57264438e685a9`
  - `experiments/d112_g07_fast_unsupported_ablation.py`: `17da2f922f33f641b0b07c88572023eb51bd4e9e28640580f6435c783c8cd9d3`
  - `experiments/d112_g07_support_retrieval_and_cross_para.py`: `8504410f2e639e8f3984d2d3ce3ea9066c4f2cfad66fe73d9ff20e1c4839b51e`
  - `experiments/d112_mv99_funnel_and_decoupled_grounding.py`: `61e1dca7c6749c18a4d70a57e65c433afe3c7016a176f88f698845e7007ab749`
  - `experiments/d112_mv97_funnel_and_local_grounding.py`: `0482f68b01ab085ee16d7706f84a91eddde47da16a38aaca24d0dc88dfdec8f9`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_slow_verifier_scaling.py`: `53f0ca2dad5d5e7e1b524c07b8bc18ae754736202a7d8c52e8f0884fe7f68867`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/preregistration.py`: `a3c518182a09062a9b7c558675ada24b8dba49eeff7f764623bbebec9c27bbe7`
- **Upstream audited inputs (`mv84` 14, `mv94` 2, `mv103` 4, `mv104` 2, `v3_units` 1, `modernbert_large` 5):** all `28` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_fast_unsupported_ablation.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weight loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-114 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_fast_unsupported_ablation verify-freeze \
  --out /work/embed-write/output/moves/mv114-r313 \
  --record experiments/preregistration/d112_g07_fast_unsupported_ablation.json

# 2. Fast layer: 5-fold MV-84-init ModernBERT-large evidence-ablation detector + fold-0 latency benchmark
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 30m -n "embed-write MV-114 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g07_fast_unsupported_ablation fit \
  --out /work/embed-write/output/moves/mv114-r313 \
  --record experiments/preregistration/d112_g07_fast_unsupported_ablation.json

# 3. Evaluate 4 primary arms + MV-103/MV-104 parity lock + 2,000-draw cluster bootstrap + 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-114 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_fast_unsupported_ablation evaluate \
  --out /work/embed-write/output/moves/mv114-r313 \
  --record experiments/preregistration/d112_g07_fast_unsupported_ablation.json
```
