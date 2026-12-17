# MV-112 · D-112 `G-07.2` Fine-Tuned `MV-84`-Init `ModernBERT-large` Cross-Encoder Support Retrieval Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 224, D-115), freezing the next RTX 3090 fine-tuning run ahead per D-102. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL/NPZ parsing of any upstream file** (raw-byte SHA-256 hashing of all `37` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero model weight loads**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-112 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A535` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_modernbert_xenc_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_candidates`, `fit`, `evaluate`, `evaluate_verdicts`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_modernbert_xenc_rescue.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `54bf7875dcb61e69720c4ca36b1a8b09aada6663` under `gq` lease `b5f99f9048`, green under `gq` lease `ecde165fa3`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_modernbert_xenc_rescue.json` (Stage-1 top-40 expansion spec, 5-fold doc-held-out `MV-84`-init `ModernBERT-large` cross-encoder hyperparameters, RTX 3090 `bfloat16` single-query top-40 latency benchmark spec, position-blind invariant, `<= 1e-12` parity lock against `MV-104` and `MV-110`, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and raw-byte SHA-256 digests for all `37` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv112-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `cedc359104` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

In `MV-110` (`PR #1609`), feeding `MV-104`'s strictly position-blind `hybrid_bge_bm25_evprior_oof` top-`20` candidates (`Recall@20 = 0.8197` ceiling) into dual local-LLM listwise reranking and 5-fold doc-held-out L2-logistic two-layer fusion lifted `Recall@5` from `0.6140` to `0.6863` (`two_layer_evprior_qwen38_oof`), still below the proposed `G-07.2` `Recall@5 >= 0.80` bar and bottlenecked by both the tight top-`20` ceiling and slow LLM inference.

`MV-112` directly tests whether expanding Stage-1 to `hybrid_bge_bm25_evprior_oof` top-`40` (`TOP_K_XENC = 40`) and fine-tuning a **5-fold doc-held-out `MV-84`-init `ModernBERT-large` (395M) binary cross-encoder** over `(query_text, candidate_text)` pairs (reusing `MV-109`'s fold-clean `MV-84` initialization recipe, zero new LLM calls, 100% offline I9, `$0.00` USD) rescues the `G-07.2` `Recall@5 >= 0.80` bar and/or matches or beats slow local-LLM reranking at `< 250 ms/query`:

1. **Stage-1 Top-40 Candidate Manifest & Parity Lock (`build-candidates` in Step 2, pure CPU):**
   - Strictly position-blind: **ZERO** distance, proximity, paragraph-index, or section-id features in any retriever, cross-encoder, or two-layer fusion (`same_section_hit_share` is recorded strictly as a read-only diagnostic).
   - Reconstructs `MV-104`/`MV-110`'s exact frozen `250` `all_eligible` grounded claim+evidence paragraphs (`74` `mv94_b2_74_slice`, `6,037` eval sentences across `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds) and `hybrid_bge_bm25_evprior_oof` scores, verifying `<= 1e-12` parity against `mv104-r313/results.json` and `mv110-r313/results.json` plus `100%` exact top-`20` candidate ID match against `mv110-r313/candidates_manifest.json`.
   - Extracts top-`40` candidates per query (`TOP_K_XENC = 40`, clamping to available candidates when `< 40`) into `/work/embed-write/output/moves/mv112-r313/candidates_manifest.json`.
2. **5-Fold Doc-Held-Out `MV-84`-Init `ModernBERT-large` Cross-Encoder (`fit` in Step 2, `gpu.3090:1 cpu:4`, `bfloat16`, `$0.00` USD):**
   - For each fold `f in 0..4`: verifies `train_docs ∩ val_docs = ∅` and `MV-84` fold-doc alignment (`assert_mv84_fold_match`), then loads ONLY fold `f`'s own `MV-84` encoder weights (`fold-{f}/shared-s84001.safetensors`, exact `170/170` encoder keys, ignoring ONLY `heads.*`) into a `ModernBERT-large` binary sequence classification head over `(query_text, candidate_text)` pairs (`max_length = 256`, `truncation = True`).
   - Trains on training-fold queries' top-`40` pairs with `BCEWithLogitsLoss(pos_weight = min(n_neg / max(n_pos, 1), 20.0))`, `epochs = 3`, `batch_size = 32`, `AdamW(lr = 2e-5, weight_decay = 0.01)`, linear warmup `10%` + cosine decay, gradient clipping `1.0`, deterministic seed `112000 + f`.
   - Emits strictly OOF cross-encoder logits and probabilities for all validation-fold queries' top-`40` candidates (`oof_xenc_scores.json`), plus fold training telemetry (`fit_summary.json`: `epoch_losses`, `mean_grad_norm`, `max_grad_norm`, `n_train_pairs`, `n_val_pairs`, `zero_doc_leakage = true`).
   - Benchmarks single-query top-`40` batched inference latency on fold `0` RTX 3090 `bfloat16` (`warmup = 5`, `n_bench = 50` queries, `torch.cuda.synchronize()`): records `median_ms`, `p95_ms`, `pct_under_250ms`, `peak_vram_mb` in `latency_benchmark.json`.
3. **5-Fold Doc-Held-Out Evaluation (`evaluate` in Step 2, `BOOT_SEED = 112100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity against `mv104-r313/results.json` (`hybrid_bge_bm25_evprior_oof` `Recall@5 = 0.6140`) and `mv110-r313/results.json` (`evprior_rerank_2m_qwen`, `two_layer_evprior_qwen38_oof` `Recall@5 = 0.6863`, `two_layer_evprior_2m_oof`).
   - Evaluates **`4` primary arms** (alongside the `4` parity-locked baselines) across `all_eligible` (`n = 250`) and `mv94_b2_74_slice` (`n = 74`) on `recall_at_5`, `hit_at_5`, `recall_at_1`, `recall_at_20`, `recall_at_40` ceiling, `mrr`, `ndcg_at_5`, and `same_section_hit_share` (RO diagnostic):
     1. `mv112_modernbert_xenc_oof` (standalone fast cross-encoder ranking within top-`40`, tie-broken by Stage-1 OOF score)
     2. `two_layer_evprior_xenc_oof` (fast-only 5-fold doc-held-out L2-logistic combining `[stage1_evprior_oof, xenc_logit_oof]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
     3. `two_layer_evprior_xenc_qwen38_oof` (5-fold OOF L2-logistic combining `[stage1_evprior_oof, xenc_logit_oof, in_top20, qwen38_rr_score_or_0]`)
     4. `two_layer_evprior_xenc_qwen2m_oof` (5-fold OOF L2-logistic combining `[stage1_evprior_oof, xenc_logit_oof, in_top20, qwen4_rr_score_or_0, qwen38_rr_score_or_0]`)
   - Paired deltas (`recall_at_5`, `hit_at_5`, `mrr`, `ndcg_at_5`) vs `mv104_evprior_oof`, `mv110_two_layer_evprior_qwen38_oof`, and `mv110_two_layer_evprior_2m_oof`, including `two_layer_evprior_xenc_oof - mv110_two_layer_evprior_qwen38_oof` (fast vs slow).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `37` pinned upstream files (`mv84` 17 including fold checkpoints, `mv90` 1, `mv92` 3, `mv94` 3, `mv104` 3, `mv110` 5, `modernbert_large` 5) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ file, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_hashes_37_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `FIT_SEED_BASE = 112000` (fold `f` uses `112000 + f`), `MV84_INIT_SEED = 84001`, `BOOT_SEED = 112100` (`all_eligible`), `BOOT_SEED + 1000 = 113100` (`mv94_b2_74_slice`), `2,000`-draw whole-document cluster bootstrap over `24` docs.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_2_xenc_rescue_bar_verdict` (evaluated on `all_eligible` across the 4 primary arms):
     - `rescues_g07_2_bar`: any of the `4` primary arms achieves `recall_at_5 >= 0.80` AND `recall_at_5.ci_lo >= 0.75` on `all_eligible`.
     - `beats_mv110_below_g07_2_bar`: else if any of the `4` primary arms has strictly positive `delta_recall_at_5.ci_lo > 0.0` vs `mv110_two_layer_evprior_qwen38_oof` on `all_eligible`.
     - `no_gain_over_mv110`: otherwise.
  2. `g07_2_fast_xenc_vs_slow_llm_verdict` (evaluated on `all_eligible`):
     - `fast_xenc_clears_or_matches_slow_llm`: `two_layer_evprior_xenc_oof` achieves `recall_at_5 >= mv110_two_layer_evprior_qwen38_oof.recall_at_5` OR paired `delta_recall_at_5(two_layer_evprior_xenc_oof - mv110_two_layer_evprior_qwen38_oof).ci_lo >= -0.02` on `all_eligible`.
     - `slow_llm_beats_fast_xenc_significantly`: otherwise.
  3. `g07_2_b2_slice_xenc_verdict` (evaluated on `mv94_b2_74_slice` across the 4 primary arms):
     - `b2_slice_clears_g07_2_bar`: any of the `4` primary arms achieves `recall_at_5 >= 0.80` on `mv94_b2_74_slice`.
     - `b2_slice_below_g07_2_bar`: otherwise.
  4. `xenc_latency_viability_verdict`:
     - `under_250ms_per_query`: `0.0 < latency_benchmark.median_ms <= 250.0`.
     - `over_250ms_per_query`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or GPU Fit)

MV-112 Step 2 (`verify-freeze` -> `build-candidates` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`. Zero LLM calls are made in Step 2 (`$0.00` USD).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`54bf7875dcb6`) | `b5f99f9048` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green | `ecde165fa3` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`1.176 s`) |
| Step 1 `freeze` + `verify-freeze` | `cedc359104` | `cpu:2` | 2 | 0 | `ok = true`, `37` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` weight loads, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-112 Step 1 private file (`/work/embed-write/output/moves/mv112-r313/`):**
  - `freeze.json`: `d747ade8b8c152ff82610cadd6064980e6a2b48e6737b131a4bba0093035acc0`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_modernbert_xenc_rescue.json`: `2b2c300ceb0f63d682ba18a65dc9fffa7f3628ae649ae663f1816654a38c43f8`
  - `experiments/d112_g07_modernbert_xenc_rescue.py`: `854e9f968ac26280457806ee42ee0d7a0c186123a728c98ed31768dcb247d83a`
- **Upstream audited inputs (`mv84` 17, `mv90` 1, `mv92` 3, `mv94` 3, `mv104` 3, `mv110` 5, `modernbert_large` 5):** all `37` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_modernbert_xenc_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ/weight reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-112 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_modernbert_xenc_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv112-r313 \
  --record experiments/preregistration/d112_g07_modernbert_xenc_rescue.json

# 2. Parity-lock MV-104 & MV-110 evprior OOF scores (<= 1e-12) and build top-40 candidate manifest
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-112 build-candidates" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_modernbert_xenc_rescue build-candidates \
  --out /work/embed-write/output/moves/mv112-r313 \
  --record experiments/preregistration/d112_g07_modernbert_xenc_rescue.json

# 3. 5-fold doc-held-out MV-84-init ModernBERT-large cross-encoder fit + RTX 3090 bfloat16 latency benchmark ($0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 45m -n "embed-write MV-112 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g07_modernbert_xenc_rescue fit \
  --out /work/embed-write/output/moves/mv112-r313 \
  --record experiments/preregistration/d112_g07_modernbert_xenc_rescue.json

# 4. Evaluate all 8 arms (4 parity-locked baselines + 4 primary MV-112 arms) + emit 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-112 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_modernbert_xenc_rescue evaluate \
  --out /work/embed-write/output/moves/mv112-r313 \
  --record experiments/preregistration/d112_g07_modernbert_xenc_rescue.json
```
