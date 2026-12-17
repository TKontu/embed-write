# MV-115 · D-112 `G-07.2` Zero-Shot Pretrained Factual-Grounding & NLI Cross-Encoder Support Retrieval Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 224, D-115), freezing the next RTX 3090 zero-shot cross-encoder scoring run ahead per D-102. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL/NPZ parsing of any upstream file** (raw-byte SHA-256 hashing of all `36` pinned upstream files ONLY, with HF snapshot symlinks resolved via `realpath`), **zero `numpy.load` calls**, **zero model weight loads during `freeze`**, **zero GPU runs**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-115 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A544` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_zeroshot_nli_support_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `score`, `evaluate`, `evaluate_verdicts`, `check_factcg_polarity_logits`, `check_nli_polarity_logits`, `verify_factcg_snapshot_polarity_cpu`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_zeroshot_nli_support_rescue.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `dc8b221b8af15bb55c2132d3b0c9ca97b5e10a3c` under `gq` lease `3b0a6d08a5`, green under `gq` lease `ebdb23d461`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json` (zero-shot scoring spec for `FactCG-DeBERTa-v3-Large` with empirically verified `factcg_grounded_label_idx = 1` and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` with `id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}`, RTX 3090 single-query top-40 latency benchmark spec for both models, position-blind invariant, `<= 1e-12` parity lock against `MV-104`, `MV-110`, and `MV-112`, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and raw-byte SHA-256 digests for all `36` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv115-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_runs = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `729bb7e311` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

In `MV-110` (`PR #1609`), feeding `MV-104`'s strictly position-blind `hybrid_bge_bm25_evprior_oof` top-`20` candidates into dual local-LLM listwise reranking and 5-fold doc-held-out L2-logistic two-layer fusion lifted `Recall@5` from `0.6140` to `0.6863` (`two_layer_evprior_qwen38_oof`). In `MV-112`, expanding to top-`40` and fine-tuning a 5-fold `MV-84`-init `ModernBERT-large` cross-encoder reached `0.6930` (`two_layer_evprior_xenc_qwen2m_oof`), still below the proposed `G-07.2` `Recall@5 >= 0.80` bar.

`MV-115` tests whether **zero-shot pretrained factual-grounding and NLI cross-encoders** (`yaxili96/FactCG-DeBERTa-v3-Large` and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, cached 100% offline I9, zero fine-tuning, zero new LLM calls, `$0.00` USD) over `MV-112`'s frozen Stage-1 `hybrid_bge_bm25_evprior_oof` top-`40` candidate pool rescue the `G-07.2` `Recall@5 >= 0.80` bar and/or match or beat slow local-LLM reranking at `<= 250 ms/query`:

1. **Zero-Shot Pretrained Cross-Encoder Scoring & Latency Benchmark (`score` in Step 2, `gpu.3090:1 cpu:4`, `bfloat16`/`float16`, `$0.00` USD):**
   - Strictly position-blind: **ZERO** distance, proximity, paragraph-index, or section-id features in any retriever, zero-shot scorer, or two-layer fusion (`same_section_hit_share` is recorded strictly as a read-only diagnostic).
   - Before scoring real candidates, runs a deterministic synthetic polarity check on `FactCG-DeBERTa-v3-Large` (`("The bridge is 42 meters long.", "The bridge is 42 meters long.")` vs `("The bridge is 42 meters long.", "The bridge is 100 meters long.")`) and asserts `factcg_grounded_label_idx = 1` (empirically verified on CPU in `test_factcg_polarity_real_local_snapshot_cpu`, fail-closed on mismatch), plus `id2label` and polarity verification on `DeBERTa-NLI`.
   - Scores every `(premise=candidate_sentence_text, hypothesis=query_claim_text)` pair in `mv112-r313/candidates_manifest.json` (`250` queries × up to `40` candidates = `~9,926` pairs, `max_length = 512`, `truncation = True`, `local_files_only = True`):
     - `FactCG-DeBERTa-v3-Large`: `factcg_grounded_logit` (`logit[1] - logit[0]`) and `factcg_grounded_prob`.
     - `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`: `nli_entail_logit`, `nli_contra_logit`, `nli_entail_prob`, and `nli_entail_minus_contra` (`logit[0] - logit[2]`).
   - Saves `zeroshot_scores.npz`, `score_summary.json`, and `latency_benchmark.json` (RTX 3090 single-query top-`40` batched pure-inference `median_ms`, `p95_ms`, `mean_ms`, `pct_under_250ms`, `peak_vram_mb` for **both** `factcg` and `deberta_nli` after `5` warmup steps and `50` timed queries with `torch.cuda.synchronize()`).
2. **5-Fold Doc-Held-Out Evaluation (`evaluate` in Step 2, `BOOT_SEED = 115100` on `all_eligible`, `B2_SLICE_BOOT_SEED = 116100` on `mv94_b2_74_slice`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity against `MV-104` (`mv104_evprior_oof` `Recall@5 = 0.6140`), `MV-110` (`mv110_evprior_rerank_2m_qwen`, `mv110_two_layer_evprior_qwen38_oof` `0.6863`, `mv110_two_layer_evprior_2m_oof` `0.6837`), and `MV-112` (`mv112_two_layer_evprior_xenc_qwen2m_oof` `0.6930`).
   - Evaluates **`5` primary arms** (alongside the `5` parity-locked baselines) across `all_eligible` (`n = 250`) and `mv94_b2_74_slice` (`n = 74`) on `recall_at_5`, `hit_at_5`, `recall_at_1`, `recall_at_20`, `recall_at_40`, `mrr`, `ndcg_at_5`, and `same_section_hit_share` (RO diagnostic):
     1. `factcg_zeroshot_top40` (standalone `FactCG` `factcg_grounded_logit` ranking over top-`40`, tie-broken by Stage-1 OOF score)
     2. `deberta_nli_zeroshot_top40` (standalone `DeBERTa-NLI` `nli_entail_minus_contra` ranking over top-`40`, tie-broken by Stage-1 OOF score)
     3. `two_layer_evprior_nli_fast_oof` (fast-only 5-fold doc-held-out OOF L2-logistic combining `[stage1_evprior_logit, factcg_grounded_logit, nli_entail_logit, nli_contra_logit]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold — zero slow-LLM calls)
     4. `two_layer_evprior_nli_qwen38_oof` (hybrid OOF L2-logistic combining `[stage1_evprior_logit, factcg_grounded_logit, nli_entail_logit, nli_contra_logit, qwen38_rank_feat, in_top20]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
     5. `two_layer_evprior_nli_qwen2m_oof` (hybrid OOF L2-logistic combining `[stage1_evprior_logit, factcg_grounded_logit, nli_entail_logit, nli_contra_logit, qwen4_rank_feat, qwen38_rank_feat, in_top20]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
   - Paired deltas (`recall_at_5`, `hit_at_5`, `mrr`, `ndcg_at_5`) vs `mv104_evprior_oof`, `mv110_two_layer_evprior_qwen38_oof`, `mv110_two_layer_evprior_2m_oof`, and `mv112_two_layer_evprior_xenc_qwen2m_oof`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `36` pinned upstream files (`mv84` 7, `mv90` 1, `mv92` 3, `mv94` 3, `mv104` 3, `mv110` 5, `mv112` 4, `factcg` 5, `deberta_nli` 5) as raw bytes ONLY via `realpath`, never parse any upstream JSON/JSONL/NPZ file, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_hashes_36_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes and symlinked HF snapshot directories).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `BOOT_SEED = 115100` (`all_eligible`), `B2_SLICE_BOOT_SEED = 116100` (`mv94_b2_74_slice`), `2,000`-draw whole-document cluster bootstrap over `24` docs.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_2_nli_rescue_bar_verdict` (evaluated on `all_eligible` across the 5 primary arms):
     - `rescues_g07_2_bar`: any of the `5` primary arms achieves `recall_at_5 >= 0.80` AND `recall_at_5.ci_lo >= 0.75` on `all_eligible`.
     - `beats_mv110_below_g07_2_bar`: else if any of the `5` primary arms achieves strictly positive paired `delta_recall_at_5.ci_lo > 0.0` vs `mv110_two_layer_evprior_qwen38_oof` on `all_eligible`.
     - `no_gain_over_mv110`: otherwise.
  2. `g07_2_fast_nli_vs_slow_llm_verdict` (evaluated on `all_eligible`):
     - `fast_nli_clears_or_matches_slow_llm`: `two_layer_evprior_nli_fast_oof` achieves `recall_at_5 >= mv110_two_layer_evprior_qwen38_oof.recall_at_5` OR paired `delta_recall_at_5(two_layer_evprior_nli_fast_oof - mv110_two_layer_evprior_qwen38_oof).ci_lo >= -0.02` on `all_eligible`.
     - `slow_llm_beats_fast_nli_significantly`: otherwise.
  3. `g07_2_b2_slice_nli_verdict` (evaluated on `mv94_b2_74_slice` across the 5 primary arms):
     - `b2_slice_clears_g07_2_bar`: any of the `5` primary arms achieves `recall_at_5 >= 0.80` on `mv94_b2_74_slice`.
     - `b2_slice_below_g07_2_bar`: otherwise.
  4. `nli_latency_viability_verdict`:
     - `under_250ms_per_query`: both `factcg.median_ms` and `deberta_nli.median_ms` are strictly finite `> 0.0` (non-bool) AND `min(factcg.median_ms, deberta_nli.median_ms) <= 250.0`.
     - `over_250ms_per_query`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or GPU Scoring)

MV-115 Step 2 (`verify-freeze` -> `score` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`. Zero fine-tuning and zero LLM calls are made in Step 2 (`$0.00` USD).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| FactCG polarity & raw-byte hash probe | `951e550e0a` | `cpu:2` | 2 | 0 | Verified `factcg_grounded_label_idx = 1` on synthetic entailed/contradicted controls (`0` private data) + hashed pinned upstream files |
| TDD red (`dc8b221b8af1`) | `3b0a6d08a5` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green | `ebdb23d461` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`11.539 s`, including live CPU FactCG synthetic polarity check) |
| Step 1 `freeze` + `verify-freeze` | `729bb7e311` | `cpu:2` | 2 | 0 | `ok = true`, `36` upstream raw-byte hashes via `realpath`, `0` upstream reads, `0` `np.load`, `0` weight loads, `0` GPU runs, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-115 Step 1 private file (`/work/embed-write/output/moves/mv115-r313/`):**
  - `freeze.json`: `efc6bc2b999ce50a432a4adad91d82926efe94036af3f095f6f44624869aad39`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json`: `791d7c4ff2d2afa4e1518b622107936df5dcd5ad0f6535683499c5717f16b499`
  - `experiments/d112_g07_zeroshot_nli_support_rescue.py`: `2405cec2c23634e1392a58ac225e776393237bb427674a25e1b5cfd64e34c30d`
- **Upstream audited inputs (`mv84` 7, `mv90` 1, `mv92` 3, `mv94` 3, `mv104` 3, `mv110` 5, `mv112` 4, `factcg` 5, `deberta_nli` 5):** all `36` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only via realpath, zero JSON/NPZ/weight reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-115 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_zeroshot_nli_support_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv115-r313 \
  --record experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json

# 2. Zero-shot FactCG + DeBERTa-NLI scoring on MV-112 top-40 pairs + RTX 3090 latency benchmark ($0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write MV-115 Step 2 score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g07_zeroshot_nli_support_rescue score \
  --out /work/embed-write/output/moves/mv115-r313 \
  --record experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json

# 3. Evaluate all 10 arms (5 parity-locked baselines + 5 primary MV-115 arms) + emit 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-115 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_zeroshot_nli_support_rescue evaluate \
  --out /work/embed-write/output/moves/mv115-r313 \
  --record experiments/preregistration/d112_g07_zeroshot_nli_support_rescue.json
```
