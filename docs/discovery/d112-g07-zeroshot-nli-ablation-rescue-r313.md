# MV-116 · D-112 `G-07.3` Zero-Shot Pretrained `FactCG-DeBERTa-v3-Large` + `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` Unsupported-Claim & Evidence-Ablation Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze, freezing the next RTX 3090 zero-shot cross-encoder evidence-ablation scoring run ahead per D-102. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL/NPZ parsing of any upstream file** (raw-byte SHA-256 hashing of all `22` pinned upstream files ONLY, with HF snapshot symlinks resolved via `realpath`), **zero `numpy.load` calls**, **zero model weight loads**, **zero GPU runs**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-116 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A547` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_zeroshot_nli_ablation_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `select_primary_claim_and_contexts`, `score`, `evaluate`, `evaluate_verdicts`, `check_factcg_polarity_logits`, `check_nli_polarity_logits`, `_extract_mv84_role_classes`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_zeroshot_nli_ablation_rescue.py` (`6` tests, `0` failed, `0` skipped; initial TDD red `bb0dfc1e4a1a8d4a313061b693906fc98ac23e16` under `gq` lease `3c36295763` / green `43be454ea0`; `A547-2` repair TDD red `0366675c0da28328ac0f46c039631c418264d13f` under `gq` lease `eec7642698` / green under `gq` lease `0086b45f2c`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json` (zero-shot scoring spec for `FactCG-DeBERTa-v3-Large` with `factcg_grounded_label_idx = 1` and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` with `id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}`, zero-leakage MV-84 OOF primary-claim selection rule, RTX 3090 single-paragraph section-context latency benchmark spec for both models, `<= 1e-12` parity lock against `MV-103` and `MV-104`, `len_ge2_both` length-controlled diagnostic slice, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and raw-byte SHA-256 digests for all `22` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv116-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_runs = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `0086b45f2c` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

`MV-116` tests whether **zero-shot pretrained factual-grounding and NLI cross-encoders** (`yaxili96/FactCG-DeBERTa-v3-Large` and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, cached 100% offline I9, zero fine-tuning, zero new LLM calls, `$0.00` USD) rescue `G-07.3` unsupported-claim & evidence-ablation detection on `MV-104`/`MV-103`/`MV-114`'s exact frozen `250` `all_eligible` grounded claim+evidence paragraphs (`500` paired `intact` vs `ablated` items, including `MV-94`/`MV-103`'s exact `74`-pair `B2` parity slice [`148` items], plus `MV-94`/`MV-103`'s `374` unperturbed `B1` `C5_high_conf` paragraphs across `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds):

1. **Zero-Leakage Primary-Claim Selection & Pretrained FactCG/NLI Scoring (`score` in Step 2, `gpu.3090:1 cpu:4`, `bfloat16`/`float16`, `$0.00` USD):**
   - Runs fail-closed synthetic polarity checks on both `FactCG-DeBERTa-v3-Large` (`factcg_grounded_label_idx = 1`) and `DeBERTa-NLI` (`entailment = 0`, `neutral = 1`, `contradiction = 2`) before scoring real paragraphs.
   - For every target paragraph `p` (`500` `all_eligible` intact/ablated + `374` `B1` = `874` items), selects the primary claim sentence `c*` strictly from `MV-84` OOF role probabilities (`argmax_{s in p} sum_{r in UNSUPPORTED_ROLES} p_mv84_oof(s, r)`, tie-broken by earliest `in_para_idx`, matching ablated sentences deterministically back to intact `MV-84` OOF rows without ever peeking at `pos_eval_idxs` or condition label).
   - Scores `(premise = e, hypothesis = c*)` across every other sentence `e in section(p) \ {c*}` (`max_length = 512`, `truncation = True`, `local_files_only = True`), replacing only `target_para_idx` with the ablated paragraph for `ablated` items (matching `MV-103` Part B).
   - Aggregates section-wide features (`sec_max_factcg_grounded_logit`, `sec_mean_top2_factcg_grounded_logit`, `sec_max_nli_entail_minus_contra`, `sec_max_nli_entail_logit`, `sec_min_nli_contra_logit`, `sec_max_nli_contra_logit`) AND intra-paragraph features (`para_max_factcg_grounded_logit`, `para_max_nli_entail_minus_contra`, `para_context_empty`; deterministic neutral fallback `0.0` when `p \ {c*}` is empty).
   - Saves `zeroshot_ablation_scores.npz`, `score_summary.json`, and `latency_benchmark.json` (RTX 3090 single-paragraph section-context batched pure-inference `median_ms`, `p95_ms`, `mean_ms`, `pct_under_250ms`, `peak_vram_mb` for both `factcg` and `deberta_nli` after `5` warmup paragraphs and `50` timed paragraphs with `torch.cuda.synchronize()`).
2. **5-Fold Doc-Held-Out Evaluation (`evaluate` in Step 2, `BOOT_SEED = 116100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity against audited `MV-103` (`decoupled_qwen38_27b` `ablation_roc_auc = 0.7750`, `b1_flags_per_doc = 9.7500`; `decoupled_qwen4_35b` `ablation_roc_auc = 0.7867`; `decoupled_2m_qwen`) and `MV-104` denominators.
   - Evaluates **`6` primary arms** across `all_eligible_250`, `mv94_b2_74_slice`, `b1_unperturbed_374`, and the strictly length-controlled diagnostic slice `len_ge2_both` (pairs where both intact and ablated paragraphs have `>= 2` sentences):
     1. `factcg_sec_zeroshot`: raw `-sec_max_factcg_grounded_logit` for rank-invariant ablation metrics + strictly 5-fold OOF Platt calibration for `p >= 0.50` / `p >= 0.70` binary flag rates and B1 volume.
     2. `deberta_nli_sec_zeroshot`: raw `-sec_max_nli_entail_minus_contra` + strictly 5-fold OOF Platt calibration for binary flag rates and B1 volume.
     3. `fast_zeroshot_nli_sec_oof`: 5-fold doc-held-out OOF L2-logistic (`λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold) over `[sec_max_factcg_grounded_logit, sec_mean_top2_factcg_grounded_logit, sec_max_nli_entail_logit, sec_max_nli_contra_logit]` (zero length/intra-paragraph features, zero LLM calls).
     4. `fast_zeroshot_nli_para_sec_oof`: 5-fold doc-held-out OOF L2-logistic over section + intra-paragraph features (`+ [para_max_factcg_grounded_logit, para_max_nli_entail_minus_contra, para_context_empty]`, zero LLM calls).
     5. `two_layer_nli_decoupled_qwen38_oof`: zero-new-LLM-cost 5-fold OOF L2-logistic combining the 4 section-only FactCG/NLI features + reused audited `MV-103` `decoupled_qwen38_27b` score.
     6. `two_layer_nli_decoupled_qwen2m_oof`: zero-new-LLM-cost 5-fold OOF L2-logistic combining the 4 section-only FactCG/NLI features + reused audited `MV-103` `decoupled_qwen4_35b` & `decoupled_qwen38_27b` scores.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `22` pinned upstream files (`mv84` 4, `mv94` 2, `mv103` 4, `mv104` 2, `factcg` 5, `deberta_nli` 5) as raw bytes ONLY via `realpath`, never parse any upstream JSON/JSONL/NPZ file, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_hashes_22_opaque_bytes_only_via_realpath_and_verify_freeze`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `BOOT_SEED = 116100`, `2,000`-draw whole-document cluster bootstrap over `24` docs.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_3_zeroshot_nli_ablation_verdict`:
     - `zeroshot_nli_clears_ablation_bar`: any of the 4 fast/zero-shot arms achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` on BOTH `all_eligible_250` and `mv94_b2_74_slice`.
     - `zeroshot_nli_clears_all_eligible_only`: else if any of the 4 fast/zero-shot arms achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` on `all_eligible_250`.
     - `zeroshot_nli_ablation_weak_or_null`: otherwise.
  2. `g07_3_zeroshot_nli_vs_slow_verdict`:
     - `fast_nli_matches_or_beats_slow_mv103`: any of the 4 fast/zero-shot arms achieves `ablation_roc_auc >= mv103_decoupled_qwen38_27b.ablation_roc_auc` OR paired `delta_ablation_roc_auc.ci_lo >= -0.05` on `mv94_b2_74_slice`.
     - `two_layer_nli_beats_slow_mv103`: else if either two-layer arm achieves strictly positive paired `delta_ablation_roc_auc.ci_lo > 0.0` vs `mv103_decoupled_qwen38_27b` on `mv94_b2_74_slice`.
     - `slow_mv103_remains_superior`: otherwise.
  3. `g07_3_zeroshot_nli_b1_volume_verdict`:
     - `fast_nli_reduces_b1_to_actionable_bar`: any fast/zero-shot arm with `ablation_roc_auc >= 0.65` and `ci_lo > 0.55` on `all_eligible_250` achieves `0.0 <= b1_flags_per_doc <= 10.0`.
     - `fast_nli_high_conf_reduces_b1_to_actionable_bar`: else if any such ablation-verified fast/zero-shot arm achieves `0.0 <= b1_flags_per_doc_at_07 <= 10.0`.
     - `fast_nli_b1_unrescued_or_insensitive`: otherwise.
  4. `nli_ablation_latency_viability_verdict`:
     - `under_250ms_per_paragraph`: both `factcg.median_ms` and `deberta_nli.median_ms` are strictly finite `> 0.0` (non-bool) AND `min(factcg.median_ms, deberta_nli.median_ms) <= 250.0`.
     - `over_250ms_per_paragraph`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or GPU Scoring)

MV-116 Step 2 (`verify-freeze` -> `score` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`. Zero fine-tuning and zero LLM calls are made in Step 2 (`$0.00` USD).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`bb0dfc1e4a1a`) | `3c36295763` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green | `43be454ea0` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`1.287 s`) |
| Step 1 `freeze` + `verify-freeze` (A547-1) | `2d6d9e4baf` | `cpu:2` | 2 | 0 | `ok = true`, `22` upstream raw-byte hashes via `realpath` |
| Repair TDD red (`0366675c0da2`) | `eec7642698` | `cpu:2` | 2 | 1 | Intended `SystemExit` on real `plan["roles"]` schema & missing `_extract_mv84_role_classes` |
| Repair TDD green + `freeze` + `verify-freeze` (A547-2) | `0086b45f2c` | `cpu:2` | 2 | 0 | `6` tests OK (`0.685 s`), `ok = true`, `22` upstream raw-byte hashes via `realpath`, `0` upstream reads, `0` `np.load`, `0` weight loads, `0` GPU runs, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-116 Step 1 private file (`/work/embed-write/output/moves/mv116-r313/`):**
  - `freeze.json`: `2185f1b627c2dae0c2e355d7c16f75c4c022cb9df00ffc72edd3069d87c8cd77`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json`: `8fc8b573995d7612604029e6fae45627e56a14e0448e09e822b208977178d63d`
  - `experiments/d112_g07_zeroshot_nli_ablation_rescue.py`: `2af442f66087cd5e77e4bda7e0cb0333947f44296326b15639e804f5b5c2ec55`
- **Upstream audited inputs (`mv84` 4, `mv94` 2, `mv103` 4, `mv104` 2, `factcg` 5, `deberta_nli` 5):** all `22` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only via realpath, zero JSON/NPZ/weight reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-116 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_zeroshot_nli_ablation_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv116-r313 \
  --record experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json

# 2. Zero-shot FactCG + DeBERTa-NLI section/para scoring on 874 items + RTX 3090 latency benchmark ($0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write MV-116 Step 2 score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g07_zeroshot_nli_ablation_rescue score \
  --out /work/embed-write/output/moves/mv116-r313 \
  --record experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json

# 3. Evaluate all 6 primary arms + 3 MV-103 baselines across 4 slices + emit 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-116 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_zeroshot_nli_ablation_rescue evaluate \
  --out /work/embed-write/output/moves/mv116-r313 \
  --record experiments/preregistration/d112_g07_zeroshot_nli_ablation_rescue.json
```
