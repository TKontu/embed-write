# MV-120 · D-112 `G-06` Register-Fit Cross-Family Generalization (`gemma-26b` + `granite-4.1-30b`) & Full-Corpus `6,037`-Sentence Unperturbed False-Flag Audit: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** Step 1 blind freeze for `MV-120` (`G-06` register-fit true cross-family generalization on two unseen non-Qwen model families — Google Gemma `gemma-26b` and IBM Granite `granite-4.1-30b` — plus full-corpus unperturbed false-flag calibration across all `6,037` natural `MV-84` discovery sentences / `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds; Round 249, freezing ahead per D-102). It is **NOT** a `G-06` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero model weight loads**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend (100% offline invariant I9).

- **Row & lane:** MV-120 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A557` (2026-12-17).
- **Module & tests:** `experiments/d112_g06_cross_family_and_corpus_ff_audit.py` (`verify_inputs`, `freeze`, `verify_freeze`, `generate`, `embed_rewrites`, `build_regime_fold_training_examples`, `fit`, `calibrate_oof_ff_thresholds`, `evaluate`, `evaluate_verdicts`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-06` passes), `tests/test_d112_g06_cross_family_and_corpus_ff_audit.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `f6ee08b4d0cd90167912468cc76fe6bf892ec81b` under `gq` lease `af8c8fbe15`, TDD green commit `ce16ddfef9cc7b72bac0c1cbb3fa66de6e887558` under `gq` lease `c2a807b5ee`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json` (unseen-family LLM rewrite specs & exact `MV-106` prompt, `SP-04` content-preservation & `valid_rate >= 0.80` floor, CPU float32 `BAAI/bge-m3` embedding & parity specs, `4`-regime 5-fold `MV-84`-init `ModernBERT-large` training & `6,037`-sentence unperturbed OOF scoring specs, OOF-calibrated `FF/doc` evaluation & parity lock specs, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 `gq` + D-089 unload commands, `11` code SHA-256 digests, and `32` pinned upstream raw-byte SHA-256 digests across `6` groups via `os.path.realpath`; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv120-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `dc8b79d58d` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

Audited `MV-109` (`PR #1606`) showed that `MV-84`-init `ModernBERT-large` reaches `0.8049` pooled cross-generator `ROC-AUC` within the Qwen family (`qwen4-35b-a3b-iq4` <-> `qwen3.8-27b-hq`) on `MV-106`'s frozen `459` `n_both_valid` content-controlled pairs. `MV-120` directly stress-tests two critical operational questions on the exact `24`-doc / `5`-fold `MV-84` discovery corpus (`private test_half` untouched; 100% offline I9; `$0.00` USD):

1. **True Cross-Family Rewrite Generation (`generate`, card-agnostic `llm=gemma-26b` & `llm=granite-4.1-30b` via `$GQ_MODEL`, `$0.00` USD):**
   - Generates content-controlled default-style rewrites of `MV-106`'s exact `459` `n_both_valid` source sentences using two completely unseen non-Qwen model families: Google Gemma (`gemma_26b`, `llm=gemma-26b`) and IBM Granite (`granite_30b`, `llm=granite-4.1-30b`).
   - Reuses `MV-106`'s exact blinded rewrite prompt, `temperature = 0.0`, `<think>` stripping, `max_tokens = 2048`, `HTTP_TIMEOUT = 600s`, 2-item synthetic smoke batch, resumable JSONL journals (`rewrites_{arm}.jsonl` + `rewrite_summary_{arm}.json`), and `SP-04` bidirectional numeric-consistency + non-identical + length-ratio `[0.50, 2.00]` validators with a fail-closed `valid_rate >= 0.80` floor.
2. **Offline Float32 `BAAI/bge-m3` Embedding (`embed-rewrites`, `--device cpu`, `cpu:8`, `/work/embed-write-train/venv/bin/python`):**
   - Encodes valid `gemma_26b` and `granite_30b` rewrites offline (`local_files_only=True`) and verifies float32 parity (`max_abs_diff <= 1e-3` AND `min_cosine >= 0.9999`) on a deterministic `32`-sentence source subset against pinned `mv92-r313/vectors.npz`, writing `cross_family_embeddings.npz` + `embed_summary.json`.
3. **5-Fold Doc-Held-Out `MV-84`-Init `ModernBERT-large` Cross-Family & LOFO Training + `6,037`-Sentence Unperturbed Scoring (`fit`, `gpu.3090:1 cpu:4`, `bfloat16_autocast`):**
   - Trains `4` strictly 5-fold doc-held-out `ModernBERT-large` regimes (`FIT_SEED = 120001`, `max_length = 256`, `batch_size = 16`, `epochs = 6`, fold-matched `mv84-r313/fold-{k}/shared-s84001.safetensors` with exact `170/170` encoder keys `strict=True`, `20` `heads.*` ignored, strictly `fold != k` training docs only — zero doc leakage):
     1. `qwen_only` (pooled `qwen4_35b + qwen38_27b` vs source; direct zero-shot transfer of Qwen-trained detector to unseen Gemma + Granite)
     2. `lofo_train_qwen_gemma` (`qwen4 + qwen38 + gemma_26b` -> held-out unseen `granite_30b`)
     3. `lofo_train_qwen_granite` (`qwen4 + qwen38 + granite_30b` -> held-out unseen `gemma_26b`)
     4. `lofo_train_gemma_granite` (`gemma_26b + granite_30b` -> held-out unseen `qwen4 + qwen38`)
   - Emits strictly doc-held-out OOF logits/probs on ALL paired validation items across all 4 generators AND ALL `6,037` unperturbed natural `MV-84` discovery sentences (each natural sentence scored ONLY by the fold `k` model that never saw its document), saving `cross_family_oof_predictions.npz` (with embedded `item_ids`/`eval_idxs`/`fold_ids`/`doc_ids`/`natural_*` metadata cross-checked in `evaluate`) + `fit_summary.json`.
4. **Offline Evaluation & Full-Corpus Unperturbed False-Flag Audit (`evaluate`, `BOOT_SEED = 120100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Locks `<= 1e-12` parity against pinned `mv106-r313/results.json` and `mv109-r313/results.json` + `mv109-r313/modernbert_oof_predictions.npz`.
   - Evaluates doc-centred `BGE-M3` logreg transfer baselines (`bge_doc_centred_qwen_only`, `bge_doc_centred_lofo`) alongside `modernbert_qwen_only` and `modernbert_lofo_multifamily` across `gemma_26b`, `granite_30b`, `pooled_unseen_gemma_granite`, and `lofo_train_gemma_granite` on `qwen` (`roc_auc`, `pr_auc`, `within_pair_accuracy`, `mean_score_gap`, `abs_pearson_r_with_topic_cosine`).
   - Audits unperturbed false-flag volume across ALL `6,037` natural sentences (`24` docs) at fixed thresholds `p >= 0.50`, `0.70`, `0.80`, `0.90` AND strictly doc-held-out OOF-calibrated `recall_at_1ff_per_doc`, `recall_at_3ff_per_doc`, `recall_at_5ff_per_doc` (`tau_k` calibrated strictly on `fold != k` natural sentences).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `32` pinned upstream files (`mv84` 13, `mv92` 1, `mv106` 5, `mv109` 2, `modernbert_large` 5, `bge_m3` 6) as raw bytes ONLY via `os.path.realpath`, without parsing any upstream JSON/JSONL/NPZ file, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `FIT_SEED = 120001`, `QUERY_SHUFFLE_SEED = 120002`, `BOOT_SEED = 120100`, `MV84_INIT_SEED = 84001` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g06_cross_family_transfer_verdict`:
     - `qwen_transfers_cross_family`: `modernbert_qwen_only` on `pooled_unseen_gemma_granite` achieves `roc_auc >= 0.75`, `ci_lo >= 0.70`, `|r_topic| <= 0.25`, AND both `gemma_26b` & `granite_30b` individually have `roc_auc >= 0.70`.
     - `partial_cross_family_transfer`: else if `modernbert_qwen_only` on `pooled_unseen_gemma_granite` achieves `roc_auc >= 0.65` AND `ci_lo >= 0.60`.
     - `qwen_family_overfit_or_null`: otherwise.
  2. `g06_lofo_multifamily_gain_verdict`:
     - `lofo_beats_qwen_only`: `modernbert_lofo_multifamily - modernbert_qwen_only` achieves `delta_roc_auc.ci_lo > 0.0` on `pooled_unseen_gemma_granite`.
     - `lofo_matches_or_trails_qwen_only`: otherwise.
  3. `g06_unperturbed_ff_volume_verdict`:
     - `actionable_corpus_ff_volume`: best cross-family-verified ModernBERT arm (`roc_auc >= 0.65` & `ci_lo >= 0.60`) has `unperturbed_ff_per_doc_at_p050 <= 5.0` OR `recall_at_5ff_per_doc >= 0.50` on `pooled_unseen_gemma_granite`.
     - `high_conf_actionable_ff_volume`: else if `unperturbed_ff_per_doc_at_p080 <= 5.0` AND `recall_at_p080 >= 0.40`.
     - `corpus_ff_volume_too_high`: otherwise.
  4. `g06_topic_confound_cross_family_verdict`:
     - `content_controlled_cross_family`: best unseen-family arm by finite `roc_auc` on `pooled_unseen_gemma_granite` achieves `roc_auc >= 0.65`, `ci_lo >= 0.60`, and `|r_topic| <= 0.25`.
     - `topic_confounded_or_weak`: otherwise.

## Step 2 Precondition (Mandatory Before Any LLM Call, GPU Fit, or Real-Data Read)

MV-120 Step 2 (`verify-freeze` -> `generate` + D-089 unloads -> `embed-rewrites` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`f6ee08b4d0cd`) | `af8c8fbe15` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`ce16ddfef9cc`) | `c2a807b5ee` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`11.075 s`) |
| Step 1 `freeze` + `verify-freeze` | `dc8b79d58d` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `32` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-120 Step 1 private file (`/work/embed-write/output/moves/mv120-r313/`):**
  - `freeze.json`: `982954291e0704552f97a8ada2ff8da2d866775d0b483672ee129829a88ac05f`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json`: `6f828a39d2e7a892baae676c24540e47a7ca39abaa183dfa8f3ea2dd2972379d`
  - `experiments/d112_g06_cross_family_and_corpus_ff_audit.py`: `c3598adb3d878c905909413294c1ca9c6bd7506d6d511998f4cfddf58e7fe884`
  - `experiments/d112_g06_register_fit_rescue.py`: `fd8878132f4b5fe3189da14fd289c6b828ab8d4809b20bc9a68ba7c7de307f76`
  - `experiments/d112_g06_register_fit_discovery.py`: `8a4894db2c638be42792084d70a0d3216696d23e26cc9035053c7e30aa0fe242`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_g03_embedding_discovery.py`: `cff03ba56a16c294f22628543410f29cbd3c3a1c774c6bf0c39990b8039dd1ab`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`32` files across `6` groups: `mv84` 13, `mv92` 1, `mv106` 5, `mv109` 2, `modernbert_large` 5, `bge_m3` 6):** all `32` upstream raw-byte SHA-256 digests (resolved via `os.path.realpath`) are pinned verbatim in `experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weight loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-120 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_cross_family_and_corpus_ff_audit verify-freeze \
  --out /work/embed-write/output/moves/mv120-r313 \
  --record experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json

# 2a. Unseen family 1: Google Gemma (gemma-26b via $GQ_MODEL) + card-agnostic D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=gemma-26b -e 120m -n "embed-write MV-120 Step 2 generate gemma_26b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_cross_family_and_corpus_ff_audit generate \
  --model-arm gemma_26b \
  --out /work/embed-write/output/moves/mv120-r313 \
  --record experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv120-r313/rewrite_summary_gemma_26b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'gemma-26b')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-120 gemma_26b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?gemma-26b(->c[02]\.gemma-26b)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 2b. Unseen family 2: IBM Granite (granite-4.1-30b via $GQ_MODEL) + card-agnostic D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=granite-4.1-30b -e 90m -n "embed-write MV-120 Step 2 generate granite_30b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_cross_family_and_corpus_ff_audit generate \
  --model-arm granite_30b \
  --out /work/embed-write/output/moves/mv120-r313 \
  --record experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv120-r313/rewrite_summary_granite_30b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'granite-4.1-30b')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-120 granite_30b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?granite-4\.1-30b(->c[02]\.granite-4\.1-30b)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 3. Offline CPU float32 BAAI/bge-m3 embeddings + mv92 parity check
/work/gpuqueue/bin/gq run -c cpu:8 -e 20m -n "embed-write MV-120 Step 2 embed-rewrites" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g06_cross_family_and_corpus_ff_audit embed-rewrites \
  --device cpu \
  --out /work/embed-write/output/moves/mv120-r313 \
  --record experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json

# 4. 4x 5-fold doc-held-out MV-84-init ModernBERT-large regimes + 6,037 natural sentences OOF scoring
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 120m -n "embed-write MV-120 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g06_cross_family_and_corpus_ff_audit fit \
  --out /work/embed-write/output/moves/mv120-r313 \
  --record experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json

# 5. Evaluate parity lock, cross-family transfer, 6,037-sentence FF audit, cluster bootstrap & 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 15m -n "embed-write MV-120 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_cross_family_and_corpus_ff_audit evaluate \
  --out /work/embed-write/output/moves/mv120-r313 \
  --record experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json
```
