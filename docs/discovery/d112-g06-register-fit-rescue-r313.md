# MV-109 · D-112 `G-06` Register-Fit Rescue — Fine-Tuned `MV-84`-Init `ModernBERT-large` Classifier & Cross-Model Local-LLM Register Judge (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`): Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** Step 1 blind freeze for `MV-109` (`G-06` register-fit rescue on `MV-106`'s frozen `459`-pair content-controlled dual-generator benchmark across `24` non-MV-33 discovery documents / `5` verbatim `MV-84` document folds; Round 218, freezing ahead per D-102). It is **NOT** a `G-06` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero model weight loads**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend (100% offline invariant I9).

- **Row & lane:** MV-109 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A527` (2026-12-17).
- **Module & tests:** `experiments/d112_g06_register_fit_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, `assert_cross_model_judge_separation`, `format_judge_prompt`, `validate_judge_schema`, `build_cross_model_judge_queries`, `build_d089_unload_command`, `fit`, `judge`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-06` passes), `tests/test_d112_g06_register_fit_rescue.py` (`5` tests, `0` failed, `0` skipped; TDD red commit `6b4c4c40e49cda7ccde3d5b153f1bcfc548c6487` under `gq` lease `8553c00753`, TDD green commit `1a1565339e5498c442c959819a51190dbf3c07e3` under `gq` lease `b9ba17f53e`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g06_register_fit_rescue.json` (fast-layer `MV-84`-init `ModernBERT-large` & latency specs, slow-layer strictly cross-model judge specs & prompts, 6-arm 5-fold OOF evaluation & parity lock specs, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 `gq` + D-089 unload commands, `9` code SHA-256 digests, and `23` pinned upstream raw-byte SHA-256 digests across `3` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv109-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `0bdbf9b0c9` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

Audited `MV-106` (`PR #1596`) showed that frozen `BAAI/bge-m3` doc-centred logistic regression ranks LLM rewrites above their content-matched corpus originals `80.94%` of the time same-generator and `74.56%` cross-generator, yet reaches only `0.6149` pooled cross-generator `ROC-AUC` (`0.6388` same-generator; `|r_topic| = 0.0738`). `MV-109` reuses `MV-106`'s exact frozen `459` `n_both_valid` content-controlled `(corpus, qwen4_35b)` and `(corpus, qwen38_27b)` pairs across `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds (`0` new rewrite generation, `$0.00` USD, 100% offline I9, private `test_half` untouched):

1. **Parity & Denominator Lock (`evaluate`):**
   - Reconstructs `MV-106`'s exact `459` `n_both_valid` pair set and verifies `<= 1e-12` parity against `mv106-r313/results.json` for `mv106_bge_doc_centred_logreg_oof` (`0.6149` pooled cross-gen `ROC-AUC`, `0.6388` pooled same-gen `ROC-AUC`, `0.7456` cross-gen `within_pair_accuracy`, `|r_topic| = 0.0738`) and `mv106_combined_all_oof` (`0.5937`).
   - Preserves `MV-106`'s exact `topic_cosine` control definition (`abs_pearson_r_with_topic_cosine` on corpus sentences).
2. **Fast Layer (`fit`, RTX 3090 PyTorch `gpu.3090:1` in Step 2, `/work/embed-write-train/venv/bin/python`):**
   - Fine-tunes `ModernBERT-large` (`395M`, mean-pooled non-pad tokens, `max_length = 256`, `6` epochs, `batch_size = 16`, `encoder_lr = 2e-5`, `head_lr = 1e-4`, `bfloat16` autocast on CUDA) initialized strictly from the fold-matched `mv84-r313/fold-{f}/shared-s84001.safetensors` encoder checkpoint (`170/170` exact encoder keys check, ignoring ONLY `heads.*`, zero test-fold leakage).
   - Trains TWO separate 5-fold models (`10` fold fits total, `FIT_SEED = 109001`):
     - `modernbert_large_trained_on_qwen4`: trained on `(corpus, qwen4_35b)` pairs (`folds != f`) -> evaluated same-gen on `qwen4_35b` and cross-gen on `qwen38_27b` (`folds == f`).
     - `modernbert_large_trained_on_qwen38`: trained on `(corpus, qwen38_27b)` pairs (`folds != f`) -> evaluated same-gen on `qwen38_27b` and cross-gen on `qwen4_35b` (`folds == f`).
   - Saves `modernbert_oof_predictions.npz`, `fit_summary.json`, and pure-inference single-sentence GPU latency `latency.json` (`median_ms`, `p95_ms`, `peak_vram_mb`) on fold-0 eval sentences (`batch_size = 1`, `cuda.synchronize()`, warmup `10`) to check `< 100 ms/sentence`.
3. **Slow Layer (`judge`, RTX 3090 local LLMs via `$GQ_MODEL` in Step 2, STRICTLY CROSS-MODEL — zero self-judging):**
   - `qwen4_on_qwen38` (`llm=qwen4-35b-a3b-iq4`, `max_tokens = 16384`) judges ONLY `qwen38_27b` rewrite vs corpus (`459 × 2 = 918` single-sentence blinded items, deterministically shuffled with `QUERY_SHUFFLE_SEED = 109002`).
   - `qwen38_on_qwen4` (`llm=qwen3.8-27b-hq`, `max_tokens = 8192`) judges ONLY `qwen4_35b` rewrite vs corpus (`459 × 2 = 918` single-sentence blinded items).
   - Blinded single-sentence prompt exposes ONLY the isolated sentence (zero pair/label/doc-id/section-id/generator leakage), requesting strict JSON `{"register_fit_score": int 0..10, "off_register_flag": bool, "reason_code": enum}`, mapped to `off_register_score = (10 - register_fit_score) / 10.0` (higher predicts LLM rewrite `y = 1`, matching `MV-106` polarity).
   - `temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600s`, 2-item synthetic smoke gate, resumable JSONL journals, strict `$GQ_MODEL` / `GQ_LEASE` guard, and card-agnostic D-089 conditional unload.
4. **Evaluation (`evaluate`, pure CPU in Step 2, `BOOT_SEED = 109100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Evaluates `6` arms on `cross_qwen4_to_qwen38`, `cross_qwen38_to_qwen4`, and `pooled_cross_generator` (primary), plus trained/BGE arms on `same_qwen4`, `same_qwen38`, and `pooled_same_generator`:
     1. `mv106_bge_doc_centred_logreg_oof` (parity baseline)
     2. `mv106_combined_all_oof` (parity baseline)
     3. `mv109_modernbert_large_oof` (`MV-84`-init fine-tuned encoder)
     4. `mv109_llm_cross_model_judge` (cross-model slow LLM `off_register_score`)
     5. `mv109_two_layer_modernbert_slow_oof` (5-fold OOF L2-logistic fusion of `[modernbert_logit, slow_score]`, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
     6. `mv109_two_layer_all_oof` (5-fold OOF L2-logistic fusion of `[mv106_bge_doc_centred, modernbert_logit, slow_score]`)

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `23` pinned upstream files (`mv84` 12, `mv106` 6, `modernbert_large` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL/NPZ file, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `FIT_SEED = 109001`, `QUERY_SHUFFLE_SEED = 109002`, `BOOT_SEED = 109100`, `MV84_INIT_SEED = 84001` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g06_rescue_bar_verdict`:
     - `rescues_g06_bar_cross_model`: any `mv109_*` arm achieves pooled cross-gen `roc_auc >= 0.80`, `ci_lo >= 0.75`, AND `abs_pearson_r_with_topic_cosine <= 0.25`.
     - `beats_mv106_below_g06_bar`: else if any `mv109_*` arm has significant positive `delta_roc_auc` (`ci_lo > 0.0`) vs `mv106_bge_doc_centred_logreg_oof`.
     - `no_gain_over_mv106`: otherwise.
  2. `g06_fast_vs_slow_verdict`:
     - `fast_modernbert_clears_or_matches_slow`: `mv109_modernbert_large_oof` clears `>= 0.80` cross-gen (`ci_lo >= 0.75`, `|r_topic| <= 0.25`) OR (`delta(slow - fast)` `ci_lo <= 0.0` while `mv109_modernbert_large_oof` beats `mv106_bge_doc_centred_logreg_oof` with `ci_lo > 0.0`).
     - `slow_llm_beats_fast_significantly`: else if `delta(slow - fast)` (`mv109_llm_cross_model_judge - mv109_modernbert_large_oof`) has `ci_lo > 0.0`.
     - `both_weak_below_bar`: otherwise.
  3. `g06_topic_confound_verdict`:
     - `content_controlled_register_signal`: best `mv109_*` pooled cross-gen arm by finite `roc_auc` has `roc_auc >= 0.65`, `ci_lo >= 0.60`, and `abs_pearson_r_with_topic_cosine <= 0.25`.
     - `topic_confounded_or_null`: otherwise.
  4. `trained_latency_viability_verdict`:
     - `under_100ms_per_sentence`: `0.0 < median_ms < 100.0` AND `0.0 < p95_ms < 100.0`.
     - `over_100ms_per_sentence`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Fit, LLM Call, or Real-Data Read)

MV-109 Step 2 (`verify-freeze` -> `fit` + `judge` + D-089 unloads -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`6b4c4c40e49c`) | `8553c00753` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`1a1565339e54`) | `b9ba17f53e` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`5.956 s`) |
| Step 1 `freeze` + `verify-freeze` | `0bdbf9b0c9` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `23` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-109 Step 1 private file (`/work/embed-write/output/moves/mv109-r313/`):**
  - `freeze.json`: `b1153215a9be73fdc2e5786ab68a3cdb232263ca7c4c7b63cc83666a10d2ba45`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g06_register_fit_rescue.json`: `f0d9798dbef043b1510f0fae3b4fc132f8b9b13decc4842a98da1803e0da2cde`
  - `experiments/d112_g06_register_fit_rescue.py`: `fd8878132f4b5fe3189da14fd289c6b828ab8d4809b20bc9a68ba7c7de307f76`
  - `experiments/d112_g06_register_fit_discovery.py`: `8a4894db2c638be42792084d70a0d3216696d23e26cc9035053c7e30aa0fe242`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84` 12, `mv106` 6, `modernbert_large` 5):** all `23` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g06_register_fit_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weight loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-109 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv109-r313 \
  --record experiments/preregistration/d112_g06_register_fit_rescue.json

# 2. Fast layer: 2x 5-fold MV-84-init ModernBERT-large register classifiers + fold-0 latency benchmark
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 45m -n "embed-write MV-109 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g06_register_fit_rescue fit \
  --out /work/embed-write/output/moves/mv109-r313 \
  --record experiments/preregistration/d112_g06_register_fit_rescue.json

# 3a. Slow layer cross-model judge 1: qwen4-35b-a3b-iq4 judges ONLY qwen38_27b vs corpus + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-109 Step 2 judge qwen4_on_qwen38" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue judge \
  --judge-arm qwen4_on_qwen38 \
  --out /work/embed-write/output/moves/mv109-r313 \
  --record experiments/preregistration/d112_g06_register_fit_rescue.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv109-r313/judge_summary_qwen4_on_qwen38.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-109 qwen4_on_qwen38 unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 3b. Slow layer cross-model judge 2: qwen3.8-27b-hq judges ONLY qwen4_35b vs corpus + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-109 Step 2 judge qwen38_on_qwen4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue judge \
  --judge-arm qwen38_on_qwen4 \
  --out /work/embed-write/output/moves/mv109-r313 \
  --record experiments/preregistration/d112_g06_register_fit_rescue.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv109-r313/judge_summary_qwen38_on_qwen4.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-109 qwen38_on_qwen4 unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 4. Evaluate 6 arms + MV-106 parity lock + 2,000-draw cluster bootstrap + 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-109 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue evaluate \
  --out /work/embed-write/output/moves/mv109-r313 \
  --record experiments/preregistration/d112_g06_register_fit_rescue.json
```
