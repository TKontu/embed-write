# MV-108 · D-112 Two-Layer Zero-Truncation `MV-102` Placement Funnel (`r85`/`r80`/`r75`) -> Strong Local LLM Verifier: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 216, D-115) directly following D-023-audited `MV-102` (`PR #1594`, zero-truncation long-context 3-seed `ModernBERT-large`, `hybrid_mv102_mv97_bge_oof` `ROC-AUC = 0.9232`, `PR-AUC = 0.5240`, `+0.1447 PR-AUC` on `>2048`-token sections) and D-023-audited `MV-103` (`PR #1587`, `two_layer_mv99_qwen2m_oof` `PR-AUC = 0.6620`, `1.3333 FF/doc` at `R50` — just `0.33 FF/doc` above the `G-05 <= 1.0 FF/doc` bar), freezing the next RTX 3090 local LLM run ahead per D-102. It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing of all `37` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-108 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A523` (2026-12-17).
- **Module & tests:** `experiments/d112_mv102_zero_trunc_funnel_placement.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_funnel`, `verify`, `evaluate`, `evaluate_verdicts`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_mv102_zero_trunc_funnel_placement.py` (`5` tests, `0` failed, `0` skipped; TDD red commit `2a7d8d221e66b257860cc5f63c1d118337cdba81` under `gq` lease `87ec97649c`, green commit `ed7016f55143a3f85aced5b77ee4f146afbfe0f7` under `gq` lease `d7b2ced6df`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json` (verbatim `MV-94`/`MV-96`/`MV-100`/`MV-103` Part A blinded prompt template & JSON schema; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, and explicit `truncated_max_tokens` tracking; 3-tier OOF funnel `r85` -> `r80` -> `r75` cap `2,000` + fail-closed 3-source `MV-96` + `MV-100` + `MV-103` overlap prompt-hash & cross-source consistency reuse policy; seeds; 4-feature OOF logistic specs; stratified `>2048`-token vs `<=2048`-token diagnostic spec; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads with escaped ERE regex; raw-byte SHA-256 digests for all `37` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv108-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `7b672642d4` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-112, D-115)

MV-108 tests whether upgrading Stage 1 of the two-layer placement architecture from `MV-99` (`max_length = 2048`, `25.2%` eval sentences truncated) to `MV-102`'s zero-truncation 3-seed long-context hybrid (`hybrid_mv102_mv97_bge_oof`, `n_eval_truncated_sentences = 0`, `ROC-AUC = 0.9232`) closes `MV-103`'s final `0.33 FF/doc` gap to the `G-05` operational placement bar (`P@R50 >= 0.70`, `R@R50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`) in a 100% offline/local Step 2 run (`$0.00` USD cloud spend):

1. **Exact denominator:** `MV-91`/`MV-94`/`MV-96`/`MV-97`/`MV-99`/`MV-100`/`MV-102`/`MV-103`'s exact **`5,208`-item denominator** (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery docs / `5` verbatim folds; private `test_half` untouched).
2. **Stage-1 zero-truncation OOF funnel (`build-funnel`):**
   - Recomputes strictly OOF `MV-102` `hybrid_mv102_mv97_bge_oof` (5-fold L2-logistic over `[bge_centred_loo, mv97_trained_modernbert_base, mv102_longctx_large_ens3]`, `lambda = 1.0`, `gtol = 1e-12`, parity-checked `<= 1e-12` against `mv102-r313/results.json` and `mv103-r313/results.json`).
   - Selects strictly OOF per-fold training recall thresholds `tau_k` on `fold != k` targeting **`>= 0.85` (`r85`)**, with deterministic 3-tier fallback to **`r80`** then **`r75`** if `n_funnel_candidates > 2,000`.
   - Performs fail-closed **3-source verbatim reuse** across `mv96-r313`, `mv100-r313`, and `mv103-r313` `part_a_{qwen4_35b,qwen38_27b}.jsonl` ONLY after SHA-256 prompt-text equivalence verification against `mv94/funnel_manifest.json`, `mv100/funnel_manifest.json`, and `mv103/funnel_manifest.json` (plus cross-source parsed judgment consistency checks on multi-source overlaps; priority order `mv96` -> `mv100` -> `mv103`). Any candidate absent from the verified 3-source union is flagged as an unseen `MV-102` delta item.
3. **Stage-2 delta slow-LLM verification (`verify`):**
   - Queries `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via `$GQ_MODEL` (`temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600.0 s`, 2-item synthetic smoke batch, resumable JSONL journals, strict `$GQ_MODEL` runtime guard, card-agnostic D-089 unloads) ONLY on unseen delta items, using the exact verbatim blinded Part A prompt of `MV-94`/`MV-96`/`MV-100`/`MV-103` (zero labels, zero fast scores, zero metadata leakage). Non-funnel items receive `slow_score = 0.0`.
4. **Evaluation (`evaluate`, `BOOT_SEED = 108100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Evaluates `6` primary MV-108 arms (`mv108_mv102_funnel_qwen4`, `mv108_mv102_funnel_qwen38`, `mv108_mv102_funnel_2m_qwen`, and strictly OOF 4-feature L2-logistic fusions `two_layer_mv102_qwen4_oof`, `two_layer_mv102_qwen38_oof`, `two_layer_mv102_qwen2m_oof` over standardized `[bge_centred_loo, mv97_trained_modernbert_base, mv102_longctx_large_ens3, slow_qwen*]`, `lambda = 1.0`, `gtol = 1e-12`) against `<= 1e-12` parity-checked baselines (`fast_bge_centred_loo`, `mv102_longctx_large_ens3`, `hybrid_mv102_mv97_bge_oof`, `mv103_mv99_funnel_2m_qwen`, `two_layer_mv99_qwen2m_oof`).
   - Reports stratified `>2048`-token vs `<=2048`-token diagnostics (using `MV-102`'s exact `eval_section_exceeded_2048` mask) with paired deltas and 95% whole-doc cluster bootstrap CIs.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `37` pinned upstream files (`mv84` 7, `mv91` 1, `mv94` 3, `mv96` 4, `mv97` 3, `mv99` 3, `mv100` 5, `mv102` 3, `mv103` 5, `v3_units` 1, `v3_vectors` 2) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ/NPY file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_37_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `BOOT_SEED = 108100`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `mv108_placement_g05_verdict` (over `6` primary MV-108 arms):
     - `rescues_placement_to_g05_bar`: any primary arm clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv103_below_g05_bar`: otherwise, if any primary arm achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `two_layer_mv99_qwen2m_oof`.
     - `no_gain_over_mv103`: otherwise.
  2. `mv108_longctx_funnel_gain_verdict` (stratified `>2048`-token stratum):
     - `longctx_funnel_lifts_long_sections`: `exceeded_2048` stratum is non-empty with both classes AND any primary arm achieves `>2048`-token `delta_pr_auc.ci_lo > 0.0` vs `two_layer_mv99_qwen2m_oof`.
     - `longctx_funnel_neutral_or_mixed`: otherwise.
  3. `mv108_two_layer_vs_funnel_only_verdict`:
     - `two_layer_beats_funnel_only`: `two_layer_mv102_qwen2m_oof - mv108_mv102_funnel_2m_qwen` achieves `delta_pr_auc.ci_lo > 0.0`.
     - `funnel_only_matches_or_beats_two_layer`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-108 Step 2 (`verify-freeze` -> `build-funnel` -> `verify --model-arm qwen4_35b` + D-089 unload -> `verify --model-arm qwen38_27b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`2a7d8d221e66`) | `87ec97649c` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`ed7016f55143`) | `d7b2ced6df` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`3.498 s`) |
| Step 1 `freeze` + `verify-freeze` | `7b672642d4` | `cpu:2` | 2 | 0 | `ok = true`, `37` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-108 Step 1 private file (`/work/embed-write/output/moves/mv108-r313/`):**
  - `freeze.json`: `45ab82618024723f3cf7a15b8b5c6ef33a8d5e2a78e26b6d55a1ed8a8e796655`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json`: `d568d8e1eccb0dd632c3cb4b15b450af7828c2093ff8f1cea3f0430d7efc396a`
  - `experiments/d112_mv102_zero_trunc_funnel_placement.py`: `0c995772f8cfc98e413075b6e210136ac85f5deceda337a93804db39ffb47bcf`
- **Upstream audited inputs (`mv84` 7, `mv91` 1, `mv94` 3, `mv96` 4, `mv97` 3, `mv99` 3, `mv100` 5, `mv102` 3, `mv103` 5, `v3_units` 1, `v3_vectors` 2):** all `37` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-108 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement verify-freeze \
  --out /work/embed-write/output/moves/mv108-r313 \
  --record experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json

# 2. Build OOF r85->r80->r75 funnel on MV-102 hybrid_mv102_mv97_bge_oof + 3-source reuse provenance
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-108 build-funnel" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement build-funnel \
  --out /work/embed-write/output/moves/mv108-r313 \
  --record experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json

# 3a. Verify arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, unseen delta only, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-108 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv108-r313 \
  --record experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv108-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-108 qwen4_35b unload" -- bash -c '
  base="${1#c[02].}"
  n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }
  . /work/gpuqueue/.env
  running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") &&
    cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") ||
    { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }
  [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }
  for cid in $cids; do
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"
  done' _ "$MODEL_ID"

# 4a. Verify arm 2: qwen38_27b (llm=qwen3.8-27b-hq via $GQ_MODEL, max_tokens=8192, unseen delta only, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-108 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv108-r313 \
  --record experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json

# 4b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv108-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-108 qwen38_27b unload" -- bash -c '
  base="${1#c[02].}"
  n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }
  . /work/gpuqueue/.env
  running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") &&
    cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") ||
    { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }
  [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }
  for cid in $cids; do
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"
  done' _ "$MODEL_ID"

# 5. Offline evaluation (MV-91..MV-103 parity <= 1e-12, 4-feature OOF logistic, stratified >2048, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-108 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv102_zero_trunc_funnel_placement evaluate \
  --out /work/embed-write/output/moves/mv108-r313 \
  --record experiments/preregistration/d112_mv102_zero_trunc_funnel_placement.json
```
