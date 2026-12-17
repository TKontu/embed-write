# MV-119 · D-112 `G-07.2` Context-Enriched Top-40 Listwise Local-LLM Support Retrieval Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 243, D-115), freezing the next dual RTX 3090 local-LLM run ahead per D-102. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL/NPZ parsing of any upstream file** (raw-byte SHA-256 hashing of all `11` pinned upstream files via `os.path.realpath` ONLY), **zero `numpy.load` calls**, **zero model weight loads**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-119 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A554` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_ctx40_support_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_context`, `rerank`, `evaluate`, `evaluate_verdicts`, `format_rerank_prompt`, `build_rerank_json_schema`, `validate_rerank_response`, `assert_no_query_paragraph_leakage`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_ctx40_support_rescue.py` (`5` tests, `0` failed, `0` skipped; TDD red commit `467859201d42409ca946763b24323b30bf412b86` under `gq` lease `2ba6556a9a`, green commit `9c53fa1fe1b52d363bc52d04426a152a303dadd0` under `gq` lease `d29d051dee`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_ctx40_support_rescue.json` (blinded context-enriched top-40 listwise reranking prompt & per-query dynamic `enum` JSON schema `ranked_supports`/`reason_code`; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, 2-item synthetic smoke check, and explicit `truncated_max_tokens` tracking; position-blind retrieval & two-layer OOF L2-logistic specs; `<= 1e-12` parity locks against `MV-104`, `MV-110`, and `MV-112`; seeds; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads handling `gq status` `->c0.`/`->c2.` routing; raw-byte SHA-256 digests for all `11` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv119-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `7aa251f362` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

Audited `MV-110` (`0.6863` `Recall@5`), `MV-112` (`0.6930`), and `MV-115` (`0.6877`) left two concrete bottlenecks open on `G-07.2` (`Recall@5 >= 0.80` proposed bar):
1. **Top-20 ceiling bottleneck:** `MV-110`'s local-LLM listwise rerankers only saw Stage-1 top-20 (`Recall@20 = 0.8197`), whereas `MV-112`'s exact top-40 pool lifts the ceiling to `Recall@40 = 0.8900`.
2. **Bare-sentence context bottleneck:** `MV-110` presented bare isolated candidate sentences without their containing section heading or surrounding intra-paragraph sentences, making pronouns, experimental subjects, and quantitative citations ambiguous.

`MV-119` directly attacks both bottlenecks simultaneously (100% offline/local I9, `$0.00` USD cloud spend):

1. **Context-Enriched Position-Blind Top-40 Manifest (`build-context` in Step 2, pure CPU):**
   - Reuses `mv112-r313/candidates_manifest.json` (`250` `all_eligible` queries, `74` `mv94_b2_74_slice`, `<= 40` candidates/query, `Recall@40 = 0.8900`) and `mv84-r313/{sections_compat.jsonl,table_compat.jsonl}`.
   - Enriches every candidate with its sanitized section heading (leading numeric section prefixes stripped) plus strictly intra-paragraph `[prev_sent] <<CANDIDATE>> cand_sent <</CANDIDATE>> [next_sent]` local context bounded strictly to `cand.para_idx`.
   - **Zero query-paragraph leakage invariant:** for any candidate with `(cand.doc, cand.section, cand.para_idx) == (query.doc, query.section, query.para_idx)`, `prev_sent` and `next_sent` are strictly suppressed (`None`), and `assert_no_query_paragraph_leakage()` plus `remaining_eval_idxs` overlap checks fail closed if any neighbor ever comes from the query paragraph.
   - Assigns deterministic shuffled `1..K` presentation IDs (`random.Random(SHUFFLE_SEED + query_idx)`, `SHUFFLE_SEED = 119001`), strictly position-blind (zero numeric doc/section/paragraph indices, zero distance features, independent of Stage-1 score/rank).
2. **Dual RTX 3090 Context-Enriched Top-40 Listwise Reranking (`rerank` in Step 2, both 3090s in parallel via `$GQ_MODEL`, `$0.00` USD):**
   - `qwen4_35b`: `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`) and `qwen38_27b`: `llm=qwen3.8-27b-hq` (`max_tokens = 8192`), `temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600.0 s`, 2-item synthetic smoke check before any live corpus prompt, resumable JSONL journals (`ctx40_rerank_qwen4_35b.jsonl`, `ctx40_rerank_qwen38_27b.jsonl`) + `rerank_summary_{arm}.json`, card-agnostic `$GQ_MODEL` routing & placement-safe D-089 conditional unload.
   - Uses a per-query dynamic `enum` JSON schema (`build_rerank_json_schema(k)`, constraining `candidate_id` to `enum: [1..K]`, `maxItems: min(10, K)`, `support_score: 0.0..1.0`, `reason_code`) so no invalid candidate ID can ever be returned.
3. **5-Fold Doc-Held-Out Evaluation & Two-Layer Fusion (`evaluate` in Step 2, `BOOT_SEED = 119100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Parity-locks `<= 1e-12` against `MV-104` (`0.6140`), `MV-110` (`0.6863`), and `MV-112` (`0.6930`) across `all_eligible` (`250`) and `mv94_b2_74_slice` (`74`).
   - Evaluates **`6` primary arms** (`ctx40_rerank_qwen4_35b`, `ctx40_rerank_qwen38_27b`, `ctx40_rerank_2m_qwen` Borda, `two_layer_ctx40_qwen4_oof`, `two_layer_ctx40_qwen38_oof`, `two_layer_ctx40_2m_oof`) plus diagnostic `two_layer_ctx40_plus_mv110_2m_oof` (strictly fold-isolated 5-fold doc-held-out OOF L2-logistic, `λ = 1.0`, `gtol = 1e-12`, standardized inside each training fold).
   - Metrics: `recall_at_5`, `hit_at_5`, `recall_at_1`, `recall_at_40`, `mrr`, `ndcg_at_5`, plus read-only diagnostics `same_section_hit_share` and `ranks_21_to_40_recovery_rate`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `11` pinned upstream files (`mv84` 2, `mv104` 1, `mv110` 4, `mv112` 3, `v3_units` 1) as raw bytes via `os.path.realpath` ONLY, never parse any upstream JSON/JSONL/NPZ file, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_hashes_11_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes and a symlinked `v3_units` target).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `SHUFFLE_SEED = 119001`, `BOOT_SEED = 119100` (`all_eligible`), `BOOT_SEED + 1000 = 120100` (`mv94_b2_74_slice`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_2_ctx40_rescue_bar_verdict` (evaluated on `all_eligible` across the 6 primary arms):
     - `rescues_g07_2_bar`: any of the `6` primary arms achieves `recall_at_5 >= 0.80` AND `ci_lo >= 0.75` on `all_eligible`.
     - `beats_mv110_and_mv112_below_bar`: otherwise, if any of the `6` primary arms has strictly positive `delta_recall_at_5.ci_lo > 0.0` vs BOTH `MV-110` `two_layer_evprior_qwen38_oof` (`0.6863`) and `MV-112` `two_layer_evprior_xenc_qwen2m_oof` (`0.6930`) on `all_eligible`.
     - `no_gain_over_mv110_and_mv112`: otherwise.
  2. `g07_2_ctx40_vs_bare_top20_verdict` (evaluated on `all_eligible`):
     - `ctx40_beats_bare_top20_significantly`: `ctx40_rerank_2m_qwen - mv110_evprior_rerank_2m_qwen` has `delta_recall_at_5.ci_lo > 0.0` on `all_eligible`.
     - `ctx40_neutral_or_worse_than_bare_top20`: otherwise.
  3. `g07_2_ctx40_b2_slice_verdict` (evaluated on `mv94_b2_74_slice` across the 6 primary arms):
     - `b2_slice_clears_g07_2_bar`: any of the `6` primary arms achieves `recall_at_5 >= 0.80` on `mv94_b2_74_slice`.
     - `b2_slice_below_g07_2_bar`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-119 Step 2 (`verify-freeze` -> `build-context` -> parallel `rerank --model-arm qwen4_35b` + D-089 unload & `rerank --model-arm qwen38_27b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`467859201d42`) | `2ba6556a9a` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`9c53fa1fe1b5`) | `d29d051dee` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`1.417 s`) |
| Step 1 `freeze` + `verify-freeze` | `7aa251f362` | `cpu:2` | 2 | 0 | `ok = true`, `11` upstream raw-byte hashes via `realpath`, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-119 Step 1 private file (`/work/embed-write/output/moves/mv119-r313/`):**
  - `freeze.json`: `a728957a955a6c277fa14d37b715e61d70d140940142cfec1113706265459816`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_ctx40_support_rescue.json`: `d3037a81292823e0f399d04d23aec970c0889ea2c56f712dac7a62f50fe8f6c9`
  - `experiments/d112_g07_ctx40_support_rescue.py`: `2ee275a0440b335d6c8ade7ab8fb108b0a056ef863b305e9967b1f589fc1e3e9`
- **Upstream audited inputs (`11` pinned files total: `mv84` 2, `mv104` 1, `mv110` 4, `mv112` 3, `v3_units` 1):**
  - `mv84/sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
  - `mv84/table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
  - `mv104/results.json`: `cb84c963ac9ac6aa1d0786a29cd2a367dda7ec8e2649c65a93486cd5da083253`
  - `mv110/candidates_manifest.json`: `974b6484fb787aa3eb3f861c6404cb669e8a46261af34765001096acd8cf396f`
  - `mv110/rerank_qwen4_35b.jsonl`: `e8ae0cac314849ceeed2a1b8201d151b1c98e4728279c5d87225ab6afca576ea`
  - `mv110/rerank_qwen38_27b.jsonl`: `cf13726a1721d5472a9f01cdf51df504d20c2336435518ae41e8973ec2449631`
  - `mv110/results.json`: `03b2e8ca51313f360f1e4776f388aed39fa99ffc626f0b066cc862b15f1ab203`
  - `mv112/candidates_manifest.json`: `0017ee039d00a8b7dca2e262964650b2ba642a840e7c99166ceee94ae2a2e76a`
  - `mv112/oof_xenc_scores.json`: `e2099392509d27284da4eee7a0fb2c94cea5494f3fda2b53789557e048277509`
  - `mv112/results.json`: `5f74581ebe95b44122ab61d15e2a97f0b1a5b96d01b8597a12ae67b693c8bb8f`
  - `v3_units/units-sentence.jsonl`: `67bd4ab68d2532bbf0ba43cee13457fc74c76cb06b9cd1a15234d91c7737cdef`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes via realpath only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-119 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_ctx40_support_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv119-r313 \
  --record experiments/preregistration/d112_g07_ctx40_support_rescue.json

# 2. Build context-enriched position-blind top-40 manifest (pure CPU, zero query-paragraph leakage)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-119 build-context" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_ctx40_support_rescue build-context \
  --out /work/embed-write/output/moves/mv119-r313 \
  --record experiments/preregistration/d112_g07_ctx40_support_rescue.json

# 3a. Rerank arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-119 Step 2 rerank qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_ctx40_support_rescue rerank \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv119-r313 \
  --record experiments/preregistration/d112_g07_ctx40_support_rescue.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv119-r313/rerank_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-119 qwen4_35b unload" -- bash -c '
  base="${1#c[02].}"
  n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?${base}(->c[02]\.${base})?( |$)")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }
  . /work/gpuqueue/.env
  running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") &&
    cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") ||
    { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }
  [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }
  for cid in $cids; do
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"
  done' _ "$MODEL_ID"

# 4a. Rerank arm 2: qwen38_27b (llm=qwen3.8-27b-hq via $GQ_MODEL, max_tokens=8192, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-119 Step 2 rerank qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_ctx40_support_rescue rerank \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv119-r313 \
  --record experiments/preregistration/d112_g07_ctx40_support_rescue.json

# 4b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv119-r313/rerank_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-119 qwen38_27b unload" -- bash -c '
  base="${1#c[02].}"
  n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?${base}(->c[02]\.${base})?( |$)")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }
  . /work/gpuqueue/.env
  running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") &&
    cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") ||
    { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }
  [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }
  for cid in $cids; do
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"
  done' _ "$MODEL_ID"

# 5. Evaluate all baselines, 6 primary ctx40 arms, and diagnostic arm + emit exhaustive 3-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-119 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_ctx40_support_rescue evaluate \
  --out /work/embed-write/output/moves/mv119-r313 \
  --record experiments/preregistration/d112_g07_ctx40_support_rescue.json
```
