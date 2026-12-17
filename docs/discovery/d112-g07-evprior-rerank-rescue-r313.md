# MV-110 · D-112 `G-07.2` Two-Layer Evidence-Prior Support Retrieval Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 219, D-115), freezing the next RTX 3090 local LLM run ahead per D-102. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing of all `17` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-110 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A528` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_evprior_rerank_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_candidates`, `verify`, `evaluate`, `evaluate_verdicts`, `format_rerank_prompt`, `validate_rerank_response`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_evprior_rerank_rescue.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `dd06466f3368f2f947de0b1a98453cee5b2074ea` under `gq` lease `68ff89f3a7`, green commit `70b009c559fe98b1c86012aacabe3904b583864e` under `gq` lease `6a91c0cbb5`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_evprior_rerank_rescue.json` (blinded top-20 listwise reranking prompt & 3-field strict JSON schema `ranked_candidate_ids`/`support_scores`/`reason_code`; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, 2-item synthetic smoke check, and explicit `truncated_max_tokens` tracking; position-blind retrieval & two-layer OOF L2-logistic specs; `<= 1e-12` parity lock against `MV-104`; seeds; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads handling `gq status` `->c0.`/`->c2.` routing; raw-byte SHA-256 digests for all `17` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv110-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `0d5d73202a` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

In `MV-104` (`docs/discovery/d112-g07-support-retrieval-and-cross-para-results-r313.md`), local-LLM listwise reranking recovered `+0.1253` to `+0.1400` `Recall@5` within its Stage-1 candidate pool (`82.8%`–`85.2%` of ceiling), but could not clear the proposed `G-07.2` `Recall@5 >= 0.80` bar because its Stage-1 pool was frozen to `hybrid_bge_bm25_rrf` top-15 (`Recall@15 = 0.5963`). Meanwhile, `MV-104`'s strictly position-blind evidence-prior OOF fast retriever (`hybrid_bge_bm25_evprior_oof`) reached `Recall@5 = 0.6140` and `Recall@15 = 0.7873` on `all_eligible` (`0.6881` / `0.8750` on `mv94_b2_74_slice`).

`MV-110` directly tests whether lifting Stage-1 to `hybrid_bge_bm25_evprior_oof` top-`20` (`TOP_K_RERANK = 20`) and applying dual local-LLM listwise reranking plus 5-fold doc-held-out OOF two-layer L2-logistic fusion rescues the `G-07.2` `Recall@5 >= 0.80` bar (100% offline/local, `$0.00` USD cloud spend):

1. **Position-Blindness & `MV-104` Parity Lock (`build-candidates` in Step 2, pure CPU):**
   - Strictly position-blind: **ZERO** distance, proximity, paragraph-index, or section-id features in any retriever, reranker, or two-layer fusion (`same_section_hit_share` is recorded strictly as a read-only diagnostic).
   - Reconstructs `MV-104`'s exact `250` `all_eligible` grounded claim+evidence paragraphs (`74` `mv94_b2_74_slice`, `6,037` eval sentences across `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds) and `hybrid_bge_bm25_evprior_oof` scores (strictly doc-held-out 5-fold L2-logistic over `[within_query_z_bge_m3_doc_centred, within_query_z_bm25_lexical, p_cites_source, p_quantified]`, `λ = 1.0`, `gtol = 1e-12`), verifying exact query parity against `mv104-r313/candidates_manifest.json` and `<= 1e-12` metric parity against `mv104-r313/results.json` (`Recall@5 = 0.6140`, `Recall@15 = 0.7873` on `all_eligible`; `0.6881` / `0.8750` on `mv94_b2_74_slice`).
   - Selects top-`20` candidates per query (`TOP_K_RERANK = 20`, or fewer only if a document has `< 20` candidates) from `hybrid_bge_bm25_evprior_oof`, deterministically shuffled (`random.Random(SHUFFLE_SEED + query_idx)`, `SHUFFLE_SEED = 110001`) before presenting to the LLM rerankers so candidate IDs carry zero Stage-1 rank leakage.
2. **Dual Local-LLM Listwise Reranking (`verify` in Step 2, both RTX 3090s in parallel via `$GQ_MODEL`, `$0.00` USD):**
   - `qwen4_35b`: `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`) and `qwen38_27b`: `llm=qwen3.8-27b-hq` (`max_tokens = 8192`), `temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600.0 s`, 2-item synthetic smoke check before any live prompt, resumable JSONL journals (`rerank_qwen4_35b.jsonl`, `rerank_qwen38_27b.jsonl`) + `verify_summary_{arm}.json`, card-agnostic `$GQ_MODEL` routing & placement-safe D-089 conditional unload.
   - Strict blinded listwise prompt over the `20` shuffled candidates returning strict JSON `{"ranked_candidate_ids": [...], "support_scores": {"1": 0..10, ...}, "reason_code": ...}` (fail-closed validation, deterministic tie-breaking by Stage-1 `hybrid_bge_bm25_evprior_oof` score for unranked/tied candidates).
3. **5-Fold Doc-Held-Out Evaluation (`evaluate` in Step 2, `BOOT_SEED = 110100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Evaluates **`7` arms** on both `all_eligible` (`n = 250`) and `mv94_b2_74_slice` (`n = 74`):
     1. `mv104_evprior_oof` (parity-checked fast baseline)
     2. `evprior_rerank_qwen4_35b`
     3. `evprior_rerank_qwen38_27b`
     4. `evprior_rerank_2m_qwen` (2-model Borda over the two LLM rerankers, tie-broken by Stage-1 OOF score)
     5. `two_layer_evprior_qwen4_oof` (5-fold doc-held-out L2-logistic over `[stage1_oof_score, rr_qwen4, norm_support_qwen4]`, training-fold standardized, `λ = 1.0`, `gtol = 1e-12`)
     6. `two_layer_evprior_qwen38_oof` (same with `qwen38_27b`)
     7. `two_layer_evprior_2m_oof` (same with both models: `[stage1_oof_score, rr_qwen4, norm_support_qwen4, rr_qwen38, norm_support_qwen38]`)
   - Metrics: `recall_at_5`, `hit_at_5`, `recall_at_1`, `recall_at_20` (Stage-1 ceiling), `mrr`, `ndcg_at_5`, `same_section_hit_share` (RO diagnostic), plus paired deltas vs `mv104_evprior_oof` and vs `evprior_rerank_*` (`two_layer` minus `rerank_only`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files (`mv84` 7, `mv90` 1, `mv92` 3, `mv94` 3, `mv104` 3) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_17_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `SHUFFLE_SEED = 110001`, `BOOT_SEED = 110100` (`all_eligible`), `BOOT_SEED + 1000 = 111100` (`mv94_b2_74_slice`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_2_rescue_bar_verdict` (evaluated on `all_eligible` across the 6 rescue arms):
     - `rescues_g07_2_bar`: any of the `6` rescue arms achieves `recall_at_5 >= 0.80` AND `ci_lo >= 0.75` on `all_eligible`.
     - `beats_mv104_below_g07_2_bar`: else if any of the `6` rescue arms has strictly positive `delta_recall_at_5.ci_lo > 0.0` vs `mv104_evprior_oof` on `all_eligible`.
     - `no_gain_over_mv104`: otherwise.
  2. `g07_2_two_layer_vs_rerank_only_verdict` (evaluated on `all_eligible`):
     - `two_layer_beats_rerank_only`: `two_layer_evprior_2m_oof - evprior_rerank_2m_qwen` has `delta_recall_at_5.ci_lo > 0.0` on `all_eligible`.
     - `rerank_only_matches_or_beats_two_layer`: otherwise.
  3. `g07_2_b2_slice_bar_verdict` (evaluated on `mv94_b2_74_slice` across the 6 rescue arms):
     - `b2_slice_clears_g07_2_bar`: any of the `6` rescue arms achieves `recall_at_5 >= 0.80` on `mv94_b2_74_slice`.
     - `b2_slice_below_g07_2_bar`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-110 Step 2 (`verify-freeze` -> `build-candidates` -> `verify --model-arm qwen4_35b` + D-089 unload & `verify --model-arm qwen38_27b` + D-089 unload in parallel -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`dd06466f3368`) | `68ff89f3a7` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`70b009c559fe`) | `6a91c0cbb5` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`2.014 s`) |
| Step 1 `freeze` + `verify-freeze` | `0d5d73202a` | `cpu:2` | 2 | 0 | `ok = true`, `17` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-110 Step 1 private file (`/work/embed-write/output/moves/mv110-r313/`):**
  - `freeze.json`: `f10a0bdd1cd6d858790f918b0bce67b33e71dc4ab6bd1385b388efba659c0502`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_evprior_rerank_rescue.json`: `60f7efcdfbed2ac4229b95e5506f6fa6ab5852ef14e4d87b6700e0d050a51d44`
  - `experiments/d112_g07_evprior_rerank_rescue.py`: `3b6cc7afc34dafa38eff919355a35e531d77f91d4f1b28b71ae5f9ddd6a21288`
- **Upstream audited inputs (`mv84` 7, `mv90` 1, `mv92` 3, `mv94` 3, `mv104` 3):** all `17` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_evprior_rerank_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-110 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_evprior_rerank_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv110-r313 \
  --record experiments/preregistration/d112_g07_evprior_rerank_rescue.json

# 2. Parity-lock MV-104 evprior OOF scores (<= 1e-12) and build shuffled top-20 candidate manifest
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-110 build-candidates" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_evprior_rerank_rescue build-candidates \
  --out /work/embed-write/output/moves/mv110-r313 \
  --record experiments/preregistration/d112_g07_evprior_rerank_rescue.json

# 3a. Verify arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 60m -n "embed-write MV-110 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_evprior_rerank_rescue verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv110-r313 \
  --record experiments/preregistration/d112_g07_evprior_rerank_rescue.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv110-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-110 qwen4_35b unload" -- bash -c '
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

# 4a. Verify arm 2: qwen38_27b (llm=qwen3.8-27b-hq via $GQ_MODEL, max_tokens=8192, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 90m -n "embed-write MV-110 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_evprior_rerank_rescue verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv110-r313 \
  --record experiments/preregistration/d112_g07_evprior_rerank_rescue.json

# 4b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv110-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-110 qwen38_27b unload" -- bash -c '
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

# 5. Evaluate all 7 arms (baseline + 3 rerankers + 3 OOF two-layer fusions) + emit pre-registered verdicts
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-110 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_evprior_rerank_rescue evaluate \
  --out /work/embed-write/output/moves/mv110-r313 \
  --record experiments/preregistration/d112_g07_evprior_rerank_rescue.json
```
