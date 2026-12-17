# MV-104 · D-112 `G-07.2` Within-Document Supporting-Passage Retrieval & Cross-Paragraph Support Verification: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 207, D-115), freezing the next RTX 3090 local LLM run ahead per D-102. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing of all `14` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-104 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A512` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_support_retrieval_and_cross_para.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_candidates`, `verify`, `evaluate`, `evaluate_verdicts`, `bm25_score_candidates`, `format_part_a_rerank_prompt`, `format_part_b_cross_para_prompt`, `validate_part_a_rerank_response`, `validate_part_b_cross_para_response`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_support_retrieval_and_cross_para.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `38efc2ee2701da96829d104403ede7c10b8e6e13` under `gq` lease `ce471432ff`, green commit `ded9d64850bb39c19b0d3fb34477db9821df053b` under `gq` lease `085667def3`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json` (Part A top-15 listwise reranking prompt & JSON schema; Part B decoupled cross-paragraph support verification prompt & 6-field JSON schema; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, and explicit `truncated_max_tokens` tracking; position-blind retrieval invariant; BM25/cosine/doc-centring/RRF/5-fold OOF L2-logistic specs; seeds; ensemble `cross_para_2m_qwen` rule; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads handling `gq status` `->c0.`/`->c2.` routing; raw-byte SHA-256 digests for all `14` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv104-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `7db5d3aeb8` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-091, D-112, D-115)

MV-104 tests two cleanly separated questions in one 100% offline/local Step 2 run (`$0.00` USD cloud spend):

1. **Part A — `G-07.2` Position-Blind Within-Document Masked-Evidence Retrieval (`Recall@5 >= 0.80` proposed bar):**
   - Aligns all `6,037` eval sentences across the `24` non-MV-33 discovery docs (`5` verbatim folds, `327` sections) between `mv84/{plan.json,sections_compat.jsonl,table_compat.jsonl,predictions.npz}` and `mv92/vectors.npz` (`bge_m3_indep`, `mv84_oof_hidden`), with fail-closed row count and finiteness checks.
   - Selects ALL eligible grounded claim+evidence paragraphs using `MV-94`'s exact `_build_part_b_items` eligibility rule (`>= 1` `MV-84` high-conf unhedged finding/mechanism + `>= 1` `cites_source`/`quantified` support sentence `S_pos(q)` + `0` `METHOD_ROLE` sentences + `>= 1` remaining sentence after removing `S_pos(q)`), tagging the exact `74`-pair `MV-94` `B2` subset (verified against `mv94/funnel_manifest.json`) so `evaluate` reports BOTH `all_eligible` AND `mv94_b2_74_slice`.
   - Candidate pool `C(q)` contains all other eval sentences of `doc(q)` excluding the remaining non-support sentences of paragraph `q` itself (`S_pos(q) ⊆ C(q)`). **Strictly position-blind:** no retriever or reranker uses paragraph distance, sentence-index distance, or section-id match features (`same_section_hit_share` is recorded strictly as a read-only diagnostic).
   - Evaluates `6` fast retrievers (`bm25_lexical`, `bge_m3_raw`, `bge_m3_doc_centred`, `mv84_oof_hidden`, `hybrid_bge_bm25_rrf`, `hybrid_bge_bm25_evprior_oof` strictly OOF 5-fold doc-held-out L2-logistic `lambda = 1.0, gtol = 1e-12`) plus `3` slow-layer local-LLM top-15 listwise rerankers (`rerank_qwen4_35b`, `rerank_qwen38_27b`, `rerank_2m_qwen`, presentation order deterministically shuffled with `rng(104100 + query_idx)` so Stage-1 rank cannot leak).
2. **Part B — `G-07.2 -> G-07.3` Cross-Paragraph Support Verification (`374` `MV-94` `B1` `C5_high_conf` Paragraphs + `74` `B2` Ablated Hard Negative Controls = `448` items):**
   - Loads the exact `374` `B1` (`unperturbed_c5_high_conf`) and `74` `B2` (`ablated`) paragraphs from `mv94/funnel_manifest.json` (fail-closed parity check).
   - Retrieves top-`5` strictly cross-paragraph candidate sentences from `doc(item)` using `hybrid_bge_bm25_rrf`, excluding all sentences in `target_para_idx` for `B1`, and excluding BOTH remaining sentences of `target_para_idx` AND deleted local support `S_pos` for `B2` (`ablated`).
   - Interleaves `B1` and `B2` blindly (`seed = 104201`) and queries `qwen4-35b-a3b-iq4` and `qwen3.8-27b-hq` for decoupled 6-field JSON verdicts (`makes_substantive_claim`, `cross_para_supported`, `best_support_score`, `supporting_candidate_ids`, `unsupported`, `reason_code`), evaluating `cross_para_qwen4_35b`, `cross_para_qwen38_27b`, and `cross_para_2m_qwen`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `14` pinned upstream files (`mv84` 7, `mv90` 1, `mv92` 3, `mv94` 3) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_14_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `BOOT_SEED_A = 104100`, `BOOT_SEED_B = 104200`, `PART_B_SHUFFLE_SEED = 104201`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`bool`):**
  1. `g07_2_retrieval_bar_verdict` (evaluated on `all_eligible` `recall_at_5`):
     - `fast_retrieval_clears_g07_2_bar`: any of the `6` fast retrievers achieves `recall_at_5 >= 0.80`.
     - `llm_rerank_clears_g07_2_bar`: else if any of the `3` slow LLM rerankers achieves `recall_at_5 >= 0.80` AND `delta_recall_at_5` vs `hybrid_bge_bm25_rrf` has `ci_lo > 0.0`.
     - `rerank_improves_below_g07_2_bar`: else if any slow LLM reranker achieves `delta_recall_at_5` vs `hybrid_bge_bm25_rrf` with `ci_lo > 0.0`.
     - `retrieval_below_g07_2_bar`: otherwise.
  2. `g07_2_retriever_comparison_verdict` (evaluated on `all_eligible` `recall_at_5`):
     - `hybrid_beats_bge_and_bm25`: `hybrid_bge_bm25_rrf` beats BOTH `bge_m3_doc_centred` (`ci_lo > 0.0`) AND `bm25_lexical` (`ci_lo > 0.0`).
     - `bge_beats_bm25_and_mv84`: else if `bge_m3_doc_centred` (or `bge_m3_raw`) beats BOTH `bm25_lexical` (`ci_lo > 0.0`) AND `mv84_oof_hidden` (`ci_lo > 0.0`).
     - `bm25_or_mv84_competitive_or_mixed`: otherwise.
  3. `cross_para_support_rescue_verdict` (evaluated across `cross_para_qwen4_35b`, `cross_para_qwen38_27b`, `cross_para_2m_qwen` — **same-arm gating**):
     - `cross_para_rescues_c5_with_specificity`: any single arm achieves `b1_unsupported_flags_per_doc <= 5.0` AND `b2_ablated_false_rescue_rate <= 0.35` AND `delta_supported_rate.ci_lo > 0.0`.
     - `cross_para_reduces_c5_below_10_ff`: else if any single arm achieves `b1_unsupported_flags_per_doc <= 10.0` AND `b2_ablated_false_rescue_rate <= 0.50`.
     - `cross_para_unrescued_or_nonspecific`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-104 Step 2 (`verify-freeze` -> `build-candidates` -> `verify --model-arm qwen4_35b` + D-089 unload -> `verify --model-arm qwen38_27b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`38efc2ee2701`) | `ce471432ff` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`ded9d64850bb`) | `085667def3` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`0.921 s`) |
| Step 1 `freeze` + `verify-freeze` | `7db5d3aeb8` | `cpu:2` | 2 | 0 | `ok = true`, `14` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-104 Step 1 private file (`/work/embed-write/output/moves/mv104-r313/`):**
  - `freeze.json`: `23e192e803ed63293a79d98322fdde9dbe5ef8149fe72bb0eb37646db345361c`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json`: `38a2f198421709fddc03b20a2e8a9df6ab507d756dd15cb3eba9c4aac03036af`
  - `experiments/d112_g07_support_retrieval_and_cross_para.py`: `8504410f2e639e8f3984d2d3ce3ea9066c4f2cfad66fe73d9ff20e1c4839b51e`
- **Upstream audited inputs (`mv84` 7, `mv90` 1, `mv92` 3, `mv94` 3):** all `14` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-104 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_support_retrieval_and_cross_para verify-freeze \
  --out /work/embed-write/output/moves/mv104-r313 \
  --record experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json

# 2. Build Part A position-blind masked-evidence candidates & Part B cross-paragraph candidate pools
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-104 build-candidates" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_support_retrieval_and_cross_para build-candidates \
  --out /work/embed-write/output/moves/mv104-r313 \
  --record experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json

# 3a. Verify arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-104 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_support_retrieval_and_cross_para verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv104-r313 \
  --record experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv104-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-104 qwen4_35b unload" -- bash -c '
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
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-104 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_support_retrieval_and_cross_para verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv104-r313 \
  --record experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json

# 4b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv104-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-104 qwen38_27b unload" -- bash -c '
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

# 5. Evaluate Part A (6 fast + 3 slow rerankers) & Part B (3 cross-para arms) + emit pre-registered verdicts
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-104 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_support_retrieval_and_cross_para evaluate \
  --out /work/embed-write/output/moves/mv104-r313 \
  --record experiments/preregistration/d112_g07_support_retrieval_and_cross_para.json
```
