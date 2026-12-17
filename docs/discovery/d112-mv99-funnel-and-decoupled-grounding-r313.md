# MV-103 · D-112 MV-99 Hybrid Funnel (`r85`) & Decoupled `0..10` `evidence_support_score` `G-07.3` Local-Grounding Verifier: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 203, D-115) directly following D-023-audited `MV-99` (`PR #1579`, `PR-AUC = 0.4931`, `ROC-AUC = 0.9162`) and D-023-audited `MV-100` (`PR #1581`, `P@R50 = 0.6851`, `PR-AUC = 0.5747`, Part B `local_evidence_present_rate` drop `-44.6 pp` masked by `has_empirical_claim` collapse), freezing the next RTX 3090 local LLM run ahead per D-102. It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing of all `36` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-103 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A509` (2026-12-17).
- **Module & tests:** `experiments/d112_mv99_funnel_and_decoupled_grounding.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_funnel`, `verify`, `evaluate`, `evaluate_verdicts`, `format_part_b_decoupled_prompt`, `validate_part_b_decoupled_response`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-05`/`G-07` pass), `tests/test_d112_mv99_funnel_and_decoupled_grounding.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `40cf0046b0225167aeff458943351066ccaaf2d2` under `gq` lease `e1030b7600`, green commit `54f7640907702c05c18cb7a1bf6f06c34e130bb8` under `gq` lease `3fff02a3b9`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json` (verbatim `MV-94`/`MV-96`/`MV-100` Part A blinded prompt template & JSON schema; strictly blinded paragraph-only decoupled Part B prompt template & 6-field JSON schema with `makes_substantive_claim` and `0..10` `evidence_support_score`; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, and explicit `truncated_max_tokens` tracking; OOF `r85` funnel + `r80` fallback + fail-closed 2-source `MV-96` + `MV-100` overlap prompt-hash & consistency reuse policy; seeds; 4-feature OOF logistic specs; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads with properly escaped ERE regex handling `gq status` `->c0.`/`->c2.` routing; raw-byte SHA-256 digests for all `36` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv103-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `2023bd66af` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-091, D-112, D-115)

MV-103 tests two cleanly separated questions in one 100% offline/local Step 2 run (`$0.00` USD cloud spend):

1. **Part A — `G-05` Placement via `MV-99` `hybrid_mv84_large_mv97_bge_oof` High-Recall Funnel (`r85`) + Strong Local Verifiers (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`, Reusing Verified `MV-96` + `MV-100` Part A Judgments):**
   - On `MV-91`/`MV-94`/`MV-96`/`MV-97`/`MV-99`/`MV-100`'s **exact `5,208`-item denominator** (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds, private `test_half` untouched), `build-funnel` recomputes strictly OOF L2-logistic `hybrid_mv84_large_mv97_bge_oof` over `[bge_centred_loo, mv97_trained_modernbert_base, mv99_mv84_init_modernbert_large]` (parity-checked `<= 1e-12` against `mv99-r313/results.json`) and selects strictly OOF per-fold thresholds `tau_k` on training folds `fold != k` targeting **`>= 0.85` training recall (`r85`, deterministic fallback to `r80` if `n_funnel_candidates > 2,000`)**.
   - Uses the exact verbatim blinded Part A placement prompt of `MV-94`/`MV-96`/`MV-100` (`experiments/d112_two_layer_slow_verifier.py`). On every overlapping item already verified in `mv96-r313/part_a_{qwen4_35b,qwen38_27b}.jsonl` (via `mv94-r313/funnel_manifest.json`) or `mv100-r313/part_a_{qwen4_35b,qwen38_27b}.jsonl` (via `mv100-r313/funnel_manifest.json`), `verify` verifies exact prompt-text SHA-256 identity and `status == 'ok'` (and cross-source parsed consistency on double overlap, preferring `MV-96`, fail-closed on any mismatch), querying local LLMs ONLY on truly unseen delta candidates. Non-funnel items receive `slow_score = 0.0`.
   - Evaluates baselines (`fast_bge_centred_loo`, `mv99_mv84_init_modernbert_large`, `mv99_hybrid_mv84_large_mv97_bge_oof`, `mv96_bge_funnel_2m_qwen`, `mv100_mv97_funnel_2m_qwen`, `two_layer_mv97_qwen2m_oof`, parity-checked `<= 1e-12` vs `mv91`/`mv94`/`mv96`/`mv97`/`mv99`/`mv100`) against `6` primary MV-103 arms (`mv103_mv99_funnel_qwen4`, `mv103_mv99_funnel_qwen38`, `mv103_mv99_funnel_2m_qwen`, and strictly OOF 4-feature L2-logistic fusions `two_layer_mv99_qwen4_oof`, `two_layer_mv99_qwen38_oof`, `two_layer_mv99_qwen2m_oof` over standardized `[bge_centred_loo, mv97_trained_modernbert_base, mv99_mv84_init_modernbert_large, slow_qwen*]` with `lambda = 1.0`, `gtol = 1e-12`), plus binary `misplaced == true` operating points, `target_paragraph_hit_rate`, and paired deltas vs `mv99_hybrid_mv84_large_mv97_bge_oof`, `mv100_mv97_funnel_2m_qwen`, and `two_layer_mv97_qwen2m_oof`.
2. **Part B — Decoupled `G-07.3` Local-Evidence Grounding (`374` `C5_high_conf` paragraphs + `74` intact/ablated pairs = `522` items verbatim from `mv94-r313/funnel_manifest.json`):**
   - Uses a strictly blinded paragraph-only prompt presenting **ONLY `<<<TARGET_PARAGRAPH>>>`** (zero surrounding section paragraphs, zero ablation/metadata hints), outputting strict 6-field decoupled JSON: `{"makes_substantive_claim": bool, "evidence_support_score": int (0..10), "local_evidence_present": bool, "evidence_count": int (>=0), "unsupported": bool, "reason_code": "no_substantive_claim"|"no_local_evidence"|"partial_evidence"|"grounded"}`.
   - Explicitly instructs that ANY factual, causal, comparative, evaluative, or methodological assertion counts as `makes_substantive_claim = true` even when no numbers, citations, or study names appear, and scores `evidence_support_score` (`0` = zero local evidence, `10` = richly grounded with explicit local citations/numbers/data) purely on local evidence density inside `<<<TARGET_PARAGRAPH>>>`.
   - Evaluates `6` primary MV-103 Part B arms — claim-gated (`score = (10 - evidence_support_score) / 10.0` if `makes_substantive_claim` else `0.0`): `decoupled_claim_gated_qwen4`, `decoupled_claim_gated_qwen38`, `decoupled_claim_gated_2m_qwen`; and unconditional evidence-absence (`score = (10 - evidence_support_score) / 10.0`): `decoupled_evidence_absence_qwen4`, `decoupled_evidence_absence_qwen38`, `decoupled_evidence_absence_2m_qwen` — against `<= 1e-12` parity-checked `mv94_gemma_26b`, `mv96_generic_{qwen4_35b,qwen38_27b}`, and `grounded_{qwen4_35b,qwen38_27b,2m_qwen}`, emitting B1 volume (`unsupported == true`, `score >= 0.7`, `score >= 0.8`), B2 ablation metrics, paired diffs, and telemetry (`makes_substantive_claim_rate`, `local_evidence_present_rate`, `mean_evidence_support_score`, `mean_evidence_count`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `36` pinned upstream files (`mv84` 7, `mv91` 1, `mv93` 1, `mv94` 5, `mv96` 6, `mv97` 3, `mv99` 3, `mv100` 7, `v3_units` 1, `v3_vectors` 2) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ/NPY file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_36_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `BOOT_SEED_A = 103100`, `BOOT_SEED_B = 103200`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `mv99_funnel_placement_verdict` (over `6` primary MV-103 Part A arms):
     - `rescues_placement_to_g05_bar`: any primary arm clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv100_and_mv99_below_g05_bar`: otherwise, if any primary arm achieves `delta_pr_auc.ci_lo > 0.0` (or `delta_recall_at_1ff.ci_lo > 0.0`) vs BOTH `two_layer_mv97_qwen2m_oof` AND `mv99_hybrid_mv84_large_mv97_bge_oof`.
     - `no_gain_over_mv100_or_mv99`: otherwise.
  2. `decoupled_grounding_ablation_verdict` (over `6` primary MV-103 Part B arms):
     - `ablation_signal_verified`: any primary Part B arm achieves `ablation_roc_auc >= 0.65` with `ci_lo > 0.55` AND `delta_flag_rate.ci_lo > 0.0`.
     - `ablation_improved_below_bar`: otherwise, if any primary Part B arm beats BOTH `mv94_gemma_26b` AND `grounded_qwen4_35b` on `delta_ablation_roc_auc` (`ci_lo > 0.0`) AND has `delta_flag_rate.ci_lo > 0.0`.
     - `ablation_signal_weak_or_null`: otherwise.
  3. `decoupled_grounding_unsupported_verdict` (gated on the **same** primary Part B arm clearing `ablation_signal_verified`):
     - `reduces_unsupported_to_actionable_bar`: same arm passing `ablation_signal_verified` also has B1 `unsupported == true` `flags_per_doc` mean `<= 10.0`.
     - `score_gating_reduces_to_actionable_bar`: otherwise, if same arm passing `ablation_signal_verified` has B1 `score >= 0.7` (`evidence_support_score <= 3`) `flags_per_doc` mean `<= 10.0`.
     - `unsupported_unrescued_or_insensitive`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-103 Step 2 (`verify-freeze` -> `build-funnel` -> `verify --model-arm qwen4_35b` + D-089 unload -> `verify --model-arm qwen38_27b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`40cf0046b022`) | `e1030b7600` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`54f764090770`) | `3fff02a3b9` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`2.856 s`) |
| Step 1 `freeze` + `verify-freeze` | `2023bd66af` | `cpu:2` | 2 | 0 | `ok = true`, `36` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-103 Step 1 private file (`/work/embed-write/output/moves/mv103-r313/`):**
  - `freeze.json`: `d17179c630237c8bf6051a3135e4e0c84f1ca79cab26d0e0c9a3296dcdc8bd60`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json`: `0c53368be37e28ea35109a4f16725f7b21191f095806ea0660240d1677971257`
  - `experiments/d112_mv99_funnel_and_decoupled_grounding.py`: `61e1dca7c6749c18a4d70a57e65c433afe3c7016a176f88f698845e7007ab749`
- **Upstream audited inputs (`mv84` 7, `mv91` 1, `mv93` 1, `mv94` 5, `mv96` 6, `mv97` 3, `mv99` 3, `mv100` 7, `v3_units` 1, `v3_vectors` 2):** all `36` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-103 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_funnel_and_decoupled_grounding verify-freeze \
  --out /work/embed-write/output/moves/mv103-r313 \
  --record experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json

# 2. Build OOF r85 funnel on MV-99 hybrid_mv84_large_mv97_bge_oof (r80 fallback if > 2,000) + 2-source reuse provenance
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-103 build-funnel" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_funnel_and_decoupled_grounding build-funnel \
  --out /work/embed-write/output/moves/mv103-r313 \
  --record experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json

# 3a. Verify arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-103 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_funnel_and_decoupled_grounding verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv103-r313 \
  --record experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv103-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-103 qwen4_35b unload" -- bash -c '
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

# 4a. Verify arm 2: qwen38_27b (llm=qwen3.8-27b-hq via $GQ_MODEL, max_tokens=8192, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-103 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_funnel_and_decoupled_grounding verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv103-r313 \
  --record experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json

# 4b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv103-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-103 qwen38_27b unload" -- bash -c '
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

# 5. Offline evaluation (MV-91/94/96/97/99/100 parity <= 1e-12, 4-feature OOF logistic, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-103 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv99_funnel_and_decoupled_grounding evaluate \
  --out /work/embed-write/output/moves/mv103-r313 \
  --record experiments/preregistration/d112_mv99_funnel_and_decoupled_grounding.json
```
