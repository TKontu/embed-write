# MV-100 · D-112 MV-97 Trained-Hybrid Funnel (`r80`) & G-07.3 Local-Evidence Grounding Prompt: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 197, D-115) directly following D-023-audited `MV-96` (`PR #1576`) and D-023-audited `MV-97` (`PR #1573`), freezing the next RTX 3090 local LLM run ahead per D-102. It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing of all `26` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-100 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A502` (2026-12-17).
- **Module & tests:** `experiments/d112_mv97_funnel_and_local_grounding.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_funnel`, `verify`, `evaluate`, `evaluate_verdicts`, `format_part_b_local_prompt`, `validate_part_b_local_response`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-05`/`G-07` pass), `tests/test_d112_mv97_funnel_and_local_grounding.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `028d41588ab2cd2f0798861f534af56cc09921e7` under `gq` lease `e014edd33f`, green commit `aea778acd26d3383349afacf09cc2703b293e714` under `gq` lease `7cad25a368`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv97_funnel_and_local_grounding.json` (verbatim `MV-94`/`MV-96` Part A blinded prompt template & JSON schema; strictly blinded paragraph-only Part B local-evidence grounding prompt template & 6-field JSON schema; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, and explicit `truncated_max_tokens` tracking; OOF `r80` funnel + `r75` fallback + fail-closed `MV-96` overlap prompt-hash reuse policy; seeds; 3- & 4-feature OOF logistic specs; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads handling `gq status` `->c0.`/`->c2.` routing; raw-byte SHA-256 digests for all `26` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv100-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `b6a3d4bc5a` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-091, D-112, D-115)

MV-100 tests two cleanly separated questions in one 100% offline/local Step 2 run (`$0.00` USD cloud spend):

1. **Part A — `G-05` Placement Rescue via `MV-97` Trained-Hybrid High-Recall Funnel (`r80`) + Strong Local Verifiers (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`):**
   - On `MV-91`/`MV-94`/`MV-96`/`MV-97`'s **exact `5,208`-item denominator** (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds, private `test_half` untouched), `build-funnel` selects strictly OOF per-fold thresholds `tau_k` on training folds `fold != k` of `mv97-r313/oof_predictions.npz`'s `hybrid_trained_bge_oof` targeting **`>= 0.80` training recall (`r80`, deterministic fallback to `r75` if `n_funnel_candidates > 2,500`)**, with fail-closed `<= 1e-12` parity verification of `hybrid_trained_bge_oof`, `mv97_trained_modernbert_base`, and `fast_bge_centred_loo` against `mv91`/`mv94`/`mv97`.
   - Uses the exact verbatim blinded Part A placement prompt of `MV-94`/`MV-96` (`experiments/d112_two_layer_slow_verifier.py`). On any item already verified in `mv96-r313/part_a_{qwen4_35b,qwen38_27b}.jsonl`, `verify` verifies exact prompt-text SHA-256 identity against `mv94-r313/funnel_manifest.json` and `status == 'ok'` (fail-closed on any mismatch) and reuses the pinned `MV-96` score verbatim, querying local LLMs ONLY on newly admitted delta items. Non-funnel items receive `slow_score = 0.0`.
   - Evaluates baselines (`fast_bge_centred_loo`, `mv97_trained_modernbert_base`, `mv97_hybrid_trained_bge_oof`, `mv96_bge_funnel_qwen4`, `mv96_bge_funnel_qwen38`, `mv96_bge_funnel_2m_qwen`, parity-checked `<= 1e-12` vs `mv91`/`mv94`/`mv96`/`mv97`) against primary MV-100 arms (`mv100_mv97_funnel_qwen4`, `mv100_mv97_funnel_qwen38`, `mv100_mv97_funnel_2m_qwen`, and strictly OOF L2-logistic fusions `two_layer_mv97_qwen4_oof`, `two_layer_mv97_qwen38_oof`, `two_layer_mv97_qwen2m_oof` with `lambda = 1.0`, `gtol = 1e-12`), plus binary `misplaced == true` operating points and `target_paragraph_hit_rate`.
2. **Part B — `G-07.3` Unsupported-Claim Evidence-Ablation Rescue via Strictly Local-Evidence Grounding Prompt (`374` `C5_high_conf` paragraphs + `74` intact/ablated pairs = `522` items verbatim from `mv94-r313/funnel_manifest.json`):**
   - Uses a strictly blinded paragraph-only prompt presenting **ONLY `<<<TARGET_PARAGRAPH>>>`** (zero surrounding section paragraphs, zero ablation/metadata hints), outputting strict 6-field JSON: `{"has_empirical_claim", "local_evidence_present", "evidence_count", "unsupported", "severity", "reason_code"}`.
   - Evaluates `grounded_qwen4_35b`, `grounded_qwen38_27b`, and `grounded_2m_qwen` (mean `severity / 5.0` for `ablation_roc_auc`; pre-registered binary `unsupported = (both unsupported == true) OR (mean_severity >= 3.0)`, plus unanimous/union diagnostics) paired against `mv94_gemma_26b`, `mv96_generic_qwen4_35b`, and `mv96_generic_qwen38_27b` (`<= 1e-12` parity checked).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `26` pinned upstream files (`mv84` 7, `mv91` 1, `mv93` 1, `mv94` 5, `mv96` 6, `mv97` 3, `v3_units` 1, `v3_vectors` 2) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ/NPY file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_26_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `BOOT_SEED_A = 100100`, `BOOT_SEED_B = 100200`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `mv97_funnel_placement_verdict` (over primary MV-100 Part A arms `{mv100_mv97_funnel_qwen4, mv100_mv97_funnel_qwen38, mv100_mv97_funnel_2m_qwen, two_layer_mv97_qwen4_oof, two_layer_mv97_qwen38_oof, two_layer_mv97_qwen2m_oof}`):
     - `rescues_placement_to_g05_bar`: any primary arm achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv96_bge_funnel_below_g05_bar`: none clears the `G-05` bar, AND any primary arm beats `mv96_bge_funnel_2m_qwen` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`).
     - `no_gain_over_mv96_bge_funnel`: otherwise.
  2. `local_grounding_ablation_verdict` (over primary MV-100 Part B arms `{grounded_qwen4_35b, grounded_qwen38_27b, grounded_2m_qwen}`):
     - `ablation_signal_verified`: any primary Part B arm achieves `delta_flag_rate` `ci_lo > 0.0` AND `ablation_roc_auc >= 0.65` AND `ablation_roc_auc` `ci_lo > 0.55`.
     - `ablation_improved_below_bar`: none clears `ablation_signal_verified`, AND any primary Part B arm beats BOTH `mv96_generic_qwen4_35b` AND `mv96_generic_qwen38_27b` on `delta_ablation_roc_auc` (`ci_lo > 0.0`).
     - `ablation_signal_weak_or_null`: otherwise.
  3. `local_grounding_unsupported_verdict` (gated on the **same** primary Part B arm clearing `ablation_signal_verified`):
     - `reduces_unsupported_to_actionable_bar`: any primary Part B arm clears `ablation_signal_verified` AND its binary `unsupported == true` `flags_per_doc` mean `<= 10.0`.
     - `severity_gating_reduces_to_actionable_bar`: otherwise, if any primary Part B arm clears `ablation_signal_verified` AND its `severity >= 4` `flags_per_doc` mean `<= 10.0`.
     - `unsupported_unrescued_or_insensitive`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-100 Step 2 (`verify-freeze` -> `build-funnel` -> `verify --model-arm qwen4_35b` + D-089 unload -> `verify --model-arm qwen38_27b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`028d41588ab2`) | `e014edd33f` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`aea778acd26d`) | `7cad25a368` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`2.983 s`) |
| Step 1 `freeze` + `verify-freeze` | `b6a3d4bc5a` | `cpu:2` | 2 | 0 | `ok = true`, `26` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-100 Step 1 private file (`/work/embed-write/output/moves/mv100-r313/`):**
  - `freeze.json`: `1ba8d7693a3181cdcfa943e8ead3724fa2fe77f246201ac0973234b1e887fc25`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv97_funnel_and_local_grounding.json`: `c10cfd29bad8cb3896300f64f3f32e5752fbd8c5749df5a87584064cb3902776`
  - `experiments/d112_mv97_funnel_and_local_grounding.py`: `0482f68b01ab085ee16d7706f84a91eddde47da16a38aaca24d0dc88dfdec8f9`
- **Upstream audited inputs (`mv84` 7, `mv91` 1, `mv93` 1, `mv94` 5, `mv96` 6, `mv97` 3, `v3_units` 1, `v3_vectors` 2):** all `26` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv97_funnel_and_local_grounding.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-100 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding verify-freeze \
  --out /work/embed-write/output/moves/mv100-r313 \
  --record experiments/preregistration/d112_mv97_funnel_and_local_grounding.json

# 2. Build OOF r80 funnel on MV-97 hybrid_trained_bge_oof (r75 fallback if > 2,500) + verbatim MV-94 Part B
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-100 build-funnel" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding build-funnel \
  --out /work/embed-write/output/moves/mv100-r313 \
  --record experiments/preregistration/d112_mv97_funnel_and_local_grounding.json

# 3a. Verify arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-100 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv100-r313 \
  --record experiments/preregistration/d112_mv97_funnel_and_local_grounding.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv100-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-100 qwen4_35b unload" -- bash -c '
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
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-100 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv100-r313 \
  --record experiments/preregistration/d112_mv97_funnel_and_local_grounding.json

# 4b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, handles ->c0./->c2.)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv100-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-100 qwen38_27b unload" -- bash -c '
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

# 5. Offline evaluation (MV-91/94/96/97 parity <= 1e-12, 3-/4-feature OOF logistic, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-100 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding evaluate \
  --out /work/embed-write/output/moves/mv100-r313 \
  --record experiments/preregistration/d112_mv97_funnel_and_local_grounding.json
```
