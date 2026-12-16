# MV-96 · D-112 Slow-Layer Local LLM Verifier Scaling & Two-Model Ensemble: Step 1 D-034 Freeze

> **Disclaimer (D-012, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** slow-layer local LLM verifier scaling & two-model ensemble discovery (Round 187, D-012, D-115) directly following audited `MV-94` (`PR #1568` merge `e896f3ed`) on `MV-94`'s exact pinned `funnel_manifest.json` (`94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9`: `1,421` Part A funnel items + `374` Part B1 `C5_high_conf` paragraphs + `74` Part B2 evidence-ablation pairs (`148` items) = `1,943` items, zero funnel changes). It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing ONLY), **zero `numpy.load` calls**, **zero GPU leases**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-96 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A493` (2026-12-16; bounded D-034 repair `A493-2`).
- **Module & tests:** `experiments/d112_slow_verifier_scaling.py` (`verify_inputs`, `freeze`, `verify_freeze`, `verify`, `evaluate`, `evaluate_verdicts`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-05`/`G-07` pass), `tests/test_d112_slow_verifier_scaling.py` (`9` tests, `0` failed, `0` skipped; TDD red commit `2c8db2dbd106a1d0a5a7008c18411fc66e7302a2` under `gq` lease `cbaf699a53`, green commit `94bd238e48ea5a2f884603c8668c9d0745fcbb6d` under `gq` lease `f90645e9c0`, repair tests under `gq` lease `d827ebbaa0`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and `output/moves/mv94-r313/` unmodified.
- **Preregistration record:** `experiments/preregistration/d112_slow_verifier_scaling.json` (verbatim `MV-94` Part A & Part B blinded prompt templates and JSON schemas, local model specs `llm=qwen3.8-27b-hq` (`max_tokens = 4096`) and `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, and distinct `truncated_max_tokens` reporting on `finish_reason == 'length'`, seeds, ensemble & OOF logistic specs, exhaustive 3-axis pre-registered verdict rules, Step 2 commands + placement-safe card-agnostic D-089 unloads, and raw-byte SHA-256 digests for all `13` pinned upstream files; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv96-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `9fec3c9617` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-012, D-034, D-039, D-091, D-115)

MV-96 tests whether scaling the slow-layer local LLM verifier to stronger local reasoning models (`llm=qwen3.8-27b-hq` and `llm=qwen4-35b-a3b-iq4`, `temperature = 0.0`, `$0.00` USD, 100% offline/local under `gq` + card-agnostic D-089 unload) or a 2-model slow-layer ensemble (`qwen3.8-27b-hq + gemma-26b`, plus 3-model diagnostic) operationally rescues `MV-94`'s two shortfalls on `MV-94`'s **exact pinned `funnel_manifest.json`** (`1,421` Part A funnel items + `374` Part B1 `C5_high_conf` paragraphs + `74` Part B2 evidence-ablation pairs (`148` items) = `1,943` items, zero funnel changes, verbatim `MV-94` blinded prompts so the comparison is 100% controlled on model identity only):

1. **Part A — `G-05` Placement Scaling & Ensembling:**
   - **Arms evaluated:** `fast_bge_centred_loo`, `slow_gemma_score`, and `two_layer_gemma_26b_oof` (recomputed directly from pinned `mv94-r313/{funnel_manifest.json,part_a_journal.jsonl}` with fail-closed parity check `<= 1e-12` vs `mv94-r313/results.json`), `slow_qwen38_27b`, `slow_qwen4_35b`, `ensemble_2m_qwen38_gemma` (equal-weight normalized mean of `qwen38_27b` + `gemma-26b`), `ensemble_3m` (3-model diagnostic), plus strictly OOF 2-feature L2-logistic `two_layer_<arm>_oof` (`[bge_centred_loo, slow_score_raw]`, fit strictly on `fold != k`, `lambda = 1.0`, `gtol = 1e-12`) for each slow arm.
   - **Metrics:** `precision_at_r50`, `recall_at_r50`, `unperturbed_ff_per_doc_at_r50`, `recall_at_1ff`, `precision_at_1ff`, `realized_ff_per_doc_at_1ff`, `pr_auc`, `roc_auc`, binary `misplaced == true` operating points, `target_paragraph_hit_rate`, and paired cluster-bootstrap deltas vs `MV-94`'s `slow_gemma_score` (and vs `fast_bge_centred_loo`).
2. **Part B — D-091 / `G-07.3` Unsupported-Claim & Evidence-Ablation Scaling:**
   - **Arms evaluated:** `gemma_26b` (parity-checked `<= 1e-12` vs `mv94-r313/results.json`), `qwen38_27b`, `qwen4_35b`, `ensemble_2m_qwen38_gemma`, and `ensemble_3m` (diagnostic).
   - **Metrics:** Sub-task B1 (`374` `C5_high_conf` paragraphs) `flags_per_doc` at `unsupported == true`, `severity >= 4`, `severity == 5`; Sub-task B2 (`74` ablation pairs = `148` items) `ablation_roc_auc`, `intact_flag_rate`, `ablated_flag_rate`, `delta_flag_rate`, `paired_flip_rate`, `reverse_flip_rate`, plus paired cluster-bootstrap deltas vs `gemma_26b` (`delta_ablation_roc_auc`, `delta_b2_delta_flag_rate`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `13` pinned upstream files (`mv94` 6, `mv84` 5, `mv91` 1, `mv93` 1) as raw bytes ONLY, never parse `funnel_manifest.json` or any `results.json` or JSONL file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_opaque_bytes_only_and_never_parses_upstream` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `PART_A_SEED = 96100`, `PART_B_SEED = 96200`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `slow_scaling_placement_verdict` (over primary scaling arms `{slow_qwen38_27b, slow_qwen4_35b, ensemble_2m_qwen38_gemma, two_layer_qwen38_27b_oof, two_layer_qwen4_35b_oof, two_layer_ensemble_2m_qwen38_gemma_oof}`):
     - `rescues_placement_to_g05_bar`: any primary scaling arm achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `improves_over_gemma_below_g05_bar`: none clears the `G-05` bar, AND any primary scaling arm beats `slow_gemma_score` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`).
     - `no_gain_over_gemma_placement`: otherwise.
  2. `slow_scaling_ablation_verdict` (over primary Part B arms `{qwen38_27b, qwen4_35b, ensemble_2m_qwen38_gemma}`):
     - `ablation_signal_verified`: any primary Part B arm achieves `delta_flag_rate` `ci_lo > 0.0` AND `ablation_roc_auc >= 0.65` AND `ablation_roc_auc` `ci_lo > 0.55`.
     - `ablation_improved_below_bar`: none clears `ablation_signal_verified`, AND any primary Part B arm beats `gemma_26b` on `delta_ablation_roc_auc` (`ci_lo > 0.0`).
     - `ablation_signal_weak_or_null`: otherwise.
  3. `slow_scaling_unsupported_verdict` (gated on the **same** primary Part B arm clearing `ablation_signal_verified`):
     - `reduces_unsupported_to_actionable_bar`: any primary Part B arm clears `ablation_signal_verified` AND its binary `unsupported == true` `flags_per_doc` mean `<= 10.0`.
     - `severity_gating_reduces_to_actionable_bar`: otherwise, if any primary Part B arm clears `ablation_signal_verified` AND its `severity >= 4` `flags_per_doc` mean `<= 10.0`.
     - `unsupported_unrescued_or_insensitive`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-96 Step 2 (`verify-freeze` -> `verify --model-arm qwen38_27b` + D-089 unload -> `verify --model-arm qwen4_35b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`2c8db2dbd106`) | `cbaf699a53` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`94bd238e48ea`) | `f90645e9c0` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`1.101 s`) |
| Step 1 `freeze` + `verify-freeze` (initial) | `b52e737a66` | `cpu:2` | 2 | 0 | `ok = true`, `0` upstream JSON/NPZ reads, `0` `np.load`, `0` LLM calls, `$0.00` USD |
| Repair `A493-2` unit tests | `d827ebbaa0` | `cpu:2` | 2 | 0 | `9` tests OK, `0` failed, `0` skipped (`2.565 s`) |
| Repair `A493-2` `freeze` + `verify-freeze` | `9fec3c9617` | `cpu:2` | 2 | 0 | `ok = true`, `0` upstream JSON/NPZ reads, `0` `np.load`, `0` LLM calls, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |

## Pinned Hashes (sha256)

- **MV-96 Step 1 private file (`/work/embed-write/output/moves/mv96-r313/`):**
  - `freeze.json`: `218787ef52b5380a85bd289085276eefb4cc968e718c3e6f23f7bee8afc092ef`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_slow_verifier_scaling.json`: `209974e4cf2ea13d97fb77227947ce8180171850272f55263f5772ff53b9bc58`
  - `experiments/d112_slow_verifier_scaling.py`: `53f0ca2dad5d5e7e1b524c07b8bc18ae754736202a7d8c52e8f0884fe7f68867`
- **Upstream audited inputs (`mv94` 6, `mv84` 5, `mv91` 1, `mv93` 1):** all `13` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_slow_verifier_scaling.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-96 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling verify-freeze \
  --out /work/embed-write/output/moves/mv96-r313 \
  --record experiments/preregistration/d112_slow_verifier_scaling.json

# 2a. Verify arm 1: qwen38_27b (llm=qwen3.8-27b-hq via $GQ_MODEL, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-96 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv96-r313 \
  --record experiments/preregistration/d112_slow_verifier_scaling.json

# 2b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv96-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-96 qwen38_27b unload" -- bash -c '
  base="${1#c[02].}"
  n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?${base}( |$)")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }
  . /work/gpuqueue/.env
  running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") &&
    cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") ||
    { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }
  [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }
  for cid in $cids; do
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"
  done' _ "$MODEL_ID"

# 3a. Verify arm 2: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-96 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv96-r313 \
  --record experiments/preregistration/d112_slow_verifier_scaling.json

# 3b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv96-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-96 qwen4_35b unload" -- bash -c '
  base="${1#c[02].}"
  n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?${base}( |$)")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }
  . /work/gpuqueue/.env
  running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") &&
    cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") ||
    { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }
  [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }
  for cid in $cids; do
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"
  done' _ "$MODEL_ID"

# 4. Offline evaluation (MV-94 parity <= 1e-12, ensembles, OOF 2-feature logistic, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-96 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling evaluate \
  --out /work/embed-write/output/moves/mv96-r313 \
  --record experiments/preregistration/d112_slow_verifier_scaling.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_slow_verifier_scaling.py` is CLI-only and unwired in product code until `G-05`/`G-07` pass.
- **Step 1 only:** Zero real-data reads, zero upstream JSON/JSONL/NPZ reads, zero `np.load` calls, zero GPU leases, zero LLM calls, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`verify` for both arms, D-089 unloads, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale bounds:** Fixed `1,943`-item denominator from pinned `mv94-r313/funnel_manifest.json` (`1,421` Part A + `374` Part B1 + `74` Part B2 pairs = `148` items), prompts guarded at `<= 32,000` chars (per-arm `max_tokens = 4,096` for `qwen38_27b` and `16,384` for `qwen4_35b` per D-074, `http_timeout_s = 600.0`), and resumable per-arm JSONL journals.
- **Provisional / LLM-built:** NOT a `G-05` or `G-07` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
