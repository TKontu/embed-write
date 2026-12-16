# MV-94 · D-112 Two-Layer Slow-Layer Local LLM Verifier Discovery (`G-05` Misplaced-Move & `G-07.3` Unsupported-Claim): Step 1 D-034 Freeze

> **Disclaimer (D-012, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** two-layer slow-layer local LLM verifier discovery (Diagnosing Round 182, D-012, D-115) directly answering audited `MV-93` (`PR #1560`)'s `placement_unrescued_confirm_slow_layer` and `unsupported_still_high_volume_needs_slow_layer` verdicts on D-023-audited **`5×` `MV-84`** (`6,037` zero-overlap eval sentences / `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds; PR #1549) plus stored document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label, prediction, corpus-text, vector-value, or `mv90`/`mv91`/`mv93` `results.json` value reads**, **zero `numpy.load` calls**, **zero GPU runs**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-94 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A487` (2026-12-16).
- **Module & tests:** `experiments/d112_two_layer_slow_verifier.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_funnel`, `verify`, `evaluate`, `evaluate_verdicts`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-05`/`G-07` pass), `tests/test_d112_two_layer_slow_verifier.py` (`8` tests, `0` failed, `0` skipped; TDD red commit `2e5ca3eebed200b9433090ef40c32c32e7c6379a` under `gq` lease `b7f384d598`, initial green under `gq` lease `91ca0177c5`, repair `R313/A487-2` green under `gq` lease `55deeb2fa3`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_two_layer_slow_verifier.json` (aggregate structural & bijection counts, 8 substantive roles + `other` vocabulary, 9-mark vocabulary, exact blinded Part A & Part B prompt templates and JSON schemas, local model spec `llm=gemma-26b` via `$GQ_MODEL` at `temperature = 0.0`, seeds, funnel & ablation specs, exhaustive 3-axis pre-registered verdict rules, Step 2 commands + D-089 unload, and raw-byte SHA-256 digests for all `13` pinned upstream files; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv94-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `mv90_results_parsed = false`, `mv91_results_parsed = false`, `mv93_results_parsed = false`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** refreshed `freeze` under `gq` lease `83d11c54cd` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-012, D-034, D-039, D-091, D-115)

MV-94 tests end-to-end whether `docs/architecture.md` §§5.5 & 6's **two-layer architecture** (fast-layer candidate funnel -> slow-layer local LLM verifier `c0.gemma-26b` via `$GQ_MODEL`, temperature `0.0`, `$0.00` USD, 100% offline/local under `gq` + D-089 unload) operationally rescues the two fast-layer shortfalls established by audited `MV-93`:

1. **Part A — `G-05` Two-Layer Misplaced-Move Verification:**
   - **Denominator:** exact `MV-91`/`MV-93` Task A1 (`PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `246` planted cross-paragraph misplacements + `4,962` unperturbed negative controls across `246` multi-paragraph sections / `24` docs / `5` verbatim folds).
   - **Stage 1 (fast-layer funnel):** strictly OOF `bge_centred_loo` threshold `tau_r65` (`>= 0.65` training recall on `fold != k`), with deterministic fallback to `tau_r60` if `n_funnel_candidates > 2,500` (recorded in `funnel_manifest.json`).
   - **Stage 2 (blinded slow-layer verifier):** queries local `c0.gemma-26b` (`$GQ_MODEL`, `temperature = 0.0`, `max_tokens = 256`, `prompt_max_chars = 32,000`, `http_timeout_s = 600.0`, up to `3` attempts with HTTP 400 `json_schema` fallback and `<think>...</think>` stripping before JSON extraction, 3-item synthetic smoke before real prompts, resumable `part_a_journal.jsonl`) using an identical blinded prompt (`P1..Pm`, target sentence wrapped in `<<<TARGET>>> ... <<</TARGET>>>`, zero perturbation hint, zero fast-layer score) returning strict JSON `{"misplaced": bool, "score": 0..5, "better_paragraph": int(1..m)|null}`.
   - **Evaluation:** `fast_bge_centred_loo` (asserted `<= 1e-12` parity vs `mv91-r313/results.json` and `mv93-r313/results.json`), `slow_gemma_score` (`score / 5.0` on funnel, `0.0` outside funnel, deterministic tie-breaking by `bge_centred_loo`), strictly OOF 2-feature Newton-IRLS L2 logistic `two_layer_oof` (`[bge_centred_loo, slow_gemma_score_raw]`, fit strictly on `fold != k`, `lambda = 1.0`, `gtol = 1e-12`, fail-closed on non-convergence), binary `misplaced == true` operating point, and `target_paragraph_hit_rate` on detected planted positives.
2. **Part B — D-091 / `G-07.3` Two-Layer Unsupported-Claim Verification & Controlled Evidence-Ablation Sensitivity Test:**
   - **Sub-task B1 (`unperturbed_c5_high_conf`):** queries `c0.gemma-26b` (blinded section context with `<<<TARGET_PARAGRAPH>>> ... <<</TARGET_PARAGRAPH>>>`, strict JSON `{"unsupported": bool, "severity": 0..5, "reason_code": ...}`) on all unperturbed `MV-93` `C5_high_conf` paragraphs, measuring `flags_per_doc` (mean/median/max + cluster bootstrap 95% CI) at `unsupported == true`, `severity >= 4`, and `severity == 5`.
   - **Sub-task B2 (`ablation_pairs`, `ABLATION_SEED = 94001`):** deterministically selects up to `120` grounded paragraphs (stratified up to `5`/doc; containing `>= 1` `MV-84` high-conf unhedged finding/mechanism AND `>= 1` supporting `cites_source`/`quantified` sentence that suppressed `C5_high_conf`, excluding `describe_method_or_procedure`) and evaluates each BOTH `intact` and `ablated` (removing ONLY the supporting `cites_source`/`quantified` sentence(s) from the target paragraph while preserving `>= 1` finding sentence and leaving surrounding section context intact, with identical blinded prompt format) on `ablation_roc_auc`, `intact_flag_rate`, `ablated_flag_rate`, paired `delta_flag_rate`, and `paired_flip_rate`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `13` pinned upstream files (`mv84` 7, `mv90` 1, `mv91` 1, `mv93` 1, `v3_units` 1, `v3_vectors` 2) as raw bytes only, verify structural metadata, fold integrity, and exact 1-to-1 sentence-to-unit bijection without reading any label, prediction, corpus text, vector value, or `mv90`/`mv91`/`mv93` `results.json` content and without ever calling `numpy.load` (enforced by `test_step1_blindness_forbids_np_load_and_label_or_results_inspection`).

## Verified Structural & Bijection Counts

| Metric | Value |
| --- | ---: |
| Documents (`5` verbatim folds: `5, 5, 5, 4, 5`) | 24 |
| Unique sections | 327 |
| Eval sentences (`use == 'main'` & `counts == true`) | 6,037 |
| Total context sentences (`sections_compat.jsonl`) | 7,241 |
| Multi-paragraph sections (`>= 2` paras with `>= 2` eval sents) | 246 |
| Eligible paragraphs / eligible eval sentences (Part A) | 1,241 / 4,962 |
| `units-sentence.jsonl` rows == `vectors-sentence.json` `done` | 40,791 |
| `mv84` context sentences matched 1-to-1 (misses / dups) | 7,241 (0 / 0) |

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `PART_A_PERTURB_SEED = 91001`, `PART_A_INSERT_SEED = 93001`, `ABLATION_SEED = 94001`, `PART_A_SEED = 94100`, `PART_B_SEED = 94200`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `two_layer_placement_verdict`:
     - `two_layer_rescues_placement_to_g05_bar`: `slow_gemma_score` OR `two_layer_oof` achieves `precision_at_r50 >= 0.70` AND `recall_at_r50 >= 0.50` AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `two_layer_improves_placement_below_g05_bar`: neither clears the `G-05` bar, AND `two_layer_oof` beats `fast_bge_centred_loo` on BOTH `delta_pr_auc` (`ci_lo > 0.0`) AND `delta_recall_at_1ff` (`ci_lo > 0.0`).
     - `slow_layer_fails_to_rescue_placement`: otherwise.
  2. `ablation_sensitivity_verdict`:
     - `ablation_signal_verified`: `delta_flag_rate` `ci_lo > 0.0` AND `ablation_roc_auc >= 0.65` AND `ablation_roc_auc_ci_lo > 0.55`.
     - `ablation_signal_weak_or_null`: otherwise.
  3. `two_layer_unsupported_volume_verdict`:
     - `slow_layer_reduces_unsupported_to_actionable_bar`: `ablation_signal_verified` AND binary `unsupported == true` `flags_per_doc <= 10.0`.
     - `slow_layer_severity_gating_reduces_to_actionable_bar`: `ablation_signal_verified` AND `severity >= 4` `flags_per_doc <= 10.0`.
     - `slow_layer_unsupported_unrescued_or_insensitive`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-94 Step 2 (`build-funnel` -> `verify` -> D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`2e5ca3eebed2`) | `b7f384d598` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (`R313/A487-2`) | `55deeb2fa3` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`4.347 s`) |
| Step 1 `freeze` (`R313/A487-2`) | `83d11c54cd` | `cpu:2` | 2 | 0 | `ok = true`, `0` label/pred/text/vector/results reads, `0` `np.load`, `0` LLM calls, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |

## Pinned Hashes (sha256)

- **MV-94 Step 1 private file (`/work/embed-write/output/moves/mv94-r313/`):**
  - `freeze.json`: `7e2147df42fcb8ffa5006969a6decdc47b8d79a364dd542bce95c544eba22533`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_two_layer_slow_verifier.json`: `4a8f3b50889292f871ea7be1b248637bc3ca5622c8d3eeb81648e29db836f4f9`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d116_public_ood_eval.py`: `c03063d924b538aa0c231fa4dc697d457ef619f4747eda26b35df302cf3aafb8`
  - `experiments/d112_missing_move_discovery.py`: `8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`
- **Upstream audited inputs (`mv84`, `mv90`, `mv91`, `mv93`, `v3_units`, `v3_vectors`):** all `13` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_two_layer_slow_verifier.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label/text/vector/results reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-94 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier verify-freeze \
  --out /work/embed-write/output/moves/mv94-r313 \
  --record experiments/preregistration/d112_two_layer_slow_verifier.json

# 2. Build deterministic blinded Part A funnel & Part B items (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-94 build-funnel" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier build-funnel \
  --out /work/embed-write/output/moves/mv94-r313 \
  --record experiments/preregistration/d112_two_layer_slow_verifier.json

# 3. Execute local LLM slow-layer verification on GPU 1 (llm=gemma-26b via $GQ_MODEL, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=gemma-26b -e 90m -n "embed-write MV-94 Step 2 verify" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier verify \
  --out /work/embed-write/output/moves/mv94-r313 \
  --record experiments/preregistration/d112_two_layer_slow_verifier.json

# 4. D-089 conditional llama-swap unload after verify exits (card-agnostic: resolves model id from verify_summary.json)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json; print(json.load(open('/work/embed-write/output/moves/mv94-r313/verify_summary.json'))['model'])")
[ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-94 unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$MODEL_ID"

# 5. Offline evaluation (parity check, OOF 2-feature logistic, cluster bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-94 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_two_layer_slow_verifier evaluate \
  --out /work/embed-write/output/moves/mv94-r313 \
  --record experiments/preregistration/d112_two_layer_slow_verifier.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_two_layer_slow_verifier.py` is CLI-only and unwired in product code until `G-05`/`G-07` pass.
- **Step 1 only:** Zero real-data label/prediction/corpus-text/vector-value/`results.json` reads, zero `np.load` calls, zero LLM calls, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`build-funnel`, `verify`, D-089 unload, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale bounds:** Part A funnel is capped at `<= 2,500` candidates (deterministic fallback from `tau_r65` to `tau_r60`), Part B is capped at `C5_high_conf` + `<= 120` ablation pairs (`<= 240` items), prompts are guarded at `<= 32,000` chars (`max_tokens = 256`), and both parts use resumable JSONL journals.
- **Provisional / LLM-built:** NOT a `G-05` or `G-07` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
