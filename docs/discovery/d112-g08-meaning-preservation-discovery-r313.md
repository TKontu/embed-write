# MV-107 · D-112 `G-08` Meaning-Preservation Discovery — Dual-Generator Preserve/Break Rewrite Pairs (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`) & Cross-Model Blinded Entailment / Offline Fast-Detector Benchmark: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** first operational discovery for `G-08` meaning preservation (`docs/todo-01-experiments.md` `G-08.1`–`G-08.3`; Round 213, freezing the next RTX 3090 run ahead per D-102) on the `24`-doc `5×` `MV-84` discovery corpus (`6,037` zero-overlap eval sentences / `5` verbatim document folds). It is **NOT** a `G-08` pass, is **NOT** an `AN-06` expert benchmark, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero model weight loads**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend (100% offline invariant I9).

- **Row & lane:** MV-107 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A519` (2026-12-17).
- **Module & tests:** `experiments/d112_g08_meaning_preservation_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `is_eligible_sentence`, `format_generate_prompt`, `format_verify_prompt`, `validate_generate_schema`, `validate_verify_schema`, `validate_generated_rewrite`, `compute_llm_bidir_score`, `build_d089_unload_command`, `build_pairs`, `generate`, `verify`, `encode_texts_bge_m3`, `embed_pairs`, `extract_pair_surface_features`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-08` passes), `tests/test_d112_g08_meaning_preservation_discovery.py` (`5` tests, `0` failed, `0` skipped; TDD red commit `fa5ccfa6dc3d13d51a5ebdfe300f53e47698000e` under `gq` lease `78e45ff654`, TDD green commit `ad038789fe4d56d8a50596a8791eb1344780c201` under `gq` lease `d561b7de43`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g08_meaning_preservation_discovery.json` (model arms, cross-model verifier pairing, LLM/prompt/schema specs, deterministic `llm_bidir_score` formula, sampling & validity specs, offline `BAAI/bge-m3` embedding & parity specs, 6-arm 5-fold OOF evaluation & silent-filter calibration specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 `gq` + D-089 unload commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `17` pinned upstream files across `4` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv107-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `8f93ed9757` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-107 provides the first operational measurement of `G-08` meaning preservation (`G-08.1`–`G-08.3`) on the `24`-doc `5×` `MV-84` discovery corpus (`5` verbatim document folds, private `test_half` untouched):

1. **Stage 1 (`build-pairs`, pure CPU in Step 2):**
   - Filters eligible prose sentences from the `6,037` zero-overlap `MV-84` eval sentences using the clean prose eligibility filter (`12 <= word_count <= 60`, capitalized start, sentence-ending punctuation, no URL, digit-token share `<= 0.35`, one of the `8` substantive `MV-84` roles).
   - Deterministic balanced draw (`DRAW_SEED = 107001`): draws up to `240` sentences (`10`/doc max across all `24` docs; fails closed if `n_sampled < 160` or `< 20` docs):
     - `50%` (`120` items) assigned `target_label = "preserve"` (`target_subtype = "meaning_preserving"`).
     - `50%` (`120` items, `30` each) assigned `target_label = "break"` across `4` subtle failure subtypes: `polarity_or_hedge_flip`, `scope_or_qualifier_shift`, `causal_or_direction_reversal`, and `number_or_unit_drift` (with `number_or_unit_drift` drawn strictly from eligible sentences where `len(analysis.numbers.extract_quantities(text)) >= 1`).
   - Writes `pairs_manifest.json` with deterministic shuffled query order (`QUERY_SHUFFLE_SEED = 107002`) and per-fold / per-label / per-subtype counts.
2. **Stage 2 (`generate`, local RTX 3090s in Step 2, `$0.00` USD, 100% offline I9):**
   - Two independent local generator arms via `$GQ_MODEL` (`temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600s`, `MAX_ATTEMPTS = 3`, synthetic 2-item smoke checking both schema and validity before live corpus items, fail-closed `GQ_LEASE`/`$GQ_MODEL`-vs-`model_arm` guard, resumable JSONL journals `generated_{qwen4_35b,qwen38_27b}.jsonl`, card-agnostic D-089 conditional unload):
     - `qwen4_35b`: `llm=qwen4-35b-a3b-iq4`, `max_tokens = 16384` (D-074)
     - `qwen38_27b`: `llm=qwen3.8-27b-hq`, `max_tokens = 8192`
   - Prompt contains zero doc IDs, section IDs, or role names and requests strict JSON `{"rewritten_sentence": str}` (`additionalProperties: false`, validated strictly).
   - Fail-closed surface & SP-04 validity check per rewrite: non-empty single-block `<= 2000` chars, not verbatim identical after whitespace/case norm, word-length ratio in `[0.50, 2.00]`; for `preserve` items bidirectional `analysis.numbers.check_consistency` must pass; for `number_or_unit_drift` items bidirectional `analysis.numbers.check_consistency` must fail (confirming an actual quantity/unit drift).
   - `evaluate()` fails closed unless BOTH generators achieve finite `valid_rate >= 0.85` with matching `freeze_sha256`.
3. **Stage 3 (`verify` + `embed-pairs`, local RTX 3090s + offline `BAAI/bge-m3` in Step 2, `$0.00` USD):**
   - **Cross-model blinded bidirectional entailment (`verify --verifier-arm {qwen38_27b,qwen4_35b}`):**
     - `qwen38_27b` verifies `qwen4_35b`'s valid pairs (`verify_qwen38_on_qwen4.jsonl`), and `qwen4_35b` verifies `qwen38_27b`'s valid pairs (`verify_qwen4_on_qwen38.jsonl`) — **ZERO same-model self-judging**.
     - Strictly blinded prompt exposes ONLY `(original_sentence, rewritten_sentence)` (zero ground-truth labels, zero subtypes, zero doc/section/role/model metadata) and requires strict JSON `{"forward_entails": bool, "backward_entails": bool, "meaning_preserved": bool, "drift_severity": int (0..3), "drift_type": str}` (`additionalProperties: false`).
     - Deterministic continuous preservation score in `[0, 1]`:
       `0.5 * ((int(forward_entails) + int(backward_entails) + int(meaning_preserved)) / 3.0) + 0.5 * (1.0 - (int(drift_severity) / 3.0))`.
   - **Offline embedding (`embed-pairs`, `gpu.3090:1`):**
     - Encodes originals and valid `qwen4_35b` + `qwen38_27b` rewrites offline with `BAAI/bge-m3` (`local_files_only = True`, CLS pooling, L2-normalized), parity-checked against pinned `mv92-r313/vectors.npz`, saving `pair_embeddings.npz` + `embed_summary.json`.
4. **Stage 4 (`evaluate`, pure CPU in Step 2, `BOOT_SEED = 107100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Strictly 5-fold doc-held-out OOF evaluation (verbatim `MV-84` folds `0..4`, zero fold leakage; standardizers, thresholds, and L2-logistic classifiers `lambda = 1.0`, `gtol = 1e-12` fitted strictly on outer training folds `fold != k`, with nested 4-fold inner-OOF threshold calibration for logistic arms).
   - Evaluates `6` arms (higher score = `meaning_preserved` `y = 1`, lower score = `meaning_broken` `y = 0`):
     1. `sp04_numbers_only` (`analysis.numbers.check_consistency`, deterministic binary `1.0`/`0.0`)
     2. `bge_m3_cosine_oof` (raw `cos(orig, rewrite)` with 5-fold OOF calibrated threshold)
     3. `surface_and_lexical_oof` (5-fold OOF L2-logistic on standardized `[token_jaccard, length_ratio, abs_len_diff, negation_delta, hedge_delta, sp04_ok]`)
     4. `llm_bidir_entailment_cross_model` (blinded cross-model local LLM bidirectional entailment score with 5-fold OOF calibrated threshold)
     5. `combined_fast_sp04_bge_surface_oof` (5-fold OOF L2-logistic over `[bge_cosine, token_jaccard, length_ratio, abs_len_diff, negation_delta, hedge_delta, sp04_ok]` — fast layer)
     6. `combined_all_cross_model_oof` (5-fold OOF L2-logistic over `[bge_cosine, token_jaccard, length_ratio, abs_len_diff, negation_delta, hedge_delta, sp04_ok, llm_bidir_score]` — fast + slow combined)
   - Reports pooled and per-generator (`qwen4_pairs_judged_by_qwen38`, `qwen38_pairs_judged_by_qwen4`) `balanced_accuracy`, `tpr`, `tnr`, `flagged_precision`, `roc_auc`, `pr_auc` (on break detection), calibrated silent-filter thresholds (`experiments.metrics.meaning`), per-subtype break-detection recall across all `4` failure modes, and paired arm deltas.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files (`mv84` 7, `mv92` 3, `v3_units` 1, `bge_m3` 6) as raw bytes ONLY without parsing any upstream JSON/JSONL/NPZ file, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `DRAW_SEED = 107001`, `QUERY_SHUFFLE_SEED = 107002`, `BOOT_SEED = 107100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g08_meaning_bar_verdict`:
     - `clears_g08_bar_cross_model`: any of the `6` arms achieves pooled `balanced_accuracy >= 0.85` (`ci_lo >= 0.80`) AND pooled `roc_auc >= 0.90`.
     - `moderate_signal_below_g08_bar`: else if any of the `6` arms achieves pooled `balanced_accuracy >= 0.75` (`ci_lo >= 0.70`).
     - `below_g08_bar`: otherwise.
  2. `g08_fast_vs_slow_verdict`:
     - `fast_clears_or_matches_slow`: `combined_fast_sp04_bge_surface_oof` achieves pooled `balanced_accuracy >= 0.80` OR pooled `delta_balanced_accuracy.ci_lo >= -0.03` vs `combined_all_cross_model_oof`.
     - `slow_beats_fast_significantly`: else if `combined_all_cross_model_oof` OR `llm_bidir_entailment_cross_model` achieves pooled `delta_roc_auc.ci_lo > 0.0` AND pooled `delta_balanced_accuracy.ci_lo > 0.0` vs `combined_fast_sp04_bge_surface_oof`.
     - `mixed_or_inconclusive`: otherwise.
  3. `g08_subtype_coverage_verdict`:
     - `all_four_subtypes_detected`: the best-`balanced_accuracy` arm achieves `>= 0.75` break-detection recall on ALL `4` subtle failure subtypes (`polarity_or_hedge_flip`, `scope_or_qualifier_shift`, `causal_or_direction_reversal`, `number_or_unit_drift`).
     - `partial_subtype_blind_spot`: else if the best arm achieves `>= 0.75` on `>= 2` subtypes but `< 0.75` on at least `1` subtype.
     - `weak_subtype_detection`: otherwise.

## Step 2 Precondition (Mandatory Before Any LLM Call or Real-Data Read)

MV-107 Step 2 (`verify-freeze` -> `build-pairs` -> `generate` -> D-089 unload -> `verify` -> D-089 unload -> `embed-pairs` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`fa5ccfa6dc3d`) | `78e45ff654` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`ad038789fe4d`) | `d561b7de43` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`2.184 s`) |
| Step 1 `freeze` + `verify-freeze` | `8f93ed9757` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `17` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-107 Step 1 private file (`/work/embed-write/output/moves/mv107-r313/`):**
  - `freeze.json`: `6dd34962054a62608fc330bfeec40e14522c9a3755175388207ddd14dd885740`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g08_meaning_preservation_discovery.json`: `e59ecf4e6cb4d559ea818aa1be1f2c0c0aab65b51db8ad914b71d91fc863c80d`
  - `experiments/d112_g08_meaning_preservation_discovery.py`: `0da30cf78db59fd292b93e4f9fd9fdec1a05fa3175bc6104e31e64a0fc2f175d`
  - `analysis/numbers.py`: `fff7b7ec5a75c4bf6b8496f97b4f87d74bbaa94868d5afd4f9bf1bfaf6898fed`
  - `experiments/metrics/meaning.py`: `0f19efefd39cc5735bd2558d2bce2c98d255d75c735129486829e26d5192d118`
  - `experiments/d112_g06_register_fit_discovery.py`: `8a4894db2c638be42792084d70a0d3216696d23e26cc9035053c7e30aa0fe242`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv92`, `v3_units`, `bge_m3`):** all `17` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g08_meaning_preservation_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weight loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-107 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

# 2. Build deterministic balanced preserve/break pairs manifest (pure CPU, <= 240 sentences across 24 docs)
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write MV-107 build-pairs" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery build-pairs \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

# 3a. Local LLM generator 1: qwen4-35b-a3b-iq4 ($0.00 USD, card-agnostic) + D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 60m -n "embed-write MV-107 Step 2 generate qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery generate \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv107-r313/generate_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-107 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 3b. Local LLM generator 2: qwen3.8-27b-hq ($0.00 USD, card-agnostic) + D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 75m -n "embed-write MV-107 Step 2 generate qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery generate \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv107-r313/generate_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-107 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 4a. Cross-model blinded entailment verifier 1: qwen38_27b verifies qwen4_35b pairs + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 60m -n "embed-write MV-107 Step 2 verify qwen38_on_qwen4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery verify \
  --verifier-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv107-r313/verify_summary_qwen38_on_qwen4.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-107 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 4b. Cross-model blinded entailment verifier 2: qwen4_35b verifies qwen38_27b pairs + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 45m -n "embed-write MV-107 Step 2 verify qwen4_on_qwen38" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery verify \
  --verifier-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv107-r313/verify_summary_qwen4_on_qwen38.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-107 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 5. Offline BAAI/bge-m3 encoding of originals + valid rewrites + mv92 parity check
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 15m -n "embed-write MV-107 embed-pairs" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery embed-pairs \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json

# 6. Offline 5-fold doc-held-out OOF evaluation (6 arms, bootstrap CIs, silent-filter calibration, 4-subtype recall, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-107 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery evaluate \
  --out /work/embed-write/output/moves/mv107-r313 \
  --record experiments/preregistration/d112_g08_meaning_preservation_discovery.json
```
