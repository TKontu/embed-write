# MV-111 · D-112 `G-05` Placement Contrastive Stage-2 Verifier Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze (Round 222, D-115) directly targeting the `~0.33–0.38 FF/doc` Stage-2 verifier precision gap isolated by D-023-audited `MV-108` (`PR #1602`, `two_layer_mv102_qwen2m_oof` `PR-AUC = 0.6576`, `FF/doc@R50 = 1.3750`) and `MV-103` (`PR #1587`, `two_layer_mv99_qwen2m_oof` `PR-AUC = 0.6620`, `FF/doc@R50 = 1.3333`) while freezing ahead per D-102. It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL parsing of any upstream file** (raw-byte SHA-256 hashing of all `9` pinned upstream files ONLY), **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-111 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A532` (2026-12-17).
- **Module & tests:** `experiments/d112_g05_contrastive_placement_verifier.py` (`verify_inputs`, `freeze`, `verify_freeze`, `verify`, `evaluate`, `evaluate_verdicts`, `format_contrastive_prompt`, `validate_contrastive_response`, `compute_contrastive_score`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_g05_contrastive_placement_verifier.py` (`5` tests, `0` failed, `0` skipped; TDD red commit `7ac6443d803756f074feb54f26675f6661b127d0` under `gq` lease `e766a3e905`, green commit `18e7680ed8805a9b33c3adab215999ea16226b52` under `gq` lease `18a623e826`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g05_contrastive_placement_verifier.json` (blinded contrastive fit-margin & counterfactual-removal prompt template, closed `reason_code` enum & strict JSON schema; local model specs `llm=qwen4-35b-a3b-iq4` (`max_tokens = 16384`, D-074) and `llm=qwen3.8-27b-hq` (`max_tokens = 8192`) via strict arm-matched `$GQ_MODEL` at `temperature = 0.0` with `HTTP_TIMEOUT = 600.0 s`, `<think>...</think>` stripping before JSON extraction, and explicit `truncated_max_tokens` tracking; derived `contrastive_score` formula; 7 primary arms + 5 parity-checked baselines; 5-fold doc-held-out L2-logistic OOF fusion specs; exhaustive 3-axis pre-registered verdict rules; Step 2 commands + placement-safe card-agnostic D-089 unloads with escaped ERE regex; raw-byte SHA-256 digests for all `9` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv111-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `2c26af35ba` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-112, D-115)

MV-111 tests whether replacing `MV-108`'s generic Stage-2 placement prompt with an explicit **contrastive fit-margin & counterfactual-removal** verifier on `MV-108`'s exact frozen `989`-candidate zero-truncation `r85` funnel (`207` planted positives, `782` unperturbed negatives across `MV-91..MV-108`'s exact `5,208`-item placement denominator / `246` positives / `24` non-MV-33 discovery docs / `5` verbatim folds; private `test_half` untouched; 100% offline I9; `$0.00` USD) closes the remaining `~0.33–0.38 FF/doc` gap to the `G-05` operational placement bar (`P@R50 >= 0.70`, `R@R50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`):

1. **Contrastive Fit-Margin & Counterfactual-Removal Stage-2 Verifier (`verify`, both RTX 3090s in parallel via `$GQ_MODEL`, `$0.00` USD):**
   - Queries `qwen4_35b` (`llm=qwen4-35b-a3b-iq4`, `max_tokens = 16384`) and `qwen38_27b` (`llm=qwen3.8-27b-hq`, `max_tokens = 8192`) at `temperature = 0.0`, `HTTP_TIMEOUT = 600.0 s`, `<think>` stripping, 2-item synthetic smoke check before the main pass, resumable JSONL journals (`contrastive_qwen4_35b.jsonl`, `contrastive_qwen38_27b.jsonl`) + `verify_summary_{arm}.json`, and card-agnostic D-089 conditional unload.
   - Strict blinded prompt over the full 0-based numbered multi-paragraph section (`P0..P(m-1)`) with the single highlighted target sentence `<<<TARGET>>> ... <<</TARGET>>>` (ZERO perturbation, label, fast-score, doc-ID, or section-ID leakage), requesting strict JSON:
     - `current_para_fit` (`int 0..10`),
     - `best_alt_para_idx` (`int`, `0`-based valid paragraph index `!= target_para_idx`, or `-1`),
     - `best_alt_para_fit` (`int 0..10`),
     - `removal_improves_current_para` (`int 0..10`),
     - `misplaced_flag` (`bool`),
     - `reason_code` (strict closed enum: `belongs_in_current_paragraph`, `clear_topic_mismatch_better_alt`, `disrupts_local_flow_and_fits_alt`, `method_or_result_out_of_place`, `borderline_or_transitional`).
   - Fail-closed parser & validator rejects `bool` for `int`, out-of-range scores, and invalid `best_alt_para_idx`.
   - Derived continuous score inside funnel: `contrastive_score = ((best_alt_para_fit - current_para_fit + 10.0) / 20.0 + (removal_improves_current_para / 10.0)) / 2.0` (clamped to `[0.0, 1.0]`; `0.0` outside funnel).
2. **5-Fold Doc-Held-Out Evaluation (`evaluate`, `BOOT_SEED = 111100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity against `mv108-r313/results.json` and `mv103-r313/results.json` on all `5` baseline arms (`hybrid_mv102_mv97_bge_oof`, `mv108_mv102_funnel_2m_qwen`, `two_layer_mv102_qwen2m_oof`, `mv103_mv99_funnel_2m_qwen`, `two_layer_mv99_qwen2m_oof`).
   - Evaluates **`7` primary arms** on the exact `5,208`-item denominator (`246` pos, `4,962` neg):
     1. `contrastive_funnel_qwen4`
     2. `contrastive_funnel_qwen38`
     3. `contrastive_funnel_2m_qwen`
     4. `two_layer_contrastive_qwen4_oof` (5-fold doc-held-out L2-logistic combining `[hybrid_mv102_mv97_bge_oof, funnel_indicator, fit_margin_q4, removal_q4, current_fit_q4, best_alt_fit_q4]`, `lambda = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
     5. `two_layer_contrastive_qwen38_oof` (same with `qwen38`)
     6. `two_layer_contrastive_2m_oof` (same with both contrastive arms' features)
     7. `two_layer_combined_generic_plus_contrastive_oof` (strictly OOF L2-logistic combining Stage-1 `hybrid_mv102_mv97_bge_oof`, `funnel_indicator`, `MV-108` generic `qwen4` + `qwen38` scores, and `MV-111` contrastive `qwen4` + `qwen38` features)
   - Reports operational metrics (`pr_auc`, `roc_auc`, `precision_at_r50`, `recall_at_r50`, `unperturbed_ff_per_doc_at_r50`, `precision_at_1ff`, `recall_at_1ff`), binary operating points, target-paragraph hit rates (detected positives & all funnel positives; comparing 0-based `best_alt_para_idx` against `true_home_paragraph - 1`), and paired deltas vs `two_layer_mv102_qwen2m_oof`, `two_layer_mv99_qwen2m_oof`, and `mv108_mv102_funnel_2m_qwen`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `9` pinned upstream files (`mv108` 5, `mv103` 4) as raw bytes ONLY, never parse any upstream JSON/JSONL/NPZ/NPY file, and never call `numpy.load` (proven by `test_step1_blindness_hashes_9_opaque_bytes_only_and_verify_freeze` using opaque non-JSON binary bytes).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Whole-document cluster bootstrap (`2,000` draws across `24` docs, linear quantiles `[0.025, 0.975]`):** `BOOT_SEED = 111100`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `mv111_placement_g05_rescue_verdict` (over `7` primary MV-111 arms):
     - `rescues_placement_to_g05_bar`: any primary arm achieves `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv108_and_mv103_below_g05_bar`: otherwise, if any primary arm achieves strictly positive `delta_pr_auc.ci_lo > 0.0` vs BOTH `two_layer_mv102_qwen2m_oof` and `two_layer_mv99_qwen2m_oof`, OR strictly positive `delta_recall_at_1ff.ci_lo > 0.0` vs both.
     - `no_gain_over_mv108_and_mv103`: otherwise.
  2. `mv111_contrastive_vs_generic_prompt_verdict`:
     - `contrastive_beats_generic_verifier`: `contrastive_funnel_2m_qwen - mv108_mv102_funnel_2m_qwen` has `delta_pr_auc.ci_lo > 0.0` OR `two_layer_contrastive_2m_oof - two_layer_mv102_qwen2m_oof` has `delta_pr_auc.ci_lo > 0.0`.
     - `contrastive_neutral_or_worse_than_generic`: otherwise.
  3. `mv111_target_para_hit_verdict`:
     - `target_para_hit_ge_80pct`: either `contrastive_qwen4_35b` or `contrastive_qwen38_27b` binary flags achieves target-paragraph hit rate `>= 0.80` among detected positives.
     - `target_para_hit_below_80pct`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or LLM Call)

MV-111 Step 2 (`verify-freeze` -> parallel `verify --model-arm qwen4_35b` + D-089 unload & `verify --model-arm qwen38_27b` + D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`7ac6443d8037`) | `e766a3e905` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`18e7680ed880`) | `18a623e826` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`8.931 s`) |
| Step 1 `freeze` + `verify-freeze` | `2c26af35ba` | `cpu:2` | 2 | 0 | `ok = true`, `9` upstream raw-byte hashes, `0` upstream reads, `0` `np.load`, `0` GPU fits, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-111 Step 1 private file (`/work/embed-write/output/moves/mv111-r313/`):**
  - `freeze.json`: `66c5cdb2642948205cbae7c3d2542ef2cd4f08490b60496c13df113395ff0dee`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g05_contrastive_placement_verifier.json`: `502ef951bb884e4e4f27dd3add2b5c62b6d73d5bd4e05d3c540e6a2a1154eb31`
  - `experiments/d112_g05_contrastive_placement_verifier.py`: `1769f40a89124656f314155f0a60dc8c250cbdb63cb5e75772a22a8e444cd5d7`
- **Upstream audited inputs (`mv108` 5 + `mv103` 4 = 9 files):**
  - `mv108/freeze.json`: `45ab82618024723f3cf7a15b8b5c6ef33a8d5e2a78e26b6d55a1ed8a8e796655`
  - `mv108/funnel_manifest.json`: `18b09bb5f896af2927efa6b924b9b4ae1c7cc50fbb4d3e9b83c4b89bf8b023c1`
  - `mv108/part_a_qwen4_35b.jsonl`: `5d892d791ff6ad7c4fece2210aaa7ba1eca6bd3c2d3b91f89d565a904d51ea07`
  - `mv108/part_a_qwen38_27b.jsonl`: `bf3c6010dd288e4e7a418a5519f7801beb682a8ec8f9968fec2f74c9df6559a3`
  - `mv108/results.json`: `c20f34b6e3227c04bada7887718c6c63555cc2489c5d21bd36e6c8fe1a82e3be`
  - `mv103/freeze.json`: `d17179c630237c8bf6051a3135e4e0c84f1ca79cab26d0e0c9a3296dcdc8bd60`
  - `mv103/part_a_qwen4_35b.jsonl`: `62009c8df73ef648d40853ec1a757beb252273fb2eec47790b306852f4a281fc`
  - `mv103/part_a_qwen38_27b.jsonl`: `e2f71b27c0334b69c2a39bd983493f9bb934293b7bc12fc01f74edb74e68f29f`
  - `mv103/results.json`: `91d029cd7392db7387157a1fe2e3fefc0e13bf6338bfbbfa23de28ec4d00e074`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero JSON/NPZ reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-111 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify-freeze \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json

# 2a. Verify arm 1: qwen4_35b (llm=qwen4-35b-a3b-iq4 via $GQ_MODEL, max_tokens=16384, 989 candidates, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 120m -n "embed-write MV-111 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json

# 2b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv111-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-111 qwen4_35b unload" -- bash -c '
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

# 3a. Verify arm 2: qwen38_27b (llm=qwen3.8-27b-hq via $GQ_MODEL, max_tokens=8192, 989 candidates, $0.00 USD)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 180m -n "embed-write MV-111 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json

# 3b. D-089 conditional llama-swap unload for qwen38_27b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv111-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-111 qwen38_27b unload" -- bash -c '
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

# 4. Offline evaluation (MV-108 & MV-103 parity <= 1e-12, 7 primary arms, OOF logistic, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-111 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier evaluate \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json
```

---

## D-034 Amendment 1 (Pre-Evaluate Per-Item Enum Schema & Cryptographic Preservation of `A533`, Round 230 / `R313/A540`)

- **Lane & base:** `R313/A540` (2026-12-17, pinned base `65a6d33c531ff20b1e661f896c7e8830b5ec6332`, pure CPU, `$0.00` USD, `0` LLM calls, `0` GPU fits, `0` `evaluate()` calls, `0` real-data JSON/JSONL parsing — raw-byte SHA-256 hashing ONLY).
- **Exact `R313/A533` 1-item blocker:** During Step 2's first attempt (`R313/A533`), `qwen38_27b` completed **`989/989` OK** (`0` failed) and `qwen4_35b` completed **`988/989` OK, `1` failed**. That single `qwen4_35b` funnel item (`n_paragraphs = 19`, `target_para_idx = 14`) hit deterministic `schema_validation_failed` on all 3 greedy `temperature = 0.0` attempts because `CONTRASTIVE_JSON_SCHEMA` constrained `best_alt_para_idx >= -1` without constraining `< n_paragraphs` or `!= target_para_idx`. Strictly read-only Step-1 code was left untouched, `0` `evaluate()` calls were run, `0` metrics or verdicts were computed or seen, and all `1,977/1,978` completed responses remained preserved on disk.
- **Amendment 1 change (minimal, pre-evaluate):**
  1. Added `build_contrastive_json_schema(n_paragraphs: int, target_para_idx: int) -> dict` in `experiments/d112_g05_contrastive_placement_verifier.py` returning a fresh schema dict identical to `CONTRASTIVE_JSON_SCHEMA` except `properties['best_alt_para_idx']` is `{'type': 'integer', 'enum': [-1] + [i for i in range(n_paragraphs) if i != target_para_idx]}` (fail-closed `ValueError` on invalid inputs), and passed it to `client.chat_json(...)` inside `verify()`. **Zero changes** to `CONTRASTIVE_SYSTEM_PROMPT`, `CONTRASTIVE_USER_TEMPLATE`, `validate_contrastive_response()`, `compute_contrastive_score()`, `evaluate()`, `evaluate_verdicts()`, `BOOT_SEED`, or any threshold.
  2. Archived original `freeze.json` (`66c5cdb2…`) verbatim to `freeze-superseded-a533.json` and `verify_summary_qwen4_35b.json` (`0ce6b4f2…`) verbatim to `verify_summary_qwen4_35b_pre_amendment.json`.
  3. Added `--amendment-1` to `freeze()` and fail-closed `amendment_1` manifest verification in `verify_freeze()`: always verifies the 4 intact preserved files verbatim AND verifies that `contrastive_qwen4_35b.jsonl` has byte length `>= 501,002` (`== 501,002` when `allow_step2_outputs=False`) with exact `501,002`-byte prefix SHA-256 `eff5f0146a4045ba5f92cea64ec165ac9eef4d9f463672261567aadf302f7dfc`.
- **Tests:** `tests/test_d112_g05_contrastive_placement_verifier.py` expanded from `5` to `8` tests (TDD red commit `ef0c1b6b9d9ac0aa67a1651be52184229a564c2f` under `gq` lease `ffba6dcc10`; TDD green commit `4efc78610d64940e325b9a57d1b5023ab692e752` under `gq` lease `3ff2bc4bdd`, `8/8` OK in `6.769 s`).

### Amendment 1 Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`ef0c1b6b9d9a`) | `ffba6dcc10` | `cpu:2` | 2 | 1 | Intended 3 errors on new Amendment 1 tests (`5` existing OK) |
| TDD green (`4efc78610d64`) | `3ff2bc4bdd` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`6.769 s`) |
| `freeze --amendment-1` + `verify-freeze` | `109dadd07c` | `cpu:2` | 2 | 0 | `ok = true`, `9` upstream + `4` intact + `501,002`-byte prefix verified, `$0.00` USD |

### Amendment 1 Pinned Hashes (sha256)

- **Refreshed MV-111 Amendment 1 freeze & tracked artifacts:**
  - `/work/embed-write/output/moves/mv111-r313/freeze.json`: `7a1f027b1b2d7dca500296f9906a189adb0e04b6f51b7b10e61710d6882c8d6b`
  - `experiments/preregistration/d112_g05_contrastive_placement_verifier.json`: `6534d659fcb0020f4f61d8843a1840d3b0fbef8bab753f5c353f7539fcbb038f`
  - `experiments/d112_g05_contrastive_placement_verifier.py`: `31ec2e20b8490c219d33c0adfdf9051268b9179497c5de203b912709bc0d8ce4`
- **Preserved `R313/A533` artifacts (`/work/embed-write/output/moves/mv111-r313/`):**
  - `freeze-superseded-a533.json` (intact): `66c5cdb2642948205cbae7c3d2542ef2cd4f08490b60496c13df113395ff0dee`
  - `contrastive_qwen38_27b.jsonl` (intact, `989/989 OK`): `077e5d8f1999a9301ac2a4224856d13d18de4111ce5815b953969b251237edb0`
  - `verify_summary_qwen38_27b.json` (intact): `7580fd18d1384bf8376b63de03885d64f94e26b208d0c3bc8b2870b95a7cfd11`
  - `verify_summary_qwen4_35b_pre_amendment.json` (intact): `0ce6b4f2684e2caa5b7507b210b7b32b808d7fcb62ed445e1c4175f89327c840`
  - `contrastive_qwen4_35b.jsonl` (pre-resume prefix, exact `501,002` bytes, `988/989 OK`, `1` failed): `eff5f0146a4045ba5f92cea64ec165ac9eef4d9f463672261567aadf302f7dfc`

### Step 2 Resume Commands (Only After Amendment 1 Passes D-034 Review & Merges)

```sh
# 1. Verify amended freeze & preserved A533 hashes/prefix (pure CPU, raw-byte hashes only)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-111 Amendment 1 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify-freeze \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json

# 2a. Resumable verify for qwen4_35b ONLY (queries 2 smoke items + 1 pending item, appends 1 ok line; qwen38_27b already 989/989 OK)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 15m -n "embed-write MV-111 Step 2 resume qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json

# 2b. D-089 conditional llama-swap unload for qwen4_35b (card-agnostic, placement-safe, escaped ERE regex)
MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv111-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-111 qwen4_35b unload" -- bash -c '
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

# 3. Offline evaluation (verifies intact qwen38_27b + exact 501,002-byte qwen4_35b prefix, MV-108 & MV-103 parity <= 1e-12, 7 primary arms, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-111 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier evaluate \
  --out /work/embed-write/output/moves/mv111-r313 \
  --record experiments/preregistration/d112_g05_contrastive_placement_verifier.json
```
