# MV-105 · D-112 Two-Layer `MV-101` `hybrid_mv84_large_cooc_oof` Missing-Move Funnel -> Strong Local LLM Verifier (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`) for `G-05` Missing-Move Detection: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** two-layer fast-to-slow missing-move verifier discovery (Round 209, directly following audited `MV-101` `PR #1586` & `MV-103` `PR #1587`, freezing the next local-LLM RTX 3090 run ahead per D-102) on `MV-91`/`MV-93`/`MV-98`/`MV-101`'s exact `293`-section / `2,344`-pair `full_denominator` (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim folds) and `len_gated_ge8` `206`-section / `1,648`-pair subset (`883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-105 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A515` (2026-12-17).
- **Module & tests:** `experiments/d112_mv101_missing_move_slow_verifier.py` (`verify_inputs`, `freeze`, `verify_freeze`, `select_oof_funnel_3tier`, `format_missing_move_prompt`, `validate_missing_move_response`, `build_d089_unload_command`, `build_funnel`, `verify`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_mv101_missing_move_slow_verifier.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `7a14f5c5b2dcc6116b915adedacba89033672005` under `gq` lease `655ed13721`, TDD green commit `e52ec59b226e312f871e2a68165a4e4ff224cb30` under `gq` lease `cb98a77934`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv101_missing_move_slow_verifier.json` (model arms, LLM/prompt/schema specs, 3-tier funnel & two-layer evaluation specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 `gq` + D-089 unload commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `20` pinned upstream files across `7` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv105-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `2cb6fd0218` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-105 is the first two-layer slow-LLM test on `G-05` Missing-Move detection, directly combining audited `MV-101`'s best fast-layer OOF detector (`hybrid_mv84_large_cooc_oof`) with two strong local reasoning LLMs (`qwen4-35b-a3b-iq4` and `qwen3.8-27b-hq`, 100% offline I9, `$0.00` USD):

1. **Exact denominator & 10-arm parity check (`full_denominator` + `len_gated_ge8`):**
   - Exact `MV-91`/`MV-93`/`MV-98`/`MV-101` `full_denominator`: `293` eligible sections / `2,344` `(section, absent_role)` pairs (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery docs / `5` verbatim folds, private `test_half` untouched), plus `len_gated_ge8` (`206` sections `>= 8` original sentences / `1,648` pairs: `883` pos + `765` neg).
   - Recomputes and aligns all `10` baseline arms (`length_base_rate`, `mv84_move_cooc`, `bge_topic`, `hybrid_oof`, `mv98_trained_modernbert_base`, `mv98_hybrid_trained_cooc_oof`, `mv84_init_missing_large`, `mv84_init_missing_large_cal_oof`, `hybrid_mv84_large_cooc_oof`, `hybrid_mv84_large_mv98_cooc_oof`) and fails closed unless all `10` arms match pinned `mv91`/`mv93`/`mv98`/`mv101` `results.json` within `atol = 1e-12` on both `full_denominator` and `len_gated_ge8`.
2. **Stage-1 OOF 3-tier funnel (`build-funnel`, pure CPU in Step 2):**
   - Uses `MV-101`'s strictly OOF `hybrid_mv84_large_cooc_oof` score.
   - For each fold `k in 0..4`, selects the highest threshold `tau_k` on training folds (`fold != k`) achieving training recall `>= target_recall` on `full_denominator` positives, admitting held-out fold `k` pairs with `score >= tau_k`.
   - Deterministic cap/fallback at `<= 1,800` candidates: `r85` (`0.85`) -> `r80` (`0.80`) -> `r75` (`0.75`).
   - Builds strictly blinded deletion views reusing `MV-98`/`MV-101`'s `B-1`-fixed `render_section_prose` (removing all sentences of `absent_role` and skipping unannotated context sentences for `y = 1`; intact annotated text for `y = 0`), shuffles candidate query order deterministically (`QUERY_SHUFFLE_SEED = 105001`), and exposes ONLY optional section heading (`"(no heading)"` if empty), `<<<SECTION_TEXT>>>`, and `<<<CANDIDATE_MISSING_MOVE>>>` (single role name + concise neutral definition from the frozen `MV-84` `8`-role inventory) — zero labels, zero deletion counts, zero fast-layer scores, zero doc/section IDs.
3. **Stage-2 slow local LLM verifier (`verify`, GPU in Step 2):**
   - Two local model arms via `$GQ_MODEL` (`temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600s`, `MAX_ATTEMPTS = 3`, synthetic 2-item smoke before live corpus items, fail-closed `$GQ_MODEL`-vs-`model_arm` guard, resumable JSONL journals `missing_{qwen4_35b,qwen38_27b}.jsonl`, card-agnostic D-089 conditional unload):
     - `qwen4_35b`: `llm=qwen4-35b-a3b-iq4`, `max_tokens = 16384` (D-074)
     - `qwen38_27b`: `llm=qwen3.8-27b-hq`, `max_tokens = 8192`
   - Strictly validated JSON schema: `{"role_expected_in_section": bool, "role_already_present": bool, "missing_severity": int (0..10), "missing_flag": bool, "reason_code": "clear_gap_expected"|"partial_gap_helpful"|"already_covered"|"out_of_scope_for_section"|"too_short_or_unclear"}`.
4. **Evaluation (`evaluate`, pure CPU in Step 2, `BOOT_SEED = 105100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - `slow_score = missing_severity / 10.0` inside funnel (`0.0` outside); `slow_2m_qwen = 0.5 * (slow_qwen4 + slow_qwen38)`.
   - Evaluates `6` primary `MV-105` arms on BOTH `full_denominator` and `len_gated_ge8` (no refitting on `len_gated_ge8`):
     - `mv105_funnel_qwen4`, `mv105_funnel_qwen38`, `mv105_funnel_2m_qwen`
     - `two_layer_mv101_qwen4_oof`, `two_layer_mv101_qwen38_oof`, `two_layer_mv101_qwen2m_oof` (strictly OOF 5-fold doc-held-out L2-logistic `lambda = 1.0`, `gtol = 1e-12`, standardized strictly inside each training fold, over `[hybrid_mv84_large_cooc_oof, mv84_init_missing_large_cal_oof, funnel_indicator, slow_*]`).
   - Reports ranking & operating-point metrics, binary operating points (`missing_flag == true`, `role_expected_in_section and not role_already_present`), paired deltas vs `hybrid_mv84_large_cooc_oof` and `hybrid_oof` (and two-layer vs funnel-only), per-role breakdown across all `8` substantive roles, and verifier telemetry.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `20` pinned upstream files (`mv84` 7, `mv91` 2, `mv93` 2, `mv98` 3, `mv101` 3, `v3_units` 1, `v3_vectors` 2) as raw bytes ONLY without parsing any upstream JSON/JSONL/NPZ/NPY file and without calling `numpy.load` (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `QUERY_SHUFFLE_SEED = 105001`, `BOOT_SEED = 105100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `mv105_missing_g05_verdict` (`full_denominator`):
     - `rescues_missing_move_to_g05_bar`: any of the `6` `MV-105` arms simultaneously clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0`.
     - `beats_mv101_hybrid_below_g05_bar`: else if any of the `6` `MV-105` arms achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv84_large_cooc_oof`.
     - `no_gain_over_mv101_hybrid`: otherwise.
  2. `mv105_missing_len_gated_verdict` (`len_gated_ge8`):
     - `clears_g05_bar_on_len_gated`: any of the `6` `MV-105` arms simultaneously clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0` on `len_gated_ge8`.
     - `beats_mv101_on_len_gated_below_bar`: else if any of the `6` `MV-105` arms achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv84_large_cooc_oof` on `len_gated_ge8`.
     - `no_gain_on_len_gated`: otherwise.
  3. `mv105_two_layer_vs_funnel_only_verdict` (`full_denominator`):
     - `two_layer_beats_funnel_only_and_fast`: `two_layer_mv101_qwen2m_oof` achieves `delta_pr_auc.ci_lo > 0.0` vs BOTH `mv105_funnel_2m_qwen` AND `hybrid_mv84_large_cooc_oof`.
     - `slow_verifier_helps_in_either_form`: else if `two_layer_mv101_qwen2m_oof` OR `mv105_funnel_2m_qwen` achieves `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv84_large_cooc_oof`.
     - `slow_verifier_no_gain`: otherwise.

## Step 2 Precondition (Mandatory Before Any LLM Call or Real-Data Read)

MV-105 Step 2 (`verify-freeze` -> `build-funnel` -> `verify` -> D-089 unload -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`7a14f5c5b2dc`) | `655ed13721` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`e52ec59b226e`) | `cb98a77934` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`11.194 s`) |
| Step 1 `freeze` + `verify-freeze` | `2cb6fd0218` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `20` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-105 Step 1 private file (`/work/embed-write/output/moves/mv105-r313/`):**
  - `freeze.json`: `aa1144a556ab268ec4a1c7b0ceeaca7bf8d9df4a0e75ce80a64017ca7ebe37b3`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv101_missing_move_slow_verifier.json`: `4884cd3378e45a8999f61007db745d136bf32e577dd28ef686c9eb01e3225fa0`
  - `experiments/d112_mv101_missing_move_slow_verifier.py`: `f692306fa996e6ac6a728ed5b6b4d79426e7ca10b7549c8bd17d2b9afbde898a`
  - `experiments/d112_mv84_init_missing_move_detector.py`: `8c6bff62fb31fc331950065e1b0e01f61189edc0a16833d3027327529cae0b77`
  - `experiments/d112_trained_missing_move_detector.py`: `5c97c57def6e42ff4c462a8b633ab5d4469682f3c182aaaccbccddfac02b82a5`
  - `experiments/d112_mv99_funnel_and_decoupled_grounding.py`: `61e1dca7c6749c18a4d70a57e65c433afe3c7016a176f88f698845e7007ab749`
  - `experiments/d112_mv97_funnel_and_local_grounding.py`: `0482f68b01ab085ee16d7706f84a91eddde47da16a38aaca24d0dc88dfdec8f9`
  - `experiments/d112_slow_verifier_scaling.py`: `53f0ca2dad5d5e7e1b524c07b8bc18ae754736202a7d8c52e8f0884fe7f68867`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv91`, `mv93`, `mv98`, `mv101`, `v3_units`, `v3_vectors`):** all `20` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_mv101_missing_move_slow_verifier.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-105 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier verify-freeze \
  --out /work/embed-write/output/moves/mv105-r313 \
  --record experiments/preregistration/d112_mv101_missing_move_slow_verifier.json

# 2. Build Stage-1 OOF 3-tier funnel (r85 -> r80 -> r75 <= 1,800) & blinded deletion views (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-105 build-funnel" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier build-funnel \
  --out /work/embed-write/output/moves/mv105-r313 \
  --record experiments/preregistration/d112_mv101_missing_move_slow_verifier.json

# 3a. Local LLM verifier arm 1: qwen4-35b-a3b-iq4 ($0.00 USD, card-agnostic) + D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 120m -n "embed-write MV-105 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv105-r313 \
  --record experiments/preregistration/d112_mv101_missing_move_slow_verifier.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv105-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-105 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 3b. Local LLM verifier arm 2: qwen3.8-27b-hq ($0.00 USD, card-agnostic) + D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 150m -n "embed-write MV-105 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv105-r313 \
  --record experiments/preregistration/d112_mv101_missing_move_slow_verifier.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv105-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-105 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 4. Offline evaluation (10-arm parity check, 6 primary MV-105 arms, full + len_gated_ge8, bootstrap, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-105 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier evaluate \
  --out /work/embed-write/output/moves/mv105-r313 \
  --record experiments/preregistration/d112_mv101_missing_move_slow_verifier.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv101_missing_move_slow_verifier.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero LLM calls, zero GPU fits, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`build-funnel`, `verify`, D-089 unload, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** Stage-1 funnel caps LLM queries at `<= 1,800` candidates via deterministic `r85 -> r80 -> r75` fallback; Stage-2 streams one blinded section prompt at a time with resumable per-item JSONL appends (`missing_{qwen4_35b,qwen38_27b}.jsonl`), `PROMPT_MAX_CHARS = 32,000`, `HTTP_TIMEOUT = 600s`, and card-agnostic D-089 conditional unload.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
