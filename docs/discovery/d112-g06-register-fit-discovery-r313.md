# MV-106 · D-112 `G-06` Content-Controlled Register-Fit Discovery — Cross-Generator Local LLM Default-Style Rewrites (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`) & 5-Fold Doc-Held-Out Benchmark: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** first operational discovery for `G-06` register fit (`docs/todo-01-experiments.md` `G-06.1`–`G-06.3`, `RG-01`–`RG-05`; Round 212, freezing the next RTX 3090 run ahead per D-102) on the `24`-doc `5×` `MV-84` discovery corpus (`6,037` zero-overlap eval sentences / `5` verbatim document folds). It is **NOT** a `G-06` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero model weight loads**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend (100% offline invariant I9).

- **Row & lane:** MV-106 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A517` (2026-12-17).
- **Module & tests:** `experiments/d112_g06_register_fit_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `is_eligible_sentence`, `format_rewrite_prompt`, `validate_rewrite_schema`, `validate_rewrite_content`, `build_d089_unload_command`, `build_pairs`, `rewrite`, `encode_texts_bge_m3`, `embed_rewrites`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-06` passes), `tests/test_d112_g06_register_fit_discovery.py` (`5` tests, `0` failed, `0` skipped; TDD red commit `bf844cd1992979ebc3ff95eae32909d15e862812` under `gq` lease `05cc2e01d2`, TDD green commit `824ef11f9b4525eca6838c800786c16e425b1000` under `gq` lease `d93c6fba5d`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g06_register_fit_discovery.json` (model arms, LLM/prompt/schema specs, sampling & content-preservation specs, offline `BAAI/bge-m3` embedding & parity specs, 7-arm 5-fold OOF evaluation & nested inner-fold stacking specs, seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 `gq` + D-089 unload commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `17` pinned upstream files across `4` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv106-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `20d51d2606` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

MV-106 provides the first content-controlled operational measurement of `G-06` register fit (`G-06.1`–`G-06.3`, `RG-01`–`RG-05`) on the `24`-doc `5×` `MV-84` discovery corpus (`5` verbatim document folds, private `test_half` untouched):

1. **Stage 1 (`build-pairs`, pure CPU in Step 2):**
   - Filters eligible prose sentences from the `6,037` zero-overlap `MV-84` eval sentences: `12 <= word_count <= 60`, capitalized start (or opening quote + uppercase), sentence-ending punctuation (`.`/`!`/`?`), no URL (`http`/`www.`), digit-token share `<= 0.35`, and strictly one of the `8` `MV-84` substantive roles (excluding `other`/`outside`).
   - Deterministic balanced role-stratified draw (`DRAW_SEED = 106001`): across all `24` docs (sorted by `doc_id`), draws up to `20` sentences per doc via round-robin over the doc's deterministically shuffled substantive roles, capped at `MAX_PAIRS = 480` total sentences. Fails closed if `n_sampled < 240` or `< 20` docs are represented.
   - Writes `pairs_manifest.json` with deterministic shuffled query order (`QUERY_SHUFFLE_SEED = 106002`) and per-fold / per-role counts.
2. **Stage 2 (`rewrite`, local RTX 3090s in Step 2, `$0.00` USD, 100% offline I9):**
   - Two independent local generator arms via `$GQ_MODEL` (`temperature = 0.0`, `<think>` stripping, `HTTP_TIMEOUT = 600s`, `MAX_ATTEMPTS = 3`, synthetic 2-item smoke before live corpus items, fail-closed `GQ_LEASE`/`$GQ_MODEL`-vs-`model_arm` guard, resumable JSONL journals `rewrites_{qwen4_35b,qwen38_27b}.jsonl`, card-agnostic D-089 conditional unload):
     - `qwen4_35b`: `llm=qwen4-35b-a3b-iq4`, `max_tokens = 16384` (D-074)
     - `qwen38_27b`: `llm=qwen3.8-27b-hq`, `max_tokens = 8192`
   - Blinded prompt exposes ONLY the input sentence (zero doc IDs, section IDs, role names, or labels) and requests a plain, neutral default-prose rewrite preserving every factual claim, entity, and numerical quantity/unit in strict JSON `{"rewritten_sentence": str}`.
   - Fail-closed content-preservation validation per rewrite: non-empty single-block `<= 2000` chars, not verbatim identical after whitespace/case normalization, word-length ratio in `[0.50, 2.00]`, and bidirectional `SP-04` `analysis.numbers.check_consistency` (every quantity in original preserved and no mismatched/invented quantities).
   - `evaluate()` fails closed unless BOTH generators achieve `valid_rate >= 0.85`, and restricts paired cross-generator evaluation to the intersection valid under both generators.
3. **Stage 3 (`embed-rewrites`, GPU `gpu.3090:1` in Step 2, 100% offline I9):**
   - Encodes every sampled original sentence and every valid `qwen4_35b` and `qwen38_27b` rewrite using offline local `BAAI/bge-m3` (`local_files_only = True`, CLS pooling, L2-normalized `1024`-dim vectors).
   - Computes `doc_mean_bge_vecs` from pinned `mv92-r313/vectors.npz` (`bge_m3_indep`) across all sentences of each doc, parity-checks freshly encoded `orig_vecs` against pinned `mv92-r313/vectors.npz` (fail-closed unless `max_abs_diff <= 1e-3` or `min_cosine >= 0.9999`), and computes `RG-04` `analysis.register_features.sentence_features()` (`words`, `hedges`, `passive`, `numbers`, `connectives`) for all originals and valid rewrites.
4. **Stage 4 (`evaluate`, pure CPU in Step 2, `BOOT_SEED = 106100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Strictly 5-fold doc-held-out evaluation using verbatim `MV-84` doc folds (`0..4`).
   - Topic-centering (`G-06.3`): `v_doc_centred = l2_norm(v - mu_d)` subtracting the exact same corpus document mean `mu_d` from both original and rewrite (zero label leakage).
   - Evaluates `7` arms (higher score = more off-register / LLM-like, `y = 1` rewrite, `y = 0` corpus):
     1. `bge_genre_profile_dist` (`RG-01`/`RG-05` cosine distance to training-fold per-role corpus centroid, fallback to global training-fold corpus centroid if `< 5` train samples; generator-free)
     2. `bge_doc_centred_profile_dist` (same on `v_doc_centred`; generator-free)
     3. `bge_corpus_vs_llm_logreg_oof` (`RG-03` 5-fold OOF L2-logistic `lambda = 1.0`, `gtol = 1e-12` on standardized raw BGE-M3 vectors)
     4. `bge_doc_centred_logreg_oof` (`RG-03` on standardized `v_doc_centred`)
     5. `rg04_surface_features_logreg_oof` (`RG-04` 5-fold OOF L2-logistic on standardized surface features)
     6. `combined_bge_profile_clf_oof` (`G-06.2` nested 4-fold inner-OOF stacking inside each outer training fold over `[bge_genre_profile_dist, bge_doc_centred_profile_dist, bge_corpus_vs_llm_logreg_oof, bge_doc_centred_logreg_oof]`)
     7. `combined_all_oof` (nested 4-fold inner-OOF stacking over all 5 level-1 features including `RG-04` surface features)
   - Evaluates same-generator OOF (`same_qwen4`, `same_qwen38`, `pooled_same_generator`) and cross-generator OOF (`cross_qwen4_to_qwen38`, `cross_qwen38_to_qwen4`, `pooled_cross_generator`) with `roc_auc`, `pr_auc`, `within_pair_accuracy`, `mean_score_gap`, `abs_pearson_r_with_topic_cosine`, paired arm deltas, per-role breakdown across all `8` substantive roles, and full `RG-04` `analysis.register_features.compare()` Cohen's `d` feature report.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files (`mv84` 7, `mv92` 3, `v3_units` 1, `bge_m3` 6) as raw bytes ONLY without parsing any upstream JSON/JSONL/NPZ file, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `DRAW_SEED = 106001`, `QUERY_SHUFFLE_SEED = 106002`, `BOOT_SEED = 106100` (`2,000` whole-document cluster bootstrap draws across `24` docs, linear quantiles `[0.025, 0.975]`).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g06_register_bar_verdict`:
     - `clears_g06_bar_cross_generator`: any of the `7` arms simultaneously achieves pooled same-generator `roc_auc >= 0.80` (`ci_lo >= 0.75`) AND pooled cross-generator `roc_auc >= 0.80` (`ci_lo >= 0.75`).
     - `clears_g06_bar_same_generator_only`: else if any of the `7` arms achieves pooled same-generator `roc_auc >= 0.80` (`ci_lo >= 0.75`).
     - `below_g06_bar`: otherwise.
  2. `g06_topic_confound_verdict`:
     - `style_survives_topic_removal`: `bge_doc_centred_logreg_oof` OR `combined_all_oof` achieves pooled cross-generator `roc_auc >= 0.75` (`ci_lo > 0.70`) AND pooled cross-generator `within_pair_accuracy >= 0.75`.
     - `partially_topic_confounded`: else if `bge_doc_centred_logreg_oof` OR `combined_all_oof` achieves pooled cross-generator `roc_auc >= 0.65` (`ci_lo > 0.55`).
     - `topic_dominated_or_null`: otherwise.
  3. `g06_arm_comparison_verdict`:
     - `combined_beats_profile_and_surface`: `combined_all_oof` achieves pooled cross-generator `delta_roc_auc.ci_lo > 0.0` vs BOTH `bge_genre_profile_dist` AND `rg04_surface_features_logreg_oof`.
     - `classifier_beats_profile_distance`: else if `bge_doc_centred_logreg_oof` OR `bge_corpus_vs_llm_logreg_oof` achieves pooled cross-generator `delta_roc_auc.ci_lo > 0.0` vs `bge_genre_profile_dist`.
     - `profile_or_surface_competitive_or_mixed`: otherwise.

## Step 2 Precondition (Mandatory Before Any LLM Call or Real-Data Read)

MV-106 Step 2 (`verify-freeze` -> `build-pairs` -> `rewrite` -> D-089 unload -> `embed-rewrites` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`bf844cd19929`) | `05cc2e01d2` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`824ef11f9b45`) | `d93c6fba5d` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`4.140 s`) |
| Step 1 `freeze` + `verify-freeze` | `20d51d2606` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `17` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-106 Step 1 private file (`/work/embed-write/output/moves/mv106-r313/`):**
  - `freeze.json`: `c894e4eccabebbc5eb637f209749fdf0e21ca20612d4a2a88dcf4599059384fb`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g06_register_fit_discovery.json`: `765bcb70492616e14455ea9c177c8231fa22abe21ec277fd1d1981c4f121e4ea`
  - `experiments/d112_g06_register_fit_discovery.py`: `8a4894db2c638be42792084d70a0d3216696d23e26cc9035053c7e30aa0fe242`
  - `analysis/register_features.py`: `2403e33bbe102796e81251a8f7b2ab9c0dc9e661f0391ab5310ac11913cba861`
  - `analysis/numbers.py`: `fff7b7ec5a75c4bf6b8496f97b4f87d74bbaa94868d5afd4f9bf1bfaf6898fed`
  - `analysis/register_profile.py`: `a907904d1b06d3b15c4de9766e617e7794f69fec7a6103a21946f59a6459c364`
  - `experiments/d112_g03_embedding_discovery.py`: `cff03ba56a16c294f22628543410f29cbd3c3a1c774c6bf0c39990b8039dd1ab`
  - `experiments/d112_g07_support_retrieval_and_cross_para.py`: `8504410f2e639e8f3984d2d3ce3ea9066c4f2cfad66fe73d9ff20e1c4839b51e`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84`, `mv92`, `v3_units`, `bge_m3`):** all `17` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g06_register_fit_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weight loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-106 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv106-r313 \
  --record experiments/preregistration/d112_g06_register_fit_discovery.json

# 2. Build deterministic balanced role-stratified pairs manifest (pure CPU, <= 480 sentences across 24 docs)
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write MV-106 build-pairs" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery build-pairs \
  --out /work/embed-write/output/moves/mv106-r313 \
  --record experiments/preregistration/d112_g06_register_fit_discovery.json

# 3a. Local LLM rewrite generator 1: qwen4-35b-a3b-iq4 ($0.00 USD, card-agnostic) + D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-106 Step 2 rewrite qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery rewrite \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv106-r313 \
  --record experiments/preregistration/d112_g06_register_fit_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv106-r313/rewrite_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-106 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 3b. Local LLM rewrite generator 2: qwen3.8-27b-hq ($0.00 USD, card-agnostic) + D-089 conditional unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-106 Step 2 rewrite qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery rewrite \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv106-r313 \
  --record experiments/preregistration/d112_g06_register_fit_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv106-r313/rewrite_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-106 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"

# 4. Offline BAAI/bge-m3 encoding of originals + valid rewrites + mv92 parity check + RG-04 features
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 15m -n "embed-write MV-106 embed-rewrites" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery embed-rewrites \
  --out /work/embed-write/output/moves/mv106-r313 \
  --record experiments/preregistration/d112_g06_register_fit_discovery.json

# 5. Offline 5-fold doc-held-out OOF evaluation (7 arms, same/cross-gen, bootstrap, RG-04 Cohen's d, 3-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-106 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery evaluate \
  --out /work/embed-write/output/moves/mv106-r313 \
  --record experiments/preregistration/d112_g06_register_fit_discovery.json
```
