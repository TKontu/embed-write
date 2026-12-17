# MV-117 · D-112 `RD-01`/`RD-02` Cross-Section Redundancy vs Intentional Recap Discovery: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze, empirically measuring the sole remaining unmeasured Stage-1 analysis signal in `docs/architecture.md` §5.6 while restocking both RTX 3090s ahead per D-102. It is **NOT** a `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL/NPZ parsing of any upstream file** (raw-byte SHA-256 hashing of all `20` pinned upstream files ONLY, with HF snapshot symlinks resolved via `os.path.realpath`), **zero `numpy.load` calls**, **zero model weight loads**, **zero GPU runs**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-117 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A550` (2026-12-17).
- **Module & tests:** `experiments/d112_rd02_redundancy_vs_recap_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `normalize_heading_to_section_type`, `build_pairs`, `generate`, `verify`, `score_fast`, `evaluate`, `evaluate_verdicts`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-04` passes), `tests/test_d112_rd02_redundancy_vs_recap_discovery.py` (`5` tests, `0` failed, `0` skipped; TDD red `eaf1f3de6307e1e339feb1cf9b2f3999e49b0740` under `gq` lease `07d5138b34` / green under `gq` lease `015127d887`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json` (RD-01 threshold sweep + deterministic heading->`section_type` normalization spec alongside raw `section_type` audit, balanced Class A/B/C manifest spec, dual-generator strictly cross-model LLM spec with `zero_self_judging = true`, `FactCG-DeBERTa-v3-Large` (`grounded_label_idx = 1`) + `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`entail = 0`, `neutral = 1`, `contra = 2`) bidirectional scoring & RTX 3090 single-pair latency benchmark spec, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands with card-agnostic `gq` claims and D-089 conditional unloads, and raw-byte SHA-256 digests for all `20` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv117-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_runs = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `ae77dfa1ab` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

`MV-117` empirically measures `RD-01`/`RD-02` cross-section redundancy vs intentional recap separation on `MV-84`/`MV-92`'s exact frozen `24` non-MV-33 discovery documents (`5` verbatim `MV-84` folds; private `test_half` untouched; 100% offline I9; `$0.00` USD):

1. **Unperturbed `RD-01` Volume & `RD-02` `section_rule` Audit (`build-pairs`, pure CPU):**
   - Sweeps `analysis.redundancy.redundant_pairs` cross-section `BGE-M3` cosine thresholds (`0.75`, `0.80`, `0.85`, `0.90`) across all `24` discovery docs.
   - Records unperturbed candidate volume/doc and `analysis.redundancy_recap.is_recap_section_pair` hit rates on BOTH raw `section_type`/heading and deterministic `normalize_heading_to_section_type` mapping (`summary`, `executive_summary`, `abstract`, `conclusion`, `conclusions`, `recommendations` vs `body`).
   - Builds a balanced deterministic benchmark manifest across all `24` docs (`DRAW_SEED = 117001`, `QUERY_SHUFFLE_SEED = 117002`):
     - **Class A (`planted_repetition`, label `1`):** up to `10` distinct non-recap body sentences per doc paired with a distinct target non-recap body section in the same doc;
     - **Class B (`intentional_recap`, label `0`):** up to `10` natural high-cosine cross-section pairs per doc where one section is a recap section;
     - **Class C (`topical_overlap`, label `0`):** up to `10` natural non-recap body-to-body high-cosine topical-overlap hard negatives per doc.
2. **Dual-Generator Cross-Model Paraphrase & Slow `RD-02` Verification (`generate` + `verify`, both RTX 3090s via `$GQ_MODEL` + card-agnostic D-089 conditional unloads, `$0.00` USD):**
   - `llm=qwen4-35b-a3b-iq4` (`qwen4_35b`) and `llm=qwen3.8-27b-hq` (`qwen38_27b`) each generate semantic-preserving paraphrases for Class A (`temperature = 0.0`, `<think>` stripping, 2-item synthetic smoke check, resumable JSONL journals, `HTTP_TIMEOUT = 600s`).
   - Strictly cross-model verification (`zero_self_judging = true`): `qwen4_35b` blindly classifies `qwen38_27b`'s valid Class A paraphrases + all Class B & C pairs; `qwen38_27b` blindly classifies `qwen4_35b`'s valid Class A paraphrases + all Class B & C pairs into `{repetition, intentional_recap, topical_overlap}` plus continuous `repetition_score` in `[0.0, 1.0]`.
3. **Fast Bidirectional `FactCG` / `DeBERTa-NLI` / `BGE-M3` Scoring & Latency Benchmark (`score-fast`, `gpu.3090:1 cpu:4`, `bfloat16`/`float16`, `local_files_only = True`, `$0.00` USD):**
   - Runs fail-closed synthetic polarity controls for both `FactCG-DeBERTa-v3-Large` (`factcg_grounded_label_idx = 1`) and `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`entail = 0`, `neutral = 1`, `contra = 2`) before scoring real data.
   - Scores `(s1, s2)` and `(s2, s1)` bidirectionally plus `BGE-M3` cosine, `MV-84` OOF role-cosine, and `section_rule`.
   - Benchmarks single-pair bidirectional pure-inference RTX 3090 latency (`median_ms`, `p95_ms`, `mean_ms`, `pct_under_100ms`, `peak_vram_mb`) after `5` warmup pairs and `50` timed pairs with `torch.cuda.synchronize()`.
4. **5-Fold Doc-Held-Out Evaluation (`evaluate`, `BOOT_SEED = 117100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs, OOF L2-logistic `lambda = 1.0`, `gtol = 1e-12`):**
   - Evaluates fast-only (`bge_cosine`, `factcg_bidir_min`, `deberta_nli_bidir_min`, `fast_rd_oof`), slow cross-model (`slow_rd02_qwen4`, `slow_rd02_qwen38`, `slow_rd02_2m`), and `two_layer_rd_oof` on `repetition_roc_auc`, `repetition_pr_auc`, `balanced_accuracy`, `recap_specificity`, `topical_overlap_specificity`, and unperturbed `rd01_ff_per_doc`.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `20` pinned upstream files (`mv84` 4, `mv92` 1, `bge_m3` 5, `factcg` 5, `deberta_nli` 5) as raw bytes ONLY via `os.path.realpath`, never parse any upstream JSON/JSONL/NPZ file, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_raw_byte_hashing_only_and_verify_freeze`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `DRAW_SEED = 117001`, `QUERY_SHUFFLE_SEED = 117002`, `BOOT_SEED = 117100` (`2,000`-draw whole-document cluster bootstrap over `24` docs).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `rd02_repetition_bar_verdict`:
     - `clears_rd02_bar_cross_model`: any cross-model slow or two-layer arm (`slow_rd02_qwen4`, `slow_rd02_qwen38`, `slow_rd02_2m`, `two_layer_rd_oof`) achieves `repetition_roc_auc >= 0.85` AND `ci_lo >= 0.80` AND `recap_specificity >= 0.80` AND `topical_overlap_specificity >= 0.80`.
     - `partial_signal_below_bar`: else if any such arm achieves `repetition_roc_auc >= 0.70` AND `ci_lo > 0.60`.
     - `rd02_weak_or_null`: otherwise.
  2. `rd02_fast_vs_slow_verdict`:
     - `fast_matches_or_beats_slow`: `fast_rd_oof` paired `delta_roc_auc.ci_lo >= -0.05` vs the best slow arm.
     - `slow_beats_fast_significantly`: otherwise.
  3. `rd01_unperturbed_volume_verdict`:
     - `actionable_volume_after_section_rule`: `0.0 <= rd01_ff_per_doc_at_085 <= 5.0` (unperturbed non-recap candidate pairs/doc at `BGE-M3 cos >= 0.85` after normalized `section_rule`).
     - `high_volume_needs_slow_filter`: otherwise.
  4. `fast_rd_latency_viability_verdict`:
     - `under_100ms_per_pair`: both `factcg.median_ms` and `deberta_nli.median_ms` are strictly finite `> 0.0` (non-bool) AND `min(factcg.median_ms, deberta_nli.median_ms) <= 100.0`.
     - `above_100ms_per_pair`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or GPU Scoring)

MV-117 Step 2 (`verify-freeze` -> `build-pairs` -> `generate` + D-089 unload -> `verify` + D-089 unload -> `score-fast` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`. Cloud spend is `$0.00` USD.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`eaf1f3de6307`) | `07d5138b34` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green | `015127d887` | `cpu:2` | 2 | 0 | `5` tests OK, `0` failed, `0` skipped (`0.632 s`) |
| Step 1 `freeze` + `verify-freeze` | `ae77dfa1ab` | `cpu:2` | 2 | 0 | `ok = true`, `20` upstream raw-byte hashes via `realpath`, `files = ["freeze.json"]`, `0` upstream reads, `0` `np.load`, `0` weight loads, `0` GPU runs, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-117 Step 1 private file (`/work/embed-write/output/moves/mv117-r313/`):**
  - `freeze.json`: `8ca6770afb8c259ad7bc576756c9434dccfa380fb09bdb695623dfb01e9f7599`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json`: `a0e444b4dabdf824ed558525d30d5cbf277e7e62e09bddced85af1acecbd88c4`
  - `experiments/d112_rd02_redundancy_vs_recap_discovery.py`: `edb0127c5428b4d1aa280e482828b1d971e80fbd2fe918dd319fab91e68cf814`
- **Upstream audited inputs (`mv84` 4, `mv92` 1, `bge_m3` 5, `factcg` 5, `deberta_nli` 5):** all `20` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only via realpath, zero JSON/NPZ/weight reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-117 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json

# 2. Build RD-01 threshold sweep & balanced Class A/B/C manifest (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-117 build-pairs" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery build-pairs \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json
```

```sh
# 3a. Generate Class A paraphrases with qwen4_35b via $GQ_MODEL + D-089 conditional unload (can run in parallel with 3b)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 45m -n "embed-write MV-117 Step 2 generate qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery generate \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv117-r313/generate_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-117 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 3b. Generate Class A paraphrases with qwen38_27b via $GQ_MODEL + D-089 conditional unload (can run in parallel with 3a)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 60m -n "embed-write MV-117 Step 2 generate qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery generate \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv117-r313/generate_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-117 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 4a. Strictly cross-model slow RD-02 verify: qwen4_35b judges qwen38_27b Class A + all Class B & C + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write MV-117 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv117-r313/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-117 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 4b. Strictly cross-model slow RD-02 verify: qwen38_27b judges qwen4_35b Class A + all Class B & C + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write MV-117 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/moves/mv117-r313/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write MV-117 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 5. Fast bidirectional FactCG + DeBERTa-NLI + BGE-M3 scoring & RTX 3090 single-pair latency benchmark ($0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write MV-117 Step 2 score-fast" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery score-fast \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json

# 6. Evaluate all fast, slow cross-model & two-layer OOF arms + emit exhaustive 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-117 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_rd02_redundancy_vs_recap_discovery evaluate \
  --out /work/embed-write/output/moves/mv117-r313 \
  --record experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json
```
