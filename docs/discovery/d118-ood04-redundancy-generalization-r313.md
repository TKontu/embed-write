# OOD-04 · D-118 Cross-Domain Public OOD Zero-Shot Generalization of Audited `MV-117` (`RD-01`/`RD-02` Redundancy vs Intentional Recap): Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-116, D-118, I9):** This is a strictly **LLM-built / provisional** cross-domain public OOD generalization freeze evaluating audited `MV-117` (`RD-01`/`RD-02` cross-section redundancy vs intentional recap) across `40` open-license / public-domain `OOD-01` documents (`30` `stem_arxiv` + `10` `gutenberg_prose`, `433` sections) using 100% offline local models per Invariant I9. It is **NOT** a `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, reads **zero private corpus files** (locked private `test_half` and `output/moves/` completely untouched), and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero parsing of `output/public-ood-eval/manifest.json` or `sections.jsonl`** (raw-byte SHA-256 hashing of all `18` pinned upstream files ONLY, with HF snapshot symlinks resolved via `os.path.realpath`), **zero `numpy.load` calls**, **zero model weight loads**, **zero GPU runs**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** `OOD-04` Step 1 of `docs/todo-01-experiments.md`, lane `R313/A559` (2026-12-17).
- **Module & tests:** `experiments/d118_ood04_redundancy_generalization.py` (`verify_inputs`, `freeze`, `verify_freeze`, `_assert_public_ood_inputs`, `build_pairs`, `generate`, `verify`, `score_fast`, `evaluate`, `evaluate_verdicts`, `build_d089_unload_command`, CLI; caller: CLI, unwired in product code by design until `G-04` passes), `tests/test_d118_ood04_redundancy_generalization.py` (`6` tests, `0` failed, `0` skipped; TDD red `7e1dbb94a0fb7899d623fd27e78821c1cfbaba72` under `gq` lease `559e628a9b` / green `6b5d9a68b2dcdd262240f43a2e9893c0d9d6fbb5` under `gq` lease `7979f442ad`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `output/moves/*`, `output/public-ood-eval/*`, `docs/todo*.md`, and `docs/decisions.md` unmodified.
- **Preregistration record:** `experiments/preregistration/d118_ood04_redundancy_generalization.json` (I9 public-only provenance spec, `BGE-M3` offline embedding + `RD-01` sweep stratified by `stem_arxiv` vs `gutenberg_prose`, balanced Class A/B/C manifest spec capped at `6/6/6` per doc across `40` docs with 5-fold doc-level stratified folds, dual-generator strictly cross-model LLM spec with `zero_self_judging = true`, zero-shot `FactCG-DeBERTa-v3-Large` (`grounded_label_idx = 1`) + `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`entail = 0`, `neutral = 1`, `contra = 2`) bidirectional scoring without MV-84 role features, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands with card-agnostic `gq` claims and D-089 conditional unloads, and raw-byte SHA-256 digests for all `18` pinned upstream files; zero private corpus text).
- **Private freeze folder:** `/work/embed-write/output/public-ood-rd04/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_runs = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `949c1bd43b` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-116, D-118, I9)

`OOD-04` tests whether audited `MV-117`'s fast bidirectional NLI (`DeBERTa-v3-large-mnli-fever-anli-ling-wanli` + `FactCG-DeBERTa-v3-Large` + `BGE-M3` + `section_rule`) and strictly cross-model slow verifier (`qwen4-35b-a3b-iq4` + `qwen3.8-27b-hq`, `zero_self_judging = true`) generalize zero-shot from the `24` private discovery documents to `40` unseen open-license / public-domain `OOD-01` documents (`30` `stem_arxiv` + `10` `gutenberg_prose`, `433` sections, `$0.00` USD local RTX 3090s, 100% offline local models per I9):

1. **Offline `BGE-M3` Embedding, Unperturbed `RD-01` Sweep & Balanced Pair Mining (`build-pairs`, `gpu.3090:1 cpu:4`):**
   - Enforces fail-closed I9 public-only provenance (`_assert_public_ood_inputs`): canonical path containment under `/work/embed-write/output/public-ood-eval/`, zero overlap with private roots, exactly `40` docs with allowed open licenses (`CC BY 4.0`, `CC BY-SA 4.0`, `Public Domain`, `Public Domain (Project Gutenberg)`), and exact `manifest["sections_sha256"]` match.
   - Embeds every sentence locally with `BAAI/bge-m3` (`local_files_only = True`, L2-normalized `float32`, saved to `ood_bge_vectors.npz` with embedded `sent_ids`/`doc_ids` metadata).
   - Sweeps `analysis.redundancy.redundant_pairs` cross-section thresholds (`0.75`, `0.80`, `0.85`, `0.90`, `Level.SENTENCE`, adjacent excluded) overall AND stratified by `stem_arxiv` vs `gutenberg_prose`, recording unperturbed volume/doc and `is_recap_section_pair` hit rates (`rd01_sweep.json`).
   - Assigns `5` deterministic doc-level folds stratified by `(super_domain, domain)` (`PAIR_SEED = 404001`, zero doc leakage) and builds `pairs_manifest.json` (`QUERY_SHUFFLE_SEED = 404002`):
     - **Class A (`planted_repetition`, label `1`):** up to `6` distinct non-recap body sentences/doc paired with a distinct target non-recap body section in the same doc (up to `240` items across `40` docs);
     - **Class B (`intentional_recap`, label `0`):** up to `6` natural high-cosine cross-section pairs/doc where one section normalizes to a recap section (`abstract`, `conclusion`, `conclusions`, `executive_summary`, `recommendations`, `summary`);
     - **Class C (`topical_overlap`, label `0`):** up to `6` natural non-recap body-to-body high-cosine topical-overlap hard negatives/doc.
2. **Dual-Generator Cross-Model Paraphrase & Slow `RD-02` Verification (`generate` + `verify`, dual RTX 3090s via `$GQ_MODEL` + card-agnostic D-089 conditional unloads, `$0.00` USD):**
   - `qwen4_35b` (`llm=qwen4-35b-a3b-iq4`) and `qwen38_27b` (`llm=qwen3.8-27b-hq`) each generate semantic-preserving Class A paraphrases, then each blindly judges ONLY the other generator's Class A pairs + all Class B & C pairs (`zero_self_judging = true`, `temperature = 0.0`, `<think>` stripping, 2-item synthetic smoke checks, resumable JSONL journals).
3. **Zero-Shot Fast Bidirectional NLI / `FactCG` / `BGE-M3` Scoring (`score-fast`, `gpu.3090:1 cpu:4`, `bfloat16`/`float16`, `local_files_only = True`, `$0.00` USD):**
   - Runs fail-closed synthetic polarity controls for `FactCG-DeBERTa-v3-Large` (`grounded_label_idx = 1`) and `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`entail = 0`, `neutral = 1`, `contra = 2`).
   - Scores `(s1, s2)` and `(s2, s1)` bidirectionally plus `BGE-M3` cosine and `section_rule` (zero MV-84 role features), embeds `pair_ids`/`doc_ids` metadata in `fast_scores.npz` (cross-checked in `evaluate`), and records RTX 3090 single-pair pure-inference latency (`median_ms`, `p95_ms`, `peak_vram_mb`).
4. **Whole-Doc Cluster Bootstrap Evaluation (`evaluate`, pure CPU, `BOOT_SEED = 404100`, `2,000` draws over `40` docs, 5-fold doc-held-out OOF L2-logistic `lambda = 1.0`, `gtol = 1e-12`, standardized strictly inside training folds `fold != k`):**
   - Evaluates standalone fast arms (`bge_cosine`, `factcg_bidir_min`, `deberta_nli_bidir_min`), `fast_rd_ood_oof`, slow cross-model arms (`slow_rd02_qwen4`, `slow_rd02_qwen38`, `slow_rd02_2m`), and `two_layer_rd_ood_oof`, overall AND stratified by `stem_arxiv` (`30` docs) vs `gutenberg_prose` (`10` docs).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `18` pinned upstream files (`ood01` 2, `bge_m3` 6, `factcg` 5, `deberta_nli` 5) as raw bytes ONLY via `os.path.realpath`, never parse `manifest.json` or `sections.jsonl`, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_raw_byte_hashing_only_and_verify_freeze`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `PAIR_SEED = 404001`, `QUERY_SHUFFLE_SEED = 404002`, `BOOT_SEED = 404100` (`2,000`-draw whole-document cluster bootstrap over `40` docs).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `ood_rd02_generalization_verdict`:
     - `strong_ood_rd02_generalization`: any of `{deberta_nli_bidir_min, fast_rd_ood_oof, slow_rd02_2m, two_layer_rd_ood_oof}` clears `repetition_roc_auc >= 0.85` AND `ci_lo >= 0.80` AND `recap_specificity >= 0.80` AND `topical_overlap_specificity >= 0.80` across all `40` docs.
     - `partial_ood_rd02_signal`: else if any of those arms clears `repetition_roc_auc >= 0.70` AND `ci_lo > 0.60`.
     - `ood_rd02_fails_to_generalize`: otherwise.
  2. `ood_fast_vs_slow_verdict`:
     - `fast_matches_or_beats_slow_ood`: best fast arm in `{deberta_nli_bidir_min, fast_rd_ood_oof}` clears paired `delta_roc_auc.ci_lo >= -0.05` vs best cross-model slow arm (`slow_rd02_qwen4`, `slow_rd02_qwen38`, `slow_rd02_2m`).
     - `slow_beats_fast_ood`: otherwise.
  3. `ood_stem_vs_prose_gap_verdict`:
     - `holds_across_stem_and_prose`: on primary best arm, both `stem_arxiv` and `gutenberg_prose` `repetition_roc_auc >= 0.80` AND `abs(stem_auc - prose_auc) <= 0.10`.
     - `stem_prose_gap_detected`: otherwise.
  4. `ood_rd01_volume_verdict`:
     - `actionable_ood_volume`: `0.0 <= rd01_ff_per_doc_at_085 <= 5.0` (unperturbed non-recap pairs/doc overall at `BGE-M3 cos >= 0.85`).
     - `high_ood_volume_needs_slow_filter`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or GPU Scoring)

`OOD-04` Step 2 (`verify-freeze` -> `build-pairs` -> `generate` + D-089 unload -> `verify` + D-089 unload -> `score-fast` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`. Cloud spend is `$0.00` USD.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`7e1dbb94a0fb`) | `559e628a9b` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`6b5d9a68b2dc`) | `7979f442ad` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`4.254 s`) |
| Step 1 `freeze` + `verify-freeze` | `949c1bd43b` | `cpu:2` | 2 | 0 | `ok = true`, `18` upstream raw-byte hashes via `realpath`, `files = ["freeze.json"]`, `0` upstream reads, `0` `np.load`, `0` weight loads, `0` GPU runs, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **OOD-04 Step 1 private file (`/work/embed-write/output/public-ood-rd04/`):**
  - `freeze.json`: `a5dec943a3ab0796846af8575d5632a6a32bb1b42736de7a449c6b7dad2b3c08`
- **Tracked preregistration & primary code:**
  - `experiments/preregistration/d118_ood04_redundancy_generalization.json`: `d5ebb3807d88ab4730340a8e9b85a52f221e2bde47edbc9c956d45e0f2ff783b`
  - `experiments/d118_ood04_redundancy_generalization.py`: `1b63f693475084cb24984a03f3b8c8a34d257f02942117b573f3288c8e91c293`
- **Upstream pinned files (`18` total: `ood01` 2, `bge_m3` 6, `factcg` 5, `deberta_nli` 5 — verbatim match to `freeze.json` & preregistration JSON):**
  - `ood01/manifest.json`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`
  - `ood01/sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
  - `bge_m3/config.json`: `26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa`
  - `bge_m3/tokenizer.json`: `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08`
  - `bge_m3/tokenizer_config.json`: `a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4`
  - `bge_m3/special_tokens_map.json`: `8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835`
  - `bge_m3/sentencepiece.bpe.model`: `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865`
  - `bge_m3/pytorch_model.bin`: `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`
  - `factcg/config.json`: `6cd7a7f11c44516a4a8e4378514ee0c18e4bf5fa252857fd56254db2e4279184`
  - `factcg/tokenizer_config.json`: `557b3d33d3f41b81ad769244e506549e98a1857d41dd58160aacd4d98d710b5a`
  - `factcg/tokenizer.json`: `05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202`
  - `factcg/spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`
  - `factcg/model.safetensors`: `379a343d1ca25c9dfe24ae149f76cc958ea4f09c00dae88bd49bbbf58c749d5e`
  - `deberta_nli/config.json`: `7f9d420b616691c5b575bab8839719aefbddc656d8e1316519414b097ce43e3d`
  - `deberta_nli/tokenizer_config.json`: `556a192d83e3edb45a09a6207095dd9295c3b2279062e5cc430feac4cb7a0817`
  - `deberta_nli/tokenizer.json`: `7aa118770f066a74530d161c7d0b994d0629cc0ff3a0df213f184192773f960a`
  - `deberta_nli/spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`
  - `deberta_nli/model.safetensors`: `c03cd208bf920b4fbbb182a0535859a566e8acc3477d2b536bf87b769978524b`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only via realpath, zero JSON/NPZ/weight reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-04 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood04_redundancy_generalization verify-freeze \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json

# 2. Offline BGE-M3 embedding, stratified RD-01 sweep & balanced Class A/B/C manifest (RTX 3090 + CPU)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 15m -n "embed-write OOD-04 Step 2 build-pairs" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d118_ood04_redundancy_generalization build-pairs \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json
```

```sh
# 3a. Generate Class A paraphrases with qwen4_35b via $GQ_MODEL + D-089 conditional unload (parallel with 3b)
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 45m -n "embed-write OOD-04 Step 2 generate qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood04_redundancy_generalization generate \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/public-ood-rd04/generate_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write OOD-04 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 3b. Generate Class A paraphrases with qwen38_27b via $GQ_MODEL + D-089 conditional unload (parallel with 3a)
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 60m -n "embed-write OOD-04 Step 2 generate qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood04_redundancy_generalization generate \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/public-ood-rd04/generate_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write OOD-04 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 4a. Strictly cross-model slow RD-02 verify: qwen4_35b judges qwen38_27b Class A + all Class B & C + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen4-35b-a3b-iq4 -e 90m -n "embed-write OOD-04 Step 2 verify qwen4_35b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood04_redundancy_generalization verify \
  --model-arm qwen4_35b \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/public-ood-rd04/verify_summary_qwen4_35b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen4-35b-a3b-iq4')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write OOD-04 qwen4_35b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen4-35b-a3b-iq4(->c[02]\.qwen4-35b-a3b-iq4)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 4b. Strictly cross-model slow RD-02 verify: qwen38_27b judges qwen4_35b Class A + all Class B & C + D-089 unload
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 120m -n "embed-write OOD-04 Step 2 verify qwen38_27b" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood04_redundancy_generalization verify \
  --model-arm qwen38_27b \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json

MODEL_ID=$(/work/embed-write/.venv/bin/python -c "import json, pathlib; p = pathlib.Path('/work/embed-write/output/public-ood-rd04/verify_summary_qwen38_27b.json'); print((json.loads(p.read_text()) if p.is_file() else {}).get('model') or 'qwen3.8-27b-hq')") && [ -n "$MODEL_ID" ] && /work/gpuqueue/bin/gq run -c llm="$MODEL_ID" -e 1m -n "embed-write OOD-04 qwen38_27b unload" -- bash -c 'base="${1#c[02].}"; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\.)?qwen3\.8-27b-hq(->c[02]\.qwen3\.8-27b-hq)?( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; . /work/gpuqueue/.env; running_json=$(printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && cids=$(/work/embed-write/.venv/bin/python -c "import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); items = data.get(\"running\", data) if isinstance(data, dict) else data; pat = re.compile(r\"^(c[02]\.)?\" + re.escape(base) + r\"\Z\"); ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) for m in (it.get(\"model\") or it.get(\"id\"),) if isinstance(m, str) and pat.match(m)]; print(\"\n\".join(dict.fromkeys(ids)))" "$base" "$running_json") || { case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; [ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; for cid in $cids; do printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; done' _ "$MODEL_ID"
```

```sh
# 5. Zero-shot fast bidirectional FactCG + DeBERTa-NLI + BGE-M3 scoring & latency benchmark (RTX 3090)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write OOD-04 Step 2 score-fast" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d118_ood04_redundancy_generalization score-fast \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json

# 6. 5-fold doc-held-out OOD evaluation overall & stratified by stem_arxiv vs gutenberg_prose (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write OOD-04 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood04_redundancy_generalization evaluate \
  --out /work/embed-write/output/public-ood-rd04 \
  --record experiments/preregistration/d118_ood04_redundancy_generalization.json
```
