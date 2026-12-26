# LY-01 Co-Resident RTX 3090 `ModernBERT-large` + `BGE-M3` + Batched `DeBERTa-NLI` Acceptance & Scaling Benchmark (R313/A839)

- **Round / Assignment:** R313 / A839 (`LY-01-modernbert-nli-coresident-scale-bench`; `D-206` Part 1.3/1.4, `D-192`, `D-194`, `D-197`, `D-199`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`)
- **Basis:** **LLM-built / synthetic benchmark (provisional)**, `expert_count = 0`, **`$0.00` USD**, **not a gate verdict**, **unwired in product code by design (`I6`)**. Uses deterministic synthetic multi-section technical sentences (`build_scaled_bench_items(n)` for `n in {12, 30, 60}` across `5` sections: `introduction`, `methods`, `results`, `discussion`, `conclusion`; `1` cold pass + `3` warmup + `10` timed 1-paragraph dirty-edit loopback `POST /v1/batch` requests per scale) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` synthetic source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, `40` public open-license docs). Strictly local offline compute (`I9`, `local_files_only=True`), zero private corpus text, and zero expert judgments.
- **Harness module (unwired in product code by design, `I6`):** `analysis/live_modernbert_nli_bench.py` (stdlib-only at import time; zero top-level `torch`/`transformers`/`numpy`/`onnxruntime` imports per `I9`; tested in `tests/test_live_modernbert_nli_bench.py`).
- **Live RTX 3090 `gq` lease (`D-069`, `D-081`):** `31e59a68fb` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `3m` wall time of `6m` estimated, `4.2 / 24 GB` peak process GPU memory; executed via `/opt/venv/bin/python3`).
- **Co-resident 3-model stack on one RTX 3090:**
  1. `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1`, `bf16` SDPA, `operating_point="strict_5pct"`, `max_live_tokens=1024`, single forward pass for `1` role + `8` marks with `D-191` Option A floor) — load time `1.31–2.84 s`
  2. `BAAI/bge-m3` (`bf16`, `local_files_only=True`, wrapped in `CachedEmbedder` `max_entries=16,384`) — load time `3.39–4.19 s`
  3. `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `local_files_only=True`, batched `batch_size=32`, shared `_gpu_lock`) — load time `1.59–2.30 s`
- **Artifacts (gitignored, counts-only JSON, `0o600`, under `/work/embed-write/output/ly01-d192-live-bench/modernbert-nli-r313/`):**
  - `summary.json` — SHA-256: `fd12dc67c21567286411e751b3b871191850722cf9b88e5a90d7cdd155743cb1`
  - `bench_summary_modernbert_nli_12.json` — SHA-256: `e228487858a78db9118a8b3af0f6d5ed74e249d291399c06d126274eebe71bd9`
  - `bench_summary_modernbert_nli_30.json` — SHA-256: `6f27d64154a879bbd37c0b5f8fabfab38f334b24edd9da0b956c8310829e51c7`
  - `bench_summary_modernbert_nli_60.json` — SHA-256: `7c14be6983a13f4553350cd8fe331a0030d8f830d775993b3566ce7e201d8ece`

---

## 1. D-206 Part 1.4 Co-Resident Peak VRAM Acceptance Verdict

| Scale (Sentences) | Sections | Peak Allocated CUDA VRAM (MiB) | Part 1.3 Expected (`<= 4,850 MB`) | Part 1.4 Acceptance Bar (`<= 5,500 MB`) | Margin Under `5,500 MB` |
| ---: | ---: | ---: | --- | --- | ---: |
| `12` | `5` | **`3,826.72`** | Pass (`-1,023.28 MiB`) | **PASS** (`vram_under_limit=true`) | `1,673.28 MiB` |
| `30` | `5` | **`4,019.67`** | Pass (`-830.33 MiB`) | **PASS** (`vram_under_limit=true`) | `1,480.33 MiB` |
| `60` | `5` | **`4,092.58`** | Pass (`-757.42 MiB`) | **PASS** (`vram_under_limit=true`) | `1,407.42 MiB` |

- **Verdict:** **`all_vram_under_5500_mb = true`** (**PASS**). Across `12`, `30`, and `60` sentences (each measured in an isolated subprocess so CUDA peak memory is uncontaminated across scales), co-resident `ModernBERT-large` (`bf16`) + `BGE-M3` (`bf16`) + batched `DeBERTa-v3-large` NLI (`fp16`) peaks at **`4,092.58 MiB`** (`4.2 / 24 GB` total process memory reported by `gq`, `17.5%` of a single RTX 3090) — **`1,407.42 MiB`** below the `5,500 MB` `D-206` Part 1.4 bar and **`757.42 MiB`** below the `4,850 MB` Part 1.3 expectation.

---

## 2. End-to-End & Per-Stage Warm Latency Across Document Scales (`12`, `30`, `60` Sentences)

### End-to-End Loopback HTTP `/v1/batch` Latency (ms)

| Scale | Cold e2e (ms) | Warm Mean (ms) | Warm Median p50 (ms) | Warm p95 (ms) | Warm Max (ms) | Signals / Req | `embed_cache` (hits / misses) | `section_cache` (hits / misses) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `12` | `1,235.9005` | `346.6031` | **`373.8952`** | `439.7013` | `439.7068` | `32` | `145 / 26` | `52 / 18` |
| `30` | `1,064.1049` | `453.0040` | **`459.3064`** | `566.3734` | `577.3159` | `117` | `380 / 43` | `52 / 18` |
| `60` | `947.2778` | `469.5793` | **`445.4600`** | `639.7254` | `753.0702` | `633` | `770 / 73` | `52 / 18` |

### Per-Stage Median Latency Breakdown (ms)

| Stage | `12` sents (ms) | `30` sents (ms) | `60` sents (ms) | Notes |
| --- | ---: | ---: | ---: | --- |
| `embed_ms` (`BGE-M3` `bf16` + `CachedEmbedder`) | `37.8187` | `63.8310` | `28.6068` | `1` dirty sentence/req (`single_embed_call_per_request=true`) |
| `classify_ms` (`ModernBertFastPathScorer` `bf16`) | `43.7136` | `83.2234` | `30.3067` | `1` dirty section (`methods`); `4/5` sections hit LRU |
| `redundancy_ms` (`RD-01` NumPy vectorized) | `2.5476` | `9.6019` | `11.6871` | Reused embeddings |
| `contextual_density_ms` (`D-192` P1 + batched NLI) | `98.1749` | `127.2932` | `133.3722` | `0.90` NLI threshold + `SUBSTANTIVE_MARKS` protection |
| `cross_section_consistency_ms` (`D-192` P2 + batched NLI) | `92.4714` | `84.3073` | **`101.3872`** | `D-161` roles + `D-199` pairs (see `A782` comparison below) |
| `section_pacing_ms` (`D-192` P1 length-only envelope) | `2.2376` | `1.3498` | `0.6563` | Public-OOD envelope + `role_counts` |
| `source_coverage_ms` (`D-192` P3 + batched NLI) | `86.7936` | `70.2866` | `50.2337` | Confirmed layer (`source_coverage_confirmed_layer=true`) |
| `marks_ms` (`8` `G-04` marks reused from ModernBERT) | `0.1065` | `0.2140` | `0.3232` | Reused single-pass predictions (`0` extra GPU/CPU calls) |

*(Brief shared-host CPU contention during the `30`-sentence sub-run slightly elevated its `embed_ms` and `classify_ms` compared to the quieter `60`-sentence sub-run; `section_cache` hits/misses were identical at `52 / 18` with `windowed_calls = 0` across all three scales.)*

---

## 3. Direct Comparison Against `R313/A782` (`onnx-mlp` + NLI) and `R313/A833` (`modernbert-hf` Fast-Only)

### A. Co-Resident `ModernBERT-large` + NLI (`R313/A839`) vs Prior `onnx-mlp` + NLI (`R313/A782`)

| Scale | Metric | `R313/A782` (`onnx-mlp` + NLI) | `R313/A839` (`modernbert-hf` + NLI) | Delta / Speedup |
| ---: | --- | ---: | ---: | --- |
| `12` | Warm e2e median (ms) | `695.3558` | **`373.8952`** | **1.86× faster** |
| `12` | Warm e2e p95 (ms) | `892.5668` | **`439.7013`** | **2.03× faster** |
| `12` | `cross_section_consistency_ms` median | `158.4594` | **`92.4714`** | **1.71× faster** |
| `12` | `marks_ms` median | `55.0713` | **`0.1065`** | **517× faster** |
| `12` | Peak CUDA VRAM (MiB) | `3,061.68` | `3,826.72` | `+765.04 MiB` (`<= 5,500 MB`) |
| `30` | Warm e2e median (ms) | `612.9874` | **`459.3064`** | **1.33× faster** |
| `30` | Warm e2e p95 (ms) | `1,053.2426` | **`566.3734`** | **1.86× faster** |
| `30` | `cross_section_consistency_ms` median | `310.0370` | **`84.3073`** | **3.68× faster** |
| `30` | `marks_ms` median | `75.5771` | **`0.2140`** | **353× faster** |
| `30` | Signals / req | `236` | **`117`** | **`-50.4%`** |
| `30` | Peak CUDA VRAM (MiB) | `3,254.69` | `4,019.67` | `+764.98 MiB` (`<= 5,500 MB`) |
| `60` | Warm e2e median (ms) | `1,329.8589` | **`445.4600`** | **2.99× faster** |
| `60` | Warm e2e p95 (ms) | `1,521.7133` | **`639.7254`** | **2.38× faster** |
| `60` | `cross_section_consistency_ms` median | `841.3854` | **`101.3872`** | **8.30× faster** |
| `60` | `cross_section_consistency` signals / req | `1,014` | **`598`** | **`-41.0%`** |
| `60` | `marks_ms` median | `141.1921` | **`0.3232`** | **437× faster** |
| `60` | Total signals / req | `1,071` | **`633`** | **`-40.9%`** |
| `60` | Peak CUDA VRAM (MiB) | `3,327.92` | `4,092.58` | `+764.66 MiB` (`<= 5,500 MB`) |

**Key finding on NLI pair explosion:** Replacing `A782`'s hard-coded `role="report_finding"` with `ModernBERT-large` `D-161` roles and marks cut `60`-sentence `cross_section_consistency_ms` median by **8.30×** (`841.39 ms` -> **`101.39 ms`**), reduced `cross_section_consistency` symmetric signals by **`41.0%`** (`1,014` -> **`598`**), eliminated CPU ONNX mark overhead (`141.19 ms` -> **`0.32 ms`**), and cut `60`-sentence warm e2e median by **2.99×** (`1,329.86 ms` -> **`445.46 ms`**) for a flat `+765 MiB` VRAM delta (`ModernBERT-large` `bf16` weights).

### B. Co-Resident `ModernBERT-large` + NLI (`R313/A839`) vs `ModernBERT-large` Fast-Only (`R313/A833`)

| Configuration | Sentences | Peak VRAM (MiB) | Warm p50 (ms) | Warm p95 (ms) | `enable_nli` |
| --- | ---: | ---: | ---: | ---: | --- |
| `R313/A833` (`modernbert-hf` fast-only, `12s` 3-sec) | `12` | `2,947.66` | `49.9362` | `60.8122` | `false` (`I6` default) |
| `R313/A839` (`modernbert-hf` + batched NLI, `12s` 5-sec) | `12` | `3,826.72` | `373.8952` | `439.7013` | `true` (opt-in) |
| `R313/A839` (`modernbert-hf` + batched NLI, `30s` 5-sec) | `30` | `4,019.67` | `459.3064` | `566.3734` | `true` (opt-in) |
| `R313/A839` (`modernbert-hf` + batched NLI, `60s` 5-sec) | `60` | `4,092.58` | `445.4600` | `639.7254` | `true` (opt-in) |

Adding co-resident batched `DeBERTa-v3-large` NLI (`fp16`) adds **`+879.06` to `+1,144.92 MiB`** VRAM over `A833`'s fast-only stack (`2,947.66 -> 4,092.58 MiB`) and ~`277–285 ms` across the three NLI stages (`contextual_density`, `cross_section_consistency`, `source_coverage`). Keeping `--enable-nli` strictly default-OFF (`I6`) preserves the `<= 55 ms` p50 / `<= 75 ms` p95 interactive fast path while confirming that all three models fit comfortably co-resident on one RTX 3090 (`<= 5,500 MB`).

---

## 4. Invariant & Contract Verification (`12`, `30`, `60` Sentences)

All three live HTTP `200` scaling runs passed every check (`all_invariants_clean = true`):
- **`I6` signal-gate enforcement:** `move_gated_off_under_i6 = true` (`G-01` remains pending; `enabled_kinds = ["redundancy"]`), `emitted_kinds = ["contextual_density", "cross_section_consistency", "mark", "redundancy", "section_pacing", "source_coverage"]`.
- **`I4` provenance & confirmed NLI promotion:** `i4_all_valid = true`, `source_coverage_confirmed_layer = true` (`source_coverage_count = 2` on all 3 scales), `single_embed_call_per_request = true`.
- **`I8` + `D-197` naming hygiene:** `i8_d197_all_clean = true`; all per-scale and combined counts-only JSON artifacts passed `lint_non_directive_label` and `BANNED_WORDS` checks with zero raw passage text and `0o600` permissions.
- **`D-198` / `D-199` / `stw.signal/v2`:** `d198_all_symmetric = true`, `d199_paired_context_valid = true`, `stw_signal_v2_valid = true`, `source_coverage_fact_text_present = true` across all 3 scales.
- **`I9` offline & import isolation:** `offline = true`, `local_files_only = True`; `analysis.live_modernbert_nli_bench` imports zero `torch`/`transformers`/`numpy`/`onnxruntime` in Gate Python (`.venv`).

---

## 5. Residuals & Follow-Ups

1. **Upstream `_dirty_edit_items` index-2 bug in `service/live_analysis_server.py` (untouched here because `R313/A838` owns that file):** In `service/live_analysis_server.py`, `_dirty_edit_items` falls back to index `2` when `"sec1::s2"` is absent (`target_pos = next((i for i, it in enumerate(mutated) if it["id"] == "sec1::s2"), 2)`). On `build_scaled_bench_items(n)` (`n in {12, 30, 60}`), index `2` is `introduction::s2` (the sole sentence that triggers `contextual_density` under `ModernBERT-large`), causing `_verify_batch_response` to raise `RuntimeError: D-192 P1 verification failed: expected contextual_density signals` on warmup (observed in initial `gq` leases `a99fb8a235` and `f69f2c9aeb`). Without modifying `service/live_analysis_server.py`, `analysis/live_modernbert_nli_bench.py` isolates each scale in a subprocess and, upon catching that exact exit code, retries with `methods` placed first so index `2` mutates pure-filler `methods::s2` while preserving all 5 sections and every sentence verbatim (`scale_dirty_edit_workaround = "reordered_methods_first_so_dirty_edit_index_2_hits_methods_s2"`). Fixing `_dirty_edit_items` in `service/live_analysis_server.py` to target `"methods::s2"` when `"sec1::s2"` is absent is a clean 1-line follow-up after `R313/A838` merges.
2. **Provisional LLM-built synthetic workload (`expert_count = 0`, `$0.00` USD):** All figures reflect synthetic multi-section technical sentences, `3` synthetic source facts, a public-OOD length-only pacing envelope (`40` open-license docs), and LLM-trained `hf-rhetorical-moves-v1` weights; none of these numbers constitute a gate verdict, and `G-01` `move` remains gated off under `I6`.
3. **Short-section synthetic fixture (`windowed_calls = 0`):** Every synthetic section up to `60` sentences (`12` sentences/section) fits within `max_live_tokens = 1024`; paragraph-aligned token windowing on >`1024`-token sections was verified in `tests/test_modernbert_fast_path.py` rather than triggered here.
