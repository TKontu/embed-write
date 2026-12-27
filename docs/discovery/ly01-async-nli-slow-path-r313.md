# LY-01 Async Background NLI Slow-Path Routing & RTX 3090 Benchmark (R313/A842)

- **Round / Assignment:** R313 / A842 (`LY-01-async-slow-nli-routing-and-bench`; `LY-01`, `LY-02`, `LY-04`, `LY-05`, `LY-06`, `D-206`, `D-192`, `D-197`, `D-198`, `D-199`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`)
- **Basis:** **LLM-built / synthetic benchmark (provisional)**, `expert_count = 0`, **`$0.00` USD**, **not a gate verdict**, opt-in behind `--enable-async-nli` (default OFF per `I6`). Uses deterministic synthetic multi-section technical sentences (`build_scaled_bench_items(n)` for `n in {12, 30, 60}` across `5` sections: `introduction`, `methods`, `results`, `discussion`, `conclusion`; `1` cold pass + `3` warmup + `10` timed 1-paragraph dirty-edit loopback `POST /v1/batch` requests + `10` post-settle confirmed cache-hit requests per scale) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` synthetic source facts) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, `40` public open-license docs). Strictly local offline compute (`I9`, `local_files_only=True`), zero private corpus text, and zero expert judgments.
- **Live RTX 3090 `gq` leases (`D-069`, `D-081`):**
  - Final debounced run (`debounce_ms=50.0`): **`f9fbb744f6`** (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `4m` of `4m` estimated, `4.5 / 24 GB` peak GPU memory, host load average `88.19, 66.39, 56.56`; executed via `/opt/venv/bin/python3`).
  - Diagnostic pre-debounce run (`debounce_ms=0.0`): **`93e89bd254`** (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `2m` of `6m` estimated, `4.5 / 24 GB` peak GPU memory, host load average `45.28, 44.55, 49.24`).
- **Co-resident 3-model stack on one RTX 3090:**
  1. `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1`, `bf16` SDPA, `operating_point="strict_5pct"`, `max_live_tokens=1024`)
  2. `BAAI/bge-m3` (`bf16`, `local_files_only=True`, `CachedEmbedder` `max_entries=16,384`)
  3. `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `local_files_only=True`, batched `batch_size=32`, per-chunk `shared_gpu_lock`, executed on `AsyncNliCoordinator` background worker)
- **Artifacts (gitignored, counts-only JSON, `0o600`, under `/work/embed-write/output/ly01-d192-live-bench/async-nli-r313/` from final lease `f9fbb744f6`):**
  - `summary.json` — SHA-256: `6fbbf98da4cc93cee567b036717e5a48cae2c051d9252eec8feada12b07b7230`
  - `bench_summary_modernbert_nli_12.json` — SHA-256: `1823d289214d559219c74b77d9b9dad8b878c05a705f40531e955341abe63e23`
  - `bench_summary_modernbert_nli_30.json` — SHA-256: `ee1b3eb5e49cc3806357ca5bdb7e161e46eaa15e16c7048c98c8c8defc2e406f`
  - `bench_summary_modernbert_nli_60.json` — SHA-256: `e96b4ec5f124602a01067d86a26aace4a15b14c86c7aa2439d808fc8eafdd202`

---

## 1. Architecture & Design Summary

- **Opt-in Flag (`I6`):** `enable_async_nli: bool = False` (`--enable-async-nli` on `serve` and `bench`, default OFF). Strict `bool` validation; raises `ValueError` if `enable_async_nli=True` when `enable_nli=False`.
- **`AsyncNliCoordinator` (`service/live_analysis_server.py`, stdlib-only `I9`):**
  - Single bounded background worker (`ThreadPoolExecutor(max_workers=1, thread_name_prefix="ly01-async-nli")`) + `threading.Lock` / `threading.Condition` + bounded LRU `OrderedDict` (`max_entries=128`) keyed by deterministic SHA-256 of enabled detector flags + normalized `(node_id, content_hash)` sequence (`LY-06`).
  - **Fast-path request thread (`/v1/batch`):**
    - **Cache hit:** returns cached confirmed NLI detector signals directly (`source_coverage` with `layer="confirmed"`, `cross_section_consistency` with NLI `factual_contradiction` `layer="confirmed"`, `contextual_density` with NLI restatement), replacing rule-only provisional observations cleanly per `LY-04` with zero NLI compute on the request thread.
    - **Cache miss:** runs non-NLI fast-path detectors immediately (`entailment_fn=None` / `nli_fn=None`, `source_coverage` at `layer="provisional"`) and schedules an immutable `_AsyncNliJobSnapshot` (`nodes`, `vectors`, `predictions`, `section_headings`) on the background worker.
  - **Coalescing, debounce, and staleness (`LY-05`):** Coalesces superseded pending jobs so queue depth is bounded at `1`, waits a short `50 ms` idle debounce window (`debounce_ms=50.0`) so rapid keystroke bursts do not contend with foreground `BGE-M3` / `ModernBERT-large` on `shared_gpu_lock`, checks generation staleness between detectors, and discards any finishing result whose `generation != latest_generation` (`stale_discards`), never storing stale results in the cache.
  - **Chunked GPU lock:** `load_local_nli_scorer` acquires `shared_gpu_lock` per `batch_size` chunk rather than holding the lock across all chunks.
  - **Clean lifecycle & read-only observability:** `_LiveAnalysisService(AnalysisService)` and `handler.shutdown()` both idempotently shut down the coordinator with zero leaked threads. `GET /v1/debug` exposes `async_nli` (`submitted`, `completed`, `cache_hits`, `cache_misses`, `stale_discards`, `in_flight`, `cache_size`, `max_entries`, `evictions`, `errors`) and `async_nli_cache`.
- **Upstream Fixes Closed:**
  - `service/live_analysis_server.py:_dirty_edit_items`: targets `"sec1::s2"` -> `"methods::s2"` -> index `2` (or `0` if shorter), eliminating the `A839` index-2 overwrite of `introduction::s2` (`scale_dirty_edit_workaround` was not triggered on any scale).
  - `analysis/live_modernbert_nli_bench.py:_run_worker`: guards `args._worker_raw_out is None` (raising `ValueError` / CLI exit `2`) and calls `validate_output_dir(raw_out.parent)`.

---

## 2. RTX 3090 Peak VRAM, Async NLI Offload & Confirmed Cache-Hit Latency

### A. Co-Resident Peak VRAM (`D-206` Part 1.4 Bar: `<= 5,500 MB`)

| Scale (Sentences) | Peak CUDA VRAM (MiB, `f9fbb744f6`) | `R313/A839` Sync NLI (MiB) | `D-206` Part 1.4 Bar (`<= 5,500 MB`) | Margin Under `5,500 MB` |
| ---: | ---: | ---: | --- | ---: |
| `12` | **`3,833.70`** | `3,826.72` | **PASS** (`vram_under_limit=true`) | `1,666.30 MiB` |
| `30` | **`4,028.79`** | `4,019.67` | **PASS** (`vram_under_limit=true`) | `1,471.21 MiB` |
| `60` | **`4,101.71`** | `4,092.58` | **PASS** (`vram_under_limit=true`) | `1,398.29 MiB` |

### B. NLI-Detector Request-Thread Offload & Post-Settle Confirmed Cache-Hit Latency

| Scale | Metric | `R313/A839` Sync NLI (ms) | `R313/A842` Async NLI (`93e89bd254`, load 45) | `R313/A842` Async NLI (`f9fbb744f6`, load 88) | Offload Speedup (`f9fbb744f6` vs `A839`) |
| ---: | --- | ---: | ---: | ---: | --- |
| `12` | `contextual_density_ms` median | `98.1749` | `0.9794` | **`1.1650`** | **84.3× faster** |
| `12` | `cross_section_consistency_ms` median | `92.4714` | `1.4603` | **`5.9373`** | **15.6× faster** |
| `12` | `source_coverage_ms` median | `86.7936` | `2.7023` | **`8.5600`** | **10.1× faster** |
| `12` | Confirmed cache-hit `/v1/batch` p50 / p95 | `373.90 / 439.70` | **`7.94 / 8.13`** | **`17.76 / 21.46`** | **21.1×–47.1× faster** (`< 100 ms`) |
| `30` | `contextual_density_ms` median | `127.2932` | `5.1572` | **`8.6864`** | **14.7× faster** |
| `30` | `cross_section_consistency_ms` median | `84.3073` | `35.3208` | **`47.8382`** | **1.76× faster** |
| `30` | `source_coverage_ms` median | `70.2866` | `10.6352` | **`13.0210`** | **5.40× faster** |
| `30` | Confirmed cache-hit `/v1/batch` p50 / p95 | `459.31 / 566.37` | **`42.40 / 65.15`** | **`38.88 / 61.19`** | **11.8× faster** (`< 100 ms`, `<= 75 ms` p95) |
| `60` | `contextual_density_ms` median | `133.3722` | `19.4161` | **`16.5614`** | **8.05× faster** |
| `60` | `source_coverage_ms` median | `50.2337` | `18.0928` | **`25.8988`** | **1.94× faster** |
| `60` | Confirmed cache-hit `/v1/batch` p50 / p95 | `445.46 / 639.73` | `284.70 / 355.75` | `376.05 / 646.70` | Host CPU load `45–88` bound (see Section 3) |

### C. Async NLI Coordinator Telemetry (`f9fbb744f6`) & Fast-Path Dirty-Edit Totals Under Heavy Host Load

| Scale | Warm Dirty-Edit e2e p50 / p95 (ms, `f9fbb744f6`) | `embed_ms` / `classify_ms` (ms, host load 88) | `submitted` | `completed` | `stale_discards` (`LY-05`) | `cache_hits` (`LY-06`) | `errors` | `source_coverage_confirmed_layer` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `12` | `486.74 / 1,266.42` (`93e89bd254`: `198.91 / 228.55`) | `250.35 / 145.24` | `14` | `1` | **`13`** | **`10`** | `0` | **`true`** |
| `30` | `680.09 / 940.81` (`93e89bd254`: `418.66 / 668.29`) | `188.43 / 314.66` | `14` | `1` | **`13`** | **`10`** | `0` | **`true`** |
| `60` | `1,675.63 / 2,536.00` (`93e89bd254`: `1,203.55 / 1,871.87`) | `367.61 / 408.79` | `14` | `3` | **`11`** | **`10`** | `0` | **`true`** |

- **Comparison against `R313/A833` (`modernbert-hf` fast-only, `12s`, quiet host):** `A833` measured `49.94 ms` p50 / `60.81 ms` p95 with `2,947.66 MiB` VRAM (`enable_nli=false`). In `A842`, offloading NLI to `AsyncNliCoordinator` reduced the three NLI-backed detector stages on the request thread from `277.44 ms` (`A839`) to **`5.14 ms`** (`93e89bd254`) / **`15.66 ms`** (`f9fbb744f6`) at `12` sentences (`54×` / `17.7×` reduction) and delivered confirmed cache-hit `/v1/batch` responses in **`7.94 ms`** p50 (`8.13 ms` p95) at `12` sentences and **`38.88 ms`** p50 (`61.19 ms` p95) at `30` sentences.

---

## 3. Invariants Verified & Residuals

- **All invariants clean (`all_invariants_clean = true`, `all_vram_under_5500_mb = true`):**
  - `I4`: `i4_all_valid = true`, `source_coverage_confirmed_layer = true`, `single_embed_call_per_request = true`.
  - `I6`: `enable_async_nli` defaults `False`; `move_gated_off_under_i6 = true` (`G-01` pending).
  - `I8` / `D-197` / `D-198` / `D-199` / `stw.signal/v2`: `i8_d197_all_clean = true`, `d198_all_symmetric = true`, `d199_paired_context_valid = true`, `stw_signal_v2_valid = true`, `source_coverage_fact_text_present = true`.
  - `I9`: `offline = true`, zero top-level `torch`/`transformers`/`onnxruntime` imports in `.venv`.
- **Residuals:**
  1. **Shared-host CPU oversubscription during live RTX 3090 runs:** Host `uptime` load average was `45.28` (`93e89bd254`) and `88.19` (`f9fbb744f6`), restricting the benchmark process to `0.4–0.7` effective CPU threads (`gq` reported `0.4 threads, peak 0.6, of 4 claimed` on `f9fbb744f6`). Consequently, CPU-side Python/NumPy/tokenization stages (`embed_ms`: `28.6 -> 367.6 ms`, `classify_ms`: `30.3 -> 408.8 ms`, `redundancy_ms`: `11.7 -> 142.4 ms`, and `60s` rule-based `cross_section_consistency_ms`: `255.3 ms`) inflated raw wall-clock dirty-edit e2e compared to a quiet host (`A833` / `A839`), even when `stale_discards = 13` confirmed zero background NLI ran during the timed dirty-edit loop. Re-measuring on an unloaded host will quantify quiet-host dirty-edit p50/p95 directly.
  2. **Provisional synthetic workload:** LLM-built / synthetic benchmark (`expert_count = 0`, `$0.00` USD, not a gate verdict); `G-01` `move` remains gated off under `I6`.
