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

---

## 4. R313/A845 Hardening, Synthetic Re-Benchmark & Real Public-OOD Live RTX 3090 Verification

- **Round / Assignment:** R313 / A845 (`LY-01-async-nli-public-ood-bench-and-hardening`; `LY-01`, `LY-02`, `LY-05`, `LY-06`, `D-206`, `D-192`, `D-197`, `D-198`, `D-199`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`)
- **Basis:** **LLM-built / public-OOD & synthetic benchmark (provisional)**, `expert_count = 0`, **`$0.00` USD**, strictly offline (`I9`, `local_files_only=True`), **not a gate verdict**. Zero private corpus text, zero `test_half`, zero copied OOD prose in tracked files or JSON outputs (`0o600` counts-only JSON).
- **Hardening (`PR #1934` review nit #1 closed):**
  - `_compute_async_nli_doc_key` (`service/live_analysis_server.py`) now hashes each item's normalized `section_id` and `section_heading` alongside `(node_id, content_hash)` and enabled detector flags, so section-only renames or node moves invalidate the `LY-06` cache cleanly.
  - `AsyncNliCoordinator.lookup_or_submit` and `wrapped_handler` return `copy.deepcopy(sig_dict)` on cache hits so downstream mutators cannot corrupt cached nested `stw.signal/v2` dicts (`value`, `provenance`, `pair`).
- **Public-OOD Multi-Section Benchmark Mode (`analysis/live_modernbert_nli_bench.py`):**
  - Added `validate_public_ood_path` (refuses private corpus / `test_half`), two-pass streaming `load_public_ood_documents` (bounded memory, deterministic sorting by `doc_id`, `>= 2` sections and `>= 6` sentences, capped at `max_sentences_per_doc`, doc-scoped `node_id`s preventing cross-document `LayerReconciler` collisions), and `--ood-sections-jsonl` / `--ood-max-docs` / `--ood-max-sentences` CLI flags.

### A. Synthetic `{12, 30, 60}` Async-NLI Re-Benchmark (`gq` lease `3e180ec83a`)

- **`gq` lease (`D-069`, `D-081`):** **`3e180ec83a`** (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `3m` of `5m` estimated, `4.5 / 24 GB` peak GPU memory, `0.4` avg / `0.7` peak threads of `4` claimed; host `os.getloadavg()`: **`60.18, 63.13, 51.53`**; executed via `/opt/venv/bin/python3`).
- **Artifacts (`/work/embed-write/output/ly01-d192-live-bench/async-nli-quiet-r313/`, gitignored, `0o600` counts-only JSON):**
  - `summary.json` — SHA-256: `eed8370bb9c7b2d713769f7449de912ba2e49e0fb9bf00839cb4dc16311a676a`
  - `bench_summary_modernbert_nli_12.json` — SHA-256: `e08e1a46040deb306a9c9edc972878838bb2dc449549e487b82dcc4204e03260`
  - `bench_summary_modernbert_nli_30.json` — SHA-256: `451d03c8a2072af92c433bc794e0e5b8bd1a08041e2a634afc14288191db75ce`
  - `bench_summary_modernbert_nli_60.json` — SHA-256: `35f9a5111eac2e1bccd4a516d0b879455fd4b84b443d44a71a5de90259b1afeb`

| Scale | Peak VRAM (MiB) | `<= 5,500 MB` | Warm Dirty-Edit p50 / p95 (ms) | Confirmed Cache-Hit p50 / p95 (ms) | `stale_discards` (`LY-05`) | `cache_hits` (`LY-06`) | `errors` | Invariants |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `12` | **`3,835.84`** | **PASS** | `428.79 / 838.57` | **`19.38 / 22.66`** | `11` | `10` | `0` | **CLEAN** |
| `30` | **`4,028.79`** | **PASS** | `371.25 / 618.41` | `82.76 / 120.39` | `13` | `10` | `0` | **CLEAN** |
| `60` | **`4,101.71`** | **PASS** | `1,387.61 / 1,597.22` | `648.69 / 1,624.82` | `13` | `10` | `0` | **CLEAN** |

### B. Real Public-OOD Multi-Section Live RTX 3090 Benchmark (`gq` lease `fd1e64d80c`)

- **Workload:** First `5` deterministic multi-section public open-license OOD documents from `/work/embed-write/output/public-ood-eval/sections.jsonl` (sorted by `doc_id`, `60` sentences/doc across `2–5` sections, `1` cold pass + `3` warmup + `10` timed 1-sentence dirty-edit loopback `/v1/batch` requests + `10` post-settle confirmed cache-hit requests per doc) on the co-resident 3-model stack (`ModernBERT-large` `bf16` + `BGE-M3` `bf16` + async batched `DeBERTa-v3-large` NLI `fp16`).
- **`gq` lease (`D-069`, `D-081`):** **`fd1e64d80c`** (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `2m` of `4m` estimated, `5.5 / 24 GB` peak GPU memory, `0.9` avg / `1.2` peak threads of `4` claimed; host `os.getloadavg()`: **`50.44, 56.93, 52.21`**; executed via `/opt/venv/bin/python3`). (Diagnostic prior lease `dc52ad0a26` caught a cross-document `node_id` collision on generic `sec-1`/`sec-2` IDs in `LayerReconciler`, fixed by doc-scoping `node_id`s in `load_public_ood_documents`.)
- **Artifacts (`/work/embed-write/output/ly01-d192-live-bench/async-nli-ood-r313/`, gitignored, `0o600` counts-only JSON, zero prose/titles/headings):**
  - `summary.json` — SHA-256: `ac5e633e5fb15b844a796c8cb006451aea54e382b9b7d827ad9b3d5e48c61bab`
  - `bench_summary_ood_doc_00.json` — SHA-256: `4ce8d541c50be3518c5adcea899e84eec5e581a6a168f3014574463e9f52b18c`
  - `bench_summary_ood_doc_01.json` — SHA-256: `51fce73d50cfd71ba25c4f875ff84d7378e20d61b10147bd71741b44b3ef8e4a`
  - `bench_summary_ood_doc_02.json` — SHA-256: `386363324b53dc94b4f8cc37804ab857f77df4ae15be5c564ed53413fea762db`
  - `bench_summary_ood_doc_03.json` — SHA-256: `e89ae887f5c9bc2e8900813139e16e7e29d786fada941f88916b4e83123bb1ee`
  - `bench_summary_ood_doc_04.json` — SHA-256: `ddd90caea855b3cc355ba6dee869757a62501e28d7dd97eb178795a606392c40`

| Doc | `doc_id_sha256` | Sections | Sentences | Signals/Req | Peak VRAM (MiB) | Cold (ms) | Warm Dirty-Edit p50 / p95 (ms) | Confirmed Cache-Hit p50 / p95 (ms) | `stale_discards` | `cache_hits` | `errors` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `3d00cdcc34f96c68` | `5` | `60` | `108` | `4,651.47` | `389.75` | `476.80 / 660.26` | **`85.61 / 169.64`** | `9` | `10` | `0` |
| `1` | `c4b48f8264deb75f` | `3` | `60` | `61` | `4,771.54` | `285.44` | `602.97 / 1,021.06` | **`78.08 / 116.57`** | `13` | `10` | `0` |
| `2` | `b40e0bc7619cf7ec` | `2` | `60` | `82` | `4,771.54` | `481.66` | `551.62 / 1,256.06` | **`81.66 / 139.38`** | `11` | `10` | `0` |
| `3` | `34f1d249aea0b688` | `4` | `60` | `91` | `4,771.54` | `513.57` | `585.09 / 888.13` | **`63.86 / 110.11`** | `8` | `10` | `0` |
| `4` | `ac7eb85c3002b5ab` | `3` | `60` | `234` | `4,771.54` | `367.90` | `456.58 / 682.38` | `172.62 / 301.15` | `13` | `10` | `0` |

- **Public-OOD Aggregate Summary (`fd1e64d80c`):**
  - **Peak VRAM:** **`4,771.54 MiB <= 5,500 MB`** (`728.46 MiB` margin, `all_vram_under_5500_mb = true`).
  - **Invariants:** `all_invariants_clean = true` across all `5` documents (`I4`, `I6` `move_gated_off_under_i6`, `I8`/`D-197`, `D-198`, `D-199`, `stw.signal/v2`, `source_coverage_confirmed_layer`, `single_embed_call_per_request`), `total_errors = 0`, `total_stale_discards = 54` (`LY-05`), `total_cache_hits = 50` (`LY-06`).
  - **Confirmed cache-hit latency on real 60-sentence multi-section OOD prose:** `63.86–85.61 ms` p50 on 4 of 5 docs (`172.62 ms` on doc 4 with `234` signals/req), even under shared-host CPU load `50.44`.
- **R313/A845 Residuals:**
  1. **Shared-host CPU load during live RTX 3090 runs:** Host `os.getloadavg()` remained `50.44–60.18` during both `3e180ec83a` and `fd1e64d80c` (`0.4–0.9` avg effective threads of `4` claimed). Pure unloaded-host (`loadavg < 5`) dirty-edit wall-clock latency remains unmeasured until the shared host is idle.
  2. **Provisional basis:** LLM-built / public-OOD & synthetic benchmark (`expert_count = 0`, `$0.00` USD, not a gate verdict); `G-01` `move` remains gated off under `I6`.

---

## 5. R313/A848 Nit Fixes & Full-Stack RTX 3090 Async-NLI Workbench Browser E2E

- **Round / Assignment:** R313 / A848 (`LY-01-async-nli-workbench-e2e-and-polish`; `LY-01`, `LY-02`, `LY-06`, `AP-03`, `AP-04`, `AP-05`, `D-192`, `D-197`, `D-198`, `D-199`, `D-206`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`)
- **Basis:** **LLM-built / synthetic E2E browser verification (provisional)**, `expert_count = 0`, **`$0.00` USD**, strictly offline (`I9`, `local_files_only=True`), **not a gate verdict**. Zero private corpus text, zero `test_half`, zero copied prose in tracked artifacts.
- **`PR #1937` Minor Nits Closed (TDD Red → Green):**
  1. **Single `copy.deepcopy` per cached async-NLI signal (`service/live_analysis_server.py`):** Removed the redundant second `copy.deepcopy(sig_dict)` in `wrapped_handler` because `AsyncNliCoordinator.lookup_or_submit` already returns deep-copied signals on cache hits; verified with `tests.test_live_analysis_server.AsyncNliSlowPathTest.test_async_nli_wrapped_handler_single_deepcopy_per_cached_signal_with_isolation` (exact 1 `deepcopy` per cached signal + direct `wrapped_handler` nested-dict mutation isolation).
  2. **AND-accumulated OOD invariants & unconditional `stage_timings` (`analysis/live_modernbert_nli_bench.py`):** Added `_accumulate_ood_verification` so `_run_ood_worker` AND-accumulates all boolean invariant fields across cold, warmup, dirty-edit, and post-settle requests (an early invariant failure is never masked by a clean final request) and passes `stage_timings=stage_state` unconditionally even when `--enable-async-nli` is off; verified with `tests.test_live_modernbert_nli_bench.TestPublicOodBenchmarkMode.test_accumulate_ood_verification_preserves_early_invariant_failure` and `test_run_ood_worker_accumulates_invariants_and_records_stage_timings_without_async_nli`.
- **Full-Stack Live RTX 3090 Workbench Browser E2E (`gq` lease `5934ffc744`):**
  - **`gq` lease (`D-069`, `D-081`):** **`5934ffc744`** (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `2m` of `4m` estimated, `4.2 / 24 GB` GPU memory reported by `gq`, peak `nvidia-smi` VRAM **`4,286.00 MB <= 5,500 MB`** (`1,214 MB` margin), `0.4` avg / `0.6` peak threads of `4` claimed).
  - **Active Stage-1 Stack:** Python `service.live_analysis_server serve` (`/opt/venv/bin/python3`, co-resident `ModernBERT-large` `bf16` + `BGE-M3` `bf16` + async batched `DeBERTa-v3-large` NLI `fp16` with `--enable-nli`, `--enable-async-nli`, `--enable-marks`, `--enable-section-pacing`, `--enable-contextual-density`, `--enable-cross-section-consistency`, `--enable-source-coverage`) ↔ Node `editor/demo/server.js` (`--analysis-url`, `--settings-file`, `--genres-dir`, `--genre-store`) ↔ Headless Chromium (`chromium-1194`).
  - **Artifact (tracked, strictly counts-only JSON):** `experiments/results/LY-01-async-nli-live-workbench-e2e-browser.json` — SHA-256: `faffe4114a068adc5fd06a5df0b2d97cc7fa160e6d4f80be88500432ba6106c1` (`schema: "stw.ly01.async_nli_live_workbench_e2e_browser/v1"`, `all_passed: true`, `viewports_passed: 4/4`).
  - **Async NLI Telemetry (`/api/analysis/debug`):** `enabled: true`, `submitted: 6`, `completed: 6`, `cache_hits: 7`, `cache_misses: 6`, `stale_discards: 0`, `errors: 0`; post-settle `/api/analysis/batch` surfaced `4` confirmed NLI signals (`2` confirmed `source_coverage`, `2` confirmed `cross_section_consistency`).

| Viewport | Theme | HTTP `/batch` & `/debug` | Signals (`v2` / `confirmed_nli`) | `move_count` (`I6`) | Paired Cards (`2`-col / `<mark>`) | Dual Highlight (`doc_steps`) | Descriptive (`sc` fact) | Panels (`debug`/`settings`/`genre`) | Overflow / `D-197` / Raw HTML / Console / Page Errs | Result |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| `1440x900` | `light` | `200 / 200` | `26` (`17` / `4`) | `0` | `3` (`true` / `6`) | `2` (`0`) | `22` (`true`) | `coexist, 0 overlap, toggles OK` | `0 px / 0 / 0 / 0 / 0` | **PASS** |
| `1440x900` | `dark` | `200 / 200` | `26` (`17` / `4`) | `0` | `3` (`true` / `6`) | `2` (`0`) | `22` (`true`) | `coexist, 0 overlap, toggles OK` | `0 px / 0 / 0 / 0 / 0` | **PASS** |
| `390x844` | `light` | `200 / 200` | `26` (`17` / `4`) | `0` | `3` (`true` / `6`) | `2` (`0`) | `22` (`true`) | `coexist, 0 overlap, toggles OK` | `0 px / 0 / 0 / 0 / 0` | **PASS** |
| `390x844` | `dark` | `200 / 200` | `26` (`17` / `4`) | `0` | `3` (`true` / `6`) | `2` (`0`) | `22` (`true`) | `coexist, 0 overlap, toggles OK` | `0 px / 0 / 0 / 0 / 0` | **PASS** |

- **R313/A848 Residuals:**
  1. **Provisional synthetic E2E basis:** LLM-built / synthetic E2E browser verification (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict); `G-01` `move` and opt-in `D-192`/`--enable-marks`/`--enable-nli`/`--enable-async-nli` flags remain default-OFF (`I6`).
  2. **Chromium sandbox:** Host Chromium launched with `--no-sandbox` fallback (`editor/demo/cdp.js`) due to host user-namespace restrictions; Tauri shell integration remains under `AP-01`.

---

## 6. R313/A861 Live D-192 Widened Claim-Roles & Role-Aware Pacing Profile Benchmark

- **Round / Assignment:** R313 / A861 (`LY-01-d192-live-claim-roles-pacing-bench`; `LY-01`, `D-192`, `D-197`, `D-206`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`)
- **Basis:** **LLM-built / public-OOD provisional**, `expert_count = 0`, **`$0.00` USD**, strictly offline (`I9`, `local_files_only=True`), opt-in behind `--consistency-claim-roles` (default OFF per `I6`), **not a gate verdict**. Zero private corpus text, zero `test_half`, zero prose in JSON outputs (`0o600` counts-only JSON).
- **Wiring:** Exported `WIDENED_CONSISTENCY_CLAIM_ROLES` and optional `target_roles`/`target_marks` (`consistency_target_roles`/`consistency_target_marks`) in `service/live_analysis_server.py` (sync + async-NLI paths, `/v1/debug` `consistency_filters` snapshot, opt-in `--consistency-claim-roles` CLI flag; `None` preserves `DEFAULT_TARGET_ROLES`/`DEFAULT_TARGET_MARKS` byte-for-byte). Added `--d192-modernbert-profile` to `analysis/live_modernbert_nli_bench.py`.
- **`gq` lease (`D-069`, `D-081`):** **`1d774f22f1`** (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `2m` of `12m` estimated, `5.5 / 24 GB` GPU memory reported by `gq`, `1.4` avg / `1.7` peak threads of `4` claimed; host `os.getloadavg()`: `11.61, 22.34, 32.67`; executed via `/opt/venv/bin/python3`).
- **Inputs & SHA-256:**
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`5` multi-section docs, `60` sentences/doc, `2` warmup + `5` timed dirty-edit + `5` confirmed cache-hit repeats/doc): `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`
  - `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json`: `f1c5d18dfef916ed43c8b002b3b86533f474d1e035d890d3204b098c29e5636b`
  - `/work/embed-write/output/hf-rhetorical-moves-v1/config.json`: `aae4d0d61f372a8456df7cba568e46ca6f89d4aeade84212d4a55854173a28c8`
- **Artifact (gitignored, atomic `0o600` counts-only JSON):**
  - `/work/embed-write/output/ly01-modernbert-nli-bench-r313/d192_profile_summary.json` — SHA-256: `e269617232b5e6b4fd0348417bb932478a61c00a4e98fe6829b13ef2c68e7add`

| Profile | `consistency_claim_roles` | Peak VRAM (MiB) | `<= 5,500 MB` | Warm Dirty-Edit p50 / p95 (ms) | Confirmed Cache-Hit p50 / p95 (ms) | Async NLI (`sub`/`comp`/`hit`/`stale`/`err`) | `cross_section_consistency` (`total` / `num` / `fact`) | `section_pacing` (`total` / `len` / `role_share`) | Invariants |
| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- | --- |
| **Profile A (`baseline`)** | `false` (`DEFAULT_TARGET_ROLES` + `DEFAULT_TARGET_MARKS`) | **`4,771.54`** | **PASS** | `377.34 / 615.00` | **`19.35 / 41.38`** | `40 / 13 / 25 / 27 / 0` | `194 / 194 / 0` | `30 / 10 / 20` | **CLEAN** |
| **Profile B (`widened_claim_roles`)** | `true` (`WIDENED_CONSISTENCY_CLAIM_ROLES` + `DEFAULT_TARGET_MARKS`) | **`4,771.54`** | **PASS** | `389.64 / 761.35` | **`18.53 / 66.37`** | `40 / 14 / 25 / 26 / 0` | `194 / 194 / 0` | `30 / 10 / 20` | **CLEAN** |

- **Key Observations (`1d774f22f1`):**
  - **Role-aware `PacingEnvelope` live:** Emitted **`20`** `role_share_outside_envelope` signals alongside `10` `length_outside_envelope` signals (`30` total `section_pacing` signals across the 5 real public OOD-01 docs) with all `I4`/`I6`/`I8`/`I9`/`D-197`/`stw.signal/v2` checks clean.
  - **Zero false-positive factual contradictions on unmodified public OOD-01 papers:** Widening claim roles from `2` default roles to `5` `WIDENED_CONSISTENCY_CLAIM_ROLES` added `0` spurious factual contradictions (`0` on both profiles, `194` numerical conflicts), `0` VRAM overhead (`4,771.54 MiB` on both profiles, `728.46 MiB` margin under `5,500 MB`), and `total_errors = 0`.
  - **Residuals:** Provisional public-OOD benchmark (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict); `--consistency-claim-roles` remains default-OFF (`I6`).

---

## 7. R313/A865 `D-209` RTX A2000 `6 GB` 3-Model Live Profile Bench & Side-by-Side vs RTX 3090

- **Round / Assignment:** R313 / A865 (`LY-01-d209-a2000-3model-profile-bench`; `LY-01`, `D-192`, `D-206`, `D-209`, `I4`, `I6`, `I8`, `I9`, `D-197`, `D-069`, `D-081`)
- **Basis:** **LLM-built / public-OOD provisional**, `expert_count = 0`, **`$0.00` USD**, strictly offline (`I9`, `local_files_only=True`), `--consistency-claim-roles` and `move` default-OFF (`I6`), **not a gate verdict**. Zero private corpus text, zero `test_half`, zero prose in JSON outputs (`0o600` counts-only JSON).
- **Code & Review Cleanup Included:**
  - Closed both `PR #1953` (`R313/A861`) minor nits in `service/live_analysis_server.py`: removed unused `consistency_target_roles`/`consistency_target_marks` parameters from `_verify_batch_response`, and forwarded the already-validated `validated_consistency_roles`/`validated_consistency_marks` to `make_cross_section_consistency_detector` and `build_live_analysis_service` inside `run_benchmark`.
  - Added opt-in `--gpu-claim`, `--vram-budget-mb`, and `--out` reporting support to `analysis/live_modernbert_nli_bench.py` (100% backward-compatible defaults, strict `I9` zero top-level ML/numpy imports), recording `gpu_claim`, `cuda_device_name`, `vram_budget_mb`, `within_vram_budget`, `max_peak_allocated_vram_mb`, and `max_peak_reserved_vram_mb`.
- **`gq` lease (`D-209`, `D-069`, `D-081`):** **`4d06db6b6e`** (`gpu.a2000:6GB`, `cpu:4`, `CUDA_VISIBLE_DEVICES=4`, detected `NVIDIA RTX A2000 12GB`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `3m` of `15m` estimated, `5.3 / 6 GB` GPU memory reported by `gq`, `62%` card load on shared card, `0.9` avg / `1.3` peak threads of `4` claimed; host `os.getloadavg()`: **`29.07, 30.40, 30.52`**; executed via `/opt/venv/bin/python3`).
- **Identical Inputs to `R313/A861` (`5` real public OOD-01 multi-section docs, `60` sentences/doc, `warmup=2`, `repeats=5`):**
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (SHA-256: `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`)
  - `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json` (SHA-256: `f1c5d18dfef916ed43c8b002b3b86533f474d1e035d890d3204b098c29e5636b`)
  - `/work/embed-write/output/hf-rhetorical-moves-v1/config.json` (SHA-256: `aae4d0d61f372a8456df7cba568e46ca6f89d4aeade84212d4a55854173a28c8`)
- **Artifact (gitignored, atomic `0o600` counts-only JSON, preserving `d192_profile_summary.json` untouched):**
  - `/work/embed-write/output/ly01-modernbert-nli-bench-r313/d209_a2000_profile_summary.json` — SHA-256: `9dd5e1c9f988d019690664f4ec436f52438b8a5bfab8485558ad6cb8617457d6`

### RTX A2000 (`gpu.a2000:6GB`, `D-209`, `4d06db6b6e`) vs RTX 3090 (`gpu.3090:1`, `R313/A861`, `1d774f22f1`)

| Metric | RTX A2000 Baseline (`gpu.a2000:6GB`) | RTX 3090 Baseline (`R313/A861`) | RTX A2000 Widened (`gpu.a2000:6GB`) | RTX 3090 Widened (`R313/A861`) |
| --- | ---: | ---: | ---: | ---: |
| **CUDA Device / Lease** | `NVIDIA RTX A2000 12GB` (`4d06db6b6e`) | `NVIDIA GeForce RTX 3090` (`1d774f22f1`) | `NVIDIA RTX A2000 12GB` (`4d06db6b6e`) | `NVIDIA GeForce RTX 3090` (`1d774f22f1`) |
| **Peak Allocated VRAM (MiB)** | **`4,771.54`** | `4,771.54` | **`4,771.54`** | `4,771.54` |
| **Peak Reserved VRAM (MiB)** | **`5,248.00`** | — | **`5,248.00`** | — |
| **`<= 5,500 MB` / `<= 6,144 MiB`** | **PASS** (`within_vram_budget=true`) | **PASS** | **PASS** (`within_vram_budget=true`) | **PASS** |
| **Warm Dirty-Edit p50 / p95 (ms)** | `1,006.79 / 1,722.78` | `377.34 / 615.00` | `977.26 / 1,682.61` | `389.64 / 761.35` |
| **Confirmed Cache-Hit p50 / p95 (ms)** | **`32.24`** / `211.51` | `19.35 / 41.38` | **`31.45`** / `157.12` | `18.53 / 66.37` |
| **Async NLI (`sub`/`comp`/`hit`/`stale`/`err`)** | `40 / 15 / 25 / 25 / 0` | `40 / 13 / 25 / 27 / 0` | `40 / 18 / 25 / 22 / 0` | `40 / 14 / 25 / 26 / 0` |
| **`cross_section_consistency` (`tot`/`num`/`fact`)** | `194 / 194 / 0` | `194 / 194 / 0` | `194 / 194 / 0` | `194 / 194 / 0` |
| **`section_pacing` (`tot`/`len`/`role_share`)** | `29 / 10 / 19` | `30 / 10 / 20` | `29 / 10 / 19` | `30 / 10 / 20` |
| **Invariants (`I4`/`I6`/`I8`/`I9`/`D-197`)** | **CLEAN** (`total_errors=0`) | **CLEAN** | **CLEAN** (`total_errors=0`) | **CLEAN** |

- **Key Observations (`4d06db6b6e`):**
  - **`D-209` `gpu.a2000:6GB` fit confirmed live:** The full co-resident 3-model stack (`ModernBERT-large` `bf16` + `BGE-M3` `bf16` + async batched `DeBERTa-v3-large` `fp16`) ran cleanly on a `6 GB` RTX A2000 share without evicting any RTX 3090 LLM models, with identical peak allocated VRAM (`4,771.54 MiB`, `728.46 MiB` below `5,500 MB` and `1,372.46 MiB` below `6,144 MiB`), peak reserved VRAM `5,248.00 MiB` (`252.00 MiB` below `5,500 MB`, `896.00 MiB` below `6,144 MiB`), and `gq`-reported `5.3 / 6 GB` GPU memory.
  - **Latency & signal parity:** Confirmed cache-hit `/v1/batch` median latency remained fast at **`31.45–32.24 ms`** p50 on RTX A2000 (vs `18.53–19.35 ms` on RTX 3090), while warm dirty-edit median latency was `977.26–1,006.79 ms` on RTX A2000 under shared-host CPU load `29.07` and `62%` shared card load (vs `377.34–389.64 ms` on RTX 3090 at host load `11.61`). `cross_section_consistency` counts matched RTX 3090 identically (`194` numerical, `0` factual on both profiles); `section_pacing` emitted `29` signals (`10` length, `19` role-share vs `20` on 3090 — a 1-signal bf16 boundary difference on doc 3, consistent across both A2000 profiles).
  - **Residuals:** Provisional LLM-built public-OOD benchmark (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict); `--consistency-claim-roles` and `move` remain default-OFF (`I6`); host CPU load (`29.07`) and shared A2000 card load (`62%`) contributed to warm dirty-edit latency variance.
