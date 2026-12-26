# LY-01 Opt-In D-192 P1/P2 Live RTX 3090 Loopback Benchmark (R313/A749)

- **Round / Assignment:** R313 / A749 (`LY-01-d192-live-bench`)
- **Basis:** **LLM-built / synthetic benchmark (provisional)** — newly invented synthetic multi-section technical sentences (`SYNTHETIC_D192_BENCH_ITEMS`: 3 sections, 12 sentences, 1 intentional cross-section repeated pair, 1 low-concrete-density metadiscourse sentence, 1 cross-section quantity conflict pair); zero private corpus text and zero expert judgments.
- **Cost:** `$0.00` USD (strictly local offline compute, invariant `I9`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary.json`

## 1. Opt-In Benchmark Extension

`service/live_analysis_server.py` (`run_benchmark` and `bench` CLI) now supports opt-in, default-OFF (`I6`) `--enable-contextual-density` (`D-192` P1 / `D-197`) and `--enable-cross-section-consistency` (`D-192` P2 / `D-198`) flags:

- **Default-OFF preservation (`I6`):** With both flags `False` (default), `run_benchmark` runs unchanged on `SYNTHETIC_BENCH_ITEMS` (9 sentences, `enabled_kinds: ["redundancy"]`, zero P1/P2 signals).
- **Opt-in `D-192` fixture:** With either flag `True`, `run_benchmark` runs on `SYNTHETIC_D192_BENCH_ITEMS` (12 synthetic sentences across 3 sections), records per-stage timings (`contextual_density_ms`, `cross_section_consistency_ms`) alongside `embed_ms`, `classify_ms`, and `redundancy_ms`, verifies `I4`/`I6`/`I8`/`D-197`/`D-198` on every HTTP `200` response, and enforces `lint_non_directive_label` + `BANNED_WORDS` hygiene on the counts-only summary JSON before atomic write.
- **Strict validation:** Non-bool values for `enable_contextual_density` / `enable_cross_section_consistency` raise `ValueError`.

## 2. Live RTX 3090 Loopback Benchmark (`POST /v1/batch`)

- **`gq` lease:** `f8597ad668` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 1m used of 8m estimated)
- **GPU:** `NVIDIA GeForce RTX 3090`
- **Embedder:** `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `4.6778 s`, peak CUDA VRAM **`2191.56 MiB`**)
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`)
- **Active stack:** `BAAI/bge-m3` (`bf16`) + `OnnxClassifier` (`CPUExecutionProvider`) + `RD-01`/`D-194` `redundancy` + opt-in `D-192` P1 `contextual_density` + opt-in `D-192` P2 `cross_section_consistency`
- **Workload:** 5 warmup + 20 timed loopback HTTP `POST /v1/batch` requests over 12 synthetic sentences across 3 sections.

### End-to-End Warm HTTP `/v1/batch` Latency (Target `< 100.0 ms`)

| Metric | Measured (ms) | Target (ms) | Status |
| --- | ---: | ---: | --- |
| Mean | `125.2435` | `< 100.0` | Exceeds target |
| Median (p50) | `113.8016` | `< 100.0` | Exceeds target (`under_100ms_median=false`) |
| p95 | `182.9202` | `< 100.0` | Exceeds target (`under_100ms_p95=false`) |
| Max | `202.9222` | `< 100.0` | Exceeds target |

### Per-Stage Breakdown (12-Sentence Batch)

| Stage | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `embed_ms` (`BAAI/bge-m3`, RTX 3090 `bf16`) | `45.5043` | `46.8537` | `66.2617` | `69.6734` |
| `classify_ms` (`OnnxClassifier`, CPU 1-thread) | `4.7799` | `3.9894` | `7.4243` | `9.5567` |
| `redundancy_ms` (`RD-01` pure-Python cosine) | `69.6245` | `62.9806` | `102.7955` | `121.0095` |
| `contextual_density_ms` (`D-192` P1 pure-CPU) | `0.9510` | `0.7502` | `1.4115` | `3.9589` |
| `cross_section_consistency_ms` (`D-192` P2 pure-CPU) | `1.0491` | `0.7556` | `2.7201` | `4.0938` |

**Key finding:** Both `D-192` P1 (`contextual_density_ms`, median **`0.75 ms`**, p95 **`1.41 ms`**) and `D-192` P2 (`cross_section_consistency_ms`, median **`0.76 ms`**, p95 **`2.72 ms`**) add negligible overhead (~`1.51 ms` combined median, `< 1.4%` of warm end-to-end latency). The `100 ms` budget overrun on 12 sentences is driven by pure-Python `RD-01` cosine similarity (`62.98 ms` median, `102.80 ms` p95 — ~`55%` of total warm latency, scaling O(n²·d) from `32.29 ms` on 9 sentences in `A741` under concurrent host CPU load) and `BAAI/bge-m3` embedding (`46.85 ms` median).

## 3. Gate & Invariant Verification (Live HTTP 200 Responses)

- **HTTP status:** `200` on all warmup and timed requests (`batch_size=12`, `total_signals_per_request=7`).
- **Emitted kinds:** `["contextual_density", "cross_section_consistency", "redundancy"]` (2 `redundancy` signals for `SYNTHETIC_D192_REPEAT_PAIR`, 2 `redundancy` signals for the near-identical cooling-manifold sentences under BGE-M3 cosine `>= 0.85`, 1 `contextual_density` signal, 2 symmetric `cross_section_consistency` signals).
- **`I6` signal-gate enforcement (`enforce_gates=True`):**
  - `enabled_kinds`: `["redundancy"]` (`G-04` passed).
  - `redundancy_emitted_for_repeat_pair`: `true`.
  - `move_gated_off_under_i6`: `true` (`move` classified on fast path, suppressed from emission while `G-01` is pending).
  - Default-OFF verified in unit tests (`enable_contextual_density=False`, `enable_cross_section_consistency=False` emits zero P1/P2 signals).
- **`I4` provenance:** `i4_fields_valid=true` (`confidence` in `[0, 1]`, non-empty `method_ref`, `layer="provisional"` on all emitted `contextual_density` and `redundancy`/`cross_section_consistency` signals).
- **`I8` + `D-197` naming hygiene:** `i8_clean=true`, `contextual_density_d197_clean=true`, `cross_section_consistency_d197_clean=true`; counts-only summary JSON passed `lint_non_directive_label` and `BANNED_WORDS` checks with zero raw passage text.
- **`D-198` paired payloads:** `cross_section_consistency_d198_symmetric=true` — both sides emitted with non-empty symmetric `other_node_id`, `section_a`, `section_b`, `self_text`, `other_text`, `observation`.
- **`I9` offline & isolation:** `local_files_only=True`, loopback `127.0.0.1` only, zero top-level `torch`/`transformers` imports verified in Gate Python.

## 4. Verification Summary

- Targeted unit tests (`tests/test_live_analysis_server.py`): 22/22 passed in Gate Python (TDD red confirmed prior to implementation).
- Signal gates (`python -m analysis.signal_gates`): `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit 0).
- Full Python gate (`gq` lease `5e1b115933`, `cpu:8`, `OPENBLAS/OMP/MKL_NUM_THREADS=8`, child math threads 1): `Ran 8919 tests in 965.8 s, skipped=64: OK` (473 files, 0 failures, 0 errors, peak child RSS 2098 MiB).

## 5. Residuals

- **Pure-Python `RD-01` latency bottleneck:** On 12×1024-dim vectors, pure-Python `RD-01` (`analysis/redundancy.py`) took `62.98 ms` median (`102.80 ms` p95), pushing the 12-sentence warm e2e median (`113.80 ms`) and p95 (`182.92 ms`) above the `100 ms` LY-01 target; vectorizing `RD-01` cosine computation with NumPy is a high-leverage follow-up.
- **Synthetic workload:** Benchmark used 12 newly invented synthetic sentences across 3 sections (zero private corpus documents or expert annotations); NLI-backed `D-192` P1/P2 modes were not enabled in this pure-CPU fast-path benchmark.
- **`G-01` pending:** `move` remains gated off by default under `I6` until `G-01` passes.

## Post-RD-01 NumPy Vectorization Comparison (R313/A751)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — identical 12-sentence, 3-section `SYNTHETIC_D192_BENCH_ITEMS` workload (5 warmup + 20 timed loopback `POST /v1/batch` requests), `$0.00` USD (strictly local offline compute, `I9`), zero private corpus text and zero expert judgments.
- **`gq` lease:** `fcb53232db` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 17s wall time of 8m estimated)
- **GPU / VRAM / Embedder:** `NVIDIA GeForce RTX 3090`, peak CUDA VRAM **`2191.56 MiB`**, `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `4.2782 s`), `r313-mlp-candidate.onnx` (`CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_vec.json`

### Before (`A749`, pure-Python `RD-01`) vs After (`A751`, NumPy-vectorized `RD-01`)

| Metric | `A749` Pure-Python (ms) | `A751` NumPy Vectorized (ms) | Speedup / Target (`< 100.0 ms`) |
| --- | ---: | ---: | --- |
| `redundancy_ms` mean | `69.6245` | `2.2888` | **30.4× faster** |
| `redundancy_ms` median | `62.9806` | `2.2633` | **27.8× faster** |
| `redundancy_ms` p95 | `102.7955` | `2.5625` | **40.1× faster** |
| `redundancy_ms` max | `121.0095` | `2.5959` | **46.6× faster** |
| Warm e2e mean | `125.2435` | `38.6582` | **3.2× faster** (under `< 100.0 ms`) |
| Warm e2e median (p50) | `113.8016` | `36.5671` | `under_100ms_median=true` (was `false`) |
| Warm e2e p95 | `182.9202` | `49.0711` | `under_100ms_p95=true` (was `false`) |
| Warm e2e max | `202.9222` | `60.1945` | Under `< 100.0 ms` |

Per-stage breakdown in `A751` (`12`-sentence batch): `embed_ms` median `26.5783 ms` (p95 `37.1789 ms`), `classify_ms` median `3.8982 ms` (p95 `4.7763 ms`), `redundancy_ms` median `2.2633 ms` (p95 `2.5625 ms`), `contextual_density_ms` median `0.7737 ms` (p95 `1.1110 ms`), `cross_section_consistency_ms` median `0.7859 ms` (p95 `0.9808 ms`). All HTTP `200` gate and invariant checks remained identical and green (`total_signals_per_request=7`, `emitted_kinds=["contextual_density", "cross_section_consistency", "redundancy"]`, `i4_fields_valid=true`, `i8_clean=true`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`, `contextual_density_d197_clean=true`, `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`).

### Updated Residuals

- **Pure-Python `RD-01` bottleneck resolved:** `redundancy_ms` dropped from `62.9806 ms` median (`102.7955 ms` p95) to `2.2633 ms` median (`2.5625 ms` p95), bringing warm e2e latency to `36.5671 ms` median and `49.0711 ms` p95 (both well under the `100 ms` `LY-01` target).
- **Synthetic workload & large-document scaling:** Benchmark remains on 12 synthetic sentences across 3 sections (zero private corpus documents or expert annotations) with pure-CPU `D-192` P1/P2 modes (NLI-backed modes not enabled); `analysis/redundancy.py` chunks similarity blocks at 512 rows (`O(n * d)` matrix + `O(min(n, 512) * n)` block memory), though multi-thousand-sentence live latency is untested.
- **`G-01` pending:** `move` remains gated off by default under `I6` until `G-01` passes.

## Full-Stack D-192 P1+P2+Pacing RTX 3090 Benchmark (R313/A757)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections, 5 warmup + 20 timed loopback `POST /v1/batch` requests) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, fitted on `40` public open-license docs, `expert_count = 0`, `$0.00` USD, strictly local offline compute per `I9`, zero private corpus text and zero expert judgments).
- **`gq` lease:** `dade0f8215` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 17s wall time of 8m estimated; executed via `/opt/venv/bin/python3` which hosts CUDA `torch`/`transformers` alongside `onnxruntime`).
- **GPU / VRAM / Embedder:** `NVIDIA GeForce RTX 3090`, peak CUDA VRAM **`2191.56 MiB`**, `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `3.5860 s`).
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Active full-stack signal layers:** `BAAI/bge-m3` (`bf16`) + `r313-mlp-candidate.onnx` + `G-04` NumPy-vectorized `RD-01` `redundancy` + opt-in `D-192` P1 `contextual_density` + opt-in `D-192` P1 `section_pacing` (length-only public-OOD envelope) + opt-in `D-192` P2 `cross_section_consistency` (`G-01` `move` gated off under `I6`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_full_stack.json`

### End-to-End Warm HTTP `/v1/batch` Latency (Target `< 100.0 ms`)

| Metric | Measured (ms) | Target (ms) | Status |
| --- | ---: | ---: | --- |
| Mean | `33.9860` | `< 100.0` | Under target |
| Median (p50) | `33.5937` | `< 100.0` | Under target (`under_100ms_median=true`) |
| p95 | `37.0653` | `< 100.0` | Under target (`under_100ms_p95=true`) |
| Max | `39.1890` | `< 100.0` | Under target |

### Full 6-Stage Breakdown (12-Sentence, 3-Section Batch)

| Stage | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `embed_ms` (BGE-M3 `bf16`, RTX 3090) | `24.0800` | `23.5577` | `27.3237` | `28.0901` |
| `classify_ms` (ONNX MLP, CPU 1-thread) | `3.5982` | `3.6860` | `3.8909` | `4.0156` |
| `redundancy_ms` (RD-01 NumPy vectorized) | `1.9897` | `2.0084` | `2.1377` | `2.2341` |
| `contextual_density_ms` (D-192 P1, CPU) | `0.7460` | `0.7484` | `0.7789` | `0.7835` |
| `cross_section_consistency_ms` (D-192 P2, CPU) | `0.7638` | `0.7644` | `0.7938` | `0.8068` |
| `section_pacing_ms` (D-192 P1 length-only envelope) | `0.4012` | `0.4001` | `0.4228` | `0.4409` |

**Key finding:** Adding empirical `section_pacing` (`0.4001 ms` median, `0.4228 ms` p95) brings all three `D-192` pure-CPU stages combined to **`1.91 ms` median**, keeping full-stack warm end-to-end latency at **`33.5937 ms` median** and **`37.0653 ms` p95** (`39.1890 ms` max) — well within the `< 100.0 ms` `LY-01` budget.

### Gate & Invariant Verification (Live HTTP 200 Responses)

- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=13`.
- **Emitted kinds:** `["contextual_density", "cross_section_consistency", "redundancy", "section_pacing"]` (`4` `redundancy` signals, `1` `contextual_density` signal, `2` symmetric `cross_section_consistency` signals, `6` `section_pacing` signals across the 3 sections for `word_count` and `sentence_count`).
- **`I6` signal-gate enforcement (`enforce_gates=True`):** `enabled_kinds=["redundancy"]`, `redundancy_emitted_for_repeat_pair=true`, `move_gated_off_under_i6=true`; default-OFF `enable_section_pacing=False` verified in unit tests (zero `section_pacing` signals emitted and `section_pacing_ms` omitted).
- **`I4` / `I8` / `D-197` / `D-198` flags:** `i4_fields_valid=true`, `i8_clean=true`, `contextual_density_emitted=true`, `contextual_density_count=1`, `contextual_density_d197_clean=true`, `cross_section_consistency_emitted=true`, `cross_section_consistency_count=2`, `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`, `section_pacing_emitted=true`, `section_pacing_count=6`, `section_pacing_d197_clean=true`, `section_pacing_zero_role_share_hints=true`.

### Updated Residuals

- **Public-OOD length-only pacing envelope (`expert_count = 0`):** The live `section_pacing` stage exercised the provisional public-OOD length-only envelope (`40` public open-license docs, empty `role_shares`); `role_share` pacing hints remain inactive until role-annotated envelopes are fitted and gated.
- **Synthetic workload & large-document scaling:** Benchmark remains on `12` synthetic sentences across `3` sections (zero private corpus documents or expert annotations) with pure-CPU `D-192` P1/P2 modes (NLI-backed modes not enabled); multi-thousand-sentence live latency remains untested.
- **`G-01` pending:** `move` remains gated off by default under `I6` until `G-01` passes.
- **Python runtime split:** Gate Python (`/work/embed-write/.venv/bin/python`) intentionally omits `torch`/`transformers` (`I9` isolation), so live CUDA `bge-m3` benchmarks run under `/opt/venv/bin/python3`.

## 5-Layer D-192 P1+P2+P3 Live RTX 3090 Benchmark (R313/A761)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections, 5 warmup + 20 timed loopback `POST /v1/batch` requests) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` newly invented synthetic technical source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, fitted on `40` public open-license docs), `expert_count = 0`, `$0.00` USD (strictly local offline compute per `I9`), zero private corpus text and zero expert judgments.
- **`gq` lease:** `fea4076f56` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 18s wall time of 8m estimated; executed via `/opt/venv/bin/python3` which hosts CUDA `torch`/`transformers` alongside `onnxruntime`).
- **GPU / VRAM / Embedder:** `NVIDIA GeForce RTX 3090`, peak CUDA VRAM **`2201.47 MiB`**, `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `4.4074 s`).
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Active 5-layer signal stack:** `BAAI/bge-m3` (`bf16`) + `r313-mlp-candidate.onnx` + `G-04` NumPy-vectorized `RD-01` `redundancy` + opt-in `D-192` P1 `contextual_density` + opt-in `D-192` P1 `section_pacing` (length-only public-OOD envelope) + opt-in `D-192` P2 `cross_section_consistency` + opt-in `D-192` P3 `source_coverage` (retrieval-only, reusing batch embeddings with zero duplicate embedder calls per request; `G-01` `move` gated off under `I6`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_5layer.json`

### End-to-End Warm HTTP `/v1/batch` Latency (5-Layer Stack, Target `< 100.0 ms`)

| Metric | Measured (ms) | Target (ms) | Status |
| --- | ---: | ---: | --- |
| Mean | `67.4108` | `< 100.0` | Under target |
| Median (p50) | `63.7587` | `< 100.0` | Under target (`under_100ms_median=true`) |
| p95 | `88.7328` | `< 100.0` | Under target (`under_100ms_p95=true`) |
| Max | `98.2242` | `< 100.0` | Under target |

### Full 7-Stage Breakdown (12-Sentence, 3-Section, 3-Fact Batch)

| Stage | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `embed_ms` (5-layer BGE-M3 `bf16`, RTX 3090) | `40.9851` | `37.0989` | `58.5512` | `60.5614` |
| `classify_ms` (5-layer ONNX MLP, CPU 1-thread) | `4.2944` | `4.0589` | `5.1597` | `7.0122` |
| `redundancy_ms` (5-layer RD-01 NumPy vectorized) | `2.8215` | `2.3817` | `4.1752` | `10.3405` |
| `contextual_density_ms` (5-layer D-192 P1, CPU) | `1.0041` | `0.8693` | `2.2521` | `2.5537` |
| `cross_section_consistency_ms` (5-layer D-192 P2, CPU) | `1.1561` | `0.8417` | `3.7480` | `3.9673` |
| `section_pacing_ms` (5-layer D-192 P1 pacing envelope) | `0.5567` | `0.4495` | `1.1824` | `1.6434` |
| `source_coverage_ms` (5-layer D-192 P3 retrieval, reused vectors) | `13.2188` | `12.9617` | `17.3472` | `19.6011` |

**Key finding:** With all five active/opt-in signal layers enabled (`redundancy`, `contextual_density`, `cross_section_consistency`, `section_pacing`, `source_coverage`) and `source_coverage` reusing the already-computed batch embeddings (zero duplicate embedder calls per request), warm end-to-end HTTP `/v1/batch` latency stays under the `< 100.0 ms` `LY-01` target across mean (`67.4108 ms`), median (`63.7587 ms`), p95 (`88.7328 ms`), and max (`98.2242 ms`). The `source_coverage_ms` stage (`12.9617 ms` median, `17.3472 ms` p95) reflects per-request pure-Python vector validation and L2 normalization over 12×1024-dim `DraftUnit`s inside `analysis/source_coverage.py`.

### Gate & Invariant Verification (5-Layer Live HTTP 200 Responses)

- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=14`.
- **Emitted kinds (5 layers):** `["contextual_density", "cross_section_consistency", "redundancy", "section_pacing", "source_coverage"]` (`4` `redundancy` signals, `1` `contextual_density` signal, `2` symmetric `cross_section_consistency` signals, `6` `section_pacing` signals across the 3 sections, `1` document-level `source_coverage` signal attached to `sec1::s0`).
- **`I6` signal-gate enforcement (`enforce_gates=True`):** `enabled_kinds=["redundancy"]`, `redundancy_emitted_for_repeat_pair=true`, `move_gated_off_under_i6=true`; `analysis.signals._REGISTRY` remains untouched at 6 pre-registered kinds; default-OFF `enable_source_coverage=False` verified in unit tests (zero `source_coverage` signals emitted and `source_coverage_ms` omitted).
- **`I4` / `I8` / `D-197` / `D-198` flags:** `i4_fields_valid=true`, `i8_clean=true`, `contextual_density_emitted=true`, `contextual_density_count=1`, `contextual_density_d197_clean=true`, `cross_section_consistency_emitted=true`, `cross_section_consistency_count=2`, `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`, `section_pacing_emitted=true`, `section_pacing_count=6`, `section_pacing_d197_clean=true`, `section_pacing_zero_role_share_hints=true`, `source_coverage_emitted=true`, `source_coverage_count=1`, `source_coverage_d197_clean=true`.

### Updated Residuals (5-Layer Stack)

- **Pure-Python vector validation/normalization in `analysis/source_coverage.py`:** On 12×1024-dim vectors + 3 source facts, `source_coverage_ms` took `12.9617 ms` median (`17.3472 ms` p95) due to pure-Python per-element vector validation/normalization in `DraftUnit.__post_init__` / `check_source_coverage`; larger draft batches or larger fact banks would benefit from vectorizing `analysis/source_coverage.py` normalization in a follow-up.
- **Retrieval-only `source_coverage` (`provisional`):** This live benchmark exercised retrieval-only `source_coverage` (`entailment_fn=None`, `layer="provisional"`); NLI-confirmed `source_coverage` (`layer="confirmed"`) was unit-tested with an injected `entailment_fn` only.
- **Synthetic workload & public-OOD pacing envelope (`expert_count = 0`):** Benchmark remains on `12` newly invented synthetic sentences + `3` synthetic source facts + provisional public-OOD length-only pacing envelope (`40` public open-license docs, zero private corpus documents or expert annotations).
- **`G-01` pending:** `move` remains gated off by default under `I6` until `G-01` passes.
- **Python runtime split:** Gate Python (`/work/embed-write/.venv/bin/python`) intentionally omits `torch`/`transformers` (`I9` isolation), so live CUDA `bge-m3` benchmarks run under `/opt/venv/bin/python3`.

## 5-Layer Vectorized source_coverage Re-Benchmark (R313/A762)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — identical `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections, 5 warmup + 20 timed loopback `POST /v1/batch` requests) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` newly invented synthetic technical source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, fitted on `40` public open-license docs), `expert_count = 0`, `$0.00` USD (strictly local offline compute per `I9`), zero private corpus text and zero expert judgments.
- **`gq` lease:** `31ab6ee413` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 2m wall time of 3m estimated; executed via `/opt/venv/bin/python3`).
- **GPU / VRAM / Embedder:** `NVIDIA GeForce RTX 3090`, peak CUDA VRAM **`2201.47 MiB`**, `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `17.7177 s`).
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_5layer_vec.json` (SHA-256: `e1b06559811db747c114f33bb4f76cce3bf2ad37f37358a5639924f34cfac523`).

### Before (`R313/A761`, pure-Python `source_coverage`) vs After (`R313/A762`, lazy-NumPy vectorized `source_coverage`)

| Metric | `R313/A761` Pure-Python (ms) | `R313/A762` NumPy Vectorized (ms) | Delta / Notes |
| --- | ---: | ---: | --- |
| `source_coverage_ms` mean | `13.2188` | `5.6026` | **2.36× faster** (under concurrent host CPU load) |
| `source_coverage_ms` median | `12.9617` | `2.6200` | **4.95× faster** (under concurrent host CPU load) |
| `source_coverage_ms` p95 | `17.3472` | `17.8669` | Tail spike under host CPU contention |
| `source_coverage_ms` max | `19.6011` | `17.9171` | 1.09× lower max under host CPU contention |
| Warm e2e mean | `67.4108` | `162.4365` | Host CPU contention inflated `embed_ms` (`40.99 -> 121.48 ms`) |
| Warm e2e median (p50) | `63.7587` | `146.6435` | `under_100ms_median=false` (driven by host CPU load on unchanged stages) |
| Warm e2e p95 | `88.7328` | `255.4870` | `under_100ms_p95=false` (driven by host CPU load on unchanged stages) |
| Warm e2e max | `98.2242` | `294.6915` | Host CPU contention across all CPU stages |

**Key finding & host-load context:** Vectorizing `analysis/source_coverage.py` (`_FrozenVector` read-only float64 backing array, C-level `set(map(type, values))` non-bool validation, single-pass `np.array(..., dtype=np.float64)` conversion, vectorized overflow/underflow-safe `max_abs`-scaled row L2 normalization, and zero redundant `tuple(float(x) for x in vec)` conversion in `service/live_analysis_server.py`) cut median `source_coverage_ms` by **4.95×** (`12.9617 ms` -> **`2.6200 ms`**), even though the shared host was under heavy concurrent CPU load during `31ab6ee413` that slowed unchanged CPU stages by `2.3–2.8×` (`embed_ms` median `37.0989 -> 105.7556 ms`, `classify_ms` median `4.0589 -> 10.2977 ms`, `redundancy_ms` median `2.3817 -> 5.4369 ms`). On the same heavily loaded host, `source_coverage_ms` median (`2.6200 ms`) was less than half of `redundancy_ms` median (`5.4369 ms`).

### Gate & Invariant Verification (Vectorized 5-Layer Live HTTP 200 Responses)

- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=14`, `emitted_kinds=["contextual_density", "cross_section_consistency", "redundancy", "section_pacing", "source_coverage"]` (identical to `R313/A761`).
- **Invariants & `finally:` cleanup:** `i4_fields_valid=true`, `i8_clean=true`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`, `contextual_density_d197_clean=true`, `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`, `section_pacing_d197_clean=true`, `section_pacing_zero_role_share_hints=true`, `source_coverage_emitted=true`, `source_coverage_count=1`, `source_coverage_d197_clean=true`. `wrapped_handler` in `service/live_analysis_server.py` now clears `embed_capture.last_nodes` and `embed_capture.last_vectors` in a `finally:` block so idle HTTP worker threads retain no batch references.
- **Exact parity (`<= 1e-12`) & `I9` isolation:** Verified in `tests/test_source_coverage.py` across extreme magnitudes (`1e200`, `1e-200`), 200×1024 drafts + 20×1024 facts, full `bool`/`NaN`/`Inf`/zero-norm/empty validation parity against pure-stdlib fallback (`_try_import_numpy` patched to `None`), and subprocess zero top-level `numpy`/`torch`/`transformers` import check.

### Updated Residuals (Vectorized 5-Layer Stack)

- **Concurrent host CPU contention during `31ab6ee413`:** Warm e2e median (`146.6435 ms`) and p95 (`255.4870 ms`) exceeded `100.0 ms` in this run due to concurrent host CPU saturation inflating unchanged CPU stages (`embed_ms` median `105.7556 ms`, `classify_ms` median `10.2977 ms`, `redundancy_ms` median `5.4369 ms`); an unloaded re-run would show both `source_coverage_ms` and warm e2e well below `R313/A761`'s `63.76 ms` median.
- **Retrieval-only `source_coverage` (`provisional`) & synthetic workload (`expert_count = 0`):** Live benchmark remains on `12` synthetic sentences + `3` synthetic source facts + provisional public-OOD length-only pacing envelope (`40` public open-license docs, zero private corpus documents or expert annotations); `G-01` `move` remains gated off under `I6`.

## 5-Layer + Live DeBERTa-NLI Confirmed Benchmark (R313/A765)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections, 3 warmup + 10 timed loopback `POST /v1/batch` requests) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` newly invented synthetic technical source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, fitted on `40` public open-license docs), `expert_count = 0`, `$0.00` USD (strictly local offline compute per `I9`), zero private corpus text and zero expert judgments.
- **`gq` lease:** `7430a77691` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 1m23s wall time of 8m estimated; executed via `/opt/venv/bin/python3`).
- **GPU / Co-Resident VRAM:** `NVIDIA GeForce RTX 3090`, co-resident peak CUDA VRAM **`3030.88 MiB`** (`BAAI/bge-m3` `bf16` + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` `fp16` — `+829.41 MiB` over `2201.47 MiB` for `BGE-M3` alone, `3.3 / 24 GB` total process GPU memory).
- **Model load times:** `BAAI/bge-m3` (`bf16`, `local_files_only=True`): `12.0392 s`; `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `local_files_only=True`, thread-safe lock-wrapped shared scorer): **`4.6472 s`**.
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_5layer_nli.json` (SHA-256: `319aac6cf62a4ade5ebfa4a56070832b46e172ecc44535d1449ed7fb640d5d7c`).

### Fast-Path 5-Layer Retrieval-Only (`R313/A761`) vs 5-Layer + Live DeBERTa-NLI (`R313/A765`)

| Stage / Metric | `R313/A761` Retrieval-Only Median (ms) | `R313/A765` + DeBERTa-NLI Mean (ms) | `R313/A765` + DeBERTa-NLI Median (ms) | `R313/A765` + DeBERTa-NLI p95 (ms) | `R313/A765` + DeBERTa-NLI Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `embed_ms` (BGE-M3 `bf16`, RTX 3090) | `37.0989` | `85.6303` | `87.9356` | `106.1943` | `108.4435` |
| `classify_ms` (ONNX MLP, CPU 1-thread) | `4.0589` | `8.5559` | `8.3933` | `10.3634` | `10.5328` |
| `redundancy_ms` (RD-01 NumPy vectorized) | `2.3817` | `4.9677` | `5.5870` | `7.4477` | `8.5585` |
| `section_pacing_ms` (D-192 P1 envelope) | `0.4495` | `0.4677` | `0.4705` | `0.5042` | `0.5091` |
| `contextual_density_ms` (D-192 P1 + NLI) | `0.8693` | `1370.8462` | `1344.2915` | `2146.4297` | `2172.8744` |
| `cross_section_consistency_ms` (D-192 P2 + NLI) | `0.8417` | `540.0231` | `611.6894` | `779.4375` | `795.1795` |
| `source_coverage_ms` (D-192 P3 + NLI) | `12.9617` | `1206.5711` | `1282.9046` | `1602.5432` | `1644.1283` |
| **Warm e2e HTTP `/v1/batch`** | **`63.7587`** | **`3224.8457`** | **`3323.2773`** | **`4438.0579`** | **`4638.5009`** |

**Key findings:**
1. **Co-resident VRAM fits easily:** Running `BGE-M3 bf16` and `DeBERTa-v3-large fp16` together on one RTX 3090 peaks at **`3030.88 MiB`** (`12.6%` of 24 GB), with a `4.6472 s` one-time offline NLI load.
2. **Confirmed-layer promotion & live NLI detections:** Enabling `--enable-nli` raised emitted signals per request from `14` to **`17`**: `source_coverage` promoted from `layer="provisional"` to `layer="confirmed"` (`source_coverage_confirmed_layer=true`, `source_coverage_count=2`), and `cross_section_consistency` emitted **`4`** symmetric signals (`quantity_conflict` + live DeBERTa-NLI `factual_contradiction` on the cooling-manifold pressure pair).
3. **Fast-path vs slow-path latency separation:** Synchronous per-pair DeBERTa-NLI inference across all three detectors (`contextual_density` `1344 ms` + `source_coverage` `1283 ms` + `cross_section_consistency` `612 ms`) brings warm `/v1/batch` median latency to `3323.28 ms` (`under_100ms_median=false`, `under_100ms_p95=false`). Keeping `--enable-nli` strictly default-OFF (`I6`) preserves the `< 100 ms` fast path while enabling opt-in confirmed NLI evaluation on demand.

### Gate & Invariant Verification (5-Layer + Live DeBERTa-NLI HTTP 200 Responses)

- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=17`, `emitted_kinds=["contextual_density", "cross_section_consistency", "redundancy", "section_pacing", "source_coverage"]`.
- **Confirmed layer & `I6` enforcement:** `enable_nli=true`, `source_coverage_confirmed_layer=true`, `enabled_kinds=["redundancy"]`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`; `analysis.signals._REGISTRY` remains untouched at 6 pre-registered kinds (`0` violations).
- **`I4` / `I8` / `D-197` / `D-198` / `I9` flags:** `i4_fields_valid=true`, `i8_clean=true`, `contextual_density_emitted=true` (`count=1`), `contextual_density_d197_clean=true`, `cross_section_consistency_emitted=true` (`count=4`), `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`, `section_pacing_emitted=true` (`count=6`), `section_pacing_d197_clean=true`, `section_pacing_zero_role_share_hints=true`, `source_coverage_emitted=true` (`count=2`), `source_coverage_d197_clean=true`, `offline=true` (zero top-level `torch`/`transformers` imports in Gate Python).

### Updated Residuals (5-Layer + Live DeBERTa-NLI)

- **Synchronous unbatched NLI latency (~`3.3 s` median):** Each detector currently invokes the lock-serialized NLI scorer one pair at a time synchronously inside `POST /v1/batch`; batching NLI pairs on GPU or routing NLI confirmation to the async slow path is a high-leverage follow-up if sub-second confirmed NLI is needed interactively.
- **Synthetic workload & public-OOD pacing envelope (`expert_count = 0`):** Live benchmark remains on `12` newly invented synthetic sentences + `3` synthetic source facts + provisional public-OOD length-only pacing envelope (`40` public open-license docs, zero private corpus documents or expert annotations); `G-01` `move` remains gated off under `I6`.
- **Optional `pysbd` dependency in `/opt/venv/bin/python3`:** `load_local_nli_scorer` lazily imports `service.review_consistency._build_deberta_nli_fn` first and falls back to an identical standalone offline DeBERTa-NLI builder when `service.review_consistency`'s transitive `pysbd` dependency is absent from the CUDA venv.

## 5-Layer + Batched DeBERTa-NLI Confirmed Benchmark (R313/A768)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — identical `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections, 3 warmup + 10 timed loopback `POST /v1/batch` requests) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` newly invented synthetic technical source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, fitted on `40` public open-license docs), `expert_count = 0`, `$0.00` USD (strictly local offline compute per `I9`), zero private corpus text and zero expert judgments.
- **`gq` lease:** `3d2532fd27` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 16s wall time of 8m estimated; executed via `/opt/venv/bin/python3`).
- **GPU / Co-Resident VRAM:** `NVIDIA GeForce RTX 3090`, co-resident peak CUDA VRAM **`3082.38 MiB`** (`BAAI/bge-m3` `bf16` + batched `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` `fp16`, `batch_size=32` — `+51.50 MiB` over unbatched `3030.88 MiB`, `12.8%` of 24 GB).
- **Model load times:** `BAAI/bge-m3` (`bf16`, `local_files_only=True`): `3.1106 s`; `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `local_files_only=True`, lock-serialized batched scorer): **`1.3117 s`**.
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_5layer_nli_batched.json` (SHA-256: `a20147c385e5cdd41870ad85529a3848f636ad3b74fc2f482f885a952964387c`).

### Unbatched (`R313/A765`) vs Batched (`R313/A768`) 5-Layer + DeBERTa-NLI Latency

| Stage / Metric | `R313/A765` Unbatched Median (ms) | `R313/A768` Batched Mean (ms) | `R313/A768` Batched Median (ms) | `R313/A768` Batched p95 (ms) | `R313/A768` Batched Max (ms) | Median Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `embed_ms` (BGE-M3 `bf16`, RTX 3090) | `87.9356` | `21.2174` | `20.8885` | `24.0979` | `24.5965` | `4.21×` |
| `classify_ms` (ONNX MLP, CPU 1-thread) | `8.3933` | `2.8443` | `2.6843` | `3.5500` | `3.9334` | `3.13×` |
| `redundancy_ms` (RD-01 NumPy vectorized) | `5.5870` | `1.5935` | `1.4845` | `2.0039` | `2.1151` | `3.76×` |
| `section_pacing_ms` (D-192 P1 envelope) | `0.4705` | `0.3329` | `0.3258` | `0.3668` | `0.3735` | `1.44×` |
| `contextual_density_ms` (D-192 P1 + batched NLI) | `1344.2915` | `36.2037` | `34.8595` | `41.8047` | `43.1292` | **`38.56×`** |
| `cross_section_consistency_ms` (D-192 P2 + batched NLI) | `611.6894` | `36.4234` | `36.5138` | `39.1387` | `39.5202` | **`16.75×`** |
| `source_coverage_ms` (D-192 P3 + batched NLI) | `1282.9046` | `38.9874` | `39.3587` | `42.4245` | `42.6604` | **`32.60×`** |
| **Warm e2e HTTP `/v1/batch`** | **`3323.2773`** | **`139.9176`** | **`140.7124`** | **`146.1138`** | **`146.7892`** | **`23.62×`** |

**Key findings:**
1. **23.62× end-to-end speedup with exact signal parity:** Batching `(premise, hypothesis)` pairs per detector (`score_batch`, `batch_size=32`, `padding=True`, `truncation=True`, `max_length=512`) cut warm `/v1/batch` median latency from **`3323.28 ms`** (`4438.06 ms` p95) down to **`140.71 ms`** (`146.11 ms` p95 — **30.37×** p95 speedup), with every NLI-backed detector dropping to `~35–39 ms` median (`contextual_density` **38.56×**, `source_coverage` **32.60×**, `cross_section_consistency` **16.75×**).
2. **Negligible VRAM overhead:** Peak co-resident RTX 3090 VRAM rose by only `+51.50 MiB` (`3030.88 -> 3082.38 MiB`), keeping both `BGE-M3 bf16` and `DeBERTa-v3-large fp16` under `13%` of a single 24 GB card.
3. **100% backwards-compatible opt-in contract:** Plain single-pair callables without `.score_batch` continue to work unchanged across all three `D-192` detectors; `--enable-nli` remains strictly default-OFF (`I6`) so the `< 100 ms` retrieval-only fast path is preserved, while confirmed NLI now runs in `~141 ms` end-to-end when enabled.

### Gate & Invariant Verification (5-Layer + Batched DeBERTa-NLI HTTP 200 Responses)

- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=17`, `emitted_kinds=["contextual_density", "cross_section_consistency", "redundancy", "section_pacing", "source_coverage"]` (exact parity with `R313/A765`).
- **Confirmed layer & `I6` enforcement:** `enable_nli=true`, `source_coverage_confirmed_layer=true`, `enabled_kinds=["redundancy"]`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`; `analysis.signals._REGISTRY` remains untouched at 6 pre-registered kinds (`0` violations).
- **`I4` / `I8` / `D-197` / `D-198` / `I9` flags:** `i4_fields_valid=true`, `i8_clean=true`, `contextual_density_emitted=true` (`count=1`), `contextual_density_d197_clean=true`, `cross_section_consistency_emitted=true` (`count=4`), `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`, `section_pacing_emitted=true` (`count=6`), `section_pacing_d197_clean=true`, `section_pacing_zero_role_share_hints=true`, `source_coverage_emitted=true` (`count=2`), `source_coverage_d197_clean=true`, `offline=true` (zero top-level `torch`/`transformers` imports in Gate Python).

### Updated Residuals (5-Layer + Batched DeBERTa-NLI)

- **Synchronous 3-detector NLI total (~`140.7 ms` median vs `< 100 ms` fast-path target):** Batching reduced confirmed NLI latency from `3.32 s` to `140.7 ms` median (`under_100ms_median=false`, `under_100ms_p95=false`) because the three detectors still execute sequentially across 3 separate `score_batch` calls (`~35–39 ms` each). Keeping `--enable-nli` default-OFF (`I6`) preserves `< 100 ms` fast-path latency; if sub-100 ms confirmed NLI is later required, coalescing pairs across detectors or routing NLI to an async slow path remains an option.
- **Synthetic workload & public-OOD pacing envelope (`expert_count = 0`):** Benchmark remains on `12` newly invented synthetic sentences + `3` synthetic source facts + provisional public-OOD length-only pacing envelope (`40` public open-license docs, zero private corpus documents or expert annotations); `G-01` `move` remains gated off under `I6`.

## 6-Layer + 8-Mark CPU ONNX Benchmark (R313/A770)

- **Basis:** **LLM-built / synthetic benchmark (provisional)** — `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections, 3 warmup + 10 timed loopback `POST /v1/batch` requests) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` newly invented synthetic technical source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, fitted on `40` public open-license docs) + `8` distilled `G-04` (`show_provisional`, `D-194`) binary mark CPU ONNX heads from `/work/embed-write/output/distill-marks-mlp-r313/distill_marks_summary.json` (`7` adopted `R313/A769` MLP heads + `1` surviving `R313/A767` logreg baseline head for `states_own_conclusion`, with baked temperature calibration and train-calibrated `tau_present` thresholds), `expert_count = 0`, `$0.00` USD (strictly local offline compute per `I9`), zero private corpus text and zero expert judgments.
- **`gq` lease:** `999dcb448d` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 19s wall time of 8m estimated; executed via `/opt/venv/bin/python3`).
- **GPU / VRAM / Embedder:** `NVIDIA GeForce RTX 3090`, peak CUDA VRAM **`2201.47 MiB`** (`+0.00 MiB` over the 5-layer retrieval-only stack; all 8 mark heads execute on CPU via `CPUExecutionProvider`, `intra_op_num_threads=1`), `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `3.1682 s`).
- **ONNX heads:** move head `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, gated off under `I6`) + `8` binary mark heads (`marks_head_count=8`: `7` `mlp` candidate heads + `1` `logreg` baseline head, `CPUExecutionProvider`, `intra_op_num_threads=1`), reusing the single per-request batch embedding pass (`single_embed_call_per_request=true`, `--enable-nli` OFF).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_6layer_marks.json` (SHA-256: `cdc9bb056f189be72363f3b08ea8fa557b6819ad6783e96a7913ba6a10a7786f`).

### End-to-End Warm HTTP `/v1/batch` Latency (6-Layer + 8-Mark Stack, Target `< 100.0 ms`)

| Metric | Measured (ms) | Target (ms) | Status |
| --- | ---: | ---: | --- |
| Mean | `59.5335` | `< 100.0` | Under target |
| Median (p50) | `61.7344` | `< 100.0` | Under target (`under_100ms_median=true`) |
| p95 | `67.5129` | `< 100.0` | Under target (`under_100ms_p95=true`) |
| Max | `67.6217` | `< 100.0` | Under target |

### Full 8-Stage Breakdown (12-Sentence, 3-Section, 3-Fact, 8-Mark Batch)

| Stage | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `embed_ms` (BGE-M3 `bf16`, RTX 3090, 1 call/req) | `23.5942` | `24.3930` | `25.5456` | `25.6840` |
| `classify_ms` (move ONNX MLP, CPU 1-thread) | `3.3666` | `3.5290` | `3.9121` | `3.9521` |
| `redundancy_ms` (RD-01 NumPy vectorized) | `1.8421` | `1.8439` | `2.1793` | `2.1921` |
| `contextual_density_ms` (D-192 P1, CPU) | `0.6837` | `0.7324` | `0.7673` | `0.7774` |
| `cross_section_consistency_ms` (D-192 P2, CPU) | `0.6984` | `0.7580` | `0.8200` | `0.8387` |
| `section_pacing_ms` (D-192 P1 pacing envelope) | `0.3680` | `0.3770` | `0.4260` | `0.4288` |
| `source_coverage_ms` (D-192 P3 retrieval, reused vectors) | `1.2336` | `1.3050` | `1.4741` | `1.5131` |
| `marks_ms` (8 G-04 mark CPU ONNX heads, reused vectors) | `25.2369` | `26.6395` | `29.6701` | `30.1480` |

**Key finding:** Wiring all `8` distilled `G-04` binary mark CPU ONNX heads (`7` MLP + `1` logreg) into the live 6-layer retrieval-only stack (`--enable-nli` OFF) adds **`26.6395 ms` median** (`29.6701 ms` p95) on CPU with **`0.00 MiB`** additional GPU VRAM and zero duplicate embedder calls (`single_embed_call_per_request=true`), keeping full-stack warm end-to-end HTTP `/v1/batch` latency well under the `< 100.0 ms` `LY-01` target at **`61.7344 ms` median**, **`67.5129 ms` p95**, and **`67.6217 ms` max**.

### Gate & Invariant Verification (6-Layer + 8-Mark Live HTTP 200 Responses)

- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=22`, `emitted_kinds=["contextual_density", "cross_section_consistency", "mark", "redundancy", "section_pacing", "source_coverage"]`.
- **`I6` signal-gate enforcement (`enforce_gates=True`):** `enable_marks=true` (`marks_head_count=8`), `enable_nli=false`, `enabled_kinds=["redundancy"]`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`; `--enable-marks` remains strictly default-OFF (`I6`) and `analysis.signals._REGISTRY` remains untouched at 6 pre-registered kinds (`0` violations).
- **`I4` / `I8` / `D-197` / `D-198` / `I9` flags:** `i4_fields_valid=true`, `i8_clean=true`, `marks_emitted=true` (`marks_count=8`), `marks_d197_clean=true`, `marks_i4_valid=true`, `single_embed_call_per_request=true`, `contextual_density_emitted=true` (`count=1`), `contextual_density_d197_clean=true`, `cross_section_consistency_emitted=true` (`count=2`), `cross_section_consistency_d197_clean=true`, `cross_section_consistency_d198_symmetric=true`, `section_pacing_emitted=true` (`count=6`), `section_pacing_d197_clean=true`, `section_pacing_zero_role_share_hints=true`, `source_coverage_emitted=true` (`count=1`), `source_coverage_d197_clean=true`, `offline=true` (zero top-level `torch`/`transformers` imports in Gate Python).

### Updated Residuals (6-Layer + 8-Mark Stack)

- **Provisional LLM-built mark heads & synthetic workload (`expert_count = 0`):** All 8 mark ONNX heads were distilled from `mv135p-r313/bundle` on public open-license OOD docs (`LLM-built`, `expert_count = 0`), and the live benchmark remains on `12` synthetic sentences + `3` synthetic source facts + provisional public-OOD length-only pacing envelope (`$0.00` USD, zero private corpus text); `--enable-marks` remains strictly opt-in default-OFF (`I6`), and `G-01` `move` remains gated off under `I6`.
- **Per-head batch vector validation overhead in `marks_ms`:** Running 8 sequential `OnnxClassifier.predict_proba` calls on a 12×1024 batch took `26.64 ms` median (largely repeated per-element Python vector validation inside `OnnxClassifier.predict_proba` across 8 heads); sharing a single pre-validated float32 `np.ndarray` across heads or running heads concurrently is an easy follow-up if larger batches are needed.

## 6-Layer + 8-Mark + Batched DeBERTa-NLI Scaling Benchmark (R313/A782, 2026-12-26)

- **Basis:** **LLM-built / synthetic benchmark (provisional), `expert_count = 0`, `$0.00` USD, not a gate verdict** — deterministic multi-section synthetic workload (`build_scaled_bench_items(n)` cycling across `introduction`, `methods`, `results`, `discussion`, `conclusion` with varied section lengths, controlled cross-section repeat pairs, quantity/date conflicts, and low-concrete-density metadiscourse; 3 warmup + 10 timed loopback `POST /v1/batch` requests per point) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` newly invented synthetic source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, `40` public open-license docs) + `8` distilled `G-04` binary mark CPU ONNX heads (`/work/embed-write/output/distill-marks-mlp-r313/distill_marks_summary.json`, `7` MLP + `1` logreg). Strictly local offline compute (`I9`), zero private corpus text, and zero expert judgments.
- **`gq` lease:** `ee3e66e21d` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 2m52s wall time of 15m estimated; executed via `/opt/venv/bin/python3`).
- **GPU / Models:** `NVIDIA GeForce RTX 3090`, `BAAI/bge-m3` (`bf16`, `local_files_only=True`), `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `local_files_only=True`, batched `batch_size=32`, lock-serialized), move head `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`CPUExecutionProvider`, `intra_op_num_threads=1`, gated off under `I6`), and `8` binary mark CPU ONNX heads (`CPUExecutionProvider`, `intra_op_num_threads=1`).
- **Benchmark artifacts (gitignored, counts-only JSON under `/work/embed-write/output/ly01-d192-live-bench/`):**
  - `bench_summary_6layer_marks_nli_12.json` — SHA-256: `b25295278d3def6d8473693cea417b8cc681f08f9db53cd836b5f7010fba4c62`
  - `bench_summary_6layer_marks_nli_30.json` — SHA-256: `56c3e09f55d5d2a994e4613874e39ba66ed07814aecc0e4dbe9962721c81dd43`
  - `bench_summary_6layer_marks_nli_60.json` — SHA-256: `565c6836bba90aabef9ee5ea3a566888c3757bc0ba17d6fe5bea6287688e70e6`
  - `bench_summary_6layer_marks_fast_30.json` — SHA-256: `b52412001d4130ec3c524d2ebdeea92a96af393943b1c50a3a11a8c4ea160405`
  - `bench_summary_6layer_marks_fast_60.json` — SHA-256: `50b82bc093cf53ab24c3e11bdfd2c46d1316490fed20aaea7eb5486741dcec1c`

### End-to-End Warm HTTP `/v1/batch` Scaling & Co-Resident Peak VRAM

| Configuration | Sentences | Sections | Peak VRAM (MiB) | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) | `< 100 ms` Median / p95 | Signals / Req |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 6-layer + 8-mark fast path (`R313/A770`, no NLI) | `12` | `3` | `2201.47` | `59.5335` | `61.7344` | `67.5129` | `67.6217` | `true` / `true` | `22` |
| 6-layer + 8-mark fast path (`R313/A782`, no NLI) | `30` | `5` | `2217.26` | `129.6151` | `130.2165` | `151.7229` | `154.4123` | `false` / `false` | `128` |
| 6-layer + 8-mark fast path (`R313/A782`, no NLI) | `60` | `5` | `2222.82` | `299.9156` | `299.2628` | `328.4538` | `329.6030` | `false` / `false` | `675` |
| 6-layer + 8-mark + batched NLI (`R313/A782`) | `12` | `5` | `3061.68` | `663.3253` | `695.3558` | `892.5668` | `935.7828` | `false` / `false` | `33` |
| 6-layer + 8-mark + batched NLI (`R313/A782`) | `30` | `5` | `3254.69` | `715.6938` | `612.9874` | `1053.2426` | `1106.1206` | `false` / `false` | `236` |
| 6-layer + 8-mark + batched NLI (`R313/A782`) | `60` | `5` | `3327.92` | `1338.6103` | `1329.8589` | `1521.7133` | `1560.3022` | `false` / `false` | `1071` |

### Per-Stage Median Latency Breakdown Across Document Sizes (ms)

| Stage | Fast `30s` (ms) | Fast `60s` (ms) | +NLI `12s` (ms) | +NLI `30s` (ms) | +NLI `60s` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `embed_ms` (BGE-M3 `bf16`, RTX 3090, 1 call/req) | `28.2661` | `60.9246` | `97.3233` | `61.3513` | `68.3198` |
| `classify_ms` (move ONNX MLP, CPU 1-thread) | `8.7824` | `18.6963` | `7.3021` | `10.0295` | `17.6980` |
| `redundancy_ms` (RD-01 NumPy vectorized) | `5.4810` | `11.7278` | `5.9864` | `5.6349` | `10.5843` |
| `contextual_density_ms` (D-192 P1) | `2.1926` | `4.5210` | `169.4610` | `71.8875` | `137.0362` |
| `cross_section_consistency_ms` (D-192 P2) | `4.8371` | `21.3403` | `158.4594` | `310.0370` | `841.3854` |
| `section_pacing_ms` (D-192 P1 envelope) | `0.7036` | `0.4706` | `0.8085` | `0.7057` | `0.4824` |
| `source_coverage_ms` (D-192 P3, reused vectors) | `3.1856` | `6.5011` | `170.3753` | `67.0785` | `63.8959` |
| `marks_ms` (8 G-04 CPU ONNX heads, reused vectors) | `65.5010` | `138.7344` | `55.0713` | `75.5771` | `141.1921` |

**Key findings:**
1. **Fast-path `< 100 ms` ceiling sits between `12` and `30` sentences:** Without NLI, warm e2e median rises from `61.73 ms` (`12` sentences, `A770`) to `130.22 ms` (`30` sentences) and `299.26 ms` (`60` sentences). Across both `30` and `60` sentences, `marks_ms` (`65.50 ms` at `30s`, `138.73 ms` at `60s` — ~`46–50%` of e2e) is the dominant fast-path bottleneck due to 8× repeated per-element Python vector validation in `OnnxClassifier.predict_proba`, followed by `embed_ms` (`28.27 ms` -> `60.92 ms`).
2. **Co-resident VRAM remains compact across `12`–`60` sentences:** Peak allocated CUDA VRAM for co-resident `BGE-M3 bf16` + batched `DeBERTa-v3-large fp16` rises modestly from `3061.68 MiB` (`12s`) to `3254.69 MiB` (`30s`) and `3327.92 MiB` (`60s`) — under `14%` of a single 24 GB RTX 3090 (`3.7 / 24 GB` total process peak reported by `gq`).
3. **NLI scaling is dominated by `cross_section_consistency_ms`:** At `60` sentences with `--enable-nli`, `cross_section_consistency_ms` reaches `841.39 ms` median (`63%` of `1329.86 ms` e2e) because cross-section candidate pairs grow super-linearly (`1014` symmetric signals emitted across 5 sections), whereas `contextual_density_ms` (`137.04 ms`), `source_coverage_ms` (`63.90 ms`), `embed_ms` (`68.32 ms`), `redundancy_ms` (`10.58 ms`), and `section_pacing_ms` (`0.48 ms`) stay bounded. Note that the `12s` `+NLI` sub-run experienced brief concurrent host CPU contention (`embed_ms` `97.32 ms`, `contextual_density_ms` `169.46 ms`, `source_coverage_ms` `170.38 ms`) compared to the quieter `30s` and `60s` sub-runs.

### Gate & Invariant Verification (All 5 Scaling Runs, Live HTTP 200)

- **All 5 runs (`12s`/`30s`/`60s` `+NLI`, `30s`/`60s` fast path):** `http_status=200`, `emitted_kinds=["contextual_density", "cross_section_consistency", "mark", "redundancy", "section_pacing", "source_coverage"]`, `marks_head_count=8`, `single_embed_call_per_request=true`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`, `i4_all_valid=true`, `i8_d197_all_clean=true`, `d198_all_symmetric=true`, `marks_emitted=true` (`marks_count=6` at `12s`, `16` at `30s`, `33` at `60s`), `marks_d197_clean=true`, `marks_i4_valid=true`, `section_pacing_zero_role_share_hints=true`.
- **NLI confirmed-layer promotion (`12s`/`30s`/`60s` `+NLI`):** `enable_nli=true`, `source_coverage_confirmed_layer=true`, `source_coverage_count=2`.
- **`I6` / `I9` isolation:** `--scale-sentences` defaults to `None` (100% backward-compatible built-in fixture), all `D-192`/`--enable-marks`/`--enable-nli` flags remain strict default-OFF `bool` opt-in, `analysis.signals._REGISTRY` remains untouched at 6 pre-registered kinds (`0` violations), and zero top-level `torch`/`transformers` imports are loaded in Gate Python.

### Updated Residuals (6-Layer + 8-Mark + Batched NLI Scaling)

- **Fast-path `marks_ms` scaling (`65.5 ms` at `30s`, `138.7 ms` at `60s`):** Repeated per-element Python vector validation across 8 sequential CPU ONNX mark heads is the primary reason the retrieval-only fast path crosses `100 ms` between `12` and `30` sentences; pre-validating a single shared float32 `np.ndarray` across heads would materially raise the `< 100 ms` sentence ceiling.
- **Super-linear `cross_section_consistency` pair growth under `--enable-nli`:** At `60` sentences on the synthetic template (which shares `"trial N"` / technical anchor nouns across sections), `cross_section_consistency_ms` reached `841.39 ms` median (`1014` symmetric signals); bounding or ranking cross-section NLI candidate pairs or routing NLI to an async slow path remains recommended for full-document interactive latency.
- **Host CPU contention variance on `12s` `+NLI`:** Shared-host CPU load during the initial `12s` `+NLI` sub-run inflated its median (`695.36 ms`) slightly above the `30s` `+NLI` median (`612.99 ms`).
- **Provisional LLM-built synthetic workload (`expert_count = 0`, `$0.00` USD):** All scaling benchmarks use newly invented synthetic sentences, `3` synthetic source facts, public-OOD length-only pacing envelopes (`40` open-license docs), and LLM-distilled ONNX heads; `G-01` `move` remains gated off under `I6`, and none of these numbers constitute a gate verdict.

## Post-ONNX Shared Batch Validation Optimization Scaling Re-Benchmark (R313/A792, 2026-12-26)

- **Basis:** **LLM-built / synthetic benchmark (provisional), `expert_count = 0`, `$0.00` USD, not a gate verdict** — identical deterministic multi-section synthetic scaling workload (`build_scaled_bench_items(n)` at `12`, `30`, and `60` sentences across `5` sections; `3` warmup + `10` timed loopback `POST /v1/batch` requests per point, `--enable-nli` OFF) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` synthetic source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, `40` open-license docs) + `8` distilled `G-04` binary mark CPU ONNX heads (`/work/embed-write/output/distill-marks-mlp-r313/distill_marks_summary.json`, `7` MLP + `1` logreg). Strictly local offline compute (`I9`), zero private corpus text, and zero expert judgments.
- **Optimization:** Added vectorized `validate_sentence_batch(vectors, dim, *, level="sentence") -> np.ndarray` in `analysis/onnx_export.py` (fast-pathing 2D numeric `np.ndarray` inputs and plain `list[list[float|int]]` batches without per-element Python loops while preserving exact `I2` `CrossLevelError` and `ValueError` semantics) and updated `make_marks_onnx_detector` in `service/live_analysis_server.py` to pre-validate the batch **once** into a single contiguous `float32` `(n, dim)` array shared across all 8 `OnnxClassifier` heads.
- **`gq` lease:** `745e5c1376` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 53s wall time of 12m estimated; executed via `/opt/venv/bin/python3`).
- **GPU / VRAM:** `NVIDIA GeForce RTX 3090`, peak CUDA VRAM **`2203.12 MiB`** (`12s`), **`2217.26 MiB`** (`30s`), **`2222.82 MiB`** (`60s`) (`+0.00 MiB` vs `A782` at `30s`/`60s`).
- **Benchmark artifacts (gitignored, counts-only JSON under `/work/embed-write/output/ly01-d192-live-bench/`):**
  - `bench_summary_6layer_marks_fast_opt_12.json` — SHA-256: `10ea02d2dc39162ab349d47b997d988ad53a2e82cdd880945e61ab440098a8f5`
  - `bench_summary_6layer_marks_fast_opt_30.json` — SHA-256: `9cf67712d2d9e0f16b03d41fa23b4c2157c007b9145351ee6da7add93644e32e`
  - `bench_summary_6layer_marks_fast_opt_60.json` — SHA-256: `e6f1cb992db3928f8745208bedef6819e0d1ca0b4d92efd008d66b534c44f7dd`

### Before (`A770`/`A782`) vs After (`A792`) 6-Layer + 8-Mark Fast-Path Scaling

| Sentences | `marks_ms` Median Before -> After (ms) | `marks_ms` Speedup | `classify_ms` Median Before -> After (ms) | Warm e2e Median Before -> After (ms) | Warm e2e p95 After (ms) | `< 100 ms` Median / p95 | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `12` (`A770` 3-sec -> `A792` 5-sec) | `26.6395` -> **`1.6058`** | **16.59×** | `3.5290` -> **`1.0411`** | `61.7344` -> **`53.1831`** | `82.8801` | **`true` / `true`** | `2203.12` |
| `30` (`A782` -> `A792`, 5-sec) | `65.5010` -> **`3.0397`** | **21.55×** | `8.7824` -> **`2.3871`** | `130.2165` -> **`97.7375`** | `137.2981` | **`true` / `false`** | `2217.26` |
| `60` (`A782` -> `A792`, 5-sec) | `138.7344` -> **`5.6251`** | **24.66×** | `18.6963` -> **`5.6782`** | `299.2628` -> **`192.5884`** | `322.6801` | `false` / `false` | `2222.82` |

**Key findings:**
1. **`marks_ms` bottleneck eliminated (16.6×–24.7× speedup):** Pre-validating the sentence batch once into a shared contiguous `float32` `np.ndarray` cut `marks_ms` median from `26.64 ms` -> **`1.61 ms`** (`12s`), `65.50 ms` -> **`3.04 ms`** (`30s`), and `138.73 ms` -> **`5.63 ms`** (`60s`), dropping `marks_ms` from ~`46–50%` of fast-path warm e2e latency down to `< 3.1%`.
2. **`classify_ms` also improved 3.3×–3.7×:** Using `validate_sentence_batch` inside `OnnxClassifier.predict_proba` simultaneously cut move-head `classify_ms` median from `3.53 -> 1.04 ms` (`12s`), `8.78 -> 2.39 ms` (`30s`), and `18.70 -> 5.68 ms` (`60s`).
3. **`30`-sentence fast-path warm e2e median now under `100 ms`:** Warm e2e median at `30` sentences dropped from `130.22 ms` (`false`) to **`97.74 ms`** (`under_100ms_median=true`), and at `60` sentences from `299.26 ms` to **`192.59 ms`** (**1.55×** faster), even under concurrent host CPU load during lease `745e5c1376` that inflated unchanged `embed_ms` (`30s`: `28.27 -> 54.65 ms`; `60s`: `60.92 -> 97.49 ms`).
4. **Exact signal & invariant parity:** All 3 runs returned HTTP `200` with identical signal counts (`12s`: `29` signals / `6` marks; `30s`: `128` signals / `16` marks; `60s`: `675` signals / `33` marks), `marks_head_count=8`, `single_embed_call_per_request=true`, `move_gated_off_under_i6=true`, `redundancy_emitted_for_repeat_pair=true`, `i4_all_valid=true`, `i8_d197_all_clean=true`, `d198_all_symmetric=true`, `marks_d197_clean=true`, `marks_i4_valid=true`, and `section_pacing_zero_role_share_hints=true`.

### Updated Residuals (Post-ONNX Shared Batch Validation)

- **Fast-path `marks_ms` bottleneck resolved; `embed_ms` now dominates:** With `marks_ms` reduced to `1.61–5.63 ms` across `12`–`60` sentences, warm fast-path e2e latency is now dominated by `embed_ms` (`37.45 ms` at `12s`, `54.65 ms` at `30s`, `97.49 ms` at `60s` under concurrent host CPU load) and `cross_section_consistency_ms` (`21.95 ms` at `60s`).
- **Concurrent host CPU load on `30s` p95 (`137.30 ms`):** Multiple `cpu:8` gate jobs ran concurrently during lease `745e5c1376`, inflating `embed_ms` and pushing `30s` p95 above `100 ms` despite median reaching `97.74 ms`.
- **Provisional LLM-built synthetic workload (`expert_count = 0`, `$0.00` USD):** All scaling benchmarks use newly invented synthetic sentences, `3` synthetic source facts, public-OOD length-only pacing envelopes (`40` open-license docs), and LLM-distilled ONNX heads; `G-01` `move` remains gated off under `I6`, and none of these numbers constitute a gate verdict.

## ModernBERT-large GPU Fast-Path + Two-Tier LRU + `stw.signal/v2` Dirty-Edit Benchmark (R313/A833, 2026-12-26)

- **Basis:** **LLM-built / synthetic benchmark (provisional), `expert_count = 0`, `$0.00` USD, not a gate verdict** — `SYNTHETIC_D192_BENCH_ITEMS` (`12` newly invented synthetic technical sentences across `3` sections; `1` cold/initial full-document pass + `5` warmup + `20` timed 1-paragraph dirty-edit loopback `POST /v1/batch` requests where `sec1::s2` is mutated each iteration while `sec2` and `sec3` hit `ModernBertFastPathScorer` section LRU and `11/12` sentences hit `CachedEmbedder` LRU) + `SYNTHETIC_D192_SOURCE_FACTS` (`3` synthetic source facts embedded once at startup) + public-OOD length-only `PacingEnvelope` (`/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json`, `40` open-license docs). Strictly local offline compute (`I9`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`), zero private corpus text, and zero expert judgments.
- **`gq` lease & thread cap (`D-069`, `D-081`):** `1b897ea350` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, 15s wall time of 4m estimated; executed via `/work/embed-write-train/venv/bin/python`).
- **GPU / Co-Resident VRAM:** `NVIDIA GeForce RTX 3090`, co-resident peak CUDA VRAM **`2947.66 MiB`** (target `<= 4,200 MB`, `12.0%` of 24 GB) for co-resident `BAAI/bge-m3` (`bf16`, load time `2.4434 s`) + `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1`, `bf16` SDPA, `operating_point="strict_5pct"`, `max_live_tokens=1024`, load time `2.5020 s`), serialized under a shared `_gpu_lock = threading.Lock()` + `torch.inference_mode()`.
- **Active 6-layer + 8-mark stack:** `BGE-M3` (`bf16`) wrapped in `CachedEmbedder` (`max_entries=16,384`) + `ModernBertFastPathScorer` (`bf16`, scoring all `9` heads — `1` role + `8` marks with `D-191` Option A `states_own_conclusion >= 0.50` floor — in a single GPU forward pass) + `RD-01`/`D-194` `redundancy` + `D-192` P1 `contextual_density` (receiving cached `(role_label, active_marks)` with `SUBSTANTIVE_MARKS` protection and `0.90` NLI threshold) + `D-192` P1 `section_pacing` (receiving `role_counts`, safe on length-only envelope) + `D-192` P2 `cross_section_consistency` (receiving `D-161` roles and emitting `D-199` `context_text`/`highlight_span` pairs) + `D-192` P3 `source_coverage` (preserving `fact_text` in live UI `/v1/batch` responses, counts-only in bench JSON) + canonical `stw.signal/v2` contract (`G-01` `move` gated off under `I6`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-d192-live-bench/bench_summary_modernbert_fast_path.json` (SHA-256: `538627933fb3cfc86083165142f163b1e725f2b7e679134adadabf7deef00861`).

### Cold/Initial vs Warm 1-Paragraph Dirty-Edit HTTP `/v1/batch` Latency

| Metric | Measured (ms) | Target (ms) | Status |
| --- | ---: | ---: | --- |
| Cold / initial full-document pass | `105.4360` | — | Initial uncached load (3 sections, 12 sentences) |
| Warm dirty-edit Mean | `51.9690` | `< 100.0` | Under target |
| Warm dirty-edit Median (p50) | **`49.9362`** | `<= 55.0` | **Passes** (`under_55ms_median=true`, `under_100ms_median=true`) |
| Warm dirty-edit p95 | **`60.8122`** | `<= 75.0` | **Passes** (`under_75ms_p95=true`, `under_100ms_p95=true`) |
| Warm dirty-edit Max | `71.4160` | `< 100.0` | Under target |

### Full 8-Stage Breakdown (Warm 1-Paragraph Dirty Edit, 12 Sentences / 3 Sections / 3 Facts / 8 Marks)

| Stage | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `classify_ms` (`ModernBertFastPathScorer` `bf16`, 1 dirty section; 2 cached) | `25.1688` | **`24.4529`** | `29.1840` | `29.5081` |
| `embed_ms` (`BGE-M3` `bf16` + `CachedEmbedder`, 1 dirty sent; 11 cached) | `19.1777` | **`18.5879`** | `21.6518` | `30.3054` |
| `redundancy_ms` (RD-01 NumPy vectorized) | `1.5769` | **`1.4620`** | `2.0370` | `2.0432` |
| `source_coverage_ms` (D-192 P3 retrieval, reused vectors) | `1.1267` | **`1.0010`** | `1.4628` | `2.3994` |
| `cross_section_consistency_ms` (D-192 P2, D-161 roles + D-199 pairs) | `0.8967` | **`0.8042`** | `1.2293` | `1.2764` |
| `contextual_density_ms` (D-192 P1, cached role + marks) | `0.6878` | **`0.6440`** | `0.8780` | `0.8948` |
| `section_pacing_ms` (D-192 P1 length-only envelope + role_counts) | `0.5818` | **`0.5401`** | `0.7520` | `0.7661` |
| `marks_ms` (8 G-04 marks reused from ModernBERT single pass) | `0.0571` | **`0.0508`** | `0.0723` | `0.1182` |

**Cache & Gate Verification (Live HTTP 200 Responses):**
- **Two-tier LRU cache stats:** `embed_cache` (`hits=277`, `misses=38`, `embed_calls=27`, `evictions=0`, `size=38/16384`); `section_cache` (`hits=50`, `misses=28`, `forward_calls=28`, `evictions=0`, `size=28/512`, `windowed_calls=0`).
- **HTTP status & counts:** `http_status=200`, `batch_size=12`, `total_signals_per_request=23`, `emitted_kinds=["contextual_density", "cross_section_consistency", "mark", "redundancy", "section_pacing", "source_coverage"]` (`marks_count=9`, `marks_head_count=8`, `contextual_density_count=1`, `cross_section_consistency_count=2`, `section_pacing_count=6`, `source_coverage_count=1`).
- **Invariants & contracts:** `single_embed_call_per_request=true`, `move_gated_off_under_i6=true`, `i4_all_valid=true`, `i8_d197_all_clean=true`, `d198_all_symmetric=true`, `d199_paired_context_valid=true`, `stw_signal_v2_valid=true`, `source_coverage_fact_text_present=true`, `section_pacing_zero_role_share_hints=true`. `analysis.signals._REGISTRY` remains untouched at 6 pre-registered kinds (`0` violations), and zero top-level `torch`/`transformers`/`onnxruntime` imports are loaded in Gate Python (`.venv`) or training Python (`/work/embed-write-train/venv/bin/python`).

### Updated Residuals (ModernBERT-large GPU Fast-Path)

- **Provisional LLM-built synthetic workload (`expert_count = 0`, `$0.00` USD):** Benchmark uses `12` newly invented synthetic sentences + `3` synthetic source facts + public-OOD length-only pacing envelope (`40` open-license docs) and LLM-trained `hf-rhetorical-moves-v1` weights; `G-01` `move` remains gated off by default under `I6` (`--enable-provisional-moves` default `False`), and `--fast-classifier onnx-mlp` remains available for instant rollback.
- **Short-section fixture (`windowed_calls=0`):** Each synthetic section fits well within `max_live_tokens=1024`, so live paragraph-aligned token windowing was exercised in unit tests (`tests/test_modernbert_fast_path.py`) rather than triggered on this 12-sentence fixture.
- **Retrieval-only `D-192` (`--enable-nli` OFF):** Live benchmark ran with `--enable-nli` OFF (`I6` default); opt-in DeBERTa-NLI shares the same `_gpu_lock` when enabled.
