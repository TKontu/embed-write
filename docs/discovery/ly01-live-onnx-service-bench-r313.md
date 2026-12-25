# LY-01 Live BGE-M3 + ONNX + D-194 Repetition Analysis Server — RTX 3090 Loopback Benchmark (R313/A741)

- **Round / Assignment:** R313 / A741 (`LY-01-live-onnx-service`)
- **Basis:** **LLM-built / synthetic benchmark (provisional)** — newly invented synthetic multi-section technical sentences (3 sections, 9 sentences, 1 intentional cross-section repeated sentence pair); zero private corpus text and zero expert judgments.
- **Cost:** `$0.00` USD (strictly local offline compute, invariant `I9`).
- **Benchmark artifact (gitignored, counts-only JSON):** `/work/embed-write/output/ly01-live-bench/bench_summary.json`

## 1. Architecture Wired

`service/live_analysis_server.py` connects the merged `TwoLayerAnalysisHandler` / `create_analysis_service` (`service/analysis_handler.py`) to three live offline components over loopback-only HTTP (`127.0.0.1`, `I9`):

1. **Sentence embedder (`make_bge_m3_embedder`):** `BAAI/bge-m3` (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `bf16` autocast on CUDA / `fp32` on CPU, CLS pooling + L2 normalization matching `analysis/live_distill._embed_bge_m3_cuda`, lazy-imported `torch`/`transformers` inside the factory body so Gate Python loads without `torch`). Also provides `make_hash_stub_embedder` for deterministic zero-GPU tests and offline smoke runs.
2. **Provisional move classifier (`make_onnx_move_classifier`):** `analysis.onnx_export.OnnxClassifier.load(..., intra_op_num_threads=1)` (`CPUExecutionProvider`, offline `I9`) serving `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (distilled 9-class MLP with temperature calibration, 1024-dim input).
3. **Objective paired repetition detector (`make_objective_redundancy_detector`):** `analysis.redundancy.redundant_pairs` (`RD-01`) enforcing **D-194** — surfaces both sides of cross-section non-adjacent repeated pairs objectively (`{"other_node_id", "similarity", "section_a", "section_b"}`) without judging intentionality vs redundancy.

CLI entrypoint: `python3 -m service.live_analysis_server {serve|bench}` — ready for `editor/demo/server.js --analysis-url ...` (`A738`, PR #1820).

## 2. Live RTX 3090 Loopback Benchmark (`POST /v1/batch`)

- **`gq` lease:** `9bad6c7346` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, 1m used of 5m estimated)
- **GPU:** `NVIDIA GeForce RTX 3090`
- **Embedder:** `BAAI/bge-m3` (`bf16`, `local_files_only=True`, load time `4.9559 s`, peak CUDA VRAM **`2188.27 MiB`**)
- **ONNX head:** `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (`mlp`, 1024-dim, 9 labels, `temperature` calibrator, `CPUExecutionProvider`, `intra_op_num_threads=1`)
- **Workload:** 5 warmup + 20 timed loopback HTTP `POST /v1/batch` requests over 9 synthetic sentences across 3 sections (1 intentional cross-section repeat pair).

### End-to-End Warm HTTP `/v1/batch` Latency (Target `< 100.0 ms`)

| Metric | Measured (ms) | Target (ms) | Status |
| --- | ---: | ---: | --- |
| Mean | `62.2013` | `< 100.0` | Pass |
| Median (p50) | `61.7898` | `< 100.0` | **Pass** (`under_100ms_median=true`) |
| p95 | `69.7156` | `< 100.0` | **Pass** (`under_100ms_p95=true`) |
| Max | `75.5800` | `< 100.0` | Pass |

### Stage Breakdown (Per 9-Sentence Batch)

| Stage | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `embed_ms` (`BAAI/bge-m3`, RTX 3090 `bf16`) | `25.1560` | `24.7139` | `28.5290` | `31.5748` |
| `classify_ms` (`OnnxClassifier`, CPU 1-thread) | `2.9817` | `3.0196` | `3.3169` | `3.3798` |
| `redundancy_ms` (`RD-01` pure-Python cosine) | `31.9179` | `32.2871` | `34.9921` | `43.7021` |

*(Observation: `RD-01` pure-Python cosine accounts for ~52% of warm batch latency on 9×1024-dim vectors, while `OnnxClassifier` is ~3.0 ms and `BAAI/bge-m3` is ~24.7 ms. Even with pure-Python `RD-01`, warm p95 is `69.72 ms` — well inside the `100 ms` LY-01 budget.)*

## 3. Gate & Invariant Verification (Live HTTP 200 Responses)

- **HTTP status:** `200` on all warmup and timed requests (`batch_size=9`, `total_signals_per_request=2`).
- **`I6` signal-gate enforcement (`enforce_gates=True`):**
  - `enabled_kinds`: `["redundancy"]` (`G-04` passed).
  - `redundancy_emitted_for_repeat_pair`: `true` — symmetric paired provisional `redundancy` signals emitted for the cross-section repeated sentence pair (`D-194`).
  - `move_gated_off_under_i6`: `true` — `move` signals were classified by `OnnxClassifier` on the fast path but suppressed from emission because `G-01` is pending.
- **`I4` provenance:** `i4_fields_valid=true` (`confidence` in `[0, 1]`, non-empty `method_ref`, `layer="provisional"`).
- **`I8` naming hygiene:** `i8_clean=true` (zero banned quality/coherence/score words in any signal or summary payload).
- **`I9` offline & isolation:** `local_files_only=True`, loopback `127.0.0.1` only, zero top-level `torch`/`transformers` imports verified in Gate Python.

## 4. Verification Summary

- Targeted unit tests (`tests/test_live_analysis_server.py`): 10/10 passed in Gate Python (TDD red confirmed prior to implementation).
- Signal gates (`python -m analysis.signal_gates`): `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit 0).
- Full Python gate (`gq` lease `2eb31b1c4b`, `cpu:8`, `OPENBLAS/OMP/MKL_NUM_THREADS=8`, child math threads 1): `Ran 8884 tests in 644.0 s, skipped=64: OK` (471 files, 0 failures, 0 errors, peak child RSS 2076 MiB).

## 5. Residuals

- Benchmark used newly invented synthetic sentences (9 sentences / 3 sections), not real corpus documents or expert annotations; larger batches will increase pure-Python `RD-01` O(n²·d) latency.
- `move` remains gated off by default under `I6` until `G-01` passes.
