# IR-04: 100,000-Word Fast-Path Keystroke Latency Benchmark

## Basis & Scope

- **Basis:** synthetic 100,000-word technical report, local ModernBERT-base + synthetic linear head, no corpus text, no G-03/G-04 quality verdict.
- **What was measured:** warm end-to-end keystroke-to-updated-fast-layer-signal latency (`p50` and `p95`) after a single-sentence edit on a pre-populated >= 100,000-word document using the live independent 1-sentence embedding architecture recommended by `IR-03`:
  1. Re-segment the edited paragraph via `service.segcache.SegmentationCache` (`service.segment.segment_sentences`, cache miss on edited block hash) and compute the `IR-02` ancestor-only `dirty_set` on the full document `Hierarchy`.
  2. Independently embed the edited sentence (`LevelVector(Level.SENTENCE, ...)`, invariant I2) with local `ModernBERT-base` (`local_files_only=True`, invariant I9) and persist to the 100k-word LMDB `service.vector_store.VectorStore`.
  3. Run `analysis.fast_path.FastPath.on_dirty` with a deterministic synthetic linear classifier head, update `analysis.reconcile_layers.LayerReconciler`, and filter visible signals via `analysis.visibility.VisibilityPolicy` (using a caller-supplied flag map; default I6 flags remain off).
- **Budget reference:** `docs/todo-02-embedding.md` acceptance criterion — warm recompute after a one-sentence edit returns fast-layer signals in under **100 ms** (`docs/architecture.md` §5.3 / §5.5).

## Environment, Hardware & Model Digests

| Field | GPU Run (`cuda`) | CPU Run (`cpu`) |
| --- | --- | --- |
| Lease ID (`gq`) | `19b371f1a8` | `7e4c186946` |
| Raw JSON SHA-256 | `e5102589c2a6b5096f1fe3c9a4c23dd2521d694d007d8b75d21892af21921aeb` | `b3241e8a00df65a0361abbd2ce49a44a9ad64fddb75b351c6a00870d9c05ccb7` |
| Device | `NVIDIA GeForce RTX 3090` | `CPU` |
| Precision | `bfloat16 autocast` | `float32` |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.15.0+cu132` | `3.12.3` / `2.15.0+cu132` |
| Thread caps (BLAS/OMP/MKL) | `2` / `2` / `2` | `2` / `2` / `2` |
| Warmup / Timed edits | `5` / `30` | `5` / `30` |
| Seed | `20261215` | `20261215` |
| Peak RSS (MB) | `1495.80` | `1278.03` |
| Peak PyTorch VRAM (MB) | `600.28` | `n/a` |

**Model directory:** `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (dims = `768`, max_length = `512`, classifier = `ir04-synthetic-linear-head-v1`)

| Model File | SHA-256 |
| --- | --- |
| `config.json` | `1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f` |
| `model.safetensors` | `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9` |
| `special_tokens_map.json` | `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049` |
| `tokenizer.json` | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `tokenizer_config.json` | `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2` |

## Synthetic Document & Store Scale

| Metric | GPU Run | CPU Run |
| --- | ---: | ---: |
| Target words | 100,000 | 100,000 |
| Actual word count | 100,013 | 100,013 |
| Sections | 131 | 131 |
| Paragraphs (blocks) | 656 | 656 |
| Sentences | 4,302 | 4,302 |
| `Hierarchy` nodes (`IR-02`) | 5,089 | 5,089 |
| LMDB entries (before / after) | 4,302 / 4,337 | 4,302 / 4,337 |
| LMDB encoded payload bytes (after) | 27,249,371 | 27,249,371 |
| `SegmentationCache` entries | 691 | 691 |
| Pre-populate mode / time (ms) | `deterministic_unit_vectors` / 15216.46 | `deterministic_unit_vectors` / 15238.18 |

## Warm Fast-Path Latency Breakdown (1-Sentence Edit on 100k-Word Document)

### GPU (`NVIDIA GeForce RTX 3090`, `bfloat16 autocast`)

| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 4.95 | 6.60 | 3.61 | 5.07 | 7.04 |
| 2. Embed + LMDB persist (`ModernBERT-base` 1-sent + `VectorStore.put`) | 19.01 | 22.84 | 17.09 | 19.78 | 23.96 |
| 3. Classify + Reconcile + Filter (`FastPath` + `LayerReconciler`) | 0.47 | 0.69 | 0.43 | 0.50 | 0.84 |
| **Total (keystroke -> updated fast-layer signal)** | 25.09 | 28.11 | 21.85 | 25.36 | 29.59 |

### CPU (`float32`, 2 math threads)

| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 5.19 | 7.34 | 3.40 | 5.45 | 9.72 |
| 2. Embed + LMDB persist (`ModernBERT-base` 1-sent + `VectorStore.put`) | 120.29 | 132.88 | 87.73 | 115.85 | 138.80 |
| 3. Classify + Reconcile + Filter (`FastPath` + `LayerReconciler`) | 0.49 | 0.71 | 0.42 | 0.54 | 0.76 |
| **Total (keystroke -> updated fast-layer signal)** | 125.36 | 138.67 | 92.27 | 121.84 | 145.78 |

## Budget Comparison (< 100 ms Warm Fast-Path Target)

| Tier | Total p50 (ms) | Total p95 (ms) | p50 vs 100 ms | p95 vs 100 ms | Peak RSS (MB) | Peak VRAM (MB) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: |
| GPU (`NVIDIA GeForce RTX 3090`) | 25.09 | 28.11 | PASS (< 100 ms) | PASS (< 100 ms) | 1495.80 | 600.28 |
| CPU (`float32`, 2 threads) | 125.36 | 138.67 | OVER (>= 100 ms) | OVER (>= 100 ms) | 1278.03 | n/a |

## Production Fast Stack (`G-03` `BAAI/bge-m3` + `MV-135p` `ModernBERT-large` Serve Bundle)

- **Basis:** synthetic 100,000-word technical report (`seed=20261215`, identical document to baseline), local `BAAI/bge-m3` (`1024`-dim `[CLS]` L2-normalized independent sentence embeddings, `D-193` / `G-03` passed) + local `mv135p-r313` `ModernBERT-large` serve bundle (`analysis.bundle_fast_path.make_bundle_fast_path_classifier`, `D-191` Option A override), zero private corpus text, not a gate pass, default signal flags remain off per invariant I6.

### Environment, Models & Combined Resource Usage

| Field | Value |
| --- | --- |
| Lease ID (`gq`) | `9d7846b4df` |
| Raw JSON SHA-256 | `233098afe6bf21d81bae8f6274e6b958921c7039327576c5f40b56c9285ae67c` |
| Device / Precision | `NVIDIA GeForce RTX 3090` / `bfloat16 autocast` |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.15.0+cu132` |
| Thread caps (BLAS/OMP/MKL) | `4` / `4` / `4` |
| Warmup / Timed edits | `5` / `30` |
| Embedder | `BAAI/bge-m3` (pooling=`cls`, dims=`1024`, max_length=`512`) |
| Fast classifier | `mv135p-r313-bundle` (`bundle_sha256=0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`) |
| Calibration / D-191 overrides | `T_role=1.7188`, `tau_role=0.7302`, overrides: `states_own_conclusion=0.5` |
| Model load time (embedder / classifier / total) | `4.91 s` / `24.16 s` / `29.07 s` |
| Combined Peak PyTorch VRAM (MB) | `3691.37` |
| Peak RSS (MB) | `4215.29` |
| Document / LMDB scale | `100,013` words, `4,302` sentences, LMDB `4,302` -> `4,337` (`36,239,972` bytes) |

### Stage Breakdown (`NVIDIA GeForce RTX 3090`, `bfloat16 autocast`)

| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 5.69 | 8.55 | 3.36 | 5.84 | 9.65 |
| 2. Embed + LMDB persist (`BAAI/bge-m3` 1-sent `[CLS]` + `VectorStore.put`) | 26.14 | 32.37 | 20.35 | 26.82 | 49.13 |
| 3. Classify + Reconcile + Filter (`mv135p-r313-bundle` via `make_bundle_fast_path_classifier` + `LayerReconciler`) | 27.12 | 31.16 | 22.04 | 27.41 | 31.56 |
| **Total (keystroke -> updated fast-layer signal)** | 59.91 | 68.00 | 50.12 | 60.07 | 81.18 |

### Production Stack vs < 100 ms Target

| Stack | Total p50 (ms) | Total p95 (ms) | Total max (ms) | p50 vs 100 ms | p95 vs 100 ms | Target (`passes_100ms_target`) | Combined Peak VRAM (MB) |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `BAAI/bge-m3` + `mv135p` bundle (`NVIDIA GeForce RTX 3090`, `bfloat16 autocast`) | 59.91 | 68.00 | 81.18 | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | 3691.37 |

## Residuals & Open Items

- Both benchmark sections use synthetic 100,000-word technical-report prose (zero private corpus documents or stored labels) and are **not** gate verdicts; default signal flags remain off per invariant I6.
- Initial LMDB store pre-population uses deterministic unit vectors of identical dimension (`dims`) to establish realistic 100,000-word LMDB, `SegmentationCache`, `Hierarchy`, and `LayerReconciler` state; every warmup and timed edit runs the real encoder, LMDB `put`, classifier (`LinearMoveClassifier` in baseline; `mv135p-r313` `ModernBERT-large` serve bundle via `make_bundle_fast_path_classifier` in the production fast stack), reconciler, and visibility filter.
- Editor IPC / UI rendering overhead and any post-`G-04` classifier changes remain untested until wired into the live editor.
- `IR-04` remains `partial` until `G-04` passes and the production fast stack is wired in the live editor.
