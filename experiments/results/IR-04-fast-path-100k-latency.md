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

## Distilled ONNX Fast Stack (`G-03` `BAAI/bge-m3` + `DS-03`/`PT-05` `r313-mlp-candidate.onnx`) & 100k-Word `RD-01` Scale

- **Basis:** synthetic 100,013-word technical report (`seed=20261215`, zero private corpus text), LLM-built provisional distilled ONNX head (`r313-mlp-candidate.onnx`, `expert_count=0`, `$0.00` USD), not a gate verdict, default signal flags remain off per invariant I6.

### Environment, Models & Resource Usage

| Field | Value |
| --- | --- |
| Lease ID (`gq`) | `905e1ad390` |
| Raw JSON SHA-256 | `f6831d146f384b9b292c6e652e957c28a9c1af782397a0fc24c22dbeab6b19cf` |
| Device / Precision | `NVIDIA GeForce RTX 3090` / `bfloat16 autocast` |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.11.0+cu128` |
| Thread caps (BLAS/OMP/MKL) | `4` / `4` / `4` |
| Warmup / Timed edits | `5` / `30` |
| Embedder | `BAAI/bge-m3` (pooling=`cls`, dims=`1024`, max_length=`512`, `pytorch_model.bin=b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`) |
| Distilled ONNX classifier | `r313-mlp-candidate.onnx` (type=`mlp`, CPU `intra_op_num_threads=1`, calibration=`temperature`, labels=`compare_or_contrast, define_or_classify, describe_method_or_procedure, explain_mechanism_or_cause, other, propose_or_recommend, provide_background_or_context, report_finding_or_observation, state_limitation_or_caveat`) |
| ONNX SHA-256 | `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7` |
| Model load time (embedder / classifier / total) | `3.07 s` / `0.0032 s` / `3.07 s` |
| Peak PyTorch VRAM (MB) | `2184.04` |
| Peak RSS (MB) | `3502.67` |
| Document / LMDB scale | `100,013` words, `4,302` sentences, `131` sections, LMDB `4,302` -> `4,337` (`36,239,972` bytes) |

### Stage Breakdown (`NVIDIA GeForce RTX 3090`, `bfloat16 autocast` + CPU ONNX `1`-thread)

| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 5.31 | 7.26 | 3.44 | 5.46 | 7.90 |
| 2. Embed + LMDB persist (`BAAI/bge-m3` 1-sent `[CLS]` + `VectorStore.put`) | 20.58 | 21.92 | 18.94 | 20.45 | 22.44 |
| 3. Classify + Reconcile + Filter (`r313-mlp-candidate.onnx` CPU ONNX `1`-thread + `LayerReconciler`) | 0.38 | 0.53 | 0.31 | 0.39 | 0.61 |
| **Total (keystroke -> updated fast-layer signal)** | 26.49 | 28.15 | 22.90 | 26.30 | 29.21 |

### Side-by-Side Comparison vs Prior `bge-m3 + mv135p` Bundle (< 100 ms Target)

| Stack | Total p50 (ms) | Total p95 (ms) | p50 vs 100 ms | p95 vs 100 ms | Target (`passes_100ms_target`) | Peak VRAM (MB) |
| --- | ---: | ---: | :---: | :---: | :---: | ---: |
| Prior `BAAI/bge-m3` + `mv135p` bundle (`ModernBERT-large` GPU) | 59.91 | 68.00 | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | 3691.37 |
| Distilled `BAAI/bge-m3` + `r313-mlp-candidate.onnx` (CPU ONNX `1`-thread) | 26.49 | 28.15 | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | 2184.04 |

- **Delta vs `bge-m3 + mv135p` bundle:** `p50` `-33.42 ms` (`2.26x`), `p95` `-39.85 ms` (`2.42x`), Peak VRAM `-1507.33 MB (-40.8%)`.

### 100k-Word Vectorized `RD-01` Scale (`4,302` Sentences, `9` 512-Row Blocks)

| Units (`Level.SENTENCE`) | Sections | Dims | 512-Row Blocks | Threshold / Limit | Pairs Found | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,302 | 131 | 1,024 | 9 | `0.85` / `50` | 50 | 341.90 | 367.05 | 321.55 | 343.06 | 374.18 |

## ModernBERT-large HF GPU Fast-Path & Two-Tier LRU Cache (`D-206` Wave 1 `R313/A830`)

- **Basis & Provenance:** `LLM-built / public-OOD & synthetic scale provisional`, `expert_count = 0`, `$0.00` USD cloud spend. Synthetic 100,013-word technical report (`seed=20261215`, zero private corpus text) plus 60 open-license public OOD sections (`45` arXiv + `15` Project Gutenberg, matched to `table-public.jsonl`). Default signal flags remain OFF per invariant I6; `ModernBertFastPathScorer` and `CachedEmbedder` are unwired in product code by design (wired in Wave 2 `R313/A833`).

### Environment, Models & Co-Resident Resource Usage

| Field | Value |
| --- | --- |
| Lease ID (`gq`) | `036b2b6e96` |
| Raw Bench JSON SHA-256 | `cf9f967aa42bce6c9ba4711159e91200681e848b19e27bdcc624cc70e572cb23` |
| Device / Precision | `NVIDIA GeForce RTX 3090` / `bfloat16` (`ModernBERT-large` `bf16` weights + `BGE-M3` `bf16 autocast`) |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.15.0+cu132` |
| Thread caps (`D-081` BLAS/OMP/MKL) | `4` / `4` / `4` |
| Warmup / Timed edits | `5` / `30` |
| Embedder | `BAAI/bge-m3` (`CachedEmbedder`, `max_entries=16384`, hits=`0`, misses=`35` across 35 distinct mutated sentences) |
| Fast classifier | `ModernBertFastPathScorer` (`model_version=hf:strict_5pct:d191=1:308dd93d6b7733ea`, `operating_point=strict_5pct`, `role_accept_tau=0.8871`, `max_live_tokens=1024`, `D-191` override `states_own_conclusion=0.50`) |
| Model load time (embedder / classifier / total) | `7.04 s` / `0.79 s` / `7.83 s` |
| Co-resident Peak PyTorch VRAM (MB) | `2978.24` (target `<= 4,200 MB` — **PASS**) |
| Peak RSS (MB) | `3343.01` |
| Document / LMDB scale | `100,013` words, `4,302` sentences, `131` sections |

### 100k-Word Keystroke Stage Breakdown (`NVIDIA GeForce RTX 3090`, `bf16` + SDPA, `max_live_tokens=1024`)

| Stage | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 7.09 | 9.51 | 4.70 | 7.20 | 10.96 |
| 2. Embed + LMDB persist (`BAAI/bge-m3` via `CachedEmbedder` + `VectorStore.put`) | 27.68 | 34.93 | 24.66 | 29.08 | 49.88 |
| 3. Classify + Reconcile + Filter (`ModernBertFastPathScorer` dirty-section `bf16` + `LayerReconciler`) | 39.75 | 50.21 | 35.11 | 41.26 | 66.18 |
| **Total (keystroke -> updated fast-layer signal)** | 74.42 | 92.23 | 66.99 | 77.54 | 99.45 |

### Dirty-Section vs Cache-Hit Latency (`ModernBertFastPathScorer`)

| Operation | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) | Target |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Dirty-section `ModernBERT-large` `bf16` (`L <= 1024`) | 39.56 | 50.01 | 34.91 | 41.06 | 65.94 | `<= 25 ms` p50 / `<= 35 ms` p95 (over; see Residuals) |
| Unchanged-section LRU cache hit (`max_sections=512`) | 0.0934 | 0.1208 | 0.0773 | 0.0975 | 0.1740 | `<= 0.2 ms` (**PASS**) |
| Warm 1-paragraph edit E2E (total) | 74.42 | 92.23 | 66.99 | 77.54 | 99.45 | **PASS (< 100 ms)** / **PASS (< 100 ms)** |

### 60-Section Public OOD Parity Verification (`60` Sections, `1,773` Sentences)

| Check | Observed | Target | Verdict |
| --- | ---: | :---: | :---: |
| Role parity vs `AutoModel.predict()` (`bf16` matching dtype) | `100.00%` (`1,773/1,773`) | `100.00%` | **PASS** |
| Mark parity vs `AutoModel.predict()` (`bf16` matching dtype, 8 marks) | `100.00%` (`14,184/14,184`) | `100.00%` | **PASS** |
| Max prob abs diff (`role` / `mark`) | `0.00e+00` / `0.00e+00` | `<= 1e-5` | **PASS** |
| `D-191` `states_own_conclusion >= 0.50` floor | `0.50` (floored from `0.475`) | `>= 0.50` | **PASS** |
| `bf16` vs `fp32` top-1 role parity | `99.32%` (`1,761/1,773`) | `>= 99.50%` | **MISS** (-0.18%; see Residuals) |

- Parity lease ID: `62de505fc3` (`gpu.3090:1`, `cpu:4`, `OPENBLAS/OMP/MKL=4`), raw parity JSON SHA-256: `2c1541d2bc5a30ea772ce44aba827d8451f29f42ad02fbbdf78ad47811b4c95c`.

## Opt-In Bucketed `torch.compile` Benchmark (`D-206` Part 1.2a item 4 / `R313/A843`)

- **Basis & Provenance:** `LLM-built / public-OOD & synthetic scale provisional`, `expert_count = 0`, `$0.00` USD cloud spend, offline-only (`I9`), not a gate verdict. Synthetic `100,013`-word technical report (`seed=20261215`, zero private corpus text) plus `60` open-license public OOD sections (`1,773` sentences). Opt-in `compile_model=True` (`--compile-modernbert`, `compile_mode="default"`, `compile_buckets=(256, 512, 1024)`, default remains `compile_model=False` per `D-206`/`I6`; default signal flags remain OFF per `I6`).

### Environment, Compile Status & Co-Resident Resource Usage

| Field | Value |
| --- | --- |
| Lease ID (`gq`) | `8e30a7e00a` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=1`) |
| Raw Bench JSON SHA-256 | `a436d513f26e2bf362957aacaade5b32fcdaa646a4b22a7d6fcea53ecd7bbc9d` |
| Raw Parity JSON SHA-256 | `6c2d3d25cb2f4eb04718ad29379c8e855027a268f6c1355ad68a7e9d53a55a2b` |
| Device / Precision | `NVIDIA GeForce RTX 3090` / `bfloat16` (`ModernBERT-large` `bf16` weights + `BGE-M3` `bf16 autocast`) |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.11.0+cu128` |
| Thread caps (`D-081` BLAS/OMP/MKL) | `4` / `4` / `4` |
| Compile settings | `compile_model=True`, `compile_mode="default"`, `compile_buckets=[256, 512, 1024]`, `compiled=True`, `compile_fallback_reason=None` |
| Compile warmup time (cold / Inductor-cache-warm) | `224.64 s` (parity run) / `49.11 s` (100k bench run) |
| Model load time (embedder / classifier / total) | `9.35 s` / `5.95 s` / `15.31 s` |
| Co-resident Peak PyTorch VRAM (MB) | `2972.37` (target `<= 4,200 MB` — **PASS**, `-5.87 MB` vs eager `2978.24 MB`) |
| Peak RSS (MB) | `3508.71` |
| Document / LMDB scale | `100,013` words, `4,302` sentences, `131` sections, LMDB `4,302` -> `4,337` (`36,239,972` bytes) |

### 100k-Word Keystroke Stage Breakdown & Compiled vs Eager Comparison

| Stage / Metric | Eager `R313/A830` p50 (ms) | Eager `R313/A830` p95 (ms) | Compiled `R313/A843` p50 (ms) | Compiled `R313/A843` p95 (ms) | Compiled min / max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 7.09 | 9.51 | 15.71 | 21.49 | 4.98 / 31.19 |
| 2. Embed + LMDB persist (`BAAI/bge-m3` via `CachedEmbedder` + `VectorStore.put`) | 27.68 | 34.93 | 69.82 | 108.53 | 29.17 / 125.39 |
| 3. Classify + Reconcile + Filter (`ModernBertFastPathScorer` dirty-section `bf16` + `LayerReconciler`) | 39.75 | 50.21 | 50.18 | 96.15 | 32.11 / 126.93 |
| Dirty-section `ModernBERT-large` `bf16` (`L <= 1024`) | 39.56 | 50.01 | 49.98 | 95.89 | 31.93 / 126.73 |
| Unchanged-section LRU cache hit (`max_sections=512`) | 0.0934 | 0.1208 | 0.0979 | 0.1343 | 0.0783 / 1.0592 |
| **Total E2E (keystroke -> updated fast-layer signal)** | **74.42** | **92.23** | **144.60** | **213.87** | **68.06 / 252.47** |

- **Shared-host CPU contention note:** During lease `8e30a7e00a`, concurrent CPU-heavy jobs on the shared box inflated all CPU-bound stages by ~2.2x–3.3x (`prepopulate_ms = 49,433 ms` vs `15,216 ms`, `segment_ms` p50 `15.71 ms` vs `7.09 ms`, and unchanged `BAAI/bge-m3` `embed_lmdb_ms` p50 `69.82 ms` vs `27.68 ms`). On uncontended samples (min), compiled dirty-section `ModernBERT-large` was `31.93 ms` vs eager `34.91 ms` (`-2.98 ms`, `-8.5%`), and unchanged-section cache hit remained `0.0979 ms` p50 / `0.1343 ms` p95 (`<= 0.2 ms` — **PASS**).

### 60-Section Public OOD Parity: Compiled Bucketed `bf16` vs Eager `AutoModel.predict()` (`60` Sections, `1,773` Sentences)

| Check | Eager `R313/A830` | Compiled Bucketed `R313/A843` | Notes |
| --- | ---: | ---: | --- |
| Role parity vs eager `AutoModel.predict()` (`bf16`) | `100.00%` (`1,773/1,773`) | `99.61%` (`1,766/1,773`) | `-0.39%` (`7` near-tie flips from Inductor fusion + right-padded SDPA) |
| Role accepted parity vs eager `AutoModel.predict()` (`bf16`) | `100.00%` (`1,773/1,773`) | `99.83%` (`1,770/1,773`) | `3` boundary flips at `role_accept_tau = 0.8871` |
| Mark parity vs eager `AutoModel.predict()` (`bf16`, 8 marks) | `100.00%` (`14,184/14,184`) | `99.98%` (`14,181/14,184`) | `3` flips across `14,184` mark decisions |
| Max prob abs diff (`role` / `mark`) | `0.00e+00` / `0.00e+00` | `4.71e-02` / `6.88e-02` | `bf16` Inductor fusion + padded mask reassociation |
| `D-191` `states_own_conclusion >= 0.50` floor | `0.50` (**PASS**) | `0.50` (**PASS**) | Preserved identically |
| `bf16` vs `fp32` top-1 role parity | `99.32%` (`1,761/1,773`) | `98.87%` (`1,753/1,773`) | `-0.45%` vs eager `bf16` |

- **Takeaway:** Bucketed `torch.compile` (`mode="default"`, `(256, 512, 1024)`) works cleanly on RTX 3090 with zero extra VRAM (`2,972.37 MB <= 4,200 MB`), but incurs `49–225 s` startup compile warmup, introduces `0.39%` `bf16` role drift (`max_role_prob_diff = 0.0471`), and only trims uncontended dirty-section minimum latency by `~3 ms` (`31.93 ms` vs `34.91 ms`). Keeping `compile_model=False` as the default (per `D-206`/`I6`) is confirmed as the right default; `--compile-modernbert` remains available opt-in.

## Live HTTP Stage-1 Workbench 100k-Word Keystroke Latency (`IR-04`, `R313/A902`)

- **Basis & Provenance:** `LLM-built / synthetic 100k-word scale verification (provisional)`, `expert_count = 0`, `$0.00` USD cloud spend, strictly offline loopback HTTP (`127.0.0.1`, `I9`), zero private corpus text, **not a gate verdict**. Exercises `service.live_analysis_server.build_live_analysis_service` over real loopback `POST /v1/batch` with `ModernBertFastPathScorer` eager `bf16` + `BAAI/bge-m3` `CachedEmbedder` + `TwoLayerAnalysisHandler` (`enforce_gates=True` default preserved; `default_flags()` untouched per `I6`).

### Environment, Stack & Resource Usage

| Field | Value |
| --- | --- |
| Lease ID (`gq`) | `49a688982b` |
| Raw JSON SHA-256 | `d61266095da3fa28b574e7b3f9a7587999db0bc516e1ee12654bd60394006838` |
| Device / Precision | `NVIDIA GeForce RTX 3090` / `bfloat16` |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.11.0+cu128` |
| Thread caps (`D-081` BLAS/OMP/MKL) | `4` / `4` / `4` |
| Warmup / Timed edits | `5` / `30` |
| Embedder | `BAAI/bge-m3` (`CachedEmbedder`, `local_files_only=True`) |
| Fast classifier | `ModernBertFastPathScorer` (`model_version=hf:strict_5pct:d191=1:308dd93d6b7733ea`, `operating_point=strict_5pct`, `max_live_tokens=1024`) |
| Document scale | `100,013` words, `131` sections, `656` blocks, `4,302` sentences (mean dirty section sent: `32.93` sentences) |
| HTTP status OK / Errors / Signals returned | `30` / `0` / `384` |
| Peak PyTorch VRAM (MB) | `2989.73` |
| Peak RSS (MB) | `4232.73` |

### Live Loopback HTTP `POST /v1/batch` Latency (`NVIDIA GeForce RTX 3090`, `bfloat16`)

| Metric | p50 (ms) | p95 (ms) | min (ms) | mean (ms) | max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Client segment + IR-02 dirty set (`SegmentationCache` + `dirty_set`) | 8.28 | 11.25 | 5.39 | 8.20 | 11.67 |
| Server-side `_run_batch` (`batch_total`) | 59.14 | 71.51 | 47.94 | 60.77 | 81.91 |
| Loopback HTTP + JSON round-trip overhead (`e2e_http_ms - server_batch_ms`) | 2.48 | 2.89 | 2.17 | 2.55 | 3.61 |
| **E2E Loopback HTTP `POST /v1/batch` (`e2e_http_ms`)** | **61.50** | **74.23** | 50.42 | 63.32 | 84.39 |

### Comparison vs `R313/A830` In-Process RTX 3090 Baseline (< 100 ms Target)

| Path | p50 (ms) | p95 (ms) | p50 vs 100 ms | p95 vs 100 ms | Target (`passes_100ms_target`) | Peak VRAM (MB) |
| --- | ---: | ---: | :---: | :---: | :---: | ---: |
| In-process `R313/A830` (`ModernBertFastPathScorer` eager `bf16` + `BGE-M3`) | 74.42 | 92.23 | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | 2978.24 |
| Live HTTP `R313/A902` (`POST /v1/batch` loopback `127.0.0.1`) | 61.50 | 74.23 | PASS (< 100 ms) | PASS (< 100 ms) | PASS (< 100 ms) | 2989.73 |

- **Delta vs `A830` in-process baseline:** `p50` `-12.92 ms`, `p95` `-18.00 ms`.
- **Invariants verified:** `I2` sentence-only=`True`, `I4` signals-valid=`True`, `I6` enforce_gates=`True` & default_flags_untouched=`True`, `I8` no-aggregate-keys=`True`, `I9` loopback-only=`True`.

## Residuals & Open Items

- **`ModernBertFastPathScorer` dirty-section latency vs stretch target (`R313/A830`):** Eager uncompiled PyTorch `bf16` + SDPA on RTX 3090 with `max_live_tokens=1024` achieved `39.56 ms` p50 / `50.01 ms` p95 (`17/35` edits triggered paragraph-aligned live windowing; cold per-section sentence tokenization on 35 distinct sections), which exceeds the `<= 25 ms` p50 / `<= 35 ms` p95 classifier stretch target while still passing the `< 100 ms` E2E fast-path budget (`74.42 ms` p50 / `92.23 ms` p95 / `99.45 ms` max), unchanged-section cache hit (`0.0934 ms` p50 / `0.1208 ms` p95 `<= 0.2 ms`), and co-resident VRAM (`2,978.24 MB <= 4,200 MB`). Optional bucketed `torch.compile` (`--compile-modernbert`) or `max_live_tokens=512` remains available in Wave 2 (`R313/A833`) if tighter classifier p95 is desired.
- **`bf16` vs `fp32` top-1 role parity (`R313/A830`):** On the 60 matched public OOD sections (`1,773` `segment_sentences`-split sentences), `ModernBertFastPathScorer` achieved `100.00%` exact role and mark parity (`max_prob_abs_diff = 0.00e+00`) against `AutoModel.from_pretrained(...).predict()` at matching `bf16` dtype, and `99.32%` (`1,761/1,773`, `-0.18%` / `3` sentences shy of `99.50%`) top-1 role agreement against `fp32` (`99.09%` under pure `bf16` weights in lease `baa609f0a0`). All `bf16`/`fp32` flips occur on near-tie sentences below `role_accept_tau = 0.8871`.
- All four benchmark sections use synthetic 100,000-word technical-report prose (zero private corpus documents or stored labels) and are **not** gate verdicts (`expert_count = 0`, `$0.00` USD); default signal flags remain off per invariant I6.
- The distilled ONNX head (`r313-mlp-candidate.onnx`) is an LLM-built provisional candidate (`expert_count=0`, `$0.00` USD) exercised strictly for fast-path latency and resource sizing; quality gating remains subject to `G-04`.
- Initial LMDB store pre-population and the `RD-01` 4,302-sentence scale pass use deterministic `Level.SENTENCE` unit vectors of identical dimension (`dims`) to establish realistic 100,000-word LMDB, `SegmentationCache`, `Hierarchy`, `LayerReconciler`, and 9-block `RD-01` matrix scale; every warmup and timed keystroke edit runs the real encoder, LMDB `put`, classifier (`LinearMoveClassifier` in baseline; `mv135p-r313` `ModernBERT-large` serve bundle in the bundle stack; `r313-mlp-candidate.onnx` via CPU `OnnxClassifier` in the distilled stack), reconciler, and visibility filter.
- `RD-01` full-document 4,302-sentence scan (`341.90 ms` p50 / `367.05 ms` p95 on 4 CPU threads) is well suited to debounced/idle background recompute rather than synchronous keystroke execution; incremental per-edit redundancy delta remains an open optimization if synchronous `RD-01` is ever desired.
- Editor IPC / UI rendering overhead and any post-`G-04` classifier changes remain untested until wired into the live editor.
- `IR-04` remains `partial` until `G-04` passes and the production fast stack is wired in the live editor.
