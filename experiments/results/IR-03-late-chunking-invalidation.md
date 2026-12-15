# IR-03: Late-Chunking Single-Sentence Invalidation Benchmark

## Basis & Scope

- **Basis:** synthetic sections, local ModernBERT-base weights, no corpus text, no G-03 quality verdict.
- **What was measured:** single-sentence edit invalidation cost (wall-clock latency and sibling cosine drift) comparing:
  1. **Independent 1-sentence re-embedding** (`embed_sentence` on only the edited sentence; unchanged sibling drift = `0.0`).
  2. **Full-section late chunking** (`experiments.arms.late_chunking.late_chunk` over the edited section, re-encoding and mean-pooling all `n` sentences).
- **Budget reference:** `docs/todo-02-embedding.md` acceptance criterion — warm recompute after a one-sentence edit returns fast-layer signals in under **100 ms** (`docs/architecture.md` §5.3 / §5.5).
- **Invariants:** I2 (all cosine comparisons via `service.vectors.LevelVector(Level.SENTENCE, ...)`), I9 (local-only model loading via `local_files_only=True`).

## Environment, Hardware & Model Digests

| Field | GPU Run (`cuda`) | CPU Run (`cpu`) |
| --- | --- | --- |
| Lease ID (`gq`) | `7d27b43b1a` | `9bacd66f09` |
| Raw JSON SHA-256 | `0b4d5d5fd4209e2651f97082a218723f7ed7d5a43ec3f08eb3eecd700e9956ed` | `c2a49e81f85c3f21a68a97de62ac3a8d860728893fcb28a562d5ee3539a9673c` |
| Device / GPU | `NVIDIA GeForce RTX 3090` | `CPU` |
| Precision | `bfloat16 autocast` | `float32` |
| Platform | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` | `Linux-7.0.0-48-generic-x86_64-with-glibc2.39` |
| Python / PyTorch | `3.12.3` / `2.15.0+cu132` | `3.12.3` / `2.15.0+cu132` |
| Thread caps (BLAS/OMP/MKL) | `2` / `2` / `2` | `2` / `2` / `2` |
| Warmup / Timed rounds | `3` / `10` | `3` / `10` |
| Seed | `20261215` | `20261215` |

**Model directory:** `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (max_length = `2048`)

| Model File | SHA-256 |
| --- | --- |
| `config.json` | `1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f` |
| `model.safetensors` | `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9` |
| `special_tokens_map.json` | `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049` |
| `tokenizer.json` | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `tokenizer_config.json` | `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2` |

## Warm Incremental Recompute Latency (1-Sentence Edit at Middle)

### GPU (`cuda`, RTX 3090 `c2`, `bfloat16 autocast`)

| Sentences | Tokens | Indep. 1-sent med / p95 (ms) | Late-chunk section med / p95 (ms) | Ratio (med) | Peak VRAM (MB) | Over 100 ms (med / p95) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 5 | 150 | 21.76 / 23.04 | 48.29 / 55.15 | 2.22x | 602.7 | no / no |
| 15 | 458 | 21.79 / 23.79 | 96.78 / 111.85 | 4.44x | 609.1 | no / YES |
| 30 | 932 | 19.86 / 24.77 | 200.11 / 225.10 | 10.08x | 621.0 | YES / YES |
| 60 | 1850 | 22.63 / 28.00 | 396.11 / 447.04 | 17.50x | 646.5 | YES / YES |

### CPU (`cpu:2`, `float32`, 2 math threads)

| Sentences | Tokens | Indep. 1-sent med / p95 (ms) | Late-chunk section med / p95 (ms) | Ratio (med) | Over 100 ms (med / p95) |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 5 | 150 | 125.38 / 141.74 | 392.47 / 416.88 | 3.13x | YES / YES |
| 15 | 458 | 135.17 / 156.16 | 1145.29 / 1194.20 | 8.47x | YES / YES |
| 30 | 932 | 151.18 / 164.82 | 2765.67 / 2932.14 | 18.29x | YES / YES |
| 60 | 1850 | 123.19 / 128.44 | 5099.06 / 5272.27 | 41.39x | YES / YES |

## Sibling Vector Drift After One-Sentence Edit

Independent embedding produces **0.0** drift (`cosine == 1.0`) for every unchanged sibling sentence in all sizes and positions (verified directly in both runs).

### GPU (`cuda`, `bfloat16 autocast`)

| Sentences | Position | Siblings | Min cos | Median cos | Max drift (`1-min`) | Median drift | Drift > 1e-4 | Drift > 1e-3 | Drift > 1e-2 | Indep. max drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `first` | 4 | 0.991178 | 0.992365 | 0.008822 | 0.007635 | 100.0% | 100.0% | 0.0% | 0.000000 |
| 5 | `middle` | 4 | 0.990290 | 0.993669 | 0.009710 | 0.006331 | 100.0% | 100.0% | 0.0% | 0.000000 |
| 5 | `last` | 4 | 0.986863 | 0.992297 | 0.013137 | 0.007703 | 100.0% | 100.0% | 25.0% | 0.000000 |
| 15 | `first` | 14 | 0.998244 | 0.999377 | 0.001756 | 0.000623 | 100.0% | 21.4% | 0.0% | 0.000000 |
| 15 | `middle` | 14 | 0.996187 | 0.998136 | 0.003813 | 0.001864 | 100.0% | 71.4% | 0.0% | 0.000000 |
| 15 | `last` | 14 | 0.988744 | 0.998538 | 0.011256 | 0.001462 | 100.0% | 78.6% | 7.1% | 0.000000 |
| 30 | `first` | 29 | 0.996581 | 0.999074 | 0.003419 | 0.000926 | 100.0% | 48.3% | 0.0% | 0.000000 |
| 30 | `middle` | 29 | 0.993985 | 0.999388 | 0.006015 | 0.000612 | 100.0% | 34.5% | 0.0% | 0.000000 |
| 30 | `last` | 29 | 0.995712 | 0.999479 | 0.004288 | 0.000521 | 100.0% | 27.6% | 0.0% | 0.000000 |
| 60 | `first` | 59 | 0.998224 | 0.999660 | 0.001776 | 0.000340 | 100.0% | 8.5% | 0.0% | 0.000000 |
| 60 | `middle` | 59 | 0.995432 | 0.999767 | 0.004568 | 0.000233 | 100.0% | 11.9% | 0.0% | 0.000000 |
| 60 | `last` | 59 | 0.995483 | 0.999524 | 0.004517 | 0.000476 | 100.0% | 8.5% | 0.0% | 0.000000 |

### CPU (`cpu:2`, `float32`)

| Sentences | Position | Siblings | Min cos | Median cos | Max drift (`1-min`) | Median drift | Drift > 1e-4 | Drift > 1e-3 | Drift > 1e-2 | Indep. max drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `first` | 4 | 0.991364 | 0.992482 | 0.008636 | 0.007518 | 100.0% | 100.0% | 0.0% | 0.000000 |
| 5 | `middle` | 4 | 0.990132 | 0.993710 | 0.009868 | 0.006290 | 100.0% | 100.0% | 0.0% | 0.000000 |
| 5 | `last` | 4 | 0.987183 | 0.992156 | 0.012817 | 0.007844 | 100.0% | 100.0% | 25.0% | 0.000000 |
| 15 | `first` | 14 | 0.998292 | 0.999443 | 0.001708 | 0.000557 | 100.0% | 21.4% | 0.0% | 0.000000 |
| 15 | `middle` | 14 | 0.996309 | 0.998131 | 0.003691 | 0.001869 | 100.0% | 64.3% | 0.0% | 0.000000 |
| 15 | `last` | 14 | 0.989016 | 0.998630 | 0.010984 | 0.001370 | 100.0% | 71.4% | 7.1% | 0.000000 |
| 30 | `first` | 29 | 0.996766 | 0.999186 | 0.003234 | 0.000814 | 100.0% | 48.3% | 0.0% | 0.000000 |
| 30 | `middle` | 29 | 0.994082 | 0.999147 | 0.005918 | 0.000853 | 100.0% | 41.4% | 0.0% | 0.000000 |
| 30 | `last` | 29 | 0.995743 | 0.999559 | 0.004257 | 0.000441 | 100.0% | 27.6% | 0.0% | 0.000000 |
| 60 | `first` | 59 | 0.997905 | 0.999680 | 0.002095 | 0.000320 | 100.0% | 8.5% | 0.0% | 0.000000 |
| 60 | `middle` | 59 | 0.995497 | 0.999791 | 0.004503 | 0.000209 | 98.3% | 13.6% | 0.0% | 0.000000 |
| 60 | `last` | 59 | 0.995279 | 0.999536 | 0.004721 | 0.000464 | 100.0% | 8.5% | 0.0% | 0.000000 |

## Live-vs-Idle Decision Analysis & Recommendation

- **GPU (`RTX 3090`, `bfloat16`):** worst-case late-chunking section recompute across 5–60 sentences is **396.11 ms median / 447.04 ms p95** (over 100 ms budget: **YES**).
- **CPU (`cpu:2`, `float32`):** worst-case late-chunking section recompute across 5–60 sentences is **5099.06 ms median / 5272.27 ms p95** (over 100 ms budget: **YES**).
- **Sibling invalidation fan-out:** editing one sentence perturbs sibling sentence vectors across the entire section (max observed cosine drift: **0.013137** on GPU, **0.012817** on CPU), meaning a full live late-chunking pass invalidates all `n - 1` sibling vectors and every downstream fast-layer signal derived from them, whereas independent sentence embedding has **0.0** sibling drift and dirties only the edited sentence plus its ancestor block/section (`IR-02`).
- **Recommendation (for G-03 / live-path wiring):**
  - **Use independent single-sentence embedding on the live keystroke fast path, and run late chunking on idle** (if G-03 selects late chunking as a quality winner).
  - Both GPU (`RTX 3090`, `bfloat16` + Python pooling in `late_chunk`) and CPU (`cpu:2`, `float32`) exceed the 100 ms warm fast-path budget under full-section late chunking, while GPU independent 1-sentence embedding remains well under 100 ms and avoids `O(n)` sibling invalidation.
  - Keeping the live path on independent 1-sentence embedding preserves the `IR-02` ancestor-only dirty set (0 sibling drift) and keeps fast-layer latency bounded; an idle/debounced section pass can refresh late-chunked sibling vectors and mark them context-refreshed.

## Residuals & Open Items

- This benchmark measures latency and numerical sibling drift on synthetic technical prose with `ModernBERT-base` only; it is **not** a G-03 quality verdict and does not read private corpus documents or stored labels.
- Downstream LMDB write and fast-layer signal recomputation overhead for `n - 1` invalidated siblings is not included here (covered by `IR-04`).
- `IR-03` remains `partial` until G-03 selects the default embedding model/chunking strategy and the live/idle path is wired into the embedding service.
