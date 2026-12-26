# EM-05 Live RTX 3090 `BAAI/bge-m3` Determinism & CA-05/SV-02 Cold/Warm LMDB Scale Benchmark (R313/A790)

## Basis and Guardrails

- **Basis:** public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict).
- **Expert count:** `0` (`gate_verdict = false`).
- **Monetary cost:** `$0.00` USD (100% local/offline execution; invariant `I9`).
- **Data boundary:** Public open-license OOD-01 sentences only (`/work/embed-write/output/moves/mv136-r313/public.jsonl` verified 100% against `/work/embed-write/output/distill-r313/documents.jsonl`; `documents_jsonl_matched = true`). Zero private corpus text, zero `test_half`, zero annotations, zero edit logs, zero `.env`.
- **Invariants upheld:**
  - `I2`: strictly `LevelVector(Level.SENTENCE, ...)` and `service.vectors.cosine`.
  - `I6`: zero mutations to `analysis/signals.py` or default-OFF signal flags (`python3 -m analysis.signal_gates` passes with `0` violations).
  - `I8` / `D-197`: zero aggregate quality or coherence scores; counts, drift bounds, and latencies only; zero raw text in summary artifacts or this report.
  - `I9`: `local_files_only=True`, `HF_HUB_OFFLINE=1`, zero network calls, zero top-level `torch`/`transformers`/`numpy`/`lmdb` imports in `service/live_gpu_embed_bench.py`.

## Compute Lease and Artifacts

| Step | Resource / Claim | `gq` Lease ID | Hardware / Model | Outcome |
|---|---|---|---|---|
| Live GPU benchmark | `gpu.3090:1` (`CUDA_VISIBLE_DEVICES=0`) | `c56b9f05cc` | NVIDIA GeForce RTX 3090 / `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`) | Exit `0` (`101.0411 s` wall, peak VRAM `2673.30 MiB`, `3.7 / 24 GB` GPU memory reported by `gq`) |

- **Runner module:** `service/live_gpu_embed_bench.py` (`python -m service.live_gpu_embed_bench run`)
- **Offline tests:** `tests/test_live_gpu_embed_bench.py`
- **Summary artifact (gitignored, `0o600`):** `/work/embed-write/output/em05-gpu-embed-bench-r313/summary.json`
  - SHA-256: `0fd792b9ab1b88cc10450393f4161d2b5ad86c10df647608f14f2ab237cc116c`
- **Public OOD-01 input SHA-256s:**
  - `public.jsonl`: `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`
  - `documents.jsonl`: `49b79c9e0522aa5eb01a4c0e5bbf2019c2da4ef9ab20ebe3846913f637611244` (`documents_jsonl_matched = true`)
- **Unload:** `n/a (direct PyTorch gpu.3090:1, no llama-swap model loaded)`.

## Part 1 — `EM-05` Real GPU Determinism (`BAAI/bge-m3` on RTX 3090)

Evaluated on `64` deterministically sampled public OOD-01 sentences spanning all `40` documents (`level="sentence"`, `batch_size=32` vs `batch_size=1`), using `service.determinism.check_determinism` for strict bit-identity and `service.vectors.cosine` for cosine drift.

| Precision | Comparison | Exact Bit-Identical | Mismatched Sents | Max Abs Element Drift | Mean Abs Element Drift | Max Cosine Drift | Mean Cosine Drift | `<= 1e-5` | `<= 1e-4` | `<= 1e-3` |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `fp32` (`allow_tf32=false`) | `run1_vs_run2` | **Pass** | `0 / 64` | `0.0` | `0.0` | `0.0` | `0.0` | Yes | Yes | Yes |
| `fp32` (`allow_tf32=false`) | `forward_vs_reversed` | **Pass** | `0 / 64` | `0.0` | `0.0` | `0.0` | `0.0` | Yes | Yes | Yes |
| `fp32` (`allow_tf32=false`) | `batch1_vs_batch32` | **Fail** | `64 / 64` | `5.513e-07` | `2.545e-08` | `1.356e-11` | `6.823e-13` | **Yes** | **Yes** | **Yes** |
| `bf16` (`autocast`) | `run1_vs_run2` | **Pass** | `0 / 64` | `0.0` | `0.0` | `0.0` | `0.0` | Yes | Yes | Yes |
| `bf16` (`autocast`) | `forward_vs_reversed` | **Pass** | `0 / 64` | `0.0` | `0.0` | `0.0` | `0.0` | Yes | Yes | Yes |
| `bf16` (`autocast`) | `batch1_vs_batch32` | **Fail** | `64 / 64` | `2.674e-03` | `1.988e-04` | `2.778e-04` | `3.511e-05` | No | No | No (`max_abs > 1e-3`; `max_cos <= 1e-3`) |

- **Strict `service.determinism.check_determinism` outcome:** Both `fp32` (`load_s = 3.9764 s`, peak VRAM `2320.44 MiB`) and `bf16` (`load_s = 3.6541 s`, peak VRAM `2275.97 MiB`) pass repeated-run and reversed-order bit-identity (`0` mismatches), and both raise `DeterminismError` on `run 4 (batch_size=1)` because cuBLAS GEMM tiling and dynamic sequence padding differ between `batch_size=1` and `batch_size=32`.
- **`EM-05` residual closure:** GPU nondeterminism on RTX 3090 is now directly quantified:
  - Within fixed batching (same batch size, even reversed order), `BAAI/bge-m3` is bit-identical on RTX 3090 in both `fp32` and `bf16`.
  - Across `batch_size=1` vs `batch_size=32`, `fp32` (`allow_tf32=false`) stays within `5.51e-7` element drift and `1.36e-11` cosine drift (`<= 1e-5`), whereas `bf16` exhibits up to `2.67e-3` element drift (`2.78e-4` cosine drift).

## Part 2 — `CA-05` / `SV-02` Real GPU Cold vs Warm LMDB `VectorStore` Scale Benchmark

Streamed all `7,581` public OOD-01 sentences (`40` documents, `184,013` words) in bounded batches (`batch_size=64`) through RTX 3090 `BAAI/bge-m3` (`bf16`, `1024`-dim `LevelVector(Level.SENTENCE, ...)`) into a temporary LMDB `VectorStore` (`CA-01`..`CA-04`), measured disk footprint and warm reads, and deleted the temporary store (`temp_lmdb_deleted = true`).

| Metric | Observed Value |
|---|---|
| Public OOD-01 corpus | `7,581` sentences, `40` documents, `184,013` words |
| Unique LMDB keys (`CA-01`) | `7,573` (`8` duplicate content hashes; `1` `AppendOnlyError` drift across batches avoided by retaining first stored vector) |
| Model cold-load time (`bf16`) | `3.6541 s` (warm OS page cache after `fp32` load of `3.9764 s`) |
| GPU cold embed time (`batch_size=64`) | `17.4945 s` (`2.3077 s / 1k sents`) |
| LMDB write time (`VectorStore.put`) | `57.2257 s` (`7.5486 s / 1k sents`) |
| Peak GPU VRAM (scale pass) | `2673.30 MiB` (`2.61 GiB` of `24 GiB`) |
| LMDB on-disk size (`st_size` / allocated) | `96,055,296 bytes` (`91.61 MiB`) |
| LMDB logical encoded bytes (`size_bytes()`) | `63,105,809 bytes` (`60.18 MiB`; `1.52x` B-tree + FIFO index overhead) |
| Warm LMDB read time (all `7,581` sents) | `1.7853 s` (`44.6319 ms / doc`, `0.2355 s / 1k sents`) |
| Cold GPU embed vs warm LMDB read speedup | `9.80x` |
| Warm cache hits / misses | `7,581 / 7,581` (`100.0%` hit rate, `0` misses) |
| Corruption errors (`CA-04`) | `0` |
| Temporary LMDB directory cleaned up | `true` |

## Engineering Findings and Residuals

1. **Append-only cache + `bf16` batch drift interaction (`CA-01` / `EM-05`):** Across `7,581` sentences, `8` duplicate sentence texts appeared in different batches, and `1` of those `8` raised `AppendOnlyError` due to `bf16` batch-padding drift. Production `SV-02` callers MUST check `VectorStore.get(key)` before embedding and only call `put` on cache misses (never blindly `put` re-embedded duplicates in `bf16`).
2. **Per-sentence LMDB write transaction cost (`CA-01` / `SV-02`):** `VectorStore.put` commits one write transaction per sentence (`57.23 s` for `7,573` unique inserts, `3.27x` slower than GPU embedding at `17.49 s`). A future batched `put_many` transaction in `SV-02` would eliminate per-sentence fsync overhead during cold corpus indexing.
3. **Provisional OOD basis:** All figures are public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict).
4. **Lease ID env propagation:** `gq run` did not export `GQ_LEASE_ID` into the subprocess environment, so `summary.json` recorded `gq_lease_id: null`; the actual lease ID (`c56b9f05cc`) is recorded above and in the round result JSON.
5. **Scale bound:** Tested at `7,581` sentences (`40` docs, `91.61 MiB` LMDB on disk); `100k`-sentence corpus indexing (~`1.2 GiB` projected LMDB on disk, exceeding the default `1 GiB` `map_size`) remains an untested residual.

---

## R313/A797 — `CA-01` / `SV-02` Batched LMDB `put_many` & `get_many` Re-Benchmark

- **Basis:** public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict; `offline = true`, zero private corpus text, zero `test_half`, zero raw text in `summary.json`).
- **Compute lease:** `gq` lease `96d35e7cfd` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, NVIDIA GeForce RTX 3090, `BAAI/bge-m3` rev `5617a9f61b028005a4858fdac845db406aefb181`, `3.1 / 24 GB` GPU memory reported by `gq`, `111.8261 s` wall).
- **Unload:** `n/a (direct PyTorch gpu.3090:1, no llama-swap model loaded)`.
- **Command:** `python3 -m service.live_gpu_embed_bench run --put-mode batch --out /work/embed-write/output/em05-gpu-embed-bench-r313-batch`
- **Summary artifact (gitignored, `0o600`):** `/work/embed-write/output/em05-gpu-embed-bench-r313-batch/summary.json`
  - SHA-256: `e4566a1f3a46340184363e90cea16e229807770669f56c23998455ea5cc82da0`
  - Input verification: `public.jsonl` (`81f2d74e...`) and `documents.jsonl` (`49b79c9e...`), `documents_jsonl_matched = true`.

### `single` (`A790`) vs `batch` (`A797`, `get_many` + `put_many`) Comparison

| Metric | `R313/A790` (`--put-mode single`) | `R313/A797` (`--put-mode batch`) | Delta / Ratio |
|---|---:|---:|---|
| LMDB write time (`lmdb_write_s`) | `57.2257 s` (`7.5486 s / 1k`) | **`4.5850 s`** (`0.6048 s / 1k`) | **`12.48x` faster** (`-91.99%`) |
| LMDB pre-embed cache lookup (`get_many`) | `n/a` | `0.1134 s` (119 batches) | Total cold LMDB (`4.6984 s`) is **`12.18x` faster** |
| Sentences embedded on GPU (`cold_embed_sentences`) | `7,581` | `7,573` (`8` cache hits skipped) | `8` duplicate embeds eliminated |
| `AppendOnlyError` drifts (`duplicate_append_only_drifts`) | `1` | **`0`** | **Residual closed (`0` drifts)** |
| Unique LMDB keys (`CA-01`) | `7,573` | `7,573` | Exact parity |
| Logical encoded bytes (`size_bytes()`) | `63,105,809 bytes` (`60.18 MiB`) | `63,105,809 bytes` (`60.18 MiB`) | Bit-exact parity |
| On-disk LMDB size (`st_size` / allocated) | `96,055,296 bytes` (`91.61 MiB`) | `96,645,120 bytes` (`92.17 MiB`) | `+0.61%` B-tree page layout variance |
| Peak GPU VRAM (scale pass) | `2673.30 MiB` | `2673.30 MiB` | Exact parity |
| Warm cache hits / misses | `7,581 / 7,581` (`100.0%`, `0` misses) | `7,581 / 7,581` (`100.0%`, `0` misses) | Exact parity |
| Corruption errors (`CA-04`) | `0` | `0` | Exact parity |
| Warm LMDB read time (`warm_read_s`) | `1.7853 s` (`0.2355 s / 1k`, `get`) | `4.1894 s` (`0.5526 s / 1k`, `get_many` under concurrent host CPU load) | Note: host had active `cpu:8` gates during `A797` (CPU-bound decode & cold embed `26.44 s` vs `17.49 s`) |
| Temp LMDB directory cleaned up | `true` | `true` | Exact parity |

### Closure Summary (`R313/A797`)

1. **Per-sentence LMDB write bottleneck closed:** Replacing `7,573` per-sentence `VectorStore.put` write transactions with `VectorStore.put_many(..., skip_existing=True)` (one write transaction per `batch_size=64` batch, bounded by `chunk_size=512`) cut LMDB write time from `57.2257 s` to `4.5850 s` (**`12.48x` speedup**), dropping LMDB persistence well below GPU embedding time.
2. **`bf16` duplicate `AppendOnlyError` drift closed:** Pre-checking each deduplicated batch with `VectorStore.get_many` skipped all `8` duplicate sentences before GPU embedding (`7,573` embedded, `8` skipped) and persisted misses with `put_many(..., skip_existing=True)`, yielding **`0` `AppendOnlyError` drifts** while preserving `7,573` unique keys, `63,105,809` logical bytes, `7,581/7,581` warm hits, and `0` corrupt entries.
3. **Remaining residuals:** Public-OOD provisional basis (`expert_count = 0`, `$0.00` USD, not a gate verdict); `100k`-sentence corpus scale (~`1.2 GiB` projected LMDB on disk, exceeding default `1 GiB` `map_size`) remains untested.
