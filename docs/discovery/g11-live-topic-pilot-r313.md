# TP-01 / G-11 Live Public-OOD Topic Overlay Pilot (`R313/A779`)

- **Round / Assignment:** `R313` / `A779` (`TP-01-live-topic-pilot`)
- **Pinned Base SHA:** `ac6fec26dec72bed07c17a93a8cf1fd5b0d1c8e0`
- **Branch:** `task/r313-tp01-live-topic-pilot`
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-11` gate verdict)**
- **Inputs (read-only, public open-license OOD-01 only; zero private corpus text, zero `test_half`):**
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`40` documents, `259` sections, `1,920` paragraphs, `7,581` sentences; SHA-256 `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`)
  - `/work/embed-write/output/distill-r313/vectors.jsonl` (`7,581` `BAAI/bge-m3` `1024`-dim sentence vectors; SHA-256 `ae7a13b663a3c4b63b76a02efa0e6abc45ef2f935276c8b644e8734ab4e84381`)
- **Outputs (gitignored, atomic `0o600`, counts/vectors only, zero raw text):** `/work/embed-write/output/tp01-topic-pilot-r313/`
  - `block_vectors.jsonl` SHA-256: `a4958eb6478ec9f6539fbf54362a8c8259a93c2de4be8e83850d8a20c2b7da7e` (`1,920` `1024`-dim block vectors)
  - `embed_blocks_meta.json` SHA-256: `ccdbade669473201b3410f36bff8dfce4336293527b98eeb67ac0a583dcb7fdb`
  - `summary.json` SHA-256: `75de0118a7e0568613a578a9262c236ac9acba743e5ca005f639231a59d46cb5`

> **Provisional caveat:** All figures below are **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-11` gate verdict)**. This pilot exercises `analysis/topic_overlay.py` (`TP-01`) and `analysis/exemplar_index.py` (`fit_pca_projection`, `D-193`) end-to-end on real `BAAI/bge-m3` embeddings at both `"sentence"` and `"block"` granularities. `experiments/results/G-11.md` remains absent and `"topic"` remains default-OFF (`I6`).

---

## 1. Local Compute Leases & Thread Caps (`D-069`, `D-081`)

| Stage | `gq` Lease ID | Claim | Thread Caps | Estimate / Actual | Device / Runtime | Artifact |
|---|---|---|---|---|---|---|
| `embed-blocks` | `adce75867d` | `gpu.3090:1` | n/a (GPU) | `5m` / `3m` (`19.987 s` infer, `46.677 s` load) | NVIDIA GeForce RTX 3090 (`CUDA_VISIBLE_DEVICES=1`), `/opt/venv/bin/python3`, `BAAI/bge-m3` `bf16` (`local_files_only=True`) | `block_vectors.jsonl`, `embed_blocks_meta.json` |
| `run` | `85700c0b17` | `cpu:4` | `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` | `10m` / `4m` | Gate Python (`/work/embed-write/.venv/bin/python`), `1.0` avg / `1.8` peak threads | `summary.json` |

No `llama-swap` LLM models were loaded (`$0.00` USD).

---

## 2. RTX 3090 `BAAI/bge-m3` Block Embedding (`embed-blocks`)

Sentences from `public.jsonl` were deterministically grouped within each `(document_id, section_id)` by `paragraph_index` (producing `1,920` coherent `level="block"` units across all `40` documents; `min=21`, `median=42`, `max=125` blocks per document; `min=1`, `median=3.0`, `max=27` sentences per block; fixed 4-sentence window fallback implemented and unit-tested when `paragraph_index` is absent).

- **Model:** `BAAI/bge-m3` (`bf16`, `1024`-dim CLS+L2, `local_files_only=True`, `max_length=512`, `batch_size=32`, `60` batches)
- **Throughput:** **`10.4099 s / 1k blocks`** (`96.06 blocks/s`; total inference `19.987 s`, model load `46.6771 s`)
- **Per-batch wall latency (`batch_size=32`):** median **`295.351 ms`**, p95 **`423.621 ms`**, max `3,064.488 ms` (first-batch CUDA warmup)
- **Peak PyTorch allocated VRAM:** **`2,727.63 MiB`** (`2.3 / 24 GB` GPU memory reported by `gq`)

---

## 3. Within-Level `TP-01` Clustering Results (`seed=0`, `max_iter=25`, `40` Documents)

All runs executed strictly within a single granularity level (`"sentence"` or `"block"`, `I2`) via `analysis.topic_overlay.cluster_topics`. All metrics below are counts/ratios only (zero raw corpus text or keyword strings persisted).

### 3.1 Per-Regime Latency, Convergence, Cluster Balance, and Keyword Distinctiveness

| Regime | `k` | Total Clusters | Per-Doc Latency Median / p95 / Max (ms) | Voronoi Convergence | Cluster Size Min / Median / Max (Empty) | Unique Non-Empty Keyword Tuple Share | Mean Sibling Keyword Jaccard | Assignment Similarity p05 / Median / p95 |
|---|---:|---:|---|---:|---|---:|---:|---|
| `sentence_full` (`1024`-dim) | `3` | `120` | `633.026` / `1,494.720` / `1,893.620` | `1.0000` (`40/40`) | `6` / `59.0` / `176` (`0`) | `1.0000` | `0.0117` | `0.6241` / `0.7168` / `0.7926` |
| `sentence_full` (`1024`-dim) | `5` | `200` | `810.916` / `2,043.798` / `2,743.487` | `1.0000` (`40/40`) | `2` / `32.5` / `113` (`0`) | `1.0000` | `0.0077` | `0.6409` / `0.7293` / `0.8057` |
| `sentence_full` (`1024`-dim) | `8` | `320` | `937.710` / `2,066.087` / `3,656.746` | `1.0000` (`40/40`) | `1` / `20.0` / `87` (`0`) | `1.0000` | `0.0072` | `0.6509` / `0.7424` / `0.8221` |
| `sentence_pca` (`128`-dim doc-centered) | `3` | `120` | `74.537` / `197.317` / `223.774` | `1.0000` (`40/40`) | `24` / `60.5` / `117` (`0`) | `1.0000` | `0.0067` | `0.1013` / `0.2898` / `0.5345` |
| `sentence_pca` (`128`-dim doc-centered) | `5` | `200` | `106.510` / `259.828` / `486.241` | `1.0000` (`40/40`) | `12` / `36.0` / `83` (`0`) | `1.0000` | `0.0060` | `0.1719` / `0.3616` / `0.5915` |
| `sentence_pca` (`128`-dim doc-centered) | `8` | `320` | `137.684` / `327.246` / `357.354` | `1.0000` (`40/40`) | `6` / `22.0` / `59` (`0`) | `1.0000` | `0.0053` | `0.2263` / `0.4175` / `0.6390` |
| `block_full` (`1024`-dim) | `3` | `120` | `68.415` / `176.918` / `485.248` | `1.0000` (`40/40`) | `1` / `13.0` / `70` (`0`) | `1.0000` | `0.0108` | `0.6602` / `0.7774` / `0.8583` |
| `block_full` (`1024`-dim) | `5` | `200` | `87.235` / `222.432` / `423.142` | `1.0000` (`40/40`) | `1` / `7.0` / `43` (`0`) | `1.0000` | `0.0100` | `0.6867` / `0.7951` / `0.8833` |
| `block_full` (`1024`-dim) | `8` | `320` | `108.307` / `309.616` / `561.258` | `1.0000` (`40/40`) | `1` / `4.0` / `38` (`0`) | `1.0000` | `0.0070` | `0.7078` / `0.8215` / `0.9134` |

**Observations (provisional, `expert_count = 0`):**
- **Convergence & Stability:** `cluster_topics` achieved **`100.0%` (`40/40`)** Voronoi fixed-point convergence within `max_iter=25` and **`0` empty clusters** across every regime and `k` value.
- **Keyword Distinctiveness:** **`100.0%`** of clusters across all `1,920` generated clusters had unique non-empty keyword tuples within their document overlay, with mean sibling Jaccard overlap **`0.0053`–`0.0117`**.
- **Block Granularity Latency:** Full `1024`-dim block clustering stays near `~70–110 ms` median per document (`40` docs total in `3.9–5.7 s`), making block-level overlays directly interactive even in pure stdlib Python.

---

## 4. `1024`-dim Full vs `128`-dim Document-Centered PCA (`D-193`) Comparison

Fitted via `analysis.exemplar_index.fit_pca_projection(..., n_components=128, center_by_document=True)` on the `7,581` sentence vectors (`fit_ms = 4,724.781 ms`, `project_ms = 6,258.519 ms`). Partition agreement per document was measured with pure-stdlib Hubert-Arabie Adjusted Rand Index (ARI):

| `k` | Docs | ARI Min | ARI Median | ARI Mean | ARI p95 | ARI Max | Full Median (ms) | PCA Median (ms) | Median Speedup | Total Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3` | `40` | `0.0158` | `0.3621` | `0.3944` | `0.7802` | `0.9110` | `633.026` | `74.537` | **`8.49×`** | **`8.69×`** |
| `5` | `40` | `0.1749` | `0.3492` | `0.3681` | `0.5266` | `0.6917` | `810.916` | `106.510` | **`7.61×`** | **`7.62×`** |
| `8` | `40` | `0.1177` | `0.3090` | `0.3110` | `0.4788` | `0.5646` | `937.710` | `137.684` | **`6.81×`** | **`6.54×`** |

**Interpretation:**
- `128`-dim document-centered PCA cuts pure-stdlib sentence clustering wall latency by **`6.81×`–`8.49×`** (bringing median per-document latency down from `633–938 ms` to `75–138 ms`).
- Document-centering removes the shared per-document anisotropy cone of raw `BAAI/bge-m3` embeddings (median cosine similarity to centroid moves from `0.717–0.742` to `0.290–0.418`), yielding noticeably more balanced cluster sizes (`min` `24/12/6` vs `6/2/1`; `max` `117/83/59` vs `176/113/87`) and slightly lower sibling keyword overlap (`0.0053–0.0067` vs `0.0072–0.0117`).
- Because median ARI is `0.31–0.36`, `128`-dim document-centered PCA produces meaningfully different partitions from raw `1024`-dim clustering rather than an identical approximation; choosing between raw vs document-centered PCA for `TP-01` belongs in the expert `G-11` evaluation.

---

## 5. Invariant Verifications (`I2`, `I4`, `I6`, `I8`, `I9`)

- **`I2` (strict within-level clustering):** Passing a mixed `[sentence_unit, block_unit]` list to `cluster_topics` raised `CrossLevelError` (`i2_cross_level_error_raised = true`).
- **`I6` (default-OFF gating):** `experiments/results/G-11.md` is absent (`g11_file_exists = false`, `g11_gate_passed = false`); `emit_topic_signals(overlay)` with default flags returned **`0` signals**.
- **`I4` (signal contract):** Counterfactual in-memory enabled-flag emission (`SignalFlag("topic", ("G-11",), enabled=True)`) emitted `118/118` `Signal`s with `layer = "provisional"`, `method_ref = "tp-01-topic-overlay"`, finite `confidence in [0.0, 1.0]`, and `lint_non_directive_label(METHOD_REF)` clean.
- **`I8` (no aggregate quality/coherence score):** `assert_no_i8_keys` clean on all JSON payloads; `scripts/lint_no_aggregate.py` clean on default targets and `analysis/live_topic_pilot.py`.
- **`I9` (offline / zero top-level ML imports / safe paths):** Verified by AST test (`torch`/`transformers`/`numpy`/`scipy`/`sklearn`/`safetensors` absent at top level), `local_files_only=True`, and safe-path guards rejecting private/tracked paths.

---

## 6. Residuals & Next Steps

1. **Not a `G-11` gate verdict (`I6`):** All figures are **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD)**. Passing `G-11` requires expert usefulness evaluation on real drafts; `experiments/results/G-11.md` remains absent and `"topic"` stays default-OFF.
2. **Corpus scale bound:** `analysis/live_topic_pilot.py` holds the `7,581` sentence and `1,920` block vectors in memory during PCA fitting and per-document clustering; a `100k`-unit corpus bound remains untested.
3. **Raw `1024`-dim vs `128`-dim document-centered PCA choice:** Document-centered `128`-dim PCA is `6.8×–8.5×` faster and yields more balanced clusters, but median ARI vs raw `1024`-dim is `0.31–0.36`; future `G-11` expert evaluation should compare both variants.
4. **PCA function naming note:** The assignment referenced `analysis.exemplar_index.fit_document_centered_pca`; the implemented symbol in `analysis/exemplar_index.py` is `fit_pca_projection(..., center_by_document=True)` (used directly here without modifying `analysis/exemplar_index.py`).
