# EX-01 / EX-02 Live 128-Dim Document-Centered PCA Exemplar Index (R313 / A740)

## Basis and provenance

- **Attribution:** **LLM-built (provisional)** — `BAAI/bge-m3` embeddings + `mv135p-r313/bundle` move labels on public open-license OOD documents (`reference_provenance = "llm_built"`, `expert_count = 0`; no expert judgment).
- **Population:** `40` public open-license OOD documents (`7,581` sentences: `5,197` arXiv + `2,384` Project Gutenberg) from private gitignored `/work/embed-write/output/distill-r313/{labels.jsonl,documents.jsonl,vectors.jsonl}` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero private corpus document IDs, zero `test_half`, zero `MV-33`, `$0.00` USD.
- **PT-01 document-level split (`seed=0`, `held_out_fraction=0.2`):** `31` train documents (`5,694` sentences) and `9` held-out documents (`1,887` sentences; `1,844` eligible with `>= 2` documents in their `(genre, section_type, move)` bucket).
- **Embeddings & PCA (G-03 passed default, D-193):** `BAAI/bge-m3` `1024`-dim sentence embeddings projected via `analysis.exemplar_index.fit_pca_projection(..., n_components=128, center_by_document=True)` (`DEFAULT_PCA_DIMS = 128`). *(Note: the assignment premise text referenced `fit_document_centered_pca`; the exported symbol in `analysis/exemplar_index.py` is `fit_pca_projection` with `center_by_document=True`.)*
- **Invariants:** Strictly offline (`I9`), Gate Python compatible (stdlib + NumPy only, zero `torch` import), sentence-level only (`I2`), no signal flag or gate changed (`I6`), no aggregate quality/coherence score (`I8`), zero raw sentence text persisted.

## Execution environment and `gq` lease

| Stage | Lease ID | Claim | Thread Caps (D-081) | Runtime | Wall Time |
|---|---|---|---|---|---:|
| EX-01 live build & EX-02 bench | `2899137b66` | `cpu:4` | `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` | Gate Python (`/work/embed-write/.venv/bin/python`) | `94.8942 s` (`gq` reported 1.1 avg / 1.8 peak threads) |

- **Gitignored summary artifact:** `/work/embed-write/output/ex01-r313/ex01_summary.json` (counts-only, atomic write, zero raw text, zero I8 score keys).
- **Input artifact digests:**
  - `labels.jsonl` (`1,601,194` B): `2b94cb4e3c09ce15721cf960c9a2c8dabfc32933a472d9999459bfeb0b423b94`
  - `documents.jsonl` (`830,471` B): `49b79c9e0522aa5eb01a4c0e5bbf2019c2da4ef9ab20ebe3846913f637611244`
  - `vectors.jsonl` (`172,939,275` B): `ae7a13b663a3c4b63b76a02efa0e6abc45ef2f935276c8b644e8734ab4e84381`
  - `public.jsonl` (`2,426,355` B): `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`

## 128-dim document-centered PCA fit & footprint (`N = 7,581`)

| Metric | `1024`-dim Full | `128`-dim Document-Centered PCA | Ratio / Note |
|---|---:|---:|---|
| Vector dimension | `1,024` | `128` | `8.0x` compression (`12.5%`) |
| `float32` bytes / vector | `4,096` B | `512` B | `8.0x` reduction |
| `float32` total (`7,581` passages) | `31,051,776` B (`29.61 MiB`) | `3,881,472` B (`3.70 MiB`) | `-27,170,304` B |
| `float64` total (`7,581` passages) | `62,103,552` B (`59.23 MiB`) | `7,762,944` B (`7.40 MiB`) | `-54,340,608` B |
| PCA SVD fit wall time | n/a | `1.9659 s` | NumPy SVD (`center_by_document=True`) |
| `ExemplarIndex` build wall time | `3.2062 s` | `73.4900 s` | Pure-Python `PcaProjection.project` loop |

## `ExemplarIndex` bucket distribution (`(genre, section_type, move)`)

- **Total buckets:** `91` (`69` multi-document buckets with `>= 2` distinct documents).
- **Bucket sizes:** min `1`, median `25.0`, max `991` passages.
- **Genres:** `arxiv` (`5,197`), `gutenberg` (`2,384`).
- **Normalized section types:** `body` (`3,841`), `introduction` (`1,243`), `methods` (`1,235`), `results` (`525`), `discussion` (`363`), `background` (`184`), `conclusion` (`176`), `abstract` (`12`), `appendix` (`2`).
- **Top 5 buckets by passage count:**
  1. `("gutenberg", "body", "provide_background_or_context")`: `991` passages (`10` docs)
  2. `("arxiv", "introduction", "provide_background_or_context")`: `512` passages (`30` docs)
  3. `("gutenberg", "body", "explain_mechanism_or_cause")`: `420` passages (`10` docs)
  4. `("arxiv", "methods", "provide_background_or_context")`: `390` passages (`27` docs)
  5. `("arxiv", "body", "provide_background_or_context")`: `383` passages (`27` docs)

## EX-02 / EX-03 held-out retrieval benchmark (`200` queries, `k = 5`, `max_per_document = 2`)

Evaluated on `200` deterministic queries sampled from the `9` PT-01 held-out documents (`1,844` eligible held-out sentences):

- **Same-document leaks (`current_document_id` exclusion):** `0 / 200` queries (**PASSED**).
- **`max_per_document = 2` diversity violations (`EX-03`):** `0 / 200` queries (**PASSED**).
- **Non-empty queries:** `200 / 200`.

### Single-query retrieval latency

| Index Arm | Min (ms) | Median (ms) | P95 (ms) | Mean (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| `128`-dim document-centered PCA | `8.7588` | `15.3492` | `19.6150` | `15.2511` | `26.8284` |
| `1024`-dim full vector | `1.0366` | `19.6241` | `53.2022` | `23.3368` | `93.3682` |

`128`-dim PCA reduces p95 latency by **2.71x** (`19.62 ms` vs `53.20 ms`) and max latency by **3.48x** (`26.83 ms` vs `93.37 ms`) on large buckets. The higher `min_ms` (`8.76 ms` vs `1.04 ms`) reflects the fixed pure-Python `128 x 1024` projection cost per query in `PcaProjection.project`, which dominates on tiny buckets and is amortized on large buckets.

### Top-5 neighbour ID overlap (`overlap@5`: `128`-dim document-centered PCA vs `1024`-dim uncentered full)

| Metric | Value (`N = 200` queries) |
|---|---:|
| Mean `overlap@5` | `0.5050` (`50.50%`) |
| Median `overlap@5` | `0.6000` (`3 / 5` shared neighbour IDs) |
| Exact top-1 agreement rate | `0.3900` (`39.00%`) |

*(Interpretation note: the `128`-dim arm applies D-193 document-centering before projection to suppress per-document topical drift, whereas the `1024`-dim baseline uses raw uncentered cosine; half of the top-5 neighbours overlap directly while the remaining shifts reflect document-mean removal and subspace compression.)*

## Connections, limits, and residuals

1. **Unwired by design (`I6`):** `analysis/live_exemplar_index.py` is a standalone CLI builder/benchmark unwired in `generation/propose.py` by design; no editor signal flag or gate was changed.
2. **LLM-built provisional labels (`expert_count = 0`):** All move labels come from `mv135p-r313/bundle` on public OOD papers, not expert judgment on the private corpus.
3. **100k-passage scale bound untested:** This live run indexed `7,581` passages (`40` docs). In pure-Python `PcaProjection.project`, indexing `7,581` passages took `73.49 s` (`~9.7 ms/passage`), so scaling to `100k` passages would benefit from vectorized NumPy batch projection during index construction; memory and latency at `100k` passages remain untested.

---

## Vectorized NumPy re-benchmark (R313 / A754)

Lazy-imported NumPy vectorization (with pure-stdlib fallback preserving stdlib-only module import) was added to `PcaProjection.project`, `ExemplarIndex.from_passages`, and `ExemplarIndex.retrieve` (with a per-bucket `float64` unit-vector matrix cache invalidated on `add()`), and `analysis/live_exemplar_index.py` was updated to build `pca_index` via `ExemplarIndex.from_passages`.

- **Basis:** **LLM-built / public open-license (provisional)** — same `40` public open-license OOD documents (`7,581` sentences, identical input SHA-256 digests), `reference_provenance = "llm_built"`, `expert_count = 0`, `$0.00` USD, offline (`I9`), sentence-level only (`I2`), no signal flag changed (`I6`), zero `I8` score keys, zero raw text persisted.
- **Execution environment & `gq` lease:** Lease `87af003b97` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, Gate Python `/work/embed-write/.venv/bin/python`).
- **Gitignored summary artifact:** `/work/embed-write/output/ex01-r313-vec/ex01_summary.json` (counts-only, atomic write).

### Before vs. after speedup (`N = 7,581` passages, `200` held-out queries)

| Metric | Before (R313 / A740, pure-Python) | After (R313 / A754, vectorized NumPy) | Speedup |
|---|---:|---:|---:|
| Total CLI wall time | `94.8942 s` | `9.7979 s` | **9.69x** |
| PCA SVD fit (`128`-dim) | `1.9659 s` | `1.7266 s` | **1.14x** |
| `128`-dim PCA `ExemplarIndex` build | `73.4900 s` | `0.3180 s` | **231.10x** |
| `1024`-dim full `ExemplarIndex` build | `3.2062 s` | `0.6881 s` | **4.66x** |
| `128`-dim PCA retrieval — min | `8.7588 ms` | `0.7673 ms` | **11.42x** |
| `128`-dim PCA retrieval — median | `15.3492 ms` | `0.9961 ms` | **15.41x** |
| `128`-dim PCA retrieval — p95 | `19.6150 ms` | `1.9894 ms` | **9.86x** |
| `128`-dim PCA retrieval — mean | `15.2511 ms` | `1.1681 ms` | **13.06x** |
| `128`-dim PCA retrieval — max | `26.8284 ms` | `8.1897 ms` | **3.28x** |
| `1024`-dim full retrieval — median | `19.6241 ms` | `0.7165 ms` | **27.39x** |
| `1024`-dim full retrieval — p95 | `53.2022 ms` | `6.5432 ms` | **8.13x** |

### Parity & integrity verification (`200` queries, `k = 5`, `max_per_document = 2`)

- **Same-document leaks (`current_document_id` exclusion):** `0 / 200` (**PASSED**).
- **`max_per_document = 2` diversity violations (`EX-03`):** `0 / 200` (**PASSED**).
- **Non-empty queries:** `200 / 200`.
- **Mean `overlap@5`:** `0.5050` (exact match to prior `0.5050`, delta `0.0`).
- **Median `overlap@5`:** `0.6000` (exact match to prior `0.6000`).
- **Exact top-1 agreement rate:** `0.3900` (exact match to prior `0.3900`).
- **Residual:** `100k`-passage memory and latency bound (`O(N * d)` float64 during `from_passages` batch projection, `O(B * d)` cached per bucket) remains untested (`scale_bound_100k_tested = false`).

---

## ModernBERT Fast-Path Exemplar Index Ablation (R313 / A857)

### Basis and provenance

- **Attribution:** **LLM-built / public-OOD provisional** (`reference_provenance = "llm_built"`, `expert_count = 0`, `$0.00` USD, offline `I9`, unwired by design, **not a gate verdict**).
- **Population:** All `40` public open-license OOD-01 documents (`259` sections, `7,581` sentences; exact `node_id` alignment verified) from read-only `/work/embed-write/output/distill-r313/` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero private corpus document IDs, zero `test_half`, zero `MV-33`.
- **PT-01 whole-document split (`seed=0`, `held_out_fraction=0.2`):** `31` train documents (`5,694` sentences) indexed and `9` held-out documents (`1,887` sentences) queried with `0` document overlap. A single **train-only** `128`-dim document-centered PCA projection (`D-193`, `fit_seconds = 5.7242 s`) is shared across all 4 arms.
- **Models compared:**
  - Teacher reference (`arm_teacher_labels`): `distill-r313` LLM-built teacher move labels (`mv135p-r313/bundle`).
  - CPU ONNX MLP (`arm_onnx_fast_labels`): `DS-03` `r313-mlp-candidate.onnx` (`CPUExecutionProvider`, `intra_op_num_threads=1`). *Methodological caveat:* `r313-mlp-candidate.onnx` was distilled on the `31` `distill-r313` train documents, giving `arm_onnx_fast_labels` an in-sample advantage on the indexed train passages, whereas `ModernBertFastPathScorer` is evaluated completely out-of-sample on `public.jsonl`.
  - ModernBERT fast-path (`arm_modernbert_fast_labels` and `arm_modernbert_cautious_tau`): `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1/`, `bf16` SDPA, `model_version = hf:strict_5pct:d191=1:308dd93d6b7733ea`), unfiltered and filtered at `G-04` cautious threshold `tau = 0.7302` (`D-194`).
- **Invariants verified in-run:** `I2` (`CrossLevelError` raised on `query_level="paragraph"`), `I6` (`default_flags()` unchanged, all flags OFF including `move`), `I8`/`D-197` (zero aggregate quality/coherence/score keys), `I9` (strictly offline, zero top-level `torch`/`transformers`/`onnxruntime`/`numpy` imports), fail-closed tracked-repo output guard, atomic `0o600` zero-prose JSON artifacts.

### Execution environment, `gq` leases, and artifact digests

| Stage | Lease ID | Claim | Thread Caps (D-081) | Runtime / Device | Wall Time / Footprint |
|---|---|---|---|---|---|
| `score-modernbert` | `5462b01cf2` | `gpu.3090:1 cpu:4` | `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` | `/opt/venv/bin/python3` on NVIDIA GeForce RTX 3090 (`CUDA_VISIBLE_DEVICES=1`, `bf16` SDPA) | `16.0732 s` inference (`31.1867 s` total, `2.4813 s` model load), `2.1202 s/1k sents` (`471.66 sents/s`), section latency median `55.1861 ms` / p95 `102.7684 ms`, peak VRAM `909.624 MiB` |
| `ablate-modernbert` | `a344f34fde` | `cpu:4` | `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` | Gate Python (`/work/embed-write/.venv/bin/python`, CPU) | `49.1583 s` total (`5.7242 s` train-only PCA SVD fit; `gq` reported 0.9 avg / 1.7 peak threads) |

- **Gitignored `0o600` output artifacts (zero raw text):**
  - `/work/embed-write/output/ex01-exemplar-index-r313/modernbert/modernbert_predictions.json` (`1,323,256` B, mode `0o600`): `sha256 = f8b2071abcdf68756cf7579fb50fed9e5f93a4f272722a5a91465882bd67d0b1`
  - `/work/embed-write/output/ex01-exemplar-index-r313/modernbert/ablation_summary.json` (`6,525` B, mode `0o600`): `sha256 = 1ef2b08ea2072ddfdb0756300615bb9960362ddd3ec57bbb4e1d67c9f39e4139`
- **Additional input digest:**
  - `r313-mlp-candidate.onnx` (`67,062` B): `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7`

### 4-Arm EX-01 / EX-02 Retrieval Ablation (`1,887` held-out queries, `k = 3`, `max_per_document = 1`, `level = "sentence"`)

| Arm | Indexed Passages | Moves / Buckets | Train Teacher Agreement | Hit Rate (`>=1`) | Hit Rate (`==3`) | Top-3 Teacher-Move Precision (Micro) | Macro Query Precision | Same-Doc Leaks / Div. Viol. | Median / P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_teacher_labels` (upper bound) | `5,694` (`100.0%`) | `9` / `83` | `1.000000` | `0.977213` (`1,844/1,887`) | `0.969793` (`1,830/1,887`) | `1.000000` (`5,518/5,518`) | `1.000000` | `0` / `0` | `1.4212` / `4.4570` |
| `arm_onnx_fast_labels` (DS-03 ONNX MLP, in-sample train) | `5,694` (`100.0%`) | `9` / `77` | `0.690025` | `0.976153` (`1,842/1,887`) | `0.959194` (`1,810/1,887`) | `0.779543` (`4,268/5,475`) | `0.781488` | `0` / `0` | `1.3481` / `2.6505` |
| `arm_modernbert_fast_labels` (ModernBERT unfiltered, OOD) | `5,694` (`100.0%`) | `9` / `81` | `0.638743` | `0.977213` (`1,844/1,887`) | `0.973503` (`1,837/1,887`) | `0.731703` (`4,039/5,520`) | `0.732195` | `0` / `0` | `1.5399` / `5.3661` |
| `arm_modernbert_cautious_tau` (ModernBERT `tau = 0.7302`, OOD) | `3,671` (`64.47%`; `2,023` filtered) | `9` / `79` | `0.754018` | `0.977213` (`1,844/1,887`) | `0.961844` (`1,815/1,887`) | `0.810530` (`4,449/5,489`) | `0.808659` | `0` / `0` | `1.3139` / `3.6210` |

### Key findings and precision / coverage trade-off

1. **Cautious `G-04` filtering (`tau = 0.7302`, `D-194`) delivers the best fast-path purity and outperforms in-sample ONNX MLP:** Filtering out the `2,023` low-confidence ModernBERT predictions (`35.53%` of train passages) raises top-3 teacher-move precision by **+7.88 pp** (`0.731703 -> 0.810530`), beating `arm_onnx_fast_labels` by **+3.10 pp** (`0.810530` vs `0.779543`) even though ONNX was trained in-sample on those `31` documents.
2. **Minimal coverage cost:** Cautious filtering retains **100%** of `>=1` query hits (`0.977213`, `1,844/1,887`, `0.00 pp` delta vs unfiltered and teacher) and reduces `==3` full-k hit rate by only `-1.17 pp` (`0.973503 -> 0.961844`), remaining `+0.27 pp` above `arm_onnx_fast_labels` (`0.959194`), while keeping all `9` moves indexed across `79` buckets and trimming index size by `35.53%` (`5,694 -> 3,671`).
3. **Unfiltered ModernBERT vs. in-sample ONNX MLP:** Unfiltered ModernBERT achieves higher `==3` coverage (`+1.43 pp`, `0.973503` vs `0.959194`) and `>=1` coverage (`+0.11 pp`) than ONNX, but lower top-3 teacher-move precision (`-4.78 pp`, `0.731703` vs `0.779543`) on the `distill-r313` train split where ONNX was fit.
4. **Invariants & latency:** All 4 arms achieved `0` same-document leaks, `0` `max_per_document=1` violations, and `< 1.6 ms` median single-query retrieval latency (`1.3139 ms` median / `3.6210 ms` p95 for `arm_modernbert_cautious_tau`).
5. **Residuals:** All numbers are **LLM-built / public-OOD provisional** (`expert_count = 0`, not a gate verdict); `EX-01`/`EX-02` remain unwired in `generation/propose.py` (`I6`, `move` flag default-OFF); `100k`-passage memory and latency bounds remain untested.
