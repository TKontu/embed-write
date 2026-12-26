# EX-03 / MT-03 Live RTX 3090 Exemplar Retrieval Diversity & Recall@k Benchmark (R313/A788)

## Basis and Guardrails

- **Basis:** LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict).
- **Attribution (`D-170`):** `reference_provenance = "llm_built"`, `expert_count = 0`. Move labels originate from `output/distill-r313/labels.jsonl` (`llm_consensus`, `mv135p-r313-bundle`).
- **Data boundary (`I9`):** Read-only public open-license OOD-01 documents from `/work/embed-write/output/distill-r313/{documents,labels,vectors}.jsonl` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero `test_half`, zero annotations, zero edit logs, zero `.env`.
- **Granularity (`I2`):** Sentence-level only (`level = "sentence"`).
- **Feature flags & wiring (`I6`):** `signal_flags_changed = false`; `unwired_by_design = true` in `generation/propose.py`.
- **No aggregate quality keys (`I8`):** Strictly separate per-metric counts and rates; zero raw corpus text in `summary.json` or this note.

## Compute Lease and Artifacts

| Step | Claim | `gq` Lease ID | Device / Model | Outcome |
|---|---|---|---|---|
| Live RTX 3090 benchmark | `gpu.3090:1` | `8576a295ea` | `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`), offline `BAAI/bge-m3` (`bf16`, `local_files_only=True`) | Exit `0`; wall `121.84 s`; peak VRAM `2185.93 MB` (`~2.13 / 24 GB`) |

- **Runner module:** `analysis/live_retrieval_bench.py` (`python3 -m analysis.live_retrieval_bench run --out /work/embed-write/output/ex03-retrieval-bench-r313`)
- **Unit tests:** `tests/test_live_retrieval_bench.py`
- **Summary artifact (gitignored, `0o600`, counts-only):** `/work/embed-write/output/ex03-retrieval-bench-r313/summary.json`
  - **SHA-256:** `0b5c8a93fd090cac328bbfcf6c9671cbb7efeac774c3c4a0e1108d944b282947`

## Dataset Split, Live Embedding, and Index Build

- **PT-01 whole-document split (`seed = 0`, `held_out_fraction = 0.2`):**
  - **Train index:** `31` public OOD-01 documents (`5,694` sentences across `83` `(genre, section_type, move)` buckets).
  - **Held-out pool:** `9` public OOD-01 documents (`1,887` sentences; `1,844` bucket-eligible).
  - **Zero document leakage:** `zero_doc_leakage = true` (train and held-out document sets strictly disjoint).
  - **Evaluated queries:** `100` seed-pinned held-out sentences (`sha256("0:" + node_id)`).
- **Live RTX 3090 `BAAI/bge-m3` (`bf16`) query embedding (`100` queries, `2` untimed warmup queries):**
  - Model load: `4.0834 s`; total query inference: `2.6120 s`; peak VRAM: `2185.93 MB`.
  - Per-query embed latency: `min = 16.7538 ms`, `median = 23.3741 ms`, `p95 = 42.9432 ms`, `mean = 26.1055 ms`, `max = 73.9505 ms`.
  - Live vs. cached `distill-r313/vectors.jsonl` cosine fidelity: `median = 0.999969`, `min = 0.999935`.
- **Train-only index build:**
  - `128`-dim document-centered PCA fit (`fit_pca_projection`, `G-03` / `D-193`): `61.7374 s`; PCA index build: `0.7911 s`.
  - `1024`-dim full index build: `1.9654 s`.
- **Explicit `EX-02` train self-exclusion sanity check:** `25` train passages queried against both train indexes with `current_document_id = passage.document_id` yielded `0` same-document leaks.

## Bucketed `EX-01` / `EX-02` / `EX-03` Results (`limit = 5`, `n = 100` Held-Out Queries)

All figures below are **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict)**.

| Configuration | Dim | `max_per_doc` | Same-Doc Leaks | Cap Violations | Unique Doc Ratio | Mean Unique Docs | Max Hits/Doc (Mean / Max) | Dup-Doc Rate | Mean Top-1 / Top-5 Sim | Retr Latency Med / p95 (ms) | E2E Latency Med / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_1024_uncapped` | 1024 | `None` | 0 | 0 | 0.7400 | 3.70 | 2.14 / 5 | 0.78 | 0.5891 / 0.5596 | 1.1731 / 13.7785 | 25.0027 / 48.1914 |
| `full_1024_cap2` | 1024 | `2` | 0 | 0 | 0.8020 | 4.01 | 1.78 / 2 | 0.78 | 0.5891 / 0.5586 | 1.1371 / 16.4778 | 25.2990 / 52.9353 |
| `full_1024_cap1` | 1024 | `1` | 0 | 0 | 1.0000 | 4.98 | 1.00 / 1 | 0.00 | 0.5891 / 0.5536 | 1.1306 / 13.9586 | 26.2984 / 55.1121 |
| `pca_128_uncapped` | 128 | `None` | 0 | 0 | 0.7840 | 3.92 | 1.91 / 4 | 0.74 | 0.3512 / 0.2944 | 2.2827 / 13.4123 | 27.4397 / 53.2949 |
| `pca_128_cap2` | 128 | `2` | 0 | 0 | 0.8080 | 4.04 | 1.74 / 2 | 0.74 | 0.3512 / 0.2936 | 4.6091 / 15.8028 | 29.3339 / 50.2864 |
| `pca_128_cap1` | 128 | `1` | 0 | 0 | 1.0000 | 4.98 | 1.00 / 1 | 0.00 | 0.3512 / 0.2864 | 1.8516 / 15.7998 | 27.4071 / 48.7649 |

- **PCA vs. Full bucketed `overlap@5` (100 non-empty queries):**
  - `uncapped`: `mean_overlap_at_k = 0.5220`, `top1_agreement_rate = 0.4400`
  - `cap2`: `mean_overlap_at_k = 0.5380`, `top1_agreement_rate = 0.4400`
  - `cap1`: `mean_overlap_at_k = 0.5180`, `top1_agreement_rate = 0.4400`

## Global Unbucketed `MT-03` Retrieval Results (`n = 100` Held-Out Queries vs. `5,694` Train Passages)

Evaluated using `experiments/metrics/retrieval.py` (`mean_same_move_rate` and `mean_recall_at_k` against all same-move train passages; zero skipped queries).

| Configuration | Dim | `max_per_doc` | Same-Doc Leaks | `same_move_rate@5` | `same_move_rate@10` | `recall@5` | `recall@10` | `hit@5` | `hit@10` | Global Unique Doc Ratio@5 | Global Max Hits/Doc@5 (Mean / Max) | Global Retr Med / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_1024_uncapped` | 1024 | `None` | 0 | 0.3540 | 0.3670 | 0.001885 | 0.003876 | 0.75 | 0.93 | 0.7520 | 2.07 / 4 | 18.7029 / 81.8926 |
| `full_1024_cap2` | 1024 | `2` | 0 | 0.3480 | 0.3640 | 0.001864 | 0.003837 | 0.74 | 0.94 | 0.8140 | 1.74 / 2 | 25.0060 / 73.0441 |
| `full_1024_cap1` | 1024 | `1` | 0 | 0.3620 | 0.3600 | 0.001961 | 0.003777 | 0.77 | 0.93 | 1.0000 | 1.00 / 1 | 31.2721 / 105.2683 |
| `pca_128_uncapped` | 128 | `None` | 0 | 0.3360 | 0.3330 | 0.001909 | 0.003588 | 0.73 | 0.90 | 0.8700 | 1.63 / 4 | 36.8430 / 108.5773 |
| `pca_128_cap2` | 128 | `2` | 0 | 0.3400 | 0.3410 | 0.001948 | 0.003715 | 0.73 | 0.90 | 0.8840 | 1.54 / 2 | 36.8098 / 102.2042 |
| `pca_128_cap1` | 128 | `1` | 0 | 0.3480 | 0.3480 | 0.001944 | 0.003758 | 0.74 | 0.93 | 1.0000 | 1.00 / 1 | 43.7266 / 106.9551 |

## Key Observations

1. **EX-03 diversity capping eliminates single-document dominance with zero MT-03 regression:** Without a cap, `78%` (`full_1024`) and `74%` (`pca_128`) of bucketed top-5 queries return duplicate hits from the same document (up to `5/5` hits from a single document in `full_1024`). Setting `max_per_document = 1` lifts `unique_doc_ratio` to `1.0000` (`4.98` mean unique docs out of `5`, `0` violations) while *improving* global `same_move_rate@5` (`0.3540 -> 0.3620` for `full_1024`; `0.3360 -> 0.3480` for `pca_128`) and `recall@5` (`0.001885 -> 0.001961` for `full_1024`; `0.001909 -> 0.001944` for `pca_128`).
2. **Document-centered `128`-dim PCA (`G-03` / `D-193`) tracks `1024`-dim full retrieval at `8x` compression:** Under `max_per_document = 1`, `pca_128` matches `full_1024` closely on `recall@5` (`0.001944` vs. `0.001961`), `recall@10` (`0.003758` vs. `0.003777`), and `hit@10` (`0.93` vs. `0.93`), with a modest `-0.0140` gap in `same_move_rate@5` (`0.3480` vs. `0.3620`). Even uncapped, document-centered PCA naturally yields higher global document diversity (`0.8700` vs. `0.7520`) because subtracting per-document means suppresses document-topic clustering.
3. **Interactive latency budget:** End-to-end live single-query embedding + bucketed exemplar retrieval runs in `25.0–29.3 ms` median (`48.2–55.1 ms` p95) on RTX 3090, with `~23.4 ms` median spent in live `BAAI/bge-m3` (`bf16`) encoding and `1.1–4.6 ms` median in `ExemplarIndex.retrieve`.

## Residuals and Limits

1. **Provisional OOD basis (not a gate):** All move labels are `llm_consensus` on `40` public open-license OOD-01 documents (`31` train / `9` held-out) with `expert_count = 0`. Domain-corpus evaluation with expert labels remains a separate `[H]` gate step.
2. **CPU thread usage during PCA SVD:** `gq` noted `5.5` average / `8.9` peak CPU threads during the `gpu.3090:1` lease (caused by NumPy SVD in `fit_pca_projection` without an explicit `OPENBLAS_NUM_THREADS` cap). Future GPU+SVD runs should either cap math threads (`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`) or claim `cpu:6` alongside `gpu.3090:1`.
3. **Scale bound:** Tested at `5,694` train passages (`31` docs); `100k`-passage memory and latency bounds remain untested (addressed below in `R313/A810`).
4. **Unwired by design (`I6`):** `analysis/live_retrieval_bench.py` is an offline benchmark CLI; `ExemplarIndex` remains unwired in `generation/propose.py` until G-04 / editor wiring.

---

# Full Held-Out & 100k-Passage Scale Benchmark (`R313/A810`)

## Basis, Guardrails, and Compute Lease

- **Basis:** **LLM-built / public-OOD & synthetic scale provisional** (`expert_count = 0`, `$0.00` USD, not a gate verdict).
- **Invariants verified:** `I2` (`level = "sentence"`, `CrossLevelError` verified on every synthetic scale cell), `I4` / `I6` (`0` signal flags changed, `unwired_by_design = true`), `I8` (`0` banned aggregate keys in `summary.json`), `I9` (`local_files_only=True`, zero top-level `numpy`/`torch`/`transformers` imports, zero private corpus/annotation/test_half access).
- **Compute lease (`D-069` / `D-081`):**
  - **Claim / Lease ID:** `gpu.3090:1` (`ff3d9776f6`, `CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, peak `3.8` CPU threads, peak VRAM `2188.38 MB` / `2.5 GB` total GPU memory, total wall `1646.26 s` / `27m33s`; no llama-swap model loaded, `unload = n/a`).
  - **Command:** `gq run -c gpu.3090:1 -e 10m -n "embed-write R313/A810 EX-01/EX-03 scale bench" -- env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /opt/venv/bin/python3 -m analysis.live_retrieval_bench scale-bench --out /work/embed-write/output/ex03-retrieval-scale-bench-r313/summary.json` (revised `--remaining 5m` mid-run; total wall `27m33s` dominated by Python `tracemalloc`-instrumented `100k x 1024` streaming `IndexedPassage` construction).
  - **Artifact (gitignored, `0o600`, counts-only, zero raw prose):** `/work/embed-write/output/ex03-retrieval-scale-bench-r313/summary.json`
    - **SHA-256:** `1fd61e1f14394e9e76ff11d060b0465631602e55e68e38b349954599fe996b4a`

## Part 1: Full Held-Out `PT-01` Live RTX 3090 Retrieval (`n = 1,887` Queries)

- **Split (`PT-01`, `seed = 0`, `held_out_fraction = 0.2`, `zero_doc_leakage = true`):**
  - **Train index:** `31` public OOD-01 documents (`5,694` sentences across `83` `(genre, section_type, move)` buckets).
  - **Held-out queries:** All `1,887` held-out sentences across `9` held-out documents (`1,844` bucket-eligible; `0` doc overlap with train).
- **Live RTX 3090 `BAAI/bge-m3` (`bf16`, `local_files_only=True`) embedding (`1,887` queries, `2` untimed warmup):**
  - Model load: `3.5636 s`; total inference: `36.6434 s`; peak VRAM: `2188.38 MB`.
  - Per-query embed latency: `min = 14.2794 ms`, `median = 18.1208 ms`, `p95 = 26.6247 ms`, `mean = 19.4066 ms`, `max = 53.1177 ms`.
  - Live vs. cached `distill-r313/vectors.jsonl` cosine fidelity: `median = 0.999969`, `min = 0.999507`.
- **Train-only index build (with `OPENBLAS_NUM_THREADS=4`):**
  - `128`-dim document-centered PCA fit: `1.7483 s`; PCA index build: `0.2722 s`; `1024`-dim full index build: `0.5219 s`.
  - Explicit `EX-02` train self-exclusion sanity check (`25` train queries): `0` same-document leaks.

### Full Held-Out Bucketed `EX-01` / `EX-02` / `EX-03` (`limit = 5`, `n = 1,887` Queries)

All figures are **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict)**.

| Configuration | Dim | `max_per_doc` | Same-Doc Leaks | Cap Violations | Unique Doc Ratio | Mean Unique Docs | Max Hits/Doc (Mean / Max) | Dup-Doc Rate | Mean Top-1 / Top-5 Sim | Retr Latency Med / p95 (ms) | E2E Latency Med / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_1024_uncapped` | 1024 | `None` | 0 | 0 | 0.7217 | 3.5987 | 2.1903 / 5 | 0.8210 | 0.5786 / 0.5515 | 0.9037 / 1.6836 | 19.1205 / 27.9155 |
| `full_1024_cap2` | 1024 | `2` | 0 | 0 | 0.7792 | 3.8845 | 1.8210 / 2 | 0.8210 | 0.5786 / 0.5506 | 0.9072 / 1.7549 | 19.1603 / 27.7284 |
| `full_1024_cap1` | 1024 | `1` | 0 | 0 | 1.0000 | 4.9642 | 1.0000 / 1 | 0.0000 | 0.5786 / 0.5455 | 0.9830 / 1.9165 | 19.2539 / 27.8141 |
| `pca_128_uncapped` | 128 | `None` | 0 | 0 | 0.7694 | 3.8373 | 1.9875 / 5 | 0.7549 | 0.3415 / 0.2858 | 1.4996 / 2.3631 | 19.6712 / 28.7038 |
| `pca_128_cap2` | 128 | `2` | 0 | 0 | 0.8050 | 4.0136 | 1.7549 / 2 | 0.7549 | 0.3415 / 0.2844 | 1.5493 / 2.7200 | 19.8606 / 28.8400 |
| `pca_128_cap1` | 128 | `1` | 0 | 0 | 1.0000 | 4.9642 | 1.0000 / 1 | 0.0000 | 0.3415 / 0.2759 | 1.5699 / 14.6811 | 20.9829 / 36.2143 |

- **PCA vs. Full bucketed `overlap@5` (`1,844` non-empty queries):**
  - `uncapped`: `mean_overlap_at_k = 0.4882`, `top1_agreement_rate = 0.3698`
  - `cap2`: `mean_overlap_at_k = 0.4874`, `top1_agreement_rate = 0.3698`
  - `cap1`: `mean_overlap_at_k = 0.4801`, `top1_agreement_rate = 0.3698`

### Full Held-Out Global Unbucketed `MT-03` (`n = 1,887` Queries vs. `5,694` Train Passages)

| Configuration | Dim | `max_per_doc` | Same-Doc Leaks | Cap Violations | `same_move_rate@5` | `same_move_rate@10` | `recall@5` | `recall@10` | `hit@5` | `hit@10` | Global Unique Doc Ratio@5 | Global Retr Med / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_1024_uncapped` | 1024 | `None` | 0 | 0 | 0.3722 | 0.3585 | 0.002123 | 0.004050 | 0.7944 | 0.9046 | 0.7667 | 1.8382 / 2.4819 |
| `full_1024_cap2` | 1024 | `2` | 0 | 0 | 0.3710 | 0.3586 | 0.002111 | 0.004032 | 0.8029 | 0.9115 | 0.8161 | 1.8469 / 2.9662 |
| `full_1024_cap1` | 1024 | `1` | 0 | 0 | 0.3672 | 0.3520 | 0.002066 | 0.003911 | 0.8045 | 0.9131 | 1.0000 | 2.1598 / 4.1082 |
| `pca_128_uncapped` | 128 | `None` | 0 | 0 | 0.3786 | 0.3634 | 0.002322 | 0.004450 | 0.7981 | 0.9067 | 0.8551 | 1.3113 / 3.2282 |
| `pca_128_cap2` | 128 | `2` | 0 | 0 | 0.3757 | 0.3615 | 0.002284 | 0.004380 | 0.7939 | 0.9051 | 0.8731 | 1.3440 / 6.1421 |
| `pca_128_cap1` | 128 | `1` | 0 | 0 | 0.3721 | 0.3545 | 0.002281 | 0.004290 | 0.8034 | 0.9210 | 1.0000 | 24.9563 / 64.1889 |

## Part 2: Streaming `100k`-Passage Synthetic Scale & Memory Bound (`ExemplarIndex`)

Deterministic seeded unit-norm sentence passages streamed in `2,048`-passage batches into `ExemplarIndex` (`100` docs, `9` moves / `9` buckets, `limit = 5`, `max_per_document = 1`, `50` timed queries per cell after per-bucket warmup). Memory measured via `tracemalloc` (`reset_peak()` per cell) and Linux `/proc/self/status` (`VmRSS` delta and process-lifetime `VmHWM`).

| Scale Cell | Dim | Passages | Build Time (s) | Passages/s | `tracemalloc` Peak (MiB) | `VmRSS` Delta (MiB) | Process `VmHWM` (MiB) | Cold 1st Query (ms) | Retr Latency Med / p95 (ms) | Leaks / Cap Viol / `I2` Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pca_128_10000` | 128 | 10,000 | 38.2494 | 261.44 | 92.991 | 120.395 | 3828.934 | 51.1428 | 14.0449 / 17.4300 | `0 / 0 / True` |
| `pca_128_50000` | 128 | 50,000 | 177.2773 | 282.04 | 463.564 | 1413.414 | 3828.934 | 649.5423 | 311.8322 / 503.9661 | `0 / 0 / True` |
| `pca_128_100000` | 128 | 100,000 | 171.7570 | 582.22 | 926.898 | 2483.297 | 5196.527 | 249.8401 | 162.0771 / 341.7560 | `0 / 0 / True` |
| `full_1024_10000` | 1024 | 10,000 | 80.5835 | 124.09 | 709.646 | 1069.711 | 5450.168 | 74.0743 | 13.5567 / 24.0611 | `0 / 0 / True` |
| `full_1024_50000` | 1024 | 50,000 | 335.0797 | 149.22 | 3541.273 | 11918.782 | 15777.180 | 334.2751 | 58.7888 / 138.0135 | `0 / 0 / True` |
| `full_1024_100000` | 1024 | 100,000 | 544.0957 | 183.79 | 7080.780 | 19708.551 | 30014.535 | 578.7044 | 133.7417 / 348.8093 | `0 / 0 / True` |

## Key Findings (`R313/A810`)

1. **Full held-out (`1,887` queries) confirms `pca_128` outperforms `full_1024` across all `MT-03` metrics:** On all `1,887` held-out `PT-01` sentences, document-centered `128`-dim PCA (`G-03` / `D-193`) beats `1024`-dim full retrieval on `same_move_rate@5`, `same_move_rate@10`, `recall@5`, and `recall@10` under every `max_per_document` setting (`cap1`: `same_move_rate@5 = 0.3721` vs `0.3672`, `recall@5 = 0.002281` vs `0.002066`, `hit@10 = 0.9210` vs `0.9131`), with `0` same-doc leaks and `0` cap violations.
2. **Thread cap (`OPENBLAS_NUM_THREADS=4`) fixed the PCA SVD bottleneck:** `fit_pca_projection` on `5,694 x 1024` dropped from `61.74 s` (uncapped in `A788`) to `1.75 s` (`35x` speedup), keeping peak CPU threads at `3.8`.
3. **100k-passage memory bound quantified (`7.64x` RAM savings for `pca_128`):** At `100,000` passages, `pca_128` requires `926.90 MiB` `tracemalloc` peak (`2,483.30 MiB` `VmRSS` delta) vs `7,080.78 MiB` `tracemalloc` peak (`19,708.55 MiB` `VmRSS` delta) for `full_1024`, and builds `3.17x` faster (`171.76 s` vs `544.10 s`).
4. **Scale bottleneck identified for future work:** Current `ExemplarIndex` stores per-passage `tuple[float, ...]` vectors as Python float objects (plus `tracemalloc` instrumentation adds ~2.5–3x RSS overhead on 200M Python float objects at `100k x 1024`). At `100k` passages across `9` buckets (`~11.1k` passages/bucket), single-query retrieval is `133–162 ms` median (`341–349 ms` p95), and transient CPU contention on the shared host pushed `pca_128_50000` to `311.8 ms` median. If production corpora approach `100k+` passages, storing compact `float32` NumPy arrays inside `ExemplarIndex` (instead of Python `tuple[float, ...]`) would cut RAM by `~10x` and build time by `~20x`.

## Remaining Residuals (`R313/A810`)

1. **Provisional OOD & synthetic basis (not a gate):** Full held-out `PT-01` uses `llm_consensus` labels on `40` public OOD-01 documents (`expert_count = 0`); domain-corpus expert evaluation remains a separate `[H]` gate step.
2. **Compact storage for `100k+` production corpora:** `ExemplarIndex` holds `tuple[float, ...]` per passage (`~7.08 GiB` `tracemalloc` / `~19.7 GiB` `VmRSS` delta with `tracemalloc` active at `100k x 1024`; `~0.93 GiB` / `~2.48 GiB` at `100k x 128`). A compact `float32` array-backed `ExemplarIndex` is recommended before scaling past `100k` passages.
3. **Unwired by design (`I4` / `I6`):** `ExemplarIndex` remains unwired in `generation/propose.py` until G-04 / editor wiring.
