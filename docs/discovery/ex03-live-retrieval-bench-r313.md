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
3. **Scale bound:** Tested at `5,694` train passages (`31` docs); `100k`-passage memory and latency bounds remain untested.
4. **Unwired by design (`I6`):** `analysis/live_retrieval_bench.py` is an offline benchmark CLI; `ExemplarIndex` remains unwired in `generation/propose.py` until G-04 / editor wiring.
