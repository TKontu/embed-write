# Move discovery over the R261 intake output (R261/A3, MV-02)

**What these figures are:** automatic counts made by the executor lane over seeded k-means clusters of
BGE-M3 embeddings. They are not expert judgment and not gate evidence. The genre is the demo
placeholder (`examples/demo/genre.json`), so every sentence has section type `unknown`, and k=8 is a
placeholder the planner chose. Clusters have no names and are not read as moves here: that reading
belongs to the expert (MV-01/MV-03). This record holds counts only. It contains no corpus text, titles,
authors or file names.

## Run

- Base SHA: `bff06fafc183f0a7b9f015a7d3bac367efd997c6` (branch `task/discovery-r261`)
- Input: R261 intake output, `converted/` (private, outside git, read-only), 65 documents in 7 areas
- Discovery: `.venv/bin/python -m experiments.move_discovery report <converted> examples/demo/genre.json <out>/move_discovery.json --embedder onnx --model-dir <bge-m3> --k 8 --max-per-doc 40 --max-per-type 2600`
  - exit 0, wall time 794 s (CPU only), peak RSS about 18.9 GB (largest python process, 10 s polling)
  - The first launch failed before Python started: the `/usr/bin/time` wrapper is not installed (exit 127, 0 s). The discovery itself ran once.
- Spread: `.venv/bin/python -m experiments.move_discovery spread <out>/move_discovery.json --out <out>/spread.json`, exit 0
- Embedder: `BAAI/bge-m3` via ONNX, 1024 dims, `model_version` `hf-unpinned`, not development-only; seed 0

## Sample

- Sentences seen: 73,560. Sentences sampled: 2,600 (one section type, `unknown`).
- Per-document sampled counts: min 40, median 40, max 40. All 65 documents reached the cap of 40. Each
  area's sampled total equals its document count times 40, and 65 × 40 = 2,600.

| Area | Documents | Sampled | Base share |
| --- | --- | --- | --- |
| biology | 7 | 280 | 0.108 |
| computing | 12 | 480 | 0.185 |
| engineering | 10 | 400 | 0.154 |
| essays | 5 | 200 | 0.077 |
| physics | 9 | 360 | 0.138 |
| social-science | 12 | 480 | 0.185 |
| top10 | 10 | 400 | 0.154 |

## Clusters (k=8, section type `unknown`)

| Cluster | Size | Docs | bio | comp | eng | ess | phys | soc | top10 | Top area | Top share | Base share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 407 | 57 | 55 | 57 | 11 | 73 | 64 | 81 | 66 | social-science | 0.199 | 0.185 |
| 1 | 391 | 60 | 30 | 155 | 30 | 21 | 45 | 62 | 48 | computing | 0.396 | 0.185 |
| 2 | 369 | 60 | 28 | 71 | 20 | 39 | 65 | 97 | 49 | social-science | 0.263 | 0.185 |
| 3 | 343 | 57 | 51 | 66 | 45 | 3 | 65 | 72 | 41 | social-science | 0.210 | 0.185 |
| 4 | 309 | 56 | 51 | 31 | 46 | 21 | 46 | 72 | 42 | social-science | 0.233 | 0.185 |
| 5 | 306 | 56 | 40 | 52 | 49 | 14 | 48 | 61 | 42 | social-science | 0.199 | 0.185 |
| 6 | 258 | 29 | 4 | 5 | 178 | 0 | 0 | 4 | 67 | engineering | 0.690 | 0.154 |
| 7 | 217 | 61 | 21 | 43 | 21 | 29 | 27 | 31 | 45 | top10 | 0.207 | 0.154 |

- NMI(cluster, area): 0.089
- Single-document clusters: 0

## Comparison with R257/A3 (todo-09 MV-02)

| Figure | R257/A3 | R261/A3 |
| --- | --- | --- |
| Documents / areas | 65 / 7 | 65 / 7 |
| Sentences seen | 116,785 | 73,560 |
| Sampled | 2,000 (the per-type limit bound the sample) | 2,600 (every document at 40) |
| Wall time | 695 s | 794 s |
| NMI(cluster, area) | 0.082 | 0.089 |
| Clusters with top share 0.19 to 0.31 | 7 of 8 | 6 of 8 |
| Other cluster(s) | one at 0.68 engineering (165 members, 22 docs) | one at 0.69 engineering (258 members, 29 docs); one at 0.40 computing (391 members, 60 docs) |
| Single-document clusters | 0 | 0 |

Both runs measure low dependence of cluster on area (NMI below 0.09) and one engineering-heavy cluster
that also draws from top10. In this run one cluster leans more towards computing (0.40 against a base
of 0.185) than any R257 cluster except the engineering one. Cluster ids are not aligned between runs.

## Residuals

- Sentences seen fell from 116,785 to 73,560 over the same 65 documents and areas. Probably the R261
  intake converted the corpus differently; this lane did not check why.
- All sentences are section type `unknown` (placeholder genre); k=8 is a placeholder.
- Clusters have no names (no local LLM endpoint); `model_version` is `hf-unpinned`.
- Embedding and clustering are not timed separately. Peak RSS comes from polling, not from a measured
  maximum (`/usr/bin/time` is not installed).
- `docs/intake/readers-canon-r261.md` is not present at this base, so doc-NN keys are not used. Every
  document sampled the same 40 sentences, so no per-document table is needed.
