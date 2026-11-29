# Sentence position against discovery cluster (R275/A1, MV-02)

**What these figures are:** automatic counts made by the executor lane over seeded k-means clusters of
BGE-M3 embeddings. They are not expert judgment and not gate evidence. The genre is the demo
placeholder (`examples/demo/genre.json`), so every sentence has section type `unknown`, and k=8 is a
placeholder the planner chose. Clusters have no names and are not moves. This record holds counts
only: no corpus text, titles, file names or group (area) names.

**What they can and cannot show:** a result above chance says a sentence's place in its document
carries some signal about its cluster. It says nothing about whether the expert's moves can be
recovered (G-01), and it is not a genre verdict (the operator rules on the genre, the expert reads
moves). A result at chance would not prove irregularity either.

## Run

- Base SHA: `e2b5818519302d763f4b6d086527de8006825229`, code at commit `89a6c11` (branch `task/discovery-position-r275`)
- Input: the R261 intake output, `converted/` (private, read-only), with the R261 parameters
- `report <converted> examples/demo/genre.json <out>/move_discovery.json --embedder onnx --model-dir <bge-m3> --k 8 --max-per-doc 40 --max-per-type 2600`: exit 0, wall time 688 s (CPU), empty stderr
- `spread <out>/move_discovery.json --out <out>/spread.json`: exit 0, wall time 1 s
- Embedder `BAAI/bge-m3` via ONNX, 1024 dims, `model_version` `hf-unpinned`; seed 0
- Sample: 73,560 sentences seen, 2,600 sampled. Cluster sizes 407/391/369/343/309/306/258/217, the
  same as R261. NMI(cluster, area) 0.089, also the same as R261.

## Position (10 bins: bin = min(9, floor(10 × ordinal / document sentence count)))

- NMI(cluster, position bin), whole corpus: **0.0289**
- Permutation (200 seeded shuffles of the bin labels among the 2,600 sampled items, seed 0): mean
  0.0056, p95 0.0070. Exceeds p95: **yes** (about 4× p95).
- Per-cluster position entropy (normalised, 1 = flat over the 10 bins): min 0.900, median 0.982,
  max 0.995.
- Clusters whose entropy lies below the 5th percentile of the entropy of random same-size draws from
  the pooled bins (200 draws per cluster, computed for this record from the spread counts, not by
  `spread`): **5 of 8**. The least flat cluster (entropy 0.900, 309 members) has 140 of its members in
  the last two bins; the next one (0.957, 306 members) is weighted towards the second half.

## Per group (groups computed on their own items)

- Groups: 7; too few (under 100 sampled): 0; sampled per group 200 to 480
- Exceeds its permutation p95: 7 of 7
- NMI(cluster, position) per group: min 0.064, median 0.077, max 0.104
- Permutation per group: mean 0.032 to 0.074, p95 0.041 to 0.095. Smaller groups have higher chance
  levels, so the per-group NMIs are not comparable with the corpus figure.

## Residuals

- The per-cluster chance comparison is computed in this record, not by `spread`, which reports
  entropies only.
- One section type (`unknown`) only; k=8 is a placeholder; peak memory was not measured this run.
- Position is the ordinal among all of a document's sentences; with the placeholder genre this mixes
  front matter, body and back matter. Whether the end-weighted cluster reflects closing prose or
  back matter is not checked here (that would need reading examples, out of scope).
