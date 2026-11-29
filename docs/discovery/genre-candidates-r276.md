# Genre candidates by kind of writing over the R261 intake output (R276/A1, CO-15)

**What these figures are:** automatic counts made by the executor lane over LLM-built seeded k-means
groupings of 65 documents. The genre is a placeholder (`examples/demo/genre.json`), the section-type
candidates are the unreviewed R274 `--variants` draft, and nothing here is expert judgment or gate
evidence. No k is recommended as the genre split; candidates have no names (naming, merging, splitting
and rejecting is the expert's `[H]` half of CO-15, D-018). This record holds counts only: no corpus
text, headings, candidate labels, document ids, file or area names.

## Run

- Base SHA: `ade90fd40d389e3db6d4a911d48e774c8c85d47c` (branch `task/genre-candidates-r276`)
- Input: R261 intake output `converted/` (private, read-only), 65 documents in 7 groups (areas)
- Discovery rerun (needed for `by_document`, report schema 4):
  `.venv/bin/python -m experiments.move_discovery report <converted> examples/demo/genre.json <out>/move_discovery.json --embedder onnx --model-dir <bge-m3> --k 8 --max-per-doc 40 --max-per-type 2600`
  - exit 0, wall time 700 s (CPU only), run once; peak memory not measured
  - Embedder `BAAI/bge-m3` via ONNX, seed 0; one section type (`unknown`), 8 clusters
- Candidates: `.venv/bin/python -m experiments.genre_candidates report <converted> --section-types <R274 section-types-draft.json> --discovery <out>/move_discovery.json <out>/genre-candidates` (k 2..6, seed 0)
  - exit 0, wall time 64 s
- Outputs (private, outside git): `summary.json` (text-free) and `candidates.json` (document ids per
  candidate for the expert)

## Inputs at a glance

- Documents 65; groups: 7; section-type candidates 67; discovery clusters 8
- Documents with no section-type candidate at all: 16
- `thin` documents (fewer than 10 sampled sentences): 0 (every document reached the 40-sentence cap)

## Per k

Sizes are candidate document counts, largest first. "≥20 / ≥10" count candidates reaching 20 and 10
documents. Agreement is NMI between the structure-only and discovery-only groupings (65 documents);
group NMI is the combined grouping against subject area. Both have a seeded 200-shuffle permutation
baseline (mean, p95). Stability is the mean pairwise NMI of the combined grouping over 20 seeds.

| k | Structure sizes (≥20/≥10) | Discovery sizes (≥20/≥10) | Combined sizes (≥20/≥10) |
| --- | --- | --- | --- |
| 2 | 48, 17 (1/2) | 33, 32 (2/2) | 42, 23 (2/2) |
| 3 | 45, 12, 8 (1/2) | 28, 19, 18 (1/3) | 22, 22, 21 (3/3) |
| 4 | 42, 11, 7, 5 (1/2) | 24, 17, 13, 11 (1/4) | 23, 20, 14, 8 (2/3) |
| 5 | 24, 14, 13, 10, 4 (1/4) | 16, 16, 14, 11, 8 (0/4) | 23, 19, 12, 6, 5 (1/3) |
| 6 | 24, 22, 6, 6, 5, 2 (2/2) | 13, 12, 12, 12, 9, 7 (0/4) | 14, 12, 12, 10, 9, 8 (0/4) |

| k | Agreement NMI (mean, p95) | Exceeds p95 | Stability | Group NMI (mean, p95) | Exceeds p95 |
| --- | --- | --- | --- | --- | --- |
| 2 | 0.010 (0.012, 0.045) | no | 0.801 | 0.083 (0.039, 0.083) | no |
| 3 | 0.134 (0.033, 0.077) | yes | 0.638 | 0.114 (0.071, 0.129) | no |
| 4 | 0.110 (0.071, 0.123) | no | 0.617 | 0.154 (0.099, 0.151) | yes |
| 5 | 0.197 (0.091, 0.146) | yes | 0.595 | 0.182 (0.126, 0.181) | yes |
| 6 | 0.250 (0.133, 0.179) | yes | 0.616 | 0.301 (0.152, 0.210) | yes |

## What this can and cannot show

- At k = 3, 5 and 6 the heading-based and the embedding-based groupings agree above the permutation
  p95: documents differ in kind in a way that both headings and sentence embeddings pick up. At k = 2
  and 4 they do not. Agreement above chance does not show that the kinds are genres.
- For k ≥ 4 the combined grouping also follows subject area above chance (at k = 6, NMI 0.301 against a
  p95 of 0.210). Some of what separates the candidates is subject area, not kind of writing. The expert
  has to tell the two apart.
- Stability of the combined grouping is moderate (0.60 to 0.64 for k ≥ 3; 0.80 at k = 2). Membership
  changes between seeds.
- Scale: with 65 documents, at most 3 candidates (combined, k = 3) reach 20 documents. Above k = 4 at
  most one combined candidate reaches 20. Small candidates cannot supply a 20-report reference corpus.
- 16 of 65 documents match no section-type candidate. In the structure family they differ only by
  heading count.
