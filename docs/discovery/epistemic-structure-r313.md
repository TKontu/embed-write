# Structure check of the epistemic dimensions (R313/A4, EP-04, D-026): numbers only

**LLM-built.** An LLM executor (Claude) wrote the code, the reading rule and this record. The contrast
pairs behind the directions are model-written too. No human labels and no class labels were used, and
nobody has checked the result. It gives no verdict on G-01 and proposes no threshold for it.

Basis of every corpus figure: 37,420 body sentences of the 65 documents, the BAAI/bge-m3 vectors stored
by the R312 pilot, and the pilot's five directions (iteration 1). One frozen run, 2026-12-04.

> **Audit status (planner, 2026-12-04, D-023):** the strong-model audit of this record reads
> **not yet, close** (3 material, 8 minor; `docs/discovery/epistemic-dims-audit-log.md`, "Structure
> audit 1"). The figures below are correct, but the reading's name claims more than the check can
> see: it could only have found compact groups that differ on several dimensions at once, the
> span-of-document-means variant decides nothing, and regions on one or two dimensions are not
> testable by it below 3 to 4 standard deviations. Nothing here is to be shown to the operator until
> the repairs of row EP-14 are in and audited.

## Reading

**By the rule fixed before the run: no structure beyond covariance.** All three ways of removing topic
give that reading, and so do the two spaces that do not decide (no removal; local removal with projected
directions).

- **No dimension has two modes.** After topic removal every dip is far below the uniform null (p 1.000 in
  all 15 cells). Without removal the lowest p is 0.085 (general vs particular).
- **The best clustering is a cut through one cloud.** The best k is 2 in every space. The two clusters are
  near halves (47 % to 53 % of the units) on either side of the main axis of the scores: high against low
  on all five, except that attributed vs own runs the other way once the document-mean span is out.
- **Two clusters are no more stable than in a Gaussian cloud of the same covariance.** After removal, the
  adjusted Rand index between clusterings from disjoint documents is 0.817 to 0.929. Gaussian draws give
  0.878 to 0.935 on average. A high index here is what a correlated cloud gives; it is not evidence of
  clusters.
- **The silhouette is close to the Gaussian one.** Centred on documents it is 0.249 against a highest
  Gaussian draw of 0.237: above every draw, but inside the 0.02 margin of the rule. The other two variants
  lie within the range of the draws. With a margin of 0.01 the document variant would read "inconclusive",
  not "structure remains", because its gap and stability are not above the Gaussian draws.
- **The clusters are not topic again.** Normalised mutual information with document and with area is
  0.000 after each removal (0.019 and 0.013 without). The largest document holds at most 14.1 % of a
  cluster after removal, about its share of the corpus.
- **The scores do differ from random directions.** Their silhouette is above that of all 20 sets of
  random directions in the three deciding spaces. The Gaussian baseline has this too: it comes from
  correlation between the dimensions, not from clusters.
- **Removal by the document-mean span takes most of the scores with it:** 59.5 % to 91.1 % of the
  variance, against 3.8 % to 17.5 % for centring on documents. The directions have cosine 0.58 to 0.80
  with that 65-dimensional span. This repeats, with another definition of topic, the audit's warning that
  broad subspaces contain the dimensions. Of the three, this variant is the weakest test of the dimensions.

## What was built

`experiments/epistemic_structure.py`; its caller is its own command line. Experiment code, no product code.

```
python -m experiments.epistemic_structure freeze|run --vectors V.npy --units U.jsonl \
    --pairs-dir experiments/data/epistemic_contrast --out DIR [--model-dir M] [--workers 6]
```

Private output: `output/epistemic-structure/r313/` (`freeze.json`, `metrics.json`). When EP-09 delivers
repaired pairs, the same two commands with a new `--pairs-dir` and `--out` repeat the check.

## Method

**Directions.** Normalised mean of (high - low) over all pairs of a dimension, as in the pilot; only the
pairs were embedded again. Nothing is re-estimated on the corpus. Scores are dot products with the
residual vector, which is not normalised again. Before clustering, each score is standardised over all
units.

**Topic removal.**

| Space | What is removed | Decides |
| --- | --- | --- |
| `raw` | nothing | no |
| `document` | the mean vector of the unit's document | yes |
| `subspace` | the projection on the span of the 65 document means (rank 65; area means lie in it) | yes |
| `local` | the mean of up to 5 units before and 5 after in the same document, without the unit itself | yes |
| `local_projected` | as `local`, with directions that have the document-mean span projected out | no |

With projected directions, `document` and `subspace` give the `subspace` scores again, up to one scale
per dimension, because every document mean lies in the removed span. The run checked this: the largest
difference is 2.4e-16. They are therefore not listed twice. Units that share a sentence are never
neighbours. No unit was without a neighbour.

**Figures**, for the five scores together and for each dimension alone (the latter in the three deciding
spaces). Master seed 313.

| Figure | Definition and parameters |
| --- | --- |
| Hopkins | 500 units and 500 uniform points in the min-max box, nearest neighbours in a sample of 5,000 units, distances to the power of the number of dimensions, mean of 10 repeats |
| k-means | numpy, k-means++ starts, 3 restarts, at most 100 iterations, k = 2 to 8, fitted on a sample of 5,000 units |
| Silhouette | 2,000 of those units; best k = highest silhouette |
| Gap | against 10 uniform samples of 5,000 in the min-max box; "gap gain" = gap at best k minus gap at 1; "gap k" = first k with gap(k) at least gap(k+1) minus its standard error |
| Stability | 20 seeds: 2,000 held-out units from all documents; the documents are halved at random; k-means on up to 4,000 of the remaining units of each half; adjusted Rand index between the two labellings of the held-out units |
| Dip | Hartigan's dip on all units, p against 200 uniform samples of the same size (lowest possible p 0.005) |
| Topic | all units go to the nearest centre of the best k; normalised mutual information uses the mean of the two entropies |

**Baselines**, 20 draws each, same pipeline: `gaussian` (same covariance), `shuffled` (the five directions
with the poles of a random half of the pairs swapped), `random` (five random directions), and one that the
assignment did not ask for, `matched` (Gaussian dependence with the real marginals, so skew and tails are
kept). The last one is left out for single dimensions, where it equals the data. Gap gain and stability of
a baseline are taken at the best k of the real scores, silhouette at its own best k.

**Scale.** Vectors are memory-mapped and read in blocks of 8,192. At most 8,267 full vectors were held at
once (one block with its neighbours and 65 document means), besides the pair vectors of one dimension. The
run used 6 processes of one thread and took 5,443 s on a busy host.

### Reading rule, as frozen

Frozen 2026-12-04 15:14 UTC with the hashes of the code, pairs, vectors, units and model. `run` refuses
when any of them, a parameter or the rule differs. Constants: `silhouette_margin` 0.02, `stability_min` 0.5, `dip_p` 0.01, `nmi_max` 0.1, `cluster_share` 0.5, `area_lift` 1.5.

- **best_k:** The k from 2 to k_max with the highest mean silhouette of the real scores. Baselines are compared at the same k for gap gain (gap at k minus gap at 1) and stability, and at their own highest silhouette for silhouette. "Above" means above the highest draw.
- **multimodal:** At least one of the five dimensions has dip p <= dip_p against the uniform null.
- **corpus_wide:** Normalised mutual information of the clusters with document and with area are both below nmi_max, and no cluster takes more than cluster_share of its units from one document, or more than cluster_share from one area whose share is also at least area_lift times its share of all units.
- **structure remains:** All of: silhouette, gap gain and stability above every Gaussian draw, silhouette by more than silhouette_margin; stability at best_k at least stability_min; either multimodal, or silhouette (by the margin) and stability also above every draw of the matched-marginal baseline, so that skew or heavy tails alone do not count; silhouette above every shuffled-pole and every random-direction draw; corpus_wide.
- **no structure beyond covariance:** All of: not multimodal; silhouette not above the highest Gaussian draw by more than the margin; stability not above the highest Gaussian draw. Gap does not decide here: it reacts to skew and heavy tails without clusters.
- **hopkins:** Reported, never decisive. On synthetic data, before the freeze, one Gaussian in five dimensions already gave about 0.98 against the min-max box and two planted clusters on one dimension gave no more, so the figure cannot separate the cases.
- **inconclusive:** Anything else.
- **overall:** The reading shared by the variants document, subspace and local with the original directions; inconclusive when they differ. The spaces raw and local_projected and the one-dimensional tables are reported but do not decide.

**What the rule can see.** Before the freeze it was tried on synthetic scores only: 37,420 units, five
dimensions with correlation 0.3, 6 draws per baseline. Topic was set to "corpus-wide".

| Synthetic data | Reading |
| --- | --- |
| one Gaussian | no structure beyond covariance |
| heavy tails (t, 5 degrees of freedom) | no structure beyond covariance |
| skewed (log-normal) | inconclusive |
| three separated blobs | structure remains |
| two equal clusters on one dimension, 2.1 standard deviations apart | no structure beyond covariance |
| the same, 2.8 and 4.2 apart | inconclusive (seen by the dip only) |

So clusters on a single dimension give "inconclusive" at best once they are far enough apart for two
modes, and weaker mixtures are missed.

## Tables

### What each removal took

| Dimension | Variance removed, document | Variance removed, subspace | Variance removed, local | Cosine with centred document span | Cosine with full document span | RMS cosine with local mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.170 | 0.765 | 0.255 | 0.634 | 0.636 | 0.099 |
| inferred_observed | 0.149 | 0.755 | 0.320 | 0.629 | 0.630 | 0.107 |
| general_particular | 0.175 | 0.911 | 0.436 | 0.803 | 0.804 | 0.159 |
| prescriptive_descriptive | 0.074 | 0.595 | 0.199 | 0.581 | 0.581 | 0.097 |
| hedged_asserted | 0.038 | 0.763 | 0.070 | 0.693 | 0.694 | 0.088 |

For `local` the removed vectors span the whole space, so the cosine is the root mean square over units
between the direction and the unit's local mean minus the corpus mean.

### Five dimensions together

| Space | Best k | Gap k | Figure | Real | gaussian, mean (min to max) | matched, mean (min to max) | shuffled, mean (min to max) | random, mean (min to max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 2 | 3 | hopkins | 0.999 | 0.999 (0.999 to 0.999) | 0.999 (0.998 to 0.999) | 0.998 (0.997 to 0.999) | 0.997 (0.996 to 0.998) |
| raw | 2 | 3 | silhouette | 0.245 | 0.227 (0.217 to 0.234) | 0.231 (0.220 to 0.239) | 0.185 (0.158 to 0.228) | 0.154 (0.145 to 0.167) |
| raw | 2 | 3 | gap_gain | 0.103 | 0.114 (0.083 to 0.135) | 0.097 (0.048 to 0.119) | 0.025 (-0.038 to 0.091) | -0.012 (-0.039 to 0.016) |
| raw | 2 | 3 | stability | 0.846 | 0.925 (0.912 to 0.938) | 0.922 (0.908 to 0.934) | 0.740 (0.551 to 0.863) | 0.449 (0.075 to 0.641) |
| document | 2 | 2 | hopkins | 0.999 | 0.999 (0.999 to 0.999) | 0.999 (0.999 to 0.999) | 0.998 (0.998 to 0.999) | 0.997 (0.996 to 0.998) |
| document | 2 | 2 | silhouette | 0.249 | 0.231 (0.221 to 0.237) | 0.232 (0.221 to 0.238) | 0.184 (0.155 to 0.237) | 0.147 (0.140 to 0.158) |
| document | 2 | 2 | gap_gain | 0.109 | 0.124 (0.087 to 0.145) | 0.107 (0.077 to 0.140) | 0.025 (-0.041 to 0.095) | -0.022 (-0.054 to -0.002) |
| document | 2 | 2 | stability | 0.929 | 0.935 (0.922 to 0.946) | 0.933 (0.923 to 0.948) | 0.770 (0.304 to 0.913) | 0.391 (0.119 to 0.649) |
| subspace | 2 | 2 | hopkins | 0.999 | 0.997 (0.997 to 0.998) | 0.998 (0.997 to 0.998) | 0.998 (0.997 to 0.999) | 0.997 (0.997 to 0.998) |
| subspace | 2 | 2 | silhouette | 0.175 | 0.173 (0.165 to 0.178) | 0.172 (0.164 to 0.177) | 0.165 (0.138 to 0.188) | 0.148 (0.140 to 0.160) |
| subspace | 2 | 2 | gap_gain | 0.014 | 0.015 (-0.026 to 0.036) | 0.008 (-0.019 to 0.024) | 0.004 (-0.046 to 0.038) | -0.025 (-0.080 to 0.004) |
| subspace | 2 | 2 | stability | 0.817 | 0.878 (0.853 to 0.898) | 0.878 (0.857 to 0.897) | 0.721 (0.192 to 0.875) | 0.546 (0.175 to 0.718) |
| local | 2 | 3 | hopkins | 0.999 | 0.999 (0.999 to 0.999) | 0.999 (0.999 to 0.999) | 0.998 (0.998 to 0.999) | 0.997 (0.997 to 0.998) |
| local | 2 | 3 | silhouette | 0.223 | 0.220 (0.210 to 0.227) | 0.217 (0.207 to 0.223) | 0.180 (0.153 to 0.226) | 0.145 (0.138 to 0.156) |
| local | 2 | 3 | gap_gain | 0.042 | 0.102 (0.070 to 0.122) | 0.088 (0.049 to 0.116) | 0.023 (-0.041 to 0.101) | -0.033 (-0.087 to -0.001) |
| local | 2 | 3 | stability | 0.915 | 0.928 (0.916 to 0.938) | 0.927 (0.916 to 0.939) | 0.807 (0.578 to 0.907) | 0.422 (0.074 to 0.708) |
| local_projected | 2 | 1 | hopkins | 0.999 | 0.997 (0.997 to 0.998) | 0.998 (0.998 to 0.999) | 0.998 (0.997 to 0.999) | 0.997 (0.997 to 0.998) |
| local_projected | 2 | 1 | silhouette | 0.162 | 0.167 (0.159 to 0.172) | 0.164 (0.156 to 0.170) | 0.164 (0.138 to 0.186) | 0.147 (0.137 to 0.158) |
| local_projected | 2 | 1 | gap_gain | -0.033 | 0.001 (-0.038 to 0.031) | 0.004 (-0.013 to 0.021) | -0.002 (-0.054 to 0.044) | -0.029 (-0.076 to -0.004) |
| local_projected | 2 | 1 | stability | 0.792 | 0.848 (0.811 to 0.881) | 0.847 (0.811 to 0.882) | 0.748 (0.206 to 0.902) | 0.577 (0.155 to 0.765) |

### By k, real scores

| Space | Figure | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | silhouette | 0.245 | 0.214 | 0.191 | 0.183 | 0.187 | 0.177 | 0.169 |
| raw | gap gain | 0.103 | 0.134 | 0.135 | 0.138 | 0.125 | 0.121 | 0.106 |
| raw | stability, mean | 0.846 | 0.610 | 0.628 | 0.708 | 0.605 | 0.460 | 0.455 |
| raw | stability, lowest of 20 | 0.721 | 0.264 | 0.302 | 0.548 | 0.430 | 0.365 | 0.362 |
| document | silhouette | 0.249 | 0.197 | 0.179 | 0.170 | 0.169 | 0.158 | 0.159 |
| document | gap gain | 0.109 | 0.093 | 0.101 | 0.100 | 0.096 | 0.096 | 0.087 |
| document | stability, mean | 0.929 | 0.580 | 0.684 | 0.584 | 0.535 | 0.425 | 0.432 |
| document | stability, lowest of 20 | 0.830 | 0.270 | 0.466 | 0.354 | 0.362 | 0.308 | 0.321 |
| subspace | silhouette | 0.175 | 0.148 | 0.142 | 0.145 | 0.143 | 0.141 | 0.142 |
| subspace | gap gain | 0.014 | 0.005 | -0.007 | -0.004 | -0.011 | -0.027 | -0.054 |
| subspace | stability, mean | 0.817 | 0.624 | 0.518 | 0.501 | 0.521 | 0.478 | 0.450 |
| subspace | stability, lowest of 20 | 0.677 | 0.319 | 0.247 | 0.307 | 0.305 | 0.359 | 0.317 |
| local | silhouette | 0.223 | 0.190 | 0.159 | 0.163 | 0.155 | 0.151 | 0.151 |
| local | gap gain | 0.042 | 0.057 | 0.060 | 0.069 | 0.066 | 0.055 | 0.033 |
| local | stability, mean | 0.915 | 0.635 | 0.592 | 0.625 | 0.460 | 0.417 | 0.374 |
| local | stability, lowest of 20 | 0.848 | 0.286 | 0.343 | 0.367 | 0.292 | 0.313 | 0.252 |
| local_projected | silhouette | 0.162 | 0.141 | 0.134 | 0.137 | 0.127 | 0.134 | 0.134 |
| local_projected | gap gain | -0.033 | -0.036 | -0.051 | -0.048 | -0.059 | -0.070 | -0.095 |
| local_projected | stability, mean | 0.792 | 0.679 | 0.459 | 0.425 | 0.428 | 0.378 | 0.372 |
| local_projected | stability, lowest of 20 | 0.621 | 0.418 | 0.273 | 0.245 | 0.247 | 0.206 | 0.242 |

### Dip per dimension

Uniform null, 95 %: 0.00278.

| Space | Dimension | Dip | p | Highest Gaussian | Highest shuffled | Highest random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | attributed_own | 0.00113 | 1.000 | 0.00148 | 0.00105 | 0.00165 |
| raw | inferred_observed | 0.00102 | 1.000 | 0.00134 | 0.00121 | 0.00136 |
| raw | general_particular | 0.00268 | 0.085 | 0.00128 | 0.00135 | 0.00127 |
| raw | prescriptive_descriptive | 0.00075 | 1.000 | 0.00131 | 0.00124 | 0.00115 |
| raw | hedged_asserted | 0.00119 | 1.000 | 0.00145 | 0.00127 | 0.00134 |
| document | attributed_own | 0.00086 | 1.000 | 0.00128 | 0.00122 | 0.00121 |
| document | inferred_observed | 0.00110 | 1.000 | 0.00127 | 0.00121 | 0.00115 |
| document | general_particular | 0.00078 | 1.000 | 0.00141 | 0.00143 | 0.00143 |
| document | prescriptive_descriptive | 0.00102 | 1.000 | 0.00171 | 0.00126 | 0.00127 |
| document | hedged_asserted | 0.00097 | 1.000 | 0.00135 | 0.00181 | 0.00130 |
| subspace | attributed_own | 0.00099 | 1.000 | 0.00137 | 0.00131 | 0.00127 |
| subspace | inferred_observed | 0.00090 | 1.000 | 0.00142 | 0.00139 | 0.00124 |
| subspace | general_particular | 0.00088 | 1.000 | 0.00142 | 0.00122 | 0.00120 |
| subspace | prescriptive_descriptive | 0.00079 | 1.000 | 0.00131 | 0.00139 | 0.00134 |
| subspace | hedged_asserted | 0.00080 | 1.000 | 0.00132 | 0.00140 | 0.00118 |
| local | attributed_own | 0.00081 | 1.000 | 0.00141 | 0.00128 | 0.00152 |
| local | inferred_observed | 0.00094 | 1.000 | 0.00107 | 0.00129 | 0.00109 |
| local | general_particular | 0.00085 | 1.000 | 0.00119 | 0.00137 | 0.00111 |
| local | prescriptive_descriptive | 0.00078 | 1.000 | 0.00134 | 0.00132 | 0.00115 |
| local | hedged_asserted | 0.00073 | 1.000 | 0.00152 | 0.00141 | 0.00171 |
| local_projected | attributed_own | 0.00099 | 1.000 | 0.00119 | 0.00135 | 0.00130 |
| local_projected | inferred_observed | 0.00107 | 1.000 | 0.00149 | 0.00121 | 0.00116 |
| local_projected | general_particular | 0.00118 | 1.000 | 0.00124 | 0.00118 | 0.00131 |
| local_projected | prescriptive_descriptive | 0.00085 | 1.000 | 0.00128 | 0.00128 | 0.00122 |
| local_projected | hedged_asserted | 0.00094 | 1.000 | 0.00121 | 0.00133 | 0.00124 |

### Clusters and topic

| Space | Best k | NMI document | NMI area | Corpus-wide |
| --- | ---: | ---: | ---: | ---: |
| raw | 2 | 0.019 | 0.013 | yes |
| document | 2 | 0.000 | 0.000 | yes |
| subspace | 2 | 0.000 | 0.000 | yes |
| local | 2 | 0.000 | 0.000 | yes |
| local_projected | 2 | 0.000 | 0.000 | yes |

| Space, cluster | Share of units | Largest document | Largest area | Its share | Its share of all units | z attributed_own | z inferred_observed | z general_particular | z prescriptive_descriptive | z hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw, 1 | 0.525 | 0.117 | engineering | 0.461 | 0.504 | 0.21 | 0.62 | 0.60 | 0.43 | 0.50 |
| raw, 2 | 0.475 | 0.166 | engineering | 0.552 | 0.504 | -0.23 | -0.69 | -0.66 | -0.47 | -0.55 |
| document, 1 | 0.481 | 0.141 | engineering | 0.511 | 0.504 | -0.32 | -0.65 | -0.62 | -0.49 | -0.57 |
| document, 2 | 0.519 | 0.139 | engineering | 0.498 | 0.504 | 0.30 | 0.60 | 0.58 | 0.45 | 0.53 |
| subspace, 1 | 0.503 | 0.141 | engineering | 0.504 | 0.504 | -0.32 | 0.53 | 0.35 | 0.53 | 0.36 |
| subspace, 2 | 0.497 | 0.139 | engineering | 0.504 | 0.504 | 0.33 | -0.54 | -0.36 | -0.53 | -0.37 |
| local, 1 | 0.467 | 0.140 | engineering | 0.504 | 0.504 | -0.41 | -0.57 | -0.57 | -0.46 | -0.62 |
| local, 2 | 0.533 | 0.140 | engineering | 0.504 | 0.504 | 0.36 | 0.50 | 0.50 | 0.40 | 0.54 |
| local_projected, 1 | 0.506 | 0.140 | engineering | 0.505 | 0.504 | -0.26 | 0.50 | 0.31 | 0.52 | 0.42 |
| local_projected, 2 | 0.494 | 0.140 | engineering | 0.503 | 0.504 | 0.26 | -0.51 | -0.32 | -0.53 | -0.43 |

Area shares are compared with the area's share of all units; engineering holds half of the corpus.

### Each dimension alone

Gaussian draws are the same for every dimension, because a standardised single score has no covariance.

| Space | Dimension | Best k | Figure | Real | Gaussian, mean (highest) | shuffled, mean (highest) | random, mean (highest) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| document | attributed_own | 2 | hopkins | 0.944 | 0.935 (0.961) | 0.940 (0.970) | 0.936 (0.959) |
| document | attributed_own | 2 | silhouette | 0.556 | 0.554 (0.562) | 0.551 (0.562) | 0.553 (0.564) |
| document | attributed_own | 2 | gap_gain | -0.368 | -0.370 (-0.329) | -0.382 (-0.343) | -0.372 (-0.349) |
| document | attributed_own | 2 | stability | 0.952 | 0.955 (0.970) | 0.951 (0.976) | 0.954 (0.970) |
| document | inferred_observed | 2 | hopkins | 0.944 | 0.935 (0.961) | 0.932 (0.953) | 0.940 (0.963) |
| document | inferred_observed | 2 | silhouette | 0.569 | 0.554 (0.562) | 0.557 (0.578) | 0.552 (0.571) |
| document | inferred_observed | 2 | gap_gain | -0.335 | -0.370 (-0.329) | -0.371 (-0.288) | -0.379 (-0.348) |
| document | inferred_observed | 2 | stability | 0.947 | 0.955 (0.970) | 0.951 (0.974) | 0.953 (0.969) |
| document | general_particular | 2 | hopkins | 0.908 | 0.935 (0.961) | 0.933 (0.956) | 0.937 (0.966) |
| document | general_particular | 2 | silhouette | 0.583 | 0.554 (0.562) | 0.552 (0.567) | 0.554 (0.567) |
| document | general_particular | 2 | gap_gain | -0.273 | -0.370 (-0.329) | -0.376 (-0.345) | -0.374 (-0.352) |
| document | general_particular | 2 | stability | 0.934 | 0.955 (0.970) | 0.955 (0.974) | 0.951 (0.974) |
| document | prescriptive_descriptive | 2 | hopkins | 0.934 | 0.935 (0.961) | 0.933 (0.952) | 0.935 (0.959) |
| document | prescriptive_descriptive | 2 | silhouette | 0.553 | 0.554 (0.562) | 0.552 (0.563) | 0.554 (0.565) |
| document | prescriptive_descriptive | 2 | gap_gain | -0.412 | -0.370 (-0.329) | -0.378 (-0.330) | -0.373 (-0.348) |
| document | prescriptive_descriptive | 2 | stability | 0.924 | 0.955 (0.970) | 0.951 (0.965) | 0.951 (0.970) |
| document | hedged_asserted | 2 | hopkins | 0.950 | 0.935 (0.961) | 0.936 (0.958) | 0.931 (0.950) |
| document | hedged_asserted | 2 | silhouette | 0.555 | 0.554 (0.562) | 0.552 (0.570) | 0.552 (0.564) |
| document | hedged_asserted | 2 | gap_gain | -0.427 | -0.370 (-0.329) | -0.403 (-0.328) | -0.377 (-0.354) |
| document | hedged_asserted | 2 | stability | 0.940 | 0.955 (0.970) | 0.948 (0.968) | 0.956 (0.969) |
| subspace | attributed_own | 2 | hopkins | 0.939 | 0.935 (0.961) | 0.945 (0.965) | 0.939 (0.962) |
| subspace | attributed_own | 2 | silhouette | 0.545 | 0.554 (0.562) | 0.553 (0.574) | 0.551 (0.565) |
| subspace | attributed_own | 2 | gap_gain | -0.415 | -0.370 (-0.329) | -0.377 (-0.345) | -0.379 (-0.356) |
| subspace | attributed_own | 2 | stability | 0.934 | 0.955 (0.970) | 0.948 (0.968) | 0.952 (0.966) |
| subspace | inferred_observed | 2 | hopkins | 0.942 | 0.935 (0.961) | 0.935 (0.956) | 0.936 (0.964) |
| subspace | inferred_observed | 2 | silhouette | 0.546 | 0.554 (0.562) | 0.552 (0.563) | 0.553 (0.578) |
| subspace | inferred_observed | 2 | gap_gain | -0.418 | -0.370 (-0.329) | -0.377 (-0.355) | -0.375 (-0.332) |
| subspace | inferred_observed | 2 | stability | 0.959 | 0.955 (0.970) | 0.954 (0.969) | 0.956 (0.973) |
| subspace | general_particular | 2 | hopkins | 0.944 | 0.935 (0.961) | 0.943 (0.960) | 0.945 (0.959) |
| subspace | general_particular | 2 | silhouette | 0.563 | 0.554 (0.562) | 0.551 (0.564) | 0.555 (0.568) |
| subspace | general_particular | 2 | gap_gain | -0.369 | -0.370 (-0.329) | -0.379 (-0.344) | -0.373 (-0.349) |
| subspace | general_particular | 2 | stability | 0.956 | 0.955 (0.970) | 0.949 (0.963) | 0.951 (0.972) |
| subspace | prescriptive_descriptive | 2 | hopkins | 0.940 | 0.935 (0.961) | 0.938 (0.959) | 0.938 (0.958) |
| subspace | prescriptive_descriptive | 2 | silhouette | 0.540 | 0.554 (0.562) | 0.554 (0.564) | 0.553 (0.570) |
| subspace | prescriptive_descriptive | 2 | gap_gain | -0.429 | -0.370 (-0.329) | -0.378 (-0.344) | -0.375 (-0.347) |
| subspace | prescriptive_descriptive | 2 | stability | 0.939 | 0.955 (0.970) | 0.953 (0.964) | 0.952 (0.965) |
| subspace | hedged_asserted | 2 | hopkins | 0.961 | 0.935 (0.961) | 0.943 (0.958) | 0.937 (0.956) |
| subspace | hedged_asserted | 2 | silhouette | 0.537 | 0.554 (0.562) | 0.548 (0.563) | 0.550 (0.563) |
| subspace | hedged_asserted | 2 | gap_gain | -0.473 | -0.370 (-0.329) | -0.417 (-0.381) | -0.380 (-0.358) |
| subspace | hedged_asserted | 2 | stability | 0.951 | 0.955 (0.970) | 0.949 (0.971) | 0.953 (0.968) |
| local | attributed_own | 3 | hopkins | 0.956 | 0.935 (0.961) | 0.944 (0.967) | 0.943 (0.958) |
| local | attributed_own | 3 | silhouette | 0.540 | 0.554 (0.562) | 0.549 (0.561) | 0.551 (0.568) |
| local | attributed_own | 3 | gap_gain | -0.583 | -0.535 (-0.504) | -0.567 (-0.521) | -0.553 (-0.511) |
| local | attributed_own | 3 | stability | 0.922 | 0.910 (0.947) | 0.912 (0.935) | 0.912 (0.935) |
| local | inferred_observed | 2 | hopkins | 0.953 | 0.935 (0.961) | 0.941 (0.957) | 0.945 (0.960) |
| local | inferred_observed | 2 | silhouette | 0.547 | 0.554 (0.562) | 0.552 (0.562) | 0.552 (0.563) |
| local | inferred_observed | 2 | gap_gain | -0.409 | -0.370 (-0.329) | -0.393 (-0.368) | -0.384 (-0.359) |
| local | inferred_observed | 2 | stability | 0.958 | 0.955 (0.970) | 0.952 (0.966) | 0.950 (0.966) |
| local | general_particular | 2 | hopkins | 0.954 | 0.935 (0.961) | 0.940 (0.958) | 0.942 (0.976) |
| local | general_particular | 2 | silhouette | 0.545 | 0.554 (0.562) | 0.549 (0.558) | 0.549 (0.560) |
| local | general_particular | 2 | gap_gain | -0.440 | -0.370 (-0.329) | -0.389 (-0.373) | -0.385 (-0.355) |
| local | general_particular | 2 | stability | 0.944 | 0.955 (0.970) | 0.956 (0.972) | 0.955 (0.970) |
| local | prescriptive_descriptive | 2 | hopkins | 0.953 | 0.935 (0.961) | 0.940 (0.954) | 0.941 (0.959) |
| local | prescriptive_descriptive | 2 | silhouette | 0.543 | 0.554 (0.562) | 0.549 (0.561) | 0.552 (0.568) |
| local | prescriptive_descriptive | 2 | gap_gain | -0.446 | -0.370 (-0.329) | -0.399 (-0.371) | -0.379 (-0.340) |
| local | prescriptive_descriptive | 2 | stability | 0.928 | 0.955 (0.970) | 0.952 (0.970) | 0.952 (0.968) |
| local | hedged_asserted | 2 | hopkins | 0.961 | 0.935 (0.961) | 0.940 (0.956) | 0.944 (0.967) |
| local | hedged_asserted | 2 | silhouette | 0.556 | 0.554 (0.562) | 0.546 (0.561) | 0.552 (0.566) |
| local | hedged_asserted | 2 | gap_gain | -0.442 | -0.370 (-0.329) | -0.425 (-0.375) | -0.381 (-0.363) |
| local | hedged_asserted | 2 | stability | 0.948 | 0.955 (0.970) | 0.945 (0.964) | 0.953 (0.967) |

### Correlation between the scores

Space `document`:

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.00 | 0.01 | 0.18 | 0.15 | 0.35 |
| inferred_observed | 0.01 | 1.00 | 0.60 | 0.24 | 0.32 |
| general_particular | 0.18 | 0.60 | 1.00 | 0.20 | 0.19 |
| prescriptive_descriptive | 0.15 | 0.24 | 0.20 | 1.00 | 0.38 |
| hedged_asserted | 0.35 | 0.32 | 0.19 | 0.38 | 1.00 |

Space `subspace`:

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.00 | -0.17 | -0.02 | -0.11 | 0.03 |
| inferred_observed | -0.17 | 1.00 | 0.13 | 0.17 | 0.13 |
| general_particular | -0.02 | 0.13 | 1.00 | 0.12 | 0.04 |
| prescriptive_descriptive | -0.11 | 0.17 | 0.12 | 1.00 | 0.22 |
| hedged_asserted | 0.03 | 0.13 | 0.04 | 0.22 | 1.00 |

Space `local`:

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.00 | -0.01 | 0.20 | 0.12 | 0.37 |
| inferred_observed | -0.01 | 1.00 | 0.53 | 0.17 | 0.29 |
| general_particular | 0.20 | 0.53 | 1.00 | 0.11 | 0.19 |
| prescriptive_descriptive | 0.12 | 0.17 | 0.11 | 1.00 | 0.37 |
| hedged_asserted | 0.37 | 0.29 | 0.19 | 0.37 | 1.00 |


## Deviations and choices

- **Hopkins does not decide.** Written first as a condition of "structure remains", it was taken out
  before the freeze and before any clustering of corpus scores. Against a min-max box in five dimensions
  one Gaussian already gives about 0.98 or more and planted clusters give no more. It only rises above
  the Gaussian on a single dimension with far clusters, which is what the test shows.
- **Two-sentence windows were not completed.** They were frozen with the same code
  (`output/epistemic-structure/r313/window2/`), and the run was stopped by a time limit after the first
  space. It wrote no figures, and none were seen. This record is about sentences only.
- The pilot's `freeze.json` has no hash of the vector file, only of the units and the model. The vectors
  were tied to it in two other ways: their marker file names the frozen unit hash, and projecting them on
  the recomputed directions gives the pilot's published position table (largest difference 0.0005, its
  rounding). That check ran before the freeze and looked at nothing else. The vector file's own hash is now in this freeze.
- The bare `raw` and `local_projected` spaces have no one-dimensional tables, to save time.
- Held-out units come from documents that also supply fitting units, as the assignment words it. Each such
  document is in one half only, and no held-out unit is in a fit.
- The dip was compared once with an exact linear-programming solution on 40 small random samples (largest
  difference 7e-15), outside the repository.
- One freeze and one run for sentences. Nothing changed after the freeze.

## What this does not show

- **That the dimensions are useless or ungraded.** No clusters is what graded dimensions look like. D-026
  allows this: classes are optional regions, kept only if the data shows them.
- **Anything final about the dimensions.** The directions are iteration 1's. Inferred vs observed is
  provisional: audit 1 found that it overlaps general vs particular, and their scores still correlate 0.60
  after centring on documents. The check has to be repeated on the repaired pairs (EP-09).
- **Anything about other embedding models.** There is one, BGE-M3.
- **That there are no clusters of other shapes.** k-means assumes compact clusters of similar size. Small,
  elongated or nested groups, and groups that need more than these five scores, can be missed. So can
  clusters on one dimension (see what the rule can see).
- **That topic is fully or only topic.** Document and local means also hold real epistemic differences
  between documents and passages, which removal deletes.
- **An even view of the corpus.** Units are sampled evenly, so long documents weigh more; five documents
  hold 48 % of the sentences.
- **Other unit types.** Clauses and windows have no figures here.
- **A passed gate.** The independent audit (D-023) is still to come.
