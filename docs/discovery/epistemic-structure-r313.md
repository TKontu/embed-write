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
> **Repair (executor, R313/A11, EP-14 part 1):** the wording below is repaired and the power table added.
> Part 2 (a new rule and the re-run) is open and waits for EP-15's directions.
> **Audit of the repair (planner, 2026-12-04):** nothing material, 8 minor (audit log, "Structure audit
> 2"). Read the limits in the next paragraph with it: equal halves on one dimension never read "structure
> remains" in the table below, only "inconclusive" from 3 SD; the three seeds per cell share their random
> draws, so single cells are less firm than "3 of 3" suggests.

## Reading

**No compact groups that differ on several of the five dimensions at once, beyond what the covariance of the
scores gives. Regions on one dimension are not testable by this check below 3 standard deviations (SD) for
equal halves and 6 SD for a tenth of the units, nor regions on two dimensions below 3 to 4 SD.** The rule
fixed before the run calls this "no structure beyond covariance". That name says more than the check can
see:

- **One dimension:** two equal halves 2 SD apart still read "no structure", and so does a tenth of the units
  3 SD away (at 4 SD, in 11 of 12 cells). No split on one dimension read "structure remains" on the real
  scores, even at 6 SD; the best it got was "inconclusive".
- **Two dimensions:** "structure remains" first appears at 3 SD when the group moves against the main axis
  of the scores, and at 4 SD when it moves along it. Below 3 SD it never does.
- **All five dimensions together:** equal halves are seen from 2 SD, a tenth of the units reliably from 4
  SD.
- The groups of marker-carrying sentences that are already known lie 0.4 to 1.8 SD from unmarked text on
  their own dimension (audit's figure). Groups of that size on one dimension are invisible here.

The numbers are in "What the check can and cannot see" below. So this run neither meets nor refutes D-026's
"classes only if the data shows them".

**Two usable variants, not three.** Centring on documents (`document`) and on the neighbourhood (`local`)
keep the dimensions. The span of the document means (`subspace`) removes 56 % to 89 % of the score variance
*within* documents, so it takes out much of the dimensions themselves and not only topic. It decides
nothing. The frozen rule counted it as a third vote. All three read the same, so the overall reading does
not depend on it.

- **One cell reads otherwise.** The same rule on single dimensions reads "inconclusive" for general vs
  particular after document centring: silhouette 0.583 against a highest Gaussian draw of 0.562, more than
  the margin of 0.02, and gap gain above every draw; stability is not. The other 14 cells read "no structure
  beyond covariance". The frozen rule did not let single dimensions decide.
- **The closest joint call rests on one sample.** Centred on documents the silhouette is 0.249 against a
  highest Gaussian draw of 0.237: above every draw, but inside the margin. With a margin of 0.01 this
  variant would read "inconclusive", not "structure remains", because its gap and stability are not above
  the Gaussian draws. The 0.249 is one sample of 2,000 units, and a high one: over 21 seeded samples the
  mean is 0.238 (0.230 to 0.251, SD 0.006). The mean lies 0.0075 above the Gaussian mean; 11 of the 21
  samples exceed the highest Gaussian draw, none by the margin.
- **No dimension shows two modes, by a test that rarely sees them.** After topic removal every dip has p
  1.000 (15 cells); without removal the lowest p is 0.085 (general vs particular). The uniform null is the
  most conservative reference for the dip, so a p of 1.000 is no strength: a planted group of 10 % of the
  units 3 SD away reads the same way.
- **The best clustering is a cut through one cloud.** The best k is 2 in every space. The two clusters are
  near halves (47 % to 53 % of the units) on either side of the main axis of the scores: high against low on
  all five, except that attributed vs own runs the other way once the document-mean span is out.
- **The main axis is partly sentence length.** In document space it correlates 0.40 with log word count.
  Length goes with 15 % of the variance of attributed vs own and of hedged vs asserted, and with 4 % to 5 %
  of the other three.
- **Two clusters are less stable than in a Gaussian cloud in four of the five spaces.** The adjusted Rand
  index between clusterings from disjoint documents is below every Gaussian draw in `raw` (0.846 against a
  lowest draw of 0.912), `subspace` (0.817 against 0.853), `local_projected` (0.792 against 0.811) and, by
  0.0005 only, `local` (0.915 against 0.916). In `document` it is within the draws (0.929; 0.922 to 0.946).
  Gaussian draws give 0.878 to 0.935 on average in the three spaces of the rule. The cause was not examined.
  A high index here is what a correlated cloud gives; it is not evidence of clusters.
- **That the clusters are not documents or areas is true by construction.** Normalised mutual information
  with document and with area is 0.000 after each removal (0.019 and 0.013 without), and the largest
  document holds at most 14.1 % of a cluster, about its share of the corpus. Once every document is centred,
  a cut near the middle splits every document near its middle, so the figure had to be near zero. Topic
  inside documents is not tested, and it stays: after document centring, neighbouring sentences still
  correlate 0.18 to 0.48.
- **The scores differ from random directions, but not always from shuffled ones.** Their silhouette is above
  that of all 20 sets of random directions in the three spaces. It is not above the highest set with
  shuffled poles in `subspace` (0.175 against 0.188) and `local` (0.223 against 0.226). The Gaussian
  baseline has the excess over random directions too: it comes from correlation between the dimensions, not
  from clusters.
- **Removal by the document-mean span takes most of the scores with it:** 59.5 % to 91.1 % of the total
  variance, against 3.8 % to 17.5 % for centring on documents. The directions have cosine 0.58 to 0.80 with
  that 65-dimensional span.

**The rule is conservative in one direction only.** It is strict about claiming structure and liberal in
declaring none.

## What was built

`experiments/epistemic_structure.py`; its caller is its own command line. Experiment code, no product code.

```
python -m experiments.epistemic_structure freeze|run --vectors V.npy --units U.jsonl \
    --pairs-dir experiments/data/epistemic_contrast --out DIR [--model-dir M] [--workers 6]
```

Private output: `output/epistemic-structure/r313/` (`freeze.json`, `metrics.json`). When EP-15 delivers
repaired pairs, the two commands could repeat the check with a new `--pairs-dir` and `--out`, but the rule
should not be reused unchanged (see "Next").

Added by R313/A11, for the sections on power and on the real scores (no part of the frozen run):

```
python -m experiments.epistemic_structure power|describe \
    --vectors output/epistemic-dims/r312/vectors-sentence.npy \
    --units output/epistemic-dims/r312/units-sentence.jsonl \
    --pairs-dir experiments/data/epistemic_contrast --frozen output/epistemic-structure/r313 \
    --out output/epistemic-structure/r313-power --workers 4 [--seeds 3]
```

`power` prints the power table and writes `power.json`; `describe` writes `describe.json`. Both only read
the frozen run, and refuse when pairs, vectors, units, model, parameters or rule differ from its
`freeze.json`.

**Freeze check.** Adding these commands changed the hash of `epistemic_structure.py`, so `run` on the R313
freeze now refuses. The freeze check passes at commit 3b97fa1. No function of the frozen run was edited
except the command-line entry `main`. `describe` recomputes the silhouette, gap gain and stability of the real
scores, and the mean, lowest and highest of their 20 Gaussian draws, in all five spaces; the largest
difference from the stored `metrics.json` is 0.000005, its rounding.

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

**These trials and the first acceptance tests are not the corpus's regime.** The acceptance test that reads
"structure remains" plants two equal clusters 6 SD apart on one of three uncorrelated dimensions. It shows
that the code works, not what the rule sees in five correlated dimensions, where the first cut always
follows the main axis. A test with the correlations of the document-centred scores now pins what the rule
gives there (on 6,000 synthetic units and fewer draws): equal halves on one dimension read "no structure
beyond covariance" at 2 SD and "inconclusive" at 4 and 6 SD, and a tenth of the units at 3 SD reads "no
structure beyond covariance". The power table below replaces the trials above as the statement of what the
rule can see.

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


## What the check can and cannot see (R313/A11, after the run)

LLM-built, computed after the frozen run and after audit 1 had seen its figures. Audited since: structure
audit 2, nothing material, 8 minor.

### Power table: planted mixtures under the frozen rule

A random group of the 37,420 units is moved by the stated distance on each dimension of the case, in SD of
that dimension before planting. Then the frozen `compare` and `reading` are applied with the frozen
parameters (20 Gaussian draws, the same sample sizes, the same dip null).

- **Bases.** `gaussian`: one Gaussian with the 5 x 5 correlation of the document-centred scores, a new draw per
  seed. `real`: the document-centred scores themselves, where only the planted group changes with the seed.
- **Cases.** "50/50": half of the units move; "10/90": a tenth moves. One dimension: prescriptive, or general,
  upwards. Two dimensions: prescriptive up with general up (along the main axis) or down (against it). Five:
  each dimension in the direction of the main axis of the score correlation.
- **Cells.** Number of the 3 planted seeds per reading. "none" is "no structure beyond covariance", "inc." is
  "inconclusive", "structure" is "structure remains". The share of seeds is that number divided by 3; the
  unplanted real scores are one cell.

| Planted | Base | 0 SD | 1 SD | 1.5 SD | 2 SD | 3 SD | 4 SD | 6 SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nothing planted | gaussian | none 3 | - | - | - | - | - | - |
| nothing planted | real | none 1 | - | - | - | - | - | - |
| one: prescriptive, 50/50 | gaussian | - | none 3 | none 3 | none 3 | inc. 3 | inc. 3 | inc. 3 |
| one: prescriptive, 50/50 | real | - | none 3 | none 3 | none 3 | inc. 3 | inc. 3 | inc. 3 |
| one: prescriptive, 10/90 | gaussian | - | none 2, inc. 1 | none 3 | none 3 | none 3 | none 3 | structure 2, inc. 1 |
| one: prescriptive, 10/90 | real | - | none 3 | none 3 | none 3 | none 3 | none 3 | inc. 3 |
| one: general, 50/50 | gaussian | - | none 3 | none 3 | none 3 | inc. 3 | inc. 3 | inc. 3 |
| one: general, 50/50 | real | - | none 3 | none 3 | none 3 | inc. 3 | inc. 3 | inc. 3 |
| one: general, 10/90 | gaussian | - | none 3 | none 3 | none 3 | none 3 | none 2, inc. 1 | structure 3 |
| one: general, 10/90 | real | - | none 3 | none 3 | none 3 | none 3 | none 3 | inc. 3 |
| two: along the axis, 50/50 | gaussian | - | none 3 | none 3 | none 3 | inc. 3 | structure 3 | structure 3 |
| two: along the axis, 50/50 | real | - | none 3 | none 3 | none 3 | inc. 3 | structure 1, inc. 2 | structure 3 |
| two: along the axis, 10/90 | gaussian | - | none 3 | none 3 | none 3 | none 1, inc. 2 | structure 1, inc. 2 | inc. 3 |
| two: along the axis, 10/90 | real | - | none 3 | none 3 | none 3 | none 3 | inc. 3 | inc. 3 |
| two: against the axis, 50/50 | gaussian | - | none 3 | none 2, inc. 1 | none 2, inc. 1 | structure 3 | structure 3 | structure 3 |
| two: against the axis, 50/50 | real | - | none 3 | none 3 | none 2, inc. 1 | structure 3 | structure 3 | structure 3 |
| two: against the axis, 10/90 | gaussian | - | none 2, inc. 1 | none 2, inc. 1 | none 3 | structure 3 | structure 2, inc. 1 | structure 1, inc. 2 |
| two: against the axis, 10/90 | real | - | none 3 | none 3 | none 3 | structure 2, inc. 1 | inc. 3 | structure 2, inc. 1 |
| five: main axis, 50/50 | gaussian | - | none 3 | inc. 3 | structure 3 | structure 3 | structure 3 | structure 3 |
| five: main axis, 50/50 | real | - | none 3 | none 1, inc. 2 | structure 3 | structure 3 | structure 3 | structure 3 |
| five: main axis, 10/90 | gaussian | - | none 3 | none 3 | none 3 | structure 1, inc. 2 | structure 3 | structure 3 |
| five: main axis, 10/90 | real | - | none 3 | none 3 | none 3 | structure 1, inc. 2 | structure 3 | structure 3 |

How to read it:

- **Equal halves on one dimension** turn from "none" to "inconclusive" at 3 SD, by the dip alone. Silhouette
  and stability never help, because k = 2 cuts the main axis whatever is planted: on the real base the silhouette
  falls from 0.242 to 0.225 as the split on prescriptive grows from 1 to 6 SD (first seed).
- **Farther is not always clearer.** A tenth of the units on two dimensions reads "structure remains" in some
  cells at 3 or 4 SD, and "inconclusive" in 9 of 12 cells at 6 SD, because stability is then no longer above every
  Gaussian draw. On the real base, a tenth on one dimension at 6 SD stays "inconclusive" because gap gain is
  not above every draw.
- **Single "inc." cells at 1 to 2 SD are not reliable sight.** Outside the five-dimension case there are 6, and
  all come from a stability above the highest of 20 Gaussian draws, with nothing else above its limit.
- **The table is kind to the rule.** The rule also asks for a silhouette above every set of shuffled-pole and
  random directions. Planted scores have no such sets, so that condition is left out. It can only turn
  "structure remains" into "inconclusive".
- **Computation.** `power` leaves out figures that the rule never looks at (Hopkins, gap and stability at other
  k, and the matched baseline where it cannot change the reading). A test checks that figures and readings
  equal the full path. 364 cells took 2,269 s in 4 processes of one thread. Nothing was cut from the grid.
  The grid uses the 5-dimensional scores only; reading them from the vectors held at most 8,267 full
  vectors, as in the run.

### Descriptive figures of the real scores

**Single dimensions under the frozen rule**, from the stored figures of the run: "inconclusive" for general vs
particular in `document`; "no structure beyond covariance" in the other 14 cells (five dimensions in
`document`, `subspace` and `local`).

**Main axis, silhouette over samples, and stability.** The 21 samples use the seeds of the real scores and of
the 20 draws; the stored figure is the first.

| Space | Top eigenvalue of the correlation | Silhouette, stored | Mean of 21 samples (min to max) | Gaussian mean | Highest Gaussian draw | Samples above it | Stability, real | Lowest Gaussian | Highest Gaussian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 2.03 | 0.245 | 0.239 (0.227 to 0.246) | 0.227 | 0.234 | 18 | 0.8464 | 0.9124 | 0.9383 |
| document | 2.09 | 0.249 | 0.238 (0.230 to 0.251) | 0.231 | 0.237 | 11 | 0.9292 | 0.9221 | 0.9463 |
| subspace | 1.46 | 0.175 | 0.173 (0.165 to 0.181) | 0.173 | 0.178 | 2 | 0.8165 | 0.8527 | 0.8977 |
| local | 1.97 | 0.223 | 0.218 (0.209 to 0.232) | 0.220 | 0.227 | 1 | 0.9154 | 0.9159 | 0.9385 |
| local_projected | 1.39 | 0.162 | 0.165 (0.160 to 0.170) | 0.167 | 0.172 | 0 | 0.7919 | 0.8113 | 0.8811 |

**Length, autocorrelation and the span variant.** Length is log word count; the share is
the squared correlation with the document-centred score. Autocorrelation is the correlation between kept
sentences 1, 5 or 20 places apart in the same document. The last column is the share of the within-document
score variance that the span of the document means removes.

| Dimension | Variance share of length | document: lag 1 | lag 5 | lag 20 | local: lag 1 | lag 5 | lag 20 | Removed by the span, within documents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.148 | 0.25 | 0.14 | 0.07 | -0.02 | -0.16 | -0.00 | 0.717 |
| inferred_observed | 0.046 | 0.36 | 0.20 | 0.12 | 0.02 | -0.18 | 0.00 | 0.712 |
| general_particular | 0.039 | 0.48 | 0.29 | 0.18 | 0.07 | -0.19 | 0.02 | 0.893 |
| prescriptive_descriptive | 0.036 | 0.30 | 0.15 | 0.09 | 0.01 | -0.17 | 0.01 | 0.563 |
| hedged_asserted | 0.145 | 0.18 | 0.08 | 0.05 | -0.04 | -0.16 | 0.01 | 0.754 |

The main axis of the document space correlates 0.40 with length. With length regressed out of every score,
the top eigenvalue falls from 2.09 to 1.90. The negative lag-5 figures of `local` are an artefact of
subtracting a mean that contains the neighbours.

### Where these figures differ from the audit's

Nothing was adjusted to match. The audit planted one seed per cell and did not say which two dimensions its
two-dimension cases used, so those cells need not be the same mixtures.

| Figure | Audit 1 | Here |
| --- | --- | --- |
| Two dimensions, 50/50, real base | "inconclusive" at 3 to 6 SD | "inconclusive" at 3 SD, 1 of 3 "structure remains" at 4 SD, 3 of 3 at 6 SD |
| Two dimensions, 10/90, Gaussian base | "structure remains" from 6 SD | 1 of 3 at 4 SD, none at 6 SD ("inconclusive") |
| Two dimensions, 10/90, real base | "structure remains" from 4 SD | never ("inconclusive" at 4 and 6 SD) |
| Two dimensions, 10/90, "no structure" | up to 3 SD on the Gaussian base, 2 SD on the real base | Gaussian base: up to 2 SD, 1 of 3 at 3 SD; real base: up to 3 SD |
| Two dimensions against the axis, "no structure" | up to 1.5 to 2 SD on the Gaussian base, 2 SD on the real base | the same, but with 5 single "inconclusive" cells at 1 to 2 SD |
| Two dimensions against the axis, 10/90 | "structure remains" from 3 SD | mixed from 3 SD: Gaussian base 3, 2 and 1 of 3 at 3, 4 and 6 SD; real base 2, 0 and 2 of 3 |
| Five dimensions, 50/50, Gaussian base | "structure remains" from 1.5 SD | from 2 SD ("inconclusive" at 1.5 SD) |
| Five dimensions, 50/50, real base | "no structure" up to 1.5 SD | at 1.5 SD 1 of 3 "no structure", 2 "inconclusive" |
| Five dimensions, 10/90, both bases | "structure remains" from 3 SD; "no structure" up to 1.5 SD on the Gaussian base | 1 of 3 at 3 SD, 3 of 3 from 4 SD; "no structure" up to 2 SD |
| One dimension, 10/90, Gaussian base | "structure remains" at 6 SD, "no structure" up to 4 SD | 5 of 6 at 6 SD; one cell of 6 "inconclusive" at 4 SD and one at 1 SD |
| Real stability below every Gaussian draw | raw and subspace | also local_projected, and local by 0.0005 |
| Variance share of length, the three dimensions besides attributed and hedged | 4 to 5 % | 3.6 to 4.6 % |

The other figures agree to the digits the audit gives: the top eigenvalues 2.09 and 1.97, the eigenvalue 1.90
without length, the correlation 0.40 with length, 15 % for attributed and hedged, the autocorrelations 0.18 to
0.48 and 0.05 to 0.18, 56 % to 89 % removed by the span, the 21 silhouette samples, and the "inconclusive" cell.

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
  after centring on documents. The check has to be repeated on the repaired pairs (EP-15).
- **Anything about other embedding models.** There is one, BGE-M3.
- **That there are no clusters of other shapes.** k-means assumes compact clusters of similar size. Small,
  elongated or nested groups, and groups that need more than these five scores, can be missed. So can
  clusters on one dimension (see the power table).
- **Anything about unequal or small regions.** Clustering fits 5,000 units, so a region of 1 % is 50 of them.
  A tenth of the units is the smallest group that was planted.
- **Anything about one-sided dimensions.** Three low poles have no measured markers (audit's finding). Such a
  dimension can at most show a tail, not two regions.
- **Anything apart from sentence length.** Length was not removed, and the main axis carries some of it.
- **Anything about the sentences outside the frame.** The frame drops 49.1 % of the source sentences (audit's
  figure), among them every sentence under 40 characters, and damaged text that stayed in was scored.
- **How much the result varies from run to run.** It is one run with one master seed. Only the silhouette was
  looked at over more samples, afterwards.
- **That topic is fully or only topic.** Document and local means also hold real epistemic differences
  between documents and passages, which removal deletes.
- **An even view of the corpus.** Units are sampled evenly, so long documents weigh more; five documents
  hold 48 % of the sentences.
- **Other unit types.** Clauses and windows have no figures here.
- **A passed gate.** Audit 1 (a model's, not an expert's) read "not yet, close"; audit 2 of this
  repair found nothing material. Neither is a G-01 verdict (D-023).

## Next (EP-14 part 2, after EP-15; not done here)

A new rule, frozen with its power table before any corpus figure: a decision per dimension, real figures averaged
over as many samples as the baselines, the span variant reported but not deciding. Detectors with power for one
or two dimensions and unequal groups: k-means on whitened scores, the dip against Gaussian and matched
references, a scan of skew and kurtosis, two-component mixture fits. Marker-carrying sentences as the anchor, a
space with length regressed out, topic removal by section means, two-sentence windows completed, and the re-run
on EP-15's directions.
