# Epistemic dimensions pilot (R312/A1, EP-01, D-026): numbers only

**LLM-built.** An LLM executor (Claude) wrote the code, the marker lists, the contrast pairs (with
DeepSeek and MiniMax) and this record. No human labels and no class labels were used, and nobody has
checked the result. It gives no verdict on G-01: the thresholds are the operator's.

Basis of every corpus figure: the 65 converted documents, through the R308 body frame of 37,420
sentences, embedded with BAAI/bge-m3 on CPU. M is the marker score, D the direction score.

## Reading the figures

- **No unit type is favoured under the rule fixed before the run.** Agreement between M and D rises with
  length (clause 0.306, sentence 0.328, two sentences 0.379, three sentences 0.397). Coherence falls
  with length (sentence 0.975, two 0.847, three 0.716). Stability does not separate the four types
  (0.677 to 0.685; every interval of a difference includes 0).
- **M and D agree weakly to moderately.** On sentences the Spearman correlation runs from 0.260
  (inferred vs observed) to 0.466 (general vs particular). Every interval excludes 0, and in 19 of the
  20 dimension and unit cells the figure is above the highest of the 20 shuffled-pole draws. The
  exception is inferred vs observed on clauses (0.241 against 0.247). On sentences the same dimension
  is only just above (0.260 against 0.250). The null is not small: on sentences the highest draw
  reaches 0.168 to 0.325.
- **Most units carry no marker.** Except for general vs particular, M fires on 14 % to 22 % of
  sentences. The rest are not measurable by M.
- **Two dimensions depend on who wrote the pairs.** Between writers, the lowest Spearman on sentences
  is 0.268 for inferred vs observed and 0.584 for attributed vs own, against 0.809 to 0.891 for the
  other three. Split halves of the pooled pairs look much steadier (0.830 or more) because each
  half holds all three writers, so they do not show this.
- **Inferred vs observed and general vs particular overlap** (cosine 0.425 between directions).
- **Held-out pairs are nearly solved by D** (0.949 to 1.000). M ranks the high pole above the low one
  in 0.546 to 0.753 of pairs, with most of the rest tied.
- **Position is predicted slightly:** out-of-fold R2 0.039 to 0.069, against about 0 when shuffled.

## What was built

| Part | Where |
| --- | --- |
| Units: clause, sentence, window2, window3 | `experiments/epistemic_units.py` |
| Markers (M) | `experiments/epistemic_markers.py`, `experiments/data/epistemic_lexicons.json` (23 families, one source note each) |
| Contrast pairs | `experiments/epistemic_pairs.py`, `experiments/data/epistemic_contrast/` |
| Directions (D) and statistics | `experiments/epistemic_directions.py`, `experiments/epistemic_stats.py` |
| Unit files and vectors on disk | `experiments/epistemic_corpus.py` |
| Freeze, frozen run, results file | `experiments/epistemic_dims.py` |

The production caller for this pilot is the command line. It is experiment code, not product code:

```
python -m experiments.epistemic_pairs write --writer deepseek|minimax --raw FILE
python -m experiments.epistemic_pairs assemble --frame F RAW...
python -m experiments.epistemic_corpus units --clause-share 0.4 --frame F --converted C --out O
python -m experiments.epistemic_corpus throughput|embed --out O --model-dir M
python -m experiments.epistemic_dims freeze|run --out O --frame F --model-dir M
```

Private output, gitignored, is under `output/epistemic-dims/r312/`: `freeze.json`, `metrics.json` (every
figure below), `results.json` (operator page), unit files and vectors.

## Frozen definitions

`freeze.json` was written before the first corpus projection. It holds the SHA-256 of the lexicon, the
pair files, all `epistemic_*.py` modules, the frame, the unit files and the model, plus the text below.
`run` refuses when a hash differs. The run was re-frozen and repeated once (see Deviations). Every figure
here is from the second run, frozen 2026-12-02 23:36 UTC.

- **marker_score:** (H - L) / (H + L + 1) over marker matches of the high and low pole families.
- **direction_score:** Projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension. Where shown as a z value: minus the mean, divided by the standard deviation, over all units of the same type.
- **agreement:** Per dimension and unit type: Spearman correlation between M and D over all units. Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. Null: mean of the absolute correlation between M and 20 shuffled-pole directions. Unit-type figure: mean of the five correlations.
- **stability:** Per dimension and unit type: Spearman correlation between the D scores of the same units under two directions built from disjoint pairs. split_half_min: lowest over 20 random halvings of the pairs. between_writers_min: lowest over the three pairs of writers. Unit-type figure: mean over the five dimensions of the lower of the two. D only: M is deterministic.
- **coherence:** Members are the clauses inside the unit. A member is on the high (low) pole when its D score is more than 0.5 standard deviations above (below) the mean of all clauses. A unit is mixed when it has members on both poles. Unit-type figure: 1 minus the share of mixed units, over all units whose member sentences all have their clauses in the clause sample, mean over the five dimensions. Also reported: the mean absolute gap between the unit D score and the mean D score of its members, in clause standard deviations, over units with two or more members; and, for windows, both figures with sentences as members. A clause has no smaller member, so its coherence is not defined (null) and is not compared.
- **favoured_unit:** On each measure the unit types are compared in pairs on the same 1000 document resamples (for stability the pair of directions that gives the minimum in the full data is kept). A type beats another on a measure when the 95 % interval of the difference is above 0. The favoured type wins more measures than it loses against every other type; if none does, the figures do not separate the types.
- **position:** Out-of-fold R2 (5 folds, whole documents) of a linear fit of the relative position from the five D scores; the baseline shuffles position inside each document, mean of 20.
- **examples:** For the favoured type (sentence if none), by percentile rank: both_high = largest minimum of the two ranks; both_low = smallest maximum; disagree = largest absolute difference; five each, at most one per document, ties by order in the corpus.

## Pairs

Filter: non-empty, poles differ, shorter pole at least half as long as the longer in words, no
duplicate, and no run of six words that also occurs in the private corpus frame. Each writer had its
own 72 synthetic seed topics, and the writers saw neither corpus text nor the marker lists.

| Dimension | Writer | Written | Kept | Dropped |
| --- | --- | ---: | ---: | --- |
| attributed_own | deepseek | 72 | 72 | none |
| attributed_own | minimax | 69 | 68 | corpus_overlap 1 |
| attributed_own | claude | 72 | 72 | none |
| inferred_observed | deepseek | 72 | 72 | none |
| inferred_observed | minimax | 61 | 61 | none |
| inferred_observed | claude | 72 | 71 | corpus_overlap 1 |
| general_particular | deepseek | 72 | 71 | corpus_overlap 1 |
| general_particular | minimax | 72 | 72 | none |
| general_particular | claude | 72 | 72 | none |
| prescriptive_descriptive | deepseek | 72 | 72 | none |
| prescriptive_descriptive | minimax | 72 | 72 | none |
| prescriptive_descriptive | claude | 72 | 72 | none |
| hedged_asserted | deepseek | 72 | 70 | length_ratio 2 |
| hedged_asserted | minimax | 72 | 72 | none |
| hedged_asserted | claude | 72 | 72 | none |

## Tables

Shuffled null: the poles of a random half of the pairs are swapped (20 seeds).

### Direction stability on the pairs (cosine)

| Dimension | Split-half min | Split-half median | Shuffled null | deepseek~minimax | deepseek~claude | minimax~claude | Shuffled null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.907 | 0.927 | -0.036 | 0.368 | 0.499 | 0.554 | -0.033 |
| inferred_observed | 0.842 | 0.869 | -0.023 | 0.456 | 0.463 | 0.412 | 0.001 |
| general_particular | 0.937 | 0.948 | -0.042 | 0.881 | 0.800 | 0.747 | -0.043 |
| prescriptive_descriptive | 0.960 | 0.974 | -0.079 | 0.932 | 0.911 | 0.874 | -0.070 |
| hedged_asserted | 0.940 | 0.962 | -0.059 | 0.914 | 0.827 | 0.753 | -0.044 |

### Held-out pairs

| Dimension | D, held out deepseek | D, held out minimax | D, held out claude | D mean | D null | M wins | M ties | M losses | M null wins | Words high | Words low |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | 1.000 | 1.000 | 1.000 | 0.495 | 0.712 | 0.283 | 0.005 | 0.358 | 23.3 | 19.4 |
| inferred_observed | 0.958 | 1.000 | 0.887 | 0.949 | 0.477 | 0.603 | 0.382 | 0.015 | 0.309 | 20.7 | 19.8 |
| general_particular | 1.000 | 1.000 | 1.000 | 1.000 | 0.584 | 0.753 | 0.233 | 0.014 | 0.384 | 19.1 | 21.9 |
| prescriptive_descriptive | 1.000 | 1.000 | 1.000 | 1.000 | 0.540 | 0.546 | 0.454 | 0.000 | 0.273 | 18.3 | 17.8 |
| hedged_asserted | 0.986 | 1.000 | 0.986 | 0.991 | 0.560 | 0.575 | 0.421 | 0.005 | 0.290 | 18.0 | 15.8 |

### Overlap between dimension directions (cosine)

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | 0.026 | 0.004 | -0.036 | 0.136 |
| inferred_observed | 0.026 | 1.000 | 0.425 | 0.073 | 0.250 |
| general_particular | 0.004 | 0.425 | 1.000 | 0.004 | 0.063 |
| prescriptive_descriptive | -0.036 | 0.073 | 0.004 | 1.000 | 0.238 |
| hedged_asserted | 0.136 | 0.250 | 0.063 | 0.238 | 1.000 |

Mean absolute cosine between shuffled-pole directions: 0.056 

### Agreement between M and D

| Dimension, unit | Units | Spearman | 95 % interval | Null (mean abs) | Null (max abs) | Median per document | Documents positive | Documents undefined | Marker coverage | Not measurable by M | Spearman where M fired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, clause | 19,192 | 0.313 | 0.256 to 0.356 | 0.068 | 0.156 | 0.213 | 0.785 | 0 | 0.190 | 15,555 | 0.633 |
| attributed_own, sentence | 37,420 | 0.319 | 0.260 to 0.368 | 0.074 | 0.168 | 0.195 | 0.831 | 0 | 0.219 | 29,239 | 0.616 |
| attributed_own, window2 | 28,370 | 0.335 | 0.267 to 0.399 | 0.112 | 0.218 | 0.172 | 0.815 | 1 | 0.346 | 18,558 | 0.552 |
| attributed_own, window3 | 22,709 | 0.346 | 0.265 to 0.417 | 0.138 | 0.265 | 0.169 | 0.739 | 1 | 0.433 | 12,872 | 0.518 |
| inferred_observed, clause | 19,192 | 0.241 | 0.215 to 0.259 | 0.071 | 0.247 | 0.188 | 0.923 | 1 | 0.151 | 16,301 | 0.505 |
| inferred_observed, sentence | 37,420 | 0.260 | 0.238 to 0.275 | 0.078 | 0.250 | 0.199 | 0.985 | 1 | 0.181 | 30,655 | 0.496 |
| inferred_observed, window2 | 28,370 | 0.340 | 0.302 to 0.359 | 0.110 | 0.287 | 0.232 | 0.923 | 1 | 0.304 | 19,740 | 0.517 |
| inferred_observed, window3 | 22,709 | 0.372 | 0.323 to 0.397 | 0.124 | 0.309 | 0.266 | 0.908 | 2 | 0.400 | 13,624 | 0.510 |
| general_particular, clause | 19,192 | 0.414 | 0.370 to 0.445 | 0.129 | 0.320 | 0.302 | 0.985 | 0 | 0.641 | 6,880 | 0.253 |
| general_particular, sentence | 37,420 | 0.466 | 0.423 to 0.491 | 0.129 | 0.325 | 0.367 | 1.000 | 0 | 0.694 | 11,449 | 0.325 |
| general_particular, window2 | 28,370 | 0.601 | 0.560 to 0.625 | 0.163 | 0.437 | 0.445 | 1.000 | 0 | 0.845 | 4,388 | 0.521 |
| general_particular, window3 | 22,709 | 0.637 | 0.590 to 0.665 | 0.186 | 0.482 | 0.486 | 1.000 | 0 | 0.909 | 2,061 | 0.586 |
| prescriptive_descriptive, clause | 19,192 | 0.269 | 0.232 to 0.307 | 0.089 | 0.176 | 0.291 | 1.000 | 0 | 0.117 | 16,939 | 0.686 |
| prescriptive_descriptive, sentence | 37,420 | 0.285 | 0.257 to 0.310 | 0.095 | 0.202 | 0.266 | 1.000 | 0 | 0.141 | 32,137 | 0.662 |
| prescriptive_descriptive, window2 | 28,370 | 0.314 | 0.284 to 0.341 | 0.098 | 0.217 | 0.295 | 0.969 | 1 | 0.243 | 21,470 | 0.604 |
| prescriptive_descriptive, window3 | 22,709 | 0.336 | 0.306 to 0.363 | 0.102 | 0.228 | 0.307 | 0.939 | 2 | 0.326 | 15,304 | 0.575 |
| hedged_asserted, clause | 19,192 | 0.294 | 0.271 to 0.324 | 0.089 | 0.207 | 0.308 | 0.954 | 1 | 0.117 | 16,948 | 0.341 |
| hedged_asserted, sentence | 37,420 | 0.307 | 0.284 to 0.334 | 0.089 | 0.205 | 0.327 | 0.985 | 0 | 0.138 | 32,245 | 0.352 |
| hedged_asserted, window2 | 28,370 | 0.304 | 0.280 to 0.328 | 0.081 | 0.191 | 0.305 | 0.969 | 0 | 0.257 | 21,082 | 0.304 |
| hedged_asserted, window3 | 22,709 | 0.293 | 0.269 to 0.319 | 0.077 | 0.183 | 0.285 | 0.923 | 1 | 0.355 | 14,643 | 0.269 |

### Stability of D scores (Spearman between unit scores)

| Dimension, unit | Split-half min | Split-half median | deepseek~minimax | deepseek~claude | minimax~claude |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own, clause | 0.936 | 0.969 | 0.583 | 0.647 | 0.597 |
| attributed_own, sentence | 0.935 | 0.966 | 0.584 | 0.633 | 0.584 |
| attributed_own, window2 | 0.922 | 0.954 | 0.554 | 0.556 | 0.549 |
| attributed_own, window3 | 0.914 | 0.951 | 0.543 | 0.512 | 0.547 |
| inferred_observed, clause | 0.827 | 0.922 | 0.607 | 0.437 | 0.281 |
| inferred_observed, sentence | 0.830 | 0.918 | 0.596 | 0.449 | 0.268 |
| inferred_observed, window2 | 0.878 | 0.921 | 0.626 | 0.501 | 0.307 |
| inferred_observed, window3 | 0.887 | 0.926 | 0.645 | 0.543 | 0.342 |
| general_particular, clause | 0.982 | 0.989 | 0.966 | 0.909 | 0.883 |
| general_particular, sentence | 0.983 | 0.989 | 0.967 | 0.915 | 0.891 |
| general_particular, window2 | 0.986 | 0.990 | 0.972 | 0.951 | 0.935 |
| general_particular, window3 | 0.987 | 0.990 | 0.975 | 0.958 | 0.944 |
| prescriptive_descriptive, clause | 0.965 | 0.979 | 0.940 | 0.901 | 0.856 |
| prescriptive_descriptive, sentence | 0.963 | 0.980 | 0.937 | 0.901 | 0.853 |
| prescriptive_descriptive, window2 | 0.957 | 0.979 | 0.922 | 0.884 | 0.832 |
| prescriptive_descriptive, window3 | 0.953 | 0.977 | 0.914 | 0.870 | 0.818 |
| hedged_asserted, clause | 0.944 | 0.979 | 0.958 | 0.873 | 0.824 |
| hedged_asserted, sentence | 0.939 | 0.977 | 0.956 | 0.860 | 0.809 |
| hedged_asserted, window2 | 0.928 | 0.972 | 0.944 | 0.823 | 0.774 |
| hedged_asserted, window3 | 0.930 | 0.971 | 0.942 | 0.809 | 0.767 |

### Coherence

| Dimension, unit | Units covered | Two or more clauses | Mixed share (clauses) | Mean gap, SD (clauses) | Mixed share (sentences) | Mean gap, SD (sentences) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence | 15,314 | 3,185 | 0.029 | 0.631 | n/a | n/a |
| attributed_own, window2 | 10,941 | 10,941 | 0.169 | 0.569 | 0.099 | 0.442 |
| attributed_own, window3 | 8,179 | 8,179 | 0.311 | 0.634 | 0.210 | 0.501 |
| inferred_observed, sentence | 15,314 | 3,185 | 0.022 | 0.443 | n/a | n/a |
| inferred_observed, window2 | 10,941 | 10,941 | 0.133 | 0.369 | 0.079 | 0.297 |
| inferred_observed, window3 | 8,179 | 8,179 | 0.247 | 0.389 | 0.174 | 0.323 |
| general_particular, sentence | 15,314 | 3,185 | 0.010 | 0.494 | n/a | n/a |
| general_particular, window2 | 10,941 | 10,941 | 0.090 | 0.479 | 0.061 | 0.373 |
| general_particular, window3 | 8,179 | 8,179 | 0.174 | 0.543 | 0.133 | 0.433 |
| prescriptive_descriptive, sentence | 15,314 | 3,185 | 0.028 | 0.343 | n/a | n/a |
| prescriptive_descriptive, window2 | 10,941 | 10,941 | 0.165 | 0.359 | 0.099 | 0.310 |
| prescriptive_descriptive, window3 | 8,179 | 8,179 | 0.312 | 0.403 | 0.218 | 0.354 |
| hedged_asserted, sentence | 15,314 | 3,185 | 0.035 | 0.674 | n/a | n/a |
| hedged_asserted, window2 | 10,941 | 10,941 | 0.205 | 0.583 | 0.124 | 0.467 |
| hedged_asserted, window3 | 8,179 | 8,179 | 0.376 | 0.594 | 0.267 | 0.483 |

### Unit comparison

| Unit | Agreement | Rank | Stability | Rank | Coherence | Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clause | 0.306 (0.287 to 0.320) | 4 | 0.685 (0.675 to 0.694) | 1 | n/a | n/a |
| sentence | 0.328 (0.306 to 0.344) | 3 | 0.681 (0.672 to 0.691) | 2 | 0.975 (0.971 to 0.979) | 1 |
| window2 | 0.379 (0.356 to 0.395) | 2 | 0.679 (0.665 to 0.692) | 3 | 0.847 (0.835 to 0.858) | 2 |
| window3 | 0.397 (0.370 to 0.416) | 1 | 0.677 (0.657 to 0.692) | 4 | 0.716 (0.698 to 0.733) | 3 |

| Measure | First minus second | 95 % interval of the difference |
| --- | ---: | ---: |
| agreement | clause - sentence | -0.030 to -0.013 |
| agreement | clause - window2 | -0.082 to -0.061 |
| agreement | clause - window3 | -0.104 to -0.074 |
| agreement | sentence - window2 | -0.055 to -0.044 |
| agreement | sentence - window3 | -0.077 to -0.058 |
| agreement | window2 - window3 | -0.023 to -0.012 |
| stability | clause - sentence | -0.005 to 0.013 |
| stability | clause - window2 | -0.003 to 0.016 |
| stability | clause - window3 | -0.006 to 0.025 |
| stability | sentence - window2 | -0.005 to 0.011 |
| stability | sentence - window3 | -0.011 to 0.024 |
| stability | window2 - window3 | -0.009 to 0.016 |
| coherence | sentence - window2 | 0.120 to 0.137 |
| coherence | sentence - window3 | 0.244 to 0.274 |
| coherence | window2 - window3 | 0.123 to 0.138 |

Favoured: None 

### Position

| Unit | R2 | R2 shuffled |
| --- | ---: | ---: |
| clause | 0.039 | -0.001 |
| sentence | 0.045 | -0.000 |
| window2 | 0.062 | -0.000 |
| window3 | 0.069 | -0.000 |

Mean D score (z) per position decile, clause:

| Dimension | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.032 | -0.196 | -0.152 | -0.062 | 0.038 | 0.144 | 0.050 | 0.045 | 0.046 | 0.081 |
| inferred_observed | -0.224 | -0.070 | -0.173 | -0.084 | -0.080 | 0.089 | -0.070 | 0.106 | 0.284 | 0.258 |
| general_particular | -0.117 | 0.003 | -0.163 | -0.120 | -0.115 | 0.044 | -0.067 | 0.087 | 0.211 | 0.265 |
| prescriptive_descriptive | -0.218 | -0.198 | -0.152 | -0.160 | 0.037 | 0.112 | 0.067 | 0.016 | 0.193 | 0.343 |
| hedged_asserted | -0.140 | -0.153 | -0.014 | -0.065 | -0.008 | 0.071 | 0.035 | 0.028 | 0.123 | 0.157 |

Mean D score (z) per position decile, sentence:

| Dimension | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | -0.058 | -0.168 | -0.129 | -0.056 | 0.010 | 0.082 | 0.115 | 0.052 | 0.073 | 0.079 |
| inferred_observed | -0.252 | -0.091 | -0.160 | -0.122 | -0.034 | 0.048 | -0.053 | 0.151 | 0.274 | 0.243 |
| general_particular | -0.198 | -0.027 | -0.174 | -0.188 | -0.055 | 0.081 | -0.025 | 0.115 | 0.191 | 0.284 |
| prescriptive_descriptive | -0.217 | -0.208 | -0.148 | -0.147 | 0.026 | 0.082 | 0.038 | 0.049 | 0.162 | 0.367 |
| hedged_asserted | -0.170 | -0.124 | -0.033 | -0.048 | -0.022 | 0.032 | 0.047 | 0.059 | 0.119 | 0.142 |

Mean D score (z) per position decile, window2:

| Dimension | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | -0.065 | -0.246 | -0.189 | -0.065 | 0.030 | 0.061 | 0.151 | 0.090 | 0.102 | 0.115 |
| inferred_observed | -0.286 | -0.118 | -0.192 | -0.114 | -0.030 | 0.063 | -0.067 | 0.157 | 0.278 | 0.285 |
| general_particular | -0.242 | -0.024 | -0.197 | -0.160 | -0.035 | 0.100 | -0.030 | 0.112 | 0.165 | 0.297 |
| prescriptive_descriptive | -0.264 | -0.235 | -0.211 | -0.146 | 0.047 | 0.088 | 0.034 | 0.076 | 0.203 | 0.392 |
| hedged_asserted | -0.242 | -0.163 | -0.016 | -0.019 | -0.030 | 0.024 | 0.003 | 0.088 | 0.128 | 0.218 |

Mean D score (z) per position decile, window3:

| Dimension | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | -0.064 | -0.269 | -0.232 | -0.092 | 0.056 | 0.042 | 0.174 | 0.107 | 0.120 | 0.117 |
| inferred_observed | -0.302 | -0.115 | -0.197 | -0.113 | -0.043 | 0.049 | -0.060 | 0.149 | 0.264 | 0.310 |
| general_particular | -0.255 | -0.008 | -0.205 | -0.145 | -0.039 | 0.101 | -0.023 | 0.096 | 0.138 | 0.305 |
| prescriptive_descriptive | -0.262 | -0.258 | -0.252 | -0.155 | 0.042 | 0.092 | 0.030 | 0.087 | 0.210 | 0.411 |
| hedged_asserted | -0.237 | -0.177 | -0.009 | -0.024 | -0.054 | 0.004 | -0.021 | 0.101 | 0.123 | 0.264 |

## Run time, memory and sampling

- Throughput was measured on 500 units (125 per type) before embedding. The first measurement, with 12
  pinned and spinning threads on a busy host, projected 10.1 h of wall time. With 6 threads and no
  spinning, one process projected 4.5 h of wall time and 23.6 core-hours for all four types.
- Both are over the 4-hour limit, so the packet's rule applied: all sentences and windows were kept,
  and clauses were sampled. Per document, a seeded 40 % of its blocks of 10 frame sentences (at least
  three blocks, seed 312) yield clauses: 15,314 of 37,420 sentences, giving 19,192 of 46,970 clauses.
  Clause figures and every coherence figure rest on that sample.
- Embedding ran as two processes of 6 threads. Seconds per type: clause 2,224; sentence 4,484;
  window2 6,518; window3 6,734. The second scoring run took
  368 s (the first 522 s).
- Peak held at once: 2,048 unit texts per embedding process, batches of 32. Building units holds one
  document. The scoring run holds numbers only and reads vectors from disk in blocks of 8,192.

## Deviations and choices

- **Re-frozen and re-run once after dropping pairs that shared a six-word run with the private corpus.**
  The privacy check after the first run found chance overlaps in 3 pairs (the writers never saw corpus
  text). A mechanical filter now drops such pairs: 1 each in attributed vs own (minimax), inferred vs
  observed (claude) and general vs particular (deepseek). Run 1 figures were known by then. The
  lexicon, definitions, units, vectors and scoring code did not change; only the pair files, their
  counts and the pair-filter module did. No M~D correlation moved by more than 0.002 and no unit type
  was favoured in either run. One reading changed: in run 1 all 20 cells were above their highest
  shuffled draw, in run 2 19 are. Run 1 is kept privately in `run1-superseded/`.
- MiniMax-M3 reasons inside the fixed 1,024-token reply. With 6 topics per call only 1 of 60
  batches gave pairs (up to 4 tries each), and that attempt was discarded. It then wrote one topic per call and was shown its own last 6
  pairs so that wording varied: 682 calls, 14 topics without a usable reply. DeepSeek wrote 6 topics
  per call in 60 calls. The Claude writer was one fresh subagent that wrote all 360 pairs, with a
  stricter length instruction (two thirds).
- The executor read a few sample pairs per writer and 14 sample clause splits before the freeze. The
  marker lists and the clause rules were not changed afterwards.
- Embedding began before the freeze. It depends only on the units and the model, both hashed in the
  freeze; no projection was made before it.
- Coherence of a clause is null in `results.json`, not a number: a clause has no smaller member. The
  favoured-unit rule therefore compares clauses on two measures, the others on three.
- `null` in `results.json` is the mean absolute correlation over 20 shuffled-pole directions.
- Clauses are cut by rules, not a parser; the known errors are in the module docstring.
- `.gitignore` covers any `data/` folder, so the synthetic lexicon and pair files were added by force.

## What this does not show

- That M or D measures the intended dimension. Both may react to the same surface cues, so agreement
  is not proof of validity, and weak agreement does not say which of them is wrong.
- Performance on real contrasts: the held-out pairs are model-written, and so are the training pairs.
- That the scores are free of topic: no topic direction was removed, and there is no cluster check yet.
- Anything about languages other than English.
- That length is harmless: longer units have more markers and fewer ties, which can raise agreement
  by itself. The high and low poles also differ in mean length on some dimensions (table above).
- An even view of the corpus: documents differ much in length and long ones weigh more in figures over
  all units. The per-document columns show the other view.
- A passed gate, or a unit type to use. The independent audit (D-023, D-014) is still to come.
