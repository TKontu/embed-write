# Epistemic dimensions pilot, iteration 2 (R313/A5, EP-09, D-026): numbers only

**LLM-built.** An LLM executor (Claude) wrote the code, the marker lists and this record; DeepSeek, MiniMax
and fresh Claude subagents wrote the contrast pairs. No human labels and no class labels were used, and nobody
has checked the result. It gives no verdict on G-01 and proposes no threshold. Iteration 1 is
`epistemic-dims-pilot-r312.md`; the findings answered here are audit 1 in `epistemic-dims-audit-log.md`.

Basis of every corpus figure: the 65 converted documents, the unit files and BAAI/bge-m3 vectors of run r312
(not embedded again), exact duplicates removed (37,401 of 37,420 sentences left). M is the marker score, D the
direction score. "Before" is iteration 1 (its pairs, its marker lists) scored again by this code on the same
deduplicated sentences. It reproduces the audit's figures (for example own agreement of attributed 0.319,
correlation of inferred with general scores 0.65). All AUC figures are turned so that **higher is better and
0.5 is no separation**; the audit's low-pole figures are 1 minus these.

## Audit 1: finding by finding

Sentence units unless stated. Status is the executor's reading of the figures; audit 2 decides.

| Audit 1 finding | What changed | Figure before | Figure after | Status |
| --- | --- | --- | --- | --- |
| 1. inferred_observed is not a distinct measurement | New instruction (one proposition, only its basis changes; same tense, person, generality), leakage filter, two generations per writer; candidate splits computed | Margin -0.074 (-0.105 to -0.045). Correlation with general scores 0.653. Separates 98.6 % of the general pairs. Lowest between-writer correlation 0.268 | Margin -0.003 (-0.049 to 0.033). Correlation 0.377. Separates 78.5 %. Between writers 0.622. But own agreement fell (0.260 to 0.210), and DeepSeek's two generations do not agree (-0.090; the other two writers 0.844 and 0.942) | **Still present** (smaller overlap, still not distinct; both candidate splits fail the same rule) |
| 2a. Descriptive pole not measured | New pairs; markers unchanged | Marker-free against descriptive AUC 0.492 (0.475 to 0.512) | 0.501 (0.488 to 0.519) | **Still present** |
| 2b. Asserted pole on the wrong side | Certainty adverbs retired, factive predicates instead; new pairs | 0.411 (0.387 to 0.443), wrong side | 0.506 (0.470 to 0.552), no separation. New markers on the old pairs: 0.418, so the pairs made the change | **Still present** (no longer on the wrong side, not measured) |
| 2c. Universal quantifiers on the particular side | Family retired; adverbs of quantification over cases instead | General-marked against marker-free AUC 0.617 (0.603 to 0.634) | 0.706 (0.686 to 0.725); 0.718 with the old pairs, so the markers made the change. General-marked sentences fell from 2,985 to 1,085 | **Repaired** |
| 2d. "Own" is first-person pronouns | New pairs hold grammatical person equal; markers unchanged | Marker-free against own AUC 0.651; inside documents 0.576 | 0.601 (0.563 to 0.633); inside documents 0.490 | **Still present** (passes the pole rule, but only through differences between documents) |
| 3. Headline statistic and null mislead | Per-pole AUC first, Spearman secondary and also on marked units; signed null over 200 draws; random-direction floor; unit rule on marked-only agreement and pole AUC | Null published as a mean absolute value (0.07 to 0.13 here) | Signed means -0.018 to 0.027; own agreement is above the 97.5 percentile of the shuffled draws for all five and above the random floor for all five (tables below) | **Repaired** (reporting). The unit types still do not separate |
| 4. Entanglement with the main corpus axes | Only measured; nothing removed (EP-04's work) | 20 components explain 0.713, 0.714, 0.920, 0.742, 0.758 of the score variance; agreement left 0.209, 0.077, 0.035, 0.186, 0.262 | 0.762, 0.786, 0.755, 0.699, 0.667; agreement left 0.214, 0.046, 0.001, 0.208, 0.289 | **Still present** |
| 5. Examples show only cases the markers decided | Seeded marker-free groups from the top and bottom tenth; one per document, two per area; duplicates and debris filtered; `pole_measured` | No marker-free group; a duplicate inside a group | Ten groups of 5 marker-free units, from 910 to 3,501 candidates each; 19 duplicate sentences removed, 725 debris sentences left out of examples | **Repaired** (the rule). Whether the examples fit is not judged here. Three documents still hold 0.547 of the attributed top tenth (0.514 before) |

## Reading the figures

- **Shape under the rule fixed before the run:** general vs particular is two-sided; prescriptive and hedged are
  one-sided (high pole only); attributed vs own and inferred vs observed are not distinct. Iteration 1 under the
  same rule: the same, except that attributed vs own was two-sided.
- **Attributed vs own got worse.** The margin fell from 0.103 to 0.024 (-0.055 to 0.097) because its direction goes
  against the general markers (-0.258), and the lowest between-writer correlation fell from 0.584 to 0.397. DeepSeek
  and MiniMax agree with each other (0.876); Claude's pairs differ from both. One possible cause, not tested: with
  person held equal, the own pole of two writers is mostly the bare statement, while Claude's keeps an explicit stance.
- **General vs particular lost agreement** (0.466 to 0.292; margin 0.286 to 0.154; particular pole 0.766 to 0.655). Its
  new pairs hold tense equal, so the direction no longer leans on past narrative; the marker list still does.
- **The high poles of hedged and prescriptive are steady:** AUC 0.812 and 0.902 against marker-free units, lowest
  area 0.803 and 0.823, lowest document 0.688 and 0.764, lowest between-writer correlation 0.668 and 0.901.
- **The leakage filter removes shared markers, not shared meaning.** Filtering changed the leakage matrix little; for
  example the inferred direction separates 0.905 of the prescriptive pairs before it and 0.912 after it.
- **The unit types do not separate.** Clause beats every other type on pole AUC (0.680, 0.673, 0.660, 0.650 from
  clause to three sentences); on marked-only agreement the windows beat clause and sentence (0.421, 0.431, 0.459,
  0.459). One measure rises with length and the other falls, as in iteration 1.
- **The candidate splits** ("reasoned conclusion", "recorded observation") have a measured high pole (0.681 and
  0.630) and margins around 0 (0.006 and -0.007). They are in the results file as provisional.

## What was built

| Part | Where |
| --- | --- |
| Marker lists version 2, per-pole scores | `experiments/epistemic_markers.py`, `experiments/data/epistemic_lexicons.json` (retired families kept with the reason) |
| Pairs, writers' instruction, filter | `experiments/epistemic_pairs.py`, `experiments/data/epistemic_contrast/r313/` (iteration 1's pairs stay one level up, set label `r312`) |
| Nulls, leakage matrix, AUC | `experiments/epistemic_directions.py`, `experiments/epistemic_stats.py` |
| Example rule | `experiments/epistemic_examples.py` |
| Results file version 2: shape and checker | `experiments/epistemic_results.py`, `experiments/data/epistemic_results_v2_example.json` (synthetic) |
| Freeze and run | `experiments/epistemic_dims.py` (`embed-pairs`, `freeze`, `run`) |

The caller is the command line; experiment code, no flag. Private output, gitignored:
`output/epistemic-dims/r313/` (`freeze.json`, `metrics.json` with every figure below, `results.json`, raw pairs, pair vectors).
Frozen 2026-12-04T17:28:59+0000; SHA-256 of `freeze.json`: `5928cfcaebdfc69841227de6f68d8f439b3381a94898ab4e837c833e393d1111`.

**Marker changes, from the audit's figures and the literature, not from corpus sentences.** Universal determiners and
pronouns (12.5 % of sentences, wrong side) are retired: they range over a contextually given set and are as common in
episodic sentences (von Fintel 1994), and generics are not universal statements (Krifka et al. 1995). Adverbs of
quantification over cases (always, never, whenever) stay as a family of their own (Lewis 1975). Certainty adverbs (wrong
side) are retired: they mark that certainty is at issue (Halliday 1985; Karttunen 1972). Factive predicates ("shows that",
"the fact that") replace them (Kiparsky & Kiparsky 1970). The new asserted family is small: 515 sentences.

## Frozen definitions

`freeze.json` was written before the first corpus projection; `run` refuses when a hash or a definition differs.

- **units:** The unit files and vectors of the r312 run, unchanged. Exact duplicates (same text after joining white space) within a unit type are removed from all statistics and examples; the first in document order stays. Coherence uses all clauses and sentences as members.
- **marker_score:** M = (H - L) / (H + L + 1) over marker matches of the high and low pole families (lexicon version 2). High evidence H / (H + 1), low evidence L / (L + 1).
- **groups:** High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole. Units whose poles balance (M = 0 with matches) are in no group. Marked: a match of any pole.
- **direction_score:** D = projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension (three writers, two generations). Where shown as a z value: minus the mean, divided by the standard deviation, over all units of the same type.
- **pole_auc:** Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free: high-marked against marker-free; free_vs_low: marker-free against low-marked; high_vs_low. Above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. Lowest area and lowest document: among those with at least 30 units in both groups. within_document: only pairs of units of the same document.
- **agreement:** Secondary. Spearman correlation between M and D over all units, and over marked units only, each with the same document bootstrap; median inside documents; lowest inside areas with at least 30 units.
- **nulls:** Shuffled poles: 200 directions, each with the poles of a random half of the pairs swapped; the signed agreement of M with each: mean, 2.5 and 97.5 percentiles. Random floor: the same for 200 random unit vectors. The mean absolute value is kept beside them; it is a floor and is not subtracted from anything.
- **margin:** Matrix: Spearman of the M of each dimension (row) with the D of each dimension (column). Discriminant margin of a dimension: its own agreement minus the largest absolute agreement of its D with the M of another dimension (the column). Interval from the same resamples, with the largest taken again in each. The same for the row (its M with other D) is reported beside it and is not used in the rule.
- **stability:** Spearman correlation between the D scores of the same units under two directions from disjoint pairs: 20 random halvings (lowest); the three pairs of writers, both generations pooled (lowest, median); the two generations of one writer, for each writer (lowest, median).
- **shape:** On sentence units. A pole is measured when the whole interval of its AUC against marker-free units is above 0.5. A dimension is distinct when the whole interval of its discriminant margin is above 0 and its lowest between-writer correlation is at least 0.5. not_distinct: it is not distinct, or no pole is measured. two_sided: distinct with both poles measured. one_sided_high / one_sided_low: distinct with that pole only. The 0.5 is a working rule of this run, set before it; it is not a proposed G-01 threshold.
- **splits:** Two candidate directions are computed with the same figures: reasoned_conclusion = mean of (inferred - plain), recorded_observation = mean of (observed - plain), over the pairs that have a plain version with no basis stated. Their markers are the high and the low families of inferred_observed, each alone; they have no low pole. The other markers in their margin are those of the other four dimensions and of the companion split. They go into the results file when inferred_observed is not_distinct.
- **coherence:** Reported, not used in the unit rule. Members are the clauses inside the unit. A member is on the high (low) pole when its D score is more than 0.5 standard deviations above (below) the mean of all clauses. A unit is mixed when it has members on both poles. Figure: 1 minus the share of mixed units, over all units whose member sentences all have their clauses in the clause sample, mean over the five dimensions. Not defined for clauses.
- **favoured_unit:** Two measures, each the mean over the five dimensions: marked_agreement (Spearman over marked units) and pole_auc (mean of high_vs_free and free_vs_low). The unit types are compared in pairs on the same 1000 document resamples. A type beats another on a measure when the 95 % interval of the difference is above 0. The favoured type wins more measures than it loses against every other type; if none does, the figures do not separate the types.
- **entanglement:** Sentence units. Share of the variance of D explained by the first 20 principal components of the unit vectors; and Spearman of M with what is left of D after least squares on those 20 components, the log of the word count and one constant per document. The Spearman correlation between the D scores of the five dimensions.
- **deciles:** Sentence units. For the top and the bottom tenth of D: median words, share without a marker of the dimension, share held by the three largest documents.
- **leakage:** Pair filter: a pair is dropped when the M of any other dimension differs between its poles. Matrix: share of the pairs of one dimension (row) whose high text has the higher D under the direction of another (column); 0.5 is none. Before: all pairs as written that pass the basic checks (not empty, poles differ, length ratio 0.5, no duplicate). After: the pairs used.
- **position:** Out-of-fold R2 (5 folds, whole documents) of a linear fit of the relative position from the five D scores; the baseline shuffles position inside each document, mean of 20.
- **examples:** For the favoured type (sentence if none). both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; disagree = largest absolute difference. free_high and free_low = seeded random marker-free units from the top and the bottom tenth of D. Five each, at most one per document and two per area. Debris is left out: fewer than 6 words, more than 30 % of visible characters not letters, more than 20 % of the words single letters, or a replacement character. pole_measured is the pole rule of shape, on the unit type shown. A group is never left out because it looks weak.
- **comparison_with_iteration_1:** The r312 pairs are scored again by this code on the same deduplicated sentences, with lexicon version 1 (iteration 1 as it was) and with version 2 (new markers only).

## Pairs written, kept and dropped

Each writer had 72 synthetic topics per generation, all 432 different. Writers saw neither corpus text nor marker lists.
A topic without a valid pair was offered again without a reason. `plain_only_*` removes the plain version and keeps the pair.

| Dimension | Writer | Generation | Written | Kept | Dropped, by first reason |
| --- | --- | ---: | ---: | ---: | --- |
| attributed_own | deepseek | 1 | 111 | 71 | leakage_inferred_observed 18, person_change 7, length_ratio 5, leakage_general_particular 4, leakage_hedged_asserted 2, tense_change 2, leakage_prescriptive_descriptive 2 |
| attributed_own | deepseek | 2 | 104 | 72 | leakage_inferred_observed 21, person_change 6, length_ratio 2, tense_change 2, leakage_prescriptive_descriptive 1 |
| attributed_own | minimax | 1 | 145 | 67 | leakage_inferred_observed 26, person_change 18, leakage_general_particular 14, length_ratio 10, tense_change 8, leakage_hedged_asserted 2 |
| attributed_own | minimax | 2 | 151 | 70 | leakage_inferred_observed 28, length_ratio 24, person_change 12, leakage_general_particular 7, tense_change 5, leakage_hedged_asserted 4, leakage_prescriptive_descriptive 1 |
| attributed_own | claude | 1 | 88 | 72 | second_pair_for_topic 6, tense_change 4, leakage_general_particular 3, leakage_hedged_asserted 1, leakage_inferred_observed 1, leakage_prescriptive_descriptive 1 |
| attributed_own | claude | 2 | 100 | 71 | leakage_general_particular 11, tense_change 6, second_pair_for_topic 6, leakage_inferred_observed 3, leakage_prescriptive_descriptive 2, leakage_hedged_asserted 1 |
| inferred_observed | deepseek | 1 | 118 | 72 | length_ratio 23, tense_change 13, plain_only_leakage 9, leakage_general_particular 5, leakage_prescriptive_descriptive 2, leakage_attributed_own 2, leakage_hedged_asserted 1 |
| inferred_observed | deepseek | 2 | 87 | 72 | plain_only_leakage 14, tense_change 10, leakage_prescriptive_descriptive 2, length_ratio 2, leakage_hedged_asserted 1 |
| inferred_observed | minimax | 1 | 73 | 72 | plain_only_leakage 7, tense_change 1 |
| inferred_observed | minimax | 2 | 79 | 72 | tense_change 4, plain_only_leakage 4, plain_only_length_ratio 4, leakage_hedged_asserted 2, leakage_attributed_own 1 |
| inferred_observed | claude | 1 | 132 | 66 | tense_change 25, leakage_general_particular 15, plain_only_leakage 14, second_pair_for_topic 10, leakage_attributed_own 9, leakage_prescriptive_descriptive 4, leakage_hedged_asserted 3 |
| inferred_observed | claude | 2 | 124 | 68 | plain_only_leakage 22, tense_change 13, leakage_attributed_own 11, second_pair_for_topic 11, leakage_general_particular 8, leakage_prescriptive_descriptive 6, leakage_hedged_asserted 5, person_change 2 |
| general_particular | deepseek | 1 | 101 | 72 | tense_change 23, leakage_inferred_observed 3, person_change 1, length_ratio 1, leakage_prescriptive_descriptive 1 |
| general_particular | deepseek | 2 | 100 | 72 | tense_change 26, length_ratio 2 |
| general_particular | minimax | 1 | 79 | 72 | leakage_inferred_observed 5, tense_change 1, leakage_attributed_own 1 |
| general_particular | minimax | 2 | 77 | 72 | leakage_inferred_observed 2, length_ratio 1, leakage_prescriptive_descriptive 1, tense_change 1 |
| general_particular | claude | 1 | 84 | 72 | second_pair_for_topic 5, tense_change 4, leakage_attributed_own 1, leakage_inferred_observed 1, leakage_prescriptive_descriptive 1 |
| general_particular | claude | 2 | 96 | 72 | second_pair_for_topic 10, person_change 8, tense_change 4, leakage_attributed_own 2 |
| prescriptive_descriptive | deepseek | 1 | 75 | 72 | leakage_hedged_asserted 2, leakage_attributed_own 1 |
| prescriptive_descriptive | deepseek | 2 | 76 | 72 | tense_change 2, leakage_inferred_observed 2 |
| prescriptive_descriptive | minimax | 1 | 145 | 69 | leakage_general_particular 75, person_change 1 |
| prescriptive_descriptive | minimax | 2 | 187 | 66 | leakage_general_particular 121 |
| prescriptive_descriptive | claude | 1 | 106 | 70 | leakage_general_particular 16, second_pair_for_topic 12, leakage_inferred_observed 3, leakage_hedged_asserted 2, tense_change 2, same_poles 1 |
| prescriptive_descriptive | claude | 2 | 116 | 72 | leakage_general_particular 15, second_pair_for_topic 13, leakage_attributed_own 5, leakage_hedged_asserted 4, tense_change 4, leakage_inferred_observed 2, person_change 1 |
| hedged_asserted | deepseek | 1 | 93 | 72 | leakage_inferred_observed 9, tense_change 5, length_ratio 2, leakage_general_particular 2, leakage_attributed_own 2, person_change 1 |
| hedged_asserted | deepseek | 2 | 108 | 71 | leakage_inferred_observed 29, tense_change 4, leakage_general_particular 2, person_change 2 |
| hedged_asserted | minimax | 1 | 281 | 66 | leakage_inferred_observed 126, leakage_attributed_own 39, tense_change 37, leakage_general_particular 13 |
| hedged_asserted | minimax | 2 | 184 | 69 | leakage_inferred_observed 60, tense_change 29, leakage_attributed_own 14, leakage_general_particular 11, same_poles 1 |
| hedged_asserted | claude | 1 | 108 | 71 | second_pair_for_topic 12, leakage_general_particular 11, tense_change 6, leakage_inferred_observed 4, leakage_prescriptive_descriptive 3, leakage_attributed_own 1 |
| hedged_asserted | claude | 2 | 104 | 70 | second_pair_for_topic 9, tense_change 7, leakage_inferred_observed 5, leakage_general_particular 5, person_change 3, leakage_attributed_own 3, corpus_overlap 1, leakage_prescriptive_descriptive 1 |

Writers: DeepSeek 180 calls for 973 pairs. MiniMax 3,566 calls, of which 1,897 gave nothing readable (its reasoning
uses up the fixed reply budget), so it wrote one topic per call with a shorter instruction. Claude: two fresh subagents, one per generation.

## Tables

### Pairs used and cosine stability (no corpus involved)

| Dimension, pair set | Pairs | Words high | Words low | Split-half min | Writers min | Writers median | Generations min | Generations median | Largest share of pairs with one cue word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r312 | 212 | 23.3 | 19.4 | 0.907 | 0.368 | 0.499 | n/a | n/a | 0.439 |
| inferred_observed, r312 | 204 | 20.7 | 19.8 | 0.842 | 0.412 | 0.456 | n/a | n/a | 0.324 |
| general_particular, r312 | 215 | 19.1 | 21.9 | 0.937 | 0.747 | 0.800 | n/a | n/a | 0.167 |
| prescriptive_descriptive, r312 | 216 | 18.3 | 17.8 | 0.960 | 0.874 | 0.911 | n/a | n/a | 0.185 |
| hedged_asserted, r312 | 214 | 18.0 | 15.8 | 0.940 | 0.753 | 0.827 | n/a | n/a | 0.178 |
| attributed_own, r313 | 423 | 24.9 | 21.3 | 0.933 | 0.221 | 0.355 | 0.682 | 0.866 | 0.149 |
| inferred_observed, r313 | 422 | 25.0 | 23.4 | 0.898 | 0.524 | 0.552 | -0.037 | 0.830 | 0.078 |
| general_particular, r313 | 432 | 20.2 | 22.9 | 0.944 | 0.477 | 0.514 | 0.771 | 0.839 | 0.109 |
| prescriptive_descriptive, r313 | 421 | 22.5 | 21.1 | 0.986 | 0.871 | 0.903 | 0.956 | 0.965 | 0.138 |
| hedged_asserted, r313 | 419 | 20.8 | 19.6 | 0.957 | 0.638 | 0.673 | 0.504 | 0.930 | 0.107 |

### Held-out pairs (train on two writers, test on the third)

| Dimension, pair set | deepseek | minimax | claude | Mean | Shuffled mean | Marker wins | Ties | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r312 | 1.000 | 1.000 | 1.000 | 1.000 | 0.495 | 0.712 | 0.283 | 0.005 |
| inferred_observed, r312 | 0.958 | 1.000 | 0.887 | 0.949 | 0.477 | 0.603 | 0.382 | 0.015 |
| general_particular, r312 | 1.000 | 1.000 | 1.000 | 1.000 | 0.584 | 0.753 | 0.233 | 0.014 |
| prescriptive_descriptive, r312 | 1.000 | 1.000 | 1.000 | 1.000 | 0.540 | 0.546 | 0.454 | 0.000 |
| hedged_asserted, r312 | 0.986 | 1.000 | 0.986 | 0.991 | 0.560 | 0.575 | 0.421 | 0.005 |
| attributed_own, r313 | 1.000 | 1.000 | 0.811 | 0.937 | 0.445 | 0.596 | 0.397 | 0.007 |
| inferred_observed, r313 | 0.847 | 0.979 | 0.978 | 0.935 | 0.490 | 0.391 | 0.574 | 0.035 |
| general_particular, r313 | 1.000 | 0.986 | 1.000 | 0.995 | 0.509 | 0.421 | 0.579 | 0.000 |
| prescriptive_descriptive, r313 | 1.000 | 1.000 | 1.000 | 1.000 | 0.438 | 0.561 | 0.437 | 0.002 |
| hedged_asserted, r313 | 0.909 | 0.985 | 0.986 | 0.960 | 0.449 | 0.652 | 0.348 | 0.000 |

### Leakage matrix, iteration 1 pairs (row: pairs; column: direction; 0.5 is none)

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | 0.590 | 0.538 | 0.448 | 0.637 |
| inferred_observed | 0.495 | 0.990 | 0.779 | 0.520 | 0.740 |
| general_particular | 0.461 | 0.986 | 1.000 | 0.516 | 0.577 |
| prescriptive_descriptive | 0.431 | 0.648 | 0.403 | 1.000 | 0.903 |
| hedged_asserted | 0.846 | 0.883 | 0.617 | 0.794 | 0.995 |

### Leakage matrix, iteration 2, before the filter (row: pairs; column: direction; 0.5 is none)

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.993 | 0.229 | 0.466 | 0.578 | 0.831 |
| inferred_observed | 0.336 | 0.969 | 0.713 | 0.763 | 0.700 |
| general_particular | 0.574 | 0.821 | 1.000 | 0.534 | 0.602 |
| prescriptive_descriptive | 0.612 | 0.905 | 0.445 | 1.000 | 0.841 |
| hedged_asserted | 0.875 | 0.810 | 0.604 | 0.834 | 0.982 |

### Leakage matrix, iteration 2, after the filter (row: pairs; column: direction; 0.5 is none)

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.995 | 0.246 | 0.468 | 0.593 | 0.813 |
| inferred_observed | 0.363 | 0.974 | 0.713 | 0.777 | 0.697 |
| general_particular | 0.562 | 0.785 | 1.000 | 0.643 | 0.623 |
| prescriptive_descriptive | 0.717 | 0.912 | 0.587 | 1.000 | 0.848 |
| hedged_asserted | 0.823 | 0.730 | 0.585 | 0.764 | 0.981 |

### Cosine between directions, r312 pairs

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | 0.026 | 0.004 | -0.036 | 0.136 |
| inferred_observed | 0.026 | 1.000 | 0.425 | 0.073 | 0.250 |
| general_particular | 0.004 | 0.425 | 1.000 | 0.004 | 0.063 |
| prescriptive_descriptive | -0.036 | 0.073 | 0.004 | 1.000 | 0.238 |
| hedged_asserted | 0.136 | 0.250 | 0.063 | 0.238 | 1.000 |

### Cosine between directions, r313 pairs

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.200 | 0.019 | 0.046 | 0.164 |
| inferred_observed | -0.200 | 1.000 | 0.153 | 0.145 | 0.115 |
| general_particular | 0.019 | 0.153 | 1.000 | 0.031 | 0.051 |
| prescriptive_descriptive | 0.046 | 0.145 | 0.031 | 1.000 | 0.160 |
| hedged_asserted | 0.164 | 0.115 | 0.051 | 0.160 | 1.000 |

Cosine between the two split directions: 0.588 

### Units after removing exact duplicates

| Unit | Units | Duplicates removed | Kept | Debris (left out of examples only) |
| --- | ---: | ---: | ---: | ---: |
| clause | 19,192 | 67 | 19,125 | 1,158 |
| sentence | 37,420 | 19 | 37,401 | 725 |
| window2 | 28,370 | 7 | 28,363 | 154 |
| window3 | 22,709 | 2 | 22,707 | 67 |

### Per-pole AUC, iteration 2

| Dimension, unit | Comparison | First group | Second group | AUC | 95 % interval | Within document | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, clause | high_vs_free | 1,676 | 15,489 | 0.782 | 0.757 to 0.802 | 0.771 | 0.653 | 0.659 | 8 |
| attributed_own, clause | free_vs_low | 15,489 | 1,855 | 0.597 | 0.562 to 0.623 | 0.503 | 0.448 | 0.374 | 20 |
| attributed_own, clause | high_vs_low | 1,676 | 1,855 | 0.856 | 0.824 to 0.877 | 0.764 | 0.684 | 0.712 | 3 |
| attributed_own, sentence | high_vs_free | 3,735 | 29,220 | 0.763 | 0.735 to 0.786 | 0.745 | 0.692 | 0.683 | 15 |
| attributed_own, sentence | free_vs_low | 29,220 | 4,159 | 0.601 | 0.563 to 0.633 | 0.490 | 0.474 | 0.376 | 38 |
| attributed_own, sentence | high_vs_low | 3,735 | 4,159 | 0.844 | 0.810 to 0.869 | 0.747 | 0.715 | 0.572 | 10 |
| attributed_own, window2 | high_vs_free | 4,689 | 18,551 | 0.713 | 0.682 to 0.741 | 0.692 | 0.588 | 0.588 | 18 |
| attributed_own, window2 | free_vs_low | 18,551 | 4,681 | 0.593 | 0.546 to 0.628 | 0.460 | 0.427 | 0.329 | 40 |
| attributed_own, window2 | high_vs_low | 4,689 | 4,681 | 0.799 | 0.754 to 0.827 | 0.643 | 0.599 | 0.493 | 13 |
| attributed_own, window3 | high_vs_free | 4,852 | 12,870 | 0.700 | 0.663 to 0.735 | 0.677 | 0.513 | 0.522 | 17 |
| attributed_own, window3 | free_vs_low | 12,870 | 4,476 | 0.578 | 0.522 to 0.614 | 0.448 | 0.391 | 0.303 | 37 |
| attributed_own, window3 | high_vs_low | 4,852 | 4,476 | 0.777 | 0.725 to 0.811 | 0.602 | 0.517 | 0.452 | 13 |
| inferred_observed, clause | high_vs_free | 786 | 16,241 | 0.626 | 0.607 to 0.647 | 0.648 | 0.591 | 0.606 | 8 |
| inferred_observed, clause | free_vs_low | 16,241 | 2,024 | 0.661 | 0.640 to 0.692 | 0.619 | 0.608 | 0.531 | 9 |
| inferred_observed, clause | high_vs_low | 786 | 2,024 | 0.777 | 0.756 to 0.809 | 0.768 | 0.683 | 0.724 | 8 |
| inferred_observed, sentence | high_vs_free | 1,916 | 30,637 | 0.622 | 0.605 to 0.640 | 0.634 | 0.575 | 0.483 | 14 |
| inferred_observed, sentence | free_vs_low | 30,637 | 4,657 | 0.660 | 0.641 to 0.683 | 0.624 | 0.607 | 0.511 | 16 |
| inferred_observed, sentence | high_vs_low | 1,916 | 4,657 | 0.773 | 0.751 to 0.801 | 0.758 | 0.687 | 0.501 | 11 |
| inferred_observed, window2 | high_vs_free | 2,633 | 19,733 | 0.583 | 0.566 to 0.604 | 0.593 | 0.535 | 0.483 | 19 |
| inferred_observed, window2 | free_vs_low | 19,733 | 5,618 | 0.676 | 0.657 to 0.701 | 0.626 | 0.595 | 0.424 | 19 |
| inferred_observed, window2 | high_vs_low | 2,633 | 5,618 | 0.755 | 0.729 to 0.784 | 0.726 | 0.649 | 0.522 | 12 |
| inferred_observed, window3 | high_vs_free | 2,857 | 13,622 | 0.563 | 0.540 to 0.593 | 0.571 | 0.516 | 0.419 | 21 |
| inferred_observed, window3 | free_vs_low | 13,622 | 5,694 | 0.682 | 0.661 to 0.710 | 0.624 | 0.574 | 0.401 | 20 |
| inferred_observed, window3 | high_vs_low | 2,857 | 5,694 | 0.744 | 0.713 to 0.778 | 0.706 | 0.605 | 0.519 | 13 |
| general_particular, clause | high_vs_free | 485 | 7,694 | 0.742 | 0.716 to 0.764 | 0.743 | 0.688 | 0.739 | 2 |
| general_particular, clause | free_vs_low | 7,694 | 10,787 | 0.619 | 0.596 to 0.633 | 0.611 | 0.479 | 0.402 | 41 |
| general_particular, clause | high_vs_low | 485 | 10,787 | 0.845 | 0.811 to 0.865 | 0.852 | 0.688 | 0.814 | 2 |
| general_particular, sentence | high_vs_free | 1,085 | 13,215 | 0.706 | 0.686 to 0.725 | 0.704 | 0.657 | 0.628 | 9 |
| general_particular, sentence | free_vs_low | 13,215 | 22,752 | 0.655 | 0.629 to 0.670 | 0.647 | 0.531 | 0.422 | 50 |
| general_particular, sentence | high_vs_low | 1,085 | 22,752 | 0.840 | 0.808 to 0.857 | 0.844 | 0.693 | 0.649 | 9 |
| general_particular, window2 | high_vs_free | 978 | 5,901 | 0.654 | 0.630 to 0.676 | 0.632 | 0.604 | 0.545 | 8 |
| general_particular, window2 | free_vs_low | 5,901 | 21,062 | 0.777 | 0.733 to 0.797 | 0.780 | 0.581 | 0.490 | 46 |
| general_particular, window2 | high_vs_low | 978 | 21,062 | 0.879 | 0.843 to 0.896 | 0.862 | 0.685 | 0.767 | 8 |
| general_particular, window3 | high_vs_free | 856 | 3,171 | 0.618 | 0.586 to 0.647 | 0.587 | 0.537 | 0.589 | 5 |
| general_particular, window3 | free_vs_low | 3,171 | 18,281 | 0.819 | 0.763 to 0.846 | 0.819 | 0.599 | 0.540 | 35 |
| general_particular, window3 | high_vs_low | 856 | 18,281 | 0.886 | 0.839 to 0.908 | 0.864 | 0.651 | 0.753 | 6 |
| prescriptive_descriptive, clause | high_vs_free | 1,244 | 16,873 | 0.905 | 0.885 to 0.916 | 0.921 | 0.843 | 0.894 | 8 |
| prescriptive_descriptive, clause | free_vs_low | 16,873 | 956 | 0.515 | 0.495 to 0.542 | 0.504 | 0.505 | 0.465 | 8 |
| prescriptive_descriptive, clause | high_vs_low | 1,244 | 956 | 0.913 | 0.897 to 0.925 | 0.921 | 0.881 | 0.881 | 7 |
| prescriptive_descriptive, sentence | high_vs_free | 2,956 | 32,120 | 0.902 | 0.885 to 0.914 | 0.921 | 0.823 | 0.764 | 21 |
| prescriptive_descriptive, sentence | free_vs_low | 32,120 | 2,174 | 0.501 | 0.488 to 0.519 | 0.498 | 0.466 | 0.410 | 16 |
| prescriptive_descriptive, sentence | high_vs_low | 2,956 | 2,174 | 0.905 | 0.890 to 0.917 | 0.919 | 0.855 | 0.839 | 11 |
| prescriptive_descriptive, window2 | high_vs_free | 3,593 | 21,466 | 0.859 | 0.837 to 0.875 | 0.888 | 0.782 | 0.677 | 31 |
| prescriptive_descriptive, window2 | free_vs_low | 21,466 | 2,936 | 0.506 | 0.486 to 0.524 | 0.505 | 0.456 | 0.417 | 20 |
| prescriptive_descriptive, window2 | high_vs_low | 3,593 | 2,936 | 0.860 | 0.840 to 0.876 | 0.885 | 0.798 | 0.727 | 17 |
| prescriptive_descriptive, window3 | high_vs_free | 3,718 | 15,303 | 0.832 | 0.807 to 0.853 | 0.865 | 0.747 | 0.668 | 32 |
| prescriptive_descriptive, window3 | free_vs_low | 15,303 | 3,193 | 0.513 | 0.490 to 0.535 | 0.507 | 0.470 | 0.362 | 25 |
| prescriptive_descriptive, window3 | high_vs_low | 3,718 | 3,193 | 0.839 | 0.818 to 0.857 | 0.867 | 0.758 | 0.628 | 19 |
| hedged_asserted, clause | high_vs_free | 1,849 | 17,023 | 0.828 | 0.813 to 0.842 | 0.841 | 0.791 | 0.734 | 17 |
| hedged_asserted, clause | free_vs_low | 17,023 | 221 | 0.523 | 0.469 to 0.594 | 0.466 | 0.423 | 0.399 | 1 |
| hedged_asserted, clause | high_vs_low | 1,849 | 221 | 0.834 | 0.805 to 0.873 | 0.822 | 0.790 | 0.789 | 1 |
| hedged_asserted, sentence | high_vs_free | 4,259 | 32,541 | 0.812 | 0.799 to 0.824 | 0.822 | 0.803 | 0.688 | 41 |
| hedged_asserted, sentence | free_vs_low | 32,541 | 515 | 0.506 | 0.470 to 0.552 | 0.465 | 0.444 | 0.397 | 5 |
| hedged_asserted, sentence | high_vs_low | 4,259 | 515 | 0.812 | 0.787 to 0.842 | 0.803 | 0.779 | 0.720 | 5 |
| hedged_asserted, window2 | high_vs_free | 5,996 | 21,520 | 0.729 | 0.714 to 0.742 | 0.742 | 0.714 | 0.621 | 45 |
| hedged_asserted, window2 | free_vs_low | 21,520 | 655 | 0.514 | 0.478 to 0.557 | 0.484 | 0.452 | 0.371 | 6 |
| hedged_asserted, window2 | high_vs_low | 5,996 | 655 | 0.736 | 0.708 to 0.767 | 0.739 | 0.700 | 0.603 | 6 |
| hedged_asserted, window3 | high_vs_free | 6,657 | 15,098 | 0.696 | 0.680 to 0.712 | 0.705 | 0.663 | 0.522 | 46 |
| hedged_asserted, window3 | free_vs_low | 15,098 | 682 | 0.499 | 0.467 to 0.539 | 0.470 | 0.444 | 0.438 | 5 |
| hedged_asserted, window3 | high_vs_low | 6,657 | 682 | 0.691 | 0.662 to 0.725 | 0.686 | 0.644 | 0.647 | 5 |

### Per-pole AUC, the two candidate splits

| Dimension, unit | Comparison | First group | Second group | AUC | 95 % interval | Within document | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reasoned_conclusion, clause | high_vs_free | 877 | 16,241 | 0.702 | 0.670 to 0.726 | 0.740 | 0.630 | 0.659 | 8 |
| reasoned_conclusion, sentence | high_vs_free | 2,156 | 30,637 | 0.681 | 0.658 to 0.696 | 0.701 | 0.637 | 0.574 | 14 |
| reasoned_conclusion, window2 | high_vs_free | 3,191 | 19,733 | 0.623 | 0.595 to 0.643 | 0.655 | 0.587 | 0.513 | 23 |
| reasoned_conclusion, window3 | high_vs_free | 3,721 | 13,622 | 0.587 | 0.555 to 0.612 | 0.623 | 0.549 | 0.442 | 26 |
| recorded_observation, clause | high_vs_free | 2,100 | 16,241 | 0.638 | 0.618 to 0.665 | 0.626 | 0.593 | 0.527 | 9 |
| recorded_observation, sentence | high_vs_free | 4,855 | 30,637 | 0.630 | 0.610 to 0.655 | 0.622 | 0.547 | 0.505 | 17 |
| recorded_observation, window2 | high_vs_free | 6,036 | 19,733 | 0.597 | 0.572 to 0.629 | 0.581 | 0.530 | 0.479 | 20 |
| recorded_observation, window3 | high_vs_free | 6,303 | 13,622 | 0.589 | 0.564 to 0.625 | 0.571 | 0.517 | 0.424 | 21 |

### Per-pole AUC, iteration 1 as it was (its pairs, lexicon version 1), same deduplicated sentences

| Dimension, unit | Comparison | First group | Second group | AUC | 95 % interval | Within document | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence | high_vs_free | 3,735 | 29,220 | 0.763 | 0.740 to 0.783 | 0.744 | 0.706 | 0.676 | 15 |
| attributed_own, sentence | free_vs_low | 29,220 | 4,159 | 0.651 | 0.611 to 0.683 | 0.576 | 0.422 | 0.357 | 38 |
| attributed_own, sentence | high_vs_low | 3,735 | 4,159 | 0.865 | 0.836 to 0.886 | 0.800 | 0.752 | 0.718 | 10 |
| inferred_observed, sentence | high_vs_free | 1,916 | 30,637 | 0.678 | 0.660 to 0.692 | 0.699 | 0.625 | 0.549 | 14 |
| inferred_observed, sentence | free_vs_low | 30,637 | 4,657 | 0.685 | 0.669 to 0.706 | 0.652 | 0.608 | 0.545 | 16 |
| inferred_observed, sentence | high_vs_low | 1,916 | 4,657 | 0.843 | 0.828 to 0.859 | 0.834 | 0.717 | 0.597 | 11 |
| general_particular, sentence | high_vs_free | 2,985 | 11,438 | 0.617 | 0.603 to 0.634 | 0.608 | 0.593 | 0.536 | 34 |
| general_particular, sentence | free_vs_low | 11,438 | 21,847 | 0.766 | 0.753 to 0.774 | 0.732 | 0.636 | 0.511 | 48 |
| general_particular, sentence | high_vs_low | 2,985 | 21,847 | 0.842 | 0.828 to 0.851 | 0.805 | 0.730 | 0.644 | 32 |
| prescriptive_descriptive, sentence | high_vs_free | 2,956 | 32,120 | 0.895 | 0.875 to 0.907 | 0.911 | 0.833 | 0.763 | 21 |
| prescriptive_descriptive, sentence | free_vs_low | 32,120 | 2,174 | 0.492 | 0.475 to 0.512 | 0.487 | 0.453 | 0.393 | 16 |
| prescriptive_descriptive, sentence | high_vs_low | 2,956 | 2,174 | 0.896 | 0.879 to 0.909 | 0.910 | 0.868 | 0.770 | 11 |
| hedged_asserted, sentence | high_vs_free | 4,203 | 32,227 | 0.822 | 0.810 to 0.834 | 0.826 | 0.797 | 0.714 | 40 |
| hedged_asserted, sentence | free_vs_low | 32,227 | 832 | 0.411 | 0.387 to 0.443 | 0.394 | 0.369 | 0.365 | 5 |
| hedged_asserted, sentence | high_vs_low | 4,203 | 832 | 0.761 | 0.741 to 0.784 | 0.754 | 0.733 | 0.674 | 5 |

### Per-pole AUC, iteration 1 pairs with lexicon version 2

| Dimension, unit | Comparison | First group | Second group | AUC | 95 % interval | Within document | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence | high_vs_free | 3,735 | 29,220 | 0.763 | 0.740 to 0.783 | 0.744 | 0.706 | 0.676 | 15 |
| attributed_own, sentence | free_vs_low | 29,220 | 4,159 | 0.651 | 0.611 to 0.683 | 0.576 | 0.422 | 0.357 | 38 |
| attributed_own, sentence | high_vs_low | 3,735 | 4,159 | 0.865 | 0.836 to 0.886 | 0.800 | 0.752 | 0.718 | 10 |
| inferred_observed, sentence | high_vs_free | 1,916 | 30,637 | 0.678 | 0.660 to 0.692 | 0.699 | 0.625 | 0.549 | 14 |
| inferred_observed, sentence | free_vs_low | 30,637 | 4,657 | 0.685 | 0.669 to 0.706 | 0.652 | 0.608 | 0.545 | 16 |
| inferred_observed, sentence | high_vs_low | 1,916 | 4,657 | 0.843 | 0.828 to 0.859 | 0.834 | 0.717 | 0.597 | 11 |
| general_particular, sentence | high_vs_free | 1,085 | 13,215 | 0.718 | 0.698 to 0.739 | 0.718 | 0.687 | 0.624 | 9 |
| general_particular, sentence | free_vs_low | 13,215 | 22,752 | 0.768 | 0.753 to 0.776 | 0.731 | 0.638 | 0.521 | 50 |
| general_particular, sentence | high_vs_low | 1,085 | 22,752 | 0.901 | 0.883 to 0.911 | 0.897 | 0.800 | 0.742 | 9 |
| prescriptive_descriptive, sentence | high_vs_free | 2,956 | 32,120 | 0.895 | 0.875 to 0.907 | 0.911 | 0.833 | 0.763 | 21 |
| prescriptive_descriptive, sentence | free_vs_low | 32,120 | 2,174 | 0.492 | 0.475 to 0.512 | 0.487 | 0.453 | 0.393 | 16 |
| prescriptive_descriptive, sentence | high_vs_low | 2,956 | 2,174 | 0.896 | 0.879 to 0.909 | 0.910 | 0.868 | 0.770 | 11 |
| hedged_asserted, sentence | high_vs_free | 4,259 | 32,541 | 0.821 | 0.809 to 0.833 | 0.825 | 0.793 | 0.718 | 41 |
| hedged_asserted, sentence | free_vs_low | 32,541 | 515 | 0.418 | 0.387 to 0.454 | 0.392 | 0.368 | 0.328 | 5 |
| hedged_asserted, sentence | high_vs_low | 4,259 | 515 | 0.773 | 0.743 to 0.804 | 0.762 | 0.729 | 0.673 | 5 |

### Agreement of marker and direction score (secondary)

| Dimension, unit | Units | Marker coverage | Spearman | 95 % interval | Marked only | 95 % interval | Within document (median) | Lowest area | Documents positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, clause | 19,125 | 0.190 | 0.273 | 0.217 to 0.314 | 0.587 | 0.493 to 0.622 | 0.162 | 0.062 | 0.877 |
| attributed_own, sentence | 37,401 | 0.219 | 0.282 | 0.218 to 0.333 | 0.577 | 0.475 to 0.616 | 0.126 | 0.069 | 0.892 |
| attributed_own, window2 | 28,363 | 0.346 | 0.309 | 0.229 to 0.367 | 0.518 | 0.419 to 0.565 | 0.129 | 0.028 | 0.723 |
| attributed_own, window3 | 22,707 | 0.433 | 0.323 | 0.227 to 0.387 | 0.487 | 0.379 to 0.538 | 0.081 | -0.002 | 0.769 |
| inferred_observed, clause | 19,125 | 0.151 | 0.196 | 0.175 to 0.221 | 0.375 | 0.336 to 0.441 | 0.121 | 0.076 | 0.908 |
| inferred_observed, sentence | 37,401 | 0.181 | 0.210 | 0.189 to 0.230 | 0.381 | 0.338 to 0.445 | 0.163 | 0.096 | 0.939 |
| inferred_observed, window2 | 28,363 | 0.304 | 0.265 | 0.237 to 0.294 | 0.399 | 0.349 to 0.464 | 0.201 | 0.097 | 0.939 |
| inferred_observed, window3 | 22,707 | 0.400 | 0.292 | 0.253 to 0.331 | 0.393 | 0.335 to 0.462 | 0.214 | 0.080 | 0.892 |
| general_particular, clause | 19,125 | 0.598 | 0.223 | 0.183 to 0.251 | 0.102 | 0.061 to 0.154 | 0.097 | 0.012 | 0.769 |
| general_particular, sentence | 37,401 | 0.647 | 0.292 | 0.251 to 0.319 | 0.171 | 0.133 to 0.220 | 0.158 | 0.093 | 0.908 |
| general_particular, window2 | 28,363 | 0.792 | 0.531 | 0.488 to 0.554 | 0.439 | 0.396 to 0.481 | 0.295 | 0.217 | 0.985 |
| general_particular, window3 | 22,707 | 0.860 | 0.603 | 0.557 to 0.628 | 0.535 | 0.490 to 0.572 | 0.390 | 0.243 | 0.954 |
| prescriptive_descriptive, clause | 19,125 | 0.118 | 0.275 | 0.237 to 0.311 | 0.692 | 0.662 to 0.716 | 0.294 | 0.212 | 1.000 |
| prescriptive_descriptive, sentence | 37,401 | 0.141 | 0.295 | 0.265 to 0.324 | 0.676 | 0.647 to 0.700 | 0.292 | 0.231 | 1.000 |
| prescriptive_descriptive, window2 | 28,363 | 0.243 | 0.330 | 0.299 to 0.361 | 0.626 | 0.589 to 0.651 | 0.315 | 0.257 | 0.969 |
| prescriptive_descriptive, window3 | 22,707 | 0.326 | 0.352 | 0.319 to 0.384 | 0.595 | 0.555 to 0.625 | 0.338 | 0.264 | 0.939 |
| hedged_asserted, clause | 19,125 | 0.110 | 0.322 | 0.298 to 0.353 | 0.351 | 0.308 to 0.394 | 0.328 | 0.289 | 0.969 |
| hedged_asserted, sentence | 37,401 | 0.130 | 0.328 | 0.307 to 0.356 | 0.348 | 0.321 to 0.378 | 0.351 | 0.302 | 0.969 |
| hedged_asserted, window2 | 28,363 | 0.241 | 0.318 | 0.296 to 0.344 | 0.310 | 0.282 to 0.342 | 0.316 | 0.294 | 0.969 |
| hedged_asserted, window3 | 22,707 | 0.335 | 0.309 | 0.284 to 0.339 | 0.284 | 0.252 to 0.321 | 0.304 | 0.279 | 0.939 |
| reasoned_conclusion, clause | 19,125 | 0.151 | 0.149 | 0.125 to 0.168 | 0.371 | 0.303 to 0.425 | 0.113 | 0.086 | 0.754 |
| reasoned_conclusion, sentence | 37,401 | 0.181 | 0.149 | 0.133 to 0.162 | 0.348 | 0.312 to 0.384 | 0.127 | 0.109 | 0.846 |
| reasoned_conclusion, window2 | 28,363 | 0.304 | 0.157 | 0.127 to 0.176 | 0.360 | 0.322 to 0.385 | 0.140 | 0.094 | 0.815 |
| reasoned_conclusion, window3 | 22,707 | 0.400 | 0.153 | 0.115 to 0.179 | 0.340 | 0.301 to 0.368 | 0.131 | 0.063 | 0.739 |
| recorded_observation, clause | 19,125 | 0.151 | 0.146 | 0.121 to 0.170 | 0.077 | 0.024 to 0.155 | 0.136 | 0.075 | 0.815 |
| recorded_observation, sentence | 37,401 | 0.181 | 0.147 | 0.119 to 0.172 | 0.093 | 0.043 to 0.158 | 0.116 | 0.041 | 0.892 |
| recorded_observation, window2 | 28,363 | 0.304 | 0.130 | 0.092 to 0.172 | 0.077 | 0.018 to 0.156 | 0.101 | 0.033 | 0.831 |
| recorded_observation, window3 | 22,707 | 0.400 | 0.129 | 0.084 to 0.184 | 0.083 | 0.018 to 0.171 | 0.123 | 0.019 | 0.800 |

### Agreement, iteration 1 as it was

| Dimension, unit | Units | Marker coverage | Spearman | 95 % interval | Marked only | 95 % interval | Within document (median) | Lowest area | Documents positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence | 37,401 | 0.219 | 0.319 | 0.262 to 0.369 | 0.616 | 0.534 to 0.650 | 0.195 | 0.010 | 0.831 |
| inferred_observed, sentence | 37,401 | 0.181 | 0.260 | 0.240 to 0.276 | 0.497 | 0.456 to 0.546 | 0.199 | 0.121 | 0.985 |
| general_particular, sentence | 37,401 | 0.694 | 0.466 | 0.427 to 0.494 | 0.325 | 0.271 to 0.407 | 0.367 | 0.285 | 1.000 |
| prescriptive_descriptive, sentence | 37,401 | 0.141 | 0.285 | 0.255 to 0.313 | 0.662 | 0.628 to 0.687 | 0.266 | 0.215 | 1.000 |
| hedged_asserted, sentence | 37,401 | 0.138 | 0.307 | 0.285 to 0.334 | 0.352 | 0.328 to 0.378 | 0.327 | 0.283 | 0.985 |

### Signed null and random floor (200 draws each)

| Dimension, unit | Own agreement | Shuffled mean | Shuffled 2.5 to 97.5 % | Shuffled mean absolute | Random mean | Random 2.5 to 97.5 % | Random mean absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, clause | 0.273 | 0.017 | -0.142 to 0.155 | 0.066 | -0.003 | -0.129 to 0.105 | 0.052 |
| attributed_own, sentence | 0.282 | 0.016 | -0.148 to 0.160 | 0.069 | -0.004 | -0.141 to 0.113 | 0.054 |
| attributed_own, window2 | 0.309 | 0.015 | -0.202 to 0.209 | 0.096 | -0.004 | -0.187 to 0.152 | 0.071 |
| attributed_own, window3 | 0.323 | 0.016 | -0.250 to 0.268 | 0.119 | -0.004 | -0.231 to 0.176 | 0.087 |
| inferred_observed, clause | 0.196 | -0.005 | -0.123 to 0.120 | 0.053 | -0.004 | -0.132 to 0.117 | 0.053 |
| inferred_observed, sentence | 0.210 | -0.006 | -0.140 to 0.125 | 0.056 | -0.004 | -0.140 to 0.133 | 0.055 |
| inferred_observed, window2 | 0.265 | -0.009 | -0.161 to 0.166 | 0.074 | -0.005 | -0.159 to 0.158 | 0.066 |
| inferred_observed, window3 | 0.292 | -0.010 | -0.178 to 0.181 | 0.083 | -0.005 | -0.176 to 0.173 | 0.072 |
| general_particular, clause | 0.223 | -0.017 | -0.253 to 0.244 | 0.105 | 0.002 | -0.205 to 0.233 | 0.085 |
| general_particular, sentence | 0.292 | -0.018 | -0.268 to 0.260 | 0.113 | 0.002 | -0.213 to 0.225 | 0.088 |
| general_particular, window2 | 0.531 | -0.028 | -0.341 to 0.314 | 0.145 | 0.003 | -0.239 to 0.275 | 0.111 |
| general_particular, window3 | 0.603 | -0.031 | -0.368 to 0.340 | 0.162 | 0.003 | -0.265 to 0.313 | 0.125 |
| prescriptive_descriptive, clause | 0.275 | 0.026 | -0.182 to 0.191 | 0.090 | -0.003 | -0.078 to 0.073 | 0.033 |
| prescriptive_descriptive, sentence | 0.295 | 0.027 | -0.206 to 0.212 | 0.097 | -0.002 | -0.077 to 0.077 | 0.034 |
| prescriptive_descriptive, window2 | 0.330 | 0.028 | -0.199 to 0.214 | 0.099 | -0.003 | -0.079 to 0.074 | 0.035 |
| prescriptive_descriptive, window3 | 0.352 | 0.029 | -0.208 to 0.217 | 0.100 | -0.003 | -0.083 to 0.073 | 0.036 |
| hedged_asserted, clause | 0.322 | 0.007 | -0.197 to 0.188 | 0.089 | -0.007 | -0.085 to 0.084 | 0.038 |
| hedged_asserted, sentence | 0.328 | 0.008 | -0.194 to 0.186 | 0.086 | -0.007 | -0.091 to 0.085 | 0.036 |
| hedged_asserted, window2 | 0.318 | 0.007 | -0.178 to 0.168 | 0.077 | -0.005 | -0.082 to 0.081 | 0.035 |
| hedged_asserted, window3 | 0.309 | 0.007 | -0.170 to 0.169 | 0.077 | -0.005 | -0.085 to 0.081 | 0.038 |
| reasoned_conclusion, clause | 0.149 | -0.001 | -0.068 to 0.068 | 0.029 | -0.004 | -0.062 to 0.048 | 0.022 |
| reasoned_conclusion, sentence | 0.149 | -0.001 | -0.069 to 0.075 | 0.030 | -0.004 | -0.058 to 0.043 | 0.021 |
| reasoned_conclusion, window2 | 0.157 | 0.000 | -0.066 to 0.078 | 0.030 | -0.005 | -0.064 to 0.046 | 0.023 |
| reasoned_conclusion, window3 | 0.153 | 0.001 | -0.067 to 0.081 | 0.031 | -0.005 | -0.061 to 0.051 | 0.024 |
| recorded_observation, clause | 0.146 | 0.005 | -0.151 to 0.141 | 0.062 | 0.002 | -0.142 to 0.140 | 0.058 |
| recorded_observation, sentence | 0.147 | 0.008 | -0.163 to 0.156 | 0.067 | 0.003 | -0.148 to 0.136 | 0.061 |
| recorded_observation, window2 | 0.130 | 0.011 | -0.213 to 0.228 | 0.097 | 0.003 | -0.183 to 0.165 | 0.074 |
| recorded_observation, window3 | 0.129 | 0.011 | -0.239 to 0.266 | 0.111 | 0.004 | -0.210 to 0.176 | 0.084 |

### Signed null and random floor, iteration 1 as it was

| Dimension, unit | Own agreement | Shuffled mean | Shuffled 2.5 to 97.5 % | Shuffled mean absolute | Random mean | Random 2.5 to 97.5 % | Random mean absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence | 0.319 | 0.004 | -0.177 to 0.171 | 0.078 | -0.004 | -0.141 to 0.113 | 0.054 |
| inferred_observed, sentence | 0.260 | -0.002 | -0.192 to 0.160 | 0.072 | -0.004 | -0.140 to 0.133 | 0.055 |
| general_particular, sentence | 0.466 | 0.031 | -0.280 to 0.306 | 0.130 | 0.003 | -0.205 to 0.229 | 0.087 |
| prescriptive_descriptive, sentence | 0.285 | -0.008 | -0.194 to 0.192 | 0.088 | -0.002 | -0.077 to 0.077 | 0.034 |
| hedged_asserted, sentence | 0.307 | -0.001 | -0.198 to 0.184 | 0.081 | -0.007 | -0.081 to 0.072 | 0.033 |

### Marker (row) by direction (column) agreement, sentence, iteration 1 as it was

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.319 | 0.037 | -0.045 | 0.012 | 0.012 |
| inferred_observed | -0.038 | 0.260 | 0.180 | 0.047 | 0.057 |
| general_particular | -0.216 | 0.334 | 0.466 | -0.025 | -0.033 |
| prescriptive_descriptive | 0.065 | 0.078 | 0.095 | 0.285 | 0.085 |
| hedged_asserted | 0.022 | 0.153 | 0.061 | 0.090 | 0.307 |

### Marker (row) by direction (column) agreement, clause, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.273 | -0.084 | -0.004 | 0.032 | 0.019 |
| inferred_observed | -0.073 | 0.196 | 0.108 | 0.071 | -0.007 |
| general_particular | -0.256 | 0.208 | 0.223 | -0.033 | -0.070 |
| prescriptive_descriptive | 0.057 | 0.078 | 0.046 | 0.275 | 0.054 |
| hedged_asserted | 0.007 | 0.164 | 0.117 | 0.113 | 0.322 |

### Marker (row) by direction (column) agreement, sentence, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.282 | -0.093 | -0.023 | 0.027 | 0.017 |
| inferred_observed | -0.074 | 0.210 | 0.137 | 0.070 | 0.007 |
| general_particular | -0.258 | 0.214 | 0.292 | -0.052 | -0.055 |
| prescriptive_descriptive | 0.070 | 0.078 | 0.068 | 0.295 | 0.052 |
| hedged_asserted | 0.003 | 0.162 | 0.116 | 0.106 | 0.328 |

### Marker (row) by direction (column) agreement, window2, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.309 | -0.154 | -0.145 | 0.050 | -0.004 |
| inferred_observed | -0.027 | 0.265 | 0.246 | 0.099 | 0.076 |
| general_particular | -0.189 | 0.321 | 0.531 | -0.024 | 0.063 |
| prescriptive_descriptive | 0.090 | 0.087 | 0.085 | 0.330 | 0.058 |
| hedged_asserted | -0.022 | 0.168 | 0.131 | 0.103 | 0.318 |

### Marker (row) by direction (column) agreement, window3, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.323 | -0.195 | -0.220 | 0.067 | -0.035 |
| inferred_observed | -0.004 | 0.292 | 0.288 | 0.105 | 0.102 |
| general_particular | -0.155 | 0.361 | 0.603 | -0.022 | 0.115 |
| prescriptive_descriptive | 0.093 | 0.101 | 0.097 | 0.352 | 0.068 |
| hedged_asserted | -0.036 | 0.174 | 0.138 | 0.101 | 0.309 |

### Correlation between the D scores of the sentences, iteration 1

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.062 | 0.056 | 0.184 | 0.324 |
| inferred_observed | -0.062 | 1.000 | 0.653 | 0.203 | 0.322 |
| general_particular | 0.056 | 0.653 | 1.000 | 0.159 | 0.191 |
| prescriptive_descriptive | 0.184 | 0.203 | 0.159 | 1.000 | 0.390 |
| hedged_asserted | 0.324 | 0.322 | 0.191 | 0.390 | 1.000 |

### Correlation between the D scores, clause, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.279 | 0.168 | 0.188 | 0.312 |
| inferred_observed | -0.279 | 1.000 | 0.346 | 0.284 | 0.172 |
| general_particular | 0.168 | 0.346 | 1.000 | 0.078 | 0.219 |
| prescriptive_descriptive | 0.188 | 0.284 | 0.078 | 1.000 | 0.321 |
| hedged_asserted | 0.312 | 0.172 | 0.219 | 0.321 | 1.000 |

### Correlation between the D scores, sentence, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.262 | 0.146 | 0.216 | 0.293 |
| inferred_observed | -0.262 | 1.000 | 0.377 | 0.283 | 0.184 |
| general_particular | 0.146 | 0.377 | 1.000 | 0.097 | 0.199 |
| prescriptive_descriptive | 0.216 | 0.283 | 0.097 | 1.000 | 0.319 |
| hedged_asserted | 0.293 | 0.184 | 0.199 | 0.319 | 1.000 |

### Correlation between the D scores, window2, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.310 | -0.015 | 0.242 | 0.164 |
| inferred_observed | -0.310 | 1.000 | 0.457 | 0.231 | 0.186 |
| general_particular | -0.015 | 0.457 | 1.000 | 0.064 | 0.130 |
| prescriptive_descriptive | 0.242 | 0.231 | 0.064 | 1.000 | 0.286 |
| hedged_asserted | 0.164 | 0.186 | 0.130 | 0.286 | 1.000 |

### Correlation between the D scores, window3, iteration 2

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.311 | -0.059 | 0.249 | 0.111 |
| inferred_observed | -0.311 | 1.000 | 0.498 | 0.194 | 0.205 |
| general_particular | -0.059 | 0.498 | 1.000 | 0.033 | 0.135 |
| prescriptive_descriptive | 0.249 | 0.194 | 0.033 | 1.000 | 0.252 |
| hedged_asserted | 0.111 | 0.205 | 0.135 | 0.252 | 1.000 |

### Discriminant margin

| Dimension, unit | Own | Largest other | Marker of | Margin | 95 % interval | Row margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence, iteration 1 | 0.319 | -0.216 | general_particular | 0.103 | 0.036 to 0.169 | 0.274 |
| inferred_observed, sentence, iteration 1 | 0.260 | 0.334 | general_particular | -0.074 | -0.105 to -0.045 | 0.081 |
| general_particular, sentence, iteration 1 | 0.466 | 0.180 | inferred_observed | 0.286 | 0.255 to 0.318 | 0.131 |
| prescriptive_descriptive, sentence, iteration 1 | 0.285 | 0.090 | hedged_asserted | 0.195 | 0.149 to 0.238 | 0.190 |
| hedged_asserted, sentence, iteration 1 | 0.307 | 0.085 | prescriptive_descriptive | 0.223 | 0.194 to 0.257 | 0.154 |
| attributed_own, clause | 0.273 | -0.256 | general_particular | 0.018 | -0.057 to 0.084 | 0.189 |
| attributed_own, sentence | 0.282 | -0.258 | general_particular | 0.024 | -0.055 to 0.097 | 0.189 |
| attributed_own, window2 | 0.309 | -0.189 | general_particular | 0.120 | 0.037 to 0.189 | 0.155 |
| attributed_own, window3 | 0.323 | -0.155 | general_particular | 0.167 | 0.081 to 0.234 | 0.103 |
| inferred_observed, clause | 0.196 | 0.208 | general_particular | -0.012 | -0.051 to 0.019 | 0.088 |
| inferred_observed, sentence | 0.210 | 0.214 | general_particular | -0.003 | -0.049 to 0.033 | 0.073 |
| inferred_observed, window2 | 0.265 | 0.321 | general_particular | -0.056 | -0.109 to -0.011 | 0.019 |
| inferred_observed, window3 | 0.292 | 0.361 | general_particular | -0.069 | -0.129 to -0.017 | 0.004 |
| general_particular, clause | 0.223 | 0.117 | hedged_asserted | 0.105 | 0.058 to 0.129 | -0.033 |
| general_particular, sentence | 0.292 | 0.137 | inferred_observed | 0.154 | 0.124 to 0.176 | 0.034 |
| general_particular, window2 | 0.531 | 0.246 | inferred_observed | 0.285 | 0.244 to 0.323 | 0.210 |
| general_particular, window3 | 0.603 | 0.288 | inferred_observed | 0.315 | 0.264 to 0.362 | 0.242 |
| prescriptive_descriptive, clause | 0.275 | 0.113 | hedged_asserted | 0.162 | 0.110 to 0.216 | 0.196 |
| prescriptive_descriptive, sentence | 0.295 | 0.106 | hedged_asserted | 0.189 | 0.140 to 0.233 | 0.217 |
| prescriptive_descriptive, window2 | 0.330 | 0.103 | hedged_asserted | 0.227 | 0.182 to 0.266 | 0.240 |
| prescriptive_descriptive, window3 | 0.352 | 0.105 | inferred_observed | 0.247 | 0.201 to 0.287 | 0.252 |
| hedged_asserted, clause | 0.322 | -0.070 | general_particular | 0.252 | 0.206 to 0.300 | 0.158 |
| hedged_asserted, sentence | 0.328 | -0.055 | general_particular | 0.273 | 0.231 to 0.308 | 0.166 |
| hedged_asserted, window2 | 0.318 | 0.076 | inferred_observed | 0.242 | 0.206 to 0.274 | 0.151 |
| hedged_asserted, window3 | 0.309 | 0.115 | general_particular | 0.194 | 0.140 to 0.234 | 0.134 |
| reasoned_conclusion, clause | 0.149 | 0.140 | hedged_asserted | 0.009 | -0.022 to 0.037 | n/a |
| reasoned_conclusion, sentence | 0.149 | 0.143 | hedged_asserted | 0.006 | -0.017 to 0.027 | n/a |
| reasoned_conclusion, window2 | 0.157 | 0.226 | general_particular | -0.069 | -0.112 to -0.027 | n/a |
| reasoned_conclusion, window3 | 0.153 | 0.297 | general_particular | -0.143 | -0.193 to -0.091 | n/a |
| recorded_observation, clause | 0.146 | -0.170 | general_particular | -0.024 | -0.057 to 0.004 | n/a |
| recorded_observation, sentence | 0.147 | -0.154 | general_particular | -0.007 | -0.046 to 0.022 | n/a |
| recorded_observation, window2 | 0.130 | -0.094 | general_particular | 0.036 | -0.010 to 0.062 | n/a |
| recorded_observation, window3 | 0.129 | -0.074 | general_particular | 0.056 | -0.009 to 0.079 | n/a |

### Stability of the D scores (Spearman between unit scores)

| Dimension, unit | Split-half min | Writers min | Writers median | Generations min | Generations median |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own, sentence, iteration 1 | 0.935 | 0.584 | 0.584 | n/a | n/a |
| inferred_observed, sentence, iteration 1 | 0.830 | 0.268 | 0.449 | n/a | n/a |
| general_particular, sentence, iteration 1 | 0.983 | 0.891 | 0.915 | n/a | n/a |
| prescriptive_descriptive, sentence, iteration 1 | 0.963 | 0.853 | 0.901 | n/a | n/a |
| hedged_asserted, sentence, iteration 1 | 0.939 | 0.809 | 0.860 | n/a | n/a |
| attributed_own, clause | 0.968 | 0.381 | 0.473 | 0.672 | 0.916 |
| attributed_own, sentence | 0.968 | 0.397 | 0.483 | 0.681 | 0.917 |
| attributed_own, window2 | 0.961 | 0.410 | 0.461 | 0.720 | 0.899 |
| attributed_own, window3 | 0.955 | 0.407 | 0.439 | 0.736 | 0.886 |
| inferred_observed, clause | 0.925 | 0.602 | 0.639 | -0.120 | 0.850 |
| inferred_observed, sentence | 0.927 | 0.622 | 0.662 | -0.090 | 0.844 |
| inferred_observed, window2 | 0.932 | 0.687 | 0.702 | -0.015 | 0.853 |
| inferred_observed, window3 | 0.934 | 0.723 | 0.725 | 0.029 | 0.860 |
| general_particular, clause | 0.973 | 0.631 | 0.690 | 0.846 | 0.929 |
| general_particular, sentence | 0.973 | 0.630 | 0.691 | 0.844 | 0.932 |
| general_particular, window2 | 0.974 | 0.692 | 0.767 | 0.840 | 0.944 |
| general_particular, window3 | 0.976 | 0.747 | 0.806 | 0.846 | 0.949 |
| prescriptive_descriptive, clause | 0.987 | 0.895 | 0.917 | 0.964 | 0.968 |
| prescriptive_descriptive, sentence | 0.988 | 0.901 | 0.920 | 0.965 | 0.967 |
| prescriptive_descriptive, window2 | 0.988 | 0.905 | 0.918 | 0.964 | 0.964 |
| prescriptive_descriptive, window3 | 0.987 | 0.902 | 0.910 | 0.959 | 0.963 |
| hedged_asserted, clause | 0.939 | 0.681 | 0.690 | 0.635 | 0.907 |
| hedged_asserted, sentence | 0.936 | 0.668 | 0.684 | 0.638 | 0.910 |
| hedged_asserted, window2 | 0.936 | 0.583 | 0.634 | 0.623 | 0.912 |
| hedged_asserted, window3 | 0.940 | 0.546 | 0.616 | 0.631 | 0.912 |
| reasoned_conclusion, clause | 0.842 | 0.239 | 0.415 | 0.597 | 0.827 |
| reasoned_conclusion, sentence | 0.847 | 0.240 | 0.392 | 0.608 | 0.817 |
| reasoned_conclusion, window2 | 0.864 | 0.313 | 0.324 | 0.583 | 0.801 |
| reasoned_conclusion, window3 | 0.878 | 0.328 | 0.356 | 0.591 | 0.795 |
| recorded_observation, clause | 0.923 | 0.576 | 0.645 | 0.441 | 0.856 |
| recorded_observation, sentence | 0.920 | 0.570 | 0.642 | 0.417 | 0.852 |
| recorded_observation, window2 | 0.914 | 0.588 | 0.630 | 0.369 | 0.853 |
| recorded_observation, window3 | 0.913 | 0.577 | 0.629 | 0.381 | 0.850 |

### Entanglement and length, sentence

| Dimension | Explained by 20 components, iteration 1 | iteration 2 | Agreement left, iteration 1 | iteration 2 | Correlation with length, iteration 1 | iteration 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.713 | 0.762 | 0.209 | 0.214 | 0.405 | 0.397 |
| inferred_observed | 0.714 | 0.786 | 0.077 | 0.046 | 0.192 | 0.219 |
| general_particular | 0.920 | 0.755 | 0.035 | 0.001 | 0.165 | 0.306 |
| prescriptive_descriptive | 0.742 | 0.699 | 0.186 | 0.208 | 0.221 | 0.191 |
| hedged_asserted | 0.758 | 0.667 | 0.262 | 0.289 | 0.414 | 0.324 |

### Top and bottom tenth of D, sentence

| Dimension, set | Median words top | bottom | Marker-free top | bottom | In three largest documents, top | bottom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, iteration 1 | 29 | 14 | 0.639 | 0.716 | 0.514 | 0.264 |
| inferred_observed, iteration 1 | 25 | 17 | 0.854 | 0.739 | 0.190 | 0.412 |
| general_particular, iteration 1 | 27 | 17 | 0.526 | 0.108 | 0.244 | 0.443 |
| prescriptive_descriptive, iteration 1 | 24 | 16 | 0.484 | 0.940 | 0.400 | 0.310 |
| hedged_asserted, iteration 1 | 27 | 14 | 0.487 | 0.970 | 0.298 | 0.322 |
| attributed_own, iteration 2 | 30 | 14 | 0.641 | 0.797 | 0.547 | 0.242 |
| inferred_observed, iteration 2 | 27 | 18 | 0.866 | 0.756 | 0.274 | 0.462 |
| general_particular, iteration 2 | 28 | 15 | 0.572 | 0.253 | 0.218 | 0.440 |
| prescriptive_descriptive, iteration 2 | 24 | 17 | 0.463 | 0.936 | 0.416 | 0.279 |
| hedged_asserted, iteration 2 | 26 | 15 | 0.498 | 0.963 | 0.344 | 0.310 |

### Shape by the frozen rule (sentence units)

| Dimension | Shape | Why |
| --- | ---: | ---: |
| attributed_own | not_distinct | high pole measured, low pole measured; margin 0.024, lower bound -0.055 not above 0; lowest between-writer correlation 0.397 below 0.5 |
| inferred_observed | not_distinct | high pole measured, low pole measured; margin -0.003, lower bound -0.049 not above 0; lowest between-writer correlation 0.622 at or above 0.5 |
| general_particular | two_sided | high pole measured, low pole measured; margin 0.154, lower bound 0.124 above 0; lowest between-writer correlation 0.630 at or above 0.5 |
| prescriptive_descriptive | one_sided_high | high pole measured, low pole not measured; margin 0.189, lower bound 0.140 above 0; lowest between-writer correlation 0.902 at or above 0.5 |
| hedged_asserted | one_sided_high | high pole measured, low pole not measured; margin 0.273, lower bound 0.231 above 0; lowest between-writer correlation 0.668 at or above 0.5 |
| reasoned_conclusion | not_distinct | high pole measured, low pole not measured; margin 0.006, lower bound -0.017 not above 0; lowest between-writer correlation 0.240 below 0.5 |
| recorded_observation | not_distinct | high pole measured, low pole not measured; margin -0.007, lower bound -0.046 not above 0; lowest between-writer correlation 0.570 at or above 0.5 |

Iteration 1 under the same rule: {'attributed_own': 'two_sided', 'inferred_observed': 'not_distinct', 'general_particular': 'two_sided', 'prescriptive_descriptive': 'one_sided_high', 'hedged_asserted': 'one_sided_high'} 

### Unit comparison

| Unit | Marked-only agreement | 95 % interval | Pole AUC | 95 % interval | Agreement | Stability | Coherence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clause | 0.421 | 0.399 to 0.440 | 0.680 | 0.670 to 0.689 | 0.258 | 0.484 | n/a |
| sentence | 0.431 | 0.410 to 0.450 | 0.673 | 0.664 to 0.680 | 0.281 | 0.495 | 0.972 |
| window2 | 0.459 | 0.438 to 0.474 | 0.660 | 0.652 to 0.667 | 0.351 | 0.515 | 0.829 |
| window3 | 0.459 | 0.435 to 0.475 | 0.650 | 0.640 to 0.657 | 0.376 | 0.526 | 0.680 |

| Measure | First minus second | 95 % interval of the difference |
| --- | ---: | ---: |
| marked_agreement | clause - sentence | -0.021 to 0.005 |
| marked_agreement | clause - window2 | -0.053 to -0.019 |
| marked_agreement | clause - window3 | -0.056 to -0.017 |
| marked_agreement | sentence - window2 | -0.036 to -0.017 |
| marked_agreement | sentence - window3 | -0.039 to -0.015 |
| marked_agreement | window2 - window3 | -0.006 to 0.005 |
| pole_auc | clause - sentence | 0.002 to 0.014 |
| pole_auc | clause - window2 | 0.013 to 0.029 |
| pole_auc | clause - window3 | 0.022 to 0.041 |
| pole_auc | sentence - window2 | 0.009 to 0.018 |
| pole_auc | sentence - window3 | 0.017 to 0.030 |
| pole_auc | window2 - window3 | 0.008 to 0.013 |

Wins: {'clause': {'sentence': 1, 'window2': 1, 'window3': 1}, 'sentence': {'clause': 0, 'window2': 1, 'window3': 1}, 'window2': {'clause': 1, 'sentence': 1, 'window3': 1}, 'window3': {'clause': 1, 'sentence': 1, 'window2': 0}} Favoured: None 

### Coherence with clauses as members

| Dimension, unit | Units covered | Mixed share | Mean gap, SD |
| --- | ---: | ---: | ---: |
| attributed_own, sentence | 15,306 | 0.028 | 0.561 |
| inferred_observed, sentence | 15,306 | 0.026 | 0.384 |
| general_particular, sentence | 15,306 | 0.024 | 0.665 |
| prescriptive_descriptive, sentence | 15,306 | 0.028 | 0.297 |
| hedged_asserted, sentence | 15,306 | 0.033 | 0.514 |
| attributed_own, window2 | 10,938 | 0.164 | 0.606 |
| inferred_observed, window2 | 10,938 | 0.155 | 0.407 |
| general_particular, window2 | 10,938 | 0.163 | 0.650 |
| prescriptive_descriptive, window2 | 10,938 | 0.168 | 0.273 |
| hedged_asserted, window2 | 10,938 | 0.207 | 0.451 |
| attributed_own, window3 | 8,178 | 0.304 | 0.720 |
| inferred_observed, window3 | 8,178 | 0.289 | 0.479 |
| general_particular, window3 | 8,178 | 0.300 | 0.732 |
| prescriptive_descriptive, window3 | 8,178 | 0.319 | 0.308 |
| hedged_asserted, window3 | 8,178 | 0.386 | 0.463 |

### Position

| Unit | R2 | R2 shuffled |
| --- | ---: | ---: |
| clause | 0.048 | -0.001 |
| sentence | 0.049 | -0.000 |
| window2 | 0.069 | -0.000 |
| window3 | 0.076 | -0.001 |

### Example groups (sentence units): shown of candidates

| Dimension | both_high | both_low | disagree | free_high | free_low |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 2,381 | 5 of 2,902 |
| inferred_observed | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 3,213 | 5 of 2,755 |
| general_particular | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 2,130 | 5 of 910 |
| prescriptive_descriptive | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 1,704 | 5 of 3,436 |
| hedged_asserted | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 1,849 | 5 of 3,501 |


## Run time and memory

- The scoring run took 260 s with 6 threads. Embedding 9,354 pair texts took under 30 minutes on a busy host.
- Peak held at once: the numbers of one unit type (at most 37,420 units; one 32-bit score per unit and direction), one block
  of 8,192 unit vectors, and all pair vectors (9,354). No unit text is held beyond the one being read and the examples.

## Deviations and choices

- **r312's `freeze.json` has no hash of the vector files,** only of the units. The unit files match it. The vectors were
  checked through their completion records (unit hash and count) and by embedding 16 evenly spaced units of each type again:
  lowest cosine with the stored vector 1.000. Their hashes are now in r313's `freeze.json`.
- The writers' instruction was tuned in three small trial calls on synthetic topics before the pairs were written, and a
  mechanical tense check was added to the filter. The trial pairs were discarded. No corpus figure was known then.
- The pair filter also needs a length ratio of 0.7, and the same person and tense in both poles; the packet asked for the leakage check.
- MiniMax's first hedged generation ended at 57 valid pairs; it was continued on its open topics to 66
  (a first continuation was stopped by a time limit and left nothing).
- For the topics still open, the Claude writers were asked for two new items each, with a reminder to keep both
  versions parallel; the first valid item counts. Second valid ones are counted as `second_pair_for_topic`.
- The own pole: with person held equal, some attributed pairs read "a report states that we observed ...". They pass the
  mechanical filter and were kept.
- The Claude writer was two subagents (one per generation) instead of one, so that the generations are independent. Within a
  generation the cloud writers were shown their own last pairs, so pairs of one generation are not independent of each other.
- Margins use the audit's view (a dimension's direction against the other marker lists). The other view (its markers against
  the other directions) is in the table as "row margin" and is not used in the rule.
- `marked` units with balanced poles are in no pole group.

## What this does not show

- That M or D measures the intended dimension. Both may react to the same surface cues, so agreement is not proof of
  validity, and weak agreement does not say which of them is wrong.
- Performance on real contrasts: the pairs, held-out ones included, are model-written.
- That the scores are free of topic: no topic direction was removed, and there is no cluster check yet.
- Anything about languages other than English.
- That length is harmless: scores still correlate with length (0.191 to 0.397), and the poles of the pairs differ in mean length.
- An even view of the corpus: long documents weigh more in figures over all units. The within-document, lowest-area and
  lowest-document columns show the other view.
- Stability across embedding models: one model was used. Paraphrase robustness was not tested.
- That the examples fit: auditor tallies, in audit 1 and later, are a model's reading, and none was made here.
- A passed gate, or a unit type to use.
