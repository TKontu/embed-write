# Epistemic dimensions, pilot run ep15: pairs and markers repaired after audit 2

**LLM-built.** Contrast pairs, marker lists, marker reads and code come from language models. No expert and no human
label was used. This is not a G-01 result and it proposes no threshold. Numbers only; no corpus text.

Run `ep15` (R313/A13, item EP-15), 2026-12-04. Basis: the 37,401 deduplicated sentences of 65
documents and their stored vectors from run r312, unchanged. Private outputs: `output/epistemic-dims/ep15/`.
Audit 2 is in `epistemic-dims-audit-log.md`; the run before is `epistemic-dims-pilot-r313.md`.

> **Audit status (planner, 2026-12-04, D-023):** audit 3 reads **not yet** (3 material, 6 minor;
> `epistemic-dims-audit-log.md`, "Audit 3"). The figures reproduce. `stance_other_own` measures the first
> person, `inferred_observed` reads hedging as well as inference, and far more than "a few" pairs miss the
> contrast (55 of 144 read differ only on the target). Prescriptive and general hold. Nothing here is to be
> shown to the operator as a result.

## Result in short

- General vs particular is two-sided, and prescriptive and hedged are one-sided (high), by a stricter rule than before.
  Only prescriptive keeps its shape in every variation. General loses it without Claude's pairs (row margin); hedged loses
  it without DeepSeek's pairs (row margin) or without generation 2 (between-writer correlation).
- Attribution frame and another's stance vs the writer's own now have stable directions with measured poles, but the two
  scores correlate 0.671. By the rule neither is distinct.
- Inferred vs observed is stable between generations now, but fails both margins. It is not distinct.
- The marker lists no longer overlap. The price is coverage: the marked share falls from 18 % to 2.2 % for inferred vs
  observed and from 13 % to 3.4 % for hedged.

## Audit-2 material findings

| Finding | State | Before (r313, audit 2) | Now (ep15) |
| --- | --- | --- | --- |
| 1. "Distinct" is decided by overlapping marker lists | **repaired** | Marker scores of inferred and general correlate 0.312, of attributed and general -0.182; only the column margin was in the rule | 0.002 for inferred and general; the largest of all pairs is -0.100 (frame and general). A stretch of text counts once. Both margins, score correlation and pair leakage are in the rule. Leaving out either margin changes no shape |
| 2. Attributed vs own is two measurements, split by writer | **repaired** as to the split; a new limit | Lowest between-writer correlation 0.397, lowest between two single generations 0.166; own pole inside documents 0.490 | Two pair sets. Frame 0.803 and 0.768, stance 0.822 and 0.770; own pole inside documents 0.763 (0.650 to 0.794), on 293 marked sentences. New limit: the two direction scores correlate 0.671 (upper bound 0.708, ceiling 0.5), so they are not two separate scores |
| 3. Inferred vs observed is three contrasts; generations sample templates | **still present**, in part | Lowest between single generations -0.090, median 0.593; column margin -0.003, row margin +0.073 | Lowest 0.525, median 0.722: the generations agree. But the margins are -0.049 (-0.084 to -0.031) and +0.023 (-0.002 to 0.044), both fail, and the template is worse for one writer: one word marks the high pole in 72 to 79 % of MiniMax's pairs (17 % in r313) |
| 4. The general pole is thinly marked; names as a shared cue | **still present**, in part | 1,085 general-marked sentences (2.9 %); 10 of 20 read marker-free ones were general; particular poles without name or number: 90, 38 and 28 % by writer | 1,306 sentences (3.5 %); 8 of 30 marker-free ones read as general. The pair side is repaired: 94, 89 and 74 % without name or number. Pole AUC 0.767 against 0.706, agreement 0.226 against 0.292 |

The 10 of 20 (audit 2) were drawn from sentences that had left the general-marked group, the 8 of 30 from all marker-free
sentences. They are not the same measure.

### What came from the markers and what from the pairs

- General: the row margin fails with the r313 markers (+0.034, lower bound -0.023) and holds with the new markers on the
  same r313 pairs (+0.130, lower bound 0.076). The markers did that; the new pairs give +0.113.
- Stance: with the new markers on the r313 pairs the own pole is not measured (0.490 inside documents); with the new pairs
  it is (0.763). The pairs did that. The high pole is measured by both, but rests on 163 sentences, and deleting its
  markers closes 6 % of the gap against 9 % for random words: the score does not react to those markers.
- Inferred: the new markers alone make the margins worse (-0.073 and +0.018). The new pairs improve them a little and
  repair the agreement between generations.
- Hedged: the pairs are the same. Its agreement falls from 0.328 to 0.165 and its column margin from 0.273 to 0.112
  because the family of single hedge words was dropped after the precision read. The row margin falls from 0.050 to 0.025
  with the new frame direction beside it; its lower bound is 0.011.

## Frozen definitions

In `freeze.json` (sha256 `33d86c690652c2bb1e052500287aebb705e8cc75e8bf14e7fa9975cd8c69ed42`, 2026-12-04T20:31:47+0000), the second of two freezes. The first, with the same rules, was made
before any corpus projection of the new pairs; see "Deviations".

- **units**: The sentence units and vectors of the r312 run, unchanged. Exact duplicates (same text after joining white space) are removed from all statistics and examples; the first in document order stays.
- **sets**: r313: its pairs and lexicon version 2, as published. r313_new_markers: the same directions, lexicon version 3; the attributed_own direction then stands for both attribution_frame and stance_other_own, and these two are not compared with each other in margins, score correlation or leakage. ep15: the new pairs (prescriptive and hedged: the r313 pairs) and lexicon version 3.
- **marker_score**: M = (H - L) / (H + L + 1) over counted matches of the high and low pole families. Version 3: a stretch of text counts once; of overlapping matches the longer counts, at equal length the family that comes first in the file. High evidence H / (H + 1), low evidence L / (L + 1).
- **groups**: High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole; for attribution_frame also no match of the high pole of stance_other_own, because another's stance is a frame as well. Units whose poles balance are in no group.
- **direction_score**: D = projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension, all writers and generations. As a z value: minus the mean, divided by the standard deviation, over all sentences.
- **pole_auc**: Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free, free_vs_low, high_vs_low; above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. within_document: only pairs of units of the same document, pooled, with its own interval from the same resamples. Lowest area and document: at least 30 units in both groups.
- **agreement**: Spearman of M and D over all sentences, and over marked ones, with the same bootstrap. Null: 200 directions with the poles of a random half of the pairs swapped. Floor: 200 random unit vectors.
- **margins**: Own agreement minus the largest absolute cross agreement. Column: the D of the dimension with the M of every other. Row: the M of the dimension with the D of every other. Each interval comes from the same 1000 document resamples, with the largest taken again in each.
- **score_correlation**: The largest absolute Spearman of the D of the dimension with the D of another; the interval takes the largest again in each resample.
- **pair_leakage**: How far the contrast of another dimension moves this score: the absolute mean projection of the other dimension's pair differences on this direction, divided by the mean projection of its own pairs. The largest over the others. Also reported, not in the rule: the share of pairs whose high text projects higher.
- **stability**: Spearman of the D scores of the same sentences under directions from disjoint pairs. Writers: each two writers, generations pooled. Single generations: each two of all single generations of all writers (lowest, median), also apart for generations of one writer and of two writers.
- **distinct**: All six must hold. (1) The whole interval of the column margin is above 0. (2) The same for the row margin. (3) The whole interval of the largest score correlation is below 0.5. (4) The largest pair leakage is below 0.5: no other contrast moves the score half as much as its own. (5) The lowest between-writer correlation is at least 0.5. (6) Of the correlations between two single generations the median is at least 0.5 and the lowest above 0. The 0.5 values are working rules set before any corpus projection of the new pairs; they are not proposed G-01 thresholds.
- **shape**: A pole is measured when the whole intervals of its AUC against marker-free units are above 0.5 both over all units and inside documents. A pole without marker families is not measurable. attribution_frame was declared one-sided (high) before the run. not_distinct: not distinct, or no pole measured; two_sided, one_sided_high, one_sided_low: distinct with these poles. r313 and its rule stay as published; its sets are also judged by this rule.
- **left_out**: The shape of the ep15 set again, each time with all directions built without one writer or without one generation number, and with the column or the row margin left out of the rule.
- **marker_free_pairs**: Agreement of M with the direction built only from pairs in which neither text has a marker of the dimension (lexicon of the set); not defined below 30 such pairs.
- **deletion**: Per dimension and pole with markers (version 3): 200 seeded sentences of the marked group that are not debris; the counted matches of that pole are cut out and the rest embedded again. Control: the same number of words, drawn by seed from the words outside the matches, is cut out instead. Gap closed: mean change of D towards the marker-free mean, divided by the distance of the 200 sentences from it.
- **entanglement**: Share of the variance of D explained by the first 20 principal components of the sentence vectors; Spearman of M with what is left of D after those components, the log of the word count and one constant per document; Spearman of D with the word count.
- **deciles**: For the top and the bottom tenth of D: median words, share without a marker of the dimension, share held by the three largest documents.
- **template**: Per writer and generation: the share of pairs with one or more of the three words that most often occur in one pole only (chosen one after the other, function words left out), the share with the first alone, and the share in which all differing words of a pole equal those of another pair.
- **examples**: both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; disagree = largest absolute difference; free_high and free_low = seeded random marker-free sentences from the top and the bottom tenth of D. Five each, at most one per document and two per area, no debris (fewer than 6 words, more than 30 % of visible characters not letters, more than 20 % single letters, or a replacement character). pole_measured is the pole rule of shape. No group is left out because it looks weak.

### Definitions given to the writers

The same text went to every writer and generation.

- **attribution_frame**: "high" - FRAMED: the statement is presented as somebody else's: some described person, group, document or body is named as the one whose statement it is, and the writer only passes it on. "low" - UNFRAMED: exactly the same statement, word for word, with no sign of whose it is. The two differ by the frame and by nothing else. Neither version contains I, we, our, us or my. Use many kinds of source, and many ways of crediting them.
- **stance_other_own**: "high" - ANOTHER'S STANCE: some other described person, group or document holds this position and is committed to it; the writer does not say whether they share it. "low" - THE WRITER'S OWN STANCE: the writer holds the same position, with the same commitment, and says so in the first person (sometimes I, sometimes we). Both versions say who holds the position, in a frame of the same length; the position itself is worded the same. It is a matter of judgement, not a measured fact. The high version never contains I, we, our, us or my: the other source does not say "we" either.
- **inferred_observed**: The pair is about HOW THE CLAIM IS KNOWN, not about why it holds. "high" - INFERRED: the claim is known by working it out from other things (signs, traces, calculation, comparison, elimination); nobody saw, measured or recorded the thing itself. "low" - OBSERVED: the very thing claimed was directly seen, measured or taken down in a record. Both versions make the same claim in the same words and both say how it is known, at the same length. Neither explains or causes anything: no reason why the claim holds, no mechanism.
- **general_particular**: "high" - GENERAL: the statement is about a kind of thing, or about what happens as a rule. "low" - PARTICULAR: the same statement is about one specific thing, case or occasion of that kind. Verb tense is the same in both versions: present in both, or past in both.

## Pairs and how they were made

- Writers: DeepSeek and MiniMax through `python -m experiments.epistemic_pairs write`, and fresh Claude subagents, one
  per generation. Each generation has its own 72 synthetic topics. No writer saw an earlier pair.
- Prescriptive and hedged use the r313 pairs unchanged.
- `attribution_frame` was declared one-sided (high) before the run. Its high poles are longer by the frame: 21.6 against
  15.3 words, longer in all pairs. The score correlates 0.453 with sentence length, so length is a confound here.
- `stance_other_own`: the first-person words are the contrast itself, so the template check is high by design there
  (79 to 99 % have one of three).
- A few pairs passed the filters and miss the contrast when read (for example a place in place of a source). They stay;
  no pair was removed by hand.

## Markers

- Version 3 is in `experiments/data/epistemic_lexicons.json` with the source of every family. Version 2 is unchanged.
- Floor 0.70 of all hits read, unclear ones counted against the family, fixed before the first read. Reader: an LLM
  evaluator, not an expert. Two families sit exactly at the floor (`citations`, `bare_plural_subject`).
- Families below the floor were narrowed and read again on a fresh seed, at most twice; those still below were dropped.
- The asserted pole has no markers, so it is reported as not measurable. A missed low case in the table below is a plain
  description or assertion; such sentences are the normal case and have no marker by design.

## Tables

Sets: "r313 as published" (its pairs and lexicon 2; every figure compared equals the published one: pole areas, agreement,
column margin with interval, lowest between-writer correlation), "r313 pairs, new markers", "ep15 pairs, new markers". For
the second set the attributed_own direction stands for both frame and stance. The r313 set is also judged by the rule of
this run; the published shape is in its own column.

### Pairs written, dropped and kept

| Dimension, writer, generation | Written | Kept | Dropped | Reasons | Commonest one-pole word | Pairs with it | Pairs with one of three | Same differing words as another pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame, deepseek 1 | 110 | 72 | 38 | leakage_general_particular 13; length_ratio 7; statement_changed 4; same_poles 2; tense_change 2; second_pair_for_topic 10 | high according | 19 % | 43 % | 0 % |
| attribution_frame, deepseek 2 | 110 | 72 | 38 | statement_changed 2; leakage_general_particular 12; same_poles 6; length_ratio 5; tense_change 2; leakage_inferred_observed 1; second_pair_for_topic 10 | high according | 19 % | 40 % | 0 % |
| attribution_frame, minimax 1 | 100 | 72 | 28 | length_ratio 2; leakage_general_particular 22; leakage_inferred_observed 2; tense_change 2 | high according | 50 % | 79 % | 0 % |
| attribution_frame, minimax 2 | 98 | 72 | 26 | leakage_general_particular 17; leakage_inferred_observed 4; statement_changed 2; same_poles 1; length_ratio 1; tense_change 1 | high according | 50 % | 75 % | 0 % |
| attribution_frame, claude 1 | 77 | 71 | 6 | leakage_general_particular 4; leakage_prescriptive_descriptive 2 | high source | 4 % | 10 % | 0 % |
| attribution_frame, claude 2 | 82 | 72 | 10 | leakage_general_particular 9; leakage_prescriptive_descriptive 1 | high one | 4 % | 12 % | 0 % |
| stance_other_own, deepseek 1 | 96 | 72 | 24 | leakage_inferred_observed 4; leakage_general_particular 4; length_ratio 11; tense_change 1; source_says_we 2; second_pair_for_topic 2 | low we | 46 % | 94 % | 56 % |
| stance_other_own, deepseek 2 | 103 | 71 | 32 | tense_change 1; leakage_inferred_observed 7; length_ratio 17; leakage_general_particular 4; second_pair_for_topic 3 | low we | 48 % | 97 % | 55 % |
| stance_other_own, minimax 1 | 74 | 72 | 2 | leakage_general_particular 1; length_ratio 1 | low we | 60 % | 99 % | 69 % |
| stance_other_own, minimax 2 | 82 | 72 | 10 | leakage_general_particular 6; length_ratio 4 | low we | 53 % | 97 % | 68 % |
| stance_other_own, claude 1 | 76 | 71 | 5 | length_ratio 1; leakage_general_particular 2; corpus_overlap 1; leakage_inferred_observed 1 | low i | 34 % | 80 % | 76 % |
| stance_other_own, claude 2 | 76 | 72 | 4 | leakage_prescriptive_descriptive 1; leakage_general_particular 3 | low we | 32 % | 79 % | 35 % |
| inferred_observed, deepseek 1 | 114 | 72 | 42 | statement_changed 4; leakage_general_particular 13; person_change 3; leakage_attribution_frame 7; tense_change 9; leakage_hedged_asserted 3; length_ratio 1; second_pair_for_topic 2 | low each | 25 % | 50 % | 15 % |
| inferred_observed, deepseek 2 | 96 | 71 | 25 | tense_change 9; leakage_general_particular 7; leakage_stance_other_own 1; leakage_hedged_asserted 1; leakage_attribution_frame 1; length_ratio 3; statement_changed 1; same_poles 1; second_pair_for_topic 1 | high reconstructed | 20 % | 45 % | 11 % |
| inferred_observed, deepseek 3 | 116 | 71 | 45 | length_ratio 6; leakage_general_particular 18; statement_changed 6; leakage_attribution_frame 8; leakage_hedged_asserted 3; tense_change 4 | high deduced | 15 % | 38 % | 3 % |
| inferred_observed, minimax 1 | 76 | 72 | 4 | causal_explanation 1; leakage_general_particular 2; statement_changed 1 | high inferred | 76 % | 83 % | 74 % |
| inferred_observed, minimax 2 | 73 | 72 | 1 | causal_explanation 1 | high inferred | 79 % | 88 % | 76 % |
| inferred_observed, minimax 3 | 73 | 71 | 2 | leakage_hedged_asserted 1; length_ratio 1 | high inferred | 72 % | 83 % | 72 % |
| inferred_observed, claude 1 | 82 | 72 | 10 | leakage_general_particular 5; causal_explanation 2; leakage_attribution_frame 3 | low each | 18 % | 28 % | 0 % |
| inferred_observed, claude 2 | 85 | 70 | 15 | causal_explanation 2; leakage_general_particular 8; leakage_attribution_frame 3; corpus_overlap 1; leakage_prescriptive_descriptive 1 | low each | 13 % | 31 % | 0 % |
| inferred_observed, claude 3 | 83 | 72 | 11 | leakage_general_particular 7; leakage_attribution_frame 2; causal_explanation 1; leakage_prescriptive_descriptive 1 | low each | 19 % | 33 % | 0 % |
| general_particular, deepseek 1 | 85 | 70 | 15 | tense_change 13; leakage_stance_other_own 2 | low region | 9 % | 19 % | 0 % |
| general_particular, deepseek 2 | 77 | 71 | 6 | tense_change 3; same_poles 1; leakage_stance_other_own 1; length_ratio 1 | high lose | 6 % | 13 % | 0 % |
| general_particular, minimax 1 | 73 | 72 | 1 | person_change 1 | high generally | 40 % | 53 % | 39 % |
| general_particular, minimax 2 | 73 | 72 | 1 | leakage_attribution_frame 1 | high generally | 46 % | 56 % | 32 % |
| general_particular, claude 1 | 80 | 72 | 8 | length_ratio 6; leakage_attribution_frame 2 | high them | 6 % | 15 % | 3 % |
| general_particular, claude 2 | 75 | 72 | 3 | leakage_attribution_frame 1; person_change 1; length_ratio 1 | high whenever | 6 % | 14 % | 0 % |

### Templates of the r313 pairs by the same check

| Dimension, writer, generation | Commonest one-pole word | Pairs with it | Pairs with one of three |
| --- | ---: | ---: | ---: |
| attributed_own, deepseek 1 | high report | 13 % | 34 % |
| attributed_own, deepseek 2 | high review | 12 % | 35 % |
| attributed_own, minimax 1 | high reports | 18 % | 43 % |
| attributed_own, minimax 2 | high according | 17 % | 44 % |
| attributed_own, claude 1 | low we | 19 % | 46 % |
| attributed_own, claude 2 | low we | 23 % | 37 % |
| inferred_observed, deepseek 1 | low out | 22 % | 54 % |
| inferred_observed, deepseek 2 | high comparing | 15 % | 38 % |
| inferred_observed, minimax 1 | high inferred | 17 % | 40 % |
| inferred_observed, minimax 2 | high inferred | 17 % | 40 % |
| inferred_observed, claude 1 | low each | 17 % | 33 % |
| inferred_observed, claude 2 | low each | 12 % | 26 % |
| general_particular, deepseek 1 | low sample | 7 % | 17 % |
| general_particular, deepseek 2 | high rates | 8 % | 18 % |
| general_particular, minimax 1 | high across | 8 % | 24 % |
| general_particular, minimax 2 | high generally | 11 % | 26 % |
| general_particular, claude 1 | low his | 10 % | 21 % |
| general_particular, claude 2 | low her | 10 % | 25 % |

### Length of the poles, held-out pairs and markers on the pairs

| Dimension, pairs | Pairs | Words high | Words low | High is longer | Held-out direction right, mean | Shuffled | Markers right | Tie | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 | 423 | 24.9 | 21.3 | 79 % | 0.937 | 0.445 | 0.596 | 0.397 | 0.007 |
| attribution_frame, ep15 | 431 | 21.6 | 15.3 | 100 % | 1.000 | 0.396 | 0.432 | 0.568 | 0.000 |
| stance_other_own, ep15 | 430 | 20.9 | 19.4 | 79 % | 1.000 | 0.543 | 0.223 | 0.777 | 0.000 |
| inferred_observed, r313 | 422 | 25.0 | 23.4 | 59 % | 0.935 | 0.490 | 0.391 | 0.574 | 0.035 |
| inferred_observed, ep15 | 643 | 21.7 | 21.4 | 30 % | 0.980 | 0.463 | 0.196 | 0.799 | 0.005 |
| general_particular, r313 | 432 | 20.2 | 22.9 | 0 % | 0.995 | 0.509 | 0.421 | 0.579 | 0.000 |
| general_particular, ep15 | 429 | 17.5 | 19.2 | 4 % | 0.967 | 0.475 | 0.231 | 0.748 | 0.021 |
| prescriptive_descriptive, r313 | 421 | 22.5 | 21.1 | 79 % | 1.000 | 0.438 | 0.561 | 0.437 | 0.002 |
| prescriptive_descriptive, ep15 | 421 | 22.5 | 21.1 | 79 % | 1.000 | 0.438 | 0.544 | 0.454 | 0.002 |
| hedged_asserted, r313 | 419 | 20.8 | 19.6 | 67 % | 0.960 | 0.449 | 0.652 | 0.348 | 0.000 |
| hedged_asserted, ep15 | 419 | 20.8 | 19.6 | 67 % | 0.960 | 0.449 | 0.360 | 0.640 | 0.000 |

### Particular poles without a name or a number

| Pairs | deepseek | minimax | claude |
| --- | ---: | ---: | ---: |
| r313 | 90 % | 38 % | 28 % |
| ep15 | 94 % | 89 % | 74 % |

### Precision read of the marker families

| Family | Dimension, pole | Hits read | Right / wrong / unclear | Precision | Seed | Earlier reads of wider versions (seed) | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reporting_verbs | attribution_frame high | 30 | 24 / 4 / 2 | 0.80 | 1501 | none | kept |
| source_phrases | attribution_frame high | 30 | 22 / 8 / 0 | 0.73 | 1501 | none | kept |
| citations | attribution_frame high | 30 | 21 / 4 / 5 | 0.70 | 1501 | none | kept |
| quotations | attribution_frame high | 30 | 22 / 3 / 5 | 0.73 | 1501 | none | kept |
| others_stance | stance_other_own high | 30 | 22 / 7 / 1 | 0.73 | 1502 | 14 / 12 / 4 (1501) | kept |
| own_stance | stance_other_own low | 30 | 27 / 2 / 1 | 0.90 | 1502 | 19 / 11 / 0 (1501) | kept |
| inferential_connectives | inferred_observed high | 30 | 24 / 2 / 4 | 0.80 | 1502 | 14 / 8 / 8 (1501) | kept |
| epistemic_must | inferred_observed high | 21 | 16 / 3 / 2 | 0.76 | 1502 | 16 / 4 / 3 (1501) | kept |
| evidential_verbs | inferred_observed high | 30 | 25 / 3 / 2 | 0.83 | 1502 | 15 / 10 / 5 (1501) | kept |
| perception_record_verbs | inferred_observed low | 30 | 22 / 4 / 4 | 0.73 | 1503 | 17 / 11 / 2 (1501); 19 / 8 / 3 (1502) | kept |
| bare_plural_subject | general_particular high | 30 | 21 / 3 / 6 | 0.70 | 1502 | 16 / 12 / 2 (1501) | kept |
| indefinite_subject | general_particular high | 30 | 23 / 3 / 4 | 0.77 | 1502 | 20 / 8 / 2 (1501) | kept |
| habitual_adverbs | general_particular high | 30 | 25 / 4 / 1 | 0.83 | 1502 | 20 / 6 / 4 (1501) | kept |
| restrictive_when | general_particular high | 30 | 21 / 3 / 6 | 0.70 | 1502 | 18 / 5 / 7 (1501) | kept |
| past_events | general_particular low | 30 | 25 / 1 / 4 | 0.83 | 1501 | none | kept |
| single_occasions | general_particular low | 30 | 28 / 1 / 1 | 0.93 | 1501 | none | kept |
| dates_times | general_particular low | 30 | 25 / 3 / 2 | 0.83 | 1501 | none | kept |
| deontic_modals | prescriptive_descriptive high | 30 | 22 / 6 / 2 | 0.73 | 1501 | none | kept |
| directive_phrases | prescriptive_descriptive high | 30 | 23 / 6 / 1 | 0.77 | 1502 | 7 / 19 / 4 (1501) | kept |
| imperatives | prescriptive_descriptive high | 30 | 27 / 2 / 1 | 0.90 | 1502 | 10 / 18 / 2 (1501) | kept |
| descriptive_predicates | prescriptive_descriptive low | 30 | 24 / 4 / 2 | 0.80 | 1501 | none | kept |
| epistemic_adverbs | hedged_asserted high | 30 | 23 / 3 / 4 | 0.77 | 1502 | none | kept |
| appearance_verbs | hedged_asserted high | 30 | 27 / 1 / 2 | 0.90 | 1502 | none | kept |
| quantificational_adverbs | general_particular high | 30 | 18 / 7 / 5 | 0.60 | 1503 | 19 / 7 / 4 (1501); 20 / 8 / 2 (1502) | dropped |
| epistemic_modals | hedged_asserted high | 30 | 20 / 6 / 4 | 0.67 | 1503 | 15 / 10 / 5 (1502) | dropped |
| measurements | inferred_observed low | 30 | 6 / 20 / 4 | 0.20 | 1501 | none | dropped |
| kind_expressions | general_particular high | 30 | 8 / 16 / 6 | 0.27 | 1501 | none | dropped |
| hedges | hedged_asserted high | 30 | 12 / 14 / 4 | 0.40 | 1501 | none | dropped |

### Missed cases in 30 marker-free sentences per dimension

| Dimension | Missed high | Missed low |
| --- | ---: | ---: |
| attribution_frame | 0 | n/a |
| stance_other_own | 3 | 3 |
| inferred_observed | 2 | 1 |
| general_particular | 8 | 9 |
| prescriptive_descriptive | 1 | 26 |
| hedged_asserted | 2 | 20 |

### Correlation between the marker scores, lexicon version 2 (before)

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.068 | -0.182 | -0.034 | -0.017 |
| inferred_observed | -0.068 | 1.000 | 0.312 | 0.028 | 0.068 |
| general_particular | -0.182 | 0.312 | 1.000 | 0.053 | 0.081 |
| prescriptive_descriptive | -0.034 | 0.028 | 0.053 | 1.000 | 0.012 |
| hedged_asserted | -0.017 | 0.068 | 0.081 | 0.012 | 1.000 |

### Correlation between the marker scores, lexicon version 3 (after)

|  | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 1.000 | 0.014 | 0.014 | -0.100 | 0.022 | 0.005 |
| stance_other_own | 0.014 | 1.000 | -0.004 | -0.017 | -0.004 | 0.002 |
| inferred_observed | 0.014 | -0.004 | 1.000 | 0.002 | -0.000 | 0.010 |
| general_particular | -0.100 | -0.017 | 0.002 | 1.000 | 0.066 | 0.009 |
| prescriptive_descriptive | 0.022 | -0.004 | -0.000 | 0.066 | 1.000 | 0.012 |
| hedged_asserted | 0.005 | 0.002 | 0.010 | 0.009 | 0.012 | 1.000 |

### Marked sentences

| Dimension, set | High | Low | Marker-free | Coverage |
| --- | ---: | ---: | ---: | ---: |
| attributed_own, r313 as published | 3,735 | 4,159 | 29,220 | 22 % |
| attribution_frame, r313 pairs, new markers | 3,695 | 0 | 33,581 | 10 % |
| attribution_frame, ep15 pairs, new markers | 3,695 | 0 | 33,581 | 10 % |
| stance_other_own, r313 pairs, new markers | 163 | 293 | 36,944 | 1.2 % |
| stance_other_own, ep15 pairs, new markers | 163 | 293 | 36,944 | 1.2 % |
| inferred_observed, r313 as published | 1,916 | 4,657 | 30,637 | 18 % |
| inferred_observed, r313 pairs, new markers | 590 | 213 | 36,594 | 2.2 % |
| inferred_observed, ep15 pairs, new markers | 590 | 213 | 36,594 | 2.2 % |
| general_particular, r313 as published | 1,085 | 22,752 | 13,215 | 65 % |
| general_particular, r313 pairs, new markers | 1,306 | 11,755 | 24,332 | 35 % |
| general_particular, ep15 pairs, new markers | 1,306 | 11,755 | 24,332 | 35 % |
| prescriptive_descriptive, r313 as published | 2,956 | 2,174 | 32,120 | 14 % |
| prescriptive_descriptive, r313 pairs, new markers | 2,457 | 2,100 | 32,722 | 13 % |
| prescriptive_descriptive, ep15 pairs, new markers | 2,457 | 2,100 | 32,722 | 13 % |
| hedged_asserted, r313 as published | 4,259 | 515 | 32,541 | 13 % |
| hedged_asserted, r313 pairs, new markers | 1,273 | 0 | 36,128 | 3.4 % |
| hedged_asserted, ep15 pairs, new markers | 1,273 | 0 | 36,128 | 3.4 % |

### Shape

| Dimension | r313 published rule | r313, rule of this run | r313 pairs, new markers | ep15 |
| --- | ---: | ---: | ---: | ---: |
| attributed_own | not_distinct | not_distinct | n/a | n/a |
| attribution_frame | n/a | n/a | not_distinct | not_distinct |
| stance_other_own | n/a | n/a | not_distinct | not_distinct |
| inferred_observed | not_distinct | not_distinct | not_distinct | not_distinct |
| general_particular | two_sided | not_distinct | two_sided | two_sided |
| prescriptive_descriptive | one_sided_high | one_sided_high | one_sided_high | one_sided_high |
| hedged_asserted | one_sided_high | one_sided_high | one_sided_high | one_sided_high |

| Dimension, set | Conditions that fail | Figures |
| --- | ---: | ---: |
| attributed_own, r313 as published | column, writers | high pole measured; low pole not measured; column margin 0.024, lower bound -0.055 (fails); row margin 0.189, lower bound 0.114 (holds); largest score correlation 0.293 with hedged_asserted, upper bound 0.319 (holds); largest pair leakage 0.185 from inferred_observed (holds); lowest between-writer correlation 0.397 (fails); between single generations lowest 0.166, median 0.639 (holds) |
| attribution_frame, r313 pairs, new markers | writers | high pole measured; low pole not measured; column margin 0.163, lower bound 0.124 (holds); row margin 0.184, lower bound 0.146 (holds); largest score correlation 0.293 with hedged_asserted, upper bound 0.319 (holds); largest pair leakage 0.185 from inferred_observed (holds); lowest between-writer correlation 0.397 (fails); between single generations lowest 0.166, median 0.639 (holds) |
| attribution_frame, ep15 pairs, new markers | score | high pole measured; low pole not measured; column margin 0.193, lower bound 0.142 (holds); row margin 0.107, lower bound 0.086 (holds); largest score correlation 0.671 with stance_other_own, upper bound 0.708 (fails); largest pair leakage 0.482 from stance_other_own (holds); lowest between-writer correlation 0.803 (holds); between single generations lowest 0.768, median 0.848 (holds) |
| stance_other_own, r313 pairs, new markers | column, row, writers | high pole measured; low pole not measured; column margin -0.093, lower bound -0.144 (fails); row margin -0.002, lower bound -0.040 (fails); largest score correlation 0.293 with hedged_asserted, upper bound 0.319 (holds); largest pair leakage 0.185 from inferred_observed (holds); lowest between-writer correlation 0.397 (fails); between single generations lowest 0.166, median 0.639 (holds) |
| stance_other_own, ep15 pairs, new markers | column, score | high pole measured; low pole measured; column margin -0.066, lower bound -0.111 (fails); row margin 0.062, lower bound 0.044 (holds); largest score correlation 0.671 with attribution_frame, upper bound 0.708 (fails); largest pair leakage 0.406 from attribution_frame (holds); lowest between-writer correlation 0.822 (holds); between single generations lowest 0.770, median 0.832 (holds) |
| inferred_observed, r313 as published | column, generations | high pole measured; low pole measured; column margin -0.003, lower bound -0.049 (fails); row margin 0.073, lower bound 0.054 (holds); largest score correlation 0.377 with general_particular, upper bound 0.412 (holds); largest pair leakage 0.217 from attributed_own (holds); lowest between-writer correlation 0.622 (holds); between single generations lowest -0.091, median 0.592 (fails) |
| inferred_observed, r313 pairs, new markers | column, row, generations | high pole measured; low pole measured; column margin -0.073, lower bound -0.114 (fails); row margin 0.018, lower bound -0.005 (fails); largest score correlation 0.377 with general_particular, upper bound 0.412 (holds); largest pair leakage 0.217 from attribution_frame (holds); lowest between-writer correlation 0.622 (holds); between single generations lowest -0.091, median 0.592 (fails) |
| inferred_observed, ep15 pairs, new markers | column, row | high pole measured; low pole measured; column margin -0.049, lower bound -0.084 (fails); row margin 0.023, lower bound -0.002 (fails); largest score correlation -0.287 with stance_other_own, upper bound 0.349 (holds); largest pair leakage 0.195 from stance_other_own (holds); lowest between-writer correlation 0.610 (holds); between single generations lowest 0.525, median 0.722 (holds) |
| general_particular, r313 as published | row | high pole measured; low pole measured; column margin 0.154, lower bound 0.124 (holds); row margin 0.034, lower bound -0.023 (fails); largest score correlation 0.377 with inferred_observed, upper bound 0.412 (holds); largest pair leakage 0.120 from inferred_observed (holds); lowest between-writer correlation 0.630 (holds); between single generations lowest 0.591, median 0.719 (holds) |
| general_particular, r313 pairs, new markers | none | high pole measured; low pole measured; column margin 0.201, lower bound 0.159 (holds); row margin 0.130, lower bound 0.076 (holds); largest score correlation 0.377 with inferred_observed, upper bound 0.412 (holds); largest pair leakage 0.120 from inferred_observed (holds); lowest between-writer correlation 0.630 (holds); between single generations lowest 0.591, median 0.719 (holds) |
| general_particular, ep15 pairs, new markers | none | high pole measured; low pole measured; column margin 0.153, lower bound 0.115 (holds); row margin 0.113, lower bound 0.053 (holds); largest score correlation 0.254 with stance_other_own, upper bound 0.298 (holds); largest pair leakage 0.085 from inferred_observed (holds); lowest between-writer correlation 0.736 (holds); between single generations lowest 0.679, median 0.801 (holds) |
| prescriptive_descriptive, r313 as published | none | high pole measured; low pole not measured; column margin 0.189, lower bound 0.140 (holds); row margin 0.217, lower bound 0.180 (holds); largest score correlation 0.319 with hedged_asserted, upper bound 0.347 (holds); largest pair leakage 0.108 from hedged_asserted (holds); lowest between-writer correlation 0.902 (holds); between single generations lowest 0.884, median 0.898 (holds) |
| prescriptive_descriptive, r313 pairs, new markers | none | high pole measured; low pole not measured; column margin 0.170, lower bound 0.129 (holds); row margin 0.193, lower bound 0.157 (holds); largest score correlation 0.319 with hedged_asserted, upper bound 0.347 (holds); largest pair leakage 0.108 from hedged_asserted (holds); lowest between-writer correlation 0.902 (holds); between single generations lowest 0.884, median 0.898 (holds) |
| prescriptive_descriptive, ep15 pairs, new markers | none | high pole measured; low pole not measured; column margin 0.170, lower bound 0.129 (holds); row margin 0.197, lower bound 0.171 (holds); largest score correlation 0.319 with hedged_asserted, upper bound 0.347 (holds); largest pair leakage 0.117 from stance_other_own (holds); lowest between-writer correlation 0.902 (holds); between single generations lowest 0.884, median 0.898 (holds) |
| hedged_asserted, r313 as published | none | high pole measured; low pole not measured; column margin 0.273, lower bound 0.231 (holds); row margin 0.166, lower bound 0.144 (holds); largest score correlation 0.319 with prescriptive_descriptive, upper bound 0.347 (holds); largest pair leakage 0.236 from prescriptive_descriptive (holds); lowest between-writer correlation 0.668 (holds); between single generations lowest 0.497, median 0.705 (holds) |
| hedged_asserted, r313 pairs, new markers | none | high pole measured; low pole not measured; column margin 0.112, lower bound 0.082 (holds); row margin 0.050, lower bound 0.032 (holds); largest score correlation 0.319 with prescriptive_descriptive, upper bound 0.347 (holds); largest pair leakage 0.236 from prescriptive_descriptive (holds); lowest between-writer correlation 0.668 (holds); between single generations lowest 0.497, median 0.705 (holds) |
| hedged_asserted, ep15 pairs, new markers | none | high pole measured; low pole not measured; column margin 0.112, lower bound 0.082 (holds); row margin 0.025, lower bound 0.011 (holds); largest score correlation 0.335 with attribution_frame, upper bound 0.359 (holds); largest pair leakage 0.250 from attribution_frame (holds); lowest between-writer correlation 0.668 (holds); between single generations lowest 0.497, median 0.705 (holds) |

### Poles: AUC over all sentences and inside documents

| Dimension, set | Comparison | First group | Second group | AUC | 95 % interval | Inside documents | 95 % interval | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 as published | high_vs_free | 3,735 | 29,220 | 0.763 | 0.735 to 0.786 | 0.745 | 0.723 to 0.764 | 0.692 | 0.683 | 15 |
| attributed_own, r313 as published | free_vs_low | 29,220 | 4,159 | 0.601 | 0.563 to 0.633 | 0.490 | 0.466 to 0.502 | 0.474 | 0.376 | 38 |
| attribution_frame, r313 pairs, new markers | high_vs_free | 3,695 | 33,581 | 0.777 | 0.750 to 0.804 | 0.751 | 0.727 to 0.772 | 0.731 | 0.696 | 16 |
| attribution_frame, ep15 pairs, new markers | high_vs_free | 3,695 | 33,581 | 0.760 | 0.734 to 0.787 | 0.733 | 0.707 to 0.757 | 0.725 | 0.681 | 16 |
| stance_other_own, r313 pairs, new markers | high_vs_free | 163 | 36,944 | 0.698 | 0.663 to 0.739 | 0.736 | 0.703 to 0.766 | 0.717 | n/a | 0 |
| stance_other_own, r313 pairs, new markers | free_vs_low | 36,944 | 293 | 0.519 | 0.458 to 0.567 | 0.490 | 0.308 to 0.542 | 0.359 | 0.376 | 2 |
| stance_other_own, ep15 pairs, new markers | high_vs_free | 163 | 36,944 | 0.620 | 0.578 to 0.666 | 0.613 | 0.550 to 0.672 | 0.631 | n/a | 0 |
| stance_other_own, ep15 pairs, new markers | free_vs_low | 36,944 | 293 | 0.828 | 0.786 to 0.861 | 0.763 | 0.650 to 0.794 | 0.694 | 0.636 | 2 |
| inferred_observed, r313 as published | high_vs_free | 1,916 | 30,637 | 0.622 | 0.605 to 0.640 | 0.634 | 0.606 to 0.671 | 0.575 | 0.483 | 14 |
| inferred_observed, r313 as published | free_vs_low | 30,637 | 4,657 | 0.660 | 0.641 to 0.683 | 0.624 | 0.596 to 0.646 | 0.607 | 0.511 | 16 |
| inferred_observed, r313 pairs, new markers | high_vs_free | 590 | 36,594 | 0.617 | 0.581 to 0.654 | 0.644 | 0.592 to 0.720 | 0.585 | 0.537 | 7 |
| inferred_observed, r313 pairs, new markers | free_vs_low | 36,594 | 213 | 0.760 | 0.725 to 0.795 | 0.723 | 0.670 to 0.766 | 0.725 | 0.653 | 3 |
| inferred_observed, ep15 pairs, new markers | high_vs_free | 590 | 36,594 | 0.666 | 0.629 to 0.694 | 0.717 | 0.668 to 0.761 | 0.646 | 0.598 | 7 |
| inferred_observed, ep15 pairs, new markers | free_vs_low | 36,594 | 213 | 0.716 | 0.679 to 0.756 | 0.676 | 0.615 to 0.714 | 0.664 | 0.657 | 3 |
| general_particular, r313 as published | high_vs_free | 1,085 | 13,215 | 0.706 | 0.686 to 0.725 | 0.704 | 0.682 to 0.724 | 0.657 | 0.628 | 9 |
| general_particular, r313 as published | free_vs_low | 13,215 | 22,752 | 0.655 | 0.629 to 0.670 | 0.647 | 0.616 to 0.678 | 0.531 | 0.422 | 50 |
| general_particular, r313 pairs, new markers | high_vs_free | 1,306 | 24,332 | 0.758 | 0.727 to 0.779 | 0.772 | 0.729 to 0.794 | 0.659 | 0.645 | 12 |
| general_particular, r313 pairs, new markers | free_vs_low | 24,332 | 11,755 | 0.647 | 0.620 to 0.669 | 0.620 | 0.583 to 0.667 | 0.488 | 0.450 | 27 |
| general_particular, ep15 pairs, new markers | high_vs_free | 1,306 | 24,332 | 0.767 | 0.743 to 0.785 | 0.780 | 0.743 to 0.801 | 0.688 | 0.640 | 12 |
| general_particular, ep15 pairs, new markers | free_vs_low | 24,332 | 11,755 | 0.609 | 0.585 to 0.633 | 0.594 | 0.562 to 0.643 | 0.477 | 0.435 | 27 |
| prescriptive_descriptive, r313 as published | high_vs_free | 2,956 | 32,120 | 0.902 | 0.885 to 0.914 | 0.921 | 0.905 to 0.929 | 0.823 | 0.764 | 21 |
| prescriptive_descriptive, r313 as published | free_vs_low | 32,120 | 2,174 | 0.501 | 0.488 to 0.519 | 0.498 | 0.482 to 0.516 | 0.466 | 0.410 | 16 |
| prescriptive_descriptive, r313 pairs, new markers | high_vs_free | 2,457 | 32,722 | 0.915 | 0.900 to 0.926 | 0.932 | 0.918 to 0.942 | 0.851 | 0.761 | 18 |
| prescriptive_descriptive, r313 pairs, new markers | free_vs_low | 32,722 | 2,100 | 0.507 | 0.493 to 0.524 | 0.504 | 0.486 to 0.524 | 0.470 | 0.396 | 16 |
| prescriptive_descriptive, ep15 pairs, new markers | high_vs_free | 2,457 | 32,722 | 0.915 | 0.900 to 0.926 | 0.932 | 0.918 to 0.942 | 0.851 | 0.761 | 18 |
| prescriptive_descriptive, ep15 pairs, new markers | free_vs_low | 32,722 | 2,100 | 0.507 | 0.493 to 0.524 | 0.504 | 0.486 to 0.524 | 0.470 | 0.396 | 16 |
| hedged_asserted, r313 as published | high_vs_free | 4,259 | 32,541 | 0.812 | 0.799 to 0.824 | 0.822 | 0.809 to 0.836 | 0.803 | 0.688 | 41 |
| hedged_asserted, r313 as published | free_vs_low | 32,541 | 515 | 0.506 | 0.470 to 0.552 | 0.465 | 0.436 to 0.525 | 0.444 | 0.397 | 5 |
| hedged_asserted, r313 pairs, new markers | high_vs_free | 1,273 | 36,128 | 0.762 | 0.740 to 0.786 | 0.773 | 0.744 to 0.822 | 0.716 | 0.728 | 10 |
| hedged_asserted, ep15 pairs, new markers | high_vs_free | 1,273 | 36,128 | 0.762 | 0.740 to 0.786 | 0.773 | 0.744 to 0.822 | 0.716 | 0.728 | 10 |

### Both margins

| Dimension, set | Own agreement | Column: largest other marker | Margin | 95 % interval | Row: largest other direction | Margin | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 as published | 0.282 | -0.258 general_particular | 0.024 | -0.055 to 0.097 | -0.093 inferred_observed | 0.189 | 0.114 to 0.243 |
| attribution_frame, r313 pairs, new markers | 0.287 | -0.125 general_particular | 0.163 | 0.124 to 0.203 | 0.103 prescriptive_descriptive | 0.184 | 0.146 to 0.224 |
| attribution_frame, ep15 pairs, new markers | 0.270 | 0.076 prescriptive_descriptive | 0.193 | 0.142 to 0.225 | 0.162 stance_other_own | 0.107 | 0.086 to 0.124 |
| stance_other_own, r313 pairs, new markers | 0.032 | -0.125 general_particular | -0.093 | -0.144 to -0.046 | -0.034 prescriptive_descriptive | -0.002 | -0.040 to 0.026 |
| stance_other_own, ep15 pairs, new markers | 0.097 | 0.162 attribution_frame | -0.066 | -0.111 to -0.015 | -0.035 inferred_observed | 0.062 | 0.044 to 0.074 |
| inferred_observed, r313 as published | 0.210 | 0.214 general_particular | -0.003 | -0.049 to 0.033 | 0.137 general_particular | 0.073 | 0.054 to 0.096 |
| inferred_observed, r313 pairs, new markers | 0.078 | 0.152 general_particular | -0.073 | -0.114 to -0.036 | 0.061 attribution_frame | 0.018 | -0.005 to 0.031 |
| inferred_observed, ep15 pairs, new markers | 0.091 | 0.140 hedged_asserted | -0.049 | -0.084 to -0.031 | 0.068 attribution_frame | 0.023 | -0.002 to 0.044 |
| general_particular, r313 as published | 0.292 | 0.137 inferred_observed | 0.154 | 0.124 to 0.176 | -0.258 attributed_own | 0.034 | -0.023 to 0.089 |
| general_particular, r313 pairs, new markers | 0.281 | 0.080 prescriptive_descriptive | 0.201 | 0.160 to 0.236 | 0.152 inferred_observed | 0.130 | 0.076 to 0.166 |
| general_particular, ep15 pairs, new markers | 0.226 | 0.073 prescriptive_descriptive | 0.153 | 0.115 to 0.191 | 0.113 inferred_observed | 0.113 | 0.053 to 0.155 |
| prescriptive_descriptive, r313 as published | 0.295 | 0.106 hedged_asserted | 0.189 | 0.140 to 0.233 | 0.078 inferred_observed | 0.217 | 0.180 to 0.243 |
| prescriptive_descriptive, r313 pairs, new markers | 0.273 | 0.103 attribution_frame | 0.170 | 0.129 to 0.214 | 0.080 general_particular | 0.193 | 0.157 to 0.220 |
| prescriptive_descriptive, ep15 pairs, new markers | 0.273 | 0.103 attribution_frame | 0.170 | 0.129 to 0.214 | 0.076 attribution_frame | 0.197 | 0.171 to 0.219 |
| hedged_asserted, r313 as published | 0.328 | -0.055 general_particular | 0.273 | 0.231 to 0.308 | 0.162 inferred_observed | 0.166 | 0.144 to 0.198 |
| hedged_asserted, r313 pairs, new markers | 0.165 | 0.053 attribution_frame | 0.112 | 0.082 to 0.137 | 0.115 inferred_observed | 0.050 | 0.033 to 0.068 |
| hedged_asserted, ep15 pairs, new markers | 0.165 | 0.053 attribution_frame | 0.112 | 0.082 to 0.137 | 0.140 inferred_observed | 0.025 | 0.011 to 0.045 |

### Score correlation and pair leakage

| Dimension, set | Largest score correlation | With | 95 % interval of its size | Largest pair leakage | From |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 as published | 0.293 | hedged_asserted | 0.273 to 0.319 | 0.185 | inferred_observed |
| attribution_frame, r313 pairs, new markers | 0.293 | hedged_asserted | 0.273 to 0.319 | 0.185 | inferred_observed |
| attribution_frame, ep15 pairs, new markers | 0.671 | stance_other_own | 0.608 to 0.708 | 0.482 | stance_other_own |
| stance_other_own, r313 pairs, new markers | 0.293 | hedged_asserted | 0.273 to 0.319 | 0.185 | inferred_observed |
| stance_other_own, ep15 pairs, new markers | 0.671 | attribution_frame | 0.608 to 0.708 | 0.406 | attribution_frame |
| inferred_observed, r313 as published | 0.377 | general_particular | 0.344 to 0.412 | 0.217 | attributed_own |
| inferred_observed, r313 pairs, new markers | 0.377 | general_particular | 0.344 to 0.412 | 0.217 | attribution_frame |
| inferred_observed, ep15 pairs, new markers | -0.287 | stance_other_own | 0.242 to 0.349 | 0.195 | stance_other_own |
| general_particular, r313 as published | 0.377 | inferred_observed | 0.344 to 0.412 | 0.120 | inferred_observed |
| general_particular, r313 pairs, new markers | 0.377 | inferred_observed | 0.344 to 0.412 | 0.120 | inferred_observed |
| general_particular, ep15 pairs, new markers | 0.254 | stance_other_own | 0.236 to 0.298 | 0.085 | inferred_observed |
| prescriptive_descriptive, r313 as published | 0.319 | hedged_asserted | 0.287 to 0.347 | 0.108 | hedged_asserted |
| prescriptive_descriptive, r313 pairs, new markers | 0.319 | hedged_asserted | 0.287 to 0.347 | 0.108 | hedged_asserted |
| prescriptive_descriptive, ep15 pairs, new markers | 0.319 | hedged_asserted | 0.286 to 0.347 | 0.117 | stance_other_own |
| hedged_asserted, r313 as published | 0.319 | prescriptive_descriptive | 0.290 to 0.347 | 0.236 | prescriptive_descriptive |
| hedged_asserted, r313 pairs, new markers | 0.319 | prescriptive_descriptive | 0.290 to 0.347 | 0.236 | prescriptive_descriptive |
| hedged_asserted, ep15 pairs, new markers | 0.335 | attribution_frame | 0.317 to 0.359 | 0.250 | attribution_frame |

### Markers (row) by direction (column), r313 as published

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 0.282 | -0.093 | -0.023 | 0.027 | 0.017 |
| inferred_observed | -0.074 | 0.210 | 0.137 | 0.070 | 0.007 |
| general_particular | -0.258 | 0.214 | 0.292 | -0.052 | -0.055 |
| prescriptive_descriptive | 0.070 | 0.078 | 0.068 | 0.295 | 0.052 |
| hedged_asserted | 0.003 | 0.162 | 0.116 | 0.106 | 0.328 |

### Markers (row) by direction (column), r313 pairs, new markers

|  | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 0.287 | 0.287 | -0.024 | 0.024 | 0.103 | 0.053 |
| stance_other_own | 0.032 | 0.032 | -0.032 | -0.001 | -0.034 | -0.016 |
| inferred_observed | 0.061 | 0.061 | 0.078 | 0.011 | 0.056 | 0.040 |
| general_particular | -0.125 | -0.125 | 0.152 | 0.281 | -0.019 | -0.015 |
| prescriptive_descriptive | 0.056 | 0.056 | 0.079 | 0.080 | 0.273 | 0.042 |
| hedged_asserted | -0.003 | -0.003 | 0.115 | 0.038 | 0.032 | 0.165 |

### Markers (row) by direction (column), ep15 pairs, new markers

|  | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 0.270 | 0.162 | -0.065 | 0.034 | 0.103 | 0.053 |
| stance_other_own | 0.004 | 0.097 | -0.035 | 0.008 | -0.034 | -0.016 |
| inferred_observed | 0.068 | 0.048 | 0.091 | 0.018 | 0.056 | 0.040 |
| general_particular | -0.051 | -0.090 | 0.113 | 0.226 | -0.019 | -0.015 |
| prescriptive_descriptive | 0.076 | 0.000 | 0.028 | 0.073 | 0.273 | 0.042 |
| hedged_asserted | 0.008 | -0.021 | 0.140 | 0.042 | 0.032 | 0.165 |

### Correlation between the direction scores, r313 as published

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1.000 | -0.262 | 0.146 | 0.216 | 0.293 |
| inferred_observed | -0.262 | 1.000 | 0.377 | 0.283 | 0.184 |
| general_particular | 0.146 | 0.377 | 1.000 | 0.097 | 0.199 |
| prescriptive_descriptive | 0.216 | 0.283 | 0.097 | 1.000 | 0.319 |
| hedged_asserted | 0.293 | 0.184 | 0.199 | 0.319 | 1.000 |

### Correlation between the direction scores, r313 pairs, new markers

|  | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 1.000 | 1.000 | -0.262 | 0.146 | 0.216 | 0.293 |
| stance_other_own | 1.000 | 1.000 | -0.262 | 0.146 | 0.216 | 0.293 |
| inferred_observed | -0.262 | -0.262 | 1.000 | 0.377 | 0.283 | 0.184 |
| general_particular | 0.146 | 0.146 | 0.377 | 1.000 | 0.097 | 0.199 |
| prescriptive_descriptive | 0.216 | 0.216 | 0.283 | 0.097 | 1.000 | 0.319 |
| hedged_asserted | 0.293 | 0.293 | 0.184 | 0.199 | 0.319 | 1.000 |

### Correlation between the direction scores, ep15 pairs, new markers

|  | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 1.000 | 0.671 | -0.223 | 0.209 | 0.253 | 0.335 |
| stance_other_own | 0.671 | 1.000 | -0.287 | 0.254 | 0.027 | 0.215 |
| inferred_observed | -0.223 | -0.287 | 1.000 | 0.235 | 0.176 | 0.200 |
| general_particular | 0.209 | 0.254 | 0.235 | 1.000 | 0.123 | 0.229 |
| prescriptive_descriptive | 0.253 | 0.027 | 0.176 | 0.123 | 1.000 | 0.319 |
| hedged_asserted | 0.335 | 0.215 | 0.200 | 0.229 | 0.319 | 1.000 |

### Pair leakage ratio (row: direction; column: pairs of), r313 as published

|  | attributed_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: |
| attributed_own | 1 | 0.185 | 0.023 | 0.061 | 0.145 |
| inferred_observed | 0.217 | 1 | 0.194 | 0.207 | 0.111 |
| general_particular | 0.017 | 0.120 | 1 | 0.034 | 0.038 |
| prescriptive_descriptive | 0.035 | 0.102 | 0.027 | 1 | 0.108 |
| hedged_asserted | 0.184 | 0.119 | 0.067 | 0.236 | 1 |

### Pair leakage ratio (row: direction; column: pairs of), ep15 pairs, new markers

|  | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 1 | 0.482 | 0.076 | 0.034 | 0.093 | 0.113 |
| stance_other_own | 0.406 | 1 | 0.075 | 0.026 | 0.098 | 0.043 |
| inferred_observed | 0.166 | 0.195 | 1 | 0.090 | 0.155 | 0.166 |
| general_particular | 0.070 | 0.064 | 0.085 | 1 | 0.068 | 0.070 |
| prescriptive_descriptive | 0.094 | 0.117 | 0.072 | 0.034 | 1 | 0.108 |
| hedged_asserted | 0.250 | 0.111 | 0.168 | 0.074 | 0.236 | 1 |

### Stability of the direction score (Spearman over the sentences)

| Dimension, pairs | Writers, lowest | Writers, median | Single generations, lowest | Median | Same writer, lowest | Two writers, lowest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 | 0.397 | 0.483 | 0.166 | 0.639 | 0.681 | 0.166 |
| attribution_frame, ep15 | 0.803 | 0.838 | 0.768 | 0.848 | 0.969 | 0.768 |
| stance_other_own, ep15 | 0.822 | 0.842 | 0.770 | 0.832 | 0.875 | 0.770 |
| inferred_observed, r313 | 0.622 | 0.662 | -0.090 | 0.593 | -0.090 | -0.087 |
| inferred_observed, ep15 | 0.610 | 0.708 | 0.525 | 0.722 | 0.899 | 0.525 |
| general_particular, r313 | 0.630 | 0.691 | 0.591 | 0.719 | 0.844 | 0.591 |
| general_particular, ep15 | 0.736 | 0.776 | 0.679 | 0.801 | 0.931 | 0.679 |
| prescriptive_descriptive, r313 | 0.901 | 0.920 | 0.884 | 0.898 | 0.965 | 0.884 |
| prescriptive_descriptive, ep15 | 0.901 | 0.920 | 0.884 | 0.898 | 0.965 | 0.884 |
| hedged_asserted, r313 | 0.668 | 0.684 | 0.497 | 0.705 | 0.638 | 0.497 |
| hedged_asserted, ep15 | 0.668 | 0.684 | 0.497 | 0.705 | 0.638 | 0.497 |

### Agreement, null, and direction from marker-free pairs

| Dimension, set | Agreement | 95 % interval | Shuffled, mean size | Random, mean size | Marked only | Marker-free pairs | Agreement of their direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 as published | 0.282 | 0.218 to 0.333 | 0.069 | 0.054 | 0.577 | 106 | 0.219 |
| attribution_frame, r313 pairs, new markers | 0.287 | 0.233 to 0.330 | 0.057 | 0.040 | 0.173 | 264 | 0.275 |
| attribution_frame, ep15 pairs, new markers | 0.270 | 0.220 to 0.308 | 0.064 | 0.040 | 0.185 | 243 | 0.255 |
| stance_other_own, r313 pairs, new markers | 0.032 | 0.013 to 0.044 | 0.021 | 0.015 | 0.377 | 410 | 0.030 |
| stance_other_own, ep15 pairs, new markers | 0.097 | 0.068 to 0.120 | 0.025 | 0.015 | 0.657 | 333 | 0.099 |
| inferred_observed, r313 as published | 0.210 | 0.189 to 0.230 | 0.056 | 0.055 | 0.381 | 223 | 0.197 |
| inferred_observed, r313 pairs, new markers | 0.078 | 0.059 to 0.097 | 0.020 | 0.015 | 0.523 | 401 | 0.079 |
| inferred_observed, ep15 pairs, new markers | 0.091 | 0.072 to 0.107 | 0.021 | 0.015 | 0.527 | 501 | 0.086 |
| general_particular, r313 as published | 0.292 | 0.251 to 0.319 | 0.113 | 0.088 | 0.171 | 216 | 0.160 |
| general_particular, r313 pairs, new markers | 0.281 | 0.236 to 0.317 | 0.092 | 0.085 | 0.225 | 347 | 0.282 |
| general_particular, ep15 pairs, new markers | 0.226 | 0.186 to 0.263 | 0.112 | 0.085 | 0.200 | 273 | 0.216 |
| prescriptive_descriptive, r313 as published | 0.295 | 0.265 to 0.324 | 0.097 | 0.034 | 0.676 | 180 | 0.297 |
| prescriptive_descriptive, r313 pairs, new markers | 0.273 | 0.245 to 0.298 | 0.093 | 0.033 | 0.711 | 187 | 0.274 |
| prescriptive_descriptive, ep15 pairs, new markers | 0.273 | 0.245 to 0.298 | 0.093 | 0.033 | 0.711 | 187 | 0.274 |
| hedged_asserted, r313 as published | 0.328 | 0.307 to 0.356 | 0.086 | 0.036 | 0.348 | 145 | 0.292 |
| hedged_asserted, r313 pairs, new markers | 0.165 | 0.149 to 0.183 | 0.044 | 0.024 | 0.106 | 267 | 0.143 |
| hedged_asserted, ep15 pairs, new markers | 0.165 | 0.149 to 0.183 | 0.044 | 0.024 | 0.106 | 267 | 0.143 |

### Marker deletion: share of the gap to the marker-free mean that closes

| Dimension and pole, set | Sentences | Gap before | Closed by deletion | Closed by random words |
| --- | ---: | ---: | ---: | ---: |
| attribution_frame high, r313 pairs, new markers | 200 | 0.0695 | 28 % | 3 % |
| attribution_frame high, ep15 pairs, new markers | 200 | 0.0713 | 29 % | 3 % |
| stance_other_own high, r313 pairs, new markers | 161 | 0.0537 | 20 % | 2 % |
| stance_other_own high, ep15 pairs, new markers | 161 | 0.0281 | 6 % | 9 % |
| stance_other_own low, r313 pairs, new markers | 200 | 0.0011 | no gap | no gap |
| stance_other_own low, ep15 pairs, new markers | 200 | -0.0860 | 47 % | -5 % |
| inferred_observed high, r313 pairs, new markers | 200 | 0.0318 | 21 % | -3 % |
| inferred_observed high, ep15 pairs, new markers | 200 | 0.0387 | 46 % | -9 % |
| inferred_observed low, r313 pairs, new markers | 200 | -0.0784 | 49 % | -5 % |
| inferred_observed low, ep15 pairs, new markers | 200 | -0.0565 | 63 % | -5 % |
| general_particular high, r313 pairs, new markers | 200 | 0.0682 | 37 % | 8 % |
| general_particular high, ep15 pairs, new markers | 200 | 0.0693 | 49 % | 8 % |
| general_particular low, r313 pairs, new markers | 200 | -0.0315 | 4 % | -11 % |
| general_particular low, ep15 pairs, new markers | 200 | -0.0223 | -2 % | -22 % |
| prescriptive_descriptive high, r313 pairs, new markers | 200 | 0.1293 | 62 % | -2 % |
| prescriptive_descriptive high, ep15 pairs, new markers | 200 | 0.1293 | 62 % | -2 % |
| prescriptive_descriptive low, r313 pairs, new markers | 200 | 0.0005 | no gap | no gap |
| prescriptive_descriptive low, ep15 pairs, new markers | 200 | 0.0005 | no gap | no gap |
| hedged_asserted high, r313 pairs, new markers | 200 | 0.0676 | 64 % | -1 % |
| hedged_asserted high, ep15 pairs, new markers | 200 | 0.0676 | 64 % | -1 % |

### What changes the ep15 shape

| Left out | attribution_frame | stance_other_own | inferred_observed | general_particular | prescriptive_descriptive | hedged_asserted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| whole rule, all pairs | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without the column margin | not_distinct (score) | not_distinct (score) | not_distinct (row) | two_sided | one_sided_high | one_sided_high |
| without the row margin | not_distinct (score) | not_distinct (column, score) | not_distinct (column) | two_sided | one_sided_high | one_sided_high |
| without writer deepseek | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | not_distinct (row) |
| without writer minimax | not_distinct (score, leakage) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without writer claude | not_distinct (score) | not_distinct (column, score) | not_distinct (column) | not_distinct (row) | one_sided_high | one_sided_high |
| without generation 1 | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without generation 2 | not_distinct (score, leakage) | not_distinct (column, score) | not_distinct (column) | two_sided | one_sided_high | not_distinct (writers) |
| without generation 3 | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |

### Length, components and concentration

| Dimension, set | Explained by 20 components | Agreement left | Correlation with length | Top tenth in three documents | Bottom tenth | Top tenth marker-free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| attributed_own, r313 as published | 0.762 | 0.214 | 0.397 | 55 % | 24 % | 64 % |
| attribution_frame, r313 pairs, new markers | 0.762 | 0.176 | 0.397 | 55 % | 24 % | 69 % |
| attribution_frame, ep15 pairs, new markers | 0.862 | 0.186 | 0.453 | 51 % | 29 % | 72 % |
| stance_other_own, r313 pairs, new markers | 0.762 | 0.031 | 0.397 | 55 % | 24 % | 98 % |
| stance_other_own, ep15 pairs, new markers | 0.707 | 0.085 | 0.473 | 53 % | 26 % | 99 % |
| inferred_observed, r313 as published | 0.786 | 0.046 | 0.219 | 27 % | 46 % | 87 % |
| inferred_observed, r313 pairs, new markers | 0.786 | 0.059 | 0.219 | 27 % | 46 % | 97 % |
| inferred_observed, ep15 pairs, new markers | 0.720 | 0.080 | 0.102 | 25 % | 50 % | 97 % |
| general_particular, r313 as published | 0.755 | 0.001 | 0.306 | 22 % | 44 % | 57 % |
| general_particular, r313 pairs, new markers | 0.755 | -0.008 | 0.306 | 22 % | 44 % | 75 % |
| general_particular, ep15 pairs, new markers | 0.728 | 0.030 | 0.356 | 25 % | 39 % | 72 % |
| prescriptive_descriptive, r313 as published | 0.699 | 0.208 | 0.191 | 42 % | 28 % | 46 % |
| prescriptive_descriptive, r313 pairs, new markers | 0.699 | 0.206 | 0.191 | 42 % | 28 % | 52 % |
| prescriptive_descriptive, ep15 pairs, new markers | 0.699 | 0.206 | 0.191 | 42 % | 28 % | 52 % |
| hedged_asserted, r313 as published | 0.667 | 0.289 | 0.324 | 34 % | 31 % | 50 % |
| hedged_asserted, r313 pairs, new markers | 0.667 | 0.157 | 0.324 | 34 % | 31 % | 87 % |
| hedged_asserted, ep15 pairs, new markers | 0.667 | 0.157 | 0.324 | 34 % | 31 % | 87 % |

### Example groups: shown of candidates

| Dimension | both_high | both_low | disagree | free_high | free_low |
| --- | ---: | ---: | ---: | ---: | ---: |
| attribution_frame | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 2,661 | 5 of 3,619 |
| stance_other_own | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 3,695 | 5 of 3,428 |
| inferred_observed | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 3,578 | 5 of 3,586 |
| general_particular | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 2,664 | 5 of 2,088 |
| prescriptive_descriptive | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 1,907 | 5 of 3,448 |
| hedged_asserted | 5 of 36,676 | 5 of 36,676 | 5 of 36,676 | 5 of 3,231 | 5 of 3,611 |

## Deviations

1. MiniMax wrote each pair in two calls, first the high version, then the low one with that high version shown. With one
   call it used up its reply budget on reasoning and returned almost nothing. The definition text was the same. It needed
   2,945 calls, 1,334 of them empty, for 722 raw pairs. DeepSeek needed 169 calls for 907 raw pairs.
2. Trial calls with MiniMax on synthetic topics came before this; their pairs were not used.
3. Claude subagents were asked again, with fresh context from the definition, for topics that had no valid pair.
4. DeepSeek's pairs were written while the first version of lexicon 3 was in force. The final lexicon filtered all pairs
   again. Frame and stance are not filtered against each other, because another's stance is a frame as well.
5. Three rounds of marker reads (seeds 1501, 1502, 1503); the marker-free read used seed 1504. The earlier results
   are in the table. The lexicon file was lost once by an editing error before the freeze and built again from its
   generator; the sample of seed 1504 drawn from it is identical.
6. The unit-type comparison, coherence, candidate splits and position are not part of this run (EP-11).
7. The shape of `results.json` changed: six dimensions, a subset of the unit types, an empty position block and no
   provisional splits are allowed. EP-13 reads it; the checker and the tracked example were changed together.

**Freezes: two, with one complete run on each.** Before the first freeze: the audit-2 figures, the marker reads, and pair
counts, drops and templates had been seen, but no corpus projection of a new pair. The working values of the rule were
chosen with the r313 figures known. After the first run the privacy check found that the text of one definition
(`template`) shared a run of six words with the corpus. That text was reworded; no rule, pair, marker or calculation
changed. Before the second freeze all results of the first run had therefore been seen. The second run repeats them:
all 4,845 values in `metrics.json` are equal, apart from the run time and the freeze hash. The figures here are from the second run (750 s).
The very first start failed on a missing shell tool before a run began.

Resources: CPU, 4 threads. Vectors are memory-mapped and read in blocks of 8,192 units, the most held at once; scores and
counts are kept for all sentences, and texts of at most 2,000 sentences for the deletion check. About 2.7 GB of memory
was seen in use, the embedding model included.

## What this does not show

- That any score measures what its name says. Markers and pairs are both built by language models and can react to the
  same surface words. No expert has judged a sentence.
- That frame and stance are separate, or that inferred vs observed is a dimension of its own in this corpus.
- That the asserted pole, the descriptive pole (AUC 0.507) or the absence of a frame is measured.
- Much about rare poles: 163 sentences of another's stance, 293 of the writer's own, 590 inferred and 213 observed ones.
  No or few documents have 30 marked sentences there, so the lowest-document figures are weak.
- Anything on clauses, windows, other embedding models, other languages or the rebuilt frame.
- That results hold without topic: 20 components explain 67 to 86 % of the direction scores, and the agreement left for
  general vs particular after components, length and document is 0.030.
- A fresh blind reading of the top and bottom tenth. Audit 2 made one; this run did not.
