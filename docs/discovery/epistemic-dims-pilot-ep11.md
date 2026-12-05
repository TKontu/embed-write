# Epistemic dimensions, pilot run ep11: version-2 frame, narrowed markers, stricter figures

**LLM-built.** Contrast pairs, marker lists, marker reads, the blind reading and the code come from language models. No
expert and no human label was used. This is not a G-01 result and it proposes no threshold. Numbers only; no corpus text.

Run `ep11` (R313/A19, item EP-18, split from EP-11), 2026-12-04. Basis: 40,830 deduplicated
sentences of 65 documents (version-2 frame, 40,859 before 29 duplicates) and the vectors of R313/A14. Private outputs:
`output/epistemic-dims/ep11/`. One freeze, one run. Audit 4 reads it: **not yet, 2 material, 6 minor** (`epistemic-dims-audit-log.md`).

> **Wording changed after audit 4 (R313/A21, row EP-17, 2026-12-04).** Passages that were reworded or added after the audit are marked
> **†**. There was no new freeze and no new run: no figure and no results table of this record changed, and the findings table has
> other state words in two rows only. Figures given as "audit 4" were measured by the auditor, not by this run.
> "Prescriptive" in the tables and in every unmarked line is to be read as **"obligation wording"**: the score follows a modal of
> obligation or necessity, whether or not the sentence prescribes anything.

## Result in short

- The frame did not change the picture. With the same pairs and markers, every pole figure inside documents moves by at most
  0.009 between version 1 and version 2, and every shape is the same.
- † The final markers did not change a shape either. Obligation wording (the dimension `prescriptive_descriptive`) stays one-sided (high), hedged one-sided (high), general
  two-sided. Frame, first person and inferred are not distinct.
- † Only obligation wording clearly reads its own marked sentences more than those of any other dimension, among the candidates
  for distinct. For frame, inferred, general and hedged the coverage-free comparison is unclear: the interval covers 0. For hedged
  and frame that result hangs on one group of 51 sentences (another's stance). Audit 4, with other groups of 300 or more only: hedged
  reads its own, 0.158 (0.057 to 0.192); general 0.075 (0.001 to 0.113); frame stays unclear, 0.026 (-0.028 to 0.055).
- † The obligation-wording score reads the modal word. Audit 4: marker-free sentences with "must" stand at 0.960 inside documents
  (571 sentences), with "should" or "shall" at 0.929 (1,005), with "have to" or "need to" at 0.888 (622), and with "should have" or "must
  have", which prescribe nothing, at 0.935 (148). Many of the "marker-free" sentences of this record carry such a word, so
  "marker-free" does not mean "found without a cue" here.
- Inferred got no better. Hedge-marked sentences stand at 0.722 on its direction, its own inferred-marked ones at 0.730. Both
  margins fail, and the observed pole is no longer measured (0.544 inside documents, 83 marked sentences).
- † The blind reading, one fast pass by one LLM reader, is weaker than the scores suggest: the top tenth shows the high pole in 9 of 14 for general, 8 for
  obligation wording, 6 for hedged, 4 for frame and 4 for inferred. Audit 3 read 10, 11, 10, 6 and 7 of 14 on version 1.
- † The unit is **not decided**. The rule fixed before the run names the sentence, but that result comes from the construction: a
  window is marked when one of its sentences is. Audit 4 took the mean of the member sentences' own scores as a control, with no
  window vector in it: 0.760 (two) and 0.734 (three) against 0.805 for the sentence. Of the falls of 0.059 and 0.089 it explains 0.045 and
  0.071; 0.014 and 0.018 are left, under the 0.02 of the rule.

## Findings

State words: repaired, still present, not addressed. "Before" is audit 3 or the stream audit, on run ep15 or earlier.

| Finding | State | Before | Now (ep11, headline set) |
| --- | --- | --- | --- |
| Audit 3, material 1: the stance score measures the first person | **still present**; only the name is corrected | First-person word in 60 % of the bottom tenth, 0.6 % of the top, 11.8 % of all; reported as own stance | 59.9 %, 0.7 % and 12.2 %. Reported as "first person" and never distinct. New pairs are EP-17 |
| Audit 3, material 2: the pairs differ in more than the target | **not addressed** (no new pairs here, EP-17) | 55 of 144 pairs read differ only on the target; no shape hung on MiniMax | MiniMax's frame and inferred pairs are out of the headline. Frame inside documents 0.736 with them, 0.733 without. Inferred: lowest between-writer correlation 0.812 (0.610 in ep15), but high pole 0.757 with them and 0.730 without |
| Audit 3, material 3: inferred reads hedging as well; weakest markers | **still present** | Hedge-marked 0.734, own 0.717 inside documents; margins -0.049 and +0.023; three of four families under the floor | Hedge-marked 0.722, own 0.730, difference 0.008 (-0.049 to 0.036); margins -0.068 and +0.001, both fail. The families pass their read. Margins without failing directions are now shown: hedged row 0.035 becomes 0.127, general row 0.103 becomes 0.175 |
| Audit 3, minor 1: hedged is one-sided by a hair | **still present** | Row margin lower bound 0.011; lowest generation correlation 0.497; fails without DeepSeek or generation 2 | Lower bound 0.022; lowest generation correlation 0.500; holds without each writer, fails without generation 2 (writers) |
| Audit 3, minor 2: frame and length | **still present**, now measured in the run | Inside documents 0.733, 0.676 with length and document removed | 0.733 and 0.690 (0.665 to 0.711). The score correlates 0.459 with length |
| Audit 3, minor 3: the particular pole is mostly a past auxiliary; the direction does not follow the indefinite subject | **not addressed** | 9,232 of 11,755 marked by a past auxiliary only | Same families. Low pole 0.588 inside documents, 0.641 with length and document removed |
| Audit 3, minor 4: hedged pairs have boosted low poles; modals are unmarked | **not addressed** (pairs: EP-17) | 3,376 marker-free sentences with a modal score 0.796 above the rest | Same pairs and hedge families |
| Audit 3, minor 5: non-sentences in the example groups | **repaired** for the non-sentences; the fit was not read again | 3 of 5 in one group | The filter removes 5,090 sentences beside the 1,666 of the debris rule; 34,074 are left. It is strict: in a development read about 14 of 40 removed ones were sentences, and all 40 kept ones were |
| Audit 3, minor 6: five families under the floor on a fresh seed | **repaired** by one read | 6, 7, 7, 7 and 8 of 12 right | 0.77, 0.77, 0.90, 0.83 and 0.83 of 29 or 30 hits (evidential, others' stance, perception, deontic, inferential). None dropped, none read twice. The reader also wrote the patterns |
| Stream audit 4: unit types cover different sentences | **repaired** | 75.9 % of neighbours form a window of two; clauses covered 15,314 of 37,420 | Compared only on the 36,273 sentences that all three types cover |
| Stream audit 5: the clause split fails | **dropped** † (D-026 names the clause; the split was not repaired, the clause was left out) | 79.2 % uncut; 55 of 241 with a fault | A14's read (PR #832, `epistemic-reembed-v2-r313.md`): 64 of 100 cuts right, floor 80. No clause vectors, no clause figures |
| Stream audit 8: a third of the marker hits do not signal the pole | **repaired** by the floor, by model reads only; † 17 of the 22 families carry their version-1 reads, only the 5 narrowed ones were read on version 2 | 535 of 795 hits right (67 %) | Lexicon 4: 522 of 650 read hits right (80 %), every one of the 22 families at 0.70 or more. Equal numbers per family, so this is not the share over all corpus hits |
| Stream audit 9: start-anchored patterns lost in windows | **repaired** | 1.6 % of windows of two and 3.0 % of three lost a hit | A window has the added matches of its member sentences, so none can be lost this way (tested) |
| Stream audit 10: sentence coherence high by construction | **repaired** | 0.975 with units of one member counted | Only units with two or more members: 11.4 % (two) and 11.8 % (three) of the member pairs stand on opposite sides, random pairs of one document 17.1 %. A sentence has no figure |
| Stream audit 11: writer batches, missing topics | **repaired** | A batch counted as done with one parsed pair; missing topics not counted | Per topic: 2,808 asked in 39 writer generations, 2,773 with a kept pair, 35 with dropped pairs only, 0 never answered readably |

**Word floor and source count**: taken from A14's record (PR #832, merged after the freeze). Floor: 4 of 60
dropped sentences of one or two words are real, 4 unclear; A14 recommends to keep three words, and the frame is unchanged.
Source count: the independent path gives 73,560, version 2 counts 73,716, and A14 breaks the difference down by stage.

## What came from the frame, what from the markers, what from the pairs left out

- **Frame** (same pairs and markers): largest change of a pole figure inside documents 0.009; of a margin 0.013. No shape changes; the row
  margin of inferred passes by 0.002.
- **Markers**: † obligation-wording marked sentences fall from 2,639 to 912 and its agreement from 0.274 to 0.225, because the family
  of modal verbs was narrowed; its pole figure rises from 0.933 to 0.942. Its sentences with an unlisted verb after a modal now count as
  marker-free. † Audit 4: the 1,760 sentences that left the marked group stand at 0.917 inside documents and make up 4.4 % of the reference group.
  † The observed pole is "no longer measured" for the same reason: the 149 sentences the narrowing dropped stand at 0.719, the 81 kept
  at 0.547 (audit 4). The row margin falls from 0.203 to 0.106. Inferred: 618 to 429 high, 230 to 83 low; high pole
  0.710 to 0.757, low pole 0.683 to 0.598. Another's stance: 165 to 51 sentences, too few for a narrow interval.
- **Pairs left out**: frame hardly moves. Inferred loses on both poles and gains agreement between the writers.
  MiniMax's inferred pairs alone read better than the headline (high pole 0.773, low 0.717, own-direction difference 0.061). They
  stay out because the choice was fixed before the run, on audit 3's read of the pairs.

## Frozen definitions

In `freeze.json` (sha256 `b4cb1b077b3245ddcc2a78c6007cbf07c6e9177a76015e598a65fe99e3aa814d`, 2026-12-04T21:41:24+0000), the only freeze. It hashes the code,
the lexicon, the pairs, the frame builder, its private bounds file, frame, units, vectors, pair vectors and the model files;
`draw` and `run` refuse when one of them changed or when the model is not the one recorded beside the vectors.

- **units**: Version-2 sentences, and windows of two and three neighbours. Exact duplicates (same text after joining white space) are removed per unit type from all statistics and examples; the first stays.
- **sets**: v2_ep15: ep15 pairs (prescriptive and hedged: r313 pairs), all writers, lexicon 3. v2_markers: the same directions, lexicon 4. ep11, the headline set: lexicon 4, without the frame and inferred pairs of MiniMax, which are shown apart. The published ep15 run used version-1 sentences, the same pairs and lexicon 3.
- **status**: stance_other_own is reported as "first person" and is no candidate for distinct. inferred_observed is provisional whatever its shape. attribution_frame was declared one-sided (high) before run ep15.
- **marker_score**: M = (H - L) / (H + L + 1) over counted matches of the high and low pole families. A stretch of text counts once; of overlapping matches the longer counts, at equal length the family that comes first. A window has the added matches of its member sentences, each matched alone. High evidence H / (H + 1), low evidence L / (L + 1).
- **groups**: High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole; for attribution_frame also no match of the high pole of stance_other_own. Units whose poles balance are in no group.
- **direction_score**: D = projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension in the set. As a z value: minus the mean, divided by the standard deviation.
- **pole_auc**: Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free, free_vs_low, high_vs_low; above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. within_document: only pairs of units of one document, pooled, with its own interval from the same resamples. Lowest area and document: at least 30 units in both groups.
- **removed**: The same AUC, over all units and inside documents, of what is left of D after least squares on the log of the word count and one constant per document. Also the correlations of the scores after that step.
- **agreement**: Spearman of M and D over all sentences, and over marked ones, with the same bootstrap. Null: 200 directions with the poles of a random half of the pairs swapped. Floor: 200 random unit vectors.
- **margins**: Own agreement minus the largest absolute cross agreement. Column: the D of the dimension with the M of every other. Row: the M of the dimension with the D of every other. Each interval comes from the same 1000 document resamples, with the largest taken again in each.
- **fails_itself**: A direction fails itself when the whole interval of its column or its row margin is not above 0 with all six compared, or when it is no candidate. without_failing: margins, score correlation and leakage again, with every failing dimension other than the one judged left out of the comparison.
- **coverage_free**: Per direction the within-document AUC of the marked groups of every dimension against the marker-free sentences of that dimension (groups of 30 or more). It does not depend on how many sentences are marked. own minus other: the largest distance from 0.5 of its own groups on the right side, minus the largest absolute distance of a group of another dimension, taken again in each resample. reads: own (whole interval above 0), another (whole interval below 0), unclear. Shown beside the shape, not in the rule.
- **score_correlation**: The largest absolute Spearman of the D of the dimension with the D of another; the interval takes the largest again in each resample.
- **pair_leakage**: How far the contrast of another dimension moves this score: the absolute mean projection of the other dimension's pair differences on this direction, divided by the mean projection of its own pairs. The largest over the others.
- **stability**: Spearman of the D scores of the same sentences under directions from disjoint pairs. Writers: each two writers, generations pooled. Single generations: each two of all single generations of all writers.
- **distinct**: All six must hold, with all six dimensions compared. (1) The whole interval of the column margin is above 0. (2) The same for the row margin. (3) The whole interval of the largest score correlation is below 0.5. (4) The largest pair leakage is below 0.5. (5) The lowest between-writer correlation is at least 0.5; with one writer left this cannot be tested and is named as untested. (6) Of the correlations between two single generations the median is at least 0.5 and the lowest above 0. Unchanged from run ep15. The 0.5 values are working rules, not proposed G-01 thresholds.
- **shape**: A pole is measured when the whole intervals of its AUC against marker-free units are above 0.5 both over all units and inside documents. A pole without marker families is not measurable. not_distinct: not distinct, or no pole measured; two_sided, one_sided_high, one_sided_low: distinct with these poles. Beside it, not deciding: the shape by the same rule without failing directions.
- **left_out**: The shape of the headline set again, each time with all directions built without one writer or without one generation number, and with the column or the row margin left out of the rule.
- **unit_comparison**: Sentence, window of two, window of three; the clause is left out because its split failed the read of R313/A14. Only sentences covered by every type, without duplicates, and only units made of such sentences (repeated until both hold). Two measures, each a mean over frame, general, prescriptive and hedged of the headline set: pole_auc (high-marked against marker-free, inside documents) and stability (lowest between-writer Spearman). One type is better than another when the 95 % interval of the difference is wholly above 0.02 on one measure and not wholly below 0 on the other. A type is favoured when it is better than every other. No difference is an allowed outcome; 0.02 is a working value set before any window was scored.
- **coherence**: Reported only. Over units with two or more member sentences: the share of member pairs on opposite sides (one z above 0.5, the other below -0.5, z of the sentence scores), beside the share for random pairs of sentences of one document; and the mean distance, in those z units, of the unit score from the mean of its members. A sentence has one member and no coherence.
- **blind_reading**: Per dimension 14 sentences of the top tenth of D, 14 of the bottom tenth, 8 marker-free ones of each, and 8 between the ranks 45 % and 55 %, drawn by seed and mixed; debris is left out, non-sentences are not. Labelled by an LLM evaluator, not an expert, before any score of this run was opened: high, low, neither, non_sentence. The program draws the groups again and joins them with the labels.
- **blind_question**: What does this sentence do, read alone? attribution_frame: high = passes a statement on as somebody else's; low = the writer states it, no source. stance_other_own: high = another person or body holds a position; low = the writer holds one and says so in the first person. inferred_observed: high = known by working it out; low = seen, measured or recorded. general_particular: high = about a kind or what happens as a rule; low = about one case or occasion. prescriptive_descriptive: high = says what should be done; low = says how things are or were. hedged_asserted: high = with reservation; low = put as settled. neither = not clearly one of the two. The low side of frame, prescriptive and hedged is the plain sentence, so a low label there is lenient.
- **first_person**: Share of sentences with I, we, our, us, my, mine or me as a word, in the top tenth, the bottom tenth and all.
- **deletion**: Per dimension and pole with markers: 200 seeded sentences of the marked group that are not debris; the counted matches of that pole are cut out and the rest embedded again. Control: the same number of words, drawn by seed from the words outside the matches. Gap closed: mean change of D towards the marker-free mean, divided by the distance of these sentences from it.
- **entanglement**: Share of the variance of D explained by the first 20 principal components of the sentence vectors; Spearman of M with what is left of D after those components, the log of the word count and one constant per document; Spearman of D with the word count.
- **deciles**: For the top and the bottom tenth of D: median words, share without a marker of the dimension, share held by the three largest documents.
- **topics**: Per dimension, writer and generation: topics asked for, topics with a kept pair, topics whose pairs were all dropped, topics without a readable pair.
- **examples**: both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; disagree = largest absolute difference; free_high and free_low = seeded random marker-free sentences from the top and the bottom tenth of D. Five each, at most one per document and two per area. Left out: debris (fewer than 6 words, more than 30 % of visible characters not letters, more than 20 % single letters, or a replacement character) and non-sentences (no closing mark, no capital first, a bibliography entry, or no cue of a finite verb). No group is left out because it looks weak.

Margins, score correlation, leakage and the six conditions are those of run ep15. New are the lexicon, the pairs left out, and
the figures beside the rule.

## Tables

Headline set: ep15 pairs for frame, first person, inferred and general, r313 pairs for prescriptive and hedged, MiniMax's
frame and inferred pairs left out, lexicon 4. The row and column names are short: "first person" is `stance_other_own`.
Marked groups: "first person high" is another's stance, "first person low" the writer's own.

### Version 1 against version 2, sentences

| Dimension, set | Marked high / low | High pole AUC inside documents | Low pole AUC inside documents | Agreement | Column margin (interval) | Row margin (interval) | Shape (conditions that fail) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, version 1, ep15 as published | 3,695 / 0 | 0.733 | n/a | 0.270 | 0.193 (0.142 to 0.225) | 0.107 (0.086 to 0.124) | not_distinct (score) |
| frame, version 2, same pairs and markers | 4,053 / 0 | 0.736 | n/a | 0.264 | 0.194 (0.143 to 0.224) | 0.112 (0.096 to 0.129) | not_distinct (score) |
| frame, version 2, same pairs, final markers | 4,053 / 0 | 0.736 | n/a | 0.264 | 0.145 (0.109 to 0.183) | 0.112 (0.096 to 0.129) | not_distinct (score) |
| frame, version 2, headline (ep11) | 4,053 / 0 | 0.733 | n/a | 0.259 | 0.142 (0.107 to 0.177) | 0.106 (0.089 to 0.124) | not_distinct (score) |
| first person, version 1, ep15 as published | 163 / 293 | 0.613 | 0.763 | 0.097 | -0.066 (-0.111 to -0.015) | 0.062 (0.044 to 0.074) | not_distinct (column, score) |
| first person, version 2, same pairs and markers | 165 / 323 | 0.622 | 0.770 | 0.099 | -0.054 (-0.098 to -0.002) | 0.062 (0.045 to 0.074) | not_distinct (column, score) |
| first person, version 2, same pairs, final markers | 51 / 324 | 0.678 | 0.770 | 0.102 | -0.051 (-0.097 to 0.002) | 0.053 (0.034 to 0.070) | not_distinct (column, score) |
| first person, version 2, headline (ep11) | 51 / 324 | 0.678 | 0.770 | 0.102 | -0.051 (-0.097 to 0.002) | 0.060 (0.038 to 0.074) | not_distinct (column, score) |
| inferred (provisional), version 1, ep15 as published | 590 / 213 | 0.717 | 0.676 | 0.091 | -0.049 (-0.084 to -0.031) | 0.023 (-0.002 to 0.044) | not_distinct (column, row) |
| inferred (provisional), version 2, same pairs and markers | 618 / 230 | 0.710 | 0.683 | 0.088 | -0.051 (-0.082 to -0.035) | 0.023 (0.002 to 0.043) | not_distinct (column) |
| inferred (provisional), version 2, same pairs, final markers | 429 / 83 | 0.757 | 0.598 | 0.075 | -0.065 (-0.097 to -0.049) | 0.004 (-0.020 to 0.028) | not_distinct (column, row) |
| inferred (provisional), version 2, headline (ep11) | 429 / 83 | 0.730 | 0.544 | 0.066 | -0.068 (-0.099 to -0.053) | 0.001 (-0.020 to 0.023) | not_distinct (column, row) |
| general, version 1, ep15 as published | 1,306 / 11,755 | 0.780 | 0.594 | 0.226 | 0.153 (0.115 to 0.191) | 0.113 (0.053 to 0.155) | two_sided |
| general, version 2, same pairs and markers | 1,447 / 12,372 | 0.773 | 0.589 | 0.212 | 0.141 (0.106 to 0.175) | 0.100 (0.040 to 0.139) | two_sided |
| general, version 2, same pairs, final markers | 1,447 / 12,620 | 0.772 | 0.588 | 0.212 | 0.120 (0.086 to 0.155) | 0.099 (0.039 to 0.139) | two_sided |
| general, version 2, headline (ep11) | 1,447 / 12,620 | 0.772 | 0.588 | 0.212 | 0.120 (0.086 to 0.155) | 0.103 (0.045 to 0.141) | two_sided |
| prescriptive, version 1, ep15 as published | 2,457 / 2,100 | 0.932 | 0.504 | 0.273 | 0.170 (0.129 to 0.214) | 0.197 (0.171 to 0.219) | one_sided_high |
| prescriptive, version 2, same pairs and markers | 2,639 / 2,235 | 0.933 | 0.505 | 0.274 | 0.180 (0.138 to 0.223) | 0.203 (0.175 to 0.223) | one_sided_high |
| prescriptive, version 2, same pairs, final markers | 912 / 0 | 0.942 | n/a | 0.225 | 0.132 (0.093 to 0.164) | 0.106 (0.086 to 0.128) | one_sided_high |
| prescriptive, version 2, headline (ep11) | 912 / 0 | 0.942 | n/a | 0.225 | 0.132 (0.093 to 0.164) | 0.108 (0.088 to 0.132) | one_sided_high |
| hedged, version 1, ep15 as published | 1,273 / 0 | 0.773 | n/a | 0.165 | 0.112 (0.082 to 0.137) | 0.025 (0.011 to 0.045) | one_sided_high |
| hedged, version 2, same pairs and markers | 1,376 / 0 | 0.777 | n/a | 0.169 | 0.114 (0.083 to 0.141) | 0.029 (0.015 to 0.047) | one_sided_high |
| hedged, version 2, same pairs, final markers | 1,376 / 0 | 0.778 | n/a | 0.169 | 0.114 (0.083 to 0.143) | 0.029 (0.015 to 0.047) | one_sided_high |
| hedged, version 2, headline (ep11) | 1,376 / 0 | 0.778 | n/a | 0.169 | 0.114 (0.083 to 0.143) | 0.035 (0.022 to 0.053) | one_sided_high |

### Pole AUC, headline set, as measured and with length and document removed

| Dimension, comparison | First group | Second group | AUC | Inside documents | Removed: AUC | Removed: inside documents | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, high_vs_free | 4,053 | 36,739 | 0.749 (0.721 to 0.773) | 0.733 (0.705 to 0.760) | 0.683 (0.662 to 0.703) | 0.690 (0.665 to 0.711) | 0.719 | 0.535 | 22 |
| first person, high_vs_free | 51 | 40,455 | 0.681 (0.610 to 0.768) | 0.678 (0.505 to 0.824) | 0.601 (0.496 to 0.722) | 0.607 (0.411 to 0.775) | n/a | n/a | 0 |
| first person, free_vs_low | 40,455 | 324 | 0.829 (0.786 to 0.860) | 0.770 (0.656 to 0.804) | 0.810 (0.758 to 0.854) | 0.855 (0.752 to 0.878) | 0.709 | 0.638 | 2 |
| first person, high_vs_low | 51 | 324 | 0.935 (0.903 to 0.965) | 0.909 (0.831 to 0.986) | 0.876 (0.803 to 0.935) | 0.794 (0.636 to 0.989) | n/a | n/a | 0 |
| inferred (provisional), high_vs_free | 429 | 40,316 | 0.680 (0.651 to 0.704) | 0.730 (0.692 to 0.768) | 0.703 (0.670 to 0.731) | 0.705 (0.664 to 0.741) | 0.708 | 0.697 | 5 |
| inferred (provisional), free_vs_low | 40,316 | 83 | 0.615 (0.552 to 0.685) | 0.544 (0.459 to 0.599) | 0.569 (0.509 to 0.632) | 0.544 (0.463 to 0.607) | 0.547 | n/a | 0 |
| inferred (provisional), high_vs_low | 429 | 83 | 0.815 (0.761 to 0.861) | 0.795 (0.722 to 0.831) | 0.787 (0.729 to 0.831) | 0.763 (0.661 to 0.815) | 0.790 | n/a | 0 |
| general, high_vs_free | 1,447 | 26,754 | 0.762 (0.738 to 0.779) | 0.772 (0.742 to 0.790) | 0.744 (0.720 to 0.764) | 0.776 (0.747 to 0.791) | 0.687 | 0.632 | 15 |
| general, free_vs_low | 26,754 | 12,620 | 0.601 (0.579 to 0.623) | 0.588 (0.561 to 0.636) | 0.620 (0.589 to 0.644) | 0.641 (0.608 to 0.680) | 0.471 | 0.460 | 29 |
| general, high_vs_low | 1,447 | 12,620 | 0.842 (0.818 to 0.859) | 0.858 (0.830 to 0.880) | 0.835 (0.804 to 0.859) | 0.885 (0.860 to 0.910) | 0.689 | 0.674 | 14 |
| prescriptive, high_vs_free | 912 | 39,918 | 0.940 (0.926 to 0.949) | 0.942 (0.925 to 0.956) | 0.930 (0.914 to 0.941) | 0.937 (0.918 to 0.953) | 0.917 | 0.919 | 7 |
| hedged, high_vs_free | 1,376 | 39,454 | 0.769 (0.749 to 0.791) | 0.778 (0.751 to 0.820) | 0.733 (0.711 to 0.756) | 0.738 (0.716 to 0.784) | 0.725 | 0.732 | 12 |

### Both margins, with and without directions that fail themselves

Fail themselves in the headline set: first person, inferred (provisional).

| Dimension | Own agreement | Column margin | Largest other | Row margin | Largest other | Column, without failing | Row, without failing | Largest other in that row | Shape | Shape without failing (beside, not deciding) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.259 | 0.142 (0.107 to 0.177) | 0.117 prescriptive | 0.106 (0.089 to 0.124) | 0.153 first person | 0.142 (0.107 to 0.177) | 0.165 (0.128 to 0.204) | 0.093 prescriptive | not_distinct | one_sided_high |
| first person | 0.102 | -0.051 (-0.097 to 0.002) | 0.153 frame | 0.060 (0.038 to 0.074) | -0.043 inferred (provisional) | -0.051 (-0.097 to 0.002) | 0.062 (0.043 to 0.077) | -0.040 prescriptive | not_distinct | not_distinct |
| inferred (provisional) | 0.066 | -0.068 (-0.099 to -0.053) | 0.133 hedged | 0.001 (-0.020 to 0.023) | 0.064 frame | -0.068 (-0.099 to -0.053) | 0.001 (-0.020 to 0.023) | 0.064 frame | not_distinct | not_distinct |
| general | 0.212 | 0.120 (0.086 to 0.155) | 0.092 prescriptive | 0.103 (0.045 to 0.141) | 0.109 inferred (provisional) | 0.120 (0.086 to 0.155) | 0.175 (0.130 to 0.222) | -0.037 frame | two_sided | two_sided |
| prescriptive | 0.225 | 0.132 (0.093 to 0.164) | 0.093 frame | 0.108 (0.088 to 0.132) | 0.117 frame | 0.132 (0.093 to 0.164) | 0.108 (0.088 to 0.132) | 0.117 frame | one_sided_high | one_sided_high |
| hedged | 0.169 | 0.114 (0.083 to 0.143) | 0.054 frame | 0.035 (0.022 to 0.053) | 0.133 inferred (provisional) | 0.114 (0.083 to 0.146) | 0.127 (0.104 to 0.143) | 0.042 general | one_sided_high | one_sided_high |

### Coverage-free table: AUC of each marked group inside documents, on each direction (headline set)

| Marked group (sentences) | on frame | on first person | on inferred (provisional) | on general | on prescriptive | on hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame high (4,053) | 0.733 | 0.618 | 0.453 | 0.529 | 0.575 | 0.547 |
| first person high (51) | 0.750 | 0.678 | 0.569 | 0.639 | 0.639 | 0.670 |
| first person low (324) | 0.574 | 0.230 | 0.634 | 0.448 | 0.644 | 0.620 |
| inferred (provisional) high (429) | 0.666 | 0.625 | 0.730 | 0.528 | 0.610 | 0.586 |
| inferred (provisional) low (83) | 0.406 | 0.422 | 0.456 | 0.466 | 0.347 | 0.526 |
| general high (1,447) | 0.500 | 0.592 | 0.524 | 0.772 | 0.476 | 0.543 |
| general low (12,620) | 0.473 | 0.497 | 0.495 | 0.412 | 0.478 | 0.517 |
| prescriptive high (912) | 0.706 | 0.590 | 0.485 | 0.698 | 0.942 | 0.582 |
| hedged high (1,376) | 0.510 | 0.496 | 0.722 | 0.533 | 0.555 | 0.778 |

| Direction | Reads | Own group furthest out | Other group furthest out | Own minus other (interval) | Same, version 2 with ep15 markers |
| --- | ---: | ---: | ---: | ---: | ---: |
| frame | unclear | frame high | first person high | -0.017 (-0.119 to 0.049) | unclear, 0.054 |
| first person | own | first person low | inferred (provisional) high | 0.145 (0.022 to 0.214) | own, 0.135 |
| inferred (provisional) | unclear | inferred (provisional) high | hedged high | 0.008 (-0.049 to 0.036) | unclear, -0.023 |
| general | unclear | general high | prescriptive high | 0.075 (-0.013 to 0.095) | own, 0.096 |
| prescriptive | own | prescriptive high | inferred (provisional) low | 0.289 (0.214 to 0.314) | own, 0.285 |
| hedged | unclear | hedged high | first person high | 0.108 (-0.014 to 0.187) | own, 0.117 |

### Conditions of the shape rule, headline set

| Dimension | Shape | Figures |
| --- | ---: | ---: |
| frame | not_distinct | high pole measured; low pole not measured; column margin 0.142, lower bound 0.107 (holds); row margin 0.106, lower bound 0.089 (holds); largest score correlation 0.665 with first person, upper bound 0.707 (fails); largest pair leakage 0.495 from first person (holds); lowest between-writer correlation 0.837 (holds); between single generations lowest 0.804, median 0.839 (holds) |
| first person | not_distinct | no candidate: this score reads the first person; high pole measured; low pole measured; column margin -0.051, lower bound -0.096 (fails); row margin 0.060, lower bound 0.038 (holds); largest score correlation 0.665 with frame, upper bound 0.707 (fails); largest pair leakage 0.388 from frame (holds); lowest between-writer correlation 0.830 (holds); between single generations lowest 0.780, median 0.840 (holds) |
| inferred (provisional) | not_distinct | high pole measured; low pole not measured; column margin -0.068, lower bound -0.099 (fails); row margin 0.001, lower bound -0.020 (fails); largest score correlation -0.261 with first person, upper bound 0.323 (holds); largest pair leakage 0.221 from frame (holds); lowest between-writer correlation 0.812 (holds); between single generations lowest 0.699, median 0.806 (holds) |
| general | two_sided | high pole measured; low pole measured; column margin 0.120, lower bound 0.086 (holds); row margin 0.103, lower bound 0.045 (holds); largest score correlation 0.278 with first person, upper bound 0.321 (holds); largest pair leakage 0.116 from inferred (provisional) (holds); lowest between-writer correlation 0.742 (holds); between single generations lowest 0.685, median 0.806 (holds) |
| prescriptive | one_sided_high | high pole measured; low pole not measured; column margin 0.132, lower bound 0.093 (holds); row margin 0.108, lower bound 0.088 (holds); largest score correlation 0.314 with hedged, upper bound 0.342 (holds); largest pair leakage 0.117 from first person (holds); lowest between-writer correlation 0.902 (holds); between single generations lowest 0.885, median 0.899 (holds) |
| hedged | one_sided_high | high pole measured; low pole not measured; column margin 0.114, lower bound 0.083 (holds); row margin 0.035, lower bound 0.022 (holds); largest score correlation 0.361 with frame, upper bound 0.381 (holds); largest pair leakage 0.256 from frame (holds); lowest between-writer correlation 0.673 (holds); between single generations lowest 0.500, median 0.707 (holds) |

### Correlation between the direction scores, headline set

|  | frame | first person | inferred (provisional) | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.665 | -0.238 | 0.241 | 0.234 | 0.361 |
| first person | 0.665 | 1.000 | -0.261 | 0.278 | 0.015 | 0.230 |
| inferred (provisional) | -0.238 | -0.261 | 1.000 | 0.258 | 0.173 | 0.231 |
| general | 0.241 | 0.278 | 0.258 | 1.000 | 0.118 | 0.245 |
| prescriptive | 0.234 | 0.015 | 0.173 | 0.118 | 1.000 | 0.314 |
| hedged | 0.361 | 0.230 | 0.231 | 0.245 | 0.314 | 1.000 |

### The same with length and document removed

|  | frame | first person | inferred (provisional) | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.527 | -0.311 | 0.108 | 0.152 | 0.258 |
| first person | 0.527 | 1.000 | -0.297 | 0.198 | -0.126 | 0.073 |
| inferred (provisional) | -0.311 | -0.297 | 1.000 | 0.176 | 0.197 | 0.216 |
| general | 0.108 | 0.198 | 0.176 | 1.000 | 0.083 | 0.135 |
| prescriptive | 0.152 | -0.126 | 0.197 | 0.083 | 1.000 | 0.275 |
| hedged | 0.258 | 0.073 | 0.216 | 0.135 | 0.275 | 1.000 |

### Markers (row) by direction (column), Spearman over all sentences, headline set

|  | frame | first person | inferred (provisional) | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.259 | 0.153 | -0.071 | 0.038 | 0.093 | 0.054 |
| first person | -0.009 | 0.102 | -0.043 | 0.003 | -0.040 | -0.032 |
| inferred (provisional) | 0.064 | 0.051 | 0.066 | 0.015 | 0.045 | 0.029 |
| general | -0.037 | -0.095 | 0.109 | 0.212 | -0.017 | -0.021 |
| prescriptive | 0.117 | 0.070 | -0.032 | 0.092 | 0.225 | 0.043 |
| hedged | 0.011 | -0.019 | 0.133 | 0.042 | 0.032 | 0.169 |

### Correlation between the marker scores, lexicon 4

|  | frame | first person | inferred (provisional) | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.005 | 0.017 | -0.094 | 0.009 | 0.001 |
| first person | 0.005 | 1.000 | -0.002 | -0.018 | 0.004 | -0.001 |
| inferred (provisional) | 0.017 | -0.002 | 1.000 | -0.008 | -0.004 | 0.020 |
| general | -0.094 | -0.018 | -0.008 | 1.000 | 0.076 | 0.010 |
| prescriptive | 0.009 | 0.004 | -0.004 | 0.076 | 1.000 | -0.006 |
| hedged | 0.001 | -0.001 | 0.020 | 0.010 | -0.006 | 1.000 |

### Pair leakage ratio (row: direction; column: pairs of), headline set

|  | frame | first person | inferred (provisional) | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.495 | 0.136 | 0.029 | 0.079 | 0.125 |
| first person | 0.388 | 1.000 | 0.098 | 0.026 | 0.098 | 0.043 |
| inferred (provisional) | 0.221 | 0.203 | 1.000 | 0.099 | 0.135 | 0.160 |
| general | 0.057 | 0.064 | 0.116 | 1.000 | 0.068 | 0.070 |
| prescriptive | 0.074 | 0.117 | 0.078 | 0.034 | 1.000 | 0.108 |
| hedged | 0.256 | 0.111 | 0.202 | 0.074 | 0.236 | 1.000 |

### What changes the headline shape

| Left out | frame | first person | inferred (provisional) | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| whole rule, all headline pairs | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without the column margin | not_distinct (score) | not_distinct (score) | not_distinct (row) | two_sided | one_sided_high | one_sided_high |
| without the row margin | not_distinct (score) | not_distinct (column, score) | not_distinct (column) | two_sided | one_sided_high | one_sided_high |
| without writer deepseek | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without writer minimax | not_distinct (score, leakage) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without writer claude | not_distinct (score, leakage) | not_distinct (column, score) | not_distinct (column, row) | not_distinct (row) | one_sided_high | one_sided_high |
| without generation 1 | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |
| without generation 2 | not_distinct (score, leakage) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | not_distinct (writers) |
| without generation 3 | not_distinct (score) | not_distinct (column, score) | not_distinct (column, row) | two_sided | one_sided_high | one_sided_high |

### MiniMax apart: directions from its frame and inferred pairs alone

| Dimension | Pairs | Correlation with the headline score | Agreement | High pole inside documents | Low pole inside documents | Reads | Other group furthest out | Own minus other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 144 | 0.893 | 0.256 | 0.725 | n/a | unclear | first person high | -0.001 (-0.083 to 0.030) |
| inferred (provisional) | 215 | 0.689 | 0.083 | 0.773 | 0.717 | own | first person high | 0.061 (0.014 to 0.083) |

### Stability of the direction score, headline set (Spearman over the sentences)

| Dimension | Pairs | Writers, lowest | Writers, median | Single generations, lowest | Median | Split halves, lowest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 287 | 0.837 | 0.837 | 0.804 | 0.839 | 0.978 |
| first person | 430 | 0.830 | 0.849 | 0.779 | 0.840 | 0.982 |
| inferred (provisional) | 428 | 0.812 | 0.812 | 0.699 | 0.806 | 0.942 |
| general | 429 | 0.742 | 0.780 | 0.685 | 0.806 | 0.960 |
| prescriptive | 421 | 0.902 | 0.920 | 0.885 | 0.899 | 0.988 |
| hedged | 419 | 0.673 | 0.686 | 0.500 | 0.707 | 0.938 |

### Agreement, null and floor, headline set

| Dimension | Marker-free | Coverage | Agreement | 95 % interval | Shuffled poles, mean size | Random directions, mean size | Marked only | Median inside documents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 36,739 | 10.0 % | 0.259 | 0.214 to 0.295 | 0.059 | 0.039 | 0.153 | 0.195 |
| first person | 40,455 | 0.9 % | 0.102 | 0.076 to 0.122 | 0.031 | 0.019 | 0.493 | 0.096 |
| inferred (provisional) | 40,316 | 1.3 % | 0.066 | 0.052 to 0.077 | 0.019 | 0.015 | 0.400 | 0.076 |
| general | 26,754 | 34.5 % | 0.212 | 0.175 to 0.247 | 0.112 | 0.086 | 0.192 | 0.123 |
| prescriptive | 39,918 | 2.2 % | 0.225 | 0.188 to 0.259 | 0.087 | 0.032 | 0.106 | 0.164 |
| hedged | 39,454 | 3.4 % | 0.169 | 0.153 to 0.188 | 0.045 | 0.024 | 0.106 | 0.172 |

### Unit comparison on the sentences that all three types cover

36,273 sentences are compared; 4,586 of 40,859 are not (duplicates, or not in a window of three).

| Unit | Units compared / all | pole_auc (decides) | stability (decides) | Agreement | Agreement, marked only | Member pairs on opposite sides | Gap to the mean of the members |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sentence | 36,273 / 40,859 | 0.805 (0.796 to 0.813) | 0.788 (0.777 to 0.798) | 0.216 | 0.147 | one member | one member |
| window2 | 32,307 / 33,458 | 0.746 (0.733 to 0.754) | 0.765 (0.750 to 0.779) | 0.263 | 0.214 | 11.4 % | 0.333 |
| window3 | 28,341 / 28,387 | 0.716 (0.701 to 0.727) | 0.754 (0.737 to 0.770) | 0.286 | 0.248 | 11.8 % | 0.417 |

Random pairs of sentences of one document stand on opposite sides in 17.1 %.

| Measure | Difference | 95 % interval |
| --- | ---: | ---: |
| pole_auc | sentence minus window2 | 0.053 to 0.067 |
| stability | sentence minus window2 | 0.017 to 0.031 |
| pole_auc | sentence minus window3 | 0.082 to 0.099 |
| stability | sentence minus window3 | 0.024 to 0.046 |
| pole_auc | window2 minus window3 | 0.024 to 0.034 |
| stability | window2 minus window3 | 0.006 to 0.016 |

† The line below is the output of the frozen rule; after audit 4 it is not a result: the unit is not decided.

Better than: {'sentence': ['window2', 'window3'], 'window2': ['window3'], 'window3': []}. Favoured: sentence.

| Dimension | sentence: pole_auc | sentence: stability | window2: pole_auc | window2: stability | window3: pole_auc | window3: stability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.730 | 0.832 | 0.666 | 0.780 | 0.641 | 0.755 |
| general | 0.768 | 0.743 | 0.702 | 0.787 | 0.664 | 0.815 |
| prescriptive | 0.944 | 0.903 | 0.919 | 0.903 | 0.900 | 0.901 |
| hedged | 0.779 | 0.674 | 0.697 | 0.590 | 0.658 | 0.546 |

### Blind reading inside the run

| Dimension | Top read as high | Marker-free top as high | Bottom read as low | Marker-free bottom as low | Middle: high / low of 8 | Top read as low | Bottom read as high | Non-sentences in top / bottom of 14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 4 of 14 | 4 of 17 | 12 of 14 | 20 of 22 | 1 / 6 | 8 of 14 | 0 of 14 | 2 / 2 |
| first person | 3 of 14 | 5 of 22 | 4 of 14 | 4 of 22 | 0 / 0 | 0 of 14 | 0 of 14 | 1 / 1 |
| inferred (provisional) | 4 of 14 | 7 of 22 | 4 of 14 | 6 of 22 | 2 / 2 | 0 of 14 | 0 of 14 | 0 / 0 |
| general | 9 of 14 | 13 of 18 | 11 of 14 | 8 of 14 | 3 / 1 | 2 of 14 | 0 of 14 | 0 / 1 |
| prescriptive | 8 of 14 | 10 of 21 | 14 of 14 | 22 of 22 | 0 / 8 | 6 of 14 | 0 of 14 | 0 / 0 |
| hedged | 6 of 14 | 9 of 21 | 14 of 14 | 20 of 22 | 0 / 6 | 6 of 14 | 0 of 14 | 0 / 0 |

First-person word, on the first-person direction: all 12.2 %, top_tenth 0.7 %, bottom_tenth 59.9 %.

### Marker deletion: share of the gap to the marker-free mean that closes

| Dimension and pole | Sentences | Gap before | Closed by deletion | Closed by random words |
| --- | ---: | ---: | ---: | ---: |
| frame high | 200 | 0.0729 | 28 % | 1 % |
| first person high | 50 | 0.0458 | 5 % | -2 % |
| first person low | 200 | -0.0951 | 45 % | -4 % |
| inferred (provisional) high | 200 | 0.0436 | 35 % | -2 % |
| inferred (provisional) low | 82 | -0.0284 | 75 % | -11 % |
| general high | 200 | 0.0749 | 46 % | 11 % |
| general low | 200 | -0.0282 | 6 % | -19 % |
| prescriptive high | 200 | 0.1344 | 68 % | -2 % |
| hedged high | 200 | 0.0600 | 79 % | -7 % |

### Length, components and concentration, headline set

| Dimension | Explained by 20 components | Agreement left | Correlation with length | Top tenth in three documents | Bottom tenth | Top tenth marker-free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.875 | 0.189 | 0.459 | 48 % | 31 % | 74 % |
| first person | 0.720 | 0.081 | 0.498 | 52 % | 28 % | 100 % |
| inferred (provisional) | 0.759 | 0.051 | 0.125 | 27 % | 45 % | 98 % |
| general | 0.741 | 0.034 | 0.390 | 24 % | 36 % | 72 % |
| prescriptive | 0.715 | 0.176 | 0.174 | 40 % | 26 % | 82 % |
| hedged | 0.681 | 0.159 | 0.338 | 34 % | 31 % | 87 % |

### Precision of every marker family of lexicon 4

| Family | Dimension, pole | Read for lexicon | Right / wrong / unclear | Precision | Seed | Version 3: precision, then audit 3 of 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reporting_verbs | frame high | 3, unchanged | 24 / 4 / 2 | 0.80 | 1501 | 0.80, 9 to 12 |
| source_phrases | frame high | 3, unchanged | 22 / 8 / 0 | 0.73 | 1501 | 0.73, 9 to 12 |
| citations | frame high | 3, unchanged | 21 / 4 / 5 | 0.70 | 1501 | 0.70, 9 to 12 |
| quotations | frame high | 3, unchanged | 22 / 3 / 5 | 0.73 | 1501 | 0.73, 9 to 12 |
| others_stance | first person high | 4, narrowed | 23 / 2 / 5 | 0.77 | 1911 | 0.73, 7 |
| own_stance | first person low | 3, unchanged | 27 / 2 / 1 | 0.90 | 1502 | 0.90, 9 to 12 |
| inferential_connectives | inferred (provisional) high | 4, narrowed | 24 / 2 / 3 | 0.83 | 1911 | 0.80, 8 |
| epistemic_must | inferred (provisional) high | 3, unchanged | 16 / 3 / 2 | 0.76 | 1502 | 0.76, 9 to 12 |
| evidential_verbs | inferred (provisional) high | 4, narrowed | 23 / 4 / 3 | 0.77 | 1911 | 0.83, 6 |
| perception_record_verbs | inferred (provisional) low | 4, narrowed | 27 / 3 / 0 | 0.90 | 1911 | 0.73, 7 |
| bare_plural_subject | general high | 3, unchanged | 21 / 3 / 6 | 0.70 | 1502 | 0.70, 9 to 12 |
| indefinite_subject | general high | 3, unchanged | 23 / 3 / 4 | 0.77 | 1502 | 0.77, 9 to 12 |
| habitual_adverbs | general high | 3, unchanged | 25 / 4 / 1 | 0.83 | 1502 | 0.83, 9 to 12 |
| restrictive_when | general high | 3, unchanged | 21 / 3 / 6 | 0.70 | 1502 | 0.70, 9 to 12 |
| past_events | general low | 3, unchanged | 25 / 1 / 4 | 0.83 | 1501 | 0.83, 9 to 12 |
| single_occasions | general low | 3, unchanged | 28 / 1 / 1 | 0.93 | 1501 | 0.93, 9 to 12 |
| dates_times | general low | 3, unchanged | 25 / 3 / 2 | 0.83 | 1501 | 0.83, 9 to 12 |
| deontic_modals | prescriptive high | 4, narrowed | 25 / 3 / 2 | 0.83 | 1911 | 0.73, 7 |
| directive_phrases | prescriptive high | 3, unchanged | 23 / 6 / 1 | 0.77 | 1502 | 0.77, 9 to 12 |
| imperatives | prescriptive high | 3, unchanged | 27 / 2 / 1 | 0.90 | 1502 | 0.90, 9 to 12 |
| epistemic_adverbs | hedged high | 3, unchanged | 23 / 3 / 4 | 0.77 | 1502 | 0.77, 9 to 12 |
| appearance_verbs | hedged high | 3, unchanged | 27 / 1 / 2 | 0.90 | 1502 | 0.90, 9 to 12 |

### Topics of the writers

| Dimension, writer, generation | Asked | Kept | Pairs read, all dropped | No readable pair |
| --- | ---: | ---: | ---: | ---: |
| prescriptive, deepseek 1 | 72 | 72 | 0 | 0 |
| prescriptive, deepseek 2 | 72 | 72 | 0 | 0 |
| prescriptive, minimax 1 | 72 | 69 | 3 | 0 |
| prescriptive, minimax 2 | 72 | 66 | 6 | 0 |
| prescriptive, claude 1 | 72 | 70 | 2 | 0 |
| prescriptive, claude 2 | 72 | 72 | 0 | 0 |
| hedged, deepseek 1 | 72 | 72 | 0 | 0 |
| hedged, deepseek 2 | 72 | 71 | 1 | 0 |
| hedged, minimax 1 | 72 | 66 | 6 | 0 |
| hedged, minimax 2 | 72 | 69 | 3 | 0 |
| hedged, claude 1 | 72 | 71 | 1 | 0 |
| hedged, claude 2 | 72 | 70 | 2 | 0 |
| frame, deepseek 1 | 72 | 72 | 0 | 0 |
| frame, deepseek 2 | 72 | 72 | 0 | 0 |
| frame, minimax 1 | 72 | 72 | 0 | 0 |
| frame, minimax 2 | 72 | 72 | 0 | 0 |
| frame, claude 1 | 72 | 71 | 1 | 0 |
| frame, claude 2 | 72 | 72 | 0 | 0 |
| first person, deepseek 1 | 72 | 72 | 0 | 0 |
| first person, deepseek 2 | 72 | 71 | 1 | 0 |
| first person, minimax 1 | 72 | 72 | 0 | 0 |
| first person, minimax 2 | 72 | 72 | 0 | 0 |
| first person, claude 1 | 72 | 71 | 1 | 0 |
| first person, claude 2 | 72 | 72 | 0 | 0 |
| inferred (provisional), deepseek 1 | 72 | 72 | 0 | 0 |
| inferred (provisional), deepseek 2 | 72 | 71 | 1 | 0 |
| inferred (provisional), deepseek 3 | 72 | 71 | 1 | 0 |
| inferred (provisional), minimax 1 | 72 | 72 | 0 | 0 |
| inferred (provisional), minimax 2 | 72 | 72 | 0 | 0 |
| inferred (provisional), minimax 3 | 72 | 71 | 1 | 0 |
| inferred (provisional), claude 1 | 72 | 72 | 0 | 0 |
| inferred (provisional), claude 2 | 72 | 70 | 2 | 0 |
| inferred (provisional), claude 3 | 72 | 72 | 0 | 0 |
| general, deepseek 1 | 72 | 70 | 2 | 0 |
| general, deepseek 2 | 72 | 71 | 1 | 0 |
| general, minimax 1 | 72 | 72 | 0 | 0 |
| general, minimax 2 | 72 | 72 | 0 | 0 |
| general, claude 1 | 72 | 72 | 0 | 0 |
| general, claude 2 | 72 | 72 | 0 | 0 |

### Example groups: shown of candidates

| Dimension | both_high | both_low | disagree | free_high | free_low |
| --- | ---: | ---: | ---: | ---: | ---: |
| frame | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,375 | 5 of 3,235 |
| first person | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 3,629 | 5 of 3,053 |
| inferred (provisional) | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 3,493 | 5 of 3,370 |
| general | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,677 | 5 of 1,749 |
| prescriptive | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,824 | 5 of 3,477 |
| hedged | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 3,216 | 5 of 3,205 |

Stored vectors: 64 evenly spaced rows per unit type were embedded again in the run; the lowest cosine is 1.0 for all three.

## Deviations

1. Version-4 patterns were written after 45 hits of each of the five version-3 families had been seen (seed 1900, up to 45 a family). The
   patterns and the floor were committed before the one counted read (seed 1911). Small families overlap between the two samples:
   the counted read took 29 of 29 and 30 of 51 hits there, so it is not independent of the development read for them.
2. Audit 3 also names reference lines and titles counted as citations or quotations. These two families are unchanged, because the
   packet asks for the five that fell under the floor.
3. The blind labels were made in one pass by the LLM that wrote the code, on the first 260 characters of each sentence, with
   no group and no score shown. The group key is drawn again by the program after the labels are complete. There was no second reader.
4. Pairs are not embedded again: the stored pair vectors of runs r313 and ep15 are used and checked against their freezes.
5. `output/epistemic-corpus-v2/` also used a private boilerplate file; only its result, the frame, is hashed here.
6. Position in the document is not computed; that is EP-16. The templates and the directions from marker-free pairs of run ep15 were not repeated.
7. `results.json` may now compare unit types that its other figures do not cover. The checker and the tracked example changed together (EP-13 reads them).

**Freezes: one, with one run.** Seen before it: all figures of ep15 and audit 3 (version 1), the counts of version 2, the marker
hits above, and about 170 sentences read while the non-sentence filter was written. No score of a version-2 unit was
computed before the freeze. The 0.02 of the unit rule and the 0.5 values were not changed afterwards.

Run ep15 is reproduced from its own commit (4f219b8). This code does not read its layout any more.

Resources: CPU, 4 threads, 1,082 s. At most 8,192 unit vectors are held at once, beside 13,220 pair vectors and at most 400 vectors
of one deletion check. Per unit only numbers and the sentence ids are held. Peak memory was not measured.

## What this does not show

- That any score measures what its name says. Markers, pairs, labels and code are built by language models. No expert has judged a sentence.
- That frame is a dimension of its own. Its score correlates 0.665 with the first-person score (0.527 without length and document). Without failing
  directions its shape would be one-sided (high); that view does not decide.
- † Which unit is better. The unit is not decided: both deciding measures of the frozen rule name the sentence, but a window is marked
  when one of its sentences is, so unmarked neighbours dilute its score by construction, and a control for that leaves less than
  the rule asks for (audit 4). Over all units the plain agreement rises with the
  window, because more units are marked. Stability differs by dimension: for general the window of three is the steadier one.
- Much about rare poles: 51 sentences of another's stance, 83 observed, 324 own stance, 429 inferred. No or few documents hold 30.
- That the asserted, descriptive or unframed side is measured. These poles have no markers. The low labels of the blind
  reading are lenient there, since a plain sentence counts.
- † That a sentence with a high `prescriptive_descriptive` score prescribes something. The score is called obligation wording until pairs hold the modal
  in both poles (row EP-17).
- † How far the marker reads reach. They are single fast passes by the LLM that wrote the patterns, without a second reader; 17 of 22
  families were last read on the version-1 frame; 263 of the 382 hits of the evidential family are one wording (audit 4).
- Precise shares from 14 or 8 sentences a cell. The fall against audit 3 may come from the reader, the draw or the frame.
- That results hold without topic: 20 components explain 68 to 88 % of the direction scores, and the agreement left for general after components,
  length and document is 0.034.
- Anything on other embedding models, other languages, clauses, or an anchor that no model produced (EP-16).
