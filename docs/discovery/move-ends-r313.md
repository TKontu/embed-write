# SQ-05 · Section openings and closes

The frozen readings, audited (D-023 strong-model audit, 2026-12-12: passes with notes, 0 material, 634 values recomputed with 0 differences). Lines marked post hoc are the audit's, on the same 40 sections, and decide nothing.

- **Opening, reading (1), “sections open with moves of their own”**, on labels of language models, one section from each of 40 documents, no expert or operator judgment; the readers saw where the section starts and ends, so a pattern may be their expectation and not the text's.
- **Close, reading (3), “cannot tell at this size”**, on labels of language models, one section from each of 40 documents, no expert or operator judgment; the readers saw where the section starts and ends, so a pattern may be their expectation and not the text's. D alone among the deciding readers shows it. L clears the point floor, but its interval includes zero.

The descriptive naming rule selects no opening move for L, D or M, hence none for both deciding readers. For example, L labels 18 openings as orient, against a sum of within-section shares of 4.075. That reference falls below the required 5. Outside the clause: D's largest opening count is describe (20 against 13.190, under the factor of two), and orient opens 7 and 8 sections for D and M against 2.896 and 2.649, also under the floor of 5. L and D so differ in which label they give the opening. The rule also requires a count at least twice or at most half the reference and an absolute difference of at least 4. Names are descriptive. Under no pattern, the clause named a move in about 6% of the planner's invented data sets. No interval in the tables below lies wholly below zero.

## Gain at each end

E is the mean held-out gain in bits per section, over 40 sections in freeze order. Each section's end is scored against the mean over all its labelled frame sentences, including the end itself. Each move's log2 score compares its smoothed frequency at that end to its smoothed mean within-section share in the other 39 sections (0.5 per move). Readers remain separate. L is the local Qwen reader, D is DeepSeek, and M is MiniMax with thinking off. L and D decide.

| Reader | Labelled sentences | Opening E [95% interval] | Close E [95% interval] |
| --- | ---: | ---: | ---: |
| L | 925 | 1.086 [0.648, 1.490] | 0.249 [-0.020, 0.506] |
| D | 926 | 0.588 [0.355, 0.808] | 0.582 [0.249, 0.909] |
| M | 926 | 0.218 [-0.027, 0.457] | 0.400 [0.099, 0.694] |
| L–D agreement | 658 | 0.231 [-0.056, 0.519] | 0.289 [0.046, 0.524] |

The opening clears both bars for L and D. M and the L–D agreement series do not show the opening (their intervals include zero); both show the close. They stand beside. The agreement series' opening is the first sentence both readers label alike, which is not the section's first labelled sentence wherever they differ there. The agreement reader retains only the 658 jointly answered sentences with the same label, then forms its ends, shares and scores afresh. All four series retain all 40 sections. MV-20 supplied 926 sentences in reading order. L left 1/926 unanswered and D and M each left 0/926 unanswered. L's unanswered sentence is the last of its section, so L's close there is the sentence before it. Each reader drops unanswered sentences before selecting either end and keeps `other` as a ninth move.

Intervals use 2,000 resamples of section gains with a fresh NumPy generator seeded 20261217 per end and reader, and linearly interpolated 2.5th and 97.5th percentiles. Scores stay fixed. A figure is shown when its unrounded E reaches 0.20 and its lower limit exceeds zero. If it is not shown and its upper limit is below 0.40, a pattern of that size is ruled out by the row. The displayed values are rounded.

## Figures beside the readings

Replacing each endpoint with the mean score of its first or last two labelled sentences, using the same fitted scores, gives the following section means in bits.

| Reader | Labelled sentences | First two E [95% interval] | Last two E [95% interval] |
| --- | ---: | ---: | ---: |
| L | 925 | 0.576 [0.267, 0.869] | 0.174 [0.007, 0.338] |
| D | 926 | 0.363 [0.145, 0.578] | 0.259 [0.038, 0.467] |
| M | 926 | 0.169 [-0.011, 0.343] | 0.222 [0.020, 0.409] |
| L–D agreement | 658 | 0.131 [-0.050, 0.310] | 0.194 [0.028, 0.359] |

Each cell below gives the opening count, closing count and sum of within-section shares, in that order. Each of the three quantities sums to 40 down a column before rounding.

| Move | L (open / close / shares) | D | M | L–D agreement |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 2 / 3 / 1.684 | 1 / 4 / 1.347 | 1 / 4 / 1.716 | 1 / 3 / 1.454 |
| orient | 18 / 5 / 4.075 | 7 / 6 / 2.896 | 8 / 5 / 2.649 | 10 / 5 / 3.364 |
| describe | 10 / 5 / 10.972 | 20 / 5 / 13.190 | 12 / 5 / 10.525 | 15 / 5 / 12.614 |
| explain | 0 / 1 / 2.759 | 0 / 3 / 4.283 | 2 / 4 / 5.240 | 1 / 2 / 3.217 |
| report | 4 / 4 / 7.214 | 6 / 4 / 7.962 | 12 / 5 / 10.882 | 4 / 6 / 7.996 |
| support | 1 / 7 / 3.999 | 1 / 4 / 2.534 | 1 / 5 / 1.782 | 2 / 4 / 3.150 |
| qualify | 0 / 2 / 2.417 | 0 / 1 / 2.317 | 0 / 2 / 1.511 | 1 / 2 / 1.976 |
| conclude | 5 / 13 / 6.822 | 5 / 13 / 5.325 | 3 / 10 / 5.157 | 6 / 13 / 6.229 |
| other | 0 / 0 / 0.058 | 0 / 0 / 0.146 | 1 / 0 / 0.538 | 0 / 0 / 0.000 |

The first-section subgroup is omitted. MV-20's freeze holds a document and section key for each draw. The section key identifies a heading and its occurrence, without giving its ordinal in the document. The zone data holds a section index, but the row ties the subgroup to the freeze. Post hoc: only 3 of the 40 are their document's first section, among the sections that hold frame sentences.

## Interpretation and limits

- These are LLM-built labels. All readers saw which sentences came first and last. The opening pattern could reflect what the readers expect at an opening. The frozen consequence of (1) is one new frozen row using displays that hide the ends before anyone builds on the pattern. MV-22's operator clause still takes precedence.
- Only frame sentences carry labels. The first labelled frame sentence can follow unlabelled text. A section divided into subsections can begin with text under its own heading only. With one to three labelled sentences the two ends nearly coincide.
- The draw pools kinds of document and uses one section per document. A drift in moves over the whole section can appear at both ends. This test cannot distinguish such drift from a habit confined to an endpoint. Post hoc, the opening's score stands out at the first sentence only (L 1.09, then 0.07 and 0.20; D 0.59, then 0.14 and -0.06), and L's size rests on one move: with the sentences labelled orient taken out, the next one then first, L is no longer shown at 0.151 [-0.098, 0.372], while D still is at 0.377 [0.136, 0.585].
- SQ-04's post hoc observations prompted this third question on the same 40 sections. The two ends are read alongside each other, with no correction for repeated questions or for the two ends. Under no pattern, each end reached (1) in about 2% of the planner's invented data sets, or about 4% for either end. The present figures describe this draw.
- Keeping scores fixed during resampling narrows the intervals. With no pattern, lower limits exceeded zero in 5–10% of the reviewer's invented data sets, against nominal 2.5%. The point floor is part of the frozen rule.

## Run evidence

R313/A234 used SQ-03's checked label loader and the row frozen on main at `876edce`. The three MV-20 input checksums matched, the population and unanswered shares rebuilt in freeze order, and the tracked records examined contained no previous figure of which move stands first or last. One offline run at clean commit `0b398108ef0b42a96ebc76dd56700b149875c87b` exited 0 on lease `393339b3b0` (cpu:4). OpenBLAS, OMP and MKL thread caps were each 4. NumPy was 2.5.5. No restart or new model request occurred.

The CLI is its own caller and is unwired by design until the row that follows the reading. The choices fixed in the module before the run were the same percentile intervals for the two-sentence and agreement figures, exact rational shares for inclusive naming, shared names marked with each reader's direction retained, and stopping on a reader with no labelled sections. A single retained section uses the half-counts alone for training. The freeze's lack of a document ordinal was checked before the run.

Private output and SHA-256 digests:

```
/work/embed-write/output/moves/sq05-r313/results.json
results.json=5c69917b28f91a73df4b6f74630f8dbe5dc720c805c28d8da82ce52e879e882c
experiments/move_ends.py=2ceb27d7b704bf5d20baa02d226427ccef5583be85930671d4574c083f294d1d
```
