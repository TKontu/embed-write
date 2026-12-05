# Outside anchor for the epistemic dimensions (R313/A18, EP-16): numbers only

LLM-built by the executor (Claude); nobody has checked it. It gives no verdict on G-01 or G-02 and proposes
no threshold for either. No corpus text is in this file.

**Edited after anchor audit 1 (R313/A20, EP-19).** Changed wording is marked "(after the audit)". No table and no
figure of the frozen run was changed. Figures called "the audit's" come from `epistemic-dims-audit-log.md`, anchor audit 1.

**Edited again after anchor audit 2 (R313/A23, EP-20).** That wording is marked "(after audit 2)". Again no table and no figure changed.

**Edited a third time after anchor audit 3 (R313/A26, EP-23).** That wording is marked "(after audit 3)", its figures are that audit's. Again
no table and no figure changed.

## Result

- **Position: prescriptive follows it as expected.** Sentences later in a document score more prescriptive:
  mean Spearman 0.122 (0.085 to 0.154), the expected sign in 56 of 64 documents, 0.118 and 55 of 64 with
  length removed, and no one of 200 random directions is as far from 0. It is a small effect. It is clear in
  computing, engineering and top10, rests on 5 documents in essays, is weaker in social-science, and is absent
  in biology and physics. (After the audit) The trend is between sections, not inside them: the audit's figures are 0.262
  for the mean score per heading and 0.033 inside a heading. (After audit 2) Random directions are a weak floor here: by audit
  1 the second within-document component follows position by -0.128, as far as prescriptive, and all five directions
  lean on it; without it prescriptive keeps 0.074 (50 of 64 documents).
- **Position: hedged shows a very small trend that nobody predicted.** 0.041 (0.014 to 0.068), positive in 39
  of 64 documents. 14.5 % of random directions are as far from 0, so it says little about hedging. Among the
  areas only engineering shows it.
- **Support: neither headline score goes with the author's marks.** With the marks taken out of the text, the
  matched AUC is 0.480 (0.444 to 0.514) for hedged and 0.488 (0.464 to 0.509) for prescriptive; 0.5 is no
  relation. The other three dimensions also include 0.5.
- **Whether a dimension helps cannot be told from the whole label** (after the audit; narrowed after audit 2). The headline scores change the
  held-out AUC of the baseline from 0.609 to 0.604: gain -0.005 (-0.010 to -0.001), and do no better than random
  directions or marker scores, so the frozen rule is not met. But a probe trained on the marks themselves does not
  meet it either (the audit's figures: matched AUC 0.598, gain +0.024, -0.009 to 0.065). The "no" is a limit of
  the label and no finding about the scores. The tracked ceiling is in `epistemic-support-r313.md`. (After audit 2) This
  holds for the whole label: citations, notes and pointers together. (After audit 3) Whether citation and
  note marks alone can show a gain is not decided: a regularised probe passes the rule on one fold split (gain 0.039) and on 5 of
  8 others (0.019 to 0.034), and sixteen surface cues of the masked text, with no model in them, gain as much: 0.042 (0.017 to
  0.066). Hedged gains -0.004 (-0.007 to -0.001) and prescriptive 0.001 (-0.002 to 0.005): no gain in predicting citation
  and note marks in these 22 documents, and no statement about support, the critic or other directions. For attributed,
  general, inferred and the headline scores together it is not decided. The fold-seed table is in `epistemic-support-r313.md`.
- **A score that does not meet the rule may still hold something** (after audit 3). A single score meets it only if it is about as good
  as the probe trained on the marks: the label's own direction gains 0.017 and fails.

An unmarked sentence is not proof of an unsupported claim. None of the support figures is critic performance.

## What is outside, and what is LLM-built

| Part | Source |
| --- | --- |
| Where a sentence stands in its document | Outside: the document itself (body sentences of frame version 2) |
| Whether a sentence carries a citation, note or pointer | Outside: the author. Found by rules that the executor wrote |
| Contrast pairs, directions, marker lists | LLM-built (pair set r313) |
| Embedding | BAAI/bge-m3, local |
| Precision read of the marks | LLM evaluator (Claude, the executor), not expert; one reader, one pass |
| Expected direction, matching and the "helps" rule | LLM-built, frozen before any score |

## Expectation, written before any position figure

- **hedged_asserted:** none expected. Writers hedge both where they introduce a problem and where they discuss results, and least in the method and the record of events between. That is a U, not a slope, so no sign is expected.
- **prescriptive_descriptive:** later. Reports and papers first describe the matter and the method, then the findings, and put recommendations, implications and duties near the end. Against it: summaries with recommendations at the start, and standards or handbooks that prescribe throughout.

The executor had not read the position tables of the r312 or r313 record, nor any other position figure, when
it wrote this. It had read the audit log (without three lines that name position) and the r313 record down to its AUC
tables. The expectation rests on general knowledge of how reports are written. It is in the code of the first commit and in the freeze.

## Freeze

There was **one freeze**, 2026-12-04T20:49:35+0000, SHA-256 of `freeze.json`
`ccd66a28bc8d7929bdbbf77fc7222d67bd9f85e29ee809f24d727b6ab4694219`. Seen before it: the mark rules' output on
corpus sentences (the rules were written while reading them), counts of marks and samples, the width of the
coin interval, and the 100 sentences of the read. Not seen before it: any direction score on version-2
sentences. Nothing was changed after it. The module with the precision floor (0.80) was
committed at 2026-12-04T20:48:01+00:00, before the read. That commit is now b666449: it was rewritten before the
push, with the module unchanged, to replace two section numbers in the test by invented ones.

Checked by `freeze`: the vector mark is complete and names the hash of the units, of the vectors and of the
model files; 40,859 rows equal 40,859 units, all finite and of unit length; 64 evenly spaced rows embedded
again match (lowest cosine 1.000000). Checked by hand first: the pair vectors and tracked
pairs equal the r313 freeze.

Memory: texts are streamed. At most 8,192 corpus vectors are held at once, beside the 9,354 pair vectors.
Scores are held as numbers (40,859 rows, 205 directions). The run embedded 5,277 masked texts on 3 threads.

(After audit 2) Marker scores in this run are those of lexicon version 2: the code named no version and took the default.

## Definitions as frozen

- **caution:** An unmarked sentence is not proof of an unsupported claim: it may state common knowledge, the writer's own finding, or rest on a mark in a neighbouring sentence. The support figures say how well a score goes with the author's marks. They are not critic performance.
- **sentences:** The version-2 sentence units. Of exact duplicates (same text after joining white space) only the first in file order is used.
- **score:** Projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension. Positive is the high pole. Position uses the stored vectors; support uses new vectors of the masked texts.
- **position:** Place in the document: the frame's pos (0 is the first kept body sentence). Per document with at least 30 sentences: Spearman of score with pos. Figure: the mean over documents, each counted once. Interval: 95 % percentile bootstrap of documents, 1000 draws. Null: in every document the scores are shifted circularly by a random offset, 1000 draws, so neighbours stay together; p is the two-sided share of draws at least as far from 0. Random floor: share of random directions at least as far from 0.
- **without_length:** The same after least squares of the score on log word count inside each document, with its own slope.
- **position_reading:** A trend is found when, before and after removing length, the interval excludes 0, the shift p is below 0.05 and the sign is the same. Then: as expected, opposite to the expectation, or (nothing expected) trend, none was expected. Otherwise: no trend found.
- **marks:** Six families by rule: footnote_punct (number after closing punctuation), footnote_word (number glued to a word, or a lone superscript), citation_number ([3, 5]), citation_year ((Name, 1999)), pointer_paren ((see Table 2)), pointer_phrase (", as shown in Table 2"). Only marks that can be taken out and leave a whole sentence count.
- **label:** Supported: at least one mark, and nothing that looks like a mark is left after masking. Plain: no mark and nothing that looks like one. Excluded from both: a mark that is part of the sentence ("Table 3 shows", "Name (1999) says"), a mark of a dropped family, or fewer than 4 words after masking.
- **read:** 100 seeded marked sentences, the families in turn, read by an LLM evaluator (not expert). ok: the mark is a real citation, note or pointer that the author attached to this sentence, it is gone from the masked text, and the rest is intact. A family is dropped when its share of ok is below 0.8, or when fewer than 10 (but some) could be read.
- **masking:** The marks are removed and spacing and punctuation are tidied. Plain sentences go through the same function, and the masked texts of both are embedded again.
- **matching:** Per document at most 60 seeded supported sentences, in seeded order. Each takes the closest free plain sentence of the same document with a log word count (masked) within 0.2 and a pos within 0.1; distance is the sum of both, each divided by its limit. No sentence is used twice. Without one it is unmatched.
- **support:** Matched AUC: share of matched pairs in which the supported sentence scores higher, ties half. 0.5 is no relation. Interval: document bootstrap. Areas and families with at least 30 pairs.
- **stop:** The support part and the prediction stop with counts only when the interval is not narrower than 0.1 AUC: first for fair coins on the matched pairs (mean of 20), before anything is embedded; then for any headline dimension.
- **natural_sample:** For the prediction: documents with at least 10 supported sentences; of each, at most 200 seeded sentences, supported or plain as they come, not matched.
- **prediction:** Ridge logistic regression (penalty 1.0, standardised on the training part), 10 folds of whole documents. baseline: log word count, pos, pos squared, area. headline: baseline and the headline scores. random: baseline and as many random directions, mean of 20 seeds. markers: baseline and the marker scores M of the headline dimensions on the masked text. AUC pooled over all held-out sentences; within: only pairs of one document. Intervals: document bootstrap of the held-out predictions, the same draws for every model.
- **helps:** The headline dimensions help when the pooled gain over the baseline is at least 0.02, the intervals of the pooled gains over baseline, random and markers are all above 0, and the interval of the gain over the baseline within documents is above 0.

## Tables

64 of the 65 documents have at least 30 sentences and count for position. Intervals are 95 % document
bootstraps. Some areas hold only 5 to 12 documents, so their intervals are rough.

### Mark precision (LLM evaluator, not expert)

| Family | Read | Ok | Dropped |
| --- | --- | --- | --- |
| footnote_punct | 17 | 17 | no |
| footnote_word | 17 | 14 | no |
| citation_number | 17 | 17 | no |
| citation_year | 17 | 17 | no |
| pointer_paren | 16 | 15 | no |
| pointer_phrase | 16 | 14 | no |

### Marks and samples per area

| Count | biology | computing | engineering | essays | physics | social-science | top10 | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| documents | 7 | 12 | 10 | 5 | 9 | 12 | 10 | 65 |
| sentences | 1,385 | 4,489 | 19,681 | 586 | 2,044 | 4,504 | 8,141 | 40,830 |
| supported | 24 | 94 | 1,652 | 3 | 22 | 214 | 391 | 2,400 |
| plain | 1,296 | 4,192 | 16,728 | 567 | 1,990 | 3,896 | 7,509 | 36,178 |
| excluded | 65 | 203 | 1,301 | 16 | 32 | 394 | 241 | 2,252 |
| pairs | 23 | 90 | 399 | 3 | 19 | 152 | 105 | 791 |
| natural | 200 | 738 | 1,600 | 0 | 0 | 903 | 671 | 4,112 |
| footnote punct | 3 | 22 | 1,020 | 0 | 3 | 130 | 227 | 1,405 |
| footnote word | 1 | 6 | 149 | 0 | 1 | 6 | 2 | 165 |
| citation number | 0 | 49 | 15 | 3 | 9 | 49 | 22 | 147 |
| citation year | 11 | 3 | 169 | 0 | 1 | 21 | 0 | 205 |
| pointer paren | 6 | 13 | 267 | 0 | 5 | 9 | 138 | 438 |
| pointer phrase | 3 | 1 | 91 | 0 | 3 | 2 | 7 | 107 |

### Position: mean over documents of Spearman(score, place)

| Dimension | Status | Score | Mean (95 %) | Shift null | p | Documents above 0 | Random directions as far | Expected | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hedged_asserted | headline | raw | 0.041 (0.014 to 0.068) | -0.028 to 0.026 | 0.003 | 39 of 64 | 0.145 | none | trend, none was expected |
| hedged_asserted | headline | without length | 0.032 (0.004 to 0.062) | -0.030 to 0.026 | 0.028 | 38 of 64 |  | none | trend, none was expected |
| prescriptive_descriptive | headline | raw | 0.122 (0.085 to 0.154) | -0.035 to 0.035 | 0.001 | 56 of 64 | 0.000 | later | as expected |
| prescriptive_descriptive | headline | without length | 0.118 (0.082 to 0.151) | -0.035 to 0.033 | 0.001 | 55 of 64 |  | later | as expected |
| attributed_own | not yet distinct (audit 2) | raw | 0.009 (-0.025 to 0.045) | -0.033 to 0.031 | 0.575 | 32 of 64 | 0.750 | none | no trend found |
| attributed_own | not yet distinct (audit 2) | without length | -0.006 (-0.044 to 0.033) | -0.034 to 0.034 | 0.747 | 27 of 64 |  | none | no trend found |
| general_particular | not yet distinct (audit 2) | raw | 0.081 (0.041 to 0.122) | -0.034 to 0.036 | 0.001 | 45 of 64 | 0.000 | none | trend, none was expected |
| general_particular | not yet distinct (audit 2) | without length | 0.065 (0.025 to 0.108) | -0.036 to 0.036 | 0.001 | 39 of 64 |  | none | trend, none was expected |
| inferred_observed | not yet distinct (audit 2) | raw | 0.088 (0.053 to 0.123) | -0.033 to 0.033 | 0.001 | 45 of 64 | 0.000 | none | trend, none was expected |
| inferred_observed | not yet distinct (audit 2) | without length | 0.080 (0.046 to 0.114) | -0.032 to 0.033 | 0.001 | 46 of 64 |  | none | trend, none was expected |

### Position per area: mean (95 %), shift p, documents above 0

| Dimension | Score | biology | computing | engineering | essays | physics | social-science | top10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hedged_asserted | raw | -0.031 (-0.113 to 0.061), p 0.501, 2 of 6 | 0.040 (-0.024 to 0.106), p 0.246, 9 of 12 | 0.117 (0.053 to 0.183), p 0.002, 8 of 10 | 0.062 (-0.008 to 0.120), p 0.355, 4 of 5 | 0.073 (-0.012 to 0.154), p 0.071, 6 of 9 | 0.009 (-0.022 to 0.051), p 0.723, 5 of 12 | 0.007 (-0.072 to 0.083), p 0.845, 5 of 10 |
| hedged_asserted | without length | -0.042 (-0.137 to 0.057), p 0.416, 1 of 6 | 0.037 (-0.022 to 0.095), p 0.273, 9 of 12 | 0.096 (0.041 to 0.151), p 0.006, 8 of 10 | 0.060 (-0.034 to 0.146), p 0.329, 3 of 5 | 0.071 (-0.024 to 0.160), p 0.097, 6 of 9 | -0.003 (-0.038 to 0.038), p 0.911, 5 of 12 | -0.000 (-0.090 to 0.087), p 0.982, 6 of 10 |
| prescriptive_descriptive | raw | 0.024 (-0.003 to 0.051), p 0.651, 4 of 6 | 0.162 (0.107 to 0.218), p 0.001, 12 of 12 | 0.233 (0.163 to 0.310), p 0.001, 10 of 10 | 0.154 (0.057 to 0.275), p 0.039, 5 of 5 | -0.002 (-0.114 to 0.094), p 0.968, 6 of 9 | 0.082 (0.001 to 0.162), p 0.019, 9 of 12 | 0.164 (0.112 to 0.219), p 0.001, 10 of 10 |
| prescriptive_descriptive | without length | 0.006 (-0.026 to 0.034), p 0.920, 3 of 6 | 0.167 (0.105 to 0.232), p 0.001, 12 of 12 | 0.217 (0.153 to 0.295), p 0.001, 10 of 10 | 0.152 (0.058 to 0.266), p 0.042, 5 of 5 | -0.002 (-0.113 to 0.094), p 0.954, 6 of 9 | 0.078 (-0.004 to 0.156), p 0.028, 9 of 12 | 0.167 (0.116 to 0.219), p 0.001, 10 of 10 |
| attributed_own | raw | 0.037 (-0.053 to 0.133), p 0.602, 4 of 6 | -0.024 (-0.081 to 0.032), p 0.470, 4 of 12 | 0.090 (0.018 to 0.159), p 0.020, 7 of 10 | -0.013 (-0.075 to 0.067), p 0.881, 2 of 5 | -0.043 (-0.176 to 0.086), p 0.462, 4 of 9 | 0.014 (-0.045 to 0.083), p 0.725, 7 of 12 | 0.003 (-0.073 to 0.090), p 0.934, 4 of 10 |
| attributed_own | without length | 0.019 (-0.088 to 0.124), p 0.807, 3 of 6 | -0.029 (-0.089 to 0.037), p 0.390, 4 of 12 | 0.066 (-0.022 to 0.155), p 0.103, 7 of 10 | -0.037 (-0.092 to 0.042), p 0.594, 1 of 5 | -0.054 (-0.198 to 0.095), p 0.412, 3 of 9 | -0.014 (-0.080 to 0.068), p 0.730, 5 of 12 | 0.005 (-0.079 to 0.092), p 0.917, 4 of 10 |
| general_particular | raw | 0.131 (0.034 to 0.212), p 0.030, 5 of 6 | -0.029 (-0.122 to 0.065), p 0.452, 5 of 12 | 0.256 (0.200 to 0.308), p 0.001, 10 of 10 | 0.102 (-0.044 to 0.288), p 0.098, 3 of 5 | -0.009 (-0.089 to 0.053), p 0.779, 5 of 9 | 0.044 (-0.038 to 0.159), p 0.330, 8 of 12 | 0.123 (0.051 to 0.213), p 0.006, 9 of 10 |
| general_particular | without length | 0.095 (0.024 to 0.144), p 0.098, 5 of 6 | -0.040 (-0.122 to 0.046), p 0.282, 5 of 12 | 0.231 (0.155 to 0.299), p 0.001, 9 of 10 | 0.075 (-0.070 to 0.245), p 0.246, 4 of 5 | -0.022 (-0.097 to 0.042), p 0.535, 2 of 9 | 0.018 (-0.078 to 0.142), p 0.722, 5 of 12 | 0.138 (0.062 to 0.243), p 0.002, 9 of 10 |
| inferred_observed | raw | 0.037 (-0.096 to 0.215), p 0.589, 2 of 6 | 0.116 (0.043 to 0.180), p 0.005, 9 of 12 | 0.150 (0.072 to 0.229), p 0.002, 9 of 10 | 0.206 (0.036 to 0.386), p 0.003, 4 of 5 | 0.074 (-0.032 to 0.189), p 0.147, 6 of 9 | 0.008 (-0.042 to 0.053), p 0.805, 7 of 12 | 0.073 (-0.004 to 0.144), p 0.089, 8 of 10 |
| inferred_observed | without length | 0.015 (-0.121 to 0.186), p 0.794, 2 of 6 | 0.121 (0.060 to 0.179), p 0.003, 11 of 12 | 0.133 (0.062 to 0.198), p 0.003, 9 of 10 | 0.204 (0.035 to 0.385), p 0.003, 4 of 5 | 0.068 (-0.039 to 0.180), p 0.200, 6 of 9 | -0.008 (-0.050 to 0.033), p 0.802, 6 of 12 | 0.073 (-0.012 to 0.146), p 0.114, 8 of 10 |

### Mean z score per fifth of the document (descriptive)

| Dimension | First | Second | Third | Fourth | Last |
| --- | --- | --- | --- | --- | --- |
| hedged_asserted | -0.057 | -0.113 | -0.102 | -0.043 | 0.057 |
| prescriptive_descriptive | -0.255 | -0.180 | -0.097 | -0.020 | 0.122 |
| attributed_own | -0.266 | -0.390 | -0.371 | -0.312 | -0.254 |
| general_particular | 0.188 | 0.170 | 0.264 | 0.305 | 0.370 |
| inferred_observed | 0.158 | 0.248 | 0.274 | 0.337 | 0.387 |

### Support: matched AUC, marks removed from the text

**An unmarked sentence is not proof of an unsupported claim. This is not critic performance.**

| Dimension | Status | AUC (95 %) | Pairs | Documents | Documents above 0.5 (5 or more pairs) | Random directions as far |
| --- | --- | --- | --- | --- | --- | --- |
| hedged_asserted | headline | 0.480 (0.444 to 0.514) | 791 | 45 | 10 of 28 | 0.405 |
| prescriptive_descriptive | headline | 0.488 (0.464 to 0.509) | 791 | 45 | 7 of 28 | 0.615 |
| attributed_own | not yet distinct (audit 2) | 0.531 (0.491 to 0.572) | 791 | 45 | 16 of 28 | 0.180 |
| general_particular | not yet distinct (audit 2) | 0.470 (0.432 to 0.503) | 791 | 45 | 8 of 28 | 0.195 |
| inferred_observed | not yet distinct (audit 2) | 0.479 (0.449 to 0.513) | 791 | 45 | 8 of 28 | 0.365 |

### Support per area and mark family

**An unmarked sentence is not proof of an unsupported claim. This is not critic performance.**

| Group | Pairs | Documents | hedged_asserted | prescriptive_descriptive | attributed_own | general_particular | inferred_observed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| computing | 90 | 9 | 0.444 (0.310 to 0.576) | 0.478 (0.349 to 0.545) | 0.578 (0.512 to 0.651) | 0.422 (0.357 to 0.551) | 0.433 (0.390 to 0.500) |
| engineering | 399 | 8 | 0.489 (0.440 to 0.543) | 0.491 (0.460 to 0.515) | 0.516 (0.452 to 0.585) | 0.496 (0.446 to 0.547) | 0.496 (0.457 to 0.538) |
| social-science | 152 | 11 | 0.454 (0.393 to 0.503) | 0.487 (0.407 to 0.534) | 0.539 (0.466 to 0.621) | 0.434 (0.333 to 0.520) | 0.507 (0.450 to 0.578) |
| top10 | 105 | 6 | 0.514 (0.484 to 0.625) | 0.486 (0.444 to 0.512) | 0.505 (0.429 to 0.543) | 0.457 (0.432 to 0.510) | 0.457 (0.400 to 0.633) |
| footnote_punct | 360 | 20 | 0.475 (0.425 to 0.527) | 0.506 (0.476 to 0.534) | 0.508 (0.455 to 0.568) | 0.469 (0.421 to 0.522) | 0.492 (0.450 to 0.528) |
| footnote_word | 41 | 16 | 0.317 (0.175 to 0.472) | 0.439 (0.340 to 0.579) | 0.537 (0.353 to 0.714) | 0.415 (0.250 to 0.553) | 0.512 (0.414 to 0.625) |
| citation_number | 134 | 16 | 0.448 (0.383 to 0.503) | 0.448 (0.362 to 0.520) | 0.612 (0.545 to 0.675) | 0.448 (0.376 to 0.512) | 0.448 (0.370 to 0.519) |
| citation_year | 67 | 11 | 0.537 (0.321 to 0.662) | 0.507 (0.410 to 0.577) | 0.507 (0.422 to 0.615) | 0.463 (0.333 to 0.564) | 0.537 (0.400 to 0.633) |
| pointer_paren | 162 | 26 | 0.543 (0.465 to 0.616) | 0.463 (0.404 to 0.521) | 0.506 (0.397 to 0.581) | 0.500 (0.449 to 0.566) | 0.432 (0.370 to 0.497) |
| pointer_phrase | 44 | 12 | 0.386 (0.286 to 0.533) | 0.591 (0.500 to 0.722) | 0.523 (0.333 to 0.591) | 0.477 (0.263 to 0.561) | 0.477 (0.403 to 0.652) |

### Prediction of the author's mark, whole documents held out

**An unmarked sentence is not proof of an unsupported claim. This is not critic performance.**

4,112 sentences, 334 supported, 22 documents. Helps by the frozen rule: no. Random seeds beaten: 5 of 20.

| Model | AUC (95 %) | Within documents (95 %) |
| --- | --- | --- |
| baseline | 0.609 (0.547 to 0.662) | 0.601 (0.553 to 0.647) |
| headline | 0.604 (0.541 to 0.657) | 0.599 (0.551 to 0.643) |
| random | 0.609 (0.549 to 0.660) | 0.599 (0.554 to 0.643) |
| markers | 0.607 (0.544 to 0.659) | 0.597 (0.549 to 0.642) |

| Gain of headline over | AUC (95 %) | Within documents (95 %) |
| --- | --- | --- |
| baseline | -0.005 (-0.010 to -0.001) | -0.002 (-0.005 to 0.000) |
| random | -0.006 (-0.011 to -0.002) | -0.001 (-0.006 to 0.003) |
| markers | -0.003 (-0.007 to 0.002) | 0.001 (-0.003 to 0.005) |

## Reading the figures

- The frozen size condition was met: 791 matched pairs from 45 documents, widths 0.070 (hedged) and 0.045
  (prescriptive), both under 0.10. An effect larger than about 0.06 AUC for hedged, or 0.04 for
  prescriptive, is outside these intervals; a smaller one is not excluded.
- The baseline alone (length, position, area) reaches 0.609. There is something to predict, but not much. (After the
  audit) It is mostly length: the audit's figures are 0.596 for length alone, 0.423 for position and 0.496 for area.
- The single cells that leave 0.5 are few among 50 (for example attributed at numbered citations, 0.612, and
  hedged at notes glued to a word, 0.317 on 41 pairs). They were not predicted and are not corrected for the
  number of cells, so they are leads at most. (After audit 3) The one for attributed is withdrawn: for citation and note
  marks it adds 0.001 (-0.011 to 0.012) to surface cues of the text.
- (After audit 2) The masking makes errors (audit 1, minor finding 4): of 60 marks read 58 are real; 2 are false and delete a number
  of the content, 1 leaves a note number and 3 change punctuation. About 5 of 60 sentences in each group are fragments
  or garbled.
- General and inferred also rise with position. Both are marked not yet distinct (audit 2).

## Deviations

- There is a third subcommand, `read-sample`, because the read must come before the freeze, which drops families.
- The run was stopped once by the executor's own time limit, after 2,816 of 5,277 texts and before any result
  was written. It was started again with the same freeze and went on from there.
- The mark rules were written while looking at corpus sentences drawn with other seeds. Some may also be in
  the read of 100, so the precision is not a held-out figure. The reader is also the author of the rules.
- The prediction uses its own sample, at the natural rate of marks: in the matched sample length and position
  are equal by design and the baseline would have nothing to work with.

## What this does not show

- That an unmarked sentence lacks support, or that a marked one is well supported.
- Anything about sentences whose mark is part of the sentence ("Table 3 shows"): 2,252 sentences are in
  neither group (this, a leftover that looks like a mark, or fewer than 4 words).
- Marks that conversion destroyed, or forms the rules do not know. Such sentences count as plain, which pulls the
  AUC towards 0.5. The read measured precision only; recall was not measured.
- A balanced corpus. 1,652 of 2,400 supported sentences are in engineering; essays and physics have almost
  none. The prediction rests on 22 documents with 334 supported sentences.
- That prescriptive measures prescription. The position trend shows that the score follows a fact outside the
  models in the expected direction, not that nothing else in the late sections causes it.
- Other unit types, another embedding model, or directions from other pairs.

## Command for the later run on new pairs

(After the audit) Every run needs a new freeze, made at the commit of that run: `run` refuses when a code file differs
from the freeze, so the freeze of this run cannot be used at a later commit. Another pair set needs its own
`--headline` and `--expect`; the defaults in the code are those of the r313 pairs.

Otherwise only the arguments change. `--pairs` is a directory with one `<dimension>.jsonl` per dimension (`pole_high`,
`pole_low`); `--pair-index` is the JSON with `keys` (SHA-256 of each text, in row order). The vector mark lies
beside `--vectors` with the suffix `.json`. With the same frame and code rules the read of 100 can be used again.

```sh
R=/work/embed-write/output; NEW=$R/epistemic-dims/anchor-NEW; PAIRS=$R/epistemic-dims/NEWRUN
IN="--frame $R/epistemic-corpus-v2/frame.jsonl --units $R/epistemic-corpus-v2/units/units-sentence.jsonl
  --vectors $R/epistemic-dims/v2-vectors/vectors-sentence.npy --pairs experiments/data/epistemic_contrast/NEWSET
  --pair-vectors $PAIRS/pair-vectors.npy --pair-index $PAIRS/pair-vectors.json
  --model-dir $HOME/.cache/embed-write/models/bge-m3"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
python -m experiments.epistemic_anchor freeze --out $NEW $IN \
  --verdicts $R/epistemic-dims/anchor-r313/verdicts.jsonl \
  --lexicon N --headline hedged_asserted prescriptive_descriptive --other-note "not yet distinct (audit N)"
python -m experiments.epistemic_anchor run --out $NEW
```

(After audit 2) `--lexicon` is required: the version of the marker lexicon that belongs to the directions. `freeze` stores it with a
hash of its families and refuses a headline dimension without a marker score in that version; `run` uses it and refuses
a freeze without one. So the freeze of this run (made before the version was a setting, scored with version 2) is refused.
(After audit 3) The freeze also
holds the list of surface cues, which are a rival in the prediction, so a freeze made before EP-23 is refused as well.
The exact commands for the EP-17 directions stand at the end of `epistemic-support-r313.md`.

Other headline dimensions: name them in `--headline` and give `--expect FILE`, a JSON object
`{dimension: {"direction": "later" | "earlier" | "none", "reason": "..."}}`. For another frame, run
`read-sample --out $NEW $IN` first and answer its sentences. `masked-vectors.npy` and `masked-vectors.json` can be
copied to the new directory; they are used only if the texts and the model are the same.

This run used the arguments above with `--pairs experiments/data/epistemic_contrast/r313`, the pair vectors in
`epistemic-dims/r313/` and `--out` `epistemic-dims/anchor-r313/`.

## Proposal for the rest of EP-05

Lines 1, 2 and 5 were reworded after the audit, lines 1, 3 and 5 after audit 2, lines 1, 4, 5 and 6 after audit 3.

1. This run neither admits nor excludes the hedged or prescriptive score for the flag rule: it cannot be told from the whole label.
   For both there is no gain in predicting citation and note marks in these 22 documents; that does not exclude them either.
2. A missing mark is no flag rule by itself: by the audit's count about 92 % of the sentences in documents that use
   marks carry none. The marks can be one input of a rule, not the rule.
3. Marks within two sentences were tested since (EP-19) and tell nothing. By audit 2's count a nearby mark does not explain
   most unmarked sentences. Marks in the same paragraph stay untested: the paragraphs could not be recovered.
4. No use of the scores in the flag rule is proposed. An earlier version proposed to narrow the candidates with them (for
   example, to leave out prescriptive sentences); no run has tested that, so it is an idea to test with the critic's own label.
5. On other pairs the whole label is a description and no longer a test of help. Read citations and notes beside the
   ceiling of `epistemic_support`, on its set of fold seeds and with surface cues as a rival. Attributed is not decided and no lead.
6. Keep the rule out of the critic until a frozen run shows a gain over the baseline, over marker scores and over surface cues of
   the text. A gain over random directions is needed too, but they are a weak floor and not enough.
7. Show the operator rule-chosen examples of flagged and unflagged claims, with the caution above.
