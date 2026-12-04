# Ceiling of the support anchor, label split and marks in reach (R313/A20, EP-19): numbers only

**LLM-built** by the executor (Claude); nobody has checked it. It gives no verdict on G-01 or G-02 and proposes
no threshold for either. No corpus text is in this file.

## Result

**An unmarked sentence is not proof of an unsupported claim. None of these figures is critic performance.**

- **The label cannot show help.** A probe trained on the authors' marks, whole documents held out, reaches a matched
  AUC of 0.593 (0.552 to 0.634) and gains 0.024 (-0.014 to 0.065) over the baseline. It fails the "helps" rule of the
  anchor run. So the "no" for every dimension there reads "cannot be told from this label".
- **Marks of an outside source: the ceiling fails narrowly.** Matched AUC 0.596 (0.549 to 0.647), gain 0.044 (0.012 to
  0.078). The pooled conditions are met; the interval of the gain within documents, 0.036 (-0.001 to 0.077), is not
  above 0. By the frozen rule this is a fail, and no dimension meets the rule.
- **Pointers to the document's own parts: too few to say more.** Matched AUC 0.615 (0.558 to 0.686) on 195 pairs; gain
  0.075 (-0.033 to 0.167) on 76 marked sentences. The ceiling fails.
- **Marks in reach: stopped at the ceiling.** Matched AUC 0.497 (0.468 to 0.523), gain 0.015 (-0.011 to 0.042). The probe
  finds nothing that tells sentences with a mark nearby from those without. No dimension figure was made.
- **Paragraphs could not be recovered** (14.1 % of the sentences, 90 % needed). "In reach" is therefore two sentences
  before or after under the same heading, not the paragraph.

## What is outside, and what is LLM-built

| Part | Source |
| --- | --- |
| Whether a sentence carries a mark, and of which kind | Outside: the author. Found by rules that an LLM executor wrote |
| Order, place and headings of the sentences | Outside: the document, after conversion and the version-2 cleaning |
| Directions (pair set r313), marker lists | LLM-built |
| Probe, matching, sample limits, reading rule | LLM-built, frozen before any figure of this run |
| Embedding | BAAI/bge-m3, local |

## Freeze

There was **one freeze**, 2026-12-04T22:34:47+0000, SHA-256 of `freeze.json`
`fefe6b668843ce4be4e6c72e37566e22604ef261db8b11a349b5a8c1f9ed6080`, made at commit 73787716e9d8. Nothing was changed after it.

Known before the freeze, so nothing here is blind: every figure of the run anchor-r313 (by dimension, area and mark family), and anchor audit 1, which gives for a like probe a matched AUC of 0.598 with 30 components, 0.579 with 10 or 100, a gain of +0.024 (-0.009 to 0.065) over the baseline and +0.009 within documents, and 195 of 791 pairs with only a pointer. 30 components as the main value follow the audit. The limits on sample size were written with those 195 pairs known and before any other count of this module; the counts were then seen (also that paragraphs cannot be recovered) and no limit was changed.

Expected before the run:

- **ceiling:** Matched AUC near 0.60 and a gain near 0.02, as in the audit; the rule is expected to fail on the interval. The exact figures may differ: the probe here is fitted by this module's own recipe.
- **split:** The outside sources are expected to look like the whole label, because they are most of it. For pointers a lower or unstable ceiling is expected from the small sample. No dimension is expected to help.
- **reach:** Neighbours share their topic, and topic goes with the use of marks, so a ceiling above 0.5 is expected; whether it passes the rule is open. No sign is expected for any dimension.

Checked by `freeze`: the sentence vectors and the 5,277 masked vectors of anchor-r313 are complete, finite, of unit
length and of these texts and this model; 64 evenly spaced rows of each embedded again match (lowest cosine 1.000000).
Inputs, rules, settings and definitions equal the freeze of anchor-r313 (`ccd66a28`). Three code files changed on main
since then: `experiments/data/epistemic_lexicons.json`, `experiments/epistemic_markers.py`, `experiments/epistemic_stats.py`. The figures of the whole label that both runs make (matched AUCs, baseline,
headline and gains) differ by at most 0.0.

Memory: texts are streamed. 10,264 masked texts, 5,276 reused (one of the 5,277 is a repeat), 4,988 embedded. At
most 8,192 corpus vectors are held at once (block check); for a probe at most 5,696, with a centred copy of the training part.

## Definitions as frozen

- **caution:** An unmarked sentence is not proof of an unsupported claim. These figures say how well a score goes with the authors' marks. This is not critic performance.
- **taken_over:** Sentences, marks, label, masking, matched pairs, natural sample, baseline, folds, penalty, document bootstrap and the "helps" rule are those of the anchor run, by its code and its freeze.
- **same_as_anchor:** Inputs, rules, settings and definitions must equal the freeze of the anchor run. Other code files may have changed since; they are listed, and the largest difference between the figures of the whole label here and in the anchor run (matched AUC, baseline, headline and gains) is reported.
- **probe:** Ridge logistic regression (penalty 1.0, standardised on the training part) on the first 30 principal components of the masked vectors; 10 and 100 are shown beside it and decide nothing. 10 folds of whole documents. Mean, components, scale and weights come from the training documents only.
- **ceiling_matched:** Matched AUC of the held-out probe, trained on the matched sentences of the other documents. No baseline is in it: the pairs are alike in length and place.
- **ceiling_gain:** On the natural sample: baseline and components in one probe, against the baseline alone, the baseline with random directions (as many as headline dimensions) and the baseline with the marker scores of the headline dimensions.
- **ceiling_passes:** The probe with 30 components meets the "helps" rule of the anchor run: pooled gain over the baseline at least 0.02; intervals of the pooled gains over baseline, random and markers above 0; interval of the gain over the baseline within documents above 0.
- **not_a_bound:** The ceiling is what one linear probe learns from this many marks. It is a yardstick, not a mathematical bound: more data or another model may reach more.
- **dimensions:** By the same rule: the headline dimensions together (as in the anchor run), and every dimension alone against as many random directions and its own marker score.
- **reading:** helps: the rule is met. does not help: it is not met and the ceiling passes. cannot be told from this label: it is not met and the ceiling does not pass either.
- **split:** outside: at least one citation or note (footnote_punct, footnote_word, citation_number, citation_year). pointer: only pointers to the document's own tables, figures, annexes or sections. Pairs go with their supported sentence. In the natural sample the marked sentences of the other group are left out. A note can hold a remark and no source.
- **too_small:** A group gets a matched figure from 100 pairs in 10 documents on, if fair coins on its pairs give an interval narrower than 0.2; and a prediction from 50 marked sentences in 10 documents on. The whole label keeps the limit of the anchor run (0.1).
- **paragraphs:** Paragraphs are blocks between blank lines of the cleaned document. The frame code (split_merged) also ends a block where it finds a sentence end that the splitter may miss. In a document where it finds nothing more to cut, a block edge at which it would have cut is therefore not known to be a paragraph edge. A sentence has a known paragraph when no edge of its block is of that kind. Paragraphs are used when at least 90% of the frame sentences have a known one.
- **neighbours:** Otherwise: the sentences at most 2 places before or after it in the cleaned document, under the same heading. Places count sentences that the frame dropped; their marks are not looked at.
- **in_reach:** Only sentences with no mark of their own (plain). In reach: another sentence of its paragraph (or neighbourhood) is supported. None: there is at least one other sentence, and all are plain. In neither group: a lone sentence, and one beside an excluded sentence but no supported one.
- **size:** Number of sentences of the paragraph (or neighbourhood) that are in the frame, with the sentence itself. A larger one has more chances to hold a mark.
- **reach_matching:** As in the anchor run (at most 60 per document, log words within 0.2, place within 0.1), and log size within 0.2, which is equal size up to five.
- **reach_prediction:** Natural sample as in the anchor run, with in reach in the place of supported: documents with at least 10 such sentences, at most 200 of each. The baseline also has log size.
- **reach_order:** Counts first. Stop when fair coins on the pairs give an interval of 0.1 or more. Then the ceiling. When it does not pass: stop, without any dimension figure.

## Tables

Intervals are 95 % document bootstraps. "All" is the sample of anchor-r313; its dimension rows are the same figures.

### Counts per label group

| Count | all | outside | pointer |
| --- | --- | --- | --- |
| sentences | 2,400 | 1,885 | 515 |
| pairs | 791 | 596 | 195 |
| pair documents | 45 | 36 | 29 |
| coin width | 0.070 | 0.083 | 0.142 |
| matched shown | True | True | True |
| natural | 4,112 | 4,036 | 3,854 |
| natural marked | 334 | 258 | 76 |
| natural documents | 22 | 22 | 22 |
| marked documents | 22 | 19 | 15 |
| prediction shown | True | True | True |

### Label groups: matched AUC, marks removed from the text

**An unmarked sentence is not proof of an unsupported claim. These figures say how well a score goes with the authors' marks. This is not critic performance.**

| Label | Score | Status | AUC (95 %) | Pairs | Documents | Documents above 0.5 (5 or more pairs) | Random directions as far |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | ceiling, 10 components | beside it | 0.583 (0.546 to 0.621) | 791 | 45 | 21 of 28 |  |
| all | ceiling, 30 components | main | 0.593 (0.552 to 0.634) | 791 | 45 | 22 of 28 |  |
| all | ceiling, 100 components | beside it | 0.575 (0.554 to 0.604) | 791 | 45 | 22 of 28 |  |
| all | hedged_asserted | headline | 0.480 (0.444 to 0.514) | 791 | 45 | 10 of 28 | 0.405 |
| all | prescriptive_descriptive | headline | 0.488 (0.464 to 0.509) | 791 | 45 | 7 of 28 | 0.615 |
| all | attributed_own | not yet distinct (audit 2) | 0.531 (0.491 to 0.572) | 791 | 45 | 16 of 28 | 0.180 |
| all | general_particular | not yet distinct (audit 2) | 0.470 (0.432 to 0.503) | 791 | 45 | 8 of 28 | 0.195 |
| all | inferred_observed | not yet distinct (audit 2) | 0.479 (0.449 to 0.513) | 791 | 45 | 8 of 28 | 0.365 |
| outside | ceiling, 10 components | beside it | 0.601 (0.560 to 0.649) | 596 | 36 | 19 of 25 |  |
| outside | ceiling, 30 components | main | 0.596 (0.549 to 0.647) | 596 | 36 | 20 of 25 |  |
| outside | ceiling, 100 components | beside it | 0.577 (0.535 to 0.636) | 596 | 36 | 19 of 25 |  |
| outside | hedged_asserted | headline | 0.468 (0.426 to 0.507) | 596 | 36 | 10 of 25 | 0.200 |
| outside | prescriptive_descriptive | headline | 0.490 (0.456 to 0.519) | 596 | 36 | 9 of 25 | 0.730 |
| outside | attributed_own | not yet distinct (audit 2) | 0.534 (0.493 to 0.583) | 596 | 36 | 16 of 25 | 0.180 |
| outside | general_particular | not yet distinct (audit 2) | 0.461 (0.421 to 0.501) | 596 | 36 | 5 of 25 | 0.120 |
| outside | inferred_observed | not yet distinct (audit 2) | 0.488 (0.452 to 0.520) | 596 | 36 | 9 of 25 | 0.660 |
| pointer | ceiling, 10 components | beside it | 0.615 (0.561 to 0.681) | 195 | 29 | 6 of 9 |  |
| pointer | ceiling, 30 components | main | 0.615 (0.558 to 0.686) | 195 | 29 | 5 of 9 |  |
| pointer | ceiling, 100 components | beside it | 0.523 (0.477 to 0.593) | 195 | 29 | 3 of 9 |  |
| pointer | hedged_asserted | headline | 0.518 (0.459 to 0.608) | 195 | 29 | 5 of 9 | 0.640 |
| pointer | prescriptive_descriptive | headline | 0.482 (0.426 to 0.529) | 195 | 29 | 2 of 9 | 0.675 |
| pointer | attributed_own | not yet distinct (audit 2) | 0.523 (0.427 to 0.577) | 195 | 29 | 5 of 9 | 0.540 |
| pointer | general_particular | not yet distinct (audit 2) | 0.497 (0.439 to 0.552) | 195 | 29 | 3 of 9 | 1.000 |
| pointer | inferred_observed | not yet distinct (audit 2) | 0.451 (0.407 to 0.510) | 195 | 29 | 1 of 9 | 0.185 |

### Label groups: prediction, whole documents held out (AUC)

**An unmarked sentence is not proof of an unsupported claim. These figures say how well a score goes with the authors' marks. This is not critic performance.**

| Label | Score | AUC (95 %) | Gain over baseline | over random | over markers | Gain over baseline within documents | Rule or reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | baseline alone | 0.609 (0.547 to 0.662) |  |  |  |  |  |
| all | ceiling, 10 components | 0.624 (0.572 to 0.667) | 0.015 (-0.005 to 0.036) | 0.015 (-0.005 to 0.034) | 0.017 (-0.003 to 0.038) | 0.001 (-0.022 to 0.027) | fails (beside it) |
| all | ceiling, 30 components | 0.632 (0.587 to 0.672) | 0.024 (-0.014 to 0.065) | 0.023 (-0.013 to 0.062) | 0.026 (-0.012 to 0.066) | 0.009 (-0.031 to 0.049) | fails |
| all | ceiling, 100 components | 0.614 (0.565 to 0.661) | 0.006 (-0.038 to 0.054) | 0.005 (-0.037 to 0.051) | 0.008 (-0.035 to 0.055) | -0.012 (-0.058 to 0.041) | fails (beside it) |
| all | headline together | 0.604 (0.541 to 0.657) | -0.005 (-0.010 to -0.001) | -0.006 (-0.011 to -0.002) | -0.003 (-0.007 to 0.002) | -0.002 (-0.005 to 0.000) | cannot be told from this label |
| all | hedged_asserted | 0.605 (0.542 to 0.659) | -0.003 (-0.008 to 0.000) | -0.004 (-0.009 to -0.000) | -0.003 (-0.007 to 0.001) | -0.003 (-0.007 to 0.000) | cannot be told from this label |
| all | prescriptive_descriptive | 0.607 (0.546 to 0.659) | -0.002 (-0.004 to -0.000) | -0.003 (-0.005 to -0.001) | -0.001 (-0.002 to 0.001) | -0.001 (-0.003 to 0.001) | cannot be told from this label |
| all | attributed_own | 0.616 (0.551 to 0.675) | 0.008 (-0.005 to 0.018) | 0.007 (-0.006 to 0.017) | -0.000 (-0.019 to 0.016) | 0.007 (-0.004 to 0.018) | cannot be told from this label |
| all | general_particular | 0.604 (0.542 to 0.657) | -0.004 (-0.009 to -0.001) | -0.005 (-0.010 to -0.001) | -0.003 (-0.015 to 0.009) | -0.002 (-0.006 to 0.002) | cannot be told from this label |
| all | inferred_observed | 0.610 (0.551 to 0.660) | 0.001 (-0.008 to 0.010) | 0.000 (-0.008 to 0.009) | 0.002 (-0.006 to 0.011) | 0.002 (-0.007 to 0.014) | cannot be told from this label |
| outside | baseline alone | 0.624 (0.563 to 0.673) |  |  |  |  |  |
| outside | ceiling, 10 components | 0.654 (0.592 to 0.709) | 0.030 (-0.001 to 0.061) | 0.028 (-0.003 to 0.057) | 0.031 (-0.003 to 0.063) | 0.014 (-0.016 to 0.048) | fails (beside it) |
| outside | ceiling, 30 components | 0.668 (0.612 to 0.719) | 0.044 (0.012 to 0.078) | 0.042 (0.010 to 0.074) | 0.045 (0.012 to 0.077) | 0.036 (-0.001 to 0.077) | fails |
| outside | ceiling, 100 components | 0.640 (0.580 to 0.692) | 0.016 (-0.021 to 0.058) | 0.013 (-0.023 to 0.054) | 0.017 (-0.020 to 0.058) | 0.007 (-0.035 to 0.061) | fails (beside it) |
| outside | headline together | 0.621 (0.558 to 0.672) | -0.003 (-0.008 to 0.002) | -0.005 (-0.011 to -0.000) | -0.002 (-0.009 to 0.006) | -0.006 (-0.011 to -0.002) | cannot be told from this label |
| outside | hedged_asserted | 0.620 (0.558 to 0.672) | -0.004 (-0.007 to -0.001) | -0.006 (-0.011 to -0.003) | -0.003 (-0.007 to 0.001) | -0.004 (-0.007 to -0.001) | cannot be told from this label |
| outside | prescriptive_descriptive | 0.626 (0.563 to 0.676) | 0.001 (-0.002 to 0.005) | -0.001 (-0.005 to 0.003) | 0.002 (-0.004 to 0.007) | -0.001 (-0.005 to 0.002) | cannot be told from this label |
| outside | attributed_own | 0.651 (0.578 to 0.711) | 0.026 (0.002 to 0.049) | 0.024 (-0.000 to 0.047) | 0.013 (-0.013 to 0.035) | 0.020 (0.007 to 0.034) | cannot be told from this label |
| outside | general_particular | 0.623 (0.556 to 0.676) | -0.001 (-0.015 to 0.009) | -0.003 (-0.018 to 0.008) | -0.001 (-0.029 to 0.022) | 0.002 (-0.007 to 0.010) | cannot be told from this label |
| outside | inferred_observed | 0.622 (0.563 to 0.672) | -0.002 (-0.008 to 0.005) | -0.004 (-0.011 to 0.002) | -0.000 (-0.007 to 0.007) | -0.000 (-0.007 to 0.009) | cannot be told from this label |
| pointer | baseline alone | 0.634 (0.523 to 0.741) |  |  |  |  |  |
| pointer | ceiling, 10 components | 0.715 (0.617 to 0.793) | 0.081 (-0.009 to 0.154) | 0.068 (-0.010 to 0.128) | 0.065 (-0.014 to 0.128) | 0.047 (-0.050 to 0.157) | fails (beside it) |
| pointer | ceiling, 30 components | 0.709 (0.615 to 0.785) | 0.075 (-0.033 to 0.167) | 0.061 (-0.033 to 0.145) | 0.059 (-0.035 to 0.142) | 0.038 (-0.065 to 0.131) | fails |
| pointer | ceiling, 100 components | 0.659 (0.574 to 0.725) | 0.025 (-0.103 to 0.143) | 0.012 (-0.106 to 0.115) | 0.010 (-0.105 to 0.114) | 0.010 (-0.107 to 0.107) | fails (beside it) |
| pointer | headline together | 0.675 (0.591 to 0.757) | 0.041 (-0.019 to 0.091) | 0.027 (-0.018 to 0.068) | 0.025 (-0.021 to 0.063) | 0.025 (-0.043 to 0.098) | cannot be told from this label |
| pointer | hedged_asserted | 0.626 (0.519 to 0.727) | -0.008 (-0.032 to 0.006) | -0.013 (-0.032 to 0.001) | -0.006 (-0.032 to 0.011) | -0.026 (-0.060 to 0.002) | cannot be told from this label |
| pointer | prescriptive_descriptive | 0.676 (0.586 to 0.763) | 0.042 (-0.001 to 0.077) | 0.037 (-0.001 to 0.070) | 0.024 (-0.009 to 0.049) | 0.034 (-0.006 to 0.093) | cannot be told from this label |
| pointer | attributed_own | 0.656 (0.544 to 0.763) | 0.023 (0.001 to 0.051) | 0.018 (-0.003 to 0.050) | 0.019 (-0.001 to 0.052) | 0.020 (-0.017 to 0.073) | cannot be told from this label |
| pointer | general_particular | 0.648 (0.538 to 0.748) | 0.014 (-0.026 to 0.041) | 0.010 (-0.028 to 0.034) | 0.010 (-0.061 to 0.056) | 0.017 (-0.061 to 0.055) | cannot be told from this label |
| pointer | inferred_observed | 0.646 (0.541 to 0.745) | 0.013 (-0.009 to 0.027) | 0.008 (-0.008 to 0.022) | 0.017 (-0.004 to 0.034) | 0.004 (-0.034 to 0.045) | cannot be told from this label |

### Marks in reach: counts

| Count | biology | computing | engineering | essays | physics | social-science | top10 | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 1,296 | 4,192 | 16,728 | 567 | 1,990 | 3,896 | 7,509 | 36,178 |
| in reach | 56 | 274 | 2,750 | 5 | 74 | 476 | 1,010 | 4,645 |
| none | 1,075 | 3,439 | 11,622 | 516 | 1,806 | 2,675 | 5,951 | 27,084 |
| pairs | 48 | 198 | 416 | 0 | 62 | 211 | 151 | 1,086 |
| natural | 383 | 1,279 | 1,578 | 0 | 461 | 1,221 | 774 | 5,696 |

| Count | Value |
| --- | --- |
| pairs | 1,086 |
| pair documents | 43 |
| coin width | 0.062 |
| natural | 5,696 |
| natural marked | 1,028 |
| natural documents | 33 |
| marked documents | 33 |
| paragraphs known | 0.141 |
| near | 2 |
| unmatched | 219 |

### Marks in reach: prediction, whole documents held out (AUC)

**An unmarked sentence is not proof of an unsupported claim. These figures say how well a score goes with the authors' marks. This is not critic performance.**

| Label | Score | AUC (95 %) | Gain over baseline | over random | over markers | Gain over baseline within documents | Rule or reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| in reach | baseline alone | 0.595 (0.525 to 0.656) |  |  |  |  |  |
| in reach | ceiling, 10 components | 0.600 (0.536 to 0.658) | 0.005 (-0.015 to 0.025) | 0.004 (-0.014 to 0.024) | 0.005 (-0.014 to 0.025) | -0.004 (-0.024 to 0.017) | fails (beside it) |
| in reach | ceiling, 30 components | 0.610 (0.548 to 0.661) | 0.015 (-0.011 to 0.042) | 0.015 (-0.011 to 0.041) | 0.016 (-0.011 to 0.043) | -0.011 (-0.029 to 0.011) | fails |
| in reach | ceiling, 100 components | 0.603 (0.548 to 0.650) | 0.008 (-0.026 to 0.046) | 0.008 (-0.025 to 0.044) | 0.009 (-0.025 to 0.047) | -0.022 (-0.048 to 0.004) | fails (beside it) |

### Marks in reach: matched AUC

**An unmarked sentence is not proof of an unsupported claim. These figures say how well a score goes with the authors' marks. This is not critic performance.**

| Label | Score | Status | AUC (95 %) | Pairs | Documents | Documents above 0.5 (5 or more pairs) | Random directions as far |
| --- | --- | --- | --- | --- | --- | --- | --- |
| in reach | ceiling, 10 components | beside it | 0.510 (0.478 to 0.544) | 1,086 | 43 | 23 of 37 |  |
| in reach | ceiling, 30 components | main | 0.497 (0.468 to 0.523) | 1,086 | 43 | 18 of 37 |  |
| in reach | ceiling, 100 components | beside it | 0.505 (0.474 to 0.538) | 1,086 | 43 | 21 of 37 |  |

Stopped: the ceiling does not pass the rule. No dimension figure was made.

## Reading the figures

An unmarked sentence is not proof of an unsupported claim; nothing here is critic performance.

- **Against the audit.** Matched AUC here 0.593 with 30 components, 0.583 with 10, 0.575 with 100; the audit's figures are
  0.598, 0.579 and 0.579. The gain is +0.024 in both, the audit's interval -0.009 to 0.065. The audit log does not give
  its folds, penalty, scaling or seeds, so the cause of the small differences was not traced; another recipe would
  be enough. The reading is the same.
- **The number of components matters.** 100 components do worse than 30 in the prediction of every group: with this few marks
  a larger probe learns noise. The ceiling is therefore also a limit of the sample, not only of the space.
- **Attributed with outside sources is a lead, no result.** Its gain over the baseline is 0.026 (0.002 to 0.049), within
  documents 0.020 (0.007 to 0.034), but over its own marker score 0.013 (-0.013 to 0.035), and its matched AUC
  includes 0.5. It is one of 18 prediction rows for dimensions, not corrected for their number.
- **In reach.** The expectation of a ceiling above 0.5 was wrong for the matched figure.

## Deviations

- Paragraphs: the frame code ends a block at nearly every sentence end (39,849 blocks for 40,859 sentences), so the cleaned
  documents no longer show them. The documents before cleaning are not among the packet's inputs and were not read. The
  fallback of the packet was used.
- "Number of sentences in the paragraph" became the number of sentences in the neighbourhood (1 to 5).
- The run was stopped once by the executor's time limit while it embedded, before any figure was made, and was
  started again with the same freeze.
- Beyond the packet: each dimension alone is also put through the prediction, not only the headline ones together.

## What this does not show

- That an unmarked sentence lacks support, or that a dimension cannot help the critic. The critic was not tested.
- An upper bound. The ceiling is one linear probe on a few hundred to a thousand marks; more marks or another
  model may reach more, and a passing ceiling would not say that a dimension must help.
- Anything about marks in the same paragraph, or farther away than two sentences. Marks in sentences that the frame
  dropped were not looked at.
- That a note holds a source: "outside" counts notes with a remark too.
- A balanced corpus: the prediction on the label groups rests on 22 documents, the pointer group on 76 marked sentences.

## What it means for EP-05

1. The authors' marks in the same sentence cannot admit or exclude any of the five dimensions for the flag rule.
2. Marks within two sentences cannot either: the probe finds nothing there.
3. If marks are used again, use outside sources only; that ceiling came closest, and more marked documents would help it.
4. A run on new directions should show the ceiling beside every "no".
5. The open question needs another label: the test with the critic itself (D-027).

## Command

```sh
R=/work/embed-write/output; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
python -m experiments.epistemic_support freeze --out $R/epistemic-dims/support-r313 \
  --anchor $R/epistemic-dims/anchor-r313 --pairs experiments/data/epistemic_contrast/r313 \
  --converted $R/epistemic-corpus-v2/converted
python -m experiments.epistemic_support run --out $R/epistemic-dims/support-r313
```

For other directions: first a new freeze and run of `epistemic_anchor`, then this with its `--anchor` and `--pairs`.
