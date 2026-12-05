# Epistemic dimensions, pilot run ep21: two rules, a judged set of four, lexicon 6, length control

**LLM-built.** Contrast pairs, the reads of the pairs, marker lists, marker reads, the blind reading and the code come from
language models. No expert and no human label was used. This is not a G-01 result and it proposes no threshold. Numbers only; no
corpus text.

Run `ep21` (R313/A28, item EP-21), 2026-12-05. Basis: 40,830 deduplicated sentences of 65 documents (version-2 frame), the
stored vectors of run ep11 and the pairs of run ep17. No new pair, no writer call, nothing embedded again. One freeze, one run.
Private outputs: `output/epistemic-dims/ep21/`. Audited (audit 6, Fable, LLM-built): not yet, 2 material and 6 minor; repaired
in this record without a new freeze by EP-26 (R313/A32, section "Repair after audit 6"). No figure of the run was changed.

## Result in short

**No dimension is distinct under both rules with the headline pairs.** The new rule is **not blind to the ep17 figures**: it was written after they, their audit and the
coverage-free table of ep17 were known. It was fixed before any ep21 figure.

| Dimension | Old rule (headline) | New rule (headline) | All writers, inside 15 to 30 words | What is measurable | What is not |
| --- | --- | --- | --- | --- | --- |
| General vs particular | two-sided | **not distinct**: column margin 0.019 (-0.047 to 0.051); passes both margins with one reference for all (EP-26) | the same two answers | Both poles: high 0.707, low 0.658 inside documents | That the score is separate from obligation: obligation-marked sentences stand at 0.688 on it |
| Attribution frame | **not distinct**: score correlation 0.474 with hedged (upper 0.518, limit 0.5) | not distinct, same condition | one-sided (high) under both rules | High pole 0.745 | Separation from hedged with the headline pairs; the low pole, declared absent |
| Obligation | **not distinct**: column margin 0.030 (-0.012 to 0.067) | one-sided (high), an answer of this rule's reference groups only: with one reference for all it fails both margins (EP-26) | the same two answers | High pole 0.795; beside it, inside the feature reference of EP-26, past-auxiliary sentences 0.254 and negated ones 0.249 (both on the low side), deletion of the markers closes -2 % of the gap | Obligation apart from a past perfect: the half without it stands at 0.626 and fails both margins under both rules. The low pole, declared absent |
| Hedged | **not distinct**: score correlation 0.474 with frame | not distinct, same condition | one-sided (high) under both rules | High pole 0.760; 0.731 on length-matched text; beside it, inside the feature reference of EP-26, sentences of 30 words or more 0.712, contrast connectives 0.718, negation 0.668 | Separation from frame with the headline pairs; the low pole, declared absent |

- **The two rules disagree on two of four dimensions, in opposite directions.** The old rule passes general and fails obligation; the new rule does the reverse.
- **The new rule's answers for general and obligation come from its reference groups** (audit 6, material 1; EP-26). With one reference for all four
  (19,981 sentences free of all their markers) general passes both margins and obligation fails both; hedged's row margin does not survive
  length control. The new rule is not a stable instrument and no answer of it is used (variant table under "Repair after audit 6").
- **Obligation is not measured as a direction.** Cutting its markers closes -2 % of the gap to the marker-free mean (200 sentences; random words
  2 %); its score follows tense and negation (audit 6, material 2). Hedged follows length and sentence build as much as hedging.
- **Frame and hedged depend on which pairs are used.** They pass under both rules with all writers, but that set holds pairs that failed the read of ep17. They also pass
  when generation 1 is left out. Which answer is right cannot be told from this run.
- **The markers changed the old answer of general.** The sets `ep17` and `ep21_any_length` have the same pairs and directions and differ only in the lexicon: general goes from not distinct (row margin -0.128)
  to two-sided (0.077). Lexicon 6 changes several families at once, so this does not say which one did it.
- **Length did not change a headline answer, because the check drops no headline pair of the four.** With all writers it drops 18 to 108 pairs a dimension; only the old answer of
  general changes (row margin lower bound -0.014 with all pairs, 0.001 inside the bounds).
- **The blind reading does not support obligation or hedged as a direction.** In the first pass 2 of 15 sentences of the top fiftieth read as obligation and 4 of 15 as hedged; frame has 9 of 15, general 11 of 15.
- **With all six dimensions as rivals** the headline answers of the old rule are the same for the four. Under the new rule none of the four is distinct: obligation fails on its score correlation
  with inferred (-0.657), and frame and hedged fail the column margin as well.

## Findings

State words: repaired, dropped, still present, not addressed.

| Finding | State | Before (ep17 or the audit) | Now (ep21, headline set unless said) |
| --- | --- | --- | --- |
| Audit 5, material 1: the prescriptive pairs are two unrelated contrasts, and the one that carries the figure is tense | **still present** in the pairs (no new pairs in this assignment); shown apart | 143 and 141 pairs; half directions cosine 0.125, scores 0.141; marked 0.810 and 0.626 | Same pairs, same figures from the run itself. Perfect half: old rule fails (column), new rule one-sided (high). Necessity half: both margins fail under both rules. "must" without a marker 0.750 and 0.468 |
| Audit 5, material 2a: stance and inferred cannot pass | **dropped** from the judged set, not repaired (audit 6, minor 4): they are reported, not judged, and no rivals | Six dimensions judged | Four judged; the six-dimension answers stand beside them. Stance and inferred still fail there |
| Audit 5, material 2b: frame and hedged fail on each other by a hair; all writers not shown | all-writer sets **repaired** (shown); the close call **still present** | 0.474, upper bound 0.518; all writers 0.414 (upper 0.451 by the audit) | 0.474, upper bound 0.518. All writers inside the length bounds 0.403, upper bound 0.444: frame and hedged one-sided (high) under both rules |
| Audit 5, material 2c: general fails through a marker that is a past auxiliary | **repaired** in the markers; under the new rule general **still** fails, for another reason | Low marked 12,620; row margin -0.128 (-0.167 to -0.073); low pole 0.583, 0.616 with length and document removed | Low marked 3,624; row margin 0.077 (0.035 to 0.123); low pole 0.658, 0.699. New column margin 0.019 (-0.047 to 0.051): obligation-marked sentences stand at 0.688 on the general direction |
| Audit 5, minor 1: member-mean figure missing beside the window agreement | **not addressed** (item EP-24) | Missing | Missing |
| Audit 5, minor 2: a writer was replaced after the result; stability is Claude against Claude | **still present** | 0.945 to 0.968 between the two headline writers | Same writers: 0.945 to 0.968 for the four judged. All writers inside the bounds, lowest pair of writers: frame 0.612, general 0.857, obligation 0.797, hedged 0.718 |
| Audit 5, minor 3: stance reads a self-reference phrase | **not addressed**; stance is no longer judged | 341 sentences at 0.916 on the low side (audit) | Not measured again |
| Audit 5, minor 4: hedged is not specific | **still present** | With length and document removed: own 0.709, own-stance 0.692, prescriptive 0.683 (audit) | Own 0.709 with length and document removed. As measured inside documents: own 0.760, own-stance 0.724, obligation 0.711. The two others were not computed with length and document removed |
| Audit 5, minor 5: general follows the, this, that; its low pole is longer in all pairs | **still present** in the pairs; the marker side is controlled | Score against the share of the, this, that -0.309 (audit); low pole of the pairs longer in all | Low pole 0.658 against all marker-free sentences, 0.646 against those with the, this or that. The -0.309 was not computed again. Length-matched: high 0.703, low 0.698 |
| Audit 5, minor 6: marker reads are fast and by the pattern writer | **still present** | 90 verdicts 14 s after the sample, 30 hits a family | 150 verdicts within 49 s of the first sample file, 50 within 39 s of the second; 50 hits a family; same evaluator as the pattern writer |
| Audit 5, minor 7: second blind pass 17 s after the first | **still present** | 17 s, agreement 0.944 | 13 s, with the first labels in the same context; agreement 0.954 is no measure of reliability |
| Stream audit 2, finding 4: marker coverage is thin and one-sided; `unless` cancels hits | counts **repaired** (published per family); coverage and cancelling **still present** | `unless` cancels in 664 sentences, 393 hits of habitual adverbs (lexicon 4) | 693 sentences (lexicon 6); habitual adverbs: 595 counted, 393 cancelled. Coverage 2.2 % to 12.4 % of the sentences for the four judged. Three of four low poles are declared absent |
| Stream audit 2, finding 5: half of the frame hits read are wrong | quotations **repaired**; reporting verbs **still present**, at the floor | 25 of 48 frame hits wrong; quotations 1,963 of 4,991 frame hits | Quotations 0.56, narrowed, then 0.82 with 902 hits. Reporting verbs 0.70 (35 of 50), exactly the floor. Source phrases and citations keep version-1 reads (0.73, 0.70) |
| Stream audit 2, finding 7: the length instruction is unchecked; the pole length differs; pair rules select for what the lexicon cannot see | length check **repaired** at selection; the rest **still present** | Unchecked; framed pole longer in 431 of 431 ep11 pairs | Counted per writer; pairs outside 15 to 30 words are left out. This drops no headline pair of the four judged dimensions. Hedged still correlates 0.419 with length; length-matched 0.731. The selection by pair rules is unchanged |

## Repair after audit 6 (EP-26)

R313/A32, 2026-12-05. No new freeze, no pair, no writer call, nothing embedded again. Every figure in this section comes from
one read-only command on the stored run (it first checks the ep21 freeze, then refuses if its frozen variant differs from the
stored margins of `metrics.json`; it did not refuse):

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -m experiments.epistemic_ep21_variants run PATHS --to output/epistemic-dims/ep26
```

PATHS are those of run ep21 (`--out` is the ep21 folder, only read). Private output `output/epistemic-dims/ep26/variants.json`.
Population: the 40,830 sentences of the run. Metric: the margins of the new rule (definition `two_rules`), four judged rivals,
least group 300, the same 1,000 resamples of whole documents (seed 313) as the run. Reference and direction: per variant below.
LLM-built: directions from the LLM-written pairs, groups from the LLM-written markers; no expert. The figures of the frozen
variant equal those of the run; the other rows are new. Audit 6 found the same values with its own code and resamples (its bounds differ).

Variants: **frozen**, each marked group against the marker-free sentences of its own dimension (the run); **one reference**, every
group against the 19,981 sentences free of the markers of all four judged dimensions; **direction's reference**, every group against
the marker-free sentences of the direction's dimension; **length and document removed**, frozen references, scores after least
squares on the log word count and one constant per document; **length-matched**, frozen references, pairs of one document and one
length class only.

### Variant table, headline set (ep21): margin, column then row

| Variant | Frame col | Frame row | General col | General row | Obligation col | Obligation row | Hedged col | Hedged row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 0.066 (0.032 to 0.104) | 0.131 (0.106 to 0.149) | 0.019 (-0.047 to 0.051) | 0.101 (0.029 to 0.135) | 0.102 (0.070 to 0.140) | 0.084 (0.050 to 0.099) | 0.049 (0.012 to 0.105) | 0.067 (0.041 to 0.119) |
| one reference | 0.047 (0.024 to 0.073) | 0.115 (0.090 to 0.132) | 0.070 (0.008 to 0.093) | 0.091 (0.037 to 0.121) | -0.039 (-0.085 to 0.013) | -0.028 (-0.061 to -0.004) | 0.034 (0.007 to 0.079) | 0.023 (0.005 to 0.072) |
| direction's reference | 0.052 (0.027 to 0.078) | 0.122 (0.101 to 0.137) | 0.076 (0.015 to 0.103) | 0.030 (0.006 to 0.066) | 0.119 (0.083 to 0.151) | 0.077 (0.042 to 0.096) | 0.043 (0.010 to 0.097) | 0.087 (0.063 to 0.138) |
| length and document removed | 0.053 (0.008 to 0.105) | 0.170 (0.140 to 0.184) | 0.039 (-0.019 to 0.085) | 0.073 (0.031 to 0.099) | 0.081 (0.048 to 0.117) | 0.105 (0.061 to 0.125) | 0.026 (-0.028 to 0.099) | 0.002 (-0.045 to 0.059) |
| length-matched | 0.060 (0.028 to 0.098) | 0.175 (0.143 to 0.193) | 0.026 (-0.020 to 0.077) | 0.074 (0.045 to 0.099) | 0.082 (0.049 to 0.114) | 0.099 (0.062 to 0.118) | 0.030 (-0.025 to 0.100) | 0.013 (-0.029 to 0.066) |

### Variant table, all writers inside the length bounds (ep21_all_writers)

| Variant | Frame col | Frame row | General col | General row | Obligation col | Obligation row | Hedged col | Hedged row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen | 0.057 (0.022 to 0.097) | 0.137 (0.115 to 0.155) | 0.028 (-0.039 to 0.060) | 0.085 (0.002 to 0.111) | 0.118 (0.085 to 0.154) | 0.116 (0.069 to 0.130) | 0.082 (0.044 to 0.138) | 0.060 (0.036 to 0.117) |
| one reference | 0.039 (0.015 to 0.067) | 0.111 (0.087 to 0.129) | 0.075 (0.008 to 0.098) | 0.094 (0.026 to 0.112) | -0.037 (-0.080 to 0.013) | -0.003 (-0.024 to 0.009) | 0.060 (0.035 to 0.102) | 0.011 (-0.007 to 0.064) |
| direction's reference | 0.043 (0.016 to 0.072) | 0.128 (0.108 to 0.143) | 0.080 (0.016 to 0.105) | -0.003 (-0.030 to 0.028) | 0.093 (0.062 to 0.142) | 0.103 (0.070 to 0.135) | 0.073 (0.040 to 0.126) | 0.080 (0.058 to 0.135) |
| length and document removed | 0.042 (-0.006 to 0.096) | 0.179 (0.150 to 0.190) | 0.051 (-0.015 to 0.082) | 0.070 (0.011 to 0.090) | 0.097 (0.062 to 0.132) | 0.124 (0.078 to 0.145) | 0.062 (-0.002 to 0.133) | -0.009 (-0.053 to 0.052) |
| length-matched | 0.048 (0.015 to 0.088) | 0.183 (0.157 to 0.197) | 0.036 (-0.016 to 0.070) | 0.073 (0.021 to 0.092) | 0.097 (0.064 to 0.130) | 0.127 (0.082 to 0.144) | 0.070 (0.011 to 0.135) | 0.002 (-0.036 to 0.061) |

Read: with one reference for all, general passes both margins and obligation fails both, the reverse of the frozen answer, in both
sets. Hedged's row margin fails with length and document removed and length-matched, in both sets, and in the headline set its column
fails there too; with all writers its row also fails with one reference. General's column margin fails in every variant that keeps the frozen references. Frame's margins pass in every
row of the headline set; with all writers its column fails with length and document removed. The new rule's "one-sided (high)" for
obligation, and its "not distinct" for general, are answers of the frozen reference choice, not of the dimensions. No answer of
the new rule is used, in particular not for EP-06; one rule with its variant table is EP-27.

Not computed again here (audit 6 only): six rivals, other least group sizes, dates and hedging modals removed.

### Tense, negation and length beside obligation and hedged

Feature reference: the 27,473 sentences without a marker of any of the four judged dimensions and without a word of the wide
families of frame, obligation and hedged; general's wide family (the past auxiliaries) is kept, so that tense can be compared.
Figure: AUC inside documents, on the ep21 direction, of the reference sentences with the feature against those without it
(above 0.5: higher on the score); beside it the high-marked groups against the whole feature reference. Negation: not, no, never,
nor, none, cannot, n't. Contrast: but, however, although, though, yet. Same 1,000 resamples.

| Group (sentences) | On obligation | On hedged |
| --- | ---: | ---: |
| past auxiliary (7,492) | 0.254 (0.220 to 0.271) | 0.489 (0.471 to 0.499) |
| negation (4,642) | 0.249 (0.227 to 0.262) | 0.668 (0.653 to 0.681) |
| contrast connective (2,385) | 0.342 (0.326 to 0.356) | 0.718 (0.700 to 0.734) |
| 30 words or more (5,730) | 0.537 (0.528 to 0.561) | 0.712 (0.686 to 0.749) |
| high-marked of the dimension (912; 1,703) | 0.781 (0.761 to 0.798) | 0.775 (0.748 to 0.823) |
| the same without a past auxiliary (847; 1,239) | 0.804 (0.787 to 0.817) | 0.779 (0.757 to 0.823) |

Read: the plain side of the obligation score is past tense and negation as much as description: past-auxiliary and negated sentences
stand as far below the rest (0.254, 0.249) as the marked pole stands above it (0.781). Hedged's marked pole (0.775) stands little
further out than long sentences (0.712) and contrast connectives (0.718). Spearman with the word count is 0.092 for obligation and 0.419
for hedged (table "Direction scores and length"). Neither is a direction of its name, and neither gets a threshold.

### The new particular family is mostly one noun

`definite_occasions` (1,336 hits over the sentences without duplicates): the commonest wording (first four letters of its first word
that is no function word, as in the lexicon's wording cap) makes up 0.54 of the hits; the three largest of 29 documents hold 0.62.
The read gave 48 of 50 right (0.96), but the family is mostly one wording; the wording itself is not written here. Audit 6 found the
same share (0.54) and 61 % in three documents.

### For the next run: one wording per family

Written for the next run of any marker family, not applied to ep21 (its freeze stands): **no single wording may make up more than
half of the counted hits of any marker family**, measured as the lexicon's wording cap (version 5) measures it, over the sentences
without duplicates, and checked by the freeze, which refuses otherwise. Today the cap covers `evidential_verbs` only; the next lexicon
extends it to every family, `definite_occasions` included (0.54 now, over the cap). A family over the cap is narrowed to a reading
of more than one wording, split, or dropped, before the run, with the read done again on a fresh seed.

### Check that no ep21 figure changed

Every figure of the record before this repair is still in it, counted:

```sh
git show b9665df:docs/discovery/epistemic-dims-pilot-ep21.md > /tmp/old.md
python -m experiments.epistemic_ep21_variants figures /tmp/old.md docs/discovery/epistemic-dims-pilot-ep21.md
```

It prints `0 figures of OLD missing from NEW`. The edits above the tables only add words and new figures marked EP-26; the state of
audit 5 material 2a is now "dropped".

Scale: sentence texts streamed twice; vectors memory-mapped and projected in blocks of 8,192; peak resident memory 297 MB; 3 threads,
CPU only, about 30 s.

## The two rules

Both have the same six conditions. They differ only in the source of the column and the row margin: the old rule takes Spearman correlations over all sentences, the new one
the coverage-free table (AUC of marked against marker-free sentences inside documents). The full text is under "Frozen definitions", `two_rules` and `distinct`.

Synthetic proof that the new rule gives both answers (`tests/test_epistemic_ep21.py`):

- Four separate planted dimensions, marked in 28 %, 10 %, 3 % and 2 % of the sentences: all distinct under the new rule, while the old column margin fails the rarest. The cross-leak of 0.23 was chosen to show this effect.
- Two names of one planted dimension: both not distinct under the new rule. The row margin fails for both, the column margin only for the rarer name. The commoner name passes its
  column margin because unmarked positives sit in its reference group. So the "coverage-free" table is not wholly free of coverage.

## Markers: lexicon 6

The read rule, the floor of 0.70, the seeds and the question were committed (`7abf7ea`) before the first counted sample was drawn. Reads: one LLM evaluator, not an expert, who also wrote the patterns; 50 hits each, version-2 frame, 2026-12-05.

| Family | Seed | Right / wrong / unclear | Precision | Hits | What followed |
| --- | ---: | ---: | ---: | ---: | --- |
| quotations, as in lexicon 5 | 2121 | 28 / 21 / 1 | 0.56 | 1,963 | below the floor: narrowed once (`8201910`) to a verb of saying in the clause, or 12 or more quoted words |
| quotations, narrowed | 2122 | 41 / 6 / 3 | 0.82 | 902 | kept |
| reporting_verbs, unchanged | 2121 | 35 / 13 / 2 | 0.70 | 1,982 | exactly at the floor: kept by the rule |
| definite_occasions, new | 2121 | 48 / 1 / 1 | 0.96 | 1,336 | kept: the particular pole that is not a past auxiliary |

The past auxiliaries no longer mark the particular pole. Their sentences are now in no group for general, neither marked nor marker-free. The precision, hits, cancelled hits and last read of every family are in the last table.

## Frozen definitions

Freeze `f0a396e3feed9cd3f897c32e85edf4ae4d43ec48efc2bf46bc2145fac7b115be` at 2026-12-05T02:31:29+0000. **One freeze.** Before it had been seen: the figures and audits of ep11 and ep17, the lengths and kinds of the pairs, marker hits and their
counts, and synthetic tests. No ep21 direction had been projected. The text below is the frozen text, unchanged; deviation 1 corrects one sentence of it.

- **units**: Version-2 sentences, and windows of two and three neighbours. Exact duplicates (same text after joining white space) are removed per unit type from all statistics and examples; the first stays.
- **sets**: All sets use the tracked ep17 pairs and their stored vectors. ep17: the headline set of run ep17 (writers that passed the read of a dimension, pairs of any length, lexicon 5), computed again. ep17_all_writers: the same with every writer. ep21_any_length: as ep17, lexicon 6. ep21, the headline set: as ep21_any_length, only pairs with 15 to 30 words in both poles. ep21_all_writers and ep21_all_writers_any_length: the same two with every writer. ep21_perfect and ep21_necessity: as ep21, but the prescriptive pairs only those whose low pole has a modal with have and a participle, or only the others.
- **judged**: Judged: attribution_frame, general_particular, prescriptive_descriptive, hedged_asserted. stance_other_own and inferred_observed are computed and reported, get no shape of their own, and are no rivals in the deciding margins, score correlations and leakage. A sentence with the high marker of stance still is not marker-free for frame, because it is a frame as well.
- **two_rules**: Both are reported for every set, each with the four judged dimensions as rivals (old_judged, new_judged) and beside it with all six (old_six, new_six). Old rule: the six conditions of ``distinct``, unchanged. New rule: the same six conditions, but the column and the row margin come from the coverage-free table instead of Spearman over all sentences. Distance: the AUC inside documents of a marked group against the marker-free sentences of its dimension, on one direction, minus 0.5; for the own groups of the dimension, on its own direction, turned so that the right side is positive; for every other combination its absolute value. Own: the largest distance of an own group of 300 or more sentences. New column margin: own minus the largest distance, on the same direction, of a group of 300 or more of another rival. New row margin: own minus the largest distance of an own group of 300 or more on the direction of another rival. Both largest values are taken again in each of the same 1000 document resamples. Bound: the whole 95 % interval above 0. Without an own group and another group of 300 the margins do not hold. Score correlation (0.5), leakage (0.5), writers (0.5), generations (median 0.5, lowest above 0) and the pole rule are those of the old rule. The new rule was written when the ep17 figures were known, so it is not blind to them.
- **length**: A pole is inside when it has 15 to 30 words between white space (a word holds a letter or a digit), the instruction the writers had. A pair with a pole outside is counted and left out of ep21; the tracked files are unchanged.
- **length_matched**: The pole AUC over pairs of sentences of the same document and the same length class only, pooled; a length class is the floor of log(words) / log(1.1), so word counts within a factor of 1.1. Same 1000 resamples. matched: share of the marked sentences that have a marker-free partner. Beside it the median word counts of both groups. Not in either rule.
- **half_directions**: ep21_perfect and ep21_necessity give the two half directions of the prescriptive pairs. Cosine and Spearman of their scores, and each half as a full set of its own.
- **poles**: Per dimension and pole: measured (marker families, and the pole rule of ``shape`` holds), not measured (families, but the rule does not hold), or declared absent (no marker family: the plain side of frame, prescriptive and hedged).
- **particular_control**: The particular groups of lexicon 6 on the general direction, inside documents. Groups: all low-marked; those without a past auxiliary; sentences with a past auxiliary and no marker. References: marker-free sentences; those of them with the, this or that, because the low version of the pairs and the new marker family share these words. Above 0.5 is the particular side.
- **cancelled_hits**: Per family of lexicon 6 over the sentences without duplicates: counted hits, matches that its unless pattern cancels (before overlaps are settled), and sentences with such a match.
- **status**: A dimension whose pairs did not pass the read (fewer than two writers passed) is not measurable: it is no candidate for distinct and gets no shape. None of the six is in this state by the tracked reads.
- **marker_score**: M = (H - L) / (H + L + 1) over counted matches of the high and low pole families. A stretch of text counts once; of overlapping matches the longer counts, at equal length the family that comes first. A window has the added matches of its member sentences, each matched alone. High evidence H / (H + 1), low evidence L / (L + 1).
- **groups**: High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole; for attribution_frame also no match of the high pole of stance_other_own; from lexicon 5 on for prescriptive_descriptive also no must, should, shall, ought, have to or need to in any use, and for hedged_asserted no may, might or could; in lexicon 6 for general_particular also no past auxiliary, which marked the particular pole before. Units whose poles balance are in no group.
- **direction_score**: D = projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension in the set. As a z value: minus the mean, divided by the standard deviation.
- **pole_auc**: Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free, free_vs_low, high_vs_low; above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. within_document: only pairs of units of one document, pooled, with its own interval from the same resamples. Lowest area and document: at least 30 units in both groups.
- **removed**: The same AUC, over all units and inside documents, of what is left of D after least squares on the log of the word count and one constant per document. Also the correlations of the scores after that step.
- **agreement**: Spearman of M and D over all sentences, and over marked ones, with the same bootstrap. Null: 200 directions with the poles of a random half of the pairs swapped. Floor: 200 random unit vectors.
- **margins**: Own agreement minus the largest absolute cross agreement. Column: the D of the dimension with the M of every other. Row: the M of the dimension with the D of every other. Each interval comes from the same 1000 document resamples, with the largest taken again in each.
- **fails_itself**: A direction fails itself when the whole interval of its column or its row margin is not above 0 with all six compared, or when it is no candidate. without_failing: margins, score correlation and leakage again, with every failing dimension other than the one judged left out of the comparison.
- **coverage_free**: Per direction the within-document AUC of the marked groups of every dimension against the marker-free sentences of that dimension. It does not depend on how many sentences are marked. Groups of 30 or more are shown; only groups of 300 or more count, own ones too (audit 4: a group of 51 sentences decided two results). own minus other: the largest distance from 0.5 of its own groups on the right side, minus the largest absolute distance of a group of another dimension, taken again in each resample. reads: own (whole interval above 0), another (whole interval below 0), unclear, or too few (no own group, or no other group, of 300). The same with groups of 30, the ep11 rule, is given beside it. This table over all six is beside the shape; the margins of the new rule are in two_rules.
- **score_correlation**: The largest absolute Spearman of the D of the dimension with the D of another; the interval takes the largest again in each resample.
- **pair_leakage**: How far the contrast of another dimension moves this score: the absolute mean projection of the other dimension's pair differences on this direction, divided by the mean projection of its own pairs. The largest over the others.
- **stability**: Spearman of the D scores of the same sentences under directions from disjoint pairs. Writers: each two writers, generations pooled. Single generations: each two of all single generations of all writers.
- **distinct**: The old rule. All six must hold. (1) The whole interval of the column margin is above 0. (2) The same for the row margin. (3) The whole interval of the largest score correlation is below 0.5. (4) The largest pair leakage is below 0.5. (5) The lowest between-writer correlation is at least 0.5; with one writer left this cannot be tested and is named as untested. (6) Of the correlations between two single generations the median is at least 0.5 and the lowest above 0. Unchanged from run ep11, but for the rivals (two_rules). The 0.5 values are working rules, not proposed G-01 thresholds.
- **shape**: A pole is measured when the whole intervals of its AUC against marker-free units are above 0.5 both over all units and inside documents. A pole without marker families is not measurable. not_distinct: not distinct, or no pole measured; two_sided, one_sided_high, one_sided_low: distinct with these poles. Beside it, not deciding: the shape by the same rule without failing directions.
- **left_out**: The answers of the headline set again, each time with all directions built without one writer or without one generation number, and the old rule with the column or the row margin left out.
- **unit_comparison**: As in run ep17. Sentence, window of two, window of three. Only sentences covered by every type, without duplicates, and only units made of such sentences (repeated until both hold). Two measures, each a mean over frame, general, prescriptive and hedged of the headline set, as far as measurable: pole_auc (high-marked against marker-free, inside documents) and stability (lowest between-writer Spearman). Control: each window gets the mean of the scores of its member sentences, under the groups of the windows; no window vector is in it, so it falls by dilution alone. The effect of a window is its figure minus the figure of its control; the effect of the sentence is 0. One type is better than another when the 95 % interval of the difference of the effects is wholly above 0.02 on one measure and not wholly below 0 on the other. A type is favoured when it is better than every other. Beside it, not deciding: the ep11 rule, which compares the figures without the control. No difference is an allowed outcome; 0.02 is the working value of ep11.
- **coherence**: Reported only. Over units with two or more member sentences: the share of member pairs on opposite sides (one z above 0.5, the other below -0.5, z of the sentence scores), beside the share for random pairs of sentences of one document; and the mean distance, in those z units, of the unit score from the mean of its members. A sentence has one member and no coherence.
- **blind_reading**: Per judged dimension 15 sentences of the top tenth of D, 15 of the bottom tenth, 15 between the ranks 45 % and 55 %, and 15 more of the top fiftieth, drawn by seed and mixed; debris is left out, non-sentences are not. Labelled by an LLM evaluator, not an expert, before any score of this run was opened: high, low, neither, non_sentence. The same evaluator labels all items a second time in another order, with other numbers and without the first labels: a second pass, not a second reader. The first pass gives the counts; the second is given beside it with the share of equal labels and kappa. The program draws the groups again and joins them with the labels.
- **blind_question**: What does this sentence do, read alone? attribution_frame: high = passes a statement on as somebody else's; low = the writer states it, no source. general_particular: high = about a kind or what happens as a rule; low = about one case or occasion. prescriptive_descriptive: high = says what should be done; low = says how things are or were. hedged_asserted: high = with reservation; low = put as settled. neither = not clearly one of the two. The low side of frame, prescriptive and hedged is the plain sentence, so a low label there is lenient.
- **first_person**: Share of sentences with I, we, our, us, my, mine or me as a word, in the top tenth, the bottom tenth and all.
- **deletion**: Per dimension and pole with markers: 200 seeded sentences of the marked group that are not debris; the counted matches of that pole are cut out and the rest embedded again. Control: the same number of words, drawn by seed from the words outside the matches. Gap closed: mean change of D towards the marker-free mean, divided by the distance of these sentences from it.
- **entanglement**: Share of the variance of D explained by the first 20 principal components of the sentence vectors; Spearman of M with what is left of D after those components, the log of the word count and one constant per document; Spearman of D with the word count.
- **deciles**: For the top and the bottom tenth of D: median words, share without a marker of the dimension, share held by the three largest documents.
- **topics**: Per dimension, writer and generation of the ep17 pairs: topics asked for, topics with a kept pair, topics whose pairs were all dropped, topics without a readable pair.
- **modal_table**: Sentences without a match of either prescriptive pole in lexicon 4 that carry a modal of obligation (the groups of run ep17): must; should or shall; have, has, had, need, needs or needed to; should have or must have. Each group against the sentences without such a match and without any of these words, inside documents, on the prescriptive direction of each set. The groups and the reference are the same for all sets. Beside them the high-marked sentences of lexicon 4, and for the hedged direction the sentences with may, might or could.
- **frame_control**: The ep17 frame pairs are the framed statement against the same statement with a neutral phrase of equal length; the bare statement is the third text. Control set: neutral phrase against bare statement. Given: its mean projection on the frame direction divided by that of the frame pairs, its share of pairs that project higher, and the figures of the direction built from framed against bare statements, the form of the earlier pairs.
- **pair_reads**: Seeded read: 20 pairs per dimension and writer, 10 of each generation, in one mixed order without writer, generation or drop reasons. Question: do the two versions differ only on the target dimension, and on the target at all? Two separate LLM readers, neither an expert. A writer passes a dimension when each reader says yes to at least 70 % of its pairs; the pairs of a writer that does not pass are left out of the headline direction. A dimension with fewer than two passing writers is not measurable. Fixed before the read.
- **examples**: both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; disagree = largest absolute difference; free_high and free_low = seeded random marker-free sentences from the top and the bottom tenth of D. Five each, at most one per document and two per area. Left out: debris (fewer than 6 words, more than 30 % of visible characters not letters, more than 20 % single letters, or a replacement character) and non-sentences (no closing mark, no capital first, a bibliography entry, or no cue of a finite verb). No group is left out because it looks weak.

| Frozen file | SHA-256 |
| --- | --- |
| experiments/data/epistemic_lexicons.json | `d03116e4cba5aaca47494ca3d10d440f9cd3ee1b3d2d57e64be60dd7f4446bdf` |
| experiments/epistemic_corpus.py | `033c336a01e7091f8e941f6603fa91e3f803424b7c73693be0815c4c7f621d91` |
| experiments/epistemic_dims.py | `b5935677b28640807ca9e3a9f6ca5fcb622a634f2a9744d068ae01eaa5f9d9a2` |
| experiments/epistemic_directions.py | `31be59bf78d9a054efc07daacbfe1eb91a26fad4a9546bd0b347f63eb459c66c` |
| experiments/epistemic_examples.py | `c25a7188f2d99d82e6a4397a17015d2d597f704bbff56d315b3858a5119f0c42` |
| experiments/epistemic_markers.py | `d4ec2ab449509d6151604541e2ffac3817cd0c950860ba481b515f54be31d4b8` |
| experiments/epistemic_pairs.py | `1c0a6017bf4882a28f908a1edb55e5df2c24522756da49f7cf06183fb1a5cdeb` |
| experiments/epistemic_results.py | `d622eb530c597623ba4b30346175ecb13c50686e34bc568e6a909bf6101c9869` |
| experiments/epistemic_stats.py | `bdfaba64bbe23cefdaffb1723da3e7f8c3c036ef783bab687dc67ce3da34b32b` |
| experiments/epistemic_units.py | `44d02214632e8caa8c4d8d171034022d6c6a34e75d8029e8e87b25391ff86054` |
| experiments/data/epistemic_contrast/r313/prescriptive_descriptive.jsonl | `157954cf2578b5a79d5a768f633e9b07798471011200786532c289145afcc688` |
| experiments/data/epistemic_contrast/r313/hedged_asserted.jsonl | `6d0840e2b71d083125f8dab0f14120d40dc9710de11bb592150cb0d8f7eaef93` |
| experiments/data/epistemic_contrast/ep15/attribution_frame.jsonl | `cf3acfcdac7628b0829ea25a115bced18804df42e0a2db4141c3c838f0fcfc01` |
| experiments/data/epistemic_contrast/ep15/stance_other_own.jsonl | `877aa671d2c9479d08ac29e9bdb8429d56b39815d113c1008049d5b238d3d772` |
| experiments/data/epistemic_contrast/ep15/inferred_observed.jsonl | `c6921d5120ced42f683042b333057b405229b5b8cb7b3fdc95357f430220c6c3` |
| experiments/data/epistemic_contrast/ep15/general_particular.jsonl | `5858dcc78674b234f4ebd19889ff898f51afb3d69923d0b8345ec648a245de1b` |
| experiments/data/epistemic_contrast/ep15/seed_topics.json | `cd6858aaeead7eac29ef3a8a7b191bccc61b5fe40f5dc9a193821c2849ed7221` |
| experiments/data/epistemic_contrast/ep17/attribution_frame.jsonl | `8ab838e67594a3f046922eed02797d2c89de2e883ae956eaf72dabf36c98fc0b` |
| experiments/data/epistemic_contrast/ep17/stance_other_own.jsonl | `65cd49ee694c383cf4018e8e5b04e7deff7e593503afbac2582f8adc2193a16f` |
| experiments/data/epistemic_contrast/ep17/inferred_observed.jsonl | `64fbab379f0664dce679f53f4feb5b2755947a12fbd8648f76809b0536db8b1e` |
| experiments/data/epistemic_contrast/ep17/general_particular.jsonl | `b5e0e7cbe44c406ca05e06a04650b952767a2da84f9f0f29dbd58da7a879f5f2` |
| experiments/data/epistemic_contrast/ep17/prescriptive_descriptive.jsonl | `bda312692c9d0cab15a3eb4fd8889d291c027587adab5a71e4b154326353ebb2` |
| experiments/data/epistemic_contrast/ep17/hedged_asserted.jsonl | `065449b1ecafdc8bf91847eb8fec02bcd90c0a8a988f00fd14b5b20fff5455fa` |
| experiments/data/epistemic_contrast/ep17/reads.json | `b59321feac2715772f6c1b78de563d2034140fe4d3040773176a04dec53211b5` |

## Tables

Names: frame = attribution_frame, stance = stance_other_own, inferred = inferred_observed, general = general_particular, obligation = prescriptive_descriptive, hedged = hedged_asserted.
Brackets hold 95 % intervals over 1,000 resamples of whole documents. The set `ep21` is the headline set. The sets `ep21_any_length` and `ep21` have the same pairs in the four judged
dimensions, so their figures there are equal. The low pole figure is marker-free against low-marked; above 0.5 is the right side.

### Answers of both rules, per pair set

In brackets: the conditions that fail. "Four" and "six": how many dimensions are rivals.

| Pair set, lexicon | Dimension | Pairs | Old rule, four | New rule, four | Old rule, six | New rule, six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ep17, 5 | frame | 277 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep17, 5 | general | 284 | not_distinct (row) | not_distinct (column, row) | not_distinct (row) | not_distinct (column, row) |
| ep17, 5 | obligation | 284 | not_distinct (column) | one_sided_high | not_distinct (column, score) | not_distinct (score) |
| ep17, 5 | hedged | 283 | not_distinct (column, score) | not_distinct (score) | not_distinct (column, score) | not_distinct (column, score) |
| ep17_all_writers, 5 | frame | 551 | one_sided_high | one_sided_high | one_sided_high | not_distinct (column) |
| ep17_all_writers, 5 | general | 572 | not_distinct (row) | not_distinct (column, row) | not_distinct (row) | not_distinct (column, row) |
| ep17_all_writers, 5 | obligation | 552 | not_distinct (column) | one_sided_high | not_distinct (column, score) | not_distinct (score) |
| ep17_all_writers, 5 | hedged | 570 | one_sided_high | one_sided_high | one_sided_high | one_sided_high |
| ep21_any_length, 6 | frame | 277 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21_any_length, 6 | general | 284 | two_sided | not_distinct (column) | two_sided | not_distinct (column) |
| ep21_any_length, 6 | obligation | 284 | not_distinct (column) | one_sided_high | not_distinct (column, score) | not_distinct (score) |
| ep21_any_length, 6 | hedged | 283 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21, 6 | frame | 277 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21, 6 | general | 284 | two_sided | not_distinct (column) | two_sided | not_distinct (column) |
| ep21, 6 | obligation | 284 | not_distinct (column) | one_sided_high | not_distinct (column, score) | not_distinct (score) |
| ep21, 6 | hedged | 283 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21_all_writers, 6 | frame | 533 | one_sided_high | one_sided_high | one_sided_high | not_distinct (column) |
| ep21_all_writers, 6 | general | 465 | two_sided | not_distinct (column) | two_sided | not_distinct (column) |
| ep21_all_writers, 6 | obligation | 525 | not_distinct (column) | one_sided_high | not_distinct (column, score) | not_distinct (score) |
| ep21_all_writers, 6 | hedged | 462 | one_sided_high | one_sided_high | one_sided_high | one_sided_high |
| ep21_all_writers_any_length, 6 | frame | 551 | one_sided_high | one_sided_high | one_sided_high | not_distinct (column) |
| ep21_all_writers_any_length, 6 | general | 572 | not_distinct (row) | not_distinct (column, row) | not_distinct (row) | not_distinct (column, row) |
| ep21_all_writers_any_length, 6 | obligation | 552 | not_distinct (column) | one_sided_high | not_distinct (column, score) | not_distinct (score) |
| ep21_all_writers_any_length, 6 | hedged | 570 | one_sided_high | one_sided_high | one_sided_high | one_sided_high |
| ep21_perfect, 6 | frame | 277 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21_perfect, 6 | general | 284 | not_distinct (row) | not_distinct (column, row) | not_distinct (row) | not_distinct (column, row) |
| ep21_perfect, 6 | obligation | 143 | not_distinct (column) | one_sided_high | not_distinct (column) | one_sided_high |
| ep21_perfect, 6 | hedged | 283 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21_necessity, 6 | frame | 277 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |
| ep21_necessity, 6 | general | 284 | not_distinct (row) | not_distinct (column) | not_distinct (row) | not_distinct (column) |
| ep21_necessity, 6 | obligation | 141 | not_distinct (column, row) | not_distinct (column, row) | not_distinct (column, row, score) | not_distinct (column, row, score) |
| ep21_necessity, 6 | hedged | 283 | not_distinct (score) | not_distinct (score) | not_distinct (score) | not_distinct (column, score) |

Not judged, old rule with all six:

| Pair set | stance | inferred |
| --- | ---: | ---: |
| ep17 | not_distinct (column, row) | not_distinct (column, row, score) |
| ep17_all_writers | not_distinct (column, row) | not_distinct (column, row, score, leakage) |
| ep21_any_length | not_distinct (column, row) | not_distinct (column, row, score) |
| ep21 | not_distinct (column, row) | not_distinct (column, row, score) |
| ep21_all_writers | not_distinct (column, row) | not_distinct (column, row, score, leakage) |
| ep21_all_writers_any_length | not_distinct (column, row) | not_distinct (column, row, score, leakage) |
| ep21_perfect | not_distinct (column, row) | not_distinct (column, row) |
| ep21_necessity | not_distinct (column, row) | not_distinct (column, row, score, leakage) |

### Margins of both rules, four judged dimensions as rivals

| Pair set, dimension | Old column margin | Largest other | Old row margin | Largest other | New column margin | Largest other | New row margin | Largest other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ep17, frame | 0.153 (0.120 to 0.183) | obligation 0.086 | 0.157 (0.127 to 0.190) | hedged 0.082 | 0.056 (0.024 to 0.094) | obligation 0.179 | 0.127 (0.107 to 0.140) | hedged 0.108 |
| ep17, general | 0.103 (0.070 to 0.133) | obligation 0.084 | -0.128 (-0.167 to -0.073) | obligation 0.315 | 0.024 (-0.045 to 0.055) | obligation 0.188 | 0.007 (-0.047 to 0.040) | obligation -0.205 |
| ep17, obligation | -0.173 (-0.213 to -0.129) | general 0.315 | 0.056 (0.021 to 0.073) | frame 0.086 | 0.090 (0.050 to 0.110) | general -0.205 | 0.084 (0.050 to 0.099) | hedged 0.211 |
| ep17, hedged | 0.030 (-0.011 to 0.065) | general 0.147 | 0.066 (0.046 to 0.095) | obligation -0.112 | 0.049 (0.012 to 0.105) | obligation 0.211 | 0.067 (0.041 to 0.119) | obligation -0.193 |
| ep17_all_writers, frame | 0.150 (0.122 to 0.183) | obligation 0.096 | 0.169 (0.136 to 0.205) | hedged 0.077 | 0.045 (0.013 to 0.083) | obligation 0.188 | 0.132 (0.118 to 0.145) | hedged 0.101 |
| ep17_all_writers, general | 0.067 (0.030 to 0.097) | obligation 0.082 | -0.221 (-0.259 to -0.169) | obligation 0.369 | 0.034 (-0.037 to 0.066) | obligation 0.175 | -0.020 (-0.072 to 0.013) | obligation -0.229 |
| ep17_all_writers, obligation | -0.223 (-0.261 to -0.183) | general 0.369 | 0.051 (0.019 to 0.076) | frame 0.096 | 0.079 (0.040 to 0.097) | general -0.229 | 0.120 (0.075 to 0.137) | frame 0.188 |
| ep17_all_writers, hedged | 0.042 (0.002 to 0.072) | general 0.120 | 0.055 (0.035 to 0.085) | obligation -0.106 | 0.069 (0.030 to 0.126) | obligation 0.162 | 0.043 (0.020 to 0.101) | obligation -0.188 |
| ep21_any_length, frame | 0.136 (0.103 to 0.168) | obligation 0.086 | 0.146 (0.117 to 0.181) | hedged 0.075 | 0.066 (0.032 to 0.104) | obligation 0.179 | 0.131 (0.106 to 0.149) | hedged 0.113 |
| ep21_any_length, general | 0.107 (0.063 to 0.151) | obligation 0.084 | 0.077 (0.035 to 0.123) | hedged 0.114 | 0.019 (-0.047 to 0.051) | obligation 0.188 | 0.101 (0.029 to 0.135) | obligation -0.106 |
| ep21_any_length, obligation | 0.030 (-0.012 to 0.067) | hedged -0.112 | 0.056 (0.021 to 0.073) | frame 0.086 | 0.102 (0.070 to 0.140) | hedged -0.193 | 0.084 (0.050 to 0.099) | hedged 0.211 |
| ep21_any_length, hedged | 0.064 (0.032 to 0.094) | general 0.114 | 0.066 (0.046 to 0.095) | obligation -0.112 | 0.049 (0.012 to 0.105) | obligation 0.211 | 0.067 (0.041 to 0.119) | obligation -0.193 |
| ep21, frame | 0.136 (0.103 to 0.168) | obligation 0.086 | 0.146 (0.117 to 0.181) | hedged 0.075 | 0.066 (0.032 to 0.104) | obligation 0.179 | 0.131 (0.106 to 0.149) | hedged 0.113 |
| ep21, general | 0.107 (0.063 to 0.151) | obligation 0.084 | 0.077 (0.035 to 0.123) | hedged 0.114 | 0.019 (-0.047 to 0.051) | obligation 0.188 | 0.101 (0.029 to 0.135) | obligation -0.106 |
| ep21, obligation | 0.030 (-0.012 to 0.067) | hedged -0.112 | 0.056 (0.021 to 0.073) | frame 0.086 | 0.102 (0.070 to 0.140) | hedged -0.193 | 0.084 (0.050 to 0.099) | hedged 0.211 |
| ep21, hedged | 0.064 (0.032 to 0.094) | general 0.114 | 0.066 (0.046 to 0.095) | obligation -0.112 | 0.049 (0.012 to 0.105) | obligation 0.211 | 0.067 (0.041 to 0.119) | obligation -0.193 |
| ep21_all_writers, frame | 0.134 (0.104 to 0.170) | obligation 0.096 | 0.159 (0.127 to 0.199) | hedged 0.071 | 0.057 (0.022 to 0.097) | obligation 0.189 | 0.137 (0.115 to 0.155) | hedged 0.108 |
| ep21_all_writers, general | 0.080 (0.032 to 0.127) | obligation 0.084 | 0.046 (0.001 to 0.098) | hedged 0.117 | 0.028 (-0.039 to 0.060) | obligation 0.181 | 0.085 (0.002 to 0.111) | obligation -0.124 |
| ep21_all_writers, obligation | 0.040 (-0.004 to 0.075) | hedged -0.105 | 0.050 (0.018 to 0.074) | frame 0.096 | 0.118 (0.085 to 0.154) | hedged -0.187 | 0.116 (0.069 to 0.130) | frame 0.189 |
| ep21_all_writers, hedged | 0.053 (0.022 to 0.087) | general 0.117 | 0.065 (0.045 to 0.094) | obligation -0.105 | 0.082 (0.044 to 0.138) | obligation 0.165 | 0.060 (0.036 to 0.117) | obligation -0.187 |
| ep21_all_writers_any_length, frame | 0.135 (0.104 to 0.170) | obligation 0.096 | 0.159 (0.126 to 0.198) | hedged 0.071 | 0.057 (0.023 to 0.096) | obligation 0.188 | 0.138 (0.114 to 0.157) | hedged 0.107 |
| ep21_all_writers_any_length, general | 0.065 (0.017 to 0.113) | obligation 0.082 | 0.032 (-0.014 to 0.085) | hedged 0.115 | 0.029 (-0.039 to 0.061) | obligation 0.175 | 0.080 (-0.004 to 0.106) | obligation -0.125 |
| ep21_all_writers_any_length, obligation | 0.041 (-0.003 to 0.076) | hedged -0.106 | 0.051 (0.019 to 0.076) | frame 0.096 | 0.120 (0.087 to 0.155) | hedged -0.188 | 0.120 (0.075 to 0.137) | frame 0.188 |
| ep21_all_writers_any_length, hedged | 0.046 (0.015 to 0.079) | general 0.115 | 0.055 (0.035 to 0.085) | obligation -0.106 | 0.069 (0.030 to 0.126) | obligation 0.162 | 0.043 (0.020 to 0.101) | obligation -0.188 |
| ep21_perfect, frame | 0.136 (0.103 to 0.168) | obligation 0.086 | 0.146 (0.115 to 0.172) | hedged 0.075 | 0.066 (0.032 to 0.104) | obligation 0.179 | 0.131 (0.106 to 0.149) | hedged 0.113 |
| ep21_perfect, general | 0.107 (0.063 to 0.151) | obligation 0.084 | 0.034 (-0.004 to 0.066) | obligation 0.157 | 0.019 (-0.047 to 0.051) | obligation 0.188 | 0.033 (-0.029 to 0.068) | obligation -0.174 |
| ep21_perfect, obligation | -0.021 (-0.066 to 0.015) | general 0.157 | 0.050 (0.015 to 0.066) | frame 0.086 | 0.136 (0.071 to 0.156) | general -0.174 | 0.099 (0.069 to 0.114) | hedged 0.211 |
| ep21_perfect, hedged | 0.064 (0.032 to 0.094) | general 0.114 | 0.095 (0.072 to 0.121) | obligation -0.083 | 0.049 (0.012 to 0.105) | obligation 0.211 | 0.090 (0.063 to 0.140) | obligation -0.171 |
| ep21_necessity, frame | 0.136 (0.103 to 0.168) | obligation 0.086 | 0.105 (0.074 to 0.134) | obligation 0.117 | 0.066 (0.032 to 0.104) | obligation 0.179 | 0.131 (0.106 to 0.149) | hedged 0.113 |
| ep21_necessity, general | 0.107 (0.063 to 0.151) | obligation 0.084 | 0.032 (-0.009 to 0.076) | obligation -0.159 | 0.019 (-0.047 to 0.051) | obligation 0.188 | 0.123 (0.088 to 0.144) | hedged 0.084 |
| ep21_necessity, obligation | -0.075 (-0.096 to -0.053) | general -0.159 | -0.001 (-0.028 to 0.016) | frame 0.086 | -0.003 (-0.029 to 0.032) | hedged -0.129 | -0.085 (-0.128 to -0.056) | hedged 0.211 |
| ep21_necessity, hedged | 0.064 (0.032 to 0.094) | general 0.114 | 0.087 (0.065 to 0.109) | obligation -0.091 | 0.049 (0.012 to 0.105) | obligation 0.211 | 0.132 (0.102 to 0.177) | obligation -0.129 |

### The other four conditions, four rivals

| Pair set, dimension | Largest score correlation (interval of its size) | With | Largest leakage | From | Writers, lowest | Generations, lowest / median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ep17, frame | 0.474 (0.436 to 0.518) | hedged | 0.267 | hedged | 0.945 | 0.812 / 0.876 |
| ep17, general | 0.306 (0.275 to 0.339) | hedged | 0.029 | hedged | 0.956 | 0.877 / 0.886 |
| ep17, obligation | 0.171 (0.126 to 0.212) | general | 0.066 | frame | 0.957 | 0.908 / 0.935 |
| ep17, hedged | 0.474 (0.436 to 0.518) | frame | 0.259 | frame | 0.968 | 0.958 / 0.962 |
| ep17_all_writers, frame | 0.414 (0.379 to 0.453) | hedged | 0.279 | hedged | 0.605 | 0.533 / 0.701 |
| ep17_all_writers, general | 0.288 (0.261 to 0.319) | hedged | 0.072 | obligation | 0.857 | 0.800 / 0.886 |
| ep17_all_writers, obligation | 0.219 (0.175 to 0.262) | general | 0.072 | hedged | 0.827 | 0.779 / 0.904 |
| ep17_all_writers, hedged | 0.414 (0.379 to 0.453) | frame | 0.212 | frame | 0.712 | 0.690 / 0.872 |
| ep21_any_length, frame | 0.474 (0.436 to 0.518) | hedged | 0.267 | hedged | 0.945 | 0.812 / 0.876 |
| ep21_any_length, general | 0.306 (0.275 to 0.339) | hedged | 0.029 | hedged | 0.956 | 0.877 / 0.886 |
| ep21_any_length, obligation | 0.171 (0.126 to 0.212) | general | 0.066 | frame | 0.957 | 0.908 / 0.935 |
| ep21_any_length, hedged | 0.474 (0.436 to 0.518) | frame | 0.259 | frame | 0.968 | 0.958 / 0.962 |
| ep21, frame | 0.474 (0.436 to 0.518) | hedged | 0.267 | hedged | 0.945 | 0.812 / 0.876 |
| ep21, general | 0.306 (0.275 to 0.339) | hedged | 0.029 | hedged | 0.956 | 0.877 / 0.886 |
| ep21, obligation | 0.171 (0.126 to 0.212) | general | 0.066 | frame | 0.957 | 0.908 / 0.935 |
| ep21, hedged | 0.474 (0.436 to 0.518) | frame | 0.259 | frame | 0.968 | 0.958 / 0.962 |
| ep21_all_writers, frame | 0.403 (0.368 to 0.444) | hedged | 0.254 | hedged | 0.612 | 0.533 / 0.706 |
| ep21_all_writers, general | 0.311 (0.283 to 0.341) | hedged | 0.072 | obligation | 0.857 | 0.759 / 0.844 |
| ep21_all_writers, obligation | 0.225 (0.180 to 0.266) | general | 0.080 | hedged | 0.797 | 0.754 / 0.904 |
| ep21_all_writers, hedged | 0.403 (0.368 to 0.444) | frame | 0.206 | frame | 0.718 | 0.696 / 0.864 |
| ep21_all_writers_any_length, frame | 0.414 (0.379 to 0.453) | hedged | 0.279 | hedged | 0.605 | 0.533 / 0.701 |
| ep21_all_writers_any_length, general | 0.288 (0.261 to 0.319) | hedged | 0.072 | obligation | 0.857 | 0.800 / 0.886 |
| ep21_all_writers_any_length, obligation | 0.219 (0.175 to 0.262) | general | 0.072 | hedged | 0.827 | 0.779 / 0.904 |
| ep21_all_writers_any_length, hedged | 0.414 (0.379 to 0.453) | frame | 0.212 | frame | 0.712 | 0.690 / 0.872 |
| ep21_perfect, frame | 0.474 (0.436 to 0.518) | hedged | 0.267 | hedged | 0.945 | 0.812 / 0.876 |
| ep21_perfect, general | 0.306 (0.279 to 0.339) | hedged | 0.177 | obligation | 0.956 | 0.877 / 0.886 |
| ep21_perfect, obligation | 0.277 (0.234 to 0.314) | general | 0.083 | general | 0.990 | 0.985 / 0.989 |
| ep21_perfect, hedged | 0.474 (0.436 to 0.518) | frame | 0.259 | frame | 0.968 | 0.958 / 0.962 |
| ep21_necessity, frame | 0.474 (0.436 to 0.518) | hedged | 0.323 | obligation | 0.945 | 0.812 / 0.876 |
| ep21_necessity, general | 0.306 (0.275 to 0.339) | hedged | 0.143 | obligation | 0.956 | 0.877 / 0.886 |
| ep21_necessity, obligation | 0.296 (0.232 to 0.337) | frame | 0.232 | frame | 0.865 | 0.605 / 0.808 |
| ep21_necessity, hedged | 0.474 (0.436 to 0.518) | frame | 0.259 | frame | 0.968 | 0.958 / 0.962 |

### Pole figures: as measured, with length and document removed, and on length-matched text

| Pair set, dimension, pole | Marked | AUC, all | Inside documents | Inside documents, length and document removed | Inside documents, length-matched | Marked with a partner | Median words, marked / marker-free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ep17, frame high | 4,053 | 0.730 (0.707 to 0.752) | 0.735 (0.721 to 0.745) | 0.709 (0.690 to 0.724) | 0.723 (0.705 to 0.736) | 99 % | 28 / 21 |
| ep17, general high | 1,447 | 0.706 (0.683 to 0.722) | 0.712 (0.684 to 0.728) | 0.708 (0.681 to 0.724) | 0.708 (0.682 to 0.720) | 99 % | 21 / 20 |
| ep17, general low | 12,620 | 0.590 (0.565 to 0.614) | 0.583 (0.556 to 0.628) | 0.616 (0.586 to 0.655) | 0.611 (0.581 to 0.658) | 99 % | 24 / 20 |
| ep17, obligation high | 912 | 0.781 (0.741 to 0.802) | 0.795 (0.778 to 0.809) | 0.788 (0.770 to 0.801) | 0.799 (0.777 to 0.812) | 100 % | 27 / 21 |
| ep17, hedged high | 1,703 | 0.770 (0.750 to 0.795) | 0.760 (0.732 to 0.807) | 0.709 (0.661 to 0.766) | 0.731 (0.687 to 0.774) | 98 % | 27 / 21 |
| ep17_all_writers, frame high | 4,053 | 0.737 (0.719 to 0.758) | 0.733 (0.720 to 0.746) | 0.706 (0.691 to 0.721) | 0.718 (0.702 to 0.734) | 99 % | 28 / 21 |
| ep17_all_writers, general high | 1,447 | 0.698 (0.676 to 0.716) | 0.709 (0.681 to 0.725) | 0.706 (0.676 to 0.720) | 0.704 (0.678 to 0.716) | 99 % | 21 / 20 |
| ep17_all_writers, general low | 12,620 | 0.567 (0.542 to 0.591) | 0.567 (0.541 to 0.614) | 0.603 (0.574 to 0.643) | 0.598 (0.568 to 0.647) | 99 % | 24 / 20 |
| ep17_all_writers, obligation high | 912 | 0.791 (0.750 to 0.812) | 0.808 (0.791 to 0.820) | 0.801 (0.783 to 0.813) | 0.812 (0.790 to 0.823) | 100 % | 27 / 21 |
| ep17_all_writers, hedged high | 1,703 | 0.745 (0.727 to 0.769) | 0.731 (0.706 to 0.777) | 0.673 (0.633 to 0.725) | 0.694 (0.658 to 0.737) | 98 % | 27 / 21 |
| ep21_any_length, frame high | 3,305 | 0.734 (0.707 to 0.758) | 0.745 (0.728 to 0.759) | 0.716 (0.692 to 0.734) | 0.733 (0.715 to 0.745) | 99 % | 28 / 21 |
| ep21_any_length, general high | 1,442 | 0.703 (0.680 to 0.719) | 0.707 (0.681 to 0.724) | 0.704 (0.676 to 0.720) | 0.703 (0.679 to 0.716) | 99 % | 21 / 20 |
| ep21_any_length, general low | 3,624 | 0.653 (0.606 to 0.698) | 0.658 (0.609 to 0.721) | 0.699 (0.654 to 0.757) | 0.698 (0.645 to 0.767) | 99 % | 26 / 20 |
| ep21_any_length, obligation high | 912 | 0.781 (0.741 to 0.802) | 0.795 (0.778 to 0.809) | 0.788 (0.770 to 0.801) | 0.799 (0.777 to 0.812) | 100 % | 27 / 21 |
| ep21_any_length, hedged high | 1,703 | 0.770 (0.750 to 0.795) | 0.760 (0.732 to 0.807) | 0.709 (0.661 to 0.766) | 0.731 (0.687 to 0.774) | 98 % | 27 / 21 |
| ep21, frame high | 3,305 | 0.734 (0.707 to 0.758) | 0.745 (0.728 to 0.759) | 0.716 (0.692 to 0.734) | 0.733 (0.715 to 0.745) | 99 % | 28 / 21 |
| ep21, stance high | 51 | 0.818 (0.776 to 0.870) | 0.806 (0.715 to 0.882) | 0.781 (0.670 to 0.867) | 0.815 (0.748 to 0.886) | 100 % | 29 / 21 |
| ep21, stance low | 324 | 0.687 (0.645 to 0.732) | 0.629 (0.531 to 0.652) | 0.648 (0.567 to 0.667) | 0.658 (0.561 to 0.680) | 99 % | 24 / 21 |
| ep21, inferred high | 273 | 0.606 (0.555 to 0.644) | 0.625 (0.577 to 0.650) | 0.622 (0.574 to 0.647) | 0.615 (0.559 to 0.645) | 100 % | 30 / 21 |
| ep21, inferred low | 186 | 0.592 (0.530 to 0.668) | 0.569 (0.499 to 0.624) | 0.571 (0.501 to 0.625) | 0.563 (0.480 to 0.633) | 99 % | 25 / 21 |
| ep21, general high | 1,442 | 0.703 (0.680 to 0.719) | 0.707 (0.681 to 0.724) | 0.704 (0.676 to 0.720) | 0.703 (0.679 to 0.716) | 99 % | 21 / 20 |
| ep21, general low | 3,624 | 0.653 (0.606 to 0.698) | 0.658 (0.609 to 0.721) | 0.699 (0.654 to 0.757) | 0.698 (0.645 to 0.767) | 99 % | 26 / 20 |
| ep21, obligation high | 912 | 0.781 (0.741 to 0.802) | 0.795 (0.778 to 0.809) | 0.788 (0.770 to 0.801) | 0.799 (0.777 to 0.812) | 100 % | 27 / 21 |
| ep21, hedged high | 1,703 | 0.770 (0.750 to 0.795) | 0.760 (0.732 to 0.807) | 0.709 (0.661 to 0.766) | 0.731 (0.687 to 0.774) | 98 % | 27 / 21 |
| ep21_all_writers, frame high | 3,305 | 0.743 (0.722 to 0.765) | 0.745 (0.730 to 0.759) | 0.716 (0.696 to 0.734) | 0.730 (0.714 to 0.743) | 99 % | 28 / 21 |
| ep21_all_writers, general high | 1,442 | 0.702 (0.679 to 0.719) | 0.709 (0.682 to 0.726) | 0.707 (0.678 to 0.723) | 0.706 (0.680 to 0.718) | 99 % | 21 / 20 |
| ep21_all_writers, general low | 3,624 | 0.619 (0.568 to 0.668) | 0.627 (0.570 to 0.694) | 0.673 (0.622 to 0.737) | 0.671 (0.609 to 0.748) | 99 % | 26 / 20 |
| ep21_all_writers, obligation high | 912 | 0.788 (0.747 to 0.809) | 0.805 (0.788 to 0.818) | 0.798 (0.780 to 0.810) | 0.809 (0.787 to 0.820) | 100 % | 27 / 21 |
| ep21_all_writers, hedged high | 1,703 | 0.759 (0.740 to 0.783) | 0.747 (0.721 to 0.793) | 0.693 (0.651 to 0.747) | 0.714 (0.674 to 0.756) | 98 % | 27 / 21 |
| ep21_all_writers_any_length, frame high | 3,305 | 0.743 (0.722 to 0.765) | 0.745 (0.729 to 0.758) | 0.715 (0.695 to 0.733) | 0.729 (0.713 to 0.743) | 99 % | 28 / 21 |
| ep21_all_writers_any_length, general high | 1,442 | 0.696 (0.674 to 0.712) | 0.704 (0.678 to 0.721) | 0.701 (0.673 to 0.717) | 0.700 (0.675 to 0.712) | 99 % | 21 / 20 |
| ep21_all_writers_any_length, general low | 3,624 | 0.601 (0.547 to 0.652) | 0.614 (0.553 to 0.684) | 0.659 (0.605 to 0.726) | 0.657 (0.591 to 0.736) | 99 % | 26 / 20 |
| ep21_all_writers_any_length, obligation high | 912 | 0.791 (0.750 to 0.812) | 0.808 (0.791 to 0.820) | 0.801 (0.783 to 0.813) | 0.812 (0.790 to 0.823) | 100 % | 27 / 21 |
| ep21_all_writers_any_length, hedged high | 1,703 | 0.745 (0.727 to 0.769) | 0.731 (0.706 to 0.777) | 0.673 (0.633 to 0.725) | 0.694 (0.658 to 0.737) | 98 % | 27 / 21 |
| ep21_perfect, frame high | 3,305 | 0.734 (0.707 to 0.758) | 0.745 (0.728 to 0.759) | 0.716 (0.692 to 0.734) | 0.733 (0.715 to 0.745) | 99 % | 28 / 21 |
| ep21_perfect, general high | 1,442 | 0.703 (0.680 to 0.719) | 0.707 (0.681 to 0.724) | 0.704 (0.676 to 0.720) | 0.703 (0.679 to 0.716) | 99 % | 21 / 20 |
| ep21_perfect, general low | 3,624 | 0.653 (0.606 to 0.698) | 0.658 (0.609 to 0.721) | 0.699 (0.654 to 0.757) | 0.698 (0.645 to 0.767) | 99 % | 26 / 20 |
| ep21_perfect, obligation high | 912 | 0.771 (0.724 to 0.798) | 0.810 (0.796 to 0.821) | 0.802 (0.788 to 0.813) | 0.814 (0.794 to 0.822) | 100 % | 27 / 21 |
| ep21_perfect, hedged high | 1,703 | 0.770 (0.750 to 0.795) | 0.760 (0.732 to 0.807) | 0.709 (0.661 to 0.766) | 0.731 (0.687 to 0.774) | 98 % | 27 / 21 |
| ep21_necessity, frame high | 3,305 | 0.734 (0.707 to 0.758) | 0.745 (0.728 to 0.759) | 0.716 (0.692 to 0.734) | 0.733 (0.715 to 0.745) | 99 % | 28 / 21 |
| ep21_necessity, general high | 1,442 | 0.703 (0.680 to 0.719) | 0.707 (0.681 to 0.724) | 0.704 (0.676 to 0.720) | 0.703 (0.679 to 0.716) | 99 % | 21 / 20 |
| ep21_necessity, general low | 3,624 | 0.653 (0.606 to 0.698) | 0.658 (0.609 to 0.721) | 0.699 (0.654 to 0.757) | 0.698 (0.645 to 0.767) | 99 % | 26 / 20 |
| ep21_necessity, obligation high | 912 | 0.664 (0.630 to 0.690) | 0.626 (0.598 to 0.660) | 0.620 (0.591 to 0.655) | 0.627 (0.599 to 0.660) | 100 % | 27 / 21 |
| ep21_necessity, hedged high | 1,703 | 0.770 (0.750 to 0.795) | 0.760 (0.732 to 0.807) | 0.709 (0.661 to 0.766) | 0.731 (0.687 to 0.774) | 98 % | 27 / 21 |

### Poles: measured or declared absent (ep21)

| Dimension | High pole: families | High pole | Low pole: families | Low pole |
| --- | ---: | ---: | ---: | ---: |
| frame | reporting_verbs, source_phrases, citations, quotations | measured | none | declared absent |
| stance | others_stance | measured | own_stance | measured |
| inferred | inferential_connectives, epistemic_must, evidential_verbs | measured | perception_record_verbs | not measured |
| general | bare_plural_subject, indefinite_subject, habitual_adverbs, restrictive_when | measured | single_occasions, dates_times, definite_occasions | measured |
| obligation | deontic_modals, directive_phrases, imperatives | measured | none | declared absent |
| hedged | epistemic_adverbs, appearance_verbs, hedging_modals | measured | none | declared absent |

### The particular pole, control for the past auxiliary and for the, this and that (ep21, general direction)

| Group | Sentences | against marker-free (26,250) | against marker-free with the, this or that (21,420) |
| --- | ---: | ---: | ---: |
| all low-marked | 3,624 | 0.658 (0.609 to 0.721) | 0.646 (0.599 to 0.705) |
| low-marked without a past auxiliary | 1,776 | 0.627 (0.581 to 0.683) | 0.615 (0.570 to 0.668) |
| past auxiliary, no marker | 9,501 | 0.568 (0.542 to 0.614) | 0.556 (0.528 to 0.602) |

### Coverage-free table, headline writers: AUC of each marked group inside documents, on each direction

| Marked group (sentences) | on frame | on stance | on inferred | on general | on obligation | on hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame high (3,305) | 0.745 | 0.615 | 0.415 | 0.531 | 0.498 | 0.613 |
| stance high (51) | 0.894 | 0.806 | 0.488 | 0.615 | 0.430 | 0.669 |
| stance low (324) | 0.732 | 0.371 | 0.530 | 0.436 | 0.348 | 0.724 |
| inferred high (273) | 0.540 | 0.315 | 0.625 | 0.455 | 0.294 | 0.678 |
| inferred low (186) | 0.428 | 0.449 | 0.431 | 0.414 | 0.354 | 0.487 |
| general high (1,442) | 0.514 | 0.615 | 0.508 | 0.707 | 0.584 | 0.584 |
| general low (3,624) | 0.514 | 0.543 | 0.496 | 0.342 | 0.394 | 0.439 |
| obligation high (912) | 0.679 | 0.540 | 0.389 | 0.688 | 0.795 | 0.711 |
| hedged high (1,703) | 0.563 | 0.449 | 0.664 | 0.501 | 0.307 | 0.760 |

### Coverage-free table, all writers: AUC of each marked group inside documents, on each direction

| Marked group (sentences) | on frame | on stance | on inferred | on general | on obligation | on hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame high (3,305) | 0.745 | 0.604 | 0.410 | 0.539 | 0.488 | 0.608 |
| stance high (51) | 0.873 | 0.798 | 0.435 | 0.628 | 0.437 | 0.654 |
| stance low (324) | 0.710 | 0.368 | 0.535 | 0.426 | 0.347 | 0.705 |
| inferred high (273) | 0.556 | 0.321 | 0.653 | 0.462 | 0.292 | 0.679 |
| inferred low (186) | 0.448 | 0.456 | 0.434 | 0.432 | 0.332 | 0.517 |
| general high (1,442) | 0.503 | 0.617 | 0.491 | 0.709 | 0.614 | 0.586 |
| general low (3,624) | 0.526 | 0.540 | 0.489 | 0.373 | 0.376 | 0.444 |
| obligation high (912) | 0.689 | 0.537 | 0.406 | 0.681 | 0.805 | 0.665 |
| hedged high (1,703) | 0.553 | 0.454 | 0.651 | 0.502 | 0.313 | 0.747 |

### The two half directions of the prescriptive pairs

Cosine 0.125; Spearman of their scores 0.141. Pairs: {'obligation': {'perfect': 143, 'necessity': 141}}.

| Figure | perfect in the low pole | necessity in the low pole | both (ep21) |
| --- | ---: | ---: | ---: |
| correlation with the headline score | 0.884 | 0.563 | 1.000 |
| correlation with the frame score | -0.066 | 0.296 | 0.074 |
| correlation with the stance score | -0.037 | 0.275 | 0.089 |
| correlation with the inferred score | -0.423 | -0.660 | -0.657 |
| correlation with the general score | 0.277 | -0.106 | 0.171 |
| correlation with the hedged score | 0.085 | -0.140 | -0.005 |
| frame markers with this score (Spearman) | -0.055 | 0.117 | 0.010 |
| stance markers with this score (Spearman) | 0.009 | 0.047 | 0.027 |
| inferred markers with this score (Spearman) | -0.001 | -0.038 | -0.018 |
| general markers with this score (Spearman) | 0.157 | -0.159 | 0.049 |
| obligation markers with this score (Spearman) | 0.136 | 0.084 | 0.142 |
| hedged markers with this score (Spearman) | -0.083 | -0.091 | -0.112 |
| AUC of frame high | 0.454 | 0.586 | 0.498 |
| AUC of stance high | 0.379 | 0.555 | 0.430 |
| AUC of stance low | 0.371 | 0.350 | 0.348 |
| AUC of inferred high | 0.330 | 0.340 | 0.294 |
| AUC of inferred low | 0.303 | 0.521 | 0.354 |
| AUC of general high | 0.644 | 0.452 | 0.584 |
| AUC of general low | 0.326 | 0.566 | 0.394 |
| AUC of obligation high | 0.810 | 0.626 | 0.795 |
| AUC of hedged high | 0.329 | 0.371 | 0.307 |

### Marker-free sentences with a modal (groups of run ep17)

obligation: against 37,740 sentences without a marker or a word of the wide family.

| Group | Sentences | ep17 | ep21 | ep21_all_writers | ep21_perfect | ep21_necessity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| must | 545 | 0.694 (0.645 to 0.741) | 0.694 (0.645 to 0.741) | 0.713 (0.662 to 0.751) | 0.750 (0.705 to 0.779) | 0.468 (0.427 to 0.541) |
| should or shall | 871 | 0.683 (0.619 to 0.706) | 0.683 (0.619 to 0.706) | 0.688 (0.625 to 0.711) | 0.697 (0.636 to 0.718) | 0.568 (0.523 to 0.593) |
| have to or need to | 622 | 0.564 (0.534 to 0.598) | 0.564 (0.534 to 0.598) | 0.564 (0.532 to 0.598) | 0.567 (0.541 to 0.591) | 0.531 (0.498 to 0.569) |
| should have or must have | 148 | 0.310 (0.265 to 0.376) | 0.310 (0.265 to 0.376) | 0.302 (0.257 to 0.372) | 0.287 (0.242 to 0.366) | 0.481 (0.436 to 0.500) |
| marked high in lexicon 4 | 912 | 0.795 (0.778 to 0.809) | 0.795 (0.778 to 0.809) | 0.805 (0.788 to 0.818) | 0.810 (0.796 to 0.821) | 0.626 (0.598 to 0.660) |

hedged: against 36,866 sentences without a marker or a word of the wide family.

| Group | Sentences | ep17 | ep21 | ep21_all_writers |
| --- | ---: | ---: | ---: | ---: |
| may, might or could | 2,588 | 0.740 (0.728 to 0.766) | 0.740 (0.728 to 0.766) | 0.738 (0.724 to 0.761) |
| marked high in lexicon 4 | 1,376 | 0.748 (0.711 to 0.804) | 0.748 (0.711 to 0.804) | 0.735 (0.699 to 0.793) |


### Pairs outside 15 to 30 words

| Dimension, writer | Pairs | Inside | Outside | A pole under 15 | A pole over 30 | In the headline directions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, deepseek | 141 | 130 | 11 | 10 | 1 | no |
| frame, minimax | 133 | 126 | 7 | 0 | 7 | no |
| frame, claude | 143 | 143 | 0 | 0 | 0 | yes |
| frame, claude_b | 134 | 134 | 0 | 0 | 0 | yes |
| stance, deepseek | 144 | 88 | 56 | 56 | 0 | no |
| stance, minimax | 144 | 137 | 7 | 7 | 0 | yes |
| stance, claude | 144 | 144 | 0 | 0 | 0 | yes |
| inferred, deepseek | 136 | 126 | 10 | 5 | 5 | no |
| inferred, minimax | 128 | 120 | 8 | 5 | 3 | no |
| inferred, claude | 144 | 144 | 0 | 0 | 0 | yes |
| inferred, claude_b | 131 | 131 | 0 | 0 | 0 | yes |
| general, deepseek | 144 | 37 | 107 | 107 | 0 | no |
| general, minimax | 144 | 144 | 0 | 0 | 0 | no |
| general, claude | 143 | 143 | 0 | 0 | 0 | yes |
| general, claude_b | 141 | 141 | 0 | 0 | 0 | yes |
| obligation, deepseek | 125 | 104 | 21 | 18 | 3 | no |
| obligation, minimax | 143 | 137 | 6 | 6 | 0 | no |
| obligation, claude | 143 | 143 | 0 | 0 | 0 | yes |
| obligation, claude_b | 141 | 141 | 0 | 0 | 0 | yes |
| hedged, deepseek | 143 | 42 | 101 | 99 | 2 | no |
| hedged, minimax | 144 | 137 | 7 | 0 | 7 | no |
| hedged, claude | 142 | 142 | 0 | 0 | 0 | yes |
| hedged, claude_b | 141 | 141 | 0 | 0 | 0 | yes |

Direction scores and length (Spearman with the word count):

| Pair set | frame | stance | inferred | general | obligation | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ep17 | 0.189 | 0.148 | 0.007 | 0.272 | 0.092 | 0.419 |
| ep17_all_writers | 0.217 | 0.166 | 0.026 | 0.297 | 0.087 | 0.451 |
| ep21_any_length | 0.189 | 0.148 | 0.007 | 0.272 | 0.092 | 0.419 |
| ep21 | 0.189 | 0.148 | 0.007 | 0.272 | 0.092 | 0.419 |
| ep21_all_writers | 0.216 | 0.162 | 0.025 | 0.302 | 0.090 | 0.446 |
| ep21_all_writers_any_length | 0.217 | 0.166 | 0.026 | 0.297 | 0.087 | 0.451 |
| ep21_perfect | 0.189 | 0.148 | 0.007 | 0.272 | 0.066 | 0.419 |
| ep21_necessity | 0.189 | 0.148 | 0.007 | 0.272 | 0.093 | 0.419 |

### Agreement and coverage (ep21)

| Dimension | Marked high / low | Marker-free | Coverage | Agreement | 95 % interval | Shuffled poles, mean size | Marked only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 3,305 / 0 | 37,487 | 8.2 % | 0.222 | 0.190 to 0.250 | 0.046 | 0.100 |
| stance | 51 / 324 | 40,455 | 0.9 % | 0.068 | 0.056 to 0.080 | 0.029 | 0.497 |
| inferred | 273 / 186 | 40,371 | 1.1 % | 0.037 | 0.025 to 0.048 | 0.010 | 0.318 |
| general | 1,442 / 3,624 | 26,250 | 12.4 % | 0.191 | 0.150 to 0.240 | 0.076 | 0.496 |
| obligation | 912 / 0 | 37,740 | 2.2 % | 0.142 | 0.104 to 0.171 | 0.051 | 0.045 |
| hedged | 1,703 / 0 | 36,866 | 4.2 % | 0.178 | 0.161 to 0.199 | 0.051 | 0.141 |

### Correlation between the direction scores (ep21)

|  | frame | stance | inferred | general | obligation | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.144 | -0.228 | 0.124 | 0.074 | 0.474 |
| stance | 0.144 | 1.000 | -0.130 | 0.132 | 0.089 | -0.209 |
| inferred | -0.228 | -0.130 | 1.000 | 0.075 | -0.657 | 0.080 |
| general | 0.124 | 0.132 | 0.075 | 1.000 | 0.171 | 0.306 |
| obligation | 0.074 | 0.089 | -0.657 | 0.171 | 1.000 | -0.005 |
| hedged | 0.474 | -0.209 | 0.080 | 0.306 | -0.005 | 1.000 |

### The same with length and document removed

|  | frame | stance | inferred | general | obligation | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.130 | -0.272 | 0.053 | 0.070 | 0.435 |
| stance | 0.130 | 1.000 | -0.158 | 0.155 | 0.114 | -0.213 |
| inferred | -0.272 | -0.158 | 1.000 | 0.060 | -0.650 | 0.067 |
| general | 0.053 | 0.155 | 0.060 | 1.000 | 0.153 | 0.187 |
| obligation | 0.070 | 0.114 | -0.650 | 0.153 | 1.000 | -0.059 |
| hedged | 0.435 | -0.213 | 0.067 | 0.187 | -0.059 | 1.000 |

### Markers (row) by direction (column), Spearman (ep21)

|  | frame | stance | inferred | general | obligation | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.222 | 0.099 | -0.089 | 0.036 | 0.010 | 0.075 |
| stance | -0.057 | 0.068 | -0.012 | 0.001 | 0.027 | -0.065 |
| inferred | 0.028 | -0.027 | 0.037 | 0.010 | -0.018 | 0.046 |
| general | -0.018 | -0.062 | 0.043 | 0.191 | 0.049 | 0.114 |
| obligation | 0.086 | 0.039 | -0.062 | 0.084 | 0.142 | 0.082 |
| hedged | 0.059 | -0.045 | 0.097 | 0.028 | -0.112 | 0.178 |

### Correlation of the direction scores with those of run ep17

| Pair set | frame | stance | inferred | general | obligation | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ep17 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ep17_all_writers | 0.967 | 0.990 | 0.938 | 0.981 | 0.988 | 0.970 |
| ep21_any_length | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ep21 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ep21_all_writers | 0.971 | 0.995 | 0.944 | 0.989 | 0.989 | 0.976 |
| ep21_all_writers_any_length | 0.967 | 0.990 | 0.938 | 0.981 | 0.988 | 0.970 |
| ep21_perfect | 1.000 | 1.000 | 1.000 | 1.000 | 0.884 | 1.000 |
| ep21_necessity | 1.000 | 1.000 | 1.000 | 1.000 | 0.563 | 1.000 |

### What changes the headline answers: one writer or one generation left out

| Left out | Dimension | Old rule, four | New rule, four |
| --- | ---: | ---: | ---: |
| without writer claude | frame | not_distinct (score) | not_distinct (score) |
| without writer claude | general | two_sided | not_distinct (column) |
| without writer claude | obligation | not_distinct (column) | one_sided_high |
| without writer claude | hedged | not_distinct (score) | not_distinct (score) |
| without writer claude_b | frame | not_distinct (score) | not_distinct (score) |
| without writer claude_b | general | two_sided | not_distinct (column) |
| without writer claude_b | obligation | not_distinct (column) | one_sided_high |
| without writer claude_b | hedged | not_distinct (score) | not_distinct (column, score) |
| without writer minimax | frame | not_distinct (score) | not_distinct (score) |
| without writer minimax | general | two_sided | not_distinct (column) |
| without writer minimax | obligation | not_distinct (column) | one_sided_high |
| without writer minimax | hedged | not_distinct (score) | not_distinct (score) |
| without generation 1 | frame | one_sided_high | one_sided_high |
| without generation 1 | general | two_sided | not_distinct (column) |
| without generation 1 | obligation | one_sided_high | one_sided_high |
| without generation 1 | hedged | one_sided_high | one_sided_high |
| without generation 2 | frame | not_distinct (score) | not_distinct (score) |
| without generation 2 | general | two_sided | not_distinct (column) |
| without generation 2 | obligation | not_distinct (column) | one_sided_high |
| without generation 2 | hedged | not_distinct (score) | not_distinct (column, score) |

### Writers whose pairs failed the read of ep17: directions from their pairs alone, inside the length bounds

| Dimension, writer | Pairs | Correlation with the headline score | High pole inside documents |
| --- | ---: | ---: | ---: |
| frame, deepseek | 130 | 0.752 | 0.701 |
| frame, minimax | 126 | 0.718 | 0.710 |
| stance, deepseek | 88 | 0.912 | 0.758 |
| inferred, deepseek | 126 | 0.716 | 0.666 |
| inferred, minimax | 120 | 0.611 | 0.641 |
| general, deepseek | 37 | 0.918 | 0.713 |
| general, minimax | 144 | 0.896 | 0.698 |
| obligation, deepseek | 104 | 0.958 | 0.829 |
| obligation, minimax | 137 | 0.850 | 0.772 |
| hedged, deepseek | 42 | 0.891 | 0.696 |
| hedged, minimax | 137 | 0.774 | 0.690 |

### Unit comparison (as in ep17, not part of this assignment)

| Unit, measure | Figure | Control: mean of the member sentences | Effect |
| --- | ---: | ---: | ---: |
| sentence, pole_auc | 0.754 (0.741 to 0.762) | 0.754 (0.741 to 0.762) | 0.000 (0.000 to 0.000) |
| window2, pole_auc | 0.696 (0.682 to 0.703) | 0.714 (0.701 to 0.721) | -0.018 (-0.021 to -0.015) |
| window3, pole_auc | 0.670 (0.657 to 0.679) | 0.696 (0.682 to 0.703) | -0.026 (-0.029 to -0.022) |
| sentence, stability | 0.957 (0.955 to 0.958) | 0.957 (0.955 to 0.958) | 0.000 (0.000 to 0.000) |
| window2, stability | 0.959 (0.956 to 0.961) | 0.960 (0.957 to 0.962) | -0.001 (-0.002 to -0.001) |
| window3, stability | 0.960 (0.957 to 0.962) | 0.962 (0.959 to 0.964) | -0.002 (-0.003 to -0.001) |

Favoured: None.

### Blind reading: 15 items per group

| Dimension, pass | Top fiftieth as high | Top tenth as high | Marker-free of the top tenth as high | Bottom tenth as low | Bottom tenth as high | Middle as high / low | Top fiftieth / tenth as low | Non-sentences, all groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, first | 9 of 15 | 8 of 15 | 1 of 8 | 13 of 15 | 0 of 15 | 2 / 12 | 6 / 5 | 3 |
| frame, second | 9 of 15 | 8 of 15 | 1 of 8 | 13 of 15 | 0 of 15 | 2 / 12 | 6 / 5 | 3 |
| general, first | 11 of 15 | 6 of 15 | 4 of 8 | 11 of 15 | 0 of 15 | 1 / 10 | 4 / 4 | 2 |
| general, second | 11 of 15 | 5 of 15 | 3 of 8 | 12 of 15 | 0 of 15 | 1 / 11 | 4 / 6 | 2 |
| obligation, first | 2 of 15 | 2 of 15 | 1 of 14 | 15 of 15 | 0 of 15 | 0 / 15 | 11 / 12 | 0 |
| obligation, second | 2 of 15 | 2 of 15 | 1 of 14 | 15 of 15 | 0 of 15 | 0 / 15 | 12 / 11 | 0 |
| hedged, first | 4 of 15 | 3 of 15 | 1 of 12 | 12 of 15 | 0 of 15 | 0 / 13 | 8 / 9 | 2 |
| hedged, second | 5 of 15 | 3 of 15 | 1 of 12 | 12 of 15 | 0 of 15 | 0 / 14 | 8 / 11 | 2 |

| Agreement of the two passes | Items | Same label | Share | Kappa |
| --- | ---: | ---: | ---: | ---: |
| frame | 60 | 60 | 1.000 | 1.000 |
| general | 60 | 55 | 0.917 | 0.866 |
| obligation | 60 | 58 | 0.967 | 0.843 |
| hedged | 60 | 56 | 0.933 | 0.851 |
| all | 240 | 229 | 0.954 | 0.906 |

### Marker deletion: share of the gap to the marker-free mean that closes

| Dimension and pole | Sentences | Gap before | Closed by deletion | Closed by random words |
| --- | ---: | ---: | ---: | ---: |
| frame high | 200 | 0.0578 | 30 % | -0 % |
| stance high | 50 | 0.0767 | 20 % | 0 % |
| stance low | 200 | -0.0370 | 20 % | 2 % |
| inferred high | 200 | 0.0282 | 11 % | -2 % |
| inferred low | 182 | -0.0310 | 84 % | -5 % |
| general high | 200 | 0.0443 | 37 % | 7 % |
| general low | 200 | -0.0387 | 10 % | -10 % |
| obligation high | 200 | 0.0944 | -2 % | 2 % |
| hedged high | 200 | 0.0730 | 42 % | 1 % |

### Every marker family of lexicon 6: precision, last read, hits and cancelled hits

| Family | Dimension, pole | Right / wrong / unclear | Precision | Last read, frame | Seed | Hits | Cancelled by `unless` | Sentences with a cancelled hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reporting_verbs | frame high | 35 / 13 / 2 | 0.70 | 2026-12-05, version 2 (ep21) | 2121 | 1,982 | no pattern | no pattern |
| source_phrases | frame high | 22 / 8 / 0 | 0.73 | 2026-12-04, version 1 (ep15) | 1501 | 294 | no pattern | no pattern |
| citations | frame high | 21 / 4 / 5 | 0.70 | 2026-12-04, version 1 (ep15) | 1501 | 752 | no pattern | no pattern |
| quotations | frame high | 41 / 6 / 3 | 0.82 | 2026-12-05, version 2 (ep21) | 2122 | 902 | no pattern | no pattern |
| others_stance | stance high | 23 / 2 / 5 | 0.77 | 2026-12-04, version 2 (ep11) | 1911 | 51 | no pattern | no pattern |
| own_stance | stance low | 27 / 2 / 1 | 0.90 | 2026-12-04, version 1 (ep15) | 1502 | 328 | no pattern | no pattern |
| inferential_connectives | inferred high | 24 / 2 / 3 | 0.83 | 2026-12-04, version 2 (ep11) | 1911 | 34 | no pattern | no pattern |
| epistemic_must | inferred high | 16 / 3 / 2 | 0.76 | 2026-12-04, version 1 (ep15) | 1502 | 23 | no pattern | no pattern |
| evidential_verbs | inferred high | 23 / 5 / 2 | 0.77 | 2026-12-04, version 2 (ep17) | 1711 | 220 | 37 | 37 |
| perception_record_verbs | inferred low | 24 / 3 / 3 | 0.80 | 2026-12-04, version 2 (ep17) | 1711 | 186 | no pattern | no pattern |
| bare_plural_subject | general high | 21 / 3 / 6 | 0.70 | 2026-12-04, version 1 (ep15) | 1502 | 514 | 74 | 74 |
| indefinite_subject | general high | 23 / 3 / 4 | 0.77 | 2026-12-04, version 1 (ep15) | 1502 | 174 | 18 | 18 |
| habitual_adverbs | general high | 25 / 4 / 1 | 0.83 | 2026-12-04, version 1 (ep15) | 1502 | 595 | 393 | 381 |
| restrictive_when | general high | 21 / 3 / 6 | 0.70 | 2026-12-04, version 1 (ep15) | 1502 | 246 | 163 | 163 |
| single_occasions | general low | 28 / 1 / 1 | 0.93 | 2026-12-04, version 1 (ep15) | 1501 | 449 | no pattern | no pattern |
| dates_times | general low | 25 / 3 / 2 | 0.83 | 2026-12-04, version 1 (ep15) | 1501 | 2,501 | no pattern | no pattern |
| deontic_modals | obligation high | 25 / 3 / 2 | 0.83 | 2026-12-04, version 2 (ep11) | 1911 | 600 | 23 | 21 |
| directive_phrases | obligation high | 23 / 6 / 1 | 0.77 | 2026-12-04, version 1 (ep15) | 1502 | 212 | no pattern | no pattern |
| imperatives | obligation high | 27 / 2 / 1 | 0.90 | 2026-12-04, version 1 (ep15) | 1502 | 126 | no pattern | no pattern |
| epistemic_adverbs | hedged high | 23 / 3 / 4 | 0.77 | 2026-12-04, version 1 (ep15) | 1502 | 927 | no pattern | no pattern |
| appearance_verbs | hedged high | 27 / 1 / 2 | 0.90 | 2026-12-04, version 1 (ep15) | 1502 | 488 | no pattern | no pattern |
| hedging_modals | hedged high | 22 / 7 / 1 | 0.73 | 2026-12-04, version 2 (ep17) | 1711 | 376 | 20 | 18 |
| definite_occasions | general low | 48 / 1 / 1 | 0.96 | 2026-12-05, version 2 (ep21) | 2121 | 1,336 | no pattern | no pattern |

40,830 sentences without duplicates; 693 have a cancelled hit of at least one family. Reads of version 1 of the frame: 14 of 23 families.

## Reproduction

The ep17 headline set was computed again: 36 figures, largest difference from the published ones 0.0; 18 of 18 marker counts equal.

The two test gaps of EP-17 are closed. Each new test fails when the code it guards is broken: without the equal-length half of the frame control check (`{} != {'control_length': 1}`),
and with windows scored as joined text (`[0.0, 1.0] != [1, 1]`).

## Deviations

1. **The second blind pass is not "without the first labels", as the frozen text says.** It was saved 13 s after the first, in the same session, with the first labels still in the evaluator's
   context. The items had other numbers and another order. The agreement of 0.954 (kappa 0.906) therefore shows no reliability.
2. Both blind passes were fast: the 240 first labels were saved 20 s after the items were shown. Texts were shown cut, at 270 characters in the first pass and about 135 in the second. The labels were saved before the run computed any score.
3. Marker reads were as fast (see the findings table). Development samples (seeds 2101 to 2104) were looked at before, and can overlap with the counted samples.
4. Length is checked when pairs are selected for the run, not in the writer's filter: writer calls and the tracked pair files were out of scope.
5. The ep11 set is no longer computed again; ep17 took its place as the comparison.
6. The marker-free group of frame still leaves out sentences with a marker of another's stance (51 sentences), although stance is not judged.
7. The unit comparison, the deletion check and the example groups ran as in ep17. They are not part of this assignment, and the example groups were not read.

## What this does not show

- That any of the four is, or is not, a dimension of the text. The answers are those of these pairs, these markers, these rules and one embedding model.
- Which rule is right. The new one was written with the ep17 figures known, and the 0.5 and 300 limits are working rules.
- That obligation is measured. Under the new rule it passes through the half of the pairs that sets a modal against a modal with "have" and a participle. This run shows the halves apart; it does not show what a pair set without that contrast would give.
- Why frame and hedged pass with all writers. More pairs, other writers and faulty pairs come together in that set.
- That general is free of "the", "this" and "that". The new marker family and the low version of the pairs share these words. Against marker-free sentences with one of them the low pole is 0.646, and 0.615 without a past auxiliary.
- That the plain side of frame, obligation and hedged is measured. It has no markers, and the low labels of the blind reading are lenient there.
- Precise marker precision: 14 of 23 families still carry reads from version 1 of the frame, and 50 hits by one fast evaluator leave a wide margin.
- Precise shares from 15 sentences a cell, agreement between model families, or anything on other embedding models, languages or clauses.

## Scale

Unit texts are streamed. Corpus vectors are read from the memory-mapped file in blocks of 8,192, the most held at once. Held beside them: about 7,000 pair vectors, and in the deletion check at most
400 texts and vectors per pole. The run took 796 s on at most 4 threads, CPU only.
