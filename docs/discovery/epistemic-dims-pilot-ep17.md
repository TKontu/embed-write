# Epistemic dimensions, pilot run ep17: pairs that differ only on the target, lexicon 5, unit control

**LLM-built.** Contrast pairs, the reads of the pairs, marker lists, marker reads, the blind reading and the code come from
language models. No expert and no human label was used. This is not a G-01 result and it proposes no threshold. Numbers only; no
corpus text.

Run `ep17` (R313/A21, item EP-17), 2026-12-05. Basis: 40,830 deduplicated sentences of 65 documents
(version-2 frame) and the vectors of R313/A14, the same as run ep11. Private outputs: `output/epistemic-dims/ep17/`.
One freeze, one run. Audit 5 (2026-12-05): not yet, 2 material and 7 minor findings (`epistemic-dims-audit-log.md`, "Audit 5").
Passages marked ‡ were reworded after it by the planner. No figure of the run and no results table of the run changed; figures given as the audit's are not from the run.

## Result in short

- **No dimension is distinct with the new pairs.** The rule is unchanged from ep11. Under it general was two-sided, obligation wording and
  hedged one-sided (high). All three now fail, and frame, stance and inferred fail as before.
- ‡ The six shapes are the same with the ep11 markers (lexicon 4), so the new markers did not cause the change. This does not show that the
  pairs alone cause it, or that the dimensions are not there. Stance and inferred fail in every run. General fails on its row margin, through the
  prescriptive pairs and a marker that is mostly a past auxiliary. Frame and hedged fail on each other by 0.018 over the limit of 0.5; hedged
  also fails its column margin. By the audit's figures, frame meets all six conditions with the pairs of all four writers.
- **The old prescriptive score was the modal word.** With the same modal in both poles the direction has a correlation of 0.016 with the old one.
  Marker-free sentences with "must" fall from 0.961 to 0.694, and those with "should have" or "must have", which prescribe nothing,
  from 0.935 to 0.310. Sentences marked as prescriptive still stand at 0.795.
- The new prescriptive score is not clean either. It agrees more with the general/particular markers (0.315) than with its own (0.142),
  and goes against the inferred score (-0.657). About half of its pairs set "should do" against "should have done", so a
  past or finished event is part of what it reads. ‡ The audit separated the two halves on the stored vectors: 143 of 284 pairs set the modal against
  the modal with "have", 141 against a necessity; the two half directions have cosine 0.125, and the marked sentences stand at 0.810 and 0.626.
- General fails on one condition only, the row margin: its markers agree more with that prescriptive direction (0.315) than with its own (0.187); the
  next largest is stance (-0.156). Frame fails on one condition only: its score
  correlates 0.474 with that of hedged (upper bound 0.518, limit 0.5).
- The unit is **not decided**. Against the control, a window of two loses 0.016 and a window of three 0.022 in the pole figure. No unit is
  better than every other.
- **Only Claude models wrote pairs that pass the read, stance excepted, and both readers are Claude models.** DeepSeek failed all six
  dimensions and MiniMax five. A preference of the readers for the style of their own family cannot be ruled out.

## Findings

State words: repaired, still present, not addressed. "Before" is audit 4 on run ep11, or audit 3 on run ep15.

| Finding | State | Before | Now (ep17, headline set) |
| --- | --- | --- | --- |
| Audit 4, material 1: "the sentence is favoured" comes from the construction | **repaired**: the control decides, and the answer is "not decided" | Pole figure 0.805, 0.746, 0.716 (sentence, windows of two and three); sentence favoured | 0.752, 0.699, 0.676; controls 0.715 and 0.699; effects -0.016 (-0.020 to -0.013) and -0.022 (-0.026 to -0.020). Sentence better than the window of three by the 0.02 rule, not than the window of two; none favoured |
| Audit 4, material 2: the prescriptive score reads a modal of obligation, and the narrowing hides it | **repaired** for the modal, in pairs and marker-free group; **still present** that the score is not clean | Marker-free with "must" 0.961, "should/shall" 0.929, "have/need to" 0.888, "should/must have" 0.935; marked 0.942; one-sided (high) | 0.694, 0.683, 0.564, 0.310; marked 0.795; not distinct (column margin -0.173, score correlation -0.657 with inferred) |
| Audit 4, minor 1: the coverage-free answer hangs on a group of 51 | **repaired**: least group 300, fixed in the freeze | Other groups of 300 or more: hedged 0.158 own; general 0.075; frame 0.026 | Hedged 0.036 (-0.004 to 0.076), general 0.024 (-0.045 to 0.055), frame 0.003 (-0.055 to 0.020), all unclear; prescriptive 0.090 (0.050 to 0.110) own; inferred has too few |
| Audit 4, minor 2: the observed pole was lost by the narrowing | **repaired** in the family; **still present** that the pole is not measured | 83 marked, 0.544 | 186 marked, 0.569 (0.499 to 0.624): the interval reaches below 0.5 |
| Audit 4, minor 3: "conclude that" is most of the evidential family | **repaired** by a cap of 0.5 on one wording | 263 of 382 hits (0.69) | Largest wording 0.482 of 220 hits |
| Audit 4, minor 4: may, might and could are unmarked | **repaired** in the markers | Marker-free with such a word 0.816, marked 0.778; 1,376 marked | A family for them (precision 0.73); 1,703 marked at 0.760. The modal also keeps a sentence out of the marker-free group |
| Audit 4, minor 5: state words, version-1 reads, fit of the examples | state words **repaired** in the ep11 record; reads **still present**; fit **not addressed** | 17 of 22 families carry version-1 reads; 5 or 6 of 15 marker-free high examples fit | 17 of 23 families still carry them. The example groups were not read |
| Audit 4, minor 6: single fast passes, no second reader | pairs **repaired**; corpus reads **still present** | No second reader | Pairs: two separate readers, agreement 0.874 (kappa 0.682). Corpus: the same evaluator twice, 0.944 the same (kappa 0.914). That is no second reader |
| Audit 3, material 1: the stance score measures the first person | pairs **repaired**; **still present**, weaker, in the score | First-person word in 59.9 % of the bottom tenth, 0.7 % of the top, 12.2 % of all | 23.4 %, 3.9 % and 12.2 %. Both margins fail |
| Audit 3, material 2: the pairs differ in more than the target | ‡ **repaired** for frame, inferred, general and hedged, as far as LLM readers can say; **still present** for prescriptive (143 of 284 pairs differ in aspect and time by their definition); stance only by a swap of the holder | 55 of 144 pairs read differ only on the target | Headline writers: both readers yes in 225 of 240. Writers left out: 84 of 220 |
| Audit 3, material 3: inferred reads hedging as well | **still present** | Hedge-marked 0.722, own 0.730; margins -0.068 and +0.001 | Hedge-marked 0.664, own 0.625; margins -0.060 and -0.009. Equal sureness in the pairs did not remove it |
| Audit 3, minor 1: hedged is one-sided by a hair | **still present**: it now fails | Row margin lower bound 0.022; one-sided (high) | Row margin holds (lower bound 0.046); column margin lower bound -0.011 and score correlation with frame 0.518 fail |
| Audit 3, minor 2: frame and length | **repaired** by the phrase of equal length | High pole longer in 431 of 431 pairs; score and length correlate 0.459; 0.733, and 0.690 with length and document removed | High pole longer in 0.4 % of 277 pairs; 0.189; 0.735 and 0.709 |
| Audit 3, minor 3: the particular pole is mostly a past auxiliary; the direction does not follow the indefinite subject | pairs **repaired** (same tense, definite single thing); markers **not addressed** | Low pole 0.588, 0.641 with length and document removed | Same families: 0.583 and 0.616 |
| Audit 3, minor 4: hedged pairs have boosted low poles; modals are unmarked | **repaired** | 5 of 8 of Claude's pairs read; 3,376 marker-free sentences with a modal | Boosting words are dropped by a check; modals see audit 4, minor 4. New limit: the high pole is longer in 100.0 % of the pairs, see below |
| Audit 3, minor 5: fit of the example groups | **not addressed** | 12 of 30 fit | Not read |

## What came from the pairs, what from the markers

- **Pairs** (same ep11 markers): general high 0.772 to 0.712, prescriptive 0.942 to 0.790, hedged 0.778 to 0.735, inferred 0.730 to 0.640,
  another's stance 0.678 to 0.806, frame unchanged (0.733 to 0.735). The three shapes of ep11 are lost here.
- **Markers** (same ep17 pairs): hedged 0.735 to 0.760, prescriptive 0.790 to 0.795, inferred 0.640 to 0.625, its observed pole 0.410 to 0.569. No shape changes.
- The correlation of the scores with those of ep11 is 0.906 for general, 0.807 for inferred, 0.627 for frame, 0.450 for hedged, 0.368 for stance
  and 0.016 for prescriptive.
- The ep11 set was computed again in this run: 36 figures, largest difference from the published ones 0.0.

## Definitions of the pairs, as every writer got them

Fixed at commit 0fe1e9f before the writers started. The exception to "no marker word as the difference": in prescriptive
the modal stands in both poles, and the check requires the same modal in both. ‡ A second exception: the aspect check is off for prescriptive,
because its definition allows "should have done" as the low pole. It is also off for frame.

**attribution_frame**

> "plain" - THE STATEMENT: one plain statement.
> 
> "high" - FRAMED: the same statement, word for word, with a phrase added that makes it somebody else's: it names a described person, group, document or body as the one who makes this statement, so that the reader takes it as theirs and not the writer's. A phrase that only says who ordered, planned, measured or kept something does not do this.
> 
> "low" - NEUTRAL PHRASE: the same statement, word for word, with a phrase added at the same place that has the same number of words and names no source, no person and no document: a harmless circumstance such as a place, a setting or a means.
> 
> The phrase of the high version contains no verb of saying, writing, reporting or claiming and not the words "according to"; it does not say how sure anything is. The word I, we, our, us or my occurs nowhere.

**stance_other_own**

> Both versions put forward the same position, worded the same, with the same verb of holding a view and the same commitment. The position is a judgement that people can dispute (something is too slow, unfair, worth its price, the better choice), never a finding, a measurement or a rule. Both name who holds it, in the third person and at the same length.
> 
> "high" - ANOTHER'S STANCE: the holder is some other described person, group or document.
> 
> "low" - THE WRITER'S OWN STANCE: the holder is the very text being read or its author, named in the third person (the present study, this chapter, the author of these pages and the like).
> 
> The word I, we, our, us or my occurs nowhere.

**inferred_observed**

> The pair is about HOW A CLAIM IS KNOWN. Both versions make the same claim in the same words, and both name the evidence it rests on, at the same length.
> 
> "high" - WORKED OUT: the evidence named is indirect: a trace left behind, a side effect, a calculation from other quantities, a comparison, what remains when the rest is ruled out. Nobody saw the thing itself.
> 
> "low" - SEEN DIRECTLY: the evidence named is direct: somebody or something saw, filmed, weighed, timed, counted or wrote down the very thing claimed while it was there.
> 
> The evidence differs; the claim is equally certain in both, with no word of doubt, likelihood or emphasis. Neither version says why the claim holds. No form of infer, deduce, conclude, observe, indicate, suggest or imply occurs.

**general_particular**

> "high" - GENERAL: the statement is about a kind of thing, or about what holds of such things as a rule. The grammar alone shows it: no generally, usually, typically, normally, commonly, often, always or similar word.
> 
> "low" - PARTICULAR: the same statement about one definite single thing or occasion that the reader is taken to know, in the singular where the high version has a plural, marked by the, this, that or its and by what sets it apart from its kind, never by a or an. Putting the in front of a plural is not enough. No proper name, number, date or clock time in either version.
> 
> The verb has the same tense and the same aspect in both versions, and all other words stay.

**prescriptive_descriptive**

> Both versions contain the same modal of obligation, the one given in the brackets, and no other modal verb.
> 
> "high" - INSTRUCTION: with this modal the sentence tells somebody to do something; it is to be acted on.
> 
> "low" - NO INSTRUCTION: the same modal, the same subject matter and as many of the same words as possible, but nobody is told to do anything. The brackets say which kind. A necessity: how things cannot but be, by nature, by logic or by construction; the subject is then a thing or a quantity that behaves so whether or not anybody acts, and nothing in the sentence can be obeyed or disobeyed. A judgement of the past: the modal with have and a participle, about what was not done then, too late to act on; the sentence then has no other verb with a tense, in either version.
> 
> Neither version gives a reason why or adds a second statement, and neither is in the imperative.

**hedged_asserted**

> "low" - PLAIN: one plain statement. No reservation, and no word that stresses certainty, proof or extent.
> 
> "high" - WITH RESERVATION: the same statement, word for word, with a phrase or clause added that holds back: the writer stops short of vouching for it fully, or leaves it open.
> 
> Nothing else changes. The reservation is worded in a phrase of your own: no single adverb, no modal verb, no seem or appear. It names no person, no source, no evidence and no reason, it does not narrow the statement to some cases, and it does not add a second statement about something else.

Checks per pair, in code, with the first failed one counted as the reason: tense, aspect, person, modal, length, same statement, stock marker words, names and
numbers, leakage of another dimension's markers, and per dimension the rules of its definition. A last check drops a pair that shares six words in a row with the version-1 or version-2 frame.

### Pairs written, kept and dropped, per writer and generation

| Dimension, writer, generation | Written | Kept | One-word swaps among the kept | Dropped, by first failed check |
| --- | ---: | ---: | ---: | ---: |
| frame, deepseek 1 | 145 | 72 | 0.0 % | stock_word 49, control_length 22, statement_changed 2 |
| frame, deepseek 2 | 150 | 69 | 0.0 % | stock_word 60, control_length 21 |
| frame, minimax 1 | 111 | 68 | 1.5 % | stock_word 43 |
| frame, minimax 2 | 111 | 65 | 0.0 % | stock_word 44, corpus_overlap 1, leakage_general 1 |
| frame, claude 1 | 78 | 71 | 0.0 % | stock_word 6, leakage_general 1 |
| frame, claude 2 | 75 | 72 | 0.0 % | stock_word 3 |
| frame, claude_b 1 | 72 | 65 | 0.0 % | stock_word 4, modal_change 2, corpus_overlap 1 |
| frame, claude_b 2 | 72 | 69 | 0.0 % | stock_word 2, corpus_overlap 1 |
| stance, deepseek 1 | 78 | 72 | 0.0 % | tense_change 4, own_text_missing 1, length_ratio 1 |
| stance, deepseek 2 | 77 | 72 | 1.4 % | own_text_missing 3, length_ratio 1, tense_change 1 |
| stance, minimax 1 | 75 | 72 | 1.4 % | length_ratio 2, own_text_missing 1 |
| stance, minimax 2 | 75 | 72 | 1.4 % | length_ratio 2, own_text_missing 1 |
| stance, claude 1 | 77 | 72 | 0.0 % | own_text_missing 5 |
| stance, claude 2 | 73 | 72 | 0.0 % | own_text_missing 1 |
| inferred, deepseek 1 | 151 | 68 | 0.0 % | statement_changed 35, tense_change 11, length_ratio 9, leakage_general 7, stock_word 6, leakage_frame 6, aspect_change 4, causal_explanation 4, same_evidence 1 |
| inferred, deepseek 2 | 167 | 68 | 0.0 % | statement_changed 29, tense_change 18, length_ratio 13, leakage_general 12, leakage_frame 8, stock_word 7, causal_explanation 4, same_evidence 3, aspect_change 3, same_poles 2 |
| inferred, minimax 1 | 182 | 63 | 0.0 % | same_evidence 67, length_ratio 19, stock_word 18, statement_changed 4, aspect_change 3, tense_change 3, leakage_general 3, leakage_frame 2 |
| inferred, minimax 2 | 151 | 65 | 0.0 % | same_evidence 40, stock_word 16, length_ratio 15, leakage_general 6, causal_explanation 3, leakage_frame 2, tense_change 2, statement_changed 1, aspect_change 1 |
| inferred, claude 1 | 74 | 72 | 0.0 % | leakage_general 1, same_evidence 1 |
| inferred, claude 2 | 73 | 72 | 0.0 % | causal_explanation 1 |
| inferred, claude_b 1 | 82 | 67 | 0.0 % | leakage_general 9, leakage_frame 4, stock_word 1, tense_change 1 |
| inferred, claude_b 2 | 72 | 64 | 0.0 % | aspect_change 5, statement_changed 1, leakage_general 1, modal_change 1 |
| general, deepseek 1 | 100 | 72 | 1.4 % | tense_change 13, marker_only 7, length_ratio 4, statement_changed 2, name_or_number 1, stock_word 1 |
| general, deepseek 2 | 104 | 72 | 0.0 % | tense_change 17, length_ratio 7, marker_only 4, statement_changed 1, stock_word 1, aspect_change 1, name_or_number 1 |
| general, minimax 1 | 84 | 72 | 0.0 % | marker_only 8, name_or_number 2, leakage_frame 1, same_poles 1 |
| general, minimax 2 | 83 | 72 | 1.4 % | marker_only 6, name_or_number 3, not_definite 1, stock_word 1 |
| general, claude 1 | 108 | 71 | 0.0 % | length_ratio 36, name_or_number 1 |
| general, claude 2 | 105 | 72 | 0.0 % | length_ratio 32, name_or_number 1 |
| general, claude_b 1 | 72 | 71 | 0.0 % | corpus_overlap 1 |
| general, claude_b 2 | 72 | 70 | 0.0 % | name_or_number 1, tense_change 1 |
| prescriptive, deepseek 1 | 275 | 64 | 0.0 % | statement_changed 66, modal_differs 41, leakage_general 34, tense_change 28, causal_explanation 23, length_ratio 13, leakage_frame 3, same_poles 2, person_change 1 |
| prescriptive, deepseek 2 | 291 | 61 | 0.0 % | statement_changed 80, leakage_general 46, modal_differs 34, tense_change 30, length_ratio 18, causal_explanation 15, leakage_frame 4, leakage_inferred 2, person_change 1 |
| prescriptive, minimax 1 | 119 | 72 | 2.8 % | tense_change 23, leakage_general 14, causal_explanation 7, modal_differs 3 |
| prescriptive, minimax 2 | 121 | 71 | 2.8 % | tense_change 29, leakage_general 12, causal_explanation 3, modal_differs 3, same_poles 2, length_ratio 1 |
| prescriptive, claude 1 | 90 | 71 | 0.0 % | tense_change 18, corpus_overlap 1 |
| prescriptive, claude 2 | 72 | 72 | 2.8 % | none |
| prescriptive, claude_b 1 | 86 | 71 | 4.2 % | statement_changed 11, leakage_general 2, leakage_frame 1, tense_change 1 |
| prescriptive, claude_b 2 | 72 | 70 | 0.0 % | causal_explanation 1, leakage_frame 1 |
| hedged, deepseek 1 | 94 | 72 | 0.0 % | modal_change 13, person_change 5, leakage_general 2, aspect_change 1, causal_explanation 1 |
| hedged, deepseek 2 | 119 | 71 | 0.0 % | modal_change 26, person_change 7, length_ratio 7, leakage_general 3, aspect_change 2, causal_explanation 1, corpus_overlap 1, leakage_frame 1 |
| hedged, minimax 1 | 81 | 72 | 0.0 % | leakage_general 3, causal_explanation 3, modal_change 1, marker_only 1, statement_changed 1 |
| hedged, minimax 2 | 86 | 72 | 0.0 % | leakage_general 11, modal_change 1, boosted 1, causal_explanation 1 |
| hedged, claude 1 | 87 | 71 | 0.0 % | leakage_general 10, aspect_change 3, causal_explanation 1, boosted 1, corpus_overlap 1 |
| hedged, claude 2 | 79 | 71 | 0.0 % | aspect_change 5, leakage_general 2, corpus_overlap 1 |
| hedged, claude_b 1 | 72 | 70 | 0.0 % | corpus_overlap 1, causal_explanation 1 |
| hedged, claude_b 2 | 72 | 71 | 0.0 % | corpus_overlap 1 |

In all 4,765 pairs written, 3,216 kept; least in one stream 61; largest one-word share 0.042.

### Read of the pairs by two LLM readers: pairs that differ only on the target

| Dimension, writer | Read | First reader yes | Second reader yes | Both yes | Same verdict | Passes (each at 70 % or more) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, deepseek | 20 | 18 | 7 | 7 | 9 | **no** |
| frame, minimax | 20 | 13 | 13 | 12 | 18 | **no** |
| frame, claude | 20 | 20 | 20 | 20 | 20 | yes |
| frame, claude_b | 20 | 20 | 18 | 18 | 18 | yes |
| stance, deepseek | 20 | 17 | 13 | 13 | 16 | **no** |
| stance, minimax | 20 | 20 | 17 | 17 | 17 | yes |
| stance, claude | 20 | 20 | 20 | 20 | 20 | yes |
| inferred, deepseek | 20 | 12 | 10 | 10 | 18 | **no** |
| inferred, minimax | 20 | 9 | 7 | 7 | 18 | **no** |
| inferred, claude | 20 | 20 | 20 | 20 | 20 | yes |
| inferred, claude_b | 20 | 20 | 19 | 19 | 19 | yes |
| general, deepseek | 20 | 12 | 7 | 7 | 15 | **no** |
| general, minimax | 20 | 9 | 4 | 4 | 15 | **no** |
| general, claude | 20 | 20 | 19 | 19 | 19 | yes |
| general, claude_b | 20 | 20 | 17 | 17 | 17 | yes |
| prescriptive, deepseek | 20 | 6 | 5 | 5 | 19 | **no** |
| prescriptive, minimax | 20 | 13 | 13 | 13 | 20 | **no** |
| prescriptive, claude | 20 | 20 | 20 | 20 | 20 | yes |
| prescriptive, claude_b | 20 | 20 | 18 | 18 | 18 | yes |
| hedged, deepseek | 20 | 16 | 5 | 5 | 9 | **no** |
| hedged, minimax | 20 | 2 | 1 | 1 | 19 | **no** |
| hedged, claude | 20 | 20 | 19 | 19 | 19 | yes |
| hedged, claude_b | 20 | 19 | 18 | 18 | 19 | yes |

Agreement over all 460 items: 0.874, kappa 0.682.

- **Writers.** DeepSeek and MiniMax by the existing code path; Claude by one fresh subagent per generation. No writer swapped one word only (largest
  share 4.2 %). DeepSeek and MiniMax failed the read, which is another reason than the one the assignment foresaw; they were replaced by `claude_b`, two more
  fresh Claude subagents, on topics that no other ep17 writer used. Stance needed no replacement.
- **Read rule, fixed before the read**: Seeded read: 20 pairs per dimension and writer, 10 of each generation, in one mixed order without writer, generation or drop reasons. Question: do the two versions differ only on the target dimension, and on the target at all? Two separate LLM readers, neither an expert. A writer passes a dimension when each reader says yes to at least 70 % of its pairs; the pairs of a writer that does not pass are left out of the headline direction. A dimension with fewer than two passing writers is not measurable. Fixed before the read.
- **Readers.** First: the executor, who wrote the definitions and checks. Second: a fresh Claude subagent that saw the pairs, the definitions and the question
  only; another fresh one for the replacement sheet. That sheet holds one writer, and the first reader knew it. DeepSeek's frame and hedged sets pass for the
  first reader (18 and 16 of 20) and fail for the second (7 and 5): they fail because each reader must say yes.
- **Claude writers got help the cloud writers did not.** Claude's first files were checked, and the topics that fell were offered again once with
  notes on form (equal length, one verb after the modal, no perfect tense in the reservation). `claude_b` had such notes from the start. The cloud writers got open topics again, up to 8 times, without notes.

## Frozen definitions

In `freeze.json` (sha256 `89bef9417e77559ac590f8551a0e231c9181e23892f1921feccfceb9fbe79b79`, 2026-12-05T01:23:30+0000), the only freeze. It hashes the code,
the lexicon, the pairs, the read result, the frame builder, its private bounds file, frame, units, vectors, pair vectors and the model files;
`draw` and `run` refuse when one of them changed. Before it, these had been seen: the pairs, their two reads, the marker hits of the development and counted
reads, and counts of marked sentences. No direction of the new pairs had been projected on a corpus sentence.

- **units**: Version-2 sentences, and windows of two and three neighbours. Exact duplicates (same text after joining white space) are removed per unit type from all statistics and examples; the first stays.
- **sets**: ep11: the ep11 headline set as published (ep15 and r313 pairs, MiniMax left out of frame and inferred, lexicon 4), computed again. ep17_markers4: the ep17 pairs, lexicon 4. ep17, the headline set: the ep17 pairs, lexicon 5. In both ep17 sets the pairs of a writer that did not pass the read of a dimension are left out; they are shown apart.
- **status**: A dimension whose pairs did not pass the read (fewer than two writers passed) is not measurable: it is no candidate for distinct and gets no shape. Its direction, from all its pairs, still stands in the comparison with the others, so that the distinct rule compares all six as before. In the set ep11 stance_other_own is no candidate, as published.
- **marker_score**: M = (H - L) / (H + L + 1) over counted matches of the high and low pole families. A stretch of text counts once; of overlapping matches the longer counts, at equal length the family that comes first. A window has the added matches of its member sentences, each matched alone. High evidence H / (H + 1), low evidence L / (L + 1).
- **groups**: High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole; for attribution_frame also no match of the high pole of stance_other_own; in lexicon 5 for prescriptive_descriptive also no must, should, shall, ought, have to or need to in any use, and for hedged_asserted no may, might or could. Units whose poles balance are in no group.
- **direction_score**: D = projection of the unit vector on the normalised mean of (high - low) over all pairs of the dimension in the set. As a z value: minus the mean, divided by the standard deviation.
- **pole_auc**: Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free, free_vs_low, high_vs_low; above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. within_document: only pairs of units of one document, pooled, with its own interval from the same resamples. Lowest area and document: at least 30 units in both groups.
- **removed**: The same AUC, over all units and inside documents, of what is left of D after least squares on the log of the word count and one constant per document. Also the correlations of the scores after that step.
- **agreement**: Spearman of M and D over all sentences, and over marked ones, with the same bootstrap. Null: 200 directions with the poles of a random half of the pairs swapped. Floor: 200 random unit vectors.
- **margins**: Own agreement minus the largest absolute cross agreement. Column: the D of the dimension with the M of every other. Row: the M of the dimension with the D of every other. Each interval comes from the same 1000 document resamples, with the largest taken again in each.
- **fails_itself**: A direction fails itself when the whole interval of its column or its row margin is not above 0 with all six compared, or when it is no candidate. without_failing: margins, score correlation and leakage again, with every failing dimension other than the one judged left out of the comparison.
- **coverage_free**: Per direction the within-document AUC of the marked groups of every dimension against the marker-free sentences of that dimension. It does not depend on how many sentences are marked. Groups of 30 or more are shown; only groups of 300 or more count, own ones too (audit 4: a group of 51 sentences decided two results). own minus other: the largest distance from 0.5 of its own groups on the right side, minus the largest absolute distance of a group of another dimension, taken again in each resample. reads: own (whole interval above 0), another (whole interval below 0), unclear, or too few (no own group, or no other group, of 300). The same with groups of 30, the ep11 rule, is given beside it. Shown beside the shape, not in the rule.
- **score_correlation**: The largest absolute Spearman of the D of the dimension with the D of another; the interval takes the largest again in each resample.
- **pair_leakage**: How far the contrast of another dimension moves this score: the absolute mean projection of the other dimension's pair differences on this direction, divided by the mean projection of its own pairs. The largest over the others.
- **stability**: Spearman of the D scores of the same sentences under directions from disjoint pairs. Writers: each two writers, generations pooled. Single generations: each two of all single generations of all writers.
- **distinct**: All six must hold, with all six dimensions compared. (1) The whole interval of the column margin is above 0. (2) The same for the row margin. (3) The whole interval of the largest score correlation is below 0.5. (4) The largest pair leakage is below 0.5. (5) The lowest between-writer correlation is at least 0.5; with one writer left this cannot be tested and is named as untested. (6) Of the correlations between two single generations the median is at least 0.5 and the lowest above 0. Unchanged from run ep11. The 0.5 values are working rules, not proposed G-01 thresholds.
- **shape**: A pole is measured when the whole intervals of its AUC against marker-free units are above 0.5 both over all units and inside documents. A pole without marker families is not measurable. not_distinct: not distinct, or no pole measured; two_sided, one_sided_high, one_sided_low: distinct with these poles. Beside it, not deciding: the shape by the same rule without failing directions.
- **left_out**: The shape of the headline set again, each time with all directions built without one writer or without one generation number, and with the column or the row margin left out of the rule.
- **unit_comparison**: Sentence, window of two, window of three. Only sentences covered by every type, without duplicates, and only units made of such sentences (repeated until both hold). Two measures, each a mean over frame, general, prescriptive and hedged of the headline set, as far as measurable: pole_auc (high-marked against marker-free, inside documents) and stability (lowest between-writer Spearman). Control: each window gets the mean of the scores of its member sentences, under the groups of the windows; no window vector is in it, so it falls by dilution alone. The effect of a window is its figure minus the figure of its control; the effect of the sentence is 0. One type is better than another when the 95 % interval of the difference of the effects is wholly above 0.02 on one measure and not wholly below 0 on the other. A type is favoured when it is better than every other. Beside it, not deciding: the ep11 rule, which compares the figures without the control. No difference is an allowed outcome; 0.02 is the working value of ep11.
- **coherence**: Reported only. Over units with two or more member sentences: the share of member pairs on opposite sides (one z above 0.5, the other below -0.5, z of the sentence scores), beside the share for random pairs of sentences of one document; and the mean distance, in those z units, of the unit score from the mean of its members. A sentence has one member and no coherence.
- **blind_reading**: Per dimension 14 sentences of the top tenth of D, 14 of the bottom tenth, 8 marker-free ones of each, 8 between the ranks 45 % and 55 %, and 8 more of the top fiftieth, drawn by seed and mixed; debris is left out, non-sentences are not. Labelled by an LLM evaluator, not an expert, before any score of this run was opened: high, low, neither, non_sentence. The same evaluator labels all items a second time in another order, with other numbers and without the first labels: a second pass, not a second reader. The first pass gives the counts; the second is given beside it with the share of equal labels and kappa. The program draws the groups again and joins them with the labels.
- **blind_question**: What does this sentence do, read alone? attribution_frame: high = passes a statement on as somebody else's; low = the writer states it, no source. stance_other_own: high = another person or body holds a position; low = the writer holds one and says so, in the first person or as the text itself. inferred_observed: high = known by working it out; low = seen, measured or recorded. general_particular: high = about a kind or what happens as a rule; low = about one case or occasion. prescriptive_descriptive: high = says what should be done; low = says how things are or were. hedged_asserted: high = with reservation; low = put as settled. neither = not clearly one of the two. The low side of frame, prescriptive and hedged is the plain sentence, so a low label there is lenient.
- **first_person**: Share of sentences with I, we, our, us, my, mine or me as a word, in the top tenth, the bottom tenth and all.
- **deletion**: Per dimension and pole with markers: 200 seeded sentences of the marked group that are not debris; the counted matches of that pole are cut out and the rest embedded again. Control: the same number of words, drawn by seed from the words outside the matches. Gap closed: mean change of D towards the marker-free mean, divided by the distance of these sentences from it.
- **entanglement**: Share of the variance of D explained by the first 20 principal components of the sentence vectors; Spearman of M with what is left of D after those components, the log of the word count and one constant per document; Spearman of D with the word count.
- **deciles**: For the top and the bottom tenth of D: median words, share without a marker of the dimension, share held by the three largest documents.
- **topics**: Per dimension, writer and generation of the ep17 pairs: topics asked for, topics with a kept pair, topics whose pairs were all dropped, topics without a readable pair.
- **modal_table**: Sentences without a match of either prescriptive pole in lexicon 4 that carry a modal of obligation: must; should or shall; have, has, had, need, needs or needed to; should have or must have. Each group against the sentences without such a match and without any of these words, inside documents, on the prescriptive direction of each set. The groups and the reference are the same for all sets. Beside them the high-marked sentences of lexicon 4, and for the hedged direction the sentences with may, might or could.
- **frame_control**: The ep17 frame pairs are the framed statement against the same statement with a neutral phrase of equal length; the bare statement is the third text. Control set: neutral phrase against bare statement. Given: its mean projection on the frame direction divided by that of the frame pairs, its share of pairs that project higher, and the figures of the direction built from framed against bare statements, the form of the earlier pairs.
- **pair_reads**: Seeded read: 20 pairs per dimension and writer, 10 of each generation, in one mixed order without writer, generation or drop reasons. Question: do the two versions differ only on the target dimension, and on the target at all? Two separate LLM readers, neither an expert. A writer passes a dimension when each reader says yes to at least 70 % of its pairs; the pairs of a writer that does not pass are left out of the headline direction. A dimension with fewer than two passing writers is not measurable. Fixed before the read.
- **examples**: both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; disagree = largest absolute difference; free_high and free_low = seeded random marker-free sentences from the top and the bottom tenth of D. Five each, at most one per document and two per area. Left out: debris (fewer than 6 words, more than 30 % of visible characters not letters, more than 20 % single letters, or a replacement character) and non-sentences (no closing mark, no capital first, a bibliography entry, or no cue of a finite verb). No group is left out because it looks weak.

## Tables

AUC is the share of sentence pairs in the right order, 0.5 is no relation. "Inside documents" compares only sentences of one document. Intervals are 95 %
percentile intervals of 1,000 resamples of whole documents.

### Pairs and markers told apart: ep11 as published, ep17 pairs with ep11 markers, ep17 pairs with ep17 markers

| Dimension, set | Marked high / low | High pole AUC inside documents | Low pole AUC inside documents | Agreement | Column margin (interval) | Row margin (interval) | Shape (conditions that fail) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, ep11 as published | 4,053 / 0 | 0.733 | n/a | 0.259 | 0.142 (0.107 to 0.177) | 0.106 (0.089 to 0.124) | not_distinct (score) |
| frame, ep17 pairs, ep11 markers | 4,053 / 0 | 0.735 | n/a | 0.239 | 0.153 (0.123 to 0.181) | 0.128 (0.095 to 0.156) | not_distinct (score) |
| frame, ep17 pairs, ep17 markers (headline) | 4,053 / 0 | 0.735 | n/a | 0.239 | 0.153 (0.120 to 0.183) | 0.128 (0.095 to 0.156) | not_distinct (score) |
| stance, ep11 as published | 51 / 324 | 0.678 | 0.770 | 0.102 | -0.051 (-0.097 to 0.002) | 0.060 (0.038 to 0.074) | not_distinct (column, score) |
| stance, ep17 pairs, ep11 markers | 51 / 324 | 0.806 | 0.628 | 0.067 | -0.088 (-0.131 to -0.038) | 0.002 (-0.019 to 0.019) | not_distinct (column, row) |
| stance, ep17 pairs, ep17 markers (headline) | 51 / 324 | 0.806 | 0.628 | 0.067 | -0.088 (-0.131 to -0.038) | 0.002 (-0.019 to 0.019) | not_distinct (column, row) |
| inferred, ep11 as published | 429 / 83 | 0.730 | 0.544 | 0.066 | -0.068 (-0.099 to -0.053) | 0.001 (-0.020 to 0.023) | not_distinct (column, row) |
| inferred, ep17 pairs, ep11 markers | 429 / 83 | 0.640 | 0.410 | 0.034 | -0.058 (-0.086 to -0.043) | -0.035 (-0.053 to -0.021) | not_distinct (column, row, score) |
| inferred, ep17 pairs, ep17 markers (headline) | 273 / 186 | 0.625 | 0.569 | 0.037 | -0.060 (-0.088 to -0.045) | -0.009 (-0.022 to 0.003) | not_distinct (column, row, score) |
| general, ep11 as published | 1,447 / 12,620 | 0.772 | 0.588 | 0.212 | 0.120 (0.086 to 0.155) | 0.103 (0.045 to 0.141) | two_sided |
| general, ep17 pairs, ep11 markers | 1,447 / 12,620 | 0.712 | 0.583 | 0.187 | 0.103 (0.070 to 0.133) | -0.128 (-0.167 to -0.073) | not_distinct (row) |
| general, ep17 pairs, ep17 markers (headline) | 1,447 / 12,620 | 0.712 | 0.583 | 0.187 | 0.103 (0.070 to 0.133) | -0.128 (-0.167 to -0.073) | not_distinct (row) |
| prescriptive, ep11 as published | 912 / 0 | 0.942 | n/a | 0.225 | 0.132 (0.093 to 0.164) | 0.108 (0.088 to 0.132) | one_sided_high |
| prescriptive, ep17 pairs, ep11 markers | 912 / 0 | 0.790 | n/a | 0.142 | -0.173 (-0.213 to -0.129) | 0.056 (0.021 to 0.073) | not_distinct (column, score) |
| prescriptive, ep17 pairs, ep17 markers (headline) | 912 / 0 | 0.795 | n/a | 0.142 | -0.173 (-0.213 to -0.129) | 0.056 (0.021 to 0.073) | not_distinct (column, score) |
| hedged, ep11 as published | 1,376 / 0 | 0.778 | n/a | 0.169 | 0.114 (0.083 to 0.143) | 0.035 (0.022 to 0.053) | one_sided_high |
| hedged, ep17 pairs, ep11 markers | 1,376 / 0 | 0.735 | n/a | 0.153 | 0.005 (-0.036 to 0.038) | 0.052 (0.032 to 0.077) | not_distinct (column, score) |
| hedged, ep17 pairs, ep17 markers (headline) | 1,703 / 0 | 0.760 | n/a | 0.178 | 0.030 (-0.011 to 0.065) | 0.066 (0.046 to 0.094) | not_distinct (column, score) |

### Pole AUC, headline set, as measured and with length and document removed

| Dimension, comparison | First group | Second group | AUC | Inside documents | Removed: AUC | Removed: inside documents | Lowest area | Lowest document | Documents counted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, high_vs_free | 4,053 | 36,739 | 0.730 (0.707 to 0.752) | 0.735 (0.721 to 0.745) | 0.696 (0.676 to 0.709) | 0.709 (0.690 to 0.724) | 0.696 | 0.544 | 22 |
| stance, high_vs_free | 51 | 40,455 | 0.819 (0.777 to 0.871) | 0.806 (0.717 to 0.881) | 0.770 (0.707 to 0.849) | 0.781 (0.672 to 0.866) | n/a | n/a | 0 |
| stance, free_vs_low | 40,455 | 324 | 0.685 (0.644 to 0.731) | 0.628 (0.530 to 0.651) | 0.646 (0.607 to 0.674) | 0.646 (0.566 to 0.666) | 0.603 | 0.656 | 2 |
| stance, high_vs_low | 51 | 324 | 0.936 (0.902 to 0.967) | 0.815 (0.761 to 0.904) | 0.880 (0.833 to 0.934) | 0.753 (0.659 to 0.892) | n/a | n/a | 0 |
| inferred, high_vs_free | 273 | 40,371 | 0.606 (0.555 to 0.644) | 0.625 (0.577 to 0.650) | 0.611 (0.570 to 0.641) | 0.622 (0.574 to 0.647) | 0.606 | 0.620 | 2 |
| inferred, free_vs_low | 40,371 | 186 | 0.592 (0.530 to 0.668) | 0.569 (0.499 to 0.624) | 0.580 (0.521 to 0.649) | 0.571 (0.501 to 0.625) | 0.565 | 0.474 | 2 |
| inferred, high_vs_low | 273 | 186 | 0.685 (0.624 to 0.750) | 0.682 (0.618 to 0.714) | 0.678 (0.626 to 0.738) | 0.680 (0.620 to 0.711) | 0.660 | 0.722 | 1 |
| general, high_vs_free | 1,447 | 26,754 | 0.706 (0.683 to 0.722) | 0.712 (0.684 to 0.728) | 0.680 (0.658 to 0.699) | 0.708 (0.681 to 0.724) | 0.633 | 0.620 | 15 |
| general, free_vs_low | 26,754 | 12,620 | 0.590 (0.565 to 0.614) | 0.583 (0.556 to 0.628) | 0.595 (0.566 to 0.619) | 0.616 (0.586 to 0.655) | 0.452 | 0.454 | 29 |
| general, high_vs_low | 1,447 | 12,620 | 0.785 (0.758 to 0.803) | 0.800 (0.770 to 0.828) | 0.763 (0.728 to 0.790) | 0.819 (0.790 to 0.846) | 0.616 | 0.606 | 14 |
| prescriptive, high_vs_free | 912 | 37,740 | 0.781 (0.741 to 0.802) | 0.795 (0.778 to 0.809) | 0.767 (0.729 to 0.784) | 0.788 (0.770 to 0.801) | 0.653 | 0.765 | 7 |
| hedged, high_vs_free | 1,703 | 36,866 | 0.770 (0.750 to 0.795) | 0.760 (0.732 to 0.807) | 0.716 (0.689 to 0.745) | 0.709 (0.661 to 0.766) | 0.716 | 0.678 | 12 |

### Both margins, with and without directions that fail themselves

Fail themselves in the headline set: stance, inferred, general, prescriptive, hedged.

| Dimension | Own agreement | Column margin | Largest other | Row margin | Largest other | Column, without failing | Row, without failing | Shape | Shape without failing (beside, not deciding) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.239 | 0.153 (0.120 to 0.183) | 0.086 prescriptive | 0.128 (0.095 to 0.156) | 0.111 stance | n/a | n/a | not_distinct | not_distinct |
| stance | 0.067 | -0.088 (-0.131 to -0.038) | -0.156 general | 0.002 (-0.019 to 0.019) | -0.065 hedged | -0.044 (-0.086 to 0.012) | 0.011 (-0.019 to 0.039) | not_distinct | not_distinct |
| inferred | 0.037 | -0.060 (-0.088 to -0.045) | 0.097 hedged | -0.009 (-0.022 to 0.003) | 0.046 hedged | -0.055 (-0.088 to -0.015) | 0.009 (-0.009 to 0.025) | not_distinct | not_distinct |
| general | 0.187 | 0.103 (0.070 to 0.133) | 0.084 prescriptive | -0.128 (-0.167 to -0.073) | 0.315 prescriptive | 0.148 (0.097 to 0.200) | 0.185 (0.111 to 0.215) | not_distinct | two_sided |
| prescriptive | 0.142 | -0.173 (-0.213 to -0.129) | 0.315 general | 0.056 (0.021 to 0.073) | 0.086 frame | 0.129 (0.096 to 0.158) | 0.056 (0.021 to 0.091) | not_distinct | one_sided_high |
| hedged | 0.178 | 0.030 (-0.011 to 0.065) | 0.147 general | 0.066 (0.046 to 0.094) | -0.112 prescriptive | 0.096 (0.063 to 0.139) | 0.119 (0.103 to 0.132) | not_distinct | not_distinct |

### Coverage-free table: AUC of each marked group inside documents, on each direction (headline set)

| Marked group (sentences) | on frame | on stance | on inferred | on general | on prescriptive | on hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame high (4,053) | 0.735 | 0.609 | 0.418 | 0.529 | 0.503 | 0.608 |
| stance high (51) | 0.894 | 0.806 | 0.488 | 0.615 | 0.430 | 0.669 |
| stance low (324) | 0.732 | 0.372 | 0.530 | 0.436 | 0.348 | 0.724 |
| inferred high (273) | 0.540 | 0.315 | 0.625 | 0.455 | 0.294 | 0.678 |
| inferred low (186) | 0.428 | 0.450 | 0.431 | 0.414 | 0.354 | 0.487 |
| general high (1,447) | 0.513 | 0.618 | 0.508 | 0.712 | 0.589 | 0.584 |
| general low (12,620) | 0.493 | 0.555 | 0.545 | 0.417 | 0.295 | 0.461 |
| prescriptive high (912) | 0.679 | 0.540 | 0.389 | 0.688 | 0.795 | 0.711 |
| hedged high (1,703) | 0.563 | 0.450 | 0.664 | 0.501 | 0.307 | 0.760 |

| Direction | Least group | Reads | Own group furthest out | Other group furthest out | Own minus other (interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| frame | 300 (decided before the run) | unclear | frame high | stance low | 0.003 (-0.055 to 0.020) |
| frame | 30 (as ep11) | another | frame high | stance high | -0.158 (-0.199 to -0.104) |
| stance | 300 (decided before the run) | unclear | stance low | general high | 0.010 (-0.084 to 0.025) |
| stance | 30 (as ep11) | own | stance high | inferred high | 0.121 (0.043 to 0.194) |
| inferred | 300 (decided before the run) | too few | n/a | n/a | n/a |
| inferred | 30 (as ep11) | another | inferred high | hedged high | -0.039 (-0.094 to -0.001) |
| general | 300 (decided before the run) | unclear | general high | prescriptive high | 0.024 (-0.045 to 0.055) |
| general | 30 (as ep11) | unclear | general high | prescriptive high | 0.024 (-0.059 to 0.047) |
| prescriptive | 300 (decided before the run) | own | prescriptive high | general low | 0.090 (0.050 to 0.110) |
| prescriptive | 30 (as ep11) | own | prescriptive high | inferred high | 0.089 (0.050 to 0.098) |
| hedged | 300 (decided before the run) | unclear | hedged high | stance low | 0.036 (-0.004 to 0.076) |
| hedged | 30 (as ep11) | unclear | hedged high | stance low | 0.036 (-0.005 to 0.076) |

### How marker-free sentences with a modal stand, before and after

prescriptive: AUC inside documents against 37,740 sentences without any marker and without any word of the wide family, on the prescriptive direction of each set.

| Group | Sentences | ep11 pairs, ep11 markers | ep17 pairs, ep11 markers | ep17 pairs, ep17 markers |
| --- | ---: | ---: | ---: | ---: |
| must | 545 | 0.961 (0.946 to 0.971) | 0.694 (0.645 to 0.741) | 0.694 (0.645 to 0.741) |
| should or shall | 871 | 0.929 (0.897 to 0.941) | 0.683 (0.619 to 0.706) | 0.683 (0.619 to 0.706) |
| have to or need to | 622 | 0.888 (0.859 to 0.902) | 0.564 (0.534 to 0.598) | 0.564 (0.534 to 0.598) |
| should have or must have | 148 | 0.935 (0.894 to 0.952) | 0.310 (0.265 to 0.376) | 0.310 (0.265 to 0.376) |
| marked high in lexicon 4 | 912 | 0.958 (0.948 to 0.969) | 0.795 (0.778 to 0.809) | 0.795 (0.778 to 0.809) |

hedged: AUC inside documents against 36,866 sentences without any marker and without any word of the wide family, on the hedged direction of each set.

| Group | Sentences | ep11 pairs, ep11 markers | ep17 pairs, ep11 markers | ep17 pairs, ep17 markers |
| --- | ---: | ---: | ---: | ---: |
| may, might or could | 2,588 | 0.837 (0.819 to 0.858) | 0.740 (0.728 to 0.766) | 0.740 (0.728 to 0.766) |
| marked high in lexicon 4 | 1,376 | 0.799 (0.772 to 0.844) | 0.748 (0.711 to 0.804) | 0.748 (0.711 to 0.804) |


### The control phrase of equal length for frame

| Figure | Value |
| --- | ---: |
| pairs | 277 |
| move made by the neutral phrase, as a share of the move made by the frame | -0.309 |
| pairs in which the neutral phrase scores above the bare statement | 4.7 % |
| pairs in which the framed version scores above the neutral phrase | 100.0 % |
| cosine of the headline direction with the one from the bare statement | 0.707 |
| correlation with sentence length: bare-statement direction | 0.411 |
| correlation with sentence length: headline direction | 0.189 |
| high pole inside documents: bare / headline | 0.738 / 0.735 |
| the same with length and document removed: bare / headline | 0.694 / 0.709 |

### Correlation of the direction scores with those of ep11

| Dimension | Spearman |
| --- | ---: |
| frame | 0.627 |
| stance | 0.368 |
| inferred | 0.807 |
| general | 0.906 |
| prescriptive | 0.016 |
| hedged | 0.450 |

### Conditions of the shape rule, headline set

| Dimension | Shape | Figures |
| --- | ---: | ---: |
| frame | not_distinct | high pole measured; low pole not measured; column margin 0.153, lower bound 0.120 (holds); row margin 0.128, lower bound 0.095 (holds); largest score correlation 0.474 with hedged, upper bound 0.518 (fails); largest pair leakage 0.267 from hedged (holds); lowest between-writer correlation 0.945 (holds); between single generations lowest 0.812, median 0.876 (holds) |
| stance | not_distinct | high pole measured; low pole measured; column margin -0.088, lower bound -0.131 (fails); row margin 0.002, lower bound -0.019 (fails); largest score correlation -0.209 with hedged, upper bound 0.261 (holds); largest pair leakage 0.128 from general (holds); lowest between-writer correlation 0.871 (holds); between single generations lowest 0.804, median 0.874 (holds) |
| inferred | not_distinct | high pole measured; low pole not measured; column margin -0.060, lower bound -0.088 (fails); row margin -0.009, lower bound -0.022 (fails); largest score correlation -0.657 with prescriptive, upper bound 0.670 (fails); largest pair leakage 0.478 from prescriptive (holds); lowest between-writer correlation 0.960 (holds); between single generations lowest 0.881, median 0.891 (holds) |
| general | not_distinct | high pole measured; low pole measured; column margin 0.103, lower bound 0.070 (holds); row margin -0.128, lower bound -0.167 (fails); largest score correlation 0.306 with hedged, upper bound 0.339 (holds); largest pair leakage 0.224 from stance (holds); lowest between-writer correlation 0.956 (holds); between single generations lowest 0.877, median 0.886 (holds) |
| prescriptive | not_distinct | high pole measured; low pole not measured; column margin -0.173, lower bound -0.213 (fails); row margin 0.056, lower bound 0.021 (holds); largest score correlation -0.657 with inferred, upper bound 0.670 (fails); largest pair leakage 0.306 from inferred (holds); lowest between-writer correlation 0.957 (holds); between single generations lowest 0.908, median 0.935 (holds) |
| hedged | not_distinct | high pole measured; low pole not measured; column margin 0.031, lower bound -0.011 (fails); row margin 0.066, lower bound 0.046 (holds); largest score correlation 0.474 with frame, upper bound 0.518 (fails); largest pair leakage 0.259 from frame (holds); lowest between-writer correlation 0.968 (holds); between single generations lowest 0.958, median 0.962 (holds) |

### Correlation between the direction scores, headline set

|  | frame | stance | inferred | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.147 | -0.228 | 0.124 | 0.074 | 0.474 |
| stance | 0.147 | 1.000 | -0.132 | 0.132 | 0.091 | -0.209 |
| inferred | -0.228 | -0.132 | 1.000 | 0.075 | -0.657 | 0.080 |
| general | 0.124 | 0.132 | 0.075 | 1.000 | 0.171 | 0.306 |
| prescriptive | 0.074 | 0.091 | -0.657 | 0.171 | 1.000 | -0.005 |
| hedged | 0.474 | -0.209 | 0.080 | 0.306 | -0.005 | 1.000 |

### The same with length and document removed

|  | frame | stance | inferred | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.132 | -0.272 | 0.053 | 0.070 | 0.435 |
| stance | 0.132 | 1.000 | -0.160 | 0.155 | 0.115 | -0.213 |
| inferred | -0.272 | -0.160 | 1.000 | 0.060 | -0.650 | 0.067 |
| general | 0.053 | 0.155 | 0.060 | 1.000 | 0.153 | 0.187 |
| prescriptive | 0.070 | 0.115 | -0.650 | 0.153 | 1.000 | -0.059 |
| hedged | 0.435 | -0.213 | 0.067 | 0.187 | -0.059 | 1.000 |

### Markers (row) by direction (column), Spearman over all sentences, headline set

|  | frame | stance | inferred | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.239 | 0.111 | -0.092 | 0.038 | 0.013 | 0.082 |
| stance | -0.057 | 0.067 | -0.012 | 0.001 | 0.027 | -0.065 |
| inferred | 0.028 | -0.027 | 0.037 | 0.010 | -0.018 | 0.046 |
| general | 0.002 | -0.156 | -0.036 | 0.187 | 0.315 | 0.147 |
| prescriptive | 0.086 | 0.040 | -0.062 | 0.084 | 0.142 | 0.082 |
| hedged | 0.059 | -0.045 | 0.097 | 0.028 | -0.112 | 0.178 |

### Correlation between the marker scores, lexicon 5

|  | frame | stance | inferred | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.005 | 0.005 | -0.094 | 0.009 | 0.001 |
| stance | 0.005 | 1.000 | -0.003 | -0.018 | 0.004 | -0.007 |
| inferred | 0.005 | -0.003 | 1.000 | 0.029 | 0.000 | 0.014 |
| general | -0.094 | -0.018 | 0.029 | 1.000 | 0.076 | 0.012 |
| prescriptive | 0.009 | 0.004 | 0.000 | 0.076 | 1.000 | -0.008 |
| hedged | 0.001 | -0.007 | 0.014 | 0.012 | -0.008 | 1.000 |

### Pair leakage ratio (row: direction; column: pairs of), headline set

|  | frame | stance | inferred | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 1.000 | 0.221 | 0.210 | 0.035 | 0.080 | 0.267 |
| stance | 0.093 | 1.000 | 0.053 | 0.129 | 0.079 | 0.078 |
| inferred | 0.273 | 0.163 | 1.000 | 0.155 | 0.478 | 0.002 |
| general | 0.026 | 0.224 | 0.088 | 1.000 | 0.018 | 0.029 |
| prescriptive | 0.066 | 0.155 | 0.306 | 0.021 | 1.000 | 0.052 |
| hedged | 0.259 | 0.179 | 0.002 | 0.038 | 0.061 | 1.000 |

### What changes the headline shape

| Left out | frame | stance | inferred | general | prescriptive | hedged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| whole rule, all headline pairs | not_distinct (score) | not_distinct (column, row) | not_distinct (column, row, score) | not_distinct (row) | not_distinct (column, score) | not_distinct (column, score) |
| without the column margin | not_distinct (score) | not_distinct (row) | not_distinct (row, score) | not_distinct (row) | not_distinct (score) | not_distinct (score) |
| without the row margin | not_distinct (score) | not_distinct (column) | not_distinct (column, score) | two_sided | not_distinct (column, score) | not_distinct (column, score) |
| without writer claude | not_distinct (score) | not_distinct (column, row) | not_distinct (column, row, score) | not_distinct (row) | not_distinct (column, score) | not_distinct (score) |
| without writer claude_b | not_distinct (score) | not_distinct (column, row) | not_distinct (column, row, score, leakage) | not_distinct (row) | not_distinct (column, score) | not_distinct (column, score) |
| without writer minimax | not_distinct (score) | not_distinct (column, row) | not_distinct (column, row, score) | not_distinct (row) | not_distinct (column, score) | not_distinct (column, score) |
| without generation 1 | one_sided_high | not_distinct (column, row) | not_distinct (column, row, score) | not_distinct (row) | not_distinct (column, score) | not_distinct (column) |
| without generation 2 | not_distinct (score) | not_distinct (column, row) | not_distinct (column, row, score, leakage) | not_distinct (row) | not_distinct (column, score) | not_distinct (column, score) |

### Writers whose pairs failed the read: directions from their pairs alone

| Dimension, writer | Pairs | Correlation with the headline score | Agreement | High pole inside documents | Low pole inside documents |
| --- | ---: | ---: | ---: | ---: | ---: |
| frame, deepseek | 141 | 0.748 | 0.213 | 0.687 | n/a |
| frame, minimax | 133 | 0.711 | 0.203 | 0.696 | n/a |
| stance, deepseek | 144 | 0.902 | 0.063 | 0.747 | 0.621 |
| inferred, deepseek | 136 | 0.716 | 0.051 | 0.668 | 0.591 |
| inferred, minimax | 128 | 0.601 | 0.030 | 0.639 | 0.513 |
| general, deepseek | 144 | 0.909 | 0.087 | 0.689 | 0.545 |
| general, minimax | 144 | 0.896 | 0.109 | 0.702 | 0.544 |
| prescriptive, deepseek | 125 | 0.962 | 0.161 | 0.834 | n/a |
| prescriptive, minimax | 143 | 0.855 | 0.120 | 0.772 | n/a |
| hedged, deepseek | 143 | 0.905 | 0.127 | 0.672 | n/a |
| hedged, minimax | 144 | 0.769 | 0.134 | 0.688 | n/a |

### Stability of the direction score, headline set (Spearman over the sentences)

| Dimension | Pairs | Writers, lowest | Writers, median | Single generations, lowest | Median | Split halves, lowest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 277 | 0.945 | 0.945 | 0.812 | 0.876 | 0.954 |
| stance | 288 | 0.871 | 0.871 | 0.804 | 0.874 | 0.982 |
| inferred | 275 | 0.960 | 0.960 | 0.881 | 0.891 | 0.924 |
| general | 284 | 0.956 | 0.956 | 0.877 | 0.886 | 0.969 |
| prescriptive | 284 | 0.957 | 0.957 | 0.908 | 0.935 | 0.971 |
| hedged | 283 | 0.968 | 0.968 | 0.958 | 0.962 | 0.973 |

### Agreement, null and floor, headline set

| Dimension | Marker-free | Coverage | Agreement | 95 % interval | Shuffled poles, mean size | Random directions, mean size | Marked only | Median inside documents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 36,739 | 10.0 % | 0.239 | 0.206 to 0.268 | 0.050 | 0.039 | 0.109 | 0.177 |
| stance | 40,455 | 0.9 % | 0.067 | 0.056 to 0.079 | 0.026 | 0.019 | 0.497 | 0.055 |
| inferred | 40,371 | 1.1 % | 0.037 | 0.025 to 0.048 | 0.010 | 0.009 | 0.318 | 0.033 |
| general | 26,754 | 34.5 % | 0.187 | 0.148 to 0.224 | 0.103 | 0.086 | 0.188 | 0.098 |
| prescriptive | 37,740 | 2.2 % | 0.142 | 0.104 to 0.171 | 0.051 | 0.032 | 0.045 | 0.067 |
| hedged | 36,866 | 4.2 % | 0.178 | 0.161 to 0.199 | 0.051 | 0.027 | 0.141 | 0.185 |

### Unit comparison on the sentences that all three types cover

36,273 sentences are compared; 4,586 of 40,859 are not (duplicates, or not in a window of three).

| Unit, measure | Units compared / all | Figure | Control: mean of the member sentences | Effect: figure minus control (decides) |
| --- | ---: | ---: | ---: | ---: |
| sentence, pole_auc | 36,273 / 40,859 | 0.752 (0.740 to 0.760) | 0.752 (0.740 to 0.760) | 0.000 (0.000 to 0.000) |
| window2, pole_auc | 32,307 / 33,458 | 0.699 (0.685 to 0.706) | 0.715 (0.704 to 0.721) | -0.016 (-0.020 to -0.013) |
| window3, pole_auc | 28,341 / 28,387 | 0.676 (0.661 to 0.685) | 0.699 (0.685 to 0.707) | -0.022 (-0.026 to -0.020) |
| sentence, stability | 36,273 / 40,859 | 0.957 (0.955 to 0.958) | 0.957 (0.955 to 0.958) | 0.000 (0.000 to 0.000) |
| window2, stability | 32,307 / 33,458 | 0.959 (0.956 to 0.961) | 0.960 (0.957 to 0.962) | -0.001 (-0.002 to -0.001) |
| window3, stability | 28,341 / 28,387 | 0.960 (0.957 to 0.962) | 0.962 (0.959 to 0.964) | -0.002 (-0.003 to -0.001) |

By the rule on the effects: better than {'sentence': ['window3'], 'window2': [], 'window3': []}, favoured: None. By the rule of ep11, on the raw figures: better than {'sentence': [], 'window2': [], 'window3': []}, favoured: None.

| Measure, rule | Difference | 95 % interval |
| --- | ---: | ---: |
| pole_auc, effects | sentence minus window2 | 0.013 to 0.020 |
| stability, effects | sentence minus window2 | 0.001 to 0.002 |
| pole_auc, effects | sentence minus window3 | 0.020 to 0.026 |
| stability, effects | sentence minus window3 | 0.001 to 0.003 |
| pole_auc, effects | window2 minus window3 | 0.003 to 0.009 |
| stability, effects | window2 minus window3 | -0.000 to 0.001 |
| pole_auc, raw, as ep11 | sentence minus window2 | 0.051 to 0.057 |
| stability, raw, as ep11 | sentence minus window2 | -0.003 to -0.001 |
| pole_auc, raw, as ep11 | sentence minus window3 | 0.071 to 0.082 |
| stability, raw, as ep11 | sentence minus window3 | -0.004 to -0.001 |
| pole_auc, raw, as ep11 | window2 minus window3 | 0.019 to 0.027 |
| stability, raw, as ep11 | window2 minus window3 | -0.002 to -0.001 |

| Unit | Agreement | Agreement, marked only | Member pairs on opposite sides | Gap to the mean of the members |
| --- | ---: | ---: | ---: | ---: |
| sentence | 0.187 | 0.127 | one member | one member |
| window2 | 0.224 | 0.169 | 9.7 % | 0.299 |
| window3 | 0.246 | 0.202 | 10.2 % | 0.362 |

Random pairs of sentences of one document stand on opposite sides in 17.3 %.

| Dimension | sentence: pole_auc | sentence: its control | sentence: stability | sentence: its control | window2: pole_auc | window2: its control | window2: stability | window2: its control | window3: pole_auc | window3: its control | window3: stability | window3: its control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.738 | 0.738 | 0.945 | 0.945 | 0.694 | 0.710 | 0.946 | 0.951 | 0.681 | 0.702 | 0.947 | 0.954 |
| general | 0.711 | 0.711 | 0.957 | 0.957 | 0.653 | 0.661 | 0.956 | 0.960 | 0.621 | 0.632 | 0.958 | 0.962 |
| prescriptive | 0.793 | 0.793 | 0.957 | 0.957 | 0.762 | 0.771 | 0.955 | 0.958 | 0.744 | 0.758 | 0.954 | 0.957 |
| hedged | 0.767 | 0.767 | 0.968 | 0.968 | 0.686 | 0.718 | 0.977 | 0.972 | 0.659 | 0.702 | 0.982 | 0.973 |

### Blind reading inside the run

| Dimension, pass | Top fiftieth as high | Top tenth as high | Marker-free top as high | Bottom tenth as low | Marker-free bottom as low | Middle: high / low of 8 | Top tenth as low | Bottom as high | Non-sentences in top / bottom of 14 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame, first | 4 of 8 | 5 of 14 | 6 of 18 | 14 of 14 | 22 of 22 | 0 / 7 | 7 of 14 | 0 of 14 | 1 / 0 |
| frame, second | 5 of 8 | 5 of 14 | 7 of 18 | 13 of 14 | 21 of 22 | 0 / 6 | 7 of 14 | 1 of 14 | 1 / 0 |
| stance, first | 1 of 8 | 2 of 14 | 4 of 22 | 2 of 14 | 3 of 22 | 1 / 0 | 0 of 14 | 0 of 14 | 0 / 0 |
| stance, second | 1 of 8 | 2 of 14 | 4 of 22 | 1 of 14 | 2 of 22 | 1 / 0 | 0 of 14 | 0 of 14 | 0 / 0 |
| inferred, first | 0 of 8 | 2 of 14 | 4 of 22 | 4 of 14 | 4 of 22 | 1 / 0 | 2 of 14 | 0 of 14 | 0 / 0 |
| inferred, second | 1 of 8 | 3 of 14 | 6 of 22 | 5 of 14 | 6 of 22 | 1 / 0 | 1 of 14 | 0 of 14 | 0 / 0 |
| general, first | 7 of 8 | 8 of 14 | 13 of 16 | 11 of 14 | 10 of 17 | 1 / 6 | 5 of 14 | 1 of 14 | 0 / 1 |
| general, second | 7 of 8 | 9 of 14 | 14 of 16 | 11 of 14 | 10 of 17 | 2 / 6 | 5 of 14 | 1 of 14 | 0 / 1 |
| prescriptive, first | 5 of 8 | 6 of 14 | 2 of 18 | 13 of 14 | 21 of 22 | 0 / 8 | 8 of 14 | 0 of 14 | 0 / 0 |
| prescriptive, second | 5 of 8 | 6 of 14 | 2 of 18 | 13 of 14 | 21 of 22 | 0 / 8 | 8 of 14 | 0 of 14 | 0 / 0 |
| hedged, first | 3 of 8 | 5 of 14 | 3 of 17 | 13 of 14 | 20 of 22 | 1 / 6 | 9 of 14 | 0 of 14 | 0 / 1 |
| hedged, second | 3 of 8 | 6 of 14 | 4 of 17 | 13 of 14 | 19 of 22 | 1 / 6 | 8 of 14 | 0 of 14 | 0 / 1 |

| Agreement of the two passes | Items | Same label | Share | Kappa |
| --- | ---: | ---: | ---: | ---: |
| frame | 60 | 56 | 0.933 | 0.856 |
| stance | 60 | 59 | 0.983 | 0.934 |
| inferred | 60 | 51 | 0.850 | 0.625 |
| general | 60 | 58 | 0.967 | 0.943 |
| prescriptive | 60 | 60 | 1.000 | 1.000 |
| hedged | 60 | 56 | 0.933 | 0.833 |
| all | 360 | 340 | 0.944 | 0.914 |

First-person word, on the stance direction: all 12.2 %, top_tenth 3.9 %, bottom_tenth 23.4 %.

### Marker deletion: share of the gap to the marker-free mean that closes

| Dimension and pole | Sentences | Gap before | Closed by deletion | Closed by random words |
| --- | ---: | ---: | ---: | ---: |
| frame high | 200 | 0.0568 | 23 % | 0 % |
| stance high | 50 | 0.0772 | 20 % | 0 % |
| stance low | 200 | -0.0367 | 19 % | 3 % |
| inferred high | 200 | 0.0282 | 11 % | -2 % |
| inferred low | 182 | -0.0310 | 84 % | -5 % |
| general high | 200 | 0.0529 | 33 % | 11 % |
| general low | 200 | -0.0237 | 5 % | -13 % |
| prescriptive high | 200 | 0.0944 | -2 % | 2 % |
| hedged high | 200 | 0.0730 | 42 % | 1 % |

### Length, components and concentration, headline set

| Dimension | Explained by 20 components | Agreement left | Correlation with length | Top tenth in three documents | Bottom tenth | Top tenth marker-free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| frame | 0.752 | 0.121 | 0.189 | 37 % | 39 % | 72 % |
| stance | 0.647 | 0.012 | 0.148 | 52 % | 22 % | 99 % |
| inferred | 0.774 | 0.026 | 0.007 | 43 % | 41 % | 99 % |
| general | 0.602 | 0.011 | 0.272 | 25 % | 36 % | 73 % |
| prescriptive | 0.889 | 0.027 | 0.092 | 41 % | 45 % | 83 % |
| hedged | 0.809 | 0.123 | 0.419 | 21 % | 40 % | 72 % |

### Precision of every marker family of lexicon 5, and when and on which frame it was last read

| Family | Dimension, pole | Last read for run, frame | Right / wrong / unclear | Precision | Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| reporting_verbs | frame high | ep15 (R313/A13), version 1 | 24 / 4 / 2 | 0.80 | 1501 |
| source_phrases | frame high | ep15 (R313/A13), version 1 | 22 / 8 / 0 | 0.73 | 1501 |
| citations | frame high | ep15 (R313/A13), version 1 | 21 / 4 / 5 | 0.70 | 1501 |
| quotations | frame high | ep15 (R313/A13), version 1 | 22 / 3 / 5 | 0.73 | 1501 |
| others_stance | stance high | ep11 (R313/A19), version 2 | 23 / 2 / 5 | 0.77 | 1911 |
| own_stance | stance low | ep15 (R313/A13), version 1 | 27 / 2 / 1 | 0.90 | 1502 |
| inferential_connectives | inferred high | ep11 (R313/A19), version 2 | 24 / 2 / 3 | 0.83 | 1911 |
| epistemic_must | inferred high | ep15 (R313/A13), version 1 | 16 / 3 / 2 | 0.76 | 1502 |
| evidential_verbs | inferred high | ep17 (R313/A21), version 2 | 23 / 5 / 2 | 0.77 | 1711 |
| perception_record_verbs | inferred low | ep17 (R313/A21), version 2 | 24 / 3 / 3 | 0.80 | 1711 |
| bare_plural_subject | general high | ep15 (R313/A13), version 1 | 21 / 3 / 6 | 0.70 | 1502 |
| indefinite_subject | general high | ep15 (R313/A13), version 1 | 23 / 3 / 4 | 0.77 | 1502 |
| habitual_adverbs | general high | ep15 (R313/A13), version 1 | 25 / 4 / 1 | 0.83 | 1502 |
| restrictive_when | general high | ep15 (R313/A13), version 1 | 21 / 3 / 6 | 0.70 | 1502 |
| past_events | general low | ep15 (R313/A13), version 1 | 25 / 1 / 4 | 0.83 | 1501 |
| single_occasions | general low | ep15 (R313/A13), version 1 | 28 / 1 / 1 | 0.93 | 1501 |
| dates_times | general low | ep15 (R313/A13), version 1 | 25 / 3 / 2 | 0.83 | 1501 |
| deontic_modals | prescriptive high | ep11 (R313/A19), version 2 | 25 / 3 / 2 | 0.83 | 1911 |
| directive_phrases | prescriptive high | ep15 (R313/A13), version 1 | 23 / 6 / 1 | 0.77 | 1502 |
| imperatives | prescriptive high | ep15 (R313/A13), version 1 | 27 / 2 / 1 | 0.90 | 1502 |
| epistemic_adverbs | hedged high | ep15 (R313/A13), version 1 | 23 / 3 / 4 | 0.77 | 1502 |
| appearance_verbs | hedged high | ep15 (R313/A13), version 1 | 27 / 1 / 2 | 0.90 | 1502 |
| hedging_modals | hedged high | ep17 (R313/A21), version 2 | 22 / 7 / 1 | 0.73 | 1711 |

23 families: 6 read on version 2 (3 for this run), 17 still carry a read on version 1.

### Topics of the writers

| Dimension, writer, generation | Asked | Kept | Pairs read, all dropped | No readable pair |
| --- | ---: | ---: | ---: | ---: |
| frame, deepseek 1 | 72 | 72 | 0 | 0 |
| frame, deepseek 2 | 72 | 69 | 3 | 0 |
| frame, minimax 1 | 72 | 68 | 3 | 1 |
| frame, minimax 2 | 72 | 65 | 6 | 1 |
| frame, claude 1 | 72 | 71 | 1 | 0 |
| frame, claude 2 | 72 | 72 | 0 | 0 |
| frame, claude_b 1 | 72 | 65 | 7 | 0 |
| frame, claude_b 2 | 72 | 69 | 3 | 0 |
| stance, deepseek 1 | 72 | 72 | 0 | 0 |
| stance, deepseek 2 | 72 | 72 | 0 | 0 |
| stance, minimax 1 | 72 | 72 | 0 | 0 |
| stance, minimax 2 | 72 | 72 | 0 | 0 |
| stance, claude 1 | 72 | 72 | 0 | 0 |
| stance, claude 2 | 72 | 72 | 0 | 0 |
| inferred, deepseek 1 | 72 | 68 | 4 | 0 |
| inferred, deepseek 2 | 72 | 68 | 4 | 0 |
| inferred, minimax 1 | 72 | 63 | 9 | 0 |
| inferred, minimax 2 | 72 | 65 | 7 | 0 |
| inferred, claude 1 | 72 | 72 | 0 | 0 |
| inferred, claude 2 | 72 | 72 | 0 | 0 |
| inferred, claude_b 1 | 72 | 67 | 5 | 0 |
| inferred, claude_b 2 | 72 | 64 | 8 | 0 |
| general, deepseek 1 | 72 | 72 | 0 | 0 |
| general, deepseek 2 | 72 | 72 | 0 | 0 |
| general, minimax 1 | 72 | 72 | 0 | 0 |
| general, minimax 2 | 72 | 72 | 0 | 0 |
| general, claude 1 | 72 | 71 | 1 | 0 |
| general, claude 2 | 72 | 72 | 0 | 0 |
| general, claude_b 1 | 72 | 71 | 1 | 0 |
| general, claude_b 2 | 72 | 70 | 2 | 0 |
| prescriptive, deepseek 1 | 72 | 64 | 8 | 0 |
| prescriptive, deepseek 2 | 72 | 61 | 11 | 0 |
| prescriptive, minimax 1 | 72 | 72 | 0 | 0 |
| prescriptive, minimax 2 | 72 | 71 | 1 | 0 |
| prescriptive, claude 1 | 72 | 71 | 1 | 0 |
| prescriptive, claude 2 | 72 | 72 | 0 | 0 |
| prescriptive, claude_b 1 | 72 | 71 | 1 | 0 |
| prescriptive, claude_b 2 | 72 | 70 | 2 | 0 |
| hedged, deepseek 1 | 72 | 72 | 0 | 0 |
| hedged, deepseek 2 | 72 | 71 | 1 | 0 |
| hedged, minimax 1 | 72 | 72 | 0 | 0 |
| hedged, minimax 2 | 72 | 72 | 0 | 0 |
| hedged, claude 1 | 72 | 71 | 1 | 0 |
| hedged, claude 2 | 72 | 71 | 1 | 0 |
| hedged, claude_b 1 | 72 | 70 | 2 | 0 |
| hedged, claude_b 2 | 72 | 71 | 1 | 0 |

### Example groups: shown of candidates

| Dimension | both_high | both_low | disagree | free_high | free_low |
| --- | ---: | ---: | ---: | ---: | ---: |
| frame | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,589 | 5 of 3,353 |
| stance | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 3,715 | 5 of 2,993 |
| inferred | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 3,555 | 5 of 3,368 |
| general | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,592 | 5 of 1,854 |
| prescriptive | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,702 | 5 of 3,516 |
| hedged | 5 of 34,074 | 5 of 34,074 | 5 of 34,074 | 5 of 2,614 | 5 of 3,158 |

## Deviations

1. The topics of ep15's generations 1 and 2 were used again; generation 3 served the pilots and the replacement writer. The pilots had used the first 8 generation-3
   topics of DeepSeek, which are also topics of `claude_b`, generation 2.
2. Two quality pilots with the cloud writers ran before the definitions were fixed, and the definitions were sharpened after each. Nothing from them is in the set.
3. The writers were told a few banned words ("according to", "generally", "infer", "indicate" and the like), because the assignment's definitions name them. They saw no lexicon.
4. The wide modal family was also applied to hedged (may, might, could), which the assignment asks for prescriptive only. It changes the marker-free group, not a marked one.
5. A writer whose pairs failed the read was replaced, although the assignment names this only for one-word swaps. The failed sets stay in the tracked folder and are shown apart.
6. The three changed marker families were read once, 30 hits each, seed 1711, by the model that wrote the patterns. Development samples (seeds 1700 to 1702) were looked at before, and for
   families of 186 to 376 hits they overlap with the counted sample.
7. The second blind pass had other numbers and another order, but came minutes after the first in the same session, so the first labels were not out of the evaluator's reach. The agreement of 0.944 is
   an upper limit. Both passes were fast: all 360 labels of each were written within a minute.
8. The modal groups are not cut as in audit 4: "must" and "should or shall" leave out sentences with "must have" and "should have", so they hold 545 and 871, not 571 and 1,005. The other two groups have the audit's size (622, 148).
9. `embed-pairs` was stopped once by a time limit and started again from the beginning; it writes nothing before it is done.

## What this does not show

- That general, obligation or hedging are no dimensions of the text. It shows that these pairs, this rule and this model do not give a score that is distinct from the other five.
- What the prescriptive direction now reads. Its low poles mix necessities and judgements of the past, and the past carries part of the contrast (‡ audit 5, material 1).
- That hedged is free of length: its high version is the low one plus a phrase (25.0 against 18.9 words), without a control phrase as frame has one. The score correlates 0.419 with length.
- That the frame direction rests on more than its own pairs: "framed above phrase in every pair" is measured on the pairs the direction was built from.
- Agreement between model families. In five dimensions the between-writer stability (0.945 to 0.968) is between two Claude writers. The directions from the failed cloud pairs alone correlate 0.60 to 0.96 with the headline scores.
- Anything firm on rare poles: 51 sentences of another's stance, 186 observed, 273 inferred, 324 own stance.
- That the asserted, descriptive or unframed side is measured. These poles have no markers, and the low labels of the blind reading are lenient there.
- Precise shares from 14 or 8 sentences a cell, or anything on other embedding models, other languages or clauses.

## Scale

Unit texts are streamed. Vectors are read from the memory-mapped file in blocks of 8,192, the most corpus vectors held at once. Held beside them: 20,203 pair vectors of the three pair sets, and
in the deletion check at most 400 texts and vectors per pole. The run took 1,235 s on 4 threads.

## The outside anchor on these directions (not run here)

```
R=/work/embed-write/output; E=$R/epistemic-dims/ep17; NEW=$R/epistemic-dims/anchor-ep17
IN="--frame $R/epistemic-corpus-v2/frame.jsonl --units $R/epistemic-corpus-v2/units/units-sentence.jsonl \
  --vectors $R/epistemic-dims/v2-vectors/vectors-sentence.npy \
  --pairs $E/headline-pairs --pair-vectors $E/pair-vectors.npy --pair-index $E/pair-vectors.json \
  --model-dir /home/dev/.cache/embed-write/models/bge-m3"
python -m experiments.epistemic_anchor freeze --out $NEW $IN \
  --verdicts $R/epistemic-dims/anchor-r313/verdicts.jsonl --lexicon 5 \
  --headline hedged_asserted prescriptive_descriptive --other-note "not distinct in run ep17"
python -m experiments.epistemic_anchor run --out $NEW
```

‡ `--lexicon` is required since EP-20; EP-23 may add more required arguments. `headline-pairs/` holds the pairs of the writers that passed, and is written by `embed-pairs`. No dimension is distinct, so `--headline` names the two of the first anchor run for comparison only.
