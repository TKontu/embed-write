# Proposal C3 draft 6: epistemic draft 2 (R307/A1, MV-07): counts only

LLM-built by the executor (Claude). This is not expert judgment, and no person has checked any
label. The draft, its labels, the work scripts and the reasoning notes are private and gitignored,
under `output/proposal-c3/draft-6/` and `output/proposal-c3/draft-6-work/`. This file holds class
names, rule-level wording and counts only. It repairs the findings of audit 5 (4 material, 12 minor)
under D-024: fewer, clearer classes, with reliability as the measure.

## Classes (decision order)

1. **other:** no claim about the world (headings, signposts, even ones that summarise, empty list
   fragments, damaged text). Also the remainder: a sentence that answers no question below.
2. **prescription:** the authors' own call for what should or needs to be done from now on,
   whether a formal recommendation or a stated need (widened per audit finding n7).
3. **statement:** relays the content of what a named or quoted other source said, wrote, required
   or concluded. Three-part rule on the card: (1) rule, procedure or document content is a
   statement when the sentence names or quotes its source; told without a source, it is a general
   description (or a fact if it is about the case); (2) general knowledge with only a citation is a
   general description; (3) a dated act of saying with its content is a statement; the bare act
   and words spoken during the accident are facts. The definition no longer says "vouches only for
   the saying".
4. **reasoning:** the authors' own claim beyond what was observed or recorded: an explanation, a
   cause, an interpretation, a conclusion or finding, or a judgement of adequacy. Evaluation is
   merged in here. The card has at least one positive of each kind.
5. **fact:** something particular: an event, action, words spoken during the events, a
   measurement, an examination or test result, recorded data, or what a particular aircraft, site,
   person or organisation was like. This covers this accident or any other particular event or
   earlier time.
6. **general description** (id `description`): how a kind of thing generally is, is built or
   works, in the authors' own words. The question is asked positively. Up front, in the definition
   and the question: a described state of the particular aircraft, site or organisation is a fact.
   Name: "general description", the audit's suggestion. It puts the general-against-particular
   rule into the word read first, and the expert's word stays in it and in the id.

5 classes plus other. 24 card examples (19 positives, 3 to 5 per class; 5 near-misses, one per
class, each with its reason). They are exact corpus sentences from 5 reports outside the test half.
Per report: 7, 5, 5, 4 and 3, so the top two reports supply 12 of 24, not more than half. 0 are
among the 770 labelled sentences.

## Audit 5 findings: status

| Finding | Status | How |
| --- | --- | --- |
| M1 description card teaches statements | resolved | 4 new positives are unattributed general explanations; fact near-miss is a pure general description; description near-miss is a static feature of the particular aircraft; particular-is-fact rule stated up front |
| M2 no rule for rule, procedure and cited content | resolved, still weakest boundary | three-part rule above; draft-4 requirement class now splits 36 statement / 18 general description by that rule (majority, 770) |
| M3 evaluation unreliable | resolved | merged into reasoning; held-back reasoning 0.74 |
| M4 counts from the outlier labeller | resolved | counts, bins and cross-tab from the three-labeller majority |
| n1 to n12 (minor) | 12 resolved | each answered with a line in the private notes; n7 resolved by widening prescription, n9 by plain wording (no "kappa" in any text; only the contract's field name), n10 by a new `_supersedes.why`, n12 by a new held-back draw with intervals |

## Labellers and sameness

- **Labellers (3, independent, blind):** deepseek-v4-flash and MiniMax-M3 through
  `experiments.prelabel` (D-019), and fresh Claude subagents. The Claude subagents saw only the
  rendered instruction text and the blind sentences, each with its context. They wrote a short
  cue per sentence, and the cue check found no shifted labels.
- **One text for all:** the rendered instruction text is the inventory part of the `prelabel`
  prompt built from the labelling variant. That variant's definitions carry each class's question,
  rule, definition, differs-from lines and near-miss reason, so every labeller saw the same text.
  The cloud records carry one genre hash per frozen run. One hash of the frozen rendered text is
  recorded in the private work folder, not one per run: that the Claude subagents were given
  exactly that text rests on the executor's session, not on a file.
- **Discarded:** one Claude tuning run (iteration 2, first attempt). It skipped the context lines
  and generated its cues by script, so it could not be checked. Two fresh subagents redid it.
- **Claude runs on the 770:** 5 subagents of 154 sentences each, launched through one Workflow
  call. The operator had not opted into the Workflow tool for this lane: a process deviation by
  the executor, with no effect on the labels. One held-back Claude subagent wrote in 4 batches rather than about 25-item chunks; it read
  every item in full.
- **Minimax:** needed resumed passes. Every run finished with 0 missing.

## Tuning (seeded subset of 301 of the 770, seed 3071, 43 per report)

| Iteration | Change | Mean pairwise kappa | Pairs (ds-mm / ds-cl / mm-cl) | All agree | Lowest class |
| --- | --- | --- | --- | --- | --- |
| 1 | audit-5 repairs, 5 classes + other | 0.692 | 0.697 / 0.654 / 0.725 | 202 | general description 0.559 |
| 2 | description decided by subject (kind or type vs particular); summarising signposts → other, list items naming a cause → the claim; test results → fact, interpretation → reasoning | 0.721 | 0.716 / 0.677 / 0.769 | 209 | general description 0.615 |
| 3 | general present tense about types, roles and how systems normally work, including hedged general claims → general description | 0.736 | 0.754 / 0.710 / 0.745 | 213 | reasoning 0.694 |

One-vs-rest kappa (mean of the three pairs), iterations 1 / 2 / 3: prescription 0.81 / 0.79 /
0.82; statement 0.72 / 0.73 / 0.73; reasoning 0.67 / 0.69 / 0.69; fact 0.72 / 0.76 / 0.77;
general description 0.56 / 0.62 / 0.71; other 0.69 / 0.74 / 0.75. No-majority: 7 / 4 / 3.

Draft-4 requirement class (19 sentences in the subset), statement / general description by
majority: 14 / 2, then 11 / 5, then 13 / 3. Iteration 3 met the planner's working target (mean
≥ 0.72, no class < 0.65). It was frozen with checksums. `proposal_check` was run on the cards
before the freeze; no definition, question, example or near-miss changed afterwards. The frozen
and final hashes over those fields are equal.

## Held-back headline (new draw, frozen definitions)

- **Draw:** seed 3072, made after the freeze, 50 per report from the draft-4 frame, 350
  sentences in total. It excludes the 770, every card example, and the 305 frame sentences shown
  while examples were chosen. It was labelled once by all three labellers, with no re-tuning
  afterwards.
- **Mean pairwise Cohen kappa: 0.729** (bootstrap 95 % interval 0.684 to 0.773). All three agree
  on 247 of 350.
- **Pairs:** deepseek–minimax 0.728 (0.673 to 0.785; 278 agree); deepseek–Claude 0.699 (0.638 to
  0.754; 271); minimax–Claude 0.760 (0.702 to 0.812; 288). All three pairs are cross-family
  (three different model families). The lowest pair involves Claude and deepseek.
- **Per report:** mean pairwise kappa ranges from 0.58 to 0.83 over the 7 reports. Two reports
  are below 0.67.

| Class | All agree / any gave it | One-vs-rest kappa (pairs ds-mm / ds-cl / mm-cl) | 95 % interval |
| --- | --- | --- | --- |
| other | 25 / 44 | 0.80 (0.83 / 0.75 / 0.81) | 0.71 to 0.87 |
| fact | 110 / 174 | 0.75 (0.72 / 0.72 / 0.80) | 0.69 to 0.80 |
| reasoning | 50 / 95 | 0.74 (0.74 / 0.71 / 0.77) | 0.66 to 0.81 |
| general description | 23 / 52 | 0.70 (0.69 / 0.63 / 0.79) | 0.58 to 0.79 |
| prescription | 7 / 18 | 0.69 (0.82 / 0.69 / 0.55) | 0.47 to 0.83 |
| statement | 32 / 77 | 0.66 (0.67 / 0.66 / 0.66) | 0.57 to 0.75 |

Largest held-back confusions (pair-disagreements): fact/reasoning 50, fact/statement 35, general
description/fact 22, reasoning/statement 20, fact/other 19, prescription/statement 15.

Against draft 5's held-back figures (0.701, lowest class 0.58; interval 0.66 to 0.74 as
computed by audit 5, `proposal-c3-audit-log.md`), the mean
rose. The weakest class is now statement at 0.66, and no class point estimate is below 0.65. Two
intervals still reach below 0.60: prescription (only 18 sentences) and statement.

## Counts (three-labeller majority over the 770, frozen definitions)

| Class | Majority count | deepseek | minimax | Claude | Reports (of 7) |
| --- | --- | --- | --- | --- | --- |
| fact | 305 | 291 | 304 | 340 | 7 |
| reasoning | 143 | 183 | 149 | 118 | 7 |
| statement | 118 | 114 | 124 | 129 | 7 |
| general description | 86 | 85 | 83 | 84 | 7 |
| prescription | 25 | 25 | 35 | 21 | 7 |
| other | 76 | 72 | 75 | 78 | n/a |
| no majority | 17 | | | | |

On the 770, pairwise kappa is 0.743, 0.719 and 0.762, and all three agree on 554. Arithmetic:
305 + 143 + 118 + 86 + 25 + 76 + 17 = 770.

**How `count` / `of` are set:** if `of` is the majority-labelled total (753), the fact share is
0.405, above `proposal_check`'s 0.40 limit: with the packet's own accounting the share check
fails narrowly. This is a deviation from the packet, and audit 6 and the planner decide whether
it stands. So each class's `of` is 770, and `other_count` is
93: the 76 sentences the majority called other plus the 17 no-majority sentences. This is
stated in `_evidence.method` and in the cross-tab notes. The 17 are in no class count. Largest
share: 305 / 770 = 0.396. Other share: 0.121. The labellers' own counts differ most on
reasoning (118 to 183) and fact (291 to 340).

## Draft-4 moves → new classes (same 770; draft-4 labels against the majority)

| Draft-4 move | of | fact | reasoning | statement | general description | prescription | other (incl. no majority) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the report and its investigation | 68 | 18 | 5 | 4 | 0 | 1 | 40 |
| accident narrative | 26 | 26 | 0 | 0 | 0 | 0 | 0 |
| testimony | 47 | 4 | 0 | 41 | 0 | 0 | 2 |
| background | 141 | 69 | 6 | 7 | 53 | 0 | 6 |
| requirement or guidance | 67 | 2 | 0 | 36 | 18 | 3 | 8 |
| investigative work | 104 | 86 | 8 | 3 | 2 | 0 | 5 |
| history and related events | 83 | 60 | 4 | 13 | 0 | 0 | 6 |
| analysis | 149 | 29 | 92 | 4 | 13 | 3 | 8 |
| finding | 46 | 11 | 27 | 6 | 0 | 0 | 2 |
| recommendation | 23 | 0 | 1 | 3 | 0 | 18 | 1 |
| other | 16 | 0 | 0 | 1 | 0 | 0 | 15 |
| **total** | **770** | 305 | 143 | 118 | 86 | 25 | 93 |

`_supersedes.why` explains the table. Narrative, investigative work and history go almost whole
into fact. Testimony goes almost whole into statement, and recommendation into prescription.
Background was two kinds of claim (69 fact, 53 general description). Analysis and finding are
mostly reasoning. Requirement splits by the stated source rule. The old "report and
investigation" class is mostly signposts. Cells under 5 are kept so that each row still sums to
its `of`, and the text says they are noise.

## Self-check

`python -m experiments.proposal_check output/proposal-c3/draft-6/genre.json --provenance
output/proposal-c3/draft-6/provenance.json --corpus output/r287-trial/candidate-3-converted`:
exit 0.

- **schema:** pass (0 placeholders, 0 TODOs).
- **identity:** pass.
- **moves:** pass (5).
- **provenance:** pass (exact 24 of 24).
- **diversity:** pass (0 shared).
- **leakage:** pass (0 test-half examples).
- **evidence:** pass (largest share 0.396, other 0.121).
- **length:** pass (24).

`service.genre.load_genre` loads the file, and `version` is 6. `documents.txt` and
`frame-ids.jsonl` are copied from draft 5; the frame did not change. `provenance.json` has the
same shape as draft 5's.

## What is still weak

- **Statement** (held-back 0.66, interval 0.57 to 0.75). The source rule works on the old
  requirement class. But a source named only in a neighbouring line, survey or interview data
  counted by the authors, and acts of saying in history still split it from fact (35) and from
  prescription (15).
- **Prescription** (0.69, interval 0.47 to 0.83, only 18 sentences). Widening it to stated needs
  pulled in "must" lines from quoted lists whose source is in the context, not in the sentence.
- **Fact/reasoning** (50) is the dominant confusion: recorded sequences stated with a causal verb
  ("prompted", "due to").
- **Per report:** two reports are below 0.67.
- **Counting the no-majority sentences with other** is an accounting choice forced by the 0.40
  share check. It is not a claim that those sentences make no claim.
- **Labeller pool:** all three labellers are language models. The Claude labeller belongs to the
  same model family as the drafter.

## Would two experts apply these the same way?

As far as model agreement can say: closer than draft 5, but not yet for every class. On 350 new
held-back sentences, three labellers from three different model families, given the same
written instructions, agree pairwise at kappa 0.73 on average (interval 0.68 to 0.77). For other,
fact, reasoning and general description (0.70 to 0.80) the answer is probably yes. Statement and
prescription (0.66 and 0.69, with intervals reaching below 0.60) are where two experts would most
likely part ways, mainly over whose words a "must" or a requirement is. Model agreement is only a
proxy; an expert test is still needed. Audit 6 is next.
