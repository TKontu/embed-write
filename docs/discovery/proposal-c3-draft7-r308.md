# Proposal C3 draft 7: epistemic draft 3 (R308/A1, MV-07): counts only

LLM-built by the executor (Claude). This is not expert judgment, and no person has checked any
label. The draft, its labels, the work scripts and the reasoning notes are private and gitignored,
under `output/proposal-c3/draft-7/` and `output/proposal-c3/draft-7-work/`. This file holds class
names, rule-level wording and counts only. It repairs the findings of audit 6 (2 material, 13
minor) under D-024 with wording only: same genre, same 7 counted reports, same 5 classes plus
other, same decision order.

**Headline: the repair did not raise agreement.** On 350 new held-back sentences, mean pairwise
agreement is 0.689 (95 % interval 0.637 to 0.733). Draft 6 scored 0.729 on its own draw. The
`proposal_check` share test fails at `--max-share 0.45`: fact is 349 of 751 = 0.465. Both are
reported as measured. Nothing was re-tuned after the held-back run.

## What changed from draft 6, per audit-6 finding

| Finding | Status | Change |
| --- | --- | --- |
| M1 source named only in the context | resolved in wording; statement still weak | The statement definition and question now cover a sentence inside a quotation, block or list that the heading or the line before introduces as a source's ("X states that:"), whatever its content, quoted "must" lines included. The investigating body's own earlier reports and recommendations count as another source. This report's own findings are reasoning. A signed sidebar is the report's own voice. The old positive that contradicted the definition is replaced. New: a quoted list-item positive, a quoted order-instruction positive, a records near-miss on the statement card. Measured effect: held-back statement 0.66 (draft 6 0.66). |
| M2 prescription too wide | resolved in wording; partly open | Narrowed to the authors' own call, addressed to someone, for action from now on. Needs with no addressee, needs of the analysis, and "is vital / necessary" are reasoning; this is said on both cards. Quoted calls are statements. Steps of a test or procedure carried out are facts. The near-miss is now a quoted "must" line of a government order. |
| n1 reasoning near-miss on the statement line | resolved | Replaced by a plain causal step in the sequence of events (a fact), with no rule named. |
| n2 fact/reasoning | resolved in wording; still the largest confusion | Decided: a cause told plainly as one step in the course of events is a fact. A cause the authors argue for, hedge or conclude is reasoning, and so is the cause of a decision or of an organisational failing. The rule is on both cards, with a near-miss. "found"/"finding" is removed from the fact definition and the reasoning question, and the positive that sat on it is replaced. Two conventions are said aloud: reasoning holds inference and value judgement; test, calculation and simulation results are facts (a simulation-result fact positive was added). |
| n3 overstatements in `_supersedes.why` | resolved | Rewritten from the real counts (below). No-majority is stated separately. |
| n4 accounting | resolved per ruling | `other_count` is the majority's other only. No-majority is outside every class. Consequence: the share check fails (below). |
| n5 method sentence | resolved | The method now says the examples come from 5 of 7 reports, and the counts and test sentences from all 7. |
| n6 reliability text | resolved | The text names the three weakest classes with their figures, the fact/reasoning boundary, the per-report range, that the labellers are language models, and that one is of the drafter's family. "Agreement beyond chance" is used, never "kappa". |
| n7 question length | resolved | Questions are 48 to 62 words (statement 62, prescription 60). The rules moved into the definitions and differs-from lines. |
| n8 records vs documents | resolved | A records line and a records near-miss are on the statement card. |
| n9 summarising signpost | answered | Other now covers only a signpost that just says what another part covers. One that also says what is the case is labelled by that claim. Held-back fact/other pair-disagreements: 5 (draft 6: 19); other/statement: 18. |
| n10 single runs | resolved | A repeated run and a like-for-like figure are reported. |
| n11 process | answered | A rendered-text hash is recorded per labeller run. No Workflow tool was used. Claude runs again took about 70 to 110 s each. |
| n12 abbreviations | resolved | All examples carrying the listed abbreviations were replaced. Kept: one acronym expanded in its sentence, the two investigating bodies' acronyms, one radar acronym in a definition, and an engine model number. |
| n13 standing systems / type or model | resolved within the contract | The contract allows one near-miss per class. A type-or-model description is now a positive, and a standing process of one named company (a fact) is the description near-miss. Both rules are in the differs-from lines. |

2 material: both resolved in wording, measured effect small or none (statement), mixed
(prescription). 13 minor: 11 resolved, 2 answered.

Cards: 24 examples (19 positives, 3 to 5 per class; 5 near-misses, each with its reason). All are
exact corpus sentences from 5 reports outside the test half. Per report: 6, 6, 4, 4, 4, so the top
two supply 12 of 24. None is among the 770, the 469, the 350 or the new draws.

## Labellers and sameness

- **Labellers (3, independent, blind):** deepseek-v4-flash and MiniMax-M3 through
  `experiments.prelabel` (D-019), and fresh Claude subagents. Each subagent got only the rendered
  instruction file and its blind sentence file, with heading, previous and next line. Each wrote
  a cue per sentence, in chunks of about 25. The cue check found 0 shifted labels in all runs.
- **One text for all:** one rendered instruction text per version, built from the labelling
  variant. Every Claude subagent reported the sha256 of the file it read: all 17 frozen-version
  runs report the frozen hash, and each tuning run reported its version's hash. All 3 955
  frozen-version cloud records carry one genre hash.
- **Deviation:** one held-back Claude subagent reported that it first wrote labels for 50 items
  before reading them. It noticed, cut them, and relabelled after reading. The final file holds
  only the redone labels.
- **Minimax** needed up to 6 resumed passes. Every run finished with 0 missing.
- **Run-to-run swing:** deepseek repeated the 301-sentence frozen tuning run. It agreed with
  itself on 280 of 301 (agreement beyond chance 0.90).

## Tuning (301 spent sentences, seeded, deliberately hard)

The subset is all 135 spent sentences on which draft 6's labellers split with statement or
prescription involved (this includes the held-back sentences audit 6 identified, and the
prescription splits), plus a seeded fill (seed 3081) to 43 per report. Draft 6's own labels on
this subset give 0.494.

| Iteration | Change | Mean pairwise | Pairs (ds-mm / ds-cl / mm-cl) | All agree | Lowest class |
| --- | --- | --- | --- | --- | --- |
| 1 | all audit-6 repairs | 0.575 | 0.609 / 0.536 / 0.581 | 171 | statement 0.44 |
| 2 | source must be visible in the sentence, heading or line before; prescription excludes quoted lines | 0.569 | 0.588 / 0.538 / 0.581 | 170 | prescription 0.46 |
| 3 | statement "whatever its content"; procedure and test steps are facts, not prescriptions | 0.584 | 0.586 / 0.529 / 0.637 | 173 | statement 0.46 |

One-vs-rest, iterations 1 / 2 / 3: prescription 0.51 / 0.46 / 0.50; statement 0.44 / 0.48 / 0.46;
reasoning 0.60 / 0.61 / 0.60; fact 0.66 / 0.64 / 0.68; general description 0.63 / 0.55 / 0.57;
other 0.55 / 0.54 / 0.61. No-majority: 16 / 20 / 13. The three versions are within run-to-run
noise of each other. The working target (mean ≥ 0.74) was not met on this subset. Version 3 was
frozen with checksums (genre file, labelling variant, rendered text, spec) after `proposal_check`
card checks passed. The frozen and final hashes over definitions, questions, differs-from,
examples and near-misses are equal.

## Held-back headline (new draw, frozen definitions)

- **Draw:** made after the freeze, seed 3082, 50 per report from the draft-4 frame, 350 in total.
  It excludes the 770, the 469, the 350, every card example of drafts 5 to 7, and the 397 frame
  sentences displayed while choosing examples. It was labelled once by all three labellers, with
  no re-tuning.
- **Mean pairwise agreement beyond chance: 0.689** (bootstrap 95 % interval 0.637 to 0.733).
  All three agree on 238 of 350; a majority exists for 342.
- **Pairs:** deepseek–minimax 0.682 (0.621 to 0.736; 270 agree); deepseek–Claude 0.632 (0.564
  to 0.697; 259); minimax–Claude 0.752 (0.698 to 0.802; 289).
- **Per report** (mean pairwise, 7 reports): 0.61, 0.63, 0.67, 0.67, 0.67, 0.68, 0.72. Spread
  0.61 to 0.72.

| Class | All agree / any gave it | One-vs-rest (pairs ds-mm / ds-cl / mm-cl) | 95 % interval |
| --- | --- | --- | --- |
| fact | 126 / 190 | 0.75 (0.73 / 0.70 / 0.83) | 0.70 to 0.81 |
| other | 11 / 27 | 0.70 (0.80 / 0.63 / 0.69) | 0.56 to 0.83 |
| statement | 40 / 93 | 0.66 (0.68 / 0.64 / 0.66) | 0.57 to 0.74 |
| reasoning | 43 / 102 | 0.66 (0.63 / 0.58 / 0.77) | 0.58 to 0.73 |
| general description | 16 / 48 | 0.63 (0.61 / 0.54 / 0.73) | 0.50 to 0.73 |
| prescription | 2 / 10 | 0.50 (0.45 / 0.60 / 0.44) | 0.08 to 0.77 |

Confusions (pair-disagreements): fact/reasoning 57, fact/statement 41, reasoning/statement 24,
description/reasoning 23, description/fact 22, other/statement 18, description/statement 17.
Labeller counts (deepseek / minimax / Claude): fact 152 / 156 / 169, reasoning 91 / 62 / 59,
statement 54 / 71 / 66, description 25 / 34 / 37, other 21 / 21 / 16, prescription 7 / 6 / 3.

Against draft 6 (0.729 on its own draw, 0.684 to 0.773), the mean fell by 0.04. That is larger
than the 0.03 run-to-run swing audit 6 measured, and the intervals overlap. No class point
estimate rose on the new draw. Prescription has only 10 sentences, so its figure is close to
uninformative; see the supplement.

## Like for like (draft 6's 350 held-back sentences, now tuning data)

| Class | Draft 6 (as published) | Draft 7 (frozen) |
| --- | --- | --- |
| mean pairwise | 0.729 | 0.754 |
| fact | 0.75 | 0.79 |
| other | 0.80 | 0.79 |
| reasoning | 0.74 | 0.75 |
| general description | 0.70 | 0.74 |
| prescription | 0.69 | 0.77 |
| statement | 0.66 | 0.68 |

These were tuning data here: 104 of the 350 are in the tuning subset. Split: on the 246 never
tuned on, draft 7 is 0.825 and draft 6 is 0.830, so there is **no gain**. On the 104 tuned on,
draft 7 is 0.580 and draft 6 is 0.488. The like-for-like gain is therefore a tuning effect.

## Prescription supplement (separate; never mixed into the headline)

Drawn after the freeze, seed 3083, 8 per report, 56 sentences. The rule was mechanical: a modal
or recommendation word (should, must, shall, recommend, need to, require that) or a leading
imperative from a fixed verb list. The pool was the frame outside every labelled set and every
displayed sentence. Mean pairwise 0.683 (0.557 to 0.809); all agree 38 of 56. Prescription:
all agree on 14 of the 27 where any labeller gave it, one-vs-rest 0.67 (0.51 to 0.81). Statement
0.72, reasoning 0.68. Pair-disagreements: prescription/statement 13, prescription/reasoning 10.
On the 770, by contrast, prescription is 15 of 21, one-vs-rest 0.88: formal recommendations
agree, but modal lines that are quoted or have no addressee still split.

## Counts (three-labeller majority over the 770, frozen definitions)

| Class | Majority count | deepseek | minimax | Claude | Reports (of 7) |
| --- | --- | --- | --- | --- | --- |
| fact | 349 | 327 | 340 | 359 | 7 |
| reasoning | 143 | 202 | 141 | 123 | 7 |
| statement | 121 | 110 | 136 | 143 | 7 |
| general description | 61 | 54 | 70 | 65 | 7 |
| prescription | 15 | 16 | 20 | 15 | 5 |
| other | 62 | 61 | 63 | 65 | n/a |
| no majority | 19 | | | | |

Arithmetic: 349 + 143 + 121 + 61 + 15 + 62 = 751 sentences with a majority, plus 19 with none,
makes 770. Per the planner's ruling, no-majority sentences are outside other. Each class's `of`
is 751, and `other_count` is 62. The checker requires `of` equal to `sentences_labelled` and
counts plus other to equal it, so `sentences_labelled` holds 751. `_evidence.method` says in
plain words that 770 were labelled and 19 had no majority. On the 770, pairwise agreement is
0.714 / 0.685 / 0.761 (mean 0.720, 0.687 to 0.751) and all three agree on 546. All 770 were
labelled under earlier drafts and 197 of them are in this draft's tuning subset, so this is not a
test.

## Draft-4 moves → new classes (same 770, majority only)

| Draft-4 move | of (majority) | fact | reasoning | statement | general description | prescription | other | no majority (not counted) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the report and its investigation | 66 | 23 | 6 | 7 | 0 | 0 | 30 | 2 |
| accident narrative | 26 | 26 | 0 | 0 | 0 | 0 | 0 | 0 |
| testimony | 46 | 4 | 0 | 42 | 0 | 0 | 0 | 1 |
| background | 139 | 79 | 6 | 6 | 44 | 0 | 4 | 2 |
| requirement or guidance | 62 | 13 | 1 | 37 | 9 | 0 | 2 | 5 |
| investigative work | 103 | 93 | 5 | 2 | 0 | 0 | 3 | 1 |
| history and related events | 82 | 62 | 3 | 12 | 0 | 0 | 5 | 1 |
| analysis | 144 | 36 | 92 | 4 | 8 | 2 | 2 | 5 |
| finding | 46 | 13 | 25 | 7 | 0 | 0 | 1 | 0 |
| recommendation | 21 | 0 | 4 | 3 | 0 | 13 | 1 | 2 |
| other | 16 | 0 | 1 | 1 | 0 | 0 | 14 | 0 |
| **total** | **751** | 349 | 143 | 121 | 61 | 15 | 62 | 19 |

`_supersedes.why` now uses these counts. Narrative and investigative work go almost whole into
fact; history goes mostly into fact. Testimony goes almost whole into statement, and
recommendation mostly into prescription (13 of 21). Background was two kinds of claim. Analysis
is mostly reasoning (92 of 144, with 36 facts), and finding is about half reasoning.
Requirement goes mostly to statement (37 of 62). It is not called a clean split.

## Self-check

`python -m experiments.proposal_check output/proposal-c3/draft-7/genre.json --provenance
output/proposal-c3/draft-7/provenance.json --corpus output/r287-trial/candidate-3-converted
--max-share 0.45`: **exit 1**.

- **schema:** pass.
- **identity:** pass.
- **moves:** pass (5).
- **provenance:** pass (exact 24 of 24).
- **diversity:** pass (0 shared).
- **leakage:** pass (0 test-half examples).
- **evidence:** **fail** (largest share 0.465 > 0.45; other share 0.083; balanced; no invalid
  moves).
- **length:** pass (24).

The only failing condition is the share. The same file passes evidence at `--max-share 0.47`;
this is shown for diagnosis, not claimed. `_evidence.largest_share_note` says in plain words
that fact holds 349 of 751 (46.5 %), that this is above the 45 % limit, and that the figure is
reported as measured. Fact's share rose from 0.405 (draft 6, same accounting) because the
narrowed rules moved sentences into fact: causes told in the sequence, procedure steps, and
list items with no visible source. `service.genre.load_genre` loads the file, and `version` is
7. `documents.txt` and `frame-ids.jsonl` are copied from draft 6; the frame did not change.
`provenance.json` has the same shape as draft 6's.

## What is still weak

- **Agreement fell** on the new draw (0.689 against 0.729), and no class rose. The like-for-like
  gain disappears on sentences not tuned on.
- **Prescription** (held-back 0.50 on 10 sentences; supplement 0.67): formal recommendations
  agree (0.88 over the 770), but quoted or addressee-less modal lines split three ways.
- **Statement** (0.66) did not move. The visible-source rule is applied differently: one cloud
  labeller labels quoted blocks by content, and the Claude labeller extends continuation to
  distant list items.
- **Fact/reasoning** is the largest confusion (57). The labellers' reasoning counts differ by
  half (59 to 91 held-back, 123 to 202 over the 770).
- **General description** fell to 0.63 (interval 0.50 to 0.73).
- **Share check** fails at 0.45 (fact 46.5 %).
- **Labeller pool:** all three are language models, and the Claude labeller is of the drafter's
  family. The Claude subagents label about 150 to 175 sentences in 70 to 110 s.
- **Tuning subset design:** enriching it with hard cases made tuning figures incomparable with
  the target, and three iterations did not separate from noise.

## Would two experts apply these the same way?

As far as model agreement can say: **not yet, and not better than draft 6.** On 350 new
sentences, three labellers from three model families, given the same written instructions,
agree at 0.69 on average (interval 0.64 to 0.73). Fact (0.75) and other (0.70) are probably
applied alike. Statement, reasoning and general description (0.63 to 0.66) are where two
experts would likely part, mainly over whose words a sentence is and whether a cause is told or
argued. Prescription is too rare in a random draw to say; on targeted modal sentences it is
0.67. The audit-6 wording repairs are in place, but they did not buy agreement. The data do not
argue for a merge here (no merge was simulated or made); they argue that the remaining
boundaries need a test with people, not more wording against model labellers. Audit 7 is next.

## Corrections after review and audit 7 (planner, R308 reconcile)

The text above is the executor's. The independent review and audit 7 recomputed it from the raw
labeller files; these points correct it. LLM-built.

- "Agreement" in the headline means agreement beyond chance. Raw pairwise agreement on the new
  draw is 0.779.
- Per-report maximum is 0.71 (0.7147), not 0.72; the range is 0.61 to 0.71.
- 13 Claude runs used the frozen version and report its hash; the other 4 of the 17 are tuning
  runs with their own versions' hashes.
- "No class point estimate rose": fact went from 0.748 to 0.754, the same at two decimals.
- Prescription on the new draw is 0.495 (shown as 0.50 here and 0.49 in the genre file).
- Examples per report are 6, 6, 5, 4, 3 (top two still 12 of 24).
- The like-for-like split (246 against 104 sentences) is a selection effect, not a tuning effect:
  the tuning subset was chosen by draft 6's disagreements. Unselected comparisons: 0.729 to 0.754
  on draft 6's 350, and 0.741 to 0.720 on the 770. The two drafts cannot be told apart.
- One of the 56 supplement sentences is a card example of an earlier draft.
- Audit 7 (audit log): not yet, close; 2 material, 13 minor. What follows is in the audit log
  under "Next (R309)".

