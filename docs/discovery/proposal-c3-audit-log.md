# Candidate 3 proposal: audit log (D-023) — counts only

Each draft of the proposal and of its page is audited by an independent strong-model review
(D-014) against the D-023 bar, using the corpus. Everything here is LLM-built, not expert judgment.
Full audit reports quote corpus text and stay private (gitignored, `output/proposal-c3/`). The
page stays "in preparation" until an audit finds nothing material.

| # | Round | Audited | Verdict | Material | Minor |
| --- | --- | --- | --- | --- | --- |
| 1 | R299 | content draft 1 (`docs/discovery/proposal-c3-draft1-r299.md`) | not yet | 10 | 7 |
| 1p | R299 | page built from draft 1 on main a956ba5 (planner's own look, real Chromium) | not yet | 6 | 2 |
| 2 | R300 | content draft 2 and page iteration 2 (real Chromium) | not yet | 6 | 11 |
| 3 | R301 | content draft 3 (`docs/discovery/proposal-c3-draft3-r301.md`), page and sitting on main 7bfb6c7 (real Chromium) | not yet | 3 | 14 |
| 4 | R302 | content draft 4 (`docs/discovery/proposal-c3-draft4-r302.md`), page, sitting and operator doc on main e328571 (real Chromium) | **pass** | 0 | 14 |
| 5 | R306 | content draft 5, epistemic draft 1 (`docs/discovery/proposal-c3-draft5-r306.md`), content only | not yet | 4 | 12 |
| 6 | R307 | content draft 6, epistemic draft 2 (`docs/discovery/proposal-c3-draft6-r307.md`), content only | not yet (close) | 2 | 13 |

## Audit 1, content (R299)

Sound: the choice of genre, the 12 exclusions, and the idea behind the move list; keep 10 moves.
`proposal_check` on draft 1: 7 of 8 checks pass (40 of 40 examples are exact corpus sentences, no
leakage); `evidence` fails on `other` 0.177 against 0.15.

Auditor's blind checks: 72 sampled labels, 46 agree with the model labels (kappa 0.59; 39 of 57 on
prose only). Own labelling of 63 fresh sentences (52 prose): 23 clear, 24 hesitations between two
moves, 5 real prose with no move. All 63 `other` labels read: about 54 conversion residue, 9 prose.

Material findings (moves by id):

1. Description: 5 claims false or overclaimed for 4 to 5 of the 9 in-genre documents.
2. Subset: 1 of the 9 documents is heavily conversion-damaged, 2 are atypical members; a clean
   core for counts is 7 documents.
3. Sample frame: stratified over whole files, so appendices, transcripts and references are
   over-drawn; 15 of 72 sampled sentences are not prose (the model said 8).
4. Label reliability: shares of 4 moves are off by up to a factor of two; position histograms rest
   on 12 to 19 sentences per small move and on file position, not report-body position.
5. `background_fact` is a four-part catch-all colliding with `finding` and `causal_reasoning`.
6. `event_sequence` / `history_and_precedent`: the time boundary does not fit 4 of 9 documents;
   survival and rescue narrative and later events have no home.
7. Examples: 5 faulty (1 contradicts its own card, 1 carries another move's cue, 1 cut
   mid-quotation, 1 from an appendix, 1 unintelligible alone); 3 with conversion debris.
8. `finding` vs `causal_reasoning` separable only by cue phrase; findings lists in at least 4
   documents carry no cue. Needs a findings-list rule and the section heading on the labels page.
9. Unplaced prose of 7 kinds, the largest being long quotations of pre-accident documents.
10. Expert-facing text: identifiers used as words in all 10 cards; internal status and basis
    strings; `when_to_use` is mostly cue-phrase lists; 1 misleading move name.

## Review 1p, page (R299)

Loads at once and saves, but: 78 edit boxes over 10 moves (about 15,000 px) instead of a readable
proposal; no overview of how a report unfolds; with a real-length description the actions leave the
first screen; leftover chrome ("0 placeholder fields remaining"); identifiers and tool names in
expert-visible text; examples shown as lines in a text box, without their source report. Minor: no
visible accepted state; no timeout on a never-resolving resume.

## Next draft (R300)

Content draft 2: evidence rebuilt on clean body text (the damaged document out until re-converted,
at least 100 sentences per document, a blind spot-check reported beside the figures, shares as
rounded ranges, three position bands); the four leaky boundaries re-cut; description and card texts
rewritten for the expert; faulty examples replaced. Page iteration 2: read-first cards with edit on
demand, an overview strip, a compact first screen tested with real-length content. Then audit 2 of
content and page together.

## Audit 2, content and page (R300, Fable)

Verdict: **not yet** (close), 6 material, 11 minor; private detail in `output/proposal-c3/audit-2.md`.
Draft 2 (PR #764) and page iteration 2 (PR #763) audited together in real Chromium. Held: F2, F3,
F5, F6, F8, F9, F10 resolved; F4 acceptable if stated; P1, P3, P4, P6, P7 resolved; all 42 examples
verbatim, none from the test half; every figure reproduces. Auditor's own blind check: 48 of 70
agree (kappa 0.64); pooled with the drafter's, 101 of 139. Material:

1. Description: two sentences still overclaim for about half the members; one authoring body missing.
2. Examples: 2 positives teach the wrong move (a quoted order; a quotation without context).
3. Page: the id-to-name substitution capitalises the ordinary word "other" in prose (3 cards).
4. Page: no sample size, label reliability, or why rows say 7 reports while the description says 8;
   examples come from 5 reports, unsaid.
5. Overview: 6 of 10 moves read "spread through the report"; show three-band shares per row.
6. End to end: the next labelling draw is not restricted to in-genre body text (70 of 100 drawn
   sentences are out of genre); the sitting folder still holds the old genre file, no sidecar.

## Next draft (R301)

Content draft 3: findings 1, 2 and the minor content findings; reliability stated as "about 7 in
10". Page and sitting: findings 3 to 6 (draw restricted to in-genre body sentences, per planner
decision below), the sitting rebuilt on draft 3. Then audit 3.

## Audit 3, content, page and sitting (R301, Fable)

Verdict: **not yet** (very close), 3 material, 14 minor; private detail in
`output/proposal-c3/audit-3.md`, screenshots in `output/review-rehearsal-r301-audit3/shots/`.
Draft 3 (PR #766) and the page and sitting fixes (PR #767) audited on main 7bfb6c7: page built into a
scratch root and seen in headless Chromium at four sizes; a scratch sitting advanced four times.
The content draft would pass on its own. Held: audit-2 findings 1 to 5 resolved (description 7
sentences, 0 untrue for the 8 members; both replaced examples sound; 42 of 42 examples verbatim, 0
from the test half; 0 mid-sentence "Other"; one basis block; 30 of 30 band shares reproduce);
`proposal_check` 8 of 8. Auditor's blind check: 25 of 42 agree (kappa 0.52); pooled over three
checks 126 of 181, so "about 7 in 10" stands at its lower edge. Restricted draw with an ids-only
frame: 100 of 100 drawn are in-genre body text, 93 to 95 prose, from 2 of the 7 counted reports
(cap raised 20 to 50). Material:

1. Sitting: `advance --frame` refuses the drafter's real frame file (14.6 MB against a 4 MiB file
   bound, 19 562 lines) with a generic message and leaves the sitting half-prepared; bound the
   number of ids, not the file size.
2. Operator doc: `docs/expert-first-sitting.md` still describes the old page (seven moves,
   placeholders) and a command without `--genre-draft`, `--documents`, `--frame`; run as written it
   repeats audit-2 finding 6.
3. Wording: the reliability sentence says "a reader" agreed; all checks were language models. The
   page and the draft must say who built the figure and that no person has checked the labels.

Minor (14): description polish (3 points), one card-rule collision, the older drafter-only
spot-check block beside the pooled figure, testimony and finding labels unchecked, basis-block
wording, "Other:" label case, page polish and accepted state (audit-2 m8, m9, m11 open), about 5
non-sentence items in 100, the draw covering 2 reports and saying little about four moves, labels
page header and missing source and definitions, the body-frame rule untracked.

## Next draft (R302)

Sitting and page code: material 1 and the page half of 3, plus the page and sitting minors that are
cheap. Content draft 4 and operator doc: material 2 and the draft half of 3, the content minors.
Then audit 4.

## Audit 4, content, page, sitting and operator doc (R302, Fable)

**Pass: nothing material.** Draft 4 (PR #770), the page and sitting fixes (PR #769) and the
rewritten `docs/expert-first-sitting.md` audited on main e328571 plus the doc-only review edits:
the page built into a scratch root and seen in headless Chromium at four sizes; two scratch sittings
prepared with the documented commands. Private report `output/proposal-c3/audit-4.md`, 37
screenshots under `output/review-rehearsal-r302-audit4/shots/`. All LLM-built.

Audit-3 findings by the auditor's own evidence: 9 resolved (all 3 material), 1 needing no change,
6 partly, 1 open (the frame rule is still a private script).

Held: `proposal_check` exit 0, 8 of 8 (42 of 42 examples exact, leakage 0, largest move share
0.194, other 0.021); 770 labels, 110 per report over 7 reports, 30 of 30 count and position fields
reproduce; description 7 sentences, 0 untrue for the 8 members; no card-rule collision. Auditor's
blind check on 42 fresh sentences: 34 agree (kappa 0.77); four checks pooled 160 of 223, so "about
7 in 10" holds. The page names language models as the checkers and says no person checked. Frame
19 562 to 19 523 (39 dropped, 0 added); in a random 100 frame lines 93 are sentences. `--frame`
accepts both the ids-only file (1.46 MB) and the full frame file (14.6 MB, extra keys) with
byte-identical samples; 2 of 2 refusals name the option and leave no folder. Sitting as documented:
hold stays "In preparation" through the first advance, build releases it, acceptance in the browser
is imported, the labels page is built; 100 of 100 labelled and the 10-sentence repeat pass done in
one scratch sitting. Draw 100 of 100 in-genre body text, 92 to 95 prose, from 2 reports (50 and
50), cap raised 20 to 50; 3 of 10 moves have 0 to 1 sentences in the sample. Page ready within
150 ms, first screen complete at 1366x768, 1280x660 and 1024x700, 0 console errors.

Minor (14): two move boundaries without a stated rule; the labelling model under-uses one move (5
of the auditor's 8 disagreements); the least-reliable-counts caveat is not rendered on the page;
kappa is a mean of 3 and 2 of 770 labelled items are now outside the frame; frame residue (7 in
100); retry button out of view when scrolled; page polish (links, button style, 2 px scrollbars in
7 of 9 edit boxes, 45 px shift on accept); basis block omits the per-report sample size; labels
page definitions close on each keypress and show no source report; an expert edit after the labels
page exists makes every later advance exit 2 (nothing lost); draw composition; two misleading CLI
next-action lines; frame rule untracked; 6 small doc inaccuracies. The doc ones and the warning
for the late-edit case are fixed in the R302 reconcile PR; the rest are backlog residuals (MV-07,
RS-02, RS-04) and do not hold the sitting.

Not checked: the live server, root and sitting folder; `watch` as a long-running process; a real
LAN address; whether a human expert agrees with any of this.

## Next

Re-prepare the live sitting from draft 4 with the documented commands, release the page, the loop
manager checks it, the operator gives the expert the address.

## Expert verdict on draft 4 (2026-12-02, D-024)

The operator, as expert, saved the audited draft 4, labelled 3 of 100 sentences and rejected the
move list (D-024). Audit 4's pass is a record, not a standing verdict. What the four audits did not
ask: whether the classes sit on one axis (they mixed topic and section role with kind of claim),
and whether independent labellers apply each class the same way (one machine labeller was checked,
"about 7 in 10" overall, never per class).

From audit 5 on, each audit also answers: would an epistemologist accept these classes as distinct
kinds of claim, and would two experts apply them the same way? Its evidence includes agreement
between two or more independent blind labellers, per class, on sentences the definitions were not
tuned on. The page stays "In preparation" until such an audit passes. Epistemic draft 1 is R306/A1.

## Audit 5, content of epistemic draft 1 (R306, Fable)

Verdict: **not yet** (close), 4 material, 12 minor; private detail in
`output/proposal-c3/audit-5.md`. Draft 5 (PR #782, merge b6b26b1) audited as content only: no page,
server or sitting. All LLM-built. From this audit on, the two D-024 questions are answered.

Held: genre name and description unchanged from draft 4; `proposal_check` exit 0, 8 of 8 (26 of 26
examples exact, 0 among the labelled sentences, largest class share 0.349, other 0.083); 770
labels, 110 per report over 7 reports, 18 of 18 count and position fields reproduce; the draft-4
cross-tab is arithmetically right (11 rows, 53 cells, total 770). Agreement recomputed from the raw
labeller files equals the record: 469 held-back sentences, pairwise kappa 0.702, 0.667, 0.734 (mean
0.701), all three agree on 314; one-vs-rest prescription 0.85, other 0.76, fact 0.74, statement
0.74, description 0.65, reasoning 0.64, evaluation 0.58. Bootstrap 95 % interval of the mean 0.66
to 0.74; per-report means 0.59 to 0.81. Freeze and blindness hold as far as files and the
executor's session record show: hashes match, no read of the held-back files between split and
freeze, the held-back Claude labeller read only the class file and the blind sentences.

Would an epistemologist accept the classes? Mostly: one axis (kind of claim), no section role in
any definition, exclusive by an ordered procedure, merging conclusion into reasoning defensible.
Not yet for evaluation (defined so widely that technical conformance counts) and for content of
rules and cited knowledge (no rule between statement and description). Fact against description is
drawn as particular against general: defensible, but not the everyday sense of "description", and
the proposal does not say so up front. Auditor's walk of the procedure on 42 fresh sentences: 24
clean, 16 ambiguous, 2 clear but counter-intuitive.

Would two experts apply them the same way? Four classes yes (0.74 to 0.85), three not yet (0.58 to
0.65; all three labellers agree on fewer than 4 in 10 of the sentences any of them gave those
classes). Auditor's blind check on 70 held-back sentences: agreement 48, 53 and 63 of 70 with the
three labellers (kappa 0.60, 0.68, 0.87) and 55 of 65 with their majority (0.80); the 0.87 is with
the same model family, so the cross-family range 0.60 to 0.73 is the honest proxy. The auditor
hesitated between two classes on 25 of 70 and matched the majority on 12 of those, against 43 of 45
elsewhere.

Material:

1. Description card: 2 of 3 positive examples are statements by the cards' own rule (a relayed
   regulation, a quoted document); the fact card's near-miss mixes in a requirement.
2. No decision rule for rule, procedure and cited-knowledge content: the draft-4 requirement class
   splits 31 statement / 24 description; 21 of 23 description/statement disagreements involve the
   one labeller that saw the "differs from" lines; fact/statement 31, even over the three pairs.
3. Evaluation: one-vs-rest 0.58 (pairs 0.50, 0.56, 0.70; interval 0.47 to 0.69), 17 of 60
   unanimous; confusions with reasoning 39, fact 26; no example teaches its line with reasoning;
   the draft-4 finding class splits 18 / 16.
4. Counts and cross-tab come from the labeller that agrees least with the other two (84 % against
   91 % and 88 %): reasoning 139 against 113 and 84, description 121 against 76 and 79, fact 269
   against 309 and 320; the order of the second to fourth classes changes against the majority.

Minor (12): reliability sentence overstates "the final classes" (two labellers saw a reduced
rendering, 4 near-misses changed after labelling); one reasoning cue contradicted by its own
near-miss; "this case" undefined for other events; 1 borderline fact example; 3 examples with debris
or an unresolved pronoun; 17 of 26 examples from two reports; forward-looking needs have no class;
recorded data against document content; "kappa" and repeated basis text in expert-facing fields;
the cross-tab's "why" omits that four old classes collapse into fact and shows cells under 5; the
"Otherwise" class; the record gives 0.701 as "met" without an interval and the held-back set is
now spent.

Simulated on the existing held-back labels (indicative): merging evaluation into reasoning gives
mean kappa 0.727, all agree 330, no class under 0.65 (reasoning 0.71); merging description into
fact gives 0.706 and leaves evaluation at 0.58.

Not checked: the page, sitting and live server; development iterations 1 and 2; whether a human
expert agrees with any of this.

## Next draft (epistemic draft 2, R307)

Merge evaluation into reasoning (5 classes plus other); repair the description card and state the
particular-against-general rule up front; add a three-line rule for rule, procedure and cited
content and for acts of saying with their content; take counts, positions and the cross-tab from
the three-labeller majority; rewrite the cross-tab's "why"; then measure on a new held-back draw
of at least 300 sentences with all labellers given the same full text, per class with intervals.
Then audit 6. The page stays "In preparation".

## Audit 6, content of epistemic draft 2 (R307, Fable)

Verdict: **not yet, close**: 2 material, 13 minor. Full private report:
`output/proposal-c3/audit-6.md`. LLM-built, not expert judgment.

Sound: every figure of the record reproduces from the raw labeller files (770 of 770 labels, 50 of
50 position bins, 44 cross-tab cells; held-back mean pairwise kappa 0.729, interval 0.684 to
0.774, all agree 247 of 350); the freeze holds (four hashes; frozen and final identical over
definitions, questions, differs-from, examples, near-misses and procedure); the held-back draw was
made after the freeze with 0 overlap with the 770, draft 5's held set, the 305 displayed sentences
and the 24 examples; the description card is right; counts come from the majority.
`proposal_check`: exit 0, 8 of 8, 24 of 24 examples exact.

Audit-5 findings: material 2 resolved (description card; counts from the majority), 1 resolved
with a residual (evaluation merged: reasoning 0.739 held-back but 0.679 over the 770, labeller
counts 118 / 149 / 183), 1 partly (the source rule). Minor: 8 resolved, 3 partly, 1 answered in a
way that created material 2 below.

Like for like on draft 5's 469 held-back sentences: mean 0.727 (draft 5 with the merge applied) to
0.743; description 0.650 to 0.781; statement unchanged (0.735 to 0.737); prescription fell (0.850
to 0.742; on the 276 never tuned on in draft 6: 0.914 to 0.741). Pooled untuned (350 + 469): mean
0.748 (0.716 to 0.776).

Auditor's walk of the procedure on 42 fresh sentences (seeded, 6 per report): 29 clean, 11
ambiguous, 2 clear but counter-intuitive (audit 5: 24 / 16 / 2). Causes of ambiguity: source only
in the context 5, fact or reasoning 2, general or particular 2, list item 1, stated need 1.

Auditor's blind check on 70 held-back sentences (labelled before any label file was opened):
agreement 57, 59 and 64 of 70 with the three labellers (kappa 0.75, 0.79 cross-family; 0.88 with
the same model family) and 63 of 70 with their majority (0.86). The labellers' own pairs on the
same 70 are 0.75 to 0.83, so this sample is somewhat easier than the 350. The auditor hesitated on
26 of 70 and matched the majority on 19 of those, against 44 of 44 elsewhere.

Would an epistemologist accept the classes? Yes as a coarse scheme (directive, relayed content,
the authors' inference or appraisal, singular report, general proposition; no class defined by
section). Two conventions must be said aloud: reasoning holds both inference and value judgement,
and test, calculation and simulation results count as facts. One boundary is not yet drawn (whose
words, material 1) and narrated causation needs one line.

Would two experts apply them the same way? Probably yes for other, fact, reasoning and general
description (0.70 to 0.80). Not yet for statement and prescription at the whose-words boundary.
Cross-family proxy: 0.70 to 0.76 among the labellers, 0.75 and 0.79 for the auditor (audit 5: 0.60
to 0.73).

Material:

1. No rule for another source's content when the source is named only in the context. The
   statement question requires the source in the sentence, so an item of a quoted list or block,
   or a continuation of relayed speech, gets no "yes" anywhere. About 15 of the 45 held-back
   sentences where labellers split over statement are this case; 8 of the auditor's 112 own
   sentences. One of the 4 statement positives has the investigating body itself as its source,
   against the definition; the intended line is nowhere written.
2. Prescription was widened to "stated needs" and lost its reliability: held-back one-vs-rest
   0.686 (pairs 0.82 / 0.69 / 0.55, interval 0.47 to 0.84), all agree on 7 of 18; all 7 are the
   reports' own recommendations; of the 11 splits, 6 are quoted "must" or imperative lines from
   another source, 2 are stated needs that are really judgements, 3 other.

Indicative ceiling (the 17 identifiable held-back sentences settled under repaired wording,
perfect compliance assumed): mean 0.774, all agree 264 of 350, statement 0.801, prescription
0.874, no class under 0.73. No merge is supported: prescription into statement 0.744 (mixes the
authors' call with relayed content), into reasoning 0.729; description into fact 0.726; statement
into fact 0.729. The repair is wording.

Minor (13): the reasoning near-miss also sits on the statement line; fact/reasoning is still the
largest confusion (50 held-back, 120 over the 770; "finding" against "found", one reasoning
positive on that line, no line for a cause told as part of the recorded sequence); three
overstatements in the cross-tab "why"; other 93 mixes 76 other with 17 undecided; the method
sentence says the other counted reports are held back for testing, while counts and test sentences
come from all 7; the expert-facing reliability text names no weak class, no per-report spread and
not that one labeller is of the drafter's model family; two questions are over 120 words; the
records rule is on the fact card only; "a signpost that summarises is other" is counter-intuitive
(fact/other 19); single runs reported, while self-agreement between two runs is 0.90 to 0.94 and
the tuning subset's mean moved 0.736 to 0.710, so "target met" sits inside run-to-run noise;
process (about 80 seconds per 150 to 175 sentences per Claude subagent, one rendered-text hash,
the Workflow call); unexplained abbreviations in examples; standing systems of one named
organisation and the type-or-model rule still split description/fact (22).

Accounting (planner ruling, R307): the lane set `of` = 770 and counted the 17 no-majority
sentences inside other (93) so that the largest share read 0.396 under the checker's 0.40 limit.
By the packet's accounting fact is 0.405, and 0.417 to 0.426 on the held-back draw: fact really is
about 41 % of sentences. Nothing the expert would read was false, but the limit was met by the
denominator. Ruling: the 0.40 limit was set for the ten-move list; with five coarse classes a
largest class a little over 0.40 is a finding, not a defect. Draft 3 shows no-majority separately
(other is the majority's other only), sets `of` to the majority-labelled total, is checked with
`--max-share 0.45`, and states the true share in `_evidence.largest_share_note`.

Not checked: the page, sitting and live server; tuning iterations 1 and 2 and the discarded run;
cloud prompt content beyond the genre hash; independence of the two cloud models; out-of-genre
documents; significance of the like-for-like differences; whether a human expert agrees.

## Next draft (epistemic draft 3, R308)

1. Statement: a sentence inside a quotation, block or list introduced as a source's, or continuing
   a relayed statement, is a statement even without the source repeated, quoted instructions
   included. The investigating body's earlier documents are another source; this report's own
   findings are reasoning; decide signed sidebars. One positive that is a quoted list item; the
   prescription near-miss becomes a quoted "must" line.
2. Prescription: narrow to the report's own call, addressed to someone, for future action. Needs
   without an addressee, needs of the analysis and "is vital / necessary" become reasoning.
3. Fact/reasoning: one line and one near-miss for causes told as part of the recorded sequence;
   remove the found/finding collision and replace the reasoning positive on it.
4. Small: new reasoning near-miss; the three overstatements in the cross-tab "why"; the method
   sentence about testing; shorter questions; a records example on the statement card; the
   summarising-signpost line; one description near-miss each for a standing organisational system
   and a type or model.
5. Accounting as ruled above.
6. Expert-facing reliability text names the weakest classes and the fact/reasoning boundary, and
   says the labellers are language models, one of the drafter's family.
7. Measure again on a new held-back draw of at least 350 (the 350 are spent), same three labellers
   and one text, per class with intervals and per report; add a like-for-like figure on a
   previously labelled set, one repeated run for the run-to-run swing, and a separately reported
   targeted supplement for prescription (about 1 sentence in 30).

Then audit 7. The page stays "In preparation".

## Audit 7, content of epistemic draft 3 (R308, Fable)

Verdict: **not yet, close**: 2 material, 13 minor. Full private report:
`output/proposal-c3/audit-7.md`. LLM-built, not expert judgment.

Sound: every figure of the record reproduces from the raw labeller files (held-back mean pairwise
agreement beyond chance 0.689, pairs 0.682 / 0.632 / 0.752, all agree 238 of 350, 6 of 6 class
rows, the 770 counts, 11 of 11 cross-tab rows, 50 of 50 position bins); the freeze holds (four
hashes; frozen and final card text identical); the held-back draw was made after the freeze with 0
overlap with the 770, the 469, the 350, the 397 displayed sentences, the tuning subset and the card
examples; no card text was written after the held-back figures; the one deviating Claude labeller
run is as reported and shows no effect. 24 of 24 examples are exact; 20 fit their card without
reservation; all 5 near-miss explanations are right. Audit-6 findings: material 1 resolved as text
(prescription), 1 partly (statement); minor 8 resolved, 3 partly, 1 answered, 1 not resolved.

Material:
1. Fact against reasoning is not decided by the text (audit-6 minor 2, now material):
   pair-disagreements 57 (draft 2: 50), reasoning 0.66 (0.74). Silent: a thing not done or absent
   told with a critical colour (the rule names two cue words only); hedged observations, limits of
   evidence, method and assumption statements, what people noticed; a plain against an argued
   cause, where "the cause of a decision" also catches the investigators' own stated purposes. One
   fact example gets a yes at the reasoning question when the questions are asked in order.
2. Whose words (statement, 0.66 unchanged): the class depends on the visible window (only the
   first item of a quoted list has its introduction in the line before); the card treats an issued
   recommendation as a fact in one line and as a statement in one of its positives; the fact and
   statement cards both claim a named organisation's own procedure; unspecific sources are
   undecided; fragments inside quoted lists fall between two rules; two statement positives cannot
   be told from prescriptions without their context.

Held-back disagreements read one by one (112 sentences): the text decides 44 (labeller error, 32
of them one cloud labeller; the pair without it is 0.75); the text is silent, ambiguous or
contradictory on 68, by pair (decides / silent): fact/reasoning 7 / 24, fact/statement 7 / 14,
reasoning/statement 5 / 9, description/reasoning 5 / 9, description/fact 7 / 5,
description/statement 2 / 8, other/statement 3 / 6, prescription/any 4 / 4 (a three-way split
counts under each pair). One model's reading, with the labels visible.

Minor (13): general description narrower and weaker (0.63; the standing-arrangement rule moves
contested sentences to fact; reasoning is asked before description); prescription residue (soft
calls, generic addressees, lead-ins); the other definition the expert reads has two rules that
were not in the labellers' text; the record's like-for-like split is a selection effect, not a
tuning effect (unselected: 0.729 to 0.754 on draft 2's 350, 0.741 to 0.720 on the 770); the
reliability text leaves statement out of the weak classes; the genre page code does not render
the repaired reliability text and its generated sentence would misdescribe the 350 (todo-09
RS-06); the share note speaks process to the expert; examples per report are 6 / 6 / 5 / 4 / 3 and
one acronym is unexplained; the private label file stores "other" for the 19 no-majority
sentences; 1 of the 56 supplement sentences is an earlier card example; fact is becoming the
landing class for unclear sentences (47 sentences moved into a fact majority on the 770, 8 of them
unanimous); 13 frozen-version Claude runs, not 17; one labeller carries most of the avoidable
disagreement.

D-024's question: yes as five distinct kinds of claim; not yet mutually exclusive by
construction. Draft 3 against draft 2: model agreement does not separate them; draft 3 is the
better text for a person (short questions, one clear prescription idea, conventions said aloud),
draft 2 only in that its description card still covered how a system normally works.

Share (planner ruling, R308): fact is 46.5 % on the 770, 47.1 % on the new draw and 50.1 % on
draft 2's 350; single labellers give 42 to 48 %. About 5 points come from the new rules. It is a
measured property of these reports under these definitions, and fact stays the best-agreed class
(0.75). The 0.45 limit was the planner's, set before this was known. From here `proposal_check`
runs with `--max-share 0.50` for the five-class layer, the note states the true share, and no lane
is asked to bring the number down. A class above half would still fail.

Not checked: the live page and server; whether a human expert agrees.

## Next (R309): repair, re-read, operator calibration

Decision (planner, on the loop manager's instruction of 2026-12-02, D-025): model agreement has
plateaued (0.73, 0.69; three tuning versions within noise; one labeller agrees with itself at
0.90). No further draft-and-measure cycle on model agreement alone. Draft 3 is the base.

1. Wording repairs only, from audit 7's list: a bare act of communicating is a fact, with what it
   said it is a statement; what a named organisation's procedure says is a statement, that it had
   one and what it did are facts; unspecific sources count as no source; a line for list items
   whose introduction is out of sight; one sentence on the two statement examples that read like
   prescriptions alone; the other rules identical for expert and labellers; a checkability test
   and a longer list of judging words for fact against reasoning, the investigators' own purpose a
   fact; "about this case" in the reasoning question, or the fact example replaced; statement
   named among the weak classes; the process sentence dropped from the share note; the label file
   corrected. The standing-arrangement rule stays as it is, flagged for the operator to rule on.
2. The page says that the figures were measured before these clarifications. No new headline
   measurement; one independent re-read of the edited cards for contradictions.
3. The three model labellers label the 30 corpus-wide calibration sentences
   (`output/epistemic-corpus/draw-calibration.jsonl`) under the repaired text; the page is built
   with `service.review_calibration build`, checked in a real browser by the planner and by the
   loop manager, and only then given to the operator. The operator's labels are rulings on the
   open conventions; a gap between operator and models outranks model agreement (D-025). The
   definitions are worded for accident reports; on corpus-wide sentences some wording has no
   referent, which the calibration will show.

## R309 result: repair done, page check by the planner (2026-12-02)

LLM-built throughout; no expert judgment. Counts only.

- Repair (PR #794, record `proposal-c3-draft8-r309.md`): steps 1 and 2 above are done in the
  private draft-8 genre file. Both material findings of audit 7 are repaired as wording; of the 13
  minor, 5 repaired, 2 partly, 5 answered, 1 open (the genre page, RS-06). The re-read took two
  passes (2 material and 5 minor, then 0 material and 4 minor); the pass-2 fixes were not read
  again. No agreement was measured again. No audit 8: by the decision above the operator's
  calibration is the next evidence.
- Calibration labels: three blind model labellers, 30 sentences, 0 missing; all three agree on
  14, a majority on 30. 8 sentences come from accident reports, 22 from other areas. Low
  three-way agreement on a corpus-wide list was expected; it is not a verdict on the text.
- Page check (planner, headless Chromium, real list and draft-8 genre file, private scratch root,
  not the live root): the page works (30 items, 0 refused, keys, save, resume, end screen, 0
  console errors, fits a 390 px screen). It is not ready for the operator. It is the first
  sitting's labels page unchanged: the title says "first pass", the key line and the definitions
  fold say "moves" (and "0 = move 10" for five classes), the heading and the neighbouring
  sentences are marked by grey type only, undo sits below the definitions fold, and nothing says
  the definitions were written for accident reports. The description definition also ends with a
  note about examples that this page does not show.
- Next: RS-07 (page wording, code), then build on the live root with
  `service.review_calibration build`, planner and loop manager check it in a browser, then the
  operator labels. Still open for the operator: the standing-arrangement convention.
