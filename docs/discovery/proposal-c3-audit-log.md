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
