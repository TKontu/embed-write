# Candidate 3 proposal: audit log (D-023) — counts only

Each draft of the proposal and of its page is audited by an independent strong-model review
(D-014) against the D-023 bar, using the corpus. Everything here is LLM-built, not expert judgment.
Full audit reports quote corpus text and stay private (gitignored, `output/proposal-c3/`). The
page stays "in preparation" until an audit finds nothing material.

| # | Round | Audited | Verdict | Material | Minor |
| --- | --- | --- | --- | --- | --- |
| 1 | R299 | content draft 1 (`docs/discovery/proposal-c3-draft1-r299.md`) | not yet | 10 | 7 |
| 1p | R299 | page built from draft 1 on main a956ba5 (planner's own look, real Chromium) | not yet | 6 | 2 |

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
