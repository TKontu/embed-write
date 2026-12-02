# Proposal C3 draft 8: wording repair and calibration preparation (R309/A1, MV-07): counts only

LLM-built by the executor (Claude). This is not expert judgment, and no person has checked any
label. The draft, the label files, the work scripts, the notes and the rehearsal page are private
and gitignored, under `output/proposal-c3/draft-8/`, `output/proposal-c3/draft-8-work/`,
`output/epistemic-corpus/calibration-r309/` and `output/calibration-rehearsal-r309/`. This file
holds class names, rule-level wording and counts only.

D-025 governs this lane: wording repairs from audit 7, one re-read, then calibration labels. It was
not a new draft. Same 5 classes plus other, same names, same question order, same 24 examples.
There were no tuning iterations and no new held-back draw. **No agreement was measured again.**
The figures in the file are draft 7's, and the file now says they were measured on the earlier
wording.

## Edit per audit-7 finding (rule level)

| Finding | Status | Change |
| --- | --- | --- |
| M1 fact against reasoning | repaired | A checkability test is on both cards: could a record, a measurement or a witness settle it without judgement? The list of judging and hedging words is longer. These are facts: not-done or absent reports, what people noticed, limits of evidence, the investigators' method, assumption or purpose, and a connective on a fact. A hedged observation is reasoning, and so is an unmeasured "conflicts with / is an instance of". "Cause of a decision" is narrowed to reasons for acting that the authors infer. Item 8: the reasoning question now asks "about this case, this organisation or another particular event or organisation" and exempts reported test or simulation results. The fact example is kept. |
| M2 whose words | repaired | (a) The visible-source rule is called a labelling convenience. "Continuing" means inside the same visibly relayed quotation, block or numbered list. An item with no visible source is labelled by its content; the card says a call seen that way falls to prescription, as a limit of the window. (b) A bare act of communicating is a fact. With what it said, asked or was about, it is a statement. "A recommendation issued" is removed. (c) One identical sentence is on the statement and fact cards: what a named organisation's procedure says is a statement; that it had one, and what it did, are facts. (d) Unspecific sources count as no source. (e) A title or topic line inside a quoted list is other. (f) One sentence on the prescription and statement cards says that the line before decides for the two quoted statement examples. |
| n1 general description narrower | partly; rest open | A general hedged explanation now falls to description through "about this case". The standing-arrangement convention is left open (below). |
| n2 prescription residue | partly | The question now says a bare instruction is "numbered or under a recommendations heading". Soft calls and generic norms are left to the operator. |
| n3 other rules only on the expert's card | repaired | The other definition is in the labellers' rendered text word for word, and question 0 carries the list-item rule. All 57 of 57 expert-read rule fields appear verbatim in the rendered text. |
| n4 like-for-like reading | answered | Already corrected in the R308 record; nothing in the file. |
| n5 reliability text | repaired | Statement (0.66) is named among the weak classes. The per-report range is 0.61 to 0.71. Prescription is 0.49 everywhere in the file (0.495). One sentence says the figures were measured on the previous wording and not again. |
| n6 page does not show the reliability text | open | Page code, todo-09 RS-06, another lane. |
| n7 share note | repaired | The process sentence is dropped; the 349 of 751 (46.5 %) and its meaning are kept. |
| n8 examples, unexplained acronym | repaired | The description definition now says what the acronym means. The examples are unchanged. |
| n9 label file | repaired | The 19 no-majority sentences carry label null. The counts are unchanged; they are draft 7's labels under draft 7's wording, and the method text says so. |
| n10 to n13 | answered | Draw history, landing-class share (passes at 0.50), process, labeller habit. There is nothing to edit. |

2 material: both repaired in wording. 13 minor: 7 repaired, 2 partly, 4 answered, 1 open (n6,
outside the lane); n1's convention is held open on purpose.

**Open convention for the operator (not changed, audit minor 1):** the standing arrangement of one
named organisation, or the fittings of one aircraft, is a fact, not general description. Audit 7
counts: 13 of the 770 sentences moved from description to fact under this rule, 3 of them
unanimous. Of the 47 that moved into fact in all, 8 are unanimous. Also open: a type or model
against the single unit when the sentence does not say which, and soft calls and generic norms.
The definitions are worded for accident reports, so on corpus-wide sentences some words have no
referent.

## Re-read

Two fresh strong-model subagents each read the file once (Agent tool). Neither wrote the edits.
Each had the repaired genre file, audit 7 M1, M2 and G, and the 24 examples in context.

- Pass 1: 2 material, 5 minor. The material ones: two rules conflicted on list lines with the
  introduction out of sight, and the other list-item rule was missing from question 0. All 7 were
  fixed.
- Pass 2: 0 material, 4 minor. All 4 were fixed in wording after pass 2 and not re-read, because
  of the two-pass limit. Pass 2 reported M1, M2 (a) to (f) and repair items 1 to 8 closed.
- Residual: the statement question is 103 words and its definition 258 words. The contract has
  one definition string, so the definition was not split into lines.

## Freeze and checks

- The freeze holds the genre file, the labelling variant, the rendered instruction text and the
  spec, with sha256 checksums. The rendered text is `7d4ead88…2ffb`. The calibration draw was read
  only after the freeze.
- The final file's core hash equals the frozen file's core hash. The core covers definitions,
  questions, differs-from, examples, near-misses, procedure and the other definition.
- `proposal_check --max-share 0.50`: exit 0, all 8 checks pass. Largest share 0.465 (fact), other
  share 0.083, provenance 24 of 24 exact.
- `service.genre.load_genre` loads the file.

## Calibration labelling (30 corpus-wide sentences)

The list holds 8 sentences from accident reports and 22 from other areas. The items file keeps the
draw's `sentence_id`s and its context (heading, line before, line after). There was one rendered
text. Both cloud runs report one genre hash; the Claude subagent reported the frozen rendered-text
hash. All three hashes are equal.

| Labeller | prescription | statement | reasoning | fact | description | other | missing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek | 0 | 1 | 21 | 5 | 3 | 0 | 0 |
| minimax | 0 | 2 | 13 | 8 | 6 | 1 | 0 |
| Claude | 0 | 2 | 8 | 8 | 10 | 2 | 0 |
| majority | 0 | 2 | 14 | 7 | 6 | 1 | — |

All three agree on 14 of 30: 5 of the 8 accident-report sentences and 9 of the 22 others. A
majority exists on 30 and there are 0 no-majority sentences. The labelling was done once, with no
re-tuning. The deepseek reasoning count (21 of 30) is far above the other two, the same habit as
in audit 7's n13.

## Rehearsal build

- The build ran on a private scratch root, never the live root: exit 0, items 30, refused 0.
  The items file needed no change.
- Browser check, headless Chromium:
  - Opened from `file://`, the page shows no cards. Its answer fetch is blocked, with 1 console
    message.
  - Served by a scratch `review_server` on 127.0.0.1:8793 over the scratch root (stopped
    afterwards; port 8742 not touched), it shows 1 sentence card at a time with "0 / 30
    labelled". The definitions list shows 5 class definitions (other is not among them) and the
    procedure shows 7 steps. 0 console messages.
- Dry `compare` was skipped: the tool requires `--answers`.

## Deviations

- The provider premise ("answer one synthetic prompt") was checked by the real runs, not by a
  separate synthetic call.
- minimax's first run stopped after 2 items (truncated reply). One resume pass with the same
  items, variant and output file finished it: 30 records, 0 duplicates.
- The Claude labeller's prompt had one extra line: read "the report's authors" as the document's
  authors on documents that are not accident reports. The cloud labellers' text did not have it.
- The description card's parenthetical was aligned with repair 2 ("that it has a policy or a
  planning process"). This is a wording change; the standing-arrangement rule is unchanged.
- The four pass-2 fixes were not re-read.
