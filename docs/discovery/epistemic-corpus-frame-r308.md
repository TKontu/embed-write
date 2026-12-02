# Epistemic corpus frame and draws (R308/A3, G-01 under D-025): counts only

LLM-built by the executor (Claude). Nobody has checked it. No labels were read and no definitions
were applied. The frame, the draws, the script and the per-document stats are private and
gitignored, under `output/epistemic-corpus/`. This file holds counts only: it has no sentences,
ids, titles or file names.

## Purpose

D-025 moves gate G-01 to the whole corpus. This round builds a body-sentence frame over all 65
converted documents, plus two seeded draws. The operator calibrates on the first draw (20 to 30
sentences). The second is held back so the epistemic definitions can be measured corpus-wide.

## Frame

- Source: the 65 converted documents from the R261 intake (7 areas), read-only.
- Sentence splitting and ids: the same splitter and id scheme as the candidate-3 frames, so ids
  line up with earlier drafts.
- Body bounds: candidate 3's seven reports keep their draft-4 start and end headings. In the other
  58 documents, the body runs from the start until the first reference, bibliography, appendix or
  index heading that comes after 30% of the document.
- Skipped inside the body: contents, endnote, footnote, reference, abbreviation, glossary and
  acknowledgement sections, plus the boilerplate passages flagged at intake. The draft-4 residue
  rules (headings, table rows, captions, URLs, reference entries, footnotes, fragments, OCR damage,
  duplicates and so on) are reused verbatim.
- Record shape: the same as the draft-4 frame (id, document key, section type, sentence, and
  context with heading, previous and next sentence), plus an area field, a candidate-3 flag and a
  position.

| Area | Documents | Sentences split | Frame sentences |
| --- | ---: | ---: | ---: |
| biology | 7 | 2,622 | 1,325 |
| computing | 12 | 7,741 | 3,620 |
| engineering | 10 | 41,295 | 18,861 |
| essays | 5 | 726 | 528 |
| physics | 9 | 3,118 | 1,861 |
| social-science | 12 | 6,984 | 4,067 |
| top10 | 10 | 11,074 | 7,158 |
| **total** | **65** | **73,560** | **37,420** |

Frame sentences per document: minimum 20, median 226, maximum 5,238. Candidate 3's seven reports
account for 19,595 frame sentences (52%).

Exclusions from the frame, by reason (over all documents):

| Reason | Count |
| --- | ---: |
| outside body, after (reference lists, appendices, back matter) | 11,980 |
| short (< 40 characters) | 10,336 |
| outside body, before (front matter, candidate-3 reports only) | 2,915 |
| OCR or conversion damage | 2,276 |
| skipped section (contents, notes, references, glossary and similar) | 1,623 |
| fragment (starts lower-case) | 1,573 |
| table row | 1,521 |
| mostly non-alphabetic | 1,120 |
| caption | 681 |
| footnote | 665 |
| reference entry | 649 |
| URL | 495 |
| duplicate within a document | 230 |
| list entry | 28 |
| all capitals | 16 |
| contents leader | 14 |
| no word | 7 |
| transcript residue | 6 |
| intake boilerplate | 5 |

## Draws

- Seed 30825 (Python `random.Random`). The eligible pool is sorted by id, and the rule is recorded
  in the private `draws.json`.
- Eligible: a frame sentence with at least 6 words that is not conversion-damaged (the draft-4
  out-of-vocabulary rule, a 25-letter run, or control characters). It must also not have been
  labelled in the proposal-C3 draft 4, 5 or 6 output or work folders, matched by id or exact text.
  Those are 129 files, holding 1,120 distinct ids. Draft 7 was not opened.
- Draw exclusions: 1,121 already labelled, 98 under 6 words and 115 conversion-damaged. Eligible
  pool: 36,086.
- **(a) Calibration draw:** 30 sentences stratified by area, with 2 per area and the other 16
  allocated in proportion to the eligible pool (largest remainder). By area: biology 2, computing 4,
  engineering 10, essays 2, physics 3, social-science 4, top10 5. Of these, 8 come from candidate 3's
  reports.
- **(b) Held-back measurement draw:** 650 sentences, 10 per document across all 65 documents, with
  no top-up needed. It shares no sentence with (a). By area: biology 70, computing 120,
  engineering 100, essays 50, physics 90, social-science 120, top10 100. Of these, 70 come from
  candidate 3's reports.
- Blindness: no labels were read. The drawn sentences went through mechanical checks only (word
  count, damage rules, id overlap).

## Limits

- The 58 non-candidate documents have no hand-set body bounds: a generic heading rule stands in for
  them. Where a document has no recognisable back-matter heading, its trailing matter stays in the
  frame unless the residue rules catch it.
- The damage checks are heuristic, so some damaged sentences may remain in the draws. The
  calibration page should let the operator skip a sentence.
