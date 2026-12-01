# Proposal C3 draft 4 against audit 3 (R302/A2) — counts only

LLM-built (executor, Claude). Not expert judgment. The draft, its sitting inputs, the tightened
frame script and the notes are private and gitignored under `output/proposal-c3/draft-4/` and
`output/proposal-c3/draft-4-work/`; this file holds counts only. No new labelling run.

## Self-check (draft 4)

- `python -m experiments.proposal_check output/proposal-c3/draft-4/genre.json --provenance
  output/proposal-c3/draft-4/provenance.json --corpus output/r287-trial/candidate-3-converted`:
  exit 0; schema, identity, moves 10, provenance exact 42 of 42, diversity, leakage 0, evidence
  (largest share 0.194, other 0.021), length: all pass.
- `service.genre.load_genre`: loads. Examples verbatim (script): 42 of 42, 0 problems.
- `grep -c "a reader"` over every draft-4 file: 0. TODO: 0.
- Reliability: 3 blind checks by language models pooled, 126 of 181 (about 7 in 10); kappa field
  0.63 = mean of 0.74, 0.64, 0.52 (stated as a mean, lowest named). `spot_check` block removed.
  `reliability.who` and `member_documents` (8) added per the R302 shared contract; 8 reports
  belong to the genre and 7 of them are counted (`documents.txt`), so the page reads "7 of the 8".

## Sitting inputs

- `documents.txt`: 7 ids (the counted members). `frame-ids.jsonl`: 19 523 ids, 1.46 MB.
- Frame rule tightened (captions, lettered table notes, list entries, cut or fused transcript
  lines): 19 562 before, 19 523 after, 39 dropped. Every frame id equals an id `_draw` builds
  (19 523 of 19 523). Labelled ids still in the frame: 768 of 770 (the 2 out are a caption and a
  table note). Example sentences in the frame: 42 of 42.
- Scratch run (private scratch root, not the live server): held page stayed held through
  `advance`; draw 100 of 100, 10 repeat, cap raised 20 to 50, 2 test-half member reports (50 + 50),
  4 816 excluded by the frame; manual `review_pages build` released the page.

## Audit-3 findings

| Finding | Status | Owner |
| --- | --- | --- |
| M1 `--frame` size bound | partly: `frame-ids.jsonl` (under the bound) ships and the doc names it; code fix not here | A1 (code) |
| M2 operator and expert doc | resolved: `docs/expert-first-sitting.md` rewritten | A2 |
| M3 "a reader" | draft half resolved (0 occurrences, `who` added); page text still says it until A1's `genre.js` change merges | A2 draft / A1 page |
| n1 description polish | resolved (3 of 3) | A2 |
| n2 guidance vs advisory, literature in background | resolved | A2 |
| n3 third blind check | resolved: pooled 126 of 181 | A2 |
| n4 two reliability blocks | resolved: one block | A2 |
| n5 examples | no change needed | — |
| n6 testimony/finding counts unchecked | partly: basis says they are the least reliable; no re-check (no labelling run) | planner |
| n7 basis block wording | not (page code) | A1 |
| n8 "Other:" capital | not (page code) | A1 |
| n9 page polish (m8, m9, m11) | not (page code) | A1 / planner |
| n10 frame residue in the sample | resolved for the named items: 39 dropped by the tightened rule | A2 |
| n11 two-report sample | partly: doc tells expert and operator; split unchanged (R300 decision) | planner |
| n12 labels page header, report, definitions | not (page code) | A1 / planner |
| n13 refusal leaves partial sitting | not (code) | A1 |
| n14 frame rule private only | not: still a private script | planner |

Counts: 17 findings; resolved 6, partly 4 (M1, M3, n6, n11), not 6 (page or code owned by A1,
or the planner), no change needed 1.
