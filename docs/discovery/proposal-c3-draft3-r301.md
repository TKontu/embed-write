# Proposal candidate 3, draft 3 (R301/A1) — counts only

LLM-built, not expert judgment. Private draft under the gitignored output folder; this record holds
counts only (D-023).

Changes against draft 2: description 1 paragraph rewritten (7 sentences, contrast dropped, one
authoring body added, 7-of-8 reason stated); 2 of 42 examples replaced; 5 card wording changes;
`_evidence.reliability` (101 of 139 pooled, about 7 in 10) and `_evidence.example_documents` (5)
added. No new labelling run.

## Audit 2 findings

| Finding | Status |
| --- | --- |
| A1 description | resolved |
| A2 two positive examples | resolved |
| B1 page "Other" capitalisation | not (page, R301/A2) |
| B2 page basis line | partly (basis text now in the genre file; display is R301/A2) |
| B3 overview position bands | not (page, R301/A2) |
| C1 sitting draw | not (planner decision, page side) |
| m1 label reliability | partly (pooled figure stated; 93 testimony/finding labels not re-checked) |
| m2 leftover word in narrative definition | resolved |
| m3 chapter-end summaries | resolved |
| m4 cited literature / maxims | resolved |
| m5 findings-list lead-in | resolved |
| m6 fact restated in analysis | resolved |
| m7 frame residue and count | partly (count reconciled; about 5 % residue left for the sitting filter) |
| m8 page polish | not (page) |
| m9 accepted state | not (page) |
| m10 operator doc | not (docs, out of scope) |
| m11 console 404s | not (page) |

## Self-check

- Examples verbatim script: 42 checked, 0 problems (none from the test half, each with a title).
- `experiments.proposal_check`: exit 0; schema, identity, moves (10), provenance (exact 42),
  diversity, leakage (test examples 0), evidence (largest move share 0.19, other share 0.02),
  length (42) all pass.
- `service.genre.load_genre` loads the draft; 0 TODO in the draft files.
- Unit gate: 2423 tests, OK, 21 skipped.
