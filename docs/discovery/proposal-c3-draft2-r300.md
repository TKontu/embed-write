# Candidate 3 genre proposal, draft 2 (R300/A1, MV-02) — counts only

LLM-built, not expert judgment. The genre file, provenance, labels, spot check and notes are
private (gitignored, main checkout `output/proposal-c3/draft-2/`). This record holds counts only:
no sentences, headings, titles or document ids. Base `8939faa`. Answers audit 1 (10 material,
7 minor findings).

## Set

- Genre members: 8 of 21 documents (draft 1: 9; one secondary account moved out). Out: 13.
- Counted: 7 (one member stays in the genre but out of the pool: converted text too damaged).
- Examples from the 5 counted documents outside the test half of `split_documents(ids, 0.5, 0)`.

## Frame and sample

- Body-only frame: 38 415 segmented sentences in the 7 documents, 20 182 kept after removing
  front and back matter, contents/reference/endnote sections, captions, tables, footnotes,
  fragments, duplicates and OCR-damaged sentences.
- Sample: 770 sentences, 110 per document, 11 per tenth of the body; deepseek-v4-flash (D-019
  cloud trial) via `experiments/prelabel.py`; 0 invalid replies.
- Blind spot check (executor labels first, then compared): 69 sentences, 53 agree (77 %),
  kappa 0.74 (audit 1: 46 of 72, 0.59).

## Inventory (10 moves, display name added)

| move | labelled | share | documents | position tenths 1-10 (body) |
| --- | --- | --- | --- | --- |
| the report and its investigation | 68 | 8.8 % | 7 / 7 | 11 7 3 9 6 11 7 5 3 6 |
| accident narrative | 26 | 3.4 % | 5 / 7 | 9 8 3 0 2 0 2 2 0 0 |
| testimony | 47 | 6.1 % | 6 / 7 | 5 3 5 2 8 6 5 5 6 2 |
| background | 141 | 18.3 % | 7 / 7 | 24 26 14 17 16 10 13 7 13 1 |
| requirement or guidance | 67 | 8.7 % | 6 / 7 | 1 6 6 6 9 13 9 2 7 8 |
| investigative work | 104 | 13.5 % | 7 / 7 | 5 10 26 18 9 12 10 7 5 2 |
| history and related events | 83 | 10.8 % | 7 / 7 | 10 8 3 2 12 11 12 12 6 7 |
| analysis | 149 | 19.4 % | 7 / 7 | 4 8 15 14 13 12 12 26 20 25 |
| finding | 46 | 6.0 % | 7 / 7 | 6 1 1 5 0 1 4 6 8 14 |
| recommendation | 23 | 3.0 % | 6 / 7 | 0 0 0 0 1 0 1 3 8 10 |

- `other`: 16 / 770 = 2.1 % (draft 1: 17.7 %). Largest move 19.4 %.
- Examples: 42 (32 positive, 10 near-miss), each with a document title in the private sidecar;
  all verbatim sentences (scripted check: 42 of 42, 0 problems).

## proposal_check (counts-only output)

```
schema: pass invalid_genre=0 placeholders=0 todos=0
identity: pass invalid=0
moves: pass total=10 invalid=0
provenance: pass exact=42 substring=0 absent=0 missing=0 invalid_entries=0 invalid_documents=0 corpus_mismatch=0
diversity: pass shared_sentences=0 near_positive_overlap=0 insufficient_documents=0
leakage: pass test_examples=0 unknown_documents=0 missing=0
evidence: pass invalid_moves=0 invalid_top=0 unbalanced=0 largest_move_share=0.19350649350649352 other_share=0.02077922077922078
length: pass total=42 short=0 long=0
```

`service.genre.load_genre` loads draft 2 with `display_name` present; no TODO.

## Audit 1 findings

- F1 description: resolved
- F2 subset: resolved
- F3 sample frame: resolved
- F4 label reliability: resolved (one model; agreement reported beside the figures)
- F5 background catch-all: resolved
- F6 time boundary: resolved
- F7 examples: resolved
- F8 finding vs analysis: resolved (page must show section headings: residual for the page)
- F9 unplaced prose: resolved (rules, no new move)
- F10 machine wording: resolved
- Minor: 6 resolved, 1 open for the page (examples come from two industries only).

## Residuals

- One model, one pass; the spot check is the executor's, not the expert's.
- Accident narrative is 3.4 % and absent from 2 of 7 documents at this sampling depth.
- Analysis vs history is the softest boundary (model precision 8/13 and 5/9 on the check).
- Not yet audited: D-023 needs audit 2 before anything reaches the expert.
