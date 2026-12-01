# Candidate 3 genre proposal, draft 1 (R299/A1, MV-02) — counts only

LLM-built, not expert judgment. The genre file, provenance, labels and notes are private
(gitignored, main checkout `output/proposal-c3/draft-1/`). This record holds counts only: no
sentences, headings or document ids. Base `9c486c3`.

## Reading

- Documents read: 21 of 21 (opening, a body stretch, the close and the section headings of each).
- Kinds of writing found: 2.
  - Accident investigation reports: 9 documents. **The genre is proposed for this subset.**
  - Research papers and essays of several sub-kinds (theory, design, experimental, lecture, field
    study): 12 documents. Out of scope: they share no structure with the reports or with each other.
- Why a subset: the 9 reports unfold the same way (purpose and scope, event history, factual
  information, tests, analysis, findings, recommendations); a single inventory covering all 21 would
  fall back to a generic scientific move list, which D-023 rules out.

## Inventory

- Moves: 10 (plus the reserved `other`). Each has a definition, `when_to_use`, `differs_from`,
  verbatim positive examples (each from a different document) and one near-miss with
  `near_miss_why`.
- Examples and near-misses come only from documents outside the test half of
  `split_documents(ids, 0.5, 0)`: 6 of the 9 in-genre documents qualify; 40 example strings in total.

## Frequency and position (LLM-built labels)

- Model: deepseek-v4-flash (D-019 cloud trial) via `experiments/prelabel.py`, temperature 0.
- Sample: position-stratified, about 40 prose sentences per document, project segmentation.
  355 sentences from the 9 in-genre documents (all 9 represented); 478 more from
  the 12 out-of-genre documents (48 % `other` there, reported only as a check).
- `other` share (in-genre): 63 / 355 = 17.7 %.

| move | labelled | share | documents | position deciles 1-10 | examples (pos + near-miss) |
| --- | --- | --- | --- | --- | --- |
| scope_and_purpose | 19 | 5.4 % | 9 / 9 | 5 2 1 0 5 3 2 1 0 0 | 3 + 1 |
| event_sequence | 26 | 7.3 % | 6 / 9 | 3 3 9 1 0 1 3 2 3 1 | 3 + 1 |
| testimony | 18 | 5.1 % | 8 / 9 | 0 1 1 4 0 5 3 1 2 1 | 3 + 1 |
| background_fact | 84 | 23.7 % | 9 / 9 | 11 10 9 9 8 8 6 7 8 8 | 3 + 1 |
| rule_or_practice | 35 | 9.9 % | 9 / 9 | 0 4 2 3 6 4 2 4 5 5 | 3 + 1 |
| investigative_work | 27 | 7.6 % | 7 / 9 | 1 1 3 5 5 2 3 2 4 1 | 3 + 1 |
| history_and_precedent | 16 | 4.5 % | 8 / 9 | 1 4 0 3 0 3 3 1 0 1 | 4 + 1 |
| causal_reasoning | 42 | 11.8 % | 9 / 9 | 2 3 6 6 6 5 4 8 1 1 | 3 + 1 |
| finding | 13 | 3.7 % | 6 / 9 | 0 1 0 2 1 2 3 1 2 1 | 3 + 1 |
| recommendation | 12 | 3.4 % | 5 / 9 | 0 1 0 1 0 1 2 2 2 3 | 2 + 1 |

## Revisions made

1. Sample restricted to prose (`other` 24.4 % to 18.7 %; mostly tables, contents lists, references).
2. Inventory revised after a 30-sentence spot check: 1 move widened and renamed, 2 definitions
   narrowed, 3 `differs_from` entries added; stricter prose filter. `other` 18.7 % to 17.7 %;
   least frequent move 0.6 % to 3.4 %.
3. Final spot check, 30 labels: 24 agree with the executor's reading, 6 disagree, over 6 different
   move pairs (no pair confused systematically).

## Known weaknesses

- `other` remains above the 15 % bar (17.7 %). The executor judges about 5 of the 63 `other`
  sentences to be prose the moves miss; the rest is conversion residue in the converted files.
- Captions get labelled as the scope move; one move boundary (background fact vs causal
  reasoning) stays soft.
- Examples come from 6 documents only (leakage rule), so they lean towards two industries.
- Three moves are absent from 3 or 4 of the 9 documents in the sample (6, 6 and 5 of 9).
- One model, one labelling pass, no agreement measure; shares are LLM-built estimates over 355
  sentences.
