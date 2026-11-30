# Suggested names for the k = 3 genre candidates (R283, CO-15)

**What this is:** suggestions for the expert to confirm or correct. The names and reasons are
LLM-built (planner) from automatic counts over the R261 intake output. No document was read by the
planner; a local script printed aggregates only. Nothing here names a genre: naming, merging,
splitting and rejecting stay the expert's `[H]` half of CO-15 (D-018). No corpus text, heading,
document id, file or area name appears. The same three suggestions are written into the private
naming sheet (`candidates.md` in the R277 out dir, run-sheet step 0.0) under each candidate.

## Suggestions

Candidate numbers are those of the private sheet and of `genre-split.json` (`candidate-1` to
`candidate-3`, prefill k = 3).

| Candidate | Documents | Suggested name | Reason (structural counts) |
| --- | --- | --- | --- |
| 1 | 22 | **Short paper** | Shortest (median 3 400 words); 64 % carry a reference section but only 5 to 18 % a method, result or introduction heading. Numerals are as dense as in candidate 3 (48 per 1 000 words), but that count includes years and reference-list digits, so it does not show the text is quantitative |
| 2 | 22 | **Essay** | Mid length (median 6 500 words), about a third of the numerals of the others (14 per 1 000), most first-person singular (7.1 per 1 000 against 2.2 and 2.1), fewest reference sections (36 %), almost no tables. "Essay" is a guess from these proxies; nothing here measures how the text argues |
| 3 | 21 | **Long structured research paper** | Longest by far (median 23 800 words, 43 headings), about half carry method (48 %), result (48 %), conclusion (57 %) and introduction (52 %) headings, 81 % a reference section; tables in most |

## Evidence

Basis: 65 converted documents, grouped as in the R277 sheet. Cells are the median with the
interquartile range in brackets, or the share of documents for the heading roles. Heading roles
come from a fixed keyword list written before the run (for example "method", "result",
"conclu"), matched by the script; the planner did not read any heading. "Separation" is the share
of rank variance between candidates (rank eta squared; 0 none, 1 complete). Script: `profile.py`
in the private out dir `r283-a1-out` (not in git).

| Feature | Separation | Candidate 1 | Candidate 2 | Candidate 3 |
| --- | --- | --- | --- | --- |
| Words | 0.69 | 3 448 [1 572, 5 466] | 6 462 [4 538, 7 704] | 23 752 [11 083, 72 946] |
| Headings | 0.55 | 6 [3, 13] | 7.5 [3, 12] | 43 [30, 181] |
| Numerals per 1 000 words | 0.49 | 48.0 [29.6, 67.1] | 14.1 [7.9, 24.4] | 47.5 [43.1, 71.3] |
| Question marks per 1 000 words | 0.21 | 1.5 [0.4, 2.3] | 1.8 [0.9, 2.3] | 0.5 [0.2, 0.8] |
| Result heading | 0.19 | 9 % | 9 % | 48 % |
| Conclusion heading | 0.18 | 14 % | 18 % | 57 % |
| Method heading | 0.18 | 5 % | 18 % | 48 % |
| Table rows per 1 000 words | 0.16 | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.0] | 1.9 [0.5, 4.9] |
| Years per 1 000 words | 0.15 | 5.3 [3.8, 7.9] | 2.3 [1.0, 3.7] | 4.6 [1.7, 6.0] |
| Reference heading | 0.14 | 64 % | 36 % | 81 % |
| Abstract heading | 0.13 | 14 % | 9 % | 43 % |
| Introduction heading | 0.09 | 18 % | 27 % | 52 % |
| First-person plural per 1 000 words | 0.07 | 7.3 [4.7, 12.0] | 7.4 [5.4, 12.6] | 2.7 [1.1, 9.6] |
| First-person singular per 1 000 words | 0.06 | 2.2 [1.1, 7.6] | 7.1 [1.6, 12.4] | 2.1 [1.0, 8.7] |

Candidates 1 and 2 each span all 7 subject areas and candidate 3 spans 6; the largest single area
supplies 5, 6 and 8 documents.

## What the expert should know before accepting a name

- **Length drives the split.** Words separate the candidates far more than any section role does.
  Two documents of the same kind but different length may sit in different candidates. A name that
  describes size ("short", "long") is honest about the evidence and may not be a kind of writing.
- **Candidates 1 and 2 are hard to tell apart by structure.** Their heading counts are nearly the
  same and their heading roles differ modestly (reference heading 64 % against 36 %, method 5 %
  against 18 %); numerals and first-person use differ most. Merging them, or moving documents
  between them, is a reasonable correction.
- **Candidate 3 is the only one with a conventional section skeleton,** and only in about half of
  its documents. It is the natural first genre for G-01 and G-02 if the expert agrees it is one
  kind: section types exist there, and the G-02 selection needs typed sections.
- The grouping is one seed of a k-means over LLM-built features; membership changes between seeds
  (stability 0.64, `docs/discovery/genre-candidates-r276.md`).
- A name says nothing about whether the moves of that kind can be recovered. That is G-01.
