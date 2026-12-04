# Vectors for the version-2 units, the word floor and the clause unit (R313/A14, EP-11): counts only

LLM-built by the executor (Claude). Nobody has checked it. No direction, marker score or statistic was
computed. This file holds counts only. Vectors, samples and verdicts are private and gitignored, under
`output/epistemic-dims/v2-vectors/`.

## Floors, fixed before any text was read or embedded

Only the counts of the populations were known (2,141 dropped sentences of one or two words; 8,367
sentences the splitter cuts). This section was committed before the reads.

- **Word floor.** 60 of the 2,141 are drawn by seed 31314, uniformly over both lengths. Real: prose
  that states, asks, answers or directs something as it stands, such as a two-word directive. Debris:
  headings, labels, names, references, table or formula pieces, remains of a wrong cut. The floor should
  be lowered when **more than 20 %** of the 60 are real. Unclear counts as not real. (20 % is the limit
  the version-2 rules used for re-examining a drop rule.)
- **Clause unit.** 100 of the 8,367 are drawn by the same seed. A split is right when every cut falls
  between two clauses, every part has its own predicate (a subject may be shared), and no boundary that
  the splitter's written rules are meant to cut is missed. Relative and complement clauses are not
  boundaries. The clause unit is dropped from the comparison when **fewer than 80 of 100** are right.
  Unclear counts as not right.
- **Reused vectors.** A reused vector is rejected when a fresh embedding of the same text has a cosine
  **below 0.9999** with it. One such row in the sample rejects the reuse for that unit type.
