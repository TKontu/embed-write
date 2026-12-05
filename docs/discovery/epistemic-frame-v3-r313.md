# Epistemic sentence frame: rules version 3 (R313/A29, EP-22 part 1): counts only

LLM-built by the executor (Claude). Nobody has checked it. Nothing was embedded or scored.

## Read protocol (committed before any sentence was read and before any rule was written)

Judge: **one LLM evaluator (Claude), not an expert**, one pass, sentence text only.

Question: **is this a prose sentence that carries a claim?**

- **yes**: running text with a subject and a finite verb (or an instruction or question), and the claim
  can be understood from the text alone. A few damaged letters, a leading note number or a missing first
  word do not matter if the claim is still clear.
- **no**: label, heading, lead-in without its content, name, bibliographic entry, table, formula or list
  residue, a tail without its main clause, or text so damaged that the claim cannot be told.
- **unsure**: everything else.

Samples are drawn with `random.Random(seed).sample(group, 100)`; the group is in frame order (document id,
then position).

| Read | Group | Seed | Used for |
| --- | --- | ---: | --- |
| 1 | version-2 `ocr` drops (2,627 recorded) | 2201 | whether and how the rule is narrowed |
| 2 | version-2 `fragment` drops (1,329 recorded) | 2202 | whether and how the rule is narrowed |
| 3 | version-2 kept sentences under 40 characters | 2203 | how the full-sentence test is tightened |
| 4 | sentences version 3 keeps and version 2 dropped | 2204 | report only |
| 5 | version-3 kept sentences under 40 characters | 2205 | report only |

How a read decides:

- **`ocr`, `fragment`**: the rule is narrowed only if 20 or more of the 100 are yes (the limit version 2
  used for its section rules). A condition that lets sentences through is adopted only if it lets
  through at least 10 sentences of the sample and at least 80 % of those are yes (unsure counts as not
  yes). If several conditions pass, the one with the most yes is taken. Otherwise the rule stays.
- **Full-sentence test under 40 characters**: the audit read already found 26 of 100 not prose. A
  tightened test is adopted only if it removes at least 5 sentences of read 3 and at least 80 % of those
  are no (unsure counts as not no).
- The fixed word list does not depend on a read.
- Reads 4 and 5 are made once, after the rules are committed. Sentences of reads 1 to 3 are left out of
  their groups; if fewer than 100 then remain, the whole group is read and the repeats are counted.
  Nothing is tuned after them.
