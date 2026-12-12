# SQ-04: do sentence moves group by paragraph (R313/A233)

**Reading: "cannot tell at this size"; D alone shows it** (reading 3 of the frozen rule), on labels of language models, one section from each of 40 documents, no expert or operator judgment; the readers saw the paragraph breaks, so a grouping may be their response to them and not the text's. **Unaudited until the D-023 audit.**

The two deciding readers fall on different sides of the rule. For D a move carries on over a real paragraph break less often than over a break put elsewhere in the same section (G 0.076 [0.044, 0.108]), which is *shown*. For L it is not (G 0.033 [-0.002, 0.067]), and a grouping of 0.10 or more is *ruled out*. No interval lies wholly below 0. That one reader passes and the other does not is not a test of a difference between them: their intervals overlap, and the row notes that a reader's own noise lowers its G.

What the rule attaches to this reading: the planner decides from the interval's width whether a larger draw is worth its requests. Both intervals reach about 0.035 to each side of G. MV-22's clause stays above this.

## Basis

Row SQ-04 of `docs/todo-09-corpus.md`, frozen before the run. The labels are MV-20's stored ones (`docs/discovery/moves-targets-r313.md`), taken and checked as in SQ-03: L is the local reader `c0.qwen4-35b-a3b-iq4`, D is `deepseek-v4-flash`, M is MiniMax-M3 with thinking off. L and D decide; M stands beside. No request went to any model. The run rebuilt 926 sentences in 40 sections of 40 documents, MV-20's unanswered shares (1 sentence for L, none for D and M), and the row's paragraphs: 322 with a frame sentence, 112 of them with one, 604 neighbour pairs inside a paragraph and 282 breaks.

## Grouping

G is the share of shuffled breaks whose two neighbours carry the same move, minus that share of the 282 real breaks; the shuffled share is the mean over 1,000 shuffles of each section's paragraph sizes. Intervals come from 2,000 resamples of the 40 sections. *Shown*: G at least 0.05 and the lower end above 0. *Ruled out*: not shown, and the upper end under 0.10.

| Reader | G | 95% interval | Same, real breaks | Same, shuffled breaks | Shown | Ruled out |
| --- | ---: | --- | ---: | ---: | --- | --- |
| L | 0.033 | [-0.002, 0.067] | 0.369 | 0.402 | no | yes |
| D | 0.076 | [0.044, 0.108] | 0.340 | 0.417 | yes | no |
| M | 0.068 | [0.024, 0.113] | 0.326 | 0.394 | yes | no |

## Beside, deciding nothing

M's G passes the same bars that decide for L and D.

| Figure | Breaks | G | 95% interval | Same, real breaks | Same, shuffled breaks |
| --- | ---: | ---: | --- | ---: | ---: |
| L, without breaks on its own chunk edges | 230 | 0.023 | [-0.018, 0.065] | 0.391 | 0.415 |
| D, without breaks on its own chunk edges | 258 | 0.077 | [0.043, 0.111] | 0.349 | 0.426 |
| M, without breaks on its own chunk edges | 230 | 0.059 | [0.011, 0.106] | 0.330 | 0.390 |
| Sentences where L and D agree | 282 | 0.036 | [-0.002, 0.074] | 0.234 | 0.270 |
| L, first and last paragraph kept in place | 282 | 0.006 | [-0.026, 0.035] | 0.369 | 0.374 |
| D, first and last paragraph kept in place | 282 | 0.035 | [0.009, 0.060] | 0.340 | 0.376 |
| M, first and last paragraph kept in place | 282 | 0.047 | [0.007, 0.088] | 0.326 | 0.374 |

- The shown and ruled-out bars are not a reading for any row of this table.
- **Chunk edges:** leaving out the breaks on the edges of a reader's own prompts changes little, so the figures do not come from those edges alone.
- **First and last paragraph kept:** G is smaller for all three readers. Part of that is by construction: each section's first and last break then stand at the same place on both sides, so 80 of the 282 breaks add exactly 0. If every break carried the same effect, D's 0.076 would fall to about 0.055; it falls to 0.035. So part of the figure may come from how sections open and end. This is a description after the fact, not a test.

**Different moves per paragraph,** by its number of frame sentences: the mean over the paragraphs of that size, beside the mean over the shuffles. No intervals; the sizes from 9 up rest on one or two paragraphs.

| Frame sentences | Paragraphs | L real | L shuffled | D real | D shuffled | M real | M shuffled |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 112 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 61 | 1.64 | 1.65 | 1.61 | 1.61 | 1.70 | 1.68 |
| 3 | 49 | 2.16 | 2.13 | 2.10 | 2.12 | 2.10 | 2.13 |
| 4 | 34 | 2.59 | 2.65 | 2.32 | 2.61 | 2.44 | 2.60 |
| 5 | 30 | 3.00 | 3.22 | 3.00 | 3.14 | 2.87 | 3.02 |
| 6 | 16 | 3.12 | 3.24 | 3.00 | 3.15 | 2.88 | 3.11 |
| 7 | 9 | 3.44 | 3.79 | 3.78 | 4.10 | 3.44 | 3.68 |
| 8 | 7 | 3.57 | 3.63 | 3.29 | 3.48 | 3.43 | 3.47 |
| 9 | 2 | 4.50 | 4.55 | 4.50 | 4.40 | 4.50 | 4.37 |
| 11 | 1 | 5.00 | 4.98 | 6.00 | 5.22 | 6.00 | 4.79 |
| 15 | 1 | 5.00 | 6.25 | 4.00 | 5.58 | 4.00 | 5.69 |

## Limits

- LLM labels, with no expert or operator judgment.
- The readers saw the paragraph breaks.
- Frame sentences only, so neighbours can have unlabelled text between them.
- Converted text, whose paragraph breaks can be wrong.
- Short paragraphs may sit at particular places of a section, which a shuffle does not keep. Where moves change more often there, this could look like grouping or hide it. On the sizes alone, checked by the row's reviewer without labels, there is no sign of it: the breaks' mean distance from the middle of the section is 0.224 against 0.222 in shuffles (sd 0.006), and the mean correlation of a paragraph's place with its size 0.059 against -0.001 (sd 0.073).
- One section per document, with kinds of document pooled.

## Choices the row left open

All were fixed in the docstring of `experiments/move_paragraphs.py` before the run, and all but the first concern figures that decide nothing.

- Both shares are taken over the number of real breaks, so G is their difference. A break beside an unanswered sentence stays in the count.
- Every figure beside has the row's interval, from a fresh generator of the same seed.
- A break is on a chunk edge when the sentence after it opens one of the reader's own prompt chunks. Without those breaks, a section's share of same neighbours over all breaks its shuffles have left is multiplied by the number of real breaks it has left.
- Where L and D agree, their common label is read as one more reader on the main shuffles.
- With the first and last paragraph kept, the sizes between them are permuted with a fresh generator of the same seed.
- Moves per paragraph count the different labels among answered sentences and have no interval.

## The run

One run at clean commit `373087e61fb49b65a0ccbe7ced65a2465ef159d0`, 2026-12-12, lease `8f4e1e742a` (`cpu:4`), exit 0, 11.7 s, peak memory 63,460 KiB. Thread cap 4 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS`), numpy 2.5.5. There was no crash and no second run. The output is private, under `output/moves/sq04-r313/`.

```
results.json=af4ba16b1e655acef665ab114ca6be515a7feab5cf1e52ec5e6dbbfb828f833d
experiments/move_paragraphs.py=44fe035222c11130c26f2312db45bbe0669c050f1c4adbc0b33a9fe16345ccbb
```
