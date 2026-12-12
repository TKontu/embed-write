# Sentence moves: strong-model review and the planner's evaluation (D-078)

Every figure here is LLM-on-LLM and **post hoc on labels already seen**: it may choose a design, it cannot pass one. No expert and no operator judged anything.

## What was reviewed

The operator asked for a strong-model review of the sentence-moves work and an evaluation with recommendations (D-078). One independent reviewer (Fable, read-only, no model request) read MV-09 to MV-19 and recomputed from the stored labels. The planner recomputed the central table with a separate script, straight from the stored outcomes, and read the display code.

## Finding: the display probably loses the target sentence

A reader sees the whole section with the sentences of its chunk numbered inline. Each chunk is numbered from 1 again, in the middle of the section (`experiments/moves_zones.py`, `render_section`). MiniMax (M) and the local reader (L) get 5 sentences a call, DeepSeek (D) gets 10. Agreement drops where a reader's second chunk starts.

MV-16's main draw, 40 sections of 25 documents; L is MV-19's read. Kappa (sentences both answered), recomputed by the planner:

| Position in section | M, D | L, D | L, M | Past their first chunk |
| --- | ---: | ---: | ---: | --- |
| 0 to 4 | 0.589 (180) | 0.631 (180) | 0.524 (200) | nobody |
| 5 to 9 | 0.101 (175) | 0.454 (175) | 0.183 (185) | M, L |
| 10 to 14 | 0.248 (140) | 0.222 (140) | 0.222 (140) | all |
| 15 to 19 | 0.078 (84) | 0.113 (80) | 0.374 (85) | all |
| 20 and later | 0.353 (75) | 0.242 (80) | 0.379 (89) | all |
| all | 0.292 (654) | 0.385 (655) | 0.342 (699) | |

Other evidence, from the review:

- **Openings are not easier.** MV-09 showed each target as its own block. There, agreement is flat over position in the section: 0.667, 0.714, 0.667 and 0.584 from the opening to position 20 and beyond.
- **The cliff moves with the chunk.** In MV-10's main draw (thinking on, 234 of 773 sentences answered by both) the drop shows at DeepSeek's boundary only; in MV-16's development draw and zones it shows at MiniMax's.
- **The harness maps labels correctly.** Every marker sits before its own sentence, and no shift of the labels by one to three sentences raises agreement.
- **MiniMax's second-chunk labels fit the section's first five sentences better than the numbered ones** (0.234 against 0.101, measured with DeepSeek's labels). This holds in that one comparison only, not against the local reader's labels or in the development draw.

**Measured:** the cliff and where it falls. **Inferred:** that readers take the number for the wrong sentence. Replies hold only a number and a move, so nothing shows which sentence a reader had in mind. Whether thinking off makes it worse is not separated from the display.

## What it changes

- MV-16's "moves do not hold on whole sections", and MV-18's and MV-19's readings, stand as what their frozen rules gave. They are **not evidence that sentence moves fail in context**, because only the first 200 of 733 sentences lay in every reader's first chunk.
- D-046 item 4's two candidate causes (whole-section context, thinking off) were both present at positions 0 to 4, where agreement is 0.52 to 0.63.
- MV-16's zone kappa (0.515) is probably depressed the same way: 0.636 on the first six paragraphs, 0.102 on paragraphs 6 to 11. ZP-01 is nearly clean (36 of 2,441 paragraphs lie past a first chunk).
- **Not checked:** ZP-13 part Z, ZP-14 and the placement band read use a chunked display too.

## What would not help

- Merging confusable moves gains 0.02 to 0.04 for the best single merge.
- Runs of sentences or whole paragraphs as the unit agree no better than sentences do.
- MiniMax agrees with itself at 0.745 (MV-09) and 0.654 (MV-16, positions 0 to 4: 50 sentences, 10 documents, [0.555, 0.756]). A bar of 0.55 is in reach; 0.70 is not.

## Evaluation

A working sentence-moves layer has to show four things:

1. The label lands on the intended sentence. Never checked until now, and still inferred, not measured.
2. Two independent readers reproduce it in context, at every position. This is all MV-16, MV-18 and MV-19 tested for moves, through a display that failed point 1.
3. It says more than the heading, the document or the epistemic scores do. MV-16's comparison must be redone on clean labels; it needs no call.
4. It means something to a person. No human label of a move exists on our own corpus. Agreement between models makes moves steady, not valid.

## Recommendation

1. **MV-20:** change only the display, on fresh sections, with the old display as a control arm.
2. **MV-21:** one revision of the inventory's decision procedure, only if MV-20 reads "cannot tell".
3. **MV-22:** a short look by the operator at labelled sections, only after a "holds".

The rules, bars and the stop rule for the pivot to paragraph zones are in `docs/todo-09-corpus.md` (MV-20 to MV-22). The review's scripts are kept privately in `output/moves/review-d078/`.
