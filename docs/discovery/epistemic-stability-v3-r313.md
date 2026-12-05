# Stability on sentence list version 3 (EP-37, R313/A61)

LLM-built figures. No expert judgment. Under D-030 items 4 and 5, these figures are reported only. They have no floor and decide nothing.

## What was run

- **Run:** one frozen run, `experiments/epistemic_stability_v3.py` (`freeze`, `run`). The private output is under
  `output/epistemic-dims/stability-v3-r313/`. Freeze `eb60294e` was written at 2026-12-05T21:01:07Z and `run.json` at
  21:01:55Z; the code refuses to run without the freeze. That no version-3 figure was looked at earlier rests on this
  order of files only. `run.json` is sha256 `182e1d46`. The run took 44 s and peaked at 286 MB.
- **Inputs:** the same as ep30, checked by the same code (`epistemic_run_v3.state` and `faults`): frame version 3
  (`cf603797`), the version-3 units, and their bge-m3 sentence vectors. The ep17 pair vectors are reused. No new pairs
  and no new directions were made.
- **Method:** unchanged from ep21. `epistemic_dims.direction_table` builds the directions: all pairs, 20 split
  halves (`epistemic_directions.SEEDS`), one direction per writer, and one per writer and generation. Each direction is projected on the sentence
  vectors through the EP-24 projection step. `epistemic_dims.stability_report` then gives the Spearman correlation of
  the same sentences' scores under two directions built from pairs that share no pair.
- **Check that the method is the same:** before the freeze, the same code was run on the version-2 vectors. It
  reproduced every lowest figure of ep21 (`epistemic-dims-pilot-ep21.md`) to within 0.00005. That run was not stored;
  audit 1 repeated it with its own code and found a largest difference of 0.000048.

## Basis

- **Population:** all 40,766 kept sentences of sentence list version 3: 40,791 sentences minus exact duplicates, from 65
  documents. Every sentence counts, not a reference group. The version-2 columns rest on the 40,830 kept
  sentences of sentence list version 2 (audit 1's count).
- **The two lists are almost the same data** (audit 1's count): 40,639 of the 40,766 kept version-3 sentences
  (99.7 %) are also kept version-2 sentences, with the same vectors; 127 are only in version 3 and 191 only in
  version 2. The directions are the same in both columns (the ep17 pair vectors).
- **Metric:** Spearman rank correlation. Each row gives the lowest value over the compared direction pairs, and the
  median in brackets. Comparisons behind a row: headline between writers 1 pair of directions (so no median), all
  writers between writers 6, between batches 6 (headline) or 28 (all writers), split halves 20.
- **Directions:** built from pairs written by LLMs. Nobody judged them.
- **Two pair sets, as in ep21:**
  - **Headline writers:** `claude` and `claude_b`, one model family. Pairs of 15 to 30 words: 284 for general and 277
    for attribution.
  - **All writers:** `claude`, `claude_b`, `deepseek` and `minimax`. Pairs of 15 to 30 words: 465 for general and 533
    for attribution.

## Figures

| Set | Figure | General v3 | General v2 (ep21) | Attribution v3 | Attribution v2 (ep21) |
|---|---|---|---|---|---|
| Headline | between writers | 0.956 | 0.956 | 0.945 | 0.945 |
| Headline | between batches | 0.876 (0.886) | 0.877 | 0.812 (0.876) | 0.812 |
| Headline | split halves | 0.969 (0.979) | 0.969 | 0.954 (0.970) | 0.954 |
| All writers | between writers | 0.856 (0.916) | 0.857 | 0.611 (0.718) | 0.612 |
| All writers | between batches | 0.758 (0.844) | 0.759 | 0.533 (0.706) | 0.533 |
| All writers | split halves | 0.981 (0.987) | 0.981 | 0.971 (0.978) | 0.971 |

"Between batches" compares any two single generations, from the same writer or from different writers. Two
kinds are computed and not tabled (between seeds; single generations of two writers); they are in the private
`run.json`. Two cells were corrected after audit 1 (0.877 to 0.876, 0.759 to 0.758): the first table rounded figures
already rounded to four places; unrounded they are 0.87649 and 0.75850 (audit 1's recomputation).

## Reading

- On version 3, every lowest figure moves by at most 0.0006 from its version-2 value. This was certain before the
  run: the two lists share 99.7 % of their sentences and the directions are the same. The version-3 figures are the
  ep21 figures re-read on a list that differs in 0.3 % of its sentences. They give the version-3 basis D-030 item 5
  asked for and say nothing about another sentence list or another corpus.
- The figures in the G-01 proposal table (`g01-threshold-proposal-r313.md`) keep their values to within 0.001, now with a version-3
  basis. No threshold and no gate reading changes (D-030 item 4: no floor).
- The weak point is the same as before: the attribution detector across model families. Its lowest between-writer
  figure is 0.611 and its lowest between-batch figure is 0.533. Under D-030 this is reported, not judged. In plain
  words: a detector built from another model family's pairs would rank sentences noticeably differently, most for
  attribution. The headline figures (0.945 and 0.812 for attribution) compare two writers of one model family, and the
  gate run uses the headline directions. Among the six attribution writer pairs, the one inside that family is 0.945
  and the five others lie between 0.611 and 0.764 (audit 1's reading of `run.json`). The lowest general between-batch
  figure (0.758) is between two batches of one writer with 20 and 17 pairs, where other batches have 61 to 72, so it
  reflects batch size as much as disagreement.

## Residuals

- Only the lowest figures are compared with ep21. The per-pair figures are in the private `run.json`.
- There is no interval. As in ep21, these are point figures.
- The pre-freeze version-2 reproduction left no file.
- Whether the high headline agreement comes from wording habits shared by the two writers of one family is not
  tested by this run.

## Audit

- **Audit 1 (Fable, 2026-12-05, head c4b44b4; LLM-built, not expert): not yet, 1 material, 6 minor.** Every figure
  was recomputed with separate code and is true, apart from the two last digits corrected above. Material: the reading
  said stability does not depend on the sentence list, which the run cannot show (the overlap above). With document
  and sentence length removed the figures move little (attribution, all writers: 0.533 to 0.571 between batches, 0.611
  to 0.628 between writers), and a general direction against an attribution direction of another writer or batch
  correlates 0.13 at the median, so topic, length or a shared generic component do not explain the agreement. Repaired
  by the planner, document only.
