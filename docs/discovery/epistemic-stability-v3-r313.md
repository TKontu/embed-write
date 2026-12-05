# Stability on sentence list version 3 (EP-37, R313/A61)

LLM-built figures. No expert judgment. Under D-030 items 4 and 5, these figures are reported only. They have no floor and decide nothing.

## What was run

- **Run:** one frozen run, `experiments/epistemic_stability_v3.py` (`freeze`, `run`). The private output is under
  `output/epistemic-dims/stability-v3-r313/`. Freeze `eb60294e` was written at 2026-12-05T21:01:07Z, before any
  version-3 figure was computed. `run.json` is sha256 `182e1d46`. The run took 44 s and peaked at 286 MB.
- **Inputs:** the same as ep30, checked by the same code (`epistemic_run_v3.state` and `faults`): frame version 3
  (`cf603797`), the version-3 units, and their bge-m3 sentence vectors. The ep17 pair vectors are reused. No new pairs
  and no new directions were made.
- **Method:** unchanged from ep21. `epistemic_dims.direction_table` builds the directions: all pairs, five split
  halves, one direction per writer, and one per writer and generation. Each direction is projected on the sentence
  vectors through the EP-24 projection step. `epistemic_dims.stability_report` then gives the Spearman correlation of
  the same sentences' scores under two directions built from pairs that share no pair.
- **Check that the method is the same:** before the freeze, the same code was run on the version-2 vectors. It
  reproduced every lowest figure of ep21 to within 0.00005.

## Basis

- **Population:** all 40,766 kept sentences of sentence list version 3: 40,791 sentences minus exact duplicates, from 65
  documents. Every sentence counts, not a reference group.
- **Metric:** Spearman rank correlation. Each row gives the lowest value over the compared direction pairs, and the
  median in brackets.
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
| Headline | between batches | 0.877 (0.886) | 0.877 | 0.812 (0.876) | 0.812 |
| Headline | split halves | 0.969 (0.979) | 0.969 | 0.954 (0.970) | 0.954 |
| All writers | between writers | 0.856 (0.916) | 0.857 | 0.611 (0.718) | 0.612 |
| All writers | between batches | 0.759 (0.844) | 0.759 | 0.533 (0.706) | 0.533 |
| All writers | split halves | 0.981 (0.987) | 0.981 | 0.971 (0.978) | 0.971 |

"Between batches" compares any two single generations, from the same writer or from different writers.

## Reading

- On version 3, every lowest figure moves by at most 0.0006 from its version-2 value. Stability does not depend on
  which sentence list is used.
- The figures in the G-01 proposal table (`g01-threshold-proposal-r313.md`) stand as they are, now with a version-3
  basis.
- The weak point is the same as before: the attribution detector across model families. Its lowest between-writer
  figure is 0.611 and its lowest between-batch figure is 0.533. Under D-030 this is reported, not judged.

## Residuals

- Only the lowest figures are compared with ep21. The per-pair figures are in the private `run.json`.
- There is no interval. As in ep21, these are point figures.
