# SQ-02: zone order within one kind of document (R313/A109)

**Readings per kind**, each on WEAK LLM-built zones (Kz 0.515), one draw, 3 of 7 kinds read:

- **Engineering: no zone order shown within engineering.** The 98.33 % interval of gain (a) includes 0 for
  DeepSeek, and power is at least 0.5 for both readers (0.665 and 0.710). This is a weak statement at that floor.
- **Social science: cannot tell at this size within social-science.** Three intervals include 0, and power is
  under 0.5 (MiniMax 0.050, DeepSeek 0.235).
- **Computing: cannot tell at this size within computing.** Both of MiniMax's intervals include 0, and power is
  under 0.5 (MiniMax 0.130, DeepSeek 0.235).

No interval lies wholly under 0, so no kind reads "ambiguous". A limit applies to every reading: percentile
intervals over 5 to 8 documents are narrower than their nominal level, so a "regular" reading is easier to reach
than 98.33 % says. No kind reached "regular".

Row SQ-02 in `docs/todo-09-corpus.md` (D-048, pending). The criteria were frozen in that row before the run. No
provider call and no network were used. The zone labels are LLM-built (MV-16, first reading). Every figure is
machine-computed by `experiments/zone_sequences_kinds.py`, which reuses the functions of
`experiments/zone_sequences.py`. No expert judged anything. The run was made once, at commit 79fcf2b, with input
`sequences.jsonl` sha256 `989ec77b…6b4834`. Private results are in `output/moves/sq02-r313/results.json` (sha256
`2a0c7f4e673f6bb39ff8bdce2b29f92fe911c79f28b92120b8dc39da4fd2feed`).

## Counts per kind

A kind is the hand-off's `area`. The run re-derived these counts and would have stopped on a difference.

| Kind | sections | documents | zoned paragraphs per reader |
| --- | --- | --- | --- |
| engineering | 16 | 8 | 136 |
| social science | 11 | 7 | 59 |
| computing | 7 | 5 | 41 |
| the other four areas (counted, not read) | 6 | 5 | — |

## Gains per kind and reader

Population: the kind's zoned paragraphs. Each paragraph is held out by leaving its document out and fitting on
the other documents of the same kind. Metric: summed log2-probability per paragraph. Gain (a) is the transition
model minus the unigram model. Gain (b) is the transition model on the true order minus its mean over 200 random
permutations of the same section. The intervals come from 2,000 resamples of the kind's documents (seed
20261207). The deciding interval is 98.33 % (percentiles 0.835 and 99.165). The 95 % interval is shown beside it
and decides nothing. A bold interval includes 0.

| Kind | Reader | gain (a), 98.33 % | gain (a), 95 % | gain (b), 98.33 % | gain (b), 95 % |
| --- | --- | --- | --- | --- | --- |
| engineering | MiniMax | +0.551 [0.066, 1.313] | [0.086, 1.180] | +0.318 [0.153, 0.477] | [0.176, 0.449] |
| engineering | DeepSeek | +0.222 **[−0.014, 0.455]** | [0.020, 0.421] | +0.417 [0.182, 0.683] | [0.216, 0.638] |
| social science | MiniMax | −0.028 **[−0.292, 0.319]** | [−0.242, 0.229] | +0.112 **[−0.013, 0.205]** | [0.012, 0.192] |
| social science | DeepSeek | +0.106 **[−0.226, 0.303]** | [−0.149, 0.273] | +0.231 [0.062, 0.378] | [0.089, 0.354] |
| computing | MiniMax | −0.186 **[−0.917, 0.431]** | [−0.751, 0.281] | +0.014 **[−0.134, 0.287]** | [−0.125, 0.232] |
| computing | DeepSeek | +0.225 [0.101, 0.437] | [0.108, 0.397] | +0.287 [0.142, 0.419] | [0.176, 0.395] |

## Power per kind and reader

The run computed and stored power before it formed any reading. For each kind and reader there were 200 simulated
data sets. Each kept the kind's own documents and section lengths and drew its zones from the first-order model
fitted (add-0.5) on all of that kind's true sequences for that reader. Each simulated set went through the whole
procedure at the 98.33 % level, with 500 resamples and 100 permutations. Power is the share of sets with no kill.

| Kind | MiniMax | DeepSeek |
| --- | --- | --- |
| engineering | 0.665 | 0.710 |
| social science | 0.050 | 0.235 |
| computing | 0.130 | 0.235 |

This is the power to find the order that the kind's own smoothed model carries, and it is indicative only.
Fitting on the same few sections overstates it, and the smoothing understates it. Engineering's "no zone order
shown" rests on figures just above the 0.5 floor, and those figures are likely overstated.

## Beside the readings (these decide nothing)

This compares the kind's own transition model with SQ-01's model, which is fitted on the other 24 documents of
every kind. Both are scored on the same held-out paragraphs. The figure is log2 per paragraph, own kind minus all
kinds, with no interval and no kill.

| Kind | MiniMax | DeepSeek |
| --- | --- | --- |
| engineering | −0.053 | −0.051 |
| social science | −0.193 | +0.026 |
| computing | −0.191 | +0.473 |

## Limits

- The zones are WEAK (Kz 0.515) and LLM-built. They come from one draw, and each reader is read separately.
- Only 3 of 7 kinds are read, and each has few documents (5 to 8). Percentile intervals over so few documents are
  narrower than nominal.
- Adjacency runs across non-frame paragraphs, which are not in the sequence.
- Each section's first paragraph is scored from the start state.
- Power is indicative only (see above).

## Deviations

- Power-simulation seeds are derived by sha256 from the base seed, the kind, the reader, the data set's index and
  the purpose (drawing zones, or the procedure's permutations and resamples). The packet asks for a seed "derived
  from it and the data set's index"; adding kind and reader keeps every figure independent of processing order.
- In the synthetic "too small to show" test the planted order is weak (5 single-section documents). With 3
  documents the percentile interval sometimes excluded 0 by chance, which is the stated limit at work.
- No rerun was needed.

## Time taken

The run took about 14 s. The whole assignment took about 40 minutes.
