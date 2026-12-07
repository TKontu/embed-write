# PL-12: the careful read inside paragraphs (R313/A129)

This is an LLM-built stand-in read by the two D-019 trial readers (MiniMax-M3 and deepseek-v4-flash), using PL-08's
Arm 2 unchanged, as PL-10 and PL-11 used it. It is not an expert's judgment. This record holds counts and figures
only. The items, the prompt and the raw replies are private, in `output/moves/pl12-r313/`. Every figure below comes
from `results.json` (or `check.json`, which `results.json` carries under `counts`).

## Freeze (committed before any provider call)

- The module and tests were committed at `e9cfcae` before `check` and `freeze`. The module docstring fixes every
  choice the row leaves open. Module sha256: `a667a8c223182d60296d1a9ef0211be189e3aaad44ae7f55b766e21a9f344da7`.
- `check`: every pinned input matched its sha256, including PL-10's and PL-11's items, development, results and
  labels. The prompt hash equals PL-08's. PL-11's checks re-ran: 151 of 151 neighbours equal; band 724 in 58
  documents, T95 0.12947 (in [0.129, 0.130]); PL-10's 72 sentences. 0 recomputed misfits or neighbours differ.
- Items sha256 `6a5620d65453ce0192e2ac1643b819d074baf3dd0a77fd244278a2e6350f604b`; development
  `7ad21272f0d10f9ab5632809941a24b0dbd021d26b6259eab11c8f1fb01cda28`; freeze.json
  `18f8197bd53dbddd29fd131dbbbe0aeba5b7a877bbaf80f79d073d613b1c4fce`. Main cap: 12 × 32 = 384 attempts.

## Counts

- Word-silent natives: 17,487 (5,490 showable; 3,111 showable and interior). Median centred misfit: −0.136.
- At or above T95: 875 (151 PL-03 word-silent candidates, 724 band). 271 are showable; of these 78 open and 68 close
  their paragraph. Interior pools before removal: 125 candidates, 1,639 controls. No pair is at distance 0.
- Prior sentences removed: 236 (72 PL-10, 164 PL-11; the row's stop passed); 47 of them were in the candidate pool
  and 76 in the control pool. After removal: 78 candidates (61 at distance 1, 17 more) and 1,563 controls (978 at
  distance 1, 585 more).
- Drawn: n_c = 32 candidates (13 documents) and 32 controls (18 documents), at most 3 per document. Per stratum:
  25 at distance 1 and 7 at more, in both groups. All 32 candidates come from the band; 0 from PL-03's list (its
  showable interior candidates were all used by PL-10). Own paragraph first for 16 in each group.

## Run

- Smoke: 17 of 24 attempts, 1 error. Parsed: MiniMax 8 of 8, DeepSeek 8 of 8. The smoke passed.
- Main read: 135 of 384 attempts; the cap was not reached. 128 of 128 item-reader pairs answered, 0 unparsed. 7
  errors, all MiniMax replies cut at the reply budget: 4 on candidates, 3 on controls.
- Unanswered: 0 for both readers in both groups. Cannot tell: 0. Resamples dropped: 0 of 2,000.
- results.json sha256: `4131a08ed2b9af0a68371657fbf82e21b41a546c27e3ca37ad9b82aebca06377`.

## Reading

Label: LLM-built stand-in read of word-silent interior sentences at or above T95 against distance-matched interior
controls, one draw; no expert judgment; the operator's marks outrank it. Intervals are 95 % percentile intervals
from 2,000 resamples of the 65 documents (`default_rng(20261209)`).

| Reader | Candidates | Controls | Difference [95 %] |
| --- | --- | --- | --- |
| MiniMax | 2/32 = 0.062 | 3/32 = 0.094 | −0.031 [−0.188, 0.097] |
| DeepSeek | 2/32 = 0.062 | 1/32 = 0.031 | 0.031 [−0.083, 0.133] |

n_c 32 is at least 30; no group is over 15 % unanswered; 0 resamples dropped; neither lower end is above 0.

**Reading: not shown inside paragraphs at this size.**

## Beside, deciding nothing

- Share of A: MiniMax 0.562 candidates, 0.531 controls; DeepSeek 0.500 and 0.531.
- By own-first (own first / other first): candidates MiniMax 0/16, 2/16; DeepSeek 1/16, 1/16. Controls MiniMax 1/16,
  2/16; DeepSeek 0/16, 1/16.
- By stratum: candidates at distance 1, 1/25 for each reader; more, 1/7 for each. Controls at distance 1, MiniMax 3/25
  and DeepSeek 1/25; more, 0/7 for both.
- By source: band 2/32 for each reader; PL-03 0 items.
- Attempts (budget-cut): candidates MiniMax 36 (4), DeepSeek 32 (0); controls MiniMax 35 (3), DeepSeek 32 (0).
- Kappa on own/other: candidates 0.47 [−0.07, 1.00] (83 resamples dropped); controls 0.48 [0.00, 1.00] (87 dropped).
- Hits: candidates 2 in 2 documents for each reader (largest share 0.5); controls MiniMax 3 in 3 (0.33), DeepSeek 1 in
  1 (1.0).
- TF-IDF misfit positive: 22 of 32 candidates, 4 of 32 controls. Within candidates, positive / not: MiniMax 1/22,
  1/10; DeepSeek 2/22, 0/10. Within controls: MiniMax 1/4, 2/28; DeepSeek 1/4, 0/28.
- Mean centred misfit: 0.172 candidates, −0.265 controls. Mean |S|: 14.06 and 14.94.

## Limits (stated with the reading)

1. LLM readers, not people, not shown to judge placement (no figure on plants)
2. a reader agreeing with the vector is not the sentence being misplaced
3. the marker gives the own paragraph a visible gap, which may favour it
4. controls are the lower half of word-silent natives, so the contrast is candidates against clearly unflagged
   sentences
5. candidates and controls may differ in length and kind (|S| reported, not matched)
6. word-silent is the unweighted rule's silence only
7. the reader may still follow words the rule does not count (function words of under 3 letters, TF-IDF weights)
8. showable items only
9. at most 724 band candidates, one draw
10. "not shown" means not shown at this size, not shown absent
11. the band is below PL-03's candidate threshold, so these are not sentences any list would show
12. a pass here is not a pass of PL-10
13. the other paragraph is always the next population paragraph and often the adjacent source paragraph, so a reader
    may be seeing a paragraph boundary that could sit elsewhere (rates by distance reported, not matched)
14. one draw
15. interior sentences only, so a sentence at the edge that is misplaced is not read
16. distance matched, not edge position within the interior or length
17. candidates mix PL-03's and the band's
18. weighted words (TF-IDF) not matched
19. one draw

A D-023 strong-model audit that recomputes the reading from the stored replies is owed before the reading is
reported.
