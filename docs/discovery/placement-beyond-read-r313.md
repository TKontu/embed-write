# PL-10: a careful read beyond shared words (R313/A126)

LLM-built stand-in read by the two D-019 trial readers (MiniMax-M3, thinking left on; deepseek-v4-flash), PL-08's
Arm 2 unchanged. No expert judgment. Counts and figures only; the items, prompt and raw replies are private in
`output/moves/pl10-r313/`. Every figure below is from `results.json`.

## Freeze (committed before any provider call)

- Module and tests committed at `3f61c34` before `check` and `freeze`; the module docstring fixes every open choice.
  Module sha256 `84e23abeed08a89fa5bc938e2a1eea57578ba034b7730ae9c90be36e356dd929`.
- `check`: every pinned input matched its sha256 (PL-09's candidate list, units and results; PL-09's own five inputs;
  PL-08's freeze.json). `placement_reread.PROMPT_SHA256` equals PL-08's frozen `prompt_sha256`. For 151 of 151
  candidates, `misfit_vec` names the pinned neighbour. Recomputed misfits and neighbours that differ from `units.jsonl`:
  0 and 0.
- sha256: items.jsonl `8a2345df52ff60cd5966b030decbe4c848cff06353244a32fd4c7de220bb01e1`; development.jsonl
  `6dfe738502be200332f943ff1cb06e44538f58e57babdbf6144a1b6f03173680`; prompt (with parse rule)
  `95558bcf816dc17757b8012acdf75a8b2c4d0f91c6428b00d83c74aee49ea0a8` (PL-08's); freeze.json
  `be6bb5ba3433613a798059a66ad1b2b793c28c9e3dd6b655972893fc80b90bb2`. Main cap 12 × 32 = 384 attempts.

## Counts

- Candidates 151; showable 37; drawn n_c = 32 (19 documents, at most 3 a document).
- Word-silent natives 17,487 (showable 5,490); median centred misfit −0.136. Control pool (showable, word-silent, not
  among PL-03's 938, below the median) 2,667; drawn 32 (20 documents, at most 3 a document).
- Own paragraph shown first: 16 of 32 in each group. Sentence opens its paragraph: candidates 10, controls 5.

## Run

- Smoke: 16 of 24 attempts, 0 errors; parsed 8 of 8 (MiniMax), 8 of 8 (DeepSeek); passed.
- Main read: 135 of 384 attempts, cap not reached; 128 of 128 item-reader pairs answered, 0 unparsed replies; 7
  errors, all MiniMax (4 cut at the reply budget, 3 invalid content), each followed by a successful retry.
- Unanswered: 0 in every group for both readers. Cannot tell: DeepSeek 1 control; otherwise 0. Resamples dropped: 0
  of 2,000.
- results.json sha256 `254b858e239ab3a9d21438f91a51f2095d9568e6980d8af748dd6025fc87529f`.

## Reading

Label: LLM-built stand-in read of PL-09's word-silent native candidates, one draw; no expert judgment; the
operator's marks outrank it. Intervals: 95 % percentile, 2,000 resamples of the 65 documents (`default_rng(20261209)`).

| Reader | Candidates' rival rate | Controls' rival rate | Difference [95 % CI] |
| --- | --- | --- | --- |
| MiniMax | 4/32 = 0.125 | 0/32 = 0.000 | 0.125 [0.000, 0.292] |
| DeepSeek | 9/32 = 0.281 | 0/32 = 0.000 | 0.281 [0.129, 0.455] |

**Not shown beyond shared words at this size.** n_c = 32 is 30 or more; no group above 15 % unanswered; 0
resamples dropped. MiniMax's lower end is exactly 0.000, which is not above 0, so neither the strong nor the weak
reading holds. DeepSeek's lower end is above 0 and its candidate rate (0.281) is at least 0.25, but the rule asks
this of each reader.

## Beside, deciding nothing

- Share of A, MiniMax / DeepSeek: candidates 0.500 / 0.344; controls 0.500 / 0.469.
- Rival rate with the own paragraph first / second: candidates MiniMax 0.125 / 0.125, DeepSeek 0.438 / 0.125;
  controls 0.000 / 0.000 for both readers.
- Kappa between the readers (both answered): candidates 0.688 [0.473, 0.904] (32); controls 0.939 [0.824, 1.000] (32).
- Strict (wm < 0): candidates 14, controls 25; MiniMax 1/14 = 0.071 vs 0/25, DeepSeek 2/14 = 0.143 vs 0/25; no
  interval (under 30).
- Both-silent (TF-IDF misfit ≤ 0): candidates 7, controls 29; MiniMax 1/7 = 0.143 vs 0/29, DeepSeek 2/7 = 0.286 vs
  0/29; no interval (under 30).
- Body (eligible host) and long (rule-2): all 32 candidates and 32 controls in each, so the figures are the main ones
  (MiniMax 0.125 [0.000, 0.292]; DeepSeek 0.281 [0.129, 0.455]).
- Mean centred misfit: candidates 0.321, controls −0.259. Mean |S|: candidates 14.09, controls 13.84.

## Limits (the row's words)

LLM readers, not people, not shown to judge placement (no figure on plants); a reader agreeing with the vector is not
the sentence being misplaced; the marker gives the own paragraph a visible gap, which may favour it; controls are the
lower half of word-silent natives, so the contrast is candidates against clearly unflagged sentences; candidates and
controls may differ in length and kind (|S| reported, not matched); word-silent is the unweighted rule's silence only;
the reader may still follow words the rule does not count (function words of under 3 letters, TF-IDF weights);
showable items only; at most 151 candidates, one draw; "not shown" means not shown at this size, not shown absent.

A strong-model audit has to recompute the reading from the private replies before it is reported (D-023). It has not
been run yet.
