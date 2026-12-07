# PL-11: the careful read in the next band (R313/A127)

This is an LLM-built stand-in read by the two D-019 trial readers (MiniMax-M3 and deepseek-v4-flash), using PL-08's
Arm 2 unchanged, as PL-10 used it. It is not an expert's judgment. This record holds counts and figures only. The
items, the prompt and the raw replies are private, in `output/moves/pl11-r313/`. Every figure below comes from
`results.json`.

## Freeze (committed before any provider call)

- The module and tests were committed at `f789209` before `check` and `freeze`. The module docstring fixes every
  choice the row leaves open. Module sha256: `7574c00b3980521f28a90b74806d228fb1a605ac2e276b5938ba2ca38b810dfa`.
- `check`: every pinned input matched its sha256, including PL-10's items, development, results and labels.
  `placement_reread.PROMPT_SHA256` equals PL-08's frozen `prompt_sha256`. The neighbour check gave 151 of 151 equal.
  0 recomputed misfits and 0 recomputed neighbours differ from `units.jsonl`.
- sha256 values: items.jsonl `986659256cae098ba5afdad86170a3d8e629e1889c7c935ac86f4d7d1fa62220`; development.jsonl
  `c99c1df520060e8f8d3021e7c535eb8cff7c6338f13f00fd28c746b1765c7262`; prompt `95558bcf…9ea0a8` (PL-08's); freeze.json
  `811ee07942398ce0fe0409897cc0b29984f37e0546fa30a61a70f89c635176ac`. Main cap: 12 × 78 = 936 attempts.

## Counts

- Word-silent natives: 17,487 (5,490 showable). T95 = 0.1295. Median centred misfit: −0.136.
- Band candidates: 724 in 58 documents (the row's stop passed). 234 are showable. 0 of PL-10's 72 sentences were in
  the band pool. The control pool held 2,667, and 2,632 remained after PL-10's sentences were removed.
- Drawn: n_c = 78 candidates (37 documents) and 78 controls (41 documents), at most 3 per document. The own paragraph
  was shown first for 39 items in each group. The sentence opens its paragraph for 24 candidates and 16 controls.

## Run

- Smoke: 18 of 24 attempts, 3 errors. Parsed: MiniMax 7 of 8, DeepSeek 8 of 8. The smoke passed.
- Main read: 330 of 936 attempts; the cap was not reached. 307 of 312 item-reader pairs were answered, with 0
  unparsed replies. All 23 errors were MiniMax replies cut at the reply budget: 19 on candidates and 4 on controls.
- Unanswered: MiniMax left 4 of 78 candidates (5.1 %) and 1 of 78 controls unanswered; DeepSeek left 0. Cannot
  tell: 0 for both readers. Resamples dropped: 0 of 2,000.
- results.json sha256: `c0cbb6340ff7f9a59ed6b34509195a8da336aa833574e1f8b9037bd408ad7da3`.

## Reading

Label: LLM-built stand-in read of word-silent natives in the band under PL-03's threshold, one draw; no expert
judgment; the operator's marks outrank it. Intervals are 95 % percentile intervals from 2,000 resamples of the 65
documents (`default_rng(20261209)`).

| Reader | Candidates' rival rate | Controls' rival rate | Difference [95 % CI] |
| --- | --- | --- | --- |
| MiniMax | 10/78 = 0.128 | 0/78 = 0.000 | 0.128 [0.056, 0.214] |
| DeepSeek | 19/78 = 0.244 | 3/78 = 0.038 | 0.205 [0.091, 0.321] |

**Careful readers name it in the next band, weakly.** The rule's checks, in order:

- n_c = 78, which is 30 or more.
- No group is above 15 % unanswered.
- 0 resamples were dropped.
- Both lower ends are above 0.
- Both candidate rates are under 0.25 (MiniMax 0.128, DeepSeek 0.244), so the strong reading does not hold.

## Beside, deciding nothing

- Share of A, MiniMax / DeepSeek: candidates 0.541 / 0.462; controls 0.494 / 0.487.
- Rival rate with the own paragraph shown first / second (39 items each):
  - Candidates: MiniMax 0.103 / 0.154; DeepSeek 0.282 / 0.205.
  - Controls: MiniMax 0.000 / 0.000; DeepSeek 0.051 / 0.026.
- Attempts (budget-cut attempts):
  - Candidates: MiniMax 93 (19); DeepSeek 78 (0).
  - Controls: MiniMax 81 (4); DeepSeek 78 (0).
- Kappa between the readers on own/other (items both readers answered):
  - Candidates: 0.371 [0.080, 0.629] (74 items).
  - Controls: 0.000 (77 items). MiniMax answered "own" on every control it answered, so this figure is degenerate;
    75 of its 2,000 resamples were dropped.
- Hits by document:
  - Candidates: MiniMax 10 hits in 9 documents, largest share in one document 0.20; DeepSeek 19 hits in 15
    documents, largest share 0.105.
  - Controls: MiniMax 0 hits; DeepSeek 3 hits in 3 documents.
- Rival rate by the distance between the source paragraph numbers (distance 1 / more than 1):
  - Candidates (53 / 25): MiniMax 0.151 / 0.080; DeepSeek 0.283 / 0.160.
  - Controls (54 / 24): MiniMax 0.000 / 0.000; DeepSeek 0.037 / 0.042.
- Rival rate by whether the sentence opens its paragraph (opens / does not):
  - Candidates (24 / 54): MiniMax 0.125 / 0.130; DeepSeek 0.250 / 0.241.
  - Controls (16 / 62): MiniMax 0.000 / 0.000; DeepSeek 0.063 / 0.032.
- Halves of the band, split at the drawn candidates' median misfit of 0.172 (39 candidates in each half, each half
  set against all 78 controls):
  - Upper half: MiniMax 0.128, DeepSeek 0.256.
  - Lower half: MiniMax 0.128, DeepSeek 0.231.
- Mean centred misfit: candidates 0.175, controls −0.256. Mean |S|: candidates 14.33, controls 15.40.
- **Pooled with PL-10.** PL-10's 32 + 32 items with their stored labels, together with this run's items, keyed by
  sentence id; 110 candidates and 110 controls. This pools two bands read under two draws and decides nothing.
  - MiniMax: 14/110 = 0.127 against 0/110; difference 0.127 [0.059, 0.211].
  - DeepSeek: 28/110 = 0.255 against 3/110 = 0.027; difference 0.227 [0.131, 0.323].

## Limits (the row's words)

LLM readers, not people, not shown to judge placement (no figure on plants); a reader agreeing with the vector is not
the sentence being misplaced; the marker gives the own paragraph a visible gap, which may favour it; controls are the
lower half of word-silent natives, so the contrast is candidates against clearly unflagged sentences; candidates and
controls may differ in length and kind (|S| reported, not matched); word-silent is the unweighted rule's silence only;
the reader may still follow words the rule does not count (function words of under 3 letters, TF-IDF weights);
showable items only; at most 724 band candidates, one draw; "not shown" means not shown at this size, not shown
absent; the band is below PL-03's candidate threshold, so these are not sentences any list would show; a pass here is
not a pass of PL-10; the other paragraph is always the next population paragraph and often the adjacent source
paragraph, so a reader may be seeing a paragraph boundary that could sit elsewhere (rates by distance reported, not
matched); one draw.

## D-023 audit (supervised round 22, 2026-12-07)

Strong model, LLM-built, one auditor, no expert judgment; PR #1014 comment 7492376768. **Pass with limits: 0
material, 4 minor, 0 mismatches.** The auditor's own parser, bootstrap, label and pooled figure gave every figure
above; 307 of 307 replies parsed the same; the draw was reproduced; 0 of 1,000 other seeds bring a lower end to 0;
the label is "weakly" however the unanswered items are counted.

Limits that travel with the reading, beside the row's:

1. Both readers pick the vector's paragraph more for band sentences than for bottom-half sentences; this does not turn PL-10's "not shown" into a pass and shows no sentence misplaced.
2. No dose-response: band halves 5/39 and 5/39 (MiniMax), 10/39 and 9/39 (DeepSeek), PL-10's top band 0.125 and 0.281: a step between flagged and clearly unflagged, not a graded signal, and the middle was not read.
3. Paragraph edges: 45 of 78 candidates open or close their paragraph against 30 of 78 controls and hits lean there; on interior sentences only (post hoc) MiniMax 3/33 against 0/48 with lower end 0.000, DeepSeek 5/33 against 1/48 with lower end 0.005.
4. 8 of 10 and 15 of 19 hits have the other paragraph at distance 1; beyond it the lower ends are 0.000 and −0.05 (25 against 24 items).
5. TF-IDF misfit is positive for 47 of 78 candidates against 7 of 78 controls, and DeepSeek hits 14/47 against 5/31.
6. 10 MiniMax candidates hit a budget cut, 6 answered on retry (3 of its 10 hits) and 4 stayed unanswered, counted as non-hits; a retry changing the outcome means temperature 0 is not deterministic.
7. The readers share 7 hits of 22 (kappa 0.37).
8. Hits are not concentrated (9 and 15 documents; without the top 3 the lower ends are 0.027 and 0.041).
9. The pooled DeepSeek candidate rate is 28/110 = 0.255, and pooling decides nothing.

Not checked: that the prompts sent equal the rebuilt ones (hash only); the provider-side model version and
temperature; the inputs beyond their hashes; the showable rule; whether any sentence is misplaced.
