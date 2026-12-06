# MV-09: cross-genre move inventory, discovery and kill test (R313)

Row MV-09 (docs/todo-09-corpus.md), lanes R313/A87, R313/A89 and R313/A91. Script
`experiments/moves_inventory.py` (caller: its own command line; unwired by design, row MV-10).
Everything here is LLM-built: two D-019 trial models (MiniMax-M3, deepseek-v4-flash) and the
executor lane. There is no expert judgment, and this is not gate evidence. Agreement between two
model readers is not recovery. MV-10 tests recovery.

## What was run and when

- Freeze: `freeze.json` sha256 `1d41d7ab…04300`, frozen 2026-12-06T16:03:59Z. Batch 10. 392 calls
  planned, a revision included. Draws of 600 sentences span 61, 61 and 60 documents, with at most
  30 sentences from one document.
- First provider call after the freeze (part 2): 2026-12-06T16:14:13Z.
- Inventory: `inventory.json` sha256 `fb29e6fb…f4ca`, with its hash stored in
  `inventory_freeze.json` before any part 3 call.
- Part 3 on draw 2 ended 2026-12-06T18:05:08Z. `results-1.json` sha256 `2c779912…1a69`.
- Private outputs: `output/moves/inventory-r313/`.

## Stops and deviations

1. **A87 stop:** MiniMax answered 9 of 75 part-3 jobs under trial_provider's 120 s timeout and
   1,024-token reply budget. DeepSeek answered all 60 of its jobs.
2. **D-041 (planner, round 12; lane A89):** for part 3, MiniMax got a 300 s timeout and a
   4,096-token reply budget, still at batch 10. The settings are in `deviation-1.json` (written
   2026-12-06T16:42:54Z). **A89 stop:** both allowed probe calls on one real batch failed with a
   transport failure after about 24 s.
3. **D-042 (planner, round 14; lane A91):** for part 3 and any revision, MiniMax gets 5 sentences
   to a call. D-041's timeout and reply budget stay. DeepSeek keeps batch 10 and its 60 stored
   replies. The sentences, their shuffled order within the draw and the prompt template are
   unchanged. `deviation-2.json` (sha256 `41b560c1…2f3cd6`) was written 2026-12-06T17:50:44Z,
   before the first new call, at 539 calls used. It records the script sha256 `4319dca9…24d9`.
   MiniMax part-3 replies from before that time are kept as history but not used.
   - Probe: call 1 on MiniMax's first batch-5 job of draw 2 failed (transport, about 31 s). Call 2
     returned a parseable reply. The full part 3 followed.

The row says "10 to a call" for part 3. MiniMax's batch of 5 departs from that, under D-042.

## Part 1: clusters (label-free)

| k | median ARI | min ARI | NMI document | NMI area | NMI position |
| --- | --- | --- | --- | --- | --- |
| 6 | 0.977 | 0.547 | 0.006 | 0.002 | 0.015 |
| 8 | 0.519 | 0.364 | 0.011 | 0.005 | 0.016 |
| 10 | 0.522 | 0.344 | 0.016 | 0.008 | 0.017 |
| 12 | 0.609 | 0.362 | 0.021 | 0.012 | 0.018 |

Every cluster appears in 62 to 65 documents. Every k passes the row's bound (median index 0.40 or
more, document NMI 0.15 or less), so **part 1 is not killed**. Best k = 6.

## The inventory (LLM-built by lane A87 from the two models' phrases on draw 1 and the part 1 summary)

Shortened; the exact wording the models saw is in the sealed inventory.json (sha256
fb29e6fbc6a4b997ebb8f36ff2a5cc232d735b147fe3a4585a01ba377355f4ca, private).

| Move | Definition | Not |
| --- | --- | --- |
| apparatus | Text that serves the document as an object rather than its argument: titles, author and affiliation lines, credits and thanks, navigation, captions, list lead-ins, references and notices. | A sentence that announces or frames the content that follows (orient). |
| orient | Tells the reader what the text or the coming part is about, why it matters, or what it is going to do, so the reader knows where they are. | Giving the content itself (describe, report). |
| describe | Says plainly what something is, how it is made up, how it is done or what state it is in: definitions, set-ups, procedures, settings and background facts. | Why or how something comes about (explain), or an outcome (report). |
| explain | Gives the reason, cause or mechanism behind something, including steps of a derivation or argument. | Separate backing for a point (support), or the point as a conclusion (conclude). |
| report | States what was observed, measured, found or happened: a result, a figure, an event or an outcome. | A standing description (describe), or the writer's judgment of it (conclude). |
| support | Backs up a nearby point with evidence, an example, an illustration, a comparison or a reference to another source. | The point being backed (conclude, explain), or a qualification (qualify). |
| qualify | Limits, contrasts or warns about something just said: a caveat, exception, objection, condition, assumption or counterpoint. | A plain further fact (describe) or a new main point (conclude). |
| conclude | States the writer's own position: conclusion, judgment, evaluation, emphasis, summary or recommendation. | A reason for it (explain) or evidence for it (support). |
| other | Anything that fits none of the above, or cannot be read as a sentence of the text. | |

Decision procedure, applied in order: apparatus? → orient? → qualify? → support? → conclude? →
explain? → report? → describe? → otherwise other.

## Part 3: the check on draw 2 (600 sentences, document resampling, 2,000 draws, 95 % intervals)

- Unanswered after 3 attempts: MiniMax 10 main sentences (2 jobs of 5) and 10 re-read sentences
  (2 jobs). DeepSeek 0. Both models answered 590 sentences. They agree on 416 (raw agreement 0.705).
- **Overall Cohen's kappa between the models: 0.652 [0.612, 0.695]**, n = 590.

| Move | kappa (one against the rest) | 95 % interval | share MiniMax | share DeepSeek |
| --- | --- | --- | --- | --- |
| apparatus | 0.715 | 0.517–0.865 | 0.064 | 0.056 |
| orient | 0.812 | 0.714–0.897 | 0.068 | 0.068 |
| describe | 0.679 | 0.611–0.752 | 0.200 | 0.264 |
| explain | 0.606 | 0.508–0.689 | 0.134 | 0.105 |
| report | 0.708 | 0.595–0.783 | 0.219 | 0.220 |
| support | 0.447 | 0.330–0.562 | 0.100 | 0.078 |
| qualify | 0.575 | 0.434–0.687 | 0.081 | 0.069 |
| conclude | 0.666 | 0.583–0.744 | 0.125 | 0.124 |
| other | 0.422 | −0.005–0.664 | 0.008 | 0.015 |

- Re-read control (MiniMax reading 150 sentences twice, in separate sessions, both answered):
  kappa 0.745 [0.668, 0.813] on 138 sentences. The cross-model kappa is 0.655 on 148 sentences
  (0.655 also on the common 138). The top of the
  re-read interval (0.813) is not below 0.655, so the instrument is not unsteady.
- NMI of the agreed move (n = 416) against:

  | Rival | NMI | 95 % interval |
  | --- | --- | --- |
  | best-k cluster | 0.118 | 0.108–0.186 |
  | document | 0.241 | 0.224–0.313 |
  | subject area | 0.094 | 0.086–0.167 |
  | position | 0.077 | 0.087–0.149 |

  NMI on 416 sentences is biased upward, in the point estimates as well as under resampling. The
  position point estimate falls just below its interval for that reason.

## Kill, revision and reading (the row's words)

- Kill for the inventory (overall kappa under 0.40): **not killed** (0.652).
- Revision condition (any move with kappa under 0.30, or a share under 3 % with both models):
  **no move meets it** (`other` is excluded by the frozen criteria in freeze.json, frozen before
  the first call), so there was no revision and draw 3 was not used.
- **Reading: "goes to MV-10"**. Overall kappa is 0.60 or more, and every kept move is 0.40 or more
  (the lowest is support at 0.447). "Instrument unsteady" does not apply.

## Calls

725 of the 1,000 cap were used:

| Lane | Calls | Breakdown |
| --- | --- | --- |
| A87 | 537 | 3 smoke and health probe, 209 part 2, 325 part 3 under the frozen settings |
| A89 | 2 | the D-041 probe, both failed |
| A91 | 186 | all MiniMax: 2 probe, then 148 main and 36 re-read; 146 replies, 40 errors (30 transport failures, 10 truncated or empty) |

DeepSeek's 60 part-3 replies come from A87.

## Bounds

Part 1 took 595 s with a peak RSS of 471 MB. Part 3's computation peaked at 82 MB, and its calls
ran 13 minutes.

## Limits

- Everything is LLM-built, including the inventory, which the lane wrote. There is no expert
  judgment.
- Two model readers agreeing is not recovery. MV-10 tests that.
- The result rests on one draw of 600 sentences.
- Raw NMI is not corrected for chance and is not comparable across rivals with different numbers of
  levels (document 61, clusters 6); a reviewer's rough shuffle baseline puts every rival above
  chance and the document not ahead of the clusters. The document stays a rival for MV-10.
- MiniMax's part-3 batch (5) differs from DeepSeek's (10), under D-042. In A91, 30 of 186 calls failed
  in transport (about one in six; all errors 40 of 186).
