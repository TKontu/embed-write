# FL-03 reference-aware grounds comment (R313/A222)

**Unaudited; D-023 audit before the reading is reported.** **LLM-on-LLM, no expert and no operator judged
anything.** Basis of every figure below: one commenter (deepseek-v4-flash) and one judge (MiniMax-M3), D-019 cloud
trial models at temperature 0, on 60 items of EP-43's fresh sample chosen by the deepseek critic's stored labels
(30 `grounds_not_given`, 30 `grounds_given`). The module, the run and this record were made by an LLM executor.
Counts only: no corpus sentence, comment text, document id or title appears here.

## Reading (frozen rule of row FL-03, unrounded figures)

> does not see sources as the judge does

Reached at step (4): the share of J that is in C is 12 / 21 = 0.5714…, under the 0.60 bar. Steps (1) to (3) did
not apply: A = 60 (not under 50); the commenter's most frequent `grounds` value covers 0.45 of A (not 0.80 or
more); J = 21 (not under 10).

- A (items with both a parsed comment and a judge answer): 60 of 60, in 29 documents.
- J (of A, the judge reads `source` true): 21. C (of A, the commenter reads `source`): 12. J∩C: 12.
- Commenter `grounds` on A: `source` 12, `given` 21, `not given` 27; top share 27 / 60 = 0.45.
- Share of J in C, |J∩C| / |J| = 0.5714; 95 % interval [0.3529, 0.7727]; resamples left out (empty
  denominator): 0 of 2,000.
- Share of C in J, |J∩C| / |C| = 1.0; 95 % interval [1.0, 1.0]; resamples left out: 0 of 2,000.
- Intervals: 2,000 resamples of the 29 documents of A (seed 7309, documents in sorted order), quantiles 0.025 and
  0.975 with numpy's default interpolation.

## Beside, deciding nothing

- Kappa of commenter `source` against judge `source` on A (60): 0.6341.
- Commenter `grounds` against the critic's kinds, on A:

```
grounds      critic grounds_not_given   critic grounds_given
source       4                          8
given        8                          13
not given    18                         9
```

- Judge `source` share per kind, on A: `grounds_not_given` 6 / 30 = 0.20; `grounds_given` 15 / 30 = 0.50.
- Comment lengths (characters, 60 comments): min 119, median 184, max 232.
- Commenter: 61 calls, 1 retry (phrase "over length" once), 0 failed items, 0 stops.
- Judge: 62 calls, 2 retries (phrase "not json" twice), 0 failed items, 0 stops.
- Calls in all: 123 of the cap of 360; no provider error, no cap reached.

## What ran (once each, 2026-12-11, UTC)

- `freeze`: 22:20:02, before any call with corpus text or either prompt. 60 items (sha256 of the id record
  `a5080dbf…89c64c7`), 0 sample items in the EP-46 document (1 document number mapped).
- `comment`: 22:20:08 to 22:20:57, one pass, deepseek-v4-flash, default settings.
- `judge`: 22:21:00 to 22:21:55, one pass, MiniMax-M3, `extra_body={'thinking': {'type': 'disabled'}}`.
- `read`: 22:22:00.
- Hashes (private files under `output/epistemic-critic/fl03-r313/`, never committed):

```
freeze.json    1a5b73e385cd8041970c0c65dfc909a4db3a84c9692120e7e6b59a37c72a9937
comment.jsonl  79162c763c4a9b2aa3e7d8ef40255462bda6b0159a8a52538056276f342fa461
judge.jsonl    eefbe3b4d1226ae4a29f504355bef2eb0af225c8e620123e4812e2e44ed00653
results.json   4fa907f4aceccc5e770704d8ca01edc46e535882e1b628643681389f02e46371
module at freeze (experiments/grounds_reference.py)  d596c50403ca189573a7b94b290fb20bf275052268d516084290087632ccfd20
prompts file   f642c9523cf759c8e8d9163c1591af3c7edca1e449095ca020d5a358a608249a
```

No reply was edited, re-drawn or filtered.

## Limits (the row's, verbatim)

LLM-on-LLM agreement on one definition given to both models in the same words, not correctness; no expert and no
operator judged anything; the commenter is the model whose critic labels chose the items; passages of at most 7
units, so a source named elsewhere in the document is not seen, which is the larger part of the operator's
objection (a report that as a whole rests on other reports) and stays unanswered; one draw of 60 items; the bars
are the planner's, set without a pilot; prompts not developed on any text.

## Consequence for the reading reached (quoted from the row)

"still one message" or "does not see sources": "the reference-aware variant as a prompt change fails; no page, no
second prompt in this row, and the grounds comment stays parked behind moves, structure and placement (D-039)
until the operator asks for it."
