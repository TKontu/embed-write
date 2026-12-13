# MV-28 · The readers mark the groups of sentences themselves

Step 1 (R313/A269): the module, its tests, the private freeze and the record. **No request was sent to any model or provider, and no reading exists.** The rule is row MV-28 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_groups.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). No expert or operator judged anything here.

## What is frozen

| Count | The row | The freeze |
| --- | ---: | ---: |
| Paragraphs with two or more frame sentences | 431 | 431 |
| Their sentences | 1,696 | 1,696 |
| Gaps between neighbouring sentences | 1,265 | 1,265 |
| Their sections | 88 | 88 |
| Their documents | 37 | 37 |
| Sentences in the longest paragraph | 14 | 14 |
| First requests | 1,724 | 1,724 |

A freeze with any other count stops. Each reader gets 862 first requests, 431 per arm, and one smoke request beside these. The cap is 2,200 attempts, smoke included, so 474 are left for retries if the smoke takes two.

Arm S is MV-20's prompt unchanged. Arm G replaces two of its paragraphs with the row's exact strings. Both templates stand in full in the record under `prompt.templates`, without corpus text.

## Choices the row left open, fixed before any request

- In G a line of a right shape whose name is not known, such as an echoed step of the procedure, is a group without a known name. The reply is then no answer, as S refuses it (the planner's, from the review of PR #1298, n1).
- In G a line of another shape is passed over. The exception is a line that S would read as numbered, with a number outside 1 to n (`9 - report`): such a reply is no answer in either arm. A range, its mark and its name stand on one line, and square brackets come in pairs.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap only, and three losses in a row stop the pass, which can be resumed (as MV-20 and MV-26).
- "A job without an outcome" is one whose three attempts gave no full answer; its whole paragraph is unanswered. While any job has not been tried to its end, after a stop or at the cap, `read` refuses.
- The smoke's ceiling of four requests is for both readers together. Reaching it stops the smoke for the planner.
- A reader that cuts no gap in S cannot fall below half of that in G.
- Beside, deciding nothing: the cut shares, the raw agreement, the moves of the sentences and the one-sentence runs rest on the paragraphs of the main figure. A one-sentence run counts as in MV-24, inside a paragraph and among the eight moves. The figures by paragraph length and by the ends of groups have the main figure's interval. The figure without one document and a reader's S against its S in MV-26 are point figures; the latter needs no answer of the other reader or of G.

## For the reviewer

- The sending order puts S first in 46 of the 88 sections and G first in 42. This is the row's seed, left as it fell.
- The sender, the checks before it and the reading of the journal are MV-26's, run from a private instance of `move_segments`. The shared sender gives the parser a reply without its arm, so this module marks the replies to G's prompt. The journal keeps `[move, number of its group]` per sentence in G, which the figure by the ends of groups needs.
- `freeze` reads MV-26's stored single-sentence labels, pinned by hash, to check that they are 986 sentences and 800 gaps of these paragraphs. They enter only the noise guide beside the main figure; no figure was computed from them.
- Every stage but `freeze` refuses until the record stands byte for byte on `origin/main`, as last fetched, so step 2 fetches first. The module does not check that MV-27's requests have ended; the row asks for that before step 2.
- The counts of requests and failed jobs in the result are per reader, the unanswered shares per reader and arm.
- A change to the module or to one of the 15 pinned modules needs a new freeze and a new record.
- `smoke`, `cloud` and `read` have run on fakes only.

Frozen once, under lease 590cbb2dc4 (`cpu:2`), with OpenBLAS, OpenMP and MKL capped at 2 threads (D-081). Section texts are read one document at a time.

```
freeze_sha256=d9ebf5a4556f1865217048b30916b7afc914288640ad058c25cbb00755e8d50a
module_sha256=b20c03199c2dd41aee94e360ecd62e17271018676f58bb66e73e6f7d95d40a2d
```
