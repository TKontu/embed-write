# MV-27 · The line between report, describe and conclude, redrawn

Step 1 (R313/A267): the module, its tests, the private freeze and the record. **No request was sent to any model or provider, and no reading exists.** The rule is row MV-27 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_line.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). The row's choice of these three moves rests on labels of language models (MV-20, MV-23); no expert or operator judged anything here.

## What is frozen

| Count | The row | The freeze |
| --- | ---: | ---: |
| Sections left in the population | 687 | 687 |
| Their documents | 22 | 22 |
| Sections drawn | 76 | 76 |
| Their sentences | 1,531 | 1,531 |
| First requests | 1,052 | 1,052 |

A freeze with any other count stops.

| First requests | MiniMax-M3, 5 sentences a request | deepseek-v4-flash, 10 a request | Total |
| --- | ---: | ---: | ---: |
| The two arms | 674 | 378 | 1,052 |
| Smoke, beside these | 1 | 1 | 2 |

The cap is 1,400 attempts, smoke included, so 346 are left for retries.

Arm O is the inventory as it is. Arm N is built in the module from the row's exact strings: three definitions with their "Not:" clauses (report, describe, conclude) and steps 5, 7 and 8 of the decision procedure. The inventory file is unchanged, and a test shows that nothing else differs. Display and prompt are MV-20's.

## Choices the row left open, fixed before any request

- The three attempts of a job are its replies. A request lost in transport counts toward the cap only, and three losses in a row stop the pass, which can be resumed (as MV-20 and MV-26).
- "A job without an outcome" is one whose three attempts gave no full answer; all its sentences are unanswered. While any job has not been tried to its end, after a stop or at the cap, `read` refuses.
- The smoke's ceiling of four requests is for both readers together. Reaching it stops the smoke for the planner.
- The share floor of reading (2) is taken over the sentences that reader answered in that arm, whatever the other reader or arm did. A move the reader never used in O cannot fall below half of that.
- Beside, deciding nothing: the splits, the kappas and the agreement per move rest on the main figure's sentences, the shares on those of the share floor, and a reader's changed sentences on those it answered in both arms. The figure without one document is a point figure.

## For the reviewer

- Both rendered inventories stand in full in the record under `prompt.inventories`, with the prompt template and no corpus text.
- The drawn order sends O first in 43 of the 76 sections and N first in 33. This is the row's seed, left as it fell.
- The sender, the checks before it and the reading of the journal are MV-26's, run from a private instance of `move_segments`. A test shows that MV-26's and MV-20's own settings stay as they were.
- Every stage but `freeze` refuses until the record stands byte for byte on `origin/main`, as last fetched, so step 2 fetches first. The module does not check that MV-26's requests have ended; the row asks for that before step 2.
- A change to the module or to one of the 15 pinned modules needs a new freeze and a new record.
- `smoke`, `cloud` and `read` have run on fakes only.

Frozen once, under lease ac4a62ec50 (`cpu:2`), with OpenBLAS, OpenMP and MKL capped at 2 threads (D-081). Section texts are read one document at a time.

```
freeze_sha256=c5a6d8b7c23d1c84166d63ef3b3f6167d498dec1448ab7d3ec2bdeffbc2c1510
module_sha256=41b91c0ad36d2fde69d64b617f112e489ed7b385ddeb10cd085dd15d809ac9f3
```
