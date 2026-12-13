# MV-26 · Segments cut where neighbouring sentences differ, against random cuts

Step 1 (R313/A264): the module, its tests, the private freeze and the record. **No request was sent to any model or provider, and no reading exists.** The rule is row MV-26 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_segments.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). The threshold of the cuts rests on labels of two language models (MV-20, MV-24); no expert or operator judged anything here.

## What is frozen

| Count | The row | The freeze |
| --- | ---: | ---: |
| Sections left in the population | 776 | 776 |
| Their documents | 37 | 37 |
| Sections drawn | 89 | 89 |
| Threshold T, six places | 0.799251 | 0.799251 |
| Asked sentences | 986 | 986 |
| Segments per cut | 608 | 608 |
| Asked paragraphs | 186 | 186 |
| Their sections | 75 | 75 |
| Their documents | 35 | 35 |
| First requests | 855 | 855 |

A freeze with any other count stops. Of the 608 window segments, 243 hold two or more sentences; the longest holds eight.

| First requests | MiniMax-M3, 5 items a request | deepseek-v4-flash, 10 a request | Total |
| --- | ---: | ---: | ---: |
| The three arms | 529 | 326 | 855 |
| Smoke, beside these | 1 | 1 | 2 |

The cap is 1,200 attempts, smoke included, so 343 are left for retries.

## Choices the row left open, fixed before any request

- Each reader has one queue that holds the three arms, section by section in the drawn order of arms. MiniMax's queue is sent before DeepSeek's.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap only, and three losses in a row stop the pass, which can be resumed (as MV-20).
- A reply with a numbered line outside the items asked for is no answer and uses an attempt. An item may hold several sentences; a reader that labels each sentence would number on past the last item, and its first labels would stand on the wrong items unseen.
- "A job without an outcome" is one whose three attempts gave no full answer; all its items are unanswered. While any job has not been tried to its end, after a stop or at the cap, `read` refuses.
- The smoke asks for the items the pass would ask for: segments of paragraphs whose segments differ in length.
- Beside, deciding nothing: the figures with single sentences and the agreement per move rest on the sentences answered in all three arms. The differences from single sentences have intervals by the main figure's method; the kappas per move have none. An item is set against its sentences' labels from the same reader. A tie counts as the same label whatever the item got, and ties where the item got none of the tied labels are counted.

## For the reviewer

- The full prompt stands in the record under `prompt`, without corpus text. It is MV-20's with the row's one line more; a test compares the two.
- The drawn order puts the window arm first in 15 of the 75 sections, second in 30 and third in 30. This is the row's seed, left as it fell.
- Every stage but `freeze` refuses until the record stands byte for byte on `origin/main`, as last fetched, so step 2 fetches first. The module does not check that MV-23's requests have ended; the row asks for that before step 2.
- A change to the module or to one of the 14 pinned modules needs a new freeze and a new record.
- `smoke`, `cloud` and `read` have run on fakes only.

Frozen twice, both before any request: the strong-model review (PR #1292, M1) found that a reply numbered on past the items was taken as an answer, and the planner repaired it. The second freeze (after the repair commit cabd10c) differs from the first only in the module hash; the first is kept as `mv26-r313-superseded-09bce02`. Each ran under a `cpu:2` lease (the first a51f7c10b2), with OpenBLAS, OpenMP and MKL capped at 2 threads (D-081). Vectors are memory-mapped and read one document at a time.

```
freeze_sha256=31eefb172e713087787a2ed12fb9d066bb228a9b7dedb611d73e0e0649b63355
module_sha256=b58480a2a5a56324818b4ade4afb5757d9f1fc54fe004ebd8cbbe7a790f0b799
```
