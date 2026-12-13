# MV-23 · Which categories are missing from the move inventory

Step 1 (R313/A260): the module, its tests, the private freeze, the clusters and the record. **No request was sent to any model or provider. The clusters describe, and no category has been found yet.** The rule is row MV-23 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_categories.json`, which takes effect only when a strong-model review passes and the planner merges it (D-034). The labels that say which sentences are unsettled are those of three language models (MV-20); no expert or operator judged anything here.

## Sentences

MV-20's 926 sentences, split by document with seed 23001. *Settled* means that all three readers gave the same one of the eight moves.

| Half | Documents | Sentences | Unsettled | Settled |
| --- | ---: | ---: | ---: | ---: |
| A, categories are made here | 20 | 473 | 198 | 275 |
| B, they are checked here | 20 | 453 | 188 | 265 |

These are the row's counts; `freeze` stops on others.

## Clusters of half A's unsettled sentences

198 sentences of 20 documents; sentence vectors less their document's mean, unit length; k-means with seeds 0 to 19. Steady asks for a median ARI of at least 0.40 and an NMI against document of at most 0.15 (MV-09's bounds).

| k | Median ARI over seed pairs (lowest, highest) | NMI, document | NMI, pair of moves L and D gave | Reading |
| ---: | ---: | ---: | ---: | --- |
| 4 | 0.180 (0.048, 0.443) | 0.156 | 0.205 | not steady |
| 6 | 0.130 (0.051, 0.285) | 0.209 | 0.264 | not steady |
| 8 | 0.114 (0.037, 0.239) | 0.257 | 0.314 | not steady |

No k is steady: each misses both bounds. So `group` gets no cluster numbers. This stops nothing and says nothing for or against a missing category. Sentence vectors carry topic as well as function, and the row expected "steady" to be hard to reach at this size. The NMI figures rise with k and have no chance level beside them, so they show no link by themselves.

Run under `cpu:4` with OpenBLAS, OpenMP and MKL capped at 4 threads (D-081), NumPy 2.5.5: 1.5 s for the clustering, peak memory of the whole process 195 MB, vectors memory-mapped and one document held at a time.

## Planned first requests

| Stage | MiniMax-M3, 5 sentences a request | deepseek-v4-flash, 10 a request | Total |
| --- | ---: | ---: | ---: |
| `name`, half A's unsettled sentences | 47 | 29 | 76 |
| `group` | 0 | 1 | 1 |
| `label`, half B, the data arm | 98 | 55 | 153 |
| `label`, half B, the candidates arm | 98 | 55 | 153 |
| All | 243 | 140 | **383** |

The row stops the freeze above 450 first requests and caps all attempts at 600, so 217 are left for retries. If `group` finds no function, the data arm falls away and 230 remain.

## Choices the row left open, fixed before any request

- A question of the decision procedure is the definition with its verbs in base form ("Does it mark how sure ...?"). `group` is asked for definitions that already complete that question.
- The "Not:" clause of each candidate is the executor's wording; the definitions are the row's, word for word.
- A `group` reply is read strictly: at most four lines of three fields, or "none". Only harmless dressing is dropped: quotes or backticks round a name, code fences, and one heading before the functions (a line without "|", or a table's head). A definition written as a question loses its "Does it" and its "?", so the procedure line is always "Does it <definition>? Then <name>." Anything else, a "?" left in a definition, a name of the inventory or a name given twice is asked again; after three unreadable replies the stage stops for the planner.
- A function of `group` with a candidate's name is proposed as "<name> (from group)", whether or not that candidate entered.
- NMI per k is the median over the 20 seeds, as in MV-09.
- A category's kappa rests on the sentences both readers answered in its arm. Resamples in which it is not a number are left out of the interval and counted.
- The share that orders the proposals is of all 188 unsettled sentences of half B, answered or not.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap of 600 only, and three losses in a row stop the pass, which can be resumed (as MV-20).
- There is no smoke, since the row has none.

## For the reviewer

- The freeze, clusters and record were made again on 2026-12-13, because the review of PR #1288 changed how a `group` reply is read and one name in the result, and with them the module's digest; counts, prompt hashes and cluster figures are the same, and no request had been sent. The first pair is kept in `output/moves/mv23-r313-superseded-76cd623/`.
- Left as they are: a missing cloud key ends in a traceback before anything is sent (the code is in a pinned module); and the functions of `group` are listed in base form beside moves in the third person (cosmetic).
- The eight moves stay as they are, so some of their definitions still claim what a candidate names: *support* lists examples, comparisons and references, *describe* definitions and procedures, *conclude* evaluation, *orient* why something matters. The candidates are asked for first. The row's ratio bar guards against a category that only redraws settled sentences.
- Every request stage refuses until the record stands byte for byte on `origin/main`, as last fetched. A change to the module or to a pinned module needs a new freeze, new clusters and a new record.

```
freeze_sha256=091fe2c0f44c35b110404de4e23a8bb5fd62799aa3baf1d3da5d5309743d18c5
clusters_sha256=765879cc1eb8af16218bf52f3107d819b1e443db74ab06d27d6c79c4ccf18cb7
module_sha256=64109c03d3375d83ceaae5be32441a835649aadf20c06c3092fb5260f4bbbdbc
```
