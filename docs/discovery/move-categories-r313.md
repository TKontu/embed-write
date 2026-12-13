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

## The run (step 2)

R313/A265, 2026-12-13. **Unaudited: the D-023 audit comes before the reading is reported.** The sections above were written before any request and are unchanged.

**Reading (3), verbatim:** "no tried category enters: a missing category is not shown; the gaps may be overlaps between existing moves or reader noise". Its qualifier: "on labels of two language models, 20 sections of 20 documents, no expert or operator judgment".

**Basis:** two LLM readers (M is MiniMax-M3, D is deepseek-v4-flash) on half B of MV-20's 926 sentences: 453 sentences of 20 documents, 188 unsettled and 265 settled. No person judged a category.

**Leads to** (the row's words for this reading): "a row on the two most confused pairs, merging or redrawing the line, also on fresh sections".

### What `group` returned

Four functions, made from 396 phrases on half A's 198 unsettled sentences. Before `label` the raw reply in the journal was compared with `group.json`: four lines, four functions, none missing. The wording is the model's, as the module parsed it.

| Name | Definition | What it is not |
| --- | --- | --- |
| hypothesize | propose a possible explanation or prediction to be tested | not explain: it offers a candidate reason rather than asserting the mechanism as established |
| illustrate | give a concrete example, case or analogy that makes a point vivid | not support: it clarifies rather than provides evidence backing a claim |
| emphasize | draw attention to the importance or salience of a point already made | not conclude: it stresses a point rather than stating the writer's judgment or summary |
| narrate | recount a sequence of events or a history as they unfolded | not report: it tells a connected story over time rather than stating a single finding or observation |

### Bars, per arm and category

A category enters when all five bars are met: *share*, at least 0.05 of the unsettled sentences for each reader; *kappa*, at least 0.40 between M and D, one against the rest; *lower*, the interval's lower end above 0.20; *ratio*, for each reader the unsettled share at least twice the settled share; *documents*, at least 5 for the sentences both give it. Every kappa is over all 453 sentences, and its interval is from 2,000 document resamples less those left out as not a number. Figures are rounded to 3 places; the bars were applied to the unrounded ones.

| Arm | Category | Unsettled, M / D | Settled, M / D | Kappa (95 % interval) | Resamples left out | Given by both | Documents | Both, of unsettled | Bars missed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| data | hypothesize | 0.043 / 0.021 | 0.034 / 0.019 | 0.684 (0.302 to 0.851) | 0 | 9 | 4 | 0.021 | share, ratio, documents |
| data | illustrate | 0.048 / 0.043 | 0.026 / 0.008 | 0.763 (0.339 to 1.000) | 0 | 10 | 5 | 0.043 | share, ratio |
| data | emphasize | 0.005 / 0.000 | 0.000 / 0.000 | 0.000 (0.000 to 0.000) | 707 | 0 | 0 | 0.000 | share, kappa, lower, documents |
| data | narrate | 0.037 / 0.048 | 0.023 / 0.049 | 0.615 (-0.004 to 0.901) | 0 | 11 | 3 | 0.037 | share, lower, ratio, documents |
| candidates | hedge | 0.032 / 0.011 | 0.026 / 0.004 | 0.368 (0.000 to 0.663) | 0 | 3 | 3 | 0.011 | share, kappa, lower, ratio, documents |
| candidates | cite | 0.021 / 0.032 | 0.026 / 0.008 | 0.624 (0.208 to 0.898) | 0 | 6 | 4 | 0.021 | share, ratio, documents |
| candidates | define | 0.016 / 0.016 | 0.015 / 0.015 | 1.000 (1.000 to 1.000) | 256 | 7 | 2 | 0.016 | share, ratio, documents |
| candidates | compare | 0.021 / 0.021 | 0.030 / 0.023 | 0.348 (0.110 to 0.518) | 0 | 4 | 4 | 0.000 | share, kappa, lower, ratio, documents |
| candidates | motivate | 0.027 / 0.011 | 0.008 / 0.000 | 0.441 (0.000 to 0.748) | 1 | 2 | 2 | 0.011 | share, lower, documents |
| candidates | method | 0.021 / 0.021 | 0.019 / 0.023 | 0.624 (0.325 to 0.887) | 0 | 6 | 5 | 0.005 | share, ratio |
| candidates | signpost | 0.016 / 0.016 | 0.015 / 0.004 | 0.540 (-0.002 to 0.856) | 1 | 3 | 3 | 0.011 | share, lower, ratio, documents |
| candidates | illustrate | 0.064 / 0.048 | 0.030 / 0.008 | 0.567 (0.264 to 1.000) | 6 | 9 | 5 | 0.037 | share |
| candidates | evaluate | 0.011 / 0.037 | 0.030 / 0.038 | 0.657 (0.273 to 0.940) | 1 | 9 | 5 | 0.011 | share, ratio |

No category meets all five, and the share bar stops every one of them. The candidate *illustrate* misses only that bar, for reader D. *emphasize* meets the ratio bar only because neither reader gave it to a settled sentence. The kappas rest on few sentences: no category was given by both readers to more than 11.

Unanswered share of half B (the bar is 0.10):

| Arm | M | D |
| --- | ---: | ---: |
| data | 0.000 | 0.000 |
| candidates | 0.000 | 0.000 |

### Beside, deciding nothing

Overall kappa(M, D) in each arm and MV-20's on the same sentences. With more labels kappa may fall without harm.

| Arm | Sentences | Kappa(M, D) | MV-20's kappa(M, D) |
| --- | ---: | ---: | ---: |
| data | 453 | 0.667 | 0.687 |
| candidates | 453 | 0.591 | 0.687 |

- Which old move an entered category takes its sentences from: nothing to show, since none entered.
- Candidates `group` found unprompted: *illustrate*, under the same name. No other.

The same figures with "unsettled" as L and D differing, the operator page's rule (126 unsettled, 327 settled). No category meets all five bars here either.

| Arm | Category | Unsettled, M / D | Settled, M / D | Kappa (95 % interval) | Resamples left out | Given by both | Documents | Both, of unsettled | Bars missed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| data | hypothesize | 0.032 / 0.016 | 0.040 / 0.021 | 0.684 (0.302 to 0.851) | 0 | 9 | 4 | 0.016 | share, ratio, documents |
| data | illustrate | 0.032 / 0.024 | 0.037 / 0.021 | 0.763 (0.339 to 1.000) | 0 | 10 | 5 | 0.024 | share, ratio |
| data | emphasize | 0.008 / 0.000 | 0.000 / 0.000 | 0.000 (0.000 to 0.000) | 707 | 0 | 0 | 0.000 | share, kappa, lower, documents |
| data | narrate | 0.024 / 0.040 | 0.031 / 0.052 | 0.615 (-0.004 to 0.901) | 0 | 11 | 3 | 0.024 | share, lower, ratio, documents |
| candidates | hedge | 0.032 / 0.016 | 0.028 / 0.003 | 0.368 (0.000 to 0.663) | 0 | 3 | 3 | 0.016 | share, kappa, lower, ratio, documents |
| candidates | cite | 0.016 / 0.032 | 0.028 / 0.012 | 0.624 (0.208 to 0.898) | 0 | 6 | 4 | 0.016 | share, ratio, documents |
| candidates | define | 0.016 / 0.016 | 0.015 / 0.015 | 1.000 (1.000 to 1.000) | 256 | 7 | 2 | 0.016 | share, ratio, documents |
| candidates | compare | 0.032 / 0.032 | 0.024 / 0.018 | 0.348 (0.110 to 0.518) | 0 | 4 | 4 | 0.000 | share, kappa, lower, ratio, documents |
| candidates | motivate | 0.032 / 0.016 | 0.009 / 0.000 | 0.441 (0.000 to 0.748) | 1 | 2 | 2 | 0.016 | share, lower, documents |
| candidates | method | 0.016 / 0.024 | 0.021 / 0.021 | 0.624 (0.325 to 0.887) | 0 | 6 | 5 | 0.008 | share, ratio |
| candidates | signpost | 0.016 / 0.016 | 0.015 / 0.006 | 0.540 (-0.002 to 0.856) | 1 | 3 | 3 | 0.008 | share, lower, ratio, documents |
| candidates | illustrate | 0.032 / 0.032 | 0.049 / 0.021 | 0.567 (0.264 to 1.000) | 6 | 9 | 5 | 0.016 | share, ratio |
| candidates | evaluate | 0.008 / 0.032 | 0.028 / 0.040 | 0.657 (0.273 to 0.940) | 1 | 9 | 5 | 0.008 | share, ratio |

Counts per reader on the 453 sentences, M / D:

| Arm | Labels |
| --- | --- |
| data | report 131 / 83, describe 89 / 123, explain 62 / 55, conclude 44 / 45, qualify 21 / 35, orient 22 / 32, apparatus 17 / 19, narrate 13 / 22, support 13 / 17, hypothesize 17 / 9, illustrate 16 / 10, other 7 / 3, emphasize 1 / 0 |
| candidates | report 149 / 109, describe 57 / 90, explain 65 / 52, conclude 25 / 38, orient 20 / 33, qualify 20 / 27, illustrate 20 / 11, apparatus 13 / 16, evaluate 10 / 17, compare 12 / 10, cite 11 / 8, method 9 / 10, support 7 / 11, hedge 13 / 3, define 7 / 7, signpost 7 / 4, motivate 7 / 2, other 1 / 5 |

### Limits, verbatim from the record

"LLM-on-LLM; D makes the functions and also labels, and M and D also helped to settle which sentences count as unsettled; half B's old labels were seen by the rule, not its texts by `group`; nine to thirteen chances for a category to enter, with no correction, which is why a fresh-section row follows; agreement shows that a category can be used, not that a person needs it; an entered *hedge* or *cite* may be a feature laid over a move rather than a move of its own (D-039)."

### Requests and provenance

| Stage | Reader | Requests | Attempts | Failed jobs | Length cuts |
| --- | --- | ---: | ---: | ---: | ---: |
| `name` | M | 47 | 47 | 0 | 0 |
| `name` | D | 29 | 29 | 0 | 0 |
| `group` | D | 1 | 1 | 0 | 0 |
| `label`, data arm | M | 98 | 98 | 0 | 0 |
| `label`, data arm | D | 55 | 55 | 0 | 0 |
| `label`, candidates arm | M | 98 | 98 | 0 | 0 |
| `label`, candidates arm | D | 55 | 55 | 0 | 0 |
| All | | 383 | 383 | 0 | 0 |

That is the planned 383 first requests, with no retry, of a cap of 600. Each stage was run once and completed; there was no waiting stop.

- Commit: 4bec201f68743fa14f83447e93d9332d044dead5, worktree clean.
- Start times (UTC): `name` 05:58:51, `group` 06:00:34, `label` 06:00:42 (ended 06:05:35), `read` 06:05:43. The request stages take no lease.
- `read`: lease 75195cbf6d (`cpu:2`), threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5, 8.8 s. A first lease, 0b70293cac, ended before Python started, because the command named `/usr/bin/time`, which this host lacks; nothing was read or written under it.
- Private output in `output/moves/mv23-r313/`, sha256:

```
freeze.json    091fe2c0f44c35b110404de4e23a8bb5fd62799aa3baf1d3da5d5309743d18c5
clusters.json  765879cc1eb8af16218bf52f3107d819b1e443db74ab06d27d6c79c4ccf18cb7
requests.jsonl f9e8a0688bf58ed4040800111a02e7ab9d18374cf6e5a35c7683a0caf3c86759
group.json     d0c2a4fa91464d33bd44b78f25d450aae24c13135f83bd36f37bf8541c1db66b
results.json   d87245239778684380d1d352c402c75e7ff153b1afc77b2d1731912da5c78982
```
