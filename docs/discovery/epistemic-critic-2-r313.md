# EP-43 critic, version 2 (R313/A73): two LLM critics with a structured rubric, and an intervention on their grounds

**LLM-built, no expert judgment.** Both critics are LLMs (MiniMax-M3 and deepseek-v4-flash, D-019 cloud trial
models). The prompt, the sample, the rules' wiring and this record were made by an LLM executor; rules A and B were
fixed by the planner (delegated, D-031). No expert read any label. Counts only: no sentence, heading, title or
document name of the corpus appears here.

## Result

- **Rule A (agreement): NOT YET, on 362 of the 400 items.** Cohen's kappa over the three labels 0.597 (95 %
  document-bootstrap interval 0.513 to 0.668), raw agreement 0.746 (0.693 to 0.792). The bar for AGREES is kappa
  at least 0.60 with the low end at least 0.50; the low end passes and kappa misses by 0.003. MiniMax-M3 gave no
  answer for 38 items after the label call cap was reached (below), so the rule's "all 400 items" is not met; the
  missing 38 could move kappa either side of 0.60. Read plainly: the two critics agree clearly better than in the
  pilot (kappa 0.345), at the edge of "agrees", not over it. Expected before any label: kappa 0.55, NOT YET.
- **The remaining disagreement is one cell.** In 57 items MiniMax-M3 says grounds given and deepseek-v4-flash says
  not given (the reverse: 3). On the two-way question (grounds not given against the rest) kappa is only 0.413
  (0.299 to 0.517): the two still apply different bars for "grounds are given".
- **Rule B (does the verdict depend on the named units):**
  - **deepseek-v4-flash: DEPENDS ON ITS GROUNDS.** 107 items tested; with the named units removed 0.701 (0.619 to
    0.788) change to "grounds not given", against 0.103 (0.057 to 0.156) when as many other neighbour units are
    removed; difference 0.598 (0.496 to 0.696).
  - **MiniMax-M3: NOT DECIDED.** 87 items tested (21 of the 108 chosen got no answer); 0.494 (0.380 to 0.608)
    against 0.092 (0.043 to 0.147); difference 0.402 (0.290 to 0.519). The difference is large, but under half of
    its verdicts flip when the named units go, short of the 0.60 bar.
- **Secondary EP-23 reading: not decided, too few agreed items** (41 agreed "grounds not given" in 25 documents;
  the limit is 50). Nothing is read for the four scores. No outcome under D-029, no G-01 reading and no T4 reading
  changes by this record.

## Basis of every figure

- **Population.** The pilot's (version-2 frame units the anchor run keeps, with a stored masked vector in
  anchor-r313 or support-r313): 10,268 units in 45 documents; the pilot's 400 removed, 9,868 left in 45 documents.
- **Sample.** Seed 7306, the pilot's draw (one seeded permutation, at most 20 units per document): 400 units in 37
  documents, 206 with an anchor vector, 194 with a support vector. Hash
  `a6d7be3f09d759287b7059bf9ea7825bcdee41e5aaf6af32b695073eb9f361c5`.
- **Neighbourhood.** As in the pilot: up to 3 units before and after, same document and heading; unmasked text,
  units numbered from 0, the claim marked.
- **Metric, part A.** Raw agreement and Cohen's kappa on items both critics answered (362 in 36 documents), 95 %
  interval from 1,000 draws of whole documents (`epistemic_critic.agreement`, seed 7305 as in the pilot). Reference:
  each critic against the other. Built by: two LLM critics.
- **Metric, part B.** Per critic, the share of tested items labelled "grounds not given" after removal; 95 %
  interval from 1,000 document draws, seed 7306. Reference: the control removal. Built by: the same LLM critic.

## Part A tables (fresh sample; LLM-built)

| Label | MiniMax-M3 | deepseek-v4-flash |
| --- | --- | --- |
| grounds_given | 215 | 177 |
| grounds_not_given | 49 | 123 |
| not_a_claim | 98 | 100 |
| no answer | 38 | 0 |

| MiniMax-M3 \ deepseek-v4-flash | grounds_given | grounds_not_given | not_a_claim |
| --- | --- | --- | --- |
| grounds_given | 147 | 57 | 11 |
| grounds_not_given | 3 | 41 | 5 |
| not_a_claim | 6 | 10 | 82 |

| Figure (362 items, 36 documents) | Read | Expected before |
| --- | --- | --- |
| Raw agreement, three labels | 0.746 (0.693 to 0.792) | |
| Kappa, three labels | 0.597 (0.513 to 0.668) | 0.55 |
| Raw agreement, two-way | 0.793 (0.737 to 0.841) | |
| Kappa, two-way | 0.413 (0.299 to 0.517) | |
| Reading, rule A | NOT YET | NOT YET |

"self" appears among the grounds in 111 MiniMax-M3 answers and 54 deepseek-v4-flash answers.

## Part B table (fresh sample; LLM-built)

| | MiniMax-M3 | deepseek-v4-flash |
| --- | --- | --- |
| Labelled grounds given | 215 | 177 |
| "self" only (not testable) | 95 (0.442) | 54 (0.305) |
| Named a neighbour, left out (too few other units) | 12 | 16 |
| Chosen (all; under the 150 limit) | 108 | 107 |
| No answer in a condition | 21 | 0 |
| Tested | 87 in 30 documents | 107 in 32 documents |
| Not given, named units removed | 0.494 (0.380 to 0.608) | 0.701 (0.619 to 0.788) |
| Not given, control removed | 0.092 (0.043 to 0.147) | 0.103 (0.057 to 0.156) |
| Difference | 0.402 (0.290 to 0.519) | 0.598 (0.496 to 0.696) |
| Reading, rule B | NOT DECIDED | DEPENDS ON ITS GROUNDS |

## Development (tuned, not a result)

On the pilot's items only: a seeded 100 (seed 7306), 40 from the pilot's (given, not given) cell, 15 from (not a
claim, not given), 45 from the rest. Two drafts. On the 75 items both drafts got both answers: draft v2a kappa 0.510,
draft v2b 0.464; the pilot prompt on the same items 0.15 to 0.18. v2b (a stricter wording of what a grounding
sentence is, and "decide briefly") was frozen: the agreement difference is within noise, and MiniMax-M3 failed on
34 % of attempts with v2b against 52 % with v2a, which mattered under the call cap. Both drafts are in
`experiments/epistemic_critic2.py` (`DRAFTS`); neither holds corpus text or a corpus example.

## Freeze and commands

One freeze, before any label of the fresh sample: 2026-12-06T06:48:01+0000, SHA-256 of `freeze.json`
`b0704a89a5e40ce3c738981c4a1a0c1bf8daa317c28de6fe72daef4936602947`, prompt version 2 (draft v2b) hash
`5a48839b2fd9ccfd67e3848c705281dbea66c406bae8ffc8b80eb88683371714`, code of commit `3c49463` (file hash
`cc6ae7ac…` in the freeze). It holds the prompt, both model ids, temperature 0, the derivation of the label, the
sample hash and its definition, the call caps, rules A and B word for word, the part-B procedure, the pilot's EP-23
plan unchanged, and the expected kappa with its reason. No second freeze.

All from the branch checkout, `nice -n 15`, 2 threads, 4 call workers, UTC 2026-12-06. `OUT` is
`/work/embed-write/output/epistemic-critic/r313-2/` (gitignored).

| Step | Command (`python -m experiments.epistemic_critic2 …`) | Time |
| --- | --- | --- |
| premise | `smoke --out OUT` (synthetic passage; both answered) | 06:36 |
| development | `develop --out OUT --pilot PILOT --draft v2a`, then `--draft v2b` | to 06:46:18 |
| sample | `sample --out OUT --pilot PILOT --anchor anchor-r313 --support support-r313 --converted epistemic-corpus-v2/converted --pairs experiments/data/epistemic_contrast/ep17 --pair-vectors epistemic-dims/ep17` | ended 06:47:55 |
| freeze | `freeze --out OUT` | 06:48:01 |
| label | `label --out OUT`, resumed once (10 calls) | 06:48:05 to 07:06:29 |
| part B | `intervene --out OUT` | 07:06:32 to 07:17:40 |
| report | `report --out OUT` (with the secondary reading) | ended 07:17:49 |

Peak memory: sample 92 MB, report 90 MB (stored vectors memory-mapped; only sampled rows read).

## Calls

2,057 of the 2,200 in all: smoke 2, development 506 (cap 600 with smoke), label 1,000 (cap 1,000: 400 deepseek,
600 MiniMax-M3; 238 failed attempts, all MiniMax-M3), part B 549 (cap 600; 335 MiniMax-M3 with 141 failed
attempts, 214 deepseek). deepseek-v4-flash answered every call. MiniMax-M3 failed on about 4 in 10 attempts,
mostly a reply with no usable content (its hidden reasoning appears to use up the fixed 1,024-token reply budget of
`trial_provider`) and some truncated replies; at most 3 attempts per call. It did not fail persistently (most
items were answered), so no stop was called and no model was swapped.

## What this does not show

- Two LLMs agreeing is not correctness; the agreed set keeps shared errors. No expert read any label.
- Part B shows that a critic's verdict depends on the units it names, not that the verdict is right.
- The sample inherits the population's tilt towards sentences with a citation mark and mark-using documents.
- The rubric was tuned on pilot items; one fresh run; two trial models, not the product critic.
- The 38 unanswered MiniMax-M3 items are not random by design: they are the ones its reasoning ran long on.

## Deviations and residuals

- **Rule A on 362, not 400 items.** The label cap (1,000) was reached with 38 MiniMax-M3 items unanswered; the cap
  is frozen, so they stay unanswered. With kappa 0.597 so close to 0.60, this matters: the reading is NOT YET on the
  items answered.
- **Part B call order.** Jobs ran MiniMax-M3's first; deepseek-v4-flash was not starved (all 214 answered) but
  MiniMax-M3 has 21 chosen items without an answer, all inside the cap.
- **MiniMax-M3 reply budget.** A fix (a larger reply budget in `trial_provider`, or a reasoning limit) is outside
  this row's scope; any further critic run with this model should take it first.
- No figure was computed before the freeze on the fresh sample. The development figures are tuned.
- The unit gate ran on commit `3c49463`; the commit after it adds only this record.
- Strong-model audit (D-023) is owed after this PR.
- Connection: `experiments/epistemic_critic2.py` is unwired by design, called by its own command line; row EP-43.
