# MV-137 · Do fewer dimensions carry our own roles: Step 2 results (D-166)

> **Status:** evaluated once, with the frozen commands; the independent D-023 audit comes next. LLM-built and provisional: the reference is two local readers agreeing, and no person checked a label. Not a pass of G-03 or of any other gate; no flag, gate or default changes.

**Result.** Both shortened vectors keep the role on both tasks. The smallest is D128, so `128` dimensions are the candidate size for the exemplar index (EX-01), named with G-03.5. "Keeps the role" means that the interval rules out a loss of `0.03` or more. It does not mean that nothing is lost.

- **Row and lane:** MV-137 of `docs/todo-09-corpus.md`, lane `R313/A647` (2026-12-20).
- **Frozen before any figure:** `docs/discovery/mv137-short-vectors-r313.md`, with the data, arms, rules and choices. No figure was looked at before `evaluate` had run, and nothing was fitted or evaluated again after it.
- **Population:** the `4,165` private sentences, in `24` documents, on whose role both readers of MV-134 agree. The axes also use the training documents' other sentences, out of `6,037` in all.
- **Intervals** are 95 %, from `2,000` draws of whole documents, with the predictions fixed. Readings are taken from unrounded values; the tables show four decimals.

| Arm | Vector |
| --- | --- |
| **C**, the baseline | all `1,024` numbers of BGE-M3 at length 1, the mean of the sentence's own document removed |
| **D256, D128** | the first `256` and `128` principal components of C, fitted in each fold on its training documents alone |

## Task 1: the role of a sentence

Figure: macro-F1 over nine roles, from position, length and the vector, over the held-out sentences of all five folds together.

| Arm | Macro-F1 | C | Arm minus C | Interval | Reading | Bar that gave it |
| --- | ---: | ---: | ---: | --- | --- | --- |
| D256 | `0.4620` | `0.4729` | `-0.0109` | `-0.0266` to `0.0070` | **keeps the role** | interval wholly above `-0.03` |
| D128 | `0.4830` | `0.4729` | `0.0101` | `-0.0161` to `0.0381` | **keeps the role** | interval wholly above `-0.03` |

- Every fit converged, so the bar for a fit that does not converge was not used.
- D256 passes narrowly: the lower end of its interval is `-0.0266`.
- D128 is above C, but its interval includes `0`, so no gain is shown.
- **A surprise:** the smaller arm has the higher figure. D128 holds the first half of D256's components, yet D256 is below C and D128 above it. The frozen run does not compare the two arms with each other, so this may be chance. A guess, not tested: with fewer columns the fit follows chance patterns in the training documents less.

## Task 2: examples with the same role

Figure: P@5, the share of the five nearest training sentences that have the sentence's role.

| Arm | P@5 | C | Arm minus C | Interval | Reading | Bar that gave it |
| --- | ---: | ---: | ---: | --- | --- | --- |
| D256 | `0.3903` | `0.3903` | `0.0000` | `-0.0027` to `0.0029` | **keeps the role** | interval wholly above `-0.03` |
| D128 | `0.3927` | `0.3903` | `0.0024` | `-0.0028` to `0.0078` | **keeps the role** | interval wholly above `-0.03` |

- Both intervals include `0`: neither a gain nor a loss is shown.
- In this task an arm differs from C by the cut alone.

## What the readings lead to

- In the row's words: "the smallest arm that keeps the role on both tasks is the candidate size for the exemplar index (EX-01) and is named with G-03.5". **That arm is D128.**
- "No other size without a new row."
- It is a candidate. This run does not build or change an index.

## Beside the readings, deciding nothing

No interval was computed for any figure in this part.

### The vectors alone

Macro-F1 in task 1.

| Arm | Vectors alone | With position and length |
| --- | ---: | ---: |
| C | `0.4593` | `0.4729` |
| D256 | `0.4593` | `0.4620` |
| D128 | `0.4766` | `0.4830` |

Without position and length, D256 equals C to four decimals and D128 is above it.

### Each role

F1 and recall are from task 1, P@5 from task 2.

F1:

| Role | Sentences | C | D256 | D128 |
| --- | ---: | ---: | ---: | ---: |
| other | 102 | `0.3636` | `0.3077` | `0.3378` |
| propose_or_recommend | 301 | `0.5781` | `0.5647` | `0.5617` |
| state_limitation_or_caveat | 313 | `0.5355` | `0.5201` | `0.5144` |
| compare_or_contrast | 161 | `0.3706` | `0.3382` | `0.3333` |
| define_or_classify | 161 | `0.3985` | `0.3852` | `0.4252` |
| describe_method_or_procedure | 311 | `0.3853` | `0.3772` | `0.4452` |
| report_finding_or_observation | 1,463 | `0.6573` | `0.6692` | `0.6878` |
| explain_mechanism_or_cause | 443 | `0.4634` | `0.4838` | `0.4963` |
| provide_background_or_context | 910 | `0.5037` | `0.5120` | `0.5447` |

Recall:

| Role | Sentences | C | D256 | D128 |
| --- | ---: | ---: | ---: | ---: |
| other | 102 | `0.2745` | `0.2353` | `0.2451` |
| propose_or_recommend | 301 | `0.5349` | `0.5150` | `0.5216` |
| state_limitation_or_caveat | 313 | `0.5304` | `0.4952` | `0.4856` |
| compare_or_contrast | 161 | `0.3292` | `0.2857` | `0.2609` |
| define_or_classify | 161 | `0.3354` | `0.3230` | `0.3354` |
| describe_method_or_procedure | 311 | `0.3698` | `0.3505` | `0.3987` |
| report_finding_or_observation | 1,463 | `0.6876` | `0.7245` | `0.7621` |
| explain_mechanism_or_cause | 443 | `0.4718` | `0.4537` | `0.4560` |
| provide_background_or_context | 910 | `0.5209` | `0.5374` | `0.5725` |

P@5:

| Role | Sentences | C | D256 | D128 |
| --- | ---: | ---: | ---: | ---: |
| other | 102 | `0.3059` | `0.3235` | `0.3275` |
| propose_or_recommend | 301 | `0.3508` | `0.3542` | `0.3621` |
| state_limitation_or_caveat | 313 | `0.4045` | `0.4013` | `0.3994` |
| compare_or_contrast | 161 | `0.0969` | `0.1031` | `0.1193` |
| define_or_classify | 161 | `0.2000` | `0.1851` | `0.1913` |
| describe_method_or_procedure | 311 | `0.2264` | `0.2296` | `0.2598` |
| report_finding_or_observation | 1,463 | `0.5398` | `0.5325` | `0.5310` |
| explain_mechanism_or_cause | 443 | `0.2916` | `0.3020` | `0.2921` |
| provide_background_or_context | 910 | `0.3571` | `0.3626` | `0.3637` |

- **The roles do not move together.** D128's F1 is above C's in five roles and below it in four: `other`, `propose_or_recommend`, `state_limitation_or_caveat` and `compare_or_contrast`. The largest fall is `-0.0373`, in `compare_or_contrast`, which has `161` sentences.
- D256's F1 is below C's in six roles.
- P@5 of `compare_or_contrast` is the lowest of the nine roles in every arm: `0.0969` with C.

### Each fold

| Fold | Sentences | Macro-F1: C | D256 | D128 | P@5: C | D256 | D128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 858 | `0.4875` | `0.4942` | `0.5194` | `0.3935` | `0.3914` | `0.3928` |
| 1 | 1,131 | `0.4808` | `0.4755` | `0.5349` | `0.4279` | `0.4306` | `0.4357` |
| 2 | 638 | `0.4745` | `0.4839` | `0.4896` | `0.3668` | `0.3693` | `0.3712` |
| 3 | 895 | `0.4851` | `0.4756` | `0.4395` | `0.4009` | `0.3966` | `0.3973` |
| 4 | 643 | `0.4180` | `0.3636` | `0.3924` | `0.3285` | `0.3303` | `0.3316` |

- In task 1 the folds differ: D128 minus C runs from `-0.0456` in fold 3 to `0.0541` in fold 1. D256 falls most in fold 4, by `0.0544`.
- In task 2 no fold differs from C by more than `0.0078`.

### Share of the variance

Of C's vectors of the fold's training documents.

| Fold held out | D256 | D128 |
| --- | ---: | ---: |
| 0 | `0.8695` | `0.6804` |
| 1 | `0.8735` | `0.6867` |
| 2 | `0.8674` | `0.6772` |
| 3 | `0.8686` | `0.6787` |
| 4 | `0.8705` | `0.6816` |

### Bytes of an index

Bare `float32` vectors of all `6,037` sentences. A shortened index also needs its axes and their mean, once.

| Arm | One vector | All vectors | Axes and mean |
| --- | ---: | ---: | ---: |
| C | `4,096` | `24,727,552` | `0` |
| D256 | `1,024` | `6,181,888` | `1,052,672` |
| D128 | `512` | `3,090,944` | `528,384` |

### BM-08's public abstracts, apart and not pooled

On CSAbstruct, with labels by crowd annotators, BM-08 read "keeps the role" for both arms on both tasks too. Arm minus C was `0.0154` and `-0.0063` for D256, `0.0117` and `0.0014` for D128 (task 1, then task 2). That is another population, another set of roles and another reference.

## Limits

- **No label was checked by a person.** Agreement with two local readers is not correctness, and only sentences on which they agree are read.
- **`24` private documents and one frozen encoder.** Nothing here speaks for other documents, encoders or sizes.
- **Task 1 does not isolate the cut.** Standardising every column also whitens the kept components, and the penalty of the fit then weighs them differently. Task 2 does isolate it.
- **Task 1's last decimals depend on where the fit stops.** A few sentences have two roles with almost equal scores. The audit's stricter fit gives D256 minus C `-0.0103` (`-0.0262` to `0.0078`) and D128 minus C `0.0100` (`-0.0162` to `0.0380`), with the same readings.
- A near neighbour has the same role or not; whether it is a good example for a writer was not measured.
- `2` of the read sentences have a training sentence with the identical text in their pool. Near copies were not counted.

## Run facts

The two frozen commands of step 2 ran once each, in order. Before them the freeze check ran as a premise check, and after them again with the flag it needs once the results exist. Every exit code was 0 and nothing was interrupted.

| Step | Start (UTC, 2026-12-20) | Lease | Time with the lease |
| --- | --- | --- | --- |
| `verify-freeze`, as a premise check | 16:44:37 | `6017fd425a` | 5 s |
| `verify-freeze`, step 2 | 16:49:13 | `c18358c064` | 2 s |
| `evaluate` | 16:49:38 | `2028a4505a` | 31 s |
| `verify-freeze --allow-step2`, after | 16:52:01 | `41f2bf1c43` | 2 s |

- **Commit:** steps 2 to 4 ran on `1b06990d`, the pinned base `ee73fbaa` with the four minor points of the step 1 review added. Module, run record and private freeze are unchanged.
- **Environment:** CPU, thread cap 4, numpy `2.5.5`. Nothing was encoded and no model was loaded.
- No vector counted as zero in any arm.

sha256 of the private outputs in `output/moves/mv137-r313/`:

- `results.json`: `cbbf3dd8fae5cc9c326772cb9c7b01bf79bd208d91de138c8457dfcda7da2087`
- `freeze.json`, unchanged: `103f938488820f502306a6bbc19ef1cb82a37c00bf53d3c66236f86ceb3542f2`
