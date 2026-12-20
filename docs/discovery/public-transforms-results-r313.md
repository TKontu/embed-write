# BM-08 · Whitening and fewer dimensions on sentence roles that people labelled: Step 2 results (D-158)

> **Status:** evaluated once, with the frozen commands. The independent D-023 audit confirms all ten readings (PR #1699). A component check: no gate, no flag, no default, nothing about our own reports. The reference is the crowd annotators of CSAbstruct; no expert of this project judged anything.

**Result.** Whitening (W) and removing the top two directions (T) are no better than the plain vector on either task; both lower both figures. All three shortened vectors keep the role on both tasks. By the row, W and T leave the list of G-03.2 for BGE-M3 unless a decision gives a new reason, and D128, the smallest, is named with G-03.5 as a candidate for a smaller index.

- **Row and lane:** BM-08 of `docs/todo-08-evaluation.md`, lane `R313/A621` (2026-12-20), run from the merged freeze `ccfcbf4c`.
- **Frozen before any figure:** `docs/discovery/public-transforms-r313.md`, with the data, arms, rules and choices. No figure, variance or direction was looked at before `evaluate` had run, and nothing was fitted or evaluated again after it.
- **Population:** CSAbstruct `dev` and `test` together, `3,375` sentences in `521` abstracts. Every transform, fit and example comes from `train`. Intervals are 95 %, from `2,000` draws of whole read abstracts. Readings are taken from unrounded values; the tables show four decimals.

| Arm | What happens to the vector of `1,024` numbers |
| --- | --- |
| **C**, the baseline | BM-07's arm S as it stands: length 1, the mean of its own abstract removed |
| **W** | ZCA whitening of C, `eps` `1e-6` |
| **T** | all-but-the-top: the mean and the first `2` principal directions removed from C |
| **D512, D256, D128** | the first `512`, `256`, `128` principal components of C |

## Task 1: the role of a sentence

Figure: macro-F1 over the five labels, from position, length and the vector. Reference: the labels of the crowd annotators of CSAbstruct.

| Arm | Macro-F1 | C | Arm minus C | Interval | Reading |
| --- | ---: | ---: | ---: | --- | --- |
| W | `0.6166` | `0.6329` | `-0.0163` | `-0.0276` to `-0.0057` | **no better than the plain vector** |
| T | `0.6200` | `0.6329` | `-0.0129` | `-0.0229` to `-0.0028` | **no better than the plain vector** |
| D512 | `0.6314` | `0.6329` | `-0.0015` | `-0.0098` to `0.0066` | **keeps the role** |
| D256 | `0.6483` | `0.6329` | `0.0154` | `0.0038` to `0.0271` | **keeps the role** |
| D128 | `0.6446` | `0.6329` | `0.0117` | `-0.0011` to `0.0256` | **keeps the role** |

- The whole intervals of W and T are under `0`: both transforms lower the figure.
- **A surprise:** D256 is above C by `0.0154`, and its whole interval is above `0`. D128 is above C too, but its interval includes `0`. The row has no reading for a gain of a D, so this decides nothing. A guess, not tested: with fewer columns the fit follows chance patterns in `train` less.
- In this task a D differs from C by two things: the cut, and the whitening that standardising every column brings to principal components. They were not measured apart.
- Every fit converged.

## Task 2: examples with the same role

Figure: P@5, the share of the five nearest `train` sentences that have the sentence's role. The pool holds `11,099` sentences. Reference: the same labels. The last column is the share of the five neighbours in the same fifth of their abstract; for C it is `0.3478`.

| Arm | P@5 | C | Arm minus C | Interval | Reading | Neighbours in the same fifth |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| W | `0.4071` | `0.4744` | `-0.0674` | `-0.0777` to `-0.0571` | **no better than the plain vector** | `0.2882` |
| T | `0.4543` | `0.4744` | `-0.0201` | `-0.0262` to `-0.0137` | **no better than the plain vector** | `0.3317` |
| D512 | `0.4731` | `0.4744` | `-0.0014` | `-0.0031` to `0.0003` | **keeps the role** | `0.3487` |
| D256 | `0.4681` | `0.4744` | `-0.0063` | `-0.0105` to `-0.0022` | **keeps the role** | `0.3447` |
| D128 | `0.4758` | `0.4744` | `0.0014` | `-0.0048` to `0.0074` | **keeps the role** | `0.3458` |

- The whole intervals of W and T are under `0` here too. W loses most: `0.0674`.
- D256 keeps the role by the bar, but its whole interval is under `0`: a small loss is shown.
- D128 is above C by `0.0014`, and its interval includes `0`, so no gain is shown. This task has no correction for position, so a gain here may be position. D128's share of neighbours in the same fifth is `0.3458`, not above C's.
- In this task a D differs from C by the cut alone.

**Bars, both tasks:**

| Arms | Reading | Rule |
| --- | --- | --- |
| W, T | better than the plain vector | a difference of at least `0.03` and an interval above `0` |
| W, T | no better than the plain vector | a difference under `0.01` |
| D512, D256, D128 | keeps the role | the interval lies wholly above `-0.03` |
| D512, D256, D128 | loses the role | a difference of `-0.03` or lower and an interval below `0` |
| all | not decided | otherwise; in task 1 also when the fit of the arm or of C did not converge |

- "No better" comes from the difference alone. For W and T the intervals leave nothing more open: every upper end is under `0`.
- "Keeps the role" means that a loss of `0.03` or more is ruled out by the interval. It does not mean that nothing is lost.

## What the readings lead to

- **W, no better on both:** it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason.
- **T, no better on both:** the same.
- **D128, the smallest that keeps the role on both:** it is named with G-03.5 as a candidate for a smaller index.
- No other `eps`, number of directions or dimensions without a new row. No flag, gate or default changes.

## Beside the readings, deciding nothing

### Share of the variance

Of the `11,333` centred `train` vectors.

| Directions | Share of the variance |
| --- | ---: |
| The `2` that T removes | `0.0528` |
| The first `512`, kept by D512 | `0.9773` |
| The first `256`, kept by D256 | `0.8563` |
| The first `128`, kept by D128 | `0.6659` |

### The vectors alone

| Arm | Macro-F1: vectors alone | with position and length | Kappa: vectors alone | with position and length |
| --- | ---: | ---: | ---: | ---: |
| C | `0.5794` | `0.6329` | `0.4419` | `0.5398` |
| W | `0.5695` | `0.6166` | `0.4248` | `0.5215` |
| T | `0.5305` | `0.6200` | `0.3700` | `0.5257` |
| D512 | `0.5844` | `0.6314` | `0.4480` | `0.5427` |
| D256 | `0.5852` | `0.6483` | `0.4504` | `0.5632` |
| D128 | `0.5908` | `0.6446` | `0.4565` | `0.5636` |

Position and length alone give macro-F1 `0.4269` and kappa `0.4629`. Without them W and T are under C, and each D is above it. No interval was computed for these figures.

### Each role

F1 and recall are from task 1, P@5 from task 2. No interval was computed for these figures.

F1:

| Role | Sentences | C | W | T | D512 | D256 | D128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| background | 1,174 | `0.7717` | `0.7647` | `0.7541` | `0.7733` | `0.7824` | `0.7820` |
| objective | 399 | `0.3964` | `0.3771` | `0.3575` | `0.3811` | `0.4194` | `0.3880` |
| method | 1,045 | `0.6334` | `0.6200` | `0.6326` | `0.6399` | `0.6524` | `0.6576` |
| result | 629 | `0.6682` | `0.6515` | `0.6677` | `0.6707` | `0.6888` | `0.6965` |
| other | 128 | `0.6948` | `0.6698` | `0.6884` | `0.6919` | `0.6986` | `0.6990` |

Recall:

| Role | Sentences | C | W | T | D512 | D256 | D128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| background | 1,174 | `0.7658` | `0.7530` | `0.7521` | `0.7683` | `0.7811` | `0.7836` |
| objective | 399 | `0.3283` | `0.3308` | `0.2907` | `0.3033` | `0.3258` | `0.2907` |
| method | 1,045 | `0.6737` | `0.6526` | `0.6746` | `0.6852` | `0.7024` | `0.7158` |
| result | 629 | `0.7027` | `0.6852` | `0.6979` | `0.7107` | `0.7266` | `0.7297` |
| other | 128 | `0.5781` | `0.5625` | `0.5781` | `0.5703` | `0.5703` | `0.5625` |

P@5:

| Role | Sentences | C | W | T | D512 | D256 | D128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| background | 1,174 | `0.5814` | `0.4840` | `0.5346` | `0.5792` | `0.5693` | `0.5761` |
| objective | 399 | `0.3213` | `0.2216` | `0.3078` | `0.3193` | `0.3213` | `0.3248` |
| method | 1,045 | `0.3994` | `0.4044` | `0.3973` | `0.3985` | `0.3969` | `0.4077` |
| result | 629 | `0.4652` | `0.3714` | `0.4684` | `0.4658` | `0.4614` | `0.4687` |
| other | 128 | `0.6281` | `0.4766` | `0.5719` | `0.6234` | `0.6125` | `0.6172` |

- W and T lower F1 in every role.
- W lowers P@5 in every role but method, T in every role but result.
- D128's F1 is above C's in every role but objective.
- A gain in P@5 may be position. The same fifth was measured over all roles together, not for each.

### `dev` and `test` apart

| Split | Arm | Macro-F1 | Kappa | P@5 |
| --- | --- | ---: | ---: | ---: |
| dev | C | `0.5965` | `0.4898` | `0.4443` |
| dev | W | `0.5729` | `0.4645` | `0.3864` |
| dev | T | `0.5862` | `0.4783` | `0.4269` |
| dev | D512 | `0.5956` | `0.4922` | `0.4441` |
| dev | D256 | `0.6181` | `0.5212` | `0.4410` |
| dev | D128 | `0.6106` | `0.5159` | `0.4470` |
| test | C | `0.6872` | `0.6147` | `0.5196` |
| test | W | `0.6815` | `0.6069` | `0.4381` |
| test | T | `0.6705` | `0.5969` | `0.4955` |
| test | D512 | `0.6849` | `0.6183` | `0.5165` |
| test | D256 | `0.6931` | `0.6259` | `0.5090` |
| test | D128 | `0.6957` | `0.6351` | `0.5191` |

| Split | Difference | Macro-F1 | Interval | P@5 | Interval |
| --- | --- | ---: | --- | ---: | --- |
| dev | W minus C | `-0.0236` | `-0.0391` to `-0.0082` | `-0.0579` | `-0.0708` to `-0.0441` |
| dev | T minus C | `-0.0103` | `-0.0240` to `0.0025` | `-0.0174` | `-0.0249` to `-0.0096` |
| dev | D512 minus C | `-0.0009` | `-0.0108` to `0.0089` | `-0.0002` | `-0.0024` to `0.0019` |
| dev | D256 minus C | `0.0216` | `0.0054` to `0.0372` | `-0.0034` | `-0.0089` to `0.0018` |
| dev | D128 minus C | `0.0142` | `-0.0040` to `0.0317` | `0.0027` | `-0.0052` to `0.0105` |
| test | W minus C | `-0.0057` | `-0.0223` to `0.0115` | `-0.0815` | `-0.0972` to `-0.0653` |
| test | T minus C | `-0.0167` | `-0.0330` to `0.0002` | `-0.0242` | `-0.0349` to `-0.0136` |
| test | D512 minus C | `-0.0023` | `-0.0160` to `0.0112` | `-0.0031` | `-0.0059` to `-0.0005` |
| test | D256 minus C | `0.0059` | `-0.0111` to `0.0240` | `-0.0107` | `-0.0171` to `-0.0042` |
| test | D128 minus C | `0.0085` | `-0.0111` to `0.0300` | `-0.0006` | `-0.0099` to `0.0093` |

- D256's gain in macro-F1 is mostly in `dev`. On `test` alone it is `0.0059`, and its interval includes `0`.
- W's fall in macro-F1 is mostly in `dev` too: on `test` alone it is `-0.0057`, and its interval includes `0`. T's interval includes `0` in each split alone. In P@5 the whole intervals of W and T are under `0` in both splits.
- Every interval of a D lies above `-0.03` in each split too. The readings are taken on both splits together.
- A gain in P@5 may be position. The same fifth was measured on both splits together only.

### C against BM-07's S

Every figure of C equals BM-07's S; the largest difference is `5.6e-17`, and the freeze allows `1e-9`. BM-07's result had been audited and merged before this run (PR #1696).

## Limits

- Abstracts are short and are not reports; five coarse roles; crowd labels.
- One dataset, public since 2019, read by BM-04 to BM-07 before, so a small gain is weak evidence.
- Task 1 standardises every column, so whitening can change it only through the penalty.
- For a D the same standardising whitens the kept components. So in task 1 a D differs from C by the cut and by that whitening's effect through the penalty; in task 2 by the cut alone.
- Task 2 has no correction for position.
- One encoder, frozen.
- The dimensions are principal components, because BGE-M3 is not known to be trained for cutting.

## Run facts

Each command ran once with exit code 0; none was interrupted. The last is the freeze check again, with the flag it needs once step 2 outputs exist.

| Step | Lease | Time with the lease |
| --- | --- | --- |
| `verify-freeze`, before | `e16c8bd404` | 3 s |
| `evaluate` | `3e777a279c` | 37 s |
| `verify-freeze --allow-step2-outputs`, after | `a6cfc4593b` | 3 s |

- **Evaluation:** CPU, thread cap 4, Python `3.12.3`, numpy `2.5.5` with OpenBLAS `0.3.34.237.2`. The results file stores the numpy version and the thread cap; the other two were read from the same interpreter after the run.
- **Vectors:** BM-07's run `3057a2d05833410c9bdc1a14874fef1c`. Nothing was encoded and no llama-swap model was loaded, so there was nothing to unload.
- No vector had length zero in any arm, and no draw was left out of any interval.

sha256 of the private outputs in `output/public/csabstruct/bm08/`:

- `results.json`: `3dc0e62025dd27f418e5b1e24fe45cab7857b6a77417ebfcbf29815e7d673696`
- `freeze.json`, unchanged: `ecb345243ebd4fa9eb5352e3a763b6d14fbfc3ac4649813b6923f20bb996d08e`
