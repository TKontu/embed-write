# BM-09 · Late chunking with the place in the abstract held equal: Step 2 results (D-160)

> **Status:** evaluated once, with the frozen commands. The independent D-023 audit confirms the reading (PR #1704). A component check: no gate, no flag, no default, nothing about our own reports. The reference is the crowd annotators of CSAbstruct; no expert of this project judged anything.

**Result.** With every example taken from the same fifth of its abstract, late chunking (L') is **no better at the same place** than the sentence alone (S'): P@5 `0.5397` against `0.5621`. The whole interval of the difference is under `0`, so here late chunking is worse. By the row, it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason.

- **Row and lane:** BM-09 of `docs/todo-08-evaluation.md`, lane `R313/A631` (2026-12-20), run from the merged freeze `d1972e1d`.
- **Frozen before any figure:** `docs/discovery/public-place-r313.md`, with the data, arms, rules and choices. No figure under the control was looked at before `evaluate` had run, and nothing was evaluated again after it.
- **Population:** CSAbstruct `dev` and `test` together, `3,375` sentences in `521` abstracts. The pool of examples is `11,099` sentences of `train`.
- **Figure:** P@5, the share of the five nearest pool sentences by cosine that have the sentence's role.
- **Intervals** are 95 %, from `2,000` draws of whole read abstracts, with the neighbours fixed. The reading is taken from unrounded values; the tables show four decimals.

| Arm | Vectors |
| --- | --- |
| S | the sentence alone, its first token |
| L | late chunking: the whole abstract encoded once, then the mean over the sentence's tokens |
| M | the sentence alone, the mean over its tokens, as L |

S, L and M take their neighbours from the whole pool. **S', L' and M'** take them only from the same fifth of their abstract, "S tenth" and "L tenth" only from the same tenth.

## The reading

Reference: the labels of the crowd annotators of CSAbstruct.

| L' | S' | L' minus S' | Interval | Reading |
| ---: | ---: | ---: | --- | --- |
| `0.5397` | `0.5621` | `-0.0224` | `-0.0310` to `-0.0132` | **no better at the same place** |

| Reading | Rule |
| --- | --- |
| better also at the same place | a difference of at least `0.03` and an interval above `0` |
| no better at the same place | a difference under `0.01` |
| not decided | otherwise |

- "No better" comes from the difference alone. The interval leaves nothing more open: its upper end is under `0`.
- **A surprise:** late chunking does not only lose its gain, it falls below the sentence alone. With the whole pool L is above S by `0.0349` (BM-07).
- This fits the view that BM-07's gain came from place. It does not prove it: the pool under the control is also smaller and holds other shares of the roles.

## What the reading leads to

- Late chunking leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason.
- No flag, gate or default changes.

## Beside the reading, deciding nothing

### Differences

The reading, L' minus S', compares arms inside one pool. S' minus S, L' minus L and S' minus L compare two pools: the smaller pool can by itself raise or lower P@5, so they do not compare the vectors alone.

| Difference | What it compares | Pools | P@5 | Interval |
| --- | --- | --- | ---: | --- |
| S' minus S | the sentence alone: same fifth against whole pool | two pools | `0.0877` | `0.0768` to `0.0989` |
| L' minus L | late chunking: same fifth against whole pool | two pools | `0.0304` | `0.0226` to `0.0381` |
| S' minus L | a filter on the place without late chunking, against late chunking without the filter | two pools | `0.0528` | `0.0426` to `0.0630` |
| L' minus M' | the context, same pooling | one pool, the same fifth | `-0.0014` | `-0.0103` to `0.0074` |
| M' minus S' | the pooling, no context | one pool, the same fifth | `-0.0210` | `-0.0280` to `-0.0139` |
| L tenth minus S tenth | late chunking against the sentence alone, with a finer cut | one pool, the same tenth | `-0.0319` | `-0.0407` to `-0.0227` |

- **A filter on the place alone:** S' is above L by `0.0528`. So the filter without late chunking gives a higher P@5 than late chunking without the filter. These are two pools.
- **Context and pooling apart:** inside the same fifth the context shows no gain, as the interval of L' minus M' includes `0`. The pooling lowers P@5, and the whole interval of M' minus S' is under `0`. With the whole pool, BM-07 gave `0.0737` for the context (L minus M) and `-0.0388` for the pooling (M minus S).
- **The finer cut:** inside the same tenth L is below S by `0.0319`. The tenths show how the difference moves when the cut is finer, not whether place is gone: some place is left there too, and the pool is smaller again.

### Place and a random draw

The random draw is the exact expectation for five sentences drawn from the same pool, without an interval. Relative place runs from `0` for the first sentence to under `1` for the last.

| Arm | Neighbours from | P@5 | A random draw from the same pool | Mean distance in relative place | Neighbours in the same fifth |
| --- | --- | ---: | ---: | ---: | ---: |
| S | the whole pool | `0.4744` | `0.2658` | `0.2257` | `0.3478` |
| L | the whole pool | `0.5093` | `0.2658` | `0.1302` | `0.5224` |
| M | the whole pool | `0.4356` | `0.2658` | `0.2442` | `0.3198` |
| S' | the same fifth | `0.5621` | `0.4548` | `0.0575` | all |
| L' | the same fifth | `0.5397` | `0.4548` | `0.0486` | all |
| M' | the same fifth | `0.5411` | `0.4548` | `0.0571` | all |
| S tenth | the same tenth | `0.5657` | `0.4648` | `0.0248` | all |
| L tenth | the same tenth | `0.5338` | `0.4648` | `0.0239` | all |

- Holding the place raises the random draw from `0.2658` to `0.4548`: place alone says much about the role.
- S' is above the random draw of its pool by `0.1073`, L' by `0.0849`.
- Inside the same fifth, the neighbours of L' still stand nearer in place than those of S': `0.0486` against `0.0575`. Some place is left inside a fifth, and L' is not better with it.
- Inside the same tenth the mean distance is not zero either: `0.0239` for L and `0.0248` for S.

### Each role

P@5; no interval was computed for these figures.

| Role | Sentences | S | L | M | S' | L' | M' | S tenth | L tenth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| background | 1,174 | `0.5814` | `0.6169` | `0.5307` | `0.6831` | `0.6349` | `0.6620` | `0.6927` | `0.6210` |
| objective | 399 | `0.3213` | `0.2792` | `0.2697` | `0.3348` | `0.2942` | `0.2802` | `0.3263` | `0.2887` |
| method | 1,045 | `0.3994` | `0.4555` | `0.4004` | `0.4842` | `0.5014` | `0.4815` | `0.4905` | `0.5001` |
| result | 629 | `0.4652` | `0.5475` | `0.3975` | `0.6127` | `0.5984` | `0.5908` | `0.6134` | `0.6019` |
| other | 128 | `0.6281` | `0.4922` | `0.5563` | `0.5484` | `0.4562` | `0.4875` | `0.5266` | `0.4391` |

The same for a random draw:

| Role | Whole pool | Same fifth | Same tenth |
| --- | ---: | ---: | ---: |
| background | `0.3198` | `0.5857` | `0.5988` |
| objective | `0.1183` | `0.1396` | `0.1421` |
| method | `0.3214` | `0.4495` | `0.4601` |
| result | `0.2153` | `0.5017` | `0.5114` |
| other | `0.0251` | `0.0501` | `0.0511` |

- L' is below S' in every role but method, where it is above by `0.0172`.
- **A surprise:** holding the place lowers P@5 for the role "other" in S, L and M, and raises it for every other role. A random draw gains in "other" too. The role has `128` read sentences. A guess, not tested: sentences of this role resemble each other wherever they stand, so the filter removes good examples.
- S' and L' are above the random draw of their pool in every role.

### `dev` and `test` apart

P@5:

| Split | S | L | M | S' | L' | M' | S tenth | L tenth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | `0.4443` | `0.4858` | `0.4109` | `0.5303` | `0.5213` | `0.5178` | `0.5377` | `0.5136` |
| test | `0.5196` | `0.5447` | `0.4728` | `0.6099` | `0.5674` | `0.5761` | `0.6077` | `0.5641` |

The same for a random draw:

| Split | Whole pool | Same fifth | Same tenth |
| --- | ---: | ---: | ---: |
| dev | `0.2652` | `0.4490` | `0.4583` |
| test | `0.2669` | `0.4636` | `0.4746` |

The differences:

| Difference | `dev` | Interval | `test` | Interval |
| --- | ---: | --- | ---: | --- |
| L' minus S' | `-0.0090` | `-0.0204` to `0.0026` | `-0.0426` | `-0.0560` to `-0.0292` |
| S' minus S | `0.0860` | `0.0722` to `0.1004` | `0.0903` | `0.0728` to `0.1074` |
| L' minus L | `0.0355` | `0.0257` to `0.0457` | `0.0227` | `0.0102` to `0.0348` |
| S' minus L | `0.0445` | `0.0310` to `0.0572` | `0.0652` | `0.0493` to `0.0807` |
| L' minus M' | `0.0036` | `-0.0075` to `0.0146` | `-0.0087` | `-0.0229` to `0.0050` |
| M' minus S' | `-0.0125` | `-0.0218` to `-0.0031` | `-0.0338` | `-0.0440` to `-0.0236` |
| L tenth minus S tenth | `-0.0241` | `-0.0362` to `-0.0117` | `-0.0436` | `-0.0579` to `-0.0288` |

- L' is below S' in both splits. The fall is mostly in `test`; on `dev` alone it is `-0.0090`, and its interval includes `0`.
- The reading is taken on both splits together.

### Roles in the pool

Pool sentences in each fifth, by role:

| Fifth | background | objective | method | result | other |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,188 | 364 | 203 | 22 | 27 |
| 2 | 924 | 428 | 775 | 108 | 14 |
| 3 | 291 | 305 | 1,305 | 299 | 21 |
| 4 | 111 | 162 | 1,034 | 866 | 71 |
| 5 | 36 | 54 | 250 | 1,095 | 146 |

The counts for the tenths are in `results.json`.

### S, L and M against BM-07

P@5, also for each role and split, and the share in the same fifth equal BM-07's figures: `27` compared, largest difference `0`. The freeze allows `1e-9`. The counts of zero vectors are equal too.

## Limits

- Abstracts are short and are not reports; five coarse roles; crowd labels.
- One dataset, public since 2019, read by BM-04 to BM-08 before. BM-07's figures were known when the row was written.
- A fifth is coarse, so some place is left inside it. The tenths show how the difference moves when the cut is finer; some place is left there too. They decide nothing.
- With the place equal, a gain may still come from the roles of the sentences around. No gain was found here.
- A smaller pool can lower or raise P@5 for every arm, so the reading compares arms inside one pool only.
- A gain that shrinks to between `0.01` and `0.03` would have read "not decided".
- One encoder, frozen.

## Run facts

Every command ended with exit code 0. `evaluate` ran once.

| Step | Lease | Time with the lease |
| --- | --- | --- |
| `verify-freeze`, as a premise | `11513cf2dd` | 3 s |
| `verify-freeze`, after the wording change in the freeze record | `ecfb8ea1fc` | 3 s |
| `evaluate` | `a6a3235d2c` | 22 s |
| `verify-freeze --allow-step2-outputs`, after | `8e2f996a2d` | 3 s |

- **Evaluation:** CPU, thread cap 4, Python `3.12.3`, numpy `2.5.5` with OpenBLAS `0.3.34.237.2`. The results file stores the numpy version and the thread cap; the other two were read from the same interpreter after the run.
- **Vectors:** BM-07's run `3057a2d05833410c9bdc1a14874fef1c`. Nothing was encoded and no llama-swap model was loaded, so there was nothing to unload.
- No vector had length zero in any arm, and no draw was left out of any interval.

sha256 of the private outputs in `output/public/csabstruct/bm09/`:

- `results.json`: `40da649df49d9571a35bbb3228b8cf4b317b76c432f3427cb73f097bb19e451f`
- `freeze.json`, unchanged: `60762b39ce7fe4e309e87b6f6a48f23c0566732facfe53525ec105fc91dafced`
