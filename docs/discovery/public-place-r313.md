# BM-09 · Late chunking with the place in the abstract held equal: Step 1 freeze (D-160, D-034)

> **Status:** frozen before any neighbour of a dataset sentence was computed, with or without the control. A component check: no gate, no flag, no default, nothing about our own reports. No expert of this project judged anything; the labels are the dataset's crowd labels.

- **Row and lane:** BM-09 of `docs/todo-08-evaluation.md`, lane `R313/A625` (2026-12-20), under D-160.
- **Module:** `experiments/public_place.py` with `count`, `freeze`, `verify-freeze`, `evaluate`. Caller: its command line; unwired by design (D-160). No command uses the network, a card, an encoder or a fit.
- **Run record:** `experiments/preregistration/public_place.json`, the freeze with its sha256. It counts as confirmed when this PR is reviewed and merged: `evaluate` refuses until the record stands byte for byte on `origin/main`.
- **Results of BM-07 and BM-08:** their `results.json` were not opened in this step. BM-07's was hashed. Its figures quoted here come from its record.

## Question

Late chunking (L) finds better examples than the sentence alone (S). Is that still so when every example has to come from the same place in its abstract?

## Why BM-07 leaves it open

| BM-07, five nearest sentences | S | L |
| --- | ---: | ---: |
| P@5 | `0.4744` | `0.5093` |
| Share of the neighbours in the same fifth of their abstract | `0.3478` | `0.5224` |

- The gain is `0.0349` (`0.0231` to `0.0478`), just over the bar of `0.03`.
- L's neighbours stand at the same place far more often, and place alone says much about the role. BM-07 had no correction for place in this task.
- If the gain is place, a filter on the place does the same without a second way of encoding.

## Data and vectors

CSAbstruct exactly as BM-07 uses it. No sentence of it is in this repository.

| | Abstracts | Sentences |
| --- | ---: | ---: |
| `train`: the pool of examples | 1,668 | 11,333 |
| `dev` and `test`: read together | 521 | 3,375 |

- `234` train sentences with the text of a read sentence leave the pool, so `11,099` remain.
- The vectors are BM-07's stored arms S, L and M, each `14,708` of `1,024` dimensions, from its finished run. Pinned by sha256: the files that hold them, the run's `done.json`, BM-07's freeze and its results.

Sentences in each fifth, from the first to the last:

| Fifth | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 2,853 | 2,286 | 2,252 | 2,286 | 1,656 |
| Pool | 2,804 | 2,249 | 2,221 | 2,244 | 1,581 |
| Read | 858 | 679 | 672 | 679 | 487 |

Sentences in each tenth:

| Tenth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pool | 1,640 | 1,164 | 1,287 | 962 | 903 | 1,318 | 1,216 | 1,028 | 1,386 | 195 |
| Read | 521 | 337 | 396 | 283 | 282 | 390 | 379 | 300 | 433 | 54 |

The last tenth is small because only an abstract of ten or more sentences reaches it.

## Arms

| Written | Vectors | Where the neighbours may come from |
| --- | --- | --- |
| S, L, M | the sentence alone; late chunking; the sentence alone, pooled as L | the whole pool, as BM-07 |
| **S', L'**, M' | the same | the same fifth of their abstract |
| S tenth, L tenth | the same | the same tenth |

Each vector is scaled to length 1, has the mean of its own abstract removed, and is scaled again, as in BM-07. The pool is the same for every arm.

## Rules of the row (unchanged)

**Figure:** P@5, the share of the five nearest pool sentences by cosine that have the sentence's role.

| Reading, L' minus S', unrounded | Rule | What follows |
| --- | --- | --- |
| better also at the same place | at least `0.03`, and its interval above `0` | late chunking is measured first, for examples only, on our own roles once the scheme is frozen, and is named to the operator with G-03 |
| no better at the same place | under `0.01` | it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason |
| not decided | otherwise | it stays undecided; no other control, length or pooling without a new row |

Intervals are 95 %, from `2,000` draws of whole read abstracts, the same draws for every arm, with the neighbours fixed. A difference or interval end that is not a finite number refuses instead of giving a reading.

**Beside, deciding nothing:**

- S, L and M with the whole pool, which must equal BM-07's figures.
- With intervals: S' minus S, L' minus L, S' minus L, L' minus M', M' minus S', and L minus S inside the same tenth.
- The P@5 of a random draw from the same pool.
- For each arm: the mean distance in relative place to its neighbours, each role, and `dev` and `test` apart.

## What the row left open, fixed here

| Point | Choice |
| --- | --- |
| Draws | Seed `91000108`, the next after BM-08's; `dev` then `test` |
| Tenth | The fifth's rule with ten parts: `min(9, floor(10 i / n))`, `i` from 0 |
| Relative place | `i / n`, the number that the fifth cuts: `0` for the first sentence, under `1` for the last. The distance is the mean absolute difference over all neighbours of all read sentences |
| An abstract of one sentence | First fifth, first tenth, place `0`; its centred vector is zero. The dataset has none |
| A vector that is zero after centring (shorter than `1e-5`, as BM-07) | Its cosines are `0`, so its neighbours are the first five sentences of its part of the pool. Counted for each arm |
| A part of the pool with fewer than five sentences | Fifths: `freeze` refuses. Tenths: no figure with that pool is given, and nothing else changes. Neither occurs: the smallest parts hold `1,581` and `195` |
| Random draw | The exact expectation for five sentences drawn without return: the share of the read sentence's part of the pool that has its role, averaged over the read sentences. No simulation, no interval. Given for the whole pool, the fifths and the tenths |
| S, L and M against BM-07 | P@5 (also for each role, and for `dev` and `test` apart), the share in the same fifth and the count of zero vectors, each within `1e-9`. Otherwise `evaluate` refuses before any neighbour under the control is computed, and writes nothing |
| Threads | `4`, the cap in BM-07's frozen command. `evaluate` refuses another cap or another numpy than `2.5.5` |

`evaluate` also writes how many sentences of each role each part of the pool holds. `freeze` does not count them.

## Reuse

By import, with every module unchanged:

- **BM-07:** the loader of its vectors with its guards. It reads and checks all four arms; P is then left aside.
- **BM-06:** pool, scaling, neighbours and ties, P@5, bars and the order of the readings (this row's words are put on them), run files and guards.
- **BM-04:** centring and draws.
- **BM-08:** paths, the check of numpy and threads, the comparison with BM-07's figures.

The held search calls BM-06's `neighbours` once for each part, on that part alone. The whole pool is the case of one part, so S, L and M go through the same call as in BM-07. The body of `evaluate` and the freeze are written again in BM-08's form, because BM-08's are bound to its arms.

## Limits

- Abstracts are short and are not reports; five coarse roles; crowd labels.
- One dataset, public since 2019, read by BM-04 to BM-08 before. BM-07's figures were known when the row was written.
- A fifth is coarse, so some place is left inside it. The tenths show how the difference moves when the cut is finer; some place is left there too. They decide nothing.
- With the place equal, a gain may still come from the roles of the sentences around.
- A smaller pool can lower or raise P@5 for every arm, so the reading compares arms inside one pool only. S' minus S, L' minus L and S' minus L compare two pools.
- A gain that shrinks to between `0.01` and `0.03` reads "not decided".
- One encoder, frozen.

## Step 2

It waits for the independent review and merge of this PR. If a pinned module or a file of BM-07 changes before then, `verify-freeze` refuses; a changed module is met by running from the pinned tree (D-123 item 1).

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 2 min | 1.4 s here |
| `evaluate` | `cpu:4` | 3 min | 16 s and 1.01 GB at the peak on random vectors of full size, the files read by BM-07's loader |

```sh
# run from a checkout that holds the merged freeze (D-123 item 1), after: git fetch origin main
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write BM-09 step 2 verify-freeze (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.public_place verify-freeze --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm09 --vectors /work/embed-write/output/public/csabstruct/bm07 --record experiments/preregistration/public_place.json
/work/gpuqueue/bin/gq run -c cpu:4 -e 3m -n "embed-write BM-09 step 2 evaluate (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.public_place evaluate --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm09 --vectors /work/embed-write/output/public/csabstruct/bm07 --record experiments/preregistration/public_place.json
```

`evaluate` runs once. `--allow-step2-outputs` lets `verify-freeze` pass once the results exist. Remote sockets are denied in `evaluate`. No model is loaded, so there is nothing to unload.

## Checks made in Step 1

- **Premises:** all hold at the pinned base. BM-07's `verify-freeze --allow-step2-outputs` is ok (lease `fea2f0898e`); shapes and the sizes of the fifths are as the packet says (lease `1013568388`); BM-07's record gives P@5 `0.4744` for S and `0.5093` for L.
- **Tests first:** `7776dd45` holds tests alone: the import fails, so none of its `44` tests could run (unittest counts this as `1` error). Once the module existed, `47` of the `48` runs passed (three classes share two tests); the one that failed was an invented example with another reading than intended, and its strength was changed. Two tests were added after the mutations.
- **The control against a plain loop written from the row:** equal on invented vectors, with many ties inside a part, with vectors of zero, and against BM-06's `neighbours` on the part alone.
- **The figures against a reference written from the row:** `evaluate` runs on three invented worlds with weak, unequal vectors, one for each reading. They hold abstracts of one sentence, abstracts that centre to rounding noise, abstracts repeated in `train`, and equal abstracts inside `train` (ties in every arm). Every figure, interval, neighbour and the reading equals the reference, which uses plain loops and no function of the module.
- **Blindness:** a test replaces the scaling, centring, neighbour search and every figure by functions that fail, and refuses any opening of `results.json`; `count`, `freeze` and `verify-freeze` still run.
- **Mutations of the rules:** `100` tried, `97` caught at first (lease `b52603c614`). Two of the three left showed thin tests: a wrong number of dimensions in one arm only, and the edge of the refusal for a short fifth. Tests were added and both are caught (lease `3cd358102f`). The one that survives changes nothing: without the cap `min(4, ...)` no sentence moves, because `i` is always under `n`.
- **Pins:** a traced `evaluate` runs functions of exactly the `7` pinned code files. `public_roles_fit.py` and `moves_inventory.py`, which BM-08 pins, are only imported here: nothing is fitted.
- **Time and memory on random vectors of full size:** lease `8f4145a606`, with invented texts and random roles.
- **On the real files** (lease `ebc4f49839`): the freeze; `verify-freeze` gives ok; one byte added to any of the `7` code files or to the run record, in a copy, makes it refuse; no file beside `bm09/` changed. For the data and vector files the refusal is tested on invented stand-ins. `evaluate` was not called on the dataset; its test for the merge says "not merged".
- Checks at the final head are in the PR.

## Pinned hashes (sha256)

- `output/public/csabstruct/bm09/freeze.json`: `60762b39ce7fe4e309e87b6f6a48f23c0566732facfe53525ec105fc91dafced`
- `experiments/preregistration/public_place.json`: `715185343ff4f447581ab0302de02cec3e96fcc703a517787ea25201b6d29c5e`
- `experiments/public_place.py`: `4ee0818209ef03b91a3a9566ac5943d3fc6c40b309b793102c621bd8996abbc7`
- `output/public/csabstruct/bm07/freeze.json`: `f4378ca23f5d79bf3dd170dfcaddd2bec72bfde76b4929632add0ae67fbf6af4`
- `output/public/csabstruct/bm07/encode/done.json`: `932d1363aff588a260a571ac65822ac04fb69668900146f2abe8aa636c01f41a`
- `output/public/csabstruct/bm07/results.json`: `7dd22c02bf886ab93c342e077c6d07eda4b2fd4cab0c2308e8217875aae685bc`
- The record also pins the three data files, the `36` files of S, L and M, and `7` code files. Files that are only imported are not pinned. BM-07's arm P is held by the hashes in `done.json`.
