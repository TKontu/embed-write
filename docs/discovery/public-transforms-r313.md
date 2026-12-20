# BM-08 · Whitening and fewer dimensions on sentence roles that people labelled: Step 1 freeze (D-158, D-034)

> **Status:** frozen before any transform was fitted on, or applied to, a vector of the dataset. A component check: no gate, no flag, no default, nothing about our own reports. No expert of this project judged anything; the labels are the dataset's crowd labels.

- **Row and lane:** BM-08 of `docs/todo-08-evaluation.md`, lane `R313/A619` (2026-12-20), under D-158.
- **Module:** `experiments/public_transforms.py` with `count`, `freeze`, `verify-freeze`, `evaluate`. Caller: its command line; unwired by design (D-158). No command uses the network, a card or an encoder.
- **Run record:** `experiments/preregistration/public_transforms.json`, the freeze with its sha256. It counts as confirmed when this PR is reviewed and merged: `evaluate` refuses until the record stands byte for byte on `origin/main`.
- **BM-06 and BM-07:** no result of either was opened for this step. The file with BM-07's results was hashed, not read.

## Question

BGE-M3 turns a sentence into `1,024` numbers. Do these carry the sentence's role better after whitening? And do the first `512`, `256` or `128` principal components carry it well enough?

## Why MV-92 leaves it open

MV-92 called whitening "mixed" on our own sentences, with roles that models labelled.

| | MV-92 | Here |
| --- | --- | --- |
| Whitened vectors | keep their document's mean | abstract's mean removed |
| Compared with | vectors whose document's mean is removed | the same vectors before the transform |
| `eps` | `1e-2`, at least ten times the average variance of a direction (at most `1/1,024` for vectors of length 1) | `1e-6`, the default of `experiments/arms/whitening.py` |
| Axes of the shortened vectors | each fold its own | one set, from `train` |

So MV-92 changed two things at once, and its `eps` hardly whitened.

## Data and vectors

CSAbstruct exactly as BM-07 uses it. No sentence of it is in this repository.

| | Abstracts | Sentences |
| --- | ---: | ---: |
| `train`: every fit, and the pool of examples | 1,668 | 11,333 |
| `dev` and `test`: read together | 521 | 3,375 |

- `234` train sentences with the text of a read sentence leave the pool of task 2, so `11,099` remain. They stay in the fits.
- The vectors are BM-07's stored arm S: `14,708` of `1,024` dimensions, from its finished run. Pinned by sha256: the `16` files that hold them, the run's `done.json`, BM-07's freeze and its results.

## Arms

| Arm | What happens to the vector |
| --- | --- |
| **C**, the baseline | BM-07's arm S as it stands: length 1, the mean of its own abstract removed |
| **W** | ZCA whitening of C, `eps` `1e-6` |
| **T** | all-but-the-top: the mean and the first `2` principal directions removed from C |
| **D512, D256, D128** | the first `512`, `256`, `128` principal components of C |

One mean and one covariance (`n - 1`) of the `11,333` centred train vectors serve every arm. That mean is zero but for rounding, because the centred vectors of each abstract add up to zero. So T differs from C only by the `2` directions. Every vector is scaled to length 1 again for task 2.

## Rules of the row (unchanged)

| Task | Figure |
| --- | --- |
| 1 | Macro-F1 over the five labels, from BM-05's converged fit (L2 `0.01`, gradient `1e-5`, at most `20,000` iterations) on BM-04's `45` columns of position and length followed by the vector |
| 2 | P@5: the share of the five nearest train sentences that have the sentence's role |

| Reading, each task, arm minus C, unrounded | Rule |
| --- | --- |
| **W and T:** better than the plain vector | at least `0.03`, and its interval above `0` |
| no better than the plain vector | under `0.01` |
| not decided | otherwise |
| **Each D:** keeps the role | the interval lies wholly above `-0.03` |
| loses the role | `-0.03` or lower, and its interval below `0` |
| not decided | otherwise |
| **All:** not decided: the fit did not converge | task 1 only, read first: the arm's fit or C's |

Intervals are 95 %, from `2,000` draws of whole read abstracts, the same draws for every arm and both tasks. A difference or interval end that is not a finite number refuses instead of giving a reading.

**What follows:**

- W or T better on both tasks: it is measured first on our own roles once the scheme is frozen, and is named to the operator with G-03. No better on both: it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason.
- The smallest D that keeps the role on both tasks is named with G-03.5 as a candidate for a smaller index.
- Anything else stays undecided.

**Beside, deciding nothing:** the share of the variance that each D and the `2` removed directions hold; the vectors alone in task 1; each role; `dev` and `test` apart; the share of the five neighbours in the same fifth of their abstract; C against BM-07's S.

## What the row left open, fixed here

| Point | Choice |
| --- | --- |
| Draws | Seed `91000107`, the next after BM-07's; `dev` then `test` |
| Order of the readings | As the row writes them. For a D, both "keeps" and "loses" can hold if the difference lies outside its own interval (for example `-0.031` with an interval from `-0.029` to `-0.010`). Then "keeps the role" comes first |
| Smallest D | The smallest that reads "keeps the role" on both tasks, whatever the larger ones read |
| Order of directions | Variance, largest first; a variance under `0` by rounding counts as `0` |
| Sign of a direction | Its largest entry is positive. No figure depends on it |
| Equal variances | If the two variances at a cut (after direction `2`, `128`, `256` or `512`) differ by at most `1e-12` of the largest, the arm is not defined and `evaluate` refuses. Equal variances elsewhere change no figure |
| Zero vectors | An abstract of one sentence centres to zero. A centred vector shorter than `1e-5` is rounding noise and counts as zero in every arm, so that whitening cannot enlarge the noise. Its cosines are `0`, ties go to the earlier train sentence, and it is counted |
| Rank | Centring by abstract leaves at most `11,333 - 1,668 = 9,665` independent vectors, more than `1,024`, so it empties no direction. Should a direction hold almost no variance all the same, `eps` limits its enlargement to `1,000` times |
| Length in task 1 | The transformed vectors as they are, as BM-07 takes its centred ones |
| C against BM-07's S | Every figure within `1e-9`, and the same fits converged. Otherwise `evaluate` refuses before a transform is fitted, and writes nothing |
| Number format | Vectors stored in `float32`, arithmetic in `float64`, `numpy.linalg.eigh` |
| Threads | `4`, the cap in BM-07's frozen command. `evaluate` refuses another cap or another numpy than `2.5.5` |

The thread cap changes only the last digits. On random vectors of full size, caps `1`, `2` and `4` gave the same predictions and neighbours, and no figure moved by more than `1.2e-16`.

## Reuse

By import, with every module unchanged:

- **BM-07:** the loader of its vectors with its guards, and the fit of task 1.
- **BM-06:** pool, scaling, macro-F1, neighbours, P@5, the bars and readings for W and T (this row's words are put on them), run files and guards.
- **BM-04 and BM-05:** position and length columns, centring, draws, the fit.

Written again in their form:

- **W and T**, because the eigendecomposition in `experiments/arms/whitening.py` is pure Python. Tests hold the two equal on invented data.
- **The body of `evaluate` and the freeze**, because BM-07's are bound to its four arms.

## Limits

- Abstracts are short and are not reports; five coarse roles; crowd labels.
- One dataset, public since 2019, read by BM-04 to BM-07 before, so a small gain is weak evidence.
- Task 1 standardises every column, so whitening can change it only through the penalty.
- For a D the same standardising whitens the kept components. So in task 1 a D differs from C by the cut and by that whitening's effect through the penalty; in task 2 by the cut alone.
- Task 2 has no correction for position.
- One encoder, frozen.
- The dimensions are principal components, because BGE-M3 is not known to be trained for cutting.

## Step 2

It waits for the independent review and merge of this PR, and for BM-07's audit and merge. If BM-07's module, vectors or results change before then, `verify-freeze` refuses and this freeze has to be made again.

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 2 min | 1.5 s here |
| `evaluate` | `cpu:4` | 10 min | 28 s and 0.88 GB on random vectors of full size, without reading the files; the real fits may take more iterations |

```sh
# run from a checkout that holds the merged freeze (D-123 item 1), after: git fetch origin main
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write BM-08 step 2 verify-freeze (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.public_transforms verify-freeze --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm08 --vectors /work/embed-write/output/public/csabstruct/bm07 --record experiments/preregistration/public_transforms.json
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write BM-08 step 2 evaluate (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.public_transforms evaluate --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm08 --vectors /work/embed-write/output/public/csabstruct/bm07 --record experiments/preregistration/public_transforms.json
```

`evaluate` runs once. `--allow-step2-outputs` lets `verify-freeze` pass once the results exist. Remote sockets are denied in `evaluate`. No model is loaded, so there is nothing to unload.

## Checks made in Step 1

- **Tests first:** `31ee6bc9` holds tests alone: the import fails, so none of its `47` tests could run (unittest counts this as `1` error). The test file now has `50`. Once the module existed, two test helpers were repaired, the invented examples were chosen so that every reading occurs, and a second invented world was added.
- **The transforms against their definition:** W and T equal `fit_whitening` and `fit_abtt` on invented data, also where `eps` decides. The components equal those of a singular value decomposition.
- **The figures against a reference written from the row:** `evaluate` runs on two invented worlds with weak, unequal vectors, abstracts of one sentence, abstracts repeated in `train`, and abstracts that centre to rounding noise. Every figure, interval, neighbour and reading equals the reference, which has its own fit and takes only the wording of the consequences from the module. All readings occur there but the one for a fit that does not converge, which has its own test.
- **Blindness:** a test replaces the scaling, centring, eigendecomposition and fit by functions that fail, and `count`, `freeze` and `verify-freeze` still run.
- **Mutations of the rules:** `152` tried, `149` caught (lease `56a03a61e8`). The three left change no result:
  - the smallest D chosen by name instead of by size: the three names sort the same way;
  - the mean not removed before a transform, and the read vectors' own mean removed instead of the fitted one: all these means are zero, as said above.
- **Time, memory and thread caps on random vectors of full size:** lease `2bf1ade509`. The four arms that BM-07's loader reads (about 240 MB) were not part of it.
- **Freeze:** lease `2ea77e149a`; the freeze was written, but the script around it ended with exit 127. The checks that follow ran on the files it wrote. **On the real files** (lease `0573be77f8`): `verify-freeze` gives ok; one byte added to any of the `9` code files or to the run record makes it refuse; `evaluate` refuses before the merge and writes nothing; no file beside `bm08/` changed. For the data and vector files the refusal is tested on invented stand-ins.
- Checks at the final head are in the PR.

## Pinned hashes (sha256)

- `output/public/csabstruct/bm08/freeze.json`: `ecb345243ebd4fa9eb5352e3a763b6d14fbfc3ac4649813b6923f20bb996d08e`
- `experiments/preregistration/public_transforms.json`: `27e96e9f3fb2d1bdcf2a88d76e8f44a2651d7cef300f7c6e824e2c74e4cec6f1`
- `experiments/public_transforms.py`: `c705f9d737a6c6961cad4480a6f8db464e1d85e5531a841e3f762a062d43ea4c`
- `output/public/csabstruct/bm07/encode/done.json`: `932d1363aff588a260a571ac65822ac04fb69668900146f2abe8aa636c01f41a`
- `output/public/csabstruct/bm07/results.json`: `7dd22c02bf886ab93c342e077c6d07eda4b2fd4cab0c2308e8217875aae685bc`
- The record also pins the three data files, BM-07's freeze, the `16` files of arm S and `9` code files. A test traces `evaluate` and finds no repository file with a running function outside that list. Files that are only imported are not pinned.
