# MV-137 · Do fewer dimensions carry our own roles: Step 1 freeze (D-166, D-034)

> **Status:** frozen before any axis was fitted on a real vector and before any role label was opened for this row. LLM-built and provisional: the reference is two local readers agreeing, and no person checked a label. Not a pass of G-03; no flag, gate or default changes.

- **Row and lane:** MV-137 of `docs/todo-09-corpus.md`, lane `R313/A643` (2026-12-20).
- **Module:** `experiments/d166_short_vectors.py` with `freeze`, `verify-freeze`, `evaluate`. Caller: its command line, unwired by design until G-03.
- **Run record:** `experiments/preregistration/d166_short_vectors.json`. `evaluate` refuses until it stands byte for byte on `origin/main`.

## Question

Do `128` (or `256`) dimensions of BGE-M3 carry the roles of our own sentences as well as all `1,024`?

MV-92 could not answer this. It gave each fold its own axes and then compared sentences of different folds with each other. Here a held-out sentence meets only sentences of its fold's training documents, all placed in that fold's axes.

## Data

- `6,037` private sentences in `24` documents and five document folds (`1,252`, `1,596`, `917`, `1,252`, `1,020` sentences).
- **Vectors:** `bge_m3_indep`, as MV-92 stored them. Nothing is encoded.
- **Roles:** nine, `other` included, from MV-134's table. `4,165` sentences have one agreed role, as its merged record says; `evaluate` refuses another number.
- **Which vector belongs to which sentence:** MV-92's tracked record names its freeze. That freeze names MV-84's table and the code that gave row *i* of the table vector *i*. MV-92's timings name the freeze and the vector file. MV-134's table has the same document, section, sentence and fold in every row, in the same order. Each link is checked again by `freeze`, `verify-freeze` and `evaluate`.

## Rules, set by the planner in the row

| Arm | Vector |
| --- | --- |
| **C**, the baseline | length 1, then the mean of its own document removed |
| **D256, D128** | the first `256` and `128` principal components of C, fitted in each fold on all sentences of its training documents alone |

| Task | Figure |
| --- | --- |
| 1, role | macro-F1 over the held-out sentences of all folds together, from BM-05's fit on position, length and the vector, fitted on the training documents |
| 2, examples | P@5: of the five nearest sentences by cosine among the training documents of the same fold, the share with the same role. Vectors are scaled to length 1 again |

Readings for each arm and task, arm minus C, from unrounded values, tried in this order:

1. **not decided: the fit did not converge** (task 1 only): the arm's fit or C's, in any fold.
2. **keeps the role:** the `95 %` interval lies wholly above `-0.03`.
3. **loses the role:** the difference is `-0.03` or lower and the interval is below `0`.
4. **not decided:** otherwise.

Intervals come from `2,000` draws of whole documents, the same for every arm and task, with the predictions fixed.

**Leads to:** the smallest arm that keeps the role on both tasks is the candidate size for the exemplar index (EX-01) and is named with G-03.5. If none does, BM-08's candidate is dropped for our own text and the index keeps `1,024`. No other size without a new row.

**Beside, deciding nothing:** each role; each fold; the vectors alone in task 1; the share of the variance; the bytes of an index of each size.

## Left open by the row, chosen here

| Point | Choice | Taken from |
| --- | --- | --- |
| Position | BM-04's `45` columns, with the stored section in the place of the abstract. Sentences of the section that stand in no table count for its length | BM-04 |
| Length | words, in quintiles cut on the fold's training sentences | BM-04 |
| Sentences without an agreed role | they count for the mean of their document and for the axes; not for the fit, the pool or the figures | MV-92's pool |
| A role that a fold lacks | nothing changes: nine labels in every fit, figures over all folds together. A role never predicted, or absent from a draw, counts `0` in the plain mean of nine | BM-06 |
| Ties | cosines equal after `12` decimals: the earlier sentence of the table. Equal scores: the first role in the stored order | BM-06 |
| Seed and draws | `137001`; the documents in the order of the table | MV-134, MV-135 |
| The same text in both parts | such a training sentence stays in the pool, because the row names all training documents; it is counted. Only identical texts are counted, near copies are not | the row |
| Length in task 1 | the arm's vectors as they are, every column standardised on the training sentences | BM-08 |
| Vectors near zero | in task 2, shorter than `1e-5` counts as zero, and is counted | BM-06 |
| Equal variances at a cut | the arm is not defined, `evaluate` refuses | BM-08 |
| Index size | bare `float32` vectors; the axes that a shortened index needs stand apart | own |
| Threads | `4`, with numpy `2.5.5`; `evaluate` refuses anything else | BM-08 |

## What the design can detect

From MV-92's published intervals on the same documents and vectors (whitened minus centred, other labels and another fit), so a guide and not a forecast:

| Task | Published difference and interval | If the interval here is as wide |
| --- | --- | --- |
| 1, macro-F1 | `0.0038`, `-0.0310` to `0.0411` | "keeps" needs a difference above about `0.005`; "loses" needs about `-0.037` |
| 2, P@5 | `-0.0184`, `-0.0253` to `-0.0104` | "keeps" holds down to a loss of about `0.023`; "loses" from `-0.03` |

- **So task 1 may well end "not decided" even if nothing is lost.** By the row, an arm then keeps nothing on both tasks, and the index keeps `1,024`. That outcome would not show that the role is lost.
- On BM-08's public abstracts D128 had narrower intervals (`-0.0011` to `0.0256` and `-0.0048` to `0.0074`), but from `521` abstracts, not `24` documents.

## What it cannot show

- **That a label is right.** Two local readers agree; no person checked.
- **The cut alone, in task 1.** Standardising the components also whitens them, and the penalty of the fit then weighs them differently against position. On one invented set where the cut lost nothing in P@5, task 1 still fell by `0.058`. Task 2 and the vectors alone help to tell the two apart.
- Other documents, other encoders or other sizes: `24` private documents, one frozen encoder.
- Whether a near neighbour is a good example for a writer; only that it has the same role.

## Step 2

After the independent review and the merge, from a checkout that holds the merged freeze (D-123 item 1).

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 2 min | about 2 s here |
| `evaluate` | `cpu:4` | 3 min | 9.5 s and 0.3 GB on random vectors of full size (lease `66a7524bac`), without reading the files; real fits may need more steps |

```sh
# after: git fetch origin main
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-137 step 2 verify-freeze (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d166_short_vectors verify-freeze --out /work/embed-write/output/moves/mv137-r313 --record experiments/preregistration/d166_short_vectors.json --moves /work/embed-write/output/moves --mv92-record experiments/preregistration/d112_g03_embedding_discovery.json --labels-record docs/discovery/mv134-relabel-results-r313.md
/work/gpuqueue/bin/gq run -c cpu:4 -e 3m -n "embed-write MV-137 step 2 evaluate (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.d166_short_vectors evaluate --out /work/embed-write/output/moves/mv137-r313 --record experiments/preregistration/d166_short_vectors.json --moves /work/embed-write/output/moves --mv92-record experiments/preregistration/d112_g03_embedding_discovery.json --labels-record docs/discovery/mv134-relabel-results-r313.md
```

`evaluate` runs once and writes `results.json` beside the freeze. If a stopped run leaves `results.json.part`, delete that file unread and start again; no result was shown. `verify-freeze --allow-step2` passes after it. No model is loaded.

## Checks made in Step 1

- **Blindness:** `freeze` and `verify-freeze` hash the files, read the shape from the array's header, and keep only document, section, sentence and fold of each table row. A test makes every loader of vectors, labels and text fail, and both still run. The documents are compared with the `29` of `test_half` and with MV-33's before `evaluate` reads a text or a label: `0` shared.
- **Tests first:** `3dc4e2c4` holds tests alone and fails on the missing module. Later changes to the test file: the invented world's number of documents, a second invented world, and one more check on the dropped fields.
- **Against a reference written from the row:** on two invented worlds every figure, interval, neighbour and reading agrees. Only BM-05's fit is shared.
- **The axes:** one test replaces a fold's vectors, roles and texts and finds its axes, its fits and its pool unchanged. Another turns each fold's axes differently and finds no prediction or neighbour changed.
- **Deliberate faults:** `74` tried, `73` caught, among them every refusal of the module and the order of the readings. The one left changes no result: not removing the training mean, which is zero because each document's vectors add up to zero. An earlier run (lease `a70ad278a5`) left two more: one showed a needless step, now removed, the other a missing check, now added.
- **Leases:** the `gq` broker answered too late for the last run of the faults and one run each of the tests and the freeze, so these three ran without waiting for a grant. It had recorded them all the same (`d332781b8f`, `be38ef91fe`, `ea231f61eb`); two were released by hand, the third had expired. Tests and freeze ran again under granted leases at the final head; those are in the PR.

## Hashes (sha256)

```text
103f938488820f502306a6bbc19ef1cb82a37c00bf53d3c66236f86ceb3542f2  output/moves/mv137-r313/freeze.json
f273f518f236e27fdf4583a1b8acc2da744e7e2602fa74c824b7ddff8dcbb69d  experiments/preregistration/d166_short_vectors.json
d9cd9aae89e6697ee7812874fd8aefdbc71dd0c71b0dec01dccd8d9cf404dab3  experiments/d166_short_vectors.py
9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939  output/moves/mv92-r313/vectors.npz
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  output/moves/mv134-r313/table-discovery.jsonl
```

The record pins all `8` input files and `13` code files.
