# BM-07 · Does context help BGE-M3 on sentence roles that people labelled: Step 1 freeze (D-157, D-034)

> **Status:** frozen before any text of the dataset went through an encoder or its tokenizer for this row, and before any figure on it. A component check: no gate, no flag, no default, nothing about our own reports. No expert of this project judged anything; the labels are the dataset's crowd labels.

- **Row and lane:** BM-07 of `docs/todo-08-evaluation.md`, lane `R313/A617` (2026-12-20), under D-157.
- **Module:** `experiments/public_context.py` with `count`, `freeze`, `verify-freeze`, `encode`, `evaluate`. Caller: its command line; unwired by design (D-157). No command uses the network.
- **Run record:** `experiments/preregistration/public_context.json`, the freeze with its sha256. It counts as confirmed when this PR is reviewed and merged: `encode` and `evaluate` refuse until the record stands byte for byte on `origin/main`.
- **BM-06:** no result of it was opened for this step.

## Question

Does BGE-M3 carry a sentence's role better when it also sees the sentence's context: the sentence before it as a prefix, or the whole abstract (late chunking)?

## Why MV-92 leaves it open

MV-92 measured late chunking on our own sentences, with roles that models labelled. Macro-F1 fell by `0.2694`. That arm differed from its baseline in two things that this row separates, and in number format:

| | MV-92's late arm | MV-92's baseline |
| --- | --- | --- |
| What the model read | the section, up to 2,048 tokens | the sentence alone |
| Pooling | mean over the sentence's tokens (`pool_late_chunked_spans`) | first token (`epistemic_corpus.bge_m3`; the stored vectors name that ONNX copy) |
| Number format | PyTorch, `bfloat16` autocast | the ONNX copy |

So the fall can come from the context or from the pooling. Arm M below separates the two. The prefix was never measured.

**Is the first token the pooling that BGE-M3's authors state? This could not be established offline.** The copy on this machine has no model card and no pooling file, and no package of the authors is installed. Our own code says "dense embedding is the normalized [CLS] hidden state", and calls its model-card facts "LLM-recorded and not verified locally" (`service/candidates.py`).

## Data

CSAbstruct exactly as BM-06 uses it: same hashes, counts, split and pool. No sentence of it is in this repository.

| | Abstracts | Sentences |
| --- | ---: | ---: |
| `train`: fits and pool of examples | 1,668 | 11,333 |
| `dev` and `test`: read together | 521 | 3,375 |

- `234` train sentences with the text of a read sentence leave the pool of task 2, so `11,099` remain.
- `26` read abstracts also stand word for word in `train`. Task 1 keeps them, as in BM-06; this can lift every macro-F1.
- No sentence holds a line break, which the prefix would refuse.

## Arms

One encoder: `BAAI/bge-m3` at revision `5617a9f61b028005a4858fdac845db406aefb181`, the copy on this machine, PyTorch, `float32`, one RTX 3090.

| Arm | What the model reads | Vector | Inputs |
| --- | --- | --- | ---: |
| **S**, the baseline | the sentence alone | first token | 14,708 |
| **P**, prefix | the sentence before it in the abstract, a blank line, the sentence; a first sentence stands alone | first token | 14,708 |
| **L**, late chunking | the abstract's sentences joined by one space, encoded once | mean over the sentence's tokens | 2,189 |
| **M**, control for L | the sentence alone | mean over its tokens without the special ones | 14,708 |

At most `32` inputs go through the model at once. Each vector is scaled to length 1, has the mean of its own abstract's vectors of that arm removed, and is scaled to length 1 again for task 2.

**Two things about the prefix that the row does not say:**

- `build_prefixed_text` keeps the first `256` characters of the context. That cuts `677` of the `12,519` prefixes.
- The tokenizer treats the blank line as a space (seen on invented text). The model is not told where the prefix ends.

## Rules of the row (unchanged)

| Task | Figure |
| --- | --- |
| 1 | Macro-F1 over the five labels, from BM-05's converged fit (L2 `0.01`, gradient `1e-5`, at most `20,000` iterations) on BM-04's `45` columns of position and length followed by the centred vector |
| 2 | P@5: the share of the five nearest train sentences that have the sentence's role |

| Reading, for P and for L, each task | Arm minus S, unrounded |
| --- | --- |
| better than the sentence alone | at least `0.03`, and its interval above `0` |
| no better than the sentence alone | under `0.01` |
| not decided | otherwise |
| not decided: the fit did not converge | task 1 only, read first: the arm's fit or S's |

Intervals are 95 %, from `2,000` draws of whole read abstracts, the same draws for every arm and both tasks. A difference that is not a finite number refuses instead of giving a reading.

**What follows:** better on both tasks, the arm is measured first on our own roles once the scheme is frozen, and is named to the operator with G-03. No better on both, it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason. Anything else, it stays on the list undecided.

**Beside, deciding nothing:**

- L minus M (context without the change of pooling) and M minus S (the pooling alone), with intervals. If the two have opposite signs, the record will say that MV-92's fall cannot be read as the effect of context.
- Macro-F1 and kappa from the vectors alone, and from position and length alone.
- Figures for each role, and `dev` and `test` apart.
- The share of the five neighbours that stand in the same fifth of their abstract, for each arm.
- S minus BM-06's BGE-M3, if BM-06 has its figures by then.

## What the row left open, fixed here

| Point | Choice |
| --- | --- |
| Draws | Seed `91000106`, the next after BM-06's; `dev` then `test` |
| Input over the limit | Cut at the end at `8,192` tokens, the end token kept, counted for each arm. The longest abstract has `4,785` characters, so none is expected |
| A sentence without any token left, in L or M | Refuses |
| Order | Arms S, P, L, M in one run, each with a pass of its own; shortest inputs first, as BM-06 |
| Special tokens | The first token is the start token. Start, end and padding tokens take part in no mean |
| A token across a sentence boundary | Counts for both sentences, as `late_chunk` defines it |
| A token that lies only in the joining space | Counts for no sentence. The tokenizer gave none on invented text |
| Two tokens that share characters | Both count, as in MV-92 (next section) |
| Same fifth | `min(4, floor(5 i / n))` for sentence `i` of `n`, as in the position columns |
| Opposite signs | Read for each task, from unrounded values |
| Ties, zero vectors, macro-F1 of a role never predicted, same text | As BM-06 |
| Library versions | BM-06's, pinned; `encode` refuses others |

## Reuse

By import, with every module unchanged:

- **BM-06:** loading, pool, scaling, macro-F1, neighbours, P@5, the readings and their bars (this row's words are put on them), run files and guards.
- **BM-04 and BM-05:** position and length columns, centring, standardising, draws, the fit.
- **The prefix:** `build_prefixed_text`.

Four parts could not be used as they are:

- **`late_chunk` refuses BGE-M3's own tokens.** It asks for token spans that do not overlap. For some words the tokenizer gives the word mark a token of its own on the word's first letter: `2` of `298` tokens on plain invented English. The module applies the same rule (every token that overlaps the sentence) without that check. Tests hold it equal to `late_chunk` on invented text, tokens across a boundary included. This matters for any later wiring of `late_chunking.py`.
- **BM-06's draw function** has its own seed inside. BM-04's function under it is called with this row's seed.
- **BM-06's `encode`, `evaluate` and freeze** are bound to its three models. They are written again in its form.
- **BM-06's PyTorch encoder** knows neither this model nor means over a part of the tokens.

## The check before every run

On BM-06's `15` invented sentences, each placed after the same invented sentence. `encode` stops if one part fails. Measured in this step with the real model on the CPU (lease `c8b8bf7cfe`):

| Part | Limit | Measured |
| --- | --- | --- |
| Every paraphrase nearer than the unrelated sentence, in every arm | nearer | holds; smallest gap `0.156`, in L |
| A sentence alone and in a batch, largest difference in any entry | `1e-4` | `1.0e-07` |
| S against the ONNX copy that BM-04 uses | `1e-4` | `2.4e-07` |
| The context, and another context, changes every vector of P and L | over `1e-4` | at least `0.040` (P), `0.025` (L) |
| Without context P is S, and L is M | `1e-4` | holds |

The tolerance for the ONNX copy equals the one for batches: some `400` times what the CPU shows, to leave room for the card, and some `250` times under the smallest change by context. PyTorch and ONNX Runtime are in different interpreters, so `freeze` stores the ONNX vectors of the invented sentences in `invented-onnx.npy`, pinned by sha256.

## Limits

- Abstracts are short and are not reports; five coarse roles; crowd labels; one dataset, public since 2019, already read by BM-04 to BM-06.
- Task 2 has no correction for position. Context gives position away, so a gain there may be position.
- A prefix of one sentence is one of many, and `677` are cut.
- L sees the whole abstract and P only one sentence, so P against L does not compare two ways to use the same context.
- Centring uses all sentences of the abstract, so S and M are not free of context either.
- Frozen encoder only.

## Step 2 (after the independent review and merge)

Two interpreters are needed: `torch` is only in `/work/embed-write-train/venv`. `evaluate` needs the finished `encode`. No llama-swap model is loaded, so there is nothing to unload.

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 5 min | under a minute here |
| `encode` | `gpu.3090:1`, `cpu:2` | 10 min | not measured on a card; a few minutes expected for 46,313 short inputs, plus hashing 4.5 GB |
| `evaluate` | `cpu:4` | 10 min | 35 s and 1.0 GB on random vectors of full size, plus the hashing |

```sh
# run from a checkout that holds the merged freeze (D-123 item 1), after: git fetch origin main
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write BM-07 step 2 verify-freeze (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.public_context verify-freeze --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm07 --model /home/dev/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181 --onnx /home/dev/.cache/embed-write/models/bge-m3 --record experiments/preregistration/public_context.json
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 10m -n "embed-write BM-07 step 2 encode (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.public_context encode --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm07 --model /home/dev/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181 --onnx /home/dev/.cache/embed-write/models/bge-m3 --record experiments/preregistration/public_context.json
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write BM-07 step 2 evaluate (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.public_context evaluate --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm07 --model /home/dev/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181 --onnx /home/dev/.cache/embed-write/models/bge-m3 --record experiments/preregistration/public_context.json
```

After an interruption the same `encode` command continues at the first missing block, and only with the same freeze, card and library versions. `--allow-step2-outputs` lets `verify-freeze` pass once outputs exist. Remote sockets are denied in `encode` and `evaluate`.

## Checks made in Step 1

- **Tests first:** `74176cdb` holds tests alone: the import fails, so none of its `62` tests could run (unittest counts this as `1` error).
- **The figures against a reference written from the row:** `evaluate` runs on weak, unequal invented vectors, with abstracts of one sentence and abstracts repeated in `train`. Every figure, interval, neighbour and reading equals the reference, which has its own fit and uses no figure function of the module.
- **Mutations of the rules:** `162` tried, `160` caught (leases `cb873f7402`, `1f68e11942`, `bced0a0a83`). The first pass of `140` let `9` through; the tests were tightened, and in the code only the wording of one frozen choice changed, before the freeze. The two left change no result:
  - the draws of task 2 in another order, for every arm alike: the intervals stay the same;
  - the first of two comparisons of the model's hashes in `freeze`: the second still refuses before `freeze.json` is written.
- **The real model on invented text, CPU** (lease `c8b8bf7cfe`): the weights load offline without a missing or extra entry and without remote code. L in a padded batch equals `late_chunk` on unbatched hidden states to `9.8e-08`, once the tokens that share a letter are given separate positions so that `late_chunk` accepts them, and M equals the mean of all places but the first and last to `6.9e-08`. A cut input keeps its end token and is counted.
- **ONNX copy on invented text:** lease `19d97428e7`, and again in `freeze`.
- **Run time of `evaluate` on invented data:** lease `1ca86709be`.
- **Freeze:** lease `fab119ce93`.
- **On the real files** (lease `f2fdef74ea`): `verify-freeze` gives ok in both interpreters; one byte added to any of the `13` code files makes it refuse; `encode` and `evaluate` refuse before the merge and write nothing.
- Not covered by any test: PyTorch, `transformers`, ONNX Runtime and the card themselves. The trials above cover the first three on the CPU. Nothing ran on a card.
- Checks at the final head are in the PR.

## Pinned hashes (sha256)

- `output/public/csabstruct/bm07/freeze.json`: `f4378ca23f5d79bf3dd170dfcaddd2bec72bfde76b4929632add0ae67fbf6af4`
- `output/public/csabstruct/bm07/invented-onnx.npy`: `69d2150556f92a11f8e41a08ea30911364a18a62a0efebff2dc40e8c48da61a5`
- `experiments/preregistration/public_context.json`: `a75e772d7725901a0b4622a9dcc95ae103c9ab4400bad391bdd3cb7d5403970a`
- `experiments/public_context.py`: `2e654943e32fdb1cdff52f2e9ecd2112dd5a8390b7845ad440f35e5f5431fdac`
- The record also pins the three data files, the `6` files of the model, the `3` of its ONNX copy and `13` code files. A test traces `encode` and `evaluate` through the real encoder class, over invented libraries, and finds no repository file with a running function outside that list. Files that are only imported are not pinned.
