# BM-06 · Two embedding candidates against BGE-M3 on sentence roles that people labelled: Step 1 freeze (D-156, D-034)

> **Status:** frozen before any candidate saw the dataset. No text of it has gone through a candidate or its tokenizer, and no figure of any encoder was computed on it in this step. A component check: no gate, no flag, no default, nothing about our own reports. No expert of this project judged anything; the labels are the dataset's crowd labels.

- **Row and lane:** BM-06 of `docs/todo-08-evaluation.md`, lane `R313/A613` (2026-12-20), under D-156.
- **Module:** `experiments/public_encoders.py` with `fetch-models`, `count`, `freeze`, `verify-freeze`, `encode`, `evaluate`. Caller: its command line; unwired by design (D-156).
- **Second freeze:** the first freeze was replaced after its independent review (PR #1691), before any text of the dataset went through a candidate. It did not pin `service/normalize.py`, which runs when BGE-M3 encodes; no rule, model or command changed.
- **Run record:** `experiments/preregistration/public_encoders.json`, the freeze with its sha256. It counts as confirmed when this PR is reviewed and merged: `encode` and `evaluate` refuse until the record stands byte for byte on `origin/main`.

## Question

Do two newer embedding models carry sentence roles better than BGE-M3 does, (1) for a simple classifier on the vector and (2) for finding example sentences with the same role?

## Data

CSAbstruct (Cohan et al. 2019, arXiv 1909.04054), repository licence Apache-2.0, as BM-04 fetched it. Hashes and counts equal the row. No sentence of it is in this repository.

| | Abstracts | Sentences |
| --- | ---: | ---: |
| `train`: fits and pool of examples | 1,668 | 11,333 |
| `dev` and `test`: read together | 521 | 3,375 |

**Step 2 encodes `14,708` sentences (`321,316` words) with each of the three models**, in batches of `32` at most.

**Two things the row does not say:**

- `26` of the `521` read abstracts also stand word for word in `train`. Task 2 is protected: `234` train sentences with the text of a read sentence leave the pool, so `11,099` remain. Task 1 is not: the row fits on all of `train`, and that is kept. It touches all three models alike, but it can lift every macro-F1 and favour a model whose vectors make it easier to recognise a known sentence.
- The longest sentence has `1,785` bytes, so no input should reach a limit of `8,192` tokens. Step 2 still counts cut inputs.

## Models

| | BGE-M3 (baseline) | Qwen3-Embedding-0.6B | modernbert-embed-base |
| --- | --- | --- | --- |
| Revision | BM-04's three files | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | `d556a88e332558790b210f7bdbe87da2fa94a8d8` |
| Licence (model card) | not checked here | Apache-2.0 | Apache-2.0 |
| Vector | 1,024 | 1,024 | 768 |
| Pooling | first token, as BM-04 | last token | mean over the attended tokens |
| Padding side | right | left | right |
| Prefix | none | none | `search_document: ` |
| Runs on | CPU (ONNX), as BM-04 | one RTX 3090 | one RTX 3090 |

**Where the rules come from**, the model cards at those revisions:

- **Qwen:** `last_token_pool(...)`; `AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-0.6B', padding_side='left')`; "No need to add instruction for retrieval documents"; `max_length = 8192`.
- **ModernBERT Embed:** `mean_pooling(model_output, attention_mask)`; the model "**REQUIRES** prefixes to be added to the input"; "adding `search_query: ` to the query and `search_document: ` to the documents will be sufficient". The card names no padding side. Its tokenizer pads on the right, and this mean does not depend on the side.

Neither card contradicts the row.

**Download.** `fetch-models` made https GETs of nine files to `huggingface.co`, which sends the large ones to `us.aws.cdn.hf.co`. Only these two hosts are allowed, also after a redirect. No token and no name was sent; the agent is `model-fetch/1.0`. Sizes and sha256 are pinned. The publisher gives a sha256 for both weight files and Qwen's `tokenizer.json`, and a git hash for the other six; all nine match. No Python file was fetched.

## Rules of the row (unchanged)

Each vector is scaled to length 1, has the mean of its abstract's vectors removed, and is scaled to length 1 again for task 2.

| Task | Figure |
| --- | --- |
| 1 | Macro-F1 over the five labels, from BM-05's converged fit (L2 `0.01`, gradient `1e-5`, at most `20,000` iterations). Kappa beside |
| 2 | P@5: the share of the five nearest train sentences that have the sentence's role |

| Reading, for each candidate and task | Candidate minus BGE-M3, unrounded |
| --- | --- |
| better than BGE-M3 | at least `0.03`, and its interval above `0` |
| no better than BGE-M3 | under `0.01` |
| not decided | otherwise |
| not decided: the fit did not converge | task 1 only, read first: the candidate's fit or the baseline's |

Intervals are 95 %, from `2,000` draws of whole read abstracts. A difference that is not a finite number refuses instead of giving a reading.

**What follows:** better on both tasks, the candidate is measured first on our own roles once the scheme is frozen, and is named to the operator with G-03. No better on both, it leaves the list of G-03.1 unless a decision gives a new reason. Anything else, it stays on the list undecided.

**Beside, deciding nothing:** `dev` and `test` apart, figures for each role, seconds for `1,000` words and peak memory on the card. BGE-M3's kappa was `0.385` on `dev` and `0.528` on `test` in BM-05; the same fit on the same vectors should give these again.

## What the row left open, fixed here

| Point | Choice |
| --- | --- |
| Draws | Seed `91000105`, the next after BM-04's and BM-05's; `dev` then `test`; one set for all models, both tasks and the figures beside |
| Same text | Exact equality. Ignoring case and spacing gives the same `234` |
| Role never predicted | Its F1 is `0`, and the mean is always over five labels |
| Input over the limit | Cut at the end, the end token kept, counted |
| Batch | `32`, shortest sentences first, as BM-04 |
| Number format on the card | `float32` for both candidates |
| Seconds for `1,000` words | Wall time from text to vectors in main memory, over all `14,708` sentences, divided by their words without the prefix. Loading and the check are outside |
| Peak memory | The most PyTorch had allocated, weights included |
| Ties in cosine | Equal after rounding to `12` decimals, so that the last bit of a sum decides nothing |
| Vector that is zero after centring | Under length `1e-5` it stays zero, has cosine `0` with everything, and is counted |
| Check before each run | On `15` invented sentences every paraphrase is nearer than the unrelated sentence, and a sentence alone and in a batch differs by at most `1e-4` in any entry |
| Library versions | Pinned; `encode` refuses others |

## Reuse

By import, with both modules unchanged: BM-04's loading, counts, hashes, encoder, centring, standardising and draws; BM-05's `minimise`. Two parts could not be used as they are:

- BM-04's draw function gives weights for each sentence. It is called with one row for each abstract, and the figures are summed by abstract first.
- BM-05's steps around the fit sit inside `_experiment`, which is bound to its three arms. Only the standardising and the prediction are written out; a test compares the result with BM-05's formula.

## Was CSAbstruct in the candidates' training data?

**No source names CSAbstruct for either candidate.** Its authors say it "is collected from the Semantic Scholar corpus" (section 3.3).

| Model | What the authors state | So |
| --- | --- | --- |
| modernbert-embed-base | Its card: trained on the Nomic Embed datasets. Their paper (arXiv 2402.01613, table 7) lists four sets from S2ORC, the Semantic Scholar Open Research Corpus; the title-abstract set alone has `35,438,592` pairs. The base model saw "scientific literature" (arXiv 2412.13663, section 2.2.1) | It **may well have seen the abstracts**, without role labels. The overlap was not measured |
| Qwen3-Embedding-0.6B | Paper (arXiv 2506.05176, table 6): synthetic pairs made from Qwen3's pre-training corpus, then MS MARCO, NQ, HotpotQA and others, a list that ends in "etc" | **Could not be established** |

For BGE-M3 this was not looked up.

## Limits

- Abstracts are not reports; five coarse roles; crowd labels; one dataset, public since 2019.
- The shared abstracts and the possible exposure above.
- L2 is not tuned for vectors of different length (`768` against `1,024`).
- Frozen encoders only. On our own sentences MV-92 found the trained representation better for examples.
- Speed and memory describe this card, batch size and number format, not a product setting.

## Step 2 (after the independent review and merge)

Two interpreters are needed: `torch` is only in `/work/embed-write-train/venv`, `onnxruntime` only in `/work/embed-write/.venv`. The three `encode` commands do not depend on each other; `evaluate` needs all three. No llama-swap model is loaded, so there is nothing to unload.

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 5 min | under a minute here |
| `encode --model bge-m3` | `cpu:4` | 60 min | 640 invented sentences took 112 s on the loaded machine, so about 43 min |
| `encode`, each candidate | `gpu.3090:1`, `cpu:2` | 8 min | not measured on a card; a few minutes expected |
| `evaluate` | `cpu:4` | 10 min | 15 s and 1.1 GB on random vectors of full size, plus hashing 4 GB of models |

```sh
# run from a checkout that holds the merged freeze (D-123 item 1), after: git fetch origin main
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write BM-06 verify-freeze (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.public_encoders verify-freeze --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm06 --models /home/dev/.cache/embed-write/models --record experiments/preregistration/public_encoders.json
/work/gpuqueue/bin/gq run -c cpu:4 -e 60m -n "embed-write BM-06 step 2 encode bge-m3 (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.public_encoders encode --model bge-m3 --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm06 --models /home/dev/.cache/embed-write/models --record experiments/preregistration/public_encoders.json
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 8m -n "embed-write BM-06 step 2 encode qwen3-embedding-0.6b (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.public_encoders encode --model qwen3-embedding-0.6b --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm06 --models /home/dev/.cache/embed-write/models --record experiments/preregistration/public_encoders.json
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 8m -n "embed-write BM-06 step 2 encode modernbert-embed-base (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.public_encoders encode --model modernbert-embed-base --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm06 --models /home/dev/.cache/embed-write/models --record experiments/preregistration/public_encoders.json
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write BM-06 step 2 evaluate (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.public_encoders evaluate --data /work/embed-write/output/public/csabstruct --out /work/embed-write/output/public/csabstruct/bm06 --models /home/dev/.cache/embed-write/models --record experiments/preregistration/public_encoders.json
```

`encode` makes its check on invented sentences first and stops if it fails. It refuses any card but an RTX 3090 for the candidates. After an interruption the same command continues at the first missing block of `1,024` sentences, and only with the same freeze, card and library versions. Remote sockets are denied in `encode` and `evaluate`.

## Checks made in Step 1

- **Tests first:** `7ef31937` holds tests alone: the import fails, so none of its `55` tests could run (unittest counts this as `1` error).
- **Real candidates on invented text, CPU** (leases `d909efd5f3`, `e63c168192`): the weights load without a missing or extra entry and without remote code; token ids equal those of `tokenizer.json`; alone or in a batch the vectors differ by at most `2.2e-07`. Each also gives its card's printed example figures to within `5e-07` (Qwen) and to all four printed decimals (ModernBERT Embed). Those few sentences are the publishers' own examples.
- **BGE-M3 on invented text** (lease `1b8c48943f`): the check passes; alone and in a padded batch the vectors are identical.
- **Run times on invented data:** leases `24a8dbc423`, `7556088a38`.
- **Second freeze:** lease `8da3489a06`. Compared with the first, only the hash of the module, the added pin and the note about the replacement differ. The first file stays beside it, unchanged.
- **Before the merge** the real `encode` and `evaluate` commands refuse and write nothing (leases `680cb4b415`, `3eb78bb11c`).
- **Tests after the review:** `8ff7cf7c` holds tests alone, `2` of `72` red on the first module (the missing pin, the name of the replaced freeze). They compare `evaluate` on weak, unequal invented vectors with a reference written from the row, with a fit of its own, and run both real encoder classes over invented stand-ins for their libraries.
- **The review's `71` mutations:** the first tests let `43` through, the present ones `2` (leases `5aa12f09b8`, `af8d1676fc`). Neither changes a result: one only puts the draws of task 2 in another order for all models, the other drops the first of two comparisons of the code hashes. `28` further mutations of our own are all caught.
- Not covered by any test: PyTorch, `transformers`, ONNX Runtime and the card themselves. The trials with the real models above cover the first three on the CPU.
- Checks at the final head are in the PR.

## Pinned hashes (sha256)

- `output/public/csabstruct/bm06/freeze.json`: `8b5cba33a641d04f442d3fb7b0bb51f4a0c946774b0d6705e85f15be6a035a12`
- `output/public/csabstruct/bm06/freeze-replaced-before-any-use.json`, the first freeze: `de37ea9c045d15c4258aa423f6d9ee467b3328c07533eaad7b769ee95b81b3d1`
- `experiments/preregistration/public_encoders.json`: `dbf2aabb1cfb452d22ea07c9bcd1e58a0e0d0063872612f5650083d250a36ff0`
- `experiments/public_encoders.py`: `b4c0159bc95ccb28c8b6b3c220faeb0bf7b2a34a8193fb2d14aaffa99d8e59a9`
- The record also pins the three data files, `12` model files and `10` code files. A test traces `encode` and `evaluate` through both real encoder classes, over invented libraries, and finds no repository file with a running function outside that list. Files that are only imported are not pinned.
