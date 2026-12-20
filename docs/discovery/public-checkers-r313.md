# BM-02 · The two support checkers against human labels on public data: Step 1 freeze (D-155, D-034)

> **Status:** frozen before any score. No text of the dataset has gone through a model, an encoder or a tokenizer, and no similarity or overlap figure exists. A component check: no gate, no flag, no threshold, nothing about our own reports. No expert of this project judged anything; the labels are the dataset's own.

- **Row and lane:** BM-02 of `docs/todo-08-evaluation.md`, lane `R313/A612` (2026-12-20), under D-155.
- **Module:** `experiments/public_checkers.py` with `fetch`, `count`, `freeze`, `verify-freeze`, `score`, `evaluate`. Caller: its command line; unwired by design (D-155).
- **Run record:** `experiments/preregistration/public_checkers.json`, in the form of MV-125's: the freeze with its sha256. It counts as confirmed when this PR is reviewed and merged (D-034); the module checks the record's status, its sha256 and its content, and cannot check the merge itself.

## Question

Every figure of the two checkers so far is read against links that models built. Where people have marked the evidence: (A) does a checker tell a supported claim from one that is not, and (B) does it find the evidence sentence better than plain similarity does?

## Data

SciFact (Wadden et al. 2020, arXiv 2004.14974): claims written from citation sentences, each with the abstracts it cites and the evidence sentences that annotators marked. One GET of the archive named in the row, with size and sha256 checked before unpacking. Three files were read out by exact name into the gitignored `output/public/scifact/`; the archive's `17` file names are pinned, and nothing else in it was opened.

Licences, read in `LICENSE.md` of `github.com/allenai/scifact`: claims and evidence annotations CC BY 4.0; abstracts ODC-By 1.0. No claim or abstract sentence is in this repository.

| | Claims | Pairs | SUPPORT | CONTRADICT | NO_EVIDENCE |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 809 | 919 | 370 | 194 | 355 |
| dev | 300 | 340 | 138 | 71 | 131 |

`5,183` abstracts. Every hash and count equals the row.

**One thing the row does not say.** Dev claim `1245` lists the same `NO_EVIDENCE` abstract twice. The row's `340` and `131` count it twice; the distinct pairs are `339` and `130`, so `1,258` of the `1,259` pairs are distinct. The row's figure is kept, the case is pinned, and any other repeat refuses. It is one of `751` pairs that are not supported, and it is not in part B.

**Agreement of the annotators**, from the paper: Cohen's kappa `0.75` for the label (`232` pairs labelled twice) and `0.71` for the marked sentences. No checker can be expected to do better than the labels allow.

## Step 2 will score

| Input | Number | For |
| --- | ---: | --- |
| Part A: whole abstract and claim | 1,259 | each checker |
| Part B: one sentence and claim, from the 508 SUPPORT pairs | 4,774 | each checker, and the two similarity rivals |

That is `12,066` checker inputs. A batch holds at most `32` inputs and obeys MV-125's bound `n × L × L ≤ 10,485,760` (`2` prompts at `2,048` tokens). Results are written in blocks of `128` inputs.

## Rules of the row (unchanged)

| Part | Figure | Reading |
| --- | --- | --- |
| A | ROC-AUC of SUPPORT against the rest, all pairs | "separates supported claims": AUC ≥ `0.80` and interval low ≥ `0.75`. "does not separate them": AUC < `0.70`. Otherwise "not decided" |
| B | Mean average precision, checker minus the better similarity rival | "finds evidence better than similarity": difference ≥ `0.05` and interval low > `0`. "no better than similarity": difference < `0.02`. Otherwise "not decided" |

Intervals are 95 %, from `2,000` draws of whole claims. Readings are taken from unrounded values. Each input gives exactly one reading: a figure that is not a finite number meets no bar, and `evaluate` refuses such scores before any figure.

What follows from the readings, for each checker: failing A or B means it is not offered again as evidence about support without a new reason in a decision. Passing both, while it is weak on our own pairs, points at our model-built reference or at the genre. Anything else closes nothing.

Beside the readings, deciding nothing: SUPPORT against CONTRADICT and against NO_EVIDENCE apart; train and dev apart; the train cut-off applied to dev; each rival apart; inputs over `512` tokens.

## What the row left open, fixed here

| Point | Choice |
| --- | --- |
| Text | Sentences and claims are stripped at both ends; the title is not used |
| Abstract as one premise | Sentences in file order, joined by one space |
| Several rationales in a pair | The union of their sentence numbers |
| Word overlap | Words are runs of `a-z0-9` in lower case, each counted once; the score is the share of the claim's words that the sentence contains |
| Ties in average precision | The expected value over all orders of the tied sentences, in closed form. The random arm is the same formula with every sentence tied |
| Mean | Each SUPPORT pair counts once |
| Draws | Seed `155002`; one set over all `1,109` claims, used for both parts, every arm and every figure beside |
| Better rival | The higher mean on all SUPPORT pairs, BGE-M3 on a tie; chosen once and kept in every draw |
| Cut-off | The train score with the best balanced accuracy, the lowest on a tie |
| FactCG over `2,048` tokens | The run refuses before any score (D-125) |
| FactCG premise over `550` words | Scored whole and counted. The authors would cut it into chunks, but the row says the premise is the whole abstract |
| NLI over `512` tokens | Only the premise is cut, at its end; counted |

## Reuse

- **By import:** MV-125's prompt, length constants, batching rule and control; MV-115's label indices, NLI polarity control and snapshot pins; BM-04's encoder and its opener (no proxy, no redirect).
- **Private paths:** importing MV-125 and MV-115 defines path constants of private folders, but opens no file there (measured with an audit hook, and tested). So nothing had to be copied.
- **Written out:** the two tokenizer calls. In those modules they sit inside functions bound to private data.
- **A difference in the FactCG control:** MV-115's two-pair polarity check is not used for FactCG. It expects an identical pair to score above `0`, which holds for the plain-pair call but not for the published format (median of identical pairs in MV-125's own control: below `0`). MV-125's audited 24-pair control with its margin is used instead. The NLI model keeps MV-115's check.

## Was SciFact in the checkers' training data?

**No source names it for either checker.** These are the lists the authors give; none of them can prove absence.

| Model | Stated training data | Source |
| --- | --- | --- |
| FactCG-DeBERTa-v3-Large | A subset of ANLI, MiniCheck's C2D and D2C, and the authors' CG2C data built from HotpotQA, MuSiQue and the D2C documents | Paper (arXiv 2501.17144, sections 5 and 6); `train.sh` at commit `41f18541`. The model card lists no training data |
| MiniCheck's data, used above | C2D: about `400` Wikipedia claims. D2C: about `300` Google News articles, science among the topics | Paper (arXiv 2404.10774, appendix D) |
| DeBERTa-v3-large NLI | MultiNLI, Fever-NLI, ANLI, LingNLI, WANLI; `885,242` pairs | Model card at the pinned snapshot `b3546ea6` |
| DeBERTa-v3-large, the base of both | Wikipedia, BookCorpus, CCNews, Stories, OpenWebText | Paper (arXiv 2111.09543, appendix A.2) |

The word "SciFact" does not occur in the FactCG, MiniCheck, WANLI, LingNLI, ANLI or DeBERTa-v3 papers as read on 2026-12-20. It could not be established whether single abstracts or claims reached the base model through web text.

## Limits

- Biomedical abstracts are not reports, and this is one dataset.
- The claims were written from citation sentences. Many contradicted claims are negations written by annotators, so claims are not fully independent of each other; the draws treat each claim as one unit.
- The dataset has been public since 2020.
- FactCG's `2,048`-token stop can still refuse in Step 2: prompt lengths are unknown, because no tokenizer has seen the data.

## Step 2 (after the independent review and merge)

Two interpreters are needed: `torch` is only in `/work/embed-write-train/venv`, `onnxruntime` only in `/work/embed-write/.venv`. So `score` has two parts. They do not depend on each other and may run side by side; `evaluate` needs both. No llama-swap model is loaded, so there is nothing to unload.

| Command | Claim | Lease estimate | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 3 min | about 4 s here |
| `score --part checkers` | `gpu.3090:1`, `cpu:2` | 8 min | 2 to 4 min expected, from MV-125's 3 to 5 ms for a prompt |
| `score --part similarity` | `cpu:4` | 20 min | about 10 min expected: 640 invented sentences took 72 s on the loaded machine |
| `evaluate` | `cpu:2` | 5 min | not measured; under a minute expected |

```sh
# run from a checkout that holds the merged freeze (D-123 item 1)
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write BM-02 verify-freeze (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.public_checkers verify-freeze --out /work/embed-write/output/public/scifact --record experiments/preregistration/public_checkers.json
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 8m -n "embed-write BM-02 step 2 score checkers (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.public_checkers score --part checkers --out /work/embed-write/output/public/scifact --record experiments/preregistration/public_checkers.json
/work/gpuqueue/bin/gq run -c cpu:4 -e 20m -n "embed-write BM-02 step 2 score similarity (thread cap 4)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.public_checkers score --part similarity --out /work/embed-write/output/public/scifact --record experiments/preregistration/public_checkers.json
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write BM-02 step 2 evaluate (thread cap 2)" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.public_checkers evaluate --out /work/embed-write/output/public/scifact --record experiments/preregistration/public_checkers.json
```

`score --part checkers` runs the controls of both checkers on invented pairs first and stops if either fails. It refuses any card but an RTX 3090 in bfloat16. After an interruption the same command continues at the first missing block, and only if the freeze, the card and the library versions are the same; otherwise it refuses. `score --part similarity` writes once at the end and simply starts again. Both run with remote sockets denied.

## Checks made in Step 1

- **Tests first:** `f7d784c2` holds tests alone, `47` of `47` error (module missing; lease `8ab057c749`). `37d78aa5`, tests alone: `49` of `49` error (the pinned repeat is missing; lease `81ec684df8`). `60734407`, test alone: `1` of `6` in its class errors (lease `0175b2fbe1`).
- **Real models on invented text, CPU** (lease `94ce8c96ad`): both controls pass. On a premise of `1,180` tokens the NLI call gives the same ids as MV-115's call and keeps the whole claim.
- **Real encoder on invented text:** leases `46383ae614` and `afed26b55d` (rate).
- **Freeze and `verify-freeze`:** lease `a3b811622a`, `ok = true`. Earlier freezes of this lane (`96928762e4`, `fb0ce6ec29`) were replaced before review; no score existed at any point.
- Checks at the final head are in the PR.

## Pinned hashes (sha256)

- `output/public/scifact/freeze.json`: `3c5d36464a0940825590e284cc19718be4813a70592765e53383e1198c31e424`
- `experiments/preregistration/public_checkers.json`: `1eb1bc00795f25385af9e01dc7cdf16707e64364b854c5aff2d7de7f952d6d79`
- `experiments/public_checkers.py`: `30094323080d353bb694efcbf5fbb4b365bc0ca5d110f03b54c796ccaaa12841`
- The record also pins the archive, the three data files, `18` model files and `15` code files. A test traces a full invented run and finds no repository file outside that list. The rest of the import closure is not pinned; the constants taken from it are in the freeze by value.
