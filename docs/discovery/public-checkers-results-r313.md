# BM-02 · The two support checkers against human labels on public data: Step 2 results (D-155)

> **Status:** scored and evaluated once, with the frozen commands; the independent D-023 audit confirms all four readings (PR #1692, `issuecomment-7878950846`: `151` values recomputed, `0` differ). A component check: no gate, no flag, no threshold, nothing about our own reports. The reference is SciFact's annotators; no expert of this project judged anything.

**Result.** Both checkers separate supported claims from the others when they read the whole abstract. Neither finds the evidence sentence better than plain similarity does. By the row, neither is offered again as evidence about support without a new reason in a decision.

- **Row and lane:** BM-02 of `docs/todo-08-evaluation.md`, lane `R313/A614` (2026-12-20), run from the merged freeze `fff1554a`.
- **Frozen before any score:** `docs/discovery/public-checkers-r313.md`, with the data, rules and choices. Nothing was changed, and no figure was looked at before `evaluate` had run.
- **Population:** SciFact train and dev together, `1,109` claims. Intervals are 95 %, from `2,000` draws of whole claims. Readings are taken from unrounded values; the tables show four decimals.

## Part A: supported claims against the rest

The premise is the whole abstract. Figure: ROC-AUC of SUPPORT against CONTRADICT and NO_EVIDENCE together, `1,259` pairs. Reference: the label given by SciFact's annotators.

| Checker | AUC | Interval | Reading |
| --- | ---: | --- | --- |
| FactCG-DeBERTa-v3-Large | `0.8893` | `0.8704` to `0.9079` | **separates supported claims** |
| DeBERTa-v3-large NLI | `0.8785` | `0.8578` to `0.8981` | **separates supported claims** |

Bars: "separates supported claims" needs an AUC of at least `0.80` and an interval that starts at `0.75` or above; "does not separate them" is an AUC under `0.70`; otherwise "not decided".

**Long premises, to be read with FactCG's figure:** `10` premises have over `550` words. The authors' code would cut them into chunks; here they were scored whole, as the row says.

**Cut premises, to be read with the NLI model's figure:** in `166` of the `1,259` pairs it did not see the end of the abstract (cut at `512` tokens, as frozen). The reading does not depend on it: the auditor finds an AUC of `0.8805` on the uncut pairs and `0.8940` on the cut ones. *(Added by the planner after the audit, its first minor finding.)*

## Part B: the evidence sentence

The premise is one sentence. Figure: mean average precision over the `508` SUPPORT pairs (`4,774` sentences). Reference: the sentences marked by SciFact's annotators.

| Ranked by | Mean average precision | Interval |
| --- | ---: | --- |
| FactCG-DeBERTa-v3-Large | `0.7538` | `0.7297` to `0.7781` |
| DeBERTa-v3-large NLI | `0.7421` | `0.7169` to `0.7696` |
| BGE-M3 cosine, the better rival | `0.7489` | `0.7247` to `0.7723` |
| Word overlap | `0.6584` | `0.6327` to `0.6828` |
| Random order (expected value) | `0.3986` | `0.3873` to `0.4106` |

| Checker | Minus BGE-M3 cosine | Interval | Reading |
| --- | ---: | --- | --- |
| FactCG-DeBERTa-v3-Large | `0.0050` | `-0.0211` to `0.0315` | **no better than similarity** |
| DeBERTa-v3-large NLI | `-0.0067` | `-0.0354` to `0.0212` | **no better than similarity** |

Bars, against the better of the two similarity rivals: "finds evidence better than similarity" needs a difference of at least `0.05` and an interval above `0`; "no better than similarity" is a difference under `0.02`; otherwise "not decided".

**Against random order,** stated beside the reading as the row asks: FactCG `0.3552` (`0.3297` to `0.3801`) and NLI `0.3435` (`0.3170` to `0.3700`). Neither interval includes `0`.

## What the readings lead to

- **Both checkers fail part B.** The row says that a checker which fails A or B is not offered again as evidence about support without a new reason in a decision. This now holds for both.
- The row's other consequence, for a checker that passes both parts, applies to neither.
- No flag, gate or threshold changes.

## Beside the readings, deciding nothing

**The two kinds of unsupported pair, and the two splits (part A, AUC):**

| SUPPORT against the rest, in | Pairs | FactCG | Interval | NLI | Interval |
| --- | ---: | ---: | --- | ---: | --- |
| CONTRADICT only | 773 | `0.8059` | `0.7729` to `0.8375` | `0.9377` | `0.9181` to `0.9540` |
| NO_EVIDENCE only | 994 | `0.9348` | `0.9196` to `0.9487` | `0.8462` | `0.8209` to `0.8707` |
| train | 919 | `0.8839` | `0.8606` to `0.9065` | `0.8800` | `0.8554` to `0.9022` |
| dev | 340 | `0.9029` | `0.8663` to `0.9374` | `0.8767` | `0.8326` to `0.9143` |

The two checkers are weaker in opposite places: FactCG against contradicted claims, the NLI model against abstracts without evidence. A guess, not tested: FactCG only learns "grounded" or "not grounded", while the NLI score subtracts a logit for contradiction.

**The cut-off with the best balanced accuracy on train, applied to dev:**

| Checker | Cut-off (logit difference) | Train | Dev |
| --- | ---: | ---: | ---: |
| FactCG | `-1.0508` | `0.8026` | `0.8324` |
| NLI | `3.6172` | `0.8124` | `0.8004` |

**Each similarity rival apart (part B, difference in mean average precision):**

| Checker | Minus BGE-M3 cosine | Minus word overlap | Interval, word overlap |
| --- | ---: | ---: | --- |
| FactCG | `0.0050` | `0.0954` | `0.0662` to `0.1234` |
| NLI | `-0.0067` | `0.0837` | `0.0522` to `0.1148` |

**Mean average precision by split:**

| Split | FactCG | NLI | BGE-M3 | Word overlap | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | `0.7596` | `0.7466` | `0.7426` | `0.6625` | `0.4058` |
| dev | `0.7383` | `0.7302` | `0.7657` | `0.6473` | `0.3792` |

**Length of the inputs, in tokens.** FactCG's counts include its prompt text.

| Checker and part | Inputs | Longest | Over `512` | Premise cut |
| --- | ---: | ---: | ---: | ---: |
| FactCG, A | 1,259 | 1,346 | 190 | 0 |
| FactCG, B | 4,774 | 307 | 0 | 0 |
| NLI, A | 1,259 | 1,319 | 166 | 166 |
| NLI, B | 4,774 | 281 | 0 | 0 |

So the NLI model did not see the end of `166` abstracts in part A. No draw was left out of any interval.

## Limits

- Biomedical abstracts are not reports, and this is one dataset. The figures say nothing about our own pairs.
- The claims were written from citation sentences. Many contradicted claims are negations written by annotators, so claims are not fully independent of each other; the draws treat each claim as one unit.
- SciFact's annotators do not always agree: Cohen's kappa is `0.75` for the label and `0.71` for the marked sentences (from the paper, as quoted in the freeze record).
- The dataset has been public since 2020. No source names it as training data of either checker, which cannot prove that it was not used.
- Dev claim `1245` lists one `NO_EVIDENCE` abstract twice, and the row counts it twice. It is not in part B.

## Run facts

The first four commands are the frozen ones, each run once with exit code 0; no run was interrupted. The last is the freeze check again, with the flag it needs once step 2 outputs exist; it also passed.

| Step | Lease | Time |
| --- | --- | --- |
| `verify-freeze`, before | `224beaabc4` | not recorded |
| `score --part checkers` | `801cb05c86` | 160.9 s (2.7 min) |
| `score --part similarity` | `7637532da3` | 1,017.8 s (17.0 min) |
| `evaluate` | `b7a73fdaee` | 6 s with the lease |
| `verify-freeze --allow-step2-outputs`, after | `5ae4da67ae` | not recorded |

- **Checkers:** one NVIDIA GeForce RTX 3090 (card 0), bfloat16 autocast, torch `2.15.0+cu132`, transformers `5.27.1`, thread cap 2. Both controls on invented pairs passed before any dataset text was scored.
- **Similarity:** CPU, thread cap 4, onnxruntime `1.32.0`, numpy `2.5.5`, tokenizers `0.23.3`, Python `3.12.3`. The score file does not store these, so they were read from the same interpreter after the run. The freeze record expected about 10 minutes.
- **Run id:** `c1b9971e363f473093127351973fdfe4`. No llama-swap model was loaded, so there was nothing to unload.

sha256 of the private outputs in `output/public/scifact/`:

- `results.json`: `6d5e90da7bd0b6257d8f59bb4194e6cefaaa8f4012f8fd75cde34e3e9d2d94ba`
- `scores_checkers.json`: `0cb11183f87285d107204f20398307a0870f73f19e4a95d1ca1e39df3d2ca77c`
- `scores_similarity.json`: `939b9a0e12aa291ac38d29ede478445cb57d5e33c6f5c6cb2733335b7ed7870f`
- `control_check.json`: `69fa8f6b4effacfbeccef53a2dad248b60aba5f62e5365572a3164e4b3e7c03c`
- `run.json`: `6103d47bf93ca9a87349b6d11a47775d06e16560b42d54b5f5bb8a16513ea204`
- `blocks/`, 96 files, by the sha256 of the output of `sha256sum *` inside it: `b298286422275b4bb9d26ea73bf0ca19ca7f788ad03fef849ca55ef4eef6b8de`
- `freeze.json`, unchanged: `3c5d36464a0940825590e284cc19718be4813a70592765e53383e1198c31e424`
- `run.lock` is empty.

## Tests added with this record

Both are in `tests/test_public_checkers.py`, on invented data, and came from the review of the freeze. The module did not change.

- The whole results file of an invented run is compared with a direct computation. Eight of the reviewer's changes to the module that no test had caught now fail it, among them a cut-off taken from dev, part B intervals drawn by pair, and quantiles `0.05` and `0.95` (lease `53ecd8268d`).
- The test that every repository file that runs is pinned no longer counts files of an environment folder inside the checkout. In a checkout with a `.venv` the old test fails and the new one passes (same lease).
