# BM-07 · Does context help BGE-M3 on sentence roles that people labelled: Step 2 results (D-157)

> **Status:** encoded and evaluated once, with the frozen commands. The independent D-023 audit confirms all four readings (PR #1696). A component check: no gate, no flag, no default, nothing about our own reports. The reference is the crowd annotators of CSAbstruct; no expert of this project judged anything.

**Result.** The sentence before it as a prefix (P) does not help on either task, and on roles it lowers the figure. Late chunking (L) is better for finding examples and no better for roles. By the row, P leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason, and L stays on it undecided.

- **Row and lane:** BM-07 of `docs/todo-08-evaluation.md`, lane `R313/A618` (2026-12-20), run from the merged freeze `74a1dea0`.
- **Later result (2026-12-20):** BM-09 held the place in the abstract equal, which this run did not, and late chunking is then no better for finding examples; it has left the list of G-03.2 (`docs/discovery/public-place-results-r313.md`).
- **Frozen before any figure:** `docs/discovery/public-context-r313.md`, with the data, arms, rules and choices. No figure was looked at before `evaluate` had run, and nothing was run again after it.
- **Population:** CSAbstruct `dev` and `test` together, `3,375` sentences in `521` abstracts. Fits and examples come from `train`. Intervals are 95 %, from `2,000` draws of whole read abstracts. Readings are taken from unrounded values; the tables show four decimals.

| Arm | What the model reads | Vector |
| --- | --- | --- |
| **S**, the baseline | the sentence alone | first token |
| **P**, prefix | the sentence before it, a blank line, the sentence | first token |
| **L**, late chunking | the whole abstract, encoded once | mean over the sentence's tokens |
| **M**, control for L | the sentence alone | mean over its tokens |

## Task 1: the role of a sentence

Figure: macro-F1 over the five labels, from position, length and the vector. Reference: the labels of the crowd annotators of CSAbstruct.

| Arm | Macro-F1 | S | Arm minus S | Interval | Reading |
| --- | ---: | ---: | ---: | --- | --- |
| P | `0.5923` | `0.6329` | `-0.0406` | `-0.0581` to `-0.0234` | **no better than the sentence alone** |
| L | `0.6390` | `0.6329` | `0.0061` | `-0.0111` to `0.0245` | **no better than the sentence alone** |

- P's whole interval is under `0`: with this prefix the figure falls.
- L's interval reaches above the bar of `0.01`. The row reads "no better" from the difference alone, so a small gain is not ruled out.
- Every fit converged.

## Task 2: examples with the same role

Figure: P@5, the share of the five nearest `train` sentences that have the sentence's role. The pool holds `11,099` sentences. Reference: the same labels.

| Arm | P@5 | S | Arm minus S | Interval | Reading |
| --- | ---: | ---: | ---: | --- | --- |
| P | `0.4740` | `0.4744` | `-0.0004` | `-0.0110` to `0.0101` | **no better than the sentence alone** |
| L | `0.5093` | `0.4744` | `0.0349` | `0.0231` to `0.0478` | **better than the sentence alone** |

This task has no correction for position, so L's gain may be position (see the neighbours' place below).

**Bars, both tasks:** "better than the sentence alone" needs a difference of at least `0.03` and an interval above `0`; "no better than the sentence alone" is a difference under `0.01`; otherwise "not decided".

## What the readings lead to

- **P, no better on both:** it leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason.
- **L, no better on one and better on the other:** it stays on the list of G-03.2 undecided; no other prefix, length or pooling without a new row.
- No flag, gate or default changes.

## Beside the readings, deciding nothing

### Context and pooling apart

| Difference | What it separates | Task 1, macro-F1 | Interval | Task 2, P@5 | Interval |
| --- | --- | ---: | --- | ---: | --- |
| L minus M | context, same pooling | `0.0019` | `-0.0162` to `0.0208` | `0.0737` | `0.0617` to `0.0862` |
| M minus S | pooling, no context | `0.0042` | `-0.0070` to `0.0158` | `-0.0388` | `-0.0463` to `-0.0306` |

- **Task 2: the signs are opposite.** The row says what follows: MV-92's fall cannot be read as the effect of context. Here the context raises P@5, and the mean over the tokens lowers it. This gain, too, may be position.
- **Task 1: the signs are the same**, so the row's condition is not met there. Both differences are small and both intervals include `0`. MV-92 fell in both figures, macro-F1 by `0.2694` and P@5 by `0.1486`. On this data neither L's context nor its pooling is shown to lower macro-F1. P, the other form of context, does.

### Without position and length, and position and length alone

| Features | Macro-F1 | Kappa |
| --- | ---: | ---: |
| S, vectors alone | `0.5794` | `0.4419` |
| P, vectors alone | `0.5623` | `0.4692` |
| L, vectors alone | `0.6332` | `0.5488` |
| M, vectors alone | `0.5699` | `0.4338` |
| Position and length alone | `0.4269` | `0.4629` |
| S, with position and length | `0.6329` | `0.5398` |
| P, with position and length | `0.5923` | `0.5189` |
| L, with position and length | `0.6390` | `0.5564` |
| M, with position and length | `0.6371` | `0.5522` |

Without the position columns L is ahead of S by more than with them. A guess, not tested: L's vectors carry position, which the columns give to every arm in task 1. No interval was computed for these figures.

### Where the neighbours stand

| Arm | Share of the five neighbours in the same fifth of their abstract |
| --- | ---: |
| S | `0.3478` |
| P | `0.4074` |
| L | `0.5224` |
| M | `0.3198` |

L finds far more neighbours from the same place in the abstract than S. How much of its gain on task 2 comes from that was not measured. P also finds more of them, without a gain.

### Each role

F1 is from task 1, P@5 from task 2.

| Role | Sentences | F1: S | P | L | M | P@5: S | P | L | M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| background | 1,174 | `0.7717` | `0.7745` | `0.7771` | `0.7788` | `0.5814` | `0.6361` | `0.6169` | `0.5307` |
| objective | 399 | `0.3964` | `0.2984` | `0.3994` | `0.3975` | `0.3213` | `0.2020` | `0.2792` | `0.2697` |
| method | 1,045 | `0.6334` | `0.6241` | `0.6516` | `0.6455` | `0.3994` | `0.4163` | `0.4555` | `0.4004` |
| result | 629 | `0.6682` | `0.6647` | `0.6936` | `0.6787` | `0.4652` | `0.4452` | `0.5475` | `0.3975` |
| other | 128 | `0.6948` | `0.6000` | `0.6733` | `0.6852` | `0.6281` | `0.4484` | `0.4922` | `0.5563` |

| Role | Recall: S | P | L | M |
| --- | ---: | ---: | ---: | ---: |
| background | `0.7658` | `0.7751` | `0.7734` | `0.7751` |
| objective | `0.3283` | `0.2356` | `0.3233` | `0.3158` |
| method | `0.6737` | `0.6737` | `0.7024` | `0.6900` |
| result | `0.7027` | `0.6995` | `0.7234` | `0.7170` |
| other | `0.5781` | `0.4453` | `0.5312` | `0.5781` |

- P's fall on task 1 is mostly in the two roles with the fewest sentences, objective and other.
- L's gain on task 2 is not in every role: P@5 rises for background, method and result, and falls for objective and other.

### `dev` and `test` apart

| Split | Arm | Macro-F1 | Kappa | P@5 |
| --- | --- | ---: | ---: | ---: |
| dev | S | `0.5965` | `0.4898` | `0.4443` |
| dev | P | `0.5600` | `0.4666` | `0.4481` |
| dev | L | `0.6039` | `0.5090` | `0.4858` |
| dev | M | `0.5984` | `0.5000` | `0.4109` |
| test | S | `0.6872` | `0.6147` | `0.5196` |
| test | P | `0.6409` | `0.5972` | `0.5130` |
| test | L | `0.6918` | `0.6277` | `0.5447` |
| test | M | `0.6944` | `0.6305` | `0.4728` |

| Split | Difference | Macro-F1 | Interval | P@5 | Interval |
| --- | --- | ---: | --- | ---: | --- |
| dev | P minus S | `-0.0365` | `-0.0606` to `-0.0109` | `0.0038` | `-0.0096` to `0.0175` |
| dev | L minus S | `0.0074` | `-0.0174` to `0.0327` | `0.0415` | `0.0253` to `0.0575` |
| dev | L minus M | `0.0056` | `-0.0209` to `0.0333` | `0.0749` | `0.0583` to `0.0903` |
| dev | M minus S | `0.0019` | `-0.0147` to `0.0180` | `-0.0335` | `-0.0428` to `-0.0233` |
| test | P minus S | `-0.0463` | `-0.0715` to `-0.0219` | `-0.0067` | `-0.0229` to `0.0100` |
| test | L minus S | `0.0047` | `-0.0190` to `0.0304` | `0.0251` | `0.0047` to `0.0464` |
| test | L minus M | `-0.0025` | `-0.0277` to `0.0235` | `0.0719` | `0.0518` to `0.0913` |
| test | M minus S | `0.0072` | `-0.0091` to `0.0226` | `-0.0468` | `-0.0596` to `-0.0338` |

On `test` alone L's gain in P@5 is `0.0251`, under the bar of `0.03`. The reading is taken on both splits together.

### S against BM-06's BGE-M3

S minus BM-06 is exactly `0.0` for macro-F1 and for kappa from the vectors alone, and for P@5. The same model ran here in PyTorch on a card and there in ONNX on the CPU. A guess: the vectors differ too little to change a figure (on invented sentences by at most `1.7e-07` in any entry).

`evaluate` read `bm06/results.json` (sha256 `2fdc36c9fad6fc018d1e4599f421b3ed130c385ce2e0b58d308d77e717113fa5`, written 2026-12-20 04:38:37 UTC). **BM-06's result had not been audited when it was read.** If its audit changes these figures, this comparison changes with them; no reading depends on it.

## Limits

- Abstracts are short and are not reports; five coarse roles; crowd labels; one dataset, public since 2019, already read by BM-04 to BM-06.
- Task 2 has no correction for position. Context gives position away, so a gain there may be position.
- A prefix of one sentence is one of many. `677` of the `12,519` prefixes are cut at `256` characters, and the model is not told where the prefix ends.
- L sees the whole abstract and P only one sentence, so P against L does not compare two ways to use the same context.
- Centring uses all sentences of the abstract, so S and M are not free of context either.
- `26` read abstracts also stand word for word in `train`. Task 1 keeps them, which can lift every macro-F1; task 2 leaves `234` train sentences out of the pool.
- Frozen encoder only.

## Run facts

Each command ran once with exit code 0; none was interrupted. The last is the freeze check again, with the flag it needs once step 2 outputs exist.

| Step | Lease | Time |
| --- | --- | --- |
| `verify-freeze`, before | `4e0252bb82` | 4 s |
| `encode` | `c08a4fa0c4` | 185 s (3.1 min) with the lease |
| `evaluate` | `ed3c20191e` | 40 s with the lease |
| `verify-freeze --allow-step2-outputs`, after | `dedaa332b3` | 3 s |

- **Encoding:** one NVIDIA GeForce RTX 3090 (card 0), `float32`, thread cap 2; torch `2.15.0` (CUDA `13.2`), transformers `5.27.1`, tokenizers `0.23.3`, safetensors `0.8.0`, numpy `2.5.5`.
- **Inputs:** `14,708` each for S, P and M, and `2,189` for L. None was cut in any arm.
- **Evaluation:** CPU, thread cap 4, Python `3.12.3`, numpy `2.5.5` (read from the same interpreter after the run; the results file does not store them).
- **Run id:** `3057a2d05833410c9bdc1a14874fef1c`. No llama-swap model was loaded, so there was nothing to unload.
- No vector had length zero, and no draw was left out of any interval.

**The check on invented sentences, on the card, before any text of the dataset:** it passed in every arm.

| Part | Limit | Measured |
| --- | --- | --- |
| Smallest gap between paraphrase and unrelated sentence, S, P, L, M | above `0` | `0.4144`, `0.2087`, `0.1558`, `0.2394` |
| A sentence alone and in a batch, largest difference in any arm | `1e-4` | `1.5e-07` |
| S against the ONNX copy | `1e-4` | `1.7e-07` |
| Smallest change by context, P and L | over `1e-4` | `0.0400`, `0.0250` |

sha256 of the private outputs in `output/public/csabstruct/bm07/`:

- `results.json`: `7dd22c02bf886ab93c342e077c6d07eda4b2fd4cab0c2308e8217875aae685bc`
- `encode/done.json`, which holds the sha256 of every block: `932d1363aff588a260a571ac65822ac04fb69668900146f2abe8aa636c01f41a`
- `encode/run.json`: `9fb7defd55d0ad2fafb1868b326016cc503384a888756eb84fa346d503b4e872`
- `encode/*.npz`, 52 files, by the sha256 of the output of `sha256sum *.npz` inside the folder: `ec104b295f5cfd7aaf1fa5ad9fa0d1580375641429196303c7c643298d327ef5`
- `freeze.json`, unchanged: `f4378ca23f5d79bf3dd170dfcaddd2bec72bfde76b4929632add0ae67fbf6af4`
- `invented-onnx.npy`, unchanged: `69d2150556f92a11f8e41a08ea30911364a18a62a0efebff2dc40e8c48da61a5`
- `encode/run.lock` is empty.
