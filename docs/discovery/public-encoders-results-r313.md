# BM-06 · Two embedding candidates against BGE-M3 on sentence roles that people labelled: Step 2 results (D-156)

> **Status:** encoded and evaluated once, with the frozen commands; the independent D-023 audit confirms all four readings (PR #1695, `60,925` values compared, `0` differ). A component check: no gate, no flag, no default, nothing about our own reports. The reference is the crowd annotators of CSAbstruct; no expert of this project judged anything.

**Result.** Neither candidate carries the sentence roles better than BGE-M3, for a classifier or for finding examples. All four readings are "no better than BGE-M3". By the row, both candidates leave the list of G-03.1 unless a decision gives a new reason.

- **Row and lane:** BM-06 of `docs/todo-08-evaluation.md`, lane `R313/A615` (2026-12-20), run from the merged freeze `a4ae98b0`.
- **Frozen before any candidate saw the data:** `docs/discovery/public-encoders-r313.md`, with the models, rules and choices. Nothing was changed, and no figure was looked at before `evaluate` had run.
- **Population:** CSAbstruct dev and test together, `3,375` sentences in `521` abstracts. Fits and the pool of examples come from train.
- **Intervals** are 95 %, from `2,000` draws of whole read abstracts. Readings are taken from unrounded values; the tables show four decimals.

## Task 1: the role from the vector

Figure: macro-F1 over the five labels, from BM-05's converged fit on all `11,333` train sentences. Reference: the labels of the crowd annotators of CSAbstruct.

| Candidate | Macro-F1 | BGE-M3 | Difference | Interval | Reading |
| --- | ---: | ---: | ---: | --- | --- |
| Qwen3-Embedding-0.6B | `0.5622` | `0.5794` | `-0.0172` | `-0.0362` to `0.0026` | **no better than BGE-M3** |
| modernbert-embed-base | `0.5776` | `0.5794` | `-0.0018` | `-0.0203` to `0.0159` | **no better than BGE-M3** |

Both intervals include `0`, so task 1 does not show that either candidate is worse. For modernbert-embed-base the interval also reaches above the `0.01` bar; the row takes this reading from the difference, not from the interval.

All three fits converged, so the reading "not decided: the fit did not converge" does not apply.

## Task 2: examples with the same role

Figure: P@5, the share of the five nearest train sentences that have the sentence's role. The pool has `11,099` train sentences; `234` with the text of a read sentence are left out. Reference: the same crowd labels.

| Candidate | P@5 | BGE-M3 | Difference | Interval | Reading |
| --- | ---: | ---: | ---: | --- | --- |
| Qwen3-Embedding-0.6B | `0.4440` | `0.4744` | `-0.0304` | `-0.0408` to `-0.0204` | **no better than BGE-M3** |
| modernbert-embed-base | `0.4443` | `0.4744` | `-0.0301` | `-0.0390` to `-0.0213` | **no better than BGE-M3** |

Both intervals lie wholly below `0`: on this data both candidates find fewer examples with the same role than BGE-M3 does. The row has no separate reading for "worse".

**Bars, for both tasks, candidate minus BGE-M3:** "better than BGE-M3" needs at least `0.03` and an interval above `0`; "no better than BGE-M3" is under `0.01`; otherwise "not decided".

## What the readings lead to

- **Both candidates are no better on both tasks.** For this case the row says: "it leaves G-03.1's list unless a decision gives a new reason."
- No default, flag or gate changes.

## Does BGE-M3 repeat BM-05?

**Yes, on both splits.** Its kappa is `0.385` on dev and `0.528` on test, the figures of BM-05. They equal the values stored in `fit.json` to the last digit, and all `3,375` predicted roles are the same.

## Beside the readings, deciding nothing

**Dev and test apart:**

| Split | Model | Macro-F1 | Kappa | P@5 |
| --- | --- | ---: | ---: | ---: |
| dev | BGE-M3 | `0.5439` | `0.3847` | `0.4443` |
| dev | Qwen3-Embedding-0.6B | `0.5298` | `0.3696` | `0.4162` |
| dev | modernbert-embed-base | `0.5489` | `0.3847` | `0.4180` |
| test | BGE-M3 | `0.6354` | `0.5279` | `0.5196` |
| test | Qwen3-Embedding-0.6B | `0.6134` | `0.5095` | `0.4858` |
| test | modernbert-embed-base | `0.6234` | `0.5161` | `0.4839` |

| Split | Candidate minus BGE-M3 | Macro-F1 | Interval | P@5 | Interval |
| --- | --- | ---: | --- | ---: | --- |
| dev | Qwen3-Embedding-0.6B | `-0.0141` | `-0.0412` to `0.0099` | `-0.0281` | `-0.0412` to `-0.0147` |
| dev | modernbert-embed-base | `0.0049` | `-0.0187` to `0.0266` | `-0.0264` | `-0.0381` to `-0.0150` |
| test | Qwen3-Embedding-0.6B | `-0.0219` | `-0.0537` to `0.0094` | `-0.0338` | `-0.0498` to `-0.0171` |
| test | modernbert-embed-base | `-0.0120` | `-0.0407` to `0.0146` | `-0.0357` | `-0.0500` to `-0.0219` |

**Test is easier than dev for all three models**, on every figure. So the gap that BM-05 left unexplained is not special to BGE-M3. It stays unexplained. A guess, not tested: the labels of test may be cleaner, because the dataset's paper reports the highest confidence scores there.

**Kappa on dev and test together:** BGE-M3 `0.4419`, Qwen3-Embedding-0.6B `0.4254`, modernbert-embed-base `0.4370`.

**Each role,** dev and test together, without intervals:

| Role | Sentences | F1: BGE-M3 | Qwen3 | ModernBERT | P@5: BGE-M3 | Qwen3 | ModernBERT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| background | `1,174` | `0.6892` | `0.6821` | `0.6788` | `0.5814` | `0.5659` | `0.5371` |
| objective | `399` | `0.3982` | `0.3592` | `0.4357` | `0.3213` | `0.2055` | `0.2737` |
| method | `1,045` | `0.5709` | `0.5657` | `0.5684` | `0.3994` | `0.4000` | `0.3891` |
| result | `629` | `0.5624` | `0.5438` | `0.5542` | `0.4652` | `0.4184` | `0.4350` |
| other | `128` | `0.6762` | `0.6603` | `0.6507` | `0.6281` | `0.5547` | `0.6219` |

| Role | Recall: BGE-M3 | Qwen3 | ModernBERT |
| --- | ---: | ---: | ---: |
| background | `0.6780` | `0.6789` | `0.6831` |
| objective | `0.3409` | `0.2957` | `0.3484` |
| method | `0.6144` | `0.6077` | `0.6163` |
| result | `0.5803` | `0.5628` | `0.5612` |
| other | `0.5547` | `0.5391` | `0.5312` |

"Objective" is the weakest role for all three models in both tasks. The largest gap to BGE-M3 is Qwen's P@5 there.

**Cost on the card:**

| | Seconds for 1,000 words | Peak memory (GB) | Cut inputs |
| --- | ---: | ---: | ---: |
| Qwen3-Embedding-0.6B, RTX 3090 | `0.159` | `4.27` | `0` |
| modernbert-embed-base, RTX 3090 | `0.047` | `0.81` | `0` |

BGE-M3 took `13.6` seconds for 1,000 words, with `0` cut inputs, but on four CPU threads of a crowded machine. That says nothing about its speed against the candidates.

**Zero vectors after centring:** `0` for every model, in the pool and among the read sentences.

## Limits

- Abstracts are not reports; five coarse roles; crowd labels; one dataset, public since 2019.
- **Shared abstracts:** `26` of the `521` read abstracts also stand word for word in train. Task 2 leaves their sentences out of the pool. Task 1 fits on all of train, as the row says, which can lift every macro-F1 and favour a model that makes a known sentence easier to recognise.
- **Possible exposure:** no source names CSAbstruct for either candidate. modernbert-embed-base may well have seen the abstracts, without role labels; for Qwen3-Embedding-0.6B this could not be established. For BGE-M3 it was not looked up.
- L2 is not tuned for vectors of different length (`768` against `1,024`).
- Frozen encoders only. On our own sentences MV-92 found the trained representation better for examples.
- One size, one prefix and one pooling for each candidate, as frozen. Other settings were not tried and need a new row.
- Speed and memory describe this card, batch size and number format, not a product setting.

## The run

All times are UTC on 2026-12-20. Every command is the frozen one and ended with exit code 0.

| Step | Lease | Start to end | Load average at start | At end |
| --- | --- | --- | --- | --- |
| `verify-freeze` | `83acc6c65b` | before the first encoding | | |
| `encode` BGE-M3 | `344d95885d` | 03:09:08 to 04:22:51 | 59.97, 47.60, 39.06 | 13.41, 24.91, 39.21 |
| `encode` Qwen3-Embedding-0.6B | `7604e3011c` | 04:36:26 to 04:37:38 | 7.71, 10.16, 21.64 | 5.94, 9.13, 20.45 |
| `encode` modernbert-embed-base | `8210b9181c` | 04:37:38 to 04:38:07 | 5.94, 9.13, 20.45 | 5.49, 8.70, 19.95 |
| `evaluate` | `7f1d877a71` | 04:38:19 to 04:38:37 | | |

- **Order:** BGE-M3 went first, because `gq` predicted the card for 03:42, 33 minutes away (asked with lease `172e50f2a9`, cancelled at once). The candidates followed one after the other.
- **BGE-M3 took 74 minutes, not about 43,** on a loaded machine. Its lease was revised and not exceeded. The time is not used for a comparison.
- **Beside the candidates:** nothing of this lane ran. No other embed-write lease was running when either started. One of the BM-07 review (`430906475c`, one CPU thread) began during Qwen's run and lasted 6 seconds. Another project held four CPU threads for about 44 seconds of Qwen's run, and two A2000 cards were in use throughout.
- **Each encoding is one uninterrupted run** of `14,708` sentences (`321,316` words).
- **Check on invented sentences:** passed before each run. The largest difference between a sentence alone and in a batch was `3.5e-07` for Qwen, `1.8e-07` for modernbert-embed-base and `0` for BGE-M3, against a limit of `1e-4`.
- **Fits:** `111` iterations for BGE-M3, `103` for Qwen and `90` for modernbert-embed-base, each with a final gradient under `1e-5`.
- **Card and libraries:** one NVIDIA GeForce RTX 3090 (card 0), float32, CUDA 13.2, torch 2.15.0, transformers 5.27.1, safetensors 0.8.0, tokenizers 0.23.3, numpy 2.5.5, thread cap 2. BGE-M3: onnxruntime 1.32.0, tokenizers 0.23.3, numpy 2.5.5, thread cap 4.
- No llama-swap model was loaded, so there was nothing to unload.

## Outputs (sha256)

In `output/public/csabstruct/bm06/`, private. The freeze is `8b5cba33a641d04f442d3fb7b0bb51f4a0c946774b0d6705e85f15be6a035a12`, unchanged. The three `run.lock` files are empty.

```text
2fdc36c9fad6fc018d1e4599f421b3ed130c385ce2e0b58d308d77e717113fa5  results.json
bb6fe17d65d1da1e2d38b70c1037b65dec86158be960f170ae290b9f4f6cf15d  encode-bge-m3/dev-000.npz
42600f468175aaad50436fe144ab51bef78eea284872fe42556ddccb1ae1b641  encode-bge-m3/dev-001.npz
7128133a1375ec7402eceac44c495a785243f69b4a6bf6e11230424262a54856  encode-bge-m3/done.json
2f6487e4a374e697b341e952464d725dde7f56aa70aa85a7b759eaca599abe6c  encode-bge-m3/run.json
dedeea705f31ac936e63e688c890f08a88add0d4dbbe3edafe69f1316196ba55  encode-bge-m3/test-000.npz
c2f4b28bd9448ead00be3a1bbba6a60288eb03ab2cec560295928e3d4aa48c28  encode-bge-m3/test-001.npz
638c94aaf9021b0f1e1a8f1ac10e852e310dd9d7d0ed497a2cc86d6e0b62ba2e  encode-bge-m3/train-000.npz
f9acabc5d8e853af8dcc95263df9a3a50b92939bbdc37a678f2808f42dc8a410  encode-bge-m3/train-001.npz
f91fc1a008dcb5ae1d76fe45e7ba09c9336b5edfdae6095ed0786e1f1d35edd2  encode-bge-m3/train-002.npz
2d5d950f669f7a7439b625d300f54b50ed69970ff5547806db5bb34d2e42c23d  encode-bge-m3/train-003.npz
6b0c444d873d38ff68054d99bc0d1605c7b508adf3759e9bd62d853ec9a1151d  encode-bge-m3/train-004.npz
4f07cbc42ea1aeb898586bd7d7b00f5f9dfdb8d23c1d0c17d204f6e2bf94e31c  encode-bge-m3/train-005.npz
3bc72aa6745e85ad3537aa6e454f74e3fb5879eb56e9ae024c363db8eb29b573  encode-bge-m3/train-006.npz
d68589fde914e329a44934e92230c25d98336820fc79b7e0f191097712e1be65  encode-bge-m3/train-007.npz
a534602d5a0ceb279cab9de10db776241a80433a2ecce3450a1f2945e1f39a80  encode-bge-m3/train-008.npz
62f75abe42091f335a418c8ffe1e5373ed14008d4e4d9cbb6056c8ce5e1a429c  encode-bge-m3/train-009.npz
1089db4db02a857e5fb52599087d9b89c8bbb51fe07d3c7b6a6fff5f77a38989  encode-bge-m3/train-010.npz
289ffc2cb750d5685f7de079cde44ce1f13c877e7e821883ccee83fd55b9933c  encode-bge-m3/train-011.npz
d0fe55f084a6883d0b3aa933d97b0a12affc0b08c21efb8b64afea2dae1162ce  encode-modernbert-embed-base/dev-000.npz
3777b8c5baa366c5ee56a6eaf14133d7d5bb20df2db6dbb8bc584864ea1acc7c  encode-modernbert-embed-base/dev-001.npz
dfc0660f657562e196d5026dc2e39f6e8f949c746c1191657b333cc888baa829  encode-modernbert-embed-base/done.json
61ae26f19f15e4e2c2d43d0dc21e4a2eb249cf36922134729d4e874bcd3b37c4  encode-modernbert-embed-base/run.json
3f7297b2a671365f8f8916dc6f4eb1b352d5e8e977089f582699bf11f6138625  encode-modernbert-embed-base/test-000.npz
4bff8b4ad0de152f8d8a755469a567d7ea990b11074e388344e0d21e4844ac9f  encode-modernbert-embed-base/test-001.npz
72ca4c1bef0b518cab8f6a1f099345cbb302a8faa0d8112791f3137d70d8a270  encode-modernbert-embed-base/train-000.npz
6878bb15be0b9d7e9d722e3a1fc896d323ac3cf9ae41a68b0978c6f4f00b9170  encode-modernbert-embed-base/train-001.npz
52563221b64e7023bf5dc84e99123aca534a052ce38003da7a43a0bfe1260c87  encode-modernbert-embed-base/train-002.npz
c78a18507aaae17d5ad4018b4ea33009e36f13010b1bac762444907eada2d283  encode-modernbert-embed-base/train-003.npz
f5e784965cca10201d29d30f8a2d7991b07e97382475021c8a6649500aeb5da6  encode-modernbert-embed-base/train-004.npz
17f90f1c561d07dec476a97c7a67cf0d7d659a1fb1c7587c67ba4a93ead88c1b  encode-modernbert-embed-base/train-005.npz
7896d89dd7241320d71d8c76e28a0bb5d32d6f207c02480a5a3ecb27d8260136  encode-modernbert-embed-base/train-006.npz
2e5dff5c980dc9c0b188cb3adf3e796d3c74cb63e31df570b8b0b0c40dcbd978  encode-modernbert-embed-base/train-007.npz
fec88246647399cd1c5f559d66fdb29db7e41a54ffe56f9055888dd148d9113e  encode-modernbert-embed-base/train-008.npz
b05e67e9b4b62d7c8470447b57639b3f609e583877aabc03f1f6aab60b6e90da  encode-modernbert-embed-base/train-009.npz
f1e116678d0908b03d53bbb97823b07faf14035e77e3b303c48d8f6a4fe982fa  encode-modernbert-embed-base/train-010.npz
36e5acd2fdddd0174b68085dc6055d9cbb372e08453bca3ab849880fa8ea0251  encode-modernbert-embed-base/train-011.npz
52f456c298caee6a6f6d5dd7414778932811867c12b0896be39f56f7947c978c  encode-qwen3-embedding-0.6b/dev-000.npz
d6c991ee044520be9473a5177369a9311ef9ce80838f40c2c7d387500b40f8db  encode-qwen3-embedding-0.6b/dev-001.npz
d714d9dd6cd991c179f8940ee4fdbc66854c4688f500fb1ca0f16fe79e8167c3  encode-qwen3-embedding-0.6b/done.json
21851d2ea1e8ea72363fc2508b4fdef87907259016dab06848ce8975c82e6e8e  encode-qwen3-embedding-0.6b/run.json
5e218f14f88a8a99f15a4dc24622ab62c82685e0eb3a12a4b06d691d6942b4b6  encode-qwen3-embedding-0.6b/test-000.npz
306c69bca2d1bfa362bdb6e3893abb4cfbbdc58f3bbe4f911e500d39c0b9174c  encode-qwen3-embedding-0.6b/test-001.npz
f828ccc5c693e1a7c004d55c1f376ad83cde9c20bcd7037d3b81516b53d7409a  encode-qwen3-embedding-0.6b/train-000.npz
a7b7c9653e45ddccb68b72529251ec34eb00da6fff99949431542933f06cc75e  encode-qwen3-embedding-0.6b/train-001.npz
bbd803aacd619188d4a05f079674308664e823daee2ae857b2a0bc300979ae65  encode-qwen3-embedding-0.6b/train-002.npz
1783eca888ef6286dbe09bb439c04335952aaec7d220eecc3db570f6257aef2a  encode-qwen3-embedding-0.6b/train-003.npz
6f256de405f5bc2b56fb51b9288ae2d7cbd6ba35165bca7714d2569c859fce04  encode-qwen3-embedding-0.6b/train-004.npz
6f638e44d9bda2e2f44d3a62209fb3f7da138a0d9260fa9e604e460f8df880a0  encode-qwen3-embedding-0.6b/train-005.npz
d6e8f05176669c9306a6dbc7d01754e43bb9f52dc1454a9888887c0c5cd3159b  encode-qwen3-embedding-0.6b/train-006.npz
2a9b1919013422f9d9bd85ec68bc9b0918210d11b0868586bc96f18ba61c5ff2  encode-qwen3-embedding-0.6b/train-007.npz
57126c0569242c089c09d84066f203a1125d486d6c1014398b095c361ccd047e  encode-qwen3-embedding-0.6b/train-008.npz
dee52c1f2333ffbade551080cb84766fdd3d6a1445d715adc26a0ecdcb3f00ad  encode-qwen3-embedding-0.6b/train-009.npz
1ebb3b21867e97a10b47a790ab8c63d459a76e06d5506146d6eed46c88167915  encode-qwen3-embedding-0.6b/train-010.npz
58317402482a6d7b8e64b7658d73806d6a0cbb498f4fdf645837df9c2a59204d  encode-qwen3-embedding-0.6b/train-011.npz
```
