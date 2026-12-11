# MV-18 · Local reader on sentence moves

R313/A215 completed the offline freeze for step 1. The 161 jobs cover 733 sentences in MV-16’s 40 main-draw sections from 25 documents. MiniMax and DeepSeek both answered 654 sentences in their stored first readings and agreed on 284. Step 1 sent no request to a model or gateway. No local reading exists.

The harness checked the confirmed MV-16 record’s inputs and frozen code. It rebuilt MiniMax’s section views, inventory, five-sentence chunks and numbered prompts through the original functions. The prompt digest covers the UTF-8 bytes of each prompt in main-draw job order, each preceded by its eight-byte big-endian byte length. The freeze contains only hashes, counts and settings.

| SHA-256 input or artifact | Digest |
| --- | --- |
| MV-16 freeze.json | c5ce5e66532ef360b8b46b2ae727d9a126440bd3cebf44ae9d72b3c5d0309b1d |
| MV-16 main.jsonl | a6c1d310a3a5f603b8a9884693e93558fc94ff19b7f0df43348a53487ec2120e |
| MV-16 results.json | 1d098c123445cf1261442ecebda6c85b1a558689bc9db8202f4757920e9adf6c |
| MV-18 ordered prompts | f91443eead89b7169c16fbcf4408b339afdb29d45fae13d0a5e2cbfdc859ba85 |
| MV-18 module | ee7df31133dfe1eebf6b745aaa4a0a06827805e9f93cb0d7c0f192dcd121a542 |
| MV-18 freeze.json | 59fba2c1cb389680627c81d2051111e66987f75702981f4ebec01a96e1061430 |

The reading order, unrounded bars, document resample, consequences and limits are frozen in [row MV-18](../todo-09-corpus.md#move-inventory). All three pairwise figures and per-move shares use the same three-reader answered sentences. The resample draws from their documents in sorted document-key order. The harness counts undefined draws separately for each pair.

The [record](../../experiments/preregistration/moves_reader_local.json) (a draft until its promotion after D-071) carries the freeze digest. The alias and opt-in await the operator’s naming for this row and review-gated promotion. The later label run claims `llm=<alias>` through `gq run`. A first estimate is 20 minutes for 161 sequential jobs at an assumed five seconds each, with allowance for loading and retries. The later run records its actual lease ID on each request. The card can change between the status check and the chat request. An interrupted or failed request can consume one cap slot without an attempt.

The module’s sole caller is its analysis CLI. Synthetic tests exercise the network path against a loopback fake. The real gateway, local reader, and reading of the corpus await the later stages and review.

## The run (label and read)

R313/A216 ran `label` once and `read` once under the confirmed record (alias `c0.qwen4-35b-a3b-iq4`, D-071), from main at 60a02da. Unaudited; the D-023 audit comes before the reading is reported.

**Basis of every figure:** LLM-on-LLM agreement on the 733 sentences of 40 sections from 25 documents; the cloud labels are MV-16's stored first readings (MiniMax read with thinking off); no expert and no operator judged anything. Machine-computed by `read` from `results.json`; figures rounded to 3 places, the reading is the module's from unrounded figures.

**Reading (verbatim):** "the local reader does not answer steadily on sentence moves". L's unanswered share of the 733 items is 0.196 (over 0.10).

- Items 733; sentences all three answered 544, from 25 documents.
- kappa(L, M) 0.301 [0.235, 0.362], 0 resamples left out.
- kappa(L, D) 0.385 [0.327, 0.455], 0 resamples left out.
- kappa(M, D) 0.284 [0.226, 0.343], 0 resamples left out.
- No kappa field reads "not computable".

**Beside, deciding nothing:** kappa(L, agreed) 0.534 on 233 agreed sentences L answered.

| Move | κ L,M | κ L,D | κ M,D | share L | share M | share D |
| --- | --- | --- | --- | --- | --- | --- |
| apparatus | 0.195 | 0.485 | 0.319 | 0.033 | 0.018 | 0.026 |
| orient | 0.439 | 0.438 | 0.371 | 0.132 | 0.083 | 0.051 |
| describe | 0.385 | 0.389 | 0.370 | 0.278 | 0.283 | 0.336 |
| explain | 0.169 | 0.265 | 0.178 | 0.048 | 0.160 | 0.094 |
| report | 0.284 | 0.448 | 0.295 | 0.156 | 0.303 | 0.243 |
| support | 0.199 | 0.365 | 0.223 | 0.114 | 0.037 | 0.062 |
| qualify | 0.252 | 0.310 | 0.166 | 0.075 | 0.039 | 0.068 |
| conclude | 0.300 | 0.364 | 0.226 | 0.160 | 0.070 | 0.118 |
| other | -0.005 | -0.002 | -0.003 | 0.004 | 0.007 | 0.002 |

Shares are on the 544 three-answered sentences. Requests 221 (cap 450, not reached), attempts 221, failed jobs 30 (of 161), length cuts 75.

**Starts:** one start, lease `214f750a01` (`gq run -c llm=c0.qwen4-35b-a3b-iq4`; queued 13:19 UTC, granted early, first log line 2026-12-11T13:21:09Z); no "waiting" stop, no restart. Last log line 13:52:28Z; `label` exit 0 with `done.json`. `read` run once at about 13:53Z.

| SHA-256 output (private) | Digest |
| --- | --- |
| label.jsonl | b998cc5c83dca29b20e472b84d5d0c93c94d31956e2f5b1e7b4c29b504aad341 |
| done.json | c975368d75c0d91718899213f0fb45e59657dfc94835dff4536f774b6eb75eaf |
| results.json | 86c2276df44cdcbd90919c3847b335688be3a29afec78428d753b375dd64d704 |

**What follows (the row, verbatim for this reading):** "Not steady, cannot tell or not computable: stated as such; nothing follows; no rerun, no second model."

**Limits (the row, verbatim):** LLM-on-LLM, no expert and no operator judged anything; one model, one pass, one draw of 40 sections from 25 documents; the bars are MV-16's, kept, with MV-16's, ZP-13's and BM-04's figures in view; two cloud readers give the first positive reading two chances; the cloud labels are MV-16's stored ones, MiniMax's read with thinking off; BM-04 part L is abstracts and five coarse roles, not this inventory; how much of the model is on the card is not known.
