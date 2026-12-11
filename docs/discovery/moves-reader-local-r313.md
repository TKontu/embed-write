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
