# MV-19 · Sentence moves with a larger reply budget

## Draft run note · R313/A220, offline freeze

D-074 authorizes one read of MV-18’s population with `c0.qwen4-35b-a3b-iq4`. The planner froze the rule after seeing all MV-18 results and anticipated “do not hold” or “cannot tell”. The new budget is 16,384 reply tokens with a 900-second timeout. The freeze and subsequent run use the private MV-19 output directory. [Operator ruling and order of work](../decisions.md)

The reader uses MV-18’s ordered prompts, comparison labels and five-sentence chunks. It must rebuild 733 items, 654 answered by both cloud readers and 284 agreed, across 161 jobs. Each request requires a sendable card state and the run requires the named model’s gq lease. The resumable pass allows three attempts per job up to 450 requests. Strong-model review and merge precede the run.

MV-18’s reading order applies to unrounded values. An unanswered share above 0.10 decides first. Otherwise, agreement holds if either local–cloud pair reaches kappa 0.55 with a lower interval end of at least 0.40. If both kappas are below 0.40, moves do not hold with the local reader either. The remaining reading is “cannot tell at this size”. The three pairs share 2,000 document resamples with seed 91000118. An undefined kappa decides nothing. The record carries the full reading strings, secondary measures, consequences and limits. [Confirmed record](../../experiments/preregistration/moves_reader_budget.json)

## Frozen SHA-256 digests

```
mv16_freeze=c5ce5e66532ef360b8b46b2ae727d9a126440bd3cebf44ae9d72b3c5d0309b1d
mv16_main=a6c1d310a3a5f603b8a9884693e93558fc94ff19b7f0df43348a53487ec2120e
mv16_results=1d098c123445cf1261442ecebda6c85b1a558689bc9db8202f4757920e9adf6c
ordered_prompts=f91443eead89b7169c16fbcf4408b339afdb29d45fae13d0a5e2cbfdc859ba85
mv18_freeze=59fba2c1cb389680627c81d2051111e66987f75702981f4ebec01a96e1061430
mv18_module=ee7df31133dfe1eebf6b745aaa4a0a06827805e9f93cb0d7c0f192dcd121a542
shared_client=6606273844913f45d02a04e02e610f2a8e741b4da63ce3e4cfce693846e7bae6
mv19_module=2a3afa876c30716c7a696e382b9680c8fa2677e21d616fd6287b1971dbe2f619
mv19_freeze=ac51e474fafdd247df9738415cb31adaddbc419d5286d8d8f52e5075f00d0c42
```

## The run (label and read)

For MV-19, R313/A221 read MV-18’s sentences again under D-074. Only the reply budget (16,384 tokens) and the request timeout (900 seconds) changed in the protocol. The planner froze those changes after seeing MV-18’s figures. The reader was `c0.qwen4-35b-a3b-iq4`. The D-023 audit is pending.

All agreement figures compare LLM labels on MV-16’s 733 sentences from 40 sections in 25 documents. L is the local reader. M and D are the stored MV-16 first readings of MiniMax and DeepSeek. MiniMax read with thinking off. No expert and no operator judged anything.

**Reading from unrounded figures** — “sentence moves do not hold with the local reader either”. L’s unanswered share was 0.026 across all 733 items. All three readers answered 640 sentences from 25 documents. The table gives agreement on those sentences, rounded to three decimal places. Each pair uses the same 2,000 document resamples for its 95% interval.

| Reader pair | κ | 95% interval | Resamples left out |
| --- | ---: | --- | ---: |
| L, M | 0.310 | [0.251, 0.366] | 0 |
| L, D | 0.384 | [0.344, 0.424] | 0 |
| M, D | 0.289 | [0.237, 0.339] | 0 |

**Secondary figures.** κ(L, agreed) was 0.548 on the 276 sentences L answered where M and D agreed. The per-move kappas and label shares below use the 640 sentences all three answered. These figures decide nothing.

| Move | κ L,M | κ L,D | κ M,D | Share L | Share M | Share D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | 0.293 | 0.395 | 0.388 | 0.066 | 0.031 | 0.037 |
| orient | 0.408 | 0.353 | 0.351 | 0.147 | 0.080 | 0.048 |
| describe | 0.381 | 0.402 | 0.367 | 0.278 | 0.289 | 0.345 |
| explain | 0.151 | 0.298 | 0.180 | 0.050 | 0.153 | 0.095 |
| report | 0.320 | 0.491 | 0.310 | 0.155 | 0.295 | 0.230 |
| support | 0.221 | 0.368 | 0.218 | 0.095 | 0.036 | 0.062 |
| qualify | 0.210 | 0.328 | 0.164 | 0.067 | 0.034 | 0.059 |
| conclude | 0.322 | 0.319 | 0.218 | 0.142 | 0.075 | 0.119 |
| other | 0.000 | 0.000 | -0.004 | 0.000 | 0.006 | 0.003 |

**Run record.** The single resumable label pass took 3 starts. All 161 jobs had an outcome. The run logged 169 requests against the cap of 450, 169 attempts, 4 failed jobs and 0 length cuts. The single offline `read` ran from 2026-12-11T21:36:35Z to 2026-12-11T21:36:45Z and exited 0.

- Start 1 ran from 2026-12-11T20:51:53Z to 2026-12-11T20:59:44Z under lease `eb98a2d6e4` (exit 1, `stopped: card occupied or not loaded; waiting`).
- Start 2 ran from 2026-12-11T21:09:46Z to 2026-12-11T21:11:44Z under lease `c385d99e91` (exit 1, `stopped: card occupied or not loaded; waiting`).
- Start 3 ran from 2026-12-11T21:21:46Z to 2026-12-11T21:35:22Z under lease `a7c74a1919` (exit 0 with `done.json`).

SHA-256 digests of the private outputs follow.

```
label.jsonl=1c68902d34fe1735d2c1588f3a38a3399a34cde75b2d4e20de481fd996d59dc3
done.json=a96e69990b237806bf7eaaa4d86c7ca4fd730244b8ebeaa40ec155db237ba8fe
results.json=3a93fd8836f1180b5257f70e33de383c9ade9d03f9dce41e15f2cd93dfbe9990
```

**Consequence from the frozen row**

> Does not hold: three readers, one of which gives the crowd's label on public abstracts, do not agree on sentence moves in section context under this inventory; the planner plans no further move-reading run and raises to the operator that D-039's step 1 stays at paragraph zones as description (D-060) unless the inventory or the unit changes.

**Limits from the frozen row**

> LLM-on-LLM, no expert and no operator judged anything; one model, one pass, one draw of 40 sections from 25 documents; the bars are MV-16's, kept, with MV-16's, ZP-13's and BM-04's figures in view; two cloud readers give the first positive reading two chances; the cloud labels are MV-16's stored ones, MiniMax's read with thinking off; BM-04 part L is abstracts and five coarse roles, not this inventory; how much of the model is on the card is not known.
