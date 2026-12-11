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
