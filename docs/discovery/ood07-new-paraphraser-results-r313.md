# OOD-07 · The repetition cut-off on paraphrases by another model family: Step 2 results (R313)

**Reading, in the row's words: "the cut-off holds".** At the unchanged cut-off `5.5625` the zero-shot NLI score catches `225` of the `240` paraphrases that Gemma wrote, a recall of `0.9375`. The stored Qwen paraphrases of the same sentences reach `0.95625` (`459` of `480`). The difference is `-0.01875`, with an interval from `-0.0500` to `0.0125`.

| Accepted paraphrases of `c2.gemma-26b`, all `40` public documents | Value | 95 % interval | Bar |
| --- | ---: | :---: | --- |
| Accepted by OOD-04's checks | `240` of `240` | none | at least `200` |
| **Recall at `5.5625`** | **`0.9375`** (`225` of `240`) | `0.9000` to `0.9708` | at least `0.80` |
| Stored Qwen recall on the same sentences | `0.95625` (`459` of `480`) | `0.9333` to `0.9750` | none |
| **Difference, Gemma minus Qwen** | **`-0.01875`** | `-0.0500` to `0.0125` | lower end above `-0.10` |

**Word overlap, to be read with it.** A paraphraser that nearly copies its source passes the checks and scores high, so "holds" would then say little about real rewording. The overlap is the share of shared words among all words of the source and the paraphrase.

| Word overlap with the source | Lowest | 5th percentile | 25th | Median | 75th | 95th | Highest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma, `240` paraphrases | `0.0526` | `0.2141` | `0.3333` | `0.4500` | `0.5435` | `0.6957` | `0.8214` |
| Qwen, `480` on the same sentences | `0.0833` | `0.2105` | `0.3191` | `0.4348` | `0.5390` | `0.6809` | `0.9091` |

- Gemma stays a little closer to the words of its source than Qwen: at each percentile from the 5th to the 95th in the table its overlap is higher, by at most `0.0152`. No bar for "clearly above" was set beforehand. Having seen the figures, I read this as not clearly above, so the caution does not take the reading back.
- No accepted Gemma paraphrase has exactly the words of its source; the highest overlap is `0.8214`.
- Overlap counts words only. It does not show whether the meaning was kept.

**The second new family, beside and without a reading:** Granite's recall is `0.9079` (`217` of `239`), `0.0481` lower than Qwen's on the same sentences, and the whole interval of that difference (`-0.0816` to `-0.0126`) lies under zero. The reading speaks for Gemma only (section 3).

> **Standing (D-023, D-034, D-069, D-118, D-161):** LLM-built and provisional. Public text and local models only, `$0.00` USD. No expert or operator judgment. Not a `G-04` pass. Unwired in product code. `test_half` is untouched. This record holds no sentence, no paraphrase and no document id.

- **Row and lane:** OOD-07 of `docs/todo-01-experiments.md`, lane `R313/A633` (2026-12-20), Claude Opus 5.5 on Claude Code.
- **Frozen protocol:** `docs/discovery/ood07-new-paraphraser-r313.md` and `experiments/preregistration/d118_ood07_new_paraphraser.json`, merged by PR #1705 at `fb1cbfc7bdec7ec150b54e88e0fc1042719df58d`.
- **Before the first request:** commit `83348305` added the findings of the freeze review to that record and two tests. The module, the run record and the private freeze did not change.

## 1. What it decides

`5.5625` stays the candidate for the fast layer of G-04. The row decides nothing else.

- The interval of the difference includes zero. It also allows a loss of up to `5.0` points against Qwen.
- Repetition that writers produce themselves stays open. So does recap in prose.

## 2. Rejected paraphrases

| Check | Gemma | Granite |
| --- | ---: | ---: |
| Asked | `240` | `240` |
| Accepted | `240` | `239` |
| Rejected: empty | `0` | `0` |
| Rejected: identical to the source | `0` | `0` |
| Rejected: too few words | `0` | `0` |
| Rejected: length ratio out of bounds | `0` | `1` |
| No usable reply | `0` | `0` |

Each family needed `242` requests, two of them smoke questions. So every first attempt was usable, and every stored reply ended with `stop`.

## 3. Beside the reading, deciding nothing

Each row compares one family's recall with the stored Qwen recall on the same sentences. arXiv and books are each drawn among their own documents.

| Family and documents | Recall | 95 % interval | Stored Qwen recall | 95 % interval | Difference | 95 % interval |
| --- | ---: | :---: | ---: | :---: | ---: | :---: |
| Gemma, `30` arXiv | `0.9222` (`166` of `180`) | `0.8778` to `0.9611` | `0.9500` (`342` of `360`) | `0.9250` to `0.9750` | `-0.0278` | `-0.0722` to `0.0111` |
| Gemma, `10` books | `0.9833` (`59` of `60`) | `0.9500` to `1.0000` | `0.9750` (`117` of `120`) | `0.9500` to `1.0000` | `0.0083` | `-0.0167` to `0.0417` |
| Granite, all `40` | `0.9079` (`217` of `239`) | `0.8708` to `0.9414` | `0.9561` (`457` of `478`) | `0.9333` to `0.9749` | `-0.0481` | `-0.0816` to `-0.0126` |
| Granite, `30` arXiv | `0.8833` (`159` of `180`) | `0.8389` to `0.9222` | `0.9500` (`342` of `360`) | `0.9250` to `0.9750` | `-0.0667` | `-0.1139` to `-0.0250` |
| Granite, `10` books | `0.9831` (`58` of `59`) | `0.9483` to `1.0000` | `0.9746` (`115` of `118`) | `0.9492` to `1.0000` | `0.0085` | `-0.0172` to `0.0345` |

- **Gemma's misses are nearly all in arXiv:** `14` of `15`.
- **Granite (`c2.granite-4.1-30b`) gets no reading.** Its recall is lower than Qwen's, and the whole interval of the difference lies under zero, over all documents and in arXiv.
- **Granite rewords more than Qwen,** by the table below. Whether that lowers its score was not tested.

| Granite's word overlap with the source | Lowest | 5th percentile | 25th | Median | 75th | 95th | Highest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite, `239` paraphrases | `0.0833` | `0.2051` | `0.2727` | `0.3810` | `0.4783` | `0.6007` | `0.7586` |
| Qwen, `478` on the same sentences | `0.0833` | `0.2105` | `0.3192` | `0.4348` | `0.5400` | `0.6810` | `0.9091` |

The score itself, the lower of the two directions, each family against Qwen on the same sentences:

| Score | Lowest | 5th percentile | 25th | Median | 75th | 95th | Highest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | `1.2734` | `5.2320` | `8.2344` | `8.8906` | `9.2500` | `9.5625` | `9.9062` |
| Qwen, Gemma's sentences | `-1.6055` | `5.8273` | `8.1055` | `8.8281` | `9.1875` | `9.5000` | `9.8750` |
| Granite | `0.7363` | `4.4836` | `8.1562` | `8.8594` | `9.1875` | `9.5031` | `9.9375` |
| Qwen, Granite's sentences | `-1.6055` | `5.8258` | `8.0977` | `8.8203` | `9.1875` | `9.5000` | `9.8750` |

The median is no lower for either new family than for Qwen. The gap in recall comes from the low end: the 5th percentile is under the cut-off for both new families and above it for Qwen.

The stored pairs that are no repetition, copied from OOD-06; nothing about them was measured here:

| Specificity at `5.5625` | Recap pairs | 95 % interval | Topical-overlap pairs | 95 % interval |
| --- | ---: | :---: | ---: | :---: |
| All | `0.9259` (`100` of `108`) | `0.8241` to `0.9917` | `0.9708` (`233` of `240`) | `0.9458` to `0.9917` |
| arXiv | `0.9688` (`93` of `96`) | `0.9333` to `1.0000` | `0.9889` (`178` of `180`) | `0.9722` to `1.0000` |
| Books | `0.5833` (`7` of `12`), **unmeasured** | `0.1667` to `1.0000` | `0.9167` (`55` of `60`) | `0.8500` to `0.9833` |

## 4. The check on the scorer

All `828` stored pairs were scored again before the new ones. The largest gap to the stored value is `0.0` on the `480` Qwen pairs, against a tolerance of `0.25`, and `0.0` on the `348` others. The scorer gave back every stored value exactly.

## 5. Limits

From the freeze record:

- The checks look at length and identity only. No one checked that a paraphrase keeps the meaning, so a miss can be a bad paraphrase.
- One prompt, and one paraphrase from each new model for each sentence.
- The sentences and the stored Qwen figures were known beforehand. Only the new paraphrases were blind.
- With a stored recall of `0.956`, a recall only just over `0.80` could not have read "holds". The difference would have decided there.
- Nothing is measured on recap or topical pairs by a new model.
- The client does not keep the model name that a reply carries. That Gemma answered rests on the lease and the requested id.
- If the gateway had refused the JSON schema, the client would have gone on without it, and the journal would not show it.

From this run: one new family decides, on `40` documents and `240` sentences. Granite's figures show that another family can come out lower.

## 6. Run facts (2026-12-20, UTC)

| Frozen command | Lease | Claim | Granted to ended | Exit |
| --- | --- | --- | --- | ---: |
| 1 `verify-freeze` | `e8d22ce698` | `cpu:2` | 08:27:56 to 08:27:59 | `0` |
| 2 `generate`, Gemma | `1b9c4b0f82` | `llm=c2.gemma-26b` | 09:08:13 to 09:15:52 | `0` |
| 3 unload Gemma | `dd8131eb43` | `llm=c2.gemma-26b` | 09:15:58 to 09:15:59 | `0` |
| 4 `generate`, Granite | `4c4329c857` | `llm=c2.granite-4.1-30b` | 09:16:08 to 09:22:34 | `0` |
| 5 unload Granite | `29d94324e5` | `llm=c2.granite-4.1-30b` | 09:22:41 to 09:22:43 | `0` |
| 6 `score` | `01ec66fad1` | `gpu.3090#0:5GB`, `cpu:2` | 09:23:11 to 09:24:04 | `0` |
| 7 `evaluate` | `a359fafe96` | `cpu:2` | 09:24:04 to 09:24:08 | `0` |

- **Each command ran once, as the record has it.** In command 6 the claim names GPU 0, as the added paragraph says: it was the only 3090 with room, with 24 GB free.
- **Order on the card:** `gq` lets two leases on the same model run side by side. So that MV-134 went first, command 2 was submitted only after that row's reading lease on Gemma had ended.
- **Unload:** commands 3 and 5 each printed `OK`, and `gq status` listed neither model afterwards. No other lease named them.
- **Cards:** GPU 0 (c2, RTX 3090) for both models and the scorer, at `bfloat16_autocast`. GPU 3 was not used.
- **Reply time, median:** `0.33` s for Gemma and `1.33` s for Granite. The scorer used at most `2.3` GB of the card.

| Private output (`/work/embed-write/output/public-ood/ood07-r313/`) | Bytes | SHA-256 |
| --- | ---: | --- |
| `freeze.json` (step 1, unchanged) | `7,316` | `bd086ddaa13c3f0a213e7ae22c8d7ae509a3e5139edafc095a9ce7ce5e0ba785` |
| `paraphrases_gemma.jsonl` | `117,184` | `2ec6e15b0cefcda74ba4be3f700f344004c7aa31c5ee277c507369221ae3ffc7` |
| `paraphrases_granite.jsonl` | `121,398` | `793f11efd7e740cdb4785ae73ec09712d9c7d28a9b5d3bda09c88d8772f4ffc1` |
| `scores.json` | `53,227` | `758f83c147bade628c54010852adacdcaf962319971e9be6d2e18750fd98d87f` |
| `results.json` | `9,484` | `86e107789b728304963d5d318b7e521f116a4b4d7838fea72a45415cda611843` |

## 7. Checks

- **Recount:** plain loops over the journals, the stored scores and OOD-04's files give the same `146` values as `results.json`, intervals included, with `0` differences (lease `064d8e2ce3`). It was written before any result existed.
- **The freeze after the run:** `verify-freeze --allow-step2-outputs` is ok (lease `34b5099947`).
- The checks at the final head stand in the pull request, because this file cannot cite its own commit.
- **Next, by the row:** the planner's independent D-023 audit.
