# OOD-08 · Does asking a local model near the cut-off beat the fast repetition score alone: Step 2 results (R313)

**Reading, in D-164's words: "no gain shown" (end d).** With the model's verdict inside the uncertain band, balanced accuracy on the `720` public pairs is `0.9615`. The fast score alone reaches `0.9635`. The difference is `-0.0021`, with an interval from `-0.0146` to `0.0115`. That interval includes zero, so the run shows neither a gain nor a loss.

> **Standing (D-023, D-034, D-069, D-118, D-164):** LLM-built and provisional. The labels are machine-made or assumed: two Qwen models wrote the paraphrases, the topical pairs are assumed to be no repetition, and no person judged a pair. Public text and local models only, `$0.00` USD. Not a `G-04` pass; no flag or default changes. Unwired in product code. `test_half` is untouched. This record holds no sentence, paraphrase, model reply, title or document id.

F is the fast score alone, flagged at `5.5625` or higher. B is the same outside the band and takes Gemma's verdict inside it. Intervals are 95 %, over whole documents.

| All `40` documents | F, fast score alone | 95 % interval | B, model inside the band | 95 % interval |
| --- | ---: | :---: | ---: | :---: |
| **Balanced accuracy** | `0.9635` | `0.9500` to `0.9760` | `0.9615` | `0.9479` to `0.9750` |
| Paraphrases found | `0.9563` (`459` of `480`) | `0.9333` to `0.9750` | `0.9646` (`463` of `480`) | `0.9437` to `0.9833` |
| Topical pairs left alone | `0.9708` (`233` of `240`) | `0.9458` to `0.9917` | `0.9583` (`230` of `240`) | `0.9333` to `0.9792` |
| **Difference in balanced accuracy, B minus F** | | | **`-0.0021`** | `-0.0146` to `0.0115` |

The ends in their order, each with the figure that settled it:

| Order | End | Condition | Seen | Applies |
| --- | --- | --- | --- | --- |
| a | not measured | fewer than `53` of the `55` band pairs answered | `55` | no |
| a | | fewer than `53` answered both times | `55` | no |
| a | | fewer than `50` keep their verdict the second time | `54` | no |
| b | the band harms | the upper end of the interval is under `0` | `0.0115` | no |
| b | | B leaves alone less than `0.80` of the topical pairs | `0.9583` | no |
| b | | B leaves alone more than `0.03` less than F | `0.0125` less | no |
| c | the band earns its place | the lower end of the interval is above `0` | `-0.0146` | no |
| **d** | **no gain shown** | otherwise | | **yes** |

## 1. "No gain shown" is not "no gain"

The model turned `17` of the `55` band pairs: `9` right and `8` wrong. By the freeze record's table, with `8` wrong turns it takes `20` right turns for the interval to show a gain in at least `80 %` of the trials. Such a gain would be `0.013` to `0.025` in balanced accuracy.

- The band holds only `11` of F's `28` errors (`8` paraphrases, `3` topical pairs; counted after the score). No model could have turned more than `11` pairs right, so `20` was out of reach. By the same simulation, with `11` right turns a gain shows in at least `80 %` of the trials only if at most `2` are wrong. A small gain would have been missed.
- The interval still allows a gain of up to `1.1` points and a loss of up to `1.5` points.

## 2. What it leads to

In D-164's words, for (a), (b) or (d): the candidate for G-04's slow step is the fast score alone at `5.5625`, "the simpler path, and a small row of its own takes the band's default out of the code". No flag, gate or default changes on this reading.

## 3. The turns

A right turn is a band pair where F is wrong and the model right; a wrong turn is the reverse.

| Band pairs | In the band | Turned right | Turned wrong |
| --- | ---: | ---: | ---: |
| Paraphrases, all | `46` | `7` | `3` |
| Topical pairs, all | `9` | `2` | `5` |
| Paraphrases, arXiv | `44` | `7` | `3` |
| Topical pairs, arXiv | `3` | `0` | `3` |
| Paraphrases, books | `2` | `0` | `0` |
| Topical pairs, books | `6` | `2` | `2` |

There is one more right turn than wrong ones, and still the difference is just under zero. B finds `4` more paraphrases and flags `3` more topical pairs, and a topical pair weighs twice a paraphrase because there are half as many.

## 4. arXiv and books apart, deciding nothing

Each is drawn among its own documents.

| Figure | Arm | `30` arXiv documents | 95 % interval | `10` books | 95 % interval |
| --- | --- | ---: | :---: | ---: | :---: |
| Balanced accuracy | F | `0.9694` | `0.9556` to `0.9833` | `0.9458` | `0.9125` to `0.9792` |
| Balanced accuracy | B | `0.9667` | `0.9514` to `0.9819` | `0.9458` | `0.9208` to `0.9708` |
| Paraphrases found | F | `0.9500` (`342` of `360`) | `0.9250` to `0.9750` | `0.9750` (`117` of `120`) | `0.9500` to `1.0000` |
| Paraphrases found | B | `0.9611` (`346` of `360`) | `0.9333` to `0.9834` | `0.9750` (`117` of `120`) | `0.9500` to `1.0000` |
| Topical pairs left alone | F | `0.9889` (`178` of `180`) | `0.9722` to `1.0000` | `0.9167` (`55` of `60`) | `0.8500` to `0.9833` |
| Topical pairs left alone | B | `0.9722` (`175` of `180`) | `0.9500` to `0.9944` | `0.9167` (`55` of `60`) | `0.8667` to `0.9667` |
| Difference, B minus F | | `-0.0028` | `-0.0153` to `0.0111` | `0.0000` | `-0.0333` to `0.0333` |

## 5. The model on all pairs, deciding nothing

Here the model is asked about every pair, not only those in the band. Arm B does not use the answers outside the band.

| Reader and class | Pairs | "Repetition" | "Intentional recap" | No usable answer |
| --- | ---: | ---: | ---: | ---: |
| Gemma, paraphrases | `480` | `460` | `20` | `0` |
| Gemma, topical pairs | `240` | `111` | `129` | `0` |
| Qwen3.8, paraphrases it did not write | `240` | `235` | `5` | `0` |
| Qwen3.8, topical pairs | `240` | `57` | `182` | `1` |

**Gemma calls `111` of the `240` topical pairs a repetition; the fast score flags `7`.** The product's prompt has no answer for a topical pair that is neither repetition nor recap (D-164). Whether that is the cause was not tested.

Qwen3.8 stands beside Gemma, without a reading. On the pairs both answered:

| Class | Pairs | Same verdict | Gemma "repetition" | Qwen3.8 "repetition" |
| --- | ---: | ---: | ---: | ---: |
| Paraphrases | `240` | `235` | `232` | `235` |
| Topical pairs | `239` | `174` | `110` | `57` |

## 6. Replies

| Reader | Requests | Cut at `256` tokens | Slower than `30` s | Median seconds | 95th percentile | Slowest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | `775` | `0` | `1` | `0.64` | `0.80` | `352.42` |
| Qwen3.8 | `511` | `1` | `1` | `4.93` | `9.48` | `211.59` |

- **No repair was used or due.** All `55` band pairs had a usable answer both times, so commands 7 and 8 did not run.
- **Every request got its reply at the first attempt.** Qwen's one cut reply is its one pair without a usable answer.
- **The one slow reply of each reader is its first request,** sent when `gq` reported the model as not loaded. The next slowest took `0.96` s for Gemma and `16.95` s for Qwen. In the product, which waits `30` s, a first request to a model that is not loaded would have failed.
- **Qwen was slower than the `2.4` s the freeze assumed.** Lane R313/A639 used the same loaded model for most of the reading. That this is the cause is a guess. These seconds do not describe Qwen on a free card.

## 7. Limits

From the freeze record:

- The paraphrases are models', the topical labels are assumed, and no person judged a pair.
- The prompt has no answer for a topical pair that is neither repetition nor recap.
- Repetition by real writers and recap outside recap sections stay unmeasured.
- The gateway switches off thinking for both models. The product's client does not ask for that itself.
- A reply slower than `30` s would fail in the product and counts here.
- Arm B has a fallback that the product lacks: a pair without an answer keeps F's. It was not needed in this run.
- RD-01 brings forward only pairs with a similarity of at least `0.9` by default: `345` of the `720` and `31` of the `55` band pairs. The rest are measured here but would not be asked about.
- The first passage is OOD-04's source sentence. In `274` of the `480` paraphrase pairs the product would send the two in the other order. Every section type reads `body`.

From this run: one reader decides, on `55` band pairs, and only `9` of them are topical. The second answer uses the same prompt, temperature `0` and seed, so `54` of `55` kept says little about the model's judgment.

## 8. Run facts (2026-12-20, UTC)

- **Row and lane:** OOD-08 of `docs/todo-01-experiments.md`, lane `R313/A638`, Claude Opus 5.5 on Claude Code.
- **Frozen protocol:** `docs/discovery/ood08-uncertain-band-r313.md` and `experiments/preregistration/d164_uncertain_band.json`, merged by PR #1712 at `1d040df3d670ef49041edf4a9811ad7920d78547`.

| Frozen command | Lease | Claim | Granted to ended | Exit |
| --- | --- | --- | --- | ---: |
| 1 `ready` | none | none | before command 2 | `0` |
| 2 `verify-freeze` | `20e8e7f4e8` | `cpu:2` | 12:23:24 to 12:23:34 | `0` |
| 3 `read`, Gemma | `b49eded779` | `llm=c2.gemma-26b` | 13:04:23 to 13:18:45 | `0` |
| 4 `read`, Qwen3.8 | `0499f10bfd` | `llm=c0.qwen3.8-27b-hq` | 16:01:45 to 16:49:02 | `0` |
| 5 unload Qwen3.8 | `bdb6e2b902` | `llm=c0.qwen3.8-27b-hq` | still queued when this was written | still queued when this was written |
| 6 `score` | `f4d8f14bf1` | `cpu:2` | 16:53:12 to 16:53:15 | `0` |
| 7 `repair`, 8 `score` | none | none | not due | none |
| 9 unload Gemma | `2ec1f9227a` | `llm=c2.gemma-26b` | still queued when this was written | still queued when this was written |

- **Each reading ran once, in one piece.**
- **Order on the cards:** `gq` lets two leases share a loaded model, so a reading does not queue behind MV-136 (lane R313/A634) by itself. A lane script submitted each reading only after that lane's lease on the model had ended. Until then neither reading was in the queue.
- **`score` ran while command 5 was still queued.** Both unload commands wait behind long jobs on the cards. `gq status` listed no loaded model minutes after the first was queued and again when the second was, so they had nothing left to unload. `score` uses neither card.
- **Cards:** GPU 0 (c2, RTX 3090) for Gemma and GPU 1 (c0, RTX 3090) for Qwen3.8. GPU 3 was not used.
- **Model names in the replies:** `c2.gemma-26b` and `qwen3.8-27b`.
- **Lease of command 4:** it took `47` minutes against an estimate of `35`, which was revised while it ran.

| Private output (`/work/embed-write/output/public-ood/ood08-r313/`) | Bytes | SHA-256 |
| --- | ---: | --- |
| `freeze.json` (step 1, unchanged) | `7,325` | `2dd50bc85311d22667c3a1ae349bcdb489d6868bd1b9eed454024ae7ce1dcfef` |
| `answers_gemma.jsonl` | `571,827` | `a3c16e5e5d2b67718fd419916fa77464b17e1919ed7a1460c5fc92e4057e61da` |
| `answers_qwen.jsonl` | `402,299` | `29d334d0ac18f8b5ca47f2e31859a69dff14938f723b82e1377dd5974b224283` |
| `results.json` | `7,111` | `058456cf9ea4c233520b5320925b1dce1b7b5932a04cc640563ea3f25dbb4fe6` |

## 9. Checks

- **Recount:** plain loops over the journals and OOD-04's files, with nothing of the module, give the same `170` values as `results.json`, intervals included, with `0` differences (lease `32dc4d3c2c`). It was written and tried on invented answers before any result existed.
- **The freeze after the run:** `verify-freeze --allow-step2-outputs` is ok (same lease).
- The checks at the final head stand in the pull request, because this file cannot cite its own commit.
- **Next:** the planner's independent D-023 audit.
