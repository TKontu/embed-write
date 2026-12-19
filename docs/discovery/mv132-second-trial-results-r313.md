# MV-132 Step 2c: the second trial of DeepSeek and Kimi, and the two uses, which stay closed

> **Standing (D-138, D-146, D-149):** LLM-built and provisional; public and synthetic text only. No expert or operator judged a label. It decides nothing about MV-127's wording. Both uses have been read by the judges, and **this lane has not opened their answers**: this record holds no label, share or agreement from them.

- **Row and lane:** MV-132 Step 2c, lane `R313/A602`, Claude Code CLI, Claude Opus 5.5, pinned base `39055ce818c24b781f8bfe01dc9ac92db3d87e55`.
- **Frozen by:** [the second freeze](mv132-second-trial-r313.md) and `experiments/preregistration/d149_judges_second_trial.json`, audited in PR #1676. No frozen file was changed; `verify-freeze` of both modules was ok before the first request.
- **Stored result:** `output/moves/mv132-r313/second/admission.json` (private folder).
- **The first admission** has its own record in PR #1677.

**Result: a panel of two, MiniMax-M3 and Kimi.** Kimi passed all three checks. DeepSeek failed its second trial with 13 parsed replies of 16, one fewer than in the first, and is out for this row. Both judges have finished use one and use two.

**Said openly:** two rules were changed for DeepSeek and Kimi after their first trial had failed and before any label quality of theirs had been seen: what counts as thinking, and the reply limit. MiniMax read with a limit of 128 tokens, the two others with 1024.

## 1. Admission over all three judges

| Check | Bar | DeepSeek, second trial | Kimi, second trial | MiniMax, first trial |
| --- | --- | --- | --- | --- |
| Trial: calls that end in a parsed reply | 15 of 16 | **13 of 16, failed** | 16 of 16 | 16 of 16 |
| Rule check, voted: synthetic sentences right | 0.85 (72 of 84) | not asked | 80 of 84 (0.9524) | 79 of 84 (0.9405) |
| Beside: the nine 1(c) cases | none | not asked | 9 of 9 | 9 of 9 |
| Repeat check, voted: equal of 60 | 0.88 (53 of 60) | not asked | 55 of 60 (0.9167) | 53 of 60 (0.8833) |
| Beside: repeat share of single reads | none | not asked | 0.8741 | 0.8481 |
| End | all three checks | **out for this row** | **admitted** | admitted before |

- **Kimi's repeat check is two equal votes above its bar,** MiniMax's is exactly at it. With 60 sentences neither shows a true share of 0.88.
- The stored file also lists "rule check" and "repeat check" as failed for DeepSeek. They were not asked: a judge that fails a check is asked nothing more.
- MiniMax's figures were made again from its own journal and equal those it was admitted with. It was asked nothing new here.

## 2. The two trials side by side

The same 16 prompts, one call each.

| | DeepSeek, first | DeepSeek, second | Kimi, first | Kimi, second |
| --- | --- | --- | --- | --- |
| Reply limit in tokens | 128 | 1024 | 128 | 1024 |
| Parsed | 14 | 13 | 0 | 16 |
| Cut at the limit | 2 | 2 | 0 | 0 |
| Whole, but without a plain label | 0 | 1 | 0 | 0 |
| Marked as thinking | 0 | 0 | 16 | 0 |
| Output tokens | 357 | 3,095 | 156 | 159 |
| End | failed | failed | failed | passed |

Neither trial was an outage: every call was answered, with no http error.

**DeepSeek: raising the limit from 128 to 1024 did not repair it.**

- Both sentences that were cut at 128 tokens failed again: one reply ended by itself after 949 tokens without a plain label, the other was cut at 1024. A third sentence, which had a label in the first trial, was now cut at 1024 too.
- The other 13 replies have 7 to 9 tokens, with the same labels as in the first trial.
- So on a few sentences DeepSeek writes a long text where a label is asked for. One such text ended without a plain label; two were cut at 1024, so it is not known whether a label would have followed. What it writes is not known: no text of a failed reply is stored. The model name and the fingerprint are the same in both trials.
- This still says nothing about how well DeepSeek labels.

**Kimi: the loop-manager's explanation was right.** Every one of its 628 replies in this admission counted exactly 1 reasoning token, and none had another sign of thinking. Under the first rule all of them would have been refused. For the 16 replies of the first trial the count was not stored, so there it is an inference, from the same prompts and the same model.

## 3. Long replies and counted reasoning tokens, in the second admission

| | DeepSeek | Kimi |
| --- | --- | --- |
| Replies | 16 | 628 |
| Longer than 128 tokens | 3 | 0 |
| of these without a label | 3 | 0 |
| Longest reply in tokens | 1024 | 12 |
| 0 reasoning tokens counted | 0 | 0 |
| 1 to 4 counted | 0 | 628 |
| More than 4 counted | 0 | 0 |
| No count given by the provider | 16 | 0 |

- **In the admission the longer limit let no label in.** All 3 long replies gave none, so the change of the limit made no difference to who was admitted. The change of the thinking rule did.
- **For DeepSeek "thinking off" rests on the two other signs alone,** because it gives no count. None of its 14 whole replies showed one. For a cut reply the code tests for the cut first.

## 4. What the providers returned in the second admission

| | DeepSeek | Kimi | Together |
| --- | --- | --- | --- |
| Model name in every reply | `deepseek-v4-pro` | `kimi-k2.6` | |
| Different fingerprints | 1 | none given | |
| Requests | 16 | 628 | 644 |
| Asked more than once | 0 | 0 | 0 |
| Http 429 | 0 | 0 | 0 |
| Input tokens | 91,732 | 3,244,566 | 3,336,298 |
| of these from the cache | 90,752 | 2,619,392 | 2,710,144 |
| Output tokens | 3,095 | 6,289 | 9,384 |
| Input tokens for a byte | 0.212 | 0.209 | |
| USD by the second ledger | 0.017543 | 1.038174 | 1.055717 |

- **Time:** 18:26:24Z to 18:41:03Z on 2026-12-19, about 15 minutes with the wait for the lease.
- **The new limit was in force** (finding 1 of the audit): each of the 644 requests was reserved with 1024 reply tokens. The new money stop, 129.00 USD, is set in the same step of the code; a reservation does not show it.

## 5. The uses: read, not opened

| | MiniMax, use one | MiniMax, use two | Kimi, use one | Kimi, use two |
| --- | --- | --- | --- | --- |
| Requests done, of those planned | 1,800 of 1,800 | 240 of 240 | 1,800 of 1,800 | 240 of 240 |
| Requests open | 0 | 0 | 0 | 0 |
| Requests sent | 1,801 | 240 | 1,800 | 245 |
| Errors left after the last attempt | none | none | none | none |
| Http 429 | 0 | 0 | 0 | 0 |
| Input tokens | 10,713,206 | 1,551,093 | 10,488,084 | 1,555,597 |
| of these from the cache | 9,266,579 | 1,299,670 | 8,076,028 | 1,191,936 |
| Output tokens | 14,861 | 2,018 | 18,340 | 3,286 |
| USD by its ledger | 1.007816 | 0.155829 | 3.656978 | 0.549332 |
| Started | 16:58:15Z | 18:26:24Z | 18:43:27Z | 19:27:53Z |
| Ended | 17:36:23Z | 18:32:58Z | 19:27:53Z | 19:33:37Z |
| Minutes, with the wait for the lease | 38 | 7 | 44 | 6 |

- **MiniMax's use one** was read in lane A599 and is repeated here from the first ledger.
- **"Done" means that the command ended by itself with exit 0 and no stop.** It ends so only when every planned read is stored. The journals were not opened.
- **More requests than planned:** 1 in MiniMax's use one and 5 in Kimi's use two. All were answered, with no http error, so a reply could not be used and the read was asked again, at most three times in all. Which reads these are stands only in the journals.
- **Two of Kimi's 245 replies in use two were longer than 128 tokens,** none in use one. At MiniMax's limit they would have been cut. Whether they gave an answer stands only in the journals.
- **"None" in the row of errors does not say that every read has an answer.** A whole reply without a usable answer is not counted as an error there.
- Use one is the first 200 sentences with wordings P, M and C; use two is 40 pairs of sentences. Each is read three times. The module refuses other pairs for Kimi than MiniMax had.
- DeepSeek was not asked.
- `score-uses` was not run, in either module, and no `--ruling` was given. The figures wait until MV-127's wording is final (D-146 item 5).

## 6. Money

| | USD |
| --- | --- |
| First ledger: the first admission and both uses of MiniMax | 1.548750 |
| of these the first trials of DeepSeek and Kimi | 0.081304 |
| Second ledger: DeepSeek | 0.017543 |
| Second ledger: Kimi | 5.244483 |
| **The row so far** | **6.810776** |

- The second freeze estimated 42.28 USD for DeepSeek and Kimi together, without any cache discount. DeepSeek's part was not used beyond its trial, and most of Kimi's input came from the cache.
- No stop was reached, and no limit was changed.

## 7. What this does not show

- **Steadiness is not correctness.** The repeat check says that a judge mostly gives the same answer again, not that the answer is right. The rule check uses 84 synthetic sentences.
- **A majority of two or more models is not the truth,** and they may share errors.
- **Kimi was admitted under a rule that was made after its first failure.**
- Nothing is said about private text: none was sent.
- The repeat check used OOD-01's sentences, not those of the uses.
- Everything is LLM-built. No person judged a label.

## 8. What comes next

1. **MV-127's wording has to be final,** round 2 included. If it ends with C2, commands 7 and 8 of the second freeze let both judges read C2 first.
2. **Then one score:** `score-uses` of the second module, command 9. That of the first module is never run.
3. **Kimi's provider plans to retire `kimi-k2.6` by the end of December 2026.** A reading of C2 has to come before that.
4. The folder `r261-a1-out` stays until the row is scored.

## 9. Runs

| Step | Module | Lease | Exit |
| --- | --- | --- | --- |
| `verify-freeze` | first | `57817c2e39` | 0 |
| `verify-freeze` | second | `3e5f7ace0a` | 0 |
| `admission --allow-cloud` | second | `9825bd1d00` | 0 |
| `use-two --allow-cloud` | first | `ab67ff3cb4` | 0 |
| `score-admission` | second | `5fc078c166` | 0 |
| `use-one --allow-cloud` | second | `2d84f3f0ca` | 0 |
| `use-two --allow-cloud` | second | `286c953b4c` | 0 |

Each command was started once; none was resumed, and `--close` and `--lost` were not used. One CPU core with thread caps of 1 for each step, no GPU and no local model. `second/admission.json` has sha256 `94f337d2d294425961b0dc093eacf1d8a70ea353f1d96a374037a773501ef4d9`.
