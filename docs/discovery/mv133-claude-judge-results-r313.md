# MV-133 Step 2: Claude as an outside judge. Sonnet is admitted and its reading stays closed; Haiku is not admitted

> **Standing (D-138, D-147):** LLM-built and provisional; public and synthetic text only. No person judged a label. It decides nothing about MV-127's wording. Sonnet's two uses are finished, but **not read**: this record holds no label, share or agreement from them.

- **Row and lane:** MV-133 Step 2, lane `R313/A603`, Claude Code CLI, Claude Opus 5.5, pinned base `b79601bdd8e86ee4eb6ae8783aab10f171bdcb39`.
- **Frozen by:** `docs/discovery/mv133-claude-judge-r313.md` and `experiments/preregistration/d147_claude_judge.json`, audited in PR #1678. The planner's rules for this run are D-150. No frozen file was changed; `verify-freeze` was ok before the first request.
- **Stored result:** `output/moves/mv133-r313/admission.json` (private folder).

**Result.** Claude Sonnet 5.5 passed all three admission checks. Claude Haiku 5.5 passed two and failed the repeat check, so it is not admitted. Sonnet then read all of use one and use two. What it answered is opened only with `score-uses`, after MV-132's result is audited and merged. MV-127's wording is final since D-152: it is M.

## 1. Admission

| Check | Bar | Sonnet | Haiku |
| --- | --- | --- | --- |
| Trial: calls that end in a plain label | 15 of 16 | passed | passed |
| Rule check, voted: synthetic sentences right | 72 of 84 | passed | passed |
| Repeat check, voted: equal of 60 | 53 of 60 | passed | **failed** |
| End | all three | **admitted** | **not admitted** |

- **The figures are sealed.** The freeze lets `score-admission` show only which check was passed. The figures come with `score-uses`.
- **How near Haiku came to the bar is therefore not known here.** Two of its reads ended with a reply cut at 1,024 tokens, which the freeze counts as our fault, not the model's. The ledger shows where they lie: both in the repeat check, on the same sentence, one in each set of reads. So they can have changed the count by one sentence at most, and decided the check only if exactly 52 of 60 were equal. Whether that is so stays sealed until `score-uses`. The freeze gives no repair for it: "trial failed, technical" covers the trial only, and Haiku's trial held.
- **Haiku's failure changes nothing for Sonnet.** Haiku was to read neither use. It missed the frozen bar, so no later row may use it for volume on the strength of this admission.
- The admission is closed. `--close` was not used.

## 2. What came back in the admission

| | Sonnet | Haiku |
| --- | --- | --- |
| Model name in every stored reply | `claude-sonnet-5-5` | `claude-haiku-5-5` |
| Reads stored, of those planned | 628 of 628 | 628 of 628 |
| Requests sent | 628 | 687 |
| Reads asked more than once | 0 | 33 |
| Errors left after the last attempt: our fault | 0 | 2 (cut) |
| Errors left after the last attempt: the model's fault | 0 | 0 |
| Refusals | 0 | 0 |
| Http 429 / 529 | 0 / 0 | 0 / 0 |
| Requests with no settled reply | 0 | 1 |
| Replies longer than 128 tokens | 0 | 40 |
| Replies without a thinking count | 0 | 0 |
| Thinking tokens, all replies together | 0 | 0 |
| Input tokens | 5,222,630 | 5,738,601 |
| of these written to the cache | 1,590,934 | 1,304,823 |
| of these read from the cache | 3,629,184 | 4,431,034 |
| Output tokens | 8,290 | 30,648 |
| Input tokens for a byte | 0.336 | 0.335 |
| USD by the ledger | 4.428177 | 0.226311 |

- **Thinking was really off,** as far as the provider reports it: every settled reply carried a count, and every count was 0.
- **Haiku often did not keep to the form.** 33 reads had to be asked again, with 58 further replies in all. Some replies were long although thinking was off. A whole reply without a plain label is stored without an error and is the model's fault. All 33 reads that were asked again lie in the repeat check: 25 took three attempts, and 2 of these ended cut. So at most 23 reads of the repeat check ended without a plain label, and none of the rule check.
- **One request of Haiku has no settled reply.** The program does not store why; it was a server error or a lost connection, since no stored attempt belongs to it. Its reservation stays in the ledger in full.
- **Time:** 19:28:22Z to 19:44:52Z on 2026-12-19, 16.5 minutes. The command was started once and ended by itself with exit 0.

## 3. The checkpoint before use one (D-150)

| | Sonnet, measured | Rule |
| --- | --- | --- |
| Input tokens for a byte | 0.336 (the estimate took 0.40) | |
| Input read from the cache | 69 % | |
| Replies longer than 128 tokens | 0 | |
| Settled replies without a thinking count | 0 | |
| Cost of the whole row, projected | 21.19 USD | at most 75 |
| The same if nothing more were read from the cache | 53.78 USD | at most 75 |
| Ledger plus use one, projected | 19.11 USD | at most 88 |
| Ledger plus use two, projected, before it began | 22.64 USD | at most 88 |

So the run went on at once, as the rule says.

## 4. Use one and use two: finished, not read

| | Use one | Use two |
| --- | --- | --- |
| What was read | 200 sentences, wordings P, M and C, three reads | MV-132's 40 pairs |
| Requests done, of those planned | 1,800 of 1,800 | 240 of 240 |
| Requests sent | 1,800 | 240 |
| Requests open | 0 | 0 |
| Errors left after the last attempt | 0 | 0 |
| Http 429 / 529 | 0 / 0 | 0 / 0 |
| Replies longer than 128 tokens | 0 | 17 |
| Replies without a thinking count | 0 | 0 |
| Thinking tokens, all replies together | 0 | 0 |
| Input tokens | 17,405,244 | 2,560,380 |
| of these written to the cache | 5,799,348 | 853,140 |
| of these read from the cache | 11,598,696 | 1,706,280 |
| Output tokens | 23,833 | 6,889 |
| USD by the ledger | 15.910970 | 2.374288 |
| Start to end, with the wait for the lease | 46 minutes | 13 minutes |

- **Times on 2026-12-19:** use one from 19:45:27Z to 20:31:12Z, use two from 20:31:20Z to 20:44:28Z. Each command was started once and ended by itself with exit 0 and no stop.
- **"Done" is known without opening the journals:** a command ends with no stop only when every planned read is stored.
- **"0 errors" also covers replies without a plain label here.** Outside the trial the program asks such a read again, up to three times. Both uses took exactly one request for each read, so every read ended in an answer the parser knows. This says nothing about which answer.
- **Some replies in use two were long,** though none reached the limit and none reported thinking. All replies in use one were short. The reason is not known here, because nobody has looked at the text.
- **Use two has the same pairs as MV-132:** the file with the pairs is the same, byte for byte, as in both of MV-132's folders. No `--ruling` was given.
- `score-uses` was not run.

## 5. Money

| | USD by the ledger | Estimate of the freeze |
| --- | --- | --- |
| Sonnet, admission | 4.428177 | 12.57 |
| Haiku, admission | 0.226311 | 0.63 |
| Sonnet, use one | 15.910970 | 41.08 |
| Sonnet, use two | 2.374288 | 5.89 |
| The row | 22.939746 | 60.17 |

- **The row cost less than half of the estimate,** because the cache worked and because a byte made fewer tokens than assumed. The freeze gave 28 USD for the case that the cache works.
- 77.06 USD of the key's 100 are left for later rows. So far only this row has used the key.

## 6. What this does not show

- **Both models answer only at temperature 1.** The provider allows no other value. The three reads and the repeat check stand in for a setting near 0.
- **Steadiness is not correctness.** The repeat check says that Sonnet mostly gives the same answer again, not that the answer is right. The rule check uses 84 synthetic sentences.
- **Sonnet is not independent on which wording is better.** Claude Opus wrote the wording advice (D-133) and Claude lanes wrote the candidate wordings. Sonnet is reported beside MV-132's panel and never enters its mean.
- **Sonnet has no figure for C2.** It read P, M and C. MV-127 ended with M (D-152), so none is needed.
- Everything is LLM-built. No person judged a label.
- Nothing is said about private text: none was sent.
- The ledger counts at the provider's list prices. The account's region setting is not known here; if it were US-only, the real cost would be up to 10 % higher. This lane has not compared the ledger with the provider's console.

## 7. What comes next

1. **The D-023 audit of this record.**
2. **`score-uses` waits** for MV-132's result, audited and merged. MV-127's wording is final since D-152: it is M, which Sonnet has read.
3. **Haiku's figures** come with that result. Until then nobody should say by how much it failed.

## 8. Runs

| Step | Lease | Exit |
| --- | --- | --- |
| `verify-freeze` | `dfc5761ac0` | 0 |
| `admission --allow-cloud` | `45a4505ce3` | 0 |
| `score-admission` | `2a60877866` | 0 |
| `use-one --allow-cloud` | `542a21e98d` | 0 |
| `use-two --allow-cloud` | `9f24966b13` | 0 |

One CPU core with thread caps of 1 for each step, no GPU and no local model. `admission.json` has sha256 `af066627cc9b85610f4855f33a3cb4dd6cf8528d29fe265fc6236ccfc6b46986`. No journal under `run/` was opened; the counts come from the commands' output and the ledger.
