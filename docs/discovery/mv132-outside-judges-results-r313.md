# MV-132 Step 2a and use one: which outside judges may be used, and a reading that stays closed

> **Standing (D-138, D-146):** LLM-built and provisional; public and synthetic text only. No expert or operator judged a label. It decides nothing about MV-127's wording. Use one has been read by the judge, and **this lane has not opened its answers**: this record holds no label, share or agreement from it.

- **Row and lane:** MV-132 Step 2a and use one, lane `R313/A599`, Claude Code CLI, Claude Opus 5.5, pinned base `22494ea6a4ebdcaea84897c59d901b9ff244298f`.
- **Frozen by:** `docs/discovery/mv132-outside-judges-r313.md` and `experiments/preregistration/d138_outside_judges.json`, audited in PR #1670. No frozen file was changed; `verify-freeze` was ok before the first request.
- **Stored result:** `output/moves/mv132-r313/admission.json` (private folder).

**Result: one judge, reported alone.** MiniMax-M3 passed all three checks, the repeat check exactly at its bar. DeepSeek missed the trial by one reply. Kimi failed it with all 16 replies. Neither of those two was asked anything that measures its judgment, so this says nothing about how well they label. D-149 (on `main` since this run) orders one repair and a second trial for these two, as a module of its own in lane A600. Until then there is one judge and no panel.

## 1. Admission

| Check | Bar | DeepSeek | MiniMax | Kimi |
| --- | --- | --- | --- | --- |
| Trial: calls that end in a parsed reply | 15 of 16 | **14 of 16, failed** | 16 of 16 | **0 of 16, failed** |
| Rule check, voted: synthetic sentences right | 0.85 (72 of 84) | not asked | 79 of 84 (0.9405) | not asked |
| Beside: the nine 1(c) cases | none | not asked | 9 of 9 | not asked |
| Repeat check, voted: equal of 60 | 0.88 (53 of 60) | not asked | 53 of 60 (0.8833) | not asked |
| Beside: repeat share of single reads | none | not asked | 0.8481 | not asked |
| End | all three checks | not used | **admitted** | not used |

- **MiniMax's repeat check has nothing to spare.** One equal vote fewer and it would have failed. The freeze says what 60 sentences can tell: a judge whose true share is 0.84 passes in 24 % of cases, one with 0.80 in 7 %. So this pass does not show a true share of 0.88.
- **The stored file also lists "rule check" and "repeat check" as failed for DeepSeek and Kimi.** They were not asked: a judge that fails a check is asked nothing more, and a missing figure counts as not passed.
- This end is final under this freeze: the admission is closed. D-149 does not open it again; the second trial gets a record, a ledger and a folder of its own.

## 2. Why two judges failed

Neither failure is an outage: all 32 calls were answered, with no http error, no timeout and no http 429.

- **DeepSeek: 2 of 16 replies were cut** at the reply limit of 128 tokens. The other 14 parsed. All three judges had this limit; none of MiniMax's 628 replies was cut. The cause of the two long replies is not known, because the code stores no text of a failed reply.
- **Kimi: all 16 replies were marked "thinking".** Each came whole and was not empty. The code gives this mark for any one of three signs: a filled `reasoning_content` field, a reported count of reasoning tokens, or a thinking tag in the text. It does not store which one. The replies had 9.75 tokens on average, which leaves little room for real thinking. The loop-manager then sent three synthetic sentences by hand, outside this row's ledger: Kimi gave the plain label, an empty reasoning text and a count of one reasoning token (D-149). So the likely cause is that one counted token, not thinking. This lane did not make or check that probe, and the stored files do not show the sign for the 16 replies themselves. The frozen rule was followed as it stands.

**Was thinking really off?**

| Judge | What the replies show |
| --- | --- |
| MiniMax | Yes, as far as the replies show: none of the three signs in 628 replies, and no reply longer than 11 tokens. The code does not store whether a count of reasoning tokens was given |
| DeepSeek | No mark on the 14 whole replies. For the 2 cut ones it is not known: the code tests for a cut first |
| Kimi | Not shown: 16 of 16 were marked, with the field for "off" sent |

## 3. What the providers returned in admission

| | DeepSeek | MiniMax | Kimi | Together |
| --- | --- | --- | --- | --- |
| Model name in every reply | `deepseek-v4-pro` | `MiniMax-M3` | `kimi-k2.6` | |
| Different fingerprints | 1 | none given | none given | |
| Requests | 16 | 628 | 16 | 660 |
| Asked more than once | 0 | 0 | 0 | 0 |
| Http 429 | 0 | 0 | 0 | 0 |
| Input tokens | 91,732 | 3,329,853 | 90,315 | 3,511,900 |
| of these from the cache | 64,512 | 2,922,014 | 57,344 | 3,043,870 |
| Output tokens | 357 | 5,107 | 156 | 5,620 |
| Input tokens for a byte | 0.212 | 0.214 | 0.209 | |
| USD by the ledger | 0.040183 | 0.303801 | 0.041121 | 0.385105 |

- **Tokens for a byte** are below the 0.25 of the estimate and far below the 0.60 at which a stop would be about money.
- **MiniMax cost 0.30 USD where the estimate was 1.18,** because 88 % of its input came from the cache, which the estimate did not count on.
- **Time:** the command ran from 16:42:37Z to 16:57:41Z on 2026-12-19, about 15 minutes with the wait for its lease. It was started once and ended by itself with exit 0, long before the deadline of 5 hours. No judge was lost and `--close` was not used.
- **Kimi's account** is not on the lowest tier as far as 16 requests show: they were all answered in under 3 minutes without an http 429, and that tier allows 3 a minute. The daily limit was not tested.

## 4. Use one: read, not opened

The first 200 sentences of the frozen order, wordings P, M and C, three reads each, by the one admitted judge.

| | MiniMax |
| --- | --- |
| Requests done, of those planned | 1,800 of 1,800 |
| Requests open | 0 |
| Requests sent | 1,801 |
| Errors left after the last attempt | none |
| Http 429 | 0 |
| Input tokens | 10,713,206 |
| of these from the cache | 9,266,579 |
| Output tokens | 14,861 |
| USD by the ledger | 1.007816 |
| Time | 16:58:15Z to 17:36:23Z, about 38 minutes with the wait for the lease |

- The command was started once and ended by itself with exit 0 and no stop. It ends so only when every planned read is stored, and that is how "done" is known here: the journal was not opened.
- One request more than planned was sent: one read was asked a second time.
- The two judges that failed admission were not asked.
- `score-uses` was not run, and the journal of use one was not opened. Only `score-admission` read files under `run/`: the three admission journals. The figures wait until MV-127's wording is final (D-146 item 5).
- **The row has cost 1.392921 USD so far,** by this ledger, which does not hold the loop-manager's probe. The freeze estimated 47.88 for the whole row with three judges and no cache.

## 5. What this does not show

- **Steadiness is not correctness.** The repeat check says that MiniMax mostly gives the same answer again, not that the answer is right. The rule check uses 84 synthetic sentences.
- **Nothing about the quality of DeepSeek or Kimi.** Both fell at the form of the reply.
- Everything is LLM-built. No person judged a label.
- DeepSeek labelled the public top-up (OOD-05). MiniMax did not, so the judge that remains is not tied to that set.
- Nothing is said about private text: none was sent.
- The repeat check used OOD-01's sentences, not those of use one.

## 6. What comes next

1. **DeepSeek and Kimi:** repaired and tried again in lane A600, after its own audit (D-149). That change is made after their trial failed, and the rows above stay as they are. The two will have a longer reply limit than MiniMax.
2. **Use one of MiniMax stays closed** until MV-127's wording is final. D-148 sends that wording to a second round.
3. **If neither of the two passes,** use one can compare MiniMax with the two local readers only, and use two has one judge as well.

## 7. Runs

| Step | Lease | Exit |
| --- | --- | --- |
| `verify-freeze` | `b16c353057` | 0 |
| `admission --allow-cloud` | `e07bbaefd1` | 0 |
| `score-admission` | `030cd0f5df` | 0 |
| `use-one --allow-cloud` | `f616670c4e` | 0 |

One CPU core with thread caps of 1 for each step, no GPU and no local model. `admission.json` has sha256 `54dce5e09112ab680d7a19a60ba04d8fe8d474adfa363d7c6743a2d0a948e815`.
