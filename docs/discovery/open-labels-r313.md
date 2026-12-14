# MV-40 · Open labels: what two models say each sentence does

Step 2, the run (R313/A304, 2026-12-14; Claude lane, D-008), by the protocol of D-098 in row MV-40 of `docs/todo-09-corpus.md`. The record is `experiments/preregistration/open_labels.json`. **Unaudited: the D-023 audit comes before the reading is relied on.** Everything here is LLM-built: two language models wrote the answers, code counted them, and no person judged anything. No phrase and no reply was opened; this page holds counts only.

## The reading

**Reading (3), word for word:** "the open labels can be consolidated". Its qualifier: "one local language model and one cloud language model, 33 documents, 73 % of the sentences from sections of over 40 sentences, no expert or operator judgment".

It says that both readers answered steadily and that their answers are not a few canned labels. It does not say that the answers are right, that the two readers agree, or that good categories will come out of them. The row leads from here to MV-41, after the audit.

## The readers

- **L** is `c0.qwen3.8-27b-hq`, a local model; its replies name themselves `qwen3.8-27b`. Both parts, a and b, are used.
- **D** is DeepSeek `deepseek-flash`, thinking off, a cloud model that got corpus text only; its replies name themselves `deepseek-flash`. Both parts are used.
- **E**, the fallback, was not called: both smokes passed.

Question a is what the sentence does for the reader. Question b is what else is notable about how it is written.

## Figures

Basis: the same 3,007 sentences for each reader, in 189 stretches of 126 sections of 33 documents.

| Figure | L | D |
| --- | ---: | ---: |
| Sentences asked | 3,007 | 3,007 |
| Answered a | 2,977 | 2,943 |
| Share without an a (bar of reading 1: over 0.10) | 0.010 | 0.021 |
| Distinct a-phrases | 2,948 | 2,918 |
| Median words of a | 7 | 6 |
| a over 12 words | 0 | 0 |
| Share of sentences in the ten most frequent a-phrases (bar of reading 2: over 0.60) | 0.009 | 0.009 |
| Share covered by the ten most frequent first words of a | 0.548 | 0.437 |
| Answered b | 2,977 | 2,943 |
| Share without a b | 0.010 | 0.021 |
| Share of "nothing" among the b given | 0.161 | 0.093 |
| Share of b "nothing" or missing (bar of reading 3's "for a only": over 0.95) | 0.169 | 0.112 |
| Distinct b-phrases, "nothing" left out | 2,108 | 2,471 |
| Median words of b, "nothing" left out | 6 | 4 |
| b over 12 words | 0 | 0 |
| Share covered by the ten most frequent first words of b | 0.906 | 0.435 |

| Missing, by reason (a / b) | L | D |
| --- | ---: | ---: |
| not given | 0 / 0 | 0 / 0 |
| doubled | 0 / 0 | 0 / 0 |
| wrong beginning | 30 / 30 | 64 / 64 |
| empty | 0 / 0 | 0 / 0 |
| no JSON | 0 / 0 | 0 / 0 |

Every missing answer is a "wrong beginning": the three words the reader copied did not match the sentence of that number, three times. a and b are missing together, so no sentence has its two answers from two replies. After the first try L lacked 142 sentences and D 230; asking again by number left 30 and 64. Whether a wrong beginning was an answer to another sentence or only a badly copied start is not known, because nobody read the replies.

### By area

The seven areas stand by number, in the order of their names.

| Part | Reader | Sentences | Answered a | Answered b | "Nothing" among b | Distinct a | Distinct b | Median words a | Median words b |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | L | 204 | 204 | 204 | 0.103 | 203 | 157 | 7 | 5 |
| 1 | D | 204 | 203 | 203 | 0.113 | 198 | 176 | 6 | 4 |
| 2 | L | 622 | 613 | 613 | 0.124 | 612 | 499 | 7 | 6 |
| 2 | D | 622 | 614 | 614 | 0.094 | 613 | 531 | 6 | 5 |
| 3 | L | 363 | 363 | 363 | 0.154 | 362 | 273 | 7 | 6 |
| 3 | D | 363 | 350 | 350 | 0.094 | 346 | 309 | 6 | 5 |
| 4 | L | 265 | 246 | 246 | 0.195 | 245 | 193 | 7 | 6 |
| 4 | D | 265 | 263 | 263 | 0.046 | 262 | 248 | 6 | 4 |
| 5 | L | 569 | 568 | 568 | 0.155 | 565 | 446 | 7 | 6 |
| 5 | D | 569 | 562 | 562 | 0.098 | 562 | 487 | 6 | 4 |
| 6 | L | 528 | 528 | 528 | 0.161 | 514 | 402 | 7 | 6 |
| 6 | D | 528 | 512 | 512 | 0.092 | 512 | 455 | 6 | 4 |
| 7 | L | 456 | 455 | 455 | 0.229 | 453 | 317 | 7 | 6 |
| 7 | D | 456 | 439 | 439 | 0.103 | 438 | 388 | 6 | 5 |

19 of L's 30 missing sentences are in area 4.

### Sections of over 40 sentences apart

| Part | Reader | Sentences | Answered a | Answered b | "Nothing" among b | Distinct a | Distinct b | Median words a | Median words b |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sections of over 40 sentences | L | 2,195 | 2,168 | 2,168 | 0.162 | 2,151 | 1,569 | 7 | 6 |
| Sections of over 40 sentences | D | 2,195 | 2,161 | 2,161 | 0.091 | 2,149 | 1,850 | 6 | 4 |
| Other sections | L | 812 | 809 | 809 | 0.157 | 799 | 603 | 7 | 6 |
| Other sections | D | 812 | 782 | 782 | 0.098 | 772 | 670 | 6 | 5 |

## What ran

The smokes asked one job each, the longest prompt (10 sentences, 5,788 words).

| Smoke | L | D |
| --- | ---: | ---: |
| In, with parts | yes, a and b | yes, a and b |
| Answered a / b of 10 | 10 / 10 | 10 / 10 |
| Tries | 1 | 1 |
| Prompt tokens, against 5,788 words | 7,900 | 7,476 |
| Seconds | 157.5, model load included | 2.0 |
| JSON schema | sent, taken | not used; JSON mode |

Both prompts were taken whole by the row's test: the prompt tokens are not below the words. Each pass then ran its 364 jobs to the end. L kept the schema throughout.

| Requests, smoke included | L | D |
| --- | ---: | ---: |
| Sent | 448 | 505 |
| Answered | 448 | 505 |
| Lost | 0 | 0 |
| Refused | 0 | 0 |
| Cut replies | 0 | 0 |
| Entries with a number not asked | 0 | 0 |
| Prompt tokens | 1,295,209 | 1,410,223 |
| Completion tokens | 175,782 | 133,073 |
| Replies without token counts | 0 | 0 |

- **Tries:** L finished 295 jobs in one try, 55 in two and 14 in three; D 255, 78 and 31.
- **Time (UTC):** D from 06:16 to 06:33, L from 06:16 to 07:36. The median reply took 10.7 s (L) and 1.8 s (D).
- **Cost:** D 0.5828 USD of a cap of 1.16, counted by the module at the peak price without cache, so the provider's bill can be lower. No part of it rests on replies without token counts. L cost nothing.
- **Before D's smoke:** the provider's model listing named `deepseek-flash` (06:16 UTC, a GET and no chat request).
- **Leases:** 1eaeda6f08 (smoke L), 80a825a7da (pass L), both `llm=c0.qwen3.8-27b-hq`. D and `read` need none. Unload of L's model: lease a1198bd1f1, OK; no model was loaded afterwards.
- **Freeze:** sha256 `dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588`. Nothing in module, prompt, freeze or record was changed.

## Limits

- The count of distinct phrases is high for both readers because nearly every sentence got wording of its own. That rules out canned labels and says nothing about how many different things are said.
- L's b-answers open alike: ten first words cover 0.906 of the sentences, against 0.435 for D. The row gives this figure beside the reading and it decides nothing.
- `read` measures no agreement between the two readers.
- A wrong number is caught only by the sentence's first three words. 46 pairs of sentences in one request begin alike and cannot be told apart, and 6 sentences are not checked.
- The questions already split function from manner, and "for the reader" asks for a function towards a reader. Two models can share a blind spot, and their training holds schemes of this kind.
- 2,195 of the 3,007 sentences come from sections of over 40 sentences, on which no reader has been checked.
- D is also a judge in MV-42 and so helps to make what it judges there (D-098).
- The operator's own documents were not given, so there is no stratum of them.
- No phrase of this row, and no label derived from one, trains or scores a model (D-093).

## The audit (D-023, 2026-12-14)

A strong model, LLM-built, one auditor with its own script (PR #1367, issuecomment-7691444300): passes with notes, 0 material; 265 values of this document recomputed, 0 differ. It opened no phrase. Where this section and the text above differ, this section holds.

- **The missing answers are few and not random.** 19 of L's 30 stand in one section of 180 sentences, in two requests. 31 of D's 64 are four whole requests, and three short sections (10, 6 and 5 sentences) have no answer of D at all. D loses more in short sections: 30 of 812 sentences outside the long sections against 34 of 2,195 inside. 313 of the 3,007 sentences have a word with a sign inside it among their first three words: L lost 6.1 % of these against 0.4 % of the rest, D 7.3 % against 1.5 %. So many "wrong beginnings" may be a differently spelled copy of the start; that is inferred from counts. 2,914 sentences have both readers, 92 one, 1 neither.
- **"No canned labels" holds for question a only.** For b, L gave 2,108 distinct phrases in 2,499 answers that are not "nothing", one of them 47 times; D 2,471 in 2,670, the most frequent 8 times. The row tests a alone, so the reading stands.
- Not checked: the provider's listing (not logged) and its bill; that the 5,788 words are the prompt's; the gate was read, not run again.
