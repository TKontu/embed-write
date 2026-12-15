# MV-41, second attempt · Open codebook: reading (3), 10 roles and 0 marks found by discovery go on, marks from the lists only

Steps C to E (R313/A315, 2026-12-14) and step F plus `read` (R313/A336, 2026-12-14; Claude lane, D-008, resumed on `agy`, D-108), by "The second attempt at MERGE" (D-104) in row MV-41 of `docs/todo-09-corpus.md`. The record is `experiments/preregistration/open_codebook_keyed.json`. **D-023 audit passed with notes (2026-12-14, part 280, PR #1406 `issuecomment-7717993680`, strong-model LLM-built, no person confirmed it):** 1,416 checks independently verified across `requests-codebook.jsonl`, judge metadata/replies, `verdicts.json`, `comparison.json`, `candidates.json`, `results.json`, and `mv42-r313/list.json`; 0 mismatches. Everything here is LLM-built and counted by code; no person judged anything. No phrase, reply, brief, or name of a category was opened; this page holds counts, shares, and hashes only.

## Where it stands

**This is the second attempt at MERGE, and the form of its reply was changed after counts of the first attempt were seen.** The first attempt's reading (1), "the phrases cannot be sorted by this model", stays on record as the first attempt (`docs/discovery/open-codebook-r313.md`).

**Audited reading (3) (second attempt, PR #1406 `issuecomment-7717993680`):** `"a candidate codebook: 10 roles and 0 marks found by discovery go on, marks from the lists only"` (leads to: MV-42). Neither reading (1) nor (2) holds: the merge for a is readable, 0.005 of the a-answers stay unplaced (bar 0.10), 0.128 of the others fit no kind (bar 0.30), and 12 roles have a mean share of at least 0.03 (bar: four). Beside the roles: the two other group orders agreed with the standing merge by **`ari` 0.139 and 0.070** (below).

**No mark is sealed.** The merge for b stayed unreadable after three tries, so `marks_looked_at` is false and reading (3) carries `"marks from the lists only"`.

**Maker of each step:** SORT (taken from the first attempt), MERGE, PLACE, and step F's pass are all G1's, `c0.granite-4.1-30b`. G2 (`c0.gemma-26b`) and G3 (DeepSeek) were not due and not asked. **DeepSeek spend: 0 USD.** Step F's comparison verdicts are `"verdicts of language models on wording alone"` (`claude-fable-5-2`).

**The qualifier in `results.json`:** "made by a local language model from the phrases of a local language model and a cloud language model on 33 documents; no expert or operator judgment; a candidate is not a finding; the second attempt at MERGE, whose reply was given another form after counts of the first attempt were seen".

## The main doubt: the roles depend on the order of the groups

The merge for a was asked twice more with the same groups in another order. These passes decide nothing by the rule. Their agreement with the standing one over the 36 groups is **`ari` 0.139 and 0.070**, where 1 is the same grouping and 0 is what chance gives. All three replies were readable; both passes beside kept 20 kinds against the standing 18. By the review's shuffling (20,000 draws, standard deviation 0.039) 0.139 is above chance and 0.070 cannot be told from it. So which groups make one role is, to a large degree, an outcome of the order in which the model saw them. The audit and whoever reads MV-42 should know this.

## MERGE, by try

| Request | Groups asked | Phrases a group | Kinds listed | Groups given 0 | Not given, doubled, no such kind, no JSON | Readable | Tokens in / out |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| smoke a | 60 | 9 | 15 | 0 | 0 | yes | 7,641 / 1,461 |
| smoke b | 45 | 12 | 16 | 0 | 0 | yes | 7,611 / 1,241 |
| a, try 1 | 36 | 12 | 20 | 0 | 0 | yes | 3,580 / 1,413 |
| b, try 1 | 39 | 12 | 20 | 14 | 0 | no | 3,580 / 1,421 |
| b, try 2 (seed 41003) | 39 | 12 | 20 | 18 | 0 | no | 3,580 / 1,562 |
| b, try 3 (seed 41004) | 39 | 12 | 20 | 17 | 0 | no | 3,580 / 1,500 |
| a beside (41001) | 36 | 12 | 20 | 0 | 0 | yes | 3,580 / 1,477 |
| a beside (41002) | 36 | 12 | 20 | 0 | 0 | yes | 3,580 / 1,422 |

- Every request asked for all groups; none asked for groups left over. No reply was cut, no kind was unsound and no group was invented.
- **G1's smoke:** `is_in` true, `context` 16,384 (read from the server), `merge_a_taken_whole` true, `without_schema` false. It passed for a and for b at the first try.
- **The merge for a** listed 20 kinds, the most allowed; 2 held no group and were dropped, which leaves **18 categories**. No group is missing or without a kind.
- **No catch-all kind among the groups:** the largest category holds 7 of the 36 groups (0.194), the next ones 5, 3 and 3; 10 of the 18 hold one group each.
- **The merge for b failed on two rules in every try.** First, 0.359, 0.462 and 0.436 of the groups were given 0, "fits no feature", where 0.10 is allowed. Second, 1, 1 and 4 of the 20 kinds (tries 1, 2 and 3; all of them hold a group) have a test that does not start as the rule asks, which alone makes a reply unreadable; in the three replies for a it is 0, 0 and 0. The module's events do not count the second rule; the review of PR #1390 found it in the journal. So the marks were not lost only because 0 counts toward the bar: without that count no try would have been readable either. The outcome is the same, and nothing is changed for it.
- **The first attempt's failure did not return:** no group was doubled. Whether the new form alone did that is not shown, since nothing else was compared.

## PLACE and the seal

| Figure | a | b |
| --- | ---: | ---: |
| Answers | 5,920 | 5,169 |
| Unplaced answers (share) | 28 (0.005) | 5,169 (1.000), not asked: no features to place them in |
| Unplaced phrases | 27 | 4,537 |
| Fits none (share of the rest) | 756 (0.128) | none |
| Moved to the other half | 0 | 0 |

- An "X" on an a-phrase counts as "fits none", since there is no b half to ask.
- **Sealed: 18 roles, 0 marks.** 12 roles are at the bar of a 0.03 mean share. None is given by one annotator only, and none has too few documents; each has 5 examples.
- **Mean shares of the 18 roles,** over the sentences each annotator gave an a, largest first: 0.129, 0.099, 0.081, 0.076, 0.073, 0.044, 0.041, 0.039, 0.038, 0.036, 0.035, 0.033, 0.026, 0.026, 0.026, 0.025, 0.024, 0.017.

## Taken from the first attempt

`groups.json` and SORT's outcome stand as they were; no request was repeated. Steps A and B, with their stability (a 0.441, b 0.619), are in the first page. After SORT a holds 36 groups with 6,513 answers and b 39 with 4,576. PLACE starts again from the single phrases, so its a half has 5,920 answers.

## Step F, comparison and `read` (R313/A336, unaudited)

Verdicts are `"verdicts of language models on wording alone"` (`claude-fable-5-2`), `marks_looked_at: false`. Beside the 18 sealed roles, the two other group orders agreed with the standing merge by **`ari` 0.139 and 0.070**.

### Verdicts and third-judge settlement

| List | Judged | `same` | `part` | `spread` | `none` | `not looked at` | Settled by third |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| List 1 (19 total) | 14 | 3 | 0 | 7 | 4 | 5 | 1 |
| List 2 (128 total) | 103 | 11 | 32 | 54 | 6 | 25 | 28 |

- **Why not found (step F `missed_a` pass over 5,850 phrases; 11 unplaced, share 0.002; b: 0 asked, 0 unplaced):**
  - List 1 (4 `none`): 4 `"in the open labels, missed by the merge"`.
  - List 2 (6 `none`): 3 `"in the open labels, missed by the merge"`, 3 `"in the open labels, under the share"`.
- **Words of D-092 (for D-090's nine roles; D-091's five marks not looked at):**
  - `kept`: 2 categories (mean shares 0.129, 0.039)
  - `split`: 4 categories (mean shares [0.076, 0.099], [0.099, 0.041], [0.044, 0.038], [0.033, 0.024])
  - `narrowed`: 1 category (mean share 0.073)
  - `merged`: 0 categories
  - `dropped`: 2 categories
  - `new`: 8 entries (mean shares 0.081, 0.036, 0.035, 0.026, 0.026, 0.026, 0.025, 0.017)

### What goes on to MV-42 (five-rule breakdown and limit cutoffs)

| Kind | Rule (1) | Rule (2) | Rule (3) | Rule (4) | Rule (5) | Total going on | Cut off by limit | Passed over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Roles (limit 14; `ari` 0.139, 0.070) | 4 | 10 | 0 | 0 | 0 | 14 | 13 | 0 |
| Marks (limit 10; lists only) | 0 | 0 | 5 | 0 | 0 | 5 | 0 | 0 |

- Roles fill the 14-role limit in rules (1) and (2) (4 from the loop manager's five not `same`, plus 10 discovery entries with mean share >= 0.03), cutting off 13 further candidates. Marks take D-091's 5 under rule (3) (`"marks from the lists only"`).

### Beside figures (deciding nothing)

- **Answers placed with their group:** 0.443 (0.443341).
- **`nmi` of role:** L document 0.070, area 0.027; D document 0.072, area 0.029.
- **Per-entry agreement across entries 1–18 (by number only):** `given_by_the_second_too` ranges 0.222 to 0.538; `kappa(L, D)` ranges 0.147 to 0.540. `marks_on_one_sentence`: none.

### Judge sessions (all `claude-fable-5-2`, exit 0, 1 turn, `is_error: false`, `stop: end_turn`)

Each judge (`judge-1`, `judge-2`, `third`) ran in its own empty folder with all tools disabled (`--tools '' --safe-mode --strict-mcp-config --disable-slash-commands`) and the module's brief on stdin; list 2 resumed that same judge's session.

| Call | Session | Lines | Brief sha256 | Reply sha256 |
| --- | --- | ---: | --- | --- |
| `judge-1-list-1` | `c72cb527-2db8-44c0-8383-1a926debd520` | 14 | `343ba771751c507e0f722c251bad2c60a6165993fb97b8df18ed0338b27af2b9` | `0bd2449946135fe2792169074746bf7c853d5d751cb6f54f625e6c3240c9dfc6` |
| `judge-1-list-2` | `c72cb527-2db8-44c0-8383-1a926debd520` | 103 | `70ba7312afa6ab11b85e4d52ac17a18b4ed5ba18df683617e738c444feded2a3` | `3e2b33d2d03e623e6a7484f5fd284a83329d79714336c915bc683cc4edc9d826` |
| `judge-2-list-1` | `c540ed24-3cfa-43da-a7ac-78876f819652` | 14 | `c538836efb5479ec254b900a93b7a55c20e932baf55f8b56a0c91fc451756e92` | `f4295429a0310f8fca6a26790b9279f280f1be67ce7534ebfc06c66b3af8ffa1` |
| `judge-2-list-2` | `c540ed24-3cfa-43da-a7ac-78876f819652` | 103 | `c1a0a82739d192af20d4e0193d6aef2a4ca39309491b612a7f730bde984afc5c` | `927b1a488402f154e9122ddb04682af8962a73dff426bc9f483f8cba5f23702e` |
| `third-list-1` | `ddfff5ca-bb27-4db5-a917-ee4388b7ba4c` | 1 | `14ff8b0976a3ebac6d539ad5d3303a341717dbd476ab2adf7ef21ecc6c03bd90` | `793972e5443e1a6edb1b3c46f485243cbbc57faf3c20579fa911ead6888903ab` |
| `third-list-2` | `ddfff5ca-bb27-4db5-a917-ee4388b7ba4c` | 28 | `0185551e81e67377d8aea8f8749b789c341548856d86beadf8602f0a9d8e0dd2` | `8b847cdb377e8a4778c78058644638544404678ff03aa177397d8324c344b4f0` |

Commands:
- `judge-1-list-1`: `'claude' '-p' '--model' 'fable' '--tools' '' '--safe-mode' '--strict-mcp-config' '--disable-slash-commands' '--output-format' 'json' '--session-id' 'c72cb527-2db8-44c0-8383-1a926debd520' < judge-1-list-1.txt`
- `judge-1-list-2`: `'claude' '-p' '--model' 'fable' '--tools' '' '--safe-mode' '--strict-mcp-config' '--disable-slash-commands' '--output-format' 'json' '--resume' 'c72cb527-2db8-44c0-8383-1a926debd520' < judge-1-list-2.txt`
- `judge-2-list-1`: `'claude' '-p' '--model' 'fable' '--tools' '' '--safe-mode' '--strict-mcp-config' '--disable-slash-commands' '--output-format' 'json' '--session-id' 'c540ed24-3cfa-43da-a7ac-78876f819652' < judge-2-list-1.txt`
- `judge-2-list-2`: `'claude' '-p' '--model' 'fable' '--tools' '' '--safe-mode' '--strict-mcp-config' '--disable-slash-commands' '--output-format' 'json' '--resume' 'c540ed24-3cfa-43da-a7ac-78876f819652' < judge-2-list-2.txt`
- `third-list-1`: `'claude' '-p' '--model' 'fable' '--tools' '' '--safe-mode' '--strict-mcp-config' '--disable-slash-commands' '--output-format' 'json' '--session-id' 'ddfff5ca-bb27-4db5-a917-ee4388b7ba4c' < third-list-1.txt`
- `third-list-2`: `'claude' '-p' '--model' 'fable' '--tools' '' '--safe-mode' '--strict-mcp-config' '--disable-slash-commands' '--output-format' 'json' '--resume' 'ddfff5ca-bb27-4db5-a917-ee4388b7ba4c' < third-list-2.txt`

## What was sent

| Stage | Requests with a reply | Longest prompt, tokens | Seconds of replies |
| --- | ---: | ---: | ---: |
| smoke G1 | 2 | 7,641 | 121.4 |
| merge G1 (a, b and two beside) | 6 | 3,580 | 348.4 |
| place (step D) | 307 | 665 | 4,845.3 |
| compare pass (`missed_a`, step F) | 312 | 879 | 4,880.5 |

- **The new journal (through step F):** 628 sent, 627 answered, 1 lost (HTTP 503 in step D) and sent again, 0 cut, 0 schema drops, 0 refused; all 628 with the schema. 628 of the cap of 1,600 are used. The first attempt's 21 requests, 5 of them SORT's, are in its own journal.
- **PLACE by try (step D):** 293, then 11, then 3 requests for the phrases still unplaced. 291 entries did not count over all tries, every one for a "wrong beginning". 28 pairs of one request begin with the same three words and cannot be told apart.
- **Step F `missed_a` by try:** 293, then 17, then 2 requests (312 total, 0 lost, 0 cut); 310 entries did not count for "wrong beginning" and 72 for "outside what the prompt allows"; 28 pairs alike; 11 phrases stayed unplaced (of 5,850 asked).
- **Tokens in:** 15,252 for the smoke, 21,480 for the merge, 199,209 for PLACE, 269,278 for step F `missed_a`. Out: 2,702 and 8,795; the journal does not keep PLACE's or `missed_a`'s. No prompt passed 12,288 tokens (step F longest prompts: peak 879 tokens at job 222 [612 words], peak 617 words at job 0 [878 tokens]).
- **Exit codes and logs:**
  - Steps C–E (A315): `smoke G1` 0, `merge G1` 0, `place` 1, 1, then 0, `seal` 0. The first two ends of `place` were `waiting: gq status is unreadable`: the broker could not be reached, from about 14:48 to 14:52 UTC. The same command went on from the journal under the same lease.
  - Step F and `read` (A336): `compare judges` 0 (`/tmp/a336/logs/judges.log`, head `14807939c8be`), `compare third` 0 (`/tmp/a336/logs/third.log`, head `14807939c8be`), `compare pass` 0 (`/tmp/a336/logs/pass.log`, head `14807939c8be`, finished 2026-12-14T23:28:16Z), `read` 0 (`/tmp/a336/logs/read.log`, head `9aed62232c2d`, run once).
- **Leases and thread caps (D-081):**
  - A315: `ce6409ad14` (`llm=c0.granite-4.1-30b`; smoke, merge, place; 14:06 to 15:43 UTC), `da1717bb01` (`cpu:4`, math threads 4; `seal`).
  - A336: `2282a4664d` (`compare judges`), `47b5bfb3a7` (`compare third`), `a8fed5b722` (`llm=c0.granite-4.1-30b`; `compare pass`, 22:04:59Z to 23:28:16Z), `84b028859c` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`; `read`).
- **Unloads (D-089):**
  - A315: lease `66aa8e0e2a`, OK; no model was loaded afterwards.
  - A336: queued unload lease `090e1fc69f` (`llm=c0.granite-4.1-30b`) was cancelled via `gq release 090e1fc69f` at 2026-12-14T23:34Z after checking `gq status` showed `c0.granite-4.1-30b` was already off GPU 1 (replaced by `c0.gemma-26b`) and another lane (`r313-a334`, lease `28a76d63fb`) also queued `llm=c0.granite-4.1-30b`.
- The module was run itself, not through `card_rule`.

## Hashes

- **Sealed codebook, `output/moves/mv41b-r313/codebook.json`:** `b266c8c62d54e3569f3638c19d7573bfc236e5eef1bbf30a569e17a850843c17`.
- **List 2, `docs/research/prior-schemes-r313.json`,** hashed by the module and not opened by this lane: `86846146f50ee7b6cd7e4279891a20670c272b14a86025a31ac8965eac093a96`.
- Groups, `groups.json`: `864349ce752fd9ff772c557ba6a653d1380878e21ce9da94d4d3498a97311e3a`.
- `seal.json`: `31ee689dfc3442810e72b97f919360dc7256d3e4a00c8b0357d5df718778c6d2`.
- `verdicts.json`: `ffddfa8d52df1ffb50f5925f3b9a7eeb27acc33e0e1a3295215b53ff04293cf3`.
- `comparison.json`: `f2a8ab7b38866412dcd626923a407bef119db2e3846329aa200d6bd107a4fde7`.
- `candidates.json`: `1ebe29487fc9e4b180363e1f15bbff2a109b84ae0e54be9fef66b5b34d48fb01`.
- `results.json`: `267c02dd71465a9f8281a6e16efa8c107b99fb51b356193d1474fab0f14590b9`.
- The journal, `requests-codebook.jsonl`: at seal (A315) `a105ab6759341bc4b3db308353a88c1432bdbda96030dec1e01dc49747ec67a4`; after step F (A336) `d95df0e1bc9b781ccf3efea7ac0534f3ae257e95f4c7efea490ab97a4c39a6cd`.
- Freeze `3f15127f90a05b5ba355f6db02bb8a955980a7d02948911f7bbd79f6815be392`, module `fdae5b3683f76832a18df16b635c05eb4c4edb8f5c6aa66c1426962a398e3a47`, both as the record names them. The six files of the first attempt still have the hashes the freeze pins.

## Limits

- One model made every step, and its merge for a moves with the order of the groups (above).
- Nobody read the replies, the names or the examples, so whether the 18 roles make sense is not known.
- The grouping of a is unsteady (0.441), and the merge was given that grouping.
- MV-40's missing answers are few but not random, and L's b-answers repeat themselves (its audit); both are in the input.
