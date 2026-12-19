# MV-133 Step 1: Claude as an outside judge beside MV-132, frozen before any request

- **Status:** frozen with Planner Amendment 1 (D-149), waiting for its D-034 audit. No model was asked, no GPU used, `0.00` USD spent.
- **What it is:** everything Step 2 needs so that Claude Sonnet 5.5 reads the same public sentences as MV-132's judges. Claude Haiku 5.5 goes through the admission only. LLM-built and provisional; no expert or operator judged a label.
- **It decides nothing about the wording.** MV-127's rule stays the only one.
- **Sonnet is not independent on which wording is better.** Claude Opus wrote the wording advice (D-133) and Claude lanes wrote the candidate wordings. Every result says so.
- **Row, rulings:** MV-133; D-147, D-149, D-138, D-139, D-145, D-146. **Code:** `experiments/d147_claude_judge.py` (caller: its own command line; not wired into the product, by design). **Tests:** `tests/test_d147_claude_judge.py`. **Record:** `experiments/preregistration/d147_claude_judge.json`, sha256 `973de2889588b736682c1566cd6e108dc60278f73ae2ee60b3d29a7949f16a5e`. **Private output:** `output/moves/mv133-r313/`, now only `plan.json`, the same bytes as MV-132's, sha256 `958a2f946ee7176326a6f5bc808d9b9cce44c4697c346bb98206b396f2f7e685`.

## 1. What it costs

In USD, at `0.40` tokens a byte and the plain input price:

| Part | Requests | Bytes of prompt | Estimate | Stop (3 times) |
| --- | --- | --- | --- | --- |
| Sonnet, admission | 628 | 15,556,233 | 12.57 | 37.71 |
| Sonnet, use one | 1,800 | 50,900,316 | 41.08 | 123.24 |
| Sonnet, use two | 240 | 7,308,033 | 5.89 | 17.68 |
| Haiku, admission | 628 | 15,556,233 | 0.63 | 1.89 |
| **The row** | | | **60.17** | |

- **The estimate is below the `70` USD of the packet, but it does not hold in every case.** The requests ask for the provider's cache, and writing to it costs a quarter more than plain input. If no equal prompt were ever read from the cache, the row would cost about `75` USD. If the cache works, it costs about `28` USD. The admission shows which it is, before the expensive part; it costs about 13 USD, or about 16.5 if nothing is read from the cache, at the same tokens a byte.
- **`0.40` tokens a byte** comes from the provider's sentence that 1 million tokens are about 2.5 million characters. MV-132 took `0.25` for its judges. The real figure is open until the trial.
- **Replies of up to `1,024` tokens** (D-149) are not in the estimate, which takes 20 tokens a reply. If every reply were that long, the row would cost about 27 USD more.
- **No model is stopped for money in an ordinary run.** A request reserves at most `0.11` USD, and each model has one open at a time. All reservations of the row added up would be about 216 USD, but they are never held together. Only with no cache and every reply at the limit at once would the row reach the stop of the key.
- **`100` USD for the key is a hard stop.** It counts every row that uses the key, in one ledger with a lock: `output/claude-judge/ledger.jsonl`. Each request is reserved at its worst case first (one token a byte, at the price of writing the cache) and settled at the reported tokens. A lost reply keeps its reservation.
- The stop for use one lies above 100 USD, so there the stop of the key comes first.

## 2. The two models

Read in the provider's documentation on 2026-12-19; the pages are listed in the record. Prices are USD for a million tokens.

| | Sonnet | Haiku |
| --- | --- | --- |
| Model id, nothing else allowed | `claude-sonnet-5-5` | `claude-haiku-5-5` |
| Input / cache write / cache read / output | 2.00 / 2.50 / 0.10 / 10.00 | 0.10 / 0.125 / 0.01 / 0.50 |
| Thinking | off by `between_tools`; `disabled` gives an error | off by `disabled` |
| Temperature | only the default, `1` | only the default, `1` |
| Reply limit | 1,024 tokens | 1,024 tokens |

- **A temperature near `0` is not possible.** Both models refuse every value but the default, so the field is not sent. The three reads and the repeat check show how steady the answers are.
- **No other model answers after a refusal.** The provider offers that; D-147 allows only these two ids. A refused read has no answer, is not sent again, and is counted by its reason.
- **Plain http, not the provider's package:** the package looks for a key in the environment by itself and repeats requests the ledger would not see.
- **Open until the trial:** whether replies really hold no thinking; the model name in the reply (stored, decides nothing); tokens a byte; whether the cache is used.

## 3. When a reply is no answer (D-149)

MV-132's first trial refused two judges for technical reasons. D-149 then set two points, before any request to Claude:

- **Thinking** is a thinking block with text in it, also a redacted one, a thinking tag in the reply, or more than 4 thinking tokens. The provider leaves the text out of such blocks by default, so in practice the count decides. It is stored for every reply that has one. If a reply has no count, an empty block cannot be told from hidden thinking; the reply then counts as good.
- **The reply limit is 1,024 tokens.** The parser is MV-132's, so a reply without a plain label still fails. Replies longer than 128 tokens are counted.

| What comes back | Whose fault | Why |
| --- | --- | --- |
| cut | ours | the reply limit is ours |
| other stop | ours | nothing in the request asks for a stop sequence, a tool or a pause, and the freeze checks the length |
| unreadable | ours | no reply in the documented form came back |
| thinking | ours | the setting that turns thinking off did not work |
| http | ours | the provider calls the request bad |
| empty | the model | it ended its turn without a word; the provider documents that this happens |
| refusal | the model | it or its safety check declined; no setting of ours changes that |
| no plain label | the model | a whole reply came back and the parser finds no label; stored without an error |

These are good replies: several text blocks (they are joined), an empty thinking block, an unknown block beside the text, another model name, a missing token count (its reservation then stays in full).

**A trial that fails only through faults of ours ends in its own state, "trial failed, technical".** "Only" means: it would have held if those calls had been answered. Nothing is written as the final admission and nothing is asked anew. The planner decides: one repair at most, or the model is given up by name.

## 4. What is the same as in MV-132

Samples, finished prompts, guard, votes, checks, bars and figures are MV-132's own functions, imported and not changed. The digests of all finished prompts stand in the record. The dry run compared the prompts Sonnet gets with those MV-132 sends: the same set in the admission and in both uses.

- **Admission,** wording C: trial (15 of 16), rule check (72 of 84), repeat check (53 of 60).
- **Use one:** 200 sentences under P, M and C, three reads, majority.
- **Use two:** MV-132's 40 pairs. If MV-132 has already fixed its pairs, the command refuses any others.
- **Private text:** MV-132's two checks stand before every request: before a prompt is built, and on the finished prompt. Its attacks were repeated against the new client; `0` bytes were sent.

**What could not be reused,** because it is bound to MV-132's three judges or breaks a limit of D-147, and was written again small: the client, the ledger, the count of money, the pass and fail of the admission, and the reader of the key (MV-132's looks into the environment first).

## 5. Sealed until MV-127's wording is final

- The reading commands show requests, errors, tokens and USD.
- `score-admission` says only which check was passed. Its figures come with the result.
- `score-uses` refuses before it opens a journal, until the wording is final, round 2 included.
- The journals are plain files. That nobody opens them is a rule for people; the code cannot enforce it.

## 6. The figures

- Use one: Sonnet with each judge of MV-132 and with each local reader, for each wording, and M and C against P. Each judge of MV-132 is compared with Sonnet alone, so one that read less cuts only its own pair.
- **MV-132 has two modules (D-149).** DeepSeek and Kimi are read by the second one, in the folder `second/`. Its result is the row's; each judge's answers are taken from where they are. One function knows this. The packet's "MV-132's own end and files" was written before that. The dry run drove the second module itself, as lane A600 had it committed (not merged yet).
- **Sonnet never enters a mean of MV-132's panel,** and MV-132's end and files are read, never changed.
- Use two: the split for Sonnet, beside MV-132's own if the pairs are the same.
- MV-132's floors hold: 95 % of the sentences with a role, 40 sentences, 10 pairs. Below them it is "not measured".
- **If MV-127 ends with C2, Sonnet has no figure for it.** D-147 gives Sonnet P, M and C. Reading C2 would need a ruling, a change of code and about 15 USD more. After D-148 this case is a real one.

## 7. How it can end

| What happens | End |
| --- | --- |
| Sonnet misses a check | Sonnet failed the admission; both uses are not read |
| Sonnet stops for good in the admission and is given up with `--close sonnet` | Sonnet was lost in the admission |
| A trial fails only through faults of ours | trial failed, technical: nothing is closed, the planner decides |
| The same, then given up with `--close` | Sonnet was lost in the admission |
| Both uses are read | Sonnet is reported beside the others |
| A use is open and given up with `--close` | Sonnet is reported on the part it has read |
| Neither use reaches the floors | Sonnet was admitted, and neither use has a figure |
| MV-132 kept no judge | Sonnet is reported with the local readers |
| MV-132 has no result yet | the score waits; `--without-mv132` leaves it out, for good |
| Http 429 or 529 | waited out for up to an hour a request, then a stop; nothing is counted as an answer |
| Other server errors or a lost connection | five tries, then a stop |
| The account's own limit, or a refused key | a stop at once |
| A kill | the same command resumes; the request in flight keeps its reservation |

Haiku failing or being lost changes nothing for Sonnet.

## 8. Commands of Step 2

The conditions and how to check them stand in the record under `step2_commands`.

```sh
# the D-034 audit of this freeze is posted and the pull request is merged; MV-132 need not have run
/work/gpuqueue/bin/gq run -c cpu:1 -e 90m -n "embed-write MV-133 admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d147_claude_judge admission --allow-cloud
# the admission has ended for both models; give up one that will not answer again with --close <model>
/work/gpuqueue/bin/gq run -c cpu:1 -e 5m -n "embed-write MV-133 score-admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d147_claude_judge score-admission
# the admission is closed and Sonnet was admitted; MV-127 need not have ended
/work/gpuqueue/bin/gq run -c cpu:1 -e 180m -n "embed-write MV-133 use-one" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d147_claude_judge use-one --allow-cloud
# MV-127's round 1 has its final score, and the planner has stated D-143's count for it; if the round is ruled not measured, add --ruling round-1-not-measured. use-one has ended or was stopped
/work/gpuqueue/bin/gq run -c cpu:1 -e 45m -n "embed-write MV-133 use-two" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d147_claude_judge use-two --allow-cloud
# MV-127's wording is final, round 2 included; both uses have ended, or what is open is given up with --close; MV-132 has its result or kept no judge. Where the planner rules on a round, add --ruling with one of round-1-not-measured, round-2-not-measured, round-2-not-approved
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-133 score-uses" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d147_claude_judge score-uses
```

The lease times are guesses; no speed was measured. Revise them once the first requests show it.

## 9. Choices of this lane

- The admission shows pass or fail and no figure. MV-132 shows its figures there; the packet seals them.
- Effort is not sent, so each model answers at its default (Sonnet high, Haiku medium).
- The cache is asked for, with equal reads one after the other.
- An hour as the longest wait for one request, and five tries for other failures.
- An outage in the trial is a stop, not a failed call. MV-132 counts it as failed; its audit named that.
- `--close` in the admission names the model it gives up. It can be given twice.
- "On technical grounds only" is read as: without our faults the trial would have held. A trial that the model's own failures alone would have lost is an ordinary failure.
- An empty reply and a refusal are the model's fault.

## 10. Limits

- Claude Opus wrote the wording advice (D-133) and Claude lanes wrote the candidate wordings. So Sonnet is not independent on which wording is better.
- Sonnet stands beside MV-132's panel and does not count into it.
- A model that agrees with other models is not thereby right, and they may share errors.
- Nothing is said about private text.
- Repeating measures steadiness, not correctness. Both models answer at temperature 1.
- No expert judgment is replaced.
- Trial and repeat check use other documents than the uses.
- The guard compares words. An instruction that retells private text in other words would pass it.
- A sentence that always gives a server error stops the use there. The rest is then scored with `--close`.
- Some refusals are not billed, but the ledger counts their reported tokens. So it may show slightly too much, never too little.

## 11. What binds Step 2

1. Merge the audited head only, and run every command from one worktree whose base passes verify-freeze.
2. Nobody opens a file under run/ before MV-127's wording is final, and no one who writes or audits a wording ever does.
3. If score-admission ends with "trial failed, technical", nothing is closed and nothing is asked anew: the planner decides. One repair at most, by a module of its own, or that model is given up with --close.
4. After the admission, report the replies longer than 128 tokens, the tokens a byte and the tokens read from the cache. If nothing was read from the cache, the two uses cost up to a quarter more than the estimate: tell the planner before use-one.
5. No score command runs beside a reading command. End a run with SIGTERM; the same command resumes.
6. Give a ruling of the planner on round 1 of MV-127 to use-two here as it was given to MV-132.
7. Sonnet reads P, M and C. If MV-127 ends with C2, Sonnet has no figure for it; that would need a ruling and money.
8. MV-132 has two modules (D-149). Its result is the one in its folder second/ once that module is frozen. score-uses waits for it. --without-mv132 only if the planner says so: the result is written once.
9. Every later row that uses this key spends through KeyLedger and this one file.
