# MV-132 Step 1: outside judges beside the definition round, frozen before any request

- **Status:** frozen again for D-146, waiting for one audit that covers the changes of D-145 and D-146. No model was asked, cloud or local. No GPU. `0.00` USD.
- **What it is:** everything Step 2 needs to ask DeepSeek, MiniMax-M3 and Kimi about public sentences of MV-127's round 1. LLM-built and provisional; no expert or operator judged a label.
- **It decides nothing about the wording.** MV-127's rule stays the only one (D-138 item 2).
- **Row, rulings:** MV-132; D-138, D-139, D-117, D-141, D-142 (card claims), D-143 (repeat shares), D-145 (an agreement needs answers), D-146 (three judges, all 200 sentences, use one at once; it holds where they differ). **Code:** `experiments/d138_outside_judges.py` (caller: its own command line; not wired into the product by design). **Tests:** `tests/test_d138_outside_judges.py`. **Record:** `experiments/preregistration/d138_outside_judges.json`, sha256 `a868714b30e9a44973be7c545a868e55ecb138a1c3d46e37ab6737df9232e726`. **Private output:** `output/moves/mv132-r313/`, now only `plan.json` (places, no text), sha256 `958a2f946ee7176326a6f5bc808d9b9cce44c4697c346bb98206b396f2f7e685`.

## 1. Three judges, and what that costs

1. **The judges are `deepseek-v4-pro`, MiniMax-M3 and `kimi-k2.6` (D-146).** Cost no longer decides the design. Every admitted judge reads all 200 sentences of use one and all 40 pairs of use two.
2. **`deepseek-v4-pro` was chosen before any answer was read.** Its documentation allows thinking off with a set temperature, so the fallback to `deepseek-flash` is not needed. It is the model that labelled the public top-up (OOD-05). The repeat figures in D-138 (`0.8067`, `0.7354`) belong to it, under another way of asking.
3. **Estimate, in USD,** at `0.25` tokens a byte, at the prices of the day (DeepSeek's peak price), with no cache discount:

   | Phase | Requests a judge | DeepSeek | MiniMax | Kimi | Together |
   | --- | --- | --- | --- | --- | --- |
   | Admission | 628 | 5.18 | 1.18 | 3.74 | 10.11 |
   | Use one: P, M and C | 1800 | 16.94 | 3.86 | 12.23 | 33.03 |
   | Use two | 240 | 2.43 | 0.55 | 1.75 | 4.74 |
   | **Row** | 2668 | 24.55 | 5.60 | 17.73 | **47.88** |
   | Only if C2 is chosen: C2 in use one | 600 | 6.04 | 1.38 | 4.36 | 11.77 |

   D-146 expected about 49. At `0.35` tokens a byte the row would cost about 67. DeepSeek's off-peak price is half, and all providers give cached input cheaper; neither is counted on.
4. **The Kimi account must be looked at before Step 2a.** Its provider limits an account by the total ever recharged:

   | Recharged in total | Requests a minute | Tokens a day | Kimi's part (about 18.4 million tokens) |
   | --- | --- | --- | --- |
   | from 1 USD | 3 | 1,500,000 | about 12 days |
   | from 10 USD | 100 | no limit | hours |

   The model is to be retired by the end of December 2026. So on the lowest tier Kimi cannot finish in time. Its part costs about 18 USD, so an account that can pay for it is above that tier anyway.

## 2. The judges

Read in the providers' own documentation on 2026-12-19. Prices are USD for a million tokens.

| | DeepSeek | MiniMax | Kimi |
| --- | --- | --- | --- |
| Model id | `deepseek-v4-pro` | `MiniMax-M3` | `kimi-k2.6` |
| Host | `api.deepseek.com` | `api.minimax.io` | `api.moonshot.ai` |
| Thinking | off by `thinking: disabled` | same field | same field |
| Temperature | `0` sent | fixed at `1`, so not sent | fixed at `0.6`, sent |
| Reply budget | `max_tokens` 128 | `max_completion_tokens` 128 | `max_completion_tokens` 128 |
| Input / cached / output | 1.32 / 0.044 / 3.96 (peak) | 0.30 / 0.06 / 1.20 | 0.95 / 0.16 / 4.00 |
| Limits | 500 requests at the same time | 200 requests a minute | by tier, see above |
| `system_fingerprint` | documented | not documented | not documented for this model |
| Retirement | none found | none found; a legacy model | by the end of December 2026 |

The pages are listed in the record.

**Open, and tested by the trial of Step 2a, not guessed:** whether MiniMax's replies really hold no thinking with the field set; whether the Kimi account may still use the model, and its tier; which model name each reply gives; whether MiniMax and Kimi give a fingerprint; how many tokens a byte each provider counts. A reply that holds thinking, is cut or is empty is not a parsed reply, so a setting that does not work fails the trial. Names and fingerprints are reported and decide nothing.

## 3. What a judge is asked

- One target sentence for each call, in the whole section, by the same prompt builder as the local readers. One message, no memory.
- Three reads. Two equal ones are the label; three different ones are "unclear"; otherwise there is no answer. The split is stored.
- A read that does not parse is asked at most three times. A trial call has one attempt.
- Use two changes two sentences of the prompt: "two functions" (both named) and "unclear" are allowed. Nothing else differs; a test compares them.
- **Blind:** no prompt names a reader, a judge or a wording, or says that there are several. The code refuses an instruction that does, and the tests check the finished prompts.

## 4. Private text

Round 1 holds 218 public rows (2,400 sentences, 40 documents) and 24 private rows (229 sentences, 3 documents). Two separate checks stand before a request:

1. **Before a prompt is built.** A row counts as public only if its source is on the list, its document is in the manifest of `output/public-mv127` under that source and with an allowed licence, and its heading, paragraphs and sentences equal that folder's section. The prompt is then built from the folder's copy, not from the row. Private rows are left out and counted; any other row that fails stops the whole run.
2. **On the finished prompt, just before sending.** It must be a frozen instruction, then one whole public section, then one sentence of that section. Anything else is refused before money is reserved. An instruction is refused too if it shares six words in a row with any section of the 3 private documents that the private rows of round 1 (24) and round 2 (26) come from (D-146); this also covers an amended wording (C2).
   - **What is compared:** all 1,953 sections with their headings, and the stored sentences of the documents.
   - **How the files are pinned:** they are opened by the functions MV-127's own freeze used. MV-127's record pins the code of those functions, and they refuse any file whose hash differs from `moves_zones_2.json`, whose own hash stands in this record. MV-127's record does not name the documents directly. So the code also checks that all 50 private rows are found in them, and stops if not.
   - If a file is missing or changed, the run stops before anything is sent. One of the folders lies in an old worktree (`r261-a1-out`); if that is deleted, every command refuses.
   - **Public text is not compared this way.** It is proven by its folder. Measured by counts, 3 of the 136 public sections of use one share one sequence of exactly six words each with the private documents, and no longer one: stock phrases. The instructions share none.

The local re-reading may use private rows. While it runs, the process refuses to make or use a cloud client.

## 5. Admission (Step 2a), all in wording C

| Check | Sentences | Bar |
| --- | --- | --- |
| Trial | 16 of OOD-01 | 15 of 16 calls end in a parsed reply |
| Rule check | MV-127's 84 synthetic ones, voted | 72 right (85 %); the nine 1(c) cases are reported beside |
| Repeat check | 60 others of OOD-01, two sets of three reads | 53 equal votes (0.88); "unclear" never counts as equal |

- 628 requests a judge. A judge that fails a check is asked nothing more.
- **What 60 sentences can tell apart from 0.88:** a judge whose true share is `0.80` passes in 7 % of cases, one with `0.84` in 24 %, one with `0.92` in 90 %, one with `0.95` in 99 %. So a clearly unsteady judge is kept out, and one between `0.84` and `0.92` is close to a toss. This takes sentences as independent.
- The single-read figure is reported beside.

## 6. The uses (Step 2b)

**Use one** (`use-one`) needs only a closed admission.
- It reads the first 200 sentences of the frozen order under all three wordings, P, M and C, three reads each.
- For each wording it gives the mean kappa of the judges with each other and with the local readers, and each pair alone. M and C are each compared with P on the same sentences, with intervals from whole documents. The wording MV-127 chose is marked (`mv127_chose`).
- **When it gives a figure (D-145).** Every rater in the figure must have a role for at least `95 %` of the sentences that every judge has read, under each wording that this figure compares, and at least `40` sentences must have a role from all of them. "Unclear" is no role. Otherwise it is "not measured": the counts, and no figure.
- **If an amended wording (C2) is chosen,** the same command, run again, reads C2 on the same sentences. The local readers never read C2 on round 1, so the figures against them are "not measured".

**Use two** (`use-two`) starts when MV-127's round 1 has its final score, also after a repair or with the planner's ruling of D-143.
- It takes up to 40 sentences on which Qwen and Gemma differ, each with one on which they agree, from the same document where possible. The share of "two functions" is compared between the two groups.
- The wording is the one round 1 froze or, if round 2 is asked for, the best of round 1. The first run fixes wording and pairs; a later ruling on round 1 is refused.

**Nobody reads the answers before MV-127's wording is final, round 2 included (D-146).**
- The reading commands show only requests, errors, tokens and USD. Beside the judges' journals, which must hold each answer, they store no count of labels and no figure.
- `score-uses` refuses before it opens a journal. The ruling "round 2 not approved" is refused once a reading of round 2 exists.
- The journals are plain files. That nobody opens them is a rule for people, not something the code can enforce.

**Each judge runs on its own.** A slow, limited or stopped judge does not hold up the others. Http 429 is waited out, however long; it costs nothing and is not a failed trial call. One 429 is a stop: Kimi's "no balance left", because waiting does not help there. One command holds the lock, so `use-two` waits until `use-one` has ended or is stopped. Both resume.

**If the planner rules on a round of MV-127** (D-141 item 3, D-143 item 2), no stored file says so; `--ruling` then says it. Figures against the local readers are still given and carry that status. **No figure** is given below 40 sentences or 10 pairs read by every judge.

## 7. How it can end

| What happens | End |
| --- | --- |
| No judge holds all three checks | no usable panel |
| One does | one judge, reported alone; the word "panel" does not appear in its result |
| Two or three do | a panel of two, a panel of three |
| A figure of admission cannot be computed, or misses its bar | that judge fails |
| A judge's run was stopped or given up | it is "lost", with the reason, not "failed"; the others go on |
| The money stop is hit | the run says "runaway stop"; it is then a stopped run like any other |
| A provider stops answering | the same command resumes; given up with `--close` or `--lost`, the judge no longer counts |
| `--close` while one judge is behind and another has finished | the one behind is lost, so it does not cut the others' sentences |
| `--close` while nobody has finished | what every judge has read counts: an even, smaller sample |
| Every judge is lost in Step 2b | `score-uses` still writes the result: no usable panel, with the money spent |
| A kill cut the last line of a journal or of the list of stops | the line is dropped, the command says so and goes on |
| A use is open | the score refuses it and names the judge |

## 8. Money

- One ledger for all judges. The worst case of a request is reserved and written before it is sent, and replaced by the reported tokens afterwards. A lost reply keeps its reservation.
- **A stop against a loop or a retry storm, not a design limit:** 3 times the estimate for each judge and phase, and 150 USD for the row. There is no project ceiling in this row (D-146), and no part of the money is kept for a use.
- **Spent before this row: `6.26361` USD.** That is `3.41` before OOD-05 plus `2.85361` in OOD-05's ledger. The freeze adds it up again. This row's money is counted apart.
- **Estimate:** `0.25` tokens a byte. MV-78 measured `0.211` (Qwen) and `0.222` (Gemma) on 691 such prompts, and DeepSeek documents about `0.3` for an English character.
- **Above `0.60` tokens a byte** a bill is larger than its reservation, and the judge stops at once. That would say nothing about the judge.

## 9. Beside: the local readers with moved limits

Qwen and Gemma read 39 chunks of round 1 again in the present wording, with every limit moved by five sentences: 60 requests each, free. These are the chunks MV-127 itself reads twice, so moved limits and the same limits again are compared on the same sentences. It changes nothing in MV-127.
- **Share of answers:** as D-143 rules for MV-127, no share is given unless 95 % of the sentences have an answer in all three readings. The number asked stands beside it. The judges' own repeat check needs no such rule, because there a missing answer counts as unequal.
- **Cards (D-142):** the local commands claim Gemma on c2 and Qwen on c0, as MV-127's reads do. The packet's form, a plain model name, is false under the queue's present setting: the lease then returns the plain name and MV-127's check refuses it. A test holds each claimed name against that check. No lease on a model was taken in this step.
- **One card for a whole reading (D-145):** a resumed reading refuses the other card. If a reading failed before its first line, `used-model` gives the claimed name, so the unload command still works.

## 10. Commands of Step 2

The order, each condition and how to check it stand in the record under `step2_commands`. No provider's speed has been measured. The lease times of the cloud commands are what Kimi's lowest tier, 3 requests a minute, would need if there were no daily limit: 3.5 hours for admission, 10 for use one, 1.5 for use two. They hold one CPU core, which mostly waits. Once the first requests show the speed, revise the lease (`gq revise <id> --remaining ...`).

```sh
# 2a: when the D-034 audit of this freeze is posted and the pull request is merged
/work/gpuqueue/bin/gq run -c cpu:1 -e 240m -n "embed-write MV-132 admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges admission --allow-cloud
# 2a: when admission has ended for every judge; if a provider will not answer again, add --close
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-132 score-admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges score-admission
# 2b: when the admission is closed with at least one judge; MV-127 need not have ended
/work/gpuqueue/bin/gq run -c cpu:1 -e 660m -n "embed-write MV-132 use-one" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges use-one --allow-cloud
# 2b: when MV-127's round 1 has its final score (after a repair, if it needs one), and the planner has stated D-143's count of repeated answers for it; if the round is ruled not measured, add --ruling round-1-not-measured to the first command
/work/gpuqueue/bin/gq run -c cpu:1 -e 120m -n "embed-write MV-132 use-two" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges use-two --allow-cloud
# 2b: only if MV-127 has ended with C2: the same command reads C2 on the same sentences
/work/gpuqueue/bin/gq run -c cpu:1 -e 240m -n "embed-write MV-132 use-one" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges use-one --allow-cloud
# 2b: when MV-127's wording is final, round 2 included, and both uses have ended. A judge that stopped for good is named first with --lost <judge> on use-one or use-two, or what is open is given up with --close. Where the planner rules on a round (D-141 item 3, D-143 item 2), add --ruling with one of round-1-not-measured, round-2-not-measured, round-2-not-approved
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-132 score-uses" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges score-uses
# beside: when MV-127's round 1 requests have ended, a repair included
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 10m -n "embed-write MV-132 local gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges local --reader gemma --model "$GQ_MODEL"'
# beside: when the local reading of gemma has ended, also after a failure (D-089)
M=$(/work/embed-write/.venv/bin/python -m experiments.d138_outside_judges used-model --reader gemma); /work/gpuqueue/bin/gq run -c llm=$M -e 1m -n "embed-write MV-132 unload gemma" -- bash -c 'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?gemma-26b( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$M"
# beside: when MV-127's round 1 requests have ended, a repair included
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 10m -n "embed-write MV-132 local qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges local --reader qwen --model "$GQ_MODEL"'
# beside: when the local reading of qwen has ended, also after a failure (D-089)
M=$(/work/embed-write/.venv/bin/python -m experiments.d138_outside_judges used-model --reader qwen); /work/gpuqueue/bin/gq run -c llm=$M -e 1m -n "embed-write MV-132 unload qwen" -- bash -c 'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?qwen3[.]8-27b-hq( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$M"
# beside: when both local readings have ended
/work/gpuqueue/bin/gq run -c cpu:1 -e 2m -n "embed-write MV-132 score-local" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges score-local
```

## 11. Choices of this lane

The decisions leave these open: 60 repeat sentences; 40 pairs; the two floors in section 6; one attempt for a trial call; that a judge is asked nothing more after a failed check; the agreed sentence taken from the same document. New with D-146:
- A stopped judge is reported as lost, not failed, in admission too.
- With `--close`, a judge that is only behind is lost if another has finished.
- If C2 is given up with `--close`, P, M and C are scored without it.
- The wait after http 429 is 10 to 60 seconds, or what the provider asks for, at most 15 minutes at a time.

## 12. Limits

- A majority of models is not the truth, and they may share errors.
- DeepSeek labelled the public top-up (OOD-05) with this same model, so it is not independent of a model trained on that. D-146 notes that this does not touch the comparison of wordings.
- Nothing is said about private text.
- Repeating measures steadiness, not correctness.
- No expert judgment is replaced.
- Trial and repeat check use OOD-01's sentences and the uses MV-127's, so steadiness is measured on other documents than it is used on.
- The instruction tells a reader to take the first role that fits. That may hold "two functions" down in both groups, so only the difference between the groups says something.
- The guard compares words. An instruction that retells private text in other words would pass it.

**Left as they are, with D-145's rules for Step 2a:**

- **Lasting http 5xx uses up a judge's money.** Every reply that fails so keeps its full reservation, up to about `0.02` USD. Rule: admission is not run again and again against a provider that answers so.
- **Two failed trial calls fail a judge for good,** also in an outage. Waiting on http 429 is no failed call. Rule: a trial that failed by http errors is reported as an outage, and the planner decides.
- **Scoring reads the ledger without the lock** and could cut a line that is being written. Rule: no score command runs beside `admission`, `use-one` or `use-two`.

## 13. What binds the next steps

**Step 2a**

1. Merge the audited head only, and run from a base where verify-freeze is ok.
2. Look at the Kimi account first. On its lowest tier (1,500,000 tokens a day) Kimi's part, about 18,400,000 tokens, takes about 12 days, and the model is to be retired by the end of December 2026. From 10 USD recharged in total there is no daily limit; its part costs about 18 USD.
3. Report the measured tokens a byte. Above 0.60, the rate a request is reserved at, a judge reaches the runaway stop at once and without any fault of its own: report that, do not call it an unfit judge.
4. The three rules under limits_left_by_d145.
5. Other paid rows count their own money; this ledger does not see them.

**Step 2b**

1. Nobody opens a journal of use one or use two before MV-127's wording is final, round 2 included, and no one who writes or audits a wording ever does: the journals hold each label.
2. The planner states D-143's count for round 1 of MV-127 before the first use-two; a later ruling on round 1 is refused.
3. If C2 is chosen, run use-one again: it compares C2 with every section of the three private documents before it sends anything, and then reads C2.
4. If a judge is gone for good, name it with --lost first; that is taken only if its last run ended in a stop.

**Local re-read**

1. Only after MV-127's round 1 has ended, a repair included, and after lane A591's jobs.
2. Use the named cards as frozen, resume on the same card, and check that the lease gives the claimed name.
3. Report the number of sentences beside every share; below 95 % there is no share.
