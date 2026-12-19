# MV-132 Step 1: outside judges beside the definition round, frozen before any request

- **Status:** frozen, waiting for its D-034 audit. No model was asked, cloud or local. No GPU. `0.00` USD.
- **What it is:** everything Step 2 needs to ask DeepSeek, MiniMax-M3 and `kimi-k2.6` about public sentences of MV-127's round 1. LLM-built and provisional; no expert or operator judged a label.
- **It decides nothing about the wording.** MV-127's rule stays the only one (D-138 item 2).
- **Row, rulings:** MV-132; D-138, D-139 (which holds where they differ), D-117, D-141, D-142 (card claims), D-143 (repeat shares). **Code:** `experiments/d138_outside_judges.py` (caller: its own command line; not wired into the product by design). **Tests:** `tests/test_d138_outside_judges.py`. **Record:** `experiments/preregistration/d138_outside_judges.json`, sha256 `38771109096523c683af064d83b55196dece6b796271b9ea6d2f9637ab7e9b8d`. **Private output:** `output/moves/mv132-r313/`, now only `plan.json` (places, no text), sha256 `958a2f946ee7176326a6f5bc808d9b9cce44c4697c346bb98206b396f2f7e685`.

## 1. For the planner, before the audit

1. **200 sentences do not fit for use one with two or three judges.** This is at the prices of the day with no cache discount, as D-139 asks. Admission is estimated at `6.11` USD for all three judges, which leaves `3.89`. A fifth of that is kept for use two.

   | Admitted | Sentences that fit for use one | 200 sentences cost | Use two costs | Whole row with 200 |
   | --- | --- | --- | --- | --- |
   | all three | 45 | 13.75 | 2.86 | 22.72 |
   | DeepSeek, MiniMax | 117 | 5.32 | 1.11 | 12.54 |
   | DeepSeek, Kimi | 56 | 11.09 | 2.31 | 19.51 |
   | MiniMax, Kimi | 56 | 11.09 | 2.31 | 19.51 |
   | DeepSeek or MiniMax alone | 200 | 2.66 | 0.55 | 9.32 |
   | Kimi alone | 73 | 8.43 | 1.75 | 16.29 |

   **What the freeze does if nothing is changed:** it spends no more than `10.00`. Use one reads a seeded order, one sentence of every document in turn, until 200 sentences or until its part of the money is gone. The ledger settles at the reported tokens, with cached tokens at the cache price, so a discount that really comes buys more sentences. The size of that discount is not known. If a provider cached every repeated prompt and the shared instruction, about 94 % of the input would be cached and the row with 200 sentences and three judges would cost about 4.5 USD by calculation. In a dry run with fake judges where only the shared instruction counted as cached (5,500 tokens a prompt), the whole row with 200 sentences came to `7.58`; with nothing cached it stopped at 45 sentences and 10 pairs, at `9.99`.
   **The choice:** (a) keep this rule, which I recommend; (b) raise the row's cap; (c) leave Kimi out, which alone takes `3.74` of the `6.11` for admission. (b) and (c) need an amendment of this freeze.
2. **`kimi-k2.6` is about to be retired.** The provider's pages plan it for the end of December 2026, without an exact day, and the model is closed to accounts registered from November 2026. Step 2b waits for MV-127's rule and may come too late. A judge that is lost after admission is left out everywhere, and the end counts the judges that are left.
3. **DeepSeek is `deepseek-flash`, not OOD-05's `deepseek-v4-pro`.** Both are offered. Flash costs `0.30` and `1.20` USD for a million tokens in and out at the peak price, against `1.32` and `3.96`. With the other model, admission alone would cost `5.18` instead of `1.18`, so the row would not fit. The repeat figures in D-138 (`0.8067`, `0.7354`) belong to `deepseek-v4-pro`, so they say little about this one.

## 2. The judges

Read in the providers' own documentation on 2026-12-19. Prices are USD for a million tokens.

| | DeepSeek | MiniMax | Kimi |
| --- | --- | --- | --- |
| Model id | `deepseek-flash` | `MiniMax-M3` | `kimi-k2.6` |
| Host | `api.deepseek.com` | `api.minimax.io` | `api.moonshot.ai` |
| Thinking | off by `thinking: disabled` | same field | same field |
| Temperature | `0` sent | fixed at `1`, so not sent | fixed at `0.6`, sent |
| Reply budget | `max_tokens` 128 | `max_completion_tokens` 128 | `max_completion_tokens` 128 |
| Input / cached / output | 0.30 / 0.006 / 1.20 (peak) | 0.30 / 0.06 / 1.20 | 0.95 / 0.16 / 4.00 |
| `system_fingerprint` | documented | not documented | shown for another model only |

The prices that the row took from iknosreview agree with this. The pages are listed in the record.

**Open, and tested by the trial of Step 2a, not guessed:** whether MiniMax's replies really hold no thinking with the field set; which model name each reply gives; whether MiniMax and Kimi give a fingerprint; whether this account may still use `kimi-k2.6`, and its tier (the lowest allows 3 requests a minute); how many tokens a byte each provider counts. A reply that holds thinking, is cut or is empty is not a parsed reply, so a setting that does not work fails the trial. Names and fingerprints are reported and decide nothing.

## 3. What a judge is asked

- One target sentence for each call, in the whole section, by the same prompt builder as the local readers. One message, no memory.
- Three reads. Two equal ones are the label; three different ones are "unclear"; otherwise there is no answer. The split is stored.
- A read that does not parse is asked at most three times. A trial call has one attempt.
- Use two changes two sentences of the prompt: "two functions" (both named) and "unclear" are allowed. Nothing else differs; a test compares them.
- **Blind:** no prompt names a reader, a judge or a wording, or says that there are several. The code refuses an instruction that does, and the tests check the finished prompts.

## 4. Private text

Round 1 holds 218 public rows (2,400 sentences, 40 documents) and 24 private rows (229 sentences, 3 documents). Two separate checks stand before a request:

1. **Before a prompt is built.** A row counts as public only if its source is on the list, its document is in the manifest of `output/public-mv127` under that source and with an allowed licence, and its heading, paragraphs and sentences equal that folder's section. The prompt is then built from the folder's copy, not from the row. Private rows are left out and counted; any other row that fails stops the whole run.
2. **On the finished prompt, just before sending.** It must be a frozen instruction, then one whole public section, then one sentence of that section. Anything else is refused before money is reserved. An instruction that holds six words in a row of a private row is refused too; this also covers an amended wording (C2).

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

- **Use one:** the present wording against the chosen one, on the same sentences. Mean kappa of the judges with each other and with the local readers, each pair alone, and the difference with intervals from whole documents. Sentences without a role from every rater in the comparison are left out and counted.
- **Use two:** up to 40 sentences on which Qwen and Gemma differ, each with one on which they agree, from the same document where possible. The share of "two functions" is compared between the two groups. The wording is the one the local readers used for those answers.
- **If the present wording is chosen,** use one falls away.
- **If an amended wording (C2) is chosen,** the local readers never read it on round 1. Then the judges are compared with each other under it, the figure against the local readers is empty, and use two takes the answers under its base wording.
- **If the planner rules on a round of MV-127** (D-141 item 3, D-143 item 2), no stored file says so. `uses --ruling` then takes M after a round 1 that is not measured, and the best of round 1 after a round 2 that is not measured or not approved. It is given with the first `uses` command. A ruling that comes later, or does not fit the files, is refused. Figures against the local readers are still given and carry that status.
- **No figure** is given below 40 sentences (one for each document) or 10 pairs.

## 7. How it can end

| What happens | End |
| --- | --- |
| No judge holds all three checks | no usable panel |
| One does | one judge, reported alone; the word "panel" does not appear in its result |
| Two or three do | a panel of two or three |
| A figure cannot be computed, for any reason | that judge fails |
| The money ends in admission | the judge it hits fails, the others go on |
| The money ends in use one or two | what every judge has finished counts: an even, smaller sample |
| A provider stops answering | the same command resumes; given up with `--close` or `--lost`, the judge no longer counts |
| A run is open | the score refuses it and names what is open |

## 8. Money

- One ledger for all judges. The worst case of a request is reserved and written before it is sent, and replaced by the reported tokens afterwards. A lost reply keeps its reservation.
- Caps: `10.00` for the row; `1.5` times the estimate for each judge in each phase; `48.00` for the project.
- **Spent before this row: `6.26361` USD.** That is `3.41` before OOD-05 plus `2.85361` in OOD-05's ledger. The freeze adds it up again, and it agrees with the `6.26` on record. The ledger does not see what another row spends at the same time.
- **Estimate:** `0.25` tokens a byte. MV-78 measured `0.211` (Qwen) and `0.222` (Gemma) on 691 such prompts, and DeepSeek documents about `0.3` for an English character. A prompt has about 26,000 to 30,000 bytes on average, depending on the wording.

## 9. Beside: the local readers with moved limits

Qwen and Gemma read 39 chunks of round 1 again in the present wording, with every limit moved by five sentences: 60 requests each, free. These are the chunks MV-127 itself reads twice, so moved limits and the same limits again are compared on the same sentences. It changes nothing in MV-127.
- **Share of answers:** as D-143 rules for MV-127, no share is given unless 95 % of the sentences have an answer in all three readings. The number asked stands beside it. The judges' own repeat check needs no such rule, because there a missing answer counts as unequal.
- **Cards (D-142):** the local commands claim Gemma on c2 and Qwen on c0, as MV-127's reads do. The packet's form, a plain model name, is false under the queue's present setting: the lease then returns the plain name and MV-127's check refuses it. A test holds each claimed name against that check. No lease on a model was taken in this step.

## 10. Commands of Step 2

The order, each condition and how to check it stand in the record under `step2_commands`. The lease times are guesses, because no provider's speed has been measured.

```sh
# 2a: when the D-034 audit of this freeze is posted and the pull request is merged
/work/gpuqueue/bin/gq run -c cpu:1 -e 90m -n "embed-write MV-132 admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges admission --allow-cloud
# 2a: when admission has ended for every judge; if a provider will not answer again, add --close
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-132 score-admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges score-admission
# 2b: when MV-127's rule has chosen a wording, the planner has stated D-143's count of repeated answers for each scored round, and the admission is closed with at least one judge
/work/gpuqueue/bin/gq run -c cpu:1 -e 150m -n "embed-write MV-132 uses" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges uses --allow-cloud
# 2b: when both uses have ended; a judge its provider stopped for good is named first with uses --lost <judge>, or the rest is given up with --close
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

The decisions leave these open: 60 repeat sentences; 40 pairs; a fifth of the money kept for use two; the two floors in section 6; one attempt for a trial call; that a judge is asked nothing more after a failed check; the agreed sentence taken from the same document.

## 12. Limits

- A majority of models is not the truth, and they may share errors.
- DeepSeek labelled the public top-up (OOD-05), so it is not independent of a model trained on that.
- Nothing is said about private text.
- Repeating measures steadiness, not correctness.
- No expert judgment is replaced.
- Trial and repeat check use OOD-01's sentences and the uses MV-127's, so steadiness is measured on other documents than it is used on.
- The instruction tells a reader to take the first role that fits. That may hold "two functions" down in both groups, so only the difference between the groups says something.
