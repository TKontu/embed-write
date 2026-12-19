# MV-128 Step 1: one candidate mark, `states_own_conclusion`, frozen before any reading

- **Status:** frozen again after Planner Amendment 1 (section 8), waiting for the audit of the difference. No reader model was asked, no GPU was used, nothing was trained, `$0.00`.
- **The question:** do two readers agree on which sentences state what the author argues for, beyond what was measured or cited? Step 2 ends in one of two ways: the mark is shown to the operator as a candidate, or the scheme is frozen without it.
- **Who judged what:** the wording, the check sentences and the code are LLM-built and provisional. No expert and no operator judged a sentence.
- **Row, rulings:** MV-128; D-135 (it decides), D-142, D-143, D-132, D-134, D-034. **Code:** `experiments/d135_own_conclusion.py` (caller: its own command line; not wired into the product by design, D-135 item 6). **Tests:** `tests/test_d135_own_conclusion.py`. **Record:** `experiments/preregistration/d135_own_conclusion.json`, sha256 `dae06608d1fdef936c763ec7a4f8733993b9cd3cd9808912173996c9618061e6`.
- **Blindness:** wording, check, bar and seeds are in commit `9a9df394`. MV-127's folder `run/` did not exist at 12:54 and 13:02 UTC on 2026-12-19, before and after that commit, and this lane opens nothing in it. The amendment was made while MV-127's first reader was at work; nothing of theirs was opened for it. The sampled sentences were handled by code only, as counts and hashes.

## 1. The wording

D-135 item 2 in the form of the present marks: definition, question, "no" text, three examples, and one near-miss for each of the four no cases. All examples are invented. The present marks also have boundary rules against other marks; D-135 decides none, so the candidate has none. The whole prompt, on an invented section of two sentences:

```text
You read sentences from documents. For each numbered sentence, answer one question.

Question: Does the sentence assert a conclusion of this author that a reader could accept the data and still dispute?
yes: States something the author inferred, interpreted or argues for, beyond what was directly measured, recorded or cited. A hedged conclusion ("may", "suggests", "probably") is yes.
no: Do NOT mark yes for a bare recommendation ("we recommend", "should"), a conclusion that belongs to a cited source ("Smith (2020) concludes"), a measured or computed value ("the mean was 4.1 mm"), or a description of method ("we dried the samples").
unsure: you cannot tell.

Examples of yes:
- The gaps in the ledger point to a second bookkeeper rather than to lost pages.
- What looks like a decline in trade was really a move of trade to the smaller ports.
- The flood marks may record two separate storms and not one long one.
Near-miss examples of no:
- The harbour board should dredge the channel before the autumn storms. [Bare recommendation -> no.]
- Okafor (2015) concludes that the channel silted up within one generation. [The conclusion belongs to a cited source -> no.]
- The channel was 4.2 m deep on average, 1.9 m less than in the first survey. [Measured and computed values -> no.]
- We dated the quay timbers by counting their growth rings. [Description of method -> no.]

Reply with one line per sentence, in the form "<number>: yes", "<number>: no" or "<number>: unsure", and nothing else.

1. Context before: (none)
   SENTENCE: The valve opened.
   Context after: It closed later.
2. Context before: The valve opened.
   SENTENCE: It closed later.
   Context after: (none)
```

**Beside it,** `evaluative` and `causal_or_explanatory` are read in their present wording, byte for byte. A test compares them with v3 and with the prompt hashes MV-127 froze.

## 2. The sentences

Round 1 of MV-127, in place and by hash; nothing was drawn or fetched, and nothing is copied. `round-1.jsonl` has sha256 `fd8ec030797e5066cb75b1811cd9b27211bc5ec1970a1e7f4d17b4eb57fdff84`; any other bytes are refused.

| Part | Documents | Sections | Sentences |
| --- | ---: | ---: | ---: |
| arXiv | 30 | 165 | 1,800 |
| Gutenberg | 10 | 53 | 600 |
| private | 3 | 24 | 229 |

- **Chunks:** MV-127's own, at most ten sentences, taken from its job list. The tenth of the chunks that MV-127 reads twice is read twice here too.
- **Order of the three marks:** drawn by seed `128001`, balanced over all six orders, the same for both readers.
- **`test_half`:** compared by document id only; 29 locked documents checked, 0 in the sample.

## 3. The rule check

24 invented sentences, half yes and half no. None stands in one of the three prompts; a test compares six-word sequences. Both readers read them first, one sentence a request, for the candidate only. A missing answer is wrong, so three errors pass and four fail.

| Right answer | Kind | Sentence |
| --- | --- | --- |
| yes | plain conclusion | The two scribes must have worked from the same lost copy. |
| yes | plain conclusion | The drop in night calls shows that the owls had already left the valley. |
| yes | plain conclusion | Taken together, the pollen and the charcoal tell of farming long before the first village. |
| yes | plain conclusion | The silence of the guild on wages was a deliberate choice, not an oversight. |
| yes | plain conclusion | This pattern of repairs means that the bridge was never meant to last. |
| yes | plain conclusion | The real dividing line in the town ran between tenants and owners, not between trades. |
| yes | hedged conclusion | The shift in glaze colour probably reflects a new source of clay. |
| yes | hedged conclusion | It seems that the second kiln was built for bricks and not for pots. |
| yes | hedged conclusion | The late nests might be second attempts by pairs that had lost their first brood. |
| yes | hedged conclusion | These answers suggest that drivers trust the signs more than their own eyes. |
| yes | hedged conclusion | Perhaps the letters in the third box were never sent at all. |
| yes | hedged conclusion | The uneven wear could mean that the stairs were climbed far more often than descended. |
| no | bare recommendation | Growers should rinse the trays before each new sowing. |
| no | bare recommendation | We recommend that the archive keep two copies of every map. |
| no | bare recommendation | Later surveys ought to count the nests in both spring and autumn. |
| no | conclusion of a cited source | Lindqvist (2009) argues that the monastery was abandoned because of debt. |
| no | conclusion of a cited source | According to Moreau and Adeyemi (2017), the dialect spread along the river trade. |
| no | conclusion of a cited source | Earlier authors concluded that the bell was cast abroad [12]. |
| no | measured or computed value | The mean germination rate was 64 % in the shaded trays. |
| no | measured or computed value | Between the two counts, the number of nests fell from 212 to 148. |
| no | measured or computed value | The correlation between rainfall and yield was 0.42 over eleven seasons. |
| no | description of method | We counted the calls from a hide at the edge of the marsh. |
| no | description of method | Each shard was washed, weighed and sorted by the colour of its glaze. |
| no | description of method | The interviews were transcribed and coded by two members of the team. |

## 4. The bar

`decide` is one pure function. All of these must hold:

| Figure | Bar | Counted on |
| --- | --- | --- |
| Answered | at least 0.95 | all 2,629 sentences: both readers said yes or no to all three marks; "unsure" is no answer |
| Self-repeat, each reader and each mark | at least 0.90 | the sentences read twice with yes or no both times |
| Answered twice, each reader and each mark | at least 0.95 | all 249 sentences read twice: yes or no both times (D-143), so at least 237 |
| Kappa of the candidate, pooled | at least 0.60 | the answered sentences |
| Its lower end | at least 0.50 | the same; 2,000 draws of whole documents inside each source, seed `128002` |
| Agreed yes | at least 0.03 | the same |
| Rule check, each reader | at least 0.85 | the 24 sentences above |
| Share of the candidate's agreed yes that also carry the present mark's agreed yes, for each of the two | below 0.80 | the answered sentences where both readers gave the candidate yes |
| Kappa between the candidate and the present mark, for each of the two | below 0.60 | the answered sentences where the readers agree on the candidate and also agree on the present mark |

- **It fails closed.** A figure that is missing, undefined, no number or outside its possible range fails its condition. If a single bootstrap draw has no kappa, there is no lower end, and the condition fails.
- **An invalid reading** (one of the first three rows fails) ends as "scheme frozen without it, not measured". Its result holds only the answered and repeated shares.
- **The counts are stored and printed:** for each reader and mark, how many of the 249 sentences were answered twice, beside the share that repeated.
- **One attempt:** no repair reading, no second wording.

**Three readings of mine.** D-135 leaves them open; the audit of 2026-12-19 accepted all three:

1. **Self-repeat is judged for each mark apart,** as MV-127 does for its two candidates. Pooled over the three marks, a candidate that does not repeat could hide behind two that do.
2. **Validity covers all three marks.** If a reader is unsteady on `evaluative`, the copy test rests on it, so the candidate ends too.
3. **"Kappa between the two agreed marks"** uses only sentences where the readers agree on both marks.

**That kappa is given both ways, and the third reading decides.** The other way counts a disagreement as no; it stands beside as `kappa_where_a_disagreement_counts_as_no`. The choice can matter: in a case the audit built, the deciding kappa was 0.540 and the mark was shown, while the other was 0.635 and would have ended it. If the two fall on different sides of 0.60, the operator's page says so.

## 5. Reported beside, deciding nothing

- Every figure for private and public sentences apart. The private part is 3 documents, so its interval says little.
- How the agreed yes fall over the eight roles. A role counts where both readers gave the same one in MV-127's round 1, for each of its three wordings apart. For `report_finding_or_observation`, two shares: how much of the agreed yes lies inside it, and how much of it is agreed yes.
- If MV-127's round 1 has no valid score, no role figure is shown, because D-140 item 6 allows none.
- **Limit (audit, minor 2):** if that score is valid but MV-127's round 1 journals are missing, `score` refuses and stores nothing, although the roles decide nothing. The journals must stay in place until `score` has run.

## 6. Step 2

Nothing in the code changes. Each reader gets 1,407 short requests (24 + 1,383). At MV-78's mean seconds for a mark request that is about 9 minutes for Gemma and 37 for Qwen; the leases ask for 30 % more and ten minutes for loading.

**It starts only when both conditions hold:**

1. **This freeze is audited and merged.** `merged` compares the code and the record with `origin/main`. Whether the audit passed is not checked by code; the planner checks that when it assigns the lane.
2. **MV-127's round 1 can send no more requests.** `ready` says so from MV-127's score files: a valid score, a score after a repair, or an end without one. `read` refuses otherwise.

```bash
# merged
git fetch -q origin main && git diff --exit-code --stat origin/main -- experiments/d135_own_conclusion.py experiments/preregistration/d135_own_conclusion.json && echo merged
# ready
/work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion ready
# verify
/work/gpuqueue/bin/gq run -c cpu:1 -e 2m -n "embed-write MV-128 verify" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion verify-freeze
# read_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 21m -n "embed-write MV-128 read gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion read --reader gemma --model "$GQ_MODEL"'
# read_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 58m -n "embed-write MV-128 read qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion read --reader qwen --model "$GQ_MODEL"'
# score
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-128 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion score
# unload_gemma
M=$(/work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion used-model --reader gemma); /work/gpuqueue/bin/gq run -c llm=$M -e 1m -n "embed-write MV-128 unload gemma" -- bash -c 'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?gemma-26b( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$M"
# unload_qwen
M=$(/work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion used-model --reader qwen); /work/gpuqueue/bin/gq run -c llm=$M -e 1m -n "embed-write MV-128 unload qwen" -- bash -c 'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?qwen3[.]8-27b-hq( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$M"
```

- **Cards (D-142):** Gemma is claimed on `c2` and Qwen on `c0`. A plain claim puts the plain name in `$GQ_MODEL`, and MV-127's check refuses that name. A reader stays on its card, also after a stop: `read` refuses, before any request, if a journal of that reader names another model id.
- **If a command stops,** run the same one again. Answered requests are kept, a line cut by a kill is dropped and asked again, and `score` refuses an unfinished reading.
- **A request that does not parse** after three attempts is asked in halves, then sentence by sentence. What still fails is unanswered. This is MV-127's audited reader, run as a private copy with our two stages; its module is not changed.
- **No end by itself (limit; audit, minor 3):** if the gateway stays silent or names another model, `read` stops without a result. If the reading cannot be finished when the scheme is to be frozen, the scheme is frozen without the mark (D-135 item 5); the planner applies that, not the code.
- **The freeze pins MV-127's code too.** If that module changes before Step 2, `verify-freeze` refuses.

## 7. What this cannot show

1. Agreement is not correctness. Two models can share one wrong reading of "conclusion".
2. The readers see one sentence before and one after. A conclusion whose source is named further away can look like the author's own.
3. The wording and the check sentences come from the same model, so a blind spot can be in both.
4. The agreed yes are counted on 43 documents, only 3 of them private. A pass says little about private text alone.

## 8. Amendment 1 and what binds Step 2

The D-034 audit of head `01fc8579` (pull request #1668, 2026-12-19) asked for one fix, before any reading. Planner Amendment 1 orders it (D-142, D-143):

- **Changed:** the claims of the two `read` commands; `read` keeps a reader on its card; the new bar "answered twice"; the counts in the result; tests, also for three faults that no test had caught.
- **Not changed, by hash against the first freeze:** wording, check sentences, sample, jobs and their order, seeds, and every earlier bar. Both private files are the same bytes.

**The audit's points for Step 2:**

1. The difference is audited and merged before any request.
2. Qwen stays on `c0` and Gemma on `c2` for the whole reading. Check that each journal names one model id.
3. `merged`, `ready` and `verify` come first, and `ready` must exit 0. The planner confirms that the audit passed.
4. If `read` stops twice on the model name or a silent gateway, stop and report; do not edit the check. The planner then records "frozen without it, not measured" (D-135 item 5).
5. Report how many of the 249 sentences were answered twice, for each reader and mark.
6. MV-127's round 1 journals stay in place until `score` has run.
7. Give the kappa between marks both ways (section 4).
8. One reading and one score: no repair, no second wording, no deleted journal.
9. A "not measured" end is called that, with no agreement figure.
10. Report private and public figures apart, and say that the private part is 229 sentences in 3 documents.
11. Unload each model after its last stage with the command above; it uses the id that was really read.

## 9. Evidence

The first six rows are from the first freeze, the others from the amendment.

| Check | Result | Lease |
| --- | --- | --- |
| Premise: MV-127's `verify-freeze` at base `53d6f3d9` | ok | `a09742dc9d` |
| New tests at commit `5660dc62`, without the code | fail at the import, as intended | `938a0f8329` |
| Tests before the code commit `9a9df394` | 36 of 40 OK; the other four read this document or the record | `c57672bf59`, `11e1ce31f4` |
| Trial freeze into a temporary folder | same record as the real freeze | `e4cfe0d3e5` |
| Dry run of Step 2 at full size by its own commands, with fake readers and sockets blocked | all four cases ended as intended; largest prompt 13,754 bytes | `33898d7d78` |
| First freeze, repeated, `verify-freeze` | byte-identical; ok | `c93d4aa2a2` |
| Amended tests at commit `98b3ca8e`, with the old code | 11 of 48 fail, each on what the amendment changes | `33a8dbdbac` |
| 14 deliberate faults in a copy of the module | 13 caught; one more case was added to a test, and it catches the last one | `f7b766f222`, `50b437a5a7` |
| Tests before the code commit `d8ce4ef5` | 46 of 48 OK; the other two compare with the old record | `33764fad0a` |
| Dry run of Step 2 against a trial freeze | seven cases ended as intended | `1d3dd0bb2e` |
| Freeze, second freeze, `verify-freeze` | byte-identical; ok | `32ce2fee32` |
| At the final head: tests, gates, privacy scan, merge result, full gate | in the pull request | there |

The dry-run cases, with the ids claimed in the frozen commands: a good candidate, with each reader killed in the middle of a line (shown); a copy of `causal_or_explanatory` (frozen without it); a reader that does not repeat (not measured); 93.8 % answered (not measured). New in the amendment: 237 of 249 sentences answered twice (shown), 236 (not measured) and 2 (not measured). In every case the plain model name was refused without a request, and in the first the other card was refused after the kill.

Files of the freeze (sha256), in `output/moves/mv128-r313/`:

```text
9310e208a0d2d96f7e5facd977f0dc814d44a84e5eb4ab72378c2ad83f481c52  marks.json
68bab4e2659d33f396353bdc69d2397630cc7a2add1b41491065baacaaf04bdd  check.jsonl
```
