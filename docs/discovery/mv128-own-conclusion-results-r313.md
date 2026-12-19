# MV-128 Step 2: the candidate mark `states_own_conclusion` passes its bar and goes to the operator as a candidate

- **Outcome, verbatim from the stored result:** `shown_to_the_operator_as_a_candidate`, `measured: true`, `failed: []`.
- **In short:** two local readers agree on the candidate with a kappa of 0.6419 (95 % interval 0.5931 to 0.6851, bar 0.60 with a lower end of 0.50). Both say yes on 21.1 % of the sentences. It is not a copy of either present mark. On the arXiv papers alone kappa is 0.552, below the bar; the bar was set for all sentences together.
- **The main weakness:** the readers differ in how often they say yes. Gemma does on 909 of the 2,614 answered sentences, Qwen on 582. Of the 389 sentences they disagree on, 358 are a yes from Gemma alone. Qwen confirms 61 % of Gemma's yes, Gemma 95 % of Qwen's. The agreement is 0.74 on yes and 0.90 on no. If the mark is adopted, someone must decide whose yes counts: it would stand on 35 % of the sentences with Gemma, on 22 % with Qwen and on 21 % where both agree.
- **Who judged what:** LLM-built and provisional, two local readers. No expert and no operator judged anything. Agreement is not correctness. Not a gate pass.
- **What follows:** nothing is added to the scheme and nothing is trained on the mark. The operator decides on the page (D-135 item 6).
- **Run:** lane R313/A595, 2026-12-19, base `124d131d51a6165d5ee5b6643e9f6906c103bf10`, `$0.00` USD. One reading and one score; no repair, no second wording, no journal edited or deleted.
- **Frozen by:** `docs/discovery/mv128-own-conclusion-r313.md` and `experiments/preregistration/d135_own_conclusion.json`, sha256 `dae06608d1fdef936c763ec7a4f8733993b9cd3cd9808912173996c9618061e6`. No frozen file or command was changed.

## 1. Every condition

The names are the code's own. `low` is the lower end of the interval of `kappa`; `share_` and `kappa_` with a mark's name are the two copy tests.

| Condition | Bar | Value | Passed |
| --- | --- | --- | --- |
| `answered` | at least 0.95 | 0.9943 | yes |
| `repeat_gemma_states_own_conclusion` | at least 0.90 | 0.9960 | yes |
| `repeat_gemma_evaluative` | at least 0.90 | 1.0000 | yes |
| `repeat_gemma_causal_or_explanatory` | at least 0.90 | 0.9960 | yes |
| `repeat_qwen_states_own_conclusion` | at least 0.90 | 1.0000 | yes |
| `repeat_qwen_evaluative` | at least 0.90 | 1.0000 | yes |
| `repeat_qwen_causal_or_explanatory` | at least 0.90 | 1.0000 | yes |
| `repeat_answered_gemma_states_own_conclusion` | at least 0.95 | 1.0000 | yes |
| `repeat_answered_gemma_evaluative` | at least 0.95 | 1.0000 | yes |
| `repeat_answered_gemma_causal_or_explanatory` | at least 0.95 | 1.0000 | yes |
| `repeat_answered_qwen_states_own_conclusion` | at least 0.95 | 1.0000 | yes |
| `repeat_answered_qwen_evaluative` | at least 0.95 | 1.0000 | yes |
| `repeat_answered_qwen_causal_or_explanatory` | at least 0.95 | 1.0000 | yes |
| `kappa` | at least 0.60 | 0.6419 | yes |
| `low` | at least 0.50 | 0.5931 | yes |
| `agreed_yes` | at least 0.03 | 0.2108 | yes |
| `check_gemma` | at least 0.85 | 1.0000 | yes |
| `check_qwen` | at least 0.85 | 1.0000 | yes |
| `share_evaluative` | below 0.80 | 0.2105 | yes |
| `share_causal_or_explanatory` | below 0.80 | 0.3593 | yes |
| `kappa_evaluative` | below 0.60 | 0.2952 | yes |
| `kappa_causal_or_explanatory` | below 0.60 | 0.3901 | yes |

## 2. Answered and repeated

Both readers answered all three marks with yes or no on 2,614 of the 2,629 sentences. "Unsure" is no answer.

| Reader | Mark | Read twice | Answered twice | Share answered twice | Same answer |
| --- | --- | --- | --- | --- | --- |
| gemma | `states_own_conclusion` | 249 | 249 | 1.0000 | 0.9960 |
| gemma | `evaluative` | 249 | 249 | 1.0000 | 1.0000 |
| gemma | `causal_or_explanatory` | 249 | 249 | 1.0000 | 0.9960 |
| qwen | `states_own_conclusion` | 249 | 249 | 1.0000 | 1.0000 |
| qwen | `evaluative` | 249 | 249 | 1.0000 | 1.0000 |
| qwen | `causal_or_explanatory` | 249 | 249 | 1.0000 | 1.0000 |

## 3. Agreement

The candidate, and beside it the two present marks in their present wording on the same sentences. Only the pooled row of the candidate has a bar.

| Mark | Scope | Sentences | Kappa | 95 % interval | Both yes | Only Gemma yes | Only Qwen yes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `states_own_conclusion` | pooled | 2614 | 0.6419 | 0.5931 to 0.6851 | 551 | 358 | 31 |
| `states_own_conclusion` | private | 224 | 0.7474 | 0.7187 to 0.7753 | 44 | 19 | 2 |
| `states_own_conclusion` | public | 2390 | 0.6329 | 0.5808 to 0.6790 | 507 | 339 | 29 |
| `evaluative` | pooled | 2614 | 0.5744 | 0.5159 to 0.6346 | 209 | 228 | 24 |
| `evaluative` | private | 224 | 0.5265 | 0.3750 to 0.6483 | 28 | 30 | 5 |
| `evaluative` | public | 2390 | 0.5791 | 0.5138 to 0.6445 | 181 | 198 | 19 |
| `causal_or_explanatory` | pooled | 2614 | 0.6189 | 0.5676 to 0.6635 | 418 | 290 | 64 |
| `causal_or_explanatory` | private | 224 | 0.5529 | 0.0000 to 0.6709 | 33 | 32 | 4 |
| `causal_or_explanatory` | public | 2390 | 0.6252 | 0.5705 to 0.6733 | 385 | 258 | 60 |

- **The private part is 229 sentences in 3 documents,** 224 of them answered; one of the three has only 15 of these and no yes at all, so the figure rests on two documents. Its kappa for the candidate is higher, but no lower end is stored for it, because some draws of so few documents have no kappa. The interval shown covers only the draws that have one, so it looks narrower than the evidence is.
- **The public part is two kinds of text, and they differ (counted by the D-023 audit, after the fact, deciding nothing).** On the 30 arXiv papers alone kappa is 0.552 (0.479 to 0.615), below 0.60; on the 10 Gutenberg books it is 0.636 (0.555 to 0.701). The books hold 23 % of the sentences and 52 % of the agreed yes. The pooled figure is higher than both, partly because the books have many more yes than the papers. On the papers the candidate agrees less well than `causal_or_explanatory` (0.604) and `evaluative` (0.598).
- **The two present marks have no bar here.** Pooled, `evaluative` is at 0.5744 and `causal_or_explanatory` at 0.6189, both below the candidate. MV-127 decides about them, not this row.

Agreed yes of the candidate:

| Scope | Sentences answered | Agreed yes | Share |
| --- | --- | --- | --- |
| pooled | 2614 | 551 | 0.2108 |
| private | 224 | 44 | 0.1964 |
| public | 2390 | 507 | 0.2121 |

## 4. The rule check

Invented sentences, half yes and half no, one sentence a request, read before the others.

| Reader | Right | Of | Share | Wrong, by kind |
| --- | --- | --- | --- | --- |
| gemma | 24 | 24 | 1.0000 | none |
| qwen | 24 | 24 | 1.0000 | none |

The check sentences and the wording come from the same model, so a full score shows that both readers follow the rule on clear cases, no more.

## 5. The two copy tests

The share says how much of the candidate's agreed yes also carries the present mark's agreed yes. The deciding kappa uses only sentences where the readers agree on both marks.

| Present mark | Scope | Agreed yes of the candidate | Also the present mark | Share | Deciding kappa | Sentences | Kappa, a disagreement counted as no |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `evaluative` | pooled | 551 | 116 | 0.2105 | 0.2952 | 2040 | 0.2142 |
| `evaluative` | private | 44 | 12 | 0.2727 | 0.3033 | 175 | 0.2131 |
| `evaluative` | public | 507 | 104 | 0.2051 | 0.2949 | 1865 | 0.2147 |
| `causal_or_explanatory` | pooled | 551 | 198 | 0.3593 | 0.3901 | 1949 | 0.2772 |
| `causal_or_explanatory` | private | 44 | 14 | 0.3182 | 0.3654 | 171 | 0.2348 |
| `causal_or_explanatory` | public | 507 | 184 | 0.3629 | 0.3920 | 1778 | 0.2809 |

**Both ways of the kappa between marks fall on the same side of 0.60,** below it, for both marks and in every scope. The choice between them did not matter.

## 6. Beside, deciding nothing: the eight roles

Where the agreed yes fall. A role counts where both readers gave the same one in round 1 of MV-127, for each of its three wordings apart. That round has a valid stored score; its audit found no differing value (PR #1672).

| Role both readers gave | P | M | C |
| --- | --- | --- | --- |
| `other` | 0 | 0 | 0 |
| `propose_or_recommend` | 11 | 9 | 9 |
| `state_limitation_or_caveat` | 35 | 33 | 23 |
| `compare_or_contrast` | 38 | 36 | 29 |
| `define_or_classify` | 6 | 7 | 7 |
| `describe_method_or_procedure` | 1 | 1 | 4 |
| `report_finding_or_observation` | 88 | 96 | 127 |
| `explain_mechanism_or_cause` | 152 | 146 | 140 |
| `provide_background_or_context` | 21 | 23 | 22 |
| readers differ or no answer | 199 | 200 | 190 |
| agreed yes | 551 | 551 | 551 |
| share of the agreed yes inside `report_finding_or_observation` | 0.1597 | 0.1742 | 0.2305 |
| share of `report_finding_or_observation` that is agreed yes | 0.2167 | 0.2264 | 0.2867 |

- **D-135 saw the gap in `report_finding_or_observation`, which holds both measured and argued sentences.** The mark divides that role: 22 % to 29 % of its sentences are agreed yes, about as many as among all sentences (21 %). Only 16.0 % to 23.0 % of all agreed yes lie there. The mark is most frequent in `explain_mechanism_or_cause`, where about 65 % of the sentences carry it.
- On about a third of the agreed yes the readers gave different roles or none.

## 7. The run

| Journal | Model id | Lease | Headers | Jobs | Requests | Asked more than once | Asked in parts | Unanswered jobs | Model minutes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `check-gemma.jsonl` | `c2.gemma-26b` | `b1439b76ae` | 1 | 24 | 25 | 1 | 0 | 0 | 0.6 |
| `main-gemma.jsonl` | `c2.gemma-26b` | `b1439b76ae` | 1 | 1383 | 1437 | 7 | 7 | 0 | 8.1 |
| `check-qwen.jsonl` | `c0.qwen3.8-27b-hq` | `63db9ee59b` | 1 | 24 | 24 | 0 | 0 | 0 | 0.8 |
| `main-qwen.jsonl` | `c0.qwen3.8-27b-hq` | `63db9ee59b` | 1 | 1383 | 1383 | 0 | 0 | 0 | 31.6 |

- **Order:** `merged`, `ready` and `verify-freeze` first, each with exit 0. Then both `read` commands at once, and `score` once after both had ended with exit 0.
- **Stops:** none. Each `read` ran once.
- **Cards (D-142):** in both `read` logs the queue's line "use model" names the claimed id, and each of the four journals names only that id, checked before `score`.
- **Retries:** Gemma needed 55 requests beyond one a job. One was a timeout on a check sentence, answered at the second attempt; 54 belong to 7 jobs whose reply did not parse and that were asked in parts. They left 13 answers open, and Gemma said "unsure" 11 times. Qwen needed no retry and left nothing open.
- **Time under the lease, loading included:** Gemma 17 minutes of 21 asked, Qwen 37 of 58.
- **Other leases:** `verify-freeze` `35a1e7bcbd`, `score` `33817ac848`, unload `81f34b3aa3` (Gemma) and `86a5aa5a75` (Qwen).
- **Unload (D-089):** both frozen commands ended with exit 0 but sent no unload. They printed "left loaded: 2 leases", because a queued job of another project names both models, on the other cards. The queue listed no model as loaded, before and after the two commands, so no card was held.

Private files (sha256), in `output/moves/mv128-r313/`:

```text
61822624710b6aa69ff86f323567fa64041e342844b9a7e53ebe7f9a90940596  results.json
3a8abfa2c822d7e5002bc15825ccab1ff2fc9340f16f71aff875bc3d54ad2dad  run/check-gemma.jsonl
4aa1a89377bf7b90b1cb0273835e695edf4daf3a55395d5edf14e0bfddea242e  run/check-qwen.jsonl
83f75e1dacb26c8f4e9b7f48128a8ab8e503112fcde785dc7f1b2cc9dbc335bb  run/main-gemma.jsonl
86baab0bccf802dcaeb358f43905cdb55633c7aefa57d339e72ca711a72c6b3f  run/main-qwen.jsonl
```

## 8. What is supported and what is not

**Supported:** on these sentences, two local readers given the same frozen wording agree on the candidate above the bar set before the reading, repeat their own answers, and do not merely repeat `evaluative` or `causal_or_explanatory`.

**Not supported:**

1. That the marked sentences really are the author's own conclusions. No person has looked at them, and two models can share one wrong reading.
2. That the yes of one reader can be taken alone. Gemma's yes is much wider than Qwen's.
3. Anything about private text alone: 3 documents.
4. That the readers agree at 0.60 on scientific papers alone: there kappa is 0.552.
5. That a conclusion whose source is named further away is kept out. The readers see one sentence before and one after.
6. That the mark is useful to a writer, or that a model could learn it. Neither was tested.
