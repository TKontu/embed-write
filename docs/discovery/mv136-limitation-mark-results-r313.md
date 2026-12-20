# MV-136 Step 2: the mark `states_a_limitation` does not meet the bars and is not added

- **Row and lane:** MV-136 step 2, lane `R313/A634`, Claude Code CLI, Claude Opus 5.5, pinned base `52b44db145426755891ff67901e8a30d00adf092`.
- **Frozen by:** [the freeze record](mv136-limitation-mark-r313.md) and `experiments/preregistration/d162_limitation_mark.json`, sha256 `bdea88200d7543d22a7f9c19566102242c0ad1c05942695d9c5dae0fded3456e`, reviewed and merged in PR #1706. No code, wording, bar or data was changed.
- **Basis:** LLM-built and provisional. Two local readers, public text only, `$0.00`. No person judged a sentence, and two models can agree and both be wrong. D-023 audit: `issuecomment-7888087480` on PR #1714, `ready-with-nits`, every figure confirmed.
- **Stored result:** `output/moves/mv136-r313/results.json` (private folder).

## 1. The outcome

**Not added, and by D-162 dropped for good: no second wording, no second attempt.** By the rule of D-162 all four conditions must hold. One holds and three fail:

<!-- conditions -->
| Condition | Figure | Bar | Counted on | Holds |
| --- | --- | --- | --- | --- |
| Kappa of the two readers | 0.4179 | 0.60 | 3358 sentences both answered | no |
| Agreed yes with the limitation role from neither reader | 0.2500 (21 of 84) | 0.35 | 84 sentences both readers mark | no |
| The same sentences, of all | 0.0063 (21 of 3360) | 0.01 | 3360 sentences of the sample | no |
| Documents they stand in | 10 | 10 | 40 documents | yes |

- **The two readers do not agree enough.** Their kappa is 0.4179 and the bar is 0.60.
- **The mark mostly repeats the role.** Of the 84 sentences that both readers mark, 63 have the role `state_limitation_or_caveat` from at least one reader. Only a quarter, 21, have it from neither; the bar is 0.35.
- **Those 21 are too few.** The bar of 1 % needs 34 sentences. They stand in 10 documents, which is exactly the bar.

## 2. The readings are valid

All four readings meet the three bars (answered 0.95, answered twice 0.95, same answer 0.90), so no repair was due and none was run. `score` ran once.

<!-- validity -->
| Reading | Answered | Share | Read twice | Answered twice | Share | Same | Share | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mark, gemma | 3358 of 3360 | 0.9994 | 310 | 310 | 1.0000 | 310 | 1.0000 | yes |
| mark, qwen | 3360 of 3360 | 1.0000 | 310 | 310 | 1.0000 | 310 | 1.0000 | yes |
| role, gemma | 3360 of 3360 | 1.0000 | 310 | 310 | 1.0000 | 302 | 0.9742 | yes |
| role, qwen | 3356 of 3360 | 0.9988 | 310 | 310 | 1.0000 | 309 | 0.9968 | yes |

The 2 marks that Gemma did not answer and the 4 roles that Qwen did not answer are lines that could not be read, also when asked again alone. Neither reader answered "unsure".

## 3. Beside the rule: how the readers differ

Nothing from here on decides anything.

**How often each reader says yes.** Gemma says yes about three times as often as Qwen: 288 sentences against 92.

<!-- yes -->
| Text | Reader | Answered | Yes | Share |
| --- | --- | --- | --- | --- |
| all | gemma | 3358 | 288 | 0.0858 |
| all | qwen | 3360 | 92 | 0.0274 |
| arXiv | gemma | 2519 | 193 | 0.0766 |
| arXiv | qwen | 2520 | 73 | 0.0290 |
| books | gemma | 839 | 95 | 0.1132 |
| books | qwen | 840 | 19 | 0.0226 |

**Agreement.** Of Qwen's 92 yes, Gemma shares 84. Of Gemma's 288 yes, Qwen shares the same 84.

<!-- agreement -->
| Text | Both answered | Both yes | Only Gemma yes | Only Qwen yes | Both no | Kappa | Interval | Draws without a kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 3358 | 84 | 204 | 8 | 3062 | 0.4179 | 0.3296 to 0.5058 | 0 |
| arXiv | 2519 | 65 | 128 | 8 | 2318 | 0.4663 | 0.3692 to 0.5565 | 0 |
| books | 839 | 19 | 76 | 0 | 744 | 0.3072 | 0.1423 to 0.5019 | 0 |

- **The interval** comes from drawing whole documents 2,000 times. For all text it runs from 0.3296 to 0.5058. Its lower end is under 0.50: on other documents the two readers may agree clearly less than the bar asks. Its upper end is under the bar of 0.60 too.
- **arXiv and books apart:** the kappa is under the bar in both.

## 4. Beside the rule: the mark and the role

<!-- beside -->
| Text | Sentences | Agreed yes | Limitation role from neither | Share of agreed yes | Share of all | Documents | A reader gave no role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 3360 | 84 | 21 | 0.2500 | 0.0063 | 10 | 0 |
| arXiv | 2520 | 65 | 12 | 0.1846 | 0.0048 | 6 | 0 |
| books | 840 | 19 | 9 | 0.4737 | 0.0107 | 4 | 0 |

The agreed yes over the roles that both readers gave alike:

<!-- roles -->
| Agreed role | all | arXiv | books |
| --- | --- | --- | --- |
| `other` | 0 | 0 | 0 |
| `propose_or_recommend` | 0 | 0 | 0 |
| `state_limitation_or_caveat` | 56 | 46 | 10 |
| `compare_or_contrast` | 2 | 1 | 1 |
| `define_or_classify` | 0 | 0 | 0 |
| `describe_method_or_procedure` | 0 | 0 | 0 |
| `report_finding_or_observation` | 11 | 6 | 5 |
| `explain_mechanism_or_cause` | 4 | 3 | 1 |
| `provide_background_or_context` | 1 | 0 | 1 |
| the readers gave no agreed role | 10 | 9 | 1 |
| share with another agreed role than the limitation role | 0.2143 | 0.1538 | 0.4211 |

- Both readers gave a role to every one of the 84 sentences, so no sentence was left out for lack of a role.
- 10 of the 84 have two different roles from the two readers.

## 5. Beside the rule: the rule check

Twenty invented sentences, 8 that should be yes and 12 that should be no. Both readers got every plain yes right. Of their 4 mistakes together, 3 are on criticism of outside prior work, which the first exclusion names.

<!-- check -->
| Reader | Right | Share | Wrong: plain yes | Wrong: outside prior work | Wrong: problem already solved | Wrong: neutral error, loss or noise term | Wrong: scope, step or praise without a defect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemma | 17 of 20 | 0.8500 | 0 | 2 | 0 | 0 | 1 |
| qwen | 19 of 20 | 0.9500 | 0 | 1 | 0 | 0 | 0 |

## 6. What D-162 says follows

- The mark is dropped for good. There is no second wording and no second attempt, and this record proposes none.
- Limits that span several sentences belong to MV-131.
- Step 3 is not run: no label file of this mark is made, and MV-135 trains without it.
- The line `Mark-Dropped: states_a_limitation`, for which MV-135's fits waited, stands in D-165, written by the planner after the audit.

## 7. What this does and does not show

- **No person looked at a sentence.** The figures say how far two language models agree. Two models can agree and both be wrong.
- **One wording was read.** Nothing was read without the three exclusions, so whether they help is not known.
- **The text is public:** arXiv papers of one month and older books, 40 documents. How the mark does on reports like the operator's is not shown.
- **The figure alone decides (D-162).** The interval stands beside it and shows how far 40 other documents could move it.
- **Limits that need several sentences** are not tested here; they belong to MV-131.
- After `score` no other threshold, subset, wording or reading was tried.

## 8. The run

<!-- runs -->
| Stage | Reader | Jobs | Requests sent | Parsed at once | Asked in parts | Unanswered | Model minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| check | gemma | 20 | 20 | 20 | 0 | 0 | 0.0 |
| check | qwen | 20 | 20 | 20 | 0 | 0 | 0.1 |
| mark | gemma | 567 | 579 | 565 | 2 | 0 | 5.1 |
| mark | qwen | 567 | 567 | 567 | 0 | 0 | 12.6 |
| role | gemma | 567 | 567 | 567 | 0 | 0 | 7.1 |
| role | qwen | 567 | 603 | 560 | 7 | 0 | 27.4 |

- **Requests:** 1166 for Gemma and 1190 for Qwen, 2356 together. The freeze named 1,154 a reader; the rest are second attempts and requests asked in parts.
- **Order of the commands, all exit 0 unless said:** `ready`, `verify-freeze` (lease `708752e829`), the four review findings in a commit of their own, `verify-freeze` again (`3f9a15b65f`), `ready`, both `read`, `score` (`910e0b36b8`).
- **The readings were stopped once, by this lane.** The packet expected the two leases to wait behind MV-134. `gq` instead granted them at once (`0865a16b5c`, `fda2fd9116`), because two leases may share one model, while MV-134 was still reading with both. D-162 puts MV-134 first, so both were stopped at 08:50:43 UTC, within a minute, with exit code 241. By then each reader had the 20 check sentences, Gemma also 27 requests of the mark and Qwen 6. These answers were kept, as the freeze says for a stopped reading; nobody looked at them.
- **They were taken up with the same commands** after MV-134's score, `ready` directly before, queued together at 10:21:41 UTC behind a lease of another project, and granted together at 12:46 UTC. Gemma, on `c2.gemma-26b` (lease `d42eb843dc`), ended at 13:04:21; Qwen, on `c0.qwen3.8-27b-hq` (lease `0899e89100`), at 13:30:38. Both ran on the RTX 3090s.
- **No answer and no figure was opened before `score` had run.**
- **Unloading:** at 13:31 UTC neither model was on a card; the next lease, of another project, had already displaced them. The two unload commands of the freeze were queued then; the pull request says what came of them.

sha256 of every output (step 3 would compare `results.json`):

```text
fa20ffb3fa728c857b41b1bc91f2fe9d4f729d39d7bd7662819c4ffba4243575  results.json
b8c0469a1942e757b292dd40d5b50fa87082dbb9ca359e334a134f9316b19429  run/check-gemma.jsonl
858c86484b259985a2ca146222842c109dbc1e82fbbef7e274496b5906396482  run/check-qwen.jsonl
279138039c1f7f7ba7693863640f29878c5f3cbb946c7785c414ea0b38fb3650  run/mark-gemma.jsonl
ab90bd1c086bbf9590a47bcf923c880fdbae07aba95a896c77082b76cf6475ad  run/mark-qwen.jsonl
43f72364af04aba5de0badce447a28920884fb8a94a1cc67ef2aadcdf155ad28  run/role-gemma.jsonl
e1195257cf6796739d944d14f4f975f8104c8d0ae007ee2081ae31410e03220d  run/role-qwen.jsonl
```
