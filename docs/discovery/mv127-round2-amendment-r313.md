# MV-127 round 2: C2, the one amendment of the wording (R313/A597)

- **Status:** frozen, waiting for its D-034 audit. No model was asked, no GPU was used, `$0.00`.
- **What it is:** C with six small changes in two roles, `state_limitation_or_caveat` and `report_finding_or_observation`. LLM-built and provisional. No expert and no operator judged a label or a sentence.
- **Record:** `experiments/preregistration/d132_definition_round_amendment.json`, sha256 `9ed8caf32514f5d9d0649e85f5f5033c566e314efde1ec2704dad66e283340be`. It holds every change with its reason, its aim and its risk.
- **C2 itself:** `arm-c2.json`, sha256 `3389d5022382f859ff89d24cfac72be79ab5a4db376b57b265da7572bcfe26a2`. It was built in scratch folders only. The frozen `amend` command has **not** been run on the real output folder: it writes once and waits for the audit.
- **Row, rulings:** MV-127; D-132, D-133, D-140, D-141, D-143, D-148. **Freeze:** `docs/discovery/mv127-definition-round-r313.md`.

## 1. Why there is a C2

Round 1 asked for round 2. C had the highest agreement but missed one bar: Gemma got `7` of the nine 1(c) cases right and needs `8`. The frozen rule named the pair limitation against finding. C2 has two jobs:

1. **The named pair.** Under C the readers split on it `30` times: `23` times Qwen says limitation and Gemma finding, `7` times the other way. On public text it is `23` and `2`; the other `5` are private and were counted, not read.
2. **The two rules Gemma missed.** What this work proves is a finding, not background. A sign read as evidence is a finding, not a causal link.

## 2. What the public sentences show

I read all `25` public round 1 sentences on which the readers split in the named pair (the limit was `40`; places in section 8). My reading, not a measurement:

- **Qwen takes a "not", "only" or "independent of" for a limit,** also when the sentence states a result: no difference was found, or one thing does not depend on another. Most of the `23` are of this kind.
- **Gemma misses caveats on a work's own result** when no word such as "limitation" stands there: what an interval does not guarantee, or what a result does not say.

So both readers need the same test: does the sentence take something away from how far an analysis, method, model, tool or claim holds?

## 3. Old against new

`L` is `state_limitation_or_caveat`, `F` is `report_finding_or_observation`. Both definitions stay as they are.

| # | Where | Old (C) | New (C2) |
| --- | --- | --- | --- |
| 1 | L, question | A fault or poor result that was measured is F. | A fault or poor result that was measured is F. **A "not", "no" or "only" alone is no limit: the sentence must say where an analysis, method, model, tool or claim stops holding, is incomplete or cannot be relied on.** |
| 2 | L, rule against F | That a method, model, tool or claim does not hold, cannot be used or cannot be generalized is L. | That a method, model, tool or claim does not hold or cannot be used, **or what a result does not show or guarantee,** is L. **That something studied does not happen, differ or depend on something else is F.** |
| 3 | L, third near miss | Three of the nine relief valves failed to open at their rated pressure. [A fault found in the thing studied -> F.] | It follows from Lemma 4 that the length of the round trip does not depend on where it starts. [A proved result that says "not" and limits no method or claim -> F.] |
| 4 | F, question | (including baseline facts of the investigated case)? | (including baseline facts of the investigated case**, and any theorem, lemma or bound that this work derives**)? |
| 5 | F, question | if it gives an explicit causal/mechanistic link for *why*, use `explain_mechanism_or_cause`. | if it gives an explicit causal/mechanistic link for *why*, use `explain_mechanism_or_cause`**; a sign that something is so ("suggests that", "shows that"), with no process named, is not such a link.** |
| 6 | F, first example | Across all 42 test rigs, median bearing temperature stabilized at 68.4 C within two hours. | Two different handwritings in the ledger suggest that the clerk was replaced in the middle of the year. |

In change 2, "cannot be generalized" was dropped because the first sentence of the same rule already says it.

**Length.** The fixed text grows by `520` bytes, from `21,972` to `22,492` in the freeze's measure (`2.4 %`). P has `23,856` and M `25,873`. The numbers of examples and near misses are the same.

## 4. Reasons and risks

| # | Aims at | Reason | Which other confusion it could raise |
| --- | --- | --- | --- |
| 1 | Qwen on limitation, Gemma on finding | A negation is not a limit. The sentence names no role, so the later questions decide. | Qwen may give up true limits too. Limitation gets rarer (see below). |
| 2 | the pair, both directions | States both sides: a caveat on a result is a limit, a negative result is a finding. | Finding against comparison: "differ" may pull a comparison over. Finding against background: a negative fact taken as known. |
| 3 | the pair, and finding against background | One sentence shows two rules: "not" alone is no limit, and what is proved is a finding. | A measured fault may be called a limit more often. That rule keeps its place in the question, in the rule against finding and in the second example of finding. |
| 4 | finding against background (first missed rule) | C says only "proved". The named forms stand where the role is asked for. | Finding against background, the other way: a theorem cited from elsewhere. Finding against method: a step of a proof. |
| 5 | finding against explanation (second missed rule) | C says it only in the boundary rule. Both readers missed it there. | Finding against explanation, the other way: a real cause after "suggests that". |
| 6 | finding against explanation (second missed rule) | No example of finding showed a sign read as evidence. | A guess about a cause may pass for a finding. One plain measurement less among the examples; it was the easiest case. |

**Limitation against background.** This pair is as large (`30`: `29` times Qwen says limitation and Gemma background). The freeze does not let the amendment touch its rule, and it did not. Change 1 can still move it, because it narrows the question itself: where Qwen took a plain negation for a limit, it may now go on to background, as Gemma does. The expected direction is therefore **Qwen from limitation to background**. That would be more agreed background, the gain D-148 warns about, so the count D-148 asks for matters for C2 as well. Qwen against Gemma on explanation (`24` times) and method (`10` times) could move in the same way.

**The collapse guard is not far away.** A role may not fall below half of its share under P. In round 1 limitation had on average `185.5` sentences for each reader under P, so the floor was `92.75`. C had `142`. If Qwen gave up all `96` limits that only it saw and Gemma changed nothing, `94` would be left. This is arithmetic on round 1; round 2 has other sentences. Change 2 works against the fall, because it gives Gemma a reason to say limitation more often.

## 5. The known cases, said openly

- **C2 was written by someone who knows the nine 1(c) cases, both cases Gemma missed, and the text of all `84` check sentences.** Its share on the nine cases is therefore weaker evidence than C's was (D-148 item 5).
- Changes 3 to 6 aim at the two missed rules on purpose. That C2 then gets such a case right shows that the rule is followed, not that the rule is right.
- Which of the other `75` check sentences a reader got wrong was not looked up.
- **No check sentence stands in C2.** The test's own measure, six words in a row, gives `0` hits for all `84`.

| New sentence | Nearest check sentences | Why it is not a copy |
| --- | --- | --- |
| The round trip (change 3) | **By rule:** number 3, "Proposition 2 establishes that the regularized estimator ...". **By words:** numbers 1 and 78 share two words in a row at most, or the figure 4. | Both state something proved. Subject (a route, not an estimator), claim (does not depend, not an error rate), opening and verb all differ. |
| The ledger (change 6) | **By rule:** number 9, "The absence of a secondary endothermic peak ... indicates that ...", and number 78, "The yellow tint indicates that the varnish has oxidised." **By words:** "that the" with number 78; the word "year" with number 12. | All three read a state from a sign, which is the rule itself. Subject (handwriting, not heat or varnish) and verb ("suggest") differ, and nothing physical is inferred. |

The likeness that remains is the form the rule is about. An auditor may judge it closer than I do.

Changes 4 and 5 name forms, not cases. Change 4 says "theorem, lemma or bound" and leaves out "proposition", the first word of check sentence 3. Change 5 leaves out "indicates that", the verb of numbers 9 and 78; C's boundary rule already names it and stays as it is.

## 6. Checks

| Check | Result |
| --- | --- |
| `verify-freeze` before the writing | ok |
| Stored decision of round 1 | `round_2`, this pair, nothing goes back to M, `best` is M |
| Frozen `amend` in two scratch folders | byte-identical, both the arm and the record |
| Everything outside the two roles, both definitions, the other boundary rules | identical to C |
| Check sentences against C2, six words in a row | `0` of `84` |
| Every round 2 prompt through the frozen `read` with a fake reader, network blocked | `2,181` jobs for each reader, none refused; the largest C2 prompt has `42,118` bytes (bar `48,000`) |
| MV-132's private-text guard on C2's instruction, plain and with two answers | `0` hits |
| The same after removing disguises (soft hyphens, full-width letters, hyphens, apostrophes), against `20,935` private sentences | `0` hits |
| Private sentences under six words (`2,016` different ones) | four of a single word each occur in the new text; all four words already stand in C |
| Unusual characters | none in the record; in the instruction only the six long dashes C already has |

The comparisons with private text were made by code that prints counts. No private sentence and no sentence of round 2 was read, and no outside judge's answer was opened. The two new sentences are invented. The final head's tests, scans and leases stand in the pull request.

## 7. What happens next

1. The D-034 audit of this record, with at most one repair (D-141 item 3), then the merge.
2. `amend` on the real folder with the same text. It must give the two hashes above.
3. Both readers read round 2 in P, M and C2, and the frozen rule decides.

**C2 is frozen only if all of this holds:** it passes the overall bars, the nine cases for each reader among them; it is not worse than M (lower end above `-0.02`); and its kappa on limitation is above M's on the same sentences. In round 1 that label read `0.577` under C and `0.581` under M.

**If C2 misses, M is frozen,** and weak labels are shown as weak. In round 1 these were `state_limitation_or_caveat` and `provide_background_or_context` under M. There is no third round (D-132).

**Not known:** whether C2 raises agreement at all. Nothing here is a reading.

## 8. The sentences that were read

Public round 1 sentences, by place (document, section, number of the sentence in its section). None is quoted here or in C2.

| Document | Places |
| --- | --- |
| `arxiv_cs__2612.28947` | sec-5: 25, 28 |
| `arxiv_cs__2612.29034` | sec-4: 11 |
| `arxiv_eess__2612.26446` | sec-4: 10; sec-5: 21 |
| `arxiv_eess__2612.28358` | sec-3: 24 |
| `arxiv_physics__2612.10372` | sec-5: 15, 16, 18 |
| `arxiv_physics__2612.11534` | sec-4: 44 |
| `arxiv_physics__2612.18584` | sec-3: 11 |
| `arxiv_physics__2612.29420` | sec-5: 1 |
| `arxiv_stat__2612.26717` | sec-2: 14; sec-3: 10; sec-6: 13 |
| `arxiv_stat__2612.28932` | sec-9: 15 |
| `gutenberg_essays_humanities__pg1232` | sec-7: 3 |
| `gutenberg_essays_humanities__pg205` | sec-15: 22 |
| `gutenberg_essays_humanities__pg3600` | sec-23: 8 |
| `gutenberg_essays_humanities__pg5827` | sec-3: 30 |
| `gutenberg_social_treatises__pg30107` | sec-9: 18 |
| `gutenberg_social_treatises__pg833` | sec-11: 9; sec-15: 14, 15; sec-19: 7 |
