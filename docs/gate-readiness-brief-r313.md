# Gate-readiness brief for the operator (R313, 2026-12-19)

**What this is:** two questions the loop needs answered, a proposal for each formal gate run, and what each answer sets in motion.
**What it is not:** a result. No gate reads `passed` (`0` of `12`), and nothing below has been acted on.
**Whose words:** the recommendations are the planner's, LLM-built, as is every figure; "expert" means your own judgment only. Sources are in the appendix.

## Reply sheet

| # | Item | Recommended answer | How to reply |
| --- | --- | --- | --- |
| 1 | `MV-43-release`: may the scheme page be shown now? | Yes | "1 yes" or "1 no" |
| 2 | May the locked `test_half` be opened, once? | Yes, on two conditions | "2 yes" or "2 no" |
| 3 | Formal gate runs, G-03 to G-08 | G-03 can run on your word; G-04 and G-08 need your judgments first; three are not ready | "3 G-03 go" or "3 hold" |
| 4 | What you still owe (D-110) | Nothing now | none |
| 5 | Two runs started | For information | none |

## 1. `MV-43-release`: may the scheme page be shown now?

**Recommended answer:** yes.

**What the page is.** The production checkpoint (row MV-122) was trained on `8` roles and `8` marks, a scheme no person has looked at since it was widened. The page (row MV-124) shows it on public text only: `7` sections of `7` public documents (`5` arXiv, `2` Gutenberg), `2,621` words, `60` examples on `49` sentences. `15` labels are shown on examples from stored LLM-built labels, `epistemic_certainty` by its definition only. The dropped candidate `scope_or_limitation` can be kept.

**Evidence.** The third build passed an independent strong-model audit: `0` blocking, `0` material and `6` minor findings. Left over, by the auditor's reading: `9` of the `60` examples are doubtful, `2` of them wrong. The text is rough as converted; no authors are shown.

**What it is for.** Under D-100 your answers are a touchpoint at about `60 %` certainty, not ground truth; alone they decide nothing.

**Yes:** the planner links the page and sends its address. If you change a category, the scheme is revised before item 2.
**No:** the page stays offline, and item 2's first condition cannot be met.
**Your time:** 30 to 45 minutes.

## 2. May the locked `test_half` be opened, once, for MV-123 Step 2?

**Recommended answer:** yes, on two conditions, in this order: (a) the look of item 1 has happened and has not changed a category; (b) MV-123's freeze (Step 1, reissued as lane `R313/A582`) has passed its independent audit and is merged. Until both hold nothing is run.

**What is evaluated.** MV-122's bundle as trained (the `24` discovery documents, no public top-up), on the `29` locked documents, by the protocol of the public check OOD-01 (D-126): `84` planned sentences for each document, against a reference that two local LLM readers build in Step 2 under the scheme behind `59.9 %` of the training labels. Until you answer, this design can be changed.

**Three limits the audits of MV-122 named:**

- `epistemic_certainty`: only `5` of its `53` agreed training positives were read under the new definition.
- The temperatures were fitted on other models (MV-84's).
- The role cutoff accepts `63.0 %` of predictions at `10.14 %` nested error, above the 10 % it aims at.

**What cannot be repeated.** The first score on private documents the model was not trained on. Afterwards a changed category or a retrained checkpoint has no such set left. `test_half` was never used for training or calibration, but it is not unread: row MV-42 had two LLM readers label `2,502` of its sentences. The primary reading uses the planned sentences MV-42 did not read.

**Yes:** when (a) and (b) hold: one frozen run, its independent audit, then the result to you. Not a gate pass.
**No:** the checkpoint has no estimate on new private text.
**Your time:** one reply.

## 3. Formal gate runs, G-03 to G-08

Every threshold is a proposal until you confirm it. Readings are on the `24` private discovery documents unless another set is named; references are LLM-built or planted by code.

| Gate and question | Newest audited reading | A formal run still needs | Proposal |
| --- | --- | --- | --- |
| **G-03** Which embedding model and chunking? | MV-92, `6,037` sentences: late chunking lowers move macro-F1 by `0.2694`; `0.0901` s per 1,000 words (bar: 2 s) | threshold confirmed; the unmeasured candidates; a runner; your verdict | **can be run formally on your word** |
| **G-04** Is the fast layer close enough to the slow one? | MV-90: the fast model differs from the LLM readers' agreed role on `0.2145` of sentences, the band "show only above a confidence cutoff". Repetition on `40` public documents (OOD-04): ranking carries over (ROC-AUC `0.989`); a working cut-off had to be refit there, the private one is untested (OOD-06) | expert labels (G-04.3); your audit of about 50 repetition flags (G-04.5); policy confirmed | **needs this from you first:** those judgments. The records do not settle this: how G-04.3 reads after D-100 |
| **G-05** Does the structure model find missing and misplaced moves? | Missing moves (MV-113): `3.7917` false flags per document at recall 0.50, bar `1.0`. Placement (MV-111): `1.1250`, same bar | threshold confirmed; held-out good reports; your review of 20 flags on real drafts | **not ready:** a detector within the false-flag bar is missing |
| **G-06** Is the register off? | MV-120: ROC-AUC `0.8530` on `459` sentences against their LLM rewrites, but it flags about half of `6,037` natural sentences (`122.67` to `151.58` per document, bar `5.0`) | threshold confirmed; your review of 30 flagged passages | **not ready:** a usable flag list is missing. The records do not settle this: the row's bar is AUC alone |
| **G-07** Is a conclusion supported? | Retrieval (MV-119): Recall@5 `0.6773` on `250` LLM-built queries, bar `0.80`, the third rescue below it. Unsupported claims (MV-118): ROC-AUC `0.8146` on `250` paragraph pairs | about 50 conclusions marked by you (G-07.1); threshold confirmed | **not ready:** retrieval at its bar is missing |
| **G-08** Does a rewrite keep the meaning? | MV-107: balanced accuracy `0.9746` on `214` LLM-written rewrite pairs with LLM labels | your labels on about 200 pairs (G-08.1); threshold confirmed | **needs this from you first:** those labels. The records do not settle this: what "agreement ≥ 0.6" is measured in |

For all six the records do not settle whether a formal run may precede G-01, which blocks this track and reads "run, not passed".

**"G-03 go":** the loop builds the runner, measures the missing candidates and brings you the verdict.
**A judgment gate:** the loop prepares its page first; the records give no time estimate.
**"Hold":** nothing changes.

## 4. What you still owe under D-110 (nothing waits on it)

- **MV-33:** your blind move choices on `152` sentences, 45 to 60 minutes; a touchpoint on the old `8` moves. Its page was withdrawn as stale; the row stays open.
- **MV-43:** your edits to the proposed scheme, 30 to 45 minutes, leading to the final scheme (row MV-44). Its page shows `5` roles and `4` marks; item 1 overtakes it.
- **CE-04:** your review of `EVIDENCE.md` before any gated feature ships. No cost is recorded; nothing ships while no gate has passed.
- **D-086:** one line agreeing that the embedding probe may be tested once as a warning (row MV-34). By the record the loop manager owes it; you may give it instead.

## 5. For information: two runs started, unread

- **OOD-05 Step 2** (lane `R313/A576`): the paid top-up run on public text; about `5.50` USD, under its `10.00` USD cap and your `50.00` USD total. Started, unread.
- **MV-125 Step 2** (lane `R313/A575`): re-checks two negative results with FactCG in its published input format. Started, unread.

## What the loop does meanwhile, without waiting

- Audits the two runs of item 5.
- Finishes and audits MV-123's freeze; nothing touches `test_half`.
- Applies the private repetition cut-off to public text unchanged.
- Keeps the development log current.
- Does not show the page, open `test_half` or start a formal gate run without your answer.

## Appendix: Sources

Each row gives a figure or a claim of the main part and where it stands. `file:N` is a line of a tracked file at base `08cbc457`; a range is written "A to B". D-126 was recorded on `main` after that base: its lines are given for `docs/decisions.md` at `952a999d`. PR comments are on `TKontu/embed-write`. Nothing under `output/` was opened.

### Opening lines and reply sheet

| Figure or claim | Source |
| --- | --- |
| `0` of `12` gates read `passed` | `docs/todo.md:90`; `docs/decisions.md:1790`; the `12` rows of the gate table, `docs/todo.md:71` to `docs/todo.md:82` |
| Recommendations are the planner's; the brief is ordered by D-118 item 4 and D-121 item 2 | `docs/decisions.md:1757`; `docs/decisions.md:1797` |
| Dashboard item `MV-43-release` is open | `docs/decisions.md:1800`; `docs/todo-09-corpus.md:1273` |

### 1. The scheme page (MV-124)

| Figure or claim | Source |
| --- | --- |
| `8` roles and `8` marks; the production checkpoint is MV-122 | `docs/todo-09-corpus.md:1262`; `docs/decisions.md:1767` |
| No person has looked at the scheme since it was widened | `docs/decisions.md:1792`; `docs/todo-09-corpus.md:1269` |
| `7` sections of `7` public documents (`5` arXiv, `2` Gutenberg), `2,621` words, `60` examples on `49` sentences; `15` labels on examples, `epistemic_certainty` by definition only, `1` dropped candidate | `docs/todo-09-corpus.md:1278`; `docs/discovery/mv124-scheme-page-public-r313.md:820` |
| Public text only, stored labels, no request to any model | `docs/todo-09-corpus.md:1268`; `docs/decisions.md:1796` |
| `scope_or_limitation` dropped; the page offers "Leave dropped" and "Keep" | `docs/todo-09-corpus.md:1270` |
| Third build: audit `ready-with-nits`, `0` blocking, `0` material, `6` minor | `docs/todo-09-corpus.md:1278`; PR #1644, audit comment `issuecomment-7859246061` |
| `9` of `60` examples doubtful, `2` wrong (the auditor's reading, an LLM's); rough text; no authors shown | `docs/todo-09-corpus.md:1278`; PR #1644, audit comment `issuecomment-7859246061` (finding m4 and the planner's note under it) |
| A touchpoint at about `60 %` certainty, not ground truth; decides nothing alone | `docs/decisions.md:1488`; `docs/todo-09-corpus.md:1274` |
| 30 to 45 minutes | `docs/todo-09-corpus.md:1270`; `docs/decisions.md:1794` |
| Held offline until the operator answers | `docs/todo-09-corpus.md:1273`; `docs/decisions.md:1621` |

### 2. Opening `test_half` (MV-123 Step 2)

| Figure or claim | Source |
| --- | --- |
| The two conditions and their order | the assignment packet of lane `R313/A581` (the planner's recommendation); `docs/decisions.md:1797`; `docs/decisions.md:1794` |
| Step 2 runs only on the operator's word | `docs/todo-09-corpus.md:1265`; `docs/decisions.md:1768` |
| MV-123 Step 1: lane `R313/A578` stopped with a blocked result and is cancelled; reissued as lane `R313/A582` | D-126 item 5, `docs/decisions.md:1879` at `952a999d`. The assignment packet of this brief still named `R313/A578` as in work |
| Bundle trained on the `24` discovery documents, without the public top-up; `29` locked documents | `docs/todo-09-corpus.md:1264`; `docs/todo-09-corpus.md:1265`; `docs/decisions.md:1828` |
| Protocol of OOD-01; `84` planned sentences for each document; reference built in Step 2 by two local LLM readers under the scheme behind `59.9 %` of the training labels | D-126 items 1 and 2, `docs/decisions.md:1875` and `docs/decisions.md:1876` at `952a999d`; no person's judgment exists on the present scheme, `docs/decisions.md:1792` |
| The design can be changed until the operator answers | D-126 item 5, `docs/decisions.md:1879` at `952a999d` |
| `5` of `53` agreed `epistemic_certainty` positives read under the new definition | `docs/todo-09-corpus.md:1264`; `docs/todo-09-corpus.md:1267`; PR #1645, audit comment `issuecomment-7857599312` (finding M1) |
| Temperatures fitted on other models (MV-84's) | `docs/todo-09-corpus.md:1263`; `docs/todo-09-corpus.md:1264`; `docs/todo-09-corpus.md:1267` |
| Role cutoff accepts `63.0 %` at `10.14 %` nested error; the target is 10 % | `docs/todo-09-corpus.md:1264`; `docs/discovery/d119-mv122-production-checkpoint-results-r313.md:120`; PR #1645, audit comment `issuecomment-7857599312` (finding m2) |
| What cannot be repeated | `docs/decisions.md:1794` |
| Never used for training or calibration; MV-42 had two LLM readers label `2,502` of its sentences; the primary population is the planned sentences MV-42 did not read | D-126 "What happened" item 2 and "Decided" items 2 and 4, `docs/decisions.md:1871`, `docs/decisions.md:1876` and `docs/decisions.md:1878` at `952a999d`; at the base: `docs/todo-09-corpus.md:873` (set 1 `1,501` and set 2 `1,001` sentences of the test half), `docs/todo-09-corpus.md:910`, `docs/todo-09-corpus.md:1262` |

### 3. Formal gate runs

| Figure or claim | Source |
| --- | --- |
| Thresholds are proposals until confirmed; a formal run writes its result file | `docs/todo-01-experiments.md:8`; `docs/todo.md:67` |
| Readings on the `24` private discovery documents | `docs/decisions.md:1758` |
| G-03: the row, its candidates, threshold and verdict | `docs/todo-01-experiments.md:392` to `docs/todo-01-experiments.md:399` |
| G-03: MV-92, `6,037` sentences, macro-F1 `-0.2694`, `0.0901` s per 1,000 words | `docs/todo-09-corpus.md:1167`; `docs/todo-09-corpus.md:1165`; `docs/discovery/d112-g03-embedding-discovery-results-r313.md:18` |
| G-03: candidates not yet measured (the row lists Jina v3, Nomic Embed and a Qwen3-Embedding size; MV-92 measured BGE-M3, MiniLM, ModernBERT-large and MV-84's own representations) | `docs/todo-01-experiments.md:392`; `docs/todo-09-corpus.md:1165` |
| G-03: no gate runner | the directory `experiments/gates/` at the base holds runners `g01.py`, `g01_epistemic.py`, `g02.py`, `g05.py` and `g08.py` only |
| G-04: the row, its parts G-04.3 (expert labels) and G-04.5 (`[H]`, about 50 repetition flags) and the policy bands | `docs/todo-01-experiments.md:406` to `docs/todo-01-experiments.md:413`; `docs/todo-01-experiments.md:408`; `docs/todo-01-experiments.md:410` |
| G-04: MV-90, role disagreement `0.2145` | `docs/todo-09-corpus.md:1161`; `docs/discovery/d112-5x-g04-operational-discovery-results-r313.md:16` |
| G-04: OOD-04, `40` public documents, ROC-AUC `0.989`, cut-off refit on the public labels; the private cut-off not applied (row OOD-06 does that) | `docs/todo-01-experiments.md:538`; `docs/discovery/d118-ood04-redundancy-generalization-results-r313.md:81`; `docs/todo.md:92`; `docs/todo-01-experiments.md:543` |
| G-04: D-100 and expert labels | `docs/decisions.md:1488` |
| G-05: the row, threshold, `[H]` review of 20 flags, preregistration | `docs/todo-01-experiments.md:420` to `docs/todo-01-experiments.md:427`; `docs/todo-01-experiments.md:421`; `docs/todo-01-experiments.md:424`; `docs/todo.md:75` |
| G-05: missing moves, MV-113, `3.7917` false flags per document at recall 0.50, bar `1.0` | `docs/todo-09-corpus.md:1233`; `docs/discovery/d112-g05-multiseed-docctx-missing-rescue-results-r313.md:20` |
| G-05: placement, MV-111, `1.1250` false flags per document | `docs/todo-09-corpus.md:1227`; `docs/discovery/d112-g05-contrastive-placement-verifier-results-r313.md:16` |
| G-06: the row, threshold, `[H]` review of 30 passages | `docs/todo-01-experiments.md:434` to `docs/todo-01-experiments.md:440`; `docs/todo-01-experiments.md:437` |
| G-06: MV-120, ROC-AUC `0.8530` on `459` sentences; `2,944` to `3,638` of `6,037` natural sentences flagged, `122.67` to `151.58` per document, bar `5.0` | `docs/todo-09-corpus.md:1257`; `docs/discovery/d112-g06-cross-family-and-corpus-ff-audit-results-r313.md:13`; `docs/discovery/d112-g06-cross-family-and-corpus-ff-audit-results-r313.md:15`; `docs/discovery/d112-g06-cross-family-and-corpus-ff-audit-results-r313.md:152` |
| G-07: the row, threshold, G-07.1 (`[H]`, about 50 conclusions marked) | `docs/todo-01-experiments.md:447` to `docs/todo-01-experiments.md:452` |
| G-07: MV-119, Recall@5 `0.6773` on `250` LLM-built queries, bar `0.80`; the third rescue below it | `docs/todo-09-corpus.md:1253`; `docs/discovery/d112-g07-ctx40-support-rescue-results-r313.md:21`; `docs/todo.md:94` |
| G-07: MV-118, ROC-AUC `0.8146` on `250` paragraph pairs | `docs/todo-09-corpus.md:1249`; `docs/todo-09-corpus.md:1247`; `docs/discovery/d112-g07-sec-context-unsupported-rescue-results-r313.md:16` |
| G-08: the row, threshold, G-08.1 (expert labels on about 200 pairs), preregistration | `docs/todo-01-experiments.md:459` to `docs/todo-01-experiments.md:466`; `docs/todo-01-experiments.md:463` |
| G-08: MV-107, balanced accuracy `0.9746` on `214` pairs | `docs/todo-09-corpus.md:1212`; `docs/discovery/d112-g08-meaning-preservation-discovery-results-r313.md:14` |
| G-01 blocks the track and reads "run, not passed" | `docs/todo.md:71` |

### 4. Owed under D-110

| Figure or claim | Source |
| --- | --- |
| Nothing waits on MV-33 or MV-43 | `docs/decisions.md:1621` |
| The four owed items as D-118 lists them | `docs/decisions.md:1751` |
| MV-33: `152` choices, 45 to 60 minutes, the old `8` moves | `docs/todo-09-corpus.md:373`; `docs/todo-09-corpus.md:361`; `docs/decisions.md:1792` |
| MV-33's page withdrawn as stale | `docs/decisions.md:1792`; `docs/todo-09-corpus.md:1269` |
| MV-43: 30 to 45 minutes; page built on `5` roles and `4` marks; leads to MV-44 | `docs/todo-09-corpus.md:914`; `docs/todo-09-corpus.md:917`; `docs/todo-09-corpus.md:919` |
| CE-04: expert review of `EVIDENCE.md` before any gated feature ships | `docs/todo-08-evaluation.md:111`; `docs/todo-08-evaluation.md:112` |
| D-086: the concurrence is the loop manager's; the operator may also give it; start condition of MV-34 | `docs/decisions.md:1304`; `docs/decisions.md:1307`; `docs/decisions.md:1310` |

### 5. Runs started and unread

| Figure or claim | Source |
| --- | --- |
| OOD-05 Step 2: about `5.50` USD, run cap `10.00` USD, total cap `50.00` USD | `docs/todo-01-experiments.md:542`; `docs/decisions.md:1765` |
| OOD-05 Step 2 is started (lane `R313/A576`) | the assignment packet; the tracked row at the base still reads "not started" (`docs/todo-01-experiments.md:542`) |
| MV-125 Step 2 is started (lane `R313/A575`) and re-checks two negatives with FactCG in its published format | `docs/todo-09-corpus.md:1287`; `docs/todo-09-corpus.md:1280` |

### What the loop does meanwhile

| Figure or claim | Source |
| --- | --- |
| Audits, MV-123 Step 1, OOD-06 and the log refresh as next work | `docs/todo.md:92`; `docs/todo-01-experiments.md:543` |
| Development log kept current | `docs/decisions.md:1804` |

### Points the records do not settle (item 3)

| Gate | What is unclear | Where it shows |
| --- | --- | --- |
| All six | Whether G-03 to G-08 may be run formally while G-01 reads "run, not passed". The gate table says G-01 blocks everything on this track; no gate row of G-03 to G-08 names G-01 as a condition | `docs/todo.md:71`; `docs/todo-01-experiments.md:390` to `docs/todo-01-experiments.md:467` |
| G-03 | Which model is "the general-purpose baseline" of the threshold: the row does not name it; MV-92 took the stored BGE-M3 vectors as its baseline. The proposal stands on the row having no `[H]` part but the verdict | `docs/todo-01-experiments.md:399`; `docs/todo-09-corpus.md:1165`; `docs/todo-01-experiments.md:397` |
| G-04 | G-04.3 asks for accuracy against expert labels, and D-100 rules that a person's marks are a touchpoint and not ground truth. No record says how G-04.3 is read after D-100, or how many labels it needs | `docs/todo-01-experiments.md:408`; `docs/decisions.md:1488` |
| G-06 | The row's threshold is an AUC on content-controlled pairs and has no limit on false flags. The "not ready" proposal rests on MV-120's own pre-registered volume bar (`5.0` flags per document), not on the gate row | `docs/todo-01-experiments.md:440`; `docs/todo-09-corpus.md:1257` |
| G-07 | The threshold's second part, unsupported-conclusion precision, has not been measured in those terms: MV-118 reports a ROC-AUC and flag volumes. The "not ready" proposal rests on the first part (recall@5) | `docs/todo-01-experiments.md:452`; `docs/todo-09-corpus.md:1249` |
| G-08 | "Agreement ≥ 0.6" names no statistic and no second rater; D-100 applies to the expert's labels here as it does for G-04.3 | `docs/todo-01-experiments.md:466`; `docs/decisions.md:1488` |
| G-04, G-06, G-07 | No gate runner exists for these three, nor for G-03; whether one is needed before the operator is asked is not recorded | the directory `experiments/gates/` at the base |
