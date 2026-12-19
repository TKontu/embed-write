# MV-124 · The 15-minute scheme page with the role wording that will be frozen

Lane R313/A605 (2026-12-19; Claude Code, Claude Opus 5.5), row MV-124 of `docs/todo-09-corpus.md`, decisions D-130,
D-132 to D-135, D-139, D-142, D-143, D-148, D-121, D-100, D-079, D-080, D-125 item 1, D-023, D-034, D-069, D-081,
D-089, I9. Base `f44d74f7`, with the head `f4b6b302` of PR #1663 merged in (`97f8e5ca`); this lane replaces that PR.
The short builder it continues is described in `docs/discovery/mv124-scheme-page-short-r313.md`.

Everything here is LLM-built; no person has confirmed any label. This file holds rules, parameters, counts, hashes and
the project's own wording only: no sentence, heading, title or document id of the sample is quoted. The page is a
private preview and is linked nowhere. An independent D-023 audit and the loop manager's look come before anyone else
gets it.

**Order.** Sections 1 to 5 were committed and pushed with the code before the candidate sections were frozen, before
the two marks were read, before any label of the sample was counted and before this lane read any text of it. What the
lane had looked at by then: that both readers' journals are complete for the arXiv rows, how many rows and documents
each source has, that each arXiv document has a title, an address and a licence, and the stored results.

## 1. What changed against the short page of PR #1663

| | PR #1663 | This page |
| --- | --- | --- |
| Role wording | the present one | **M**, kept by the definition round (MV-127) |
| Text | the public pool of OOD-01, arXiv | round 1 of MV-127, arXiv only |
| An example needs | both teachers and the stored MV-84 prediction | both local readers, first reading, in the wording that stands |
| Questions | 17 | 18: the candidate `states_own_conclusion` is added |
| Agreement | not shown | a few words in the bubble, figures behind the click |
| `epistemic_certainty` | a trained mark, newer definition | the fixed word list of MV-127 |

The stored prediction of MV-84 is no longer a condition, because that model was trained on the earlier role wording.

## 2. The rule

The constant `FINAL_RULE` of `service/scheme_inputs.py`, on top of `SHORT_RULE` and Amendments 2 and 3, which are
unchanged. In short:

- **Text.** The rows of `round-1.jsonl` whose source is arXiv. Every other row loses all but its source and its stretch
  before anything else of it is read; a test empties such rows and gets the same bytes. Title, address and licence come
  from the sample's own manifest; a document without a licence is not taken.
- **Sections.** Amendments 2 and 3 as they stand, at most 1,200 words, at least 60 words, and a heading that names no
  funding, acknowledgements, author contributions, competing interests or data availability. At most one section of a
  document. A section is shown whole, but only the stretch that round 1 asked about can hold an example.
- **Examples.** Both readers gave the sentence the same role under M, or both said yes to the mark in its present
  wording (the candidate: in its own). "Other", "unsure" and no answer are no label.
- **One new reading.** `hedged` and `quantified` were not asked in round 1. Both readers read them once, in the present
  wording, on the sections that pass, in round 1's chunks (section 4). If one reader answers less than 95 % of the
  sentences for a mark, that mark is shown by its definition only.
- **Choice.** As in `SHORT_RULE`: an exact search over every set of sections, most labels with an example, then most
  labels with two, then the fewest words, then the seeded order (seed `124015`); at most 2 examples a label; 1,000 to
  1,200 words, then at most 1,000, 800 and 600 if the estimate is above 13 minutes. Above 13 minutes at 600 words the
  freeze refuses, and words are shortened, never the list of labels.
- **Agreement in words,** from the two readers' stored kappas alone, oldest first: the last one below 0.60 gives "Weak:
  readers often disagree."; an earlier one below 0.60 gives "Weak in one of two tests." (or as many as there are); none
  gives "Readers agree well enough." Roles: rounds 1 and 2 of MV-127 under M. Marks: MV-67, MV-78, OOD-01 and, where
  they were read there, the sentences of round 1 (MV-127, MV-128). MV-73 is left out because it used another prompt.

**Inputs,** pinned by SHA-256 in `FINAL_SHA`, under `/work/embed-write/output/`; a changed file is refused:

| File | SHA-256 |
| --- | --- |
| `moves/mv127-r313/round-1.jsonl` | `fd8ec030797e5066cb75b1811cd9b27211bc5ec1970a1e7f4d17b4eb57fdff84` |
| `public-mv127/manifest.json` | `6f7b9b43cc35cacc61f431e9481eacb254426433d7a48f66c391c0d8fd33a7af` |
| `moves/mv127-r313/arms.json` | `6b25cf4bb5379b1144a1e65a9394dbedc8bbb78c2afd1ff149ca12a9e5016749` |
| `moves/mv128-r313/marks.json` | `9310e208a0d2d96f7e5facd977f0dc814d44a84e5eb4ab72378c2ad83f481c52` |
| `moves/mv127-r313/run/round1-gemma.jsonl` | `fe6b2f0c15ed1010b3b3f9499898aa818e478de43ad842df8ddd9dc62b9e2584` |
| `moves/mv127-r313/run/round1-qwen.jsonl` | `af06fd3bd57bdfd07d396d8a75c29455fde32dc50a4dcdd58d3a3facb1f51ac2` |
| `moves/mv127-r313/run/marks-gemma.jsonl` | `382f1a78f8e362f46b2a82c92a4f143cee3688ea616cb0faa8b8705599e0f989` |
| `moves/mv127-r313/run/marks-qwen.jsonl` | `b3da3e362b87bc6bd7222c5ed8756125bddf159175e8706eed160107c8bbc511` |
| `moves/mv128-r313/run/main-gemma.jsonl` | `83f75e1dacb26c8f4e9b7f48128a8ab8e503112fcde785dc7f1b2cc9dbc335bb` |
| `moves/mv128-r313/run/main-qwen.jsonl` | `86baab0bccf802dcaeb358f43905cdb55633c7aefa57d339e72ca711a72c6b3f` |
| `moves/mv127-r313/results-round-1.json` | `b81be386a9d28701bb78acb68f14f645365a454cf7b648bba5648d955f51d6cd` |
| `moves/mv127-r313/results-round-2.json` | `9dd4e31f79c4af672e8e641c06b9d242618e2d6713f8d7a0556497f30e5a2304` |
| `moves/mv128-r313/results.json` | `61822624710b6aa69ff86f323567fa64041e342844b9a7e53ebe7f9a90940596` |
| `moves/mv67-r313/run/report.json` | `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000` |
| `moves/mv78-r313/run/report.json` | `71c4953c78c7fb0b86e8dc2347856f29d3782737326311f3497924405df95f6b` |
| `public-ood-eval/results.json` | `6211f5785c8ed02ef97be050d1bdd73a3eb81d508cdf9dd7fa4bac90f8c39927` |

## 3. The 18 plain sentences beside the full wording

The project's own text (`PLAIN` in `service/scheme_inputs.py`), at most 25 words each; a test holds the number, the
length and that each is one sentence. The full wording behind the click holds the definition, the test, what is no and
every boundary rule, word for word from `arms.json` (M) and the present scheme. Where a plain sentence has a condition
that the definition does not show, it comes from a boundary rule: adopted protocols are method, others' methods and
findings are background, results derived in the work are findings, and a bare change is a finding and no cause. Whether
each sentence is true to its full wording is a reading, which the audit should repeat.

| Place and label | Plain sentence (words) | Full definition |
| --- | --- | --- |
| scheme: role `propose_or_recommend` | Recommends an action, policy, design choice, setting, change in operation or direction for future work. (15) | Recommends an action, policy, design choice, parameter setting, operational change, or direction for future work. |
| scheme: role `state_limitation_or_caveat` | States a limit, caveat, missing data, weakness, failure or scope restriction of an analysis, system, method or claim, even if it mentions cause or background. (25) | States a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of an analysis, system, method, or claim — even if it mentions a cause or background factor. |
| scheme: role `compare_or_contrast` | Explicitly compares, contrasts or challenges two or more methods, groups, conditions, baselines, views, or earlier claims or findings. (18) | Explicitly compares, contrasts, or challenges two or more methods, groups, conditions, baselines, alternative views, or prior claims/findings. |
| scheme: role `define_or_classify` | Formally defines a technical term, concept, variable or metric, or sorts items into named classes, without claiming what causes what. (20) | Formally defines a technical term, concept, variable, or metric, or classifies items into named categories, types, or taxonomic tiers — without asserting a causal mechanism. |
| scheme: role `describe_method_or_procedure` | Describes how this work collected, sampled, filtered or modelled data, configured instruments, applied criteria or ran tests, adopted protocols included, never background or others’ methods. (25) | Describes how THIS report, study, or author collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests — never general domain background. |
| scheme: role `report_finding_or_observation` | Reports what this work measured, observed, inspected, recorded, estimated or derived, including baseline facts about its subject; never findings of cited work. (22) | Reports what THIS report, study, or author measured, observed, inspected, recorded, or estimated — including baseline facts and current case measurements of the investigated subject. |
| scheme: role `explain_mechanism_or_cause` | Explicitly explains why or how something happens by its cause or mechanism; never a bare finding (even of a change), a definition or a limitation. (25) | Explicitly explains why or how a phenomenon, system behavior, or result occurs via a stated causal or mechanistic link (how/why X produces, drives, or governs Y) — never a bare finding, taxonomic definition, or study limitation. |
| scheme: role `provide_background_or_context` | Gives earlier literature, even its findings, historical or regulatory setting, outside scene-setting or mere signposting; never this work’s findings or methods, nor mechanisms or limitations. (25) | Strictly reserved for external prior literature, historical or regulatory setting, pure scene-setting BEFORE/OUTSIDE the present investigation, or document signposting — never own findings, own methods, system mechanisms, or limitations. |
| scheme: mark `hedged` | Softens a claim with an explicit word of uncertainty or possibility, such as “may”, “likely” or “suggests”. (17) | Contains an explicit epistemic, uncertainty, or possibility marker ("may", "might", "could", "likely", "appears", "suggests", "approximately", "tentatively", "uncertain") that modifies a claim. |
| scheme: mark `epistemic_certainty` | Contains one of a fixed list of certainty phrases, such as “undoubtedly” or “clearly shows”, unless a denial stands just before it. (22) | Contains one of these phrases: conclusively, undoubtedly, unmistakably, indisputably, irrefutably, definitively, beyond doubt, without doubt, a form of “strongly confirm”, or “clearly” directly before a form of show, demonstrate, establish, confirm or prove. It does not count if “not”, “cannot”, “far from” or a word ending in “n’t” stands in the three words before it. |
| scheme: mark `cites_source` | Credits a claim, method, dataset or finding to an outside source: a citation, reference number, named author or organisation, or named earlier study. (23) | Explicitly attributes a claim, method, dataset, or finding to an external source via an in-text citation, reference bracket, named author/organization, or named prior study. |
| scheme: mark `quantified` | States a real quantity, such as a measurement, count, percentage, statistic or parameter, but not bare years, citation numbers or section, table and figure numbers. (25) | States a substantive quantity, measurement, count, percentage, statistical value, or numeric parameter (excluding bare calendar years, citation numbers, and section/table/figure labels). |
| scheme: mark `evaluative` | Judges the value, quality, desirability, adequacy or importance of a method, result, problem or thing, with words such as “effective”, “poor” or “critical”. (23) | Expresses a value, quality, desirability, adequacy, or importance judgment about a method, result, problem, or entity (e.g., "effective", "superior", "poor", "critical", "promising", "inadequate", "robust", "useful"). |
| scheme: mark `comparative_or_contrastive` | Explicitly compares or contrasts at least two named things, conditions, periods, groups or baselines, with words such as “higher than” or “whereas”. (22) | Contains an explicit comparison or contrast between at least two named entities, conditions, periods, groups, or baselines ("higher than", "compared with", "whereas", "in contrast to", "differs from", "unlike", "exceeds"). |
| scheme: mark `causal_or_explanatory` | Explicitly states a cause and its effect, a mechanism, or a reason and its consequence, with words such as “because” or “leads to”. (23) | Explicitly asserts a cause-effect, mechanism, or reason-consequence relation (e.g., "because", "due to", "leads to", "causes", "driven by", "results in", "therefore", "by reducing"). |
| scheme: mark `signposting_or_metadiscourse` | Refers explicitly to the document itself: its structure, sections, tables, figures, equations or line of argument, as in “we next examine”. (21) | Refers explicitly to the document's own structure, sections, tables, figures, equations, or argument progression (e.g., "in Section 3", "as shown in Table 2", "we next examine", "this paper investigates"). |
| candidate: mark `states_own_conclusion` | States what the author infers, interprets or argues for, even hedged, beyond what was measured, recorded or cited; never a bare recommendation or a method. (25) | States something the author inferred, interpreted or argues for, beyond what was directly measured, recorded or cited. A hedged conclusion ("may", "suggests", "probably") is yes. |
| dropped: mark `scope_or_limitation` | Sets an explicit limit or caveat on where a claim, model or analysis holds or what it covers, as in “only applies to”. (23) | Contains an explicit boundary, caveat, or applicability restriction limiting the validity or coverage of a claim, model, or analysis ("only applies to", "limited to", "does not cover", "caveat", "cannot be generalized", "excluding", "within the range of"). |

## 4. The commands

`$PY` is `/work/embed-write/.venv/bin/python`, `$OUT` is `/work/embed-write/output/moves/mv124e-r313`; CPU steps run
under `gq` with thread caps equal to the claim. The two readers are submitted at the same time, each on its card
(D-142), and unloaded afterwards unless another lease names the model (D-089).

```sh
# 1. the candidate sections and jobs, frozen once
$PY -m service.scheme_inputs --final candidates --out $OUT
# 2. the one new reading, 0.00 USD
gq run -c llm=c2.gemma-26b -e 15m -n "embed-write MV-124 two marks gemma" -- sh -c "$PY -m experiments.mv124_two_marks read --reader gemma --out $OUT --model \"\$GQ_MODEL\""
gq run -c llm=c0.qwen3.8-27b-hq -e 25m -n "embed-write MV-124 two marks qwen" -- sh -c "$PY -m experiments.mv124_two_marks read --reader qwen --out $OUT --model \"\$GQ_MODEL\""
# 3. the choice, once, and the page
$PY -m service.scheme_inputs --final page --out $OUT --seed 124015
$PY -m service.review_scheme build --out $OUT --root $OUT/preview-root --page scheme-public-r313-e
```

`experiments/mv124_two_marks.py` is a small module of its own because MV-127's code knows only its own stages and marks;
it runs a private copy of that module with its prompt, parser, repeats and journal, and does not change it.

## 5. What the page says and does not say

- **18 questions,** one for each label: 8 roles, 7 trained marks, `epistemic_certainty`, the candidate
  `states_own_conclusion` ("Leave out", "Add"; nothing preselected; titled "Candidate mark") and the dropped
  `scope_or_limitation` ("Leave dropped", "Keep"). One click answers, a comment is optional, no button keeps all.
- **Once, in the top line:** the present models learned an earlier wording of the roles and are trained again only after
  this page. The packet's sentence has no "of the roles"; without it the line would be untrue of the marks, whose wording
  did not change (D-125 item 1).
- **Not claimed:** that M is better than the present wording (not shown; M was kept because it passes every bar and
  removes contradictions), that a label is right, or that a person confirmed one. The top line says that agreement
  means the same label, not the right one.
- **Time:** the estimate of the short page, unchanged: every word in sight without the click at 200 a minute, 15 seconds a
  question, at most 13 minutes.
