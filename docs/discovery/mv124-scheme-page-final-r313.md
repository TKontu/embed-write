# MV-124 · The 15-minute scheme page with the role wording that will be frozen

Lane R313/A605 (2026-12-19; Claude Code, Claude Opus 5.5), row MV-124 of `docs/todo-09-corpus.md`, decisions D-130,
D-132 to D-135, D-139, D-142, D-143, D-148, D-121, D-100, D-079, D-080, D-125 item 1, D-023, D-034, D-069, D-081,
D-089, I9. Base `f44d74f7`, with the head `f4b6b302` of PR #1663 merged in (`97f8e5ca`); this lane replaces that PR.
The short builder it continues is described in `docs/discovery/mv124-scheme-page-short-r313.md`.

Everything here is LLM-built; no person has confirmed any label. This file holds rules, parameters, counts, hashes and
the project's own wording only: no sentence, heading, title or document id of the sample is quoted. The page is a
private preview and is linked nowhere. An independent D-023 audit and the loop manager's look come before anyone else
gets it.

**What stands now.** Sections 1 to 13 describe the first build, page `scheme-public-r313-e`, with 18 questions; it is kept
and is not shown. Planner Amendment 1 (D-151) made the page again with **18 labels and 16 questions**, page
`scheme-public-r313-f` (section 14); it is kept and not shown either. After its D-023 audit Planner Amendment 2 changed
words on the page: **`scheme-public-r313-g` is the page that stands** (section 15). Until the shared template is mended
it is offered for a computer, not a phone. Section 3 holds the plain sentences as they stand now.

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
each sentence is true to its full wording is a reading, which the audit should repeat. The sentences of `hedged` and
`provide_background_or_context` are those of Amendment 2 (section 15); the first two builds had others.

| Place and label | Plain sentence (words) | Full definition |
| --- | --- | --- |
| scheme: role `propose_or_recommend` | Recommends an action, policy, design choice, setting, change in operation or direction for future work. (15) | Recommends an action, policy, design choice, parameter setting, operational change, or direction for future work. |
| scheme: role `state_limitation_or_caveat` | States a limit, caveat, missing data, weakness, failure or scope restriction of an analysis, system, method or claim, even if it mentions cause or background. (25) | States a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of an analysis, system, method, or claim — even if it mentions a cause or background factor. |
| scheme: role `compare_or_contrast` | Explicitly compares, contrasts or challenges two or more methods, groups, conditions, baselines, views, or earlier claims or findings. (18) | Explicitly compares, contrasts, or challenges two or more methods, groups, conditions, baselines, alternative views, or prior claims/findings. |
| scheme: role `define_or_classify` | Formally defines a technical term, concept, variable or metric, or sorts items into named classes, without claiming what causes what. (20) | Formally defines a technical term, concept, variable, or metric, or classifies items into named categories, types, or taxonomic tiers — without asserting a causal mechanism. |
| scheme: role `describe_method_or_procedure` | Describes how this work collected, sampled, filtered or modelled data, configured instruments, applied criteria or ran tests, adopted protocols included, never background or others’ methods. (25) | Describes how THIS report, study, or author collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests — never general domain background. |
| scheme: role `report_finding_or_observation` | Reports what this work measured, observed, inspected, recorded, estimated or derived, including baseline facts about its subject; never findings of cited work. (22) | Reports what THIS report, study, or author measured, observed, inspected, recorded, or estimated — including baseline facts and current case measurements of the investigated subject. |
| scheme: role `explain_mechanism_or_cause` | Explicitly explains why or how something happens by its cause or mechanism; never a bare finding (even of a change), a definition or a limitation. (25) | Explicitly explains why or how a phenomenon, system behavior, or result occurs via a stated causal or mechanistic link (how/why X produces, drives, or governs Y) — never a bare finding, taxonomic definition, or study limitation. |
| scheme: role `provide_background_or_context` | Gives earlier literature, even its findings, historical or regulatory setting, general scene-setting or mere signposting; never this work’s findings or methods, nor mechanisms or limitations. (25) | Strictly reserved for external prior literature, historical or regulatory setting, pure scene-setting BEFORE/OUTSIDE the present investigation, or document signposting — never own findings, own methods, system mechanisms, or limitations. |
| scheme: mark `hedged` | Softens a claim with an explicit word of uncertainty or possibility, such as “may”, “likely” or “approximately”. (17) | Contains an explicit epistemic, uncertainty, or possibility marker ("may", "might", "could", "likely", "appears", "suggests", "approximately", "tentatively", "uncertain") that modifies a claim. |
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

- **18 questions** in the first build (16 since Amendment 1, section 14), one for each label: 8 roles, 7 trained marks, `epistemic_certainty`, the candidate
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

## 6. What was run, and what the rule chose

**Code.** Red `d4d56441` (tests only); code, rule and sections 1 to 5 `e03a6a98`, pushed before anything below (111 tests
OK, 0 skipped, lease `f6382a5804`). Corrections to the red tests, said here: one word was miscounted, one check did not
allow an invented sentence that is plain by design, and a fake client always answered ten lines. The code was not
changed for them.

**The long form is unchanged.** The digest of an input in MV-43's form passes as before. The third build, made again in a
scratch folder with the code of `e03a6a98`, is byte-identical: freeze `eaaeecb7…09a98e`, page `a2bf7572…943cdfe` (lease
`2b8624d352`).

**The candidate sections** (lease `617e9f2610`). Each section counts once, at the first reason that applies:

| | Count |
| --- | --- |
| Sections of arXiv in the sample | 165 |
| Too long | 11 |
| A sentence not found in its paragraph | 0 |
| A gap | 77 |
| Under 60 words | 8 |
| Side matter by its heading | 3 |
| No licence | 0 |
| **Pass** | 66 |
| Documents | 25 |
| Sentences to read | 689 |
| Requests a reader | 222 |

**The one new reading,** both readers at the same time on their own cards, `0.00` USD. No request was split or repeated.
Both models were unloaded afterwards (leases `d14bb847d8`, `19d7ca1523`).

| Reader | Jobs | Requests | `hedged`: yes or no | `quantified`: yes or no | Model | Lease |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma` | 222 | 222 | 689 of 689 | 689 of 689 | `c2.gemma-26b` | `52402af820` |
| `qwen` | 222 | 222 | 689 of 689 | 689 of 689 | `c0.qwen3.8-27b-hq` | `2fd54cab12` |

**The steps** (count-only, lease `84431c6cba`; the freeze gave the same). To choose from: 66 sections of 25 documents.

| Words allowed | Sections | Words of text | Labels with an example, of 16 | … with two | Estimate (minutes) | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 to 1,200 | 6 | 1,000 | 16 | 16 | 15.3 | above 13 |
| at most 1,000 | 5 | 734 | 16 | 16 | 13.81 | above 13 |
| at most 800 | 5 | 734 | 16 | 16 | 13.81 | above 13 |
| at most 600 | 4 | 578 | 16 | 14 | 12.89 | taken |

**The examples,** over the 66 sections. "Both readers gave it" counts sentences; "may be an example" also needs
Amendments 2 and 3:

| Label | Both readers gave it | May be an example | In the sections taken | Shown |
| --- | --- | --- | --- | --- |
| `propose_or_recommend` | 17 | 17 | 1 | 1 |
| `state_limitation_or_caveat` | 55 | 50 | 3 | 2 |
| `compare_or_contrast` | 41 | 40 | 4 | 2 |
| `define_or_classify` | 19 | 19 | 3 | 2 |
| `describe_method_or_procedure` | 128 | 119 | 6 | 2 |
| `report_finding_or_observation` | 87 | 80 | 8 | 2 |
| `explain_mechanism_or_cause` | 39 | 39 | 1 | 1 |
| `provide_background_or_context` | 127 | 111 | 2 | 2 |
| `hedged` | 27 | 25 | 2 | 2 |
| `cites_source` | 136 | 123 | 2 | 2 |
| `quantified` | 139 | 129 | 5 | 2 |
| `evaluative` | 47 | 46 | 2 | 2 |
| `comparative_or_contrastive` | 64 | 64 | 2 | 2 |
| `causal_or_explanatory` | 106 | 104 | 7 | 2 |
| `signposting_or_metadiscourse` | 86 | 80 | 6 | 2 |
| `states_own_conclusion` | 98 | 91 | 4 | 2 |

The four sections have 180, 95, 131 and 172 words, of four documents, all with a licence. `epistemic_certainty` and the
dropped `scope_or_limitation` stand by definition only, by the rule.

**Freeze, build and rebuild** (once, lease `d3eada8fce`, `cpu:2`, thread cap 2, clean checkout at `e03a6a98`). Made again
twice in a scratch folder, under hash seeds 1 and 77: every file byte for byte the same. The candidate files, made
again, are the same too. `page_sha256`: `f6f825ada03f9b4b9c8eb8d959a2603a48858ced8c46ddacbf99757f356b4f0b`.

| File, under `/work/embed-write/output/moves/mv124e-r313/` (private) | SHA-256 |
| --- | --- |
| `candidates.jsonl` | `f9dccb9648aa0bad56a5a5c97d2d767de7568c726990ee5cf37c060e3f9e6361` |
| `candidates.json` | `3f6a20f78a8d022b95873198f0c906e3e669c0dc1196dff30e7ef1db3019fc57` |
| `run/two-gemma.jsonl` | `26a4747b93a56492b8d0042bf442a655a355d56e1da3b27ab8738295a61e3055` |
| `run/two-qwen.jsonl` | `5f5719552542e431118845ee96136536e2232be7199b430059e1e2aa4ba41283` |
| `freeze.json` | `1e04672e759312884d14fa96845160da23560f7e57d7bbe5e46eb885aa685da3` |
| `preview-root/pages/scheme-public-r313-e.html` | `84f800b1504ae34234b5140499ddf430f369a5721309f72d8bd9ce34c01b2d6c` |
| `preview-root/pages.json` | `1522fee4a43894b51a289f26fd2aed846d088838c032af263f9f08321db14aad` |
| `key-scheme-public-r313-e-f6f825ada03f.json` | `686a38b07fd16dea821a9bdf146e63bc869d8e7de215b942a605a6b10be87e7c` |
| `look/look.mjs` | `43f2ac42854149dfaa04a60b66b676b2740f3d0522e1259e9b0dcecd7fe1b711` |
| `look/look.json` | `3fc24c60bb009ce2f7e0f2e293c0cac13e372bbf12803af884ea27ac176c139c` |
| `look/pagecheck.py` | `623263c3186d5b27cd92ff3d38bc70d00f8d8b6efbc8d896fd55e37f544aa41f` |
| `look/figures.py` | `2dabbefb5b77fce8fe57868dd29788d1d575420768eb98b6e71ade438a3516ff` |
| `look/scan.py` | `8d63c625b37a8e7cf99ce90536f80478a1e6a7983a28a31e2b6e53ac411519e8` |

## 7. How firm each label is, as the page says it

Agreement of the two local readers, beyond chance. Roles: the second test with its 95 % interval, then the first with its
own. Marks: the latest test first. The candidate: all text, then research papers alone. `epistemic_certainty`: the
share of 333 sentences on which the word list gave the readers' answer.

| Label | The two readers’ kappa, the latest first | Words in the bubble |
| --- | --- | --- |
| `propose_or_recommend` | 0.683, 0.567, 0.786, 0.696, 0.577, 0.775 | Readers agree well enough. |
| `state_limitation_or_caveat` | 0.646, 0.572, 0.709, 0.581, 0.503, 0.663 | Weak in one of two tests. |
| `compare_or_contrast` | 0.586, 0.521, 0.652, 0.621, 0.565, 0.669 | Weak: readers often disagree. |
| `define_or_classify` | 0.644, 0.585, 0.704, 0.606, 0.515, 0.676 | Readers agree well enough. |
| `describe_method_or_procedure` | 0.683, 0.630, 0.731, 0.724, 0.673, 0.775 | Readers agree well enough. |
| `report_finding_or_observation` | 0.632, 0.573, 0.685, 0.656, 0.609, 0.696 | Readers agree well enough. |
| `explain_mechanism_or_cause` | 0.621, 0.569, 0.672, 0.627, 0.571, 0.684 | Readers agree well enough. |
| `provide_background_or_context` | 0.557, 0.501, 0.610, 0.549, 0.489, 0.608 | Weak: readers often disagree. |
| `hedged` | 0.742, 0.793, 0.751 | Readers agree well enough. |
| `epistemic_certainty` | 0.988 | A word list, not a trained mark. |
| `cites_source` | 0.876, 0.887, 0.520, 0.694 | Weak in one of four tests. |
| `quantified` | 0.852, 0.868, 0.801 | Readers agree well enough. |
| `evaluative` | 0.574, 0.597, 0.648, 0.625 | Weak: readers often disagree. |
| `comparative_or_contrastive` | 0.620, 0.598, 0.592, 0.631 | Weak in two of four tests. |
| `causal_or_explanatory` | 0.619, 0.644, 0.714, 0.722 | Readers agree well enough. |
| `signposting_or_metadiscourse` | 0.790, 0.768, 0.778 | Readers agree well enough. |
| `states_own_conclusion` | 0.642, 0.552 | Weak on research papers; one reader says yes far more often. |
| `scope_or_limitation` | 0.442, 0.462, 0.398 | – |

- The candidate's figure on research papers (0.552, 1,797 sentences that both readers answered for all three marks of MV-128)
  is not in MV-128's result file, which has no such group. It was counted from the two journals, by the code and again
  by the check of section 10; the same count over all text gives the stored 0.642.
- `compare_or_contrast` was above the bar in the first test and is below it in the second;
  `state_limitation_or_caveat` the other way round. The full wording of both says that the change is not shown to be
  real.
- `evaluative` is weak by the same rule. `comparative_or_contrastive` and `cites_source` were weak in two and one of four tests.

## 8. The estimate, with its working

| Kind | Words | Seconds at 200 a minute |
| --- | --- | --- |
| Text | 578 | 173.4 |
| Plain definitions, with the words on agreement | 483 | 144.9 |
| Names of labels on all items | 210 | 63.0 |
| Introduction (title, subtitle, meta line) | 134 | 40.2 |
| Answer labels | 118 | 35.4 |
| Sources | 80 | 24.0 |
| Headings and the lines without an example | 38 | 11.4 |
| Questions | 37 | 11.1 |
| **All words shown** | **1,678** | **503.4** |

503.4 seconds of reading and 18 questions at 15 seconds (270.0) are 773.4 seconds = 12.89 minutes.

The top line rounds up: "about 13 minutes". Behind a click: 3,715 words of full wording, not in the estimate; M's boundary
rules make it three times as long as on the short page. A count written apart from the code gives the same number of
words in sight.

## 9. The example rules, checked on the built page (counts only)

By regular expressions of the check's own (`look/pagecheck.py`, private): of the 23 highlighted sentences 0 have a gap,
0 have fewer than 8 words, 0 start without an uppercase letter or an opening quote, 0 lack a stop, 0 are cut at an
abbreviation and 0 follow a cut sentence. Of all 36 sentences, 0 have a gap. 18 questions on 18 labels, the question
always at the first example, at most 2 examples a label. 17 sentences carry 1 label, 5 carry 2 and 1 carries 3. In sight
without a click: 0 of "kappa", "arm", row numbers, reader names, names with underscores and figures such as 0.60;
"trained again" stands once.

## 10. Figures, privacy and secrets

**Figures.** `look/figures.py` (private), written apart from the code that makes the page, reads the result files, the
journals, the freeze and the look itself and compares every figure on the page and in sections 6 to 8, and every hash in
this file, with them: 278 comparisons, 0 mismatches. 79 of them are the figures behind the click. The candidate's
kappa and its shares of yes are counted anew from the two journals.

**Signal gates.** `python -m analysis.signal_gates`: 6 kinds, 6 gates, 0 violations.

**Privacy and secrets.** `look/scan.py` (private) compares every tracked file that this branch changes with the word
6-grams, titles, headings and document ids of both public pools (OOD-01 and MV-127), of all rows of round 1 and of
its private rows, and the page with the private rows. Private sequences, titles and ids: 0 in the files, 0 on the page.
Secrets: 0. What the patterns did find was read one by one and is harmless: the words "secrets" (in this section) and
`max_tokens`, "tokens" per second on the page, one everyday phrase of six words in a docstring that a public paper has
too, and one generic heading of side matter in a test.


## 11. The look in a real browser (D-079, D-080)

Headless Chromium 141.0.7390.37 on a loopback `service.review_server`, port 8797, offline (system fonts), stopped at the end; lease
`d1a9ec68b5` (`cpu:2`, thread cap 2, exit 0). The run before it (lease `2f22bb3858`) passed every check but one, which was the
script's own: it looked for the word "summary" in the top line, which now says "summaries". One earlier submission was
stopped in the queue by this session's time limit for background commands and never started.

| Width | Anchors exact | Items opened | Overlaps (rest, selected, all answered) | Sideways scroll | Full wording opens / closes | Name under the status pill | One click answers | Count | Holds after reload | Console errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 390 | 54/54 | 54/54 (sheet) | n/a | 0 | 18/18, 18/18 (sheet) | 0 | 18/18 | 18 open, then 0 open | yes | 0 |
| 1000 | 54/54 | 54/54 | 0, 0, 0 | 0 | 18/18, 18/18 | 0 | 18/18 | 18 open, then 0 open | yes | 0 |
| 1440 | 54/54 | 54/54 | 0, 0, 0 | 0 | 18/18, 18/18 | 0 | 18/18 | 18 open, then 0 open | yes | 0 |

- The clicks of this look were scripted, so "18/18" does not show what a real tap does at 390 px (sections 14 and 15).
- The 54 items are 18 questions, 18 full wordings, 14 further examples and 4 sources. At rest no full wording is in sight.
- The candidate is titled "Candidate mark", has the answers "Leave out" and "Add", and nothing is preselected. There is
  no button that keeps all.
- The synthetic answers are removed; the preview root holds `pages.json` and `pages/`. 33 screenshots in `look/shots/`
  (`{1440,1000,390}-{top,first-selected,first-wording-selected,again-selected,source-selected,middle-selected,`
  `certainty-wording-selected,candidate-selected,only-selected,dropped-selected,all-answered}.png`).

## 12. Read once as the expert would: what still reads badly

An LLM's reading, after the freeze; nothing was changed for it.

1. **`provide_background_or_context` is shown badly.** Both examples refer to other sections of the paper; neither
   gives earlier literature or a setting, which is what the definition starts with. It is also the label with the
   lowest agreement. A reader may judge it by its examples and not by its definition. The rule counts examples and not how typical they are.
2. **Some examples are arguable.** Both of `define_or_classify` say what a kind of proof does, not what a term means.
   One of the candidate `states_own_conclusion` is close to a plain finding. One of `hedged` rests on "approximate".
   One of `evaluative` rests on a technical term ("tractable").
3. **The first paragraph is crowded:** 12 of the 30 examples and 8 of the 18 questions stand in it, so its bubbles are
   folded most of the time and stand lower than their lines.
4. **The text is technical,** from four unrelated papers on computing, trading and mathematics, and two of the sections
   lean on terms that their papers defined earlier.
5. **The plain sentences are dense.** To lose no condition, six of them use all 25 words. "Outside scene-setting or
   mere signposting" (background) is the hardest to read.
6. **The words on agreement stand at the end of the definition's paragraph,** in the same type, before the question. They
   are easy to miss. "Weak in two of four tests" does not say whether that is good or bad enough to act on.
7. **The top line is dense,** six entries in one grey run; some readers will skip it, and it holds the only statement that
   agreement is not correctness.
8. **The full wording is long** (up to 1,455 px high at 1440 px) and is written for a language model: capitals, arrows,
   names with underscores. It is shown word for word because it is the text to be frozen.
9. **A trace of the conversion:** one paragraph ends in a stray note number. It is in no example.

## 13. Residuals

1. **D-151 is applied** (section 14). It was recorded on `main` after this lane's base, so the first build still asked all 18
   questions and is not shown. The second build shows `provide_background_or_context` and `compare_or_contrast` as
   accepted and asks 16; the page that stands is the one of section 15, which asks the same 16.
2. **12.89 of 13 minutes:** there is no room for more words in sight. The text is 578 words, the last step of the rule.
3. **Firm words are counts against one bar.** "Weak in one of four tests" for `cites_source` comes from one private set (0.520);
   the two latest tests give 0.876 and 0.887. The tests differ in text, so a later one is no better measurement of the same thing.
   `hedged`, `quantified` and `signposting_or_metadiscourse` have three tests and the other marks four.
4. **The new reading of `hedged` and `quantified`** was used for examples only. No agreement was computed from it.
5. **The packet's sentence** that the present models were trained on an earlier wording is true of the roles and of
   `epistemic_certainty`, not of the other marks; the page says "an earlier wording of the roles".
6. **Template,** as in PR #1663: at 390 px the full wording stands in the same sheet under the question; "Item n of 54" steps
   through every item, not the 18 questions; the menu calls full wordings "sources"; with a tall full wording open,
   bubbles that are not selected stand lower than their lines. The count in the top line is right.
   At 390 px three questions lose the first real tap (section 15).
7. **The 15 seconds a question and 200 words a minute** are the ruling's figures, not measured on a reader.
8. **Attribution:** title, address and licence, no authors (the manifest has none).
9. **Web fonts** were not seen (offline look).

seen: private `/work/embed-write/output/moves/mv124e-r313/freeze.json`,
`…/preview-root/pages/scheme-public-r313-e.html`, `…/look/look.json`.

## 14. Planner Amendment 1 (D-151): two roles accepted, 16 questions

Applied once on the same branch, after the first build was looked at and before the D-023 audit. Red `fba4ebbe` (tests
only), code and the amendment's rule `cffdff27`, pushed before the page was made again. `FINAL_RULE` is unchanged, word
for word (a test holds its hash); the new constant `FINAL_AMENDMENT_1` stands beside it in the freeze.

**What changed on the page**

1. **Accepted roles.** `provide_background_or_context` and `compare_or_contrast` are shown with highlight, plain sentence,
   "Weak: readers often disagree." and the full wording, and say "Accepted on 19 December 2026." They ask nothing and
   offer no answers. The template needs no change for the optional note: it has a kind of item that is decided from the
   start, with a note field and no answers. A note on it does not move the open count.
2. **16 questions.** All 18 labels are shown; the count starts at "16 open". The line under the title says "18 labels (2
   already accepted; 16 ask one question each)".
3. **Agreement has its own line,** named "Agreement", between the plain sentence and the line "Question" (or "Decision"), in
   17 bubbles; the dropped mark has none, as before. These are the template's own `fields`, unchanged. It sets their values
   in a small typewriter face.
4. **Background's examples.** After the rebuild the second example only points to other sections; the first names a section but states a requirement of the paper's own construction.
   The bubble says: "Neither example is typical; the role is mainly earlier work and setting." (12 words; corrected by
   Amendment 2, the page of this section still calls both examples signposting, in 13 words). The code decides by a
   pattern (both examples name a numbered or lettered section, appendix, table, figure or equation), which cannot see what
   a sentence does. This lane read both sentences and wrongly confirmed it; the audit found the fault. No example was swapped.
5. **No choice by hand and no new reading.** The candidate files, made again, are byte for byte those of section 6, and the
   two journals of `hedged` and `quantified` were copied unchanged. `states_own_conclusion` stays a candidate with its question.

**The steps,** computed again with 16 questions. No other step fits 13 minutes, so the rule takes the same one, with the same
four sections and the same examples; the counts of labels in section 6 hold.

| Words allowed | Sections | Words of text | Labels with an example, of 16 | … with two | Estimate (minutes) | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 to 1,200 | 6 | 1,000 | 16 | 16 | 14.98 | above 13 |
| at most 1,000 | 5 | 734 | 16 | 16 | 13.55 | above 13 |
| at most 800 | 5 | 734 | 16 | 16 | 13.55 | above 13 |
| at most 600 | 4 | 578 | 16 | 14 | 12.63 | taken |

The words this amendment adds did not decide that: without the names of the lines (35 words), the words in brackets under the title (8)
and the sentence on background's examples (13) the step of 734 words would still take about 13.3 minutes.

**The estimate, with its working**

| Kind | Words | Seconds at 200 a minute |
| --- | --- | --- |
| Text | 578 | 173.4 |
| Plain definitions, with the words on agreement and the names of the lines | 541 | 162.3 |
| Names of labels on all items | 210 | 63.0 |
| Introduction (title, subtitle, meta line) | 142 | 42.6 |
| Answer labels | 104 | 31.2 |
| Sources | 80 | 24.0 |
| Headings and the lines without an example | 38 | 11.4 |
| Questions | 33 | 9.9 |
| **All words shown** | **1,726** | **517.8** |

517.8 seconds of reading and 16 questions at 15 seconds (240.0) are 757.8 seconds = 12.63 minutes. The top line says "about 13
minutes". A count written apart from the code gives the same number of words.

**Freeze, build and rebuild** (lease `4ac1108216`, clean checkout at `cffdff27`): made again twice in a scratch folder under
hash seeds 1 and 77, every file byte for byte the same. The third build, made again with this code, is still
byte-identical in freeze and page (lease `896012ca9f`). Targeted tests at `cffdff27`'s code: 117 run, 0 failed, 0 skipped
(lease `b610927855`). `page_sha256`: `a70a9d45b771ba0b9b91c016bb4ad239a33c1bf91ea70df637140bae59eb61df`.

| File, under `/work/embed-write/output/moves/` (private) | SHA-256 |
| --- | --- |
| `mv124f-r313/candidates.jsonl` | `f9dccb9648aa0bad56a5a5c97d2d767de7568c726990ee5cf37c060e3f9e6361` |
| `mv124f-r313/candidates.json` | `3f6a20f78a8d022b95873198f0c906e3e669c0dc1196dff30e7ef1db3019fc57` |
| `mv124f-r313/run/two-gemma.jsonl` | `26a4747b93a56492b8d0042bf442a655a355d56e1da3b27ab8738295a61e3055` |
| `mv124f-r313/run/two-qwen.jsonl` | `5f5719552542e431118845ee96136536e2232be7199b430059e1e2aa4ba41283` |
| `mv124f-r313/freeze.json` | `133b79041d526a7cf8fd2573538232c60e744eb48ad75bab0dc7f9700bb56f06` |
| `mv124f-r313/preview-root/pages/scheme-public-r313-f.html` | `cc88f12c245d7a5305d704763fd3841021a1a94c9b72b249f1791e04fffb9e8c` |
| `mv124f-r313/preview-root/pages.json` | `e399dfa27fcc5a6fc3195c079757a855dd4f65cabee9b5a3e82d46d53217fcd9` |
| `mv124f-r313/key-scheme-public-r313-f-a70a9d45b771.json` | `9c018e5cbbbd7ee6d2f2387e11943873adaf5afb88d8ef31e3df8b71c3f1e091` |
| `mv124f-r313/look/look.mjs` | `69ee20b76d30ce023af4f168d6a55f3c141f9e67cabcf83c60c0b86eb4b0043f` |
| `mv124f-r313/look/look.json` | `5c9113a6b66892f2506c23c4c86d3cd14d03c004e7870a92c578bab4bf5b15dc` |
| `mv124f-r313/look/pagecheck.py` | `8a10eb4d347f8b49bb0b7e3fc3a3ffbb4741de8e96cd240f183cc55a7cf6043d` |
| `mv124f-r313/look/figures.py` | `904f6bdb307d4d1a68dd5f57d484831ca739b91f2724b7b3309a501ae4a43157` |
| `mv124f-r313/look/scan.py` | `a194ceb13ab0fd2e564acc52578b1704a789e2acee7f4f12b3e04f19f7eaa71e` |

**The look** (headless Chromium 141.0.7390.37, offline, port 8797, stopped at the end; lease `cdce04d855`):

| Width | Anchors exact | Items opened | Overlaps (rest, selected, all answered) | Sideways scroll | Full wording opens, closes | Accepted roles right | Agreement on its own line | One click answers | Count | Holds after reload | Console errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 390 | 54/54 | 54/54 | n/a | 0 | 18/18, 18/18 | 2/2 | 17/17 | 16/16 | 16 open, then 0 open | yes | 0 |
| 1000 | 54/54 | 54/54 | 0, 0, 0 | 0 | 18/18, 18/18 | 2/2 | 17/17 | 16/16 | 16 open, then 0 open | yes | 0 |
| 1440 | 54/54 | 54/54 | 0, 0, 0 | 0 | 18/18, 18/18 | 2/2 | 17/17 | 16/16 | 16 open, then 0 open | yes | 0 |

The clicks were scripted. With real taps at 390 px, q002, q006 and q010 lose the first tap (a fault of the shared template).
So "16/16" at 390 px is a figure of scripted clicks and not of taps; section 15 has the look with real input.

"Right" means: highlighted, "Decided", no answers, the date, a note field. The run before it (lease `5166427f45`) failed on one
check of the script's own, which expected nothing to be decided at first sight; every other check had passed. The
synthetic answers are removed; 39 screenshots are in `mv124f-r313/look/shots/`.

**Figures, gates, privacy** (lease `7ef711061a`). `look/figures.py` compares every figure on the new page, in sections 6 and 7 and in
this section, and every hash in this file, with the stored results, the freeze and the look: 376 comparisons, 0
mismatches. 18 of them hold each label against the first build: nothing but the two roles' question, date and the one
sentence differs. `analysis.signal_gates`: 0 violations. The page rules of section 9 hold as there; "18 questions" and a
bar of 0.50 stand nowhere on the page. Privacy scan of the tracked files this branch changes against `main`, and of the page:
0 private sequences, titles or ids, 0 secrets. What its patterns did find was read one by one: the same harmless words as in
section 10.

**What still reads badly** (an LLM's reading of the screenshots; nothing was changed for it). Points 2 to 5, 7, 8 and 9 of section 12
stand. Point 1 is now said openly on the page but not cured, and point 6 is met except for its last sentence. New:

- The first screen says "2 already accepted" and, three lines below, "no person has confirmed any label". Both are true, since the
  operator accepted two roles and nobody has checked a label on a sentence, but together they read like a contradiction.
- The template removes the tint of a sentence whose only question is decided. Background's first example therefore has a
  green double underline and no tint until it is selected.
- "Question: Keep it?" in the small typewriter face is quieter than it was in the running text.

seen: private `/work/embed-write/output/moves/mv124f-r313/freeze.json`,
`…/preview-root/pages/scheme-public-r313-f.html`, `…/look/look.json`.

## 15. Planner Amendment 2 (the audit of the second build): words on the page, and a look with real input

Applied once on the same branch, after the D-023 audit of head `11920da9` (needs-fix: 0 blocking, 3 material, 3 minor; its rules,
figures, rebuild and sources held). Red `72a6b0c4` (tests only: 119 run, 5 failures, 1 error, lease `a0e5afb888`), code
`ec4dd560` (119 run, 0 failed, 0 skipped, lease `74cb168ea3`), pushed before the page was made. `FINAL_RULE` and
`FINAL_AMENDMENT_1` are unchanged, word for word (a test holds their hashes); `FINAL_AMENDMENT_2` stands beside them in the freeze.

**What changed on the page**

1. **Background (M1).** Its bubble says "Neither example is typical; the role is mainly earlier work and setting." (12 words), and
   its plain sentence "general scene-setting" where "outside scene-setting" could be read as "except scene-setting". The
   premise was checked: the new sentence says nothing that M's wording does not say. M names prior literature, historical
   or regulatory setting, "pure scene-setting BEFORE/OUTSIDE the present investigation" and document signposting, and its
   rule against `other` takes any sentence introducing a topic. That the scene lies outside the work is no longer said by
   a word of its own, but by "never this work’s findings or methods". M's own wording is not touched.
2. **Examples (M2).** The top line says that some examples fit badly, so the definition is to be judged. No example was swapped.
3. **The first screen (m1)** says "LLM-built; no person has checked a label on a sentence". The planner confirmed this
   departure from the row's standing words, which contradict "2 already accepted" since D-151.
4. **Time (m2):** "about 13 minutes, full wordings not counted". The number still comes from the estimate. The long form, which
   gives no estimate, is unchanged.
5. **`hedged` (m3)** ends with: such as “may”, “likely” or “approximately”. All three stand in the full wording; the sentence
   still has 17 words.

Compared with the second build, only the plain sentence and the added sentence of background, the plain sentence of `hedged`, and
"Labels", "Time" and "Examples" of the top line differ. Sections, examples, steps, label counts and inputs are the same. The candidate
files, made again, are byte for byte those of section 6, the two journals were copied unchanged, and no model read anything.

**The steps,** computed again. The rule takes the same one.

| Words allowed | Sections | Words of text | Labels with an example, of 16 | … with two | Estimate (minutes) | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 to 1,200 | 6 | 1,000 | 16 | 16 | 15.05 | above 13 |
| at most 1,000 | 5 | 734 | 16 | 16 | 13.62 | above 13 |
| at most 800 | 5 | 734 | 16 | 16 | 13.62 | above 13 |
| at most 600 | 4 | 578 | 16 | 14 | 12.7 | taken |

**The estimate, with its working**

| Kind | Words | Seconds at 200 a minute |
| --- | --- | --- |
| Text | 578 | 173.4 |
| Plain definitions, with the words on agreement and the names of the lines | 540 | 162.0 |
| Names of labels on all items | 210 | 63.0 |
| Introduction (title, subtitle, meta line) | 157 | 47.1 |
| Answer labels | 104 | 31.2 |
| Sources | 80 | 24.0 |
| Headings and the lines without an example | 38 | 11.4 |
| Questions | 33 | 9.9 |
| **All words shown** | **1,740** | **522.0** |

522.0 seconds of reading and 16 questions at 15 seconds (240.0) are 762.0 seconds = 12.70 minutes, as
the audit's trial gave. The 3,715 words of full wording are not in it. A count written apart from the code gives the same number of words.

**Freeze, build and rebuild** (lease `7e93cfb2e4`, clean checkout at `ec4dd560`): made again twice in a scratch folder under hash
seeds 1 and 77, every file byte for byte the same. The third build, made again with this code, is still byte-identical in
freeze and page (lease `5dc45b4805`). `page_sha256`: `fe2f2a23a63a0270074562c44a13c3dbe0571593e7b1fc78763f992676768911`.

| File, under `/work/embed-write/output/moves/` (private) | SHA-256 |
| --- | --- |
| `mv124g-r313/candidates.jsonl` | `f9dccb9648aa0bad56a5a5c97d2d767de7568c726990ee5cf37c060e3f9e6361` |
| `mv124g-r313/candidates.json` | `3f6a20f78a8d022b95873198f0c906e3e669c0dc1196dff30e7ef1db3019fc57` |
| `mv124g-r313/run/two-gemma.jsonl` | `26a4747b93a56492b8d0042bf442a655a355d56e1da3b27ab8738295a61e3055` |
| `mv124g-r313/run/two-qwen.jsonl` | `5f5719552542e431118845ee96136536e2232be7199b430059e1e2aa4ba41283` |
| `mv124g-r313/freeze.json` | `e4f592f3b5ca958bbb2ebc98150c0d5108c0b41088656f0d75fb16518a6c9ed5` |
| `mv124g-r313/preview-root/pages/scheme-public-r313-g.html` | `afc64294420ef556f42a8738e61972b45bcd66bc61a1a5b36a00acca7320cbc0` |
| `mv124g-r313/preview-root/pages.json` | `551ff89c2c8cc7e74e33f8a4c625d063bce6bc1c71f1d0847a9042ab3de46543` |
| `mv124g-r313/key-scheme-public-r313-g-fe2f2a23a63a.json` | `9b14d6f03d449fce0ce09d08d7fae9b18ceb1db676ec9cebfaf2314849d0f03a` |
| `mv124g-r313/look/look.mjs` | `85248b7b1e4c6e7c06317b1e831117319962960286e3ae390ec9ab4129b1e72f` |
| `mv124g-r313/look/look.json` | `9258384b987ce62695f5213e9fabf24e277e307f831fdd97dc5c1dadcbd622bc` |
| `mv124g-r313/look/pagecheck.py` | `7d7eb6c6b9ad7c2a4bd6496848b626efedfaf00c4c77946fcea720b089244b0d` |
| `mv124g-r313/look/figures.py` | `f1bc437f4c822dd8601f858474bec188faeb872df4528c84b42bf218aad87ded` |
| `mv124g-r313/look/scan.py` | `74d58ee4e06b93b38feee63e59e9c184aed45834cd54e53c7f86da4b913325e8` |

**The look, with the browser's own input** (headless Chromium 141.0.7390.37, offline, port 8797, stopped at the end; lease
`d160410e11`): the mouse at 1440 and 1000 px, touch at 390 px, the Escape key. Every item was selected, every wording opened
and closed and every answer given this way (541 presses). While the answers were given, the page counted the
mouse and click events that did not come from the browser's input: 0. Scripted are only scrolling a thing into view and reading the page.

| Width | Anchors exact | Items opened | Overlaps (rest, selected, all answered) | Sideways scroll | Full wording opens, closes | Accepted roles right | Agreement on its own line | Answers saved by one real click or tap | Count | Holds after reload | Console errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 390 | 54/54 | 54/54 | n/a | 0 | 18/18, 18/18 | 2/2 | 17/17 | 13/16 (q002, q006, q010 lost) | 16 open, then 0 open | yes | 0 |
| 1000 | 54/54 | 54/54 | 0, 0, 0 | 0 | 18/18, 18/18 | 2/2 | 17/17 | 16/16 | 16 open, then 0 open | yes | 0 |
| 1440 | 54/54 | 54/54 | 0, 0, 0 | 0 | 18/18, 18/18 | 2/2 | 17/17 | 16/16 | 16 open, then 0 open | yes | 0 |

- **At 390 px one real tap saves 13 of 16 answers.** `q002`, `q006` and `q010` lose it: they stand second on a sentence they
  share with another label, and the sheet is rebuilt before the click arrives. These are the audit's three and no more. The lost tap saved
  nothing and changed no other answer; a second tap, aimed anew at the same answer, saved it each time. Aimed at
  the same place instead, it can save another answer, as the audit saw: the sheet has moved.
- The fault is in the operator's shared template, which was not changed, copied or worked round. **The page is offered for a
  computer, in a window at least 1000 px wide, until the template is mended.** Below 761 px the template uses the phone layout
  there too, and the same three answers are lost.
- The count "0 open" at 390 px is after these second taps. Every answer saved was read back from the server.
- The synthetic answers are removed; 41 screenshots are in `mv124g-r313/look/shots/`.

**Figures, gates, privacy.** `look/figures.py` compares every figure on the new page, in sections 6 and 7, in the step table of
section 14 and in this section, the 18 plain sentences of section 3 and every hash in this file with the stored results, the freezes and the look:
431 comparisons, 0 mismatches. `analysis.signal_gates`: 0 violations. The page rules of section 9 hold as there, with 16 questions. Privacy scan of
the tracked files this branch changes against `main`, and of the page: 0 private sequences, titles or ids, 0 secrets. What its
patterns did find was read one by one: the same harmless words as in sections 10 and 14.

**What still reads badly** (an LLM's reading of the screenshots; nothing was changed for it):

- The top line grew from 142 to 157 words, title and subtitle included. It now holds two things a reader must not miss, that examples may
  fit badly and that agreement is not correctness, in the middle of a dense grey run.
- "Neither example is typical" is milder than the audit's reading, which holds the first example's label to be wrong.
- "Neither example is typical" follows the definition in the same paragraph and type.
- The rest of section 12 (points 2 to 4 and 7 to 9, and point 5 without its last sentence) and the last two points of section 14 stand.

seen: private `/work/embed-write/output/moves/mv124g-r313/freeze.json`,
`…/preview-root/pages/scheme-public-r313-g.html`, `…/look/look.json`.
