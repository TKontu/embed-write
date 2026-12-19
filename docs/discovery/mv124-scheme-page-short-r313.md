# MV-124 · The short scheme page: at most 15 minutes for the whole task

Lane R313/A586 (2026-12-19; Claude Code, Claude Opus 5.5, D-120, D-127), row MV-124 of `docs/todo-09-corpus.md`,
decisions D-130 (the ruling: the page may be shown, and reading and answering together take at most 15 minutes;
recorded on `main` after this lane's base), D-121, D-100, D-079, D-080, D-124 item 3, D-125 items 1 and 3, D-023,
D-034, I9. Base `6c058e25`. The three earlier builds are in `docs/discovery/mv124-scheme-page-public-r313.md`; they
are not shown, and their folders are not touched.

Everything here is LLM-built; no person has confirmed any label. This file holds rules, parameters, counts and
hashes only: no sentence, heading, title or document id of the pool is quoted. The page is a private preview and is
linked nowhere. An independent D-023 audit and the loop manager's look come before anyone else gets it.

**Order.** Sections 1 to 4 were committed together with the code, before any count, grid, freeze or build of this
page ran and before this lane read any text of the pool or any page of the earlier builds. What the lane knew when it
wrote them: the packet, the tracked record of the three builds (its counts by section and label included), the audit
of the third build, the code and its tests, and, of the private folders, file names and two
scripts (the look and the privacy scan).

## 1. How the sections and the examples are chosen

The rule is the constant `SHORT_RULE` of `service/scheme_inputs.py`; the packet fixed it, and the readings marked
(lane) are this lane's.

- **May be taken:** whole sections of the arXiv group that pass the first rule (`PUBLIC_RULE`) and Amendment 2 as they
  stand, and that hold at least one sentence that may be an example under the rule and Amendments 2 and 3 (lane: a
  section without one would only fill up words). At most one section of a document.
- **Words:** 1,000 to 1,200 in all, counted on the sections' paragraphs as the page shows them. If no set has that
  many, the lane returns a blocked result.
- **Choice:** the set that shows the most labels with at least one example; then the most labels with at least two;
  then the fewest words; then the seeded order, seed `124015`. Seeded order (lane): the sections, sorted by document
  and section, are permuted once by the seed; of two equal sets the one wins that holds the earliest section in which
  they differ.
- **Search: exhaustive.** `best_set` goes through the documents one by one and keeps every reachable combination of
  words, labels shown once and labels shown twice; of the sets that agree in all three it carries on the one that
  wins the seeded order. That loses no better set. A test compares it with a plain enumeration on 180 invented cases.
  No greedy order is used.
- **Examples:** the example rule is unchanged (both teachers and the stored MV-84 prediction agree). The seeded draw
  keeps at most 2 a label. A label without one is shown by its definition only; `epistemic_certainty` always is.
- **If the page takes longer than 13 minutes** by the estimate of section 2, the next set is chosen by the same rule
  among the sets of at most 1,000 words, then 800, then 600 (lane: these have no lower bound, since the aim is then a
  shorter page). Every step tried is recorded. Above 13 minutes at 600 words the freeze refuses.

## 2. The time estimate

`service/review_scheme.py`, `estimate`: every word that stands on the page without the click that opens the full
wording, at 200 a minute, plus 15 seconds for each of the 17 questions. `build` refuses above 13 minutes.

- **Counted, each place once:** title, subtitle and meta line; the text; the headings and the two lines that stand for
  labels without an example; the source of each section (title, address, licence, note); the names on all items; the
  plain definitions; the questions; the answer labels, again in every bubble.
- **Not counted:** the full wording, which is behind a click, and the template's own controls (status word, kind word,
  the placeholder of the comment field, the top line, which repeats the title and the meta line).
- The estimate is on the safe side in one way: the template folds bubbles that are not selected, so fewer words than
  these are in sight at any moment.

## 3. What the page asks

- **17 labels, one question each:** 8 roles, 8 marks, and the dropped `scope_or_limitation`. The question stands at the
  label's first example. A second example shows "Again" and the name, and asks nothing. Answers: the builder's five
  ("Keep", "Rename", "Merge with another", "Split", "Drop"); for the dropped one "Leave dropped" and "Keep". One click
  answers; a comment is optional; there is no button that keeps all.
- **Plain sentence and full wording:** the bubble holds one plain sentence (section 4) and the question. The full
  definition, the test against the nearest neighbour and the note are an item of the left margin on the same sentence,
  "Full wording: …", which the template folds to its title.
- **A sentence of the packet that is not true of every label (D-125 item 1).** The page was to say that the full
  wording is what the model was trained on. For `epistemic_certainty` it is not: 4,836 of its 6,037 training sentences
  were read under one older definition and 1,201 under another
  (`docs/discovery/d119-mv122-production-checkpoint-results-r313.md`), and none under the wording shown. So the page
  says it once and adds "one label differs, as its full wording says"; the note there says what happened. The note
  also no longer says "a newer definition" (audit finding m5).
- **Names** stand with spaces for underscores, so that the template can break a long one before the status pill (audit
  finding m2). The exact name stands in the full wording. The template is not changed.

## 4. The 17 plain sentences beside the full wording

These are the project's own text (`PLAIN` in `service/scheme_inputs.py`), at most 25 words each. A test holds the
count, the length and that each is one sentence. Whether each is true to its full wording is a reading, which the
audit should repeat.

| Label | Plain sentence (words) | Full definition |
| --- | --- | --- |
| role `propose_or_recommend` | Recommends an action, policy, design choice, setting, change in operation or direction for future work. (15) | Recommends an action, policy, design choice, parameter setting, operational change, or direction for future work. |
| role `state_limitation_or_caveat` | States a limit, caveat, weakness, failure or missing data of an analysis, system, method or claim, even if it mentions a cause or background. (24) | States a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of an analysis, system, method, or claim — even if it mentions a cause or background factor. |
| role `compare_or_contrast` | Explicitly compares, contrasts or challenges two or more methods, groups, conditions, baselines, views, or earlier claims or findings. (18) | Explicitly compares, contrasts, or challenges two or more methods, groups, conditions, baselines, alternative views, or prior claims/findings. |
| role `define_or_classify` | Formally defines a technical term, concept, variable or metric, or sorts items into named classes, without claiming what causes what. (20) | Formally defines a technical term, concept, variable, or metric, or classifies items into named categories, types, or taxonomic tiers — without asserting a causal mechanism. |
| role `describe_method_or_procedure` | Describes how this study, or a cited one, collected data, sampled, filtered, modelled, set up instruments, applied criteria or ran tests; never general background. (24) | Describes how THIS report, study, or author (or a cited study's protocol) collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests — never general domain background. |
| role `report_finding_or_observation` | Reports what this study, or cited empirical work, measured, observed, inspected, recorded or estimated, including baseline facts and current measurements of its subject. (23) | Reports what THIS report, study, or author (or cited empirical work) measured, observed, inspected, recorded, or estimated — including baseline facts and current case measurements of the investigated subject. |
| role `explain_mechanism_or_cause` | Explicitly explains why or how something happens by stating the cause or mechanism; never a bare finding, a definition or a limitation of the study. (25) | Explicitly explains why or how a phenomenon, system behavior, or result occurs via a stated causal or mechanistic link (how/why X produces, drives, or governs Y) — never a bare finding, taxonomic definition, or study limitation. |
| role `provide_background_or_context` | Gives earlier literature, historical or regulatory setting, scene-setting outside this study, or document signposting; never the study's own findings or methods, mechanisms, or limitations. (24) | Strictly reserved for external prior literature, historical or regulatory setting, pure scene-setting BEFORE/OUTSIDE the present investigation, or document signposting — never own findings, own methods, system mechanisms, or limitations. |
| mark `hedged` | Softens a claim with an explicit word of uncertainty or possibility, such as “may”, “likely” or “suggests”. (17) | Contains an explicit epistemic, uncertainty, or possibility marker ("may", "might", "could", "likely", "appears", "suggests", "approximately", "tentatively", "uncertain") that modifies a claim. |
| mark `epistemic_certainty` | Adds an explicit word of certainty, such as “undoubtedly” or “conclusively”, that commits the author to a claim's truth more strongly than a plain statement. (25) | Contains an explicit lexical amplifier of authorial truth-conviction or conclusive evidential certainty ("conclusively", "undoubtedly", "unmistakably", "indisputably", "irrefutably", "beyond doubt", "without doubt", "definitively", "strongly confirms", or epistemic-evidential "clearly demonstrates / establishes / confirms / proves") that raises commitment to a proposition's truth strictly above a plain unhedged declarative assertion. |
| mark `cites_source` | Credits a claim, method, dataset or finding to an outside source: a citation, reference number, named author or organisation, or named earlier study. (23) | Explicitly attributes a claim, method, dataset, or finding to an external source via an in-text citation, reference bracket, named author/organization, or named prior study. |
| mark `quantified` | States a real quantity, such as a measurement, count, percentage, statistic or parameter, but not bare years, citation numbers or section, table and figure numbers. (25) | States a substantive quantity, measurement, count, percentage, statistical value, or numeric parameter (excluding bare calendar years, citation numbers, and section/table/figure labels). |
| mark `evaluative` | Judges the value, quality, desirability, adequacy or importance of a method, result, problem or thing, with words such as “effective”, “poor” or “critical”. (23) | Expresses a value, quality, desirability, adequacy, or importance judgment about a method, result, problem, or entity (e.g., "effective", "superior", "poor", "critical", "promising", "inadequate", "robust", "useful"). |
| mark `comparative_or_contrastive` | Explicitly compares or contrasts at least two named things, conditions, periods, groups or baselines, with words such as “higher than” or “whereas”. (22) | Contains an explicit comparison or contrast between at least two named entities, conditions, periods, groups, or baselines ("higher than", "compared with", "whereas", "in contrast to", "differs from", "unlike", "exceeds"). |
| mark `causal_or_explanatory` | Explicitly states a cause and its effect, a mechanism, or a reason and its consequence, with words such as “because” or “leads to”. (23) | Explicitly asserts a cause-effect, mechanism, or reason-consequence relation (e.g., "because", "due to", "leads to", "causes", "driven by", "results in", "therefore", "by reducing"). |
| mark `signposting_or_metadiscourse` | Refers explicitly to the document itself: its structure, sections, tables, figures, equations or line of argument, as in “we next examine”. (21) | Refers explicitly to the document's own structure, sections, tables, figures, equations, or argument progression (e.g., "in Section 3", "as shown in Table 2", "we next examine", "this paper investigates"). |
| mark `scope_or_limitation` | Sets an explicit limit or caveat on where a claim, model or analysis holds or what it covers, as in “only applies to”. (23) | Contains an explicit boundary, caveat, or applicability restriction limiting the validity or coverage of a claim, model, or analysis ("only applies to", "limited to", "does not cover", "caveat", "cannot be generalized", "excluding", "within the range of"). |
