# Proposal C3 draft 9: genre-neutral definitions and calibration labels (R310/A5, RS-08): counts only

LLM-built by the executor (Claude). This is not expert judgment, and no person has checked any
label. The draft, the label files, the work scripts, the notes and the rehearsal page are private
and gitignored, under `output/proposal-c3/draft-9/`, `output/proposal-c3/draft-9-work/`,
`output/epistemic-corpus/calibration-r310/` and `output/calibration-rehearsal-r310/root-a5/`. This
file holds class names, rule-level wording and counts only.

Draft 9 is draft 8 with every reader-facing rule text reworded so it reads the same for any kind of
document (D-025). The classes are the same 5 plus other, with the same ids and names, the same
question order and the same tie-breaks. All 24 examples are unchanged. No agreement was measured on
any draw other than the 30 calibration sentences, and the file's agreement figures were not
measured again.

## What was reworded (rule level; no rule changed)

28 texts changed: the page description, the other definition, decision steps 0 to 5, and on the
cards the definition, question, near-miss reason and differs-from lines, as follows.

| Report-specific wording (draft 8) | Neutral wording (draft 9) | Where |
| --- | --- | --- |
| the report, this report, the report's own authors | the document, the document's own author or authors | other definition, question 0, prescription (definition, question, near-miss reason), statement (definition, differs from reasoning and prescription), decision steps |
| the investigators, the investigating body, its earlier reports | the authors (steps "carried out by or for the authors as part of their own work"); "the same authors' separate, earlier publications" | prescription differs from fact, statement (definition, question), reasoning test, fact (question, differs from statement and reasoning) |
| during the accident, during the events, the course of events | in the case at hand, as part of what happened | statement differs from fact, statement near-miss reason, reasoning near-miss reason and test, fact definition and question |
| a particular aircraft | a particular object (one vehicle, machine, building or sample) | fact definition, question, differs from description; description definition and differs from fact |
| this case, this organisation | the particular case at hand (an event, study or object in it), an organisation in it | reasoning question |
| a witness (source list) | a person | statement question |
| agency names in example phrases, an aircraft type, "recorder data", "refining process" | "we conclude", "the authors found", "model X", "logged data", "a kind of process" | statement differs from reasoning and from fact, description definition, fact near-miss reason |

The page description no longer describes the 8 accident reports. It now says what the five classes
sort in any document and points to the evidence notes. The warning about accident reports is gone.
`_evidence` (method, reliability basis, the 5 per-class basis texts) keeps every figure. It now
says that all agreement figures were measured on accident-report sentences under earlier wording
and were not measured again after this rewording. Its only use of "expert" is "Not expert
judgment". `display_name` and the `genre` id were not in the packet's field list and are unchanged
(residual).

## Term check, examples, rules

- Term check over the 40 rule texts: 3 hits (accident, investigation, reports). All 3 are in one
  line on the general description card: "the examples on these cards come from accident
  investigation reports". That line introduces the examples and is not a rule; it is listed as
  such in the private notes. The labellers' rendered text outside the examples has the same 3
  hits in the same line. Unexplained hits: 0. The examples are counted separately: 17 hits in 24
  examples.
- Examples: 24 kept, 0 replaced. The corpus behind `proposal_check` provenance holds only accident
  reports, so no example from another kind of document could carry provenance.
- Rule fields the operator reads, found word for word in the labellers' rendered text: 57 of 57.
  Class ids, names, `_procedure` order, examples and differs-from targets are identical to draft 8
  (scripted comparison).
- `proposal_check --max-share 0.50`: exit 0. Provenance exact 24 of 24, diversity, leakage and
  length pass, largest share 0.465 (fact), other 0.083. `service.genre.load_genre` loads the file.
- Freeze: the frozen core hash (cards, steps, description, legend) equals the final file's core
  hash. The final file only adds `_evidence` and `_supersedes`, the same way draft 8 did.

## Re-read (fresh subagents through the Agent tool, draft 8 and draft 9 side by side)

| Pass | Material | Minor | Fixed | Left open |
| --- | --- | --- | --- | --- |
| 1 | 4 (2 root causes) | 8 | both roots and 2 minor | 6 minor; 2 of them would widen prescription, which is a rule change |
| 2 | 5 | 10 | 2 material and 3 minor (wording), not re-read because of the 2-pass limit | 3 material that need a rule decision; 7 minor |

Open for the operator (rule decisions, not wording):
1. A manual's or a standard's own instructions to the reader fall outside prescription, because
   procedure steps are excluded there, and outside fact.
2. A standard's own requirements may read as statement under "what documents and rules say".
3. An argued general finding in a research paper falls to general description, not reasoning.

The standing-arrangement convention on the description card is unchanged and still open for the
operator.

## Calibration labels (after the final freeze; labelled once, no re-tuning)

The 30 items were copied byte-identical from `calibration-r309`. One rendered instruction text
served all three labellers. Both cloud runs carry the same prelabel genre hash, and the Claude
subagent reported the rendered-text hash, which matched: **hashes equal**. The labellers were
deepseek, minimax and one fresh Claude subagent with no access to other labels, drafts or notes.

| Labeller | n | missing | prescription | statement | reasoning | fact | description | other | changed vs R309 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek | 30 | 0 | 0 | 1 | 20 | 5 | 4 | 0 | 1 |
| minimax | 30 | 0 | 0 | 2 | 11 | 9 | 6 | 2 | 5 |
| claude | 30 | 0 | 0 | 4 | 6 | 8 | 10 | 2 | 3 |

| Set | n | all three agree (draft 9 / draft 8) | majority (draft 9 / draft 8) | no majority (draft 9) | majority label changed |
| --- | --- | --- | --- | --- | --- |
| all | 30 | 13 / 14 | 27 / 30 | 3 | 5 (3 of them now have no majority) |
| accident-report sentences | 8 | 5 / 5 | 8 / 8 | 0 | 0 |
| other documents | 22 | 8 / 9 | 19 / 22 | 3 | 5 |

Majority classes under draft 9: reasoning 12, fact 7, description 6, statement 1, other 1, with no
majority on 3. This is model agreement on 30 sentences. It is LLM-built and is not gate evidence.

## Rehearsal build

`service.review_calibration build` on the scratch root `calibration-rehearsal-r310/root-a5`, page
`calibration-rehearsal`, with the draft-9 genre file, the r310 items, seed 0 and no `--intro`:
30 items, 0 refused, exit 0.

## Deviations and residuals

- The first minimax run stopped after 2 records with a transport error ("reply truncated or
  empty", exit 2). Its partial file was set aside unread, and the run was repeated once with
  `--max-retries 6`. The repeat completed with 30 records.
- The Claude labeller's own summary counts added up to 31. The file, with 30 lines in order and a
  paraphrase check showing 0 neighbour mismatches, is the one used.
- The pass-2 fixes were not re-read (2-pass limit).
- `display_name` still names accident reports, because it was not in scope.
- The page was not seen in a browser. That check belongs to the planner after merge.
