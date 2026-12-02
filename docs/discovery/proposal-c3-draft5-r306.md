# Proposal C3 draft 5: epistemic draft 1 (R306/A1, MV-07): counts only

LLM-built by the executor (Claude). This is not expert judgment, and no person has checked any
label. The draft, its labels, the work scripts and the reasoning notes are private and gitignored,
under `output/proposal-c3/draft-5/` and `output/proposal-c3/draft-5-work/`. This file holds class
names, definitions-level wording and counts only. It answers D-024: a small set of coarse
epistemic classes, measured for reliability.

## Sample and labellers

- **Sample:** the same 770 sentences that draft 4 labelled (7 counted reports, 110 each). The
  split is seeded (306) and stratified, 43 per report: DEV 301 for tuning, HELD 469. HELD was
  not labelled or read until the definitions were frozen. The frozen files' checksums still
  matched after the HELD run.
- **Labellers (3, independent and blind):** deepseek-v4-flash and minimax through
  `experiments.prelabel` (D-019 trial), plus a fresh Claude subagent for each run that saw only
  the genre file and the sentences with their context. None saw another labeller's labels or the
  draft-4 labels.
- **Discarded run:** one Claude run (iteration 1) was thrown away because it could not be
  checked: it wrote its labels from memory and gave no way to tell whether a label had slipped
  onto the wrong sentence. Every later Claude run typed its own short cue for each sentence, and
  a check of the cues against the sentences found no shifts.
- **Context not read:** two of the DEV Claude runs (iterations 1 and 3) skipped most context
  lines, and iteration 3 also cut long sentences at 240 characters. The HELD Claude run read
  every sentence in full with its context.
- **Minimax retries:** minimax often returned "reply truncated or empty". Resumed passes
  completed every run (0 missing).
- **Prompt variant:** `prelabel` shows only each class's name, definition, examples and near-miss.
  Its prompt therefore used a labelling variant of the genre file with the ordered questions
  written into the definitions. The final file keeps the same questions in `_procedure`.

## Iterations on DEV (301 sentences, 3 labellers)

| Iteration | Classes (plus other) | Change | Mean pairwise kappa | Pairs (ds-mm / ds-cl / mm-cl) | All three agree | Lowest class (one-vs-rest kappa) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 7: prescription, statement, conclusion, evaluation, reasoning, fact, description | planner's starting inventory | 0.671 | 0.690 / 0.644 / 0.678 | 189 | conclusion 0.33 |
| 2 | 6 | conclusion merged into reasoning; prescription = the report's own recommendations only; rules, standards and other bodies → statement; speech during the events → fact; general explanations → description | 0.670 | 0.713 / 0.635 / 0.662 | 189 | evaluation 0.63 |
| 3 | 6 | fact = anything particular to this case (events, and states of the people, organisations and equipment involved at a time); description = how a kind of thing generally is or works; statement = the main content is another source's claim or requirement; a bare act of communicating is a fact | 0.713 | 0.720 / 0.674 / 0.744 | 208 | description 0.60 |

One-vs-rest kappa per class (mean over the three pairs):

| Class | Iteration 1 | Iteration 2 | Iteration 3 |
| --- | --- | --- | --- |
| prescription | 0.594 | 0.771 | 0.777 |
| statement | 0.719 | 0.697 | 0.792 |
| conclusion | 0.330 | merged | merged |
| evaluation | 0.648 | 0.628 | 0.677 |
| reasoning | 0.579 | 0.633 | 0.700 |
| fact | 0.716 | 0.644 | 0.697 |
| description | 0.658 | 0.655 | 0.602 |
| other | 0.797 | 0.766 | 0.797 |

Largest confusions in each iteration:

- **Iteration 1:** description/reasoning 31, description/fact 31, fact/statement 29.
- **Iteration 2:** description/fact 47, fact/statement 38, fact/reasoning 30.
- **Iteration 3:** description/fact 45, fact/statement 31, evaluation/fact 22.

Iteration 3 met the planner's working target on DEV (mean ≥ 0.70, no class < 0.60). I froze it
after 3 of the 4 permitted iterations.

## Frozen classes (in decision order)

1. **other:** no claim about the world (signposts, headings, fragments, damaged text).
2. **prescription:** the report's own recommendation to an organisation or group.
3. **statement:** relays what another source claims, believes, recommends or requires.
4. **evaluation:** the authors judge something against a standard of what is adequate or expected.
5. **reasoning:** a claim about this case that the authors reached by inference: an
   explanation, a cause, a conclusion or a finding.
6. **fact:** something particular to this case: an event, action, utterance, measurement, or the
   state of the people, organisations and equipment involved at a time.
7. **description:** how a kind of thing generally is, is built or works ("Otherwise").

## HELD agreement (469 sentences, frozen definitions): headline

- **Labellers:** 3. **All three agree:** 314 of 469.
- **Mean pairwise Cohen kappa:** 0.701 (deepseek–minimax 0.702, deepseek–Claude 0.667,
  minimax–Claude 0.734).

| Class | All agree / at least one gave it (`per_class`) | One-vs-rest kappa |
| --- | --- | --- |
| prescription | 11 / 17 | 0.85 |
| other | 30 / 58 | 0.76 |
| fact | 130 / 214 | 0.74 |
| statement | 49 / 97 | 0.74 |
| description | 32 / 83 | 0.65 |
| reasoning | 45 / 117 | 0.64 |
| evaluation | 17 / 60 | **0.58** (below the 0.60 working target) |

Largest confusions on HELD: fact/reasoning 49, description/fact 41, evaluation/reasoning 39,
fact/statement 31, evaluation/fact 26.

## Counts (one labeller over all 770)

Counts come from deepseek's labels (frozen definitions, DEV and HELD together). I chose
deepseek because it is the only labeller that completed every sentence on the first pass with
0 invalid replies, and its pairwise kappas are mid-range.

| Class | Count of 770 | Share | Reports (of 7) |
| --- | --- | --- | --- |
| fact | 269 | 34.9 % | 7 |
| reasoning | 139 | 18.1 % | 7 |
| description | 121 | 15.7 % | 7 |
| statement | 104 | 13.5 % | 7 |
| evaluation | 52 | 6.8 % | 7 |
| prescription | 21 | 2.7 % | 7 |
| other | 64 | 8.3 % | n/a |

The counts sum with other to 770. The largest share is 0.349, below 0.40, so there is no
`largest_share_note`.

## Draft-4 moves → new classes (same 770 sentences; draft-4 labels vs deepseek labels)

| Draft-4 move | of | fact | reasoning | description | statement | evaluation | prescription | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the report and its investigation | 68 | 14 | 9 | 9 | 5 | 3 | 1 | 27 |
| accident narrative | 26 | 25 | 0 | 1 | 0 | 0 | 0 | 0 |
| testimony | 47 | 6 | 2 | 0 | 39 | 0 | 0 | 0 |
| background | 141 | 54 | 7 | 66 | 6 | 0 | 0 | 8 |
| requirement or guidance | 67 | 3 | 2 | 24 | 31 | 0 | 4 | 3 |
| investigative work | 104 | 81 | 12 | 3 | 4 | 1 | 0 | 3 |
| history and related events | 83 | 65 | 3 | 0 | 8 | 2 | 0 | 5 |
| analysis | 149 | 15 | 82 | 16 | 4 | 30 | 2 | 0 |
| finding | 46 | 6 | 18 | 1 | 3 | 16 | 0 | 2 |
| recommendation | 23 | 0 | 4 | 0 | 3 | 0 | 14 | 2 |
| other | 16 | 0 | 0 | 1 | 1 | 0 | 0 | 14 |
| **total** | **770** | 269 | 139 | 121 | 104 | 52 | 21 | 64 |

The genre file carries this table as `_supersedes`.

## Self-check

`python -m experiments.proposal_check output/proposal-c3/draft-5/genre.json --provenance
output/proposal-c3/draft-5/provenance.json --corpus output/r287-trial/candidate-3-converted`:
exit 0. Each check:

- **schema:** pass (0 placeholders, 0 TODOs).
- **identity:** pass.
- **moves:** pass (6).
- **provenance:** pass (exact 26 of 26).
- **diversity:** pass (0 shared sentences).
- **leakage:** pass (0 test-half examples).
- **evidence:** pass (largest share 0.349, other 0.083).
- **length:** pass (26).

The first run failed diversity because 4 near-misses were also positive examples of another
class. I replaced those 4 near-misses with other exact sentences after the HELD run. This changed
card text only: the definitions, questions and positive examples are the ones labelled. The HELD
prompt showed the earlier near-misses. `service.genre.load_genre` loads the file, and `version`
is 5. `documents.txt` and `frame-ids.jsonl` are copied unchanged from draft 4, because the frame
did not change.

## What is weak

- **Evaluation** (HELD 0.58) is the weakest class. On unseen sentences it is confused with
  reasoning (39), because the authors often argue a judgement ("failed to … because …"). Merging
  evaluation into reasoning was not tried, since there was no re-tuning after HELD. It is the
  obvious next experiment.
- **Description vs fact** (41 on HELD) still depends on "particular to this case" against
  "general". Static states of the specific equipment involved are the residual grey zone.
- **Reasoning vs fact** (49 on HELD): sentences that report a finding and interpret it in the
  same breath.
- **All-agree shares within a class are modest:** for example, reasoning has 45 of 117 and
  description 32 of 83. Only fact, prescription and other reach about 6 in 10 or more.
- **Labeller pool:** all three labellers are language models, and the Claude labeller differed
  in care between runs (see above).

## Would two experts apply these the same way?

As far as model agreement can say: mostly, but not yet for every class. On held-back sentences,
three independent models agree pairwise at kappa 0.70 on average (substantial agreement). The
most distinct kinds of claim are a recommendation, another source's statement, a particular fact
and non-claims. Evaluation, and to a lesser degree reasoning and description, are applied
differently often enough that two experts would likely disagree on them too, unless the
evaluation/reasoning line is redrawn or merged. Model agreement is only a proxy: an expert test
is still needed.
