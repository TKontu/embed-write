# MV-124 · The scheme MV-122 trains, shown on public text: freeze, private preview and browser look

Lane R313/A566 (2026-12-18; Claude Code, D-120), row MV-124 of `docs/todo-09-corpus.md`, decisions D-121, D-110
item 1, D-100, D-116, D-117 Option (i), D-119, D-023, D-034, D-079, D-080. Base `0ea716fc`.

Everything here is LLM-built; no person has confirmed any label. This file holds rules, parameters, counts and
hashes only: no sentence, heading, title or document id of the pool is quoted. The page is a private preview and is
linked nowhere (D-110 item 1; dashboard item `MV-43-release`).

**Three builds; only the third is a candidate for showing.** Sections 1 to 7 are the record of the first build
(head `3994e865`). Its D-023 audit (PR #1644, issuecomment-7857621721; LLM-built, no person's judgment) read
needs-fix: the builder, the freeze and the browser checks held, the page as a picture of the scheme did not, and this
record stated an order that was wrong. Section 8 is repair 1: what the planner ruled (supervised round 257,
delegated, D-031; D-124 at that round's reconcile), the correction of the order (8.1), the note on Amendment 1 (8.2)
and Planner Amendment 2 (8.3), all three committed before any count, grid, freeze or build of that repair ran.
Section 9 is the second build (head `a6adc727`), whose own residual named 4 highlighted sentences that begin with a
citation number. Section 10 is repair 2: Planner Amendment 3, committed alone before any count, grid, freeze or
build of the third session, and the third build. The first and the second build are **superseded and were never
shown**; their files stay untouched under `/work/embed-write/output/moves/mv124-r313/` and
`/work/embed-write/output/moves/mv124b-r313/`, and their hashes stay in sections 4 to 6 and 9.

## 1. Premises, checked at the base before any code

| Premise | Outcome | Evidence |
| --- | --- | --- |
| 1. `service/scheme_inputs.py` and `service/review_scheme.py` exist with `build` and `summary`; their tests pass | holds | 26 tests, OK, 0 skipped; lease `2652788887` (`cpu:2`, thread cap 2) |
| 2. the six files of `/work/embed-write/output/public-ood-eval/` match their recorded hashes | holds | lease `ea85fa5f19` (`cpu:2`, thread cap 2); table below |
| 3. the schema is 8 roles and 8 marks, `scope_or_limitation` dropped; wording sources as the packet names them | holds | `experiments/d112_v3_scheme.py` sha256 `e6c4453f…10119019` (8 roles, 9 marks: the 7 passing, `boosted`, `scope_or_limitation`); `docs/discovery/d117-carbon-rubric-advisory-r313.md` sha256 `8997bee6…89df08ad32`, section 1(b), `legacy_alias: "boosted"` |

| File of the pool | SHA-256 | Recorded in |
| --- | --- | --- |
| `manifest.json` | `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61` | the pool's `freeze.json`, OOD-01's tracked record |
| `sections.jsonl` | `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc` | both |
| `labels_A.jsonl` | `9f03d5483097bb3dae5e7b006d9ea3cd493c84a9838067b0a9597d9710dc26cf` | both |
| `labels_B.jsonl` | `51f767ae8c46716be663e762181a10f901d5ff82fd2355bcc909b3d8a1634430` | both |
| `mv84_predictions.npz` | `f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927` | both |
| `table_compat.jsonl` | `8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9` | OOD-01's tracked record |

The same six hashes are pinned in `service/scheme_inputs.py` (`PUBLIC_SHA`); the freeze refuses a file that differs,
is missing, or resolves to a place outside the pool (I9).

Note on the packet's header: it gives `Base-SHA: bbc5b9d2…`, the base of round R313's ledger; the task spec pins
`0ea716fc…`, which is the head of the lane's worktree and what the result file is asked to carry. The lane worked
at `0ea716fc`; `bbc5b9d2` is an ancestor of it.

## 2. Code (tests first)

- Red: `79eb5289`, 22 new tests failing (1 failure, 21 errors), the 26 tests of MV-43 passing unchanged; lease
  `a047625e86`.
- Green: `345e7eca`, 49 tests, OK; lease `a7716ed61e` (`cpu:2`, thread cap 2).
- `service/review_scheme.py` reads four optional keys; an input without them reads as before, and a pinned digest in
  the tests shows that an input in MV-43's form gives the same page as at the base:
  - `"public_text": true`: `not_shown` may then be empty (public text holds nothing of MV-33's sections);
  - on a candidate `"definition_only": true` with a `note` that says why: no sentence may carry it; it stands under
    "Shown by definition only" after the text, with the five answers of every candidate; `build` and `summary` count
    it apart from the examples;
  - `"dropped_by"`: who dropped the candidates of the appendix (MV-42 if left out), in its heading and in the hint of
    "Leave dropped";
  - `"frozen"`: the record of the freeze; it rides along in `freeze.json` and nothing of it is shown.
- `service/scheme_inputs.py`: `--public` (and `--count-only`) on the same command line; `public_freeze`,
  `public_wording`, `nearest_role`, `nearest_mark`; `choose` takes an optional `groups`. Caller of each: this
  module's command line with `--public`, run by this lane. The page they lead to is unwired by design; MV-124's
  release (`MV-43-release`) wires it.

## 3. The rule of the freeze, written before any text was read (not before any count: see 8.1)

### 3.1 What is shown and what counts as an example

The rule is the constant `PUBLIC_RULE` of `service/scheme_inputs.py` at `345e7eca`, committed before any text of the
pool was read by this lane. It was **not** committed before any count: one probe had printed whole-pool counts by
label, the teachers' kappas and section lengths before it (8.1 lists every line and says what that could and could
not have influenced). In short:

- **Scheme.** The 8 roles and the 7 passing marks, name and definition word for word as `build_v3_scheme()` gives
  them. `epistemic_certainty` (the renamed `boosted` head) with the Operational Definition and the One-Line Binary
  Test of the advisory's section 1(b), markdown marks taken out and nothing else changed. `scope_or_limitation` in
  the appendix of dropped candidates.
- **Test in a bubble.** The scheme's own boundary rule against the candidate's nearest neighbour, word for word.
  Role: the other role that one teacher gave most often where the other teacher gave this one, among the roles its
  boundary rules name (a tie, or no such sentence: the rule listed first). Mark: the first of its boundary rules
  against one of the 7 passing marks, else the first against `boosted`, with that name replaced by
  `epistemic_certainty`.
- **Example.** A sentence that both teachers labelled and to which `labels_A`, `labels_B` and the stored MV-84
  prediction give the same role (prediction: the class with the highest mean probability over the 15 stored
  checkpoints) or the same passing mark (both teachers yes; prediction: mean probability of yes at least 0.50, the
  threshold of OOD-01's verdicts). `other` is no role of the scheme.
- **No example by rule.** `epistemic_certainty`: its stored labels follow the older wording, so it is shown by
  definition only. Its bubble says so and says that it is the kept mark on which the two models agreed least; the
  freeze computes the teachers' kappa for the 8 kept marks and refuses if that is not so.
- **Sections.** Whole sections that hold a labelled sentence, are not over the longest, and in which every sentence
  is found in its paragraph. The first section taken is of the arXiv group, the second of the Gutenberg group; then
  the greedy order of MV-43's freeze (most candidates still without an example, most examples still wanted, a
  document already taken, a seeded order), at most N and no more than the examples need. A seeded draw keeps at most
  the examples asked for; too few are counted and never filled; a candidate left with none is shown by definition
  only and counted.
- **Questions.** Those of MV-43's input, unchanged (`QUESTIONS`). Answers: the five of MV-43's builder, unchanged;
  for the dropped candidate "Leave dropped" and "Keep".
- **Under the title, never above the text:** "LLM-built; no person has confirmed any label", what a highlight means,
  the reading time, and source id and licence of each document shown.

### 3.2 How the four parameters are fixed

Fixed in advance: **3 examples a candidate** (as MV-43's freeze) and **seed 124001** (the row's number and 001, as
MV-43 took 43001).

The longest section and the number of sections are fixed from counts only. `--count-only` is run on the grid
longest section ∈ {400, 500, 600, 750} words × sections ∈ {5, 6, 7, 8, 9, 10}; it writes nothing and prints numbers
only. Among the points at which the page has 2,500 to 3,500 words (all blocks of the paper, as `build` counts them)
and no candidate is without an example: the fewest candidates with too few examples; then the most examples; then
the smaller longest section; then the fewer sections. If no point qualifies, the lane returns a blocked result and
changes nothing.

Known when this was written (lease `4ce981eb3f`, no text): 433 sections (193 arXiv, 240 Gutenberg) of 40 documents
(30, 10); 3,360 labelled sentences, 3,322 with both teachers, in 259 sections; the labelled Gutenberg sections are
long (median 1,051 words), so the cap decides how many of them can be shown whole (1 at 400 words, 3 at 500, 4 at
600, 8 at 750). This paragraph was incomplete as first written: the same probe had also printed the counts by label
and the kappas, which 8.1 gives in full.

### 3.3 Amendment 1 to 3.2, made from counts only, before any text was read and before the freeze

**What happened.** The grid of 3.2 ran once (lease `2d4166decb`, `cpu:4`, thread cap 4; nothing written, numbers
only). At 3 examples a candidate the rule of 3.1 has all it needs after 4 or 5 sections ("no more than the examples
need"), so the number of sections asked for never binds:

| Longest section | Sections asked | Sections taken (arXiv + Gutenberg) | Examples | Without example | Too few | Words |
| --- | --- | --- | --- | --- | --- | --- |
| 400 | 5 to 10 (6 points, all the same) | 5 (4 + 1) | 45 | 0 | 0 | 1,691 |
| 500, 600, 750 | 5 to 10 (18 points, all the same) | 4 (3 + 1) | 45 | 0 | 0 | 1,622 |

No point has 2,500 to 3,500 words. 3.2 says the lane then returns a blocked result. That clause was this lane's own
and stricter than its packet, which names "the examples for each candidate" among the four numbers to be fixed "so
that the whole page is about 2,500 to 3,500 words"; 3.2 had fixed that number at 3 in advance without need. The
amendment is made here and not hidden, so that the planner's review and the D-023 audit can refuse it: if it is
refused, the remedy is a blocked result on 3.2 as written, and nothing below this line stands.

**What is changed, and only this.** The examples a candidate are no longer fixed at 3; they join the grid. The rule
of 3.1 (`PUBLIC_RULE`, the code at `345e7eca`), the seed 124001, the grid of longest section and sections, the word
range and the order of preference stay as written.

**Amended 3.2.** For examples a candidate = 4, 5, 6, 7, 8 in this order, run the grid of 3.2. Take the smallest
number of examples at which a point has 2,500 to 3,500 words and no candidate without an example, and stop there.
Among that number's points, as before: the fewest candidates with too few examples; then the most examples; then
the smaller longest section; then the fewer sections. If no number up to 8 has such a point, the lane returns a
blocked result.

**What was known when this was written.** The table above and everything the probe of lease `4ce981eb3f` had
printed (8.1). No sentence, heading or document of the pool had been read by the lane, and no freeze existed.
Whether the amendment stands: 8.2.

## 4. The freeze of the first build (superseded, never shown; made once, before its build, and not changed)

- **Chosen by the amended 3.2** (lease `32237aad2a`, `cpu:4`, thread cap 4; count-only, numbers only). At 4 examples
  a candidate, 5 of the 24 points have 2,500 to 3,500 words and no candidate without an example: longest section
  750 with 6 to 10 sections asked, all five the same page (6 sections taken, 2,800 words, 60 examples, 0 too few).
  The fewer sections decide: **4 examples a candidate, longest section 750 words, 6 sections, seed 124001**. The
  other 19 points at 4 examples have 1,691 to 2,334 words; 5, 6, 7 and 8 examples were not run, as the rule says.
- **Command** (lease `63636e2cc1`, `cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit 0,
  code `345e7eca`): `python -m service.scheme_inputs --public --out /work/embed-write/output/moves/mv124-r313
  --sections 6 --examples 4 --longest-words 750 --seed 124001`
- **`freeze.json`** (private): sha256 `4a9c0fe184fe861574640d4769850c8d626e598f10158b75af1546dd912850ea`. It holds
  the builder's input and, under `frozen`, the rule (`PUBLIC_RULE`), the parameters, the hashes of the six inputs
  and of the two wording files, and the counts below.
- **Population:** 3,360 labelled sentences, 3,322 with both teachers, in 259 sections; 134 of those
  sections may be shown at 750 words (126 arXiv, 8 Gutenberg).
- **Page:** 16 candidates (8 roles, 8 marks), 15 with 4 examples each (60 examples), 1 by definition only, 1 dropped
  candidate in the appendix; 6 sections of 5 documents (4 arXiv sections, 2 Gutenberg sections); 2,800 words on
  the paper, the two appendices included. `without_example`: 0. `too_few_examples`: 0. `not_shown`: empty
  (`public_text`: true).

| Kind | Candidate | Nearest neighbour (by the rule) | Same label from both teachers and MV-84, whole pool | … in sections that may be shown | … in the 6 sections taken | Shown |
| --- | --- | --- | --- | --- | --- | --- |
| role | `propose_or_recommend` | `provide_background_or_context` | 55 | 22 | 4 | 4 |
| role | `state_limitation_or_caveat` | `explain_mechanism_or_cause` | 117 | 45 | 4 | 4 |
| role | `compare_or_contrast` | `report_finding_or_observation` | 95 | 35 | 4 | 4 |
| role | `define_or_classify` | `provide_background_or_context` | 141 | 97 | 4 | 4 |
| role | `describe_method_or_procedure` | `provide_background_or_context` | 332 | 207 | 11 | 4 |
| role | `report_finding_or_observation` | `provide_background_or_context` | 337 | 130 | 11 | 4 |
| role | `explain_mechanism_or_cause` | `report_finding_or_observation` | 270 | 92 | 4 | 4 |
| role | `provide_background_or_context` | `describe_method_or_procedure` | 311 | 163 | 6 | 4 |
| mark | `hedged` | `epistemic_certainty` | 157 | 52 | 9 | 4 |
| mark | `epistemic_certainty` | `evaluative` | 0 | 0 | 0 | 0 |
| mark | `cites_source` | `signposting_or_metadiscourse` | 360 | 170 | 10 | 4 |
| mark | `quantified` | `cites_source` | 260 | 145 | 11 | 4 |
| mark | `evaluative` | `comparative_or_contrastive` | 290 | 69 | 14 | 4 |
| mark | `comparative_or_contrastive` | `evaluative` | 200 | 73 | 5 | 4 |
| mark | `causal_or_explanatory` | `comparative_or_contrastive` | 460 | 192 | 16 | 4 |
| mark | `signposting_or_metadiscourse` | `cites_source` | 372 | 224 | 13 | 4 |

`epistemic_certainty` has no example by rule. Its wording comes from
`docs/discovery/d117-carbon-rubric-advisory-r313.md` (sha256
`8997bee68be97d4b6716c57b4299194d7117bb8aca86a7dd25373b89df08ad32`), section 1(b), the "Locked `epistemic_certainty`
Rubric Specification" (`legacy_alias: "boosted"`); not the MV-71 wording of `experiments/d114_atomic_scheme.py`.
Under the old name the pool holds 4 sentences on which both teachers and MV-84 agree; none is shown. For
`scope_or_limitation` that count is 21; none is shown.

Kappa between the two teachers on the 3,322 sentences that both labelled (OOD-01's local teachers `c0.gemma-26b`
and `c2.qwen3.8-27b-hq`; LLM-built, no person's label), the 8 kept marks: `hedged` 0.7421, `epistemic_certainty` 0.4618, `cites_source` 0.8869, `quantified` 0.8525, `evaluative` 0.5966, `comparative_or_contrastive` 0.5978, `causal_or_explanatory` 0.6443, `signposting_or_metadiscourse` 0.7904.
The reworded mark is the lowest, so the sentence in its bubble holds; the freeze would have refused otherwise.

| Section, in the order shown | Group | Words | Sentences | Examples highlighted |
| --- | --- | --- | --- | --- |
| 1 | arxiv | 340 | 20 | 13 |
| 2 | arxiv | 361 | 15 | 13 |
| 3 | arxiv | 369 | 18 | 12 |
| 4 | arxiv | 440 | 18 | 7 |
| 5 | gutenberg | 733 | 26 | 7 |
| 6 | gutenberg | 492 | 15 | 8 |

## 5. The first build (superseded, never shown; from its frozen record, unchanged)

- **Command** (lease `4fb407f4da`, `cpu:4`, thread cap 4, exit 0; clean checkout at `ff348949`):
  `python -m service.review_scheme build --out /work/embed-write/output/moves/mv124-r313
  --root /work/embed-write/output/moves/mv124-r313/preview-root --page scheme-public-r313`
- **Result:** 16 candidates, 60 examples, 1 by definition only, 1 dropped, 6 sections, 2,800 words; 38 blocks and 62
  margin items (60 examples, 1 definition only, 1 dropped).
- **Hashes (all private, under `/work/embed-write/output/moves/mv124-r313/`):**
  - `freeze.json`: `4a9c0fe184fe861574640d4769850c8d626e598f10158b75af1546dd912850ea` (the same after the build and
    after the look)
  - `page_sha256` (in the page and its key): `8766b6d2040c106ea96a548cd013829b07e3fa58d356ffa8da4eda3b5331701a`
  - `preview-root/pages/scheme-public-r313.html`: `77148e1f2e5682dfefe4d961d9d45c0837c271fd0b5771aea21003f92a5e53ab`
  - `key-scheme-public-r313-8766b6d2040c.json`: `707ff24b5e8eefbdd859be797d46a6dacb7c164201a76a5ec441a96eb9e79464`
  - `preview-root/pages.json`: `a8e06b5a0b25a007403d064e5b8be0237fc535a3f9fd2c56b1ec6ce6dc0c70a9`
  - template `doc-review/index.html`, unchanged: `4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6`
- **Not done, on purpose:** no `review link`, no change to `output/review-server/pages.json`, no restart of the
  review server. The preview root holds `pages.json` and `pages/` and nothing else.

## 6. The look at the first build in a real browser (D-079, D-080)

Headless Chromium 141.0.7390.37 against a loopback `service.review_server` on the preview root, started and stopped
by the look's own process ids; lease `ecd4643dd9` (`cpu:4`, thread cap 4, exit 0). Script and output are private:
`look/look.mjs` (sha256 `57700943…1222afbfa`), `look/look.json` (sha256 `bd579c21…91a9be52`), 12 screenshots under
`look/shots/` (`{1440,1000,390}-{top,middle-selected,only-selected,dropped-selected}.png`), all taken before any
answer existed. No network: `cdn.jsdelivr.net` blocked by the debugger and every host but 127.0.0.1 by the
resolver, so the page was measured in system fonts (the template's stated fallback).

| Viewport | Anchors exact | Paper equals the frozen blocks | Bubbles opened / visible | Fields and content exact | Overlaps (at rest, selected) | Bubble on the paper | Sideways scroll | Selected bubble off its line (px) | Save and reload | Console or page errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1440×900 | 62/62 | yes | 62/62, 62/62 | 62/62, 62/62 | 0, 0 | 0 | 0 | max 4, median 4 | holds after a reload | 0 |
| 1000×800 | 62/62 | yes | 62/62, 62/62 | 62/62, 62/62 | 0, 0 | 0 | 0 | max 4, median 4 | holds from the server alone | 0 |
| 390×844 | 62/62 | yes | 62/62 in the bottom sheet, 62/62 within the screen | 62/62, 62/62 | n/a | n/a | 0 | n/a (sheet) | holds from the server alone | 0 |

- "Fields and content exact": title, body, the two field rows, the answers (five, or "Leave dropped" and "Keep") and
  the note field of every bubble equal the page's data. The caveat stands in the top line and under the title at
  all three widths; no legend strip; the first thing on the paper is the title.
- **Save and reload:** at 1440 px one example was answered "Keep" with a note, the definition-only candidate
  "Rename" and the dropped one "Keep"; after "Saved to server" the page was reloaded and showed them. At 1000 and
  390 px the browser's own store was emptied first, and the same answers came back from the server.
- **`summary()` on those answers:** `candidates 16, candidates_answered 2, complete false, examples 60,
  examples_answered 1, comments 1, choices {Keep 1, Rename 1}, dropped 1, dropped_answered 1, dropped_choices
  {Leave dropped 0, Keep 1}, definition_only 1, definition_only_answered 1`. The synthetic answers and their history
  were then removed; the preview root is as built.
- **Earlier tries, for the record:** lease `92ea4711b4` ended without a result (Chromium aborts on this host without
  user namespaces; the look now starts it without its sandbox, as `tests/browser` does, and says so in
  `look.json`). Lease `9985276435` passed every check with the same counts, but its screenshots were taken after
  the synthetic answers and showed "Decided"; the look was reordered and run again, and only the last run's files
  are kept.
- **The lane's own reading of the screenshots (LLM-built; not the loop manager's judgment, which is still owed):**
  the page is the paper with highlights in place and one bubble beside each, at all three widths; the template's
  dense mode folds unselected bubbles to one line; nothing stands above the text but title, subtitle and the meta
  line. The rough spots are listed under residuals.

## 7. Residuals of the first build, as written at `3994e865` (what the audit and the planner made of them: 8)

1. **Amendment 1 (3.3)** changed this lane's own parameter rule after the first count-only grid and before any text
   was read. It needs the planner's and the audit's acceptance; refused, the outcome is a blocked result on 3.2.
2. **The wording is the scheme's, not rewritten.** Definitions and tests are word for word what the labelling
   models were given (and, for the reworded mark, what the advisory locks), so the reader judges the scheme as it
   is. Several tests are in the scheme's rule style (capitals, "->"). A bubble's definition, test and question run
   to 73 words at the median and 107 at most. A plainer wording would be a new LLM-built text and is the planner's
   to order.
3. **The text is rough in places, and nothing was changed after seeing it.** Of the 112 sentences of the six
   sections, 13 have a gap where the pool's conversion dropped a formula, all in three of the four arXiv sections;
   5 of the 47 highlighted sentences have such a gap, and 5 have fewer than 8 words, at least one of them a
   fragment that OOD-01's sentence splitter cut at an abbreviation. The subtitle says "The text is rough as
   converted." A rule that asks at least 8 words of an example and passes over sections with dropped formulas
   would be an amendment after the preview; it is not made here.
4. **Density.** 47 of 112 sentences are highlighted (60 bubbles; one sentence carries 3); in the first three
   sections 28 of 53.
5. **Prose is thin.** Both Gutenberg sections are from one book (5 documents: 4 arXiv, 1 Gutenberg); only 8
   Gutenberg sections of the pool fit at 750 words.
6. **Licence line.** The meta line gives source id and licence of each shown document, not title and authors
   (the manifest holds no authors). Whether that is enough attribution for CC BY text on a page shown to the
   operator is for the release.
7. **Template, as in MV-43:** the Review menu lists the shared answer "Keep" once, with the hint of the proposed
   candidates; a tall selected bubble (definition only, dropped) has its note field below the fold at 1440×900
   until a short scroll.
8. **MV-43's frozen page** is shown reproducible by a pinned digest of the builder's output on an input of its
   form (base against head), not by rebuilding MV-43's private page: this lane may not read `output/moves/mv43-r313`.
9. **Not checked by this lane:** MV-122's Step 1 record (PR #1638, not merged) was not opened; the definition of
   `epistemic_certainty` is the one the packet settles. No private corpus file and no other `output/moves/`
   directory was read; no model was asked; no GPU; no network but the push and the PR.
10. **Outside a lease:** one run of `tests.test_review_scheme` during development (0.1 s, one thread), and reads of
    the manifest's metadata and of this lane's own `freeze.json` for the counts above. Every recorded run is under
    its lease.
11. **Owed after this lane (D-023, D-034, D-110 item 1):** the planner's review, a clean-room audit, the loop
    manager's judgment from the screenshots, and the operator's answer on `MV-43-release`. Nothing is linked live.

seen (first build): private `/work/embed-write/output/moves/mv124-r313/freeze.json`,
`…/preview-root/pages/scheme-public-r313.html`, `…/look/look.json`.

## 8. Repair 1: the planner's rulings after the D-023 audit, fixed before the repair counted or built anything

The audit of head `3994e865` (PR #1644, issuecomment-7857621721): needs-fix, 0 blocking, 3 material, 4 minor. Held:
the freeze and the page rebuilt byte-identically, 60 of 60 examples follow the rule of 3.1, 62 of 62 anchors exact.
Did not hold: M1, the page as a picture of the scheme (3 of the 4 arXiv sections have dropped formulas, all 4
examples of `define_or_classify` are damaged, 15 of 47 highlighted sentences fail a rule of well-formedness); M2,
the order this record stated; M3, the bubble of `epistemic_certainty` does not say what labels stand behind that
head. Minor: m1 (a name runs under the status pill), m2 (no document title), m3 (the first screen does not say how
to answer or that there are 16 labels), m4 (`build` takes `public_text` unchecked).

This section was committed alone, as a change of this record only, **before** any count, grid, freeze or build of
the repair, and before this session of the lane opened any text of the pool or any file of the first build. What
the lane knew when it wrote it: the audit comment and the planner's rulings under it, sections 1 to 7 above, the
output of lease `4ce981eb3f` quoted in 8.1, and from the lane's first session the six sections of the first build
as its screenshots showed them (that is how residual 3 of section 7 came to be written). The rules of 8.3 are the
planner's, made from the audit's findings; the lane did not choose them.

### 8.1 Correction of the order (audit M2): what was printed before the rule was committed

Sections 3 and 3.1 said "before any count". That was wrong, and so is the subject of commit `dece62d9` ("before any
count or text"), which cannot be reworded without rewriting the branch. What happened:

- **22:53:13Z** (2026-12-18) the lane sent a probe under lease `4ce981eb3f` (`cpu:2`, thread cap 2); its output came
  back at **22:58:58Z**. It read the six files of the pool and printed numbers and key names only.
- **23:34:36Z** `345e7eca` committed `PUBLIC_RULE`; **23:35:25Z** `dece62d9` committed sections 1 to 3.2 of this
  record: 42 minutes after the probe was sent (the audit's figure), 36 minutes after its output.

**Everything the probe printed** (the whole output; no sentence, heading, title or id):

1. Structure: 433 sections (240 Gutenberg, 193 arXiv) of 40 documents (10, 30); the key names of a paragraph, of a
   label item and of a manifest entry; 0 doubled section keys, 0 empty headings; a label item carries no text.
2. Labels: 3,360 rows in the table, 3,322 with both teachers; 3,342 items of teacher A; 259 labelled sections, all
   present in `sections.jsonl`, every index in range.
3. Section lengths, for the labelled sections of each group. arXiv: 188, every sentence found in its paragraph in
   188; words at the quartiles 244, 494, 883, shortest 15, longest 2,084. Gutenberg: 71, found in 71; 925, 1,051,
   1,136, shortest 399, longest 1,251. For each cap, the sections under it, their documents and the labelled
   sentences in them:

   | Cap (words) | arXiv sections / documents / labelled sentences | Gutenberg sections / documents / labelled sentences |
   | --- | --- | --- |
   | 300 | 58 / 23 / 495 | 0 / 0 / 0 |
   | 400 | 77 / 25 / 768 | 1 / 1 / 12 |
   | 500 | 98 / 26 / 1,085 | 3 / 3 / 32 |
   | 600 | 112 / 28 / 1,292 | 4 / 4 / 44 |
   | 750 | 126 / 29 / 1,515 | 8 / 5 / 92 |

   The labelled share of a labelled section: median 0.69 (arXiv; 58 sections labelled in full) and 0.36
   (Gutenberg; 3 in full).
4. Agreement by label, whole pool, on the sentences that both teachers labelled. Sentences on which the
   teachers' agreed role is also the tagger's: `report_finding_or_observation` 337,
   `describe_method_or_procedure` 332, `provide_background_or_context` 311, `explain_mechanism_or_cause` 270,
   `define_or_classify` 141, `state_limitation_or_caveat` 117, `compare_or_contrast` 95, `propose_or_recommend` 55,
   `other` 22. For each of the nine marks: both teachers yes / of those the tagger at 0.50 or more / the teachers'
   kappa: `hedged` 196 / 157 / 0.7421; `boosted` 22 / 4 / 0.4618; `cites_source` 422 / 360 / 0.8869; `quantified`
   272 / 260 / 0.8525; `evaluative` 395 / 290 / 0.5966; `comparative_or_contrastive` 268 / 200 / 0.5978;
   `scope_or_limitation` 72 / 21 / 0.442; `causal_or_explanatory` 561 / 460 / 0.6443;
   `signposting_or_metadiscourse` 458 / 372 / 0.7904.
5. Licences of the manifest: CC BY 4.0 29, CC BY-SA 4.0 1, Public Domain (Project Gutenberg) 10.

**What this could have influenced** (the rule and its grid were written by a lane that knew these numbers):

- The example rule, "both teachers and the tagger, the tagger at 0.50": the lane knew that under it every one of
  the 15 candidates shown on examples has at least 55 sentences in the whole pool. A stricter or looser rule was
  never weighed against a candidate's count on the record, but the choice was not blind to the counts.
- The note on `epistemic_certainty` and the freeze's refusal "if it is not the kept mark with the lowest kappa":
  the lane knew the nine kappas. It knew that `boosted` (0.4618) is the lowest of the eight kept marks and that
  `scope_or_limitation` (0.442) is lower still, which is why the note says "of the eight marks kept". The refusal
  is therefore a guard for a changed input, not a test that could have failed here.
- The grid of the longest section (400 to 750 words) and the rule that the second section is of the Gutenberg
  group: the lane knew that 1, 3, 4 and 8 Gutenberg sections fit under those caps (3.2 said this much).
- 3 examples a candidate, fixed in 3.2 and given up in Amendment 1: chosen knowing the counts by label.

**What it could not have influenced:** which sections and which sentences were drawn and what they say. The probe
printed no sentence, heading, title or id, no count for a single section or document, and no count by label under
a cap; the draw is seeded with a number taken from the row (124001); every definition and test comes word for word
from two tracked files with pinned hashes. The audit found none of the pool's 293,211 six-word sequences in the
commands, outputs or messages of the lane's session before the freeze.

### 8.2 Amendment 1 (3.3): accepted by the planner, with a note

The planner accepted Amendment 1 (round 257, ruling 1). The note: it was made from counts only (the grid table of
3.3 and the output of 8.1) and committed (`69e8f318`, 23:38:09Z) before its own grid ran (lease `32237aad2a`,
started in the same command directly after the commit). Row
MV-124 says that what step 1 fixes is fixed "before the build (review-gated, D-034)"; no review stood between the
freeze and the first build: the planner's review and the D-023 audit both came after the build. The order that
the row names was not kept, and the first build is not shown.

### 8.3 Planner Amendment 2 (round 257, ruling 3): fixed by rule before the lane looks at any text again

The planner's rules, with the exact reading the code will give each. Where a reading is the lane's, it says so.
Nothing in 3.1 is taken back: these rules are added to it.

**(a) Section rule.** A section is passed over if any of its sentences, as the page would show it, has whitespace
before one of `, . ; : )` or has `(` before whitespace or before `)`. Reading: every sentence of the section (the
labelled and the unlabelled ones), in the builder's display form (`review_placement.show`, which the anchors use:
whitespace collapsed); the section is passed over if one of them matches `\s[,.;:)]|\((?:\s|\))`. The test is on
the sentences, as the rule says; the heading and words that stand between two sentences are not tested. A section
passed over is out before the draw, like one over the longest.

**(b) Example rule,** added to the frozen one (both local teachers of OOD-01 and the stored MV-84 prediction give
the same label). The sentence, in the same display form:

1. has at least 8 words (D-047 rule 2; words as `review_placement.words` counts them, split at whitespace);
2. does not start with a lowercase letter or with `(` (its first character);
3. ends in `.`, `?` or `!` (its last character; a closing quote or bracket after the stop does not pass);
4. does not end in one of `Fig.` `Eq.` `Sec.` `Ref.` `Tab.` `e.g.` `i.e.` `cf.` `vs.` `al.`. Reading (the lane's):
   the planner's ruling on the PR calls these abbreviations, so the test is on the last word: the sentence is
   passed over if it ends in one of the ten with no letter directly before it, upper and lower case alike. A
   sentence that ends in an ordinary word with the same last letters is not passed over by this test. The check of
   the built page reports the count under the bare reading "the string ends in" too.

A sentence that fails (b) is no example; it stays in the text if its section is shown. (b) does not pass a section
over.

**(c) Attribution.** Each section shown carries one item of the template's left margin, `side: "left"`, `kind:
"source"`, anchored to the section's heading: the document's title as the item's title, the words "excerpt,
converted; formulas dropped" as its body, and its URL and licence as `fields`. All three come from the pool's
`manifest.json` (URL: `abs_url` where the entry has one, else `url`; licence: `license`). **The manifest has no
authors**, so the item names none; whether title, URL and licence are enough attribution for CC BY text is still
for the release. Only the template's JSON is generated; the template is not changed. The licence line in `meta`
stays.

**(d) Parameters.** Amended 3.2 (3.3), unchanged, over the sections that pass (a) and the examples that pass (b):
for 4, 5, 6, 7, 8 examples a candidate in this order (3 is not run, as 3.3 says), the grid longest section ∈ {400,
500, 600, 750} words × sections ∈ {5, 6, 7, 8, 9, 10}, `--count-only`, numbers only; the smallest number of
examples at which a point has 2,500 to 3,500 words and no candidate without an example; among that number's
points the fewest candidates with too few examples, then the most examples, then the smaller longest section,
then the fewer sections. Seed 124001. If no number up to 8 has such a point, or a candidate other than
`epistemic_certainty` is left without an example at the point the rule gives, the lane writes a blocked result
and relaxes nothing. The audit's count says the rules can be met: 56 arXiv sections of 19 documents and 8
Gutenberg sections of 5 documents remain, and every candidate keeps at least 13 eligible examples. The lane has
not checked that count; the repair's own counts are given in 9.

**(e) Where.** A new private folder `/work/embed-write/output/moves/mv124b-r313/` (`freeze.json`,
`preview-root/`, `look/`) and the page name `scheme-public-r313-b`. Nothing under
`/work/embed-write/output/moves/mv124-r313/` is touched.

**Also ruled, and done in code after this commit (tests first):** the bubble of `epistemic_certainty` says what
labels stand behind that head in training, from MV-122's merged record and its audit (M3); the first screen says
how to answer and that there are 16 labels, in `meta` (m3); `build` checks what it can of `public_text` from the
input itself (m4); m1 is reported to the template's owner and not patched. Not required: a second Gutenberg book;
a plainer wording of the tests.

## 9. Repair 1: the code, the counts by rule and the second freeze

### 9.1 Code (tests first)

- Record only, before anything else: `26ddca2c` (section 8).
- Red: `86823482`, tests only; 16 of 61 test methods fail (20 failures and 44 errors with their subtests), the other
  45 pass; lease `6558abc817` (`cpu:2`, thread cap 2).
- Green: `def6cb9b`; 61 tests, OK, 0 skipped; lease `66dfe7b841` (`cpu:2`, thread cap 2).
- `service/scheme_inputs.py`: `AMENDMENT_2` (the text of 8.3 as the freeze records it, beside the unchanged
  `PUBLIC_RULE`, whose sha256 `a938f9a5…93f72b28` is that of the rule in the first freeze); `has_gap`,
  `clean_section`, `whole_sentence` (callers: the public freeze); each section of the input carries `source`
  (title, address, licence, the note); `meta` says how to answer and counts the labels; the note of
  `epistemic_certainty` (9.4). The freeze counts more: sections passed over for a gap, sections and documents that
  pass by group, and for each candidate its agreed sentences in the sections that pass before and after (b).
- `service/review_scheme.py`: a section's optional `source` becomes the template's left `source` item, anchored to
  the section's heading (no question, no place in the key, no answer); `build` counts them. **`public_text` is no
  longer taken on its word (m4):** with it, every section must name its source (title, an http or https address,
  a licence) and `frozen` must name the inputs of the freeze, each with a sha256; else the build refuses and
  writes nothing. An input of MV-43's form reads as before: its pinned digest test is unchanged and passes.
  The second half of m4 is a residual (9.6, item 2).

### 9.2 The grid of the amended 3.2 under Amendment 2 (count-only, numbers only)

Lease `dcd1eddedb` (`cpu:4`, thread cap 4; code `def6cb9b`; nothing written). 4 examples a candidate, seed 124001;
5, 6, 7 and 8 examples were not run, as the rule says, because 4 has qualifying points. No candidate is without an
example at any of the 24 points.

| Longest section | Sections that pass (a): arXiv / Gutenberg | Their documents | Passed over for a gap | Fewest eligible examples of a candidate | Sections asked: taken (arXiv + Gutenberg), examples, too few, words |
| --- | --- | --- | --- | --- | --- |
| 400 | 39 / 1 | 17 / 1 | 38 | 3 | 5: 5 (4+1), 50, 5, 1,379 · 6: 6 (5+1), 54, 4, 1,609 · 7: 7 (6+1), 56, 3, 1,743 · 8: 8 (7+1), 58, 1, 2,046 · 9 and 10: 9 (8+1), 59, 1, 2,208 |
| 500 | 47 / 3 | 18 / 3 | 51 | 8 | 5: 5 (3+2), 56, 4, 1,664 · 6: 6 (4+2), 59, 1, 2,141 · **7 to 10: 7 (5+2), 60, 0, 2,621** |
| 600 | 53 / 4 | 19 / 4 | 59 | 11 | 5: 5 (3+2), 56, 2, 2,313 · 6: 6 (4+2), 58, 1, 2,449 · 7 to 10: 7 (5+2), 60, 0, 2,886 |
| 750 | 56 / 8 | 19 / 5 | 70 | 12 | 5: 5 (2+3), 56, 3, 2,268 · 6: 6 (3+3), 58, 2, 2,855 · 7 to 10: 7 (4+3), 60, 0, 3,354 |

- **Against the audit's count:** at 750 words 56 arXiv sections of 19 documents and 8 Gutenberg sections of 5
  documents pass (a), as the audit said. The fewest eligible examples of a candidate there are 12, where the audit
  said "at least 13"; the lane did not look for the one sentence of difference (it would mean reading text), and
  its reading of (b) is the one written down in 8.3 before the count.
- **Qualifying** (2,500 to 3,500 words, no candidate without an example): 13 of the 24 points (500 words with 7 to
  10 sections asked; 600 with 7 to 10; 750 with 6 and with 7 to 10). Fewest too few: 0, at 12 of them. Most
  examples: 60, at all 12. The smaller longest section: 500. The fewer sections: 7.
- **Chosen by the rule: 4 examples a candidate, longest section 500 words, 7 sections, seed 124001.**

### 9.3 The second freeze (made once, before its build)

- **Command** (lease `aa6b596728`, `cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit 0,
  clean checkout at `def6cb9b`): `python -m service.scheme_inputs --public --out
  /work/embed-write/output/moves/mv124b-r313 --sections 7 --examples 4 --longest-words 500 --seed 124001`
- **`freeze.json`** (private): sha256 `1c7a498da29620e5c8aaa33975dce984b25c8921dc8c55871816216e03b17e5f`. Under
  `frozen` it holds `PUBLIC_RULE`, `AMENDMENT_2`, the parameters, the hashes of the six inputs and of the two
  wording files, and the counts below.
- **Population:** 3,360 labelled sentences, 3,322 with both teachers, in 259 sections. At 500 words 101 labelled
  sections are short enough with every sentence found; 51 of them are passed over for a gap in a sentence (all 51
  arXiv); 50 may be shown (47 arXiv of 18 documents, 3 Gutenberg of 3 documents).
- **Page:** 16 candidates (8 roles, 8 marks), 15 with 4 examples each (60 examples), 1 by definition only, 1
  dropped candidate in the appendix; 7 sections of 7 documents (5 arXiv, 2 Gutenberg, each of another book); 2,621
  words on the paper, the two appendices included. `without_example`: 0. `too_few_examples`: 0. Every section has
  its `source` (7 of 7; licences CC BY 4.0 and Public Domain (Project Gutenberg)).

| Kind | Candidate | Nearest neighbour (by the rule) | Same label from both teachers and MV-84, whole pool | … in the 50 sections that may be shown | … of those, whole sentences by (b) | … in the 7 sections taken | Shown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| role | `propose_or_recommend` | `provide_background_or_context` | 55 | 13 | 13 | 4 | 4 |
| role | `state_limitation_or_caveat` | `explain_mechanism_or_cause` | 117 | 22 | 20 | 5 | 4 |
| role | `compare_or_contrast` | `report_finding_or_observation` | 95 | 12 | 11 | 4 | 4 |
| role | `define_or_classify` | `provide_background_or_context` | 141 | 11 | 9 | 5 | 4 |
| role | `describe_method_or_procedure` | `provide_background_or_context` | 332 | 58 | 57 | 13 | 4 |
| role | `report_finding_or_observation` | `provide_background_or_context` | 337 | 50 | 44 | 10 | 4 |
| role | `explain_mechanism_or_cause` | `report_finding_or_observation` | 270 | 14 | 13 | 5 | 4 |
| role | `provide_background_or_context` | `describe_method_or_procedure` | 311 | 78 | 65 | 5 | 4 |
| mark | `hedged` | `epistemic_certainty` | 157 | 8 | 8 | 5 | 4 |
| mark | `epistemic_certainty` | `evaluative` | 0 | 0 | 0 | 0 | 0 |
| mark | `cites_source` | `signposting_or_metadiscourse` | 360 | 72 | 62 | 8 | 4 |
| mark | `quantified` | `cites_source` | 260 | 71 | 65 | 13 | 4 |
| mark | `evaluative` | `comparative_or_contrastive` | 290 | 34 | 32 | 9 | 4 |
| mark | `comparative_or_contrastive` | `evaluative` | 200 | 22 | 21 | 8 | 4 |
| mark | `causal_or_explanatory` | `comparative_or_contrastive` | 460 | 53 | 48 | 14 | 4 |
| mark | `signposting_or_metadiscourse` | `cites_source` | 372 | 55 | 49 | 4 | 4 |

The nearest neighbours and the whole-pool counts are those of the first freeze: Amendment 2 changes neither. Of the
573 agreed sentences in the 50 sections, 56 fail (b) and are no examples (a sentence counts once for each label it
carries). `epistemic_certainty` has no example by rule; under its old name the pool holds 4 sentences on which
both teachers and MV-84 agree, and 21 for `scope_or_limitation`; none is shown. The teachers' kappas on the 8 kept
marks are those of section 4; the reworded mark is the lowest (0.4618), so the freeze did not refuse.

| Section, in the order shown | Group | Words | Sentences | Examples highlighted |
| --- | --- | --- | --- | --- |
| 1 | arxiv | 340 | 20 | 11 |
| 2 | arxiv | 224 | 14 | 8 |
| 3 | arxiv | 135 | 8 | 5 |
| 4 | arxiv | 476 | 22 | 11 |
| 5 | arxiv | 478 | 22 | 9 |
| 6 | gutenberg | 492 | 15 | 8 |
| 7 | gutenberg | 399 | 12 | 8 |

### 9.4 What the page now says, fixed in code before the freeze

- **Bubble of `epistemic_certainty` (M3),** two sentences, figures as MV-122's merged record
  (`docs/discovery/d119-mv122-production-checkpoint-results-r313.md`, "`epistemic_certainty`: read this before
  using the head") and its D-023 audit (PR #1645, issuecomment-7857599312, finding M1) give them: the tagger
  learned this mark under its older name, `boosted`, from labels made by two language models; of its 6,037
  training sentences 1,201 were read under a newer definition, and only 5 of the 53 sentences that both models
  marked lie among those. No example is shown, because no sentence on file was read under the wording shown; of
  the eight marks kept it is the one on which the two models agreed least.
- **First screen (m3),** in `meta`, after the caveat, which stays first: "How to answer" (click or tap a
  highlighted sentence, read the label and its definition in the margin, choose one of the five answers, a note is
  optional) and "Scheme" (16 labels: 8 roles and 8 marks, with a gloss of each word; 15 shown on example sentences,
  1 by its definition only; 1 dropped candidate at the end; counted, not written down). No line above the text and
  no layout of our own.
- **Attribution (m2, Amendment 2 (c)):** a `source` item in the left margin beside each of the 7 headings.

### 9.5 The second build (from the frozen record, unchanged)

- **Command** (lease `33593bfd33`, `cpu:4`, thread cap 4, exit 0; clean checkout at `239eb9e5`):
  `python -m service.review_scheme build --out /work/embed-write/output/moves/mv124b-r313
  --root /work/embed-write/output/moves/mv124b-r313/preview-root --page scheme-public-r313-b`
- **Result:** 16 candidates, 60 examples, 1 by definition only, 1 dropped, 7 sources, 7 sections, 2,621 words; 40
  blocks and 69 margin items (60 examples, 1 definition only, 1 dropped, 7 sources).
- **Hashes (all private, under `/work/embed-write/output/moves/mv124b-r313/`):**
  - `freeze.json`: `1c7a498da29620e5c8aaa33975dce984b25c8921dc8c55871816216e03b17e5f` (the same after the build
    and after the look)
  - `page_sha256` (in the page and its key): `653822c478665532e21da5171950401232ed4c3164675ad84e480aab274f3007`
  - `preview-root/pages/scheme-public-r313-b.html`: `8246647a4cb81a61b0b2672af30d3c4100ba6a4087a187900cf270048b4066f6`
  - `key-scheme-public-r313-b-653822c47866.json`: `13304044e4b6262464203b73361bb0ed981dee57fabf146acc9e90a7ed161b92`
  - `preview-root/pages.json`: `eccfc8e4598328d6f9d6e5326564e0851c40cd825afc974738ff77a770992d8e`
  - template `doc-review/index.html`, unchanged: `4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6`
- **The first build is untouched:** its `freeze.json`, page, key, `pages.json`, `look.json` and `look.mjs` still
  have the hashes of sections 4 to 6, and no file under `mv124-r313/` is newer than the second freeze.
- **Not done, on purpose:** no `review link`, no change to `output/review-server/pages.json`, no restart of the
  review server. The preview root holds `pages.json` and `pages/` and nothing else.

### 9.6 Amendment 2 checked on the built page's own JSON (counts only)

Lease `24db3d11c6` (`cpu:2`, thread cap 2). The check reads the page's `review-data` and the freeze, has its own
regular expressions, and compares its verdicts with the freeze's functions only at the end (the same on all 164
texts).

| Check | Count |
| --- | --- |
| Highlighted sentences (60 bubbles; one sentence carries 3) | 51 |
| … that fail (a) | **0** |
| … that fail (b): fewer than 8 words, lowercase or `(` at the start, no stop at the end, cut at an abbreviation | **0** (0, 0, 0, 0) |
| … shortest, in words | 9 |
| … that end in one of the ten bare strings without being that abbreviation (the other reading of (b) 4) | 1 (an ordinary word of 10 letters) |
| Sentences of the 7 sections, all found in their paragraph on the page | 113 of 113 |
| … that fail (a) | **0** (0 sections) |
| Paragraphs of the page with the pattern of (a) anywhere, between sentences too (stricter than the rule) | 0 of 29 |
| Candidates with examples, and examples of each | 15, 4 each |
| Sections with a complete `source` item (title, note, http address, licence, on the heading) | 7 of 7 |
| The caveat is the first entry of `meta`; "How to answer" and "Scheme" follow | yes |

### 9.7 The look in a real browser (D-079, D-080)

Headless Chromium 141.0.7390.37 against a loopback `service.review_server` on the preview root, started and stopped
by the look's own process ids; lease `7960c739bf` (`cpu:4`, thread cap 4, exit 0). Script and output are private:
`look/look.mjs` (the first build's script, adapted: source items have no answer fields; the first screen and
titles under the status pill are measured), `look/look.json`, 18 screenshots under `look/shots/`
(`{1440,1000,390}-{top,first-selected,source-selected,middle-selected,only-selected,dropped-selected}.png`), all
taken before any answer existed. No network (as in section 6); the page was measured in system fonts.

| Viewport | Anchors exact | Paper equals the frozen blocks | Bubbles opened / visible | Fields and content exact | Overlaps (at rest, selected) | Bubble on the paper | Sideways scroll | Selected bubble off its line (px) | Save and reload | Console or page errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1440×900 | 69/69 | yes | 69/69, 69/69 | 69/69, 69/69 | 0, 0 | 0 | 0 | max 4, median 4 | holds after a reload | 0 |
| 1000×800 | 69/69 | yes | 69/69, 69/69 | 69/69, 69/69 | 0, 0 | 0 | 0 | max 4, median 4 | holds from the server alone | 0 |
| 390×844 | 69/69 | yes | 69/69 in the bottom sheet, 69/69 within the screen | 69/69, 69/69 | n/a | n/a | 0 | n/a (sheet) | holds from the server alone | 0 |

- The 69 are 62 questions and the 7 source items; a source item opens with its title, note and two fields and has
  no answers and no note field (7 of 7 at each width). At 1440 px the sources stand in the left margin, at 1000 px
  in the one column with the template's dashed look, at 390 px in the bottom sheet.
- **First screen:** the caveat, "How to answer" with the five answers and "16 labels: 8 roles … and 8 marks" stand
  under the title at all three widths; no legend strip; the first thing on the paper is the title. The first
  heading starts at 546 of 900 px (1440), 534 of 800 (1000) and 657 of 844 (390).
- **Save and reload, and `summary()`:** as in section 6, with the same synthetic answers: `candidates 16,
  candidates_answered 2, complete false, examples 60, examples_answered 1, comments 1, choices {Keep 1, Rename 1},
  dropped 1, dropped_answered 1, dropped_choices {Leave dropped 0, Keep 1}, definition_only 1,
  definition_only_answered 1`. The synthetic answers were removed; the preview root is as built.
- **m1, measured and not patched:** at 1440 px a line of the title runs under the status pill in 20 of the 62
  selected question bubbles (the audit's count), in 0 at 1000 and 390 px. It is a limit of the shared template (a
  long name without a space in a narrow title row). Screenshot for the template's owner:
  `/work/embed-write/output/moves/mv124b-r313/look/shots/1440-first-selected.png`.

### 9.8 The lane's own reading of the page (LLM-built; not the loop manager's judgment, which is still owed)

The lane opened the 18 screenshots and, after the build, read the page's text once.

- **What a first-time reader meets on the first screen (1440×900):** the title as a question; the italic subtitle
  (a proposal made by language models; one answer for each role or mark is enough; the text is rough as
  converted); then eleven lines of small grey text that begin with "LLM-built; no person has confirmed any label",
  say how to answer, count the labels and gloss "role" and "mark", say what a highlight means, give the reading
  time and list the seven documents with their licences; under a rule the first heading with the document's
  title, its address and licence in the left margin, the first paragraph with two highlighted sentences, and two
  folded bubbles beside them. Everything the ruling asks for is there. It is a dense paragraph (146 words in one run
  with "·" between the entries, as the template sets `meta`), and a reader in a hurry may skip it.
- **The text** now reads as prose. No sentence has a gap where a formula stood; every highlighted sentence is whole
  by the two rules. The five arXiv sections are from five papers and the two Gutenberg sections from two books.
- **What the rules do not catch, counted on the built page (lease `cdbb41ed46`, counts only; nothing was changed
  after seeing it):**
  1. **4 of the 51 highlighted sentences (5 of the 60 bubbles, all in section 5) begin with a citation number in
     square brackets.** Two are the second half of a sentence that the pool's splitter cut after "et al."; two
     begin where the conversion left no author name before the number. Rule (b) 2 as ruled passes them: it tests a
     lowercase letter and `(`, while D-047 rule 2, which it refers to, asks for an uppercase letter or an opening
     quote. Under D-047's wording these 4 would be no examples, and no other highlighted sentence would fail.
  2. Not highlighted, shown because sections are whole: 3 sentences that end where the splitter cut at an
     abbreviation (sections 1 and 5; in section 1 the figure number after it is missing), 2 that begin with a
     citation or footnote number and 1 that begins with a lowercase letter (two of these three are footnote
     lines at the end of section 6).
  3. Section 6 marks italics with underscores in 5 sentences (2 of them highlighted); the headings of sections 6
     and 7 are made by the pool's sectioning and end in a part number.
  4. The bubbles speak the scheme's own rule style, as ruled (median 70 words, the longest 187: the one of
     `epistemic_certainty` with its note). The answers of that bubble and of the dropped one are below the fold at
     1440×900 until a short scroll.
- **Would the lane show this page?** To the loop manager and to the audit: yes, as it is. To the operator: the
  lane would first settle point 1, because a writer will read a sentence that begins with "[n]" as broken, and
  it touches 5 bubbles of 3 candidates. That needs one more rule from the planner (the start of an example as D-047
  rule 2 has it) and a third freeze; the lane did not make it, because a rule added after reading the page is
  exactly what Amendment 2 was to avoid. If the planner prefers the page as it is, section 5 is the one to warn
  about. This is an LLM's reading, not a person's.

### 9.9 Residuals of the repair

1. **Point 1 of 9.8** (4 highlighted sentences begin with a citation number): for the planner; not changed.
2. **m4, the part that is not checked:** `build` now refuses public text that is only claimed, but it cannot tell
   whether the address of a source holds the text shown, nor whether the hashes under `frozen.inputs` are those of
   a public pool. Both would mean that the builder reads the pool (or the network); it reads only its input by
   design, and the freeze that writes the input reads the pool with pinned hashes (I9). A forged input that names
   sources and hashes would pass.
3. **(b) 4 was read on the last word** (8.3). One highlighted sentence ends in an ordinary word whose last letters
   are those of an abbreviation; under the bare reading of the ruling it would be no example.
4. **The audit's "at least 13 eligible examples" is 12 here** at 750 words (9.2); at the chosen 500 words the
   fewest are 8 (`hedged`), and every candidate has its 4.
5. **Attribution:** title, address and licence, no authors (the manifest has none). Whether that is enough for
   CC BY text shown to the operator is for the release. The Gutenberg addresses are those of the plain-text files.
   The note "excerpt, converted; formulas dropped" stands on the two Gutenberg sections too, as ruled.
6. **"In the margin beside it"** in "How to answer" is true at 1440 and 1000 px; at 390 px the bubble is the
   template's bottom sheet.
7. **m1** (9.7) is the template owner's; one screenshot path is given.
8. **Red count:** 16 of 61 test methods failed at `86823482` (20 failures and 44 errors with subtests).
9. **Outside a lease:** reads of this lane's own outputs (hashes, `look.json`, the page's text for 9.8, the first
   session's transcript for 8.1) and of the first freeze's `frozen.rule` for its hash. Every count, the grid, the
   freeze, the build, the checks and the look ran under the leases named.
10. **Owed after this lane (D-023, D-034, D-110 item 1):** a fresh independent audit, the loop manager's judgment
    from the screenshots, and the operator's answer on `MV-43-release`. Nothing is linked live, and nothing is
    shown to the operator by this lane.

seen (second build): private `/work/embed-write/output/moves/mv124b-r313/freeze.json`,
`…/preview-root/pages/scheme-public-r313-b.html`, `…/look/look.json`.

## 10. Repair 2: Planner Amendment 3, fixed before the third session counted or built anything

The second build (section 9, head `a6adc727`) was not audited. Its builder named a residual (9.8 point 1, 9.9
item 1): 4 of its 51 highlighted sentences (5 of 60 bubbles, 3 candidates, all in one section) begin with a citation
number in square brackets, two of them the second half of a sentence that the pool's splitter cut after "et al.";
rule (b) item 2 tests a lowercase letter and `(`, while D-047 asks for an uppercase letter or an opening quote. The
planner agreed that a second audit should not be spent on a page whose builder already names four damaged examples
(the first audit failed the page on damaged examples), and fixed one more rule (supervised round 257; delegated,
D-031; recorded on main at that round's reconcile). **The second build is superseded and was never shown.**

This section, down to 10.2, was committed alone, as a change of this record only, **before** any count, grid,
freeze or build of the third session and before any code of it was written. What the lane knew when it wrote it,
said plainly because this rule is not blind: the lane had read the text of the 7 sections of the second build once
(9.8) and, in its first session, the 6 sections of the first build as its screenshots showed them; it had counted
the 4 sentences itself and reported them. The planner made the rule from those reported counts alone; the lane did
not choose it. Sections 1 to 9 stand as written, but for the paragraph under the title, which now names three
builds.

### 10.1 Planner Amendment 3 (round 257), with the exact reading the code will give it

**(b2) Example rule, added to (b) of Planner Amendment 2.** A sentence is an example only if, besides the frozen
rule of 3.1 and (b) of 8.3:

1. **it starts with an uppercase letter or an opening quotation mark** (D-047 item 1, "shown placement sentences
   must be whole"). Reading: the first character of the sentence in the builder's display form
   (`review_placement.show`, as in 8.3) is an uppercase letter (`str.isupper`) or one of the six opening quotes
   that D-047's own code in `service/review_placement.py` takes (`"` `'` `“` `‘` `«` `„`); the freeze calls that
   code and has no list of its own. A sentence that starts with a digit, a bracket of any kind, an underscore or
   any other sign is no example. (b) item 2 (no lowercase letter, no `(`) stays in the rule and is now implied.
2. **the sentence before it in the same section, if there is one, does not end in one of the abbreviations listed
   in (b)** (so the second half of a cut sentence is no example). Reading (the lane's, written before any count):
   "the sentence before it" is the sentence that stands directly before it in the section's reading order as the
   pool splits the section, labelled or not, also where that sentence is the last of the paragraph before; the
   first sentence of a section has none, and a sentence of another section is never looked at. The test on that
   sentence is the test of (b) item 4 as 8.3 reads it, in the same display form: it ends in one of `Fig.` `Eq.`
   `Sec.` `Ref.` `Tab.` `e.g.` `i.e.` `cf.` `vs.` `al.` on its last word, with no letter directly before the
   abbreviation, upper and lower case alike.

A sentence that fails (b2) is no example; it stays in the text if its section is shown. (b2) does not pass a
section over.

**(a2) Nothing else changes.** The section rule (a), the rest of (b), the attribution (c), the first-screen text
and the bubble of `epistemic_certainty` stay as they are. The parameters follow rule (d) of 8.3 unchanged: for 4, 5,
6, 7, 8 examples a candidate in this order, the grid longest section ∈ {400, 500, 600, 750} words × sections ∈ {5,
6, 7, 8, 9, 10}, `--count-only`, numbers only, now over the sections that pass (a) and the sentences that pass (b)
and (b2); the smallest number of examples at which a point has 2,500 to 3,500 words and no candidate without an
example; among that number's points the fewest candidates with too few examples, then the most examples, then the
smaller longest section, then the fewer sections. Seed 124001. If no number up to 8 has such a point, or a
candidate other than `epistemic_certainty` is left without an example at the point the rule gives, the lane writes
a blocked result and relaxes nothing.

**(e2) Where.** A new private folder `/work/embed-write/output/moves/mv124c-r313/` (`freeze.json`,
`preview-root/`, `look/`) and the page name `scheme-public-r313-c`. Nothing under
`/work/embed-write/output/moves/mv124-r313/` or `/work/embed-write/output/moves/mv124b-r313/` is touched; the
record keeps the hashes of both.

**What the rule may do that the lane can say before counting.** The grid of 9.2 is run again, so the page may come
out with other parameters, other sections and other examples than the second build; nothing of the second build is
carried over by hand. Sentences of the Gutenberg group that begin with an underscore (the mark of italics in that
text) or with a footnote number are no examples under item 1. How many sentences each item removes is counted by
the freeze and given in 10.3.

### 10.2 What a reader of the page still meets, and no rule removes

The planner's ruling names four kinds of roughness that stay, because sections are shown whole and no rule is
added for them; the audit judges whether they matter. Each is counted on the third build as it was on the second
(9.8 points 2 and 3), and the counts are given in 10.7:

1. sentences cut at an abbreviation that are shown and not highlighted;
2. footnote lines at a section's end;
3. underscores that mark italics in Gutenberg text;
4. headings made by the pool's sectioning.

### 10.3 The code, the grid by rule and the third freeze (made once, before its build)

**Code (tests first).**

- Record only, before anything else: `c55193b9` (10 to 10.2).
- Red: `0ec2facb`, tests only; 6 of 67 test methods fail (1 failure and 37 errors with their subtests), the other 61
  pass; lease `eaaaf20079` (`cpu:2`, thread cap 2).
- Green: `dedcd420`; 67 tests, OK, 0 skipped; lease `49682f027b` (`cpu:2`, thread cap 2).
- **One correction to the red tests, made in the green commit and said here:** in the invented pool of the tests
  the sentence that starts with a citation number stood only in sections that give no example, and such a section
  is never drawn, so the assertion "it stays in the text" could not hold (first green run, lease `385f57ee59`: 1
  failure, the test's own). The invented sentence was moved to another place of the same pool; no assertion was
  weakened. The corrected tests fail on the code of `0ec2facb` in the same 6 methods (lease `10beec72ef`), and each
  of the three cases (a start that is not whole; after a cut sentence in the same paragraph; after one that ends
  the paragraph before) takes at least one invented example (lease `4c30602750`).
- `service/scheme_inputs.py`: `AMENDMENT_3` (the text of 10.1 as the freeze records it, beside the unchanged
  `PUBLIC_RULE`, sha256 `a938f9a5…93f72b28`, and the unchanged `AMENDMENT_2`, sha256 `71a8e179…79b4b048`, both as
  the second freeze holds them); `starts_whole` (D-047's own code, `review_placement._opens`),
  `cut_at_abbreviation`, `may_be_example` (callers: the public freeze). The freeze counts for each candidate its
  agreed sentences before (b), after (b) and after (b2), and what each half of (b2) took.
- `service/review_scheme.py` and `tests/test_review_scheme.py` are not changed; the MV-43 digest test is byte for
  byte that of the audited head and passes.

**The grid of the amended 3.2 under Amendments 2 and 3** (lease `1de4d50390`, `cpu:4`, thread cap 4; code
`dedcd420`; count-only, numbers only, nothing written). 4 examples a candidate, seed 124001; 5, 6, 7 and 8 examples
were not run, as the rule says, because 4 has qualifying points. No candidate is without an example at any of the
24 points.

| Longest section | Sections that pass (a): arXiv / Gutenberg | Their documents | Passed over for a gap | Fewest eligible examples of a candidate | Sections asked: taken (arXiv + Gutenberg), examples, too few, words |
| --- | --- | --- | --- | --- | --- |
| 400 | 39 / 1 | 17 / 1 | 38 | 3 | 5: 5 (4+1), 50, 5, 1,379 · 6: 6 (5+1), 54, 4, 1,609 · 7: 7 (6+1), 56, 3, 1,743 · 8: 8 (7+1), 58, 1, 2,046 · 9 and 10: 9 (8+1), 59, 1, 2,208 |
| 500 | 47 / 3 | 18 / 3 | 51 | 8 | 5: 5 (3+2), 56, 4, 1,664 · 6: 6 (4+2), 59, 1, 2,141 · **7 to 10: 7 (5+2), 60, 0, 2,621** |
| 600 | 53 / 4 | 19 / 4 | 59 | 11 | 5: 5 (3+2), 56, 2, 2,313 · 6: 6 (4+2), 58, 1, 2,449 · 7 to 10: 7 (5+2), 60, 0, 2,886 |
| 750 | 56 / 8 | 19 / 5 | 70 | 12 | 5: 5 (2+3), 56, 3, 2,268 · 6: 6 (3+3), 58, 2, 2,855 · 7 to 10: 7 (4+3), 60, 0, 3,354 |

- Every number of this table equals that of 9.2: (b2) takes sentences from the examples that may be drawn, but at
  no point enough to change which sections the rule takes, how many examples it finds, or the candidate with the
  fewest (`hedged`, which loses none).
- **Qualifying** (2,500 to 3,500 words, no candidate without an example): 13 of the 24 points, as in 9.2. Fewest
  too few: 0, at 12 of them. Most examples: 60, at all 12. The smaller longest section: 500. The fewer sections: 7.
- **Chosen by the rule: 4 examples a candidate, longest section 500 words, 7 sections, seed 124001** (the
  parameters of the second freeze; the rule gave them again, nothing was carried over).

**The third freeze.**

- **Command** (lease `03e1ba7696`, `cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit 0,
  clean checkout at `dedcd420`): `python -m service.scheme_inputs --public --out
  /work/embed-write/output/moves/mv124c-r313 --sections 7 --examples 4 --longest-words 500 --seed 124001`
- **`freeze.json`** (private): sha256 `eaaeecb7e4ab500fa0f3eb76a6807145af3a5e93f11cc08b5c98a89c3909a98e`. Under
  `frozen` it holds `PUBLIC_RULE`, `AMENDMENT_2`, `AMENDMENT_3` (sha256 `b0858f63…3750ffe9`), the parameters, the
  hashes of the six inputs and of the two wording files (the same as in the second freeze), and the counts below
  (read under lease `a6cbd283d4`, numbers only).
- **Population:** as in 9.3: 3,360 labelled sentences, 3,322 with both teachers, in 259 sections; at 500 words 50
  sections may be shown (47 arXiv of 18 documents, 3 Gutenberg of 3 documents), 51 are passed over for a gap.
- **What (b2) took, in the 50 sections** (a sentence counts once for each label it carries): of the 573 agreed
  sentences 517 are whole by (b); of those, 28 are no examples by (b2), which leaves 489. 24 fail the start
  (item 1), 15 stand directly after a sentence cut at an abbreviation (item 2), 11 of them both.
- **Page:** 16 candidates (8 roles, 8 marks), 15 with 4 examples each (60 examples on 49 sentences), 1 by
  definition only, 1 dropped candidate in the appendix; 7 sections of 7 documents (5 arXiv, 2 Gutenberg, each of
  another book); 2,621 words on the paper, the two appendices included. `without_example`: 0.
  `too_few_examples`: 0. Every section has its `source` (7 of 7; licences CC BY 4.0 and Public Domain (Project
  Gutenberg)).
- **Against the second freeze** (compared by code, no text read): the same 7 sections in the same order; the
  candidates with their wording, the first-screen text (`meta`), the dropped candidate and the bubble of
  `epistemic_certainty` are equal field for field. The examples differ in every section, because the seeded draw
  now runs over other sentences: 33 of the 113 sentences carry other labels than in the second freeze.

| Kind | Candidate | Nearest neighbour (by the rule) | Same label from both teachers and MV-84, whole pool | … in the 50 sections that may be shown | … of those, whole sentences by (b) | … of those, examples by (b2) | … in the 7 sections taken | Shown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| role | `propose_or_recommend` | `provide_background_or_context` | 55 | 13 | 13 | 13 | 4 | 4 |
| role | `state_limitation_or_caveat` | `explain_mechanism_or_cause` | 117 | 22 | 20 | 20 | 5 | 4 |
| role | `compare_or_contrast` | `report_finding_or_observation` | 95 | 12 | 11 | 11 | 4 | 4 |
| role | `define_or_classify` | `provide_background_or_context` | 141 | 11 | 9 | 9 | 5 | 4 |
| role | `describe_method_or_procedure` | `provide_background_or_context` | 332 | 58 | 57 | 54 | 10 | 4 |
| role | `report_finding_or_observation` | `provide_background_or_context` | 337 | 50 | 44 | 42 | 9 | 4 |
| role | `explain_mechanism_or_cause` | `report_finding_or_observation` | 270 | 14 | 13 | 13 | 5 | 4 |
| role | `provide_background_or_context` | `describe_method_or_procedure` | 311 | 78 | 65 | 64 | 5 | 4 |
| mark | `hedged` | `epistemic_certainty` | 157 | 8 | 8 | 8 | 5 | 4 |
| mark | `epistemic_certainty` | `evaluative` | 0 | 0 | 0 | 0 | 0 | 0 |
| mark | `cites_source` | `signposting_or_metadiscourse` | 360 | 72 | 62 | 54 | 4 | 4 |
| mark | `quantified` | `cites_source` | 260 | 71 | 65 | 59 | 10 | 4 |
| mark | `evaluative` | `comparative_or_contrastive` | 290 | 34 | 32 | 31 | 9 | 4 |
| mark | `comparative_or_contrastive` | `evaluative` | 200 | 22 | 21 | 19 | 7 | 4 |
| mark | `causal_or_explanatory` | `comparative_or_contrastive` | 460 | 53 | 48 | 44 | 12 | 4 |
| mark | `signposting_or_metadiscourse` | `cites_source` | 372 | 55 | 49 | 48 | 4 | 4 |

`epistemic_certainty` has no example by rule; under its old name the pool holds 4 sentences on which both teachers
and MV-84 agree, and 21 for `scope_or_limitation`; none is shown. The teachers' kappas on the 8 kept marks are
those of section 4; the reworded mark is the lowest (0.4618), so the freeze did not refuse.

| Section, in the order shown | Group | Words | Sentences | Examples highlighted |
| --- | --- | --- | --- | --- |
| 1 | arxiv | 340 | 20 | 13 |
| 2 | arxiv | 224 | 14 | 9 |
| 3 | arxiv | 135 | 8 | 7 |
| 4 | arxiv | 476 | 22 | 11 |
| 5 | arxiv | 478 | 22 | 3 |
| 6 | gutenberg | 492 | 15 | 7 |
| 7 | gutenberg | 399 | 12 | 10 |

### 10.4 The third build (from the frozen record, unchanged)

- **Command** (lease `44728e0b67`, `cpu:4`, thread cap 4, exit 0; clean checkout at `5adb19f6`):
  `python -m service.review_scheme build --out /work/embed-write/output/moves/mv124c-r313
  --root /work/embed-write/output/moves/mv124c-r313/preview-root --page scheme-public-r313-c`
- **Result:** 16 candidates, 60 examples, 1 by definition only, 1 dropped, 7 sources, 7 sections, 2,621 words; 40
  blocks and 69 margin items (60 examples, 1 definition only, 1 dropped, 7 sources).
- **Hashes (all private, under `/work/embed-write/output/moves/mv124c-r313/`):**
  - `freeze.json`: `eaaeecb7e4ab500fa0f3eb76a6807145af3a5e93f11cc08b5c98a89c3909a98e` (the same after the build
    and after the look)
  - `page_sha256` (in the page and its key): `fea340361e4af62b62f30037fbd8e40a133664c99a8c43e0e539ad8a983877ec`
  - `preview-root/pages/scheme-public-r313-c.html`: `a2bf75720cdb5435ca2bd61e4025abeadff0184c74333069e3edec766943cdfe`
  - `key-scheme-public-r313-c-fea340361e4a.json`: `0a7135575ee92d8187cb21fc8987b1467ee49d9e0bb75328bb66e5a5b1d9ac45`
  - `preview-root/pages.json`: `2a190b664096dad23ce93382f052a397c1d94004faa8deb885969becc1fcfca5`
  - template `doc-review/index.html`, unchanged: `4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6`
- **The first and the second build are untouched:** no file under `mv124-r313/` or `mv124b-r313/` is newer than
  the third freeze, and their `freeze.json` have the hashes of sections 4 and 9.3. One file was read from the
  second build and copied: its `look/look.mjs` (the look's script, no text of the pool), and its other scripts
  were the model for those of the third.
- **Not done, on purpose:** no `review link`, no change to `output/review-server/pages.json`, no restart of the
  review server. The preview root holds `pages.json` and `pages/` and nothing else.

### 10.5 Amendments 2 and 3 checked on the built page's own JSON (counts only)

Lease `5a694f0909` (`cpu:2`, thread cap 2). The check reads the page's `review-data` and the freeze, has its own
regular expressions and its own list of opening quotes, and compares its verdicts with the freeze's functions only
at the end (the same on all 113 sentences). (b2) item 2 is checked twice: from the page alone (the text that
stands before a highlight in its section, in its paragraph block or the paragraph blocks before it) and by the
sentences as the pool splits them.

| Check | Count |
| --- | --- |
| Highlighted sentences (60 bubbles; one sentence carries 3) | 49 |
| … that fail (a) | **0** |
| … that fail (b): fewer than 8 words, lowercase or `(` at the start, no stop at the end, cut at an abbreviation | **0** (0, 0, 0, 0) |
| … that fail (b2) item 1: no uppercase letter or opening quote at the start | **0** (49 start with an uppercase letter, 0 with a quote, 0 with a square bracket, a digit or an underscore) |
| … that fail (b2) item 2: directly after a sentence cut at an abbreviation | **0** by the page's text, **0** by the pool's sentences (1 highlighted sentence is the first of its section) |
| … that fail (a), (b) or (b2); bubbles on such a sentence | **0**; 0 |
| … shortest, in words | 9 |
| … that end in one of the ten bare strings without being that abbreviation (the other reading of (b) 4) | 1 (an ordinary word) |
| Sentences of the 7 sections, all found in their paragraph on the page | 113 of 113 |
| … that fail (a) | **0** (0 sections) |
| … that may be examples by (b) and (b2), labelled or not | 92 (99 by (b) alone) |
| Paragraphs of the page with the pattern of (a) anywhere, between sentences too (stricter than the rule) | 0 of 29 |
| Candidates with examples, and examples of each | 15, 4 each; `epistemic_certainty` by its definition only |
| Sections with a complete `source` item (title, note, http address, licence, on the heading) | 7 of 7 |
| The caveat is the first entry of `meta`; "How to answer" and "Scheme" follow | yes |

### 10.6 The look in a real browser (D-079, D-080)

Headless Chromium 141.0.7390.37 against a loopback `service.review_server` on the preview root, started and stopped
by the look's own process ids; lease `94e1d0873c` (`cpu:4`, thread cap 4, exit 0). Script and output are private:
`look/look.mjs` (the second build's script, byte for byte), `look/look.json`, 18 screenshots under `look/shots/`
(`{1440,1000,390}-{top,first-selected,source-selected,middle-selected,only-selected,dropped-selected}.png`), all
taken before any answer existed. No network (as in section 6); the page was measured in system fonts.

| Viewport | Anchors exact | Paper equals the frozen blocks | Bubbles opened / visible | Fields and content exact | Overlaps (at rest, selected) | Bubble on the paper | Sideways scroll | Selected bubble off its line (px) | Save and reload | Console or page errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1440×900 | 69/69 | yes | 69/69, 69/69 | 69/69, 69/69 | 0, 0 | 0 | 0 | max 4, median 4 | holds after a reload | 0 |
| 1000×800 | 69/69 | yes | 69/69, 69/69 | 69/69, 69/69 | 0, 0 | 0 | 0 | max 4, median 4 | holds from the server alone | 0 |
| 390×844 | 69/69 | yes | 69/69 in the bottom sheet, 69/69 within the screen | 69/69, 69/69 | n/a | n/a | 0 | n/a (sheet) | holds from the server alone | 0 |

- The 69 are 62 questions and the 7 source items (7 of 7 open at each width, with title, note and two fields).
- **First screen:** as in 9.7, since `meta` is unchanged: the caveat, "How to answer" and "16 labels: 8 roles …
  and 8 marks" stand under the title at all three widths; the first heading starts at 546 of 900 px (1440), 534 of
  800 (1000) and 657 of 844 (390).
- **Save and reload, and `summary()`:** with the same synthetic answers as before: `candidates 16,
  candidates_answered 2, complete false, examples 60, examples_answered 1, comments 1, choices {Keep 1, Rename 1},
  dropped 1, dropped_answered 1, dropped_choices {Leave dropped 0, Keep 1}, definition_only 1,
  definition_only_answered 1`. The synthetic answers were removed; the preview root is as built.
- **m1, measured and not patched:** at 1440 px a line of the title runs under the status pill in 20 of the 62
  selected question bubbles, in 0 at 1000 and 390 px; a limit of the shared template. Screenshot for the
  template's owner: `/work/embed-write/output/moves/mv124c-r313/look/shots/1440-first-selected.png`.

### 10.7 What a reader of the page still meets, counted on the third build (10.2)

Lease `b2ea4650a2` (`cpu:2`, thread cap 2; counts only). Nothing was changed after seeing these; no rule is added
for them, as ruled.

| Kind | On the page | Highlighted among them |
| --- | --- | --- |
| 1. Sentences cut at an abbreviation, shown and not highlighted | 3 (sections 1 and 5); each is followed in its section by its second half, 3 more sentences | 0, and 0 of the second halves |
| 2. Footnote lines at a section's end (the paragraphs that close a section and hold no sentence with an uppercase letter or opening quote at its start) | 2, both at the end of section 6 | 0 |
| 3. Sentences with underscores that mark italics in Gutenberg text | 5, all in section 6 | 1 |
| 4. Headings made by the pool's sectioning (they end in a part number) | 2 of 7 (sections 6 and 7) | n/a |

Beside these: 7 of the 113 sentences do not start with an uppercase letter or an opening quote (6 with a citation
or footnote number in square brackets, 1 with a lowercase letter; 5 in section 5, 2 in section 6, the two
footnote lines of kind 2 among them), and none is highlighted; in the second build 4 of them were. Section 5 is
the roughest: 7 of its 22 sentences are a cut sentence or start with a citation number, and it carries 3
highlighted sentences (9 in the second build). Highlighted sentences by section: 11 of 20, 6 of 14, 6 of 8, 9 of
22, 3 of 22, 5 of 15, 9 of 12.

### 10.8 The lane's own reading of the page (LLM-built; not the loop manager's judgment, which is still owed)

The lane opened 8 of the 18 screenshots (at 1440 px the top, the first example, a middle example, the
definition-only bubble and the dropped candidate; at 1000 px the first example; at 390 px the top and the first
example) and, after the build, read the page's text once.

- **First screen:** as described in 9.8; it is the same text. Title, italic subtitle, the dense `meta` paragraph
  (146 words) that begins with the caveat, says how to answer and counts the labels; then the first heading with
  its source in the left margin and the first highlighted sentences with folded bubbles beside them.
- **The examples:** every one of the 49 highlighted sentences reads as a whole sentence: it starts with an
  uppercase letter, ends in a stop, has no gap, and none is the tail of a sentence cut before it. The damage that
  the second build's residual named is gone from the examples.
- **The text between the examples** is as rough as 10.7 counts it. Section 5 (dense with citation numbers) reads broken in
  places: sentences end at an abbreviation and the next begins with a
  number in square brackets. None of these is highlighted, the subtitle says "The text is rough as converted",
  and the source item beside the heading says "excerpt, converted". A writer will still notice it.
- **Not a matter of form, and left to the reader by design:** whether a label fits its sentence. A few will
  be argued with (a mark on a sentence where its wording is faint); that is the question the page asks.
- **Would the lane show this page?** Yes: to the audit and the loop manager as it is, and, if they agree, to the
  operator. The one place the lane would point to beforehand is section 5. This is an LLM's reading, not a
  person's.

### 10.9 Residuals of repair 2

1. **The roughness of 10.7** stays by ruling; the audit judges whether it matters. Section 5 is the place.
2. **(b2) was not made blind** (10): the lane had read the second build's text and named the 4 sentences; the
   planner made the rule from the lane's counts. What the rule could not steer: which sections are taken (the same
   7 as before, by the unchanged greedy rule) and which sentences the seeded draw keeps.
3. **The readings of (b2)** are the lane's, written in 10.1 before any count: "the sentence before it" crosses a
   paragraph's end inside the section; the opening quotes are the six of D-047's code. Under (b2) item 2 a whole
   sentence that stands after a cut one is no example either (1 such sentence in section 1, where the cut sentence
   lost only a figure number).
4. **One correction to the red tests** (10.3), in the invented pool only; the red count stands as measured: 6 of 67
   test methods at `0ec2facb`.
5. **Unchanged from repair 1** (9.9): m4's unchecked part (a forged input that names sources and hashes would
   pass); (b) item 4 read on the last word (1 highlighted sentence ends in an ordinary word with those letters);
   attribution without authors; "in the margin beside it" is the bottom sheet at 390 px; the bubble of
   `epistemic_certainty` (187 words) and the dropped one have their answers below the fold at 1440×900 until a
   short scroll; m1 is the template owner's.
6. **Outside a lease:** reads of this lane's own outputs (hashes, `look.json`, the screenshots, the page's text for
   10.8). One lease (`f071373217`) ended on a slip in the lane's own counting script and printed nothing; the
   counts of 10.7 are those of the corrected script. Every count, the grid, the freeze, the build, the checks and
   the look ran under the leases named.
7. **Owed after this lane (D-023, D-034, D-110 item 1):** a fresh independent audit, the loop manager's judgment
   from the screenshots, and the operator's answer on `MV-43-release`. Nothing is linked live, and nothing is
   shown to the operator by this lane.

seen (third build): private `/work/embed-write/output/moves/mv124c-r313/freeze.json`,
`…/preview-root/pages/scheme-public-r313-c.html`, `…/look/look.json`.
