# MV-124 · The scheme MV-122 trains, shown on public text: freeze, private preview and browser look

Lane R313/A566 (2026-12-18; Claude Code, D-120), row MV-124 of `docs/todo-09-corpus.md`, decisions D-121, D-110
item 1, D-100, D-116, D-117 Option (i), D-119, D-023, D-034, D-079, D-080. Base `0ea716fc`.

Everything here is LLM-built; no person has confirmed any label. This file holds rules, parameters, counts and
hashes only: no sentence, heading, title or document id of the pool is quoted. The page is a private preview and is
linked nowhere (D-110 item 1; dashboard item `MV-43-release`).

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

## 3. The rule of the freeze, written before any count or text

### 3.1 What is shown and what counts as an example

The rule is the constant `PUBLIC_RULE` of `service/scheme_inputs.py` at `345e7eca`, committed before the pool's text
or labels were read by this lane for anything but hashes, key names, array shapes and whole-pool counts. In short:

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

Known when this was written (whole-pool counts from the premise check, lease `4ce981eb3f`, no text): 433 sections
(193 arXiv, 240 Gutenberg) of 40 documents (30, 10); 3,360 labelled sentences, 3,322 with both teachers, in 259
sections; the labelled Gutenberg sections are long (median 1,051 words), so the cap decides how many of them can be
shown whole (1 at 400 words, 3 at 500, 4 at 600, 8 at 750).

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

**What was known when this was written.** The table above and the whole-pool counts of 3.2. No sentence, heading or
document of the pool had been read by the lane, and no freeze existed.
