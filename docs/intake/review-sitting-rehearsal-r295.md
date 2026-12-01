# Review sitting rehearsal (R295/A3, RS-02)

**Input was scripted stand-in, LLM-built (an automated driver typing a fixed marker
`STAND-IN (not an expert's wording)` and cycling keys). It is not an expert judgment
and not G-01/G-02 gate evidence.** Counts only; no corpus text, headings, file names,
manifest entries or page content are recorded.

- Driver: `node tests/browser/review_sitting_smoke.mjs` (headless Chromium 1194 over
  DevTools; real `service.review_server` on 127.0.0.1:8752; private root
  `output/review-rehearsal/root`, gitignored; real candidate-3 sample, 21 files).
- Base: ea2e316. Head: the PR head commit (code identical to the run below).
- Flow: docs/expert-first-sitting.md operator steps 1–2, 4–5 and expert steps 1–3.

## Steps (final run)

| Step | Result | Counts |
| --- | --- | --- |
| prepare (draft manifest, genre page) | PASS | drawn 100, repeat 10, genre page 9,649 B |
| server start/status | PASS | running 1 |
| genre page (edit, Tab, Saved, reload) | PASS | placeholder fields 0, marker fields 15, tab 1, resumed 1 |
| final-sample (import genre, final manifest, first page) | PASS | 0 placeholders remain, drawn 100, repeat 10, first page 63,917 B |
| first-labels (keys only, resume at 40, Return to unlabelled) | PASS | labelled 100, skip events 7, undo events 3, label events 103, resumed 1 |
| imports + repeat | PASS | first import 100, re-import delta 0, repeat import 10, repeat page 13,068 B, first answers shown 0 |
| G-01 draft (`experiments.g01_draft`) | PASS (stopped) | compatible pre-labels 0, draft runs 0 — see F-2 |
| cleanup | PASS | server 0, temp profiles 0, wall 68.3 s |

Failure path checked: a failing step prints `FAIL <step> count=1 driver_line=<n>` and
exits 1, still stopping the server and deleting the profile.

## Findings

- **F-1 (product, fixed).** The genre page reported "0 placeholder fields remaining"
  and "Saved" for a move with fewer than two positive examples, but
  `review_import genre` refuses it (`moves[i].positive_examples: invalid genre field`).
  An expert who writes one example per move learns only when the operator's import
  fails. Fix: `genre.js` appends "N moves need at least two positive examples (one per
  line)" to the remaining count. Test:
  `test_genre_page_flags_moves_the_importer_refuses_for_short_examples` (fails before,
  passes after). Found when the driver's first draft replaced the two-line examples box
  with one line.
- **F-2 (residual, data).** The trial pre-labels
  `/work/embed-write/output/r287-trial/prelabels.jsonl` yield 0 records compatible with
  the imported (edited, re-versioned) genre and final manifest, so the G-01 draft step
  was not run. Expected: pre-labels are tied to the genre version they were made with;
  after the expert edits the genre, pre-labels must be regenerated for the new version
  before `experiments.g01_draft`. Neither the sitting doc nor the run sheet says this
  (doc defect for the planner).
- **F-3 (doc, residual).** docs/expert-first-sitting.md does not tell the expert that
  each move needs at least two positive examples (one per line); F-1 now shows it on the
  page, the doc could say it too.
- **F-4 (driver note, by design).** A rerun refuses to start when
  `output/review-rehearsal` exists (by design, to avoid erasing an earlier session);
  archive or delete it before rerunning.
