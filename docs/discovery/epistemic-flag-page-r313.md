# EP-46 flag-usefulness page (R313/A78)

**LLM-built, no expert judgment.** The flags come from a single LLM critic (deepseek-v4-flash, D-019 trial model,
the frozen EP-43 prompt version 2, hash `5a48839b…371714`, temperature 0; label derived by
`experiments.epistemic_critic2`). The page, its code and this record were made by an LLM executor. The operator's
marks are the result; none exist yet and none were made here. Counts only: no corpus sentence, heading, title or
document name appears here.

## What was built

- `service/review_flags.py` with commands `freeze`, `label`, `build`, `summary` (caller: its own command line);
  page asset `service/review_pages_assets/flags.{html,js}`; reuses `review_pages._register` and the review
  server's per-page answer store. Tests: `tests/test_review_flags.py` (synthetic only).
- Freeze file `freeze.json` (private folder), sha256
  `595641778034b116eddb45e02eacdd17126fd87e9a8fa15a27ca81ae86851c14`, written before any critic call on corpus text.

## Document choice and labels

- Split: `experiments.g02_notes.split_documents(ids, 0.5, 0)` on the sorted relative paths of `converted/**/*.md`;
  the split id equals the frame's `doc_id` (both are that relative path); all 65 map. 33 training, 32 held out.
- Training documents with at least 150 units: 21; 14 of them are EP-43 pilot or fresh-sample documents and are
  ordered last. The first document of the seeded order (seed 7307) qualified: 235 units, 235 calls (cap 1,200),
  no errors. Labels: grounds_given 88, grounds_not_given 84, not_a_claim 63, unanswered 0.
- Items: a seeded 20 of the 84 flags and a seeded 10 of the 88 controls, shuffled once; page data hash
  `384ac230…49ef0d`. The key (`key-flags-r313.json`) stays in the private folder.
- Peak memory of the label run: 40 MiB (frame streamed, one document held). Smoke call before: 1.

## How to build and summarise

```
python -m service.review_flags build   --out OUT --corpus V3 --root SERVED_ROOT   # planner, after the D-023 audit
python -m service.review_flags summary --out OUT --answers SERVED_ROOT/answers.json
```

Summary: precision = useful flags / answered flags (unsure counts as not useful, reported separately); control
rate = useful controls / answered controls; lift = precision - control rate. KILL if precision < 0.5 or lift < 0.2,
else KEEP; "not decided" under 16 answered flags or 8 answered controls. Prints counts and figures only.

## Seen

Built once into the private folder's own root (not the served root) and opened in headless Chromium through a
loopback review server: 30 items, each with its passage and boxed marked sentence; word-list highlights in 18 of
the 30 (32 hits; 12 passages have no word-list hit); one identical wording on every item; one answer saved, status
"Saved", and survived a reload ("Saved answers restored", 1 of 30). No page errors. That test answer was then deleted.

## What it does not show

- Nothing about usefulness until the operator marks the page; this is one document of one area.
- A single LLM critic; the two EP-43 critics are never combined. Controls are claims the critic did not flag, not
  random sentences.
- The page is not served: a strong-model audit and the loop manager's check come first (D-023).

## Repair after audit 1 (2026-12-06, R313/A79)

The D-023 strong-model audit 1 of the built page read FAIL with four material findings (F1 to F4). This repair
changes display and wording only: no critic call, the freeze, labels, frozen wording, question and choices are
unchanged (a test asserts them against the freeze values). LLM-built, no expert judgment; a single LLM critic.

- **F1 display cleaning.** The page now shows cleaned text; the critic saw the raw unit. Rule-based, each rule
  with a synthetic test, none keyed to this document; highlights are computed on the displayed text. Items of the
  rebuilt 30 that each rule touched: inline math as plain text 6; leading list-marker or stray-symbol debris 7;
  a unit ending in an abbreviation joined with its continuation 2 (only when the next unit starts lower-case or
  with a digit; where the frame lost the continuation nothing is glued); running page header dropped as heading,
  falling back to the previous real heading 1; stray leading punctuation of a heading 3.
- **Amendment (planner ruling, delegated D-031; recorded before any answer existed).** `OUT/amend.json` lists one
  unit whose marked text is truncated in the frame itself (reason "unit truncated in the frame"); sha256
  `e596cf9dcfc3d5a442e568c52dc4bda081ea17b0a3dd614bf70357f739906bf7`, recorded in the key. `pick` skips amended
  rows and fills from the next positions of the same seeded permutation of that kind, so the other 29 chosen units
  are unchanged; 1 unit replaced by amendment.
- **F2.** `build --title TEXT` (private page only); without it the page shows no document line. The private build
  passed the report's title read from the converted file's title page.
- **F3.** The intro is six plain lines: what the items are (most flagged by the LLM, some not, unmarked), what
  useful and not useful mean, unsure and the optional note, size and saving, shared passages, the box and the
  highlights. `page_sha256` now covers title and intro.
- **F4 and minors.** The sticky status always shows the count and says plainly when all are answered; a closing
  line lists unanswered item numbers. Notes save while typing (short delay); saved marks from a different page
  hash are ignored on resume; the internal row id comment is gone.
- Rebuilt page `flags-r313-b` in the private folder `flags-r313-b/` (not served): page data hash
  `47482bff234f51536743bc0e96e706904665b9850bebc7ab120fb7ffd4985a39`; 20 flags, 10 controls; build peak memory
  39 MiB (one document held).
- **Seen** in headless Chromium at 1280 and 390 px through a loopback server on port 8799: 30 items, each boxed;
  answer and typed note saved and survived reload; the status read "Saved · 1 of 30 answered", then "29 of 30"
  with the closing line naming the one unanswered item, then the all-answered text; no page errors, no horizontal
  overflow. Test answers and history were then deleted.
- **Left on the page** (display, counts by position): two context units end cut off after an abbreviation because
  the frame lost their continuation (items 3 and 24); one context unit keeps a garbled OCR quantity after math
  cleaning (item 25); OCR misspellings in a heading and some words remain (not cleaned by design).

## FL-02: review comments (A203)

Row FL-02 (D-065): the 30 items of `flags-r313-c` as one reading column with a review-comment card per target
sentence. LLM-built, a single LLM reviewer (deepseek-v4-flash, temperature 0); no expert judgment; not gate
evidence. Counts and hashes only.

- **Source check.** The c key holds 30 items (20 flags, 10 controls); rebuilding the page data with
  `review_flags`' own functions gives page data hash `47482bff…` again, so the passages are the audited ones.
- **Freeze** (before the first call): `freeze.json` sha256 `0c3899b6…`; prompt sha256
  `c7aba58dffb526720b12fa632c0b9012281b134c4775aa7d0a58f5c94e9dd3e4`; module sha256
  `7955e83038d32fd2c96d62f6b6ab8115daaf1f5ae84eac15431386b4c7146f7f`; 30 item hashes (sha256 of each passage as
  sent). The module was not changed after the freeze.
- **Comments:** one pass, 30 calls, 0 retries, 0 failed, 0 stops; comment lengths 145 to 233 characters (median
  186). `comments.jsonl` sha256 `c784ec31…`.
- **Beside, deciding nothing:** the `grounds` answer equals the critic's verdict on 20 of 20 flags and 1 of 10
  controls (9 control comments say the grounds are not given). So the controls' comments mostly ask for grounds
  too: the form is blind, and the content is not neutral.
- **Page** `flags-r313-d` built privately (not served): 11 paragraphs, 126 sentences, 9 gap marks, 30 highlights
  and 30 cards; page data hash `7ce1b4445d04c3b15bd097c56f4084db6417a0a0aab26f8273388bb2c2eb4111`; 40,881 bytes.
  The key `key-flags-r313-d.json` (sha256 `f358e57b…`) has the c key's ids, rows and kinds.
- **Seen** with `editor/demo/flag-comments-check.js` in headless Chromium through a loopback review server on the
  private root, light and dark at 1280x900 and 1366x768: 30 highlights, 30 cards, 30 connectors, each connector
  starting on its highlight and ending on its card, 0 card overlaps, 0 cards above their highlight, 19 cards pushed
  down in document order; a click on a card and on a highlight each focus both; Tab reaches the 90 card buttons
  with a visible outline; save and restore through `/api/answer/<page>`; all-answered end state; at 800 px the cards
  sit below their paragraph and the connectors are hidden. Test answers were then deleted.
- **Contrast** (WCAG 2, computed from the page's styles): light text 15.65 on paper and cards, 11.28 on the
  highlight, 8.78 on the focused highlight, smallest text pair 8.73 (pressed button); highlight 1.39 and focused
  highlight 1.78 against the paper. Dark text 16.91 on paper, 7.95 on the highlight (the focused highlight keeps
  the fill and adds a ring, 10.99), smallest text pair 7.95; highlight 2.13 against the paper.
- **Still awkward:** the connector's flat leg runs under the rest of the highlight's last line (dashed and light
  unless focused); highlighted sentences that follow each other are told apart only by a thin start edge; with 19
  of 30 cards pushed down, a card can sit a screen below its highlight in the densest paragraphs (click brings it
  into view).
