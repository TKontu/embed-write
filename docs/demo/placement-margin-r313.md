# DE-07 placement in the margin: build and real-report run (R313/A122)

Counts only. The report copy and its sidecar are private under `/work/embed-write/output/demo-r313/`,
never committed, never quoted. No report is named here; no sentence is quoted.

- **Assignment:** R313/A122, row DE-07 (`docs/todo-06-editor.md`), base `57e3a89e1fe4bc14abe366ff4484142b775af838`.
- **Code:** built at `3e9ed44a14c0073f1b451646a6ae454ef16910e8` (clean checkout; recorded in the sidecar header).
- **Built by:** machine. The builder computes nothing new: it reads PL-03's stored scores. No model, no provider
  call, no network. No person has judged any suggestion.

## Inputs (sha256 checked by the builder before reading)

| Input | sha256 |
| --- | --- |
| `output/moves/pl03-r313/candidates.jsonl` (list N) | `830f2dedcc2c13fe923b94a393557fecbe4befdad635127228f6d17ef895f4da` |
| `output/epistemic-corpus-v3/frame.jsonl` | `cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab` |
| `output/op01-r313/out-2/freeze.json` | `e97dea3e94b043a55d4961aa1da9bc1970c684128405ffc555b97d36e5453832` |
| `output/op01-r313/out/freeze.json` | `5008f4e5a1b9dcaeb581cfbb8b69ca6ee9c644a9610f413be4c6334e0b7246a9` |

## Build: `python -m service.demo_placement build`

- **Candidates passed over:** 1 of the freeze's 15, rank 0, because it is the OP-01 page report. The chosen
  report is rank 1, so the first freeze's report (rank 12) was never reached. Neither OP-01 report was opened.
- **Candidate rows for the chosen report:** 77.
- **Showable suggestions:** 60.
- **Dropped:** 17. 13 because the other paragraph fails `eligible_flags`; 4 because the sentence fails
  `eligible_sentence`. None was dropped for being found 0 or several times in the Markdown, and none because the
  other paragraph's first sentence was not found exactly once.
- **Over the cap of 10:** 50.
- **Shown:** 10, strongest first by the PL-03 misfit.
- **Sidecar sha256:** `86783f377b46fa3de808ed7aa9aa44964cc9d5a0365e9524f8c8bd6a7e5f6899`.
- **Report copy sha256:** `80edaadcf64819a337aa32df26b073c5111986515def9397b4b10354183329fb`.

## Real-report run: `npm run smoke:browser -- --report OUT/report.md --placement OUT/report.placement.json`

Headless Chromium 141.0.7390.37 (playwright chromium-1194), relaunched with `--no-sandbox` because the host has no
usable sandbox. The run used two temporary copies beside the sidecar and removed them afterwards. 5 passed, 0 failed:

| Step | Result |
| --- | --- |
| P1 page loads with `--placement` | PASS: 0 exceptions, 0 console errors |
| P2 margin marks against the sidecar's items | PASS: 10 marks, 10 dotted underlines, 10 items; the limits line is shown and equals the sidecar's text |
| P3 mark → inspector → "show the other paragraph" | PASS: the label is "machine suggestion"; no forbidden word; 1 block outlined; the selection is in the outlined block |
| P4 no-edit save with `--placement` | PASS |
| P5 no-edit save without `--placement` | PASS: 0 marks; the save equals P4's (894880 bytes each) |

**Residual:** a no-edit save of this report does not equal the file as built, both with and without
`--placement`. This is the editor's existing Markdown round-trip, not this change.

**Still owed before the operator is told** (DE-07, D-023, D-043 item 5): a strong-model audit of the running demo
on this report, then the loop manager's look.

## After review: repair and re-run at `b70bf572c3d422395c38c7d7f9a25365122a495c` (planner record, supervised round 17)

- **First review** (review-lens, LLM-built) at `dba42e2`: 2 material defects. After an edit the action redrew the
  underlines and marks at the positions of the document as opened; the sidecar's `report_sha256` was never compared
  with the served report. Both repaired on the branch, tests first; the builder did not change, so the sidecar and
  the counts above stand.
- **Second review** at `b70bf57`: ready, 0 material.
- **Checks at `b70bf57`:** Python gate 3696 tests OK (4 skipped); editor tests 410 of 410; existing browser smoke
  29 of 29; real-report run 5 of 5 (10 marks, 10 underlines, 10 items; equal no-edit saves).

## D-023 audit of the running demo at `b70bf57`: pass with limits

Strong model, LLM-built, one auditor; no expert or operator judgment. Full text: PR #1002, comment 7485200082.

- **Held for all 10 items:** the underline is one whole sentence equal to the stored one, on its own block; the
  outlined block is the one the sidecar names and is whole prose; the inspector wording, score and action; the
  limits line (the PL-08 sentence compared by program, word for word); no forbidden word in the page's own text.
- **Counts recomputed from the inputs:** 0 mismatches (rows 77, showable 60, dropped 13 + 4, shown 10, the 10
  strongest in order). Not checked: "passed over 1" against the freeze files (from the code, the passed-over report
  is skipped by key before any report is read).
- **Limits:** the other paragraph is not adjacent for 2 of 10 (the page says "neighbouring"); 1 suggestion's own
  paragraph is a fragment split by a footnote; for those 2 the outline is mostly out of view after the scroll;
  10 small marks in 2,465 blocks are hard to find and the limits line scrolls away. Minor: 1 underline includes a
  footnote number; unrelated demo controls stay on the page; stacked marks not exercised (10 distinct blocks).
- **The auditor's own reading of the 10** (LLM-built, one reader, one pass, no person's judgment): 2 fit the other
  paragraph at least as well as their own, 8 look like shared words only (1 arguable), 0 clearly neither.
- **No-edit save against the file:** 72 lines differ, all backslash escaping; not visible in the page.

The operator has not been told. Row DE-08 (`docs/todo-06-editor.md`) takes up the limits; its run is recorded below
when it exists.

## Part 2: DE-08, findable and plainly worded (R313/A123)

Counts only. The rebuilt report copy and sidecar are private under `/work/embed-write/output/demo-r313-b/`;
`/work/embed-write/output/demo-r313/` was left as it was. No report is named here; no sentence is quoted.

### Build: `python -m service.demo_placement build --out output/demo-r313-b` (code at `53edfe8`)

Same inputs and pins as above (sha256 checked by the builder), same report rule, same cap.

- **Report:** the same as DE-07's (report copy sha256 `80edaadcf64819a337aa32df26b073c5111986515def9397b4b10354183329fb`).
  Passed over: 1 (the OP-01 page report, rank 0, skipped by key, not opened).
- **Candidate rows:** 77.
- **Showable:** 53.
- **Dropped:** 24. 13 because the other paragraph fails `eligible_flags`; 4 because the sentence fails
  `eligible_sentence`; 7 because the sentence's own paragraph fails `eligible_flags` (new, checked last). 0 for a
  sentence found 0 or several times; 0 for the other paragraph's first sentence.
- **Over the cap of 10:** 43. **Shown:** 10. Of DE-07's 10, 9 remain; 1 left and the next strongest moved up.
- **Distance of the 10 shown, as the page counts it:** 9 adjacent ("the paragraph directly above/below"), 1 apart
  ("N blocks between"), 0 across a heading.
- **Sidecar sha256:** `f9170a01834379271e0a2a993a91d9a093a1ed9dfc645258dcc536473a96f690`.

### Real-report run (headless Chromium 141.0.7390.37, `--no-sandbox`, viewport 1280 by 900): 8 passed, 0 failed

| Step | Result |
| --- | --- |
| P1 page loads with `--placement` | PASS: 0 exceptions |
| P2 marks and underlines | PASS: 10 marks, 10 underlines, 10 items; the top limits line equals the sidecar's text |
| P3 mark → inspector → action | PASS: 1 block outlined; the selection is in it |
| P6 list | PASS: 10 entries for 10 items, numbered "k of 10", at most 8 words each; 0 move controls or legend shown; no provisional-label status; the page's own wording has no "neighbour" and no forbidden word |
| P7 each entry, then the action | PASS for 10 of 10: the entry selects its sentence; the inspector names it before and after the action; the outline's top lies 61 to 621 px from the top, below the header's bottom edge (53 px) and inside the viewport; each outlined block fits and is wholly in view |
| P8 limits text after scrolling to the last item | PASS: the side panel's limits text is in view (top 76 px, bottom 322 px of 900) |
| P4, P5 no-edit saves | PASS: equal with and without `--placement` (894880 bytes each) |

The existing smoke (`npm run smoke:browser`) passed 29 of 29.

**Residual:** DE-07's item 9 is still among the 10 shown; if it is the suggestion whose own paragraph is split by a
footnote, `eligible_flags` does not reject that paragraph (count: 1). No other filter was added.

**Still owed before the operator is told** (D-023, D-043 item 5): a strong-model audit of the running page on the
rebuilt sidecar, then the loop manager's look. The demo server answers on localhost only.

## Part 3: DE-09, side panel in view (R313/A125)

Counts and run results only, on the same private report copy and sidecar as part 2 (no rebuild; sidecar sha256
`f9170a01834379271e0a2a993a91d9a093a1ed9dfc645258dcc536473a96f690`, checked before the run). No report is named
here; no sentence is quoted. Code at `0b36691b83d9a5338e9152b12d76cac37b1c6e00` (the first head, `b279dc0`, plus the fixes two
independent reviews asked for: the opened limits text, the panel's height above its sticky place and at the
document's end, the clamped line, the list's scroll, and sharper checks in P9).

### Real-report run (headless Chromium 141.0.7390.37, `--no-sandbox`): 16 passed, 0 failed

P1 to P8 (as in part 2) ran at each viewport; P9 is DE-09's. "Not covered" means the element at the button's (or
line's) centre is the button (or line) itself.

| Step | 1280 by 900 | 1366 by 768 |
| --- | --- | --- |
| P1 to P3, P6 to P8 | PASS (6 of 6): 0 exceptions; 10 marks, 10 underlines, 10 entries for 10 items | PASS (6 of 6): the same counts |
| P9 action button inside the viewport and not covered, the panel not scrolled | 10 of 10 entries, by choice, by "previous" and by "next" (28 of 28 positions) | 28 of 28 |
| P9 the same with each item selected and the window scrolled back to 0 | 10 of 10 (panel top 214 px, bottom 885 px of 900), and 9 of 9 window positions on the way there for each | 10 of 10 (top 214 px, bottom 753 px of 768), 9 of 9 each |
| P9 current entry in view in the list | 28 of 28 | 28 of 28 |
| P9 scroll areas besides the document, limits text shut | 1 (the list) at every position | 1 at every position |
| P9 limits text shut | a 2-line line (no padding of its own) plus a control; the button not covered: 4 of 4 | 4 of 4 |
| P9 limits text open (items 1 and 10, each at its own scroll and at scroll 0) | 4 of 4: word for word the sidecar's; inside the area of previous/next and the list; the inspector's first line and the button not covered; 1 scroll area (the opened text; the list is not shown); 0 covered controls reachable, Tab goes on to the action button; whole in 2 of 4 (layer 560 px), scrolling inside itself in 2 of 4 (410 px, at scroll 0) | 4 of 4, the same; scrolling inside itself in 4 of 4 (428 px; 278 px at scroll 0) |
| P9 Escape shuts the opened text | 4 of 4; then 1 scroll area (the list), nothing left inert | 4 of 4 |
| P9 list scrolled by hand, then 3 cursor moves, a typed letter and its removal in the document (nothing saved) | the list stays where it was | the same |
| P9 at maximum window scroll, item 10 selected, 20 rounds of scroll events, cursor moves and 2 typed-and-removed letters (nothing saved) | panel top 60.3 px before and after (header bottom 53 px, sticky place 63.75 px), bottom 881.5 px of 900; limits line, control and button not covered | top 60.3 px before and after, bottom 749.5 px of 768; the same |
| P9 marks' labels equal the list's | 10 of 10 | 10 of 10 |

P4, P5 no-edit saves: PASS, equal with and without `--placement` (894880 bytes each; run once, after both viewports).
The existing smoke (`npm run smoke:browser`) passed 29 of 29. Editor tests (`npm test`): 433 of 433.

**Still owed before the operator is told** (D-023): the strong-model audit of the running page, run again, then the
loop manager's look.

## Part 4: DE-10, a choice never puts the text at risk (R313/A128)

Counts and run results only, on the same private report copy and sidecar as parts 2 and 3 (no rebuild; sidecar
sha256 `f9170a01834379271e0a2a993a91d9a093a1ed9dfc645258dcc536473a96f690`, checked before the run; the run used a
temporary copy of both files outside `output/`). No report is named here; no sentence is quoted.

### Real-report run (headless Chromium 141.0.7390.37, `--no-sandbox`): 18 passed, 0 failed

P1 to P9 as in part 3 (P7 now checks a collapsed cursor at the start of the chosen sentence instead of a selected
sentence); P10 is DE-10's, for every item. Nothing is saved in P10; P4 and P5 load the page anew.

| Step | 1280 by 900 | 1366 by 768 |
| --- | --- | --- |
| P1 to P3, P6 to P9 | PASS (7 of 7); P7 collapsed cursor at the sentence 10 of 10; P9 current entry in view 28 of 28 | PASS (7 of 7); the same counts |
| P10 selection empty after a choice (editor and page selection), inspector names the item | 10 of 10 | 10 of 10 |
| P10 one typed key after a choice leaves the sentence's text in the document | 10 of 10 | 10 of 10 |
| P10 Ctrl+Z then gives the document as loaded | 10 of 10; Ctrl+Shift+Z redoes (item 1) | 10 of 10; the same |
| P10 current entry wholly in the list at window scroll 0 | 10 of 10 | 10 of 10 |
| P10 current entry wholly in the list after a resize to the other size and back | 10 of 10 | 10 of 10 |
| P10 a real click on the dotted sentence shuts the opened limits text | 10 of 10 | 10 of 10 |
| Exceptions | 0 | 0 |

P4, P5 no-edit saves: PASS, equal with and without `--placement` (894880 bytes each). The existing smoke
(`npm run smoke:browser`) passed 29 of 29. Editor tests (`npm test`): 442 of 442.

**Still owed before the operator is told** (D-023): the strong-model audit of the running page, run again, then the
loop manager's look.

## Part 5: DE-11, reachable by the operator, short banner (R313/A130)

Counts and run results only, on the same private report copy and sidecar as parts 2 to 4 (no rebuild; sidecar
sha256 `f9170a01834379271e0a2a993a91d9a093a1ed9dfc645258dcc536473a96f690`, checked before the run). No report is
named here; no sentence is quoted. The built page holds the report's text: it lives only under `output/`.

### Static page on a throwaway review server (headless Chromium 141.0.7390.37): 18 passed, 0 failed

`npm run smoke:browser -- --report OUT/report.md --placement OUT/report.placement.json --static output/review-server`:
the page built by `editor/demo/build-static.js`, registered as `demo-placement-r313` in a temporary copy of the
review-server root (pid and lock files not copied), served by `python3 -m service.review_server serve` on 127.0.0.1.

| Step | 1280 by 900 | 1366 by 768 |
| --- | --- | --- |
| P1 load, 0 exceptions; requests other than `data:` URLs | PASS; 1 (the page itself) | PASS; 1 |
| P2 marks and underlines equal the sidecar's items; one-line banner, limits text folded word for word, closed | 10 and 10 of 10 | 10 and 10 of 10 |
| P3, P6 to P9 | PASS (5 of 5) | PASS (5 of 5) |
| S2 no Save control; next shows each item, previous back | absent; 10 of 10, 9 of 9 | absent; 10 of 10, 9 of 9 |
| P10 empty selection, one key keeps the sentence, Ctrl+Z, entry in list at scroll 0 and after resize, dotted click shuts limits | 10 of 10 each; redo true | 10 of 10 each; redo true |

### Demo server run and existing smoke

Real-report run on the demo server (`--report ... --placement ...`, temp copies now in the system temp folder): 18
passed, 0 failed, P2 now checking the one-line banner; P4, P5 no-edit saves equal (894880 bytes each). Existing smoke
(`npm run smoke:browser`): 29 of 29.

### Registration

`output/review-server/pages/demo-placement-r313.html` (3192799 bytes) and its `pages.json` entry, after a dated
backup `pages.json.bak-20261207-de11`; other entries unchanged; the running server was not stopped or restarted.
`curl http://192.168.0.94:8742/p/demo-placement-r313` from this host: 200, the same bytes as the file; the index lists
the page id.

**Still owed before the operator is told** (D-023): the strong-model audit of the page, run again, then the loop
manager's look.

## Part 6: DE-12, the characterisation on the first screen (R313/A137)

Counts and run results only. No report is named here; no sentence is quoted. The same private report copy and
placement sidecar as parts 2 to 5 (sidecar sha256 `f9170a01834379271e0a2a993a91d9a093a1ed9dfc645258dcc536473a96f690`,
checked by the builder), copied to `output/demo-r313-de12/` beside the new zone and score sidecar
`report.characterisation.json` (sha256 `49901bcc8b5150ed5c66b7897e86b7050cd1fed53e0a728b1ababb49997629ad`), built by
`python -m service.demo_characterisation build --out output/demo-r313-de12` (about 11 minutes, OMP_NUM_THREADS=2; no
provider call, no network; experiments/zone_probe.py and moves_zones.py called, not changed; the ZP-01 freeze, record
and code checks of `zone_probe._setup` passed; agreed labels recomputed from ZP-01's logs: 1,622, equal to its results).

### Zones per paragraph (point 1)

| Count | Value |
| --- | --- |
| Membership paragraphs of the report's document | 1,459 |
| Band from a ZP-01 agreed label | 90 |
| Band from the arm-D probe (trained on 1,532 agreed labels outside the report's document) | 1,316 |
| No band: no sentence of the paragraph found once in the Markdown | 53 |
| No band: profile without any EP-52 score | 0 |
| Bands the page draws (its own match in the document as shown; one per block) | 1,406 (0 dropped) |

Agreed bands by zone: findings 55, grounding 22, reasoning 5, verdict 4, method 3, frame 1. Probe bands by zone:
findings 346, grounding 302, reasoning 276, frame 173, verdict 117, method 102, other 0. The legend quotes ZP-01's
stored held-out kappas of arm D, 0.27 (trained on half 0, 778 test paragraphs) and 0.25 (trained on half 1, 844), and
the record's pass bar 0.40 (`rules.bars.pass_kappa`): the probe did not reach it (ZP-01 reading "cannot tell at this
size"). The probe's training rows are built as `read_stage` builds them; a paragraph to predict needs at least one
scored sentence.

### Epistemic highlights per sentence (point 2)

EP-52 held-out scores by `moves_zones.ep52_scores` for 11,241 sentences (the report's frame sentences and the training
paragraphs'), 0 without a store row. Threshold: EP-52's record and results store no decision threshold, so **all four
dimensions use the 0.5 fallback**: general against particular, attribution, prescriptive, hedged (the sidecar's
`fallback_threshold_dimensions`; the legend says so). The scores are the probe's linear scores (log-odds), so 0.5 is a
probability of about 0.62; applied as the row says, not tuned.

| Count | Value |
| --- | --- |
| Frame sentences of the report | 3,477 |
| Without a store row | 0 |
| Not found once in the Markdown (not drawn) | 157 |
| Drawn with scores | 3,320 |
| Highlighted: general against particular | 805 |
| Highlighted: attribution | 723 |
| Highlighted: prescriptive | 438 |
| Highlighted: hedged | 153 |
| Sentences with at least one highlight on the page | 1,651 (0 dropped) |

### Page and palette (points 3 and 4)

Palette: Okabe-Ito. Zones: frame orange, grounding sky blue, method bluish green, findings yellow, reasoning blue,
verdict reddish purple, other black; probe bands at 45 % opacity and striped. Dimensions: sky blue, orange, reddish
purple, bluish green (hedged also underlined), each a background at low alpha. Suggestions: vermilion ◆ and a 2 px
vermilion outline over the sentence (not only a fill). The two legends sit in a strip at the top of the text column
that stays in view; the page scrolls on load so the first suggestion's ◆ is about a third down the window (no
selection change). DE-11's banner line is unchanged.

### Static page on a throwaway review server (headless Chromium, `--no-sandbox`): 20 passed, 0 failed

`npm run smoke:browser -- --report ... --placement ... --characterisation ... --static output/review-server --shots
output/demo-r313-de12`. P11 is DE-12's, run right after the load and the page's own scroll, with no other scroll;
"in view" means the bounding rectangle lies wholly inside innerWidth by innerHeight, and for bands, highlights and
the ◆ also below the sticky header and legend strip.

| Step | 1280 by 900 | 1366 by 768 |
| --- | --- | --- |
| P1 load, 0 exceptions; requests other than `data:` URLs | PASS; 1 | PASS; 1 |
| P11 window scroll after load | 8563 | 8607 |
| P11 bands wholly in view | 3 | 3 |
| P11 highlights wholly in view | 3 | 3 |
| P11 legends in view | 2 of 2 | 2 of 2 |
| P11 first ◆ in view | yes | yes |
| P2, P3, P6 to P8, S2 | PASS (6 of 6) | PASS (6 of 6) |
| P9, P10 (DE-09/DE-10 panel and text-safety checks, 10 items) | PASS | PASS |

Screenshots (private): `output/demo-r313-de12/first-screen-1280x900.png`, `first-screen-1366x768.png`. A first run
with the legends inside the side panel failed P9 and P10 at 1366 by 768 (the list could not hold one whole entry);
the legends were moved to the strip and the run above is the one after that change.

Existing smoke (`npm run smoke:browser`): 29 of 29. Editor tests (`npm test`): 476 passed, 1 conditional skip
(new: `demo-characterisation.test.js`, 6; DE-10's tests again on a static page with the zone and score sidecar
inlined, `demo-placement-safe-char.test.js`, 11). Builder tests: `tests/test_demo_characterisation.py`, 4.

### Registration

Dated backups `pages/demo-placement-r313.html.bak-20261208-de12` and `pages.json.bak-20261208-de12` first; the
rebuilt page (3,840,074 bytes) written over `pages/demo-placement-r313.html`; `pages.json` unchanged (the entry
exists). The running server was not stopped or restarted. `curl http://192.168.0.94:8742/p/demo-placement-r313`: 200,
the same bytes as the file; the index lists the page id.

**Before the operator is told:** the loop manager looks at the first-screen screenshots.
