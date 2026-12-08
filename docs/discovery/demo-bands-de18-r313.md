# DE-18: every dimension over the threshold drawn as its own band (R313/A151)

Base main 322b164. Inputs: `output/demo-r313-de17/report.md`, `report.placement.json`,
`report.characterisation.json`, copied unchanged (byte-equal, `cmp`) to `output/demo-r313-de18/`.
Counts only, no corpus text. Seen by the executing agent, not the expert.

## (1) Counts first

Thresholds 0.5 on all four dimensions (the sidecar's stored values, never tuned here).

| dimensions over the threshold | sidecar sentences (3,473 drawn) | highlighted ranges on the served page |
| ---: | ---: | ---: |
| 1 | 1,295 | 1,302 |
| 2 | 383 | 385 |
| 3 | 57 | 57 |
| 4 | 1 | 1 |
| total | 1,736 | 1,745 |

Sidecar: per sentence, the number of scores at or above its dimension's threshold (1,737 sentences have none).
Page: `.ep-hl` elements in the rendered DOM of `demo-placement-r313-de18?noscroll=1` (headless Chromium
`--dump-dom`), by the number of `ep-<dimension>` classes; a sentence crossing a block break is one range per
block (DE-15), hence 1,745 ranges, the same count DE-17 recorded from `resolveCharacterisation`.

## (2) What is drawn

One `linear-gradient(to bottom, var(--hl-a) 0% 50%, var(--hl-b) 50% 100%)` per range with two or more
dimensions shown, equal hard-stop bands in the legend's order (general, attribution, prescriptive, hedged),
colours only the DE-17 palette's custom properties (`editor/src/palette.js`, no second copy). The rule
`.ep-hl.ep-bands { background-color: transparent }` comes after the four single-fill rules, so the gradient is
the only fill: each pixel carries one dimension's fill (or, under a suggestion, that fill plus the suggestion's).
Those are exactly DE-17's pairs, unchanged in both themes; a new test asserts the pair list covers every fill that
can lie under text. Hedged keeps its underline (box-shadow over the bands), the suggestion its outline, fill, dotted
underline and ◆. No other form was needed.

| | DE-17 | DE-18 |
| --- | ---: | ---: |
| zone bands | 1,455 | 1,455 |
| sentence spans placed | 3,473 | 3,473 |
| highlighted ranges | 1,745 | 1,745 |
| highlight fills drawn (one per range in DE-17; one band per dimension shown in DE-18) | 1,745 | 2,247 |
| ranges with a band gradient | 0 | 443 (945 bands) |

DE-17 drew 1,745 fills and hid 502 dimension marks behind the last matching rule; DE-18 draws all 2,247.

## (3) Legend

Each checkbox adds or removes only its own band (a range left with one dimension falls back to the single fill;
with none, it is not highlighted). The score legend adds one line: "A sentence can carry several: one band each."

## Tests (red c6a39bd, then green)

`editor/test/demo-bands.test.js` (synthetic text): sentences with 2, 3 and 4 dimensions get that many equal bands
in the legend's order from `var(--hl-*)`; unticking each dimension removes only its band and ticking restores it;
a one-dimension sentence has its class and no gradient; the band rule clears the single fill and follows the four
fill rules. `palette-contrast.test.js`: every under-text fill has a pair in both themes. `npm test`: 525 pass, 0 fail,
1 skipped. No Python file changed; the Python gate was not run.

## Page and captures (/work/embed-write/output/demo-r313-de18/)

New page `demo-placement-r313-de18`, after the backup `output/review-server/pages.json.bak-20261208-de18`; only
that entry was added to pages.json. `smoke:served` light and dark at 1280x900 and 1366x768, plain and with
`--block 72` (one zone band, two highlights, one of them three dimensions): 8 PASS, 0 FAIL (`served-check.log`).
Files: `first-screen-{light,dark}-{1280x900,1366x768}.png`, `block-72-{light,dark}-{1280x900,1366x768}.png`.

Seen:

- **Light**: the first screen is as in DE-17 (single sand or sky sentence fills, suggestion outline and ◆ clear, the
  new legend line under the checkboxes). Block 72: the three-dimension sentence shows, on each of its three lines,
  sky over sand over pink, each band about 6 px (pixel samples at 1366x768: #bbe1f6, #f5d999, #edcfdf, which are
  the palette fills over white); text reads cleanly across the band edges.
- **Dark**: the same layout; block 72's sentence shows muted blue over sand over plum (#354f61, #564827, #604258)
  per line, text light and readable over each band; neighbouring single-fill pink sentences unchanged.
- Weak: bands are thin (about 6 px with three, about 4.5 px with four at this line height); at a glance the pink
  bottom band blends with an adjoining pink sentence, and the hues are told apart only up close. The one
  four-dimension range is not on a captured block.

## Residuals

- Thin bands at four dimensions (one range on this page); judged readable from the three-band capture, not seen.
- ProseMirror leaves an empty `style=""` on a range that drops back to one dimension after a toggle (no gradient;
  the test accepts absent or empty).
