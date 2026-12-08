# DE-16: a switch that skips the load-time scroll; one rule for the occurrence count (R313/A146)

Counts only, no corpus text. Inputs: `output/demo-r313-de15/` (report.md, report.placement.json,
report.characterisation.json), copied unchanged to `output/demo-r313-de16/`. The sidecar was **not rebuilt**:
the change is on the page's side only (`cmp` equal to DE-15's).

## (1) `?noscroll=1`

`editor/demo/app.js` skips `scrollToFirstSuggestion` at load when `location.search` has `noscroll=1`; without it
the page is as before. Page `demo-placement-r313-de16`, plain Chromium CLI capture at 1366x768
(`--headless=new --no-sandbox --window-size=1366,768 --screenshot=…`):

| address | PNG bytes | seen |
| --- | ---: | --- |
| `…/p/demo-placement-r313-de16?noscroll=1` | 154,958 | header, one-line banner, both legends, side panel with the list, the top of the report |
| `…/p/demo-placement-r313-de16` | 4,817 | wholly white (the capture is shifted by the load-time scroll, as DE-15 described) |

No zone band or highlight is visible on the switched capture's first screen (the report's front matter);
not investigated further. `smoke:served` (with the scroll) passed at 1280x900 and 1366x768.

## (2) one rule for `occ`/`of`

Side changed: **the page**. The builder's `page_safe` emits `occ`/`of` only after counting the mark-free form
(`_shown`) of the slice in the mark-free form of the Markdown. The page now matches such a span always in its
mark-free form (`bare`), never by the raw slice; spans without `occ`/`of` still try the raw slice first. This is
the smaller change: no sidecar rebuild, no Python change, and the old sidecars are read as before.

## Counts, DE-15 against DE-16 (page's `resolveCharacterisation` on the same document and sidecar, jsdom)

| | DE-15 | DE-16 |
| --- | ---: | ---: |
| bands drawn | 1,455 | 1,455 |
| sentence spans placed | 3,473 | 3,473 |
| highlight ranges (a span with at least one score at or over the threshold) | 1,745 | 1,745 |
| dropped by the page (bands, spans) | 0, 0 | 0, 0 |
| spans carrying `occ`/`of` | 120 | 120 |
| sentences / paragraphs not located by the builder | 4 / 4 | 4 / 4 (sidecar unchanged) |

Every band (block, anchor from, to) and every highlight range (from, to, dimensions) is identical, in order:
0 differences, so no cause to count. The measuring script was run outside the repository and not committed.
