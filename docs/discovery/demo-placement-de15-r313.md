# DE-15: the page shows repeats, marked and cross-block sentences, before and after (R313/A145)

Counts and causes only; no corpus text. Inputs: DE-14's report copy and placement sidecar
(`/work/embed-write/output/demo-r313-de14/report.md`, `report.placement.json`), copied to
`/work/embed-write/output/demo-r313-de15/`; the sidecar was rebuilt there by
`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m service.demo_characterisation build --out …`
at this branch's code. Before = DE-14's sidecar (its record); after = the DE-15 sidecar. The page's own
matching was measured with the editor's parser (`createEditor` in jsdom, the page's path) and
`resolveCharacterisation`, on both sidecars, with a throwaway script (not committed).

## What changed

Page (`editor/src/characterisation.js` `resolveCharacterisation`):

1. A slice is matched as it stands; if it is not in the shown text, it is matched as the page shows it:
   a backslash escape shows the escaped punctuation (CommonMark), the other inline marks (asterisk,
   underscore, backtick, backslash) are not shown, and one crossed blank line is the line break that
   joins two blocks in the shown text. More than one blank line: dropped. The shown text is never altered;
   each match maps back to exact document positions.
2. A span with `occ`/`of` (the builder's k-th of n; absent = 1 of 1, so older sidecars load unchanged) is
   taken at the k-th occurrence only when the shown text holds exactly n, else dropped and counted.
3. A match across two blocks becomes one highlight range per block (never the gap between them); a
   paragraph band marks the block where its anchor starts.

Builder (`service/demo_characterisation.py`): `page_safe` returns the fields the page needs (`{}` or
`{'occ': k, 'of': n}`) or None. DE-14's rule (`de14_safe`) keeps a span exactly as before. Otherwise the
slice is compared, as the page does, against the Markdown approximated as shown (same escape, mark and
blank-line rule). A paragraph keeps a DE-14-safe sentence as its band anchor when it has one, so no old
anchor moves.

The escape rule was added after the first measurement: with every mark simply removed, the page dropped
10 spans (8 sentences, 2 bands), all marked slices holding an escaped backslash or asterisk, which the
page shows as the character itself. With the rule the page drops 0. The builder's kept set was the same
with and without the rule (both builds' arrays are identical).

## Result

| | Before (DE-14) | After (DE-15) |
| --- | --- | --- |
| Sentences not located (of 3,477) | 157 | **4** |
| Paragraphs without a band (of 1,459) | 53 | **4** |
| Bands drawn | 1,406 | **1,455** |
| Sentence spans drawn | 3,320 | **3,473** |
| Highlight ranges drawn (a cross-block sentence is two) | 1,651 | **1,745** |
| Dropped by the page's own matching (bands, sentences) | 0, 0 | **0, 0** |

Every entry of DE-14's `paragraphs` (1,406) and `sentences` (3,320) is in the new sidecar unchanged; on
the same document the page places every old band (block, zone, source, anchor) and every old highlight
range (from, to, dimensions) at the same positions. New fields on spans: `occ`/`of` on 87 sentences and
33 paragraph anchors. The sidecar's span keys are `start`, `end`, `occ`, `of`, `scores`, `zone`, `source`
(no text).

## Causes, sentences

| Cause | Before | After |
| --- | --- | --- |
| Repeat placed by order, page could not match it once | 87 | 0 (drawn by occurrence) |
| Inline marks the page does not show | 39 | 0 (drawn, marks removed) |
| Crosses one blank line | 27 | 0 (drawn in both blocks) |
| Repeat that order does not single out (left unlocated) | 4 | **4** |

## Causes, paragraphs without a band

| Paragraph made only of sentences that are... | Before | After |
| --- | --- | --- |
| repeats placed by order (page-unmatchable) | 33 | 0 |
| inline-markup differing (page-unmatchable) | 14 | 0 |
| crossing a blank line (page-unmatchable) | 2 | 0 |
| ambiguous repeats | 4 | **4** |

## Page drops by cause

| Cause | Before | After |
| --- | --- | --- |
| Not found / count differs from `of` / more than one blank line | 0 | 0 |

## Residuals

- The 4 ambiguous repeats stay unlocated (never guessed); their 4 paragraphs carry no band.
- `page_safe` still approximates the page: it reads the Markdown, not the parsed document (link, entity
  and HTML syntax are not modelled). On this report the page's measured drops are 0; another report may
  show drops, which the page counts and does not draw.
