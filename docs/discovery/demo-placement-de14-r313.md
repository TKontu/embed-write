# DE-14: builder losses, paragraphs by cause, before and after (R313/A144)

Counts and causes only; no corpus text. Inputs: the DE-12/DE-13 report copy and placement sidecar
(`/work/embed-write/output/demo-r313-de12/report.md`, `report.placement.json`), copied to
`/work/embed-write/output/demo-r313-de14/`; the sidecar was rebuilt there by
`python -m service.demo_characterisation build` at this branch's code. Before = the DE-12 sidecar
(the DE-13 record); after = the DE-14 sidecar.

## What changed in the builder

`_anchor` (verbatim, exactly once) is replaced by `locate` and `page_safe`:

1. `locate` finds each frame sentence of the report, in the frame's own order, verbatim; if not found
   verbatim, after normalising whitespace and the inline marks (asterisk, underscore, backtick, backslash) on both sides, mapped back to
   exact offsets in the original Markdown (edge marks left outside). A text found more than once is
   placed by order: only occurrences after the nearest earlier located sentence and before the nearest
   later one count; exactly one left locates it, else it stays unlocated (never guessed).
2. `page_safe` keeps a located span only if the page (`resolveCharacterisation`) can match its slice
   exactly once in the text as shown: the slice occurs once in the Markdown, holds no inline marks the
   frame text lacks, and crosses no blank line (the page joins blocks with one line break).

## Result

| | Before | After |
| --- | --- | --- |
| Sentences not located (of 3,477) | 157 | **157** |
| Paragraphs not located (of 1,459) | 53 | **53** |
| Bands drawn | 1,406 | **1,406** |
| Sentence spans drawn | 3,320 | **3,320** |
| Dropped by the page's own matching (bands, sentences) | 0, 0 | **0, 0** |

The sidecar's `paragraphs` and `sentences` arrays are identical to DE-12's. The page's matching was
run with the editor's own parser in jsdom on both sidecars (1,651 highlighted sentences of 3,320 each time).

## Causes, sentences (157)

| Cause before (DE-13) | Count | Cause after (DE-14) | Count |
| --- | --- | --- | --- |
| Repeated in the Markdown | 91 | Placed by order, but the text repeats on the page, so the page cannot match it once | 87 |
| | | Repeated; order does not single out one occurrence (left unlocated) | 4 |
| Differs by whitespace only | 27 | Located; the sentence crosses a blank line (two Markdown paragraphs), which the page cannot match | 27 |
| Differs by inline markup | 39 | Located; the slice holds inline marks the page does not show, so the page cannot match it | 39 |

So the builder now finds 153 of the 157 in the Markdown (87 by order, 66 normalised). None of the 153
is drawn, because the page's exact-once match would drop every one. Measured: emitted without
`page_safe`, the page drops exactly these 153 (87 + 39 + 27), and every span `page_safe` keeps is shown.
With the guard the sidecar carries no span the page drops (0 dropped).

## Causes, paragraphs (53)

A paragraph is not located when none of its sentences is drawn. Split using the paragraph membership
(`output/moves/paragraphs-r313-v2/membership.jsonl`, read only).

| Paragraph made only of sentences that are... | Before | After |
| --- | --- | --- |
| repeated | 37 | 33 placed by order but page-unmatchable, 4 ambiguous |
| inline-markup differing | 14 | 14 page-unmatchable (marks) |
| whitespace differing (crossing a blank line) | 2 | 2 page-unmatchable (paragraph break) |
| mixed causes | 0 | 0 |

## What would show them (not done here; recorded only)

The remaining losses are in the page's rule, which this row kept as the bound: (a) match a repeated slice
by occurrence index (the k-th of n in the Markdown is the k-th of n on the page when both have n), which
would show the 87; (b) match on the shown text with marks removed, which would show the 39; (c) let a
sentence span two blocks, which would show the 27. Each is a change to
`editor/src/characterisation.js` `resolveCharacterisation`.

## Legend strips and the limits fold

The page now re-places the banner and the legend strips when "How good are these?" opens or closes
(the fold's `toggle` event), as well as on load and resize, so the opened fold never covers them (jsdom test).
