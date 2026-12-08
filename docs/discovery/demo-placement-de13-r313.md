# DE-13 (3): sentences and paragraphs not located on the DE-12 page (R313/A143)

Counts and causes only; no corpus text. Inputs: the DE-12 build's private copies under
`/work/embed-write/output/demo-r313-de12/` (report copy, `report.characterisation.json`) and the
report's rows in `/work/embed-write/output/epistemic-corpus-v3/frame.jsonl`. Code at base f1d8c6f;
the builder (`service/demo_characterisation.py`) was not changed or rerun.

## Result

| Class | Count | Expected |
| --- | --- | --- |
| Frame sentences of the report not located | **157** | 157 |
| Paragraphs of the report not located | **53** | 53 |

No difference from 157 and 53. Sentences: 3,477 frame sentences, 3,320 drawn, 0 without a store row.
Paragraphs: 1,459 membership paragraphs, 1,406 bands, 0 without a profile.

## Where they are lost

Two matching steps stand between a frame sentence and the page:

1. **The builder** (`demo_characterisation._anchor`): a sentence's frame text must occur exactly once in
   the report's Markdown, verbatim. Every one of the 157 and the 53 is lost here.
2. **The page's own matching** (`editor/src/characterisation.js` `resolveCharacterisation`): each
   sidecar span, sliced from the Markdown, must occur exactly once in the document as shown. Run on the
   DE-12 inputs with the editor's own parser (jsdom): **0 bands and 0 highlights dropped** of 1,406 and
   3,320. So the page's own matching loses nothing and there was nothing to fix in it.

## Causes, sentences (157)

| Cause | Count |
| --- | --- |
| Text occurs more than once in the Markdown (once in the frame); `_anchor` refuses a repeated match | 91 |
| Text not found verbatim; found exactly once after normalising whitespace and inline markup | 66 |
| — of these: differs by whitespace or line breaks only | 27 |
| — of these: differs by inline Markdown markup characters (emphasis, code or escape marks) | 39 |
| Absent from the Markdown even after normalising | 0 |
| Empty text | 0 |

All 91 repeated sentences have more than five words; none repeats inside the frame itself, so the
repeat is in the report's Markdown (the same sentence written twice in the document).

## Cause, paragraphs (53)

A paragraph is placed by the first of its sentences that the builder located; a paragraph is not located
when **none** of its sentences was located. So each of the 53 consists only of sentences among the 157
above (a repeated or markup/whitespace-differing text). A per-paragraph split between the two sentence
causes needs the paragraph membership (`output/moves/paragraphs-r313-v2/membership.jsonl`), which this
lane was told not to read (a ZP-02 run uses `output/moves/`); left as a residual.

## Not fixed (recorded only)

Both causes are in the builder's verbatim-once matching, not the page's: normalised matching (66) and
order-based disambiguation of repeats (91) would change `service/demo_characterisation.py`, outside this
row's files. No claim or figure on the page changed.

## Method

A throwaway script (outside the repository) counted, per frame sentence of the report, its verbatim
occurrences in the Markdown; for those not found once, the occurrences after collapsing whitespace, and
then after removing `* _ \` \\` and normalising NFKC. The page step ran the editor's `createEditor` and
`resolveCharacterisation` on the same inputs in jsdom.
