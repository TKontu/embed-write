# CO-04 fix (b) probe: MinerU `parse_method=ocr` vs `auto` (R259/A1)

Automatic counts by the executor lane R259/A1, not expert judgment. No text was read or judged.
Base and head: `3146a4ae8040538082ed3fc0b477c03c788e9bc6` (no product code change). Run date:
2026-11-28. Service: local MinerU 3.1.0 at `PARSER_BASE_URL` (I9), `PARSER_TIMEOUT_S=900`, one
request at a time, while lane R259/A2 shared the service.

Documents: e1, an engineering document with 213 pages. e2, an engineering document with 378
pages. Private sources; outputs kept outside git.

## Method

- Production path: `experiments.ingest.convert_pdf`, so chrome dropping, reflow and escaping apply.
  The "auto" variant uses the module's `FIELDS` unchanged, so the request has no `parse_method` and
  the service default (auto) applies. The "ocr" variant comes from a probe script outside git that
  sets `mineru_native.FIELDS = FIELDS + (("parse_method", "ocr"),)` before it calls `convert_pdf`.
- Field verification: before the conversions, the probe built a request body with
  `mineru_native._multipart` under each setting. It asserted that the ocr body contains the
  form part `name="parse_method"` with the value `ocr`, and that the auto body has no
  `parse_method` part. Both assertions passed. The OCR runs also took 1.6x longer on both documents.
- Words: whitespace tokens. Headings: `ingest.count_headings`. Blocks: text separated by blank
  lines. Letterless digit blocks or lines: a block or line with a digit and no ASCII letter. Glued
  tokens: tokens matching `[A-Za-z]{3,}\d|\d[A-Za-z]{3,}`. Alpha share: the share of tokens that
  fully match `[A-Za-z]{2,}`.
- Text-layer overlap: L is the multiset of lowercased `[A-Za-z]{2,}` runs in the pypdf text layer
  (`PdfReader`, all pages, `extract_text`). O is the same multiset for the output.
  recall = |O ∩ L| / |L| and precision = |O ∩ L| / |O|, where ∩ takes the minimum count per word.
- Round-trip: `ingest.check_roundtrip` (docmodel `npm ci` done). Flags: codes and counts from
  `conversion_quality.check_entry`, which uses absolute floors only (no corpus median).

## Results

| Count | e1 auto | e1 ocr | e2 auto | e2 ocr |
| --- | --- | --- | --- | --- |
| status / parser / mineru_attempts | ok / mineru / 1 | ok / mineru / 1 | ok / mineru / 1 | ok / mineru / 1 |
| wall time (s, shared service) | 219.4 | 378.6 | 511.1 | 841.4 |
| words | 76,296 | 71,733 | 70,033 | 70,033 |
| headings | 181 | 181 | 180 | 180 |
| blocks | 1,282 | 1,267 | 1,420 | 1,420 |
| letterless digit blocks | 0 | 2 | 0 | 0 |
| letterless digit lines | 152 | 154 | 106 | 106 |
| glued tokens (share) | 45 (0.0006) | 62 (0.0009) | 108 (0.0015) | 108 (0.0015) |
| alpha 2+ share | 0.7175 | 0.7125 | 0.6822 | 0.6822 |
| text-layer recall | 0.9430 | 0.9068 | 0.2340 | 0.2340 |
| text-layer precision | 0.9238 | 0.9503 | 0.0555 | 0.0555 |
| round-trip | parses, idempotent, 181 sections | parses, idempotent, 181 sections | parses, idempotent, 180 sections | parses, idempotent, 180 sections |
| quality flags | long_line 3 | long_line 3 | none | none |

Text layer (pypdf): e1 has 67,894 words, 63,337 alpha runs, glued share 0.0004 and alpha share
0.7966. e2 has 9,652 words, 12,883 alpha runs, glued share 0.1599 and alpha share 0.1685.

Per document:

- e1: OCR is worse on most counts. It has 4,563 fewer words (-6.0%), 17 more glued tokens (+38%),
  2 more letterless digit blocks and 2 more lines, and an alpha share lower by 0.005. Its recall
  against the text layer is lower by 0.036. It is better only on precision (+0.027) and has 15
  fewer blocks. Headings, round-trip and flags are the same.
- e2: the ocr output is byte-identical to the auto output, so every count is equal. Auto mode
  appears to OCR e2 already. e2's text layer is mostly unusable: its alpha share is 0.17 and 16%
  of its tokens are glued. That explains the low recall and precision against the layer, which
  says nothing about the quality of the output. The auto word count also equals the R257/A1 e2
  output (70,033).

## Recommendation for fix (b)

Drop (b) as already solved by (a). The defect the operator saw on e2 (words glued to numbers) came
from the pypdf fallback. The glued share was 0.16 in R255 and is 0.0015 now that MinerU parses e2.
Forcing OCR on e2 changes nothing, and on e1 it gives fewer words and more glued tokens. e1's
letterless digit lines (152 auto, 154 ocr) are not reduced by OCR.

Simplest automatic trigger, had a retry been wanted: the glued-token share of the pypdf text layer
(e1 0.0004, e2 0.1599). On the outputs it is 0.0006, 0.0009, 0.0015 and 0.0015, and no output
exceeds 0.002. It separates e2's text layer from e1's, but e2 is the document auto mode already
OCRs, so the trigger would select a document where forcing OCR does not help. Two documents are
too few to set a threshold.

## Residuals

- A first probe run hit a service outage. All four conversions fell back to pypdf (`URLError`),
  and the service's completed-task counter reset to 0. That run is discarded, and the table above
  is the second, clean run.
- Wall times were measured under a load shared with R259/A2, so they are not service speed.
- The text layer is not a reference for e2. No ground truth exists for either document.
