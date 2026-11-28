# Readers-canon replacement sources through MinerU (R258/A2, CO-05)

Counts only (I9). This record has no corpus text, titles, author names or file names. The three
operator-replaced sources (formerly the 1-page stubs doc-20, doc-39, doc-60 in R255) are keyed s1 to
s3, smallest file first. The private key map stays outside git. Ran by the executor lane; every
figure is an automatic count, not expert judgment.

## Run

- Base 329ea4d (`329ea4dae8b4f983a52e1c8037c41fcc553ec449`), MinerU 3.1.0 at the local service
  (max_concurrent_requests 3). `/health` before: queued 0, processing 0, completed 44, failed 0.
  After: queued 0, processing 0, completed 47, failed 0.
- `PARSER_BASE_URL=http://192.168.0.94:8008 .venv/bin/python -m experiments.ingest convert SRC OUT/converted`
  (one invocation, files in sequence, default timeouts): **exit 0**, ok 3, failed 0,
  unsupported 0. Wall time 44.7 s for all three files (not timed per file).
- `.venv/bin/python -m experiments.conversion_quality check OUT/converted/ingest_report.json OUT/quality.json`:
  **exit 0**, 3 checked, 1 flagged, `long_line` 1.
- Word counts are whitespace tokens. Text-layer counts come from `pypdf.PdfReader`, all pages.

## Per document

| | s1 | s2 | s3 |
| --- | ---: | ---: | ---: |
| pages (pypdf) | 12 | 14 | 60 |
| text layer | yes | yes | no (0 words) |
| status | ok | ok | ok |
| parser | mineru | mineru | mineru |
| mineru_attempts | 1 | 1 | 1 |
| mineru_error | - | - | - |
| dropped chrome | none | header 13, page_number 7 | footer 30, header 36, page_number 23 |
| headings | 12 | 12 | 20 |
| output words | 7311 | 8233 | 6674 |
| pypdf text-layer words | 7219 | 6606 | n/a |
| output / text-layer words | 1.01 | 1.25 | n/a |
| round trip | parses, idempotent, 12 sections | parses, idempotent, 12 sections | parses, idempotent, 20 sections |
| quality flags | none | long_line 1 | none |
| near-empty (< 200 words) | no | no | no |

OCR-quality proxy for s3 (automatic, not a judgment): 5817 of 6674 output tokens (0.87) are
alphabetic words of 2+ letters after stripping edge punctuation. For comparison, the same proxy
gives 0.93 on s1 and 0.66 on s2.

## Gate

- local: `.venv/bin/python -m unittest discover -s tests` at 329ea4d: 2070 tests, OK, 4 skipped
  (`.venv` created per CLAUDE.md install; `docmodel/node_modules` already present).

## Residuals

- s3 gives about 111 output words per page over 60 pages. Whether that is complete OCR is not
  judged here (expert spot-check, CO-05).
- s2 output is 1.25x its text layer and has the lowest alphabetic share. The cause (tables, formulas
  or duplication) is not diagnosed.
- The 65-document intake with these replacements is not run here (a later lane).
