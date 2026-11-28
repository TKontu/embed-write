# Readers-canon fresh intake through MinerU (R259/A2, CO-12)

Counts only (I9). This record has no corpus text, titles, author names or file names. Documents are
keyed `doc-NN` in sorted source-path order over the 65 PDFs, the same keying as R252 and R255. The
sorted source list is identical to R255's, so doc-20, doc-39 and doc-60 are the same positions.
Areas are corpus folder names. **Every figure here is an automatic count by the executor lane, not
expert judgment.** The genre file `examples/demo/genre.json` is the demo placeholder. The cap 12 is
the planner's placeholder, not the operator's choice.

**This is not a full MinerU run.** 16 of the 65 PDFs fell back to pypdf (15 on `URLError`, 1 on
`TimeoutError`) and doc-20 failed. Comparisons with R255 that mix parsers are marked below; the R255
output is not fully replaced.

## Run

- Base: `3146a4ae8040538082ed3fc0b477c03c788e9bc6`. The R257/A2 cap (`--sample-max-per-document`)
  and the R258/A1 reflow (`PDF_SHORT_LINE`) are present.
- Command: `PARSER_BASE_URL=http://192.168.0.94:8008 .venv/bin/python -m experiments.intake run SRC OUT --genre examples/demo/genre.json --sample-max-per-document 12`.
  It ran once, detached, with docmodel `npm ci` done first. **Exit 0.** Wall time was 4577 s
  (76 min). Peak RSS was not measured because `/usr/bin/time` is not installed.
- Service `/health` (MinerU 3.1.0, max_concurrent_requests 3). Before the run: queued 0,
  processing 0, completed 48, failed 0. After the run: queued 0, processing 0, completed 53,
  failed 0. Lane R259/A1 used the same service at the same time.
- Ingest: 73 files, **ok 64, failed 1, unsupported 8**. All 8 manifests, the root one included, are
  now `unsupported` ("manifest file skipped"). The R255 root-manifest defect is fixed. Of the 65
  PDFs, 64 are ok and 1 failed (doc-20, see below), so the expected 65 ok was **not** reached.
- Parser per PDF: **mineru 49, pypdf 16**. `mineru_attempts`: 1 attempt for 47 documents,
  2 attempts for 2 (doc-25 and doc-57; both succeeded on the retry). The field is absent on the
  16 pypdf documents.
- `mineru_error`: **URLError 15** (doc-01, 02, 06–12, 15–20: three bursts of 2, 7 and 6 documents;
  doc-03 to 05 and doc-13, 14 in between went through MinerU) and **TimeoutError 1** (doc-27).
  The service was intermittently unreachable in the first 188 s of the run (about 4 % of the wall
  time; each failed document ended within about 2 s, by converted-file times, planner review
  count), and reachable for every document from doc-21 on. The cause was not diagnosed (it may be
  contention with R259/A1). The service was healthy before and after the run.

## Intake steps

- ingest ok (ok 64, failed 1, unsupported 8)
- conversion_quality ok (73 checked, 31 flagged)
- corpus_stats ok (64 documents, 3449 sections, 76749 sentences)
- sections ok (63 have headings, 1 inferred, 23 formatting sections, 0 corrected)
- boilerplate ok (13 repeated, 0 near-duplicate documents)
- annotation_sample ok (300 drawn of 300 requested, 30 repeat, 33 strata, 32 test documents,
  331 inferred and 36296 unknown sentences)
- metadata, prelabel and discovery were skipped by design (CO-06; no model endpoint; not requested)

## Per area (PDFs)

| area | files | parser used | ok | failed | flag codes |
| --- | ---: | --- | ---: | ---: | --- |
| biology | 7 | mineru 3, pypdf 4 | 7 | 0 | few_headings 1, long_line 25, roundtrip_failed 2 |
| computing | 12 | mineru 2, pypdf 10 | 12 | 0 | few_headings 1, long_line 25, roundtrip_failed 2, too_few_words 1 |
| engineering | 10 | mineru 8, pypdf 2 | 9 | 1 | conversion_failed 1, long_line 155, merged_columns 1 |
| essays | 5 | mineru 5 | 5 | 0 | few_headings 1, long_line 2 |
| physics | 9 | mineru 9 | 9 | 0 | few_headings 2, long_line 4 |
| social-science | 12 | mineru 12 | 12 | 0 | broken_table 2, long_line 4 |
| top10 | 10 | mineru 10 | 10 | 0 | few_headings 3, long_line 1, no_headings 1 |
| **total** | 65 | mineru 49, pypdf 16 | 64 | 1 | see below |

## Flags against R255

| code | R255 | R259 |
| --- | ---: | ---: |
| broken_table | 3 | 2 |
| conversion_failed | 0 | 1 (doc-20) |
| few_headings | 8 | 8 |
| long_line | 70 | 216 |
| merged_columns | 1 | 1 |
| no_headings | 1 | 1 |
| roundtrip_failed | 7 | 4 |
| too_few_words | – (code not in R255) | 1 |
| documents flagged | 23 of 73 | 31 of 73 |

Not like for like: R255 had 4 pypdf documents, R259 has 16. The 4 `roundtrip_failed` of R259 are
all pypdf documents with a cause of their own (`delete` nodes), and most of the `long_line` rise
is on pypdf documents (141 of 216 on doc-27), so this table does not measure the MinerU-path fixes.

- `too_few_words`: doc-09 (computing, pypdf fallback; 34 words over 2 pages against a corpus median
  of 602.1 words per page).
- `roundtrip_failed`: doc-02, doc-06, doc-11 and doc-12. All four are pypdf fallbacks and all four
  fail to parse with `Unsupported mdast node type "delete"`. None of R255's seven (doc-22, 23, 25,
  27, 28, 29, 48) recur.
- Round trip over the 64 ok PDFs: parse 60, idempotent 60, failing 4. R255 had 65 ok PDFs: parse 64,
  idempotent 58, failing 7.
- `long_line` rose mostly where pypdf was used: 141 of the 216 are on doc-27 (pypdf after a
  TimeoutError), and biology and computing gained 21 and 22 on their pypdf fallbacks.

## Replaced sources (R258/A2)

Word counts are `\w+` tokens in the converted `.md`, counted by this lane.

| doc | area | R255 parser / words / flags | R259 parser / status / words / flags |
| --- | --- | --- | --- |
| doc-20 | engineering | mineru / 10 / 0 | pypdf after URLError / **failed** / 0 / conversion_failed ("no extractable text (OCR not supported)") |
| doc-39 | physics | mineru / 74 / 0 | mineru / ok / 7363 / 0 |
| doc-60 | top10 | mineru / 23 / 0 | mineru / ok / 7148 / long_line 1 |

doc-20 was never sent to MinerU successfully in this run. pypdf finds no text layer in it, so it
does not show the replacement.

## Corpus-wide text shape

Counting method: a lane script reads every converted PDF `.md` (ok status). Fenced blocks are
skipped. A paragraph is a run of consecutive non-blank lines, ended by a blank line or a heading. A
line starting with `|`, `>`, `<`, a bullet or `N.`/`N)` also ends a paragraph and is not counted. A
"multi-line paragraph" has 2 or more lines. "Letterless block" means a blank-line-separated block
outside fences, not starting with `|`, that contains no letter. Headings are lines starting with `#`.

| count | R255 (65 docs) | R259 (64 docs) | R255, 46 docs mineru in both | R259, same 46 |
| --- | ---: | ---: | ---: | ---: |
| multi-line paragraphs | 3549 | 289 | 294 | 257 |
| headings containing `\` | 218 | 47 | 73 | 11 |
| letterless blocks | 49 | 862 | 18 | 18 |

Corpus-wide totals mix the parser shift and the R258/A1 reflow, so the 46-document subset (MinerU
in both runs) is the like-for-like comparison. The rise in letterless blocks comes from the pypdf
documents: the subset is unchanged at 18.

## Annotation sample

| | R255 | R259 |
| --- | --- | --- |
| drawn / requested | 300 / 300 | 300 / 300 |
| test documents (step count) | 33 | 32 |
| distinct documents in drawn entries | 26 | 32 |
| largest draw per document | 99 | 10 (cap 12) |
| excluded_non_prose / excluded_short | not reported | 3924 / 0 |
| warning | none (field not present) | none |

Per-area drawn entries:

| area | R255 | R259 |
| --- | ---: | ---: |
| biology | 5 | 38 |
| computing | 9 | 65 |
| engineering | 192 | 36 |
| essays | 0 | 19 |
| physics | 6 | 38 |
| social-science | 12 | 38 |
| top10 | 76 | 66 |

The sample is drawn on output in which 16 PDFs are pypdf fallbacks (10 of the 12 computing PDFs).

## Residuals

- Defect / environment (step `ingest`): 15 MinerU `URLError`s in three bursts within doc-01 to
  doc-20, plus 1 timeout, sent 16 PDFs to pypdf. This run therefore does not show the MinerU-path fixes on biology, computing
  or doc-20. Not diagnosed; possibly contention with R259/A1. A connection error is retried once, at once,
  with no wait (`_convert_pdf_mineru`), so an outage of a few seconds loses the document to pypdf.
  It needs a wait for the service before the retry, and a re-run of those 16 files.
- doc-20 (a replaced source) failed: pypdf found no text layer, and MinerU was unreachable when it
  was sent. Not yet seen through MinerU in a full intake run.
- pypdf output still produces `Unsupported mdast node type "delete"` round-trip failures (4 docs).
- Ingest has 64 ok, not 65, so the R255 output should not yet be treated as fully replaced.
  The sample is capped (max 10 per document) but rests on partly fallback output.
- Peak RSS not measured.
