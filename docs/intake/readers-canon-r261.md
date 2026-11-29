# Readers-canon full intake through MinerU (R261/A1, CO-12)

Counts only (I9). This record has no corpus text, titles, author names or file names. Documents are
keyed `doc-NN` in sorted source-path order over the 65 PDFs, the same keying as R252, R255 and
R259. Areas are corpus folder names. **Every figure here is an automatic count by the executor
lane, not expert judgment.** The genre file `examples/demo/genre.json` is the demo placeholder. The
cap 12 is the planner's placeholder, not the operator's choice.

**This is a full MinerU run.** All 65 PDFs went through MinerU, none fell back to pypdf, and none
failed. It replaces the R259 run, where 16 PDFs fell back to pypdf.

## Run

- Base: `bff06fafc183f0a7b9f015a7d3bac367efd997c6`. The R260/A1 health wait
  (`PARSER_OUTAGE_WAIT_S`, default 300 s) is present and was left at its default.
- Command: `PARSER_BASE_URL=http://192.168.0.94:8008 .venv/bin/python -m experiments.intake run SRC OUT --genre examples/demo/genre.json --sample-max-per-document 12`.
  It ran once, detached, with docmodel `npm ci` done first. **Exit 0.** Wall time was 4360 s
  (73 min). Peak RSS was not measured because `/usr/bin/time` is not installed.
- Service `/health` (MinerU 3.1.0, max_concurrent_requests 3). Before the run: queued 0,
  processing 0, completed 53, failed 0. After the run: queued 0, processing 0, completed 121,
  failed 0. That is 68 completed tasks: 65 documents plus 3 second attempts. This lane was the only
  MinerU user this round.
- Ingest: 73 files, **ok 65, failed 0, unsupported 8**. The 8 are the manifest files ("manifest
  file skipped").
- Parser per PDF: **mineru 65, pypdf 0**. `mineru_attempts`: 1 attempt for 62 documents,
  2 attempts for 3 (doc-25, doc-27 and doc-57). All three succeeded on the second attempt.
- `mineru_error`: none recorded on any document.
- `mineru_wait_s`: none recorded on any document. The total wait is 0 s. The health wait was
  never needed, so this run does not exercise it. The cause of the three second attempts is not
  recorded in the ingest report.

## Intake steps

- ingest ok (ok 65, failed 0, unsupported 8)
- conversion_quality ok (73 checked, 22 flagged)
- corpus_stats ok (65 documents, 4054 sections, 73560 sentences)
- sections ok (64 have headings, 1 inferred, 23 formatting sections, 0 corrected)
- boilerplate ok (13 repeated, 0 near-duplicate documents, passage table not capped)
- annotation_sample ok (300 drawn of 300 requested, 30 repeat, 32 strata, 32 test documents,
  0 inferred and 37898 unknown sentences)
- metadata, prelabel and discovery were skipped by design (CO-06; no model endpoint; not requested)

## Per area (PDFs)

| area | files | parser used | ok | failed | flag codes |
| --- | ---: | --- | ---: | ---: | --- |
| biology | 7 | mineru 7 | 7 | 0 | few_headings 1, long_line 4 |
| computing | 12 | mineru 12 | 12 | 0 | broken_table 1, few_headings 1, long_line 3 |
| engineering | 10 | mineru 10 | 10 | 0 | long_line 15 |
| essays | 5 | mineru 5 | 5 | 0 | few_headings 1, long_line 2 |
| physics | 9 | mineru 9 | 9 | 0 | few_headings 2, long_line 4 |
| social-science | 12 | mineru 12 | 12 | 0 | broken_table 2, long_line 4 |
| top10 | 10 | mineru 10 | 10 | 0 | few_headings 3, long_line 1, no_headings 1 |
| **total** | 65 | mineru 65 | 65 | 0 | see below |

## Flags against R259

| code | R259 | R261 |
| --- | ---: | ---: |
| broken_table | 2 | 3 |
| conversion_failed | 1 (doc-20) | 0 |
| few_headings | 8 | 8 |
| long_line | 216 | 33 |
| merged_columns | 1 | 0 |
| no_headings | 1 | 1 |
| roundtrip_failed | 4 | 0 |
| too_few_words | 1 | 0 |
| documents flagged | 31 of 73 | 22 of 73 |

R259 had 16 pypdf documents and R261 has none, so most of the changes come from the parser
change, not from code fixes.

- `too_few_words`: none. In R259 it was doc-09 (a pypdf fallback).
- `roundtrip_failed`: none. In R259 it was doc-02, doc-06, doc-11 and doc-12 (all pypdf fallbacks).
- Round trip over the 65 ok PDFs: parse 65, idempotent 65, failing 0. R259 (64 ok PDFs): parse 60,
  idempotent 60, failing 4.
- doc-20 (a replaced source, R258/A2) is now ok through MinerU: 6489 `\w+` tokens, no flags.
  doc-39 has 7363 tokens and no flags. doc-60 has 7148 tokens and no flags (it had long_line 1
  in R259).

## Corpus-wide text shape

This uses the same counting method as R259. A lane script reads every converted PDF `.md` with
ok status and skips fenced blocks. Headings are lines starting with `#`. A "letterless block" is a
blank-line-separated block outside fences that does not start with `|` and contains no letter. The
script reproduces R259's figures (47 and 862) on the R259 output.

| count | R259 (64 docs) | R261 (65 docs) |
| --- | ---: | ---: |
| headings containing `\` | 47 | 29 |
| letterless blocks | 862 | 81 |

## Annotation sample

| | R259 | R261 |
| --- | --- | --- |
| drawn / requested | 300 / 300 | 300 / 300 |
| test documents (step count) | 32 | 32 |
| distinct documents in drawn entries | 32 | 32 |
| largest draw per document | 10 (cap 12) | 10 (cap 12) |
| excluded_non_prose / excluded_short | 3924 / 0 | 4097 / 0 |
| warning | none | none |

Per-area drawn entries:

| area | R259 | R261 |
| --- | ---: | ---: |
| biology | 38 | 38 |
| computing | 65 | 65 |
| engineering | 36 | 46 |
| essays | 19 | 19 |
| physics | 38 | 37 |
| social-science | 38 | 57 |
| top10 | 66 | 38 |

The test split changed (the `split_test_ids_sha256` value differs from R259), so the per-area
counts are drawn from a different set of documents.

## Residuals

- The R260/A1 health wait was not exercised: there was no `mineru_wait_s` and no `mineru_error`.
  It is still not seen against a live outage.
- 3 documents (doc-25, doc-27, doc-57) needed a second MinerU attempt. The ingest report does not
  record why, because no error field is kept when the retry succeeds.
- The pypdf `delete` round-trip defect is not seen here because no document used pypdf. It is not
  fixed.
- `long_line` 33 (15 on engineering) and `broken_table` 3 remain on MinerU output. Not judged.
- Peak RSS not measured.
