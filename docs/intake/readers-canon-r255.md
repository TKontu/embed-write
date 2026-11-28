# Readers-canon intake through MinerU, no staging (R255/A1, CO-04)

Counts only (I9). This report has no corpus text, titles or file names. Documents are keyed `doc-NN`
in sorted source-path order over the 65 PDFs (the same keying as R252). Areas are the corpus folder
names. The private key map stays outside git.

## Run

- Source: `input/publications/readers-canon-validated/` read directly, with no staging tree. 65 PDFs
  in 7 areas, plus 8 Markdown manifests (1 at the root, 1 per area).
- Command: `PARSER_BASE_URL=http://192.168.0.94:8008 .venv/bin/python -m experiments.intake run SRC OUT --genre examples/demo/genre.json`
  at base 42859a3 (default `PARSER_TIMEOUT_S` 300). Files ran one at a time. **Exit 0.**
- Service `/health` (MinerU 3.1.0, max_concurrent_requests 3): before the run, queued 0,
  processing 0, completed 68, failed 0. After the run, queued 0, processing 0, completed 37,
  failed 0. The completed counter went down, which is consistent with the 86400 s task-retention
  cleanup (inferred).
- Ingest: 73 files, ok 66, failed 0, unsupported 7. The 7 per-area manifests were reported as
  unsupported `manifest file skipped`. **0 failures, including 0 stem-collision failures.** All 66
  ok outputs have distinct paths. The root-level manifest was **not** skipped: it was converted as
  one `.md` document (status ok, 0 flags). This is why 66 documents are ok rather than 65 (see
  Residuals).
- Intake steps: ingest ok; conversion_quality ok (73 checked, 23 flagged); corpus_stats ok
  (66 documents, 4133 sections, 116866 sentences); sections ok (65 have headings, 1 inferred);
  boilerplate ok (6 repeated, 0 near-duplicate documents); annotation_sample ok (300 drawn,
  33 test documents, 33 strata). metadata, prelabel and discovery were skipped by design (no
  `--metadata`, no model endpoint, not requested).

## Per area (PDFs)

| area | files | parser used | ok | failed | flag codes |
| --- | ---: | --- | ---: | ---: | --- |
| biology | 7 | mineru 7 | 7 | 0 | few_headings 1, long_line 4, merged_columns 1 |
| computing | 12 | mineru 12 | 12 | 0 | broken_table 1, few_headings 1, long_line 3 |
| engineering | 10 | mineru 7, pypdf 3 | 10 | 0 | long_line 53, roundtrip_failed 6 |
| essays | 5 | mineru 5 | 5 | 0 | few_headings 1, long_line 2 |
| physics | 9 | mineru 9 | 9 | 0 | few_headings 2, long_line 4 |
| social-science | 12 | mineru 12 | 12 | 0 | broken_table 2, long_line 4, roundtrip_failed 1 |
| top10 | 10 | mineru 9, pypdf 1 | 10 | 0 | few_headings 3, no_headings 1 |
| **total** | 65 | mineru 61, pypdf 4 | 65 | 0 | broken_table 3, few_headings 8, long_line 70, merged_columns 1, no_headings 1, roundtrip_failed 7 |

Four files fell back to pypdf. For doc-25, doc-27 (engineering) and doc-57 (top10), MinerU raised
`TimeoutError`, the same three files as in R252. For doc-29 (engineering), MinerU raised `URLError`.
All four still converted through pypdf.

## Per document

| doc | area | parser | status | MinerU fallback | roundtrip_failed | flags |
| --- | --- | --- | --- | --- | --- | ---: |
| doc-01 | biology | mineru | ok | - | - | 1 |
| doc-02 | biology | mineru | ok | - | - | 5 |
| doc-03 | biology | mineru | ok | - | - | 0 |
| doc-04 | biology | mineru | ok | - | - | 0 |
| doc-05 | biology | mineru | ok | - | - | 0 |
| doc-06 | biology | mineru | ok | - | - | 0 |
| doc-07 | biology | mineru | ok | - | - | 0 |
| doc-08 | computing | mineru | ok | - | - | 0 |
| doc-09 | computing | mineru | ok | - | - | 0 |
| doc-10 | computing | mineru | ok | - | - | 3 |
| doc-11 | computing | mineru | ok | - | - | 0 |
| doc-12 | computing | mineru | ok | - | - | 0 |
| doc-13 | computing | mineru | ok | - | - | 0 |
| doc-14 | computing | mineru | ok | - | - | 0 |
| doc-15 | computing | mineru | ok | - | - | 0 |
| doc-16 | computing | mineru | ok | - | - | 1 |
| doc-17 | computing | mineru | ok | - | - | 0 |
| doc-18 | computing | mineru | ok | - | - | 0 |
| doc-19 | computing | mineru | ok | - | - | 1 |
| doc-20 | engineering | mineru | ok | - | - | 0 |
| doc-21 | engineering | mineru | ok | - | - | 0 |
| doc-22 | engineering | mineru | ok | - | yes | 2 |
| doc-23 | engineering | mineru | ok | - | yes | 1 |
| doc-24 | engineering | mineru | ok | - | - | 0 |
| doc-25 | engineering | pypdf | ok | TimeoutError | yes | 52 |
| doc-26 | engineering | mineru | ok | - | - | 0 |
| doc-27 | engineering | pypdf | ok | TimeoutError | yes | 1 |
| doc-28 | engineering | mineru | ok | - | yes | 2 |
| doc-29 | engineering | pypdf | ok | URLError | yes | 1 |
| doc-30 | essays | mineru | ok | - | - | 2 |
| doc-31 | essays | mineru | ok | - | - | 1 |
| doc-32 | essays | mineru | ok | - | - | 0 |
| doc-33 | essays | mineru | ok | - | - | 0 |
| doc-34 | essays | mineru | ok | - | - | 0 |
| doc-35 | physics | mineru | ok | - | - | 0 |
| doc-36 | physics | mineru | ok | - | - | 1 |
| doc-37 | physics | mineru | ok | - | - | 1 |
| doc-38 | physics | mineru | ok | - | - | 0 |
| doc-39 | physics | mineru | ok | - | - | 0 |
| doc-40 | physics | mineru | ok | - | - | 0 |
| doc-41 | physics | mineru | ok | - | - | 1 |
| doc-42 | physics | mineru | ok | - | - | 0 |
| doc-43 | physics | mineru | ok | - | - | 3 |
| doc-44 | social-science | mineru | ok | - | - | 0 |
| doc-45 | social-science | mineru | ok | - | - | 0 |
| doc-46 | social-science | mineru | ok | - | - | 0 |
| doc-47 | social-science | mineru | ok | - | - | 0 |
| doc-48 | social-science | mineru | ok | - | yes | 1 |
| doc-49 | social-science | mineru | ok | - | - | 0 |
| doc-50 | social-science | mineru | ok | - | - | 0 |
| doc-51 | social-science | mineru | ok | - | - | 0 |
| doc-52 | social-science | mineru | ok | - | - | 0 |
| doc-53 | social-science | mineru | ok | - | - | 4 |
| doc-54 | social-science | mineru | ok | - | - | 0 |
| doc-55 | social-science | mineru | ok | - | - | 2 |
| doc-56 | top10 | mineru | ok | - | - | 0 |
| doc-57 | top10 | pypdf | ok | TimeoutError | - | 0 |
| doc-58 | top10 | mineru | ok | - | - | 0 |
| doc-59 | top10 | mineru | ok | - | - | 0 |
| doc-60 | top10 | mineru | ok | - | - | 0 |
| doc-61 | top10 | mineru | ok | - | - | 1 |
| doc-62 | top10 | mineru | ok | - | - | 1 |
| doc-63 | top10 | mineru | ok | - | - | 0 |
| doc-64 | top10 | mineru | ok | - | - | 2 |
| doc-65 | top10 | mineru | ok | - | - | 0 |

## Comparison with R252

| | R252 (staged symlinks) | R255 (direct) |
| --- | --- | --- |
| staging tree | yes | no |
| ingest ok / failed / unsupported | 65 / 0 / 0 | 66 / 0 / 7 |
| manifests | excluded by staging | 7 skipped, 1 root manifest converted |
| stem-collision failures | avoided by staging | 0 |
| PDF parsers | mineru 62, pypdf 3 | mineru 61, pypdf 4 |
| documents flagged | 19 of 65 | 23 of 73 checked |
| roundtrip_failed | 0 | 7 |
| sections / sentences | 3332 / 107429 | 4133 / 116866 |
| annotation sample | 300 drawn, 32 strata | 300 drawn, 33 strata |
| exit code | 0 | 0 |

The other flag codes match R252 code for code. The new `roundtrip_failed` flags fall on doc-22,
doc-23, doc-25, doc-27, doc-28, doc-29 and doc-48. Six of them still parse but are not idempotent
on round trip. One does not parse, failing with `Unsupported mdast node type "delete"`.

## Residuals

- Defect (ingest manifest detection, step `ingest`): the root-level meta-manifest is not recognised
  as a manifest. It is ingested as a document, so it enters corpus_stats, sections and the
  annotation sample (stratum count 33 vs 32). Not fixed here (non-goal).
- Defect (step `conversion_quality`, document model round trip): 7 PDFs are flagged
  `roundtrip_failed`. R252 had none. Six are non-idempotent and one has an unsupported mdast
  `delete` node. The cause is not diagnosed. Candidates are the docmodel at this base and output
  that differs from R252's. Not fixed here.
- Not the same run as R252: section and sentence totals differ. This is not attributed.
- The MinerU timeouts and the `URLError` were not retried (non-goal).
- The genre is still the placeholder `examples/demo/genre.json`. The expert spot-check is still
  owed (CO-05).
