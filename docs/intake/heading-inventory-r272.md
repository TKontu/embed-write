# Heading inventory — R272/A1 (HI-04 corpus-headings residual)

Base 2a4c4a374c1338d834db3d35acae26a48cda06f0. Input: the R261 intake's converted Markdown
(private, local only). Output `headings.json` / `summary.json` written to the private
`r272-a1-out` directory, never committed. Area = first path component under the converted dir.

**Every figure here is an automatic count by the executor's tool
(`python3 -m experiments.heading_inventory`), not expert judgment.** No corpus text, headings,
titles or file names are recorded.

Command: `.venv/bin/python -m experiments.heading_inventory <r261 converted> <r272-a1-out> --genre examples/demo/genre.json` — exit 0.

| count | value |
| --- | --- |
| documents | 65 |
| areas | 7 |
| heading occurrences | 4030 |
| — level 1 / level 2 | 180 / 3850 |
| distinct normalized headings | 3477 |
| in >= 2 documents | 67 |
| in >= 5 documents | 11 |
| in >= 10 documents | 3 |
| genre section_types | 0 (demo genre defines none) |
| mapped / unmapped distinct | 0 / 3477 |
| mapped / unmapped occurrences | 0 / 4030 |

Notes (automatic observations): only levels 1–2 occur, and most distinct headings occur in one
document, so the expert's starting list is the 67 headings shared by >= 2 documents. Mapping is
all-null because the demo genre has no `section_types`; a rerun with the expert's genre file
reports the mapped/unmapped split (MV-03/MV-04).

## Rerun 2026-11-29 — R273/A2 (CommonMark fixes)

Base ff227d25a5ae06de0e9b697753c915f0d8f4ecbc. `extract_headings` no longer takes a setext
underline after a list item, quote, table row, ATX heading or thematic break as a heading. It
also hides `#` lines in fences opened inside a list item or quote, and rejects a backtick fence
whose info string contains a backtick. Same command and input, output to the private
`r273-a2-out` directory, exit 0. **These are automatic counts, not expert judgment.**

| count | R272/A1 | R273/A2 |
| --- | --- | --- |
| documents | 65 | 65 |
| heading occurrences | 4030 | 4030 |
| — level 1 / level 2 | 180 / 3850 | 180 / 3850 |
| distinct normalized headings | 3477 | 3477 |
| in >= 2 / 5 / 10 documents | 67 / 11 / 3 | 67 / 11 / 3 |

`headings.json` is byte-identical to the R272 output, so the fixed cases do not occur in this
corpus (automatic observation). Residuals: a numbered line (`1. Title`) over `===` stays a
heading, as the existing fixture expects, although CommonMark reads it as a list item; list and
quote handling is heuristic (one list column, no nested lists or lazy continuation, no HTML
blocks or link reference definitions). This is not a full CommonMark parser.

## Rerun 2026-11-29 — R274/A2 (coverage counts)

Base 2ace62a0846c5599b9dfeb3c107b7f029577becc. `summary.json` gains additive coverage keys; every
existing key keeps its name and value, and `headings.json` is byte-identical to the R272 output
(`cmp`). Same command and input, output to the private `r274-a2-out` directory, exit 0.
Population: the 65 converted documents of the R261 intake. **These are automatic counts, not
expert judgment.**

| count | value |
| --- | --- |
| documents with a heading in >= 2 / 5 / 10 documents | 48 / 42 / 37 of 65 |
| documents without any heading | 1 |
| heading occurrences whose heading is in >= 2 / 5 / 10 documents | 438 / 280 / 121 of 4030 |
| occurrences by level 1 / level 2 | 180 / 3850 |
| areas (top-level folders, root counted as one) | 7 |
| documents per area, min / median / max | 5 / 10 / 12 |
| documents with a shared (>= 2 documents) heading per area, min / median / max | 1 / 7 / 12 |

Notes (automatic observations): about three quarters of the documents (48 of 65) hold at least
one heading shared with another document, but shared headings are only 438 of 4030 occurrences
(about 11 %), so most of each document's headings are its own. Coverage is uneven across areas
(one area has a single document with a shared heading). Area names stay in the private
`summary.json` only.
