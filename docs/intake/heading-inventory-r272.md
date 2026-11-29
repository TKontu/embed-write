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
