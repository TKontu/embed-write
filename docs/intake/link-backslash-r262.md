# Link backslash: cause checked against MinerU content_list (CO-04)

Assignment R262/A2, base `af0e6197d73fdcee34fb5e0a2ad3dde4d6ebb0b7`. Counts only (I9). Every figure
below is an **automatic count by the executor lane** (regex and remark-gfm counts), not expert
judgment. Tests use synthetic, LLM-built fixtures.

## Input and method

- Probe set: `doc-22`, `doc-28`, `doc-48` (keys as in `link-backslash-r261.md`: sorted output-path
  order of the R261/A1 `converted/` tree; source PDF = same relative path under the private input
  folder). These are three of the smaller documents that the R261/A4 record lists with backslash URLs.
  `doc-23` (470 URLs) was not posted.
- MinerU 3.1.0 at `PARSER_BASE_URL=http://192.168.0.94:8008`, one PDF at a time: 3 posts before the fix,
  the same 3 after (6 in total). A throwaway script outside git (`r262-a2-out/scripts/probe.py`, run with
  `python3 -I`) calls `post_file_parse`, `content_list_of`, then `content_list_to_markdown` twice:
  with no escape (converter alone) and with the ingest escape (production path). The raw response is
  kept only in scratch.
- Bare URL regex `(?:https?://|www\.)(?:\\.|[^\s<>()\[\]])+`; a run is `(\\+)_` inside a URL hit.
  Content_list counts include all text fields, chrome blocks too (so doc-48 has 2 there and 1 in the
  Markdown).
- PDF text layer: pypdf `extract_text` of the same three PDFs: 28 URLs, 0 with a backslash, 10 with `_`.
- Link targets: remark-parse + remark-gfm (docmodel's parser stack) and the `url` of each `link` node.

## Per stage, before the fix (base af0e619)

| doc | stage | URLs | URLs with `\` | runs before `_` |
| --- | --- | --- | --- | --- |
| doc-22 | raw content_list | 17 | 5 | 10 × 1 |
| doc-22 | converter Markdown, no escape | 17 | 5 | 10 × 1 |
| doc-22 | ingest Markdown | 17 | 5 | 10 × 3 |
| doc-28 | raw content_list | 8 | 3 | 4 × 1 |
| doc-28 | converter Markdown, no escape | 8 | 3 | 4 × 1 |
| doc-28 | ingest Markdown | 8 | 7 | 4 × 3 |
| doc-48 | raw content_list | 2 | 2 | 2 × 1 |
| doc-48 | converter Markdown, no escape | 1 | 1 | 1 × 1 |
| doc-48 | ingest Markdown | 1 | 1 | 1 × 3 |

Attribution, now checked: the **MinerU server** puts one backslash before each `_` in a URL (it is
in the raw `content_list`, not in the PDF text layer). `content_list_to_markdown` adds **none**.
Our escape (`experiments/ingest.py` `_md_escape`) adds **two** per `_` (`\` → `\\`, `_` → `\_`),
giving the 3-backslash runs. The other 4 backslash URLs in doc-28 are 7 `\>`: the URL is wrapped in
`<...>` in the source and our escape writes `\<...\>`.

## Fix

- `_md_escape` (shared by all ingest formats, so also the pypdf, txt, html and docx paths): a bare URL
  token keeps `_` and `*` without a backslash. Only tokens that GFM reads as an autolink literal are
  affected: the token starts the text, or follows whitespace or `(` (or `<` for http(s)); the host has a
  `.` and no `_`; trailing `?!.,:*_~` stays outside the token. All other text is escaped as at base.
- MinerU path only (`_mineru_escape`, `_mineru_heading_escape`, called by `_convert_pdf_mineru`):
  `\_` inside such a URL token is first turned back into `_`.

## After the fix (same 3 PDFs posted again at head)

Raw content_list and converter counts are the same as before (MinerU gives the same output).

| doc | ingest URLs | with `\` | runs before `_` | GFM links | link targets with `\` | with `\_` | with `\>` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| doc-22 before | 17 | 5 | 10 × 3 | 17 | 5 | 5 | 0 |
| doc-22 after | 17 | 0 | 0 | 17 | 0 | 0 | 0 |
| doc-28 before | 8 | 7 | 4 × 3 | 8 | 7 | 3 | 7 |
| doc-28 after | 8 | 7 | 0 | 8 | 7 | 0 | 7 |
| doc-48 before | 1 | 1 | 1 × 3 | 1 | 1 | 1 | 0 |
| doc-48 after | 1 | 0 | 0 | 1 | 0 | 0 | 0 |

Round trip: `docmodel/scripts/check-roundtrip.js` (from the main checkout at af0e619, since this
worktree has no `docmodel/node_modules` and there was no network for an install) on the 6 Markdown files.
All 6: `parses: true`, `roundtrip_idempotent: true`. Section counts are the same before and after
(312, 181, 30).

## Residuals

- `<url>` in the source (doc-28: 7 URLs): GFM's autolink literal takes in the closing `>`, whether it is
  escaped (`\>`, link target ends `\>`) or not (target ends `>`). Fixing this needs a design choice:
  write a real CommonMark autolink `<url>` (the brackets stop being visible text) or keep the brackets
  as text and accept them in the target. Nothing was built for this.
- A URL that really ends in `_`/`*`, or has `_` in its host, is still escaped as at base. GFM keeps
  these characters outside the link, so the escape backslash ends up at the end of the link target.
- `www.` after `<` is not treated as a URL (GFM does not autolink it, and an unescaped `_` there can
  become emphasis).
- The 65-PDF intake was not re-run; `doc-23` was not probed.
