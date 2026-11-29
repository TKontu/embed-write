# Link backslash count, R261 intake output (CO-04)

Assignment R261/A4, base `bff06fafc183f0a7b9f015a7d3bac367efd997c6`. Counts only (I9). Every figure
below is an **automatic count by the executor lane**, not expert judgment.

## Input and method

- Input (private, read-only, not in git): the R261/A1 intake output `converted/` tree, 7 area folders,
  65 converted `.md` files. `ingest_report.json` lists all 65 with `parser: mineru`.
- Keys: `doc-NN` numbers the 65 `.md` files in sorted output-path order (`docs/intake/readers-canon-r261.md`
  is not on this base, so the order could not be checked against it).
- A throwaway script outside git (`r261-a4-out/count.py`, `runs.py`, run with `python3 -I`) uses regexes,
  not the docmodel parser (that is the JS package, not importable from Python):
  - link/image: `!?\[(?:\\.|[^\]\\])*\]\(((?:\\.|[^)\\\s])*)`, with the destination captured;
  - bare URL: `(?:https?://|www\.)(?:\\.|[^\s<>()\[\]])+` outside link spans;
  - after a backslash: `\\(.)` in each hit (so an escaped backslash `\\` counts as class `\`);
  - runs: `(\\+)(.?)`, giving the backslash run length and the character after it.
- No MinerU, no network. MinerU's raw `content_list` is **not** kept in the output tree (only `.md` and
  `.json` reports), so attribution is inferred, as described below.

## Totals

| Measure | Count |
| --- | --- |
| converted `.md` files | 65 |
| Markdown links/images | 0 |
| link/image destinations with a backslash | 0 |
| bare URLs | 567 |
| bare URLs with a backslash | 242 |

Character after a backslash (in bare URLs): `\` 515, `_` 512, `>` 7; `.`, `-`, `#` and other: 0.

Backslash runs: 512 runs of three backslashes followed by `_`; 3 runs of two backslashes followed by
something other than `_` or `>`; 7 single backslashes followed by `>`.

## Per document (documents with at least one URL)

| doc | area | links | links with `\` | bare URLs | bare URLs with `\` |
| --- | --- | --- | --- | --- | --- |
| doc-01 | biology | 0 | 0 | 4 | 0 |
| doc-04 | biology | 0 | 0 | 2 | 0 |
| doc-15 | computing | 0 | 0 | 3 | 0 |
| doc-21 | engineering | 0 | 0 | 2 | 0 |
| doc-22 | engineering | 0 | 0 | 17 | 5 |
| doc-23 | engineering | 0 | 0 | 470 | 225 |
| doc-27 | engineering | 0 | 0 | 6 | 1 |
| doc-28 | engineering | 0 | 0 | 8 | 7 |
| doc-29 | engineering | 0 | 0 | 10 | 3 |
| doc-34 | essays | 0 | 0 | 1 | 0 |
| doc-37 | physics | 0 | 0 | 1 | 0 |
| doc-38 | physics | 0 | 0 | 2 | 0 |
| doc-39 | physics | 0 | 0 | 1 | 0 |
| doc-40 | physics | 0 | 0 | 2 | 0 |
| doc-41 | physics | 0 | 0 | 2 | 0 |
| doc-42 | physics | 0 | 0 | 3 | 0 |
| doc-44 | social-science | 0 | 0 | 2 | 0 |
| doc-45 | social-science | 0 | 0 | 2 | 0 |
| doc-46 | social-science | 0 | 0 | 4 | 0 |
| doc-48 | social-science | 0 | 0 | 1 | 1 |
| doc-49 | social-science | 0 | 0 | 10 | 0 |
| doc-54 | social-science | 0 | 0 | 8 | 0 |
| doc-55 | social-science | 0 | 0 | 1 | 0 |
| doc-56 | top10 | 0 | 0 | 1 | 0 |
| doc-57 | top10 | 0 | 0 | 3 | 0 |
| doc-62 | top10 | 0 | 0 | 1 | 0 |

## doc-23 against R259

R261 doc-23: 225 of 470 URLs hold a backslash. That equals the R259 figure (225 of 470). Assumption:
doc-23 names the same source in both rounds; this lane did not check that, to keep the private file
names out of the record.

## Source attribution (inferred)

`experiments/ingest.py` `_md_escape` puts a backslash before each of `` \ ` * _ [ ] < > | `` (and `&`
entities) in MinerU text. Every character found after a backslash is in that set (outside the set: 0).

- 512 × `\\\_`: this is what `_md_escape` makes of a source `\_`: `\` becomes `\\` and `_` becomes
  `\_`. So the **converter** gave a literal backslash before `_`, and **our escaping** then doubled
  it and escaped the underscore. A bare `_` in the source would give only `\_` (1 backslash). That
  case was not found.
- 3 × `\\` + other character: a converter backslash, escaped by us.
- 7 × `\>`: our escaping of a `>` that the converter put in or next to a URL.

How this was decided: backslash-run lengths checked against the escape set in the code. It was not
checked against raw `content_list`, which the output tree does not hold. Treat it as inference.

## Residuals (not fixed here)

- Converter: MinerU's text holds a literal `\_` inside URLs (515 converter backslashes in 242 URLs).
- Our escaping: `_md_escape` escapes URL text as plain prose, so source `\_` becomes `\\\_` and `>`
  becomes `\>`. Nothing un-escapes or detects URLs before escaping.
- There are no Markdown links/images in the output, so all affected URLs are bare text.
- Raw `content_list` is not saved, so attribution can't be confirmed directly.

## Commands

```sh
python3 -I r261-a4-out/count.py r261-a1-out    # totals, per-doc table, chars after backslash
python3 -I r261-a4-out/runs.py r261-a1-out     # backslash run lengths; parser per file
.venv/bin/python -m unittest discover -s tests  # local gate (result in PR)
```
