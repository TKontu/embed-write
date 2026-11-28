# One real report in the demo, headless Chromium (R260/A2, DE-05)

Counts only (I9). This record holds no corpus text, titles, author names or file names. Documents
are keyed `doc-NN` in sorted source-path order over the 65 PDFs (the keying of
`docs/intake/readers-canon-r259.md`). Areas are corpus folder names. **Every figure here is an
automatic count by the executor lane, not expert judgment.** Nothing was read or judged.

There are **no move labels** for real reports: no local LLM ran and there are no expert labels. So
every overlay, inspector and comparison view below shows its empty state. That is expected here and
is not counted as a defect.

## Setup

- Base and head of the run: `059f73f31c709f05626776f2258fd863ab230d0d`. There is no product code
  change.
- Input (private, read-only): the R259/A2 intake output. The parser for each document comes from
  `converted/ingest_report.json` (`files[].parser`: mineru 49, pypdf 16). Flags come from
  `conversion_quality.json`. A document missing from its `documents` list has zero flags (73
  checked, 31 flagged).
- How the documents were chosen (mechanical): 49 documents are mineru and ok, and 32 of those have
  zero flags. The word count is `\w+` tokens. Of the 32, the lower median is **doc-49
  (social-science), 5752 words, 0 flags**. The stress case is the mineru document with the most
  `long_line` flags. That is **doc-23 (engineering), 111949 words, 4 flags, all `long_line`**,
  with no tie.
- Each `.md` was copied to a private folder outside git. The copy keeps the `area/<folder>/paper.md`
  path, so the `sections.json` key still matches. The demo ran on the copies only. Before each run,
  the copies were restored from pristine copies. The scripts, the DevTools driver (Node 22 built-in
  `WebSocket`, no dependency) and the dumps are in the same private folder.
- `npm ci --offline` was run in `editor/` and `docmodel/`, because `node_modules` was missing.
- Browser: `chromium_headless_shell-1194` with `--headless --remote-debugging-port`, bound to
  127.0.0.1. The viewport was 1400×900. Nothing was downloaded.
- Command: `cd editor && npm run demo -- --report REPORT --port <free port>`. The ports were
  18761–18765. A second run added `--sections OUT/sections.json`. The server started each time, and
  the URL shape is `http://127.0.0.1:<port>/`. After each run the server and browser were stopped.
  A port check then returned no HTTP response (curl `000`) on every port used.

## Per document

| check | doc-49 (median) | doc-23 (stress) |
| --- | --- | --- |
| file bytes / lines | 36332 / 324 | 736921 / 4513 |
| top-level blocks (docmodel) | 156 (134 paragraph, 22 heading) | 2125 (1957 paragraph, 144 heading, 24 table) |
| headings / tables / images | 22 / 0 / 0 | 144 / 24 / 0 |
| links | 19 link-marked text nodes, 0 `[..](..)` in source (all GFM bare-URL/e-mail literals) | 470 link-marked text nodes, 0 `[..](..)` in source |
| HTTP: page `/` | 200 (8618 B) | 200 (8618 B) |
| HTTP: app script `/@app/demo/app.js` | 200 | 200 |
| HTTP: `/api/samples` | 200 (one entry) | 200 (one entry) |
| HTTP: `/api/sample/REPORT` | 200, 36332 B | 200, 736921 B |
| HTTP: other name | 404 (refused) | 404 (refused) |
| editor mounted | yes | yes |
| time to first render (navigate → status "Loaded"), rough | 516 ms on the first run; 9494–21150 ms on 4 later runs | 8204 ms; 9233 ms with `--sections` |
| rendered top-level children vs model blocks | 156 = 156 | 2125 = 2125 |
| console | 0 exceptions, 0 warnings; 6 `log.error.network` (all HTTP 404) | same: 0 / 0 / 6 |
| JS heap used (page) | 10 MB | 38 MB |
| server RSS after the run | 62 MB | 85 MB |
| source view toggle | on: textarea shown; off: rich view back, 156 children | on/off works, 2125 children |
| parse → serialize (docmodel) | **not identical: 19 lines differ** (same line count) | **not identical: 528 lines differ** |
| save with no edit | **not identical**: sha256 changed, 19 lines changed, 36332 → 37076 B | **not identical**: 528 lines changed, 736921 → 781687 B |
| one-char edit through the page, then save | exactly 1 line changed against the previous save, +1 byte, the char is at the end of that paragraph's line (block 3) | exactly 1 line changed, +1 byte (block 4) |
| same edit against the original file | 20 lines differ (19 from the round trip + 1) | 529 lines differ |
| `--sections`: badges | 0. The entry is `has_headings` with 0 sections. Status: "0 provisional inferred sections"; the section controls are mounted | 0, same reason |

The 6 network 404s are the demo's own optional endpoints in report mode: `moves`, `support`,
`register`, `corrections`, `sections` and `section-corrections`. With `--sections` there are 5,
because `sections` returns 200 with an empty list.

Round-trip diff, character-class counts only (no text). The serializer is idempotent on a second
pass for both documents.
- doc-49: of the 19 lines, 18 come from bare URL/e-mail literals rewritten as explicit
  `[text](url)` links (19 links; `[`, `]`, `(`, `)` 19 each). 1 line is backslash-escape only.
- doc-23: 470 bare literals were rewritten as explicit links, 116 lines are backslash-escape only,
  and 5055 backslashes were added in total.

`conversion_quality`'s round-trip check did not flag either document. It probably checks parsing
and idempotence, not byte identity.

## Empty state of the UI without labels

These are UI texts and may be quoted. They are the same for both documents.

- Legend: "Legend · Provisional labels: unreviewed placeholders · Placeholder move names for the
  demo, not the expert's inventory." It is followed by the demo genre's 4 moves (Context, Gap,
  Method, Finding) with their one-line definitions, a "No signal here" / "Other" entry, and a
  "Method text" block that repeats the same 4 definitions.
- Status: "Loaded REPORT — 0 provisional labels; moves overlay has no entries in this sample,
  paragraph level".
- Minimap: collapsed, 2 children, the only text is "Show minimap". Move marks in the editor: 0.
- Inspector: 1 child, "No signal here".
- Open issues: 5 items: "Missing move: Context", "… Gap", "… Method", "… Finding" and 1
  "Unlabeled passage". The passage is the whole document.
- Comparison strip: 4 children: "This draft", "Typical sequence (0 synthetic samples, LLM-built)",
  "Pattern fit, not a verdict."
- None of these elements shows content that comes from the document.

## Scale

The larger document (doc-23) has 20× the bytes (736921) and 13.6× the blocks (2125) of doc-49. It
rendered with every block present. Its `docmodel` parse took 531 ms against 61 ms. Its page heap
was 38 MB against 10 MB.

The in-browser render time could not be compared. The host load average was about 20 on 20 cores,
shared with other lanes. Over 4 later runs the median document itself took 9.5–21 s, and its
DOMContentLoaded reached 12.7 s. Only the first run (516 ms) looks unloaded, so the render-time
growth is **not measured**.

## What the expert would see first

1. **Save with no edit rewrites the file** (editor/docmodel serializer). The changed lines are 19
   for doc-49 and 528 for doc-23. One-character edits are still exactly one line against the
   previous save.
2. **Bare URLs and e-mails become explicit `[text](url)` links on save** (docmodel serializer;
   the conversion emits bare literals). 19 for doc-49, 470 for doc-23.
3. **Backslash escapes added on save** (docmodel serializer). 1 line for doc-49; 116 lines and
   5055 backslashes for doc-23.
4. **The source view is not the file** (editor). The status says "raw Markdown, byte-for-byte",
   but the textarea holds the re-serialized text. For doc-49 that is 36849 chars against the
   file's 36105; for doc-23 it is 777946 against 733180.
5. **Every optional endpoint logs a console error on load** (demo). There are 6 HTTP 404
   `log.error.network` entries per load (5 with `--sections`). There are 0 script exceptions.
6. **Slow first render under host load** (editor/demo, not isolated). doc-23 took about 8–9 s,
   and doc-49 took 0.5–21 s.
7. **The comparison strip says "0 synthetic samples, LLM-built" for a real report** (demo
   wording). This is 1 caption.
8. **The legend repeats the 4 move definitions twice** (demo): in the panel and in "Method
   text". This is 1 repetition.

## Residuals

- The defects 1–4 above are not fixed; this lane only records them. They need their own row
  (docmodel serializer: keep GFM autolink literals and avoid escapes that are not needed; source
  view: show the loaded bytes, or change the status text).
- The DE-05 behaviour is seen with this run, but the save is not byte-preserving on real reports.
  Whether that blocks DE-05 is the planner's or expert's call.
- No move labels exist for real reports, so overlay, inspector, minimap and comparison were seen
  only in their empty state.
- `--sections`: both documents have 0 inferred sections, so the badge rendering was not exercised
  on real data.
- The render time and its growth with size are not measured cleanly (host load about 20 on 20
  cores).
- The server RSS was sampled once after each run, not as a peak.
- The edit test covered one paragraph per document (the end of a line). A mid-line edit, a table
  edit and a heading edit were not tried.
- The intake round-trip flag (`roundtrip_failed`) did not catch defects 1–3. The conversion quality
  check may need a byte-identity count.
