# Thin demo (DE-01..DE-03)

Run from `editor/`:

```sh
npm run demo
```

The server prints its localhost URL. Open it; the page lists the `.md` files in the sample
folder, loads one into the editor, shows the provisional move overlay and saves edits through
`atomicWrite`. A strip above the editor is the document minimap (OV-01): one segment per run of same-move blocks, coloured by legendCss.
It starts collapsed; "Show minimap" expands it and the choice survives switching samples (OV-04).
Below it, a comparison strip (OV-02) shows this draft's move order beside the typical order built from transition counts over all demo samples (synthetic, LLM-built; whole document = one section type), with a caption per step — pattern fit, not a verdict.
The inspector also shows "Register" (IN-04) with the named off-register feature (plus note/distance when given) for a block flagged in `<sample>.register.json` (synthetic, LLM-built; no register model runs) — pattern fit, not a verdict.
Below that, an open-issues list (OV-03) names each genre move missing from the labels and each unlabeled passage; clicking a passage selects and scrolls to it.
Hovering a move mark, or putting the cursor in one, fills the signal inspector (IN-01) beside the editor: signal, value, confidence, layer and a "Method" link to that move's genre definition (pattern fit, not a verdict).
The inspector also shows sequence evidence (IN-02): "<move> follows <previous move> in K of N samples" (or "opens the report"), counted over the synthetic, LLM-built demo samples — pattern fit, not a verdict.
The inspector also shows candidate evidence (IN-03) for a block with a support flag from `<sample>.support.json` (synthetic, LLM-built; no support model runs): each candidate block number, a short excerpt and score, or "No candidate evidence found" — pattern fit, not a verdict.

The demo links `neutral-marks.css` so register, support and redundancy marks use the surrounding text colour.

## Insert bar (BH-08, slice 1)

`npm run demo` shows a row of buttons above the editor (`insert-bar.js`): insert table (3 columns by
2 rows), add row below, add column right, delete row, delete column, insert figure, insert footnote.
Each calls the command exported from `src/index.js` unchanged; a button is disabled while its command,
asked without dispatch, refuses at the cursor (and in source view or on a read-only document). Insert
figure asks the image path and an optional caption in the page's own dialog (like the link dialog:
Enter, Tab wraps, Escape, a press outside or an empty path cancel; never `window.prompt`). After a press
the focus is back in the editor. The static placement page (`build-static.js`) mounts no bar.
Beside Footnote (BH-04, A189): **Go to footnote** (`goToFootnote`) jumps from a reference to its text
and from the text to its first reference; **Delete footnote** removes the footnote at the caret, every
reference and its text (`deleteFootnote(footnoteLabelAt(state))`), with no dialog: one Ctrl+Z restores
it. Both are disabled where the caret is at no footnote. Smoke step 19g.

Slice 2 (`xref-bar.js`) adds **Name…**, which names the figure, table or top-level section at the cursor
(`setFigureName`, `setTableName`, `setSectionName`) in an in-page dialog. Names may use only `A-Za-z0-9_-`;
a refused name keeps the dialog open and says why (empty, a character outside that set, or a name another target of the same kind already has). The list comes from `namedTargets` (src/xref.js). It also adds **Reference…**, a list of the
document's named figures, tables and sections, each with its kind, current number and name, that inserts
the one you choose (`insertFigureRef`, `insertTableRef`, `insertSectionRef`). A status list below the bar
shows dangling references, duplicate names and detached names after every change, and is empty
(hidden) when there are none. Both buttons follow the slice 1 rules for disabling and focus.

## Tests

`npm test` (from `editor/`) first runs `pretest`: `scripts/check-docmodel-copy.js` compares
`node_modules/docmodel` (a copy, because of `install-links=true`) with `../docmodel` (`src/` and
`package.json`, byte for byte). If they differ it stops with exit 1, names up to five files and the
count, and says `npm run docmodel:sync` repairs it; a never-installed copy says `npm ci`. Calling
`node --test "test/*.test.js"` directly skips this check.

## Browser smoke

`npm run smoke:browser` (from `editor/`) drives the demo's keyboard paths in a real headless
Chromium over the DevTools protocol (no extra dependency) on a temp copy of `examples/demo`:
load, Ctrl+B/I, Ctrl+K link dialog (Enter, Tab trap, Escape, outside press; with the caret in a
link it edits it: current address shown, "Remove link", one Ctrl+Z restores), Ctrl+Shift+M,
Ctrl+2 and `# ` + text, Ctrl+E, Ctrl+1/Ctrl+3 (and Ctrl+3 again back to a paragraph), the FM-03
block rules (`- `, `1. `, `> `, `[ ] `, ```` ``` ```` + Enter, `---`), the FM-04 inline rules
(`*x*`, `**x**`, `` `x` ``, literal `a_b_c`), FM-06 Backspace after `# `/`- ` and a literal `*`,
and FM-05 paste of text/plain Markdown and text/html. Each step starts from a fresh page load and
asserts the Markdown the demo would save; an uncaught exception or `console.error` during any step
fails it (only the page's optional per-sample 404 probes are allowed, and in steps 18f, 18h and 19f the 404 of the
inserted figure's made-up image path). Steps 18a-18g (BH-08) press each insert-bar button with the mouse and
assert the saved Markdown equals what the button's command gives, the focus is back in the editor and
one Ctrl+Z undoes it; steps 18h-18j name a figure, a table and a section through Name… and insert a
reference to each from the Reference… list, asserting the saved Markdown equals the commands'. Steps 19a-19f (BH-07) check undo grouping with real key
events at the end of the document: a typed run of words is one Ctrl+Z; typing, Ctrl+B on a double-clicked word,
typing undoes as last run, then bold, then first run; typing, Ctrl+2, typing undoes the text after the heading
first, then the heading; typing, an insert-bar press (table, footnote, figure through its dialog), typing
undoes the typed text first, then the inserted block; each Ctrl+Z is checked against the saved Markdown. Paste first tries a Ctrl+V
key event after `navigator.clipboard.write`; headless Chromium on Linux fires no paste event for
it, so the step then dispatches a `ClipboardEvent('paste')` with a `DataTransfer` and says so in a
NOTE line. It prints one PASS/FAIL (or SKIP) line per step and `N passed, M failed` (plus
`, K skipped` when any step skipped); exit 0 only when nothing failed or skipped. Chromium comes from `CHROME_BIN`, else the newest
`~/.cache/ms-playwright/chromium-*/chrome-linux/chrome`; with none it prints
`SKIPPED: no Chromium found` and exits 2. If the host has no usable sandbox it relaunches with
`--no-sandbox` and says so. It is not part of `npm test` (CI has no browser).

## One real report (DE-05 swap, D-011)

Swapping in a real report is this single step:

```sh
npm run demo -- --report "/path/to/Any Report.md"
npm run demo -- --report "/path/to/Any Report.md" --labels /path/to/labels.json
```

The page lists exactly that file (any name, including spaces and non-ASCII), opens it, and saves
edits back to that same file through `atomicWrite`; every other name is refused. Labels come from
`--labels`, else `<report>.moves.json` beside the report, else none. The legend says the labels are
provisional (not "synthetic"); `legend.json` beside the report is used if present. `--labels`
without `--report` is a usage error (one-line message, exit code 2).

CO-14 (D-015): `--sections OUT/sections.json` (intake output; intake `next_steps` adds it for
documents with inferred sections) shows each inferred section boundary as a provisional dashed
divider badge "inferred · <method>" before the block at that line. The badge is a widget, not
document text: nothing is rewritten or saved. The report's entry is the `documents` key its path
ends with. Without `--sections` the page is unchanged; `--sections` without `--report` is a usage
error. A line that does not start a block marks the next block (residual).

DE-07 (D-050): `python -m service.demo_placement build` (repo root) writes a private report copy and its sidecar; `npm run demo -- --report OUT/report.md --placement OUT/report.placement.json` shows each stored placement suggestion as a "machine suggestion" (dotted underline, margin mark ◆, inspector with score and "show the other paragraph"), the limits line above the editor, no minimap, comparison strip or section badge, the text unchanged; `--placement` without `--report` is a usage error; `npm run smoke:browser -- --report … --placement …` checks it in headless Chromium (counts only). DE-08: the builder writes to `output/demo-r313-b/` by default (`--out` to change it) and also drops a suggestion whose own paragraph fails `eligible_flags`; on a placement page the side panel repeats the limits text, lists the suggestions in document order ("machine suggestion k of n", the score, the first 8 words read from the open text, where the other paragraph is) with "previous" and "next", the inspector says where the other paragraph is in the same words, "show the other paragraph" scrolls its top below the header, and the move legend, the overlay and granularity controls and the provisional-label status line are not shown. DE-09: the side panel fits the viewport and does not scroll itself; the limits text is a short line with "show the whole text", which opens the same words over the area of previous/next and the list, never over the inspector (Escape, a choice, previous or next shuts it); its one scroll area is the list, or the opened text while that is open; the list keeps the current entry in view after previous, next or a choice; the margin marks' labels use the list's numbers; the smoke's placement run checks this at 1280 by 900 and 1366 by 768. DE-10: a choice in the list, a margin-mark click, "previous" or "next" leaves a collapsed cursor at the start of the suggestion's sentence (never a selected range), and the panel shows the chosen suggestion also where two sentences abut; Ctrl+Z and Ctrl+Shift+Z (Cmd on macOS) undo and redo on every demo page (a keymap over the history `src/index.js` installs); the list keeps the current entry wholly in view after the window scrolls back to the top and after a resize; a click on a dotted sentence also shuts the opened limits text; the smoke's placement run checks this (P10) at both sizes. The server answers on localhost only.

The legend says "synthetic" only for the shipped `examples/demo` folder; any other `--dir`/`DEMO_DIR`
folder is labelled "unreviewed placeholders".

## Live analysis bridge (LY-01, D-050, D-194)

To display live signals from a local `service/analysis_handler.py` (`TwoLayerAnalysisHandler`)
process while editing, pass its loopback URL with `--analysis-url` (or `DEMO_ANALYSIS_URL`):

```sh
npm run demo -- --analysis-url http://127.0.0.1:<port>
```

- **Loopback-only (`I9`):** `--analysis-url` accepts only `http:` on `127.0.0.1`, `localhost`, or
  `[::1]` with a valid port, no credentials, no query or fragment, and no non-root path. Any other
  address (remote hosts, `https:`, IPv4-mapped IPv6 `::ffff:127.0.0.1`, credentials) is refused at
  startup with exit code `2`. No external network call is ever made.
- **Opt-in:** when `--analysis-url` is omitted, `GET /api/analysis/status` returns
  `{"enabled": false, "url": null}`, `POST /api/analysis/batch` returns `503`, and existing demo
  behavior is unchanged.
- **Non-blocking & non-mutating:** when enabled, `editor/demo/app.js` sends debounced block batches
  to `POST /api/analysis/batch` (proxied to `${analysisUrl}/v1/batch`), discards stale responses on
  rapid edits, validates `I4` provenance fields (`confidence`, `method_ref`, `layer`), strips or
  rejects any forbidden aggregate quality/coherence score keys (`I8`), and draws decorations without
  mutating the document Markdown.

## Sample folder

The default folder is `examples/demo`. A real report folder is one argument or env var away:

```sh
npm run demo -- --dir /path/to/reports
DEMO_DIR=/path/to/reports npm run demo
npm run demo -- --dir /path/to/reports --port 8000
```

The folder may also contain:

- `<report>.moves.json` — `[{ "block": 0, "move": "finding" }]`, 0-based top-level block index;
  optional `"level"` (`section` on a heading block, `paragraph` default, or `sentence` with a 0-based `"sentence"`) is shown by the Granularity select (RE-09);
- `genre.json` — a genre file in the service/genre.py schema (DE-06); its moves and stored legend
  drive the legend panel (LG-07) and overlay colours (LG-02 legendCss). Falls back to the demo's.
- `legend.json` — provisional marking; `{ "provisional": true, "moves": { "finding": { "label": "...", "colour": "#..." } } }`.

Expert corrections (IN-05, "Correct label" in the inspector) are stored outside the sample folder in the gitignored `edit-log/demo-corrections/<sample>.corrections.json` (override with `DEMO_CORRECTIONS_DIR`); not available with `--report`.

If the folder has no `legend.json`, the demo's provisional legend is used. Without a sidecar the
report still opens and saves; it simply has no move labels.

## Read-only documents (AP-08)

A report opens read-only when it holds something the document model does not support (for example
`~~struck~~` text or inline HTML) or when opening and saving it would change it. The line under the
toolbar gives the reason, Save is off, and no edit, shortcut or paste changes it. An unsupported
report is shown as plain source text. The file is never written.

## Block ids (AP-07)

Save writes two files: first the Markdown, then `<report>.md.stw.json` beside it, with the id of each
block (not the `.moves.json` labels). The next open gives the blocks the same ids. Both writes are
atomic, each on its own.

- **No id file:** the report opens as usual; the first Save writes one.
- **Second write missing or failed:** the Markdown is saved and the older id file stays. The status
  line says that the ids were not saved. The next open matches blocks by content, then by place; the
  next Save writes both.
- **Damaged or newer-version id file:** the report opens with new ids and a warning. Save first keeps
  the file as `<report>.md.stw.json.bad-1` (`-2`, ...), then writes a new one. The genre, links and
  provenance in the damaged file are only in that copy.
- **Id file that cannot be read at all:** the report opens with a warning; Save writes the Markdown only.
- **Source view text that does not round-trip** (cannot be parsed, or would open read-only): Rich view
  and Save refuse it and say why; the text stays in source view. The server refuses such a `PUT` too (409).
  (AP-09)
- **Recent documents (AP-14):** the page remembers the last 5 documents it opened (browser `localStorage`, key `embed-write.recent`), opens the newest still served on start and lists them first.
- **Autosave:** the demo autosaves an edited document after a short pause (ED-05); `?autosave=0` turns it off.
- **Changed on disk while open (AP-13):** on focus and every 5 s while visible the page asks for the file's version; a change shows "Changed on disk" with Reload (or Reload / Overwrite if you have unsaved edits). `?watch=<ms>` sets the interval, `?watch=0` turns the periodic check off.
- **File changed on disk after the page opened it:** neither Save nor autosave overwrites it; the server
  answers 409, the file keeps the other change, and the page keeps your text and says to reload. (AP-11)
  The page then shows two buttons and sends no save until one is taken: **Reload from disk** reopens
  the file as the picker does (your text is discarded); **Overwrite with my text** writes your text over the change on disk. (AP-12)
- The file's `genre`, `links` and `provenance` are written back as they were, also an entry whose
  block is gone. Nothing in the demo reads or moves them yet.

## Offline modules

`server.js` builds a browser import map from the existing `editor/node_modules` and
`docmodel/node_modules`; `docmodel` is pinned to this checkout's source. No network download is
performed. CommonJS modules that the browser graph needs (for example `extend`, used by `unified`)
are served through a narrow wrapper for single-file modules that use no `require`.

## Static placement page (DE-11)

`node editor/demo/build-static.js --report R --placement P --out FILE` writes one self-contained HTML
file of the placement page: every browser module the page imports (as `data:` URLs in its import
map), the stylesheets, the report and the sidecar are inlined. The page makes no request to any
address; it has no Save button and no write path, and edits live only in the open page. A sidecar
whose `report_sha256` is not the report's is refused (exit 2) and nothing is written. The file is
meant for a page of the review server (`output/review-server/pages/<id>.html` plus its entry in
`pages.json`); it holds the report's text, so it stays under `output/` and is never committed.

On a placement page the line above the text is one sentence; the sidecar's limits text, word for
word, is folded behind "How good are these?" (closed by default).

`npm run smoke:browser -- --report R --placement P --static [ROOT]` runs the placement checks on
that page, registered in a temporary copy of the review-server root ROOT (empty when omitted) and
served by a throwaway `python3 -m service.review_server serve` on 127.0.0.1; it adds a check that the
page requests nothing but itself, that there is no Save control and that previous and next step
through every suggestion. Without `--static` the temporary report copies now live in the system temp
folder.

## Zones and epistemic scores on the static page (DE-12)

`python -m service.demo_characterisation build --out OUT` writes `OUT/report.characterisation.json`
beside OUT's report copy and placement sidecar (offsets, zone names, scores and counts; no text;
private under `output/`): per paragraph the ZP-01 agreed zone, or else the arm-D probe's guess trained
by `experiments.zone_probe`'s own code on every agreed label outside the report's document; per
sentence the four EP-52 held-out probe scores (`experiments.moves_zones.ep52_scores`). Then
`node editor/demo/build-static.js --report R --placement P --characterisation C --out FILE` inlines it
(refused, exit 2, when its `report_sha256` is not the report's). DE-15: a span may carry `occ`/`of` (the k-th of n
occurrences of its slice; absent = 1 of 1); the page matches a slice as it stands or as shown (escapes as
the escaped character, other inline marks removed, one crossed blank line as the blocks' line break),
takes the k-th only when the shown text holds n, and highlights a cross-block sentence in both blocks. The page shows a zone band in each
paragraph's left margin (agreed solid, probe lighter and striped), one subtle background per epistemic
dimension (each with its own checkbox, highlighted at or above the stored threshold, 0.5 where none is
stored), the suggestions in vermilion with an outline and a ◆, and two legends in a strip at the top
of the text column that stays in view; the page opens scrolled so the first suggestion's ◆ is about a
third down the window. Colours are Okabe-Ito.

`npm run smoke:browser -- --report R --placement P --characterisation C --static [ROOT] --shots DIR`
adds P11 per viewport (the first screen after the load and that scroll: a band, a highlight, both
legends and the first ◆ wholly in view and not under the header or the strip) and saves the screenshot
as `DIR/first-screen-<w>x<h>.png` (keep DIR private, under `output/`).

## Checking a served page (R313/A139)

`npm run smoke:served -- http://HOST:PORT/p/PAGE --shots DIR [--prefix NAME]` loads the page as the review
server serves it (never file://) at 1280 by 900 and 1366 by 768 and fails when it is blank: an uncaught
exception or console error, under 10,000 characters of rendered text, too few window points over painted
text, no band, highlight, both legends, first ◆ or (DE-13) one-line banner wholly in view (getBoundingClientRect), or a screenshot
of blank-image size. It saves `DIR/NAME-<w>x<h>.png` from what the window shows. Do not take first-screen
shots with `chrome --headless --screenshot URL`: that capture is shifted by the window's scroll, so a page that
opens scrolled to its first suggestion (DE-12, about 8,600 px down) comes out wholly white although it renders.
DE-16: add `?noscroll=1` to the page's address (e.g. `…/p/<page>?noscroll=1`) and the page skips that
load-time scroll and opens at its top, so a plain `chrome --headless --screenshot` capture paints the first
screen; without it the page scrolls as above.
DE-15: `--block N [--block-prefix NAME]` then scrolls the editor's N-th top-level block to the window's middle,
notes its band and highlight counts and saves `DIR/NAME-<w>x<h>.png` (a paragraph's own look, counts only).
DE-17: `--scheme light|dark` emulates `prefers-color-scheme` (DevTools `Emulation.setEmulatedMedia`)
before each load and puts the scheme in the file names (`DIR/NAME-<scheme>-<w>x<h>.png`).

## Light and dark palettes (DE-17)

The placement page's colours (page background and text, zone bands, the four highlights, the suggestion's
outline, fill, underline and ◆, the other-paragraph outline, banner, side panel, legends) come from one
module, `editor/src/palette.js`: `PALETTE.light` and `PALETTE.dark`, written into the page as CSS custom
properties (`<style id="palette-css">`). demo.css and characterisation.js name only the properties, and
`test/palette-contrast.test.js` computes every WCAG 2 ratio from the same module. The page follows
`prefers-color-scheme`; `?theme=dark` or `?theme=light` in its address forces one (it combines with
`?noscroll=1`, e.g. `…/p/<page>?noscroll=1&theme=dark`). The other demo pages keep the system colours.

DE-18: a sentence over the threshold on several dimensions shows every one of them, each in its own equal
horizontal band of the sentence's box, top to bottom in the legend's order: one hard-stop `linear-gradient`
(`bandsBackground` in `editor/src/characterisation.js`, colours only the palette's `--hl-*` properties) on the
element's style, with the class `ep-bands`, whose rule clears the single fill so each pixel carries one fill
and DE-17's contrast pairs hold unchanged. A one-dimension sentence is drawn as before. A legend checkbox adds
or removes exactly its own band; the legend says "A sentence can carry several: one band each."

DE-13: the one-line banner sticks just under the header (the page sets its `top` and
`--placement-banner-bottom`), the legend strip sticks under the banner and the side panel's sticky place
is below it, so the banner stays in view after the load-time scroll. The score legend prints
"(log-odds)" beside each cut when the sidecar's `score_scale` says the scores are log-odds.

DE-14: the banner and the legend strip are also re-placed when "How good are these?" opens or closes, so
the opened fold never covers the strip. The builder locates repeated sentences by order and formatting
differences by a normalised match, but keeps only spans the page can match once (`page_safe`).

## Out of the usual zone order (DE-19)

`python -m experiments.demo_order REPORT.zones.json REPORT.order.json` writes the order sidecar from stored
zones only (`zone_flag.rank_backward`, ZP-05's forward-order step; no provider call). The demo serves
`<report>.order.json` beside the report (or `<sample>.order.json` in the sample folder) at `/api/order/<name>`;
`build-static.js --order O` inlines it. For engineering and social-science a flagged paragraph gets a quiet
"out of the usual order" mark that opens a one-sentence explanation, and the side panel carries the strength
line (ZP-05's figures); any other kind, or no sidecar, shows no mark and "Order not shown for this kind of
report." `smoke:served --block N --open-order` clicks block N's mark before its capture.
`examples/demo/synthetic-sample-1.order.json` is built from the invented `synthetic-sample-1.zones.json`.

DE-22 (2026-12-09): the mark is off by default. ZP-14 (`docs/discovery/zone-flag-real-r313.md`) read the flag
as noise on real text, so a demo page draws no order mark, no strength line and no legend order sentence,
also when an order sidecar is present (the legend ends "No claim about order or structure."). The marks show
only behind the test switch: `build-static.js --order-test O` (`--order O` still inlines and checks the
sidecar but draws nothing), or `?order-test=1` on a served page. A switch page puts "Test only: on real text
this mark was not shown to point at paragraphs a reader would move (ZP-14)." above the strength line, which
keeps its figures and says ZP-14 found it noise on real paragraphs; no figure there claims usefulness.
