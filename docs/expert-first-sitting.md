# Your first sitting: 100 sentences from candidate 3

## Expert: what you do in the browser

The operator gives you the address of the review pages and tells you when each page is
ready. Everything you do happens in the browser. Allow about 1–2 hours in all; this is an
LLM-built planning estimate, not a measured duration. You can pause at any point.

This is a rehearsal with your own judgments, not a gate result. The
publications are a stand-in corpus, and the proposed genre is LLM-built: a draft for you to
accept, change or reject. A genre means a kind of writing, not a subject area.

### 1. Read the proposal, then accept it or edit it

Open **Genre and moves**. The page proposes one kind of writing found in the stand-in
corpus: its name, a short description, and the moves (the jobs its sentences do). Each move
has a card with a definition, a test question for when to use it, how it differs from the
moves it is most often confused with, example sentences from the reports, a near miss, and
how often and where in a report the move occurred. The figures were counted by a language
model, not by a person; the page says how far they can be trusted.

Use the **How to decide** list above the cards in order: the first yes gives the class; the same list is in the sentence page’s help.

Then do one of these:

- **Accept as is** if the proposal will do for labelling. The page shows **Accepted** and
  saves your acceptance.
- **Edit** on a card to change that move: its name, definition, test question, examples or
  near miss. **Edit proposal** opens every field at once, including the genre name and
  description, so you can also remove or merge moves, or add one while there are fewer
  than ten.

Edits save automatically; wait for **Saved** before you leave. If you see **Not saved**,
keep the page open and use **Retry saving** at the top of the page. Editing after you accepted clears the
acceptance, so accept again when you are done. If you reject the grouping, tell the
operator instead of labelling.

When you have accepted or finished editing, tell the operator. They prepare the labels
page from your saved version; it appears on the same address when they say it is ready.
From then on leave the proposal as it is: the sentences are drawn for that version, and a
later edit stops your labels from being collected until the operator starts a new sitting.

### 2. Label the sentences

Choose **Sentence labels — first**. Read each sentence and its surrounding context. Press
the number shown next to a move (1–9, and 0 for a tenth move if there is one), **o** for `other`, **u** to undo,
or **s** to skip. You can also click the buttons. Number keys act at once; Enter is not
needed. No model suggestions are shown.

The 100 sentences come from only the reports set aside for testing, so they come from few
reports and some moves will be rare or missing in them. That is expected.

Answers save automatically. To pause, wait for **Saved**, then close the page; reopen the
same address and choose the same page to resume. Use only one browser tab. At the end,
choose **Return to unlabelled** to revisit skipped or undone sentences. Finish when all
100 are labelled and the last answer says **Saved**, then tell the operator, privately,
that you are done and which moves were confusing.

### 3. Optional repeat, at least a week later

If you wish, ask the operator for **Sentence labels — repeat** and label the ten sentences
it shows again, without looking at your first answers (the page does not show them). Keys,
saving and resume work as before. The page does not enforce the week; that is up to you.

You are not being asked to label 300 sentences, name every candidate, confirm thresholds,
compare generated texts or decide either gate.

## Operator: prepare and collect the sitting

Run everything from the repository root with the project's Python environment active
(`source .venv/bin/activate`, or use `.venv/bin/python` in place of `python3`). The
expert uses only the browser. This sitting follows [D-020, D-021 and D-023](decisions.md).
All paths below are gitignored; keep corpus text, answers and pages out of git and PRs.

### The inputs

| Flag | File | What it is | Where it comes from |
| --- | --- | --- | --- |
| `--genre-draft` | `output/proposal-c3/draft-4/genre.json` | the LLM-built proposal the page shows (a `provenance.json` beside it is copied too, so the page shows report titles) | the proposal drafter (R302) |
| `--documents` | `output/proposal-c3/draft-4/documents.txt` | the reports counted as members of the genre, one corpus-relative id per line | written with the proposal, from the reports its figures count |
| `--frame` | `output/proposal-c3/draft-4/frame-ids.jsonl` | the report body sentences the proposal's figures were counted on, one `{"sentence_id": ...}` per line (captions, lists, references and damaged lines removed) | written with the proposal from its private frame script |
| `--corpus` | `output/r287-trial/candidate-3-converted` | candidate 3's converted reports only | the R287 conversion |

### Hold the page until the audit passes

The expert must not see a proposal before its independent D-023 audit passes. Before the
first advance, put the page on hold:

```sh
python3 -m service.review_pages hold --root output/review-server
```

A held page reads "In preparation". Without a hold, the first advance builds the live page
at once. `advance` and `watch` rebuild the genre page only when
the sitting's `genre.json` has changed since the page was last built; a fresh sitting does
not replace a held page. When the audit passes, release the page by building it once:

```sh
python3 -m service.review_pages build --root output/review-server --genre output/sitting-c3/genre.json
```

Run `hold` again if a later audit fails. Once the expert has saved, their own saves never
trigger a rebuild, and saved answers are kept when the page is rebuilt.

### Prepare and advance

This one command prepares the sitting; run it again after the expert reports an accepted or
edited proposal, a pause in labelling, or a finished pass:

```sh
python3 -m service.review_sitting advance --root output/review-server --sitting output/sitting-c3 --corpus output/r287-trial/candidate-3-converted --genre-draft output/proposal-c3/draft-4/genre.json --documents output/proposal-c3/draft-4/documents.txt --frame output/proposal-c3/draft-4/frame-ids.jsonl
```

Keep every path and setting the same for the whole sitting. The sitting folder must be new
for a new proposal: the draft is copied only when `output/sitting-c3/genre.json` does not
exist yet. The review root must hold no saved **Genre and moves** answer from an earlier
proposal either: advance imports any it finds as the expert's own. Check both first: move an old
`output/sitting-c3` aside under a new name, and confirm `output/review-server/answers.json`
is absent or has no `genre-moves` entry. The command prints counts and the next human action. In order it: copies the
proposal and its provenance, draws a preliminary sample, builds the genre page (or leaves a
held page held), imports the expert's saved acceptance or edits (edits make a new genre version),
draws the final sample for that version and builds **Sentence labels — first**, then
collects saved labels. It never starts or stops the server.

Where the sentences come from: the corpus is split in half by document (seed 0, half held
out); the draw takes only reports that are both in the test half and in `--documents`, and
only sentences in `--frame`. Few member reports fall in the test half (for this proposal 2
of the 7 counted), so the sample comes from those few and some moves will be rare in it.
The per-document cap (default 20) is raised as needed to reach 100 (`cap raised: 20 -> 50`).
If there are fewer eligible sentences than requested, the draw takes all there are and says
`draw short`; that sample is accepted. The final sample is frozen once drawn and never
overwritten; a later change to the genre needs a new sitting folder. If the expert edits
the proposal after the labels page exists, every later advance exits 2 and collects
nothing (no answer is lost); start a new sitting. Restoring the old text is not
guaranteed to resume collection.

Defaults, each overridable: `--annotator EXPERT --n 100 --max-per-document 20
--repeat-fraction 0.1 --seed 0 --split-seed 0 --test-fraction 0.5`.

### Server and address

```sh
python3 -m service.review_server status --root output/review-server
```

The Herdr tab **review-server** runs the server; never stop it or close that tab. Give the
expert the LAN or proxy address of port 8742 (a loopback address does not reach their
computer). Rebuilt pages need no server restart.

### Status, watch and repeat

- Read-only check: replace `advance` with `status`.
- Hands-free: replace `advance` with `watch` (same flags) in its own Herdr tab, never the
  **review-server** tab. It runs advance once per new save (checks every `--interval`
  seconds, default 5). Ctrl-C stops it; `--once` checks once and exits.
- Repeat: when the expert asks for it, at least a week after the first pass, add `--repeat`
  to the same advance command; later advances collect the repeat labels. Nothing enforces
  the week.
- One advance at a time: do not delete `.advance.lock` or `.advance.json` in the sitting
  folder, and do not run manual imports while advance or watch is running.

Completion is rehearsal evidence, not a G-01 or G-02 verdict.


### When a proposal is withdrawn

Stop the sitting watcher and ask the expert to close the review tabs before retiring a
proposal; do not allow submissions during this operation. The sitting lock excludes an
active advance (including one run by the watcher), but does not synchronize browser saves.
Preview, then repeat with `--go`:

```sh
python3 -m service.review_sitting supersede --root ROOT --sitting SITTING --as retired-proposal
python3 -m service.review_sitting supersede --root ROOT --sitting SITTING --as retired-proposal --go
```

`--as` is a new sibling folder name, not a path. An existing name (while the sitting still
exists) or a busy sitting lock is refused. The command first copies the complete previous
`answers.json` byte for byte to `history/answers-superseded-*.json`, then atomically removes
only the genre and labels answers, unregisters the labels pages (their files remain), holds the
genre page, and only then renames the sitting folder aside, keeping every sitting file. Output
contains counts only. After an I/O failure, rerun the same command with the same `--as` name: it
completes the remaining steps and makes no second copy of the original answers. Nothing is deleted.

After the replacement proposal passes its D-023 audit, run the usual `advance` command with
that proposal as `--genre-draft`, the original `--sitting` path, and the intended corpus/sample
options. This creates a fresh sitting and rebuilds the held genre page. Restart the watcher
with those same options. Old answers and labels remain solely in the archive and history.

### When a page outside a sitting is withdrawn

For a page that is not part of a sitting (such as a calibration page), withdraw it first by
removing its entry from `pages.json`; its stored answer stays in `answers.json` until you retire
it. Ask the expert to close the page, then preview. The preview only reads and is safe while the
server runs:

```sh
python3 -m service.review_server retire --root ROOT --page PAGE
```

Note the server's original options (host, port, every `--allow-host`, `--allow-any-lan`). `--go`
refuses while a server runs on the root, so stop it, retire, and start it again with those same
options, in the same Herdr tab. This short planned stop is the exception to "never stop it" above:

```sh
python3 -m service.review_server stop --root ROOT
python3 -m service.review_server retire --root ROOT --page PAGE --go
python3 -m service.review_server start --root ROOT --host HOST --port PORT --allow-host NAME
```

The command refuses, changing nothing, if the page is still listed, or if `pages.json` or
`answers.json` is damaged. Otherwise it copies the whole `answers.json` byte for byte to
`history/answers-superseded-*.json` and then removes only that page's answer. After an I/O
failure, rerun the same command: it reuses the copy. `answers=0` means nothing was stored. Output
contains counts and page ids only. Nothing in `history/` is ever deleted: it keeps that copy and
one file per save, `history/<time>-<page>-<n>.json`.

To put an answer back, choose one of those per-save files (times are UTC; the latest is the last
save) and give its plain file name. Preview, then repeat with `--go` while the server is stopped:

```sh
python3 -m service.review_server restore --root ROOT --page PAGE --snapshot NAME
python3 -m service.review_server restore --root ROOT --page PAGE --snapshot NAME --go
```

This replaces the page's whole stored answer, after the same byte copy of `answers.json`. The page
need not be listed; list it again to show it. An `answers-superseded-*` copy is not a snapshot and
is refused. A snapshot file over 8 MiB, or one whose answer exceeds the server's 1 MiB limit, is
refused too.

### Proposal commentary after edits

Proposal commentary survives genre import after edits. References to removed or changed
class ids are dropped from the decision list, destinations, and reliability rows; display-name
edits keep their references. Historical totals stay unchanged, so destinations after a removal
can sum to less than the earlier total. Recount and audit a revised proposal before presenting
its evidence as current.

## Operator: fixed-list epistemic calibration (D-025)

This is separate from the 100-sentence sitting above. After epistemic draft 3 passes
its D-023 audit, prepare the already-drawn 20–30 sentences with the audited genre file.
Use private, gitignored paths or paths outside Git. Do not run the sitting watcher for
this page. The existing review server serves the registered page without a restart.

```sh
python3 -m service.review_calibration build --root REVIEW_ROOT --page CALIBRATION_PAGE --genre AUDITED_GENRE --items FIXED_LIST_JSONL --seed 0
```

Optionally add `--intro "TEXT"` to explain the scope of the definitions; it appears as one
plain-text paragraph under the title (at most 600 characters; newline is the only allowed control character). An empty or
whitespace-only `--intro` counts as none. A heading that is not made of words (no token of three or more
letters, or fewer than half its tokens with two or more letters) is stored empty and shown as
"(No heading)"; `build` prints `headings hidden: N` (a count only) after the items line.

The list supplies its own heading, previous and next sentence in `context`; no corpus
folder, new draw, genre-editing step or repeat pass is involved. Keep the list and genre
unchanged. The seed and shuffled item order are embedded in the page. Model assignments
are excluded. Builds refuse empty lists, duplicates, missing ids/text, more than 1000
items or 4 MiB, and page names with saved answers. Build serially, before anyone opens
the page; use a new page name for a new calibration.

After the loop manager checks the audited page, give the person labelling the URL
`REVIEW_URL/p/CALIBRATION_PAGE`. They open it, read the context and definitions, label
with the displayed number keys or buttons, use **s** to skip or **u** to undo, and wait
for **Saved** before closing it. The same URL resumes their work. At the end they can
return to unlabelled items, then tell the operator they are done. No file or command
step is needed from the person labelling.

After that final save, the operator runs:

```sh
python3 -m service.review_calibration compare --answers REVIEW_ROOT/answers.json --page CALIBRATION_PAGE --items FIXED_LIST_JSONL --models MODEL_LABELS_JSONL_1 MODEL_LABELS_JSONL_2 MODEL_LABELS_JSONL_3 --out PRIVATE_REPORT_DIR
```

Supply one or more files in `experiments.prelabel --out` JSONL format. The private
`comparison.json` and `comparison.txt` number models in command-line order, report raw
agreement out of all operator-labelled items, class counts and disagreeing ids. Keep
both files private. Stdout contains counts only. Missing model outputs are reported
separately, never as disagreement. With at least three models, majority requires all
models to have a label and strictly more than half to agree; otherwise the result is
missing or no-majority. Repeated records in a model file use its last label, matching
the prelabel reader. Model files stream, retaining only listed ids (at most 1000 per
model); each JSONL line is bounded at 4 MiB.

A refused `build` or `compare` prints one line, `calibration refused: <reason>`, exit status 2,
and writes nothing new. The reason names the cause and never quotes sentence text, headings,
labels or JSON from the private files; paths, line numbers and counts are allowed:

- no saved answer for the page (names the page), or the saved answer is not in the expected shape;
- the saved answer has N sentence ids that are not in the list, or N invalid operator labels;
- a model file has an invalid label (names the file and line, not the label), is not valid JSON, or
  no model file was given;
- an input file is missing or unreadable (path and the OS reason), or is over the 4 MiB bound;
- the list is empty, has a duplicate or incomplete row (line number), or has more than 1000 items;
- a report would overwrite an input file, or the output directory is inside an unignored git tree;
- `build` only: invalid genre file (path and field), page already has saved answers, introduction
  too long or with control characters.

`comparison.txt` is replaced first and `comparison.json` last, so a present, new `comparison.json`
means both reports are new. If the second replace fails, the previous pair is restored. Only a
process kill or power loss between the two replaces can leave a new text beside the old json.

The existing skip action leaves no label record, so skipped, unlabelled and undone
items are combined as skipped/unlabelled, never `other`. Missing and no-majority counts
refer to operator-labelled items; their private id lists cover all listed items. The
sample is small: these are calibration counts, not a gate verdict or a headline kappa.

## Operator: measured epistemic dimensions (D-026)

Build R312/A1's private `results.json` into a scratch review root outside Git (or
in a gitignored directory). Use a new page name for each results revision. Keep
it off the live list until the D-023 page check passes; the planner owns the real
results browser check. This command registers the page but does not manage the server:

```sh
python3 -m service.review_dimensions build --root ROOT --page NAME --results PATH
```

On the existing review server, open `/p/NAME`. Read the measurements and sanity-check
the examples: 1 fits, 2 does not fit, 3 unsure; arrows or j/k move between examples.
For disagreements, judge the named high pole. Each group has numbered example buttons.
Comments and ticks autosave; wait for “Saved” before closing. Reload resumes the same
results. To report counts only (dimensions numbered in input order, no example or comment text):

```sh
python3 -m service.review_dimensions summary --answers ROOT/answers.json --page NAME --results PATH
```
