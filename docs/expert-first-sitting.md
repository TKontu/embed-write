# Your first sitting: 100 sentences from candidate 3

## Expert: open this URL

Open **http://<LAN host>:8742/** in your browser. The operator supplies the complete
address and tells you when each page is ready.

Please try one small labelling session on candidate 3, without model suggestions.
Allow **about 1–2 hours** for editing the draft moves and labelling 100 sentences;
this is an LLM-built planning estimate, not a measured duration. You can pause.
The 65 publications are a **stand-in**: this is a rehearsal with your own judgments,
not a G-01 or G-02 gate result (D-020). Candidate 3 is an automatic grouping, not an
expert-confirmed genre. A genre means a kind of writing, not a subject area
(D-018); you may rename, question or reject the grouping.

### 1. Name the genre and edit the moves

Choose **Genre and moves**. Name this kind of writing in your own words. The seven
moves (the jobs sentences do) are an LLM-built draft; you decide what to keep.
Edit names, definitions, positive examples and near misses. Give each move at
least two positive examples, one per line; the page says so if a move has fewer. You can add, remove or
merge moves. Replace the highlighted placeholders and check the remaining count.
Tab moves between fields and buttons; Enter activates a focused button.

Edits autosave. Wait for **Saved** before leaving. If you see **Not saved**, keep
the page open and use **Retry saving**. Tell the operator when the draft is ready;
wait for them to prepare the labels page before continuing. If you reject the
grouping or cannot resolve a placeholder, discuss it with the operator first.

### 2. Label the sentences

Return to the supplied address and choose **Sentence labels — first** once the
operator says it is ready. Read each sentence and its surrounding context. Press
the displayed number to choose a move (1–9, or 0 for move 10), **o** for `other`,
**u** to undo, or **s** to skip. You can also click the buttons. Number keys act
immediately; Enter is not needed. No model suggestions are shown.

Answers autosave. To pause, wait for **Saved**, then close the page. Reopen the
same URL and choose the same page to resume. Use only one browser tab for the
sitting. At the end, choose **Return to unlabelled** to revisit skipped or undone
sentences. Finish when all 100 are labelled and the last answer says **Saved**.
Tell the operator privately about completion and any confusing moves.

### 3. Optional repeat, at least a week later

If you wish, ask the operator to prepare **Sentence labels — repeat**, then open
it from the same address. Label the ten selected sentences again, without looking
at your first answers; the repeat page does not show them. The keys, autosave and
resume steps are the same. The week-long wait is your responsibility; the page
does not enforce it. Tell the operator when the repeat is saved.

You are not being asked to label 300 sentences plus 100 repeats, name every
candidate, confirm thresholds, compare generated texts or decide either gate.

## Operator: prepare and collect the sitting

Run commands from the repository root with the project's Python environment
active (including pysbd). The expert uses only the browser steps above. This
smaller sitting follows [D-020 and D-021](decisions.md); the full
[run sheet](expert-run-sheet.md) describes later work.

Run this one command to prepare the sitting, then run it again after the expert
reports a saved genre edit, pauses labelling, or finishes a pass:

```sh
python3 -m service.review_sitting advance --root output/review-server --sitting "<PRIVATE:SITTING>" --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>"
```

Use the same private paths each time. Supply only candidate 3's converted Markdown
folder and a private sitting folder outside git. The command copies the draft,
draws the preliminary sample, builds the genre page, imports saved edits, prepares
the final sample and labels page once placeholders are resolved, and collects saved
labels. It prints counts and the next human action. It never controls the server;
check the existing server separately in step 3 below.

Defaults are `--genre-draft examples/candidate-3/genre.json --annotator EXPERT
--n 100 --max-per-document 20 --repeat-fraction 0.1 --seed 0 --split-seed 0
--test-fraction 0.5`; each can be overridden. Confirm the split settings match the
candidate-3 split. Keep paths, settings and annotator fixed through the sitting.
A short draw stops without relaxing the cap. A final manifest is never overwritten;
a later genre change requires a separately prepared session.

For a read-only check, replace `advance` with `status`. After the first pass is
complete and the expert chooses to repeat at least a week later, add `--repeat`
to the same advance command. Subsequent advances collect saved repeat labels.
An unchanged advance preserves files. One advance holds the sitting's
`.advance.lock`; do not delete that file or run manual imports concurrently.
The private `.advance.json` receipt tracks the imported genre snapshot. Preserve
both with the sitting. Status reports imported label counts; run advance to collect
new browser saves. Neither command enforces the week-long interval.

To advance without an operator step after each save, replace `advance` with
`watch` (same paths and settings) and run it in its own Herdr tab, never the
**review-server** tab. It checks the content hash of `answers.json` every
`--interval` seconds (default 5, minimum 1) and runs advance once per new content,
so the expert's genre save produces the final sample and first-pass page. A
refused advance is printed once and waits for the next save. Ctrl-C stops it;
`--once` performs one check and exits. Add `--repeat` only when the repeat is due.

The individual commands below are the reference for what advance does. Use either
the wrapper or these manual steps consistently for a sitting; a pre-existing final
manifest without the wrapper's genre receipt is conservatively refused if a saved
genre answer is present.

### 1. Prepare private inputs

Supply a converted Markdown folder containing **only candidate 3's reports**, not
the full corpus or source PDFs, and an empty private sitting folder outside git.
Replace quoted `<PRIVATE:...>` placeholders with the actual values, keeping the
quotes. Keep corpus text, judgments, manifests and generated pages out of commits
and PRs. No model server is needed.

Copy the repository's R284/A4 draft to the private sitting folder:

```sh
cp examples/candidate-3/genre.json "<PRIVATE:SITTING>/genre.json"
```

Confirm split seed 0 and held-out fraction 0.5 below match the candidate-3 split;
if that split already uses other settings, preserve those settings consistently.

### 2. Draw the preliminary sample and build the genre page

```sh
python3 -m experiments.annotation_sample --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "<PRIVATE:SITTING>/genre.json" --split-seed 0 --test-fraction 0.5 --n 100 --max-per-document 20 --repeat-fraction 0.1 --seed 0 --out "<PRIVATE:SITTING>/manifest-draft.json"
python3 -m service.review_pages build --root output/review-server --genre "<PRIVATE:SITTING>/genre.json"
```

Expect `100 sentences, 10 repeat`; the ten are a subset of the 100. If the draw is
short, resolve it before the sitting; do not silently relax the cap or add other
candidates. This preliminary manifest is tied to the draft genre. Build only the
genre page now, so the expert edits the inventory before labelling begins.

The root `output/review-server` is gitignored and private. Use the existing sitting
root; do not mix another expert or session into its saved answers. The server
uses last-write-wins answers, so keep one active browser session.

### 3. Check the existing server and supply the address

```sh
python3 -m service.review_server status --root output/review-server
```

The Herdr tab **review-server** already runs it. Never stop that server or close
its tab. If status reports it running, reuse it. Only if it is absent, arrange a
start in the dedicated tab, using the host's private LAN IPv4 address:

```sh
python3 -m service.review_server start --root output/review-server --host "<PRIVATE:LAN_IPV4>" --port 8742
```

8742 is the default port. Give the expert the reachable LAN or existing proxy
address as `http://<LAN host>:8742/`; a loopback address is not reachable from their
computer. Confirm the browser can open **Genre and moves**. No server restart is
needed when pages are rebuilt.

### 4. Import the saved genre, then build labels for its final version

After the expert reports **Saved** on the genre page, run imports **serially**:

```sh
python3 -m service.review_import genre --root output/review-server --genre "<PRIVATE:SITTING>/genre.json"
```

The importer validates and versions the genre and reports remaining placeholder
fields. Require zero remaining fields before proceeding; if any remain, have the
expert finish the browser draft and import again. Validation is not a genre
judgment or a gate result.

The labels builder requires the manifest's genre version/hash to match the
imported genre. Draw the final manifest with that genre, retaining the preliminary
manifest separately, then build the first-pass page:

```sh
python3 -m experiments.annotation_sample --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "<PRIVATE:SITTING>/genre.json" --split-seed 0 --test-fraction 0.5 --n 100 --max-per-document 20 --repeat-fraction 0.1 --seed 0 --out "<PRIVATE:SITTING>/manifest.json"
python3 -m service.review_pages build --root output/review-server --genre "<PRIVATE:SITTING>/genre.json" --manifest "<PRIVATE:SITTING>/manifest.json" --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --annotator EXPERT --pass first
```

Confirm `100 sentences, 10 repeat` again, then tell the expert the first-pass page
is ready. Freeze the genre, final manifest, corpus and annotator identity through
labelling and the optional repeat. Do not redraw or overwrite the manifest after
labelling starts. Later genre changes need a separately prepared session; do not
mix versions or reuse incompatible saved answers.

### 5. Collect labels and prepare an optional repeat

After the expert finishes and sees **Saved**, import the first-pass snapshot:

```sh
python3 -m service.review_import labels --root output/review-server --genre "<PRIVATE:SITTING>/genre.json" --manifest "<PRIVATE:SITTING>/manifest.json" --store "<PRIVATE:SITTING>/annotations.jsonl" --pass first
```

Imports must run serially for this store. They append changed labels and explicit
undo retractions; reimporting an unchanged snapshot adds no duplicate labels.
An import count is not a completeness check: confirm the browser reports all
100 labelled. Preserve the private sitting inputs, answers and history for resume.

If the expert opts in, at least a week later build the repeat page with the same
final inputs and annotator:

```sh
python3 -m service.review_pages build --root output/review-server --genre "<PRIVATE:SITTING>/genre.json" --manifest "<PRIVATE:SITTING>/manifest.json" --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --annotator EXPERT --pass repeat
```

After the ten repeat labels are saved, import them separately into the same store:

```sh
python3 -m service.review_import labels --root output/review-server --genre "<PRIVATE:SITTING>/genre.json" --manifest "<PRIVATE:SITTING>/manifest.json" --store "<PRIVATE:SITTING>/annotations.jsonl" --pass repeat
```

The repeat page reads no first-pass answers. Neither build nor import enforces the
week-long interval. Completion is rehearsal evidence, not a G-01 or G-02 verdict.
