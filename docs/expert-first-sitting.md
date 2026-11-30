# Your first sitting: 100 sentences from candidate 3

Please try one small labeling session on candidate 3. You may name this kind of writing
if you wish, edit the draft moves (the jobs sentences do), then label 100 sentences
without seeing model suggestions. Allow **about 1–2 hours**, including reading and
editing the draft; this is an LLM-built planning estimate, not a measured duration.
You can pause and resume if it takes longer.

The 65 publications are a **stand-in** (D-020, item 5). This is a rehearsal with your
own judgments, not a G-01 or G-02 gate result. Candidate 3 is an automatic grouping,
not an expert-confirmed genre. A genre means a kind of writing, not a subject area
(D-018); you may rename, question or reject the proposed grouping.

## 1. Get ready and edit the draft

Use the repository root with the project's Python environment active. Before the
sitting, the operator supplies these paths; replace the quoted placeholders below
with the actual paths, keeping the quotes:

- `<GENRE_DIR>/<CANDIDATE_3_FROM_R284_A4>.json`: the editable candidate-3 genre
  draft **from R284/A4**, under the repository's genre directory. This is a placeholder,
  not a filename to create or a claim that A4 has finished.
- `<PRIVATE:CANDIDATE_3_CONVERTED>`: a prepared folder containing only candidate 3's
  converted Markdown reports, not the full corpus or the source PDFs.
- `<PRIVATE:SITTING>`: an existing, empty private output folder outside git, used only
  for this sitting. Keep its contents, corpus text and judgments out of commits and PRs.

If any input is missing, ask the operator to prepare it before starting. No model
server is needed. The operator should confirm the split settings below: seed 0,
held-out fraction 0.5; if an existing candidate-3 split uses different settings,
use those same values instead.

Open the A4 JSON draft in a text editor. Its seven moves plus `other` are LLM-built
suggestions. Edit their names, definitions and examples so you can apply them; remove
or combine moves if needed. You alone decide what to keep. You may replace the draft
genre name with your own name for the kind of writing. Resolve remaining scaffold
placeholders, then check the file:

```sh
python3 -m service.genre_scaffold check "<GENRE_DIR>/<CANDIDATE_3_FROM_R284_A4>.json"
```

Continue when this exits 0. Exit 1 lists unfilled placeholders; exit 2 means invalid
JSON or structure. Passing this check validates the file, not the genre or a gate.
Keep this edited file and the report folder unchanged through sampling and labeling;
changing the inventory later requires a new version and a fresh sample/session.

## 2. Build the small sample once

The sampler's existing `--n 100` option replaces the run sheet's usual 300-sentence
size. `--max-per-document 20` limits any one report's contribution. Run:

```sh
python3 -m experiments.annotation_sample --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "<GENRE_DIR>/<CANDIDATE_3_FROM_R284_A4>.json" --split-seed 0 --test-fraction 0.5 --n 100 --max-per-document 20 --repeat-fraction 0.1 --seed 0 --out "<PRIVATE:SITTING>/manifest.json"
```

Expect `100 sentences, 10 repeat`. The ten repeat items are selected from the 100,
not extra work today. If fewer than 100 are drawn, stop and tell the operator the
count; do not remove the cap or add other candidates yourself. The private
`manifest.json` records the selection. Do not rebuild or overwrite it after starting.

## 3. Label the 100 sentences blind

```sh
python3 -m experiments.annotate --manifest "<PRIVATE:SITTING>/manifest.json" --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "<GENRE_DIR>/<CANDIDATE_3_FROM_R284_A4>.json" --store "<PRIVATE:SITTING>/annotations.jsonl" --annotator EXPERT
```

Read each sentence and its surrounding context. Type the displayed move number,
then Enter; use `o` for `other`, `u` to undo, `s` to skip, or `q` to pause.
Every label saves immediately to `annotations.jsonl`. Run the same command to resume
or return to skipped sentences. You are finished when no unlabeled items remain.
Do not add `--prelabels` or read model labels: your first judgments must be your own.

## 4. Optional repeat, at least a week later

Only if you wish, label the ten selected sentences again without reviewing your
first answers. Keep the same files and annotator name:

```sh
python3 -m experiments.annotate --manifest "<PRIVATE:SITTING>/manifest.json" --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "<GENRE_DIR>/<CANDIDATE_3_FROM_R284_A4>.json" --store "<PRIVATE:SITTING>/annotations.jsonl" --annotator EXPERT --pass repeat
```

The tool hides first-pass labels and appends repeat labels to the same private store.
The week-long wait is your responsibility; the tool does not enforce it.

For now, you are not asked to label 300 sentences plus 100 repeats, name every
candidate, confirm thresholds, compare generated texts, or decide either gate.
Keep the genre file, manifest and labels for the operator; report completion and
any confusing moves privately. The full [run sheet](expert-run-sheet.md) describes
later work; this smaller sitting follows [D-020](decisions.md).
