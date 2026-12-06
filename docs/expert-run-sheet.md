# Expert run sheet: G-01 and G-02

One page, in order, for every step the expert (and the operator before them) owes for the two
fatal gates. Each step says what it decides or produces, the exact command, what it reads and
writes, and how to tell it worked. Commands are the lines the tools print themselves (intake
`next_steps`, `g02_session` "serve:", the drafts' "draft written:") with paths replaced by
placeholders.

**Placeholders.** `<PRIVATE:...>` is a path on the expert's machine that holds corpus text,
labels or judgments. Keep it out of git, PRs and chat. `<...>` without `PRIVATE` is a plain value
(a URL, a model name, a seed). Run every command from the repository root with the project's
`.venv` active. `tests/test_expert_run_sheet.py` checks that every command below still names a
real module and only flags it accepts.

## Part 0. Blockers: nothing below runs until these are settled

| # | Blocker | Owner | Done when |
| - | ------- | ----- | --------- |
| B0 | Genres named and confirmed (CO-15): which kinds of writing the corpus holds | expert | `genre_candidates check-split` exits 0 (step 0.0) |
| B1 | Corpus ruling and size (`input-causeries`, `corpus-size`): which reports may be used and whether there are enough | operator | a folder of allowed reports exists at `<PRIVATE:REPORTS_DIR>` |
| B2 | A local LLM on a loopback OpenAI-compatible endpoint (`local-llm`) | operator | `<MODEL_URL>` (e.g. `http://127.0.0.1:PORT/v1`) answers; its name is `<MODEL_NAME>` |
| B3 | MV-01 seed list of moves in the genre file | expert | `genre_scaffold check` exits 0 (step 0.1) |
| B4 | Gate thresholds preregistered (D-034: review-gated contract, no hand signature) | planner, independent review | the record `experiments/preregistration/<gate>.json` is merged via a reviewed record-only PR before the run (step 0.2) |
| B5 | Optional: real embedder for move discovery and section inference | operator | `EMBED_WRITE_MODEL_DIR` names a local ONNX model directory (else a development stub is used and intake says so) |

### 0.0 Name the genres (CO-15, expert)

- Decides: which kinds of writing (genres, D-018) the corpus holds and which documents belong to
  each. The candidates are LLM-built automatic groupings, not genres, and k is not chosen: any or
  all of them may be renamed, merged, split or rejected.
- Command (operator, once; `--k` may be repeated, exactly one prefills placeholders
  `candidate-<n>` from that grouping):
  `python -m experiments.genre_candidates sheet <PRIVATE:CANDIDATES_DIR>/candidates.json <PRIVATE:CONVERTED_DIR> <PRIVATE:SHEET_DIR> --k <K>`
  It writes `<PRIVATE:SHEET_DIR>/candidates.md` (read it: each candidate with its size, section
  types, discovery profile and documents with their first heading) and
  `<PRIVATE:SHEET_DIR>/genre-split.json` (edit it). Both are private, never commit.
- The expert edits `genre-split.json`: every document's value becomes the genre name you chose,
  or `null` to leave it out of every genre; no `""` and no `candidate-<n>` may remain; write
  your name in `confirmed_by`. Rejecting every candidate (`null` for every document) is a valid
  split, but it names no genre, so nothing below can run on it.
- Check: `python -m experiments.genre_candidates check-split <PRIVATE:SHEET_DIR>/genre-split.json <PRIVATE:CONVERTED_DIR>`
- Worked: exit 0 and one line of counts (genres, sizes, how many reach 20 and 10 documents,
  documents left out, `confirmed: true`). Exit 2 prints one line per kind of problem with its
  count; add `--show-ids` to list the affected documents on stderr.
- Then one folder per genre (operator, once the check exits 0):
  `python -m experiments.genre_candidates genre-folders <PRIVATE:SHEET_DIR>/genre-split.json <PRIVATE:CONVERTED_DIR> <PRIVATE:GENRE_FOLDERS>`
  It leaves `<PRIVATE:GENRE_FOLDERS>/genre-1/`, `genre-2/`, ... (largest genre first), each a
  copy of that genre's documents, and the private `<PRIVATE:GENRE_FOLDERS>/index.json`, which
  says which folder is which genre. Folder names never carry the genre name; documents left out
  are in no folder. Worked: exit 0 and one line of counts (genres, sizes, how many reach 20 and
  10 documents, left out, files and bytes copied). Exit 2 with one line: the split did not pass
  `check-split`, names no genre, or the folder exists (`--force` replaces only an earlier run).
- From here, step 0.1 and the Part 1 intake run once per genre, with that genre's folder
  `<PRIVATE:GENRE_FOLDERS>/genre-<n>` as the reports folder `<PRIVATE:REPORTS_DIR>`.

### 0.1 Write the genre file (MV-01, expert)

- Produces: the move inventory both gates label and generate against.
- For candidate 3, start from the draft `examples/candidate-3/genre.json` (7 moves + `other`).
- Command (once, then edit the file by hand):
  `python -m service.genre_scaffold new <PRIVATE:GENRE.json> --name <GENRE_NAME> --moves <N>`
- Check: `python -m service.genre_scaffold check <PRIVATE:GENRE.json>`
- Worked: exit 0. Exit 1 lists placeholders still unfilled; exit 2 means the file is invalid.
- Optional aid for `section_types` (HI-04): list the headings the converted corpus uses, with how
  many documents and areas each appears in, and which ones the genre file already maps:
  `python -m experiments.heading_inventory <PRIVATE:CONVERTED_DIR> <PRIVATE:OUT_DIR> --genre <PRIVATE:GENRE.json>`
  It prints counts only; the list is in `<PRIVATE:OUT_DIR>/headings.json` (private, never commit).
  To draft candidates from it: `python -m service.genre_scaffold section-types
  <PRIVATE:OUT_DIR>/headings.json <PRIVATE:DRAFT.json> --genre <PRIVATE:GENRE.json> [--min-docs N] [--variants]`
  writes one placeholder section type per heading seen in at least N (default 2) documents, with
  `_evidence` counts. With `--variants` each candidate also gets `_variants`, a suggestion list of
  rarer headings that contain its heading as whole words; copy the ones you accept into its
  `headings` (the tool never adds them). Merge, rename and delete candidates, paste into
  `section_types`, then run `check`.

### 0.2 Confirm the thresholds (G-01.1, G-02.1)

- **Superseded by D-034 (2026-12-06, operator):** a preregistration is fixed by an independent
  (Fable) review and merge of a record-only PR before the run; `confirmed_by` names that PR's review
  and the decisions, `confirmed_at` the merge time; merge_guard merges it, and the record may not change
  after merge (a change needs a new decision and runs only on fresh data). No expert name or hand step is needed. The
  epistemic G-01 record `g01_epistemic.json` is promoted in PR #915. The `confirm` command below remains only
  for records whose fields it can write.

- Decides: the pass line each gate is judged against. Proposed: G-01 expert vs LLM κ ≥ 0.6,
  expert self-agreement κ ≥ 0.7, `other` ≤ 15 %; G-02 see `docs/todo-01-experiments.md` G-02.
- Command (once per gate, expert only; refuses to overwrite an existing record):
  `python -m experiments.preregistration confirm g01 --threshold "<THRESHOLD>" --metric "<METRIC>" --confirmed-by "<PRIVATE:EXPERT_NAME>"`
  then the same with `g02`. For `g02` the `--threshold` must be a bare rate in [0, 1] such as
  `0.70` (not `70 %` or prose): `g02_draft` (2.6) reads it as the A_vs_C pass line and exits 2 on
  anything else, after judging is done, and the record cannot then be changed. It writes `experiments/preregistration/g01.json` / `g02.json` with the
  fields in `experiments/preregistration/README.md`; `confirmed_at` is the current UTC time.
- Worked: the draft steps (1.5, 2.6) run instead of exiting 2 with "preregistration not confirmed";
  2.6 still exits 2 if the g02 threshold is not a bare rate in [0, 1].

### 0.3 Choose the legend colours (MV-04, expert)

- Decides: one colour per move plus the neutral `other` (G-09.1 checks them; threshold PROPOSED).
- Command (prepares LLM-built proposals; writes nothing to the genre file):
  `python -m experiments.legend_cvd suggest <PRIVATE:GENRE.json> --min-delta-e 10.0 --count 3 --seed 0`
- The expert picks or adapts one, types it into `legend.colors` / `legend.other` by hand, then checks:
  `python -m experiments.legend_cvd check <PRIVATE:GENRE.json> --min-delta-e 10.0`
- Worked: `check` exits 0 (all four views pass). Exit 1 names the failing simulation and pair.

## Part 1. G-01: can moves be labelled reliably?

### 1.1 Intake (operator or expert)

- Produces: converted reports, a sentence sample to annotate, LLM pre-labels (with a model), and the next
  command lines.
- Command:
  `python -m experiments.intake run <PRIVATE:REPORTS_DIR> <PRIVATE:OUT> --genre <PRIVATE:GENRE.json> --model-url <MODEL_URL> --model-name <MODEL_NAME>`
- Reads: the reports folder (one genre's folder from step 0.0), the genre file, the local LLM. Writes under `<PRIVATE:OUT>`:
  `converted/`, `manifest.json`, `prelabels.jsonl`, `sections.json`, `boilerplate.json`,
  `intake_report.json`.
- Worked: `intake_report.json` shows `annotation_sample` and `prelabel` as `ok` and lists
  `next_steps`. Copy commands from there; they hold the real paths. If `prelabel` is `skipped`,
  `--model-url` was missing: `next_steps` then also prints the pre-label command of step 1.5
  (with `<MODEL_URL>` and `<MODEL_NAME>` left to fill in) and the draft line, marked as needing
  `prelabels.jsonl` first. Do not rerun intake for this.

### 1.2 Review the boilerplate flags (CO-07, expert, only if intake printed this line)

- Decides: whether flagged templates/disclaimers are boilerplate.
- Command: `python -m experiments.boilerplate review <PRIVATE:OUT>/boilerplate.json`
- Worked: the flags print to the terminal. Nothing is written.

### 1.3 Check inferred section boundaries (CO-14, expert, only if intake printed it)

- Decides: whether provisional sections in reports with no headings are right.
- Command (printed per report): `cd editor && npm run demo -- --report <PRIVATE:REPORT> --sections <PRIVATE:OUT>/sections.json`
- Worked: the editor opens the report with inferred sections marked provisional.

### 1.4 Annotate, first pass then repeat (G-01.2 and G-01.3, expert)

- Produces: the expert's own move labels, blind (no LLM pre-labels shown).
- First pass (about 300 sentences):
  `python -m experiments.annotate --manifest <PRIVATE:OUT>/manifest.json --corpus <PRIVATE:OUT>/converted --genre <PRIVATE:GENRE.json> --store <PRIVATE:OUT>/annotations.jsonl --annotator EXPERT`
- Repeat pass, **at least a week later** (10 % sample, nothing shown from the first pass):
  `python -m experiments.annotate --manifest <PRIVATE:OUT>/manifest.json --corpus <PRIVATE:OUT>/converted --genre <PRIVATE:GENRE.json> --store <PRIVATE:OUT>/annotations.jsonl --annotator EXPERT --pass repeat`
- Reads: manifest, converted reports, genre. Writes: appends to `annotations.jsonl`.
- Worked: the tool reports every item labelled. Do not add `--prelabels`: labels made with
  pre-labels shown are non-blind and G-01 drops them.

### 1.5 G-01 DRAFT result (agent half of G-01.6; run by expert or operator)

- Produces: κ expert vs LLM and expert vs self with intervals, confusion matrix, `other` share.
- Only if intake's `prelabel` was `skipped`, first write the LLM pre-labels (operator; before or
  after the annotation passes, never shown to the expert, so both passes stay blind):
  `python -m experiments.prelabel --manifest <PRIVATE:OUT>/manifest.json --documents <PRIVATE:OUT>/converted --genre <PRIVATE:GENRE.json> --model-url <MODEL_URL> --model-name <MODEL_NAME> --out <PRIVATE:OUT>/prelabels.jsonl`
  Worked: the last line is a JSON summary with `n_records` and `invalid_replies`. Use the same
  `<MODEL_NAME>` as `--model-id` below.
- Command (intake prints it):
  `python -m experiments.g01_draft --store <PRIVATE:OUT>/annotations.jsonl --genre <PRIVATE:GENRE.json> --manifest <PRIVATE:OUT>/manifest.json --prelabel <PRIVATE:OUT>/prelabels.jsonl --annotator EXPERT --model-id <MODEL_ID> --seed 0 --out <PRIVATE:OUT>/g01-draft`
- Reads: labels, pre-labels, `experiments/preregistration/g01.json`. Writes
  `g01-draft.json` and `g01-draft.md` (refuses anything under `experiments/results/`).
- Worked: prints `draft written: ... (verdict owed to the expert)`. Exit 2 names what is missing
  (unconfirmed preregistration, or no expert/LLM pairs).

### 1.6 G-01 verdict (G-01.6, expert)

- Decides: pass or fail against the confirmed threshold. The draft's `verdict_hint` is a hint,
  not a verdict; the draft says "Verdict: owed to the expert".
- Command: none. The expert reads `g01-draft.md` and records the verdict; only then does
  `experiments/results/G-01.md` get written. If it fails: merge the most-confused moves and rerun
  once (steps 0.1, 1.4, 1.5).

## Part 2. G-02: does retrieval help generation?

Uses the same corpus split as intake: keep `--split-seed` and `--test-fraction` equal to the
intake run (intake defaults: 0 and 0.5).

### 2.1 Neutral notes for ~30 held-out sections (G-02.2, agent; expert checks a sample)

- Produces: facts-only notes per section, a leak review, and the private originals file.
- Pre-check (no model, writes nothing):

  ```
  python -m experiments.g02_notes --corpus <PRIVATE:OUT>/converted --genre <PRIVATE:GENRE.json> --split-seed 0 --test-fraction 0.5 --count-only
  ```

  It prints one line of counts and exits 0 when `selectable` reaches `requested` (`--n`, default 30).
  Exit 1 is a shortfall: too few held-out sections are typed and long enough, so the genre file
  needs section types that map more headings (step 0.1) or the genre needs more documents.
- Command:
  `python -m experiments.g02_notes --corpus <PRIVATE:OUT>/converted --genre <PRIVATE:GENRE.json> --split-seed 0 --test-fraction 0.5 --model-url <MODEL_URL> --model-name <MODEL_NAME> --out <PRIVATE:G02>/notes.jsonl --sections-out <PRIVATE:G02>/originals.jsonl`
- Needs: a genre file whose `section_types` map the genre's headings (step 0.1); sections with
  unmapped headings are skipped, and an empty selection exits 1 and writes nothing.
- Writes: `notes.jsonl`, `notes.jsonl.review.json`, `originals.jsonl` (corpus text, 0600).
- Worked: prints a `pool:` line (step 2.2), a `next:` line (step 2.3), then
  `{"selected": 30, "written": ..., "records": 30, "flagged": ..., "requested": 30}` and exits 0.
  Fewer than `--n` selected adds a `warning: selected <k> of <n> requested ...` stderr line. An incomplete run
  exits 1 and prints neither line.
- Expert: read the sample in `notes.jsonl.review.json` and decide whether notes leak phrasing.

### 2.2 Exemplar pool (agent)

- Produces: `<PRIVATE:G02>/g02_pool.jsonl`, sections of training-split reports only as
  `{section_id, report_id, section_type, text}` (corpus text, 0600, never overwritten).
- Command (the `pool:` line g02_notes prints; same split values as 2.1):
  `python -m experiments.g02_pool --corpus <PRIVATE:OUT>/converted --genre <PRIVATE:GENRE.json> --split-seed 0 --test-fraction 0.5 --min-words 40 --out <PRIVATE:G02>/g02_pool.jsonl`
  Optional `--max-per-type N` caps sections per type.
- Worked: prints `{"written": ..., "reports": ..., "section_types": {...}}` and exits 0. Exit 2
  means the output exists, a held-out report would have entered the pool, or the pool would be
  empty; nothing is written.

### 2.3 Generate three arms (G-02.3, agent)

- Command (the `next:` line g02_notes prints):
  `python -m experiments.g02_generate --notes <PRIVATE:G02>/notes.jsonl --pool <PRIVATE:G02>/g02_pool.jsonl --out <PRIVATE:G02>/g02_generations.jsonl --originals <PRIVATE:G02>/originals.jsonl --expected-sections 30 --model-url <MODEL_URL> --model-name <MODEL_NAME>`
- Worked: prints a JSON summary with `complete: true` (30 sections × arms A, B, C, no
  same-report exemplars).

### 2.4 Build the blind session (G-02.4 enabler, agent)

- Command (the `next:` line g02_generate prints):
  `python -m experiments.g02_session --generations <PRIVATE:G02>/g02_generations.jsonl --originals <PRIVATE:G02>/originals.jsonl --out <PRIVATE:G02>/g02_session.json --choices <PRIVATE:G02>/g02_choices.jsonl`
- Worked: prints model, sections, pairs, per-comparison counts and a `serve:` line. Exit 2 says
  what is incomplete and writes nothing.

### 2.5 Blind judgments (G-02.4, expert)

- Decides: for each pair, which text is better (A vs C, A vs B, C vs original), without knowing
  which arm is which.
- Command (the `serve:` line):
  `python -m experiments.blind_ui <PRIVATE:G02>/g02_session.json <PRIVATE:G02>/g02_choices.jsonl`
- Worked: prints `Open http://127.0.0.1:PORT/`; each choice appends to `<PRIVATE:G02>/g02_choices.jsonl`. Stop
  with Ctrl-C and resume later with the same line.

### 2.6 G-02 DRAFT result (agent half of G-02.5)

- Command:
  `python -m experiments.g02_draft --session <PRIVATE:G02>/g02_session.json --choices <PRIVATE:G02>/g02_choices.jsonl --out <PRIVATE:G02>/g02_draft --seed 0 --text-model <MODEL_NAME> --judge-is-expert`
- Reads: session, choices, `experiments/preregistration/g02.json`. Writes `g02_draft.json`
  and `g02_draft.md`. Use `--judge-is-expert` only when the expert made every choice.
- Worked: prints `draft written: ... (verdict owed to the expert)`.

### 2.7 G-02 verdict (G-02.5, expert)

- Decides: pass or fail. The DRAFT's hint uses the confirmed g02 preregistration threshold;
  the draft says "Verdict: owed to the expert (G-02.5 [H])". The expert records the verdict; only
  then does `experiments/results/G-02.md` get written.

## Gaps: steps no tool prints

- Intake prints no G-02 line: step 2.1 is typed by hand, and nothing checks its `--split-seed` and
  `--test-fraction` match the intake run. From 2.1 on each tool prints the next line
  (`pool:`/`next:`, `next:`, `serve:`, `after judging:`).
- `g01_draft` line from intake has `--seed 0` and `--annotator EXPERT` fixed; the printed
  `g02_draft` line has `--seed 0` and `--text-model` from the generation run.
- The G-02 repeat-pass week gap is not enforced.
