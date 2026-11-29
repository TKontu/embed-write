# G-02 chain rehearsal on real documents of one stand-in genre (R279/A1, G-02.3)

Everything in this record is a stand-in. The genre is a scratch grouping from the R278/A1
rehearsal; no expert named or confirmed it. The genre file is the placeholder
`examples/demo/genre.json`. No model ran: every model reply came from the loopback stub
(`Stub` in `tests/test_g02_chain.py`, 127.0.0.1 only), so any notes would be stub strings. The
plan was to script the choices (`winner_arm`) and to use the synthetic preregistration fixture
in a temp root, but those steps were never reached (see below). This is never gate evidence.
Preference figures are deliberately not reported.

- Base SHA: `5ef8147ddd624f0b535a7baf7e69fc13021bb891`
- Input (`<IN>`, private, read-only): the R278/A1 rehearsal intake output for one stand-in
  genre, 22 converted documents.
- Outputs: all under the private out dir (`<OUT>`). A private driver ran each command as a
  subprocess from the repo root, with stdout and stderr going to files. Only exit codes, line
  counts, the summary JSON and the `pool:`/`next:` lines were read.

## Commands as run

```
1   python -m experiments.g02_notes --corpus <IN>/converted --genre examples/demo/genre.json --split-seed 0 --test-fraction 0.5 --model-url <STUB_URL> --model-name stub-model --out <OUT>/g02/notes.jsonl --sections-out <OUT>/g02/originals.jsonl
2   the printed pool: line  (python -m experiments.g02_pool --corpus <IN>/converted --genre examples/demo/genre.json --split-seed 0 --test-fraction 0.5 --min-words 40 --out <OUT>/g02/g02_pool.jsonl)
3   the printed next: line  (python -m experiments.g02_generate --notes ... --pool <OUT>/g02/g02_pool.jsonl --out <OUT>/g02/g02_generations.jsonl --originals ... --expected-sections 0 --model-url <STUB_URL> --model-name stub-model)
```

## Per-step results at base (counts only)

| Step | Exit | Wall s | Counts |
| --- | --- | --- | --- |
| 1 g02_notes | 0 | 0.38 | 11 test and 11 training documents; selected 0 (the gate wants ~30), 0 section types; 0 notes records; 0 leak flags; printed `pool:` and `next:` with `--expected-sections 0` |
| 2 g02_pool | 2 | 0.33 | refused: the pool would be empty; nothing written |
| 3 g02_generate | 1 | 0.13 | `FileNotFoundError` traceback (the pool file does not exist) |
| 4 g02_session, 5 blind_ui, 6 g02_draft | not reached | n/a | no generations to build a session from |

Cause, counted without reading text: the placeholder genre file has no `section_types`, so
every heading maps to `unknown`. The held-out half has 80 sections (70 with at least 40 words)
and the training half has 103 (93 with at least 40 words). All of them are `unknown`, and
g02_notes and g02_pool skip `unknown` sections by design. No documented option (`--n`,
`--min-words`, `--expected-sections`) admits them, so the chain cannot continue on these
documents with this genre file. Steps 4 to 6 were not run on real data. `tests/test_g02_chain.py`
still covers them end to end on synthetic data, and it passes at head.

## Defects and fixes (tests failed first: 3 at base)

- g02_notes counted an empty selection as complete: exit 0, plus `pool:` and `next:` lines
  with `--expected-sections 0`. Fixed: if no section is selected, it exits 1, prints neither
  line, and says why on stderr (no held-out section of `--min-words` or more has a type from
  the genre file; check `section_types`). Test:
  `test_no_typed_section_refuses_without_next`. With the fix, rerunning step 1 on the real
  input gave exit 1 in 0.50 s, selected 0, no `pool:`/`next:` line, and the reason on stderr.
- g02_generate `summarize` reported 0 sections as `complete` when 0 were expected. Fixed: at
  least one section is required. Test: `test_zero_sections_is_not_complete`.
- g02_generate crashed with a traceback when an input file was missing. Fixed: it now prints
  `error: ...` and exits 2 without writing an output. Test:
  `test_missing_input_file_is_a_clean_refusal`.

## Residuals

- Blocked on the expert (D-018, `[H]`): a real G-02 rehearsal needs a genre file with
  `section_types` that cover the genre's headings. Writing one means choosing section types,
  which the expert does, so no stand-in genre file was built from the corpus headings. The
  rehearsal of steps 3 to 6 on real documents waits for that file.
- Run sheet: Part 2.1 does not say that the genre file must have `section_types`. No printed
  command or Worked line proved wrong, so the sheet was left unchanged. Adding the requirement
  is a documentation decision for the planner.
- Not exercised: the real local model, real expert judgment, real generation and session on
  real sections, and a confirmed preregistration.

## Continuation (R280/A1), 2026-11-29

This continues the rehearsal from step 2, where R279/A1 stopped. Everything is still a stand-in.
No model ran: every reply came from the loopback stub (`Stub` in `tests/test_g02_chain.py`,
127.0.0.1 only), so all notes and generated texts are stub strings. The choices were scripted
(`winner_arm`, a deterministic function of the pair id) and posted through blind_ui's own HTTP
path; nobody judged anything. The preregistration is the synthetic fixture
(`tests.test_preregistration.fixture_record`) in a temp root under `<OUT>`. This is never gate
evidence. Preference rates and intervals mean nothing here and are deliberately not reported.

- Base SHA: `9d9e7c7eb12d07459d2be0f4388e9686d3c8aff9`
- Input `<IN>`: the same 22 converted documents (private, read-only). Outputs: all under the
  private out dir `<OUT>`; tool stdout and stderr went to files there, and only exit codes, line
  counts, record counts, fixed keys and the tools' summary lines were read.

### The stand-in genre file

`<OUT>/standin-genre.json` was built only by the project's own tools from heading counts. A
private script copied `examples/demo/genre.json` and set its `section_types` to the draft's list
unchanged (no merging, renaming, deleting or choosing). It is mechanical, private and not
committed. It is a scratch input like the scratch genre folder. It is not an expert decision and
proposes nothing to the expert (D-018: the expert names and confirms section types).

```
0a  python -m experiments.heading_inventory <IN>/converted <OUT>/headings --genre examples/demo/genre.json
0b  python -m service.genre_scaffold section-types <OUT>/headings/headings.json <OUT>/section-types-draft.json --genre examples/demo/genre.json
0c  python <OUT>/make_standin.py <OUT>/section-types-draft.json <OUT>/standin-genre.json
0d  python -m service.genre_scaffold check <OUT>/standin-genre.json
```

Results: 0a exit 0 (0.24 s), 0b exit 0 (0.14 s), 5 candidates written. 0d exits 1 because 10
placeholder fields remain, all of them scaffold markers under `section_types`. `load_genre` and
all the G-02 tools still loaded the file, so the run carried on with no change to it.

### Commands as run (steps 1 to 6)

```
1  python -m experiments.g02_notes --corpus <IN>/converted --genre <OUT>/standin-genre.json --split-seed 0 --test-fraction 0.5 --model-url <STUB_URL> --model-name stub-model --out <OUT>/g02/notes.jsonl --sections-out <OUT>/g02/originals.jsonl
2  the printed pool: line  (g02_pool, same corpus, genre and split, --min-words 40)
3  the printed next: line  (g02_generate ... --expected-sections 7, same stub)
4  the printed next: line  (g02_session)
5  the printed serve: line, through blind_ui.make_server on 127.0.0.1 with scripted HTTP choices, then stopped
6  the printed after judging: line + --preregistration-root <OUT>/prereg-tmp  (no --judge-is-expert; --out under <OUT>)
```

### Per-step results (counts only)

| Step | Exit | Wall s | Counts |
| --- | --- | --- | --- |
| 1 g02_notes | 0 | 0.42 | 11 test and 11 training documents; 7 selected (the gate wants ~30), covering 3 section types and 5 reports; 7 notes records; 7 originals; 0 leak flags; expert sample 7 |
| 2 g02_pool | 0 | 0.25 | 24 pool sections from 10 training documents, 5 section types |
| 3 g02_generate | 0 | 0.22 | 21 records: A 7, B 7, C 7; complete true; 0 same-report exemplars; 0 missing, 0 duplicates |
| 4 g02_session | 0 | 0.19 | 7 sections, 21 pairs (A_vs_C 7, A_vs_B 7, C_vs_original 7), 3 repeats, 24 items, 0 dropped |
| 5 blind_ui | n/a (in-process) | 1.27 | 24 choices posted, 24 recorded, all answered 303 |
| 6 g02_draft | 0 | 0.56 | draft written (`.json` and `.md`); top-level fields `manifest`, `result`; completeness complete; 7 judgments per comparison; 3 repeat pairs in consistency |

The chain reached a written draft. After every step stdout and stderr were checked for a
traceback: none (stderr was empty for every step).

### Findings, fixes and residuals

- Shortfall, not fixed (residual): only 7 sections were selected against the ~30 the gate wants.
  Counted without reading text: with the stand-in file the held-out half has 80 sections, 8 of
  them typed and 7 of those with at least 40 words; the training half has 103 sections, 24 typed
  (24 with 40 words or more). The tool printed `--expected-sections 7` itself, so no option was
  needed to continue. No documented option reaches 30: `--n` cannot pick more than exist, and
  `--min-words` would admit only 1 more. Reaching ~30 needs a genre file whose section types map
  more headings, or more documents. Both are the expert's choices (D-018).
- Fixed (PR #709 review F3): with an empty selection g02_notes wrote empty notes, originals and
  review files, so rerunning the same command refused with "exists". It now writes nothing and
  exits 1. The stderr reason lists the possible causes (unmapped section types, `--n 0`, an empty
  held-out split) instead of naming one. On the real input with `--n 0` into a fresh private dir:
  exit 1 in 0.24 s, no file written. Test: `test_empty_selection_leaves_no_files_and_rerun_works`.
- Fixed (F1): g02_generate with a missing `--notes` left an empty `--out`. It now reads both inputs
  before it opens `--out`. Test: `test_missing_notes_leaves_no_out_file`.
- Fixed (F2): `except (ValueError, OSError)` also turned an endpoint failure (URLError, timeout)
  into exit 2. OSError is now caught only around reading the inputs. An endpoint failure
  propagates (non-zero, not 2, as at 5ef8147) and the partial `--out` is kept for resume. Test:
  `test_endpoint_failure_is_not_an_input_refusal`.
- Tests failed first: 3 at base (the three above).
- Run sheet: step 2.1 now says the genre file needs `section_types` that map the headings
  (step 0.1).
- Scale: g02_generate now holds the notes file in memory (one record per selected section,
  about 30) as well as the pool, which it held before. g02_notes still holds the selected texts only.
- Not exercised: the real local model, real expert judgment, an expert-confirmed genre file, a
  confirmed preregistration.

## Count check (R281/A1), 2026-11-29

`g02_notes --count-only` (no model, writes nothing) on the same inputs; stdout and stderr went to
files under the private out dir, and only the JSON count line was read.

```
python -m experiments.g02_notes --corpus <IN>/converted --genre <OUT>/standin-genre.json --split-seed 0 --test-fraction 0.5 --count-only
```

Exit 1 (shortfall: 7 selectable, 30 requested); stderr empty. Counts: 11 test and 11 training
documents, 80 held-out sections, 8 typed, 7 eligible (>= 40 words), 7 selectable, 3 section types
and 5 reports covered. All match the R280/A1 record (80, 8, 7, 7 selected; 3 types, 5 reports),
now from the tool instead of by hand. The stand-in genre file is mechanical, not an expert's choice.
