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
