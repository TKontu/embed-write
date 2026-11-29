# G-01 chain rehearsal on the real R261 intake output (R275/A2, G-01.6)

All labels in this record are scripted stand-ins. No expert judged anything: the "EXPERT"
answers are a seeded deterministic function of the item number. No model ran: pre-labels came
from a loopback stub of the OpenAI-compatible endpoint (the `Stub` in `tests/test_g01_chain.py`,
127.0.0.1 only). The genre is the placeholder `examples/demo/genre.json`. The preregistration is
the synthetic fixture (`tests.test_preregistration.fixture_record`) in a temp root under the
private out dir, never `experiments/preregistration/`. This is never gate evidence. Agreement
figures (kappa, confusion, `other` share values) are deliberately not reported because they
measure only the script.

- Base SHA: `e2b5818519302d763f4b6d086527de8006825229`
- Input: the R261 intake output (`<IN>`, private, read-only): 300-item manifest, 30 repeat ids.
  Intake's `prelabel` step was `skipped` there (no `--model-url`), so intake printed the two
  annotate lines but no g01_draft line. Prelabel and draft commands came from
  `docs/expert-run-sheet.md` Part 1 and the assignment.
- Outputs: all under the private out dir (`<OUT>`). The `--store` path printed by intake
  (`<IN>/annotations.jsonl`) was replaced by `<OUT>/annotations.jsonl`.
- Driver: a private script that ran each command as a subprocess from the repo root, with
  stdout/stderr going to files in `<OUT>`. Only counts and the tools' own summary lines were
  read from those files.

## Scripted answers

- First pass: item *n* gets one of `1 2 3 4 o`, chosen by `sha256("r275:first:n") mod 5`.
  Session 1 answers items 1 to 100. After item 50 it sends `u` (undo 50) and then `s` (skip
  50, which writes a retraction record), and then `q` after item 100. Session 2 resumes with
  item 50 and then items 101 to 300.
- Repeat pass: the same function with salt `repeat` over the 30 repeat items.
- Keys used across the first pass: `1 2 3 4 o s u q` (every move key, `o`, one `s`, one `u`).

## Commands as run

```
1a/1b  python -m experiments.annotate --manifest <IN>/manifest.json --corpus <IN>/converted --genre examples/demo/genre.json --store <OUT>/annotations.jsonl --annotator EXPERT
1c     python -m experiments.annotate --manifest <IN>/manifest.json --corpus <IN>/converted --genre examples/demo/genre.json --store <OUT>/annotations.jsonl --annotator EXPERT --pass repeat
2      python -m experiments.prelabel --manifest <IN>/manifest.json --documents <IN>/converted --genre examples/demo/genre.json --model-url <STUB_URL> --model-name stub-model --out <OUT>/prelabels.jsonl
3      python -m experiments.g01_draft --store <OUT>/annotations.jsonl --genre examples/demo/genre.json --manifest <IN>/manifest.json --prelabel <OUT>/prelabels.jsonl --annotator EXPERT --model-id stub-model --seed 0 --out <OUT>/g01-draft --preregistration-root <OUT>/prereg-fixture
4      python -m experiments.annotate <same args as 1a> --pass first  --export <OUT>/export-first.jsonl
       python -m experiments.annotate <same args as 1a> --pass repeat --export <OUT>/export-repeat.jsonl
```

## Per-step results (counts only)

| Step | Exit | Wall s | Shown | Labelled (tool summary) | Skipped | Retracted | Store records after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1a first, session 1 | 0 | 34.0 | 103 prompts (first `1/300`) | 99 | 1 | 1 | 101 (100 labels + 1 retraction) |
| 1b first, session 2 (resume) | 0 | 59.5 | 201 prompts (first `1/201`) | 201 | 0 | 0 | 302 |
| 1c repeat | 0 | 25.4 | 30 (first `1/30`) | 30 | 0 | 0 | 332 (302 first + 30 repeat) |
| 2 prelabel (stub) | 0 | 56.3 | n/a | 300 records, 300 items | n/a | n/a | n/a |
| 3 g01_draft | 0 | 1.4 | n/a | n/a | n/a | n/a | n/a |
| 4 export first / repeat | 0 / 0 | 0.4 / 0.6 | n/a | 300 / 30 records | n/a | n/a | n/a |

- Session 1 shows 103 prompts: 100 items, plus item 50 again after `u`, plus item 51 twice
  (`u` was typed at item 51's prompt), plus item 101 (where `q` was typed).
- Resume: session 2 started at the right item. Its first label is the skipped item 50, and its
  labels came in exactly the order item 50, then 101 to 300. After both sessions there are 300
  current first-pass labels (`labels_for_pass`). No `unknown key` or `nothing to undo` lines.
  stderr was empty for every step.
- Prelabel summary: `n_items` 300, `n_records` 300, `invalid_replies` 0, `missing` [],
  `duplicates` [], `exactly_one_label_each` true. The stub always answers a valid move, so the
  invalid-reply path was not exercised here (`tests/test_prelabel.py` covers it).
- Draft: it printed `draft written: ... (verdict owed to the expert)`. Pairs used:
  expert–LLM paired 300, only_expert 0, only_llm 0; expert–self paired 30, only_expert 270,
  only_repeat 0. No ids are missing. Top-level fields: `manifest`, `result`. `result` fields:
  `confusion`, `metrics`, `n_resamples`, `pairing`, `thresholds`, `thresholds_source`.
  Metrics present: `kappa_expert_llm`, `kappa_expert_self`, `other_share_expert`,
  `other_share_llm` (values not reported). The `.md` contains `DRAFT` and
  `Verdict: owed to the expert`.
- Startup: one in-process `resolve_items` call over the real manifest took about 8 s. Each
  annotate session pays this before its first sentence appears.

## Defects and residuals

No step failed, so no code was changed.

- Test gap, closed: `tests/test_g01_chain.py` only covered the route where intake runs
  prelabel and prints the draft line. The real intake skipped prelabel. The new test
  `test_chain_prelabel_skipped_two_sessions` covers that route on synthetic data: intake without
  `--model-url`, no draft line printed, a two-session first pass (undo, skip, quit, resume at
  the skipped item, every move key and `o`), repeat, the standalone `experiments.prelabel
  --manifest --documents` CLI against the stub, the draft from the run-sheet command, and
  export.
- Residual (run sheet, planner/expert choice): Part 1.1 says that when `prelabel` is `skipped`
  the draft line is not printed, but Part 1 gives no command to produce `prelabels.jsonl`
  afterwards. The command used here (step 2) worked. Adding it as a run-sheet step is a
  documentation decision, so the sheet was left unchanged (no printed command or Worked line
  proved wrong).
- Residual (observation): each annotate session takes several seconds to start on the real
  corpus, about 8 s of it in `resolve_items`. This is tolerable for an interactive session, so
  nothing was changed.
- Not exercised: the real local model, real expert judgment, invalid model replies on real
  text, and a confirmed preregistration.
