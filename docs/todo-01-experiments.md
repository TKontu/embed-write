# TODO — Experiments & Gates

**Track:** R (research), with agent-built infrastructure
**Blocks:** G-01 and G-02 block everything except Track E engineering

Markers: `[A]` agent-executable with a mechanical check · `[H]` needs the expert's judgment · `[A→H]` agent prepares, human decides.

Every gate is a notebook or script, not product code. Thresholds below are **proposals**: confirm or change each before its run, then it is fixed. Results go to `experiments/results/G-XX.md` with a verdict of `passed`, `failed` or `inconclusive`. Inconclusive counts as failed.

**Rule:** product code for a gated capability stays behind its flag until the gate reads `passed`.

---

## Infrastructure

- [~] **X-00** `[A]` `experiments/` package: runner, corpus loader, seed pinning — check: a sample gate runs twice with identical output
  - partial (R1/A1, PR #3, merge c3c90ce): runner + streaming loader + seed pinning merged; unit tests pass. Not yet seen on a real gate: seen when the first gate (G-01) runs. Residual: the loader holds the sorted path list in memory.
- [x] **X-01** `[A]` Gate registry `experiments.config.ts`: `{id, status, threshold, resultDoc, flagsUnlocked[]}` — check: schema test
  - done (R87/A2, PR #229, merge 54c61d9): the registry is Python/TOML because experiments/ is Python (routine mapping, no design change): experiments/gates/registry.toml (G-01..G-11, all `pending`, threshold null until the expert confirms it, result_doc experiments/results/G-XX.md, flags_unlocked empty) plus `load_registry()` in experiments/gates/registry.py, which validates the schema, including that `passed` requires an existing result doc. Ran on Claude (D-008). seen: planner rerun at head 71f8b7fba4aaaa1ae9d5b1b3ce9f245bc2e8f374: tests/test_gate_registry.py 15 OK, Python gate 1151 OK. Unwired by design until X-02 wires it into CI. Residuals: no flags defined yet, so flags_unlocked is empty everywhere; titles are copied by hand from this file, and no test checks them against it.
- [x] **X-02** `[A]` CI check failing the build when a flag is on and its gate is not `passed` — check: a deliberately wrong flag fails CI
  - done (R88/A1, PR #232, merge a1bb7f1): experiments/gates/flags.toml (no flags yet) + load_flags()/check() in experiments/gates/flags.py + scripts/check_flags.py (exit 0 ok / 1 enabled flag with unpassed gate / 2 schema error), run by tests/test_check_flags.py inside the configured gate and as a nightly.yml step. Ran on Claude (D-008). seen: planner rerun at head 794436a22742b57828e04cb3e612e41a903e4ce0: Python gate OK, check_flags exit 0; the deliberately-wrong-flag subprocess test exits 1 naming flag and gate. load_flags has no product caller: unwired by design until the first gated capability lands. Residuals: nightly step not yet observed on GitHub Actions.
- [x] **X-03** `[A]` Result template: hypothesis, threshold, method, numbers with sample sizes and intervals, verdict, fallback taken — check: template lint
  - partial (R1/A2, PR #4, merge 7211c82): `experiments/results/TEMPLATE.md` + `scripts/lint_result.py` merged; lint tests pass. Unwired until X-02 (CI) / EV-03. Residual: lint does not enforce intervals or basis fields.
  - done (R89/A1, PR #234, merge 6b4388e): lint_result.py now requires a `95% CI [lo, hi]` interval and a complete Basis line (population, metric, reference, built by) in Numbers; TEMPLATE.md gained the Basis placeholder; scripts/check_results.py lints TEMPLATE.md (--template), every passed/failed gate result_doc and any G-*.md (exit 0/1, 2 schema error), run by tests/test_check_results.py in the configured gate and as a nightly.yml step after the flag check. Ran on Claude (D-008). seen: planner venv rerun at head 8633d3d786703d152004f54edabb4d906dd3f1cc: Python gate OK, check_results exit 0; review-lens approve. Residuals: EV-03 render_report emits no Basis line (owner adds it); nightly step not yet observed on Actions.
- [~] **X-04** `[A]` Blind-comparison tool: shows two texts in random order, records the expert's choice without revealing the arm — check: arm labels absent from the UI and from the DOM
  - partial (R104/A1, PR #273, merge 963cec1): `experiments/blind_ui.py` localhost-only front end over a saved BJ-02 session; tests show no arm name, key, pair/item id or repeat flag in any GET body/header, nonce-bound POSTs, resume. Synthetic texts only; real use is BJ-03 [H]. Planner rerun at b2f3b7f: gate OK. Residuals (closed by R115/A2): no cross-process write lock on CHOICES; a malformed CHOICES line aborts start. Seen when an expert session runs (BJ-03).
  - residuals closed (R115/A2, PR #297, merge 201f22e): flock on CHOICES.jsonl.lock sidecar (second server fails fast); torn final line skipped with a fresh-line append; malformed lines reported on stderr and skipped. seen: tests/test_blind_ui.py, gate 1424 tests OK at head 4cb3800c5473c456884ce156b6fdbdea67148f10. Row stays partial until BJ-03.
  - partial via todo-08 BJ-01 (R6/A1, PR #26): rendering and recording module merged, arm labels absent from the HTML in tests; session design merged via BJ-02 (R7/A1, PR #29); no browser front end yet.

---

## G-01 — Can the genre's moves be recovered? *(FATAL)*

Depends on: corpus and move inventory (`todo-09`).

- [ ] **G-01.1** `[H]` Confirm thresholds
  - tool (R242/A1, PR #600, merge 1754a93, reviewed head 3b9f2f3, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): the expert writes the record with `python -m experiments.preregistration confirm GATE --threshold ... --metric ... --confirmed-by NAME` (refuses overwrite; re-validates via load). The confirmation itself stays [H]. Residuals: dangling-symlink/concurrent overwrite, 0600 file mode, OS errors traceback at rc 1, run-sheet name placeholder unquoted, README still says 'change the threshold' (delete by hand).
  - hardening (R243/A1, PR #602, merge 07a72c6, reviewed head 2e7bc07, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): R242 residuals closed: publish via os.link (no overwrite of record, dangling symlink or concurrent writer; exit 1), mode 0644, other OSError one stderr line exit 1, temp removed; run-sheet placeholder quoted; README says a confirmed record is fixed and a wrong one is deleted by hand. seen: tests/test_preregistration_cli.py 11 pass (5 new, fail-first), gate 2011 OK (skipped=7). Residuals: --root that is a regular file prints 'refusing to overwrite'; unguarded finally unlink; needs hard-link support; unwritable-root tests mocked.
  - root errors (R244/A1, PR #604, merge 0aebb4e, reviewed head 8bb3b0b, Fable review D-014 APPROVE after review fix B1; Claude lane, Codex usage-limited): R243 residuals closed: non-directory --root or file parent -> exit 1 one line "not a directory"; FileExistsError caught only around os.link; finally unlink guarded (warning line, outcome unchanged); real chmod 0555 / 000 tests (skipped under root). seen: tests/test_preregistration_cli.py 16 pass (fail-first for root-is-file, cleanup, unsearchable parent), gate 2016 OK (skipped=7). Residuals: hard links still required (no overwriting fallback, by design); cleanup-unlink error paths untested; unwritable tests do not assert stdout/message; dangling-symlink --root untested; root swapped to a file mid-run gives the generic one-liner.
- [ ] **G-01.2** `[H]` Annotate ~300 sentences from held-out reports with moves (`todo-09` AN-03)
- [ ] **G-01.3** `[H]` Re-annotate a 10 % sample at least a week later
- [ ] **G-01.4** `[A]` LLM labels the same sentences, with section context — check: every sentence has exactly one label from the inventory or `other`
  - partial (R96/A2, PR #252, merge eec7f43): `experiments/prelabel.py` `prelabel`/`iter_prelabel` over items `{sentence_id, doc_id, section_type, text, context}` with an injectable `model(prompt)->str`; prompt = inventory moves + `other` + the sentence's own section context; invalid replies retried then `other` with `invalid_reply: true`; JSONL appended per record, resumable per model+genre version; `llm_labels` gives g01's `config["llm"]` map; `summarize` checks exactly one label per id; `local_model(base_url)` gated by network_guard (loopback only); CLI `python -m experiments.prelabel`. Ran on Claude (D-008). seen: tests/test_prelabel.py 10 pass (synthetic, fake model; output fed to g01.run); main gate 1225 OK. Real local-model run skipped (none provisioned): done when run on the AN-02 sample for G-01.6. Residuals: CLI reads an items JSONL; wire AN-01 `resolve_items` in; truncated last output line breaks resume; model exceptions abort the run (no backoff); `parse_reply` token heuristic; CLI untested.
  - partial (R97/A1, PR #256, merge 1748f0a): prelabel CLI takes `--manifest`/`--documents` (`--pass`) via `annotate.resolve_items`, `--items` kept; resume skips a torn last line and appends start on a fresh line. Ran on Claude (D-008). seen: tests 28 pass (synthetic, fake model); main gate 1245 OK at a143956. Real local-model run still skipped: done when G-01.6 runs it on the AN-02 sample. Residuals: CLI calls private `annotate._documents`; `summarize` re-resolves documents (O(n) ids); new test classes sit after `__main__` blocks; model exceptions still abort (no backoff).
  - partial (R99/A1, PR #263, merge b836be8): public `annotate.load_documents` (prelabel CLI uses it; `_documents` kept as alias); a raising model call is retried with bounded backoff (injectable `sleep`, up to `max_retries`), then re-raised with earlier records already on disk so resume continues. Ran on Claude (D-008). seen: tests/test_prelabel.py + test_annotate.py new tests pass (synthetic, fake model); main gate 1264 OK at b836be8. Real local-model run still skipped: done when G-01.6 runs it on the AN-02 sample. Residuals: backoff nests inside the invalid-reply retry loop (worst case (max_retries+1)² calls); `summarize` re-resolves documents; test classes after `__main__`; `parse_reply` heuristic.
  - partial (R101/A1, PR #267, merge b25e59c): one call budget per item: raising calls and invalid replies together make at most `max_retries + 1` model calls; a raise sleeps per `BACKOFF_DELAYS`, an invalid reply retries without sleep; `attempts` counts all calls. Ran on Claude (D-008). seen: tests/test_prelabel.py ModelErrorTests budget tests (synthetic, scripted fake model); main gate 1267 OK at b25e59c. Residual from R99/A1 on nested backoff closed. Remaining residuals: `summarize` re-resolves documents; test classes after `__main__`; `parse_reply` heuristic; real local-model run waits on G-01.6.
  - partial (R102/A1, PR #269, merge 5ffb9ee): the prelabel CLI resolves its item source once per run; summary ids are collected while the labelling pass streams (only ids held). Ran on Claude (D-008). seen: tests/test_prelabel.py once-per-run tests for --manifest and --items (synthetic, fake model); gate 1269 OK at head 902dc9e. Residual `summarize` re-resolves documents closed. Remaining residuals: test classes after `__main__`; `parse_reply` heuristic; real local-model run waits on G-01.6.
  - partial (R103/A1, PR #271, merge c836049): tests/test_prelabel.py `__main__` guard moved to the end of the file; `python tests/test_prelabel.py` now runs all 26 tests (was 11). Ran on Claude (D-008). seen: planner gate rerun 1269 OK at head 40ddb14. Residual test classes after `__main__` closed. Remaining residuals: `parse_reply` heuristic; real local-model run waits on G-01.6.
  - partial (R196/A2, PR #490, merge c11180e, reviewed head 87a4276; Claude lane, Codex usage-limited; D-009 item 1(b)): tests/test_local_endpoint_contract.py runs the prelabel, g02_notes and g02_generate CLIs as subprocesses against a stdlib stub of the OpenAI-compatible /v1/chat/completions shape (llama.cpp / Ollama style) on 127.0.0.1; asserts path, JSON body keys {model, temperature, messages}, temperature (0; 0.7 for arm C candidates), call counts, response parsing; non-loopback URLs fail closed with no request. No client bug found; prelabel.py unchanged. seen: 4 OK, planner gate 1701 OK at head. No real model run (local-llm owed to operator). Residuals: real server timeouts/streaming and Ollama URL without /v1 untested; error/malformed replies via CLI retry path untested.
- [ ] **G-01.5** `[A]` Compute Cohen's κ expert vs LLM, expert vs self, per-move confusion matrix, share of `other`
  - partial (R95/A1, PR #249, merge 77d093e): `experiments/gates/g01.py` (`gate_id = "g01"`, `run(rng, config)` via run_gate): κ expert-vs-LLM and expert-vs-self (bootstrap 95 %), confusion matrix expert rows × LLM columns with per-move P/R/F1, `other` share per rater, missing-id counts, DocumentSplit leak check, `verdict_hint` against the proposed thresholds (never a gate status). Ran on Claude (D-008). seen: tests/test_gate_g01.py 11 pass on LLM-built synthetic fixtures; main gate 1204 OK. Not yet exercised on real labels: done when G-01.6 runs it on AN-03/G-01.4 data. Residuals: thresholds=None raises TypeError; method name claims bootstrap when n_resamples ≤ 0; `other` share is over all labelled, not the paired set; degenerate resamples give κ 1.0; interval percentiles untested.
  - partial (R98/A2, PR #260, merge f5a9deb): g01 residuals fixed: thresholds=None gives verdict_hint n/a; `other` share over the paired ids (all-labelled kept as `value_all_labelled`); n_resamples ≤ 0 reports `cohens_kappa_point` with no interval; single-class resamples excluded and counted in `degenerate_resamples`. Ran on Claude (D-008). seen: tests/test_gate_g01.py 16 pass (synthetic); main gate 1257 OK at f5a9deb. Still not run on real labels: done when G-01.6 runs. Residuals: full-sample single-class κ still 1.0; new output fields for G-01.6 consumers.
  - partial (R99/A2, PR #262, merge 9f32368): single-label paired sample (p_e = 1) gives κ value None, interval None, verdict_hint n/a, `degenerate: true`, `degenerate_reason`. Ran on Claude (D-008). seen: tests/test_gate_g01.py 18 pass (synthetic); main gate 1264 OK at b836be8. Still not run on real labels: done when G-01.6 runs. Residuals: new output fields for G-01.6 consumers.
  - partial (R145/A1, PR #372, merge a677783): `experiments/g01_inputs.py` `build_config(store, genre, manifest, prelabel_path, *, annotator, model_id)` + CLI builds the g01 config from AnnotationStore (retracted labels absent), manifest passes and prelabel JSONL (genre version/model filtered, torn line skipped). Unwired by design until G-01.6. Lane wrote it on Claude (Codex usage-limited) but could not run Python; planner took over, tested and committed. seen: tests/test_g01_inputs.py 9 pass (LLM-built synthetic); main gate 1501 OK at 49f1e57. Not run on real labels: done when G-01.6 runs. Residual: ambiguous multi-model/annotator ids raise G01InputsError instead of choosing.
  - partial (R147/A1, PR #378, merge 642ee27, reviewed head 7d09add; Claude lane, Codex usage-limited): `build_config` excludes non-blind expert labels (records carrying `prelabel`, from AN-01 pre-label mode) from `expert`/`expert_repeat` by default, before the one-annotator check; `include_non_blind=True` / `--include-non-blind` keeps them; config `non_blind` reports excluded/included per pass and the CLI prints them. Prelabel reader public as `iter_llm_records` (callers: `build_config`, `annotate.load_prelabels`; `_llm_records` alias). Still unwired by design until G-01.6. seen: tests/test_g01_inputs.py NonBlindTest 5 pass (LLM-built synthetic); main gate 1515 OK at 642ee27. Not run on real labels: done when G-01.6 runs. Residuals: a repeat pass whose labels are all non-blind silently omits `expert_repeat` (visible only in counts); CLI docstring still says 'label maps only'; whether AN-03 may use pre-labels is owed to the expert/operator.
  - partial (R149/A1, PR #381, merge fb708bf, reviewed head d0a36f2; Claude lane, Codex usage-limited): R147 residuals closed: when every repeat-pass label is excluded as non-blind, `build_config` sets `expert_repeat_omitted: 'all repeat labels non-blind'` and the CLI warns on stderr; docstring no longer says 'label maps only'. Still unwired by design until G-01.6. seen: tests/test_g01_inputs.py 18 pass (LLM-built synthetic); planner gate 1520 run at d0a36f2, only the 2 known test_ingest node env failures. Not run on real labels: done when G-01.6 runs. Residual: whether AN-03 may use pre-labels is owed to the expert/operator.
- [ ] **G-01.6** `[A→H]` Result document and verdict
  - partial (R150/A1, PR #383, merge b35737b, reviewed head 64f5876; Claude lane, Codex usage-limited): `experiments/g01_draft.py` `draft(...)` + CLI `python -m experiments.g01_draft` builds the config via `g01_inputs.build_config`, runs only through `run_gate(g01.run)` (confirmed g01 preregistration required, else exit 2), writes `<out>.json` and a DRAFT `<out>.md` (population, reference, LLM-built labels, κ with intervals, `other` share, per-move P/R/F1, missing/degenerate/non-blind counts, `verdict_hint` as hint, 'Verdict: owed to the expert'); refuses any output under experiments/results/. Unwired by design until the real run. seen: tests/test_g01_draft.py 7 pass (LLM-built synthetic, temp preregistration); planner gate 1527 run at 64f5876, only the 2 known test_ingest node env failures. Not run on real labels: needs AN-03 labels, a G-01.4 local-model run and G-01.1 confirmed thresholds. Expert verdict half stays [H].
  - chain rehearsal (R231/A3, PR #572, merge 8bc3612, reviewed head b761f70; Fable review D-014 NEEDS-FIX then APPROVE; Claude lane, Codex usage-limited): `tests/test_g01_chain.py` runs intake (loopback stub model) -> the annotate lines intake prints (first and repeat pass, scripted synthetic labels) -> the g01_draft line intake prints, each stage on the files the previous one wrote. It found three breaks, all fixed here: (1) the printed first-pass annotate line carried `--prelabels`, which makes labels non-blind, and g01_inputs drops non-blind labels by default, so the printed chain ended with no usable labels; the printed line is now blind; (2) `g01_draft` without `--preregistration-root` crashed with a TypeError (from R225); it now exits 2 naming the missing confirmation; (3) an empty expert/LLM pairing was a traceback; it is now exit 2 with a hint. seen: synthetic LLM-built run, 72 first-pass and 7 repeat sentences paired with 0 missing ids, draft written (reviewer ran the printed lines verbatim by hand); gate 1902 OK (skipped=4) on main 8bc3612. Not gate evidence. Residuals: the empty-pairing hint prints for any cause and is matched by message text; `--seed 0` and `--annotator EXPERT` are fixed in the printed lines; whether AN-03 may ever use shown pre-labels stays owed to the expert/operator; a stale g01-draft survives `intake --force`.
  - real-sample rehearsal (R275/A2, PR #699, merge 89918a7, reviewed head cd10871, review-lens ready; Claude lane per D-008; `docs/intake/g01-chain-rehearsal-r275.md`): the chain ran on the real R261 intake output with scripted stand-in labels, a loopback stub for pre-labels and the synthetic preregistration fixture in a temp root: annotate first pass in two sessions (resume started at the right item; one undo, one skip), repeat pass, `prelabel --manifest --documents`, `g01_draft`, both exports; every step exit 0; store 332 records, 300 pre-labels with 0 invalid, draft paired 300 and 30 with 0 missing ids. No code changed; `test_chain_prelabel_skipped_two_sessions` covers the route where intake skipped pre-labels. No expert judged anything and no model ran; agreement figures deliberately not reported; never gate evidence. Counts by the executor, reviewer recounted from the private outputs. seen: the lane's run (private out dir, counts in the record); not rerun on main because no product code changed; tests.test_g01_chain passes in the main gate at 89918a7. Residuals: the run sheet's Part 1 has no command that writes `prelabels.jsonl` when intake skipped the pre-label step (R276/A2); annotate takes about 8 s to start on the real corpus; a real local model, invalid replies on real text, a real expert and a confirmed preregistration remain unexercised.
  - partial (R276/A2, PR #702, merge 0e563a9, reviewed head e3caca3; Fable review D-014 needs-fix at c2fc3d5 then ready; Claude lane per D-008): when intake ran without a model (`prelabel` `skipped`, as in the real R261 run), `next_steps` now also prints the standalone `experiments.prelabel` line (model URL and name left as visible placeholders) and the `g01_draft` line, marked as needing `prelabels.jsonl` first; with a model the output is unchanged. docs/expert-run-sheet.md 1.1 and 1.5 carry the pre-label command (before or after annotation, never shown to the expert, so both passes stay blind). `test_chain_prelabel_skipped_two_sessions` now runs the printed lines to a written draft. The review found that the first head passed the draft line through `str.format`, so a brace in the output or genre path crashed intake before its report was written; fixed with a failing test first. seen: synthetic LLM-built chain test in the gate; planner gate rerun at e3caca3 OK (skipped=21) and on main dc72473 2212 OK (skipped=4). Not checked against a real model (none exists, `local-llm`). Residuals: the trailing `# needs ...` comment on the draft line is passed as arguments by an interactive zsh with default options (bash is fine); the placeholders must be filled by hand.

**Proposed threshold:** expert vs LLM κ ≥ 0.6; expert self-agreement κ ≥ 0.7; `other` ≤ 15 %.
**If failed:** merge the most-confused moves and rerun once. If it fails again, the genre is less regular than assumed: stop and rethink.
**Unlocks:** corpus-wide LLM labeling, the pattern model.

---

## G-02 — Can LLM output be steered to the genre? *(FATAL)*

Needs no editor. Can run before the classifier exists by using the LLM as critic.

- [ ] **G-02.1** `[H]` Confirm thresholds
  - tool (R242/A1, PR #600, merge 1754a93, reviewed head 3b9f2f3, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): the expert writes the record with `python -m experiments.preregistration confirm GATE --threshold ... --metric ... --confirmed-by NAME` (refuses overwrite; re-validates via load). The confirmation itself stays [H]. Residuals: dangling-symlink/concurrent overwrite, 0600 file mode, OS errors traceback at rc 1, run-sheet name placeholder unquoted, README still says 'change the threshold' (delete by hand).
  - hardening (R243/A1, PR #602, merge 07a72c6, reviewed head 2e7bc07, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): R242 residuals closed: publish via os.link (no overwrite of record, dangling symlink or concurrent writer; exit 1), mode 0644, other OSError one stderr line exit 1, temp removed; run-sheet placeholder quoted; README says a confirmed record is fixed and a wrong one is deleted by hand. seen: tests/test_preregistration_cli.py 11 pass (5 new, fail-first), gate 2011 OK (skipped=7). Residuals: --root that is a regular file prints 'refusing to overwrite'; unguarded finally unlink; needs hard-link support; unwritable-root tests mocked.
  - root errors (R244/A1, PR #604, merge 0aebb4e, reviewed head 8bb3b0b, Fable review D-014 APPROVE after review fix B1; Claude lane, Codex usage-limited): R243 residuals closed: non-directory --root or file parent -> exit 1 one line "not a directory"; FileExistsError caught only around os.link; finally unlink guarded (warning line, outcome unchanged); real chmod 0555 / 000 tests (skipped under root). seen: tests/test_preregistration_cli.py 16 pass (fail-first for root-is-file, cleanup, unsearchable parent), gate 2016 OK (skipped=7). Residuals: hard links still required (no overwriting fallback, by design); cleanup-unlink error paths untested; unwritable tests do not assert stdout/message; dangling-symlink --root untested; root swapped to a file mid-run gives the generic one-liner.
- [ ] **G-02.2** `[A→H]` Pick ~30 sections from held-out reports; extract their content as neutral notes (facts only, no phrasing) — the expert checks a sample for leaked phrasing
  - partial (R113/A1, PR #292, merge 5e01a59): `experiments/g02_notes.py` seeded type-stratified selection of ~30 test-split sections (SplitLeakError on non-test docs, two-pass streaming), neutral-notes prompt via injectable/loopback `prelabel.local_model`, resumable NotesRecord JSONL feeding `g02_generate.iter_generate`, mechanical 6-gram leak flags + seeded expert sample in `<out>.review.json` (verdict left null). Ran on Claude (D-008). seen: tests/test_g02_notes.py 7 pass (synthetic LLM-built fixtures, fake model); main gate 1421 OK at 77a3d4d. Owed: real run on corpus + local model (operator), then the expert's leak check [H].
- [ ] **G-02.3** `[A]` Generate each section three ways: (A) plain instruction, (B) with retrieved exemplars, (C) exemplars plus critic rerank — check: 30 × 3 outputs, exemplars never drawn from the same report
  - partial (R97/A2, PR #257, merge a143956): `experiments/g02_generate.py` arms A plain, B retrieved exemplars, C exemplars + critic rerank of k candidates; injectable model/critic/retriever; same-report exemplars filtered twice and flagged by `summarize`; resumable per (section_id, arm, model, prompt version); CLI `python -m experiments.g02_generate` via loopback `prelabel.local_model`. Ran on OpenCode (D-008). seen: tests/test_g02_generate.py 13 pass (synthetic, fake model/critic); main gate 1245 OK. Real 30×3 run skipped: needs G-02.2 notes and a local model. Residuals: summary counts stale model/prompt-version records as duplicates; temperature 0 makes C's candidates differ only by prompt suffix; summary does not check model uniformity; duplicate section ids collapse silently.
  - partial (R98/A1, PR #259, merge a387bf4): `summarize(model, prompt_version)` counts only the current run's records (CLI passes the model id); `--temperature` reaches arm C candidate calls, default path unchanged; `local_sampling_model` loopback helper. Ran on Claude (D-008). seen: tests/test_g02_generate.py 20 pass (synthetic); main gate 1257 OK at f5a9deb. Residuals: `local_sampling_model` duplicates prelabel.local_model.
  - partial (R100/A1, PR #265, merge db8cae4): `local_sampling_model` removed; `prelabel.local_model` now takes an optional per-call `temperature` (0 when None) and serves both CLIs. Ran on Claude (D-008). seen: tests/test_prelabel.py test_local_model_sends_temperature; main gate 1264 OK at db8cae4. Residual from R98/A1 on the duplicate client closed; G-02.3 stays open until the run on G-02.2 notes.
  - partial (R151/A1, PR #385, merge ac084a8): `summarize` reports `models`/`prompt_versions` and `complete` is false for a mixed set; `iter_generate` raises ValueError on a repeated input section_id before writing it, CLI exits 2. Ran on Claude (D-008). seen: tests/test_g02_generate.py 23 pass (synthetic, fake model/critic); gate 1531 run at b25c6d2, only the 2 known test_ingest node env failures. Residuals closed: model uniformity, duplicate section ids. Open: temperature 0 makes C's candidates differ only by prompt suffix; real 30×3 run on G-02.2 notes.
  - partial (R152/A1, PR #387, merge 6da1fe8): arm C samples at `DEFAULT_C_TEMPERATURE` 0.7 when n_candidates > 1 and no temperature is given (recorded per record); explicit 0 honoured; `summarize` reports `c_deterministic`. Ran on Claude (D-008). seen: tests/test_g02_generate.py 26 pass (synthetic, fake model/critic); gate 1534 run at b1acbdc, only the 2 known test_ingest node env failures. Residual temperature-0 closed. Open: 0.7 untested on a real local model; PROMPT_VERSION not bumped (old arm C records flag c_deterministic on reuse); real 30×3 run on G-02.2 notes.
  - partial (R159/A1, PR #401, merge 7dc1823): PROMPT_VERSION bumped to `g02.3-v2`, so pre-R152 arm-C records regenerate on resume. Ran on Claude (D-008, Codex usage-limited). seen: tests/test_g02_generate.py test_resume_regenerates_pre_r152_v1_records_and_skips_v2; gate 1582 OK at 8c2cfb2. Residual PROMPT_VERSION closed. Open: 0.7 untested on a real local model; real 30×3 run on G-02.2 notes.
- [ ] **G-02.4** `[H]` Blind pairwise judgments with X-04: A vs C, A vs B, and C vs the original section
  - agent enabler, partial (R231/A1, PR #570, merge 60656b5, reviewed head 2c66a10, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): `experiments/g02_session.py` (CLI `python -m experiments.g02_session`) turns a complete G-02.3 generation file plus the original sections into a saved blind session (comparisons `A_vs_C`, `A_vs_B`, `C_vs_original`; arms `A`, `B`, `C`, `original`; pair_id `<comparison>:<section_id>`) and prints the `blind_ui` line; it is the first production caller of `blind_session.build_session`. `g02_notes --sections-out` writes the private originals file (0600, no overwrite). Incomplete input is exit 2 with ids and counts only; an existing session is never replaced once its choices file is non-empty. seen: tests/test_g02_session.py 17 pass (LLM-built synthetic; session served through blind_ui in a test); gate 1880 OK (skipped=4) at head. Not run on a real G-02.3 output: seen when G-02.4 runs. Residuals: a generation run that stopped early (fewer sections than originals) builds a smaller session without a warning (wants `--expected-sections` or a strict refusal); `--out` equal to `--choices`/`--originals` is not refused; a record missing `section_id`/`arm` or a missing `--out` directory tracebacks (exit 1, nothing written); 0600 mode untested; repeat-fraction 0.1 and min-gap 3 are executor defaults, not the expert's; `--sections-out` is written before notes extraction, so a resumed g02_notes run is refused until the file is removed.
- [ ] **G-02.5** `[A→H]` Preference rates with intervals; verdict
  - agent half, partial (R231/A2, PR #571, merge aad1262, reviewed head 0f4aa87; Fable review D-014 found a choice/winner mismatch tallied instead of refused, fixed and re-reviewed APPROVE; Claude lane, Codex usage-limited): `experiments/gates/g02.py` (`run(rng, config)`: per comparison the reported arm's win rate with ties at half credit, n, wins/losses/ties, seeded bootstrap 95 % interval, first presentations only; repeats feed one pooled self-consistency figure; completeness counts; `verdict_hint` for `A_vs_C` against the proposed 0.70, never a gate status) and `experiments/g02_draft.py` (CLI `python -m experiments.g02_draft`: only through `run_gate` with a confirmed `g02` preregistration, DRAFT json + md with a Basis line and 'Verdict: owed to the expert (G-02.5 [H])', refuses output under experiments/results/, says 'judge' unless `--judge-is-expert`). Contradicting choices and sessions that break the R231/A1 contract are errors with no numbers. seen: tests 55 pass (LLM-built synthetic); gate 1880 OK (skipped=4) at head; reviewer built a session with main's g02_session CLI, recorded choices and the draft's numbers matched a hand count. Not run on real judgments: seen when G-02.5 runs after BJ-03. Residuals: the session does not record the generating model (Basis gets it only from `--text-model`); consistency is pooled, not per comparison; non-string ids/arms in a hand-corrupted session traceback; registry.toml says `G-02` while gate modules and record files say `g02`. Empty session (R246/A1, PR #608, merge b218236, reviewed head 0eb3d3d, Fable review D-014 APPROVE): `completeness.complete` false when `session_items == 0`; the draft says INCOMPLETE run, no session items. seen: tests/test_gate_g02.py, tests/test_g02_draft.py (synthetic); gate 2020 OK (skipped=4) on main b218236. Residuals: none left (stderr warning and docstring closed in R247/A1).
  - empty-input warnings (R247/A1): g02_draft prints one `warning:` stderr line naming an empty session (exit 0, draft INCOMPLETE) (PR #610, merge 5b6612a, reviewed head 1786645, Fable review D-014 APPROVE; Claude lane, Codex usage-limited). seen: tests/test_g02_draft.py, gate 2021 OK at head (LLM-built synthetic). Residual: pool publishes the final path up front, so a SIGKILL mid-run can leave a partial file that a rerun refuses.
  - agent half, partial (R245/A1): `g02_draft` hints against the confirmed g02 record's `threshold` (numeric text accepted; non-numeric, non-finite or outside [0, 1] is an error, nothing written); Basis says `thresholds preregistration`; run-sheet 0.2 tells the expert the g02 threshold is a bare rate such as `0.70` (PR #606, merge ca0a883, reviewed head d540a68, Fable review D-014 APPROVE after one docs fix). seen: synthetic tests only (gate 2018 OK, skipped=7 at head). Residuals: the record's `metric` is not checked to be the A_vs_C rate; `float()` also accepts `0.7_0`; ` 0.7 `, `70%`, 0/1 boundaries and the mid-run-change check untested; `thresholds_source` undocumented in g02.py's Config docstring.
  - chain rehearsal (R232/A1, PR #575, merge 812ab89, reviewed head 9263c86, Fable review D-014 APPROVE; Claude lane, Codex usage-limited): tests/test_g02_chain.py drives the G-02 CLIs end to end on a loopback stub, each stage consuming the previous stage's printed line; g02_notes now prints the g02_generate line, g02_generate takes `--originals` and prints the g02_session line when complete, g02_session prints the g02_draft line. seen: test_g02_chain OK (6 sections, A_vs_C 0.333 [0.0, 0.796], LLM-built synthetic); gate 1913 OK (skipped=4) on main 812ab89. Residuals: no stage writes the g02_generate `--pool` exemplar pool (the rehearsal substitutes the originals, a guess for the planner or expert); g02_notes prints `next:` even when its run is incomplete (g02_notes.py:237); the ORIGINALS_JSONL placeholder is printed with no note (g02_generate.py:351); the draft seed falls back to 0; blind_ui ran in-process, not as a subprocess. Expert run sheet: docs/expert-run-sheet.md (R232/A2, PR #574, merge 263c989); its Gaps section is stale after #575.
  - real-genre rehearsal, partial (R279/A1, PR #709, merge 687a16e, reviewed head cac6a7f, Fable review D-014 ready; Claude lane per D-008; `docs/intake/g02-chain-rehearsal-r279.md`, counts only, everything a stand-in, never gate evidence): the chain on the 22 real documents of the R278 scratch genre folder stopped at step 2. The placeholder genre file has no `section_types`, so all 80 held-out and 103 training sections are `unknown` and are skipped by design; no documented option admits them. Steps 3 to 6 (generate, session, blind_ui, draft) have still not seen real documents. Three defects fixed test-first: `g02_notes` treated an empty selection as complete (exit 0, `pool:`/`next:` with `--expected-sections 0`), now exit 1 with the reason on stderr; `g02_generate.summarize` called 0 sections complete; `g02_generate` raised a traceback on a missing input file, now `error:` and exit 2. seen: lane run on the real folder (exit codes and counts in the record); planner gate rerun at head cac6a7f 2246 OK (skipped=21), on main 687a16e 2246 OK (skipped=4). Residuals (review, non-blocking): a missing `--notes` leaves an empty `--out`; the `OSError` catch also turns a dying model endpoint into exit 2, the refusal code; an empty selection leaves empty notes/originals files, so the rerun after fixing the genre file refuses with "exists"; the message names one cause of several; run sheet 2.1 does not say the genre file needs `section_types`. Next: R280/A1 finishes steps 2 to 6 with a mechanical private stand-in genre file (`heading_inventory` + `genre_scaffold section-types`, run sheet 0.1; a scratch input, not an expert choice) and closes these residuals.
  - stand-in genre rehearsal, partial (R280/A1, PR #711, merge cb58656, reviewed head de62e77, Fable review D-014 ready; Claude lane per D-008; continuation section of `docs/intake/g02-chain-rehearsal-r279.md`, counts only, everything a stand-in, never gate evidence): with a mechanical, private, uncommitted stand-in genre file (run sheet 0.1 tools; 5 section-type candidates copied unchanged; not an expert choice) the chain on the 22 real documents reached a written draft: steps 1 to 6 each exit 0, 7 sections selected, 24 pool sections from 10 training documents, 7 records per arm with summary complete and 0 same-report exemplars, 21 pairs plus 3 repeats, 24 scripted choices recorded through blind_ui's HTTP path. No model ran (loopback stub), nobody judged, the preregistration was the synthetic fixture; preference figures deliberately not reported. Shortfall: 7 sections against the ~30 the gate wants (held-out half: 80 sections, 8 typed, 7 of at least 40 words); no documented option reaches 30, and no step said so (exit 0, `--expected-sections 7`, every later step complete). Reaching ~30 needs a genre file that maps more headings or more documents, both the expert's (D-018). PR #709 residuals closed test-first (3 tests failed at base): an empty selection writes no file and the message names several causes; a missing `--notes` leaves no `--out`; an endpoint failure (URLError, timeout) is no longer exit 2 and keeps the partial `--out`; run sheet 2.1 says the genre file needs `section_types`. seen: lane run (record); planner gate rerun at head de62e77 2249 OK (skipped=21), on main cb58656 2249 OK (skipped=4, checkout `.venv`). Residuals (review, non-blocking): an unwritable or missing `--out` directory in `g02_generate` is now a traceback instead of `error:` exit 2; an endpoint answering non-JSON (a ValueError) is still exit 2; the record gives no wall time for steps 0c/0d and does not state that no listener remained (reviewer saw none); `genre_scaffold check` exits 1 on the stand-in (10 scaffold markers), the G-02 tools load it anyway. Still not exercised: a real local model, expert judgment, an expert-confirmed genre file, a confirmed preregistration. Next: R281/A1 makes `g02_notes` report the shortfall itself (`--count-only` pre-check without a model, a warning when fewer than `--n` are selected; G-02.2).
  - exemplar pool (R233/A1, PR #577, merge 6b08f04, reviewed head f4fe77b, Fable review D-014 APPROVE; Claude lane): `python -m experiments.g02_pool` writes `{section_id, report_id, section_type, text}` from training-split reports only (exit 2 on a test or unassigned id, 0600, no overwrite, streams documents); g02_notes prints its `pool:` line before `next:`, only when the notes run is complete. seen: tests/test_g02_pool.py, test_g02_chain uses the pool stage; gate 1921 OK (skipped=4) on main 6b08f04; LLM-built synthetic. Not run on real text. Residuals: a dangling-symlink `--out` tracebacks; run sheet 2.3 command differs from the printed `next:` line (`generations.jsonl`, no `--expected-sections`); `--max-per-type` takes path order, not a seeded sample; a 0-section notes run counts as complete; g02_generate still prints the ORIGINALS_JSONL placeholder; split values repeated by hand from intake to g02_notes.
  - R247/A1: the empty-pool residual is stale (fixed in R234/A2, 656ef2a: exit 2, one `error:` line, no file); test now asserts that. seen: tests/test_g02_pool.py.
  - residuals (R234/A2, PR #581, merge 4b3230e, reviewed head 6c88be7; Claude lane, Codex usage-limited; Fable review, D-014): g02_generate prints a `note:` line before `next:` when `--originals` is the ORIGINALS_JSONL placeholder; g02_pool exits 2 and removes the file when the pool would be empty; run sheet 2.3 now matches the `next:` line g02_notes prints, held by tests/test_expert_run_sheet.py (2.4 `--generations` was renamed to match but is not test-held). seen: targeted tests, LLM-built synthetic. Residuals: run sheet 2.4-2.6 use `session.json`/`choices.jsonl` while g02_generate prints `g02_session.json`/`g02_choices.jsonl` (mixing them fails closed with FileNotFoundError; align and tie by test); the 2.3 test hard-codes the 2.1 file names; the note names `--sections-out` even when g02_notes ran without it.
  - partial (R235/A2, PR #583, merge babc581, reviewed head bb5c08f; Claude subagent lane, Codex usage-limited; Fable review READY, D-014): run sheet 2.4-2.6 use `<PRIVATE:G02>/g02_session.json` and `<PRIVATE:G02>/g02_choices.jsonl`; tests/test_expert_run_sheet.py holds 2.4 equal to the `next:` line g02_generate prints and 2.5/2.6 to 2.4's paths. seen: targeted tests, LLM-built synthetic. Open: the 2.3 test hard-codes the 2.1 file names; the note names `--sections-out` even when g02_notes ran without it; 2.6 `--out <PRIVATE:G02>/g02-draft` differs from the `after judging:` line g02_session prints (`g02_draft`) and is not test-held; the 2.4-2.6 prose guard misses `/`-prefixed short names.
  - partial (R236/A1, PR #587, merge 34cbb98, reviewed head 65a0fb8; Claude lane, Codex usage-limited; Fable review READY, D-014): run sheet 2.6 `--out <PRIVATE:G02>/g02_draft` (writes `g02_draft.json`/`.md`); tests/test_expert_run_sheet.py holds 2.6 --session/--choices/--seed/--out equal to the `after judging:` line g02_session prints. seen: targeted tests, LLM-built synthetic. Open: 2.3 hard-coded names, `--sections-out` note, prose guard.
  - partial (R237/A2, PR #589, merge 2fe13cf, reviewed head b8a6859; Claude lane, Codex usage-limited; independent review READY): tests/test_expert_run_sheet.py now takes the 2.3 `--notes`/`--originals`/`--pool` names from the 2.1 and 2.2 commands instead of hard-coding them, and the 2.4-2.6 prose guard also catches `/`-prefixed short names (`/session.json`, `/choices.jsonl`); the sheet itself needed no change. seen: gate 1978 OK (skipped=7) at the head; planner break checks on a temp copy (renamed 2.1 `--sections-out`; `/session.json` added to 2.5 prose) each fail the right test; LLM-built synthetic. Open: `--sections-out` note; 2.4/2.6 fixture duplicated; 2.2 pool name checked only against the line g02_notes prints (g02_pool not run in this test); a `-`-prefixed short name is no longer flagged.
  - partial (R239/A1, PR #594, merge 3c103fc, reviewed head 9129067; Claude lane, Codex usage-limited; independent review READY): g02_generate's ORIGINALS_JSONL note now covers a g02_notes run without `--sections-out` (rerun g02_notes with `--sections-out PATH`, then pass it as `--originals`). seen: tests/test_g02_generate.py; gate 1987 OK (skipped=7) at the head; LLM-built synthetic. Open: 2.4/2.6 fixture duplicated; 2.2 pool name not checked by running g02_pool.

**Proposed threshold:** C preferred over A in ≥ 70 % of pairs.
**Also report:** B vs A (what exemplars alone give) and C vs original (distance still to go).
**If failed:** fine-tuning is the only route to stage 2. Stage 1 continues as data collection, provided G-01 passed.
**Unlocks:** proposal generation, automatic drafting.

---

## G-03 — Embedding model and chunking strategy

- [ ] **G-03.1** `[A]` Candidates: BGE-M3, Jina v3, Nomic Embed, a ModernBERT-based model, one Qwen3-Embedding size
- [ ] **G-03.2** `[A]` Arms: independent sentence embedding; late chunking; contextual prefix; each with and without per-level whitening
- [ ] **G-03.3** `[A]` Task 1: move classification, macro-F1 with a fixed classifier head, documents split train/test
- [ ] **G-03.4** `[A]` Task 2: exemplar retrieval, does the nearest neighbour perform the same move?
- [ ] **G-03.5** `[A]` Latency and memory per 1 000 words; quality at truncated dimensions
- [ ] **G-03.6** `[A→H]` Verdict and chosen default

**Proposed threshold:** winner beats the general-purpose baseline on both tasks at under 2 s per 1 000 words cold.
**If failed:** use the best general-purpose model; drop late chunking and whitening.

---

## G-04 — Is the fast layer close enough to the slow layer?

- [ ] **G-04.1** `[A]` Train the classifier head on LLM labels; test on held-out documents
- [ ] **G-04.2** `[A]` Disagreement rate fast vs slow, per signal (move, redundancy) and per move
- [ ] **G-04.3** `[A]` Accuracy of each layer against expert labels
- [ ] **G-04.4** `[A]` Confidence calibration of the fast layer: is low confidence where the disagreements are?
- [ ] **G-04.5** `[H]` Precision audit of ~50 redundancy flags
- [ ] **G-04.6** `[A→H]` Verdict and visibility policy

**Proposed policy:** disagreement ≤ 10 %: show provisional results immediately. 10–30 %: show only above a confidence cutoff. Above 30 %: hide until confirmed.
**If failed:** that signal comes from the slow layer only.

---

## G-05 — Sequence fit

- [ ] **G-05.1** `[A]` Perturb held-out good reports: delete a move, swap two, insert a foreign one — check: perturbation log with ground truth
  - partial (R36/A1, PR #92): gate runner `experiments/gates/g05.py` (perturb → detectors → sequence_fit, Wilson/bootstrap intervals, perturbation log) merged; synthetic tests only; run_gate refuses until g05 preregistration [H]; residuals: reference sections default to the held-out set (G-05.2 run must pass a separate reference split), held-out sections held in memory untested at corpus scale
- [ ] **G-05.2** `[A]` Detection precision and recall on perturbations; false flags on unperturbed reports
  - partial (R31/A1, PR #82): offline scorer `experiments/metrics/sequence_fit.py` merged; unwired until the G-05 runner; shown only by the G-05 gate run on the held-out split
- [ ] **G-05.3** `[H]` Review 20 flags raised on real drafts
- [ ] **G-05.4** `[A→H]` Verdict

**Proposed threshold:** precision ≥ 0.7 at recall ≥ 0.5; at most one false flag per good report.
**If failed:** sequence fit from the slow layer only.

---

## G-06 — Register fit

- [ ] **G-06.1** `[A]` Build content-controlled pairs: a corpus sentence and an LLM rewrite of it in default style
- [ ] **G-06.2** `[A]` Arms: style-embedding distance to the genre profile; corpus-vs-LLM classifier on sentence embeddings; both
- [ ] **G-06.3** `[A]` AUC on held-out pairs; check the score does not simply track topic
- [ ] **G-06.4** `[H]` Review 30 passages flagged off-register in real drafts
- [ ] **G-06.5** `[A→H]` Verdict

**Proposed threshold:** AUC ≥ 0.8 on content-controlled pairs.
**If failed:** register judged by the slow layer only.

---

## G-07 — Support mapping

- [ ] **G-07.1** `[H]` For ~50 conclusions, mark the passages and source items that support them (`todo-09` AN-05)
- [ ] **G-07.2** `[A]` Retrieval recall@5 of supporting passages
- [ ] **G-07.3** `[A]` Unsupported-conclusion detection: remove the evidence from a copy, check the flag appears
- [ ] **G-07.4** `[A→H]` Verdict

**Proposed threshold:** recall@5 ≥ 0.8; unsupported-conclusion precision ≥ 0.6.
**If failed:** links are made by hand; no automatic support flags.

---

## G-08 — Meaning-preservation check

- [ ] **G-08.1** `[A→H]` Build ~200 rewrite pairs, some preserving meaning and some subtly not; expert labels them (`todo-09` AN-06)
- [ ] **G-08.2** `[A]` Arms: bidirectional entailment; AlignScore; number-and-unit consistency; combined
  - partial (R37/A1, PR #94): offline scorer `experiments/metrics/meaning.py` (RewritePair, number-and-unit arm on service/support_check, score with balanced accuracy/TPR/TNR and Wilson 95% intervals, calibrate for the silent-filter threshold, weighted combine) merged; also covers the G-08.3 computation; synthetic LLM-built pairs only; unwired until the G-08 gate runner; residuals: entailment and AlignScore arms need local models, real pairs wait for G-08.1/AN-06 [A→H]
- [ ] **G-08.3** `[A]` Balanced accuracy; calibrate the silent-filter threshold
  - partial (R38/A1, PR #96): gate runner `experiments/gates/g08.py` (separate required calibration split, calibrated threshold or disabled filter, tpr/tnr/balanced-accuracy/flagged-precision rows with n and intervals) merged; synthetic LLM-built tests only; not run: real pairs wait for G-08.1/AN-06 [A→H] and the g08 preregistration [H]
- [ ] **G-08.4** `[A→H]` Verdict

**Proposed threshold:** agreement ≥ 0.6; silent filter only at ≥ 0.95 precision.
**If failed:** every candidate is shown with its result; nothing is filtered.

---

## G-09 — Overlay legibility

- [ ] **G-09.1** `[A]` Colour-blind simulation on the legend — check: minimum pairwise colour difference above threshold in all three simulations
  - partial (R240/A1, PR #596, merge c7374d0, reviewed head b8c3647; Claude lane, Codex usage-limited): `python -m experiments.legend_cvd check GENRE_JSON [--min-delta-e X] [--json OUT]` (stdlib; Machado 2009 severity 1.0 protan/deutan/tritan in linear RGB, CIEDE2000) reports per-simulation minimum pairwise difference over moves + other, pairs below threshold; exit 0/1/2. Default 10.0 is PROPOSED, expert confirms (G-09 prereg [H]). seen: tests/test_legend_cvd.py 7 OK; demo genre (synthetic placeholder colours) min normal 21.51, protan 11.56, deutan 7.65 (gap/method), tritan 9.82 (context/method) -> exit 1. Residuals: no expert-run-sheet line (no MV-04 colour step there yet); threshold and MV-04 colours open.
  - partial (R241/A1): `python -m experiments.legend_cvd suggest GENRE_JSON [--min-delta-e X] [--count N] [--seed S] [--json OUT]` proposes up to N palettes (moves + neutral grey `other`, L* 35-75, greedy max-min over a fixed 12-level sRGB grid, `random.Random(seed)`) each passing `check` in all four views; LLM-built proposals, expert chooses (MV-04 [H]); exit 0/1/2. Run sheet step 0.3 names `suggest` and `check`. seen: tests/test_legend_cvd.py 13 OK; demo seed 0 candidate 1 min normal 22.18, protan 18.16, deutan 20.81, tritan 22.53 (synthetic). Residuals: threshold, MV-04 colours open (expert).
  - residuals (R240 review): `--json` write failure exits 1 via traceback, not 2; `--min-delta-e` accepts nan/inf/negative (nan passes everything). Plan only if a real run hits them. Next: expert runs it when choosing MV-04 colours; demo placeholder palette fails deutan (7.65) and tritan (9.82) at the proposed 10.0.
- [ ] **G-09.2** `[H]` Legend recall after one session
- [ ] **G-09.3** `[H]` Reading comparison: tinted prose vs plain vs margin-only
- [ ] **G-09.4** `[H]` Can the expert tell provisional from confirmed without reading the inspector?
- [ ] **G-09.5** `[A→H]` Verdict

**Proposed threshold:** legend recall ≥ 90 %; no significant reading penalty; colour-blind check passes.
**If failed:** margin ribbons and gutter marks only, no text tint.

---

## G-10 — Fine-tuning *(stage 2, starts when the edit log has enough pairs)*

- [ ] **G-10.1** `[H]` Confirm the minimum pair count (proposed: 500)
- [ ] **G-10.2** `[A]` Train LoRA adapters on corpus plus edit-log pairs, documents held out
- [ ] **G-10.3** `[A]` Leakage test: longest verbatim overlap between outputs and training text
- [ ] **G-10.4** `[H]` Blind pairs: fine-tuned vs exemplars + critic
- [ ] **G-10.5** `[A→H]` Verdict

**Proposed threshold:** expert prefers fine-tuned in the majority of pairs with the interval excluding 50 %; no verbatim leakage beyond a set length.
**If failed:** keep exemplars + critic.

---

## G-11 — Topic overlay *(optional, non-blocking)*

- [ ] **G-11.1** `[H]` Before looking, write down the weak spots of a draft you know well
- [ ] **G-11.2** `[A]` Static topic-cluster view of the draft
- [ ] **G-11.3** `[H]` Verdict

**Proposed threshold:** at least 3 findings not already known.
**If failed:** leave the overlay out.

---

## Mapping from revision 1

| Old | Now |
|---|---|
| E-01 premise | Replaced by G-01 and G-02; the old test survives as optional G-11 |
| E-02 model selection | G-03, measured on new tasks |
| E-03 whitening | An arm of G-03 |
| E-04 segmentation | Dropped; structure comes from Markdown and move labels |
| E-05 cohesion | Replaced by move and sequence fit (G-01, G-05) |
| E-06 colour encoding | Reduced to G-09 |
| E-07 word attribution | Dropped |
| E-08 meaning preservation | G-08 |
| E-09 projection stability | Dropped; the legend is fixed. Layer disagreement is covered by G-04 |

---

## Progress

| Gate | Status | Result doc |
|---|---|---|
| G-01 | ☐ not started | — |
| G-02 | ☐ | — |
| G-03 | ☐ | — |
| G-04 | ☐ | — |
| G-05 | ☐ | — |
| G-06 | ☐ | — |
| G-07 | ☐ | — |
| G-08 | ☐ | — |
| G-09 | ☐ | — |
| G-10 | ☐ | — |
| G-11 | ☐ | — |
