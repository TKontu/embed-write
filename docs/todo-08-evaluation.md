# TODO — Evaluation Harness

**Phase:** 0, then continuous
**Track:** E for the harness, R for judgments
**Gated by:** nothing
**Blocks:** every gate

Markers: `[A]` agent-executable with a mechanical check · `[H]` needs the expert's judgment · `[A→H]` agent prepares, human decides.

The gates in `todo-01` say what is tested. This file builds the machinery that runs them and keeps them honest. Annotation and corpus work are in `todo-09`.

---

## Harness

- [~] **EV-01** `[A]` Reproducible runner: pinned seeds, pinned model versions, recorded hardware — check: two runs give identical numbers
  - partial (R1/A1, PR #3, merge c3c90ce): implemented with X-00; seen when the first gate runs.
- [~] **EV-02** `[A]` Result store: `{gate, arm, metric, value, n, interval, timestamp, commit, modelVersion, inventoryVersion}`
  - partial (R2/A1, PR #7, merge b8ac3d0): SQLite result store merged; unit tests pass. Unwired until EV-03 reads it. Seen when G-01 runs.
- [~] **EV-03** `[A]` Report generator producing `experiments/results/G-XX.md` from the store
  - partial (R3/A1, PR #17, merge c24d8ba): `experiments/report.py` + CLI merged; synthetic-store tests pass; never writes a verdict. Unwired until the G-01 run. Seen when G-01 runs. Residual: CLI cannot pass question/hypothesis/threshold/method; negative intervals render ambiguously as `lo-hi`.
- [~] **EV-04** `[A]` Comparison view across arms with intervals
  - partial (R4/A1, PR #19, merge 17cd9e2): `experiments/compare.py` + CLI merged; all arms listed, `[lo, hi]` intervals, latest row per arm; synthetic-store tests pass. Unwired until G-01 runs. Residual: distinct metric/arm pairs unbounded; malformed stored timestamps raise without context. Seen when G-01 runs.
- [~] **EV-05** `[A]` Document-level split enforcement: a metric computed on a training document fails the run — check: leak test
  - partial (R2/A3, PR #9, merge 8229f8a): split enforcement + leak test merged. Seen when G-01 runs.

---

## Metrics library

- [~] **MT-01** `[A]` Agreement: Cohen's κ, confusion matrix, per-class F1
  - partial (R2/A2, PR #8, merge 053021a): kappa, confusion matrix, per-class F1 merged; hand-computed tests pass. Residual: confusion_matrix needs sized sequences. Seen when G-01 runs.
- [~] **MT-02** `[A]` Calibration: reliability diagram, expected calibration error
  - partial (R2/A4, PR #10, merge f63c1d2): reliability bins + ECE merged; tests pass. Seen when G-01 runs.
- [~] **MT-03** `[A]` Retrieval: recall@k, same-move rate of nearest neighbours
  - partial (R3/A2, PR #15, merge 05de555): streaming recall@k + same-move rate merged; tests pass. Residual: a query with no neighbours scores 0 in same_move_rate (G-03 author to note); not benchmarked at corpus scale. Seen when G-03 runs.
- [~] **MT-04** `[A]` Preference: win rate with a bootstrap interval for blind pairs
  - partial (R2/A5, PR #11, merge 8baa224): win rate + seeded bootstrap merged; tests pass. Residual: large-n runtime unbenchmarked. Seen when G-01 runs.
- [~] **MT-05** `[A]` Layer disagreement rate, overall and per move
  - partial (R3/A3, PR #14, merge a48a88c): streaming disagreement overall and per move merged; tests pass. Residual: not benchmarked at corpus scale. Seen when G-01 runs.
- [~] **MT-06** `[A]` Correction rate per draft and per move, from the edit log
  - partial (R4/A2, PR #20, merge d3aa97a): streaming `correction_rate` over (draft, move, candidate, final) entries merged; exact-string comparison; hand-computed tests pass. Input shape is provisional until the todo-07 edit log exists. Residual: not benchmarked at corpus scale. Seen when G-10 runs.
- [x] **MT-07** `[A]` Unit tests for every metric against hand-computed cases
  - done (R5/A1, PR #23, merge 2265d33): `tests/test_metrics_hand_computed.py`, 20 worked cases covering all 13 public metric functions, hand arithmetic in comments; no implementation disagreements found. seen: `python3 -m unittest discover -s tests` at main 25380c0, 199 tests OK.

---

## Blind judgment

- [~] **BJ-01** `[A]` Blind-pair tool (`todo-01` X-04): random order, arm hidden, choice plus optional reason
  - partial (R6/A1, PR #26, merge e9d37cf): `experiments/blind_pair.py` (make_pair, render_html, record_choice, to_preference_choices); tests show no arm label or key in the rendered HTML across 100 seeds; synthetic texts only. Unwired by design until BJ-02. Residuals: to_preference_choices counts any non-arm_a winner as 'b'; no write locking; session binding left to BJ-02. Seen when G-02 runs.
  - R104/A1 (PR #273, merge 963cec1): production front end `experiments/blind_ui.py` (X-04) serves render_html with a server-side nonce.
- [~] **BJ-02** `[A]` Session design: pairs interleaved across arms, with repeated pairs to measure the expert's consistency
  - partial (R7/A1, PR #29, merge b191ce2): `experiments/blind_session.py` (build_session, save_session, load_session, record_session_choice, consistency_pairs) wires blind_pair; originals interleaved with no adjacent same comparison, ceil(fraction·total) repeats ≥ min_gap after their original with re-randomised order, repeat links server-side only; synthetic tests pass (sweep 0/900 adjacent clashes after the review fix). Unwired until a G-02 session runs (BJ-03 [H]). Residuals: after 200 placement attempts the fewest-clash session is kept silently; session JSON holds keys and arms (private storage); no write locking. Seen when G-02 runs.
  - wired (R231/A1, PR #570, merge 60656b5): `experiments/g02_session.py` is the production caller of `build_session`/`save_session`; `experiments/gates/g02.py` (R231/A2, PR #571) consumes the choices. Detail under todo-01 G-02.4 and G-02.5. Stays partial until an expert session runs (BJ-03).
- [ ] **BJ-03** `[H]` The judgments themselves
- [~] **BJ-04** `[A]` Consistency report: how often the expert agrees with their own earlier choice. Low consistency loosens every threshold that depends on it
  - partial (R8/A1, PR #31, merge 6bfa273): `experiments/consistency.py` (consistency_report, to_store_record, CLI `python3 -m experiments.consistency CHOICES.jsonl`) over blind_session.consistency_pairs; seeded bootstrap interval; caution line below `--low-threshold` (default 0.8), never loosens anything; synthetic tests pass. Unwired until a G-02 session runs (BJ-03 [H]). R9/A2 (PR #35, merge 3d92a97): report adds `degenerate_interval: true` and the CLI a note when the interval collapses (method unchanged); CLI exits 2 with one stderr line on no repeated pairs (any ValueError now exits 2). R10/A2 (PR #37, merge 1c5f46e): only `ConsistencyInputError` (no pairs, malformed/non-object line) exits 2; other ValueErrors propagate. R11/A2 (bf94b76): a line missing a required key now exits 2. Residual: degenerate interval itself remains. Seen when G-02 runs.

---

## Statistical discipline

- [ ] **ST-01** `[A]` Pre-registration: a gate cannot run until its threshold is recorded and confirmed — check: the runner refuses otherwise
  - partial (R5/A2, PR #22, merge 25380c0): `experiments/preregistration.py` + `run_gate` refuses a missing, malformed, mismatched or unconfirmed `experiments/preregistration/<gate>.json` before calling the gate; only `sample` exempt; tests pass. No real record exists; confirming each threshold is the expert's [H] act. Residual: validation cannot tell who wrote `confirmed_by` (process-enforced). Seen when G-01 runs.
- [~] **ST-02** `[A]` Sample size and interval on every reported number
  - partial (R6/A2, PR #25, merge d1fc314): `render_report` refuses a row with no interval (ValueError naming gate, arm, metric) unless `allow_missing_interval` / `--allow-missing-interval`, which marks the row and lists it under "## Missing intervals"; store already rejects n<1. Seen when G-01 runs.
- [~] **ST-03** `[A]` Multiple arms: report all arms, not only the winner
  - partial (R7/A2, PR #28, merge bd96382): `render_report(expected_arms=, allow_missing_arms=)` and CLI `--expected-arm`/`--allow-missing-arms`: a missing expected arm raises, or with the flag is marked and listed under "## Missing arms"; unexpected arms are rendered and listed; default output byte-identical; permutation tests show report and compare render every arm. Seen when G-01 runs.
- [~] **ST-04** `[A]` Negative results kept in the store and in the result documents
  - partial (R8/A2, PR #32, merge d56837d): tests pin the store as append-only (API exactly add/add_many/close/query) and round-trip zero/negative values and intervals; render_report renders every row incl. worse earlier/later ones; intervals now render `95% CI [lo, hi]` (fixes the EV-03 ambiguity); compare output footer counts earlier rows not shown. TEMPLATE.md now shows `95% CI [low, high]` (R9/A2, PR #35, merge 3d92a97). Seen when G-01 runs.
- [ ] **ST-05** `[H]` One-annotator limit acknowledged in every result document; a second expert's labels on a sample when one is available

---

## Component sanity checks on public data

Used only to confirm that components work at all. They do not replace the gates on the own corpus.

- [ ] **BM-01** `[A]` Embedding candidates: published MTEB numbers recorded as reference
- [ ] **BM-02** `[A]` Entailment and consistency checkers: run on SummaC or AggreFact samples
- [ ] **BM-03** `[A]` Style embeddings: run on STEL
- [ ] **BM-04** `[A]` Move classification method: run the same pipeline on a public argumentative-zoning or rhetorical-role dataset, to see whether it works on a genre where labels already exist
  - **re-scoped and frozen (D-067, strategic round of 2026-12-10, the planner's on the strong model, D-014; criteria frozen here before any figure, D-034; what the planner had seen when freezing: the dataset's file hashes, split sizes and label counts below, and no model output on it; every bar is the planner's).** **Question:** every role figure of this project is one model read against another (D-027: validation must not be model against model only). Where people have already labelled roles, (P) does the project's probe on sentence vectors recover the human label beyond position and length, and (L) does the local reader, given the label list, give the human label? A component check on public data: it validates neither the zone list nor any figure on the own corpus, and it is no gate.
  - **Data:** CSAbstruct (Cohan et al. 2019; computer-science abstracts, one of five roles per sentence, labelled by crowd annotators, with an agreement value `confs` per sentence), from `https://raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/{train,dev,test}.jsonl`, repository licence Apache-2.0. sha256: train `0d184597fc87640e0a51d439ed3e3ccff68a28125da6151a3e86005b202829b1`, dev `37d8fc9a932516b290afacd4d294111141ce31c503260de8be145bd4b28d62f5`, test `de6dfac6e8efed842b45764b1b1c551d72d14da849022544bba95a8a1dcc09cc`. Counts (abstracts, sentences): train 1,668 and 11,333; dev 295 and 2,026; test 226 and 1,349. Labels: background, objective, method, result, other. `fetch` is a command of its own, downloads exactly these three files into the gitignored `output/public/csabstruct/`, refuses a hash or count that differs, and sends nothing but the three GET requests; no test fetches. `dev` is used by nothing. The dataset's published annotator agreement is quoted in the record with its source if the paper or repository gives one, and decides nothing.
  - **Part P (probe, no model call):** BGE-M3 sentence vectors by the encoder that built the stored corpus vectors (`experiments.epistemic_corpus.bge_m3`, the record states the encoding identity), each with the mean of its abstract's vectors removed. Probe: `experiments.zone_probe.fit_predict` unchanged (multinomial logistic regression, L2 0.01, 400 steps, untuned), trained on `train`, read once on `test`. Arms: **(A)** rivals: the sentence's position (index from the start, index from the end, fifth of the abstract), the abstract's sentence count, the sentence's words in quintiles, cut points fitted on `train`; **(B)** the vectors; **(C)** A and B together. Figures: Cohen's kappa against the human label on the 1,349 test sentences for each arm, C minus A, each with a 95 % interval from 2,000 bootstrap draws of whole test abstracts (seed in the record), recall per label, and kappa of B and of C minus A when trained on seeded subsets of whole train abstracts reaching about 800, 1,622 (ZP-01's count of agreed labels), 3,200 and 6,400 sentences. **Reading, on the full training split:** "the probe carries role on human labels" when kappa(B) is at least 0.50 and C minus A is at least 0.10 with its interval above 0; "the probe does not carry role even on human labels" when kappa(B) is under 0.30 or C minus A is under 0.05; otherwise "not decided". The figures at 1,622 are given beside and decide nothing.
  - **Part L (local reader):** the whole test split, one job per abstract: the abstract's sentences numbered, the five label names each with one line of definition, one label asked per sentence. The definitions are taken from the dataset's paper or annotation guideline and cited; where none is published the label names stand alone and the record says so. No sentence of the dataset appears in the prompt as an example. The prompt text is fixed in the module and pinned by sha256 in `freeze.json` before any call; it is not tried on any dataset abstract before `label`. Calls go through `experiments.zone_reader_local.Client`, `loaded`, `check_alias` and `read_key` unchanged (gateway 192.168.0.94:9292, key `LOCAL_LLM_API_KEY` from the gitignored `.env`, temperature 0, presence penalty 0, `max_tokens` 4096, timeout 300 s, `/running` read before every request, wait and never evict, no `c2.*` or split alias), alias **`c0.qwen4-35b-a3b-iq4`** (the alias the operator named for ZP-13 on 2026-12-09 through the loop manager; its record is on PR #1174, not yet on main). Attempts as ZP-13 (a reply that does not parse or is cut is a failed attempt, up to `ATTEMPTS`; a connection error, timeout or HTTP error is no attempt and stops `label`); one pass, one request at a time, at most 700 requests, a reached cap ends nothing and decides nothing (D-064); an interrupted run continues from its log and never re-sends a job that has an outcome; a second run is refused. `preflight` sends one fixed invented abstract only. Figures: kappa(L, human) on the test sentences the reader answered, 95 % interval from 2,000 bootstrap draws of whole abstracts, the unanswered share, recall per label, and beside, deciding nothing: kappa on the sentences whose `confs` is 1.0, and kappa(L, B) and kappa(L, C). **Reading:** unanswered over 10 %: "the reader did not answer", no further reading; else "the local reader gives the human label" when kappa is at least 0.60 with the interval's lower end at least 0.50; "the local reader fails where human labels exist" when kappa is under 0.40; otherwise "not decided".
  - **What each reading leads to (stated before any figure; none changes a flag or a gate):** L gives and P carries: the method works where human labels exist, so the weak probe figures on the own corpus (MV-16, ZP-01, ZP-02) point at its labels, zone list or text and not at the pipeline; whether the probe is tried again is a new row. L gives and P does not: roles are read by a model, and the vector probe is closed for roles. L fails: no further LLM-built role figure is offered as a result until a human judgment on the own corpus exists, and the planner raises it to the operator. Not decided, in either part: stated as such; no rerun, no second model and no second dataset without a new row.
  - **Limits, written into the record:** abstracts, sentences and five coarse roles are not report paragraphs and the zone list; crowd labels carry their own disagreement; the dataset has been public since 2019, so the model may have seen it, which a good kappa cannot exclude; one dataset, one model, one pass; LLM-built on the reader's side, no expert and no operator judged anything.
  - **Order (D-034):** step 1, no dataset sentence sent to any model: module `experiments/public_roles.py` (`fetch`, `count`, `preflight`, `freeze`, `probe`, `label`, `read`) with tests first on invented data and a loopback fake endpoint, `fetch` and `count` run, `preflight` and `freeze` run, the draft run record `experiments/preregistration/public_roles.json` carrying the freeze's sha256, PR, strong-model review (the module sends requests to another project's gateway: D-019 option B). `probe` is not run in step 1. Step 2, after the record is merged: `probe`, then `label`, then `read`, one pass each; record `docs/discovery/public-roles-r313.md`; D-023 strong-model audit before either reading is reported.
  - started (R313/A207, Claude lane per D-008: Codex limited to 2026-12-11; step 1).

---

## Continuous evaluation

- [~] **CE-01** `[A]` Gates re-run on model, inventory or method change; a regressing gate turns its flag off — check: simulated regression disables the flag
  - partial (R9/A1, PR #34, merge d797e42): `experiments/continuous.py` (rerun_required, FlagRegistry.apply_rerun) in-memory; a regression disables every flag bound to the gate, a pass never re-enables (operator's act, returns a note); simulated-regression test passes. Unwired by design until CE-02 and the I6 CI check. R10/A2 (PR #37, merge 1c5f46e): an already-disabled flag keeps its reason and the regression is appended; the weak assertion is exact. Wired by CE-02 (`experiments/nightly.py`, R10/A1). Seen when the nightly workflow first runs on GitHub.
- [~] **CE-02** `[A]` Nightly small-corpus run in CI
  - partial (R10/A1, PR #38, merge 638879a): `python3 -m experiments.nightly [--previous] [--flags] [--out]` runs available gates offline (only synthetic `sample`; unconfirmed gates reported skipped), regression = non-reproducible same-seed run or `passed: false`, applies FlagRegistry.apply_rerun, exits 0/1/2; `.github/workflows/nightly.yml` daily cron + workflow_dispatch runs the unittest gate then the nightly. Local run exits 0. Residuals: the workflow passes no `--previous`/`--flags` (registry persistence location needs a decision record), so nothing persists between runs. R11/A2 (PR #41, merge 9b57dbb): a gate crash is recorded as regressed (`crashed: <Type>: <msg>`), disables bound flags, exits 1; a consistency_pairs line missing item_id/pair_id/winner exits 2 (stricter than consistency_pairs needs on repeat/unpaired lines; real session data unaffected). Seen when the workflow first runs on GitHub.
- [ ] **CE-03** `[A]` Gate statuses visible in the app's debug panel
- [ ] **CE-04** `[A→H]` `EVIDENCE.md`: for each shipped feature, the gate, the numbers and the known limits. A feature that cannot be described there does not ship

---

## Acceptance criteria

- Every gate runs from one command and reproduces its numbers
- No gate runs without a confirmed threshold
- No metric is ever computed on training documents
- A regressing gate disables its feature without manual action
- `EVIDENCE.md` covers every enabled feature
